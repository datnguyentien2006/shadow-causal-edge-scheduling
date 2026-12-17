"""Phase 4-Diag Go/No-Go v3 evaluation (primary-owned, sequential, validation only).

Models: 6 statics (newfirst, rl_25, rl_50, rl_75, fifo, drr) + bufaware + adaptive +
Lyapunov DPP (+ buffer-aware variant) + tuned_heuristic (best v3 config) +
oracle_best_static (per-episode min SLA v3 over statics) +
oracle_dynamic_switch (executed realizable trajectory: 30s-segment schedule chosen
greedily from static segment costs, then executed with mid-episode policy switching).
Conditions A (ideal) / B (imperfect+finite+stall) on v35 val_N6/val_N32 derated+faulty.
SLA v3 from twin metrics(): newMean/0.5 + newP95/2 + 25*freshMiss + backMean/30 +
backP95/60 + drainMean/30 + 150*PLR + 50*(1-backDelivered). backlogPeak diagnostic only.
Incremental CSV with resume-skip on (model,episode,condition).
Recovery note: oracle_dynamic_switch executes on the step kernel
(run_oracle_schedule via TwinSim.switch_policy at segment boundaries,
metric-identical to RouterPolicy - verified on val_N32_faulty cond B);
DPP/tuned/adaptive stay on the Python path (their per-tick quotas /
thresholds are not trivially mappable to existing kernel codes 0-7).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml" / "env"))
sys.path.insert(0, str(ROOT / "ml"))
from backfill_twin import TwinSim, make_policy, drain_oldest_global, DT  # noqa: E402
import eval_p4prep as P35  # noqa: E402 (LyapunovDPPPolicy, TunedHeuristicPolicy, stratified_metrics, COND_B)

TRACES = ROOT / "data" / "traces"
OUT = ROOT / "results" / "rl"
GROUPS = P35.GROUPS
COND_B = P35.COND_B
SEG_LEN = 30.0
TICKS_PER_SEG = int(round(SEG_LEN / DT))  # 300 ticks per 30 s segment


class DppBufPolicy:
    """Buffer-aware DPP variant: pressure_back adds 5*max occupancy (finite buffer only effect)."""
    key = "lyapunov_dpp_buf"
    def allocate(self, now, tokens, views, sink, ctx):
        tok = int(tokens)
        if tok <= 0:
            return
        sqn = sqb = 0; age_n = age_b = 0.0; max_occ = 0.0
        for v in views:
            if not v.connected():
                continue
            sqn += v.newCount(); sqb += v.backCount()
            tn = v.newHeadGenTime(); tb = v.backHeadGenTime()
            if tn is not None: age_n = max(age_n, now - tn)
            if tb is not None: age_b = max(age_b, now - tb)
            cap = getattr(getattr(v, "sim", None), "edge_buffer_capacity", 0) or 0
            if cap and cap > 0:
                max_occ = max(max_occ, v.backCount() / float(cap))
        C = 1200.0
        p_new = sqn / C + np.log1p(age_n)
        p_back = sqb / C + np.log1p(age_b) + 5.0 * max_occ
        s = float(np.clip(p_back / (p_back + p_new + 1e-9), 0.05, 1.0)) if (p_back + p_new) > 0 else 0.05
        q = min(int(np.floor(s * tok + 0.5)), tok)
        gb = drain_oldest_global(views, sink, q, "BACK")
        rem = tok - gb
        if rem > 0:
            drain_oldest_global(views, sink, rem, "NEW")


class RouterPolicy:
    """Segment-scheduled switching policy (oracle execution): delegates per tick by sim.now segment."""
    def __init__(self, schedule, margins=None):
        self.schedule = schedule  # seg_idx -> policy key
        self.policies = {}
        self.key = "oracle_router"
    def allocate(self, now, tokens, views, sink, ctx):
        seg = int(now // SEG_LEN)
        key = self.schedule.get(seg, self.schedule.get(max(self.schedule.keys()), "fifo"))
        pol = self.policies.get(key)
        if pol is None:
            pol = P35.make_twin_policy(key) if hasattr(P35, "make_twin_policy") else make_policy(key)
            self.policies[key] = pol
        pol.allocate(now, tokens, views, sink, ctx)


def make_policy_any(key):
    if key == "lyapunov_dpp":
        return P35.LyapunovDPPPolicy()
    if key == "lyapunov_dpp_buf":
        return DppBufPolicy()
    if key.startswith("tuned:"):
        _, rl, rh, ba = key.split(":")
        return P35.TunedHeuristicPolicy(float(rl), float(rh), float(ba))
    return make_policy(key)


def seg_cost(s):
    gen_seg = max(1, s["new_n"] + s["back_n"] + s.get("droppedInSegment", 0))
    return (s["new_mean"] / 0.5 + s["newP95"] / 2.0 + 25.0 * s["freshMissRate"]
            + s["back_mean"] / 30.0 + s["backP95"] / 60.0
            + 150.0 * (s.get("droppedInSegment", 0) / gen_seg))


def run_sim(ep, policy_obj, condition):
    sim = TwinSim(ep, **(COND_B if condition == "B" else {}))
    t0 = time.time()
    m = sim.run_to_end(policy_obj)
    return sim, m, time.time() - t0


def _policy_for_key(key, cache):
    pol = cache.get(key)
    if pol is None:
        pol = P35.make_twin_policy(key) if hasattr(P35, "make_twin_policy") else make_policy(key)
        cache[key] = pol
    return pol


def run_oracle_schedule(ep, schedule, condition):
    """Execute a segment schedule (seg_idx -> policy key) on the step kernel.

    Semantics identical to RouterPolicy execution: the policy for tick
    k is schedule[int(tick_time // SEG_LEN)] with one cached policy
    object per key (so RR/DRR state carries across segment revisits
    exactly as RouterPolicy.policies does), instant switching at
    segment boundaries, no lag.  Tick k has time EPS + k*DT, for which
    int(t // SEG_LEN) == k // TICKS_PER_SEG, so the kernel is driven
    in macros that never cross a segment boundary, calling
    TwinSim.switch_policy at each boundary (switch lag is 0 in both
    conditions as constructed here).  Returns (sim, metrics, wall_s,
    kernel_used); wall_s excludes TwinSim loading, matching run_sim.
    On any kernel failure, falls back to exact Python RouterPolicy
    execution on a fresh sim.
    """
    sim = TwinSim(ep, **(COND_B if condition == "B" else {}))
    t0 = time.time()
    cache = {}
    max_seg_key = max(schedule.keys()) if schedule else None
    try:
        if sim._kernel_begin():
            cur_seg = None
            pol = None
            while not sim.finished:
                tick = int(sim.tick_counter)
                seg = tick // TICKS_PER_SEG
                if seg != cur_seg:
                    key = schedule.get(seg, schedule.get(max_seg_key, "fifo")) if schedule else "fifo"
                    pol = _policy_for_key(key, cache)
                    sim.switch_policy(pol, tick)
                    cur_seg = seg
                k_seg = TICKS_PER_SEG - (tick % TICKS_PER_SEG)
                ran = sim._kernel_step_macro(pol, 50 if k_seg >= 50 else int(k_seg))
                if not ran:
                    raise RuntimeError("kernel step deactivated")
            sim._kernel_finish_sync()
            return sim, sim.metrics(), time.time() - t0, True
    except Exception:
        pass
    sim2 = TwinSim(ep, **(COND_B if condition == "B" else {}))
    t1 = time.time()
    m = sim2.run_to_end(RouterPolicy(schedule))
    return sim2, m, time.time() - t1, False


def outages_by_edge(ep):
    obe = {}
    with open(Path(ep) / "outages.csv", newline="") as f:
        for r in csv.DictReader(f):
            obe.setdefault(int(r["edge_id"]), []).append((int(r["t_start_tick"]) * 0.1, int(r["t_end_tick"]) * 0.1))
    return obe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["tune", "evaluate"], required=True)
    ap.add_argument("--max-eps-per-group", type=int, default=None,
                    help="first N episodes per group (deterministic sorted order); default all")
    args = ap.parse_args()
    if args.max_eps_per_group is not None and args.max_eps_per_group < 1:
        ap.error("--max-eps-per-group must be >= 1")
    out_path = OUT / ("v35_tune_v3.csv" if args.phase == "tune" else "v35_gonogo_v3.csv")
    done = set()
    if out_path.exists():
        with open(out_path, newline="") as f:
            for r in csv.DictReader(f):
                if not r or not r.get("model") or not r.get("episode") or not r.get("condition"):
                    continue  # tolerate truncated final line from a killed run
                done.add((r["model"], r["episode"], r["condition"]))
    run_t0 = time.time()
    rows_done_this = [0]
    planned_remaining = [0]

    def _progress():
        el = time.time() - run_t0
        done_n = rows_done_this[0]
        rem = max(0, planned_remaining[0] - done_n)
        eta = (el / done_n * rem) if done_n > 0 else float("inf")
        return f"elapsed={el:.0f}s eta={eta:.0f}s rows_done={done_n} rows_remaining={rem}"

    # Predeclared union schema (append-only; NEVER truncate an existing CSV on resume).
    fields = ["model", "group", "episode", "condition", "policy_key", "slaV3", "slaV2", "composite",
              "newDelayMean", "newDelayP95", "backDelayMean", "backDelayP95", "drainMean", "backlogPeak",
              "freshSloMissRate", "plr", "goodput", "backDelivered", "jainBackfill", "regimes", "wall_s", "schedule"]
    def emit(row):
        rows_done_this[0] += 1
        need_hdr = not out_path.exists() or out_path.stat().st_size == 0
        f = open(out_path, "a", newline=""); w = csv.DictWriter(f, fieldnames=fields)
        if need_hdr: w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields}); f.close()

    statics = ["newfirst", "rl_25", "rl_50", "rl_75", "fifo", "drr", "bufaware"]

    if args.phase == "tune":
        configs = [f"tuned:{rl}:{rh}:{ba}" for rl in (0.5, 0.7) for rh in (0.9, 1.05) for ba in (30.0, 60.0)]
        eps = sorted(str(p) for p in (TRACES / "v35_val_N6_derated").glob("ep*") if p.is_dir())
        eps = eps[:args.max_eps_per_group] if args.max_eps_per_group else eps
        _planned_eps = {Path(e).name for e in eps}
        _already_tune = sum(1 for (_m, _e, _c) in done if _c == "A-tune" and _e.split("/")[-1] in _planned_eps)
        planned_remaining[0] = max(0, len(configs) * len(eps) - _already_tune)
        scores = {}
        for cfg in configs:
            comps = []
            for ep in eps:
                key = (cfg, "v35_val_N6_derated/" + Path(ep).name, "A-tune")
                if key in done: continue
                sim, m, wall = run_sim(ep, make_policy_any(cfg), "A")
                comps.append(m.get("slaV3", float("nan")))
                emit({"model": cfg, "group": "v35_val_N6_derated", "episode": key[1], "condition": "A-tune",
                      "slaV3": m.get("slaV3"), "newDelayMean": m["newDelayMean"], "backDelayMean": m["backDelayMean"],
                      "freshSloMissRate": m.get("freshSloMissRate"), "plr": m.get("plr", 0.0), "wall_s": round(wall, 2)})
                print(f"[tune3] {cfg} {key[1]} slaV3={m.get('slaV3', float('nan')):.1f} wall={wall:.1f}s {_progress()}", flush=True)
            scores[cfg] = float(np.mean(comps)) if comps else float("inf")
            print(f"[tune3] {cfg} mean_slaV3={scores[cfg]:.2f}", flush=True)
        best = min(scores, key=scores.get)
        print("BEST_TUNED_V3", best, scores[best], flush=True)
        (OUT / "tuned_best_config_v3.txt").write_text(best + "\n")
        return

    best_cfg = (OUT / "tuned_best_config_v3.txt").read_text().strip() if (OUT / "tuned_best_config_v3.txt").exists() else "tuned:0.5:1.05:30.0"
    models = statics + ["adaptive", "lyapunov_dpp", "lyapunov_dpp_buf", best_cfg]
    label_of = lambda k: "tuned_heuristic_v3" if k.startswith("tuned:") else k
    eps_by_group = {}
    for group in GROUPS:
        _eps_g = sorted(str(p) for p in (TRACES / group).glob("ep*") if p.is_dir())
        eps_by_group[group] = _eps_g[:args.max_eps_per_group] if args.max_eps_per_group else _eps_g
    _planned_epnames = {g + "/" + Path(e).name for g, lst in eps_by_group.items() for e in lst}
    _already_ev = sum(1 for (_m, _e, _c) in done if _e in _planned_epnames and _c in ("A", "B"))
    _total_eps = sum(len(lst) for lst in eps_by_group.values())
    planned_remaining[0] = max(0, _total_eps * 2 * (len(models) + 1) - _already_ev)
    for group in GROUPS:
        for ep in eps_by_group[group]:
            epname = group + "/" + Path(ep).name
            obe = outages_by_edge(ep)
            seg_by_pol = {}
            sla_by_pol = {}
            for cond in ("A", "B"):
                for polkey in models:
                    label = label_of(polkey)
                    if (label, epname, cond) in done:
                        continue
                    sim, m, wall = run_sim(ep, make_policy_any(polkey), cond)
                    reg = P35.stratified_metrics(sim, obe)
                    if polkey in statics:
                        seg_by_pol[polkey] = sim.segment_stats(SEG_LEN)
                        sla_by_pol[polkey] = m.get("slaV3", float("nan"))
                    emit({"model": label, "group": group, "episode": epname, "condition": cond, "policy_key": polkey,
                          "slaV3": m.get("slaV3"), "slaV2": m.get("slaV2"), "composite": m["newDelayMean"] + m["backDelayMean"] + 0.01 * m["backlogPeak"],
                          "newDelayMean": m["newDelayMean"], "newDelayP95": m.get("newDelayP95"), "backDelayMean": m["backDelayMean"],
                          "backDelayP95": m.get("backDelayP95"), "drainMean": m.get("drainMean"), "backlogPeak": m["backlogPeak"],
                          "freshSloMissRate": m.get("freshSloMissRate"), "plr": m.get("plr", 0.0), "goodput": m.get("goodput", 0.0),
                          "backDelivered": m["delivBack"] / max(1, m["genBack"]), "jainBackfill": m.get("jainBackfill"),
                          "regimes": json.dumps(reg), "wall_s": round(wall, 2)})
                    print(f"[eval3] {label} {epname} cond={cond} slaV3={m.get('slaV3', float('nan')):.1f} wall={wall:.1f}s {_progress()}", flush=True)
                # oracle_best_static (from this episode's statics slaV3; computed post-hoc in aggregation too)
                # oracle_dynamic_switch: greedy schedule from static segment costs, executed on the step kernel (run_oracle_schedule; Python RouterPolicy fallback)
                if ("oracle_dynamic_switch", epname, cond) not in done and seg_by_pol:
                    schedule = {}
                    segs_all = sorted({s["seg"] for lst in seg_by_pol.values() for s in lst})
                    for seg_i in segs_all:
                        best_pol, best_cost = None, None
                        for pol, lst in seg_by_pol.items():
                            srow = next((s for s in lst if s["seg"] == seg_i), None)
                            if srow is None: continue
                            c = seg_cost(srow)
                            if best_cost is None or c < best_cost:
                                best_cost, best_pol = c, pol
                        if best_pol: schedule[seg_i] = best_pol
                    sim, m, wall, _kused = run_oracle_schedule(ep, schedule, cond)
                    reg = P35.stratified_metrics(sim, obe)
                    emit({"model": "oracle_dynamic_switch", "group": group, "episode": epname, "condition": cond,
                          "policy_key": "oracle_router", "slaV3": m.get("slaV3"), "slaV2": m.get("slaV2"),
                          "composite": m["newDelayMean"] + m["backDelayMean"] + 0.01 * m["backlogPeak"],
                          "newDelayMean": m["newDelayMean"], "newDelayP95": m.get("newDelayP95"), "backDelayMean": m["backDelayMean"],
                          "backDelayP95": m.get("backDelayP95"), "drainMean": m.get("drainMean"), "backlogPeak": m["backlogPeak"],
                          "freshSloMissRate": m.get("freshSloMissRate"), "plr": m.get("plr", 0.0), "goodput": m.get("goodput", 0.0),
                          "backDelivered": m["delivBack"] / max(1, m["genBack"]), "jainBackfill": m.get("jainBackfill"),
                          "regimes": json.dumps(reg), "wall_s": round(wall, 2), "schedule": json.dumps(schedule)})
                    print(f"[oracle] {epname} cond={cond} slaV3={m.get('slaV3', float('nan')):.1f} wall={wall:.1f}s kernel={_kused} {_progress()}", flush=True)
    print("DONE", out_path, flush=True)


if __name__ == "__main__":
    main()