"""Phase 4-Prep Go/No-Go evaluation (primary-owned, sequential): 6 statics + adaptive +
Lyapunov DPP + tuned heuristic + segment oracle on Validation only (val_N6/val_N32 x derated/faulty).

Conditions: A=ideal/infinite/no-stall (canonical), B=imperfect (delay 3 ticks=300ms, loss 2%,
grant delay 1 tick, blind shadow) + finite buffer 2000 + coupled stall.
Regimes per tick: Normal / ReconnectStorm (any true reconnect within 5s) / DCBrownout
(eff_tokens<60 that tick -> incl. coupled-stall ticks) / Compound.
Incremental CSV: rows flushed per run; resume skips completed (model,episode,condition) keys.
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
from backfill_twin import TwinSim, make_policy, ContinuousRatePolicy, drain_oldest_global  # noqa: E402

TRACES = ROOT / "data" / "traces"
OUT = ROOT / "results" / "rl"
GROUPS = ["v35_val_N6_derated", "v35_val_N6_faulty", "v35_val_N32_derated", "v35_val_N32_faulty"]
COND_B = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3, telemetry_loss_pct=2,
              grant_delay_ticks=1, edge_buffer_capacity=2000, coupled_stall=True)


class ProportionalPolicy:
    """Reserve-then-new with backfill quota = frac * current tokens (half-up), remainder new."""
    def __init__(self, key, frac):
        self.key = key; self.frac = frac
    def allocate(self, now, tokens, views, sink, ctx):
        tok = int(tokens)
        q = min(int(np.floor(self.frac * tok + 0.5)), tok) if tok > 0 else 0
        gb = drain_oldest_global(views, sink, q, "BACK")
        rem = tok - gb
        if rem > 0:
            drain_oldest_global(views, sink, rem, "NEW")


class LyapunovDPPPolicy:
    """Lyapunov drift-plus-penalty proportional controller (observed state only).

    At each tick: pressure_back = sumObsQb/C + log1p(maxObsAgeQb), pressure_new likewise.
    Desired backfill share s* = clip(p_back/(p_back+p_new+eps), 0.05, 1.0); apply
    reserve-then-new with quota = round_half_up(s* * tokens). O(1) amortized per edge scan.
    """
    key = "lyapunov_dpp"
    def allocate(self, now, tokens, views, sink, ctx):
        tok = int(tokens)
        if tok <= 0:
            return
        sqn = sqb = 0; age_n = age_b = 0.0
        for v in views:
            if not v.connected():
                continue
            sqn += v.newCount(); sqb += v.backCount()
            tn = v.newHeadGenTime(); tb = v.backHeadGenTime()
            if tn is not None: age_n = max(age_n, now - tn)
            if tb is not None: age_b = max(age_b, now - tb)
        C = 1200.0
        p_new = sqn / C + np.log1p(age_n)
        p_back = sqb / C + np.log1p(age_b)
        s = float(np.clip(p_back / (p_back + p_new + 1e-9), 0.05, 1.0)) if (p_back + p_new) > 0 else 0.05
        q = min(int(np.floor(s * tok + 0.5)), tok)
        gb = drain_oldest_global(views, sink, q, "BACK")
        rem = tok - gb
        if rem > 0:
            drain_oldest_global(views, sink, rem, "NEW")


class TunedHeuristicPolicy:
    """Rule-based adaptive policy with grid-tuned thresholds (rhoHat, oldest-back-age)."""
    key = "tuned_heuristic"
    def __init__(self, rho_lo=0.7, rho_hi=0.95, back_age_hi=45.0):
        self.rho_lo = rho_lo; self.rho_hi = rho_hi; self.back_age_hi = back_age_hi
        self._prop = {}
    def _quota(self, frac, tok):
        return min(int(np.floor(frac * tok + 0.5)), tok)
    def allocate(self, now, tokens, views, sink, ctx):
        tok = int(tokens)
        if tok <= 0:
            return
        w1 = max(1, int(round(1.0 / ctx["dt"])))
        arr = sum(v.recentArrivalsNew(w1) + v.recentArrivalsBack(w1) for v in views)
        rho_hat = arr / max(1.0, w1 * tok)
        oldest_back = 0.0; tot_back = 0
        for v in views:
            if v.connected():
                tot_back += v.backCount()
                tb = v.backHeadGenTime()
                if tb is not None: oldest_back = max(oldest_back, now - tb)
        if tot_back == 0:
            drain_oldest_global(views, sink, tok, "BOTH"); return
        if oldest_back > self.back_age_hi:
            drain_oldest_global(views, sink, tok, "BOTH"); return
        if rho_hat >= self.rho_hi:
            frac = 0.25
        elif rho_hat >= self.rho_lo:
            frac = 0.50
        else:
            frac = 0.75
        q = self._quota(frac, tok)
        gb = drain_oldest_global(views, sink, q, "BACK")
        rem = tok - gb
        if rem > 0:
            drain_oldest_global(views, sink, rem, "NEW")


def make_twin_policy(key):
    if key == "lyapunov_dpp":
        return LyapunovDPPPolicy()
    if key.startswith("tuned:"):
        _, rl, rh, ba = key.split(":")
        return TunedHeuristicPolicy(float(rl), float(rh), float(ba))
    return make_policy(key)


def regime_of_tick(sim, t, tick_idx, reconnect_times):
    brown = False
    toks = sim.tokens_for_tick(tick_idx) if hasattr(sim, "tokens_for_tick") else 120
    if toks < 60:
        brown = True
    storm = any(0.0 <= t - rt <= 5.0 for rt in reconnect_times)
    if storm and brown: return "compound"
    if storm: return "reconnect_storm"
    if brown: return "dc_brownout"
    return "normal"


def stratified_metrics(sim, outages):
    iv_lists = outages.values() if isinstance(outages, dict) else outages
    reconnect_times = sorted(b for ivs in iv_lists for (_a, b) in ivs)
    # tick index from time: tick k at 0.001 + k*0.1
    def tick_of(t):
        return max(0, int(round((t - 0.001) / 0.1)))
    agg = {}
    for (t, delay, is_new) in sim.recent_deliveries:
        reg = regime_of_tick(sim, t, tick_of(t), reconnect_times)
        a = agg.setdefault(reg, {"new": [], "back": [], "backlog_sum": 0.0, "ticks": set()})
        a["new" if is_new else "back"].append(delay)
    for (t, bn, bb) in sim.tick_backlog:
        reg = regime_of_tick(sim, t, tick_of(t), reconnect_times)
        a = agg.setdefault(reg, {"new": [], "back": [], "backlog_sum": 0.0, "ticks": set()})
        a["backlog_sum"] += bn + bb; a["ticks"].add(t)
    out = {}
    for reg, a in agg.items():
        out[reg] = {
            "new_mean": float(np.mean(a["new"])) if a["new"] else 0.0,
            "back_mean": float(np.mean(a["back"])) if a["back"] else 0.0,
            "new_n": len(a["new"]), "back_n": len(a["back"]),
            "mean_backlog": a["backlog_sum"] / max(1, len(a["ticks"])),
            "ticks": len(a["ticks"]),
        }
    return out


def run_one(ep_dir, policy_key, condition):
    # TwinSim canonical loading reads capacity.csv when present (TRACE tokens)
    if condition == "B":
        sim = TwinSim(ep_dir, **COND_B)
    else:
        sim = TwinSim(ep_dir)
    pol = make_twin_policy(policy_key)
    t0 = time.time()
    m = sim.run_to_end(pol)
    wall = time.time() - t0
    return sim, m, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["tune", "evaluate"], required=True)
    ap.add_argument("--out", default=str(OUT / "v35_gonogo.csv"))
    args = ap.parse_args()
    out_path = Path(args.out)
    done = set()
    if out_path.exists():
        with open(out_path, newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["model"], r["episode"], r["condition"]))
    fields = None
    def emit(row):
        nonlocal fields
        if fields is None:
            fields = list(row.keys())
            write_header = not out_path.exists()
            f = open(out_path, "w", newline=""); w = csv.DictWriter(f, fieldnames=fields)
            if write_header: w.writeheader()
        else:
            f = open(out_path, "a", newline=""); w = csv.DictWriter(f, fieldnames=fields)
        w.writerow({k: row.get(k, "") for k in fields}); f.close()

    statics = ["newfirst", "rl_25", "rl_50", "rl_75", "fifo", "drr", "bufaware"]

    if args.phase == "tune":
        # Grid search on val_N6 derated (condition A) subset: 8 configs x 20 eps
        configs = []
        for rl_ in (0.5, 0.7):
            for rh in (0.9, 1.05):
                for ba in (30.0, 60.0):
                    configs.append(f"tuned:{rl_}:{rh}:{ba}")
        eps = sorted(str(p) for p in (TRACES / "v35_val_N6_derated").glob("ep*") if p.is_dir())
        scores = {}
        for cfg in configs:
            comps = []
            for ep in eps:
                key = (cfg, "v35_val_N6_derated/" + Path(ep).name, "A-tune")
                if key in done: continue
                sim, m, wall = run_one(ep, cfg, "A")
                comp = m.get("slaV2", m["newDelayMean"] + m["backDelayMean"] + 0.01 * m["backlogPeak"])  # Phase 4-Unlock: tune under SLA v2
                comps.append(comp)
                emit({"model": cfg, "group": "v35_val_N6_derated", "episode": key[1], "condition": "A-tune",
                      "composite": comp, "newDelayMean": m["newDelayMean"], "backDelayMean": m["backDelayMean"],
                      "backlogPeak": m["backlogPeak"], "slaV3": m.get("slaV3", 0.0),
                      "freshSloMissRate": m.get("freshSloMissRate", 0.0), "wall_s": round(wall, 2)})
                print(f"[tune] {cfg} {Path(ep).name} comp={comp:.1f}", flush=True)
            scores[cfg] = float(np.mean(comps)) if comps else float("inf")
            print(f"[tune] {cfg} mean_comp={scores[cfg]:.2f}", flush=True)
        best = min(scores, key=scores.get)
        print("BEST_TUNED_CONFIG", best, scores[best], flush=True)
        Path(OUT / "tuned_best_config.txt").write_text(best + "\n")
        return

    # evaluate phase: best tuned config name from file (model label tuned_heuristic)
    best_cfg = (OUT / "tuned_best_config.txt").read_text().strip() if (OUT / "tuned_best_config.txt").exists() else "tuned:0.7:0.95:45.0"
    models = statics + ["adaptive", "lyapunov_dpp", best_cfg]
    seg_store = {}
    for group in GROUPS:
        for ep in sorted(str(p) for p in (TRACES / group).glob("ep*") if p.is_dir()):
            epname = group + "/" + Path(ep).name
            # outages for regime tagging
            import json as _json
            # parse outages.csv quickly
            oc = []
            with open(Path(ep) / "outages.csv", newline="") as f:
                for r in csv.DictReader(f):
                    oc.append((int(r["t_start_tick"]) * 0.1, int(r["t_end_tick"]) * 0.1))
            outages_by_edge = {}
            for a, b in oc:
                pass
            # rebuild per-edge from file properly
            outages_by_edge = {}
            with open(Path(ep) / "outages.csv", newline="") as f:
                for r in csv.DictReader(f):
                    outages_by_edge.setdefault(int(r["edge_id"]), []).append((int(r["t_start_tick"]) * 0.1, int(r["t_end_tick"]) * 0.1))
            for cond in ("A", "B"):
                for polkey in models:
                    key = (polkey, epname, cond)
                    label = "tuned_heuristic" if polkey.startswith("tuned:") else polkey
                    if (label, epname, cond) in done or key in done:
                        continue
                    sim, m, wall = run_one(ep, polkey, cond)
                    reg = stratified_metrics(sim, outages_by_edge)
                    comp = m["newDelayMean"] + m["backDelayMean"] + 0.01 * m["backlogPeak"]
                    row = {"model": label, "group": group, "episode": epname, "condition": cond,
                           "policy_key": polkey, "composite": comp, "wall_s": round(wall, 2),
                           **{k: m[k] for k in ["genNew","genBack","delivNew","delivBack","leftNew","leftBack",
                                "newDelayMean","newDelayP95","backDelayMean","backDelayP95","backlogPeak",
                                "drainMean","jainBackfill","outages"] if k in m},
                           "droppedNew": m.get("droppedNew", 0), "droppedBack": m.get("droppedBack", 0),
                           "plr": m.get("plr", 0.0), "goodput": m.get("goodput", 0.0),
                           "slaV2": m.get("slaV2", 0.0), "slaV3": m.get("slaV3", 0.0),
                           "freshSloMissRate": m.get("freshSloMissRate", 0.0), "backDelivered": m.get("backDelivered", 0.0),
                           "regimes": json.dumps(reg)}
                    emit(row)
                    print(f"[eval] {label} {epname} cond={cond} comp={comp:.1f} wall={wall:.1f}s", flush=True)
                    if polkey in statics and cond == "A":
                        seg_store.setdefault((group, epname), {})[polkey] = sim.segment_stats(60.0)
    # Segment oracle (condition A statics only; from seg_store + overall metrics of statics in CSV)
    print("[oracle] computing segment-mixed oracle from condition-A static segment stats...", flush=True)
    # Recompute per-episode oracle composite from segment stats (delay means + peak)
    for (group, epname), by_pol in seg_store.items():
        segs = {}
        for pol, seglist in by_pol.items():
            for s in seglist:
                segs.setdefault(s["seg"], {})[pol] = s
        tn = tb = 0; sn = sb = 0.0; peak = 0
        for k, per_pol in segs.items():
            bp = min(per_pol.items(), key=lambda kv: kv[1]["new_mean"] + kv[1]["back_mean"] + 0.01 * kv[1]["backlog_end"])[0]
            s = per_pol[bp]
            sn += s["new_mean"] * s["new_n"]; tn += s["new_n"]
            sb += s["back_mean"] * s["back_n"]; tb += s["back_n"]
            peak = max(peak, s["backlog_end"])
        onm = sn / tn if tn else 0.0; obm = sb / tb if tb else 0.0
        comp = onm + obm + 0.01 * peak
        key = ("oracle_segment_mixed60s", epname, "A")
        if key not in done:
            emit({"model": "oracle_segment_mixed60s", "group": group, "episode": epname, "condition": "A",
                  "policy_key": "oracle", "composite": comp, "newDelayMean": onm, "backDelayMean": obm,
                  "backlogPeak": peak, "wall_s": 0})
    print("DONE", out_path, flush=True)


if __name__ == "__main__":
    main()