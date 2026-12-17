#!/usr/bin/env python3
"""Phase 5A-TURBO Step 1/2: twin replay of WSL2 testbed schedules + sim2real gap analysis.

Modes:
  --replay (default): for each schedule in testbed/wsl2/schedules/<SCEN>_r<rep>.json
    (SCEN in S1_Ideal/S2_Imperfect_Reconnect/S3_Compound_Chaos, rep 0..2), build a
    temporary canonical episode dir (traffic/outages/capacity/meta) and replay it on
    the Python twin for controllers [fixed_c2, dpp_c2, param_edge_ppo (param_edge_mlp
    via pure-NumPy JSON forward), dpp_buf, fifo]. Results append to
    results/p5b/twin_mirror_results.csv with resume PK (scenario,rep,controller).
    If schedule files are absent, deterministic identical-schema schedules are
    synthesized by generate_schedules() below (Impl-A files, when present at execution
    time, are always preferred and never overwritten).
  --analyze: compare results/p5b/testbed_results.csv (real WSL2 testbed) against the
    twin mirror results -> results/p5b/sim2real_gap_summary.csv + printed pooled stats.

MLP path note: BackfillSchedulingEnv fixes TOTAL_TICKS=6550, which cannot represent
300-tick testbed schedules (20x horizon padding). The MLP therefore runs TwinSim-direct
through MlpAdapterPolicy, which mirrors the env's continuous obs path exactly
(build_dc_context_from_sim + extract_frame_from_views, W=3 stack init-repeat, prev_R =
last executed rb, recompute every 5th allocate call) and drives ParamEdgePolicy.
All other controllers run TwinSim-direct identically.
"""
import argparse
import csv
import json
import os
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "ml" / "env"))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from backfill_twin import TwinSim, ParamEdgePolicy, make_policy  # noqa: E402
from obs_spec import build_dc_context_from_sim, extract_frame_from_views  # noqa: E402
from eval_c2baselines import DppC2Policy  # noqa: E402
from eval_p4diag import DppBufPolicy  # noqa: E402
from eval_p4prep import COND_B  # noqa: E402

SCHEDULE_SCENARIOS = ["S1_Ideal", "S2_Imperfect_Reconnect", "S3_Compound_Chaos"]
CONTROLLERS = ["fixed_c2", "dpp_c2", "param_edge_ppo", "dpp_buf", "fifo"]
MLP_JSON = "models/param_edge_balanced_s101.json"
TWIN_OUT = "results/p5b/twin_mirror_results.csv"
TESTBED_CSV = "results/p5b/testbed_results.csv"
GAP_OUT = "results/p5b/sim2real_gap_summary.csv"
DT = 0.1
C_CAP = 1200.0

# ---------------------------------------------------------------- schedules

def _rng_for(name):
    return np.random.RandomState(zlib.crc32(name.encode()) & 0xFFFFFFFF)


def generate_schedule(scenario, rep):
    """Deterministic identical-schema fallback schedule (used only when Impl-A
    files are absent; never overwrites existing files)."""
    rng = _rng_for(f"{scenario}_r{rep}")
    ticks, n_edges = 300, 8
    cond_b = scenario != "S1_Ideal"
    base_sink = 120.0
    arrivals = rng.poisson(13.75, size=(ticks, n_edges)).astype(int).tolist()
    outages = []
    if scenario == "S2_Imperfect_Reconnect":
        for e, (a, b) in [(1, (80, 95)), (4, (150, 165)), (6, (210, 232))]:
            outages.append({"edge": e, "t_start": a * DT, "t_end": b * DT})
        sink_windows = [{"t_start": 0.0, "t_end": 30.0, "factor": 1.0}]
        buffer_cap = 2000
    elif scenario == "S3_Compound_Chaos":
        for e, (a, b) in [(0, (60, 110)), (2, (90, 140)), (3, (170, 230)), (5, (200, 260)), (7, (120, 180))]:
            outages.append({"edge": e, "t_start": a * DT, "t_end": b * DT})
        sink_windows = [{"t_start": 0.0, "t_end": 10.0, "factor": 1.0},
                        {"t_start": 10.0, "t_end": 16.0, "factor": 0.3},
                        {"t_start": 22.0, "t_end": 26.0, "factor": 0.4},
                        {"t_start": 26.0, "t_end": 30.0, "factor": 1.0}]
        buffer_cap = 2000
    else:
        sink_windows = [{"t_start": 0.0, "t_end": 30.0, "factor": 1.0}]
        buffer_cap = 0
    return {
        "scenario": scenario, "rep": rep, "ticks": ticks, "dt": DT,
        "n_edges": n_edges, "buffer_cap": buffer_cap,
        "arrivals": arrivals, "outages": outages,
        "sink_windows": sink_windows, "condB": bool(cond_b),
        "telemetry_delay_s": 0.3 if cond_b else 0.0,
        "telemetry_loss": 2 if cond_b else 0,
        "base_sink_per_tick": base_sink,
    }


def ensure_schedules(sched_dir):
    """Load Impl-A schedules if present; synthesize missing ones deterministically."""
    sched_dir = Path(sched_dir)
    sched_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for scen in SCHEDULE_SCENARIOS:
        for rep in range(3):
            p = sched_dir / f"{scen}_r{rep}.json"
            if p.exists():
                out[(scen, rep)] = json.loads(p.read_text(encoding="utf-8"))
            else:
                sched = generate_schedule(scen, rep)
                p.write_text(json.dumps(sched), encoding="utf-8")
                out[(scen, rep)] = sched
                print(f"[sched] generated fallback schedule {p} (Impl-A file absent)",
                      flush=True)
    return out


def build_episode_dir(sched, base_dir):
    """Materialize a canonical episode dir (traffic/outages/capacity/meta) in temp."""
    ep = Path(base_dir) / f"{sched['scenario']}_r{sched['rep']}"
    ep.mkdir(parents=True, exist_ok=True)
    ticks, n_edges = int(sched["ticks"]), int(sched["n_edges"])
    arrivals = sched["arrivals"]
    with open(ep / "traffic.csv", "w", newline="", encoding="utf-8") as fh:
        fh.write("tick,edge_id,count,src_minute\n")
        for t in range(ticks):
            row = arrivals[t] if t < len(arrivals) else [0] * n_edges
            for e in range(n_edges):
                c = int(row[e]) if e < len(row) else 0
                if c > 0:
                    fh.write(f"{t},{e},{c},0\n")
    with open(ep / "outages.csv", "w", newline="", encoding="utf-8") as fh:
        fh.write("edge_id,t_start_tick,t_end_tick\n")
        for o in sched.get("outages", []):
            fh.write(f"{int(o['edge'])},{int(round(float(o['t_start']) / DT))},"
                     f"{int(round(float(o['t_end']) / DT))}\n")
    base_sink = float(sched.get("base_sink_per_tick", 120.0))
    windows = sched.get("sink_windows") or [{"t_start": 0.0, "t_end": ticks * DT, "factor": 1.0}]
    with open(ep / "capacity.csv", "w", newline="", encoding="utf-8") as fh:
        fh.write("tick,eff_tokens\n")
        for t in range(ticks):
            sec = t * DT
            factor = 1.0
            for w in windows:
                if float(w["t_start"]) <= sec < float(w["t_end"]):
                    factor = float(w["factor"])
            fh.write(f"{t},{round(base_sink * factor)}\n")
    (ep / "meta.json").write_text(json.dumps({
        "num_edges": n_edges, "ticks": ticks, "dt": DT,
        "scenario": sched["scenario"], "rep": sched["rep"],
    }), encoding="utf-8")
    return ep


# ---------------------------------------------------------------- MLP adapter

_JSON_CACHE = {}


def _numpy_act(json_path, obs):
    """Pure-NumPy float32 forward of an exported JSON (mirrors run_p5a_twin_fast)."""
    if json_path not in _JSON_CACHE:
        doc = json.loads(Path(json_path).read_text(encoding="utf-8"))
        w = doc["weights"]
        _JSON_CACHE[json_path] = tuple(
            np.asarray(w[k], dtype=np.float32) for k in ("W0", "b0", "W1", "b1", "W_out", "b_out"))
    W0, b0, W1, b1, Wo, bo = _JSON_CACHE[json_path]
    obs_f32 = np.asarray(obs, dtype=np.float32)
    h = np.tanh(obs_f32 @ W0.T + b0)
    h = np.tanh(h @ W1.T + b1)
    out = h @ Wo.T + bo
    return np.clip(out, 0.0, 1.0).reshape(-1)[:3].astype(np.float64)


class MlpAdapterPolicy:
    """TwinSim-direct MLP policy mirroring the env continuous obs path exactly:
    every 5th allocate call, build the stacked 55-dim obs from the shadow/live
    views via build_dc_context_from_sim + extract_frame_from_views (W=3 stack,
    init-repeat, prev_R = last executed rb), forward the frozen JSON, set the
    delegate's (rb, beta_occ, beta_age); delegate allocates every tick."""

    def __init__(self, json_path):
        self.key = "param_edge_ppo"
        self._pe = ParamEdgePolicy(0.5, 0.0, 0.0)
        self._json = json_path
        self._counter = 0
        self._prev_rb = 0.0
        self._stack = None

    def allocate(self, now, tokens, views, sink, ctx):
        call = self._counter
        self._counter += 1
        if call % 5 == 0 and views:
            sim = getattr(views[0], "sim", None)
            if sim is not None:
                dc = build_dc_context_from_sim(sim, tokens_now=tokens, prev_R=self._prev_rb)
                frame = extract_frame_from_views(
                    sim.views, float(now), int(tokens), dc,
                    capacity_c=C_CAP, dt=DT, continuous=True, prev_R=self._prev_rb)
                base18 = np.asarray(frame[:18], dtype=np.float32)
                if self._stack is None:
                    self._stack = np.tile(base18, (3, 1))
                else:
                    self._stack[:-1] = self._stack[1:].copy()
                    self._stack[-1] = base18
                obs = np.concatenate([self._stack.reshape(-1),
                                      np.asarray([self._prev_rb], dtype=np.float32)])
                act = _numpy_act(self._json, obs)
                self._prev_rb = float(act[0])
                self._pe.rb = float(act[0])
                self._pe.beta_occ = float(act[1])
                self._pe.beta_age = float(act[2])
        self._pe.allocate(now, tokens, views, sink, ctx)


def make_controller(name):
    if name == "fixed_c2":
        return ParamEdgePolicy(0.2, 0.0, 0.75)
    if name == "dpp_c2":
        return DppC2Policy(0.0, 0.75)
    if name == "param_edge_ppo":
        return MlpAdapterPolicy(MLP_JSON)
    if name == "dpp_buf":
        return DppBufPolicy()
    if name == "fifo":
        return make_policy("fifo")
    raise KeyError(name)


def pillars(m):
    fresh = (float(m["newDelayMean"]) / 0.5 + float(m["newDelayP95"]) / 2.0
             + 25.0 * float(m["freshSloMissRate"]))
    back = (float(m["backDelayMean"]) / 30.0 + float(m["backDelayP95"]) / 60.0
            + float(m["drainMean"]) / 30.0)
    off = 150.0 * float(m["plrOffline"])
    on = 150.0 * float(m["plrOnline"])
    undel = 50.0 * (1.0 - float(m["backDelivered"]))
    sla = float(m["slaV3"])
    total = fresh + back + off + on + undel
    assert abs(total - sla) <= 1e-6 * max(1.0, abs(sla)), (total, sla)
    return sla, fresh, back, off, on, undel


def conservation_err(m):
    """Twin metrics conservation: generated - delivered - queued(left) - dropped.
    Twin metrics leftNew/leftBack count live-map units (incl. in-flight), so the
    identity holds exactly when the twin's own counters are consistent."""
    gen = float(m.get("genNew", 0)) + float(m.get("genBack", 0))
    deliv = float(m.get("delivNew", 0)) + float(m.get("delivBack", 0))
    queued = float(m.get("leftNew", 0)) + float(m.get("leftBack", 0))
    dropped = (float(m.get("droppedNew", 0)) + float(m.get("droppedBack", 0))
               + float(m.get("droppedTTLNew", 0)) + float(m.get("droppedTTLBack", 0)))
    return gen - deliv - queued - dropped


# ---------------------------------------------------------------- replay

def replay(sched_dir, out_csv, limit=None, tmp_root="results/p5b/_ep_tmp"):
    schedules = ensure_schedules(sched_dir)
    keys = sorted(schedules.keys())
    if limit:
        def _hit(k):
            tag = f"{k[0]}_r{k[1]}"
            if tag == limit or limit in tag:
                return True
            if "_r" in limit:  # accept short forms like S2_r0 / S3_r2
                pre, rep = limit.rsplit("_r", 1)
                return k[0].startswith(pre) and str(k[1]) == rep
            return False
        keys = [k for k in keys if _hit(k)]
        if not keys:
            print(f"[replay] no schedules match --limit {limit}", file=sys.stderr)
            return 2
    done = set()
    if os.path.exists(out_csv):
        with open(out_csv, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                done.add((r["scenario"], r["rep"], r["controller"]))
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    new_file = not os.path.exists(out_csv)
    fh = open(out_csv, "a", newline="", encoding="utf-8")
    w = csv.writer(fh)
    if new_file:
        w.writerow(["scenario", "rep", "controller", "sla_v3", "sla_v3_controllable",
                    "fresh_pillar", "back_pillar", "plr_offline_pillar", "plr_online_pillar",
                    "undelivered_pillar", "plr_offline", "plr_online", "new_delay_p95",
                    "conservation_err", "wall_s"])
        fh.flush()
    total = len(keys) * len(CONTROLLERS)
    idx = 0
    for si, (scen, rep) in enumerate(keys):
        sched = schedules[(scen, rep)]
        ep_dir = build_episode_dir(sched, tmp_root)
        kw = dict(COND_B) if sched.get("condB") else {}
        for ctrl in CONTROLLERS:
            idx += 1
            if (scen, str(rep), ctrl) in done:
                continue
            t0 = time.time()
            sim = TwinSim(str(ep_dir), seed=0, **kw)
            m = sim.run_to_end(make_controller(ctrl))
            wall = time.time() - t0
            sla, fresh, back, off, on, undel = pillars(m)
            err = conservation_err(m)
            w.writerow([scen, rep, ctrl, sla, float(m["slaV3Controllable"]),
                        fresh, back, off, on, undel,
                        float(m["plrOffline"]), float(m["plrOnline"]),
                        float(m["newDelayP95"]), err, round(wall, 3)])
            fh.flush()
            print(f"[replay] {idx}/{total} {scen} r{rep} {ctrl} sla={sla:.2f} "
                  f"cons_err={err:.0f} wall={wall:.1f}s", flush=True)
    fh.close()
    print(f"[replay] DONE -> {out_csv}")
    return 0


# ---------------------------------------------------------------- analyze

CTRL_ALIAS = {"param_edge_ppo": "param_edge_mlp", "dpp_buf": "dpp_buf_fixed",
              "lyapunov_dpp_buf": "dpp_buf_fixed"}


def _norm_ctrl(c):
    return CTRL_ALIAS.get(c, c)


def _load_results(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            scen = r.get("scenario", "")
            rep = str(r.get("rep", "")).strip()
            ctrl = _norm_ctrl((r.get("controller") or r.get("ctrl") or "").strip())
            out[(scen, rep, ctrl)] = r
    return out


def _sla_of(row):
    for c in ("sla_v3", "slaV3", "sla_v3_controllable"):
        if row.get(c) not in (None, ""):
            return float(row[c])
    return float("nan")


def analyze(testbed_csv=TESTBED_CSV, twin_csv=TWIN_OUT, out_csv=GAP_OUT):
    if not os.path.exists(testbed_csv):
        print(f"[analyze] testbed results not found: {testbed_csv} — skipping "
              f"(primary: produce the WSL2 testbed CSV first)", flush=True)
        return 0
    if not os.path.exists(twin_csv):
        print(f"[analyze] twin mirror results not found: {twin_csv} — run --replay first",
              flush=True)
        return 2
    real = _load_results(testbed_csv)
    twin = _load_results(twin_csv)
    keys = sorted(set(real) & set(twin))
    if not keys:
        print("[analyze] no matched (scenario,rep,controller) rows", file=sys.stderr)
        return 2

    # Per (scenario, controller) means + pooled pairs.
    agg = defaultdict(lambda: {"real": [], "twin": []})
    pairs = []  # (scen, rep, ctrl, real, twin)
    for k in keys:
        rv, tv = _sla_of(real[k]), _sla_of(twin[k])
        if not (np.isfinite(rv) and np.isfinite(tv)):
            continue
        agg[(k[0], k[2])]["real"].append(rv)
        agg[(k[0], k[2])]["twin"].append(tv)
        pairs.append((k[0], k[1], k[2], rv, tv))

    rows = []
    for (scen, ctrl) in sorted(agg):
        d = agg[(scen, ctrl)]
        rm = sum(d["real"]) / len(d["real"])
        tm = sum(d["twin"]) / len(d["twin"])
        rows.append({
            "scenario": scen, "controller": ctrl,
            "real_sla_mean": rm, "twin_sla_mean": tm,
            "abs_diff": rm - tm,
            "pct_diff": (rm - tm) / tm * 100.0 if tm != 0 else float("nan"),
            "real_fresh_mean": np.nanmean([_f2(real[k], ("freshPillar", "fresh_pillar"))
                                           for k in keys if k[0] == scen and k[2] == ctrl]),
            "twin_fresh_mean": np.nanmean([_f2(twin[k], ("freshPillar", "fresh_pillar"))
                                           for k in keys if k[0] == scen and k[2] == ctrl]),
            "real_plr_on_mean": np.nanmean([_f2(real[k], ("plrOnline", "plr_online"))
                                            for k in keys if k[0] == scen and k[2] == ctrl]),
            "twin_plr_on_mean": np.nanmean([_f2(twin[k], ("plrOnline", "plr_online"))
                                            for k in keys if k[0] == scen and k[2] == ctrl]),
            "real_new_p95_mean": np.nanmean([_f2(real[k], ("newDelayP95", "new_delay_p95"))
                                             for k in keys if k[0] == scen and k[2] == ctrl]),
            "twin_new_p95_mean": np.nanmean([_f2(twin[k], ("newDelayP95", "new_delay_p95"))
                                             for k in keys if k[0] == scen and k[2] == ctrl]),
            "n": len(d["real"]),
        })
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    from scipy import stats as _st
    rv = np.array([p[3] for p in pairs]); tv = np.array([p[4] for p in pairs])
    diffs = rv - tv
    pcts = np.abs(diffs) / np.abs(tv) * 100.0
    r_pear = float(np.corrcoef(rv, tv)[0, 1])
    rho_spear = float(_st.spearmanr(rv, tv).statistic)
    tau_kend = float(_st.kendalltau(rv, tv).statistic)
    agree, pair_rhos, tot_g = 0, [], 0
    by_group = defaultdict(list)
    for (scen, rep, ctrl, a, b) in pairs:
        by_group[(scen, rep)].append((ctrl, a, b))
    for _g, items in by_group.items():
        if len(items) < 2:
            continue
        tot_g += 1
        if min(items, key=lambda x: x[1])[0] == min(items, key=lambda x: x[2])[0]:
            agree += 1
        pair_rhos.append(float(_st.spearmanr([x[1] for x in items], [x[2] for x in items]).statistic))
    # Conservation: twin from our mirror CSV; real from testbed conservation_err if present.
    def _cons(d, k):
        v = d[k].get("conservation_err")
        return float(v) if v not in (None, "") else float("nan")
    cons_r = [_cons(real, k) for k in keys]
    cons_t = [_cons(twin, k) for k in keys]
    print(f"n_matched={len(pairs)} mean_signed_diff={diffs.mean():.4f} "
          f"mean_abs_pct={np.nanmean(pcts):.4f} max_abs_pct={np.nanmax(pcts):.4f}")
    print(f"pearson_r={r_pear:.6f} spearman_rho={rho_spear:.6f} kendall_tau={tau_kend:.6f}")
    print(f"argmin_agreement={agree}/{tot_g} ({agree/tot_g*100 if tot_g else float('nan'):.1f}%) "
          f"mean_pairwise_spearman={np.nanmean(pair_rhos) if pair_rhos else float('nan'):.6f}")
    print(f"conservation |err|>0.5: real={sum(1 for x in cons_r if abs(x) > 0.5) if cons_r else 'n/a'} "
          f"twin={sum(1 for x in cons_t if abs(x) > 0.5)}")
    # Latency passthrough (aggregated per controller from whatever lat_* cols exist).
    present = sorted({c for k in keys for c in real[k] if c.startswith("lat_")})
    if present:
        print("latency (real testbed, per-controller means):")
        for ctrl in sorted({k[2] for k in keys}):
            cells = []
            for c in present:
                vals = [_f2(real[k], (c,)) for k in keys if k[2] == ctrl]
                vals = [v for v in vals if np.isfinite(v)]
                cells.append(f"{c}={sum(vals)/len(vals):.1f}" if vals else f"{c}=n/a")
            print(f"  {ctrl}: " + " ".join(cells))
    else:
        print("latency: no lat_* columns in testbed CSV (passthrough n/a)")
    print(f"wrote {out_csv}")
    return 0


def _f2(row, cols):
    for c in cols:
        v = row.get(c)
        if v not in (None, ""):
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    return float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase 5B twin mirror replay + sim2real gap analysis")
    ap.add_argument("--replay", action="store_true", help="twin replay (default)")
    ap.add_argument("--analyze", action="store_true", help="gap analysis vs testbed CSV")
    ap.add_argument("--schedules-dir", default="testbed/wsl2/schedules")
    ap.add_argument("--limit-schedules", default=None,
                    help="only schedules whose '<SCEN>_r<rep>' contains this substring")
    ap.add_argument("--twin-out", default=TWIN_OUT)
    ap.add_argument("--testbed-csv", default=TESTBED_CSV)
    ap.add_argument("--gap-out", default=GAP_OUT)
    args = ap.parse_args(argv)
    if args.analyze:
        return analyze(args.testbed_csv, args.twin_out, args.gap_out)
    return replay(args.schedules_dir, args.twin_out, limit=args.limit_schedules)


if __name__ == "__main__":
    sys.exit(main())