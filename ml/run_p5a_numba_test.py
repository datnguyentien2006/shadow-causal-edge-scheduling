"""Phase 5A Path-2 hybrid evaluator: Numba twin replicates the Java Step-1
test matrix for the heavy splits (N64/N100) plus sweeps 2a/2b, producing the
SAME 52-column schema as results/p5a/test_results.csv plus a trailing
'engine' column (numba_verified_twin).  Default output:
results/p5a/test_results_numba.csv (append-only; PK = split, condition,
episode_id, controller, seed, variant, engine).

Modes (exactly one):
  --matrix heavy [--include-dominated]
      Splits v35_test_N64_{derated,faulty} + v35_test_N100_{derated,faulty}
      x conds A/B.  Controllers: param_edge_mlp seeds 101-505 (SB3
      best_model via BackfillSchedulingEnv, eval_sweep rollout logic),
      fixed_c2 = TwinSim ParamEdgePolicy(0.2, 0, 0.75),
      dpp_c2 = eval_c2baselines.DppC2Policy(0.0, 0.75),
      dpp_buf_fixed = eval_p4diag.DppBufPolicy(),
      dpp = eval_p4prep.LyapunovDPPPolicy(),
      tuned_v3 = eval_p4prep.make_twin_policy(<best v3 cfg>) mirroring
      eval_p4diag (results/rl/tuned_best_config_v3.txt, else
      tuned:0.5:1.05:30.0), fifo/rl_25/rl_75 = backfill_twin.make_policy.
      --include-dominated adds newfirst/drr/rl_50 (trimmed by default).
  --sweep {2a,2b}
      v35_test_N6_{derated,faulty}, core set {mlp x5, dpp_c2, fixed_c2,
      dpp_buf_fixed, fifo, rl_25}.  2a variants mirror the Java orchestrator
      (base deduped; delay{0,100,500}ms, loss{0,5}%, lag{30,50}%);
      2b buffer {500,1000,2000,4000,0}.  TwinSim/env kwargs per variant:
      COND_B (eval_p4prep) with telemetry_delay_ticks / telemetry_loss_pct /
      switch_lag_pct+switch_lag_ticks / edge_buffer_capacity overrides
      (both TwinSim and BackfillSchedulingEnv accept switch-lag kwargs).
  --spotcheck
      ONLY mlp(seed101)/dpp_c2/fixed_c2/dpp_buf_fixed on N64+N100
      eps000-003 derated+faulty condB, plus mlp condA.  Writes the SEPARATE
      results/p5a/spotcheck_numba.csv (variant='spotcheck'; never pollutes
      the main numba CSV) and prints per-row sla diff vs Java rows in
      test_results.csv when present.

Execution: ProcessPoolExecutor workers (default W=4, --workers override)
run independent rollouts; the parent is the single writer (flush+fsync per
row, PK dedup).  Baselines use TwinSim.run_to_end directly (act_* columns
empty); mlp uses env rollouts with act-by-regime recorded like eval_sweep.
Pillars/regime_at/stratified logic copied from eval_sweep/eval_p4prep
(cited inline).  Stall watchdog: 300s without a new row -> flush/fsync,
print failures, os._exit(3).
"""
import argparse
import concurrent.futures
import csv
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "ml" / "env"))

import eval_p4prep as P35  # noqa: E402  (COND_B, LyapunovDPPPolicy, TunedHeuristicPolicy, stratified_metrics, make_twin_policy)
from backfill_twin import TwinSim, ParamEdgePolicy, make_policy  # noqa: E402
from gym_env import BackfillSchedulingEnv  # noqa: E402

TRACES = ROOT / "data" / "traces"
OUT = ROOT / "results" / "rl"
P5A = ROOT / "results" / "p5a"
ENGINE = "numba_verified_twin"
COND_B = dict(P35.COND_B)
REGIMES = ["normal", "reconnect_storm", "dc_brownout", "compound"]
_BASE_FIELDS = ["split", "condition", "episode_id", "controller", "seed",
                "slaV3", "freshPillar", "backPillar", "plrOfflinePillar",
                "plrOnlinePillar", "undeliveredPillar", "slaV3Controllable",
                "freshSloMissRate", "newDelayMean", "newDelayP95",
                "backDelayMean", "backDelayP95", "drainMean", "plr",
                "plrOffline", "plrOnline", "goodput", "backDelivered",
                "backlogPeak", "generated", "delivered", "queued", "inFlight",
                "dropped", "conservation_err", "wall_s", "variant"]
_TICK_FIELDS = ([f"ticks_{r}" for r in REGIMES]
                + [f"backlog_mean_{r}" for r in REGIMES]
                + [f"act_{a}_mean_{r}" for a in ("rb", "bo", "ba") for r in REGIMES])
HEAVY_SPLITS = ["v35_test_N64_derated", "v35_test_N64_faulty",
                "v35_test_N100_derated", "v35_test_N100_faulty"]
N6_SPLITS = ["v35_test_N6_derated", "v35_test_N6_faulty"]
BASELINE_LABELS = ["fixed_c2", "dpp_c2", "dpp_buf_fixed", "dpp", "tuned_v3",
                   "fifo", "rl_25", "rl_75"]
WEAK_LABELS = ["newfirst", "drr", "rl_50"]
SWEEP_BASELINES = ["dpp_c2", "fixed_c2", "dpp_buf_fixed", "fifo", "rl_25"]
_MODEL_CACHE = {}
_TUNED_CFG = [None]


def _output_fields():
    """52-col Java schema (read live from test_results.csv when present,
    else the frozen fallback list) plus trailing 'engine'."""
    p = P5A / "test_results.csv"
    if p.exists():
        with open(p, newline="") as f:
            header = list(csv.DictReader(f).fieldnames or [])
        if header:
            return header + ["engine"]
    return _BASE_FIELDS + _TICK_FIELDS + ["engine"]


# --- copied from eval_sweep.py (regime_at / pillars), cited semantics -------
def regime_at(sim, t):
    tick = max(0, int(round((t - 0.001) / 0.1)))
    try:
        toks = sim.tokens_for_tick(tick)
    except Exception:
        toks = 120
    brown = toks < 60
    storm = False
    for e in sim.edges:
        lu = e.get("last_up_time", float("nan"))
        if lu == lu and 0.0 <= t - lu <= 5.0 and len(e["back_q"]) > 0:
            storm = True
            break
    if storm and brown:
        return "compound"
    if storm:
        return "reconnect_storm"
    if brown:
        return "dc_brownout"
    return "normal"


def pillars(m):
    back_del = m["delivBack"] / max(1, m["genBack"])
    fresh = m["newDelayMean"] / 0.5 + m.get("newDelayP95", 0.0) / 2.0 + 25.0 * m.get("freshSloMissRate", 0.0)
    back = m["backDelayMean"] / 30.0 + m.get("backDelayP95", 0.0) / 60.0 + m.get("drainMean", 0.0) / 30.0
    return {
        "freshPillar": fresh, "backPillar": back,
        "plrOfflinePillar": 150.0 * m.get("plrOffline", 0.0),
        "plrOnlinePillar": 150.0 * m.get("plrOnline", 0.0),
        "undeliveredPillar": 50.0 * (1.0 - back_del),
        "backDelivered": back_del,
    }


def _outages(ep_dir):
    """Copied from eval_sweep: per-edge outage intervals (seconds)."""
    obe = {}
    with open(Path(ep_dir) / "outages.csv", newline="") as f:
        for r in csv.DictReader(f):
            obe.setdefault(int(r["edge_id"]), []).append(
                (int(r["t_start_tick"]) * 0.1, int(r["t_end_tick"]) * 0.1))
    return obe


def _best_tuned_v3_cfg():
    """Mirror eval_p4diag: best v3 config string from disk, else default."""
    if _TUNED_CFG[0] is None:
        p = OUT / "tuned_best_config_v3.txt"
        _TUNED_CFG[0] = p.read_text().strip() if p.exists() else "tuned:0.5:1.05:30.0"
    return _TUNED_CFG[0]


def _baseline_policy(label):
    if label == "fixed_c2":
        return ParamEdgePolicy(0.2, 0.0, 0.75)
    if label == "dpp_c2":
        from eval_c2baselines import DppC2Policy
        return DppC2Policy(0.0, 0.75)
    if label == "dpp_buf_fixed":
        import eval_p4diag as _diag
        return _diag.DppBufPolicy()
    if label == "dpp":
        return P35.LyapunovDPPPolicy()
    if label == "tuned_v3":
        return P35.make_twin_policy(_best_tuned_v3_cfg())
    if label in ("fifo", "rl_25", "rl_75", "newfirst", "drr", "rl_50"):
        return make_policy(label)
    raise KeyError(label)


def _load_model(seed):
    if seed not in _MODEL_CACHE:
        from stable_baselines3 import PPO
        run_dir = OUT / f"param_edge_balanced_s{seed}"
        _MODEL_CACHE[seed] = PPO.load(str(run_dir / "best_model"), device="cpu")
    return _MODEL_CACHE[seed]


def _base_row(job, m, pil, wall_s, regm, act_by_regime=None):
    gen_new = float(m.get("genNew", 0) or 0)
    gen_back = float(m.get("genBack", 0) or 0)
    deliv_new = float(m.get("delivNew", 0) or 0)
    deliv_back = float(m.get("delivBack", 0) or 0)
    generated = gen_new + gen_back
    delivered = deliv_new + deliv_back
    dropped = float((m.get("droppedNew", 0) or 0) + (m.get("droppedTTLNew", 0) or 0)
                    + (m.get("droppedBack", 0) or 0) + (m.get("droppedTTLBack", 0) or 0))
    if m.get("leftNew") is not None and m.get("leftBack") is not None:
        queued = float(m["leftNew"]) + float(m["leftBack"])
    else:
        queued = float("nan")
    in_flight = generated - delivered - dropped - queued
    nan = float("nan")
    row = {
        "split": job["split"], "condition": job["condition"],
        "episode_id": job["episode_id"], "controller": job["controller"],
        "seed": job["seed_label"], "variant": job.get("variant") or "",
        "engine": ENGINE, "wall_s": float(wall_s),
        "slaV3": m.get("slaV3", nan), "slaV3Controllable": m.get("slaV3Controllable", nan),
        "freshPillar": pil["freshPillar"], "backPillar": pil["backPillar"],
        "plrOfflinePillar": pil["plrOfflinePillar"],
        "plrOnlinePillar": pil["plrOnlinePillar"],
        "undeliveredPillar": pil["undeliveredPillar"],
        "freshSloMissRate": m.get("freshSloMissRate", nan),
        "newDelayMean": m.get("newDelayMean", nan), "newDelayP95": m.get("newDelayP95", nan),
        "backDelayMean": m.get("backDelayMean", nan), "backDelayP95": m.get("backDelayP95", nan),
        "drainMean": m.get("drainMean", nan),
        "plr": m.get("plr", (dropped / generated) if generated else 0.0),
        "plrOffline": m.get("plrOffline", 0.0), "plrOnline": m.get("plrOnline", 0.0),
        "goodput": m.get("goodput", (delivered / generated) if generated else 0.0),
        "backDelivered": pil["backDelivered"],
        "backlogPeak": m.get("backlogPeak", nan),
        "generated": generated, "delivered": delivered, "queued": queued,
        "inFlight": in_flight, "dropped": dropped,
        "conservation_err": generated - (delivered + queued + in_flight + dropped),
    }
    for r in REGIMES:
        reg = (regm or {}).get(r, {})
        row[f"ticks_{r}"] = int(reg.get("ticks", 0))
        row[f"backlog_mean_{r}"] = reg.get("mean_backlog", nan)
        for a in ("rb", "bo", "ba"):
            if act_by_regime is None:
                row[f"act_{a}_mean_{r}"] = ""
            else:
                # act_by_regime: {regime: [mean_rb, mean_bo, mean_ba]} (eval_sweep means)
                vals = act_by_regime.get(r)
                _ai = ("rb", "bo", "ba").index(a)
                row[f"act_{a}_mean_{r}"] = float(vals[_ai]) if vals else nan
    return row


def _run_twin(job):
    sim = TwinSim(job["ep_dir"], **job["kw"])
    t0 = time.time()
    m = sim.run_to_end(_baseline_policy(job["controller"]))
    wall = time.time() - t0
    regm = P35.stratified_metrics(sim, _outages(job["ep_dir"]))
    return _base_row(job, m, pillars(m), wall, regm, act_by_regime=None)


def _run_mlp(job):
    """eval_sweep env rollout logic: macro_k=5, balanced profile, seed=0,
    deterministic predict, act_by_regime via regime_at before each step."""
    model = _load_model(int(job["seed_label"]))
    env = BackfillSchedulingEnv(episode_dir=job["ep_dir"], mode="param_edge",
                                macro_k=5, profile="balanced", ablation=None,
                                **job["kw"])
    t0 = time.time()
    obs, _ = env.reset(seed=0)
    done = False
    act_by_regime = defaultdict(list)
    while not done:
        reg = regime_at(env.sim, env.sim.now)
        act, _ = model.predict(obs, deterministic=True)
        arr = np.asarray(act).reshape(-1)
        act_by_regime[reg].append(([float(x) for x in arr[:3]] + [0.0, 0.0, 0.0])[:3])
        obs, _r, term, trunc, _i = env.step(act)
        done = term or trunc
    sim = env.sim
    try:
        if getattr(sim, "_kernel_active", False) and hasattr(sim, "_kernel_finish_sync"):
            sim._kernel_finish_sync()
    except Exception:
        pass
    wall = time.time() - t0
    m = sim.metrics()
    regm = P35.stratified_metrics(sim, _outages(job["ep_dir"]))
    act_means = {k: [float(np.mean([x[i] for x in v])) for i in range(3)]
                 for k, v in act_by_regime.items()}
    row = _base_row(job, m, pillars(m), wall, regm, act_by_regime=act_means)
    row["_engine_path"] = getattr(env, "engine_path", "?")
    return row


def _run_one_job(job):
    try:
        if job["controller"] == "param_edge_mlp":
            return {"row": _run_mlp(job)}
        return {"row": _run_twin(job)}
    except Exception as exc:
        return {"fail": f"{type(exc).__name__}: {exc}"}


def _ep_dirs(split, limit_eps):
    eps = sorted(str(p) for p in (TRACES / split).glob("ep*") if p.is_dir())
    return eps[:int(limit_eps)] if limit_eps is not None else eps


def _make_job(split, ep_dir, condition, controller, seed_label, variant, kw):
    return {"split": split, "condition": condition,
            "episode_id": f"{split}/{Path(ep_dir).name}", "ep_dir": ep_dir,
            "controller": controller, "seed_label": str(seed_label),
            "variant": variant or "", "kw": dict(kw)}


def _cond_kw(condition):
    return dict(COND_B) if condition == "B" else {}


def build_matrix_jobs(seeds_mlp, include_dominated, limit_eps):
    baselines = list(BASELINE_LABELS) + (list(WEAK_LABELS) if include_dominated else [])
    jobs = []
    for split in HEAVY_SPLITS:
        for ep in _ep_dirs(split, limit_eps):
            for cond in ("A", "B"):
                kw = _cond_kw(cond)
                for seed in seeds_mlp:
                    jobs.append(_make_job(split, ep, cond, "param_edge_mlp", seed, "", kw))
                for lab in baselines:
                    jobs.append(_make_job(split, ep, cond, lab, "fixed", "", kw))
    return jobs


def _sweep_variants(sweep):
    """Variant (label, TwinSim/env kwargs) mirroring run_p5a_java_test.py."""
    if sweep == "2a":
        def kw(delay, loss, lag):
            k = dict(COND_B)
            k.update(telemetry_delay_ticks=int(delay), telemetry_loss_pct=int(loss))
            if int(lag) > 0:
                k.update(switch_lag_pct=int(lag), switch_lag_ticks=2)
            return k
        return [("base", kw(3, 2, 0)), ("delay0", kw(0, 2, 0)),
                ("delay100", kw(1, 2, 0)), ("delay500", kw(5, 2, 0)),
                ("loss0", kw(3, 0, 0)), ("loss5", kw(3, 5, 0)),
                ("lag30", kw(3, 2, 30)), ("lag50", kw(3, 2, 50))]
    out = []
    for buf in (500, 1000, 2000, 4000, 0):
        k = dict(COND_B)
        k["edge_buffer_capacity"] = int(buf)
        out.append((f"buf{buf}", k))
    return out


def build_sweep_jobs(sweep, seeds_mlp, limit_eps):
    jobs = []
    variants = _sweep_variants(sweep)
    for split in N6_SPLITS:
        for ep in _ep_dirs(split, limit_eps):
            for var, kw in variants:
                for seed in seeds_mlp:
                    jobs.append(_make_job(split, ep, "B", "param_edge_mlp", seed, var, kw))
                for lab in SWEEP_BASELINES:
                    jobs.append(_make_job(split, ep, "B", lab, "fixed", var, kw))
    return jobs


def build_spotcheck_jobs(limit_eps):
    jobs = []
    ctrls = [("param_edge_mlp", "101"), ("dpp_c2", "fixed"),
             ("fixed_c2", "fixed"), ("dpp_buf_fixed", "fixed")]
    for split in HEAVY_SPLITS:
        eps = [e for e in _ep_dirs(split, None) if Path(e).name in ("ep000", "ep001", "ep002", "ep003")]
        if limit_eps is not None:
            eps = eps[:int(limit_eps)]
        for ep in eps:
            for lab, seed in ctrls:
                jobs.append(_make_job(split, ep, "B", lab, seed, "spotcheck", _cond_kw("B")))
            jobs.append(_make_job(split, ep, "A", "param_edge_mlp", "101",
                                  "spotcheck", _cond_kw("A")))
    return jobs


def _job_pk(job):
    return (job["split"], job["condition"], job["episode_id"], job["controller"],
            job["seed_label"], job.get("variant") or "", ENGINE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", choices=["heavy"], default=None)
    ap.add_argument("--sweep", choices=["2a", "2b"], default=None)
    ap.add_argument("--spotcheck", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", default="101,202,303,404,505")
    ap.add_argument("--include-dominated", action="store_true",
                    help="matrix: also run newfirst/drr/rl_50")
    ap.add_argument("--limit-eps-per-split", type=int, default=None)
    ap.add_argument("--stall-seconds", type=float, default=300.0)
    ap.add_argument("--resume", dest="resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--force-new", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    modes = [args.matrix is not None, args.sweep is not None, bool(args.spotcheck)]
    if sum(modes) != 1:
        ap.error("exactly one mode: --matrix heavy | --sweep {2a,2b} | --spotcheck")
    if int(args.workers) < 1:
        ap.error("--workers must be >= 1")
    if args.out:
        out_path = Path(args.out)
    elif args.spotcheck:
        out_path = P5A / "spotcheck_numba.csv"
    else:
        out_path = P5A / "test_results_numba.csv"
    fields = _output_fields()
    seeds_mlp = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.matrix:
        jobs = build_matrix_jobs(seeds_mlp, bool(args.include_dominated),
                                 args.limit_eps_per_split)
        mode_label = "matrix-heavy"
    elif args.sweep:
        jobs = build_sweep_jobs(args.sweep, seeds_mlp, args.limit_eps_per_split)
        mode_label = f"sweep{args.sweep}"
    else:
        jobs = build_spotcheck_jobs(args.limit_eps_per_split)
        mode_label = "spotcheck"
    print(f"[numba] planned runs={len(jobs)} mode={mode_label} "
          f"workers={args.workers} out={out_path} engine={ENGINE}", flush=True)
    if args.dry_run:
        cnt = Counter((j["split"], j["condition"]) for j in jobs)
        for (split, cond), c in sorted(cnt.items()):
            print(f"  {split} cond={cond}: {c} rows", flush=True)
        cnt2 = Counter(j["controller"] for j in jobs)
        for lab, c in sorted(cnt2.items()):
            print(f"  controller={lab}: {c} rows", flush=True)
        print("[numba] dry-run: no execution", flush=True)
        return

    java_sla = {}
    if args.spotcheck and (P5A / "test_results.csv").exists():
        with open(P5A / "test_results.csv", newline="") as f:
            for r in csv.DictReader(f):
                java_sla[(r.get("split"), r.get("condition"), r.get("episode_id"),
                          r.get("controller"), r.get("seed"))] = r.get("slaV3")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.force_new and out_path.exists():
        out_path.unlink()
        print(f"[numba] --force-new: truncated {out_path}", flush=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        with open(out_path, newline="") as f:
            existing = list(csv.DictReader(f).fieldnames or [])
        if existing != fields:
            print(f"[numba] ABORT existing output schema mismatch in {out_path}: "
                  f"expected {fields} got {existing}. Use --force-new to replace it.",
                  flush=True)
            sys.exit(2)
    done_keys = set()
    if args.resume and out_path.exists() and out_path.stat().st_size > 0:
        with open(out_path, newline="") as f:
            for r in csv.DictReader(f):
                done_keys.add((r.get("split"), r.get("condition"), r.get("episode_id"),
                               r.get("controller"), r.get("seed"), r.get("variant") or "",
                               r.get("engine") or ENGINE))
        print(f"[numba] resume: {len(done_keys)} rows already done", flush=True)
    pending = []
    skipped = 0
    for job in jobs:
        if _job_pk(job) in done_keys:
            skipped += 1
        else:
            pending.append(job)

    out_f = open(out_path, "a", newline="")
    total = len(jobs)
    t_start = time.time()
    last_progress = t_start
    written = 0
    failure_count = 0
    completed = skipped
    emitted = set(done_keys)
    try:
        writer = csv.DictWriter(out_f, fieldnames=fields)
        if out_path.stat().st_size == 0:
            writer.writeheader()
            out_f.flush(); os.fsync(out_f.fileno())

        def _watchdog_abort():
            print(f"[numba] ABORT watchdog: 0 new rows in "
                  f"{float(args.stall_seconds):.0f}s", flush=True)
            try:
                out_f.flush(); os.fsync(out_f.fileno())
            except Exception:
                pass
            print(f"[numba] watchdog abort failures={failure_count} "
                  f"rows_this_run={written}", flush=True)
            os._exit(3)

        def _log_failure(job, reason):
            nonlocal failure_count
            failure_count += 1
            print(f"[numba] FAIL {job['episode_id']} {job['controller']} "
                  f"cond={job['condition']} variant={job.get('variant') or 'base'}: "
                  f"{reason}", file=sys.stderr, flush=True)

        def _emit(job, row):
            nonlocal written, completed, last_progress
            writer.writerow({k: row.get(k, float("nan")) for k in fields})
            out_f.flush(); os.fsync(out_f.fileno())
            written += 1
            completed += 1
            last_progress = time.time()
            elapsed = time.time() - t_start
            eff = elapsed / max(1, written)
            print(f"[numba] [{completed}/{total}] {job['episode_id']} "
                  f"{job['controller']} seed={job['seed_label']} "
                  f"cond={job['condition']} slaV3={row.get('slaV3')} "
                  f"eff_rate={eff:.2f}s/row elapsed={elapsed:.0f}s "
                  f"ETA={eff * max(0, total - completed):.0f}s", flush=True)
            if args.spotcheck:
                key = (job["split"], job["condition"], job["episode_id"],
                       job["controller"], job["seed_label"])
                if key in java_sla:
                    try:
                        diff = float(row.get("slaV3")) - float(java_sla[key])
                        print(f"[spotcheck] {job['episode_id']} "
                              f"{job['controller']} cond={job['condition']} "
                              f"twin_sla={float(row.get('slaV3')):.4f} "
                              f"java_sla={float(java_sla[key]):.4f} diff={diff:+.4f}",
                              flush=True)
                    except (TypeError, ValueError):
                        print(f"[spotcheck] {job['episode_id']} {job['controller']} "
                              f"cond={job['condition']} twin_sla={row.get('slaV3')} "
                              f"java_sla={java_sla[key]} (non-numeric)", flush=True)
                else:
                    print(f"[spotcheck] {job['episode_id']} {job['controller']} "
                          f"cond={job['condition']} twin_sla={row.get('slaV3')} "
                          f"java_sla=<absent>", flush=True)

        executor = concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers))
        futures = {}
        try:
            for job in pending:
                futures[executor.submit(_run_one_job, job)] = job
            while futures:
                done, _nd = concurrent.futures.wait(
                    set(futures), timeout=1.0,
                    return_when=concurrent.futures.FIRST_COMPLETED)
                if not done:
                    if time.time() - last_progress > float(args.stall_seconds):
                        _watchdog_abort()
                    continue
                for fut in done:
                    job = futures.pop(fut)
                    pk = _job_pk(job)
                    if pk in emitted:
                        continue
                    emitted.add(pk)
                    try:
                        result = fut.result()
                    except Exception as exc:
                        _log_failure(job, f"worker crashed: {exc}")
                        continue
                    if result.get("fail"):
                        _log_failure(job, result["fail"])
                    else:
                        _emit(job, result["row"])
        finally:
            if futures:
                executor.shutdown(wait=False, cancel_futures=True)
            else:
                executor.shutdown(wait=True)
    finally:
        out_f.close()
    print(f"[numba] done rows_this_run={written} failures={failure_count} "
          f"out={out_path}", flush=True)


if __name__ == "__main__":
    main()