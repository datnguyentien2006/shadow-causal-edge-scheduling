"""Phase 5A-TURBO Step-1 fast twin evaluator (harness only; no model/sim edits).

Replicates the Java Step-1 test matrix + stress sweeps on the verified
Numba twin, producing the SAME 52-column schema as
results/p5a/test_results.csv (read live at runtime) plus trailing
'engine' (=numba_verified_twin) and 'model_json' columns (54 total).

MLP execution (param_edge_mlp / fresh_mlp / backfill_mlp):
  BackfillSchedulingEnv(mode='param_edge', macro_k=5, profile='balanced'
  for eval) rollouts where the ACTION comes from a pure-NumPy forward of
  the frozen JSON weights (loaded ONCE per worker per model; weights cast
  float32, obs cast float32, tanh MLP, output clipped to [0,1]^3 -- the
  exact numpy_forward math of ml/tests/test_export_parity.py, cached as
  float32 arrays instead of re-casting the doc every step) instead of
  SB3 predict.  The env applies actions internally via kernel code8
  (verified path); env.engine_path is recorded (smoke asserts 'numba').

Baselines via TwinSim.run_to_end direct (fresh policy object per rollout):
  fixed_c2      = backfill_twin.ParamEdgePolicy(0.2, 0.0, 0.75)
  dpp_c2        = eval_c2baselines.DppC2Policy(0.0, 0.75)
  dpp_buf_fixed = eval_p4diag.DppBufPolicy()
  dpp           = eval_p4prep.LyapunovDPPPolicy()   (mapped; NOT scheduled
                    in the twin primary matrix per the turbo core set)
  tuned_v3      = eval_p4prep.make_twin_policy(<cfg>) with <cfg> read from
                    results/rl/tuned_best_config_v3.txt, else
                    'tuned:0.5:1.05:30.0' (mirrors eval_p4diag exactly)
  fifo / rl_25  = backfill_twin.make_policy('fifo' / 'rl_25')

Suites (exactly one mode per invocation; separate append-only CSVs,
PK dedup (split, condition, episode_id, controller, seed, variant),
parent is the single writer with flush+fsync per row):
  --suite primary   splits v35_test_N6_{derated,faulty},
                    v35_crossnode_N6_{derated,faulty},
                    v35_ghent_unseen_N6_{derated,faulty}, iot_sensor_test,
                    v35_test_N64_{derated,faulty}, v35_test_N100_{derated,faulty}
                    (220 eps) x A/B x [param_edge_mlp balanced seeds
                    101-505 (JSON per seed), dpp_c2, fixed_c2,
                    dpp_buf_fixed, tuned_v3, fifo, rl_25]  (11 configs)
                    -> results/p5a/test_results_twin.csv   (4840 rows)
  --suite pareto    splits v35_test_N6_{derated,faulty}, iot_sensor_test,
                    v35_test_N64_{derated,faulty} (100 eps) x A/B x
                    [fresh_mlp seeds101-303, backfill_mlp seeds101-303]
                    -> results/p5a/pareto_results_twin.csv  (1200 rows)
  --sweep 2a        v35_test_N6_* x CondB variants delay{0,1,3,5}@loss2,
                    loss{0,2,5}@delay3, lag{0,30,50}%+ticks2 (delay3/loss2/
                    lag0 deduped as single variant 'base'; labels
                    delay0/delay100/delay500/loss0/loss5/lag30/lag50/base)
                    x core {mlp x5, dpp_c2, fixed_c2, dpp_buf_fixed, fifo,
                    rl_25} -> results/p5a/sweep_cp_twin.csv
  --sweep 2b        buffer {500,1000,2000,4000,0} CondB (variant buf*)
                    x core -> results/p5a/sweep_buf_twin.csv
  --sweep 2c        iot_sensor_test_1x / _10x / iot_sensor_test (60x; split
                    labels iot_sensor_test_{1x,10x,60x}, variant =
                    timescale) x A/B x core
                    -> results/p5a/sweep_timescale_twin.csv
  --spotcheck       ONLY N64+N100 derated+faulty eps000-003 CondB x
                    [mlp s101, dpp_c2, fixed_c2, dpp_buf_fixed] plus CondA
                    mlp s101 eps000-003 -> results/p5a/spotcheck_numba.csv
                    (variant='spotcheck'); prints per-row slaV3 diff vs
                    results/p5a/test_results_java_preserved.csv when present.

Conditions: CondB kwargs = eval_p4prep.COND_B (imperfect, delay3, loss2,
grant1, buffer2000, stall) for 'B'; {} for 'A'.  Sweep variants override
telemetry_delay_ticks / telemetry_loss_pct / edge_buffer_capacity /
switch_lag_pct+switch_lag_ticks (both TwinSim and BackfillSchedulingEnv
accept those kwargs -- verified in their signatures).

Parallel: sequential light/heavy ProcessPoolExecutor pools.  W_light =
min(8, min(cores-1, max(4, int(freeGB//0.65)))) and W_heavy =
min(6, min(cores-1, max(4, int(freeGB//0.65)))), each RAM-guarded
(while W*0.65 > 0.85*freeGB: W -= 1, min 2); freeGB sampled at start
via ctypes GlobalMemoryStatusEx (--workers overrides both pools).
Heavy = test_N64/test_N100 splits; all else light.  BLAS thread caps
(OMP/OPENBLAS/MKL/NUMEXPR = 1) are forced BEFORE importing numpy, so
spawned workers inherit single-threaded BLAS.  Workers run independent
rollouts; the parent single-writes with flush+fsync per row.  Progress
'[done/total] eff_rate ETA' plus per-pool eff rates; stall watchdog
180s without a new row -> flush/fsync + os._exit(3).  Resume dedups
per output file.  --probe-rows N caps new rows (half light / half
heavy when both classes are pending) and prints projected plan ETAs.

SLA pillars: eval_sweep.pillars logic, canonical SLA from m['slaV3']; the
undelivered pillar uses bd = delivBack/genBack if genBack>0 else 1.0 so
the pillar sum == slaV3 even when genBack==0 (smoke-asserted; plain
eval_sweep.pillars uses max(1, genBack) and would add a spurious 50).

Modes: exactly one of --suite {primary,pareto} | --sweep {2a,2b,2c} |
--spotcheck | --smoke.  --dry-run prints planned runs only.
"""
import argparse
import concurrent.futures
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

# Force single-threaded BLAS BEFORE importing numpy (spawned workers
# re-import this module, so the caps take effect in every worker).
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "ml" / "env"))

import eval_p4prep as P35  # noqa: E402  (COND_B, LyapunovDPPPolicy, make_twin_policy, stratified_metrics)
from backfill_twin import TwinSim, ParamEdgePolicy, make_policy  # noqa: E402
from gym_env import BackfillSchedulingEnv  # noqa: E402

TRACES = ROOT / "data" / "traces"
OUT = ROOT / "results" / "rl"
P5A = ROOT / "results" / "p5a"
MODELS = ROOT / "models"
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
_FALLBACK_FIELDS = _BASE_FIELDS + _TICK_FIELDS  # 52 cols, mirrors test_results.csv header

PRIMARY_SPLITS = [
    "v35_test_N6_derated", "v35_test_N6_faulty",
    "v35_crossnode_N6_derated", "v35_crossnode_N6_faulty",
    "v35_ghent_unseen_N6_derated", "v35_ghent_unseen_N6_faulty",
    "iot_sensor_test",
    "v35_test_N64_derated", "v35_test_N64_faulty",
    "v35_test_N100_derated", "v35_test_N100_faulty",
]
PARETO_SPLITS = [
    "v35_test_N6_derated", "v35_test_N6_faulty", "iot_sensor_test",
    "v35_test_N64_derated", "v35_test_N64_faulty",
]
N6_SPLITS = ["v35_test_N6_derated", "v35_test_N6_faulty"]
HEAVY_SPLITS = ["v35_test_N64_derated", "v35_test_N64_faulty",
                "v35_test_N100_derated", "v35_test_N100_faulty"]
# (normalized split label, actual trace directory, timescale variant label)
SWEEP_2C_SPLITS = [
    ("iot_sensor_test_1x", "iot_sensor_test_1x", "1x"),
    ("iot_sensor_test_10x", "iot_sensor_test_10x", "10x"),
    ("iot_sensor_test_60x", "iot_sensor_test", "60x"),
]
PRIMARY_BASELINES = ["dpp_c2", "fixed_c2", "dpp_buf_fixed", "tuned_v3", "fifo", "rl_25"]
SWEEP_BASELINES = ["dpp_c2", "fixed_c2", "dpp_buf_fixed", "fifo", "rl_25"]
MLP_LABELS = ("param_edge_mlp", "fresh_mlp", "backfill_mlp")
_MLP_JSON_PREFIX = {
    "param_edge_mlp": "param_edge_balanced",
    "fresh_mlp": "param_edge_fresh",
    "backfill_mlp": "param_edge_backfill",
}
_JSON_CACHE = {}
_TUNED_CFG = [None]


def _output_fields():
    """52-col schema read live from results/p5a/test_results.csv when
    present (else the frozen fallback list), plus 'engine' + 'model_json'."""
    p = P5A / "test_results.csv"
    if p.exists():
        with open(p, newline="") as f:
            header = list(csv.DictReader(f).fieldnames or [])
        if header:
            return header + ["engine", "model_json"]
    return list(_FALLBACK_FIELDS) + ["engine", "model_json"]


def _free_gb():
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        return float(stat.ullAvailPhys) / 1e9
    except Exception:
        return None


def _worker_counts():
    """(W_light, W_heavy, freeGB, cores): light=min(8, min(cores-1,
    max(4, int(freeGB//0.65)))), heavy=min(6, same inner); RAM guard
    while W*0.65 > 0.85*freeGB: W -= 1 (min 2)."""
    free = _free_gb()
    cores = int(os.cpu_count() or 4)
    if free is None:
        return 4, 4, None, cores
    inner = int(free // 0.65)
    w_light = int(min(8, min(cores - 1, max(4, inner))))
    w_heavy = int(min(6, min(cores - 1, max(4, inner))))
    while w_light > 2 and w_light * 0.65 > 0.85 * free:
        w_light -= 1
    while w_heavy > 2 and w_heavy * 0.65 > 0.85 * free:
        w_heavy -= 1
    return max(2, w_light), max(2, w_heavy), float(free), cores


def _default_workers():
    return _worker_counts()[0]


def _is_heavy(job):
    s = job.get("split", "")
    return "test_N64" in s or "test_N100" in s


# --- copied from eval_sweep.py (regime_at), cited semantics -----------------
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
    """eval_sweep.pillars logic with the canonical-SLA fix: bd uses 1.0
    when genBack==0 (as metrics() itself does), so the pillar sum equals
    m['slaV3'] on genBack==0 episodes too."""
    gen_back = float(m.get("genBack", 0) or 0)
    bd = (float(m.get("delivBack", 0) or 0) / gen_back) if gen_back > 0 else 1.0
    fresh = m["newDelayMean"] / 0.5 + m.get("newDelayP95", 0.0) / 2.0 + 25.0 * m.get("freshSloMissRate", 0.0)
    back = m["backDelayMean"] / 30.0 + m.get("backDelayP95", 0.0) / 60.0 + m.get("drainMean", 0.0) / 30.0
    return {
        "freshPillar": fresh, "backPillar": back,
        "plrOfflinePillar": 150.0 * m.get("plrOffline", 0.0),
        "plrOnlinePillar": 150.0 * m.get("plrOnline", 0.0),
        "undeliveredPillar": 50.0 * (1.0 - bd),
        "backDelivered": bd,
    }


def _pillar_sum(pil):
    return (pil["freshPillar"] + pil["backPillar"] + pil["plrOfflinePillar"]
            + pil["plrOnlinePillar"] + pil["undeliveredPillar"])


def _outages(ep_dir):
    """Copied from eval_sweep: per-edge outage intervals (seconds)."""
    obe = {}
    with open(Path(ep_dir) / "outages.csv", newline="") as f:
        for r in csv.DictReader(f):
            obe.setdefault(int(r["edge_id"]), []).append(
                (int(r["t_start_tick"]) * 0.1, int(r["t_end_tick"]) * 0.1))
    return obe


def _stratified_metrics_fast(sim, outages):
    """Vectorized EXACT equivalent of eval_p4prep.stratified_metrics for
    the columns this runner consumes (ticks per regime as exact distinct
    tick_backlog-time counts, mean_backlog = tick_backlog sum /
    max(1, ticks)) plus new/back means.  Brown flags
    come from sim.tokens_for_tick itself (evaluated once per DISTINCT
    tick, post-hoc history is append-only so values are identical);
    storm flags via searchsorted on reconnect times (latest <= t gives
    the minimum t-rt, so the any() test is identical)."""
    iv_lists = outages.values() if isinstance(outages, dict) else outages
    reconnect = np.array(sorted(b for ivs in iv_lists for (_a, b) in ivs), dtype=np.float64)
    tb = list(getattr(sim, "tick_backlog", []) or [])
    dl = list(getattr(sim, "recent_deliveries", []) or [])
    tb_t = np.array([float(x[0]) for x in tb], dtype=np.float64)
    tb_sum = np.array([float(x[1]) + float(x[2]) for x in tb], dtype=np.float64)
    d_t = np.array([float(x[0]) for x in dl], dtype=np.float64)
    d_delay = np.array([float(x[1]) for x in dl], dtype=np.float64)
    d_new = np.array([bool(x[2]) for x in dl], dtype=bool)
    nd = int(d_t.shape[0])
    t_all = np.concatenate([d_t, tb_t]) if (nd or tb_t.shape[0]) else np.empty(0, dtype=np.float64)
    if t_all.size == 0:
        return {}
    if not bool(np.all(np.isfinite(t_all))):
        raise ValueError("non-finite times in stratified inputs")
    tick_idx = np.maximum(0, np.rint((t_all - 0.001) / 0.1)).astype(np.int64)
    uniq_ticks, inv = np.unique(tick_idx, return_inverse=True)
    if hasattr(sim, "tokens_for_tick"):
        toks = np.array([float(sim.tokens_for_tick(int(t))) for t in uniq_ticks], dtype=np.float64)
    else:
        toks = np.full(uniq_ticks.shape, 120.0, dtype=np.float64)
    brown = toks[inv] < 60
    storm = np.zeros(t_all.shape, dtype=bool)
    if reconnect.size:
        pos = np.searchsorted(reconnect, t_all, side="right") - 1
        valid = pos >= 0
        storm[valid] = (t_all[valid] - reconnect[pos[valid]]) <= 5.0
    code_all = storm.astype(np.int64) + 2 * brown.astype(np.int64)
    code_d = code_all[:nd]
    code_tb = code_all[nd:]
    # ticks in the old code = distinct tick_backlog times per regime ONLY
    # (the deliveries loop never adds to the ticks set).
    if tb_t.shape[0]:
        _order = np.lexsort((tb_t, code_tb))
        _c_sorted = code_tb[_order]
        _t_sorted = tb_t[_order]
        _new_pair = np.ones(tb_t.shape, dtype=bool)
        if tb_t.size > 1:
            _new_pair[1:] = ((_c_sorted[1:] != _c_sorted[:-1])
                             | (_t_sorted[1:] != _t_sorted[:-1]))
        ticks_count = np.bincount(_c_sorted[_new_pair], minlength=4)
    else:
        ticks_count = np.zeros(4, dtype=np.int64)
    backlog_sum = (np.bincount(code_tb, weights=tb_sum, minlength=4)
                   if tb_t.shape[0] else np.zeros(4, dtype=np.float64))
    present = np.bincount(code_all, minlength=4) > 0
    sums_new = np.bincount(code_d[d_new], weights=d_delay[d_new], minlength=4) if nd else np.zeros(4)
    cnt_new = np.bincount(code_d[d_new], minlength=4) if nd else np.zeros(4, dtype=np.int64)
    sums_back = np.bincount(code_d[~d_new], weights=d_delay[~d_new], minlength=4) if nd else np.zeros(4)
    cnt_back = np.bincount(code_d[~d_new], minlength=4) if nd else np.zeros(4, dtype=np.int64)
    out = {}
    for code in range(4):
        if not present[code]:
            continue
        tk = int(ticks_count[code])
        out[REGIMES[code]] = {
            "new_mean": float(sums_new[code] / cnt_new[code]) if cnt_new[code] else 0.0,
            "back_mean": float(sums_back[code] / cnt_back[code]) if cnt_back[code] else 0.0,
            "new_n": int(cnt_new[code]), "back_n": int(cnt_back[code]),
            "mean_backlog": float(backlog_sum[code] / max(1, tk)),
            "ticks": tk,
        }
    return out


def _stratified_metrics(sim, outages):
    try:
        return _stratified_metrics_fast(sim, outages)
    except Exception:
        return P35.stratified_metrics(sim, outages)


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
        # Mapped for completeness; NOT scheduled in the twin primary matrix.
        return P35.LyapunovDPPPolicy()
    if label == "tuned_v3":
        return P35.make_twin_policy(_best_tuned_v3_cfg())
    if label in ("fifo", "rl_25"):
        return make_policy(label)
    raise KeyError(label)


# --- pure-NumPy JSON forward (mirrors ml/tests/test_export_parity.py) -------
def numpy_forward(doc, obs_f32):
    """Verbatim mirror of test_export_parity.numpy_forward (doc form)."""
    w = doc["weights"]
    W0 = np.asarray(w["W0"], dtype=np.float32); b0 = np.asarray(w["b0"], dtype=np.float32)
    W1 = np.asarray(w["W1"], dtype=np.float32); b1 = np.asarray(w["b1"], dtype=np.float32)
    Wo = np.asarray(w["W_out"], dtype=np.float32); bo = np.asarray(w["b_out"], dtype=np.float32)
    h = np.tanh(obs_f32 @ W0.T + b0)
    h = np.tanh(h @ W1.T + b1)
    return h @ Wo.T + bo


def _load_json_weights(path_str):
    """Load a frozen JSON model ONCE per worker; cache float32 arrays.
    The per-step forward below performs bit-identical operations to
    numpy_forward with these pre-cast arrays."""
    if path_str not in _JSON_CACHE:
        doc = json.loads(Path(path_str).read_text())
        w = doc["weights"]
        _JSON_CACHE[path_str] = (
            np.asarray(w["W0"], dtype=np.float32), np.asarray(w["b0"], dtype=np.float32),
            np.asarray(w["W1"], dtype=np.float32), np.asarray(w["b1"], dtype=np.float32),
            np.asarray(w["W_out"], dtype=np.float32), np.asarray(w["b_out"], dtype=np.float32),
        )
    return _JSON_CACHE[path_str]


def _numpy_act(path_str, obs):
    W0, b0, W1, b1, Wo, bo = _load_json_weights(path_str)
    obs_f32 = np.asarray(obs, dtype=np.float32)
    h = np.tanh(obs_f32 @ W0.T + b0)
    h = np.tanh(h @ W1.T + b1)
    out = h @ Wo.T + bo
    return np.clip(out, 0.0, 1.0).reshape(-1)[:3].astype(np.float64)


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
        "engine": ENGINE,
        "model_json": Path(job["model_json_path"]).name if job.get("model_json_path") else "",
        "wall_s": float(wall_s),
        "slaV3": m.get("slaV3", nan), "slaV3Controllable": m.get("slaV3Controllable", nan),
        "freshPillar": pil["freshPillar"], "backPillar": pil["backPillar"],
        "plrOfflinePillar": pil["plrOfflinePillar"], "plrOnlinePillar": pil["plrOnlinePillar"],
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
        "_genBack": gen_back,
    }
    for r in REGIMES:
        reg = (regm or {}).get(r, {})
        row[f"ticks_{r}"] = int(reg.get("ticks", 0))
        row[f"backlog_mean_{r}"] = reg.get("mean_backlog", nan)
        for a in ("rb", "bo", "ba"):
            if act_by_regime is None:
                row[f"act_{a}_mean_{r}"] = ""
            else:
                vals = act_by_regime.get(r)
                _ai = ("rb", "bo", "ba").index(a)
                row[f"act_{a}_mean_{r}"] = float(vals[_ai]) if vals else nan
    return row


def _run_twin(job):
    sim = TwinSim(job["ep_dir"], **job["kw"])
    t0 = time.time()
    m = sim.run_to_end(_baseline_policy(job["controller"]))
    wall = time.time() - t0
    regm = _stratified_metrics(sim, _outages(job["ep_dir"]))
    row = _base_row(job, m, pillars(m), wall, regm, act_by_regime=None)
    row["_engine_path"] = getattr(sim, "engine_path", "?")
    return row


def _run_mlp(job):
    """JSON-forward env rollout: macro_k=5, balanced, seed=0; action from
    pure-NumPy forward of the frozen JSON (clip[0,1]^3); act_by_regime via
    regime_at before each step (eval_sweep logic)."""
    env = BackfillSchedulingEnv(episode_dir=job["ep_dir"], mode="param_edge",
                                macro_k=5, profile="balanced", ablation=None,
                                **job["kw"])
    t0 = time.time()
    obs, _ = env.reset(seed=0)
    done = False
    regime_codes = []
    act_rows = []
    json_path = job["model_json_path"]
    while not done:
        reg = regime_at(env.sim, env.sim.now)
        act = _numpy_act(json_path, obs)
        regime_codes.append(REGIMES.index(reg))
        act_rows.append([float(x) for x in act[:3]])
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
    regm = _stratified_metrics(sim, _outages(job["ep_dir"]))
    act_means = {}
    if act_rows:
        _acts = np.asarray(act_rows, dtype=np.float64)
        _codes = np.asarray(regime_codes, dtype=np.int64)
        _counts = np.bincount(_codes, minlength=4).astype(np.float64)
        for _ci, _rname in enumerate(REGIMES):
            if _counts[_ci] > 0:
                act_means[_rname] = [
                    float(np.bincount(_codes, weights=_acts[:, _ai], minlength=4)[_ci] / _counts[_ci])
                    for _ai in range(3)]
    row = _base_row(job, m, pillars(m), wall, regm, act_by_regime=act_means)
    row["_engine_path"] = getattr(env, "engine_path", "?")
    return row


def _run_one_job(job):
    try:
        if job["controller"] in MLP_LABELS:
            return {"row": _run_mlp(job)}
        return {"row": _run_twin(job)}
    except Exception as exc:
        return {"fail": f"{type(exc).__name__}: {exc}"}


def _ep_dirs(split_actual_dir, limit_eps):
    eps = sorted(str(p) for p in (TRACES / split_actual_dir).glob("ep*") if p.is_dir())
    return eps[:int(limit_eps)] if limit_eps is not None else eps


def _make_job(split_label, ep_dir, condition, controller, seed_label, variant, kw,
              model_json_path=""):
    return {"split": split_label, "condition": condition,
            "episode_id": f"{split_label}/{Path(ep_dir).name}", "ep_dir": ep_dir,
            "controller": controller, "seed_label": str(seed_label),
            "variant": variant or "", "kw": dict(kw),
            "model_json_path": model_json_path}


def _mlp_job(split_label, ep_dir, condition, label, seed, variant, kw):
    fname = f"{_MLP_JSON_PREFIX[label]}_s{seed}.json"
    return _make_job(split_label, ep_dir, condition, label, seed, variant, kw,
                     model_json_path=str(MODELS / fname))


def _cond_kw(condition):
    return dict(COND_B) if condition == "B" else {}


def build_primary_jobs(seeds_mlp, limit_eps):
    jobs = []
    for split in PRIMARY_SPLITS:
        for ep in _ep_dirs(split, limit_eps):
            for cond in ("A", "B"):
                kw = _cond_kw(cond)
                for seed in seeds_mlp:
                    jobs.append(_mlp_job(split, ep, cond, "param_edge_mlp", seed, "", kw))
                for lab in PRIMARY_BASELINES:
                    jobs.append(_make_job(split, ep, cond, lab, "fixed", "", kw))
    return jobs


def build_pareto_jobs(limit_eps):
    jobs = []
    for split in PARETO_SPLITS:
        for ep in _ep_dirs(split, limit_eps):
            for cond in ("A", "B"):
                kw = _cond_kw(cond)
                for seed in (101, 202, 303):
                    jobs.append(_mlp_job(split, ep, cond, "fresh_mlp", seed, "", kw))
                for seed in (101, 202, 303):
                    jobs.append(_mlp_job(split, ep, cond, "backfill_mlp", seed, "", kw))
    return jobs


def _sweep_2a_variants():
    """(variant, kwargs) mirroring run_p5a_java_test build_sweep_jobs 2a:
    base (delay3/loss2/lag0) deduped as a single variant."""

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


def _sweep_2b_variants():
    out = []
    for buf in (500, 1000, 2000, 4000, 0):
        k = dict(COND_B)
        k["edge_buffer_capacity"] = int(buf)
        out.append((f"buf{buf}", k))
    return out


def build_sweep_jobs(sweep, seeds_mlp, limit_eps):
    jobs = []
    if sweep == "2c":
        for split_label, actual_dir, timescale in SWEEP_2C_SPLITS:
            for ep in _ep_dirs(actual_dir, limit_eps):
                for cond in ("A", "B"):
                    kw = _cond_kw(cond)
                    for seed in seeds_mlp:
                        jobs.append(_mlp_job(split_label, ep, cond, "param_edge_mlp",
                                             seed, timescale, kw))
                    for lab in SWEEP_BASELINES:
                        jobs.append(_make_job(split_label, ep, cond, lab, "fixed",
                                              timescale, kw))
        return jobs
    variants = _sweep_2a_variants() if sweep == "2a" else _sweep_2b_variants()
    for split in N6_SPLITS:
        for ep in _ep_dirs(split, limit_eps):
            for var, kw in variants:
                for seed in seeds_mlp:
                    jobs.append(_mlp_job(split, ep, "B", "param_edge_mlp", seed, var, kw))
                for lab in SWEEP_BASELINES:
                    jobs.append(_make_job(split, ep, "B", lab, "fixed", var, kw))
    return jobs


def build_spotcheck_jobs(limit_eps):
    jobs = []
    baselines = ["dpp_c2", "fixed_c2", "dpp_buf_fixed"]
    for split in HEAVY_SPLITS:
        eps = [e for e in _ep_dirs(split, None)
               if Path(e).name in ("ep000", "ep001", "ep002", "ep003")]
        if limit_eps is not None:
            eps = eps[:int(limit_eps)]
        for ep in eps:
            for lab in baselines:
                jobs.append(_make_job(split, ep, "B", lab, "fixed", "spotcheck",
                                      _cond_kw("B")))
            jobs.append(_mlp_job(split, ep, "B", "param_edge_mlp", 101,
                                 "spotcheck", _cond_kw("B")))
            jobs.append(_mlp_job(split, ep, "A", "param_edge_mlp", 101,
                                 "spotcheck", _cond_kw("A")))
    return jobs


def _job_pk(job):
    return (job["split"], job["condition"], job["episode_id"], job["controller"],
            job["seed_label"], job.get("variant") or "")


def _out_path_for(args):
    if args.out:
        return Path(args.out)
    if args.spotcheck:
        return P5A / "spotcheck_numba.csv"
    if args.sweep == "2a":
        return P5A / "sweep_cp_twin.csv"
    if args.sweep == "2b":
        return P5A / "sweep_buf_twin.csv"
    if args.sweep == "2c":
        return P5A / "sweep_timescale_twin.csv"
    if args.suite == "pareto":
        return P5A / "pareto_results_twin.csv"
    return P5A / "test_results_twin.csv"


def _run_smoke():
    """Smoke only (in-process): N6 MLP env eps CondB/CondA (seed101 JSON)
    asserting engine_path numba + pillar identity; 1 TwinSim static (fifo)
    timing; plus one N64 and one N100 MLP rollout asserting engine_path
    is numba (NOT python:sizing -- the raised 16M kernel sizing guard
    must admit the large-N episodes)."""
    split = "v35_test_N6_derated"
    ep = str(TRACES / split / "ep000")
    ok = True
    try:
        from threadpoolctl import threadpool_info
        print(f"[smoke] threadpool_info={threadpool_info()}", flush=True)
    except Exception:
        print(f"[smoke] threadpoolctl unavailable; env OMP={os.environ.get('OMP_NUM_THREADS')} "
              f"OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')} "
              f"NUMEXPR={os.environ.get('NUMEXPR_NUM_THREADS')}", flush=True)

    def _check(tag, row):
        nonlocal ok
        pil_sum = (float(row["freshPillar"]) + float(row["backPillar"])
                   + float(row["plrOfflinePillar"]) + float(row["plrOnlinePillar"])
                   + float(row["undeliveredPillar"]))
        diff = abs(pil_sum - float(row["slaV3"]))
        eng = str(row.get("_engine_path", "?"))
        print(f"[smoke] {tag}: engine_path={eng} engine={row['engine']} "
              f"model_json={row.get('model_json', '')} slaV3={float(row['slaV3']):.4f} "
              f"pillar_sum={pil_sum:.4f} |sum-slaV3|={diff:.3e} "
              f"genBack={row.get('_genBack')} wall_s={float(row['wall_s']):.2f}", flush=True)
        if diff >= 1e-6:
            print(f"[smoke] FAIL pillar identity diff={diff:.3e}", flush=True)
            ok = False
        return eng, diff

    t_all = time.time()
    job_b = _mlp_job(split, ep, "B", "param_edge_mlp", 101, "smoke", _cond_kw("B"))
    t0 = time.time()
    row_b = _run_mlp(job_b)
    wall_b = time.time() - t0
    eng_b, _ = _check("mlp N6 derated ep000 CondB s101", row_b)
    if "numba" not in eng_b:
        print(f"[smoke] FAIL engine_path not numba: {eng_b!r}", flush=True)
        ok = False

    job_a = _mlp_job(split, ep, "A", "param_edge_mlp", 101, "smoke", _cond_kw("A"))
    t0 = time.time()
    row_a = _run_mlp(job_a)
    wall_a = time.time() - t0
    _check("mlp N6 derated ep000 CondA s101 (genBack==0 pillar check)", row_a)
    if float(row_a.get("_genBack", -1)) != 0.0:
        print(f"[smoke] note: CondA ep000 genBack={row_a.get('_genBack')} (expected 0 "
              f"for the genBack==0 pillar check)", flush=True)

    job_f = _make_job(split, ep, "A", "fifo", "fixed", "smoke", _cond_kw("A"))
    t0 = time.time()
    row_f = _run_twin(job_f)
    wall_f = time.time() - t0
    _check("twin static fifo N6 derated ep000 CondA", row_f)

    large_walls = {}
    for big_split in ("v35_test_N64_derated", "v35_test_N100_derated"):
        big_ep = str(TRACES / big_split / "ep000")
        job_big = _mlp_job(big_split, big_ep, "B", "param_edge_mlp", 101,
                           "smoke", _cond_kw("B"))
        t0 = time.time()
        row_big = _run_mlp(job_big)
        large_walls[big_split] = time.time() - t0
        eng_big, _ = _check(f"mlp {big_split} ep000 CondB s101 (large-N guard)", row_big)
        if "numba" not in eng_big or "sizing" in eng_big:
            print(f"[smoke] FAIL large-N engine_path expected numba, got {eng_big!r}", flush=True)
            ok = False

    print(f"[smoke] ep times: mlpB_N6={wall_b:.2f}s mlpA_N6={wall_a:.2f}s "
          f"fifo_N6={wall_f:.2f}s "
          + " ".join(f"mlpB_{k}={v:.2f}s" for k, v in large_walls.items())
          + f" total={time.time() - t_all:.2f}s", flush=True)
    print(f"[smoke] {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["primary", "pareto"], default=None)
    ap.add_argument("--sweep", choices=["2a", "2b", "2c"], default=None)
    ap.add_argument("--spotcheck", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="run 3-episode smoke (no suite execution, no CSV writes)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=None,
                    help="override both pools; default W_light=min(8,min(cores-1,max(4,freeGB//0.65))) "
                         "W_heavy=min(6,...) RAM-guarded (freeGB via GlobalMemoryStatusEx)")
    ap.add_argument("--probe-rows", type=int, default=None,
                    help="process at most N new rows (half light / half heavy when both pending); "
                         "prints per-pool eff rates and projected plan ETAs")
    ap.add_argument("--seeds", default="101,202,303,404,505",
                    help="balanced MLP seeds for primary/sweeps (pareto fixed 101,202,303)")
    ap.add_argument("--limit-eps-per-split", type=int, default=None)
    ap.add_argument("--stall-seconds", type=float, default=180.0)
    ap.add_argument("--resume", dest="resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--force-new", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    modes = [args.suite is not None, args.sweep is not None,
             bool(args.spotcheck), bool(args.smoke)]
    if sum(modes) != 1:
        ap.error("exactly one mode: --suite {primary,pareto} | --sweep {2a,2b,2c} | --spotcheck | --smoke")
    if args.workers is not None and int(args.workers) < 1:
        ap.error("--workers must be >= 1")
    if args.probe_rows is not None and int(args.probe_rows) < 1:
        ap.error("--probe-rows must be >= 1")

    if args.smoke:
        sys.exit(_run_smoke())

    _wl, _wh, _free_gb, _cores = _worker_counts()
    workers_light = int(args.workers) if args.workers is not None else _wl
    workers_heavy = int(args.workers) if args.workers is not None else _wh
    print(f"[twin-fast] workers light={workers_light} heavy={workers_heavy} "
          f"freeRAM_GB={_free_gb} cores={_cores} "
          f"thread_env OMP={os.environ.get('OMP_NUM_THREADS')} "
          f"OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')}", flush=True)
    fields = _output_fields()
    seeds_mlp = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.spotcheck:
        jobs = build_spotcheck_jobs(args.limit_eps_per_split)
        mode_label = "spotcheck"
    elif args.sweep:
        jobs = build_sweep_jobs(args.sweep, seeds_mlp, args.limit_eps_per_split)
        mode_label = f"sweep{args.sweep}"
    elif args.suite == "pareto":
        jobs = build_pareto_jobs(args.limit_eps_per_split)
        mode_label = "pareto"
    else:
        jobs = build_primary_jobs(seeds_mlp, args.limit_eps_per_split)
        mode_label = "primary"
    # Episode grouping: stable sort by (split, ep_dir) so each worker sees
    # same-shape episodes consecutively (numba compile amortisation).
    # Job set unchanged.
    jobs.sort(key=lambda j: (j["split"], j["ep_dir"]))
    out_path = _out_path_for(args)
    print(f"[twin-fast] planned runs={len(jobs)} mode={mode_label} "
          f"workers_light={workers_light} workers_heavy={workers_heavy} "
          f"out={out_path} engine={ENGINE} cols={len(fields)}", flush=True)
    if args.dry_run:
        cnt = Counter((j["split"], j["condition"]) for j in jobs)
        for (split, cond), c in sorted(cnt.items()):
            print(f"  {split} cond={cond}: {c} rows", flush=True)
        cnt2 = Counter(j["controller"] for j in jobs)
        for lab, c in sorted(cnt2.items()):
            print(f"  controller={lab}: {c} rows", flush=True)
        cnt3 = Counter(j.get("variant") or "" for j in jobs)
        for var, c in sorted(cnt3.items()):
            print(f"  variant={var!r}: {c} rows", flush=True)
        print(f"[twin-fast] total planned={len(jobs)}", flush=True)
        print("[twin-fast] dry-run: no execution", flush=True)
        return

    java_sla = {}
    java_path = P5A / "test_results_java_preserved.csv"
    if args.spotcheck and java_path.exists():
        with open(java_path, newline="") as f:
            for r in csv.DictReader(f):
                java_sla[(r.get("split"), r.get("condition"), r.get("episode_id"),
                          r.get("controller"), r.get("seed"))] = r.get("slaV3")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.force_new and out_path.exists():
        out_path.unlink()
        print(f"[twin-fast] --force-new: truncated {out_path}", flush=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        with open(out_path, newline="") as f:
            existing = list(csv.DictReader(f).fieldnames or [])
        if existing != fields:
            print(f"[twin-fast] ABORT existing output schema mismatch in {out_path}: "
                  f"expected {fields} got {existing}. Use --force-new to replace it.",
                  flush=True)
            sys.exit(2)
    done_keys = set()
    if args.resume and out_path.exists() and out_path.stat().st_size > 0:
        with open(out_path, newline="") as f:
            for r in csv.DictReader(f):
                done_keys.add((r.get("split"), r.get("condition"), r.get("episode_id"),
                               r.get("controller"), r.get("seed"), r.get("variant") or ""))
        print(f"[twin-fast] resume: {len(done_keys)} rows already done", flush=True)
    pending = []
    skipped = 0
    for job in jobs:
        if _job_pk(job) in done_keys:
            skipped += 1
        else:
            pending.append(job)
    if args.probe_rows is not None:
        _n_probe = int(args.probe_rows)
        _light = [j for j in pending if not _is_heavy(j)]
        _heavy = [j for j in pending if _is_heavy(j)]
        _nl = min(len(_light), (_n_probe + 1) // 2)
        _nh = min(len(_heavy), _n_probe - _nl)
        if _nl + _nh < _n_probe:
            _extra = min(len(_light) - _nl, _n_probe - _nl - _nh); _nl += _extra
        if _nl + _nh < _n_probe:
            _extra = min(len(_heavy) - _nh, _n_probe - _nl - _nh); _nh += _extra
        pending = _light[:_nl] + _heavy[:_nh]
        print(f"[twin-fast] probe-rows={_n_probe}: light={_nl} heavy={_nh} selected", flush=True)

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
            print(f"[twin-fast] ABORT watchdog: 0 new rows in "
                  f"{float(args.stall_seconds):.0f}s", flush=True)
            try:
                out_f.flush(); os.fsync(out_f.fileno())
            except Exception:
                pass
            print(f"[twin-fast] watchdog abort failures={failure_count} "
                  f"rows_this_run={written}", flush=True)
            os._exit(3)

        def _log_failure(job, reason):
            nonlocal failure_count
            failure_count += 1
            print(f"[twin-fast] FAIL {job['episode_id']} {job['controller']} "
                  f"cond={job['condition']} variant={job.get('variant') or 'base'}: "
                  f"{reason}", file=sys.stderr, flush=True)

        def _emit(job, row):
            nonlocal written, completed, last_progress
            writer.writerow({k: row.get(k, "") for k in fields})
            out_f.flush(); os.fsync(out_f.fileno())
            written += 1
            completed += 1
            last_progress = time.time()
            elapsed = time.time() - t_start
            eff = elapsed / max(1, written)
            print(f"[twin-fast] [{completed}/{total}] {job['episode_id']} "
                  f"{job['controller']} seed={job['seed_label']} "
                  f"cond={job['condition']} variant={job.get('variant') or ''} "
                  f"slaV3={row.get('slaV3')} "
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

        _rss_peak_mb = [0.0]

        def _sample_rss_mb():
            try:
                import psutil
                _kids = psutil.Process().children(recursive=True)
                if _kids:
                    _rss_peak_mb[0] = max(_rss_peak_mb[0],
                                         sum(k.memory_info().rss for k in _kids) / 1e6)
                    return
            except Exception:
                pass
            try:
                import resource
                _rss_peak_mb[0] = max(_rss_peak_mb[0],
                                     float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 1024.0)
            except Exception:
                pass

        def _run_pool(pool_label, pool_jobs, pool_workers):
            nonlocal last_progress
            if not pool_jobs:
                return (0, 0.0, 0.0)
            last_progress = time.time()
            _t_pool = time.time()
            _w_before = written
            executor = concurrent.futures.ProcessPoolExecutor(max_workers=int(pool_workers))
            futures = {}
            try:
                for job in pool_jobs:
                    futures[executor.submit(_run_one_job, job)] = job
                while futures:
                    done, _nd = concurrent.futures.wait(
                        set(futures), timeout=1.0,
                        return_when=concurrent.futures.FIRST_COMPLETED)
                    _sample_rss_mb()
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
            _elapsed_pool = time.time() - _t_pool
            _rows_pool = written - _w_before
            _eff_pool = _elapsed_pool / max(1, _rows_pool)
            print(f"[twin-fast] pool={pool_label} workers={pool_workers} "
                  f"rows={_rows_pool} elapsed={_elapsed_pool:.1f}s "
                  f"eff_rate={_eff_pool:.2f}s/row", flush=True)
            return (_rows_pool, _elapsed_pool, _eff_pool)

        _pool_stats = {}
        _pool_stats["light"] = _run_pool(
            "light", [j for j in pending if not _is_heavy(j)], workers_light)
        _pool_stats["heavy"] = _run_pool(
            "heavy", [j for j in pending if _is_heavy(j)], workers_heavy)
        _sample_rss_mb()
        print(f"[twin-fast] peak children RSS = {_rss_peak_mb[0]:.0f} MB"
              + ("" if _rss_peak_mb[0] > 0 else " (unavailable: psutil/resource absent)"),
              flush=True)
        if args.probe_rows is not None:
            _eff_l = _pool_stats["light"][2] or _pool_stats["heavy"][2]
            _eff_h = _pool_stats["heavy"][2] or _pool_stats["light"][2]
            print(f"[twin-fast][probe] eff_light={_eff_l:.2f}s/row "
                  f"eff_heavy={_eff_h:.2f}s/row", flush=True)
            for _name, _tot, _heavy_rows in (
                    ("primary", 4840, 1760), ("pareto", 1200, 480),
                    ("sweep2a", 3200, 0), ("sweep2b", 2000, 0), ("sweep2c", 1200, 0)):
                _proj = (_tot - _heavy_rows) * _eff_l + _heavy_rows * _eff_h
                print(f"[twin-fast][probe-projection] {_name}: rows={_tot} "
                      f"projected_full={_proj:.0f}s ({_proj / 3600.0:.2f}h)", flush=True)
    finally:
        out_f.close()
    print(f"[twin-fast] done rows_this_run={written} failures={failure_count} "
          f"out={out_path}", flush=True)


if __name__ == "__main__":
    main()
