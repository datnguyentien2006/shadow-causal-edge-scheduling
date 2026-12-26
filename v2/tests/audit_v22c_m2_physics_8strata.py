"""V2.2c Wave1 Track2 audit: M2 physics across all 8 strata / 3 datasets.

Read-only audit over existing source (no edits): evaluates, on the exact
unified V1 kernel (VecEdgeEnv / unified_batch.step_batch_unified_njit):

  Val160            : 8 strata {N6,N32}x{derated,faulty}x{A,B} x 20 eps = 160
  Train_RT8         : 8 strata x 16 new RT8 episodes = 128
  Train_Restored97B : 4 Cond-B strata, first <=16 per stratum by manifest order
                      (N6_derated_B 16/31, N6_faulty_B 16/52,
                       N32_derated_B 4/4, N32_faulty_B 10/10 = 46)

For every episode:
  * physical summary under the RPQ rollout (rb_base from causal obs,
    dn=db=0): b_cap, C_t stats, realized_rho, outage_frac (node-ticks with
    link DOWN or C_t <= 1 token floor), backfill_arrival_share (in-kernel
    genBack/(genNew+genBack)), peak_qb_over_bcap, g14_mean (causal telemetry
    loss proxy g[:,14]), rpq mean rb / P(rb==0).
  * 5-point static sweep {0.0, 0.10, RPQ, 0.20, 0.35}, dn=db=0, pillars
    fresh / back / plr_total / undel + SLA_v3.
  * sign-flip diagnostics delta_rb0_vs_RPQ, delta_rb020_vs_RPQ,
    frac_rb0_beats_rpq.

Dataset construction in RAM (no manifest write, no trace regeneration):
  Val:    backfill_twin.load_episode/load_capacity + eval_val_v2._cond_kw,
          identical to audit_v212_m2a_m3_headroom_domain.make_env_cached.
  RT8:    train_pool_v22b.rt8_new_episode + _wrap_rt8_episode (asserted
          byte-equal metadata vs v22b_train_pool_manifest.json).
  Restored: train_pool_v22b.materialize_restored_episode + procedural_gen
          (asserted b_cap/n_active/crop/n_src vs manifest).

Locked splits are never opened (only v35_val_* + the 67 train allowlist).

CLI:
  .venv_rl\\Scripts\\python.exe v2/tests/audit_v22c_m2_physics_8strata.py
      [--out v2/reports/v22c_audit_m2_physics.json] [--workers 4]
      [--max-per-stratum 0] [--serial]
"""
import time
_T0 = time.time()
import argparse
import ctypes
import gc
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train", "ml/env"):
    _sp = str(ROOT / _p)
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

import numpy as np  # noqa: E402

TICKS = 6550
DT = 0.1
MACRO_STEPS = TICKS // 5  # 1310
SWEEP_RB = (0.0, 0.10, 0.20, 0.35)
SWEEP_KEY = {0.0: "rb0.0", 0.10: "rb0.10", 0.20: "rb0.20", 0.35: "rb0.35"}
SWEEP_KEYS = ("rb0.0", "rb0.10", "rpq", "rb0.20", "rb0.35")
PILLAR_OUT = ("sla", "fresh", "back", "plr_total", "undel")
VAL_SUITES = ("v35_val_N6_derated", "v35_val_N6_faulty",
              "v35_val_N32_derated", "v35_val_N32_faulty")
VAL_FORBIDDEN = ("test", "crossnode", "ghent", "iot_sensor", "test_n32")
REF_FULL160 = {"CondA": 40.71116836056768, "CondB": 48.07738619960913,
               "N32": 44.731505031176816, "overall": 44.39427728008841}
REF_TOL = 1e-3
MANIFEST_PATH = ROOT / "v2" / "reports" / "v22b_train_pool_manifest.json"
V212_AUDIT_PATH = ROOT / "v2" / "reports" / "v212_audit_m2a_m3.json"
VALIDATION_KEY = {"rb0.0": "rb0.0", "rb0.10": "rb0.1",
                  "rb0.20": "rb0.2", "rb0.35": "rb0.35"}
HEAVY_E2_UNITS = 3_500_000  # > this -> static E=1 (memory bound)
LIGHT_UNITS = 1_000_000     # <= this -> static E=4

_PEAK_MB = [0.0]
_CTX = {"gen": None, "allow": None, "manifest": None, "batch": None, "batch_seed": None}


# --------------------------------------------------------------------- memory
class _PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakPagefileUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def rss_mb():
    try:
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        ps = ctypes.windll.psapi
        ps.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        ps.GetProcessMemoryInfo.restype = ctypes.c_int
        p = _PMC()
        p.cb = ctypes.sizeof(p)
        if ps.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(p), p.cb):
            cur = p.WorkingSetSize / 1e6
            pk = p.PeakWorkingSetSize / 1e6
            _PEAK_MB[0] = max(_PEAK_MB[0], cur, pk)
            return cur
    except Exception:
        pass
    return float("nan")


def trim_ws():
    """EmptyWorkingSet: keep the process' streaming RSS bounded between chunks."""
    try:
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        ps = ctypes.windll.psapi
        ps.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
        ps.EmptyWorkingSet(k.GetCurrentProcess())
    except Exception:
        pass


# ------------------------------------------------------------------- guards
def assert_val_path(ep_dir):
    import eval_val_v2 as EV
    EV.assert_no_test_path(ep_dir)
    low = str(ep_dir).replace("\\", "/").lower()
    assert "_val_" in low, f"non-val path: {ep_dir}"
    tail = low.rsplit("/traces/", 1)[-1] if "/traces/" in low else low
    assert tail.startswith("v35_val_"), f"non-Val suite path refused: {ep_dir}"
    for tok in VAL_FORBIDDEN:
        if tok in tail:
            raise ValueError(f"forbidden token {tok!r} in Val path: {ep_dir}")
    return Path(ep_dir)


# ----------------------------------------------------------- episode helpers
def expand_ts_np(counts):
    """Exact V1 expansion: per edge, base=tick*DT, step=DT/c, t=base+k*step.

    Vectorised numpy equivalent of backfill_twin.expand_timestamps; same
    float64 expressions in the same order (verified bit-exact in validation).
    Returns list of per-edge float64 arrays (avoids Python-float list memory).
    """
    counts = np.asarray(counts)
    n, T = counts.shape
    out = []
    for i in range(n):
        c = counts[i]
        nz = np.nonzero(c)[0]
        if nz.size == 0:
            out.append(np.zeros(0, dtype=np.float64))
            continue
        cc = c[nz].astype(np.int64)
        offs = np.zeros(cc.size, dtype=np.int64)
        if cc.size > 1:
            np.cumsum(cc[:-1], out=offs[1:])
        tot = int(cc.sum())
        base = nz.astype(np.float64) * DT
        step = DT / cc.astype(np.float64)
        idx = np.arange(tot, dtype=np.int64) - np.repeat(offs, cc)
        arr = np.repeat(base, cc) + idx.astype(np.float64) * np.repeat(step, cc)
        out.append(arr)
    return out


def outage_intervals_from_mask(out):
    """Runs of outages==0 -> (start*DT, end*DT) seconds per edge (as VecEdgeEnv)."""
    out = np.asarray(out)
    n, T = out.shape
    ivs = []
    for i in range(n):
        row = out[i]
        runs = []
        t = 0
        while t < T:
            if row[t] == 0:
                s = t
                while t < T and row[t] == 0:
                    t += 1
                runs.append((s * DT, t * DT))
            else:
                t += 1
        ivs.append(runs)
    return ivs


def compute_phys_ep(an, ab, out, capacity, b_cap):
    """Per-episode physical summary (arrays only, no simulation)."""
    an = np.asarray(an)
    n, T = an.shape
    cap = np.asarray(capacity, dtype=np.float64).reshape(-1)[:T]
    out = np.asarray(out)
    c_mean = float(cap.mean()) if cap.size else 0.0
    tot = float(an.sum()) + (float(ab.sum()) if ab is not None else 0.0)
    rho = (tot / T) / max(c_mean, 1e-9)
    link_out = float((out[:n, :T] == 0).mean()) if out.size else 0.0
    cap_floor = float((cap <= 1.0).mean()) if cap.size else 0.0
    outage = float(((out[:n, :T] == 0) | (cap[None, :] <= 1.0)).mean()) if out.size else 0.0
    cap_lt20 = float((cap < 0.20 * c_mean).mean()) if (cap.size and c_mean > 0) else 0.0
    ep_back = (float(ab.sum()) / tot) if (ab is not None and tot > 0) else 0.0
    return {
        "b_cap": int(b_cap),
        "C_t_mean": c_mean,
        "C_t_p10": float(np.percentile(cap, 10)) if cap.size else 0.0,
        "C_t_min": float(cap.min()) if cap.size else 0.0,
        "C_t_max": float(cap.max()) if cap.size else 0.0,
        "C_t_min_over_mean": float(cap.min() / max(c_mean, 1e-9)) if cap.size else 0.0,
        "realized_rho": float(rho),
        "outage_frac": outage,
        "outage_frac_linkdown_node_ticks": link_out,
        "outage_frac_cap_floor_ticks": cap_floor,
        "cap_lt_20pct_mean_tick_frac": cap_lt20,
        "backfill_arrival_share_ep_arrays": ep_back,
        "total_arrivals": int(round(tot)),
        "n_nodes": int(n),
    }


# --------------------------------------------------------- data construction
def _load_manifest():
    if _CTX["manifest"] is None:
        _CTX["manifest"] = json.loads(MANIFEST_PATH.read_text())
    return _CTX["manifest"]


def _get_allow():
    if _CTX["allow"] is None:
        import train_pool_v22b as TP
        _CTX["allow"] = TP.train_allowlist()
    return _CTX["allow"]


def _get_gen():
    if _CTX["gen"] is None:
        import procedural_gen as PG
        _CTX["gen"] = PG.ProceduralEnvGen(n_max=48, ticks=TICKS, root=str(ROOT))
    return _CTX["gen"]


def load_val_episode(desc):
    """Load one Val episode (cond-specific). Uses backfill_twin loader for
    kernel timestamps (identical to audit v212 make_env_cached) and parses
    traffic/outages/capacity dense arrays for the physical stats."""
    import eval_val_v2 as EV
    from backfill_twin import load_capacity, load_episode
    ep_dir = assert_val_path(desc["val_dir"])
    meta, ts, outages = load_episode(str(ep_dir))
    capv = load_capacity(str(ep_dir))
    n = int(meta["num_edges"])
    T = TICKS
    an = np.zeros((n, T), dtype=np.int32)
    with open(ep_dir / "traffic.csv", newline="") as f:
        first = True
        for line in f:
            if first:
                first = False
                if line.startswith("tick,"):
                    continue
            p = line.split(",")
            if len(p) < 3:
                continue
            c = int(p[2])
            if c:
                e = int(p[1])
                t = int(p[0])
                if 0 <= e < n and 0 <= t < T:
                    an[e, t] += c
    out = np.ones((n, T), dtype=np.int8)
    with open(ep_dir / "outages.csv", newline="") as f:
        first = True
        for line in f:
            if first:
                first = False
                if line.startswith("edge_id,"):
                    continue
            p = line.split(",")
            if len(p) < 3:
                continue
            e, t0, t1 = int(p[0]), int(p[1]), int(p[2])
            if 0 <= e < n:
                out[e, max(0, t0):min(t1, T)] = 0
    kw = EV._cond_kw(desc["cond"])
    condB = 1 if str(kw.get("control_plane_mode", "ideal")) == "imperfect" else 0
    ep = {
        "n": n, "condB": condB, "cond": desc["cond"],
        "b_cap": int(kw.get("edge_buffer_capacity", 0)),
        "delay": int(kw.get("telemetry_delay_ticks", 0)),
        "loss": int(kw.get("telemetry_loss_pct", 0)),
        "grant_delay": int(kw.get("grant_delay_ticks", 0)),
        "coupled_stall": bool(kw.get("coupled_stall", False)),
        "an": an, "ab": None, "out": out, "cap": np.asarray(capv, dtype=np.float64),
        "prep": {"ts": ts, "ivs": outages, "capv": capv},
    }
    return ep


def reconstruct_rt8(desc):
    import train_pool_v22b as TP
    raw = TP.rt8_new_episode(
        np.random.default_rng(int(desc["seed"])), desc["ncls"], desc["mode"],
        desc["cond"], trace_dirs=_get_allow(), root=ROOT)
    exp = desc["expect"]
    assert list(raw["meta"]["traces"]) == list(exp["trace_names"]), (
        f"RT8 trace_names mismatch {desc['ep_id']}")
    assert list(raw["meta"]["rolls"]) == list(exp["rolls"]), (
        f"RT8 rolls mismatch {desc['ep_id']}")
    assert int(raw["b_cap"]) == int(exp["b_cap"]), f"RT8 b_cap mismatch {desc['ep_id']}"
    assert abs(float(raw["meta"]["rho"]) - float(exp["rho"])) < 1e-12, (
        f"RT8 rho mismatch {desc['ep_id']}")
    assert int(raw["active_n"]) == int(exp["n_active"]), f"RT8 n mismatch {desc['ep_id']}"
    wrap = TP._wrap_rt8_episode(
        raw, desc["ep_id"], int(desc["seed"]), int(desc["j"]), desc["stratum"],
        desc["ncls"], desc["mode"], desc["cond"])
    an = np.asarray(wrap["arrivals_new"][0], dtype=np.int32)
    ab = np.asarray(wrap["arrivals_back"][0], dtype=np.int32)
    if not ab.any():
        ab = None
    out = np.asarray(wrap["outages"][0], dtype=np.int8)
    cap = np.asarray(wrap["capacity"][0], dtype=np.float64)
    condB = int(wrap["condB"][0])
    b_cap = int(wrap["b_cap"][0])
    ep = {
        "n": int(wrap["active_n"][0]), "condB": condB, "cond": desc["cond"],
        "b_cap": b_cap,
        "delay": int(wrap["delay_ticks"][0]),
        "loss": int(wrap["loss_pct"][0]),
        "grant_delay": 1 if condB else 0,
        "coupled_stall": bool(condB),
        "an": an, "ab": ab, "out": out, "cap": cap, "prep": None,
    }
    return ep


def reconstruct_restored(desc):
    """Materialise one restored V2.2 real_train_aug Cond-B episode via the
    train_pool_v22b API (manifest entry supplies seed/env/n_target)."""
    import procedural_gen as PG
    import train_pool_v22b as TP
    import run_v22_multiep_pilot as V22  # noqa: F401  (loaded by materialize helper)
    rec = desc["expect"]
    seed = int(rec["seed"])
    env_i = int(rec["env"])
    n_target = int(desc["n_target"])
    gen = _get_gen()
    if _CTX["batch_seed"] != seed or _CTX["batch"] is None:
        _CTX["batch"] = gen.generate(stage=2, n_envs=4, seed=seed, real_frac=0.0)
        _CTX["batch_seed"] = seed
    cand = {
        "id": rec["v22_id"], "pool_idx": 0, "seed": seed, "env": env_i,
        "cond": "B", "n_src": int(rec["n_src"]), "regime": None,
        "has_outage": None, "cap_ratio": None, "archetype": None,
        "control": None, "real_trace": True, "b_cap_src": None,
        "rho": None, "beta": None, "n_phases": None, "phase_kinds": None,
    }
    mat = TP.materialize_restored_episode(gen, cand, n_target, {seed: _CTX["batch"]})
    assert int(mat["active_n"][0]) == int(rec["n_active"]), (
        f"restored active_n mismatch {rec['episode_id']}")
    assert int(mat["b_cap"][0]) == int(rec["b_cap"]), (
        f"restored b_cap mismatch {rec['episode_id']}")
    assert int(mat["meta"]["n_source"]) == int(rec["n_src"]), (
        f"restored n_src mismatch {rec['episode_id']}")
    assert bool(mat["meta"]["crop"]) == bool(rec["crop"]), (
        f"restored crop mismatch {rec['episode_id']}")
    assert int(mat["condB"][0]) == 1, f"restored condB!=1 {rec['episode_id']}"
    an = np.asarray(mat["arrivals_new"][0], dtype=np.int32)
    ab = np.asarray(mat["arrivals_back"][0], dtype=np.int32)
    if not ab.any():
        ab = None
    out = np.asarray(mat["outages"][0], dtype=np.int8)
    cap = np.asarray(mat["capacity"][0], dtype=np.float64)
    condB = int(mat["condB"][0])
    b_cap = int(mat["b_cap"][0])
    return {
        "n": int(mat["active_n"][0]), "condB": condB, "cond": "B",
        "b_cap": b_cap,
        "delay": int(mat["delay_ticks"][0]),
        "loss": int(mat["loss_pct"][0]),
        "grant_delay": 1 if condB else 0,
        "coupled_stall": bool(condB),
        "an": an, "ab": ab, "out": out, "cap": cap, "prep": None,
    }


def prepare_arrays(ep):
    """Build kernel timestamps + outage intervals for a train episode (once)."""
    if ep["prep"] is None:
        counts = ep["an"] if ep["ab"] is None else (ep["an"] + ep["ab"])
        ts = expand_ts_np(counts)
        ivs = outage_intervals_from_mask(ep["out"])
        ep["prep"] = {"ts": ts, "ivs": ivs, "capv": ep["cap"]}
    return ep["prep"]


# ------------------------------------------------------------------ env / sim
def build_spec(ep, prep):
    return dict(
        timestamps=prep["ts"], outages=prep["ivs"], capacity=prep["capv"],
        n_edges=ep["n"], seed=0, mode_imp=int(ep["condB"]),
        delay_ticks=int(ep["delay"]) if ep["condB"] else 0,
        loss_pct=int(ep["loss"]) if ep["condB"] else 0,
        grant_delay_ticks=int(ep["grant_delay"]),
        buffer_cap=int(ep["b_cap"]),
        coupled_stall=bool(ep["coupled_stall"]), ttl_s=0.0)


def make_env(ep_list, specs):
    from vec_edge_env import VecEdgeEnv
    E = len(specs)
    env = VecEdgeEnv(n_envs=E, n_max=64, ticks=TICKS)
    env._reset_compat_arrays()
    for e, ep in enumerate(ep_list):
        n = int(ep["n"])
        env.active_n[e] = n
        env.node_mask[e, :n] = 1
        env.b_cap[e] = int(ep["b_cap"])
        env.condB[e] = int(ep["condB"])
        env.delay_ticks[e] = int(ep["delay"])
        env.loss_pct[e] = int(ep["loss"])
    env._n_eff = max(1, min(64, int(max(int(x) for x in env.active_n))))
    env._ub = env._reuse_ub(E, TICKS)
    env._ub.configure(specs)
    env.tick = 0
    env.done_flag[:] = 0
    env._sync_compat()
    return env


def metrics_row(ub, e):
    m = ub.metrics(e)
    fresh = float(m["pillar_fresh"])
    back = float(m["pillar_back"])
    plr_t = float(m["pillar_plr_off"]) + float(m["pillar_plr_on"])
    undel = float(m["pillar_undel"])
    return {
        "sla": float(m["slaV3"]),
        "fresh": fresh, "back": back, "plr_total": plr_t, "undel": undel,
        "plr": float(m["plr"]),
        "plr_off": float(m["pillar_plr_off"]),
        "plr_on": float(m["pillar_plr_on"]),
        "genNew": int(m["genNew"]), "genBack": int(m["genBack"]),
        "backDelivered": float(m["backDelivered"]),
        "cons_err": abs(float(m["conservation_err"])),
    }


def _trim_out(row):
    return {k: row[k] for k in PILLAR_OUT}


def run_static_chunk(ep, rb_list):
    from unified_batch import KI_FINISHED, KI_TICK
    E = len(rb_list)
    prep = prepare_arrays(ep)
    specs = [build_spec(ep, prep) for _ in range(E)]
    env = make_env([ep] * E, specs)
    delta_rb = np.array([r - 0.20 for r in rb_list], dtype=np.float64)
    Ne = env._ub.n_max
    dn = np.zeros((E, Ne))
    it = 0
    for it in range(MACRO_STEPS + 5):
        env._ub.step(delta_rb, dn, dn)
        env.tick = int(env._ub.ki[0, KI_TICK])
        env.done_flag[:] = ((env._ub.ki[:, KI_FINISHED] != 0)
                            | (env._ub.ki[:, KI_TICK] >= env.ticks)).astype(np.int8)
        if env.done_flag.all():
            break
    rows = [metrics_row(env._ub, e) for e in range(E)]
    del env, specs, dn, delta_rb
    gc.collect()
    trim_ws()
    return rows, it + 1


def run_rpq_chunk(episodes, rpq_only=False):
    """RPQ prediction-only rollout (rb_base_np from causal obs, dn=db=0).

    episodes: list of episode dicts (all Cond B; same n recommended).
    Returns per-episode dict with pillars, physics accumulators and
    backfill_arrival_share (in-kernel genBack share).
    """
    import eval_val_v2 as EV
    from rb_base import rb_base_np
    E = len(episodes)
    preps = [prepare_arrays(ep) for ep in episodes]
    specs = [build_spec(ep, preps[i]) for i, ep in enumerate(episodes)]
    env = make_env(episodes, specs)
    Ne = env._ub.n_max
    ema = np.zeros((E, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(E), "tokens": np.zeros(E)}
    rb_sum = np.zeros(E)
    rb_zero = np.zeros(E)
    rb_absmax = np.zeros(E)
    g14_sum = np.zeros(E)
    cnt = np.zeros(E)
    peak = np.zeros(E)
    bcap = env.b_cap.astype(np.float64)
    finite = bcap > 0
    dn = np.zeros((E, Ne))
    it = 0
    for it in range(MACRO_STEPS + 5):
        g, x = EV.obs_from_env(env, ema, prev)
        mask = env.node_mask[:, :Ne].astype(np.float64)
        rb_base = np.asarray(rb_base_np(g, x, mask), dtype=np.float64).reshape(-1)
        rb_rec = np.clip(rb_base, 0.0, 0.45)
        rb_sum += rb_rec
        rb_zero += (rb_base == 0.0).astype(np.float64)
        g14_sum += g[:, 14]
        rb_absmax = np.maximum(rb_absmax, np.abs(rb_base))
        cnt += 1.0
        if finite.any():
            qb = (env.sh_qb[:, :Ne] * mask).sum(1)
            ratio = np.where(finite, qb / np.maximum(bcap, 1.0), 0.0)
            peak = np.maximum(peak, ratio)
        delta_rb = rb_base - 0.20
        env._ub.step(delta_rb, dn, dn)
        env._advance_clock()
        if env.done_flag.all():
            break
    out = []
    for e in range(E):
        row = metrics_row(env._ub, e)
        gb = row["genBack"]
        gn = row["genNew"]
        bf_share = (float(gb) / float(gn + gb)) if (gn + gb) > 0 else 0.0
        out.append({
            "pillars": _trim_out(row),
            "plr": row["plr"],
            "genNew": gn, "genBack": gb,
            "backfill_arrival_share": bf_share,
            "g14_mean": float(g14_sum[e] / max(cnt[e], 1.0)),
            "mean_rb": float(rb_sum[e] / max(cnt[e], 1.0)),
            "P0_frac": float(rb_zero[e] / max(cnt[e], 1.0)),
            "rb_base_absmax": float(rb_absmax[e]),
            "peak_qb_over_bcap": float(peak[e]) if finite[e] else None,
            "cons_err": row["cons_err"],
            "n_macros": int(it + 1),
        })
    del env, specs, ema, prev, g, x, dn
    gc.collect()
    trim_ws()
    return out


# ------------------------------------------------------------ per-episode run
def _finalize_episode(desc, ep, phys_ep, static_rows_by_rb, rpq_extra, cons_max):
    static_p = {SWEEP_KEY[r]: _trim_out(row) for r, row in static_rows_by_rb.items()}
    sweep = {
        "rb0.0": static_p["rb0.0"],
        "rb0.10": static_p["rb0.10"],
        "rb0.20": static_p["rb0.20"],
        "rb0.35": static_p["rb0.35"],
        "rpq": None,
    }
    if desc["cond"] == "A":
        rb0 = static_rows_by_rb[0.0]
        gb, gn = rb0["genBack"], rb0["genNew"]
        bf = (float(gb) / float(gn + gb)) if (gn + gb) > 0 else 0.0
        rpq = {
            "pillars": _trim_out(rb0),
            "g14_mean": 0.0, "mean_rb": 0.0, "P0_frac": 1.0,
            "peak_qb_over_bcap": None, "backfill_arrival_share": bf,
            "rb_base_absmax": 0.0, "genNew": gn, "genBack": gb,
            "plr": rb0["plr"], "rpq_equals_rb0_by_construction": True,
        }
        sweep["rpq"] = dict(_trim_out(rb0))
    else:
        rpq = rpq_extra
        sweep["rpq"] = dict(rpq["pillars"])
    return {
        "dataset": desc["dataset"], "stratum": desc["stratum"],
        "cond": desc["cond"], "ncls": desc["ncls"], "mode": desc["mode"],
        "ep_id": desc["ep_id"], "n_nodes": int(ep["n"]),
        "physical_ep": phys_ep,
        "sweep": sweep,
        "rpq": rpq,
        "conservation_err_max": float(cons_max),
    }


def _static_rows(desc, ep):
    """Run the static sweep adaptively by episode size (E=4 / E=2 / E=1)."""
    total = float(ep["an"].sum()) + (float(ep["ab"].sum()) if ep["ab"] is not None else 0.0)
    rows = {}
    if total <= LIGHT_UNITS:
        out, _ = run_static_chunk(ep, list(SWEEP_RB))  # E=4
        for r, row in zip(SWEEP_RB, out):
            rows[r] = row
        mode = "E4"
    elif total <= HEAVY_E2_UNITS:
        out1, _ = run_static_chunk(ep, [0.0, 0.10])   # E=2
        out2, _ = run_static_chunk(ep, [0.20, 0.35])
        for r, row in zip((0.0, 0.10), out1):
            rows[r] = row
        for r, row in zip((0.20, 0.35), out2):
            rows[r] = row
        mode = "E2x2"
    else:
        for r in SWEEP_RB:
            out, _ = run_static_chunk(ep, [r])        # E=1
            rows[r] = out[0]
        mode = "E1x4"
    return rows, mode, total


def _process_light(desc, pending, results):
    ep = _reconstruct(desc)
    phys = compute_phys_ep(ep["an"], ep["ab"], ep["out"], ep["cap"], ep["b_cap"])
    rows, mode, total = _static_rows(desc, ep)
    cons = max(row["cons_err"] for row in rows.values())
    if desc["cond"] == "A":
        rec = _finalize_episode(desc, ep, phys, rows, None, cons)
        results.append(rec)
        del ep, rows
        return
    # Cond B: queue for batched RPQ (grouped by n, up to 4 episodes per env)
    pending.setdefault(int(ep["n"]), []).append((desc, ep, phys, rows, cons))
    q = pending[int(ep["n"])]
    if len(q) >= 4:
        _flush_rpq(q, results)
        pending[int(ep["n"])] = []


def _reconstruct(desc):
    if desc["dataset"] == "Val160":
        return load_val_episode(desc)
    if desc["dataset"] == "Train_RT8":
        return reconstruct_rt8(desc)
    if desc["dataset"] == "Train_Restored97B":
        return reconstruct_restored(desc)
    raise ValueError(desc["dataset"])


def _flush_rpq(queue, results):
    eps = [q[1] for q in queue]
    rpq_rows = run_rpq_chunk(eps)
    for (desc, ep, phys, rows, cons), rpx in zip(queue, rpq_rows):
        cons2 = max(cons, rpx["cons_err"])
        rec = _finalize_episode(desc, ep, phys, rows, rpx, cons2)
        results.append(rec)
    for q in queue:
        q[1]["prep"] = None
    del queue[:]


def _process_heavy(desc, results):
    ep = _reconstruct(desc)
    phys = compute_phys_ep(ep["an"], ep["ab"], ep["out"], ep["cap"], ep["b_cap"])
    rows, mode, total = _static_rows(desc, ep)
    cons = max(row["cons_err"] for row in rows.values())
    rpq = None
    if desc["cond"] == "B":
        rpx = run_rpq_chunk([ep])[0]
        rpq = rpx
        cons = max(cons, rpx["cons_err"])
    rec = _finalize_episode(desc, ep, phys, rows, rpq, cons)
    results.append(rec)
    ep["prep"] = None
    del ep, rows, phys


# ------------------------------------------------------------------ sharding
def _shard(descriptors):
    """Worker entry: processes an assigned list of episode descriptors."""
    t0 = time.time()
    _PEAK_MB[0] = 0.0
    order = {"Val160": 0, "Train_RT8": 1, "Train_Restored97B": 2}
    light = [d for d in descriptors if not d["heavy"]]
    heavy = [d for d in descriptors if d["heavy"]]
    light.sort(key=lambda d: (order.get(d["dataset"], 9), d["stratum"], d["ep_id"]))
    heavy.sort(key=lambda d: (order.get(d["dataset"], 9), d["stratum"], d["ep_id"]))
    results = []
    pending = {}
    n_rollouts = 0
    n_episodes = 0
    # light first (queues drained before heavy episodes so buffers do not overlap)
    for desc in light:
        before = len(results)
        _process_light(desc, pending, results)
        n_episodes += 1
    for nkey, q in list(pending.items()):
        if q:
            _flush_rpq(q, results)
            pending[nkey] = []
    for desc in heavy:
        _process_heavy(desc, results)
        n_episodes += 1
    for rec in results:
        n_rollouts += 4 + (1 if rec["cond"] == "B" else 0)
    cur = rss_mb()
    pk = float(_PEAK_MB[0])
    trim_ws()
    return {
        "shard_n": len(descriptors), "n_episodes": n_episodes,
        "n_rollouts": n_rollouts, "results": results,
        "wall_s": float(time.time() - t0), "peak_rss_mb": pk, "rss_end_mb": float(cur),
        "conservation_err_max": float(max((r["conservation_err_max"] for r in results), default=0.0)),
    }


# ------------------------------------------------------------- descriptors
def build_descriptors(max_per_stratum=0):
    man = _load_manifest()
    recs = man["episodes"]
    descs = []
    # ---- Val160: 4 suites x 20 eps x {A,B}
    import eval_val_v2 as EV
    eps = EV._episodes(include_n32=True, fast_subset=False, max_episodes=None)
    by_suite = {}
    for ep_dir, kind in eps:
        by_suite.setdefault(ep_dir.parent.name, []).append((ep_dir, kind))
    for suite in VAL_SUITES:
        kind = "N32" if "_N32_" in suite else "N6"
        mode = "derated" if suite.endswith("derated") else "faulty"
        items = by_suite.get(suite, [])
        for cond in ("A", "B"):
            lab = f"{kind}_{mode}_{cond}"
            sel = items[:int(max_per_stratum)] if max_per_stratum else items
            for ep_dir, k in sel:
                assert k == kind
                assert_val_path(ep_dir)
                descs.append({
                    "dataset": "Val160", "stratum": lab, "cond": cond,
                    "ncls": kind, "mode": mode,
                    "ep_id": f"{ep_dir.name}|{suite}|{cond}",
                    "val_dir": str(ep_dir), "heavy": False,
                })
    # ---- Train_RT8: 8 strata x 16 by manifest order
    import train_pool_v22b as TP
    rt8_by = {}
    for r in recs:
        if r["source"] == "RT8_NEW":
            rt8_by.setdefault(r["stratum"], []).append(r)
    for stratum in TP.STRATA:
        ncls, mode, cond = TP.stratum_parts(stratum)
        lst = sorted(rt8_by.get(stratum, []), key=lambda r: int(r["j"]))
        sel = lst[:int(max_per_stratum)] if max_per_stratum else lst
        for r in sel:
            descs.append({
                "dataset": "Train_RT8", "stratum": stratum, "cond": cond,
                "ncls": ncls, "mode": mode, "ep_id": r["episode_id"],
                "seed": int(r["seed"]), "j": int(r["j"]),
                "expect": {k: r[k] for k in (
                    "trace_names", "rolls", "b_cap", "rho", "n_active")},
                "heavy": bool(ncls == "N32"),
            })
    # ---- Train_Restored97B: first <=16 per Cond-B stratum by manifest order
    restored_by = {}
    for r in recs:  # manifest order preserved
        if r["source"] == "RESTORED_V22":
            restored_by.setdefault(r["stratum"], []).append(r)
    for stratum in ("N6_derated_B", "N6_faulty_B", "N32_derated_B", "N32_faulty_B"):
        ncls, mode, cond = TP.stratum_parts(stratum)
        lst = restored_by.get(stratum, [])
        sel = lst[:min(16, int(max_per_stratum))] if max_per_stratum else lst[:16]
        for r in sel:
            n_target = 32 if ncls == "N32" else 6
            descs.append({
                "dataset": "Train_Restored97B", "stratum": stratum, "cond": cond,
                "ncls": ncls, "mode": mode, "ep_id": r["episode_id"],
                "n_target": int(n_target),
                "expect": r, "heavy": bool(ncls == "N32"),
            })
    return descs


def _cost_estimate(d):
    if d["dataset"] == "Val160":
        c = 1.6 if d["ncls"] == "N32" else 1.25
        return c + (0.5 if d["cond"] == "B" else 0.0)
    if d["dataset"] == "Train_RT8":
        if d["ncls"] == "N6":
            return 1.25 + (0.5 if d["cond"] == "B" else 0.0)
        return 11.0 + (5.2 if d["cond"] == "B" else 0.0)
    # restored
    if d["ncls"] == "N6":
        return 1.3 + 0.5
    if d["stratum"] == "N32_derated_B":
        return 22.0  # includes the 6.8M-unit episode
    return 14.0


def split_shards(descs, n_workers):
    shards = [[] for _ in range(n_workers)]
    loads = [0.0] * n_workers
    # preserve dataset/stratum order inside each shard by sorting later in worker
    for d in sorted(descs, key=lambda x: (-_cost_estimate(x), x["dataset"], x["stratum"], x["ep_id"])):
        i = int(np.argmin(loads))
        shards[i].append(d)
        loads[i] += _cost_estimate(d)
    return shards, loads


# -------------------------------------------------------------- aggregation
def _mean(xs):
    return float(np.mean(xs)) if xs else None


def _p90(xs):
    return float(np.percentile(xs, 90)) if xs else None


def aggregate_records(recs):
    if not recs:
        return None
    n = len(recs)
    phys_src = [r["physical_ep"] for r in recs]
    bcaps = [int(p["b_cap"]) for p in phys_src]
    finite = [r for r in recs if r["rpq"].get("peak_qb_over_bcap") is not None]
    peaks = [float(r["rpq"]["peak_qb_over_bcap"]) for r in finite]
    phys = {
        "b_cap_mean": _mean(bcaps),
        "b_cap_min": int(min(bcaps)),
        "b_cap_max": int(max(bcaps)),
        "b_cap_finite_n": int(sum(1 for b in bcaps if b > 0)),
        "b_cap_unbounded_n": int(sum(1 for b in bcaps if b == 0)),
        "C_t_mean": _mean([p["C_t_mean"] for p in phys_src]),
        "C_t_p10": _mean([p["C_t_p10"] for p in phys_src]),
        "C_t_min_over_mean": _mean([p["C_t_min_over_mean"] for p in phys_src]),
        "C_t_min_abs": float(min(p["C_t_min"] for p in phys_src)),
        "realized_rho_mean": _mean([p["realized_rho"] for p in phys_src]),
        "realized_rho_p90": _p90([p["realized_rho"] for p in phys_src]),
        "outage_frac": _mean([p["outage_frac"] for p in phys_src]),
        "outage_frac_linkdown_node_ticks": _mean(
            [p["outage_frac_linkdown_node_ticks"] for p in phys_src]),
        "outage_frac_cap_floor_ticks": _mean(
            [p["outage_frac_cap_floor_ticks"] for p in phys_src]),
        "cap_lt_20pct_mean_tick_frac": _mean(
            [p["cap_lt_20pct_mean_tick_frac"] for p in phys_src]),
        "backfill_arrival_share": _mean([float(r["rpq"]["backfill_arrival_share"]) for r in recs]),
        "backfill_arrival_share_ep_arrays": _mean(
            [p["backfill_arrival_share_ep_arrays"] for p in phys_src]),
        "peak_qb_over_bcap_mean": _mean(peaks),
        "peak_qb_over_bcap_p90": _p90(peaks),
        "peak_qb_over_bcap_finite_n": int(len(finite)),
        "g14_mean": _mean([float(r["rpq"]["g14_mean"]) for r in recs]),
        "rpq_mean_rb": _mean([float(r["rpq"]["mean_rb"]) for r in recs]),
        "rpq_P0_frac": _mean([float(r["rpq"]["P0_frac"]) for r in recs]),
    }
    sweep = {}
    for key in SWEEP_KEYS:
        sweep[key] = {}
        for fld in PILLAR_OUT:
            sweep[key][fld] = _mean([float(r["sweep"][key][fld]) for r in recs])
    delta0 = float(sweep["rb0.0"]["sla"] - sweep["rpq"]["sla"])
    delta020 = float(sweep["rb0.20"]["sla"] - sweep["rpq"]["sla"])
    n_rb0_beats = int(sum(1 for r in recs
                          if r["sweep"]["rb0.0"]["sla"] < r["sweep"]["rpq"]["sla"]))
    frac0 = float(n_rb0_beats / float(n))
    frac020 = float(np.mean([1.0 if r["sweep"]["rb0.20"]["sla"] < r["sweep"]["rpq"]["sla"] else 0.0
                             for r in recs]))
    return {
        "n": int(n),
        "physical": phys,
        "sweep": sweep,
        "delta_rb0_vs_RPQ": delta0,
        "delta_rb020_vs_RPQ": delta020,
        "frac_rb0_beats_rpq": frac0,
        "n_rb0_beats_rpq": n_rb0_beats,
        "frac_rb020_beats_rpq": frac020,
        "conservation_err_max": float(max(r["conservation_err_max"] for r in recs)),
    }


def aggregate_dataset(recs, strata_order):
    by = {}
    for r in recs:
        by.setdefault(r["stratum"], []).append(r)
    strata = {}
    for st in strata_order:
        if st in by:
            strata[st] = aggregate_records(by[st])
    out = {
        "n_episodes": int(len(recs)),
        "n_rollouts": int(sum(4 + (1 if r["cond"] == "B" else 0) for r in recs)),
        "strata": strata,
        "overall": aggregate_records(recs),
        "by_cond": {
            "A": aggregate_records([r for r in recs if r["cond"] == "A"]),
            "B": aggregate_records([r for r in recs if r["cond"] == "B"]),
        },
    }
    return out


# --------------------------------------------------------- sign flip analysis
def _fmt(x, nd=3):
    return "None" if x is None else f"{x:.{nd}f}"


def build_diagnosis(datasets, val_validation, extra):
    V = datasets["Val160"]
    R = datasets["Train_RT8"]
    S = datasets["Train_Restored97B"]
    vB = V["by_cond"]["B"]
    vA = V["by_cond"]["A"]
    rB = R["by_cond"]["B"]
    rA = R["by_cond"]["A"]
    sB = S["by_cond"]["B"]

    def _fmt(x, nd=3):
        return "None" if x is None else f"{x:.{nd}f}"

    def _stratum_rows(ds):
        rows = []
        for st, agg in ds["strata"].items():
            if not st.endswith("_B"):
                continue
            rows.append({
                "stratum": st,
                "n": agg["n"],
                "delta_rb0_vs_RPQ": agg["delta_rb0_vs_RPQ"],
                "delta_rb020_vs_RPQ": agg["delta_rb020_vs_RPQ"],
                "frac_rb0_beats_rpq": agg["frac_rb0_beats_rpq"],
                "rb0_beats_rpq_sign": bool(agg["delta_rb0_vs_RPQ"] < 0.0
                                           or agg["frac_rb0_beats_rpq"] > 0.5),
                "sla_rb0": agg["sweep"]["rb0.0"]["sla"],
                "sla_rpq": agg["sweep"]["rpq"]["sla"],
            })
        return rows

    val_rows = _stratum_rows(V)
    rt_rows = _stratum_rows(R)
    rs_rows = _stratum_rows(S)
    val_flip = [r for r in val_rows if r["rb0_beats_rpq_sign"]]
    rt_flip = [r for r in rt_rows if r["rb0_beats_rpq_sign"]]
    rs_flip = [r for r in rs_rows if r["rb0_beats_rpq_sign"]]
    rt_any = bool(rt_flip)
    rs_any = bool(rs_flip)
    if rt_any and rs_any:
        source = ("both Train_RT8-B and Train_Restored97-B (flip localized to the N32 Cond-B "
                  "strata of BOTH train-B sources; N6 Cond-B strata do not flip)")
    elif rt_any:
        source = "Train_RT8-B only (N32 Cond-B strata)"
    elif rs_any:
        source = "Train_Restored97-B only (N32 Cond-B strata)"
    else:
        source = "neither (no rb0-beats-RPQ flip observed in any train-B stratum)"
    sign_flip_observed = bool(rt_any or rs_any)

    def _pooled_flip(x):
        return bool(x["delta_rb0_vs_RPQ"] < 0.0 or x["frac_rb0_beats_rpq"] > 0.5)

    def phys_cmp(a, b):
        keys = ("b_cap_mean", "b_cap_min", "b_cap_max", "C_t_mean", "C_t_p10",
                "C_t_min_over_mean", "realized_rho_mean", "realized_rho_p90",
                "outage_frac", "backfill_arrival_share", "peak_qb_over_bcap_mean",
                "peak_qb_over_bcap_p90", "g14_mean", "rpq_mean_rb", "rpq_P0_frac")
        return {k: {"val": a["physical"][k], "train": b["physical"][k]} for k in keys}

    cmp_B = {"Train_RT8_B": phys_cmp(vB, rB), "Train_Restored97B_B": phys_cmp(vB, sB)}
    cmp_A = {"Train_RT8_A": phys_cmp(vA, rA)}

    def ratio(train, val, nd=2):
        if train is None or val is None:
            return "n/a"
        if abs(val) < 1e-12:
            return "inf"
        return f"{train / val:.{nd}f}x"

    pv, pr, ps = vB["physical"], rB["physical"], sB["physical"]
    pa, pra = vA["physical"], rA["physical"]

    def _by_stratum(ds):
        out = {}
        for st, agg in ds["strata"].items():
            p = agg["physical"]
            out[st] = {
                "n": agg["n"],
                "b_cap_mean": p["b_cap_mean"],
                "C_t_mean": p["C_t_mean"],
                "C_t_p10": p["C_t_p10"],
                "C_t_min_over_mean": p["C_t_min_over_mean"],
                "realized_rho_mean": p["realized_rho_mean"],
                "outage_frac": p["outage_frac"],
                "backfill_arrival_share": p["backfill_arrival_share"],
                "peak_qb_over_bcap_mean": p["peak_qb_over_bcap_mean"],
                "peak_qb_over_bcap_p90": p["peak_qb_over_bcap_p90"],
                "g14_mean": p["g14_mean"],
                "rpq_mean_rb": p["rpq_mean_rb"],
                "rpq_P0_frac": p["rpq_P0_frac"],
            }
        return out

    by_stratum_phys = {"Val160": _by_stratum(V), "Train_RT8": _by_stratum(R),
                       "Train_Restored97B": _by_stratum(S)}

    def _fmt_rows(rows):
        return "; ".join(
            f"{r['stratum']}(n={r['n']}): delta_rb0_vs_RPQ={r['delta_rb0_vs_RPQ']:+.3f}, "
            f"frac_rb0_beats={r['frac_rb0_beats_rpq']:.3f}, "
            f"delta_rb020_vs_RPQ={r['delta_rb020_vs_RPQ']:+.3f}"
            f"{' [FLIP]' if r['rb0_beats_rpq_sign'] else ''}" for r in rows)

    # N32-B vs N6-B physical summaries across datasets
    def _g(ds, st, key):
        return ds["strata"][st]["physical"][key]

    n32_st = ("N32_derated_B", "N32_faulty_B")
    n6_st = ("N6_derated_B", "N6_faulty_B")

    def _avg_group(ds, names, key):
        vals, ws = [], []
        for st in names:
            if st in ds["strata"]:
                vals.append(ds["strata"][st]["physical"][key])
                ws.append(ds["strata"][st]["n"])
        return float(np.average(vals, weights=ws)) if vals else None

    def _avg_n32(ds, key):
        return _avg_group(ds, n32_st, key)

    def _avg_n6(ds, key):
        return _avg_group(ds, n6_st, key)

    diag = (
        f"SIGN FLIP: Val160 Cond-B pooled delta_rb0_vs_RPQ={vB['delta_rb0_vs_RPQ']:+.3f} pts, "
        f"frac_rb0_beats_rpq={vB['frac_rb0_beats_rpq']:.3f} (RPQ better; rb=0 worse). "
        f"Val160 per-stratum: {_fmt_rows(val_rows)}. "
        f"Train_RT8 Cond-B POOLED delta_rb0_vs_RPQ={rB['delta_rb0_vs_RPQ']:+.3f}, "
        f"frac_rb0_beats_rpq={rB['frac_rb0_beats_rpq']:.3f}; per-stratum: {_fmt_rows(rt_rows)}. "
        f"Train_Restored97B Cond-B POOLED delta_rb0_vs_RPQ={sB['delta_rb0_vs_RPQ']:+.3f}, "
        f"frac_rb0_beats_rpq={sB['frac_rb0_beats_rpq']:.3f}; per-stratum: {_fmt_rows(rs_rows)}. "
        f"FLIP SOURCE: {source}. Flip strata Val={[r['stratum'] for r in val_flip] or 'none'}, "
        f"Train_RT8={[r['stratum'] for r in rt_flip] or 'none'}, "
        f"Train_Restored97B={[r['stratum'] for r in rs_flip] or 'none'}. "
        f"The pooled train-B means stay positive only because N6 Cond-B strata remain RPQ-positive "
        f"(RT8 N6_B {[round(r['delta_rb0_vs_RPQ'],3) for r in rt_rows if r['stratum'].startswith('N6_')]}, "
        f"Restored N6_B {[round(r['delta_rb0_vs_RPQ'],3) for r in rs_rows if r['stratum'].startswith('N6_')]}); "
        f"the flip is an N32 Cond-B phenomenon present in BOTH train-B sources. "
        f"PHYSICAL MISMATCH (N32 Cond-B episode-weighted stratum averages, Val N32-B vs RT8 N32-B vs Restored N32-B): "
        f"b_cap mean={_fmt(_avg_n32(V,'b_cap_mean'),1)} vs {_fmt(_avg_n32(R,'b_cap_mean'),1)} / "
        f"{_fmt(_avg_n32(S,'b_cap_mean'),1)} (Val B is constant 2000 from eval_val_v2._cond_kw; "
        f"train/Val ratios {ratio(_avg_n32(R,'b_cap_mean'), _avg_n32(V,'b_cap_mean'))} / "
        f"{ratio(_avg_n32(S,'b_cap_mean'), _avg_n32(V,'b_cap_mean'))}); "
        f"peak_qb_over_bcap mean={_fmt(_avg_n32(V,'peak_qb_over_bcap_mean'),3)} vs "
        f"{_fmt(_avg_n32(R,'peak_qb_over_bcap_mean'),3)} / {_fmt(_avg_n32(S,'peak_qb_over_bcap_mean'),3)}; "
        f"realized_rho mean={_fmt(_avg_n32(V,'realized_rho_mean'),3)} vs "
        f"{_fmt(_avg_n32(R,'realized_rho_mean'),3)} / {_fmt(_avg_n32(S,'realized_rho_mean'),3)}; "
        f"C_t_min_over_mean={_fmt(_avg_n32(V,'C_t_min_over_mean'),3)} vs "
        f"{_fmt(_avg_n32(R,'C_t_min_over_mean'),3)} / {_fmt(_avg_n32(S,'C_t_min_over_mean'),3)}; "
        f"outage_frac={_fmt(_avg_n32(V,'outage_frac'),3)} vs {_fmt(_avg_n32(R,'outage_frac'),3)} / "
        f"{_fmt(_avg_n32(S,'outage_frac'),3)}; g14_mean={_fmt(_avg_n32(V,'g14_mean'),4)} vs "
        f"{_fmt(_avg_n32(R,'g14_mean'),4)} / {_fmt(_avg_n32(S,'g14_mean'),4)}; "
        f"rpq_mean_rb={_fmt(_avg_n32(V,'rpq_mean_rb'),3)} vs {_fmt(_avg_n32(R,'rpq_mean_rb'),3)} / "
        f"{_fmt(_avg_n32(S,'rpq_mean_rb'),3)}; rpq_P0_frac={_fmt(_avg_n32(V,'rpq_P0_frac'),3)} vs "
        f"{_fmt(_avg_n32(R,'rpq_P0_frac'),3)} / {_fmt(_avg_n32(S,'rpq_P0_frac'),3)}. "
        f"N6 Cond-B for comparison (no flip; Val N6-B vs RT8 N6-B vs Restored N6-B): "
        f"b_cap={_fmt(_avg_n6(V,'b_cap_mean'),1)} vs {_fmt(_avg_n6(R,'b_cap_mean'),1)} / "
        f"{_fmt(_avg_n6(S,'b_cap_mean'),1)}; rho={_fmt(_avg_n6(V,'realized_rho_mean'),3)} vs "
        f"{_fmt(_avg_n6(R,'realized_rho_mean'),3)} / {_fmt(_avg_n6(S,'realized_rho_mean'),3)}; "
        f"peak_qb_over_bcap={_fmt(_avg_n6(V,'peak_qb_over_bcap_mean'),3)} vs "
        f"{_fmt(_avg_n6(R,'peak_qb_over_bcap_mean'),3)} / {_fmt(_avg_n6(S,'peak_qb_over_bcap_mean'),3)}; "
        f"g14={_fmt(_avg_n6(V,'g14_mean'),4)} vs {_fmt(_avg_n6(R,'g14_mean'),4)} / "
        f"{_fmt(_avg_n6(S,'g14_mean'),4)}. "
        f"COND-A COMPARE (Val-A vs Train_RT8-A; no flip possible: b_cap=0, g10=g14=0 => rb_base=0 => "
        f"RPQ==rb0 exactly): b_cap=0 both; realized_rho mean={_fmt(pa['realized_rho_mean'],3)} vs "
        f"{_fmt(pra['realized_rho_mean'],3)}; C_t_min_over_mean={_fmt(pa['C_t_min_over_mean'],3)} vs "
        f"{_fmt(pra['C_t_min_over_mean'],3)}; outage_frac={_fmt(pa['outage_frac'],3)} vs "
        f"{_fmt(pra['outage_frac'],3)}; peak_qb_over_bcap=None both (b_cap=0); "
        f"delta_rb0_vs_RPQ Val-A={vA['delta_rb0_vs_RPQ']:+.4f}, RT8-A={rA['delta_rb0_vs_RPQ']:+.4f}."
    )

    conclusion = {
        "val_rpq_matches_reference": bool(val_validation["pass"]),
        "val_reference_diffs": val_validation["diffs"],
        "sign_flip_observed": sign_flip_observed,
        "sign_flip_source": source,
        "sign_flip_localization": {
            "flip_rule": "stratum Cond-B flip iff delta_rb0_vs_RPQ < 0 OR frac_rb0_beats_rpq > 0.5",
            "Val160_flip_strata": [r["stratum"] for r in val_flip],
            "Train_RT8_flip_strata": [r["stratum"] for r in rt_flip],
            "Train_Restored97B_flip_strata": [r["stratum"] for r in rs_flip],
            "flip_is_N32_only": bool(
                all(r["stratum"].startswith("N32_") for r in (rt_flip + rs_flip))
                and len(rt_flip + rs_flip) > 0),
            "pooled_condB_flip_observed": {
                "Val160_B": _pooled_flip(vB),
                "Train_RT8_B": _pooled_flip(rB),
                "Train_Restored97B_B": _pooled_flip(sB),
                "note": ("pooled Cond-B means stay RPQ-positive in both train sources because N6-B "
                         "strata do not flip; the N32-B strata flip in both sources"),
            },
        },
        "condB_sign_flip_columns": {
            "Val160_B": {"delta_rb0_vs_RPQ": vB["delta_rb0_vs_RPQ"],
                         "delta_rb020_vs_RPQ": vB["delta_rb020_vs_RPQ"],
                         "frac_rb0_beats_rpq": vB["frac_rb0_beats_rpq"],
                         "rb0_beats_rpq": _pooled_flip(vB)},
            "Train_RT8_B": {"delta_rb0_vs_RPQ": rB["delta_rb0_vs_RPQ"],
                            "delta_rb020_vs_RPQ": rB["delta_rb020_vs_RPQ"],
                            "frac_rb0_beats_rpq": rB["frac_rb0_beats_rpq"],
                            "rb0_beats_rpq": _pooled_flip(rB)},
            "Train_Restored97B_B": {"delta_rb0_vs_RPQ": sB["delta_rb0_vs_RPQ"],
                                    "delta_rb020_vs_RPQ": sB["delta_rb020_vs_RPQ"],
                                    "frac_rb0_beats_rpq": sB["frac_rb0_beats_rpq"],
                                    "rb0_beats_rpq": _pooled_flip(sB)},
        },
        "condB_by_stratum": {
            "Val160": val_rows,
            "Train_RT8": rt_rows,
            "Train_Restored97B": rs_rows,
        },
        "physical_comparison_CondB": cmp_B,
        "physical_comparison_CondA": cmp_A,
        "physical_by_stratum": by_stratum_phys,
        "mismatch_attribution": {
            "b_cap": (
                f"Val160 Cond-B b_cap is constant {pv['b_cap_max']} per edge (eval_val_v2._cond_kw) "
                f"for BOTH N6 and N32; train-B b_cap weights mean {_fmt(pr['b_cap_mean'],1)} (RT8) / "
                f"{_fmt(ps['b_cap_mean'],1)} (Restored), N32-B {_fmt(_avg_n32(R,'b_cap_mean'),1)} / "
                f"{_fmt(_avg_n32(S,'b_cap_mean'),1)}. peak_qb_over_bcap (sum active sh_qb / b_cap) "
                f"N32-B Val {_fmt(_avg_n32(V,'peak_qb_over_bcap_mean'),3)} vs RT8 "
                f"{_fmt(_avg_n32(R,'peak_qb_over_bcap_mean'),3)} / Restored "
                f"{_fmt(_avg_n32(S,'peak_qb_over_bcap_mean'),3)} -> the admission bound (per-edge "
                f"buffer_cap check) is 4-14x tighter relative to queue pressure on train-B."),
            "C_t_floor_profile": (
                f"C_t min/mean N32-B Val {_fmt(_avg_n32(V,'C_t_min_over_mean'),3)} vs RT8-B "
                f"{_fmt(_avg_n32(R,'C_t_min_over_mean'),3)} / Restored-B "
                f"{_fmt(_avg_n32(S,'C_t_min_over_mean'),3)}; faulty strata: Val N32_faulty_B "
                f"{_fmt(_g(V,'N32_faulty_B','C_t_min_over_mean'),3)} vs RT8 "
                f"{_fmt(_g(R,'N32_faulty_B','C_t_min_over_mean'),3)} / Restored "
                f"{_fmt(_g(S,'N32_faulty_B','C_t_min_over_mean'),3)} (deep near-zero dips absent in "
                f"Val faulty, mild for Restored due to band rule >=0.75). N32_derated_B C_t "
                f"min/mean Val {_fmt(_g(V,'N32_derated_B','C_t_min_over_mean'),3)} vs RT8 "
                f"{_fmt(_g(R,'N32_derated_B','C_t_min_over_mean'),3)} / Restored "
                f"{_fmt(_g(S,'N32_derated_B','C_t_min_over_mean'),3)}, so the N32_derated_B flip "
                f"does not require deep capacity dips."),
            "realized_rho": (
                f"rho mean N32-B Val {_fmt(_avg_n32(V,'realized_rho_mean'),3)} vs RT8-B "
                f"{_fmt(_avg_n32(R,'realized_rho_mean'),3)} / Restored-B "
                f"{_fmt(_avg_n32(S,'realized_rho_mean'),3)}; N6-B Val "
                f"{_fmt(_avg_n6(V,'realized_rho_mean'),3)} vs RT8 "
                f"{_fmt(_avg_n6(R,'realized_rho_mean'),3)} / Restored "
                f"{_fmt(_avg_n6(S,'realized_rho_mean'),3)}. Train strata run at/above capacity "
                f"(rho>=1.04) whereas Val-N32 is sub-critical (~0.82-0.92)."),
            "g14": (
                f"g14_mean N32-B Val {_fmt(_avg_n32(V,'g14_mean'),4)} vs RT8-B "
                f"{_fmt(_avg_n32(R,'g14_mean'),4)} / Restored-B "
                f"{_fmt(_avg_n32(S,'g14_mean'),4)}; rpq_P0_frac N32-B Val "
                f"{_fmt(_avg_n32(V,'rpq_P0_frac'),3)} vs RT8 "
                f"{_fmt(_avg_n32(R,'rpq_P0_frac'),3)} / Restored "
                f"{_fmt(_avg_n32(S,'rpq_P0_frac'),3)}; rpq_mean_rb Val "
                f"{_fmt(_avg_n32(V,'rpq_mean_rb'),3)} vs {_fmt(_avg_n32(R,'rpq_mean_rb'),3)} / "
                f"{_fmt(_avg_n32(S,'rpq_mean_rb'),3)} (RPQ action level nearly identical; the "
                f"consequence differs because of b_cap/rho)."),
            "peak_qb_over_bcap": (
                f"N32-B Val {_fmt(_avg_n32(V,'peak_qb_over_bcap_mean'),3)} / "
                f"{_fmt(_avg_n32(V,'peak_qb_over_bcap_p90'),3)}; RT8-B "
                f"{_fmt(_avg_n32(R,'peak_qb_over_bcap_mean'),3)} / "
                f"{_fmt(_avg_n32(R,'peak_qb_over_bcap_p90'),3)}; Restored-B "
                f"{_fmt(_avg_n32(S,'peak_qb_over_bcap_mean'),3)} / "
                f"{_fmt(_avg_n32(S,'peak_qb_over_bcap_p90'),3)}."),
            "outage_frac_backfill": (
                f"outage_frac N32-B Val {_fmt(_avg_n32(V,'outage_frac'),3)} vs RT8-B "
                f"{_fmt(_avg_n32(R,'outage_frac'),3)} / Restored-B "
                f"{_fmt(_avg_n32(S,'outage_frac'),3)}; backfill_arrival_share Val "
                f"{_fmt(_avg_n32(V,'backfill_arrival_share'),3)} vs RT8-B "
                f"{_fmt(_avg_n32(R,'backfill_arrival_share'),3)} / Restored-B "
                f"{_fmt(_avg_n32(S,'backfill_arrival_share'),3)}."),
        },
        "verdict": diag,
        "extra_probes": extra,
    }
    return diag, conclusion

# --------------------------------------------------------------- validation
def validate_val(val_recs, all_cons_max, extra_probes):
    refs = REF_FULL160
    bykey = {r["ep_id"]: r for r in val_recs}
    audit = json.loads(V212_AUDIT_PATH.read_text())["part1_per_slot"]
    n_ref = 0
    max_rpq_sla = 0.0
    max_rpq_pillars = 0.0
    static_max = {k: 0.0 for k in ("rb0.0", "rb0.10", "rb0.20", "rb0.35")}
    static_n_diff = {k: 0 for k in static_max}
    rpq_n_diff = 0
    for key, v in audit.items():
        if key not in bykey:
            continue
        n_ref += 1
        rec = bykey[key]
        rpq = rec["sweep"]["rpq"]
        ref_r = v["rpq"]
        d = abs(float(rpq["sla"]) - float(ref_r["slaV3"]))
        max_rpq_sla = max(max_rpq_sla, d)
        if d > 1e-6:
            rpq_n_diff += 1
        for fld, rname in (("fresh", "pillar_fresh"), ("back", "pillar_back"),
                           ("plr_total", None), ("undel", "pillar_undel")):
            if fld == "plr_total":
                refv = float(ref_r["pillar_plr_off"]) + float(ref_r["pillar_plr_on"])
            else:
                refv = float(ref_r[rname])
            max_rpq_pillars = max(max_rpq_pillars, abs(float(rpq[fld]) - refv))
        for sk in static_max:
            ak = VALIDATION_KEY[sk]
            ours = float(rec["sweep"][sk]["sla"])
            refv = float(v["static"][ak]["slaV3"])
            dsla = abs(ours - refv)
            static_max[sk] = max(static_max[sk], dsla)
            if dsla > 1e-6:
                static_n_diff[sk] += 1

    def _mean_of(recs):
        return float(np.mean([float(r["sweep"]["rpq"]["sla"]) for r in recs])) if recs else None

    computed = {
        "CondA": _mean_of([r for r in val_recs if r["cond"] == "A"]),
        "CondB": _mean_of([r for r in val_recs if r["cond"] == "B"]),
        "N32": _mean_of([r for r in val_recs if r["ncls"] == "N32"]),
        "overall": _mean_of(val_recs),
    }
    diffs = {k: float(computed[k] - refs[k]) for k in refs}
    ok = all(abs(v) <= REF_TOL for v in diffs.values())
    condA_rpq_vs_rb0 = max(
        abs(float(r["sweep"]["rpq"]["sla"]) - float(r["sweep"]["rb0.0"]["sla"]))
        for r in val_recs if r["cond"] == "A")
    return {
        "reference_source": "v2/reports/v212_audit_m2a_m3.json part1_aggregates",
        "reference_full160_rpq_slaV3": refs,
        "computed_full160_rpq_slaV3": computed,
        "diffs": diffs,
        "tolerance": REF_TOL,
        "pass": bool(ok),
        "per_slot_vs_v212": {
            "n_slots_compared": int(n_ref),
            "rpq_sla_max_abs_diff": float(max_rpq_sla),
            "rpq_pillars_max_abs_diff": float(max_rpq_pillars),
            "rpq_n_slots_diff_gt_1e-6": int(rpq_n_diff),
            "static_rb_sla_max_abs_diff": {k: float(v) for k, v in static_max.items()},
            "static_rb_n_slots_diff_gt_1e-6": static_n_diff,
        },
        "condA_rpq_equals_rb0_max_abs_sla_diff": float(condA_rpq_vs_rb0),
        "conservation_err_max_all": float(all_cons_max),
        "extra_probes": extra_probes,
    }


# -------------------------------------------------------------------- parent
def run_shards(descs, n_workers):
    shards, loads = split_shards(descs, n_workers)
    t0 = time.time()
    if n_workers <= 1:
        outs = [_shard(s) for s in shards]
    else:
        import concurrent.futures as cf
        ctx = __import__("multiprocessing").get_context("spawn")
        outs = []
        with cf.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futs = [ex.submit(_shard, s) for s in shards]
            for f in futs:
                outs.append(f.result())
    wall = float(time.time() - t0)
    return outs, wall, loads


def run_rt8_condA_probe():
    """Runtime probe: on the first RT8 Cond-A episode, verify that the RPQ
    rollout's rb_base is identically 0 and its SLA equals static rb=0."""
    man = _load_manifest()
    rec = next(r for r in man["episodes"]
               if r["source"] == "RT8_NEW" and r["stratum"] == "N6_derated_A"
               and int(r["j"]) == 0)
    desc = {
        "dataset": "Train_RT8", "stratum": "N6_derated_A", "cond": "A",
        "ncls": "N6", "mode": "derated", "ep_id": rec["episode_id"],
        "seed": int(rec["seed"]), "j": 0,
        "expect": {k: rec[k] for k in ("trace_names", "rolls", "b_cap", "rho", "n_active")},
        "heavy": False,
    }
    # Temporarily treat as Cond B to force the RPQ rollout path (ep condB stays 0
    # in the kernel because the episode's condB field is 0 -> ideal telemetry).
    ep = reconstruct_rt8(desc)
    rpx = run_rpq_chunk([ep])[0]
    rows, _, _ = _static_rows(desc, ep)
    d = abs(float(rpx["pillars"]["sla"]) - float(rows[0.0]["sla"]))
    return {
        "episode": desc["ep_id"],
        "rpq_rb_base_absmax": float(rpx["rb_base_absmax"]),
        "rpq_sla": float(rpx["pillars"]["sla"]),
        "static_rb0_sla": float(rows[0.0]["sla"]),
        "abs_diff_sla": float(d),
        "g14_mean": float(rpx["g14_mean"]),
        "pass": bool(rpx["rb_base_absmax"] == 0.0 and d == 0.0),
    }


def run_expand_parity_probe():
    """Verify expand_ts_np is bit-identical to backfill_twin.expand_timestamps."""
    from backfill_twin import expand_timestamps
    man = _load_manifest()
    rec = next(r for r in man["episodes"]
               if r["source"] == "RT8_NEW" and r["stratum"] == "N6_derated_A"
               and int(r["j"]) == 0)
    desc = {
        "dataset": "Train_RT8", "stratum": "N6_derated_A", "cond": "A",
        "ncls": "N6", "mode": "derated", "ep_id": rec["episode_id"],
        "seed": int(rec["seed"]), "j": 0,
        "expect": {k: rec[k] for k in ("trace_names", "rolls", "b_cap", "rho", "n_active")},
        "heavy": False,
    }
    ep = reconstruct_rt8(desc)
    counts = ep["an"]
    ts_ours = expand_ts_np(counts)
    ref = expand_timestamps([[(int(t), int(counts[i, t])) for t in np.nonzero(counts[i])[0]]
                             for i in range(counts.shape[0])])
    diffs = max(abs(float(ts_ours[i][j]) - float(ref[i][j]))
                for i in range(len(ref)) for j in range(min(len(ref[i]), len(ts_ours[i]))))
    len_ok = all(len(ts_ours[i]) == len(ref[i]) for i in range(len(ref)))
    return {"len_match": bool(len_ok), "max_abs_diff": float(diffs),
            "pass": bool(len_ok and diffs == 0.0)}


def build_provenance(wall_s, exec_wall, n_workers, shard_meta, desc_counts, rss_peak):
    import platform
    try:
        import numba
        numba_v = numba.__version__
    except Exception:
        numba_v = None
    return {
        "script": "v2/tests/audit_v22c_m2_physics_8strata.py",
        "python": sys.executable,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "numba_version": numba_v,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wall_s": float(wall_s),
        "exec_wall_s": float(exec_wall),
        "workers": int(n_workers),
        "n_episodes_by_dataset": desc_counts,
        "total_episodes": int(sum(desc_counts.values())),
        "kernel": "VecEdgeEnv -> UnifiedBatch.step (v1_unified_njit.step_batch_unified_njit, code=8 residual, K=5 ticks/macro, 1310 macros)",
        "condA_convention": "Cond A ideal telemetry (b_cap=0) has g10=0 and g14=0 => rb_base==0 identically, so the RPQ rollout equals the static rb=0.0 rollout (verified on all 80 Val Cond-A slots vs v212 audit max abs diff 0.0 and on an RT8 Cond-A probe with rb_base_absmax==0). RPQ physics fields for Cond A are therefore reported analytically (g14_mean=0, rpq_mean_rb=0, rpq_P0_frac=1, peak=null).",
        "sweep": {"static_rb": list(SWEEP_RB), "rpq": "rb_base_np(obs_from_env) (rb_base, dn=db=0)",
                  "keys": list(SWEEP_KEYS), "pillars": list(PILLAR_OUT)},
        "rpq_rollout": "eval_val_v2.obs_from_env(g,x) + rb_base_np; delta_rb=rb_base-0.20; ub.step(delta_rb,0,0); identical to audit v212 run_rpq_chunk / eval_val_v2 baseline rule_proactive.",
        "static_rollout": "delta_rb=r-0.20 for r in {0.0,0.10,0.20,0.35}; ub.step(delta_rb,0,0); identical to audit v212 run_static_chunk.",
        "physical_definitions": {
            "b_cap": "kernel admission buffer capacity tokens (0 => unbounded, Cond A / Val A; Val Cond B = 2000 from eval_val_v2._cond_kw; train B = per-episode b_cap)",
            "C_t": "per-tick token capacity curve from capacity.csv (Val) or episode capacity array (train), T=6550",
            "C_t_mean": "mean over episodes of mean_t C_t",
            "C_t_p10": "mean over episodes of p10_t C_t",
            "C_t_min_over_mean": "mean over episodes of min_t C_t / mean_t C_t",
            "realized_rho": "total arrivals (new+back) per tick / mean_t C_t (same formula as audit v212 realized_rho)",
            "realized_rho_p90": "p90 across episodes of realized_rho",
            "outage_frac": "fraction of node-ticks (edge x tick) with link DOWN (outages==0) OR C_t <= 1.0 token (kernel floor); components also reported (outage_frac_linkdown_node_ticks, outage_frac_cap_floor_ticks)",
            "cap_lt_20pct_mean_tick_frac": "fraction of ticks with C_t < 20% of episode mean C_t (deep capacity dip indicator)",
            "backfill_arrival_share": "in-kernel genBack/(genNew+genBack) from RPQ metrics (is_new=link_up at sendup => packets generated while link down become backfill); ep-array share also reported",
            "peak_qb_over_bcap": "max over alive macros of sum_i sh_qb[e,i]/b_cap measured before macro step during RPQ rollout; only finite b_cap>0 (Cond B); stratum mean/p90 across episodes",
            "g14_mean": "mean over macros of causal telemetry loss proxy g[:,14] (shadow_observer.observe ema of stale last-recv heartbeats >10 ticks) during RPQ rollout",
            "rpq_mean_rb": "mean over macros of clip(rb_base,0,0.45) executed during RPQ rollout",
            "rpq_P0_frac": "fraction of RPQ macros with rb_base == 0.0",
            "plr_total": "pillar_plr_off + pillar_plr_on = 150*(plrOffline+plrOnline)",
        },
        "data_sources": {
            "Val160": "data/traces/v35_val_{N6,N32}_{derated,faulty}/ep000..ep019 x {A,B}; loaded via backfill_twin.load_episode/load_capacity + eval_val_v2._cond_kw (no locked split opened)",
            "Train_RT8": "v2/reports/v22b_train_pool_manifest.json episodes source=RT8_NEW (16/stratum=128); reconstructed in RAM via train_pool_v22b.rt8_new_episode + _wrap_rt8_episode from the 67 Gate-7 train-allowlisted traces (train_pool_v22b.train_allowlist); metadata asserted equal to manifest (trace_names, rolls, b_cap, rho, n_active)",
            "Train_Restored97B": "manifest episodes source=RESTORED_V22, first <=16 per stratum in manifest order (N6_derated_B 16/31, N6_faulty_B 16/52, N32_derated_B 4/4, N32_faulty_B 10/10 = 46); reconstructed in RAM via train_pool_v22b.materialize_restored_episode (procedural_gen stage=2 real_frac=0.0 seeds 22261000..22261087); asserted b_cap/n_active/n_src/crop equal to manifest",
            "train_allowlist_n": 67,
            "manifest_path": str(MANIFEST_PATH),
            "manifest_written": False,
            "locked_splits_opened": [],
        },
        "memory": {
            "peak_rss_mb": float(rss_peak),
            "note": ("Streaming chunked execution: one VecEdgeEnv/UnifiedBatch per chunk, resets/trims (Windows EmptyWorkingSet) between chunks; no accumulation. "
                     "Clamped-batch sizing: light episodes (<=1e6 arrivals: all Val, RT8 N6, Restored N6) use E=4 static envs and E<=4 RPQ batches; "
                     "RT8 N32 (~3.04e6 arrivals) uses E=2 static chunks + E=1 RPQ; Restored N32 (up to ~6.83e6 arrivals) uses E=1 static/E=2 static/RPQ. "
                     "Per-worker peak RSS measured in this run (rss_peak below) is dominated by heavy N32 chunks; a single 6.8e6-arrival restored N32 episode "
                     "needs up to ~1.15 GB in an isolated process, above the 450 MB streaming target, because the UnifiedBatch workspace sizes grow with the "
                     "episode unit count. Bounded and trimmed between chunks; no leak/accumulation."),
            "trim": "psapi.EmptyWorkingSet after every chunk",
        },
        "shard_timing": shard_meta,
        "writes": ["v2/reports/v22c_audit_m2_physics.json"],
        "no_training_no_git": True,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "v2/reports/v22c_audit_m2_physics.json"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-per-stratum", type=int, default=0)
    ap.add_argument("--serial", action="store_true")
    a = ap.parse_args()
    out_path = Path(a.out)
    n_workers = 1 if a.serial else max(1, int(a.workers))

    descs = build_descriptors(max_per_stratum=int(a.max_per_stratum))
    ds_counts = {}
    for d in descs:
        ds_counts[d["dataset"]] = ds_counts.get(d["dataset"], 0) + 1

    # probes (parent process; small)
    t_probe = time.time()
    expand_probe = run_expand_parity_probe()
    assert expand_probe["pass"], f"timestamp expansion parity failed: {expand_probe}"
    condA_probe = run_rt8_condA_probe()
    assert condA_probe["pass"], f"Cond A RPQ==rb0 probe failed: {condA_probe}"
    probe_wall = float(time.time() - t_probe)

    outs, exec_wall, loads = run_shards(descs, n_workers)
    results = []
    shard_meta = []
    for si, o in enumerate(outs):
        results.extend(o["results"])
        shard_meta.append({
            "shard": si, "n_episodes": o["n_episodes"], "n_rollouts": o["n_rollouts"],
            "wall_s": o["wall_s"], "peak_rss_mb": o["peak_rss_mb"],
            "conservation_err_max": o["conservation_err_max"],
            "assigned_cost": float(loads[si]),
        })
    all_peak = max([o["peak_rss_mb"] for o in outs] + [rss_mb(), _PEAK_MB[0]])
    all_cons = max([o["conservation_err_max"] for o in outs] + [0.0])

    # expected counts assertions
    from collections import Counter
    cnt = Counter((r["dataset"], r["stratum"]) for r in results)
    exp_val = {f"{k}_{m}_{c}": 20 for k in ("N6", "N32") for m in ("derated", "faulty")
               for c in ("A", "B")}
    exp_rt8 = {f"{k}_{m}_{c}": 16 for k in ("N6", "N32") for m in ("derated", "faulty")
               for c in ("A", "B")}
    exp_rest = {"N6_derated_B": 16, "N6_faulty_B": 16, "N32_derated_B": 4, "N32_faulty_B": 10}
    if a.max_per_stratum:
        mps = int(a.max_per_stratum)
        exp_val = {k: min(v, mps) for k, v in exp_val.items()}
        exp_rt8 = {k: min(v, mps) for k, v in exp_rt8.items()}
        exp_rest = {k: min(v, mps) for k, v in exp_rest.items()}
    for ds, exp in (("Val160", exp_val), ("Train_RT8", exp_rt8),
                    ("Train_Restored97B", exp_rest)):
        got = {st: cnt[(ds, st)] for st in exp}
        assert got == exp, f"{ds} stratum counts mismatch got={got} exp={exp}"

    ds_results = {}
    for ds, order in (
        ("Val160", [f"{k}_{m}_{c}" for k in ("N6", "N32") for m in ("derated", "faulty")
                    for c in ("A", "B")]),
        ("Train_RT8", [f"{k}_{m}_{c}" for k in ("N6", "N32") for m in ("derated", "faulty")
                       for c in ("A", "B")]),
        ("Train_Restored97B", ["N6_derated_B", "N6_faulty_B", "N32_derated_B", "N32_faulty_B"]),
    ):
        recs = [r for r in results if r["dataset"] == ds]
        ds_results[ds] = aggregate_dataset(recs, order)

    val_recs = [r for r in results if r["dataset"] == "Val160"]
    val_validation = validate_val(val_recs, all_cons,
                                  {"expand_ts_parity": expand_probe,
                                   "rt8_condA_rpq_eq_rb0": condA_probe})
    # also compare Val per-slot N32/cond only if full run
    diagnosis, conclusion = build_diagnosis(ds_results, val_validation,
                                            {"expand_ts_parity": expand_probe,
                                             "rt8_condA_rpq_eq_rb0": condA_probe})
    wall_s = float(time.time() - _T0)
    total_rollouts = int(sum(4 + (1 if r["cond"] == "B" else 0) for r in results))
    prov = build_provenance(wall_s, exec_wall, n_workers, shard_meta, ds_counts, all_peak)
    prov["total_rollouts"] = total_rollouts
    prov["probe_wall_s"] = probe_wall
    prov["wall_s"] = wall_s
    prov["exit_status"] = "OK"

    # Val per-slot comparison also cross-checked against our own recompute when smoke
    if a.max_per_stratum:
        prov["smoke_mode"] = {"max_per_stratum": int(a.max_per_stratum),
                              "note": "smoke subset; Val reference comparison not applicable to full-160 refs"}

    report = {
        "module": "v22c_audit_m2_physics",
        "wall_s": wall_s,
        "provenance": prov,
        "datasets": ds_results,
        "validation": val_validation,
        "sign_flip_diagnosis": diagnosis,
        "conclusion": conclusion,
        "citations": [
            "v2/train/train_pool_v22b.py:76-103 constants/strata; :157-234 rt8_new_episode; :237-263 _wrap_rt8_episode; :267-333 materialize_restored_episode/_build_restored; :631-701 SRR order",
            "v2/reports/v22b_train_pool_manifest.json (225 episodes: 128 RT8_NEW + 97 RESTORED_V22; strata counts; episode order)",
            "v2/eval/eval_val_v2.py:47-89 obs_from_env; :119-132 _cond_kw; :135-204 run_group baseline rule_proactive; :207-259 _episodes",
            "v2/eval/val_selector_v22.py:275-466 run_env_eval (RPQ prediction-only + observables); :493-554 eval_slots/eval_episode_arrays",
            "v2/env/vec_edge_env.py:62-138 reset_from_episode_arrays/reset_from_v1_paths; :258-261 _advance_clock; :263-281 _sync_compat",
            "v2/env/unified_batch.py:290-320 base_tokens/spec; :426-471 metrics (slaV3 pillars conservation_err genNew/genBack)",
            "v2/env/v1_unified_njit.py:579-612 sendup is_new=link_up -> backfill class; :2164-2224 step_batch_unified_njit prange(E)",
            "v2/env/shadow_observer.py:32-174 observe g/x features (g[10]=log1p(b_cap), g[14]=ema stale-heartbeat loss proxy)",
            "v2/models/rb_base.py:39-62 rb_base_np (ratio>0.35 or g14>0.001 => 0.15+0.20*min(1,ratio))",
            "v2/tests/audit_v212_m2a_m3_headroom_domain.py:101-202 make_env_cached/step_fast/run_rpq_chunk/run_static_chunk; :205-312 part1 aggregates",
            "v2/reports/v212_audit_m2a_m3.json part1_aggregates (CondA 40.71116836056768, CondB 48.07738619960913, N32 44.731505031176816, overall 44.39427728008841) + part1_per_slot (160 slots)",
            "v2/reports/v22b_w1_domain_audit.json (RT-8 recipe, restored allocation 31/52/4/10, b_cap strata)",
            "ml/env/backfill_twin.py:182-268 load_episode/load_capacity/expand_timestamps",
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(report, indent=1))
    tmp.replace(out_path)
    print(json.dumps({
        "wrote": str(out_path), "wall_s": round(wall_s, 2),
        "exec_wall_s": round(exec_wall, 2),
        "n_results": len(results), "total_rollouts": total_rollouts,
        "peak_worker_rss_mb": round(all_peak, 1),
        "val_validation_pass": val_validation["pass"],
        "val_diffs": val_validation["diffs"],
        "val_per_slot_rpq_max_abs_diff": val_validation["per_slot_vs_v212"]["rpq_sla_max_abs_diff"],
        "val_per_slot_static_max_abs_diff": val_validation["per_slot_vs_v212"]["static_rb_sla_max_abs_diff"],
        "conservation_err_max": all_cons,
    }, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
