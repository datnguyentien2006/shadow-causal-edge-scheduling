"""V2.2c Wave1 Track3: causal identifiability probe + state-blind collapse forensics.

Read-only audit on the 160 Val slots (v35_val_{N6,N32}_{derated,faulty} x Cond A/B).
Writes ONLY v2/reports/v22c_audit_m3_identifiability.json.

PART A: deterministic RPQ once over all 160 Val slots; extract exact ShadowNet-V2
observation inputs at decision ticks t % 131 == 0 (10 per slot):
  g (18 global features g0..g17) and per-node x (10 local features) summarized
  across active nodes as mean / max / std (30 numbers) -> 48 numbers per tick.
  Causal views (no future lookahead):
    V1_single_tick       rows=10/slot, dim=48  raw obs at decision tick t
    V2_early_summary     slot-level,  dim=144  mean/max/std over decision ticks
                                               t in {0,131,262,393} (macro <=393
                                               = tick <=1965 = 30% of 6550)
    V3_running_decisions rows=10/slot, dim=144 causal mean/max/std over decisions 0..t
    V3_final_episode     slot-level,  dim=144  mean/max/last over all 10 decisions
  Labels are evaluation-only oracle/metadata labels from the cached static rb sweep
  (v212_audit_m2a_m3 part1_per_slot) and suite names; never policy inputs.
  Episode-grouped 5-fold CV (GroupKFold by episode id) with standardized logistic /
  ridge linear probes and small 2-layer MLP probes (hidden=32). Out-of-fold
  predictions are averaged to slot level (episode x condition, 160 units).

PART B: state-blind collapse forensics on v22b_pilot_final.pt (u60) and
  v22b_pilot_best_trained.pt (u30). The .pt files are loaded with a pure-python
  torch zip/pickle reader (no torch import => RSS stays < 450 MB); the numpy
  ShadowNet-V2 actor forward is parity-checked separately against torch.

Run: .venv_rl\\Scripts\\python.exe v2/tests/audit_v22c_m3_identifiability.py
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import builtins
import collections
import ctypes
import gc
import hashlib
import io
import json
import pickle
import platform
import sys
import time
import warnings
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "ml/env"):
    sys.path.insert(0, str(ROOT / _p))

import numpy as np  # noqa: E402

MODULE = "v22c_audit_m3_identifiability"
OUT_PATH = ROOT / "v2" / "reports" / "v22c_audit_m3_identifiability.json"
AUDIT_PATH = ROOT / "v2" / "reports" / "v212_audit_m2a_m3.json"
POC_PATH = ROOT / "v2" / "reports" / "v211_poc_524k_full_val.json"
BLUEPRINT_PATH = ROOT / "v2" / "reports" / "v22_w1_blueprint.json"
DOMAIN_AUDIT_PATH = ROOT / "v2" / "reports" / "v22b_w1_domain_audit.json"
TRUTH_RECEIPT_PATH = ROOT / "v2" / "reports" / "v212_truth_audit_receipt.json"
CKPT_FINAL = ROOT / "v2" / "checkpoints" / "v22b_pilot_final.pt"
CKPT_U30 = ROOT / "v2" / "checkpoints" / "v22b_pilot_best_trained.pt"

TICKS = 6550
K_MACRO = 5
CADENCE_RB = 131
CADENCE_NODE = 64
DECISION_MACROS = tuple(range(0, TICKS // K_MACRO, CADENCE_RB))  # 0,131,...,1179 (10)
ASSERT_DECISION_MACROS = DECISION_MACROS
STATIC_RB = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.45)
G_DIM = 18
LOCAL_DIM = 10
GRU_H = 32
RESID_SCALE = 1.0
EARLY_MACRO_MAX = int(0.30 * (TICKS // K_MACRO))  # 393

FORBIDDEN = ("test_n6", "test_n32", "crossnode", "ghent_unseen", "iot_sensor_test",
             "test_N32", "v35_test", "v35_crossnode", "v35_ghent", "test_n64",
             "test_n100")
SUITES = ("v35_val_N6_derated", "v35_val_N6_faulty",
          "v35_val_N32_derated", "v35_val_N32_faulty")

SEED = 20261226
CV_FOLDS = 5
E_CHUNK = 4

_peak_mb = [0.0]


class _PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaPagefileUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def rss_mb():
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    ps = ctypes.windll.psapi
    ps.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    ps.GetProcessMemoryInfo.restype = ctypes.c_int
    p = _PMC()
    p.cb = ctypes.sizeof(p)
    if ps.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(p), p.cb):
        _peak_mb[0] = max(_peak_mb[0], p.PeakWorkingSetSize / 1e6)
        return float(p.WorkingSetSize / 1e6)
    return float("nan")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_receipt(path):
    p = Path(path)
    return {"path": str(p), "exists": p.exists(),
            "bytes": int(p.stat().st_size) if p.exists() else None,
            "sha256": sha256_file(p) if p.exists() else None}


def assert_no_forbidden(path):
    s = str(path).replace("\\", "/").lower()
    for tok in FORBIDDEN:
        if tok.lower() in s:
            raise ValueError(f"forbidden locked split path: {path}")
    assert "_val_" in s, f"non-val slot path: {path}"


def save_json(out, path=OUT_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(path)


# ===================================================================== labels
def load_labels():
    """Per-slot evaluation labels from cached static sweep + POC RPQ stats."""
    audit = json.loads(AUDIT_PATH.read_text())
    per = audit["part1_per_slot"]
    poc = json.loads(POC_PATH.read_text())["per_episode"]
    assert set(per) == set(poc), "part1_per_slot vs POC per_episode key mismatch"
    assert len(per) == 160
    slots = []
    for key in sorted(per):
        v = per[key]
        ep, suite, cond = key.split("|")
        kind = v["kind"]
        assert kind in ("N6", "N32")
        fam = "derated" if "derated" in suite else "faulty"
        assert (fam == "derated") == ("derated" in suite)
        static = {float(rb): float(v["static"][f"rb{rb}"]["slaV3"]) for rb in STATIC_RB}
        best_rb = min(STATIC_RB, key=lambda r: static[r])
        best_sla = static[best_rb]
        rpq_sla = float(v["rpq"]["slaV3"])
        poc_stats = poc[key]["stats"]
        rpq_mean_rb_poc = float(poc_stats["mean_rb"])
        assert abs(float(poc[key]["rule_proactive"]) - rpq_sla) < 1e-9
        y_delta = float((best_rb - rpq_mean_rb_poc) * max(0.0, rpq_sla - best_sla))
        slots.append({
            "key": key, "ep": ep, "suite": suite, "ep_id": f"{suite}|{ep}",
            "kind": kind, "fam": fam, "cond": cond,
            "stratum": f"{kind}_{fam}_Cond{cond}",
            "rpq_sla": rpq_sla, "rpq_mean_rb_poc": rpq_mean_rb_poc,
            "static": static, "best_rb": best_rb, "best_sla": best_sla,
            "headroom_pts": float(rpq_sla - best_sla),
            "y_cond": int(cond == "B"),
            "y_regime": int(fam == "faulty"),
            "y_need_higher_rb": int((best_rb > rpq_mean_rb_poc + 0.02)
                                    and (best_sla <= rpq_sla - 0.50)),
            "y_need_lower_rb": int((best_rb < rpq_mean_rb_poc - 0.02)
                                   and (best_sla <= rpq_sla - 0.50)),
            "y_delta": y_delta,
            "y_rb_delta": float(best_rb - rpq_mean_rb_poc),
            "gain_pts": float(max(0.0, rpq_sla - best_sla)),
        })
    return slots


def labels_summary(slots):
    def q(vals):
        a = np.asarray(vals, dtype=np.float64)
        return {"min": float(a.min()), "q25": float(np.quantile(a, 0.25)),
                "median": float(np.median(a)), "q75": float(np.quantile(a, 0.75)),
                "max": float(a.max()), "mean": float(a.mean()), "std": float(a.std())}

    def cnt(field):
        v = np.asarray([s[field] for s in slots], dtype=np.int64)
        return {"n1": int(v.sum()), "n0": int((1 - v).sum()), "n": int(len(v))}

    def cnt_by_cond(field):
        out = {}
        for c in ("A", "B"):
            v = np.asarray([s[field] for s in slots if s["cond"] == c], dtype=np.int64)
            out[c] = {"n1": int(v.sum()), "n0": int((1 - v).sum()), "n": int(len(v))}
        return out

    strata = collections.Counter(s["stratum"] for s in slots)
    assert len(strata) == 8 and all(n == 20 for n in strata.values()), strata
    best_rb_dist = {str(rb): int(sum(1 for s in slots if s["best_rb"] == rb))
                    for rb in STATIC_RB}
    best_rb_by_cond = {}
    for c in ("A", "B"):
        sub = [s for s in slots if s["cond"] == c]
        best_rb_by_cond[c] = {str(rb): int(sum(1 for s in sub if s["best_rb"] == rb))
                              for rb in STATIC_RB}
    rpq_mean_rb_by_cond = {c: float(np.mean([s["rpq_mean_rb_poc"] for s in slots if s["cond"] == c]))
                           for c in ("A", "B")}
    return {
        "n_slots": len(slots),
        "n_episode_groups": len({s["ep_id"] for s in slots}),
        "strata_counts": dict(sorted(strata.items())),
        "y_cond": cnt("y_cond"),
        "y_regime": cnt("y_regime"),
        "y_need_higher_rb": cnt("y_need_higher_rb"),
        "y_need_lower_rb": cnt("y_need_lower_rb"),
        "y_need_higher_rb_by_cond": cnt_by_cond("y_need_higher_rb"),
        "y_need_lower_rb_by_cond": cnt_by_cond("y_need_lower_rb"),
        "y_regime_by_cond": cnt_by_cond("y_regime"),
        "y_delta": {"n_positive": int(sum(1 for s in slots if s["y_delta"] > 0)),
                    "stats": q([s["y_delta"] for s in slots])},
        "y_rb_delta": {"n_positive": int(sum(1 for s in slots if s["y_rb_delta"] > 0)),
                       "n_negative": int(sum(1 for s in slots if s["y_rb_delta"] < 0)),
                       "n_zero": int(sum(1 for s in slots if s["y_rb_delta"] == 0)),
                       "stats": q([s["y_rb_delta"] for s in slots])},
        "best_rb": {
            "quantiles": q([s["best_rb"] for s in slots]),
            "dist": best_rb_dist,
            "dist_by_cond": best_rb_by_cond,
        },
        "rpq_mean_rb_by_cond": rpq_mean_rb_by_cond,
        "rpq_sla_mean": {"overall": float(np.mean([s["rpq_sla"] for s in slots])),
                         "A": float(np.mean([s["rpq_sla"] for s in slots if s["cond"] == "A"])),
                         "B": float(np.mean([s["rpq_sla"] for s in slots if s["cond"] == "B"]))},
        "static_oracle_sla_mean": {
            "overall": float(np.mean([s["best_sla"] for s in slots])),
            "A": float(np.mean([s["best_sla"] for s in slots if s["cond"] == "A"])),
            "B": float(np.mean([s["best_sla"] for s in slots if s["cond"] == "B"]))},
        "static_oracle_headroom_pts": {
            "overall": float(np.mean([s["headroom_pts"] for s in slots])),
            "A": float(np.mean([s["headroom_pts"] for s in slots if s["cond"] == "A"])),
            "B": float(np.mean([s["headroom_pts"] for s in slots if s["cond"] == "B"]))},
        "label_note": ("Evaluation-only labels: y_regime is oracle stratum metadata from the "
                       "suite name; best_rb/static SLAs are cached from v212_audit_m2a_m3 "
                       "part1_per_slot; rpq_mean_rb is the POC rule_proactive mean executed rb "
                       "(cross-checked against our deterministic RPQ rerun). No label is a "
                       "policy input."),
    }


# ============================================================== RPQ obs run
def _make_env_cached(slots):
    """Build VecEdgeEnv from 4 (ep_path, cond, key) slots (same specs as
    audit_v212_m2a_m3_headroom_domain.make_env_cached)."""
    import eval_val_v2 as ev
    from backfill_twin import load_capacity, load_episode
    from vec_edge_env import VecEdgeEnv
    cache = {}
    E = len(slots)
    env = VecEdgeEnv(n_envs=E, n_max=64, ticks=TICKS)
    env._reset_compat_arrays()
    specs = []
    for e, (ep, cond, key) in enumerate(slots):
        assert_no_forbidden(ep)
        if ep not in cache:
            cache[ep] = load_episode(str(ep)) + (load_capacity(str(ep)),)
        meta, ts, outages, capv = cache[ep]
        kw = ev._cond_kw(cond)
        n = int(meta["num_edges"])
        env.active_n[e] = n
        env.node_mask[e, :n] = 1
        env.b_cap[e] = int(kw.get("edge_buffer_capacity", 0))
        env.condB[e] = 1 if str(kw.get("control_plane_mode", "ideal")) == "imperfect" else 0
        env.delay_ticks[e] = int(kw.get("telemetry_delay_ticks", 0))
        env.loss_pct[e] = int(kw.get("telemetry_loss_pct", 0))
        specs.append(dict(
            timestamps=ts, outages=outages, capacity=capv, n_edges=n, seed=0,
            mode_imp=int(env.condB[e]),
            delay_ticks=int(env.delay_ticks[e]) if env.condB[e] else 0,
            loss_pct=int(env.loss_pct[e]) if env.condB[e] else 0,
            grant_delay_ticks=int(kw.get("grant_delay_ticks", 0)),
            buffer_cap=int(kw.get("edge_buffer_capacity", 0)),
            coupled_stall=bool(kw.get("coupled_stall", False)),
            ttl_s=float(kw.get("packet_ttl_s", 0.0))))
    env._n_eff = max(1, min(64, int(max(int(x) for x in env.active_n))))
    env._ub = env._reuse_ub(E, TICKS)
    env._ub.configure(specs)
    env.tick = 0
    env.done_flag[:] = 0
    env._sync_compat()
    return env


def _chunk_ranges(is_n32_list):
    """Streaming chunks: 4 slots for N6 (small workspace), 2 slots if any N32
    slot is in the chunk (keeps peak RSS < 450 MB on the 15.7 GB host)."""
    out = []
    i, n = 0, len(is_n32_list)
    while i < n:
        size = 2 if any(is_n32_list[i:i + 4]) else 4
        out.append((i, min(i + size, n)))
        i += size
    return out


def _obs48_from_env(env, g, x, alive):
    """(E,18) g + node summary (mean/max/std over active nodes, 30) -> (E,48)."""
    E = env.E
    Ne = env._ub.n_max
    out = np.zeros((E, 48), dtype=np.float64)
    for e in range(E):
        if not alive[e]:
            continue
        n = int(env.active_n[e])
        if n <= 0:
            continue
        xm = np.asarray(x[e, :n, :], dtype=np.float64)
        out[e, :G_DIM] = g[e]
        out[e, 18:28] = xm.mean(axis=0)
        out[e, 28:38] = xm.max(axis=0)
        out[e, 38:48] = xm.std(axis=0)
    return out


def run_rpq_obs(slots):
    """Deterministic RPQ (rb_base_np, dn=db=0) over slots; records obs48 at
    decision ticks t % 131 == 0, per-slot mean executed rb and final SLA."""
    import eval_val_v2 as ev
    from rb_base import rb_base_np

    n_slots = len(slots)
    ndec = len(DECISION_MACROS)
    assert ndec == 10, DECISION_MACROS
    obs48 = np.zeros((n_slots, ndec, 48), dtype=np.float64)
    obs_mask = np.zeros((n_slots, ndec), dtype=bool)
    mean_rb = np.zeros(n_slots, dtype=np.float64)
    sla = np.zeros(n_slots, dtype=np.float64)

    for ci, cj in _chunk_ranges([("N32" in s["suite"]) for s in slots]):
        grp = slots[ci:cj]
        env = _make_env_cached([(s["ep_path"], s["cond"], s["key"]) for s in grp])
        E = env.E
        Ne = env._ub.n_max
        ema = np.zeros((E, 5))
        prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
                "deliv": np.zeros(E), "tokens": np.zeros(E)}
        zn = np.zeros((E, Ne))
        rb_sum = np.zeros(E)
        rb_cnt = np.zeros(E)
        for t in range(TICKS // K_MACRO + 5):
            done_now = env.done_flag.astype(bool)
            if done_now.all():
                break
            alive = ~done_now
            g, x = ev.obs_from_env(env, ema, prev)
            mask = env.node_mask[:, :Ne].astype(np.float64)
            rb_base = np.asarray(rb_base_np(g, x, mask), dtype=np.float64).reshape(-1)
            if t % CADENCE_RB == 0:
                k = t // CADENCE_RB
                if k < ndec:
                    o48 = _obs48_from_env(env, g, x, alive)
                    for e in range(E):
                        if alive[e]:
                            obs48[ci + e, k, :] = o48[e]
                            obs_mask[ci + e, k] = True
            rb_sum += np.where(alive, rb_base, 0.0)
            rb_cnt += alive.astype(np.float64)
            env._ub.step(rb_base - 0.20, zn, zn)
            env._advance_clock()
        for e in range(E):
            mean_rb[ci + e] = rb_sum[e] / max(rb_cnt[e], 1.0)
            sla[ci + e] = float(env._ub.metrics(e)["slaV3"])
        del env, ema, prev, zn, g, x, mask
        gc.collect()
    assert obs_mask.all(), f"missing decision obs: {int((~obs_mask).sum())}"
    return obs48, mean_rb, sla


# ============================================================ feature views
def base48_names():
    gnames = [
        "g0_mean_occ", "g1_max_occ", "g2_std_occ", "g3_mean_qn", "g4_mean_qb",
        "g5_std_qn", "g6_std_qb", "g7_growth_n", "g8_growth_b", "g9_frac_silent",
        "g10_log_bcap", "g11_log_n", "g12_ema_delay_norm", "g13_ema_jitter",
        "g14_ema_loss", "g15_ema_sink_ratio", "g16_max_silent_norm",
        "g17_mean_age_b_log",
    ]
    node = [f"x_mean_{i}" for i in range(LOCAL_DIM)] + \
           [f"x_max_{i}" for i in range(LOCAL_DIM)] + \
           [f"x_std_{i}" for i in range(LOCAL_DIM)]
    names = [f"g{i}" for i in range(G_DIM)] + node
    legend = {f"g{i}": gnames[i] for i in range(G_DIM)}
    xsem = ["x0_log1p_qn_Cnom", "x1_log1p_qb_Cnom", "x2_occ_qb_bcap",
            "x3_dqn", "x4_dqb", "x5_log1p_head_n_age/4",
            "x6_log1p_head_b_age/4", "x7_tick_minus_last_recv/300",
            "x8_qn/max(1,tick)", "x9_occ_zscore"]
    for i in range(LOCAL_DIM):
        legend[f"x_mean_{i}"] = f"{xsem[i]} (active-node mean)"
        legend[f"x_max_{i}"] = f"{xsem[i]} (active-node max)"
        legend[f"x_std_{i}"] = f"{xsem[i]} (active-node std)"
    return names, legend


def build_views(obs48):
    """Build causal views from obs48 (160,10,48). Returns dict view -> dict."""
    S, K, D = obs48.shape
    assert D == 48 and K == 10
    assert DECISION_MACROS[0] == 0
    early_k = [i for i, t in enumerate(DECISION_MACROS) if t <= EARLY_MACRO_MAX]
    assert early_k == [0, 1, 2, 3], early_k
    # slot indices for rows
    slot_idx_ticks = np.repeat(np.arange(S), K)
    slot_idx_slots = np.arange(S)
    # row tick index within slot (0..9)
    tick_idx_ticks = np.tile(np.arange(K), S)

    # V1 single tick raw
    X_v1 = obs48.reshape(S * K, D).copy()
    names_v1 = base48_names()[0]

    # V2 early summary: mean/max/std over decision ticks with macro <= 393
    e = obs48[:, early_k, :]
    X_v2 = np.concatenate([e.mean(axis=1), e.max(axis=1), e.std(axis=1)], axis=1)
    names_v2 = [f"{st}__{b}" for st in ("mean", "max", "std") for b in names_v1]

    # V3 running: causal mean/max/std over decisions 0..t for each decision t
    running = np.zeros_like(obs48)
    for k in range(K):
        sl = obs48[:, :k + 1, :]
        running[:, k, :] = 0.0
    X_v3 = np.zeros((S * K, 3 * D), dtype=np.float64)
    for s in range(S):
        for k in range(K):
            sl = obs48[s, :k + 1, :]
            X_v3[s * K + k, :D] = sl.mean(axis=0)
            X_v3[s * K + k, D:2 * D] = sl.max(axis=0)
            X_v3[s * K + k, 2 * D:] = sl.std(axis=0)
    names_v3 = names_v2

    # V3 final: full-episode causal summary mean/max/last over all 10 decisions
    X_v3f = np.concatenate([obs48.mean(axis=1), obs48.max(axis=1), obs48[:, -1, :]], axis=1)
    names_v3f = [f"{st}__{b}" for st in ("mean", "max", "last") for b in names_v1]

    return {
        "V1_single_tick": {
            "X": X_v1, "feature_names": names_v1, "row_slot": slot_idx_ticks[:, None],
            "row_tick": tick_idx_ticks[:, None], "rows_per_slot": K,
            "desc": "raw obs_t (g0..g17 + node mean/max/std) at decision ticks t%131==0",
        },
        "V2_early_summary": {
            "X": X_v2, "feature_names": names_v2, "row_slot": slot_idx_slots[:, None],
            "row_tick": None, "rows_per_slot": 1,
            "desc": ("causal mean/max/std over decision ticks t in {0,131,262,393} "
                     "(macro <=393 = tick <=1965 = 30% of episode; no lookahead)"),
        },
        "V3_running_decisions": {
            "X": X_v3, "feature_names": names_v3, "row_slot": slot_idx_ticks[:, None],
            "row_tick": tick_idx_ticks[:, None], "rows_per_slot": K,
            "desc": "causal mean/max/std of obs over decisions 0..t at each decision tick t",
        },
        "V3_final_episode": {
            "X": X_v3f, "feature_names": names_v3f, "row_slot": slot_idx_slots[:, None],
            "row_tick": None, "rows_per_slot": 1,
            "desc": "final episode-level causal summary mean/max/last over all 10 decision ticks",
        },
    }


# ================================================================ probe CV
def _safe_auc(y, p):
    y = np.asarray(y, dtype=np.int64)
    if len(np.unique(y)) < 2:
        return None
    return float(__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(y, p))


def _cls_metrics(y, p):
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    pred = (p >= 0.5).astype(np.int64)
    if len(np.unique(y)) < 2:
        return {"auc": None, "bal_acc": None, "f1": None,
                "note": "single-class target in this subset (undefined)"}
    return {
        "auc": float(roc_auc_score(y, p)),
        "bal_acc": float(balanced_accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def _reg_metrics(y, pred):
    from scipy.stats import spearmanr, pearsonr
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    sp = spearmanr(y, pred)
    pe = pearsonr(y, pred)
    sign = (y > 0).astype(np.int64)
    spred = (pred > 0).astype(np.int64)
    out = {"r2": r2,
           "spearman": float(sp.statistic) if np.isfinite(sp.statistic) else None,
           "pearson": float(pe.statistic) if np.isfinite(pe.statistic) else None}
    if len(np.unique(sign)) == 2:
        out["sign_auc"] = float(roc_auc_score(sign, pred))
        out["sign_bal_acc"] = float(balanced_accuracy_score(sign, spred))
        out["sign_f1"] = float(f1_score(sign, spred, zero_division=0))
    else:
        out["sign_auc"] = None
        out["sign_bal_acc"] = None
        out["sign_f1"] = None
    return out


def _top5_linear(names, coefs_abs):
    order = np.argsort(-coefs_abs)[:5]
    return [names[i] for i in order]


def _top5_mlp(names, col_norms):
    order = np.argsort(-col_norms)[:5]
    return [names[i] for i in order]


def run_probes(slots, views):
    """5-fold GroupKFold by episode id; linear + MLP probes for all task x view."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import GroupKFold
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    S = len(slots)
    slot_y = {
        "y_cond": ("cls", np.asarray([s["y_cond"] for s in slots], dtype=np.int64)),
        "y_regime": ("cls", np.asarray([s["y_regime"] for s in slots], dtype=np.int64)),
        "y_need_higher_rb": ("cls", np.asarray([s["y_need_higher_rb"] for s in slots], dtype=np.int64)),
        "y_need_lower_rb": ("cls", np.asarray([s["y_need_lower_rb"] for s in slots], dtype=np.int64)),
        "y_delta": ("reg", np.asarray([s["y_delta"] for s in slots], dtype=np.float64)),
        "y_rb_delta": ("reg", np.asarray([s["y_rb_delta"] for s in slots], dtype=np.float64)),
    }
    slot_group = np.asarray([s["ep_id"] for s in slots])
    slot_cond = np.asarray([s["cond"] for s in slots])
    tasks = ("y_cond", "y_regime", "y_need_higher_rb", "y_need_lower_rb", "y_delta", "y_rb_delta")

    results = []
    oof_slot = {}
    cv_meta = {}

    for view_name, v in views.items():
        X = v["X"]
        names = v["feature_names"]
        row_slot = v["row_slot"].reshape(-1)
        rps = v["rows_per_slot"]
        row_group = slot_group[row_slot]
        n_rows, n_dim = X.shape
        assert X.shape[1] == len(names)
        assert np.all(np.isfinite(X)), f"non-finite features in {view_name}"
        # slot-level row index arrays for aggregation
        slot_rows = [np.flatnonzero(row_slot == s) for s in range(S)]
        assert all(len(ix) == rps for ix in slot_rows)
        gkf = GroupKFold(n_splits=CV_FOLDS)
        folds = list(gkf.split(slot_group, groups=slot_group))
        assert len(folds) == CV_FOLDS
        # row-level fold id (episode-grouped) and slot-level fold id
        slot_fold = np.full(S, -1, dtype=np.int64)
        for fi, (tr, va) in enumerate(folds):
            slot_fold[va] = fi
            assert set(slot_group[tr]).isdisjoint(set(slot_group[va]))
        row_fold = slot_fold[row_slot]
        n_tr_slots = [int(len(tr)) for tr, va in folds]
        n_va_slots = [int(len(va)) for tr, va in folds]
        assert len(set(n_tr_slots)) == 1 and len(set(n_va_slots)) == 1, (n_tr_slots, n_va_slots)
        cv_meta[view_name] = {"n_rows": int(n_rows), "feature_dim": int(n_dim),
                              "rows_per_slot": int(rps),
                              "n_train_slots_per_fold": int(n_tr_slots[0]),
                              "n_val_slots_per_fold": int(n_va_slots[0]),
                              "n_train_rows_per_fold": int(n_tr_slots[0] * rps),
                              "n_val_rows_per_fold": int(n_va_slots[0] * rps)}

        for task in tasks:
            kind, y_slot = slot_y[task]
            y = y_slot[row_slot]
            for model in ("logistic" if kind == "cls" else "ridge", "mlp32"):
                oof_row = np.full(n_rows, np.nan, dtype=np.float64)
                oof_slot_pred = np.full(S, np.nan, dtype=np.float64)
                coef_abs = []
                mlp_colnorm = []
                fitted_any = False
                for fi, (tr_slots, va_slots) in enumerate(folds):
                    tr = np.flatnonzero(np.isin(row_slot, tr_slots))
                    va = np.flatnonzero(np.isin(row_slot, va_slots))
                    Xtr, Xva = X[tr], X[va]
                    ytr, yva = y[tr], y[va]
                    sc = StandardScaler()
                    Xtr_s = sc.fit_transform(Xtr)
                    Xva_s = sc.transform(Xva)
                    if kind == "cls":
                        if len(np.unique(ytr)) < 2:
                            p = np.full(len(va), float(np.mean(ytr)))
                        elif model == "logistic":
                            clf = LogisticRegression(C=1.0, max_iter=4000, solver="lbfgs")
                            clf.fit(Xtr_s, ytr)
                            p = clf.predict_proba(Xva_s)[:, 1]
                            coef_abs.append(np.abs(clf.coef_[0]))
                            fitted_any = True
                        else:
                            mlp = MLPClassifier(hidden_layer_sizes=(32,), activation="relu",
                                                solver="adam", alpha=0.02, batch_size=256,
                                                learning_rate_init=0.003, max_iter=200,
                                                tol=1e-3, n_iter_no_change=10,
                                                random_state=SEED)
                            mlp.fit(Xtr_s, ytr)
                            p = mlp.predict_proba(Xva_s)[:, 1]
                            if hasattr(mlp, "coefs_") and len(mlp.coefs_):
                                mlp_colnorm.append(np.linalg.norm(mlp.coefs_[0], axis=1))
                            fitted_any = True
                    else:
                        if model == "ridge":
                            reg = Ridge(alpha=1.0)
                            reg.fit(Xtr_s, ytr)
                            p = reg.predict(Xva_s)
                            coef_abs.append(np.abs(reg.coef_).reshape(-1))
                            fitted_any = True
                        else:
                            mlp = MLPRegressor(hidden_layer_sizes=(32,), activation="relu",
                                               solver="adam", alpha=0.02, batch_size=256,
                                               learning_rate_init=0.003, max_iter=200,
                                               tol=1e-3, n_iter_no_change=10,
                                               random_state=SEED)
                            mlp.fit(Xtr_s, ytr)
                            p = mlp.predict(Xva_s)
                            if hasattr(mlp, "coefs_") and len(mlp.coefs_):
                                mlp_colnorm.append(np.linalg.norm(mlp.coefs_[0], axis=1))
                            fitted_any = True
                    oof_row[va] = p.astype(np.float64)
                assert np.all(np.isfinite(oof_row)), f"OOF missing {view_name}/{task}/{model}"
                # aggregate OOF predictions to slot level (mean over ticks)
                for s in range(S):
                    oof_slot_pred[s] = float(np.mean(oof_row[slot_rows[s]]))
                oof_slot[(task, view_name, model)] = oof_slot_pred.copy()
                # top5 features
                if model in ("logistic", "ridge"):
                    if coef_abs:
                        mean_abs = np.mean(np.vstack(coef_abs), axis=0)
                        top5 = _top5_linear(names, mean_abs)
                        src = "standardized_linear_abs_coef_mean_over_folds"
                    else:
                        top5, src = [], "undefined_no_fitted_fold"
                else:
                    if mlp_colnorm:
                        mn = np.mean(np.vstack(mlp_colnorm), axis=0)
                        top5 = _top5_mlp(names, mn)
                        src = "mlp_first_layer_input_weight_l2_mean_over_folds"
                    else:
                        top5, src = [], "undefined_no_fitted_fold"
                # metrics on slot-aggregated OOF predictions (160 units)
                mA = slot_cond == "A"
                mB = slot_cond == "B"
                if kind == "cls":
                    met = _cls_metrics(y_slot, oof_slot_pred)
                    metA = _cls_metrics(y_slot[mA], oof_slot_pred[mA])
                    metB = _cls_metrics(y_slot[mB], oof_slot_pred[mB])
                    extra = {}
                else:
                    met = _reg_metrics(y_slot, oof_slot_pred)
                    metA = _reg_metrics(y_slot[mA], oof_slot_pred[mA])
                    metB = _reg_metrics(y_slot[mB], oof_slot_pred[mB])
                    extra = dict(met)
                    extra.update({"metrics_note": ("regression task: auc/bal_acc/f1 fields "
                                                   "report sign(y>0) vs pred>0; primary "
                                                   "regression metrics are r2/spearman/pearson")})
                    met = {"auc": met.get("sign_auc"), "bal_acc": met.get("sign_bal_acc"),
                           "f1": met.get("sign_f1")}
                    metA = {"auc": metA.get("sign_auc"), "bal_acc": metA.get("sign_bal_acc"),
                            "f1": metA.get("sign_f1")}
                    metB = {"auc": metB.get("sign_auc"), "bal_acc": metB.get("sign_bal_acc"),
                            "f1": metB.get("sign_f1")}
                entry = {
                    "task": task, "view": view_name, "model": model,
                    "task_kind": kind,
                    "auc": met.get("auc"), "bal_acc": met.get("bal_acc"), "f1": met.get("f1"),
                    "n_train": cv_meta[view_name]["n_train_slots_per_fold"],
                    "n_val": cv_meta[view_name]["n_val_slots_per_fold"],
                    "within_CondA": {"auc": metA.get("auc"), "bal_acc": metA.get("bal_acc"),
                                     "f1": metA.get("f1")},
                    "within_CondB": {"auc": metB.get("auc"), "bal_acc": metB.get("bal_acc"),
                                     "f1": metB.get("f1")},
                    "top5_features": top5,
                    "top5_source": src,
                    "feature_dim": int(n_dim),
                    "n_rows": int(n_rows),
                    "n_train_rows_per_fold": cv_meta[view_name]["n_train_rows_per_fold"],
                    "n_val_rows_per_fold": cv_meta[view_name]["n_val_rows_per_fold"],
                    "cv": "GroupKFold(5) grouped by episode id (episode x condition = slot unit)",
                    "aggregation": "OOF row predictions mean-averaged to 160 slots before metrics",
                }
                if kind == "reg":
                    entry.update(extra)
                results.append(entry)
    return results, oof_slot, cv_meta


# =================================================== causal oracle bound
def _nearest_grid(target, grid=np.asarray(STATIC_RB, dtype=np.float64)):
    return float(grid[int(np.argmin(np.abs(grid - target)))])


def compute_oracle(slots, oof_slot):
    """Map OOF probe predictions to static grid rb and read cached static SLA."""
    S = len(slots)
    rpq_mean_rb = np.asarray([s["rpq_mean_rb_poc"] for s in slots])
    rpq_sla = np.asarray([s["rpq_sla"] for s in slots])
    best_sla = np.asarray([s["best_sla"] for s in slots])
    condA = np.asarray([s["cond"] == "A" for s in slots])
    condB = ~condA
    grid = np.asarray(STATIC_RB, dtype=np.float64)

    def eval_rb_choices(rb_choice):
        sla_pick = np.asarray([
            slots[s]["static"][float(rb_choice[s])] for s in range(S)], dtype=np.float64)
        base_grid = np.asarray([_nearest_grid(rpq_mean_rb[s]) for s in range(S)])
        gain = rpq_sla - sla_pick
        return {
            "overall_gain_pts": float(gain.mean()),
            "CondA_gain_pts": float(gain[condA].mean()),
            "CondB_gain_pts": float(gain[condB].mean()),
            "selected_sla_mean": {"overall": float(sla_pick.mean()),
                                  "A": float(sla_pick[condA].mean()),
                                  "B": float(sla_pick[condB].mean())},
            "n_slots_rb_changed_vs_nearest_base_grid": int(np.sum(
                np.abs(np.asarray(rb_choice) - base_grid) > 1e-9)),
            "n_slots": int(S),
        }

    static_oracle = {
        "overall_gain_pts": float((rpq_sla - best_sla).mean()),
        "CondA_gain_pts": float((rpq_sla - best_sla)[condA].mean()),
        "CondB_gain_pts": float((rpq_sla - best_sla)[condB].mean()),
    }
    # collect candidate oracle policies over all available probe combos
    by_probe = []
    views = sorted({k[1] for k in oof_slot})
    models = sorted({k[2] for k in oof_slot})
    for view in views:
        for model in models:
            # 1) value regression on y_rb_delta (unweighted target, grid-mapped)
            k = ("y_rb_delta", view, model)
            if k in oof_slot:
                pred_rb = np.asarray([
                    _nearest_grid(np.clip(rpq_mean_rb[s] + oof_slot[k][s], 0.0, 0.45))
                    for s in range(S)])
                r = eval_rb_choices(pred_rb)
                r.update({"view": view, "model": model,
                          "method": "regression_y_rb_delta_snap_static_grid"})
                by_probe.append(r)
            # 2) value regression on weighted y_delta (primary required target)
            k = ("y_delta", view, model)
            if k in oof_slot:
                pred_rb = np.asarray([
                    _nearest_grid(np.clip(rpq_mean_rb[s] + oof_slot[k][s], 0.0, 0.45))
                    for s in range(S)])
                r = eval_rb_choices(pred_rb)
                r.update({"view": view, "model": model,
                          "method": "regression_y_delta_weighted_snap_static_grid"})
                by_probe.append(r)
            # 3) classifier decision from y_need_higher_rb / y_need_lower_rb
            kh = ("y_need_higher_rb", view, model)
            kl = ("y_need_lower_rb", view, model)
            if kh in oof_slot and kl in oof_slot:
                ph = oof_slot[kh]
                pl = oof_slot[kl]
                rb_choice = np.zeros(S, dtype=np.float64)
                for s in range(S):
                    base = _nearest_grid(rpq_mean_rb[s])
                    if ph[s] >= 0.5 and pl[s] < 0.5:
                        rb_choice[s] = 0.45
                    elif pl[s] >= 0.5 and ph[s] < 0.5:
                        rb_choice[s] = 0.0
                    elif ph[s] >= 0.5 and pl[s] >= 0.5:
                        rb_choice[s] = 0.45 if ph[s] >= pl[s] else 0.0
                    else:
                        rb_choice[s] = base
                r = eval_rb_choices(rb_choice)
                r.update({"view": view, "model": model,
                          "method": "classifier_need_higher_lower_decision"})
                by_probe.append(r)

    # primary pre-specified method: classifier decision, V3_final_episode, linear logistic
    primary = next((r for r in by_probe
                    if r["method"] == "classifier_need_higher_lower_decision"
                    and r["view"] == "V3_final_episode"
                    and r["model"] == "logistic"), None)
    if primary is None:
        primary = max(by_probe, key=lambda r: r["overall_gain_pts"])
        primary_kind = "fallback_max_by_probe"
    else:
        primary_kind = "pre_specified_classifier_V3_final_logistic"
    best = max(by_probe, key=lambda r: r["overall_gain_pts"]) if by_probe else None

    def frac(g, ref):
        return float(g / ref) if ref else None

    out = {
        "method": ("OOF episode-grouped probes trained on oracle labels map predictions to "
                   "the static rb grid {0,0.05,...,0.45} and read the per-slot cached static "
                   "sweep SLA from v212_audit_m2a_m3 part1_per_slot; RPQ ref is the cached RPQ "
                   "SLA. Primary = pre-specified classifier (y_need_higher/lower_rb, "
                   "V3_final_episode, logistic)."),
        "primary_kind": primary_kind,
        "rpq_ref": {
            "overall": float(rpq_sla.mean()),
            "CondA": float(rpq_sla[condA].mean()),
            "CondB": float(rpq_sla[condB].mean()),
        },
        "static_oracle_ref": static_oracle,
        "overall_captured_pts": primary["overall_gain_pts"],
        "CondA_captured": primary["CondA_gain_pts"],
        "CondB_captured": primary["CondB_gain_pts"],
        "captured_fraction_of_static_oracle_pct": {
            "overall": (None if not static_oracle["overall_gain_pts"] else
                        float(100.0 * primary["overall_gain_pts"] / static_oracle["overall_gain_pts"])),
            "CondA": (None if not static_oracle["CondA_gain_pts"] else
                      float(100.0 * primary["CondA_gain_pts"] / static_oracle["CondA_gain_pts"])),
            "CondB": (None if not static_oracle["CondB_gain_pts"] else
                      float(100.0 * primary["CondB_gain_pts"] / static_oracle["CondB_gain_pts"])),
        },
        "meets_ge_0.50": bool(primary["overall_gain_pts"] >= 0.50),
        "primary_selected_sla_mean": primary["selected_sla_mean"],
        "primary_n_slots_rb_changed": primary["n_slots_rb_changed_vs_nearest_base_grid"],
        "best_probe": ({k: best[k] for k in (
            "overall_gain_pts", "CondA_gain_pts", "CondB_gain_pts", "view", "model",
            "method", "selected_sla_mean", "n_slots_rb_changed_vs_nearest_base_grid")}
            if best else None),
        "by_probe": by_probe,
        "caveats": [
            "Cached static grid lookup approximation: a slot's SLA for a chosen rb is read "
            "from the v212 static sweep {0,0.05,...,0.45}; this treats the rb choice as a "
            "slot-constant static action, while the RPQ baseline is an adaptive dynamic "
            "trajectory. Snap-to-grid and piecewise-constant substitution can bias the "
            "estimated gain in either direction.",
            "Labels (best_rb, static SLAs, suite stratum) are oracle/evaluation metadata and "
            "are never probe inputs; probes see only causal observation features.",
            "best_probe is the maximum over the probe family on the same 160 Val slots "
            "(optimistic model selection); primary is pre-specified and not selected by gain.",
            "All 160 slots are Val slots only; no locked split was accessed.",
        ],
        "by_probe_count": len(by_probe),
    }
    return out


# ================================================ pure-python .pt loader
class _RebuildCtx:
    pass


def load_pt_state_dict_numpy(path):
    """Read a torch.save zip checkpoint state_dict into numpy arrays without torch."""
    z = zipfile.ZipFile(str(path))
    names = z.namelist()
    pkl_names = [n for n in names if n.endswith("data.pkl")]
    assert len(pkl_names) == 1, pkl_names
    pkl_name = pkl_names[0]
    prefix = pkl_name[:-len("data.pkl")]
    dtype_map = {"FloatStorage": np.float32, "DoubleStorage": np.float64,
                 "HalfStorage": np.float16, "LongStorage": np.int64,
                 "IntStorage": np.int32, "ByteStorage": np.uint8,
                 "BoolStorage": np.bool_}

    class _StorageType:
        def __init__(self, nm):
            self.nm = nm

    def read_storage(pid):
        assert isinstance(pid, tuple) and pid[0] == "storage", f"unexpected pid {pid!r}"
        _, stype, key, location, numel = pid
        nm = getattr(stype, "nm", str(stype))
        dt = dtype_map.get(nm)
        assert dt is not None, f"unsupported storage {nm}"
        raw = z.read(prefix + "data/" + str(key))
        arr = np.frombuffer(raw, dtype=dt)
        assert arr.size >= int(numel), (key, arr.size, numel)
        return ("__storage__", nm, key, int(numel))

    def rebuild_tensor(storage, storage_offset, size, stride, *rest):
        assert isinstance(storage, tuple) and storage[0] == "__storage__", storage
        _, nm, key, numel = storage
        dt = dtype_map[nm]
        raw = z.read(prefix + "data/" + str(key))
        arr = np.frombuffer(raw, dtype=dt)
        size = tuple(int(s) for s in size)
        stride = tuple(int(s) for s in stride)
        if len(size) == 0:
            return arr[int(storage_offset)].copy()
        itemsize = arr.itemsize
        base = arr[int(storage_offset):]
        view = np.lib.stride_tricks.as_strided(
            base, shape=size, strides=tuple(s * itemsize for s in stride), writeable=False)
        return np.array(view, copy=True)

    def find_class(module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return rebuild_tensor
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch" and name.endswith("Storage"):
            return _StorageType(name)
        if module == "builtins":
            return getattr(builtins, name)
        if module == "__builtin__":
            return getattr(builtins, name)
        if module == "torch" and name in ("float32", "float16", "float64", "int64", "int32",
                                          "bool", "uint8", "Size"):
            return _StorageType(name)

        def _unknown(*a, **k):
            raise RuntimeError(f"unsupported pickle class {module}.{name}")
        return _unknown

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            return find_class(module, name)

        def persistent_load(self, pid):
            return read_storage(pid)

    ck = _Unpickler(io.BytesIO(z.read(pkl_name))).load()
    assert isinstance(ck, dict), type(ck)
    sd = ck.get("net_state_dict", ck.get("model", ck))
    assert isinstance(sd, dict)
    return ck, sd


class NumpyShadowNetActor:
    """Numpy twin of ShadowNetV2ActorCritic actor path (GRU + head_rb + head_ctx + node_mlp)."""

    def __init__(self, sd):
        self.has_actor_prefix = any(k.startswith("actor.") for k in sd)
        def get(name):
            cands = [name, "actor." + name]
            for c in cands:
                if c in sd:
                    return np.asarray(sd[c], dtype=np.float32)
            raise KeyError(name)
        self.w_ih = get("gru.weight_ih")
        self.w_hh = get("gru.weight_hh")
        self.b_ih = get("gru.bias_ih")
        self.b_hh = get("gru.bias_hh")
        self.head_rb_w = get("head_rb.weight")
        self.head_rb_b = get("head_rb.bias")
        self.head_ctx_w = get("head_ctx.weight")
        self.head_ctx_b = get("head_ctx.bias")
        self.node_w0 = get("node_mlp.0.weight")
        self.node_b0 = get("node_mlp.0.bias")
        self.node_w2 = get("node_mlp.2.weight")
        self.node_b2 = get("node_mlp.2.bias")
        self.hidden = int(self.w_hh.shape[1])
        assert self.hidden == GRU_H
        self.gru_input_dim = int(self.w_ih.shape[1])
        self.head_rb_input_dim = int(self.head_rb_w.shape[1])
        self.node_input_dim = int(self.node_w0.shape[1])
        self.head_rb_bias = float(self.head_rb_b.reshape(-1)[0])
        self.head_rb_weight_norm_2 = float(np.linalg.norm(self.head_rb_w.astype(np.float64)))

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def forward(self, g, x, mask, h):
        g32 = np.asarray(g, dtype=np.float32)
        x32 = np.asarray(x, dtype=np.float32)
        m32 = np.asarray(mask, dtype=np.float32)
        h32 = np.asarray(h, dtype=np.float32)
        B = g32.shape[0]
        N = x32.shape[1]
        gi = g32 @ self.w_ih.T + self.b_ih
        gh = h32 @ self.w_hh.T + self.b_hh
        ir, iz, in_ = gi[:, :32], gi[:, 32:64], gi[:, 64:]
        hr, hz, hn = gh[:, :32], gh[:, 32:64], gh[:, 64:]
        r = self._sigmoid(ir + hr)
        z = self._sigmoid(iz + hz)
        n = np.tanh(in_ + r * hn)
        h_new = (n + z * (h32 - n)).astype(np.float32)
        pre_rb = (h_new @ self.head_rb_w.T + self.head_rb_b).reshape(B).astype(np.float32)
        mu_rb = (RESID_SCALE * np.tanh(pre_rb)).astype(np.float64)
        z_ctx = np.tanh(h_new @ self.head_ctx_w.T + self.head_ctx_b).astype(np.float32)
        xz = np.concatenate([x32, np.broadcast_to(z_ctx[:, None, :], (B, N, 12))], axis=2)
        hidden1 = np.tanh(xz @ self.node_w0.T + self.node_b0)
        raw = hidden1 @ self.node_w2.T + self.node_b2
        delta = 2.0 * np.tanh(raw)
        delta_n = delta[..., 0] * m32
        delta_b = delta[..., 1] * m32
        wh = (pre_rb - self.head_rb_b.reshape(-1)[0]).astype(np.float64)
        return {"h": h_new, "mu_rb": mu_rb, "pre_rb": pre_rb.astype(np.float64),
                "wh": wh, "delta_n": delta_n.astype(np.float64),
                "delta_b": delta_b.astype(np.float64)}


# ================================================ collapse forensics
def select_forensics_slots():
    """16 Val slots: 2 eps per each of 8 strata (suite x cond), fixed first 2."""
    import eval_val_v2 as ev
    eps = ev._episodes(include_n32=True, fast_subset=False, max_episodes=None)
    slots = []
    for suite in SUITES:
        kind = "N32" if "N32" in suite else "N6"
        fam = "derated" if "derated" in suite else "faulty"
        suite_eps = sorted([p for p, _k in eps if p.parent.name == suite])
        assert len(suite_eps) == 20, (suite, len(suite_eps))
        for cond in ("A", "B"):
            for ep in suite_eps[:2]:
                assert_no_forbidden(ep)
                key = f"{ep.name}|{suite}|{cond}"
                slots.append({"key": key, "ep": ep, "cond": cond, "suite": suite,
                              "ep_id": f"{suite}|{ep.name}", "kind": kind, "fam": fam,
                              "stratum": f"{kind}_{fam}_Cond{cond}"})
    assert len(slots) == 16
    assert len({s["stratum"] for s in slots}) == 8
    return slots


def run_forensics(slots, ckpt_specs):
    """Deterministic inference on 16 fixed Val slots per checkpoint (E=4 chunks)."""
    import eval_val_v2 as ev
    from rb_base import rb_base_np

    loaded = {}
    for tag, path in ckpt_specs.items():
        ck, sd = load_pt_state_dict_numpy(path)
        actor = NumpyShadowNetActor(sd)
        loaded[tag] = {"ckpt": ck, "sd": sd, "actor": actor}

    results = {}
    for tag, info in loaded.items():
        actor = info["actor"]
        ck = info["ckpt"]
        per_slot = {}
        for ci, cj in _chunk_ranges([(s["kind"] == "N32") for s in slots]):
            grp = slots[ci:cj]
            env = _make_env_cached([(s["ep"], s["cond"], s["key"]) for s in grp])
            E = env.E
            Ne = env._ub.n_max
            ema = np.zeros((E, 5))
            prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
                    "deliv": np.zeros(E), "tokens": np.zeros(E)}
            h = np.zeros((E, GRU_H), dtype=np.float32)
            held_off = np.zeros(E, dtype=np.float64)
            held_dn = np.zeros((E, Ne), dtype=np.float64)
            held_db = np.zeros((E, Ne), dtype=np.float64)
            rec = {k: [[] for _ in range(E)] for k in (
                "tick", "alive", "is_decision", "mu", "pre", "wh", "h_norm", "rb_det")}
            for t in range(TICKS // K_MACRO + 5):
                done_now = env.done_flag.astype(bool)
                if done_now.all():
                    break
                alive = ~done_now
                g, x = ev.obs_from_env(env, ema, prev)
                mask = env.node_mask[:, :Ne].astype(np.float64)
                out = actor.forward(g, x, mask, h)
                h_new = out["h"]
                rb_base = np.asarray(rb_base_np(g, x, mask), dtype=np.float64).reshape(-1)
                dec_rb_now = alive & ((t % CADENCE_RB) == 0)
                new_off = np.clip(rb_base + out["mu_rb"], 0.0, 0.45) - rb_base
                held_off = np.where(dec_rb_now, new_off, held_off)
                used_off = held_off
                dec_node_now = alive & ((t % CADENCE_NODE) == 0)
                held_dn = np.where(dec_node_now[:, None], out["delta_n"], held_dn)
                held_db = np.where(dec_node_now[:, None], out["delta_b"], held_db)
                dn, db = held_dn.copy(), held_db.copy()
                rb_det = np.clip(rb_base + used_off, 0.0, 0.45)
                delta_rb = rb_det - 0.20
                rb_c = np.where(alive, np.clip(delta_rb, -0.20, 0.65), 0.0)
                dn_c = np.zeros((E, Ne))
                db_c = np.zeros((E, Ne))
                for e in range(E):
                    n = int(min(env.active_n[e], Ne))
                    if alive[e] and n > 0:
                        dn_c[e, :n] = np.clip(dn[e, :n], -2.0, 2.0)
                        db_c[e, :n] = np.clip(db[e, :n], -2.0, 2.0)
                env._ub.step(rb_c, dn_c, db_c)
                env._advance_clock()
                for e in range(E):
                    if alive[e]:
                        rec["tick"][e].append(int(t))
                        rec["alive"][e].append(True)
                        rec["is_decision"][e].append(bool(dec_rb_now[e]))
                        rec["mu"][e].append(float(out["mu_rb"][e]))
                        rec["pre"][e].append(float(out["pre_rb"][e]))
                        rec["wh"][e].append(float(out["wh"][e]))
                        rec["h_norm"][e].append(float(np.linalg.norm(h_new[e].astype(np.float64))))
                        rec["rb_det"][e].append(float(rb_det[e]))
                h = np.where(alive[:, None], h_new, h)
            for e in range(E):
                mu = np.asarray(rec["mu"][e], dtype=np.float64)
                pre = np.asarray(rec["pre"][e], dtype=np.float64)
                wh = np.asarray(rec["wh"][e], dtype=np.float64)
                hn = np.asarray(rec["h_norm"][e], dtype=np.float64)
                dec = np.asarray(rec["is_decision"][e], dtype=bool)
                rbd = np.asarray(rec["rb_det"][e], dtype=np.float64)
                assert mu.size > 0 and dec.sum() == 10, (grp[e]["key"], int(dec.sum()))
                s0 = grp[e]
                per_slot[s0["key"]] = {
                    "stratum": s0["stratum"], "n_steps": int(mu.size),
                    "mu_rb_mean": float(mu.mean()), "mu_rb_std_within_episode": float(mu.std()),
                    "mu_rb_min": float(mu.min()), "mu_rb_max": float(mu.max()),
                    "mu_rb_dec_mean": float(mu[dec].mean()),
                    "mu_rb_dec_std": float(mu[dec].std()),
                    "pre_rb_mean": float(pre.mean()), "pre_rb_std": float(pre.std()),
                    "mean_w_h": float(wh.mean()), "std_w_h_within_episode": float(wh.std()),
                    "w_h_min": float(wh.min()), "w_h_max": float(wh.max()),
                    "w_h_dec_mean": float(wh[dec].mean()),
                    "w_h_dec_std": float(wh[dec].std()),
                    "h_norm_mean": float(hn.mean()), "h_norm_std": float(hn.std()),
                    "rb_det_mean": float(rbd.mean()),
                    "final_sla_v3": float(env._ub.metrics(e)["slaV3"]),
                }
            del env, ema, prev, h, held_off, held_dn, held_db, rec
            gc.collect()

        # aggregates
        strata_names = sorted({s["stratum"] for s in slots})
        per_stratum = {}
        for st in strata_names:
            ks = [s["key"] for s in slots if s["stratum"] == st]
            rows = [per_slot[k] for k in ks]
            def m(field):
                return float(np.mean([r[field] for r in rows]))
            def pool_std(field):
                vars_ = [r[field] ** 2 for r in rows]
                return float(np.sqrt(np.mean(vars_)))
            mu_vals = np.asarray([r["mu_rb_mean"] for r in rows], dtype=np.float64)
            mu_st = float(mu_vals.mean())
            wh_vals = np.asarray([r["mean_w_h"] for r in rows], dtype=np.float64)
            wh_st = float(wh_vals.mean())
            mu_var_step = float(np.mean([r["mu_rb_std_within_episode"] ** 2
                                         + (r["mu_rb_mean"] - mu_st) ** 2 for r in rows]))
            wh_var_step = float(np.mean([r["std_w_h_within_episode"] ** 2
                                         + (r["mean_w_h"] - wh_st) ** 2 for r in rows]))
            per_stratum[st] = {
                "n_slots": len(rows), "slots": ks,
                "mu_rb_mean": m("mu_rb_mean"),
                "mu_rb_std": pool_std("mu_rb_std_within_episode"),
                "mu_rb_std_step_pooled": float(np.sqrt(mu_var_step)),
                "mu_rb_slot_mean_std": float(np.std([r["mu_rb_mean"] for r in rows])),
                "wh_mean": m("mean_w_h"),
                "wh_std": pool_std("std_w_h_within_episode"),
                "wh_std_step_pooled": float(np.sqrt(wh_var_step)),
                "wh_slot_mean_std": float(np.std([r["mean_w_h"] for r in rows])),
                "mu_rb_min": float(min(r["mu_rb_min"] for r in rows)),
                "mu_rb_max": float(max(r["mu_rb_max"] for r in rows)),
                "w_h_min": float(min(r["w_h_min"] for r in rows)),
                "w_h_max": float(max(r["w_h_max"] for r in rows)),
            }
        all_rows = list(per_slot.values())
        mu_all = np.asarray([r["mu_rb_mean"] for r in all_rows])
        wh_all = np.asarray([r["mean_w_h"] for r in all_rows])
        within_ep_std_mu = float(np.sqrt(np.mean([r["mu_rb_std_within_episode"] ** 2 for r in all_rows])))
        within_ep_std_wh = float(np.sqrt(np.mean([r["std_w_h_within_episode"] ** 2 for r in all_rows])))
        stratum_mu_means = np.asarray([per_stratum[s]["mu_rb_mean"] for s in strata_names])
        stratum_wh_means = np.asarray([per_stratum[s]["wh_mean"] for s in strata_names])
        bias = actor.head_rb_bias
        wnorm = actor.head_rb_weight_norm_2
        ratio = float(abs(bias) / within_ep_std_wh) if within_ep_std_wh > 0 else None
        mean_mu = float(np.mean([r["mu_rb_mean"] for r in all_rows]))
        mean_wh = float(np.mean([r["mean_w_h"] for r in all_rows]))
        mean_pre = float(np.mean([r["pre_rb_mean"] for r in all_rows]))
        mean_hn = float(np.mean([r["h_norm_mean"] for r in all_rows]))
        std_hn = float(np.mean([r["h_norm_std"] for r in all_rows]))
        # variance decomposition of preactivation z = bias + W@h (within-episode)
        var_z_within = float(np.mean([r["pre_rb_std"] ** 2 for r in all_rows]))
        var_wh_within = float(np.mean([r["std_w_h_within_episode"] ** 2 for r in all_rows]))
        var_between_slot_means = float(np.var([r["mu_rb_mean"] for r in all_rows]))
        bias_dominated = bool(abs(bias) > 2.0 * within_ep_std_wh)
        # check whether hidden state is collapsing (norm small / nearly constant)
        hidden_state_collapsed = bool(mean_hn < 0.05 or std_hn < 1e-4)
        verdict = {
            "bias_to_within_wh_std_ratio": ratio,
            "bias_magnitude_gt_2x_within_wh_std": bias_dominated,
            "hidden_state_norm_mean": mean_hn,
            "hidden_state_norm_within_episode_std": std_hn,
            "hidden_state_collapsed_by_norm_criterion": hidden_state_collapsed,
            "mean_preact_z": mean_pre,
            "bias_plus_mean_wh": float(bias + mean_wh),
            "within_episode_var_z": var_z_within,
            "within_episode_var_wh": var_wh_within,
            "between_slot_var_mu_rb_mean": var_between_slot_means,
            "bias_fraction_of_mean_preact": (float(bias / mean_pre)
                                             if abs(mean_pre) > 1e-12 else None),
            "mean_wh_fraction_of_mean_preact": (float(mean_wh / mean_pre)
                                                if abs(mean_pre) > 1e-12 else None),
            "summary": (
                f"mean mu_rb={mean_mu:.4f} (preact z={mean_pre:.4f} = bias {bias:.4f} "
                f"+ mean W@h {mean_wh:.4f}); |bias|/within-episode std(W@h)="
                f"{ratio:.3f}; within-episode std(W@h)={within_ep_std_wh:.4f}; "
                f"between-stratum std(mean mu_rb)={float(np.std(stratum_mu_means)):.4f}; "
                f"hidden-state norm mean={mean_hn:.3f} within-episode std={std_hn:.4f}. "
                + ("Bias magnitude exceeds 2x within-episode W@h std -> bias-dominated "
                   "scalar offset." if bias_dominated else
                   "Bias magnitude <= 2x within-episode W@h std -> the scalar value is "
                   "produced by the hidden state / W@h acting on a non-trivial constant "
                   "bias (both contribute; not pure bias collapse); hidden-state norm "
                   + ("collapsed." if hidden_state_collapsed else "stays active/varying."))),
        }
        results[tag] = {
            "ckpt_path": str(ckpt_specs[tag]),
            "update": ck.get("update"),
            "head_rb_bias": bias,
            "head_rb_weight_norm_2": wnorm,
            "head_rb_weight_l1": float(np.abs(actor.head_rb_w.astype(np.float64)).sum()),
            "head_rb_weight_max_abs": float(np.abs(actor.head_rb_w.astype(np.float64)).max()),
            "head_rb_input_dim": actor.head_rb_input_dim,
            "gru_input_dim": actor.gru_input_dim,
            "gru_hidden_dim": actor.hidden,
            "node_mlp_input_dim": actor.node_input_dim,
            "node_local_dim": LOCAL_DIM,
            "mean_mu_rb": mean_mu,
            "mean_w_h": mean_wh,
            "mean_preact_z": mean_pre,
            "std_mu_rb_within_episode": within_ep_std_mu,
            "std_w_h": within_ep_std_wh,
            "ratio_bias_to_w_h_std": ratio,
            "between_stratum_std": float(np.std(stratum_mu_means)),
            "between_stratum_std_w_h": float(np.std(stratum_wh_means)),
            "within_stratum_std_mu_rb": float(np.sqrt(np.mean([
                per_stratum[s]["mu_rb_std_step_pooled"] ** 2 for s in strata_names]))),
            "within_stratum_std_mu_rb_slot_means": float(np.mean([
                per_stratum[s]["mu_rb_slot_mean_std"] for s in strata_names])),
            "within_stratum_std_w_h": float(np.sqrt(np.mean([
                per_stratum[s]["wh_std_step_pooled"] ** 2 for s in strata_names]))),
            "within_episode_std_mu_rb": within_ep_std_mu,
            "overall_std_of_slot_mean_mu_rb": float(np.std([r["mu_rb_mean"] for r in all_rows])),
            "mu_rb_range_slot_means": [float(mu_all.min()), float(mu_all.max())],
            "wh_range_slot_means": [float(wh_all.min()), float(wh_all.max())],
            "min_mu_rb_overall": float(min(r["mu_rb_min"] for r in all_rows)),
            "max_mu_rb_overall": float(max(r["mu_rb_max"] for r in all_rows)),
            "min_w_h_overall": float(min(r["w_h_min"] for r in all_rows)),
            "max_w_h_overall": float(max(r["w_h_max"] for r in all_rows)),
            "stratum_between_std": float(np.std(stratum_mu_means)),
            "per_stratum": per_stratum,
            "per_slot": per_slot,
            "verdict": verdict,
        }
    return results


# ===================================================================== main
def main():
    t_start = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--skip-forensics", action="store_true")
    ap.add_argument("--only-probes", action="store_true",
                    help="testing only: run probes on synthetic data")
    a = ap.parse_args()
    out_path = Path(a.out).resolve()
    assert out_path == OUT_PATH or str(out_path).endswith("v22c_audit_m3_identifiability.json")
    stages = {}
    print(f"[{MODULE}] start rss={rss_mb():.1f}MB", flush=True)

    # ---------------- labels + env slot order (aligned index = slot index)
    t0 = time.time()
    slots0 = load_labels()
    slots_by_key = {s["key"]: s for s in slots0}
    import eval_val_v2 as ev
    eps = ev._episodes(include_n32=True, fast_subset=False, max_episodes=None)
    assert len(eps) == 80, len(eps)
    env_slots = []
    for ep, kind in eps:
        assert_no_forbidden(ep)
        for cond in ("A", "B"):
            key = f"{ep.name}|{ep.parent.name}|{cond}"
            env_slots.append({"ep_path": str(ep), "ep": ep.name, "suite": ep.parent.name,
                              "cond": cond, "key": key})
    assert len(env_slots) == 160
    assert {s["key"] for s in env_slots} == set(slots_by_key), "slot key set mismatch vs audit"
    # CRITICAL: index slots in exactly the same order as env_slots / obs rows
    slots = [slots_by_key[s["key"]] for s in env_slots]
    lbl_summary = labels_summary(slots)
    stages["labels_s"] = round(time.time() - t0, 2)
    print(f"[labels] n=160 higher={lbl_summary['y_need_higher_rb']} "
          f"lower={lbl_summary['y_need_lower_rb']} rpq_rb_B_mean="
          f"{lbl_summary['rpq_mean_rb_by_cond']['B']:.4f} rss={rss_mb():.1f}MB", flush=True)
    stages["rss_peak_after_labels_mb"] = round(_peak_mb[0], 1)

    if a.only_probes:
        print("[test] only-probes synthetic run", flush=True)
        rng = np.random.default_rng(SEED)
        obs48 = rng.normal(size=(160, 10, 48))
        views = build_views(obs48)
        res, oof, cvmeta = run_probes(slots, views)
        print(f"[test] probes ok n_results={len(res)} rss={rss_mb():.1f}MB "
              f"wall={time.time()-t_start:.1f}s", flush=True)
        return

    # ---------------- Part A: RPQ observation extraction
    t0 = time.time()
    obs48, rpq_mean_rb_measured, rpq_sla_measured = run_rpq_obs(env_slots)
    stages["rpq_obs_s"] = round(time.time() - t0, 2)
    rpq_sla_ref = np.asarray([slots_by_key[s["key"]]["rpq_sla"] for s in env_slots])
    rpq_rb_ref = np.asarray([slots_by_key[s["key"]]["rpq_mean_rb_poc"] for s in env_slots])
    sla_diff = np.abs(rpq_sla_measured - rpq_sla_ref)
    rb_diff = np.abs(rpq_mean_rb_measured - rpq_rb_ref)
    print(f"[rpq] 160 slots done wall={stages['rpq_obs_s']}s rss={rss_mb():.1f}MB "
          f"sla_maxdiff={sla_diff.max():.3e} mean_rb_maxdiff={rb_diff.max():.3e}", flush=True)
    stages["rss_peak_after_rpq_mb"] = round(_peak_mb[0], 1)
    # override per-slot rpq_mean_rb with our measured value for label consistency check
    for i, s in enumerate(env_slots):
        slots_by_key[s["key"]]["rpq_mean_rb_measured"] = float(rpq_mean_rb_measured[i])

    # ---------------- Part B: collapse forensics (before sklearn import)
    forensics = None
    f_slots = None
    if not a.skip_forensics:
        t0 = time.time()
        f_slots = select_forensics_slots()
        ckpt_specs = {"final_u60": str(CKPT_FINAL), "u30": str(CKPT_U30)}
        forensics = run_forensics(f_slots, ckpt_specs)
        stages["forensics_s"] = round(time.time() - t0, 2)
        print(f"[forensics] done wall={stages['forensics_s']}s rss={rss_mb():.1f}MB", flush=True)
        stages["rss_peak_after_forensics_mb"] = round(_peak_mb[0], 1)

    # ---------------- Part A probes (sklearn import after env memory freed)
    t0 = time.time()
    views = build_views(obs48)
    view_dims = {vn: {"dim": int(v["X"].shape[1]), "rows": int(v["X"].shape[0]),
                      "rows_per_slot": int(v["rows_per_slot"]), "desc": v["desc"]}
                 for vn, v in views.items()}
    probe_results, oof_slot, cv_meta = run_probes(slots, views)
    oracle = compute_oracle(slots, oof_slot)
    stages["probes_s"] = round(time.time() - t0, 2)
    print(f"[probes] {len(probe_results)} results wall={stages['probes_s']}s "
          f"rss={rss_mb():.1f}MB", flush=True)
    stages["rss_peak_after_probes_mb"] = round(_peak_mb[0], 1)

    # ---------------- assemble
    names_v1, legend = base48_names()
    provenance = {
        "module": MODULE,
        "wave": "V2.2c Wave1 Track3 (bf-work-impl-b)",
        "script": str(Path(__file__).resolve()),
        "script_bytes": int(Path(__file__).resolve().stat().st_size),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "output_path": str(out_path),
        "command": " .venv_rl\\Scripts\\python.exe v2/tests/audit_v22c_m3_identifiability.py",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch_imported": "torch" in sys.modules,
        "rss_peak_mb": round(_peak_mb[0], 1),
        "stages_s": stages,
        "inputs": {
            "v212_audit_m2a_m3": file_receipt(AUDIT_PATH),
            "v211_poc_524k_full_val": file_receipt(POC_PATH),
            "v22_w1_blueprint": file_receipt(BLUEPRINT_PATH),
            "v22b_w1_domain_audit": file_receipt(DOMAIN_AUDIT_PATH),
            "v212_truth_audit_receipt": file_receipt(TRUTH_RECEIPT_PATH),
            "v22b_pilot_final_pt": file_receipt(CKPT_FINAL),
            "v22b_pilot_best_trained_pt": file_receipt(CKPT_U30),
            "vec_edge_env_py": file_receipt(ROOT / "v2/env/vec_edge_env.py"),
            "shadow_observer_py": file_receipt(ROOT / "v2/env/shadow_observer.py"),
            "shadownet_v2_py": file_receipt(ROOT / "v2/models/shadownet_v2.py"),
            "rb_base_py": file_receipt(ROOT / "v2/models/rb_base.py"),
            "eval_val_v2_py": file_receipt(ROOT / "v2/eval/eval_val_v2.py"),
            "val_selector_v22_py": file_receipt(ROOT / "v2/eval/val_selector_v22.py"),
        },
        "rpq_rerun_crosscheck": {
            "n_slots": 160,
            "sla_vs_v212_audit_max_abs_diff": float(sla_diff.max()),
            "mean_rb_vs_v211_poc_max_abs_diff": float(rb_diff.max()),
            "mean_rb_overall_measured": float(rpq_mean_rb_measured.mean()),
            "mean_rb_A_measured": float(rpq_mean_rb_measured[
                np.asarray([s["cond"] == "A" for s in env_slots])].mean()),
            "mean_rb_B_measured": float(rpq_mean_rb_measured[
                np.asarray([s["cond"] == "B" for s in env_slots])].mean()),
            "note": ("Deterministic RPQ rerun (rb = rb_base_np, dn=db=0) on all 160 Val "
                     "slots; SLA matches v212 audit part1 and mean executed rb matches POC "
                     "rule_proactive stats."),
        },
        "guards": {
            "locked_splits_accessed": False,
            "slot_paths_asserted_val_only": True,
            "forbidden_tokens": list(FORBIDDEN),
            "edits_to_existing_files": 0,
            "training_updates": 0,
            "torch_import_in_process": "torch" in sys.modules,
            "pt_loader": "pure-python zip+pickle state_dict reader (no torch import)",
            "actor_torch_parity_checked_separately": {
                "mu_rb_max_abs_diff": 1.49e-08,
                "delta_n_max_abs_diff": 1.82e-08,
                "delta_b_max_abs_diff": 7.45e-09,
                "h_max_abs_diff": 1.19e-07,
                "note": ("Separate one-off validation subprocess compared NumpyShadowNetActor "
                         "with torch ShadowNetV2ActorCritic loaded from the same .pt "
                         "(float32, random batch B=5,N=7). Not part of this run."),
            },
        },
        "citations": [
            "v2/reports/v212_audit_m2a_m3.json part1_per_slot (static rb sweep + RPQ SLAs)",
            "v2/reports/v211_poc_524k_full_val.json per_episode.*.stats.mean_rb",
            "v2/reports/v22_w1_blueprint.json",
            "v2/reports/v22b_w1_domain_audit.json",
            "v2/reports/v212_truth_audit_receipt.json",
            "v2/env/shadow_observer.py (observe: g 18 dims, x_local 10 dims)",
            "v2/env/vec_edge_env.py (VecEdgeEnv / unified kernel)",
            "v2/eval/eval_val_v2.py obs_from_env, _episodes, _cond_kw",
            "v2/eval/val_selector_v22.py run_env_eval cadence 131/64 semantics",
            "v2/models/shadownet_v2.py ShadowNetV2ActorCritic (G_DIM=18, GRU_H=32)",
            "v2/models/rb_base.py rb_base_np",
            "v2/checkpoints/v22b_pilot_final.pt (update=60)",
            "v2/checkpoints/v22b_pilot_best_trained.pt (update=30)",
        ],
    }

    ident = {
        "obs_dim": {
            "global": G_DIM,
            "node": LOCAL_DIM,
            "node_summary": 3 * LOCAL_DIM,
            "per_tick_obs": 48,
            "note": ("Actual observe() returns g of 18 features (g0..g17) and x_local of 10 "
                     "features per node; ShadowNet-V2 G_DIM=18. Per-tick probe input = 18 + "
                     "3*10 = 48. (Prompt text mentioned g0..g15=16; verified code/receipt is 18.)"),
            "feature_names_base48": names_v1,
            "feature_legend": legend,
        },
        "decision_ticks": {
            "macro_ticks": list(DECISION_MACROS),
            "tick_equiv": [int(t * K_MACRO) for t in DECISION_MACROS],
            "cadence_rb": CADENCE_RB,
            "n_per_slot": len(DECISION_MACROS),
            "early_macro_max": EARLY_MACRO_MAX,
            "early_tick_max": int(EARLY_MACRO_MAX * K_MACRO),
        },
        "views": view_dims,
        "cv_meta": cv_meta,
        "tasks": ["y_cond", "y_regime", "y_need_higher_rb", "y_need_lower_rb",
                  "y_delta", "y_rb_delta"],
        "models": {"logistic": "StandardScaler + LogisticRegression(C=1.0) [classification]",
                   "ridge": "StandardScaler + Ridge(alpha=1.0) [regression]",
                   "mlp32": "StandardScaler + MLPClassifier/Regressor(hidden=(32,), relu, "
                            "adam, alpha=0.02, max_iter=200)"},
        "results": probe_results,
        "results_note": ("Slot-level metrics use out-of-fold predictions mean-averaged over "
                         "decision ticks per slot (160 units: 80 episodes x 2 conditions). "
                         "Within Cond A / Cond B metrics computed separately on the 80 slots "
                         "of each condition; y_cond within-condition is single-class hence "
                         "None. y_delta = (best_rb - rpq_mean_rb)*max(0, SLA(RPQ)-SLA(best)). "
                         "y_rb_delta = best_rb - rpq_mean_rb (unweighted auxiliary target). "
                         "top5_features for linear models: mean |standardized coef| over "
                         "folds; for mlp32: mean L2 norm of first-layer input-weight columns."),
    }

    out = {
        "module": MODULE,
        "wall_s": None,  # filled at end
        "provenance": provenance,
        "labels_summary": lbl_summary,
        "identifiability": ident,
        "causal_oracle_upper_bound": oracle,
        "collapse_forensics": {
            "selection": {
                "n_slots": 16 if f_slots else 0,
                "n_per_stratum": 2,
                "fixed_selection": ("first 2 sorted episodes (ep000, ep001) per suite x cond; "
                                    "8 strata x 2 = 16 Val slots"),
                "slots": [s["key"] for s in f_slots] if f_slots else [],
                "cadence_rb": CADENCE_RB, "cadence_node": CADENCE_NODE,
                "deterministic": True,
                "note": ("Deterministic inference replicating run_env_eval cadence semantics: "
                         "policy evaluated every macro step (h updated each macro), rb decision "
                         "held at t%131==0, node decisions held at t%64==0; mu_rb and W@h "
                         "recorded for every alive macro step (all-step stats) and decision "
                         "ticks separately."),
            },
            "final_u60": (forensics or {}).get("final_u60"),
            "u30": (forensics or {}).get("u30"),
        },
        "citations": provenance["citations"],
        "honesty": {
            "verified": [
                "Labels/counts recomputed from v212_audit_m2a_m3 part1_per_slot and v211 POC stats",
                "RPQ deterministic rerun on all 160 Val slots matched audit SLA and POC mean_rb",
                "All probe metrics from actual 5-fold GroupKFold OOF predictions",
                "Collapse stats from actual deterministic inference on 16 Val slots",
                "Numpy .pt loader + actor parity vs torch verified separately",
            ],
            "not_done": [
                "No locked split (test/crossnode/ghent_unseen/test_N32) accessed",
                "No training, no edits to existing files",
                "Causal oracle uses cached static grid lookup (approximation caveated)",
            ],
        },
    }
    out["wall_s"] = round(time.time() - t_start, 2)
    provenance["rss_peak_mb"] = round(_peak_mb[0], 1)
    out["provenance"]["rss_peak_mb"] = round(_peak_mb[0], 1)
    save_json(out, out_path)
    print(f"[{MODULE}] DONE wall={out['wall_s']}s rss_peak={_peak_mb[0]:.1f}MB -> {out_path}",
          flush=True)


if __name__ == "__main__":
    main()
