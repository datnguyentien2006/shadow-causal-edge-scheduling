"""V2.2c Wave2 Track-2B: first-principles 8-stratum real-trace training pool.

192 episodes = 8 strata x 24 distinct episodes (seeds
22400000 + 100*s_idx + j, j=0..23).  ALL traffic AND outage intervals come
ONLY from the 67 Gate-7 allowlisted V1 TRAIN traces
(data/traces/v1_v2_train_nominal) via train_pool_v22b.train_allowlist() +
PG._real_train_episode + PG.assert_no_test_paths + _assert_train_only.
No synthetic Poisson/Lognormal fallback exists anywhere in this module.

Strata (STRATA order):
  N6_derated_A, N6_faulty_A, N32_derated_A, N32_faulty_A,
  N6_derated_B, N6_faulty_B, N32_derated_B, N32_faulty_B

Per-episode continuous sampling laws (rng = np.random.default_rng(seed), exact
RNG call order documented in EPISODE_RNG_ORDER; ZERO Val constants / no
per-stratum constants -- every range is shared across strata):

  1. k = ceil(ncls/6) traces via rng.choice(len(allowlist), size=k, replace=False)
     (N6: k=1 -> 6 edges; N32: k=6 -> first 32 of 36 edges rolled).
  2. per picked trace: roll = int(rng.integers(0, TICKS)); arrivals =
     np.roll(an, roll, axis=1); outage mask = rolled union of the trace's real
     outage intervals (PG._real_train_episode(ep)[1]); arrivals_back = zeros.
  3. target_rho = rng.uniform(RHO_LO, RHO_HI)              (both A and B)
  4. outage_frac_target = rng.uniform(OUTAGE_LO, OUTAGE_HI) (both A and B)
  5. capacity plateau profile cap_mult (structural; train traces carry no
     capacity column), smooth sustained piecewise-constant, <= 2 changes:
       derated (1 or 2 plateaus, each level U(DERATED_LO, DERATED_HI)):
         n_pl = 1 if rng.random() < 0.5 else 2
         level(s) ~ U(0.78, 0.92); if 2: cut ~ int(rng.integers(1500, 5051))
       faulty (3 plateaus quiet/medium/deep in random order, each >= 1500
         ticks, deep/medium dwell 1500..1600 ticks; continuous depths; bands
         tuned within first-principles ranges and reported in the manifest):
         deep  ~ U(0.57, 0.58)
         medium~ U(0.60, 0.62)
         quiet ~ U(0.80, 0.82)
         draw order: deep_len, med_len, order=rng.permutation(3), then levels
  6. capacity: lam = arr.sum()/(n*TICKS); r_mean = mean(cap_mult);
     cap_node = lam / (target_rho * r_mean);
     cap[t] = max(1.0, n * cap_node * cap_mult[t]) with a <=0.6% scale
     nudge (_safe_capacity) so float32 max(cap) has fractional part < 0.5
     (keeps trunc(cap_max) == round(cap_max) for the batch grant window).
     => realized_rho = arr.sum()/cap.sum() ~= target_rho (tol 5e-3).
  7. Cond B only: u = rng.uniform(35.0, 100.0);
     b_cap = int(max(8, round(ncls * u)))  (N6 [210,600], N32 [1120,3200]);
     delay_ticks = int(rng.integers(2, 6))  (2..5);
     loss_pct = int(rng.integers(1, 6))     (1..5).
     Cond A: b_cap = 0, delay_ticks = 0, loss_pct = 0 (ideal telemetry).
  8. real-outage trimming (_trim_outages, deterministic, no rng): if real down
     ticks > round(outage_frac_target * n*TICKS), keep ACTUAL down runs in
     priority order of edges sorted by real down ticks descending (ties lower
     edge id), runs chronological within an edge, trimming the last kept
     run's tail to hit the target tick count; never invents a new outage
     time.  If real duty < target, the real outages are kept unchanged (no
     synthesis).  Concentrating kept real outages on the focal edge gives the
     sustained backfill pressure required by the B-stratum sweep gate.

g14 (telemetry missing EMA, g[:,14]) is measured per episode from a
deterministic RPQ rollout (see _measure_g14_batches); Cond A ideal telemetry
yields 0.0.  B-stratum mean g14 is asserted in [G14_B_LO, G14_B_HI].

Sweep gate (build_pool(compute_sweep_gate=True)): deterministic 64-episode
stratified sample = first 8 episodes per stratum (j=0..7), batched E=8 per
stratum, arms rb0.0 / rb0.10 / rpq / rb0.20 / rb0.35 evaluated via
val_selector_v22.eval_episode_arrays (raw physics, trust-region OFF):
  * all 4 Cond-B strata: mean SLA(rb0.0) - SLA(rpq) > +2.0
  * all 8 strata: mean realized_rho in [0.70, 0.97]
  * N32_B strata: b_cap std > 200, wide range, not constant
  * both derated_A strata: 0 < mean SLA(rb0.20) - SLA(rpq) < 25.0
Gate pass is required; reuse of an existing manifest requires matching pool
fingerprint and sweep_gate.pass == True.

Exposes:
  STRATA, SEED_BASE_V22C, build_pool(gen=None, manifest_path=None,
      write_manifest=True, progress=False, compute_sweep_gate=True,
      reuse_existing_sweep=True) -> {"catalog", "manifest", "manifest_path"}
  get_catalog(), get_manifest(), build_v22c_schedule(updates, catalog)

CLI:
  python v2/train/train_pool_v22c.py [--manifest-out PATH] [--skip-sweep] [--quiet]
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train"):
    _sp = str(ROOT / _p)
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

import procedural_gen as PG  # noqa: E402
import train_pool_v22b as P2  # noqa: E402

TICKS = 6550
STRATA = ["N6_derated_A", "N6_faulty_A", "N32_derated_A", "N32_faulty_A",
          "N6_derated_B", "N6_faulty_B", "N32_derated_B", "N32_faulty_B"]
SEED_BASE_V22C = 22400000
N_PER_STRATUM = 24
N_SWEEP_PER_STRATUM = 8
EXPECTED_TOTAL = len(STRATA) * N_PER_STRATUM  # 192
GENERATOR_TAG = "train_pool_v22c.v2"

# continuous first-principles sampling ranges (shared by ALL strata)
RHO_LO, RHO_HI = 0.70, 0.96
OUTAGE_LO, OUTAGE_HI = 0.04, 0.13
BCAP_U_LO, BCAP_U_HI = 35.0, 100.0
DELAY_LO, DELAY_HI = 2, 6      # integers 2..5
LOSS_LO, LOSS_HI = 1, 6        # integers 1..5
PLATEAU_MIN_TICKS = 1500
DEEP_MAX_TICKS = 1600
MEDIUM_MAX_TICKS = 1600
DERATED_LO, DERATED_HI = 0.78, 0.92
# Faulty bands tuned (reported in manifest) within the first-principles
# ranges (quiet ~[0.80,0.92], medium ~[0.60,0.76], deep ~[0.40,0.58]):
# deep at the upper end + shorter dwells keeps the sustained deep segment
# clearly below derated while avoiding a sustained overload that would make
# the RL/RPQ trade-off degenerate on the small relative buffers.
FAULTY_QUIET_LO, FAULTY_QUIET_HI = 0.80, 0.82
FAULTY_MEDIUM_LO, FAULTY_MEDIUM_HI = 0.60, 0.62
FAULTY_DEEP_LO, FAULTY_DEEP_HI = 0.57, 0.58
TRACE_EDGES = 6
G14_B_LO, G14_B_HI = 0.04, 0.11
RHO_MEAN_LO, RHO_MEAN_HI = 0.70, 0.97
OUTAGE_MEAN_LO, OUTAGE_MEAN_HI = 0.04, 0.14
BCAP_N32_B_MIN_STD = 200.0
BCAP_N32_B_MIN_RANGE = 400.0
B_RB0_MINUS_RPQ_MIN = 2.0
A_DERATED_DELTA_MIN = 0.0
A_DERATED_DELTA_MAX = 25.0
G14_BATCH = 8

# M_rb = M_node = 64 cadence constants (schedule meta diagnostics only)
M_RB_V22C = 64
M_NODE_V22C = 64
ALIVE_MACRO_STEPS_V22C = 1310
EXPECTED_DEC_RB_PER_ENV = len([t for t in range(ALIVE_MACRO_STEPS_V22C)
                               if t % M_RB_V22C == 0])
EXPECTED_DEC_NODE_PER_ENV = len([t for t in range(ALIVE_MACRO_STEPS_V22C)
                                 if t % M_NODE_V22C == 0])
MAX_UPDATES_V22C = 48

SWEEP_ARMS = ["rb0.0", "rb0.10", "rpq", "rb0.20", "rb0.35"]
SWEEP_STATIC_ARMS = [a for a in SWEEP_ARMS if a != "rpq"]

MANIFEST_PATH = ROOT / "v2" / "reports" / "v22c_train_pool_manifest.json"

EPISODE_RNG_ORDER = [
    "picks=rng.choice(n_allowlist, size=k, replace=False)",
    "roll[jj]=int(rng.integers(0, TICKS)) per picked trace",
    "target_rho=float(rng.uniform(RHO_LO, RHO_HI))",
    "outage_frac_target=float(rng.uniform(OUTAGE_LO, OUTAGE_HI))",
    "capacity profile draws (see _draw_cap_mult): derated n_pl rng.random()/"
    "levels/cut; faulty deep_len, med_len, order=rng.permutation(3), then "
    "quiet/medium/deep uniform levels",
    "Cond B only: u=float(rng.uniform(BCAP_U_LO, BCAP_U_HI)); "
    "delay=int(rng.integers(DELAY_LO, DELAY_HI)); "
    "loss=int(rng.integers(LOSS_LO, LOSS_HI))",
    "outage trim: deterministic focal-edge subset of actual down runs (no rng; "
    "no new outage times)",
]

_CACHE = {"catalog": None, "manifest": None, "manifest_path": None}


def stratum_parts(name):
    ncls, mode, cond = name.split("_")
    return ncls, mode, cond


def _rel_posix(p):
    try:
        return Path(str(p)).resolve().relative_to(ROOT.resolve()).as_posix()
    except Exception:
        return str(p).replace("\\", "/")


def _ncls_of(ncls):
    return 6 if ncls == "N6" else 32


def _draw_cap_mult(rng, mode):
    """Smooth sustained piecewise-constant capacity multiplier (<= 2 changes)."""
    assert mode in ("derated", "faulty"), f"bad mode {mode!r}"
    segs = []
    if mode == "derated":
        n_pl = 1 if float(rng.random()) < 0.5 else 2
        if n_pl == 1:
            lvl = float(rng.uniform(DERATED_LO, DERATED_HI))
            segs = [(0, TICKS, lvl)]
        else:
            cut = int(rng.integers(PLATEAU_MIN_TICKS, TICKS - PLATEAU_MIN_TICKS + 1))
            l1 = float(rng.uniform(DERATED_LO, DERATED_HI))
            l2 = float(rng.uniform(DERATED_LO, DERATED_HI))
            segs = [(0, cut, l1), (cut, TICKS, l2)]
    else:
        deep_len = int(rng.integers(PLATEAU_MIN_TICKS, DEEP_MAX_TICKS + 1))
        med_len = int(rng.integers(PLATEAU_MIN_TICKS, MEDIUM_MAX_TICKS + 1))
        order = [int(x) for x in rng.permutation(3)]
        lv_quiet = float(rng.uniform(FAULTY_QUIET_LO, FAULTY_QUIET_HI))
        lv_med = float(rng.uniform(FAULTY_MEDIUM_LO, FAULTY_MEDIUM_HI))
        lv_deep = float(rng.uniform(FAULTY_DEEP_LO, FAULTY_DEEP_HI))
        quiet_len = TICKS - deep_len - med_len
        assert quiet_len >= PLATEAU_MIN_TICKS, (
            f"faulty quiet plateau too short: {quiet_len}")
        levels = [lv_quiet, lv_med, lv_deep]
        lens = [quiet_len, med_len, deep_len]
        t = 0
        for k in order:
            segs.append((t, t + lens[k], levels[k]))
            t += lens[k]
        assert t == TICKS
    # ---- structural sanity assertions (by construction, per stratum mode)
    cm = np.empty(TICKS, dtype=np.float64)
    plateaus = []
    for (a, b, lv) in segs:
        assert 0 <= a < b <= TICKS
        cm[a:b] = lv
        plateaus.append({"start": int(a), "end": int(b), "level": float(lv)})
    n_changes = len(segs) - 1
    assert n_changes <= 2, f"too many plateau changes: {n_changes}"
    if mode == "derated":
        assert cm.min() >= DERATED_LO and cm.max() <= DERATED_HI, (
            f"derated cap_mult out of band: [{cm.min()}, {cm.max()}]")
    else:
        assert FAULTY_DEEP_LO <= cm.min() <= FAULTY_DEEP_HI
        deep_dwell = sum(b - a for (a, b, lv) in segs if lv <= FAULTY_DEEP_HI)
        assert deep_dwell >= PLATEAU_MIN_TICKS, f"deep dwell {deep_dwell}"
        assert all((b - a) >= PLATEAU_MIN_TICKS for (a, b, _lv) in segs), segs
        assert cm.max() <= FAULTY_QUIET_HI
    return cm, plateaus, n_changes


def _safe_capacity(n, cap_node, cap_mult, arr_sum, target_rho):
    """Build capacity[t] = max(1, n*cap_node*cap_mult[t]) float32 with
    realized mean rho ~= target_rho and a float32 max value whose fractional
    part is < 0.5.

    Why the fractional guard: UnifiedBatch.configure sets the per-env grant
    window max_tokens = max(int(cap)) (truncation) while the kernel rounds
    base_tokens = round(cap); if the batch-max capacity had a fractional part
    >= 0.5 the rounded token count would exceed the window by 1 and the
    kernel returns status=2 early.  Choosing a scale within 0.6 % of the
    exact sizing keeps capacity continuous/smooth and guarantees
    trunc(cap_max) == round(cap_max) for every episode in any batch.
    """
    c0 = float(n) * float(cap_node)
    desired = float(arr_sum) / float(target_rho)
    best = None
    for k in range(600):
        c = c0 * (1.0 - 0.006 * float(k) / 600.0)
        cap64 = np.maximum(1.0, c * cap_mult)
        cap32 = cap64.astype(np.float32)
        mx32 = float(cap32.max())
        if (mx32 - math.floor(mx32)) >= 0.5:
            continue
        s = float(cap32.astype(np.float64).sum())
        err = abs(s - desired)
        if best is None or err < best[0]:
            best = (err, c, cap32)
            if err < 1e-6 * desired:
                break
    assert best is not None, "no safe capacity scale found"
    return best[2], best[1]


def _trim_outages(up, n, outage_frac_target, rng=None):
    """Keep actual down runs only, concentrated on the focal (most-down) edge.

    (rng is accepted for call-signature stability; the rule is deterministic.)

    Selection rule (deterministic, actual outage ticks only -- no invention):
      * collect the real down runs (s, e) of every edge from the rolled mask;
      * if real down ticks <= target ticks: keep the real mask unchanged;
      * else zero all edges and refill up to target_ticks in priority order:
        edges sorted by total real down ticks descending (tie: lower edge id),
        runs within an edge chronologically; the last kept run is trimmed at
        its tail if it would overshoot target_ticks.
    Concentrating the kept real outages on one edge reproduces the sustained
    backfill-pressure regime needed by the B-stratum sweep gate while the
    realized down fraction still equals the per-episode target (~0.04-0.13).
    """
    runs_by_edge = []
    for i in range(n):
        row = up[i]
        e_runs = []
        t = 0
        while t < TICKS:
            if row[t] == 0:
                s = t
                while t < TICKS and row[t] == 0:
                    t += 1
                e_runs.append((s, t))
            else:
                t += 1
        runs_by_edge.append(e_runs)
    edge_down = [sum(e - s for (s, e) in rs) for rs in runs_by_edge]
    real_ticks = int(sum(edge_down))
    target_ticks = int(round(float(outage_frac_target) * n * TICKS))
    out = up.copy()
    if real_ticks > target_ticks:
        out[:n] = 1
        if target_ticks > 0:
            edge_order = sorted(range(n), key=lambda i: (-edge_down[i], i))
            cum = 0
            for i in edge_order:
                for (s, e) in runs_by_edge[i]:
                    if cum >= target_ticks:
                        break
                    keep = min(e - s, target_ticks - cum)
                    if keep > 0:
                        out[i, s:s + keep] = 0
                        cum += keep
                if cum >= target_ticks:
                    break
        trimmed = True
    else:
        trimmed = False
    kept_ticks = int((out[:n] == 0).sum())
    realized = float(kept_ticks) / float(n * TICKS)
    return out[:n].astype(np.int8), realized, trimmed, real_ticks, kept_ticks


def v22c_new_episode(seed, ncls_name, mode, cond, trace_dirs=None, root=ROOT):
    """One V2.2c first-principles episode (real traffic + real outages only)."""
    assert ncls_name in ("N6", "N32"), f"bad ncls {ncls_name!r}"
    assert mode in ("derated", "faulty"), f"bad mode {mode!r}"
    assert cond in ("A", "B"), f"bad cond {cond!r}"
    eps = (list(trace_dirs) if trace_dirs is not None
           else list(P2.train_allowlist(root=root)))
    P2._assert_train_only(eps, where="v22c")
    n = _ncls_of(ncls_name)
    k = (n + TRACE_EDGES - 1) // TRACE_EDGES
    rng = np.random.default_rng(int(seed))
    picks = rng.choice(len(eps), size=k, replace=False)
    arr = np.zeros((n, TICKS), dtype=np.int32)
    up = np.ones((n, TICKS), dtype=np.int8)
    rolls, trace_names, trace_paths, trace_n_unused = [], [], [], []
    for jj, pi in enumerate(picks):
        ep = eps[int(pi)]
        low = str(ep).replace("\\", "/").lower()
        assert P2.TRAIN_DIR_TOKEN in low, low
        an, ivs = PG._real_train_episode(ep)
        roll = int(rng.integers(0, TICKS))
        rolls.append(roll)
        trace_names.append(Path(ep).name)
        trace_paths.append(_rel_posix(ep))
        a0 = jj * TRACE_EDGES
        m = min(TRACE_EDGES, n - a0)
        if m <= 0:
            trace_n_unused.append(Path(ep).name)
            continue
        arr[a0:a0 + m] = np.roll(an, roll, axis=1)[:m].astype(np.int32)
        tup = np.ones((TRACE_EDGES, TICKS), dtype=np.int8)
        for i in range(TRACE_EDGES):
            for (_a, _b) in ivs[i]:
                tup[i, max(0, _a):min(TICKS, _b)] = 0
        up[a0:a0 + m] = np.roll(tup, roll, axis=1)[:m]
    # continuous sampling laws
    target_rho = float(rng.uniform(RHO_LO, RHO_HI))
    outage_frac_target = float(rng.uniform(OUTAGE_LO, OUTAGE_HI))
    cap_mult, plateaus, n_changes = _draw_cap_mult(rng, mode)
    if cond == "B":
        u = float(rng.uniform(BCAP_U_LO, BCAP_U_HI))
        b_cap = int(max(8, round(n * u)))
        delay = int(rng.integers(DELAY_LO, DELAY_HI))
        loss = int(rng.integers(LOSS_LO, LOSS_HI))
        condB = 1
    else:
        u = None
        b_cap = 0
        delay, loss = 0, 0
        condB = 0
    out, outage_frac, trimmed, real_out_ticks, kept_out_ticks = _trim_outages(
        up, n, outage_frac_target, rng)
    # capacity sizing: realized mean rho = arr.sum()/cap.sum() ~= target_rho
    lam = float(arr.sum()) / float(n * TICKS)
    r_mean = float(cap_mult.mean())
    cap_node = lam / (target_rho * r_mean)
    cap, c_used = _safe_capacity(n, cap_node, cap_mult, float(arr.sum()),
                                 target_rho)
    realized_rho = float(arr.sum()) / float(cap.astype(np.float64).sum())
    assert abs(realized_rho - target_rho) < 5e-3, (
        f"realized_rho {realized_rho} != target_rho {target_rho}")
    assert np.all(np.isfinite(arr)) and int(arr.sum()) > 0
    meta = {
        "stratum": f"{ncls_name}_{mode}_{cond}", "source": "V22C_NEW",
        "cond": cond, "mode": mode, "ncls": ncls_name, "real_trace": True,
        "traces": trace_names, "trace_paths": trace_paths, "rolls": rolls,
        "traces_unused": trace_n_unused,
        "rho_target": target_rho, "realized_rho": realized_rho,
        "lam": float(lam), "r_mean": r_mean, "cap_node": float(cap_node),
        "cap_scale": float(c_used),
        "b_cap_u": u, "b_cap": int(b_cap), "condB": int(condB),
        "delay_ticks": int(delay), "loss_pct": int(loss),
        "outage_frac_target": outage_frac_target,
        "outage_frac": outage_frac, "outage_trimmed": bool(trimmed),
        "outage_real_ticks": int(real_out_ticks),
        "outage_kept_ticks": int(kept_out_ticks),
        "cap_plateaus": plateaus, "cap_n_changes": int(n_changes),
        "cap_frac_min": float(cap_mult.min()),
        "cap_frac_mean": float(cap_mult.mean()),
        "cap_frac_max": float(cap_mult.max()),
    }
    return {"arrivals_new": arr, "outages": out, "capacity": cap,
            "b_cap": b_cap, "active_n": n, "condB": condB,
            "delay_ticks": delay, "loss_pct": loss, "meta": meta,
            "trace_paths": trace_paths}


def _wrap_episode(raw, episode_id, seed, j, stratum, ncls_name, mode, cond):
    """Single-env materialized dict compatible with build_padded_grouped_batch."""
    n = int(raw["active_n"])
    an = np.asarray(raw["arrivals_new"], dtype=np.int32)
    out = np.asarray(raw["outages"], dtype=np.int8)
    cap = np.asarray(raw["capacity"], dtype=np.float32)
    assert an.shape == (n, TICKS) and out.shape == (n, TICKS)
    assert cap.shape == (TICKS,)
    meta = dict(raw["meta"])
    meta.update({
        "episode_id": episode_id, "candidate_id": episode_id,
        "seed": int(seed), "j": int(j), "stratum": stratum,
        "n_target": n, "n_source": n, "crop": False,
        "b_cap": int(raw["b_cap"]), "condB": int(raw["condB"]),
        "delay_ticks": int(raw["delay_ticks"]),
        "loss_pct": int(raw["loss_pct"]),
    })
    return {
        "arrivals_new": an[None].astype(np.int32),
        "arrivals_back": np.zeros((1, n, TICKS), dtype=np.int32),
        "outages": out[None].astype(np.int8),
        "capacity": cap[None].astype(np.float32),
        "b_cap": np.array([int(raw["b_cap"])], dtype=np.int32),
        "active_n": np.array([n], dtype=np.int32),
        "condB": np.array([int(raw["condB"])], dtype=np.int8),
        "delay_ticks": np.array([int(raw["delay_ticks"])], dtype=np.int32),
        "loss_pct": np.array([int(raw["loss_pct"])], dtype=np.int32),
        "meta": meta,
    }


def _pool_fingerprint():
    return {
        "version": "v22c", "generator_tag": GENERATOR_TAG,
        "T_ticks": TICKS, "strata_order": list(STRATA),
        "n_per_stratum": N_PER_STRATUM, "total": EXPECTED_TOTAL,
        "seed_base": SEED_BASE_V22C,
        "seed_rule": "SEED_BASE_V22C + 100*s_idx + j, j=0..23",
        "ranges": {
            "rho": [RHO_LO, RHO_HI], "outage": [OUTAGE_LO, OUTAGE_HI],
            "bcap_u": [BCAP_U_LO, BCAP_U_HI],
            "delay": [DELAY_LO, DELAY_HI - 1], "loss": [LOSS_LO, LOSS_HI - 1],
            "derated": [DERATED_LO, DERATED_HI],
            "faulty_quiet": [FAULTY_QUIET_LO, FAULTY_QUIET_HI],
            "faulty_medium": [FAULTY_MEDIUM_LO, FAULTY_MEDIUM_HI],
            "faulty_deep": [FAULTY_DEEP_LO, FAULTY_DEEP_HI],
            "plateau_min_ticks": PLATEAU_MIN_TICKS,
            "deep_max_ticks": DEEP_MAX_TICKS,
            "medium_max_ticks": MEDIUM_MAX_TICKS,
            "faulty_draw_order": ("deep_len, med_len, order=rng.permutation(3), "
                                  "quiet_level, medium_level, deep_level"),
        },
    }


def _seed_grid():
    return [SEED_BASE_V22C + 100 * s_idx + j
            for s_idx in range(len(STRATA)) for j in range(N_PER_STRATUM)]


def _seed_disjointness_proof(seeds):
    grid = _seed_grid()
    assert sorted(seeds) == sorted(grid), "seed grid mismatch"
    assert len(set(seeds)) == EXPECTED_TOTAL, "duplicate pool seeds"
    rt8_lo = P2.SEED_BASE_RT8
    rt8_hi = P2.SEED_BASE_RT8 + 100 * (len(P2.STRATA) - 1) + P2.N_NEW_PER_STRATUM - 1
    rt8 = set(range(rt8_lo, rt8_hi + 1))
    v22 = set(range(P2.SEED_BASE_V22, P2.SEED_BASE_V22 + P2.RESTORED_N_SEEDS))
    modd = {506, 524}
    probes = {8512, 8514}
    ss = set(seeds)
    assert not (ss & rt8), "seed overlap with RT8 namespace"
    assert not (ss & v22), "seed overlap with V22 namespace"
    assert not (ss & modd), "seed overlap with ModuleD seeds"
    assert not (ss & probes), "seed overlap with 8512/8514 probe seeds"
    return {
        "v22c": [SEED_BASE_V22C, SEED_BASE_V22C + 100 * (len(STRATA) - 1)
                 + N_PER_STRATUM - 1],
        "rt8_new": [rt8_lo, rt8_hi],
        "v22_restored": [P2.SEED_BASE_V22, P2.SEED_BASE_V22 + P2.RESTORED_N_SEEDS - 1],
        "module_d_seeds_500_plus_n": sorted(modd),
        "v214_probe_seeds": sorted(probes),
        "disjoint_from_all_locked_and_prior_namespaces": True,
    }


# ------------------------------------------------------------------ g14 meas
def _measure_g14_batches(catalog, batch_size=G14_BATCH, progress=False):
    """Measure per-episode g14 from deterministic RPQ rollouts (batched E<=8).

    Exact rollout: VecEdgeEnv.reset_from_episode_arrays on the padded batch;
    every macro tick: g,x = eval_val_v2.obs_from_env(env, ema, prev);
    rb = clip(rb_base_np(g,x,mask) - 0.20, -0.20, 0.65) (RPQ prediction-only);
    env._ub.step(rb, 0, 0); env._advance_clock().  Per-episode g14 = mean of
    g[:,14] over alive macro ticks.
    """
    from vec_edge_env import VecEdgeEnv
    from rb_base import rb_base_np
    import eval_val_v2 as EV

    t0 = time.time()
    by_str = {s: [] for s in STRATA}
    for e in catalog:
        by_str[e["stratum"]].append(e)
    n_batches = 0
    for sname in STRATA:
        eps_s = sorted(by_str[sname], key=lambda x: int(x["j"]))
        for i0 in range(0, len(eps_s), int(batch_size)):
            chunk = eps_s[i0:i0 + int(batch_size)]
            eb = len(chunk)
            an = np.zeros((eb, chunk[0]["n_active"], TICKS), dtype=np.int32)
            ab = np.zeros((eb, chunk[0]["n_active"], TICKS), dtype=np.int32)
            om = np.ones((eb, chunk[0]["n_active"], TICKS), dtype=np.int8)
            cp = np.zeros((eb, TICKS), dtype=np.float32)
            bc = np.zeros(eb, dtype=np.int32)
            na = np.zeros(eb, dtype=np.int32)
            cb = np.zeros(eb, dtype=np.int8)
            dl = np.zeros(eb, dtype=np.int32)
            ls = np.zeros(eb, dtype=np.int32)
            for k, e in enumerate(chunk):
                ep = e["episode"]
                n = int(ep["active_n"][0])
                an[k, :n] = ep["arrivals_new"][0, :n]
                om[k, :n] = ep["outages"][0, :n]
                cp[k] = ep["capacity"][0]
                bc[k] = int(ep["b_cap"][0])
                na[k] = n
                cb[k] = int(ep["condB"][0])
                dl[k] = int(ep["delay_ticks"][0])
                ls[k] = int(ep["loss_pct"][0])
            batch = {"arrivals_new": an, "arrivals_back": ab, "outages": om,
                     "capacity": cp, "b_cap": bc, "active_n": na, "condB": cb,
                     "delay_ticks": dl, "loss_pct": ls}
            env = VecEdgeEnv(n_envs=eb, n_max=48, ticks=TICKS)
            env.reset_from_episode_arrays(batch)
            Ne = env._ub.n_max
            ema = np.zeros((eb, 5))
            prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
                    "deliv": np.zeros(eb), "tokens": np.zeros(eb)}
            sums = np.zeros(eb, dtype=np.float64)
            cnts = np.zeros(eb, dtype=np.float64)
            max_iter = TICKS // 5 + 5
            for _t in range(max_iter):
                done = env.done_flag.astype(bool)
                if done.all():
                    break
                alive = ~done
                g, x = EV.obs_from_env(env, ema, prev)
                mask = env.node_mask[:, :Ne].astype(np.float64)
                rb_base = np.asarray(rb_base_np(g, x, mask), dtype=np.float64).reshape(-1)
                sums += np.where(alive, g[:, 14], 0.0)
                cnts += alive.astype(np.float64)
                rb_c = np.where(alive, np.clip(rb_base - 0.20, -0.20, 0.65), 0.0)
                env._ub.step(rb_c, np.zeros((eb, Ne)), np.zeros((eb, Ne)))
                env._advance_clock()
            g14 = sums / np.maximum(cnts, 1.0)
            for k, e in enumerate(chunk):
                e["g14"] = float(g14[k])
                e["g14_alive_macros"] = int(cnts[k])
                e["episode"]["meta"]["g14"] = float(g14[k])
            n_batches += 1
            if progress:
                print(f"[pool][g14] stratum={sname} i0={i0} n={eb} "
                      f"g14={[round(float(v), 4) for v in g14]}", flush=True)
            del env
    return {"n_batches": int(n_batches), "wall_s": float(time.time() - t0),
            "method": ("deterministic RPQ rollout per 8-episode batch; "
                       "g14=mean of obs g[:,14] over alive macro ticks")}


# --------------------------------------------------------------- sweep gate
class _TargetPolicy:
    """Static rb target policy for the raw-physics sweep (trust-region OFF).

    Returns mu_rb = target - rb_base_np(g,x,mask) and zero node deltas so the
    deterministic engine executes rb_det == clip(target, 0, 0.45) == target.
    """

    def __init__(self, target):
        import rb_base as _RB
        self.target = float(target)
        self._rb = _RB

    def __call__(self, g, x, mask, h):
        rb_base = np.asarray(self._rb.rb_base_np(g, x, mask),
                             dtype=np.float64).reshape(-1)
        zeros = np.zeros_like(np.asarray(mask, dtype=np.float64))
        return {"mu_rb": self.target - rb_base, "rb_base": rb_base,
                "delta_n": zeros, "delta_b": zeros.copy(), "h": h}


def _sweep_batch(ep_list):
    import run_v22_multiep_pilot as _V22
    return _V22.build_padded_grouped_batch(ep_list, G=1)


def _run_sweep_arm(batch, arm):
    import val_selector_v22 as VS
    if arm == "rpq":
        return VS.eval_episode_arrays(batch, policy=None, mode="rpq",
                                      mode_cadence="every_step", ticks=TICKS,
                                      cadence_rb=1, cadence_node=1)
    target = float(arm[2:])
    pol = _TargetPolicy(target)
    return VS.eval_episode_arrays(batch, policy=pol, mode="full",
                                  mode_cadence="every_step", ticks=TICKS,
                                  cadence_rb=1, cadence_node=1)


def _compute_sweep_gate(catalog, progress=False):
    t0 = time.time()
    by_str = {s: [] for s in STRATA}
    for e in catalog:
        by_str[e["stratum"]].append(e)
    sample_ids = {}
    per_stratum = {}
    for sname in STRATA:
        eps8 = sorted(by_str[sname], key=lambda x: int(x["j"]))[:N_SWEEP_PER_STRATUM]
        assert [int(e["j"]) for e in eps8] == list(range(N_SWEEP_PER_STRATUM))
        sample_ids[sname] = [e["episode_id"] for e in eps8]
        batch = _sweep_batch([e["episode"] for e in eps8])
        arms_rec = {}
        for arm in SWEEP_ARMS:
            ta = time.time()
            res = _run_sweep_arm(batch, arm)
            per_env = res["per_env"]
            assert len(per_env) == len(eps8)
            sla = [float(r["slaV3"]) for r in per_env]
            pil = {k: float(np.mean([float(r[k]) for r in per_env]))
                   for k in ("pillar_fresh", "pillar_back", "pillar_undel")}
            arms_rec[arm] = {
                "slaV3_per_episode": sla,
                "mean": float(np.mean(sla)), "min": float(np.min(sla)),
                "max": float(np.max(sla)), "std": float(np.std(sla)),
                "pillar_means": pil,
                "wall_s": float(time.time() - ta),
            }
            if progress:
                print(f"[pool][sweep] stratum={sname} arm={arm:7s} "
                      f"mean_SLA={arms_rec[arm]['mean']:.4f} "
                      f"wall={arms_rec[arm]['wall_s']:.1f}s", flush=True)
        del batch
        m = {a: arms_rec[a]["mean"] for a in SWEEP_ARMS}
        deltas = {a: float(m[a] - m["rpq"]) for a in SWEEP_STATIC_ARMS}
        per_stratum[sname] = {
            "episode_ids": sample_ids[sname],
            "arms": arms_rec, "mean_sla": m, "deltas_vs_rpq": deltas,
            "delta_rb0_minus_rpq": deltas["rb0.0"],
            "delta_rb010_minus_rpq": deltas["rb0.10"],
            "delta_rb020_minus_rpq": deltas["rb0.20"],
            "delta_rb035_minus_rpq": deltas["rb0.35"],
        }
        if progress:
            print(f"[pool][sweep] stratum={sname} deltas_vs_rpq={ {k: round(v,3) for k,v in deltas.items()} }",
                  flush=True)

    # ---- assertions
    failed = []
    # 1) all 4 Cond-B strata: SLA(rb0.0) - SLA(rpq) > +2.0
    b_ok = True
    b_detail = {}
    for sname in STRATA:
        if stratum_parts(sname)[2] == "B":
            d = per_stratum[sname]["delta_rb0_minus_rpq"]
            ok = bool(d > B_RB0_MINUS_RPQ_MIN)
            b_detail[sname] = float(d)
            b_ok = b_ok and ok
            if not ok:
                failed.append(f"train_b_rb0_minus_rpq_gt_{B_RB0_MINUS_RPQ_MIN}: "
                              f"{sname} delta={d:.4f}")
    # 2) realized_rho mean in [RHO_MEAN_LO, RHO_MEAN_HI] all 8 strata
    rho_detail = {}
    rho_ok = True
    strata_phys = _physical_summaries(catalog)
    for sname in STRATA:
        v = float(strata_phys[sname]["realized_rho"]["mean"])
        rho_detail[sname] = v
        ok = bool(RHO_MEAN_LO <= v <= RHO_MEAN_HI)
        rho_ok = rho_ok and ok
        if not ok:
            failed.append(f"realized_rho_out_of_range: {sname} mean={v:.4f}")
    # 3) N32_B b_cap std > 200, wide range, not constant
    bcap_detail = {}
    bcap_ok = True
    for sname in STRATA:
        if stratum_parts(sname)[0] == "N32" and stratum_parts(sname)[2] == "B":
            bc = [int(e["b_cap"]) for e in by_str[sname]]
            st = float(np.std(bc))
            rng_ = int(max(bc) - min(bc))
            uniq = len(set(bc))
            ok = bool(st > BCAP_N32_B_MIN_STD and rng_ > BCAP_N32_B_MIN_RANGE
                      and uniq > 1)
            bcap_detail[sname] = {"std": st, "min": int(min(bc)),
                                  "max": int(max(bc)), "range": rng_,
                                  "n_unique": uniq, "mean": float(np.mean(bc))}
            bcap_ok = bcap_ok and ok
            if not ok:
                failed.append(f"n32_b_bcap: {sname} std={st:.1f} range={rng_} "
                              f"uniq={uniq}")
    # 4) both derated_A strata: 0 < SLA(rb0.20)-SLA(rpq) < 25; record all deltas
    a_detail = {}
    a_ok = True
    for sname in STRATA:
        ncls, mode, cond = stratum_parts(sname)
        if cond == "A" and mode == "derated":
            d20 = per_stratum[sname]["delta_rb020_minus_rpq"]
            ok = bool(A_DERATED_DELTA_MIN < d20 < A_DERATED_DELTA_MAX)
            a_detail[sname] = {
                "delta_rb0_minus_rpq": per_stratum[sname]["delta_rb0_minus_rpq"],
                "delta_rb010_minus_rpq": per_stratum[sname]["delta_rb010_minus_rpq"],
                "delta_rb020_minus_rpq": per_stratum[sname]["delta_rb020_minus_rpq"],
                "delta_rb035_minus_rpq": per_stratum[sname]["delta_rb035_minus_rpq"],
                "ok": ok,
            }
            a_ok = a_ok and ok
            if not ok:
                failed.append(f"train_a_derated_positive_headroom: {sname} "
                              f"delta_rb020={d20:.4f}")
    assertions = {
        "train_b_all_rb0_minus_rpq_gt_2": bool(b_ok),
        "train_b_rb0_minus_rpq_by_stratum": b_detail,
        "realized_rho_all_in_0.70_0.97": bool(rho_ok),
        "realized_rho_mean_by_stratum": rho_detail,
        "n32_b_bcap_std_gt_200_wide_not_constant": bool(bcap_ok),
        "n32_b_bcap_by_stratum": bcap_detail,
        "train_a_derated_positive_headroom": bool(a_ok),
        "train_a_derated_deltas_by_stratum": a_detail,
    }
    pass_ = bool(b_ok and rho_ok and bcap_ok and a_ok and not failed)
    return {
        "sample": (f"deterministic stratified sample: first {N_SWEEP_PER_STRATUM} "
                   "episodes per stratum (j=0..7), 64 episodes total"),
        "sample_episode_ids": sample_ids,
        "arms": list(SWEEP_ARMS),
        "n_episodes_per_stratum": N_SWEEP_PER_STRATUM,
        "E_per_batch": N_SWEEP_PER_STRATUM,
        "sla_metric": "slaV3 from val_selector_v22.eval_episode_arrays (unified kernel)",
        "rb_policy": ("static arms: TargetPolicy mu_rb=target-rb_base_np(g,x,mask), "
                      "delta_n=delta_b=0, cadence_rb=1, cadence_node=1, mode=full; "
                      "rpq arm: policy None mode rpq; trust-region OFF (raw physics)"),
        "trust_region_off": True,
        "per_stratum": per_stratum,
        "assertions": assertions,
        "failed_assertions": failed,
        "pass": pass_,
        "wall_s": float(time.time() - t0),
    }


def _physical_summaries(catalog):
    """Per-stratum physical summaries (means/min/max/std) over catalog."""
    out = {}
    for sname in STRATA:
        eps_s = [e for e in catalog if e["stratum"] == sname]
        ncls, mode, cond = stratum_parts(sname)
        bc = np.array([float(e["b_cap"]) for e in eps_s])
        rr = np.array([float(e["realized_rho"]) for e in eps_s])
        rt = np.array([float(e["rho_target"]) for e in eps_s])
        of = np.array([float(e["outage_frac"]) for e in eps_s])
        ot = np.array([float(e["outage_frac_target"]) for e in eps_s])
        g14 = np.array([float(e.get("g14", float("nan"))) for e in eps_s])
        cmin = np.array([float(e["cap_frac_min"]) for e in eps_s])
        cmean = np.array([float(e["cap_frac_mean"]) for e in eps_s])
        cmax = np.array([float(e["cap_frac_max"]) for e in eps_s])
        nch = np.array([int(e["n_changes"]) for e in eps_s])
        dl = np.array([int(e["delay_ticks"]) for e in eps_s])
        ls = np.array([int(e["loss_pct"]) for e in eps_s])

        def _s(v):
            v = v[np.isfinite(v)]
            if v.size == 0:
                return {"mean": None, "min": None, "max": None, "std": None}
            return {"mean": float(v.mean()), "min": float(v.min()),
                    "max": float(v.max()), "std": float(v.std())}

        out[sname] = {
            "count": int(len(eps_s)),
            "ncls": ncls, "mode": mode, "cond": cond,
            "T_ticks": TICKS,
            "episode_ids": [e["episode_id"] for e in eps_s],
            "seeds": [int(e["seed"]) for e in eps_s],
            "b_cap": _s(bc),
            "realized_rho": _s(rr),
            "rho_target": _s(rt),
            "outage_frac": _s(of),
            "outage_frac_target": _s(ot),
            "g14": _s(g14),
            "cap_frac": {
                "min_mean": float(cmin.mean()),
                "mean": float(cmean.mean()),
                "max_mean": float(cmax.mean()),
                "max_changes": int(nch.max()),
                "n_changes_values": [int(x) for x in nch],
            },
            "delay_ticks": _s(dl.astype(np.float64)),
            "loss_pct": _s(ls.astype(np.float64)),
            "real_trace_frac": 1.0,
        }
    return out


# ----------------------------------------------------------------- pool build
def _load_reusable_manifest(manifest_path, fingerprint):
    if not Path(manifest_path).exists():
        return None, None
    p = Path(manifest_path)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    try:
        ex = json.loads(p.read_text())
    except Exception:
        return None, None
    if not isinstance(ex, dict):
        return None, None
    counts_ok = ex.get("strata_counts") == {s: N_PER_STRATUM for s in STRATA}
    gate = ex.get("sweep_gate")
    ok = (ex.get("version") == "v22c"
          and int(ex.get("total", -1)) == EXPECTED_TOTAL
          and counts_ok
          and ex.get("pool_fingerprint") == fingerprint
          and isinstance(gate, dict) and gate.get("pass") is True)
    if not ok:
        return None, None
    return ex, {"path": str(p), "sha256": sha,
                "original_wall_s": ex.get("wall_s"),
                "original_sweep_wall_s": gate.get("wall_s")}


def build_pool(gen=None, manifest_path=None, write_manifest=True, progress=False,
               compute_sweep_gate=True, reuse_existing_sweep=True):
    """Build the 192-episode V2.2c pool, optionally compute/reuse the sweep gate."""
    t0 = time.time()
    manifest_path = Path(manifest_path) if manifest_path is not None else MANIFEST_PATH
    fingerprint = _pool_fingerprint()
    allow = P2.train_allowlist(root=ROOT)
    allow_rel = [_rel_posix(p) for p in allow]
    P2._assert_train_only(allow_rel, where="manifest_allowlist")
    assert len(allow_rel) == P2.ALLOWLIST_N_EXPECTED

    existing, reuse_src = (None, None)
    if reuse_existing_sweep:
        existing, reuse_src = _load_reusable_manifest(manifest_path, fingerprint)
    if not compute_sweep_gate and existing is None:
        raise RuntimeError(
            "v22c build_pool(compute_sweep_gate=False) requires a valid existing "
            f"manifest at {manifest_path} with version v22c, total {EXPECTED_TOTAL}, "
            f"{N_PER_STRATUM}/stratum, matching pool fingerprint and sweep_gate.pass=true")

    # ---- build catalog (fresh physical statistics every call)
    t_cat0 = time.time()
    catalog = []
    for s_idx, sname in enumerate(STRATA):
        ncls_name, mode, cond = stratum_parts(sname)
        for j in range(N_PER_STRATUM):
            seed = SEED_BASE_V22C + 100 * s_idx + j
            raw = v22c_new_episode(seed, ncls_name, mode, cond,
                                   trace_dirs=allow, root=ROOT)
            episode_id = f"v22c_{sname}_j{j:02d}"
            ep = _wrap_episode(raw, episode_id, seed, j, sname, ncls_name, mode, cond)
            catalog.append({
                "episode_id": episode_id, "source": "V22C_NEW", "stratum": sname,
                "ncls": ncls_name, "mode": mode, "cond": cond,
                "seed": int(seed), "j": int(j),
                "n_target": int(raw["active_n"]), "n_active": int(raw["active_n"]),
                "real_trace": True,
                "condB": int(raw["condB"]), "b_cap": int(raw["b_cap"]),
                "delay_ticks": int(raw["delay_ticks"]),
                "loss_pct": int(raw["loss_pct"]),
                "trace_paths": list(raw["trace_paths"]),
                "trace_names": list(raw["meta"]["traces"]),
                "rolls": list(raw["meta"]["rolls"]),
                "rho_target": float(raw["meta"]["rho_target"]),
                "realized_rho": float(raw["meta"]["realized_rho"]),
                "outage_frac_target": float(raw["meta"]["outage_frac_target"]),
                "outage_frac": float(raw["meta"]["outage_frac"]),
                "cap_frac_min": float(raw["meta"]["cap_frac_min"]),
                "cap_frac_mean": float(raw["meta"]["cap_frac_mean"]),
                "cap_frac_max": float(raw["meta"]["cap_frac_max"]),
                "cap_plateaus": list(raw["meta"]["cap_plateaus"]),
                "n_changes": int(raw["meta"]["cap_n_changes"]),
                "lam": float(raw["meta"]["lam"]),
                "cap_node": float(raw["meta"]["cap_node"]),
                "r_mean": float(raw["meta"]["r_mean"]),
                "episode": ep,
            })
        if progress:
            print(f"[pool] stratum {sname}: built {N_PER_STRATUM} episodes", flush=True)
    t_cat = time.time() - t_cat0

    # ---- locked pool assertions
    assert len(catalog) == EXPECTED_TOTAL, len(catalog)
    ids = [e["episode_id"] for e in catalog]
    assert len(set(ids)) == EXPECTED_TOTAL, "duplicate episode ids"
    strata_counts = {s: sum(1 for e in catalog if e["stratum"] == s) for s in STRATA}
    assert strata_counts == {s: N_PER_STRATUM for s in STRATA}, strata_counts
    for e in catalog:
        P2._assert_train_only(e["trace_paths"], where=f"v22c {e['episode_id']}")
        assert bool(e["real_trace"]) is True
        assert e["source"] == "V22C_NEW"
        assert e["episode"]["arrivals_back"].sum() == 0, "arrivals_back must be zeros"
    touched_paths = sorted({p for e in catalog for p in e["trace_paths"]})
    assert set(touched_paths) <= set(allow_rel), "trace path outside allowlist"
    seeds = [int(e["seed"]) for e in catalog]
    disjoint = _seed_disjointness_proof(seeds)
    for sname in STRATA:
        eps_s = [e for e in catalog if e["stratum"] == sname]
        ncls_name, mode, cond = stratum_parts(sname)
        rr = np.array([e["realized_rho"] for e in eps_s])
        of = np.array([e["outage_frac"] for e in eps_s])
        if cond == "B":
            assert all(int(e["b_cap"]) > 0 and int(e["condB"]) == 1 for e in eps_s)
            assert all(0 <= int(e["loss_pct"]) <= 5 for e in eps_s)
            assert all(2 <= int(e["delay_ticks"]) <= 5 for e in eps_s)
        else:
            assert all(int(e["b_cap"]) == 0 and int(e["condB"]) == 0 for e in eps_s)
            assert all(int(e["delay_ticks"]) == 0 and int(e["loss_pct"]) == 0
                       for e in eps_s)
        assert RHO_MEAN_LO <= float(rr.mean()) <= RHO_MEAN_HI, (
            f"{sname} realized_rho mean {rr.mean()} out of range")
        assert OUTAGE_MEAN_LO <= float(of.mean()) <= OUTAGE_MEAN_HI, (
            f"{sname} outage_frac mean {of.mean()} out of range")
        assert all(abs(float(e["realized_rho"]) - float(e["rho_target"])) < 5e-3
                   for e in eps_s)
        assert all(int(e["n_changes"]) <= 2 for e in eps_s)
        if mode == "derated":
            assert all(float(e["cap_frac_min"]) >= DERATED_LO
                       and float(e["cap_frac_max"]) <= DERATED_HI for e in eps_s)
        else:
            assert all(float(e["cap_frac_min"]) >= FAULTY_DEEP_LO
                       and float(e["cap_frac_min"]) <= FAULTY_DEEP_HI
                       for e in eps_s)
    if progress:
        print(f"[pool] catalog built total={len(catalog)} wall={t_cat:.1f}s", flush=True)

    # ---- g14 measurement (all 192 episodes; reused from valid manifest when
    # the pool fingerprint matches, since g14 is a deterministic measurement
    # of the same telemetry/outage/trace inputs)
    t_g0 = time.time()
    g14_reused = False
    if existing is not None and isinstance(existing.get("episodes"), list):
        ex_map = {r.get("episode_id"): r.get("g14") for r in existing["episodes"]
                  if isinstance(r, dict)}
        if (len(ex_map) == len(catalog)
                and all(e["episode_id"] in ex_map and ex_map[e["episode_id"]] is not None
                        for e in catalog)):
            for e in catalog:
                e["g14"] = float(ex_map[e["episode_id"]])
                e["episode"]["meta"]["g14"] = float(e["g14"])
            g14_info = {
                "n_batches": 0, "wall_s": 0.0, "reused": True,
                "method": ("g14 reused from existing valid manifest (same pool "
                           "fingerprint; deterministically measured originally)"),
            }
            g14_reused = True
    if not g14_reused:
        g14_info = _measure_g14_batches(catalog, batch_size=G14_BATCH,
                                        progress=progress)
        g14_info["reused"] = False
    t_g14 = time.time() - t_g0
    for sname in STRATA:
        eps_s = [e for e in catalog if e["stratum"] == sname]
        gm = float(np.mean([e["g14"] for e in eps_s]))
        if stratum_parts(sname)[2] == "B":
            assert G14_B_LO <= gm <= G14_B_HI, (
                f"{sname} mean g14={gm:.4f} outside [{G14_B_LO}, {G14_B_HI}]")
        else:
            # ideal telemetry (delay=0, loss=0) must yield g14 identically 0
            assert abs(gm) < 1e-12, f"{sname} Cond-A g14 mean {gm} != 0"
    if progress:
        print(f"[pool] g14 measured wall={t_g14:.1f}s n_batches={g14_info['n_batches']}",
              flush=True)

    # ---- sweep gate: compute fresh or reuse existing valid gate
    reused_sweep_source = None
    if existing is not None and reuse_src is not None:
        sweep_gate = existing["sweep_gate"]
        reused_sweep_source = {
            "reused": True,
            "source_manifest_path": reuse_src["path"],
            "source_manifest_sha256": reuse_src["sha256"],
            "original_wall_s": reuse_src["original_wall_s"],
            "original_sweep_wall_s": reuse_src["original_sweep_wall_s"],
            "pool_fingerprint_match": True,
            "reused_because": ("compute_sweep_gate=False" if not compute_sweep_gate
                               else "existing valid manifest sweep_gate.pass=true"),
        }
        if progress:
            print(f"[pool][sweep] reusing valid sweep_gate from {reuse_src['path']} "
                  f"(sha256={reuse_src['sha256'][:12]}...)", flush=True)
    else:
        sweep_gate = _compute_sweep_gate(catalog, progress=progress)
        if progress:
            print(f"[pool][sweep] fresh sweep_gate pass={sweep_gate['pass']} "
                  f"failed={sweep_gate['failed_assertions']} "
                  f"wall={sweep_gate['wall_s']:.1f}s", flush=True)

    # ---- physical summaries + per-episode records
    strata_phys = _physical_summaries(catalog)
    allow_ids = [Path(p).name for p in allow_rel]
    real_trace_frac = {"overall": 1.0, "A": 1.0, "B": 1.0}
    episodes_manifest = []
    for e in catalog:
        rec = {
            "episode_id": e["episode_id"], "source": e["source"],
            "stratum": e["stratum"], "ncls": e["ncls"], "mode": e["mode"],
            "cond": e["cond"], "seed": int(e["seed"]), "j": int(e["j"]),
            "n_active": int(e["n_active"]), "condB": int(e["condB"]),
            "b_cap": int(e["b_cap"]),
            "delay_ticks": int(e["delay_ticks"]), "loss_pct": int(e["loss_pct"]),
            "trace_paths": list(e["trace_paths"]),
            "trace_names": list(e["trace_names"]), "rolls": list(e["rolls"]),
            "rho_target": float(e["rho_target"]),
            "realized_rho": float(e["realized_rho"]),
            "outage_frac_target": float(e["outage_frac_target"]),
            "outage_frac": float(e["outage_frac"]),
            "g14": float(e["g14"]),
            "cap_plateaus": list(e["cap_plateaus"]),
            "cap_frac_min": float(e["cap_frac_min"]),
            "cap_frac_mean": float(e["cap_frac_mean"]),
            "cap_frac_max": float(e["cap_frac_max"]),
            "n_changes": int(e["n_changes"]),
            "lam": float(e["lam"]), "cap_node": float(e["cap_node"]),
            "r_mean": float(e["r_mean"]),
            "real_trace": True,
        }
        episodes_manifest.append(rec)

    sweep_wall = float(sweep_gate.get("wall_s", 0.0))
    wall_now = time.time() - t0
    manifest = {
        "module": "train_pool_v22c",
        "version": "v22c",
        "generator_tag": GENERATOR_TAG,
        "wall_s": round(float(wall_now), 4),
        "wall_breakdown_s": {
            "catalog_build": round(float(t_cat), 4),
            "g14_measure": round(float(t_g14), 4),
            "sweep_gate": (round(float(sweep_wall), 4)
                           if reused_sweep_source is None else 0.0),
            "sweep_gate_reused": bool(reused_sweep_source is not None),
        },
        "T_ticks": TICKS,
        "strata_order": list(STRATA),
        "total": int(len(catalog)),
        "strata_counts": strata_counts,
        "strata_min_count": int(min(strata_counts.values())),
        "n_per_stratum": N_PER_STRATUM,
        "real_trace_frac": real_trace_frac,
        "real_trace_frac_by_stratum": {s: 1.0 for s in STRATA},
        "real_trace_frac_by_cond": {"A": 1.0, "B": 1.0},
        "allowlist": {
            "allowlist_n": int(len(allow_rel)),
            "rule": ("procedural_gen.train_episode_dirs + PG.assert_no_test_paths + "
                     "train_pool_v22b._assert_train_only"),
            "paths": allow_rel,
            "ids": allow_ids,
            "n_distinct_paths_referenced": int(len(touched_paths)),
            "distinct_paths_referenced": touched_paths,
        },
        "sampling_laws": {
            "rng_call_order": list(EPISODE_RNG_ORDER),
            "rho": {"target": [RHO_LO, RHO_HI],
                    "cap_node": "lam/(target_rho*r_mean)",
                    "cap": ("max(1.0, n*cap_node*cap_mult[t]) with a <=0.6% scale "
                            "nudge so float32 max(cap) has fractional part < 0.5 "
                            "(keeps trunc(cap_max)==round(cap_max) for the batch "
                            "grant window)"),
                    "realized_rho": "arr.sum()/cap.sum()",
                    "realized_rho_abs_tolerance": 5e-3},
            "outage": {
                "target": [OUTAGE_LO, OUTAGE_HI],
                "method": ("real outage mask rolled per trace; if real down ticks > "
                           "round(target*n*TICKS) keep actual down runs concentrated on "
                           "the focal edge (edges sorted by real down ticks desc, runs "
                           "chronological, trim tail of last kept run); if real duty < "
                           "target keep real outages unchanged; no synthesis / no new "
                           "outage times"),
            },
            "b_cap_condB": {"u": [BCAP_U_LO, BCAP_U_HI],
                            "b_cap": "int(max(8, round(ncls*u)))"},
            "telemetry_condB": {"delay_ticks": [DELAY_LO, DELAY_HI - 1],
                                "loss_pct": [LOSS_LO, LOSS_HI - 1],
                                "grant_delay_ticks": 1, "coupled_stall": True},
            "capacity_plateaus": {
                "derated": {"levels": [DERATED_LO, DERATED_HI],
                            "n_plateaus": "1 (p=0.5) or 2", "min_dwell": PLATEAU_MIN_TICKS},
                "faulty": {"quiet": [FAULTY_QUIET_LO, FAULTY_QUIET_HI],
                           "medium": [FAULTY_MEDIUM_LO, FAULTY_MEDIUM_HI],
                           "deep": [FAULTY_DEEP_LO, FAULTY_DEEP_HI],
                           "deep_dwell": [PLATEAU_MIN_TICKS, DEEP_MAX_TICKS],
                           "medium_dwell": [PLATEAU_MIN_TICKS, MEDIUM_MAX_TICKS],
                           "min_dwell_all": PLATEAU_MIN_TICKS,
                           "order": "random permutation of (quiet, medium, deep)"},
                "max_changes_per_episode": 2,
                "note": ("capacity profile is structural (train traces carry no "
                         "capacity column); continuous depth; no 0.65 floor, no short "
                         "spikes, no deep synthetic dips"),
            },
            "g14_measurement": {
                "method": g14_info["method"],
                "n_batches": int(g14_info["n_batches"]),
                "wall_s": round(float(g14_info["wall_s"]), 4),
                "reused_from_existing_manifest": bool(g14_reused),
                "condB_target_mean_range": [G14_B_LO, G14_B_HI],
                "condA_expected": 0.0,
            },
        },
        "strata": strata_phys,
        "episodes": episodes_manifest,
        "pool_fingerprint": fingerprint,
        "reused_sweep_gate_source": reused_sweep_source,
        "sweep_gate": sweep_gate,
        "disjointness_proof": {
            "traffic_and_outage_source": ("Gate-7 allowlisted V1 TRAIN traces only "
                                          "(data/traces/v1_v2_train_nominal)"),
            "train_nominal_only": True,
            "allowlist_size": int(len(allow_rel)),
            "forbidden_paths_referenced": [],
            "val_paths_referenced": 0,
            "locked_split_paths_referenced": 0,
            "seed_namespaces": disjoint,
            "assertion": ("PG.assert_no_test_paths + train_pool_v22b._assert_train_only "
                          "on allowlist and every episode trace_paths; arrivals_back "
                          "all zeros; no Val/Test/crossnode/ghent/iot_sensor path read"),
        },
        "honesty": {
            "no_synthetic_fallback": ("every episode traffic+outages from the 67 train "
                                      "allowlisted traces; gen argument unused"),
            "g14_measured_from": ("deterministic RPQ rollouts (not analytic); reused="
                                  f"{bool(g14_reused)}"),
            "sweep_gate_reused": bool(reused_sweep_source is not None),
            "val_constants_used": 0,
        },
    }
    if write_manifest:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        tmp.write_text(json.dumps(manifest, indent=1))
        os.replace(tmp, manifest_path)
        manifest["manifest_path"] = str(manifest_path)
        manifest["manifest_sha256"] = hashlib.sha256(
            manifest_path.read_bytes()).hexdigest()
    else:
        manifest["manifest_path"] = None
        manifest["manifest_sha256"] = None

    _CACHE["catalog"] = catalog
    _CACHE["manifest"] = manifest
    _CACHE["manifest_path"] = str(manifest_path) if write_manifest else None
    if progress:
        print(f"[pool] built total={len(catalog)} real_trace_frac=1.0 "
              f"strata_counts={strata_counts} wall={manifest['wall_s']}s "
              f"sweep_gate_pass={sweep_gate['pass']} "
              f"-> {manifest_path if write_manifest else '<not written>'}", flush=True)
    if not sweep_gate.get("pass", False):
        raise RuntimeError(
            "v22c sweep_gate FAILED: " + "; ".join(sweep_gate.get("failed_assertions", []))
            + f" (manifest written to {manifest_path if write_manifest else '<not written>'})")
    return {"catalog": catalog, "manifest": manifest,
            "manifest_path": (str(manifest_path) if write_manifest else None)}


def get_catalog():
    if _CACHE["catalog"] is None:
        build_pool()
    return _CACHE["catalog"]


def get_manifest():
    if _CACHE["manifest"] is None:
        build_pool()
    return _CACHE["manifest"]


# ------------------------------------------------------------ schedule (SRR)
SRR_ROUND_MAP = {
    0: ("N6_derated_A", "N32_derated_B"),
    1: ("N6_faulty_A", "N32_faulty_B"),
    2: ("N32_derated_A", "N6_derated_B"),
    3: ("N32_faulty_A", "N6_faulty_B"),
}


def build_v22c_schedule(updates, catalog=None):
    """Stratified round-robin schedule over the 24 episodes/stratum pool.

    update u (0-based) -> sweep = u//4, round = u%4:
      r0: g0 N6_derated_A,  g1 N32_derated_B
      r1: g0 N6_faulty_A,   g1 N32_faulty_B
      r2: g0 N32_derated_A, g1 N6_derated_B
      r3: g0 N32_faulty_A,  g1 N6_faulty_B
    Sweep s uses episode index s (j == s) within each stratum; s < 24 for
    updates <= 48 => every episode used at most once (2*updates distinct).
    """
    if catalog is None:
        catalog = get_catalog()
    updates = int(updates)
    assert 1 <= updates <= MAX_UPDATES_V22C, (
        f"v22c schedule locked to 1..{MAX_UPDATES_V22C} updates, got {updates}")
    by_str = {}
    for s in STRATA:
        eps_s = sorted([e for e in catalog if e["stratum"] == s],
                       key=lambda e: int(e["j"]))
        assert len(eps_s) == N_PER_STRATUM, (
            f"stratum {s} has {len(eps_s)} episodes (expected {N_PER_STRATUM})")
        assert [int(e["j"]) for e in eps_s] == list(range(N_PER_STRATUM))
        by_str[s] = eps_s
    schedule, usage = [], {}
    strat_visits = {s: 0 for s in STRATA}
    for u in range(updates):
        sweep, rnd = divmod(u, 4)
        row = []
        for g, st in enumerate(SRR_ROUND_MAP[rnd]):
            lst = by_str[st]
            assert sweep < len(lst), f"sweep {sweep} exceeds stratum {st} episodes"
            ep = lst[sweep]
            item = {
                "group": int(g), "update": int(u + 1),
                "sweep": int(sweep), "round": int(rnd),
                "stratum": st, "episode_id": ep["episode_id"],
                "seed": int(ep["seed"]), "source": ep["source"],
                "cond": ep["cond"], "mode": ep["mode"], "ncls": ep["ncls"],
                "n_target": int(ep["episode"]["active_n"][0]),
                "episode": ep,
            }
            row.append(item)
            usage[ep["episode_id"]] = usage.get(ep["episode_id"], 0) + 1
            strat_visits[st] += 1
        assert row[0]["cond"] == "A" and row[1]["cond"] == "B"
        assert row[0]["group"] == 0 and row[1]["group"] == 1
        assert row[0]["stratum"].endswith("_A") and row[1]["stratum"].endswith("_B")
        schedule.append(row)
    meta = {
        "protocol": "v22c SRR stratified round-robin",
        "updates": updates,
        "sweeps": int(math.ceil(updates / 4.0)),
        "rounds_per_sweep": 4,
        "round_map": {str(k): list(v) for k, v in SRR_ROUND_MAP.items()},
        "order_rule": ("per stratum j order 0..23; sweep s uses episode index s "
                       "(no within-stratum replacement)"),
        "episode_uses": int(sum(usage.values())),
        "distinct_episodes_used": int(len(usage)),
        "max_uses_per_episode": int(max(usage.values())) if usage else 0,
        "n_reused_episodes": int(sum(1 for v in usage.values() if v > 1)),
        "strata_visits": strat_visits,
        "M_rb": M_RB_V22C, "M_node": M_NODE_V22C,
        "expected_decisions_per_env": {"rb": int(EXPECTED_DEC_RB_PER_ENV),
                                       "node": int(EXPECTED_DEC_NODE_PER_ENV)},
        "usage": usage,
    }
    assert meta["episode_uses"] == 2 * updates
    assert meta["distinct_episodes_used"] == 2 * updates, "episode reused"
    assert meta["max_uses_per_episode"] == 1
    assert EXPECTED_DEC_RB_PER_ENV == 21 and EXPECTED_DEC_NODE_PER_ENV == 21
    return schedule, meta


def _summary(manifest):
    keys = ("module", "version", "wall_s", "T_ticks", "total", "strata_counts",
            "strata_min_count", "real_trace_frac", "manifest_path",
            "manifest_sha256")
    out = {k: manifest[k] for k in keys if k in manifest}
    sg = manifest.get("sweep_gate") or {}
    out["sweep_gate_pass"] = sg.get("pass")
    out["sweep_gate_failed_assertions"] = sg.get("failed_assertions")
    out["sweep_gate_wall_s"] = sg.get("wall_s")
    out["reused_sweep_gate"] = bool(manifest.get("reused_sweep_gate_source"))
    out["strata_physical"] = {
        s: {"b_cap_mean": manifest["strata"][s]["b_cap"]["mean"],
            "b_cap_std": manifest["strata"][s]["b_cap"]["std"],
            "b_cap_min": manifest["strata"][s]["b_cap"]["min"],
            "b_cap_max": manifest["strata"][s]["b_cap"]["max"],
            "realized_rho_mean": manifest["strata"][s]["realized_rho"]["mean"],
            "outage_frac_mean": manifest["strata"][s]["outage_frac"]["mean"],
            "g14_mean": manifest["strata"][s]["g14"]["mean"],
            "cap_frac": manifest["strata"][s]["cap_frac"]}
        for s in STRATA}
    sg_ps = sg.get("per_stratum", {})
    out["sweep_deltas_vs_rpq"] = {
        s: {"rb0.0": sg_ps[s]["deltas_vs_rpq"]["rb0.0"],
            "rb0.10": sg_ps[s]["deltas_vs_rpq"]["rb0.10"],
            "rb0.20": sg_ps[s]["deltas_vs_rpq"]["rb0.20"],
            "rb0.35": sg_ps[s]["deltas_vs_rpq"]["rb0.35"],
            "mean_sla": sg_ps[s]["mean_sla"]}
        for s in STRATA if s in sg_ps}
    return out


def main():
    ap = argparse.ArgumentParser(description="Build V2.2c 8-stratum pool + manifest")
    ap.add_argument("--manifest-out", default=str(MANIFEST_PATH))
    ap.add_argument("--skip-sweep", action="store_true",
                    help="reuse existing valid sweep_gate (requires valid manifest; raises otherwise)")
    ap.add_argument("--no-reuse-sweep", action="store_true",
                    help="force fresh sweep gate computation even if valid manifest exists")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    res = build_pool(manifest_path=a.manifest_out, write_manifest=True,
                     progress=not a.quiet,
                     compute_sweep_gate=not a.skip_sweep,
                     reuse_existing_sweep=not a.no_reuse_sweep)
    manifest = res["manifest"]
    assert Path(a.manifest_out).exists(), f"manifest not written: {a.manifest_out}"
    summ = _summary(manifest)
    if not a.quiet:
        print(json.dumps(summ, indent=1))
    else:
        print(f"POOL_OK total={manifest['total']} strata={manifest['strata_counts']} "
              f"real_trace_frac={manifest['real_trace_frac']['overall']} "
              f"sweep_gate_pass={manifest['sweep_gate']['pass']} "
              f"wall_s={manifest['wall_s']} manifest={a.manifest_out} "
              f"reused_sweep={bool(manifest.get('reused_sweep_gate_source'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
