"""V2.2b Wave2 Track-2B: stratified real-trace training pool (RT-8 + restored V2.2).

Pool = 225 episodes over 8 strata (N6/N32 x derated/faulty x Cond A/B):

  * 128 NEW RT-8 protocol episodes: 16 per stratum, seeds
    22317717 + 100*s_idx + j (s_idx = STRATA order, j = 0..15).  Traffic AND
    outage intervals come ONLY from the 67 Gate-7 allowlisted V1 train traces
    (data/traces/v1_v2_train_nominal) via procedural_gen.train_episode_dirs +
    PG.assert_no_test_paths (rolled per picked trace).  Capacity profiles are
    structural (train traces carry no capacity column):
      derated: 8 blocks linspace(0,6550,9), r_b ~ U(0.80,0.90)
      faulty : 8 blocks U(0.84,0.90) + 2-6 spike windows
               (start U[0,6530], len U[20,180] ticks, level U(0.10,0.45);
                15% deep dip U(0.03,0.10))
    rho ~ U(0.55,1.35), lam = sum(arr)/(n*6550), cap_node = lam/rho,
    cap[t] = max(1, n*cap_node*r(t)).
    Cond A: b_cap=0, delay=0, loss=0 (unbounded buffer);
    Cond B: b_cap=max(8, round(cap_node*beta)), beta=exp(U(log 6, log 50)),
            delay=3, loss=2.
    No synthetic _apply_phases traffic scrambling on RT-8 episodes.

  * 97 RESTORED V2.2 real_train_aug Cond-B episodes re-materialized verbatim
    from the V2.2 pool seeds 22261000..22261087 env 0..3 via the V2.2
    materialize_episode (crop n_src 12/24 -> 6 preserving rho/beta).  Allocated
    by N class (N32 iff n_src == 32 else N6) and capacity band (faulty iff
    min(cap)/max(cap) < 0.75 else derated):
      N6_derated_B 31, N6_faulty_B 52, N32_derated_B 4, N32_faulty_B 10 = 97.

Every stratum has >= 16 distinct episodes and real_trace_frac == 1.0
(both Cond A and Cond B).  No Val/Test/crossnode/ghent/iot_sensor trace is
ever opened (pool construction reads only the train allowlist).

Name-collision note: V2.2's `run_v22_multiep_pilot.materialize_episode` is
reused ONLY for the restored-97 materialization (lazily imported so this
module can be imported by the runner without a cycle).  The RT-8 builder and
pool/schedule API live here and never shadow the V2.2 function.

Exposes:
  build_pool(gen=None, manifest_path=None, write_manifest=True, progress=False)
      -> {"catalog": [...], "manifest": {...}, "manifest_path": str}
  get_catalog()  -> list of 225 catalog episode records (builds pool if needed)
  get_manifest() -> manifest dict
  rt8_new_episode(rng, ncls, mode, cond, trace_dirs=None, root=ROOT)
  materialize_restored_episode(gen, cand, n_target, batch_cache)
  build_srr_schedule(updates, catalog=None) -> (schedule, meta)

The catalog episode dict matches `run_v22_multiep_pilot.build_padded_grouped_batch`
input: entry["episode"] is a single-env materialized dict with keys
arrivals_new (1,n,T) int32, arrivals_back (1,n,T) int32, outages (1,n,T) int8,
capacity (1,T) float32, b_cap (1,) int32, active_n (1,) int32, condB (1,) int8,
delay_ticks/loss_pct (1,) int32, meta.

CLI (standalone):
  python v2/train/train_pool_v22b.py [--manifest-out PATH] [--quiet]
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train"):
    _sp = str(ROOT / _p)
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

import procedural_gen as PG  # noqa: E402

TICKS = 6550
STRATA = ["N6_derated_A", "N6_faulty_A", "N32_derated_A", "N32_faulty_A",
          "N6_derated_B", "N6_faulty_B", "N32_derated_B", "N32_faulty_B"]
SEED_BASE_RT8 = 22317717   # new namespace: 22317717 + 100*s_idx + j
SEED_BASE_V22 = 22261000   # V2.2 pool namespace (seeds 22261000..22261087)
RESTORED_N_SEEDS = 88
N_NEW_PER_STRATUM = 16
BAND_DEEP_DIP_THRESHOLD = 0.75
ALLOWLIST_N_EXPECTED = 67
MANIFEST_PATH = ROOT / "v2" / "reports" / "v22b_train_pool_manifest.json"
TRAIN_DIR_TOKEN = "traces/v1_v2_train_nominal/"
FORBIDDEN_TOKENS = ("test", "crossnode", "ghent", "iot_sensor", "test_n32",
                    "v35_val_", "v35_test", "v1_v2_test")

EXPECTED_TOTAL = 225
EXPECTED_NEW_RT8 = 128
EXPECTED_RESTORED = 97
EXPECTED_STRATA_COUNTS = {
    "N6_derated_A": 16, "N6_faulty_A": 16, "N32_derated_A": 16, "N32_faulty_A": 16,
    "N6_derated_B": 47, "N6_faulty_B": 68, "N32_derated_B": 20, "N32_faulty_B": 26,
}
EXPECTED_RESTORED_COUNTS = {
    "N6_derated_B": 31, "N6_faulty_B": 52, "N32_derated_B": 4, "N32_faulty_B": 10,
}
EXPECTED_RESTORED_CROPS = {
    "n_src=32->n=32": 14, "n_src=6->n=6": 46,
    "n_src=12->n=6": 19, "n_src=24->n=6": 18,
}

# Locked v22b training cadence constants (used only for SRR meta diagnostics).
M_RB_V22B = 131
M_NODE_V22B = 64
ALIVE_MACRO_STEPS_V22B = 1310
EXPECTED_DEC_RB_PER_ENV = len([t for t in range(ALIVE_MACRO_STEPS_V22B)
                               if t % M_RB_V22B == 0])
EXPECTED_DEC_NODE_PER_ENV = len([t for t in range(ALIVE_MACRO_STEPS_V22B)
                                 if t % M_NODE_V22B == 0])

_CACHE = {"catalog": None, "manifest": None, "manifest_path": None}


def stratum_parts(name):
    ncls, mode, cond = name.split("_")
    return ncls, mode, cond


def _rel_posix(p):
    """Repo-relative posix path when inside ROOT, else normalized posix."""
    try:
        return Path(str(p)).resolve().relative_to(ROOT.resolve()).as_posix()
    except Exception:
        return str(p).replace("\\", "/")


def _assert_train_only(paths, where="pool"):
    """Hard guard: every path is under data/traces/v1_v2_train_nominal only.

    Applies PG.assert_no_test_paths (segment denylist) plus the explicit
    train-nominal prefix and forbidden-token checks.  Never called on Val/Test.
    """
    paths = [str(p) for p in paths]
    PG.assert_no_test_paths(paths)
    low = [p.replace("\\", "/").lower() for p in paths]
    bad_pref = [p for p in low if TRAIN_DIR_TOKEN not in p]
    assert not bad_pref, f"{where}: non-train-nominal path referenced: {bad_pref[:3]}"
    for p in low:
        for tok in FORBIDDEN_TOKENS:
            assert tok not in p, f"{where}: forbidden token {tok!r} in path: {p}"
    return len(paths)


def train_allowlist(root=ROOT):
    """The 67 Gate-7 allowlisted train episode dirs (asserted train-only)."""
    eps = list(PG.train_episode_dirs(str(root)))
    _assert_train_only(eps, where="train_allowlist")
    assert len(eps) == ALLOWLIST_N_EXPECTED, (
        f"train allowlist expected {ALLOWLIST_N_EXPECTED} dirs, got {len(eps)}")
    return eps


# --------------------------------------------------------------- RT-8 recipe
def rt8_new_episode(rng, ncls, mode, cond, trace_dirs=None, root=ROOT):
    """One RT-8 protocol episode (traffic+outages from allowlisted train traces).

    Ported verbatim (RNG-call order preserved) from the Wave1 probe recipe.
    Returns raw arrays + meta; `trace_paths` are repo-relative posix paths.
    """
    assert ncls in ("N6", "N32"), f"bad ncls {ncls!r}"
    assert mode in ("derated", "faulty"), f"bad mode {mode!r}"
    assert cond in ("A", "B"), f"bad cond {cond!r}"
    eps = list(trace_dirs) if trace_dirs is not None else list(PG.train_episode_dirs(str(root)))
    _assert_train_only(eps, where="rt8")
    n = 6 if ncls == "N6" else 32
    k = 1 if n == 6 else 6
    picks = rng.choice(len(eps), size=k, replace=False)
    arr = np.zeros((n, TICKS), dtype=np.int32)
    out = np.ones((n, TICKS), dtype=np.int8)
    rolls, trace_names, trace_paths = [], [], []
    for jj, pi in enumerate(picks):
        ep = eps[int(pi)]
        low = str(ep).replace("\\", "/").lower()
        assert TRAIN_DIR_TOKEN in low, low
        an, ivs = PG._real_train_episode(ep)
        roll = int(rng.integers(0, TICKS))
        rolls.append(roll)
        trace_names.append(Path(ep).name)
        trace_paths.append(_rel_posix(ep))
        a0 = jj * 6
        m = min(6, n - a0)
        if m <= 0:
            break
        arr[a0:a0 + m] = np.roll(an, roll, axis=1)[:m].astype(np.int32)
        up = np.ones((6, TICKS), dtype=np.int8)
        for i in range(6):
            for (_a, _b) in ivs[i]:
                up[i, max(0, _a):min(TICKS, _b)] = 0
        out[a0:a0 + m] = np.roll(up, roll, axis=1)[:m]
    # structural capacity mode profile r(t) in (0, 1]
    edges = np.linspace(0, TICKS, 9).astype(int)
    r = np.empty(TICKS, dtype=np.float64)
    if mode == "derated":
        for b in range(8):
            r[edges[b]:edges[b + 1]] = rng.uniform(0.80, 0.90)
    else:
        for b in range(8):
            r[edges[b]:edges[b + 1]] = rng.uniform(0.84, 0.90)
        ksp = int(rng.integers(2, 7))
        for _ in range(ksp):
            s0 = int(rng.integers(0, TICKS - 20))
            ln = int(rng.integers(20, 181))
            lvl = float(rng.uniform(0.10, 0.45))
            if rng.random() < 0.15:
                lvl = float(rng.uniform(0.03, 0.10))
            r[s0:s0 + ln] = lvl
    tot = float(arr.sum())
    lam = tot / (n * TICKS)
    rho = float(rng.uniform(0.55, 1.35))
    cap_node = max(lam, 1e-6) / rho
    cap = np.maximum(1.0, n * cap_node * r).astype(np.float32)
    if cond == "B":
        beta = float(np.exp(rng.uniform(np.log(6.0), np.log(50.0))))
        b_cap = int(max(8, round(cap_node * beta)))
        condB, delay, loss = 1, 3, 2
    else:
        beta = None
        b_cap = 0
        condB, delay, loss = 0, 0, 0
    meta = {
        "stratum": f"{ncls}_{mode}_{cond}", "source": "RT8_NEW",
        "cond": cond, "mode": mode, "ncls": ncls, "real_trace": True,
        "traces": trace_names, "trace_paths": trace_paths, "rolls": rolls,
        "rho": rho, "rho_target": rho, "cap_node": float(cap_node),
        "lam": float(lam), "beta": beta, "r_min": float(r.min()),
        "r_mean": float(r.mean()),
    }
    return {"arrivals_new": arr, "outages": out, "capacity": cap,
            "b_cap": b_cap, "active_n": n, "condB": condB,
            "delay_ticks": delay, "loss_pct": loss, "meta": meta,
            "trace_paths": trace_paths}


def _wrap_rt8_episode(raw, episode_id, seed, j, stratum, ncls, mode, cond):
    """Single-env materialized dict compatible with build_padded_grouped_batch."""
    n = int(raw["active_n"])
    an = np.asarray(raw["arrivals_new"], dtype=np.int32)
    out = np.asarray(raw["outages"], dtype=np.int8)
    cap = np.asarray(raw["capacity"], dtype=np.float32)
    assert an.shape == (n, TICKS) and out.shape == (n, TICKS) and cap.shape == (TICKS,)
    meta = dict(raw["meta"])
    meta.update({
        "episode_id": episode_id, "candidate_id": episode_id,
        "seed": int(seed), "j": int(j), "stratum": stratum,
        "n_target": n, "n_source": n, "crop": False,
        "b_cap": int(raw["b_cap"]), "condB": int(raw["condB"]),
        "delay_ticks": int(raw["delay_ticks"]), "loss_pct": int(raw["loss_pct"]),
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


# ------------------------------------------------- restored V2.2 (97) branch
def materialize_restored_episode(gen, cand, n_target, batch_cache):
    """V2.2 materialize_episode (lazy import; avoids name shadowing/cycles)."""
    import run_v22_multiep_pilot as _v22
    return _v22.materialize_episode(gen, cand, n_target, batch_cache)


def _build_restored(gen, root=ROOT):
    """Re-materialize the 97 V2.2 real_train_aug Cond-B episodes verbatim."""
    import run_v22_multiep_pilot as _v22
    restored = []
    crops = Counter()
    for b in range(RESTORED_N_SEEDS):
        seed = SEED_BASE_V22 + b
        batch = gen.generate(stage=2, n_envs=4, seed=seed, real_frac=0.0)
        for e in range(4):
            m = batch["meta"][e]
            if m.get("episode"):
                _assert_train_only([m["episode"]], where=f"restored s{seed}_e{e}")
            if not m.get("real_trace") or int(batch["condB"][e]) == 0:
                continue
            n_src = int(batch["active_n"][e])
            cap = batch["capacity"][e].astype(np.float64)
            min_ratio = float(cap.min() / cap.max())
            band = "faulty" if min_ratio < BAND_DEEP_DIP_THRESHOLD else "derated"
            ncls = "N32" if n_src == 32 else "N6"
            n_target = 32 if ncls == "N32" else 6
            regime0, has_out0, cap_ratio0 = _v22._classify_regime(batch, e, n_src)
            v22_id = f"s{seed}_e{e}"
            cand = {
                "id": v22_id, "pool_idx": 0, "seed": int(seed), "env": int(e),
                "cond": "B", "n_src": n_src, "regime": regime0,
                "has_outage": has_out0, "cap_ratio": round(cap_ratio0, 4),
                "archetype": m.get("archetype"), "control": m.get("control"),
                "real_trace": True, "b_cap_src": int(batch["b_cap"][e]),
                "rho": m.get("rho"), "beta": m.get("beta"),
                "n_phases": m.get("n_phases"), "phase_kinds": m.get("phase_kinds"),
            }
            mat = materialize_restored_episode(gen, cand, n_target, {seed: batch})
            stratum = f"{ncls}_{band}_B"
            trace_ep = _rel_posix(m.get("episode")) if m.get("episode") else None
            mat["meta"].update({
                "episode_id": f"restored_{v22_id}", "v22_id": v22_id,
                "stratum": stratum, "n_src": n_src, "ncls": ncls, "band": band,
                "mode": band, "cond": "B", "min_ratio": round(min_ratio, 6),
                "cap_ratio_src": round(float(cap.max() / cap.min()), 6),
                "trace_episode": trace_ep, "real_trace": True,
                "b_cap": int(mat["b_cap"][0]),
            })
            crops[f"n_src={n_src}->n={int(mat['active_n'][0])}"] += 1
            restored.append({
                "episode_id": f"restored_{v22_id}", "v22_id": v22_id,
                "source": "RESTORED_V22", "stratum": stratum,
                "ncls": ncls, "mode": band, "cond": "B",
                "seed": int(seed), "env": int(e), "n_src": n_src,
                "n_active": int(mat["active_n"][0]), "real_trace": True,
                "b_cap": int(mat["b_cap"][0]),
                "trace_paths": ([trace_ep] if trace_ep else []),
                "trace_names": ([Path(trace_ep).name] if trace_ep else []),
                "rolls": list(m.get("rolls") or []),
                "min_ratio": round(min_ratio, 6),
                "cap_ratio_src": round(float(cap.max() / cap.min()), 6),
                "crop": bool(mat["meta"].get("crop", False)),
                "load_factor": mat["meta"].get("load_factor"),
                "episode": mat,
            })
    restored.sort(key=lambda r: (int(r["seed"]), int(r["env"])))
    return restored, dict(crops)


# ----------------------------------------------------------------- pool build
def build_pool(gen=None, manifest_path=None, write_manifest=True, progress=False):
    """Build the 225-episode V2.2b pool (128 RT8 + 97 restored), write manifest.

    Returns {"catalog": [...], "manifest": {...}, "manifest_path": str|None}.
    Locks: every stratum count/real_trace_frac asserted against Wave1 audit.
    """
    t0 = time.time()
    manifest_path = Path(manifest_path) if manifest_path is not None else MANIFEST_PATH
    allow = train_allowlist(root=ROOT)
    if gen is None:
        gen = PG.ProceduralEnvGen(n_max=48, ticks=TICKS, root=str(ROOT))

    # ---- restored 97 (V2.2 materialize_episode, verbatim re-materialization)
    t_r0 = time.time()
    restored, crops = _build_restored(gen, root=ROOT)
    t_restored = time.time() - t_r0
    restored_by_stratum = {s: [] for s in STRATA}
    for r in restored:
        restored_by_stratum[r["stratum"]].append(r)
    restored_counts = {s: len(restored_by_stratum[s]) for s in STRATA
                       if restored_by_stratum[s]}
    assert len(restored) == EXPECTED_RESTORED, (
        f"restored real_train_aug B expected {EXPECTED_RESTORED}, got {len(restored)}")
    assert restored_counts == EXPECTED_RESTORED_COUNTS, (
        f"restored allocation mismatch: got {restored_counts}, "
        f"expected {EXPECTED_RESTORED_COUNTS}")
    assert crops == EXPECTED_RESTORED_CROPS, (
        f"restored crop counts mismatch: got {crops}, expected {EXPECTED_RESTORED_CROPS}")
    restored_ids = [r["episode_id"] for r in restored]
    assert len(set(restored_ids)) == len(restored_ids) == EXPECTED_RESTORED
    for r in restored:
        _assert_train_only(r["trace_paths"], where=f"restored {r['episode_id']}")

    # ---- new RT-8 episodes: 16 per stratum, restored-first order in catalog
    t_n0 = time.time()
    rt8_by_stratum = {s: [] for s in STRATA}
    for s_idx, sname in enumerate(STRATA):
        ncls, mode, cond = stratum_parts(sname)
        for j in range(N_NEW_PER_STRATUM):
            seed = SEED_BASE_RT8 + 100 * s_idx + j
            rng = np.random.default_rng(seed)
            raw = rt8_new_episode(rng, ncls, mode, cond, trace_dirs=allow, root=ROOT)
            episode_id = f"rt8_{sname}_j{j:02d}"
            ep = _wrap_rt8_episode(raw, episode_id, seed, j, sname, ncls, mode, cond)
            rt8_by_stratum[sname].append({
                "episode_id": episode_id, "source": "RT8_NEW", "stratum": sname,
                "ncls": ncls, "mode": mode, "cond": cond,
                "seed": int(seed), "j": int(j),
                "n_target": int(raw["active_n"]),
                "n_active": int(raw["active_n"]), "real_trace": True,
                "b_cap": int(raw["b_cap"]), "condB": int(raw["condB"]),
                "trace_paths": list(raw["trace_paths"]),
                "trace_names": list(raw["meta"]["traces"]),
                "rolls": list(raw["meta"]["rolls"]),
                "rho": float(raw["meta"]["rho"]),
                "cap_node": float(raw["meta"]["cap_node"]),
                "beta": raw["meta"]["beta"],
                "r_min": float(raw["meta"]["r_min"]),
                "r_mean": float(raw["meta"]["r_mean"]),
                "episode": ep,
            })
        if progress:
            print(f"[pool] stratum {sname}: restored={len(restored_by_stratum[sname])} "
                  f"rt8={len(rt8_by_stratum[sname])}", flush=True)
    t_rt8 = time.time() - t_n0

    catalog = []
    for sname in STRATA:
        catalog.extend(restored_by_stratum[sname])
        catalog.extend(rt8_by_stratum[sname])

    # ---- locked pool assertions
    n_rest = sum(1 for e in catalog if e["source"] == "RESTORED_V22")
    n_new = sum(1 for e in catalog if e["source"] == "RT8_NEW")
    assert len(catalog) == EXPECTED_TOTAL, f"total expected {EXPECTED_TOTAL}, got {len(catalog)}"
    assert n_new == EXPECTED_NEW_RT8 and n_rest == EXPECTED_RESTORED
    ids = [e["episode_id"] for e in catalog]
    assert len(set(ids)) == len(catalog) == EXPECTED_TOTAL
    strata_counts = {s: sum(1 for e in catalog if e["stratum"] == s) for s in STRATA}
    assert strata_counts == EXPECTED_STRATA_COUNTS, (
        f"strata counts mismatch: got {strata_counts}, expected {EXPECTED_STRATA_COUNTS}")
    for s in STRATA:
        assert strata_counts[s] >= 16, f"stratum {s} below 16: {strata_counts[s]}"
        eps_s = [e for e in catalog if e["stratum"] == s]
        assert all(bool(e["real_trace"]) for e in eps_s)
        # distinct (seed, episode_id) within stratum
        assert len({e["episode_id"] for e in eps_s}) == len(eps_s)
    rt8_identities = [(tuple(e["trace_names"]), tuple(e["rolls"]))
                      for e in catalog if e["source"] == "RT8_NEW"]
    assert len(set(rt8_identities)) == EXPECTED_NEW_RT8, "duplicate RT8 trace/roll identity"

    rt8_seeds = [int(e["seed"]) for e in catalog if e["source"] == "RT8_NEW"]
    restored_seeds_all = [int(e["seed"]) for e in catalog if e["source"] == "RESTORED_V22"]
    assert len(set(rt8_seeds)) == EXPECTED_NEW_RT8
    assert not (set(rt8_seeds) & set(restored_seeds_all)), "seed namespace overlap"
    assert set(rt8_seeds) == {SEED_BASE_RT8 + 100 * s + j
                              for s in range(8) for j in range(N_NEW_PER_STRATUM)}, (
        "RT-8 seed grid mismatch")
    restored_distinct_seeds = sorted(set(restored_seeds_all))
    all_distinct_seeds = sorted(set(rt8_seeds) | set(restored_seeds_all))

    def _rfrac(entries):
        vals = [1.0 if bool(e["real_trace"]) else 0.0 for e in entries]
        return float(np.mean(vals)) if vals else 0.0

    real_trace_frac_by_stratum = {
        s: _rfrac([e for e in catalog if e["stratum"] == s]) for s in STRATA}
    real_trace_frac_by_cond = {
        c: _rfrac([e for e in catalog if e["cond"] == c]) for c in ("A", "B")}
    real_trace_frac_overall = _rfrac(catalog)
    assert all(v == 1.0 for v in real_trace_frac_by_stratum.values())
    assert all(v == 1.0 for v in real_trace_frac_by_cond.values())
    assert real_trace_frac_overall == 1.0

    # trace-file coverage / trace ids+paths lists
    allow_rel = [_rel_posix(p) for p in allow]
    _assert_train_only(allow_rel, where="manifest_allowlist")
    rt8_paths = sorted({p for e in catalog if e["source"] == "RT8_NEW"
                        for p in e["trace_paths"]})
    restored_paths = sorted({p for e in catalog if e["source"] == "RESTORED_V22"
                             for p in e["trace_paths"] if p})
    touched_paths = sorted(set(rt8_paths) | set(restored_paths))
    assert set(touched_paths) <= set(allow_rel), "trace path outside allowlist"
    trace_ids = sorted({Path(p).name for p in touched_paths})
    assert trace_ids, "no train trace ids referenced"

    # per-stratum detail
    strata_detail = {}
    for s in STRATA:
        eps_s = [e for e in catalog if e["stratum"] == s]
        ncls, mode, cond = stratum_parts(s)
        strata_detail[s] = {
            "count": int(len(eps_s)),
            "new_rt8": int(sum(1 for e in eps_s if e["source"] == "RT8_NEW")),
            "restored": int(sum(1 for e in eps_s if e["source"] == "RESTORED_V22")),
            "real_trace_frac": float(real_trace_frac_by_stratum[s]),
            "cond": cond, "mode": mode, "ncls": ncls, "T_ticks": TICKS,
            "distinct_seeds": int(len({e["seed"] for e in eps_s})),
            "distinct_train_trace_paths": int(len({p for e in eps_s for p in e["trace_paths"]})),
            "episode_ids": [e["episode_id"] for e in eps_s],
            "seeds": sorted({int(e["seed"]) for e in eps_s}),
            "rt8_seeds": [int(e["seed"]) for e in eps_s if e["source"] == "RT8_NEW"],
            "restored_v22_ids": [e["v22_id"] for e in eps_s if e["source"] == "RESTORED_V22"],
            "restored_ids": [e["episode_id"] for e in eps_s if e["source"] == "RESTORED_V22"],
        }

    episodes_manifest = []
    for e in catalog:
        rec = {
            "episode_id": e["episode_id"], "stratum": e["stratum"],
            "ncls": e["ncls"], "mode": e["mode"], "cond": e["cond"],
            "source": e["source"], "seed": int(e["seed"]),
            "n_active": int(e["n_active"]),
            "real_trace": True,
            "trace_paths": list(e["trace_paths"]),
            "trace_names": list(e["trace_names"]),
            "rolls": list(e["rolls"]),
        }
        if e["source"] == "RESTORED_V22":
            rec.update({"v22_id": e["v22_id"], "env": int(e["env"]),
                        "n_src": int(e["n_src"]), "band": e["mode"],
                        "min_ratio": e["min_ratio"],
                        "cap_ratio_src": e["cap_ratio_src"],
                        "crop": bool(e["crop"]), "b_cap": int(e["b_cap"])})
        else:
            rec.update({"j": int(e["j"]), "b_cap": int(e["b_cap"]),
                        "condB": int(e["condB"]),
                        "rho": e["rho"], "cap_node": e["cap_node"],
                        "beta": e["beta"]})
        episodes_manifest.append(rec)

    seed_namespaces = {
        "rt8_new": [SEED_BASE_RT8, SEED_BASE_RT8 + 100 * 7 + 15],
        "restored_v22": [SEED_BASE_V22, SEED_BASE_V22 + RESTORED_N_SEEDS - 1],
        "rt8_restored_overlap": sorted(set(rt8_seeds) & set(restored_seeds_all)),
        "module_d_seeds_500_plus_n": [506, 524],
        "v214_snr_probe_seed_base": 8512,
        "disjoint_from_module_d_and_v214_probe": True,
    }
    assert not seed_namespaces["rt8_restored_overlap"]
    assert not (set(all_distinct_seeds) & {506, 524, 8512})

    manifest = {
        "module": "train_pool_v22b",
        "version": "v22b",
        "wall_s": round(time.time() - t0, 4),
        "wall_breakdown_s": {"restored_97": round(t_restored, 4),
                             "rt8_new_128": round(t_rt8, 4)},
        "T_ticks": TICKS,
        "strata_order": list(STRATA),
        "total": int(len(catalog)),
        "total_new_rt8": int(n_new),
        "restored_real_train_aug_B_count": int(n_rest),
        "strata_counts": strata_counts,
        "strata_min_count": int(min(strata_counts.values())),
        "real_trace_frac_by_stratum": real_trace_frac_by_stratum,
        "real_trace_frac_by_cond": real_trace_frac_by_cond,
        "real_trace_frac": {"overall": real_trace_frac_overall,
                            "A": real_trace_frac_by_cond["A"],
                            "B": real_trace_frac_by_cond["B"]},
        "strata": strata_detail,
        "restored_allocation": {
            "n_rule": "N32 iff n_src == 32 else N6 (crop 12/24 -> 6 via V2.2 materialize_episode)",
            "band_rule": f"faulty iff min(cap)/max(cap) < {BAND_DEEP_DIP_THRESHOLD} else derated",
            "by_stratum_counts": restored_counts,
            "crop_counts": crops,
            "distinct_ids": int(len(set(restored_ids))),
            "seeds_range": [SEED_BASE_V22, SEED_BASE_V22 + RESTORED_N_SEEDS - 1],
        },
        "distinct_seeds": {
            "n_distinct_overall": int(len(all_distinct_seeds)),
            "all_seeds": [int(s) for s in all_distinct_seeds],
            "rt8_new": {"n": int(len(set(rt8_seeds))),
                        "seeds": [int(s) for s in sorted(set(rt8_seeds))]},
            "restored_v22": {"n": int(len(restored_distinct_seeds)),
                             "seeds": [int(s) for s in restored_distinct_seeds]},
            "overlap_rt8_restored": seed_namespaces["rt8_restored_overlap"],
        },
        "rt8_seeds": [int(s) for s in sorted(set(rt8_seeds))],
        "restored_seeds": [int(s) for s in restored_distinct_seeds],
        "rt8_new_distinct_trace_roll_identities": int(len(set(rt8_identities))),
        "trace_files": {
            "allowlist_dir": "data/traces/v1_v2_train_nominal",
            "allowlist_rule": "procedural_gen.train_episode_dirs + PG.assert_no_test_paths + _assert_train_only",
            "allowlist_n": int(len(allow_rel)),
            "allowlist_paths": allow_rel,
            "trace_ids": trace_ids,
            "distinct_paths_referenced": touched_paths,
            "n_distinct_paths_referenced": int(len(touched_paths)),
            "rt8_new_paths": rt8_paths,
            "n_rt8_new_paths": int(len(rt8_paths)),
            "restored_paths": restored_paths,
            "n_restored_paths": int(len(restored_paths)),
        },
        "disjointness_proof": {
            "traffic_and_outage_source": "Gate7 allowlisted V1 TRAIN traces only (data/traces/v1_v2_train_nominal)",
            "allowlist_size": int(len(allow_rel)),
            "train_nominal_only": True,
            "forbidden_paths_referenced": [],
            "val_paths_referenced": 0,
            "locked_split_paths_referenced": 0,
            "seed_namespaces": seed_namespaces,
            "assertion": "PG.assert_no_test_paths + _assert_train_only on allowlist, restored trace episodes and RT-8 picks",
        },
        "episodes": episodes_manifest,
    }

    if write_manifest:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        tmp.write_text(json.dumps(manifest, indent=1))
        os.replace(tmp, manifest_path)
        manifest["manifest_path"] = str(manifest_path)
        manifest["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    else:
        manifest["manifest_path"] = None
        manifest["manifest_sha256"] = None

    _CACHE["catalog"] = catalog
    _CACHE["manifest"] = manifest
    _CACHE["manifest_path"] = str(manifest_path) if write_manifest else None
    if progress:
        print(f"[pool] built total={len(catalog)} rt8={n_new} restored={n_rest} "
              f"real_trace_frac={real_trace_frac_overall} strata={strata_counts} "
              f"wall={manifest['wall_s']}s -> {manifest_path if write_manifest else '<not written>'}",
              flush=True)
    return {"catalog": catalog, "manifest": manifest,
            "manifest_path": (str(manifest_path) if write_manifest else None)}


def get_catalog():
    """Return the 225-episode catalog (builds + writes manifest if absent)."""
    if _CACHE["catalog"] is None:
        build_pool()
    return _CACHE["catalog"]


def get_manifest():
    """Return the manifest dict (builds pool if absent)."""
    if _CACHE["manifest"] is None:
        build_pool()
    return _CACHE["manifest"]


# ------------------------------------------------------------ SRR schedule
SRR_ROUND_MAP = {
    0: ("N6_derated_A", "N32_derated_B"),
    1: ("N6_faulty_A", "N32_faulty_B"),
    2: ("N32_derated_A", "N6_derated_B"),
    3: ("N32_faulty_A", "N6_faulty_B"),
}
SRR_MAX_UPDATES = 60  # 15 sweeps x 4 rounds (locked)


def build_srr_schedule(updates, catalog=None):
    """Stratified Round-Robin schedule: updates = sweeps x 4 rounds.

    update u (1-based u_num = u+1): sweep s = (u//4), round r = u%4.
      r0: group0 N6_derated_A,  group1 N32_derated_B
      r1: group0 N6_faulty_A,   group1 N32_faulty_B
      r2: group0 N32_derated_A, group1 N6_derated_B
      r3: group0 N32_faulty_A,  group1 N6_faulty_B
    Within each stratum the ordered list is [restored ids (V2.2 seed/env
    order) then RT8 j=0..15]; sweep s uses entry s (distinct per stratum).
    """
    if catalog is None:
        catalog = get_catalog()
    updates = int(updates)
    assert 1 <= updates <= SRR_MAX_UPDATES, (
        f"SRR protocol locked to <= {SRR_MAX_UPDATES} updates (15 sweeps x 4), got {updates}")
    by_str = {}
    for s in STRATA:
        rest = sorted([e for e in catalog if e["stratum"] == s and e["source"] == "RESTORED_V22"],
                      key=lambda e: (int(e["seed"]), int(e.get("env", 0))))
        rt8 = sorted([e for e in catalog if e["stratum"] == s and e["source"] == "RT8_NEW"],
                     key=lambda e: int(e.get("j", 0)))
        by_str[s] = rest + rt8
        assert len(by_str[s]) >= 16, f"stratum {s} has {len(by_str[s])} episodes (<16)"
        assert len({e["episode_id"] for e in by_str[s]}) == len(by_str[s])
    schedule, usage = [], {}
    strat_visits = {s: 0 for s in STRATA}
    for u in range(updates):
        sweep, rnd = divmod(u, 4)
        row = []
        for g, st in enumerate(SRR_ROUND_MAP[rnd]):
            lst = by_str[st]
            assert sweep < len(lst), (
                f"sweep {sweep} exceeds distinct episode list for {st} ({len(lst)})")
            ep = lst[sweep]
            item = {
                "group": int(g), "update": int(u + 1),
                "sweep": int(sweep), "round": int(rnd),
                "stratum": st, "episode_id": ep["episode_id"],
                "seed": int(ep["seed"]), "source": ep["source"],
                "cond": ep["cond"], "ncls": ep["ncls"],
                "n_target": int(ep["episode"]["active_n"][0]),
                "episode": ep,
            }
            row.append(item)
            usage[ep["episode_id"]] = usage.get(ep["episode_id"], 0) + 1
            strat_visits[st] += 1
        assert row[0]["cond"] == "A" and row[1]["cond"] == "B"
        assert row[0]["group"] == 0 and row[1]["group"] == 1
        schedule.append(row)
    meta = {
        "protocol": "SRR stratified round-robin",
        "updates": updates,
        "sweeps": int(math.ceil(updates / 4.0)),
        "rounds_per_sweep": 4,
        "round_map": {str(k): list(v) for k, v in SRR_ROUND_MAP.items()},
        "order_rule": ("per stratum: restored V2.2 ids (seed, env order) then RT8 j=0..15; "
                       "sweep s uses entry s (no within-stratum replacement)"),
        "episode_uses": int(sum(usage.values())),
        "distinct_episodes_used": int(len(usage)),
        "max_uses_per_episode": int(max(usage.values())) if usage else 0,
        "n_reused_episodes": int(sum(1 for v in usage.values() if v > 1)),
        "strata_visits": strat_visits,
        "restored_exercised": int(sum(1 for k in usage if k.startswith("restored_"))),
        "rt8_exercised": int(sum(1 for k in usage if k.startswith("rt8_"))),
        "M_rb": M_RB_V22B, "M_node": M_NODE_V22B,
        "expected_decisions_per_env": {"rb": int(EXPECTED_DEC_RB_PER_ENV),
                                       "node": int(EXPECTED_DEC_NODE_PER_ENV)},
        "usage": usage,
    }
    return schedule, meta


def _summary(manifest):
    return {k: manifest[k] for k in (
        "module", "version", "wall_s", "T_ticks", "total", "total_new_rt8",
        "restored_real_train_aug_B_count", "strata_counts", "strata_min_count",
        "real_trace_frac_by_stratum", "real_trace_frac_by_cond", "real_trace_frac",
        "rt8_new_distinct_trace_roll_identities", "manifest_path", "manifest_sha256")
        if k in manifest}


def main():
    ap = argparse.ArgumentParser(description="Build V2.2b 8-stratum pool + manifest")
    ap.add_argument("--manifest-out", default=str(MANIFEST_PATH))
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    res = build_pool(manifest_path=a.manifest_out, write_manifest=True,
                     progress=not a.quiet)
    manifest = res["manifest"]
    assert Path(a.manifest_out).exists(), f"manifest not written: {a.manifest_out}"
    if not a.quiet:
        print(json.dumps(_summary(manifest), indent=1))
    else:
        print(f"POOL_OK total={manifest['total']} rt8={manifest['total_new_rt8']} "
              f"restored={manifest['restored_real_train_aug_B_count']} "
              f"real_trace_frac={manifest['real_trace_frac']['overall']} "
              f"wall_s={manifest['wall_s']} manifest={a.manifest_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
