"""V2.1.2 Wave1 Track3 Module2A+M3 audit (read-only w.r.t. all existing code).

PART1  Module2A 160-slot oracle: RPQ + 8 static rb on all 160 Val slots
       (80 eps x Cond A/B, ticks=6550, unified kernel via VecEdgeEnv).
PART2  Module3A horizon/skew: 32 generator episodes (16 CondA + 16 CondB)
       at 2000t (as-is / calm-tail) and fresh 6550t episodes, rb sweep + RPQ.
PART3  Module3B stratified-16 RPQ slot values (from Part1 runs) vs full means.

Streaming: processed in small chunks / one episode at a time, env objects
explicitly deleted + gc between chunks. Only output: the JSON report path
(--out). No training, no locked splits (val-only Part1/3, generator Part2).

Run: .venv_rl\\Scripts\\python.exe v2/tests/audit_v212_m2a_m3_headroom_domain.py [--parts 1,2,3] [--resume]
"""
import argparse
import ctypes
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval"):
    sys.path.insert(0, str(ROOT / p))

import numpy as np  # noqa: E402

PILLARS = ("pillar_fresh", "pillar_back", "pillar_plr_off", "pillar_plr_on", "pillar_undel")
STATIC_RB = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.45)
SWEEP_RB = (0.0, 0.05, 0.10, 0.20, 0.35)
CHUNK = 4                      # Val slots per streaming chunk
FORBIDDEN = ("test_n6", "test_n32", "crossnode", "ghent_unseen", "iot_sensor_test",
             "test_N32", "v35_test", "v35_crossnode", "v35_ghent")
SEED_2000 = 2122026            # documented generator seeds (Part2)
SEED_6550 = 2122026 + 777000

_peak_mb = [0.0]


class _PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakPagefileUsage", ctypes.c_size_t),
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
        return p.WorkingSetSize / 1e6
    return float("nan")


def assert_no_forbidden(path):
    s = str(path).replace("\\", "/").lower()
    for tok in FORBIDDEN:
        if tok in s:
            raise ValueError(f"forbidden locked split path: {path}")


def save(out, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(path)


def metrics_keep(m):
    keep = {k: m[k] for k in ("slaV3",) + PILLARS if k in m}
    keep["plr"] = m.get("plr")
    keep["backDelivered"] = m.get("backDelivered")
    return {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in keep.items()}


def mean_block(rows):
    """rows: list of metric dicts -> mean per key."""
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: float(np.mean([float(r[k]) for r in rows if r.get(k) is not None])) for k in keys}


# ---------------------------------------------------------------- Part 1
def load_ep_data(ep):
    """Load one Val episode ONCE (CSV parse) -> (meta, ts, outages, capv)."""
    from backfill_twin import load_capacity, load_episode
    meta, ts, outages = load_episode(str(ep))
    return meta, ts, outages, load_capacity(str(ep))


def make_env_cached(ev, items, ticks=6550, cache=None):
    """VecEdgeEnv from cached episode data (identical specs to
    VecEdgeEnv.reset_from_v1_paths / ev._make_envs, but each distinct
    episode dir is CSV-parsed once per chunk instead of once per repeat)."""
    from vec_edge_env import VecEdgeEnv
    if cache is None:
        cache = {}
    E = len(items)
    env = VecEdgeEnv(n_envs=E, n_max=64, ticks=ticks)
    env._reset_compat_arrays()
    specs = []
    for e, (ep, cond) in enumerate(items):
        if ep not in cache:
            cache[ep] = load_ep_data(ep)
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
    env._ub = env._reuse_ub(E, ticks)
    env._ub.configure(specs)
    env.tick = 0
    env.done_flag[:] = 0
    env._sync_compat()
    return env


def step_fast(env, rb_vec, zn, sync=True):
    """Direct ub.step (code 8) + clock advance, skipping VecEdgeEnv.step's
    per-macro _macro_outputs()/metrics() (identical kernel dynamics; final
    metrics still read once via ub.metrics)."""
    env._ub.step(np.asarray(rb_vec, dtype=np.float64), zn, zn)
    if sync:
        env._advance_clock()
    else:
        from unified_batch import KI_FINISHED, KI_TICK
        env.tick = int(env._ub.ki[0, KI_TICK])
        env.done_flag[:] = ((env._ub.ki[:, KI_FINISHED] != 0)
                             | (env._ub.ki[:, KI_TICK] >= env.ticks)).astype(np.int8)
    return env.done_flag


def run_rpq_chunk(ev, slots, ticks=6550, cache=None):
    from rb_base import rb_base_np
    env = make_env_cached(ev, slots, ticks=ticks, cache=cache)
    E, Ne, done = env.E, env._ub.n_max, np.zeros(env.E, dtype=np.int8)
    ema = np.zeros((E, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(E), "tokens": np.zeros(E)}
    zn = np.zeros((E, Ne))
    for _ in range(ticks // 5 + 5):
        g, x = ev.obs_from_env(env, ema, prev)
        delta_rb = rb_base_np(g, x, env.node_mask[:, :Ne].astype(np.float64)) - 0.20
        done = step_fast(env, delta_rb, zn, sync=True)
        if done.all():
            break
    out = [metrics_keep(env._ub.metrics(e)) for e in range(E)]
    cons = max(abs(float(env._ub.metrics(e)["conservation_err"])) for e in range(E))
    del env, ema, prev, zn, g, x
    gc.collect()
    return out, cons


def run_static_chunk(ev, slots, ticks=6550, cache=None):
    """8 static rb in ONE batched env (each slot repeated 8x consecutively)."""
    reps = [s for s in slots for _ in STATIC_RB]
    env = make_env_cached(ev, reps, ticks=ticks, cache=cache)
    E, Ne = env.E, env._ub.n_max
    dn = np.zeros((E, Ne))
    rb = np.tile(np.array([r - 0.20 for r in STATIC_RB]), len(slots))
    done = np.zeros(E, dtype=np.int8)
    for _ in range(ticks // 5 + 5):
        done = step_fast(env, rb, dn, sync=False)
        if done.all():
            break
    out = []
    cons = 0.0
    for si in range(len(slots)):
        per = {}
        for j, r in enumerate(STATIC_RB):
            e = si * len(STATIC_RB) + j
            m = env._ub.metrics(e)
            cons = max(cons, abs(float(m["conservation_err"])))
            per[f"rb{r}"] = metrics_keep(m)
        out.append(per)
    del env, dn, rb
    gc.collect()
    return out, cons


def part1(ev, out):
    t0 = time.time()
    eps = ev._episodes(include_n32=True, fast_subset=False, max_episodes=None)
    slots = [(ep, cond) for ep, _k in eps for cond in ("A", "B")]
    assert len(slots) == 160, len(slots)
    for ep, _c in slots:
        assert_no_forbidden(ep)
        assert "_val_" in str(ep).replace("\\", "/").lower(), ep
    per_slot = out.get("part1_per_slot", {})
    done_chunks = set(out.get("part1_done_chunks", []))
    if out.get("part1_timing") is None:
        out["part1_timing"] = {"chunk_slots": CHUNK, "n_slots": 160}
    cons_max = 0.0
    for ci in range(0, len(slots), CHUNK):
        if ci in done_chunks and all(
                f"{slots[i][0].name}|{slots[i][0].parent.name}|{slots[i][1]}" in per_slot
                for i in range(ci, min(ci + CHUNK, len(slots)))):
            continue
        grp = slots[ci:ci + CHUNK]
        tc = time.time()
        cache = {}
        rpq, c1 = run_rpq_chunk(ev, grp, cache=cache)
        statics, c2 = run_static_chunk(ev, grp, cache=cache)
        del cache
        gc.collect()
        cons_max = max(cons_max, c1, c2)
        for (ep, cond), rm, sm in zip(grp, rpq, statics):
            kind = next(k for p, k in eps if p == ep)
            key = f"{ep.name}|{ep.parent.name}|{cond}"
            per_slot[key] = {"kind": kind, "suite": ep.parent.name, "cond": cond,
                             "ep": ep.name, "rpq": rm, "static": sm}
        out["part1_per_slot"] = per_slot
        out["part1_done_chunks"] = sorted(done_chunks | {ci})
        done_chunks.add(ci)
        out["part1_timing"]["chunks_done"] = len(done_chunks)
        out["rss_peak_mb"] = round(_peak_mb[0], 1)
        save(out, out["_path"])
        print(f"[P1] chunk {ci} done in {time.time()-tc:.1f}s rss={rss_mb():.0f}MB "
              f"elapsed={time.time()-t0:.0f}s", flush=True)
    out["part1_timing"]["wall_s"] = round(time.time() - t0, 1)
    out["part1_timing"]["conservation_err_max"] = cons_max
    out["part1_timing"]["rss_peak_mb"] = round(_peak_mb[0], 1)

    # oracle + aggregates
    def oracle_of(v):
        cand = [(rb, v["static"][f"rb{rb}"]) for rb in STATIC_RB]
        brb, bm = min(cand, key=lambda t: t[1]["slaV3"])
        return brb, bm

    strata_keys = {}
    for key, v in per_slot.items():
        fam = "derated" if "derated" in v["suite"] else "faulty"
        sname = f"{v['kind']}_{fam}_Cond{v['cond']}"
        strata_keys.setdefault(sname, []).append(key)
        strata_keys.setdefault(f"Cond{v['cond']}80", []).append(key)
        if v["kind"] == "N32":
            strata_keys.setdefault("N32_80", []).append(key)
        strata_keys.setdefault("overall160", []).append(key)

    agg = {}
    top = []
    for sname, keys in sorted(strata_keys.items()):
        rpq_rows = [per_slot[k]["rpq"] for k in keys]
        orc_rows, orbs = [], []
        for k in keys:
            brb, bm = oracle_of(per_slot[k])
            orc_rows.append(bm); orbs.append(brb)
        rm, om = mean_block(rpq_rows)["slaV3"], mean_block(orc_rows)["slaV3"]
        agg[sname] = {
            "n": len(keys),
            "rpq": mean_block(rpq_rows),
            "oracle": mean_block(orc_rows),
            "headroom_pts": float(rm - om),
            "headroom_pct_of_rpq": float(100.0 * (rm - om) / rm) if rm else None,
            "rb_star": {
                "frac_eq0": float(np.mean([b == 0 for b in orbs])),
                "frac_0_015": float(np.mean([(0 < b <= 0.15) for b in orbs])),
                "frac_020_045": float(np.mean([(0.20 <= b <= 0.45) for b in orbs])),
                "mean": float(np.mean(orbs)),
                "dist": {str(b): int(orbs.count(b)) for b in STATIC_RB},
            },
        }
    for key, v in per_slot.items():
        brb, bm = oracle_of(v)
        top.append({"slot": key, "rpq_sla": v["rpq"]["slaV3"], "oracle_sla": bm["slaV3"],
                    "headroom_pts": float(v["rpq"]["slaV3"] - bm["slaV3"]),
                    "headroom_pct": float(100.0 * (v["rpq"]["slaV3"] - bm["slaV3"]) / v["rpq"]["slaV3"]),
                    "rb_star": brb})
    top.sort(key=lambda d: -d["headroom_pts"])
    agg["_top5_headroom"] = top[:5]

    # cross-check vs POC receipt
    poc_path = ROOT / "v2/reports/v211_poc_524k_full_val.json"
    poc = json.loads(poc_path.read_text())
    pe = poc["per_episode"]
    def poc_mean(cond=None, kind=None):
        vals = [v["rule_proactive"] for k, v in pe.items()
                if (cond is None or k.endswith(f"|{cond}")) and (kind is None or v["kind"] == kind)]
        return float(np.mean(vals))
    chk = {}
    for name, mine, ref in (("CondA80", agg["CondA80"]["rpq"]["slaV3"], poc_mean("A")),
                            ("CondB80", agg["CondB80"]["rpq"]["slaV3"], poc_mean("B")),
                            ("N32_80", agg["N32_80"]["rpq"]["slaV3"], poc_mean(kind="N32"))):
        chk[name] = {"this_run": mine, "poc_receipt": ref, "diff": float(mine - ref)}
    agg["_rpq_crosscheck_vs_v211_poc"] = chk
    out["part1_aggregates"] = agg
    print("[P1] RPQ A/B/N32:", chk, flush=True)
    return out


# ---------------------------------------------------------------- Part 2
def collect_batch(gen_mod, ticks, want=16, seed_base=SEED_2000, stage=2):
    gen = gen_mod.ProceduralEnvGen(n_max=48, ticks=ticks, root=str(ROOT))
    recA, recB, metas = [], [], {}
    seed = seed_base
    while len(recA) < want or len(recB) < want:
        bb = gen.generate(stage=stage, n_envs=16, seed=seed)
        seed += 1
        for e in range(16):
            sl = {k: (v[e:e + 1] if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == 16 else v)
                  for k, v in bb.items() if k != "meta"}
            m = bb["meta"][e]
            if int(bb["condB"][e]) == 0 and len(recA) < want:
                recA.append(sl); metas[f"A{len(recA)-1}"] = m
            elif int(bb["condB"][e]) == 1 and len(recB) < want:
                recB.append(sl); metas[f"B{len(recB)-1}"] = m
    for grp, cond in ((recA, 0), (recB, 1)):
        bc = [int(g["b_cap"][0]) for g in grp]
        if cond == 0:
            assert all(b == 0 for b in bc), bc
        else:
            assert all(b > 0 for b in bc), bc
    return recA, recB, metas, seed - seed_base


def realized_rho(ep):
    tot = float(ep["arrivals_new"].sum()) + float(ep["arrivals_back"].sum())
    T = ep["arrivals_new"].shape[2]
    return tot / T / max(float(np.mean(ep["capacity"])), 1e-9)


def run_episode_policies(ev, ep, ticks):
    """One episode, 6 envs: 5 static rb + RPQ (idx5, obs-driven each macro)."""
    from rb_base import rb_base_np
    from vec_edge_env import VecEdgeEnv
    batch = {k: np.repeat(v, 6, axis=0) for k, v in ep.items()
             if isinstance(v, np.ndarray) and v.ndim > 0}
    env = VecEdgeEnv(6, n_max=48, ticks=ticks)
    env.reset_from_episode_arrays(batch)
    Ne = env._ub.n_max
    ema = np.zeros((6, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(6), "tokens": np.zeros(6)}
    zn = np.zeros((6, Ne))
    deltas = np.array([r - 0.20 for r in SWEEP_RB])
    peak_qb_ratio = 0.0
    for _ in range(ticks // 5 + 5):
        g, x = ev.obs_from_env(env, ema, prev)
        rb_all = rb_base_np(g, x, env.node_mask[:, :Ne].astype(np.float64)) - 0.20
        rb_vec = np.concatenate([deltas, [rb_all[5]]])
        # peak backfill occupancy for RPQ env (causal shadow state)
        qb_tot = float(env.sh_qb[5, :int(env.active_n[5])].sum())
        bc = float(env.b_cap[5])
        if bc > 0:
            peak_qb_ratio = max(peak_qb_ratio, qb_tot / bc)
        done = step_fast(env, rb_vec, zn, sync=True)
        if done.all():
            break
    rows = {}
    for j, r in enumerate(SWEEP_RB):
        rows[f"rb{r}"] = metrics_keep(env._ub.metrics(j))
    rows["rpq"] = metrics_keep(env._ub.metrics(5))
    rows["rpq_peak_qb_over_bcap"] = float(peak_qb_ratio) if int(ep["b_cap"][0]) > 0 else None
    del env, batch, ema, prev, zn, g, x
    gc.collect()
    return rows


def calm_tail(ep, tail=300):
    """Copy with zero outages + no derating in the final `tail` ticks.

    outages array (E,N,T) 1=up -> set tail to 1; capacity (E,T) embeds the
    derate multiplier (mult<=1 by construction) -> set tail to the episode
    max capacity (the underrated/nominal level). Arrivals unchanged.
    """
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ep.items()}
    out["outages"][:, :, -tail:] = 1
    out["capacity"][:, -tail:] = np.maximum(out["capacity"], axis=1, keepdims=True)[:, :1] \
        if False else out["capacity"].max(axis=1, keepdims=True)
    return out


def part2(ev, out):
    import procedural_gen as gen_mod
    t0 = time.time()
    res = out.get("part2_partial") or {}
    _ckpt_wall0 = res.get("_elapsed_before_resume", 0.0)

    def _ckpt():
        out["part2_partial"] = res
        save(out, out["_path"])

    # --- 2000t sample (H1 as-is, H2 calm tail) ---
    recA, recB, metas, nbatch = collect_batch(gen_mod, 2000)
    res["sample_2000t"] = {"seed_base": SEED_2000, "stage": 2, "batches_drawn": nbatch,
                           "nA": len(recA), "nB": len(recB),
                           "bcap_A_all_zero": True, "bcap_B_all_positive": True,
                           "metas": metas}
    for gi, name in enumerate(("A", "B")):
        rec = recA if name == "A" else recB
        for hi, (hname, ep_list) in enumerate((("2000t_asis", rec),
                                               ("2000t_calm_tail300", [calm_tail(e) for e in rec]))):
            _key = f"H{hi+1}_{hname}_Cond{name}"
            if _key in res:
                print(f"[P2] skip done {_key}", flush=True)
                continue
            rows = []
            for ei, ep in enumerate(rec if hname == "2000t_asis" else ep_list):
                rr = run_episode_policies(ev, ep, 2000)
                rr["episode"] = f"{name}{ei}"
                rr["realized_rho"] = float(realized_rho(ep))
                rr["target_rho_meta"] = metas[f"{name}{ei}"]["rho"]
                rr["b_cap"] = int(ep["b_cap"][0])
                rows.append(rr)
                print(f"[P2] H{hi+1} Cond{name} ep{ei} rpq={rr['rpq']['slaV3']:.2f} "
                      f"rb0={rr['rb0.0']['slaV3']:.2f} rss={rss_mb():.0f}MB", flush=True)
            res[_key] = rows
            res["_elapsed_before_resume"] = _ckpt_wall0 + (time.time() - t0)
            _ckpt()
    # --- 6550t sample (H3): deterministic subset 16 eps (8A+8B) for wall, documented ---
    recA3, recB3, metas3, nbatch3 = collect_batch(gen_mod, 6550, want=8, seed_base=SEED_6550)
    res["sample_6550t"] = {"seed_base": SEED_6550, "stage": 2, "batches_drawn": nbatch3,
                           "nA": len(recA3), "nB": len(recB3), "subset_note":
                           "H3 reduced deterministically to 16 eps (8A+8B) for wall; "
                           "same collection rule/seed stream as H1/H2.",
                           "bcap_A_all_zero": True, "bcap_B_all_positive": True, "metas": metas3}
    for name, rec in (("A", recA3), ("B", recB3)):
        _key = f"H3_6550t_Cond{name}"
        if _key in res:
            print(f"[P2] skip done {_key}", flush=True)
            continue
        rows = []
        for ei, ep in enumerate(rec):
            rr = run_episode_policies(ev, ep, 6550)
            rr["episode"] = f"{name}{ei}"
            rr["realized_rho"] = float(realized_rho(ep))
            rr["target_rho_meta"] = metas3[f"{name}{ei}"]["rho"]
            rr["b_cap"] = int(ep["b_cap"][0])
            rows.append(rr)
            print(f"[P2] H3 Cond{name} ep{ei} rpq={rr['rpq']['slaV3']:.2f} "
                  f"rb0={rr['rb0.0']['slaV3']:.2f} rss={rss_mb():.0f}MB", flush=True)
        res[_key] = rows
        res["_elapsed_before_resume"] = _ckpt_wall0 + (time.time() - t0)
        _ckpt()

    # aggregate + diagnosis numbers
    pols = [f"rb{r}" for r in SWEEP_RB] + ["rpq"]
    agg = {}
    for key, rows in list(res.items()):
        if not isinstance(rows, list) or not rows:
            continue
        agg[key] = {p: mean_block([r[p] for r in rows]) for p in pols}
        agg[key]["_realized_rho_mean"] = float(np.mean([r["realized_rho"] for r in rows]))
        agg[key]["_rpq_peak_qb_over_bcap_mean"] = (
            float(np.mean([r["rpq_peak_qb_over_bcap"] for r in rows
                           if r["rpq_peak_qb_over_bcap"] is not None]))
            if any(r["rpq_peak_qb_over_bcap"] is not None for r in rows) else None)
    res["_aggregates"] = agg
    res["wall_s"] = round(_ckpt_wall0 + (time.time() - t0), 1)
    res["rss_peak_mb"] = round(_peak_mb[0], 1)
    out["part2"] = res
    out.pop("part2_partial", None)
    print("[P2] done wall", res["wall_s"], flush=True)
    return out


# ---------------------------------------------------------------- Part 3
def part3(ev, out):
    per_slot = out["part1_per_slot"]
    poc = json.loads((ROOT / "v2/reports/v211_poc_524k_full_val.json").read_text())
    pe = poc["per_episode"]
    full = {"A": float(np.mean([v["rule_proactive"] for k, v in pe.items() if k.endswith("|A")])),
            "B": float(np.mean([v["rule_proactive"] for k, v in pe.items() if k.endswith("|B")]))}
    eps = ev._episodes(include_n32=True, fast_subset=True, max_episodes=None)
    slots = []
    for ep, kind in eps:
        for cond in ("A", "B"):
            key = f"{ep.name}|{ep.parent.name}|{cond}"
            slots.append({"slot": key, "kind": kind, "cond": cond,
                          "rpq_sla": per_slot[key]["rpq"]["slaV3"],
                          "pillars": {p: per_slot[key]["rpq"][p] for p in PILLARS}})
    bycond = {}
    for cond in ("A", "B"):
        vals = np.array([s["rpq_sla"] for s in slots if s["cond"] == cond])
        order = np.argsort(-vals)
        top2 = vals[order[:2]]; top4 = vals[order[:4]]
        rest = np.delete(vals, order[:2])
        bycond[cond] = {
            "n": int(len(vals)), "mean": float(vals.mean()), "full160_mean": full[cond],
            "ratio_vs_full": float(vals.mean() / full[cond]),
            "median": float(np.median(vals)), "std": float(vals.std()), "max": float(vals.max()),
            "top2_slots": [slots[[i for i, s in enumerate(slots) if s["cond"] == cond][j]]["slot"]
                           for j in order[:2]],
            "top2_values": [float(v) for v in top2],
            "top2_share_of_sum": float(top2.sum() / vals.sum()),
            "top4_share_of_sum": float(top4.sum() / vals.sum()),
            "mean_excl_top2": float(rest.mean()),
            "ratio_excl_top2_vs_full": float(rest.mean() / full[cond]),
            "z_top2": [float((v - vals.mean()) / vals.std()) if vals.std() else None for v in top2],
        }
    out["part3_stratified16"] = {
        "selection": "eval_val_v2._episodes(fast_subset=True): 2 eps/stratum "
                     "{N6,N32}x{derated,faulty}, byte-identical content-hash dedup, x{A,B}",
        "slots": slots, "by_cond": bycond,
        "full160_rpq_means": full,
        "note_weight": "See by_cond top2/top4 share and excl-top2 ratios: the subset mean is "
                       "dominated by its top slots, so it overweights those fault regimes in "
                       "model selection vs the full-160 mean.",
    }
    print("[P3]", json.dumps(bycond, indent=1), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="1,2,3")
    ap.add_argument("--out", default=str(ROOT / "v2/reports/v212_audit_m2a_m3.json"))
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    out_path = Path(a.out).resolve()
    after_resume = Path(a.out)
    if a.resume and after_resume.exists():
        out = json.loads(after_resume.read_text())
    else:
        out = {"task": "V2.1.2 Wave1 Track3 Module2A+M3 headroom oracle + horizon/skew",
               "pillars": list(PILLARS), "parts_planned": a.parts}
    out["_path"] = str(out_path)
    import eval_val_v2 as ev
    parts = set(a.parts.split(","))
    if "1" in parts:
        out = part1(ev, out)
        out.pop("part1_per_slot", None) if False else None
        out["rss_peak_mb"] = round(_peak_mb[0], 1)
        save(out, out_path)
    if "2" in parts:
        out = part2(ev, out)
        out["rss_peak_mb"] = round(_peak_mb[0], 1)
        save(out, out_path)
    if "3" in parts:
        out = part3(ev, out)
        out["rss_peak_mb"] = round(_peak_mb[0], 1)
        save(out, out_path)
    out.pop("_path", None)
    # final save without internal resume key; keep per-slot (160x9 receipts)
    save(out, out_path)
    print("WROTE", out_path, "rss_peak_mb=", round(_peak_mb[0], 1), flush=True)


if __name__ == "__main__":
    main()
