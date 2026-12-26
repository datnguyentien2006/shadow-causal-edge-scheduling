"""Real validation evaluator for ShadowNet-V2 on the unified V1-exact kernel.

Everything runs on ONE engine: `VecEdgeEnv` -> `unified_njit_prange`, with all
episodes of a group stepped in a single batched kernel call (prange over E) and
a single batched torch forward per macro - never one Python call per episode.

Baselines (Fixed-C2, DPP-C2, FIFO, RL-25) are exact unified-kernel runs and are
cached to `<run_dir>/val_baselines_cache.json` (and can be pre-baked into
v2/eval/val_baselines_v1_exact.json) so a training run never re-simulates them.

Usage:
  python v2/eval/eval_val_v2.py --model v2/runs/smoke/best_joint_model.json \
      --run-dir v2/runs/smoke [--include-n32] [--val-fast-subset] [--max-episodes 2]

Leakage guard: any path containing a locked test-split token raises ValueError.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2" / "env"))
sys.path.insert(0, str(ROOT / "v2" / "models"))
sys.path.insert(0, str(ROOT / "ml" / "env"))

from rb_base import rb_base_np  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

FORBIDDEN_TOKENS = ("test_n6", "test_n32", "crossnode", "ghent", "iot_sensor_test", "test_n64", "test_n100")
CACHE_VERSION = 3
PREBAKED = ROOT / "v2" / "eval" / "val_baselines_v1_exact.json"
GROUP = 12  # max environments per batched kernel call


def assert_no_test_path(path):
    p = str(path).replace("\\", "/").lower()
    for tok in FORBIDDEN_TOKENS:
        if tok in p:
            raise ValueError(f"locked test split referenced in validation path: {path}")


def obs_from_env(env, ema_state, prev):
    """Build (g, x) from shadow-side kernel state only (E envs at once)."""
    from shadow_observer import observe
    E = env.E
    Ne = env._ub.n_max
    tick = int(env.tick)
    tokens_cum = np.full(E, float(tick * 120), dtype=np.float64)
    deliv_cum = env._ub.ki[:, 24].astype(np.float64)
    heart_seq = env.sh_seq[:, :Ne] + 1
    heart_sent = np.maximum(0, env.last_recv[:, :Ne]).astype(np.float64)
    heart_recv = np.full((E, Ne), float(tick), dtype=np.float64)
    # V2.1 Pillar 1: pass the TRUE env.b_cap (0 = unbounded) into observe().
    # Finite buffer: g[10] = clip(log1p(b_cap)/log1p(8000), 0, 1) (no legacy
    # 0.10 floor) and x_local[2] = clip(sh_qb/b_cap, 0, 2).
    # Unbounded (b_cap == 0): g[10] = 0 and x_local[2] = 0 explicitly (the
    # observer guards already yield 0 for occ-based features g[0..2]/x[...,9]
    # because occupancy is undefined for unbounded buffers). C_NOM = 1200.0
    # remains only a fixed feature-scale constant inside log1p(q/C_NOM), so
    # backfill magnitude stays visible in both conditions via g[4], g[6],
    # g[8], x[1], x[4], x[6]. All strictly causal on-device telemetry.
    g, x = observe(tick, 0.1, env.active_n, env.node_mask[:, :Ne],
                   env.sh_qn[:, :Ne], env.sh_qb[:, :Ne], env.sh_hn[:, :Ne], env.sh_hb[:, :Ne],
                   env.sh_up[:, :Ne],
                   prev["qn"], prev["qb"],
                   heart_seq, heart_sent, heart_recv, env.last_recv[:, :Ne],
                   deliv_cum, prev["deliv"], tokens_cum, prev["tokens"],
                   env.b_cap.astype(np.float64), ema_state)
    _fin = env.b_cap > 0
    if (~_fin).any():
        g[~_fin, 10] = 0.0
        x[~_fin, :, 2] = 0.0
        x[~_fin, :, 9] = 0.0
    if _fin.any():
        g[_fin, 10] = np.clip(np.log1p(env.b_cap[_fin].astype(np.float64)) / np.log1p(8000.0), 0.0, 1.0)
        _qb = env.sh_qb
        for e in np.flatnonzero(_fin):
            na = int(env.active_n[e])
            x[e, :na, 2] = np.clip(_qb[e, :na] / float(env.b_cap[e]), 0.0, 2.0)
    prev["qn"] = env.sh_qn[:, :Ne].copy()
    prev["qb"] = env.sh_qb[:, :Ne].copy()
    prev["deliv"] = deliv_cum
    prev["tokens"] = tokens_cum
    return g, x


class TorchMeanPolicy:
    def __init__(self, model):
        self.model = model

    def __call__(self, g, x, mask, h):
        import torch
        dev = next(self.model.parameters()).device
        with torch.no_grad():
            out = self.model(torch.from_numpy(np.asarray(g, dtype=np.float32)).to(dev),
                             torch.from_numpy(np.asarray(x, dtype=np.float32)).to(dev),
                             torch.from_numpy(np.asarray(mask, dtype=np.float32)).to(dev),
                             torch.from_numpy(np.asarray(h, dtype=np.float32)).to(dev))
        return (out["delta_rb"].cpu().numpy().reshape(-1), out["delta_n"].cpu().numpy(),
                out["delta_b"].cpu().numpy(), out["h"].cpu().numpy().astype(np.float64))


class NumpyMeanPolicy:
    def __init__(self, ref):
        self.ref = ref

    def __call__(self, g, x, mask, h):
        out = self.ref.forward(np.asarray(g, dtype=np.float64), np.asarray(x, dtype=np.float64),
                               np.asarray(mask, dtype=np.float64), np.asarray(h, dtype=np.float64))
        return (np.asarray(out["delta_rb"]).reshape(-1), np.asarray(out["delta_n"]),
                np.asarray(out["delta_b"]), np.asarray(out["h"]))


def _cond_kw(cond):
    return {} if cond == "A" else dict(control_plane_mode="imperfect", telemetry_delay_ticks=3,
                                      telemetry_loss_pct=2, grant_delay_ticks=1,
                                      edge_buffer_capacity=2000, coupled_stall=True)


def _make_envs(slots, n_max=64, ticks=6550):
    specs = []
    for ep, cond in slots:
        assert_no_test_path(ep)
        specs.append((Path(ep), _cond_kw(cond)))
    env = VecEdgeEnv(n_envs=len(specs), n_max=n_max, ticks=ticks)
    env.reset_from_v1_paths(specs)
    return env


def run_group(slots, policy=None, baseline=None, ticks=6550):
    """Run all slots of a group in ONE batched env; policy callable or baseline name."""
    env = _make_envs(slots, ticks=ticks)
    E = len(slots)
    Ne = env._ub.n_max
    done = np.zeros(E, dtype=np.int8)
    if policy is not None:
        ema = np.zeros((E, 5))
        prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
                "deliv": np.zeros(E), "tokens": np.zeros(E)}
        h = np.zeros((E, 32))
        rb_hist = []
        drb_hist = []
        dn_hist = []
        db_hist = []
        for _ in range(ticks // 5 + 5):
            g, x = obs_from_env(env, ema, prev)
            mask = env.node_mask[:, :Ne].astype(np.float64)
            rb, dn, db, h_new = policy(g, x, mask, h)
            alive = (done == 0)
            h = np.where(alive[:, None], h_new, h)
            rb = np.asarray(rb).reshape(-1)
            dn = np.asarray(dn)
            db = np.asarray(db)
            rb_hist.append(np.where(alive, np.clip(0.20 + rb, 0.0, 0.85), np.nan))
            drb_hist.append(np.where(alive, rb, np.nan))
            nn = np.maximum(1, env.active_n)
            dn_hist.append(np.where(alive, np.abs(dn).sum(1) / nn, np.nan))
            db_hist.append(np.where(alive, np.abs(db).sum(1) / nn, np.nan))
            _, _, _, _, done, _ = env.step(rb, dn, db)
            if done.all():
                break
        rb_arr = np.array(rb_hist)
        drb_arr = np.array(drb_hist)
        dn_arr = np.array(dn_hist)
        db_arr = np.array(db_hist)
        stats = []
        for e in range(E):
            stats.append({"mean_rb": float(np.nanmean(rb_arr[:, e])),
                          "mean_delta_rb": float(np.nanmean(drb_arr[:, e])),
                          "std_rb": float(np.nanstd(rb_arr[:, e])),
                          "std_dn": float(np.nanstd(dn_arr[:, e])),
                          "std_db": float(np.nanstd(db_arr[:, e]))})
    elif baseline == "rule_proactive":
        # V2.1 Rule-Proactive-Queue (0 learned params): deterministic rb_base
        # from causal obs each macro, delta_n = delta_b = 0. Executed through
        # the exact unified kernel so its SLA is directly comparable.
        ema = np.zeros((E, 5))
        prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
                "deliv": np.zeros(E), "tokens": np.zeros(E)}
        for _ in range(ticks // 5 + 5):
            g, x = obs_from_env(env, ema, prev)
            mask = env.node_mask[:, :Ne].astype(np.float64)
            delta_rb = rb_base_np(g, x, mask) - 0.20
            _, _, _, _, done, _ = env.step(delta_rb, np.zeros((E, Ne)), np.zeros((E, Ne)))
            if done.all():
                break
        stats = [{} for _ in range(E)]
    else:
        for _ in range(ticks // 5 + 5):
            _, _, _, _, done, _ = env.step_baseline(baseline)
            if done.all():
                break
        stats = [{} for _ in range(E)]
    out = []
    for e in range(E):
        m = env._ub.metrics(e)
        m.update(stats[e])
        out.append(m)
    return out


def _episodes(include_n32, fast_subset, max_episodes):
    suite = [("v35_val_N6_derated", "N6"), ("v35_val_N6_faulty", "N6")]
    if include_n32:
        suite += [("v35_val_N32_derated", "N32"), ("v35_val_N32_faulty", "N32")]
    data_root = Path(os.environ.get("V2_DATA_ROOT", str(ROOT / "data")))
    eps = []
    for split, kind in suite:
        d = data_root / "traces" / split
        if not d.exists():
            continue
        for ep in sorted(p for p in d.iterdir() if p.is_dir()):
            eps.append((ep, kind))
    if fast_subset:
        # V2.1 deterministic Stratified 16-slot Val subset: exactly 2 episodes
        # per stratum {N6,N32} x {derated,faulty} x {Cond A,Cond B}
        # (8 episodes x 2 conditions), Val-only, zero Test. Sorted order is
        # the deterministic selection; include_n32 does not shrink it.
        # V2.1.1 de-duplication: some Val episode dirs are byte-identical
        # across the derated/faulty suites (traffic+capacity+outages;
        # only meta.json differs) — e.g. N6 ep000 and N32 ep000. Selecting
        # both wastes slots on identical traces, so an episode whose
        # content hash was already selected in an earlier stratum is
        # skipped in favour of the next sorted distinct episode.
        import hashlib
        def _content_hash(p):
            h = hashlib.sha256()
            for fn in ("traffic.csv", "capacity.csv", "outages.csv"):
                fp = p / fn
                if fp.exists():
                    h.update(fp.read_bytes())
            return h.hexdigest()
        stratified = []
        seen_hashes = set()
        for split in ("v35_val_N6_derated", "v35_val_N6_faulty",
                      "v35_val_N32_derated", "v35_val_N32_faulty"):
            d = data_root / "traces" / split
            if not d.exists():
                continue
            kind = "N32" if "N32" in split else "N6"
            picked = 0
            for p in sorted(q for q in d.iterdir() if q.is_dir()):
                if picked >= 2:
                    break
                ph = _content_hash(p)
                if ph in seen_hashes:
                    continue
                seen_hashes.add(ph)
                stratified.append((p, kind))
                picked += 1
        eps = stratified
    if max_episodes:
        eps = eps[:int(max_episodes)]
    return eps


def _chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


def evaluate(policy, run_dir=None, include_n32=False, fast_subset=False, max_episodes=None,
             cache=None, verbose=True):
    """Evaluate a policy against all baselines, batched on the unified kernel."""
    eps = _episodes(include_n32, fast_subset, max_episodes)
    slots = [(ep, cond) for ep, _kind in eps for cond in ("A", "B")]
    if cache is None:
        cache = {}
    t0 = time.time()
    baselines = ["fixed_c2", "dpp_c2", "fifo", "rl_25", "rule_proactive"]
    base_res = {}
    for b in baselines:
        missing = [s for s in slots if f"{s[0].name}|{s[0].parent.name}|{s[1]}" not in cache
                   or b not in cache[f"{s[0].name}|{s[0].parent.name}|{s[1]}"]]
        for grp in _chunks(missing, GROUP):
            res = run_group(grp, baseline=b)
            for (ep, cond), m in zip(grp, res):
                key = f"{ep.name}|{ep.parent.name}|{cond}"
                cache.setdefault(key, {})[b] = m["slaV3"]
    t_base = time.time() - t0
    t1 = time.time()
    pol_res = {}
    for grp in _chunks(slots, GROUP):
        res = run_group(grp, policy=policy)
        for (ep, cond), m in zip(grp, res):
            pol_res[f"{ep.name}|{ep.parent.name}|{cond}"] = m
    t_eval = time.time() - t1
    per = {}
    for (ep, cond) in slots:
        key = f"{ep.name}|{ep.parent.name}|{cond}"
        m = pol_res[key]
        per[key] = {"v2": m["slaV3"], **cache[key], "kind": next(k for p, k in eps if p == ep),
                    "stats": {k: m[k] for k in ("mean_rb", "mean_delta_rb", "std_rb", "std_dn", "std_db")}}
    res = {"per_episode": per, "include_n32": bool(include_n32 or fast_subset), "n_slots": len(per),
           "timing": {"baselines_s": round(t_base, 2), "policy_eval_s": round(t_eval, 2),
                      "n_envs_per_call": GROUP}}

    def _vals(cond, field):
        return [v["stats"][field] for k, v in per.items() if k.endswith(f"|{cond}")]

    stat = {}
    for field in ("mean_rb", "mean_delta_rb", "std_rb", "std_dn", "std_db"):
        for cond in ("A", "B"):
            vs = _vals(cond, field)
            stat[f"{field}_{cond}"] = float(np.mean(vs)) if vs else 0.0
    stat["collapse_flag"] = bool(abs(stat["mean_rb_A"] - stat["mean_rb_B"]) < 0.02
                                 and stat["std_rb_B"] < 0.02 and stat["std_dn_B"] < 0.05)
    res["action_adaptivity"] = stat
    for cond in ("A", "B"):
        rows = [v for k, v in per.items() if k.endswith(f"|{cond}")]
        if not rows:
            continue
        res[f"mean_v2_{cond}"] = float(np.mean([r["v2"] for r in rows]))
        for b in baselines:
            res[f"mean_{b}_{cond}"] = float(np.mean([r[b] for r in rows]))
    best_base_A = min(res.get("mean_fifo_A", 1e9), res.get("mean_rl_25_A", 1e9), res.get("mean_fixed_c2_A", 1e9))
    gain_A = (best_base_A - res["mean_v2_A"]) / max(best_base_A, 1.0) * 100 if "mean_v2_A" in res else 0.0
    gain_B = (res.get("mean_fixed_c2_B", 0.0) - res.get("mean_v2_B", 0.0)) / max(res.get("mean_fixed_c2_B", 1.0), 1.0) * 100 if "mean_v2_B" in res else 0.0
    res["gain_A_pct"] = float(gain_A)
    res["gain_B_pct"] = float(gain_B)
    res["joint_gain_score"] = float(0.5 * gain_A + 0.5 * gain_B)
    res["go_verdict"] = bool(
        res.get("mean_v2_A", 1e9) < best_base_A
        and res.get("mean_v2_B", 1e9) < min(res.get("mean_fixed_c2_B", 1e9), res.get("mean_dpp_c2_B", 1e9))
        and not stat["collapse_flag"])
    if run_dir is not None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "val_baselines_cache.json").write_text(json.dumps(
            {"version": CACHE_VERSION, "cache": cache}, indent=0))
        (run_dir / "val_last_eval.json").write_text(json.dumps(res, indent=1))
    if verbose:
        print(json.dumps({k: v for k, v in res.items() if k != "per_episode"}, indent=1), flush=True)
    return res


def load_policy(model_path):
    model_path = Path(model_path)
    if model_path.suffix == ".json":
        from json_codec import load_from_json
        ref, _meta = load_from_json(str(model_path))
        return NumpyMeanPolicy(ref)
    import torch
    from shadownet_v2 import ShadowNetV2ActorCritic
    model = ShadowNetV2ActorCritic()
    ck = torch.load(str(model_path), map_location="cpu", weights_only=False)
    sd = ck.get("model", ck)
    actor_sd = {k: v for k, v in sd.items() if not k.startswith("log_std")}
    actor_sd = {k: v for k, v in actor_sd.items() if k in model.state_dict()}
    model.load_state_dict(actor_sd, strict=False)
    model.eval()
    return TorchMeanPolicy(model)


def load_cache(run_dir):
    cache = {}
    if PREBAKED.exists():
        try:
            doc = json.loads(PREBAKED.read_text())
            if doc.get("version") == CACHE_VERSION:
                cache.update(doc.get("cache", {}))
        except Exception:
            pass
    p = Path(run_dir) / "val_baselines_cache.json"
    if p.exists():
        try:
            doc = json.loads(p.read_text())
            if doc.get("version") == CACHE_VERSION:
                for k, v in doc.get("cache", {}).items():
                    cache.setdefault(k, {}).update(v)
        except Exception:
            pass
    return cache


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-dir", default="v2/runs/eval")
    ap.add_argument("--include-n32", action="store_true")
    ap.add_argument("--val-fast-subset", action="store_true")
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--save-baselines", default="")
    a = ap.parse_args()
    pol = load_policy(a.model)
    cache = load_cache(a.run_dir)
    res = evaluate(pol, run_dir=a.run_dir, include_n32=a.include_n32, fast_subset=a.val_fast_subset,
                   max_episodes=(a.max_episodes or None), cache=cache)
    if a.save_baselines:
        Path(a.save_baselines).write_text(json.dumps({"version": CACHE_VERSION, "cache": cache}, indent=0))
        print(f"[eval] baselines saved -> {a.save_baselines}")

