"""Real validation evaluator for ShadowNet-V2 on the unified V1-exact kernel.

Everything runs on ONE engine: `VecEdgeEnv` -> `unified_njit_prange`
(`v1_unified_njit.step_batch_unified_njit`). No delegation, no second simulator.

Usage:
  python v2/eval/eval_val_v2.py --model v2/runs/smoke/best_joint_model.json \
      --run-dir v2/runs/smoke [--include-n32] [--val-fast-subset] [--max-episodes 2]

Leakage guard: any path containing a locked test-split token raises ValueError.
"""
import argparse
import os
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2" / "env"))
sys.path.insert(0, str(ROOT / "v2" / "models"))
sys.path.insert(0, str(ROOT / "ml" / "env"))

from vec_edge_env import VecEdgeEnv  # noqa: E402

FORBIDDEN_TOKENS = ("test_n6", "crossnode", "ghent", "iot_sensor_test", "test_n64", "test_n100")
CACHE_VERSION = 1


def assert_no_test_path(path):
    p = str(path).replace("\\", "/").lower()
    for tok in FORBIDDEN_TOKENS:
        if tok in p:
            raise ValueError(f"locked test split referenced in validation path: {path}")


def obs_from_env(env, ema_state, prev):
    """Build (g, x) from shadow-side kernel state only.

    ema_state: (E,5) float64 persistent EMA (updated in place by the observer).
    prev: dict with prev_sh_qn/prev_sh_qb, deliv_prev, tokens_prev.
    """
    from shadow_observer import observe
    E = env.E
    Ne = env._ub.n_max
    tick = int(env.tick)
    tokens_cum = np.full(E, float(tick * 120), dtype=np.float64)
    deliv_cum = env._ub.ki[:, 24].astype(np.float64)
    heart_seq = np.maximum(0, env.sh_seq[:, :Ne]) + (env.sh_gentick[:, :Ne] >= 0) if hasattr(env, "sh_gentick") else env.sh_seq[:, :Ne] + 1
    heart_sent = np.maximum(0, env.last_recv[:, :Ne]).astype(np.float64)
    heart_recv = np.full((E, Ne), float(tick), dtype=np.float64)
    g, x = observe(tick, 0.1, env.active_n, env.node_mask[:, :Ne],
                   env.sh_qn[:, :Ne], env.sh_qb[:, :Ne], env.sh_hn[:, :Ne], env.sh_hb[:, :Ne],
                   env.sh_up[:, :Ne],
                   prev["qn"], prev["qb"],
                   heart_seq, heart_sent, heart_recv, env.last_recv[:, :Ne],
                   deliv_cum, prev["deliv"], tokens_cum, prev["tokens"],
                   np.maximum(env.b_cap, 1).astype(np.float64), ema_state)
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
        with torch.no_grad():
            out = self.model(torch.from_numpy(np.asarray(g, dtype=np.float32)),
                             torch.from_numpy(np.asarray(x, dtype=np.float32)),
                             torch.from_numpy(np.asarray(mask, dtype=np.float32)),
                             torch.from_numpy(np.asarray(h, dtype=np.float32)))
        return (out["delta_rb"].numpy().reshape(-1), out["delta_n"].numpy(),
                out["delta_b"].numpy(), out["h"].numpy().astype(np.float64))


class NumpyMeanPolicy:
    def __init__(self, ref):
        self.ref = ref

    def __call__(self, g, x, mask, h):
        out = self.ref.forward(np.asarray(g, dtype=np.float64), np.asarray(x, dtype=np.float64),
                               np.asarray(mask, dtype=np.float64), np.asarray(h, dtype=np.float64))
        return (np.asarray(out["delta_rb"]).reshape(-1), np.asarray(out["delta_n"]),
                np.asarray(out["delta_b"]), np.asarray(out["h"]))


def run_slot(ep_dir, cond, policy, n_max=64, ticks=6550):
    """Roll one episode to completion; policy is a baseline name or a callable."""
    assert_no_test_path(ep_dir)
    kw = {} if cond == "A" else dict(control_plane_mode="imperfect", telemetry_delay_ticks=3,
                                    telemetry_loss_pct=2, grant_delay_ticks=1,
                                    edge_buffer_capacity=2000, coupled_stall=True)
    env = VecEdgeEnv(n_envs=1, n_max=n_max, ticks=ticks)
    env.reset_from_v1_paths([(Path(ep_dir), kw)])
    if callable(policy):
        ema = np.zeros((1, 5))
        prev = {"qn": env.sh_qn[:, :env._ub.n_max].copy(), "qb": env.sh_qb[:, :env._ub.n_max].copy(),
                "deliv": np.zeros(1), "tokens": np.zeros(1)}
        h = np.zeros((1, 32))
        rb_log, drb_log, dn_log, db_log = [], [], [], []
        done = np.zeros(1, dtype=np.int8)
        for _ in range(ticks // 5 + 5):
            g, x = obs_from_env(env, ema, prev)
            mask = env.node_mask[:, :env._ub.n_max].astype(np.float64)
            rb, dn, db, h = policy(g, x, mask, h)
            drb_log.append(float(rb[0]))
            rb_log.append(float(min(0.85, max(0.0, 0.20 + rb[0]))))
            dn_log.append(float(np.mean(dn[mask > 0])) if mask.sum() else 0.0)
            db_log.append(float(np.mean(db[mask > 0])) if mask.sum() else 0.0)
            _, _, _, _, done, _ = env.step(np.asarray(rb).reshape(-1), np.asarray(dn), np.asarray(db))
            if done.all():
                break
        stats = {"mean_rb": float(np.mean(rb_log)) if rb_log else 0.0,
                 "mean_delta_rb": float(np.mean(drb_log)) if drb_log else 0.0,
                 "std_rb": float(np.std(rb_log)) if rb_log else 0.0,
                 "std_dn": float(np.std(dn_log)) if dn_log else 0.0,
                 "std_db": float(np.std(db_log)) if db_log else 0.0}
    else:
        done = np.zeros(1, dtype=np.int8)
        for _ in range(ticks // 5 + 5):
            _, _, _, _, done, _ = env.step_baseline(policy)
            if done.all():
                break
        stats = {}
    m = env._ub.metrics(0)
    m.update(stats)
    return m


def _episodes(include_n32, fast_subset, max_episodes):
    suite = [("v35_val_N6_derated", "N6"), ("v35_val_N6_faulty", "N6")]
    if include_n32:
        suite += [("v35_val_N32_derated", "N32"), ("v35_val_N32_faulty", "N32")]
    eps = []
    for split, kind in suite:
        d = Path(os.environ.get("V2_DATA_ROOT", str(ROOT / "data"))) / "traces" / split
        if not d.exists():
            continue
        for ep in sorted(p for p in d.iterdir() if p.is_dir()):
            eps.append((ep, kind))
    if fast_subset:
        keep = []
        for split in {str(p.parent.name) for p, _k in eps}:
            sel = [x for x in eps if x[0].parent.name == split][:2]
            keep.extend(sel)
        eps = keep
    if max_episodes:
        eps = eps[:int(max_episodes)]
    return eps


def evaluate(policy, run_dir=None, include_n32=False, fast_subset=False, max_episodes=None,
             cache=None, verbose=True):
    """Evaluate a policy (callable) against all baselines on the val suite."""
    eps = _episodes(include_n32, fast_subset, max_episodes)
    conds = ["A", "B"]
    baselines = ["fixed_c2", "dpp_c2", "fifo", "rl_25"]
    if cache is None:
        cache = {}
    per = {}
    for ep, kind in eps:
        for cond in conds:
            key = f"{ep.name}|{ep.parent.name}|{cond}"
            if verbose:
                print(f"[eval] {key}", flush=True)
            if key not in cache:
                cache[key] = {b: run_slot(ep, cond, b)["slaV3"] for b in baselines}
            m = run_slot(ep, cond, policy)
            per[key] = {"v2": m["slaV3"], **cache[key], "stats": {
                "mean_rb": m.get("mean_rb"), "std_rb": m.get("std_rb"),
                "std_dn": m.get("std_dn"), "std_db": m.get("std_db")}, "kind": kind}
    res = {"per_episode": per, "include_n32": bool(include_n32), "n_slots": len(per)}
    # regime-stratified action adaptivity
    def _vals(cond, field):
        return [v["stats"][field] for k, v in per.items() if k.endswith(f"|{cond}") and v["stats"].get(field) is not None]
    stat = {}
    for field in ("mean_rb", "std_rb", "std_dn", "std_db"):
        stat[f"{field}_A"] = float(np.mean(_vals("A", field))) if _vals("A", field) else 0.0
        stat[f"{field}_B"] = float(np.mean(_vals("B", field))) if _vals("B", field) else 0.0
    stat["collapse_flag"] = bool(abs(stat["mean_rb_A"] - stat["mean_rb_B"]) < 0.02
                                 and stat["std_rb_B"] < 0.02 and stat["std_dn_B"] < 0.05)
    res["action_adaptivity"] = stat
    # gains per condition (mean SLA over slots of that condition)
    for cond in conds:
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
    p = Path(run_dir) / "val_baselines_cache.json"
    if p.exists():
        try:
            doc = json.loads(p.read_text())
            if doc.get("version") == CACHE_VERSION:
                return doc["cache"]
        except Exception:
            pass
    return {}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-dir", default="v2/runs/eval")
    ap.add_argument("--include-n32", action="store_true")
    ap.add_argument("--val-fast-subset", action="store_true")
    ap.add_argument("--max-episodes", type=int, default=0)
    a = ap.parse_args()
    pol = load_policy(a.model)
    evaluate(pol, run_dir=a.run_dir, include_n32=a.include_n32, fast_subset=a.val_fast_subset,
             max_episodes=(a.max_episodes or None), cache=load_cache(a.run_dir))


