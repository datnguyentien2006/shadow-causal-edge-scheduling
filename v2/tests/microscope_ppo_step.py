"""1-update actor microscope on a congested real V1 episode.

A: constant-action headroom sweep (Cond A and Cond B).
C: one full PPO update (epochs=6, 8 minibatches) with per-module
   raw grad norm, ||theta_after - theta_before||, lr, and BOTH KL estimators.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train"):
    sys.path.insert(0, str(ROOT / p))

import train_recurrent_ppo as T  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

EP = ROOT / "data" / "traces" / "v35_val_N6_faulty" / "ep001"
COND = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3, telemetry_loss_pct=2,
            grant_delay_ticks=1, edge_buffer_capacity=2000, coupled_stall=True)
E, TT, SEQ = 8, 128, 32
receipt = {}


def sweep():
    rows = {}
    for name, kw in (("CondA", {}), ("CondB", COND)):
        rows[name] = {}
        for d_rb, d_n in ((-0.2, 0.0), (-0.1, 0.0), (0.0, 0.0), (0.3, 0.0), (0.0, 1.5)):
            env = VecEdgeEnv(1, n_max=64, ticks=6550)
            env.reset_from_v1_paths([(EP, kw)])
            dn = np.full((1, env._ub.n_max), d_n)
            z = np.zeros_like(dn)
            while True:
                _, _, _, _, done, info = env.step(np.array([d_rb]), dn, z)
                if done.all():
                    break
            rows[name][f"drb={d_rb:+.2f},dn={d_n:+.1f}"] = round(float(info["sla_v3"][0]), 4)
    return rows


def microscope():
    torch.manual_seed(0)
    np.random.seed(0)
    net = T.PPONet("full", init_gain=0.01, log_std_rb=-0.9, log_std_node=-1.1)
    T.ACTOR_PARAMS = [p for n, p in net.named_parameters() if not n.startswith("actor.critic")]
    T.CRITIC_PARAMS = [p for n, p in net.named_parameters() if n.startswith("actor.critic")]
    opt = torch.optim.Adam([{"params": T.ACTOR_PARAMS, "lr": 1.5e-3},
                           {"params": T.CRITIC_PARAMS, "lr": 3e-3}], eps=1e-5)
    pop = T.PopArt()
    env = VecEdgeEnv(E, n_max=64, ticks=6550)
    env.reset_from_v1_paths([(EP, COND)] * E)
    ema = np.zeros((E, 5))
    prev = {"qn": env.sh_qn[:, :env._ub.n_max].copy(), "qb": env.sh_qb[:, :env._ub.n_max].copy(),
            "deliv": np.zeros(E), "tokens": np.zeros(E)}
    h = np.zeros((E, 32))
    net.eval()
    ro, _ = T.collect_rollout(net, env, None, 1, TT, E, ema, prev, h)
    net.train()
    T.EPOCHS, T.MB = 6, 4
    before = {n: p.detach().clone() for n, p in net.named_parameters()}
    lr_before = opt.param_groups[0]["lr"]
    stats = T.update(net, opt, pop, ro, SEQ, 0.004, 0.0, device="cpu")
    lr_after = opt.param_groups[0]["lr"]
    mods = {"actor_gru": "actor.gru", "head_rb": "actor.head_rb", "head_ctx": "actor.head_ctx",
            "NodeMLP.W1": "actor.node_mlp.0", "NodeMLP.W2": "actor.node_mlp.2",
            "log_std_rb": "log_std_rb", "log_std_node": "log_std_node",
            "critic_gru": "actor.critic_gru", "critic_head": "actor.critic"}
    table = {}
    for name, pref in mods.items():
        ps = [(n, p) for n, p in net.named_parameters() if n.startswith(pref)]
        grad = math.sqrt(sum(float(p.grad.pow(2).sum()) for _n, p in ps if p.grad is not None))
        delta = math.sqrt(sum(float((p.detach() - before[n]).pow(2).sum()) for n, p in ps))
        rel = delta / max(1e-12, math.sqrt(sum(float(before[n].pow(2).sum()) for n, _p in ps)))
        table[name] = {"param_count": int(sum(p.numel() for _n, p in ps)),
                       "raw_grad_norm": round(grad, 6), "delta_theta_norm": round(delta, 6),
                       "relative_delta": round(rel, 6)}
    # replay the whole rollout with the updated actor: both KL estimators
    dev = torch.device("cpu")
    G = torch.from_numpy(ro.G); X = torch.from_numpy(ro.X); MASK = torch.from_numpy(ro.MASK)
    U_RB = torch.from_numpy(ro.U_RB); U_DN = torch.from_numpy(ro.U_DN); U_DB = torch.from_numpy(ro.U_DB)
    DON = torch.from_numpy(ro.DON); H_INIT = torch.from_numpy(ro.H_INIT); HC_INIT = torch.from_numpy(ro.HC_INIT)
    n_seq = TT // SEQ
    idx = torch.arange(n_seq * E)
    t0 = torch.arange(0, TT, SEQ).repeat_interleave(E)
    ee = torch.arange(E).repeat(n_seq)
    with torch.no_grad():
        lp, val, _ent = T.chunk_eval(net, idx, t0, ee, SEQ, G, X, MASK, U_RB, U_DN, U_DB, DON,
                                    H_INIT, HC_INIT, dev)
    lp_out = np.zeros((TT, E)); val_out = np.zeros((TT, E))
    for c in range(n_seq * E):
        s, e = int(t0[c]), int(ee[c])
        lp_out[s:s + SEQ, e] = lp[c].numpy()
        val_out[s:s + SEQ, e] = val[c].numpy()
    valid = ro.ALIVE > 0
    log_ratio = lp_out[valid] - ro.OLD_LP[valid]
    ratio = np.exp(log_ratio)
    return {"lr_before": lr_before, "lr_after": lr_after,
            "n_optimizer_steps": T.EPOCHS * (n_seq * E // T.MB),
            "adv_raw_std": float(np.std(ro.REW)),  # raw reward spread (diagnostic)
            "pg_loss": round(stats["loss"], 4), "stats_kl_mean": round(stats["kl"], 6),
            "kl_k3": round(float(np.mean((ratio - 1) - log_ratio)), 6),
            "kl_k2_half_mean_sq": round(float(0.5 * np.mean(log_ratio ** 2)), 6),
            "kl_signed_old_minus_new": round(float(np.mean(-log_ratio)), 6),
            "max_abs_logp_diff": round(float(np.max(np.abs(log_ratio))), 6),
            "max_abs_value_diff": round(float(np.max(np.abs(val_out[valid] - ro.VAL[valid]))), 6),
            "per_module": table}


if __name__ == "__main__":
    receipt["headroom_sweep"] = sweep()
    receipt["one_update_microscope"] = microscope()
    p = ROOT / "v2" / "reports" / "microscope_receipt.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt, indent=1))
