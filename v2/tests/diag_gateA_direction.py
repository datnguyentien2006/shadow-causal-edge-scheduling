"""Diagnostic: why does Gate-A PPO move rb the wrong way on faulty ep001 CondA?
Variants (30 updates each): (1) lam=0.95 detach=off [Gate-A replicate],
(2) lam=0.99 detach=off, (3) lam=0.99 detach=on (critic pooling detached
from actor trunk). Reports deterministic SLA + mean delta_rb every 10 updates.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train"):
    sys.path.insert(0, str(ROOT / p))

import train_recurrent_ppo as T  # noqa: E402
from shadownet_v2 import ShadowNetV2ActorCritic  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

EP = ROOT / "data" / "traces" / "v35_val_N6_faulty" / "ep001"
TICKS = 6550


class DetachCriticNet(ShadowNetV2ActorCritic):
    """Critic pooling uses detached xz: value loss cannot train actor trunk."""

    def forward(self, g, x_local, node_mask, h_prev, hc_prev=None):
        import torch as _t
        h = self.gru(g, h_prev)
        hc = self.critic_gru(g, hc_prev if hc_prev is not None else _t.zeros_like(h_prev))
        delta_rb = 0.65 * _t.tanh(self.head_rb(h))
        rb = _t.clamp(0.20 + delta_rb, 0.0, 0.85)
        z_ctx = _t.tanh(self.head_ctx(h))
        B, N, _ = x_local.shape
        xz = _t.cat([x_local, z_ctx.unsqueeze(1).expand(B, N, 12)], dim=2)
        raw = self.node_mlp(xz)
        delta = 2.0 * _t.tanh(raw)
        mask = node_mask.unsqueeze(-1)
        delta_n = delta[..., 0] * mask.squeeze(-1)
        delta_b = delta[..., 1] * mask.squeeze(-1)
        xzd = xz.detach()
        denom = mask.sum(dim=1).clamp(min=1.0)
        mean_pool = (xzd * mask).sum(dim=1) / denom
        max_pool = (xzd + (mask - 1.0) * 1e9).max(dim=1).values
        value = self.critic(_t.cat([hc, mean_pool, max_pool], dim=1))
        return {"h": h, "hc": hc, "delta_rb": delta_rb.squeeze(-1), "rb": rb.squeeze(-1),
                "z_ctx": z_ctx, "delta_n": delta_n, "delta_b": delta_b, "value": value.squeeze(-1)}


def eval_sla(policy_fn=None, baseline=None):
    env = VecEdgeEnv(1, n_max=64, ticks=TICKS)
    env.reset_from_v1_paths([(EP, {})])
    Ne = env._ub.n_max
    if baseline:
        for _ in range(TICKS // 5 + 5):
            _, _, _, _, done, info = env.step_baseline(baseline)
            if done.all():
                break
    else:
        ema = np.zeros((1, 5))
        prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
                "deliv": np.zeros(1), "tokens": np.zeros(1)}
        h = np.zeros((1, 32))
        for _ in range(TICKS // 5 + 5):
            g, x = T.eval_val_v2.obs_from_env(env, ema, prev)
            rb, dn, db, h = policy_fn(g, x, env.node_mask[:, :Ne].astype(np.float32), h)
            _, _, _, _, done, info = env.step(np.asarray(rb).reshape(-1), np.asarray(dn), np.asarray(db))
            if done.all():
                break
    return float(info["sla_v3"][0])


def run_variant(name, lam, detach, updates=30):
    print(f"=== VARIANT {name} lam={lam} detach={detach} ===", flush=True)
    T.gae.__defaults__ = (0.999, lam)
    torch.manual_seed(21); np.random.seed(21)
    net = T.PPONet("full", init_gain=0.05, log_std_rb=-1.2, log_std_node=-1.1)
    if detach:
        sub = DetachCriticNet(init_gain=0.05)
        sub.load_state_dict(net.actor.state_dict())
        net.actor = sub
    crit_ids = {id(p) for n, p in net.named_parameters() if n.startswith("actor.critic")}
    T.ACTOR_PARAMS = [p for p in net.parameters() if id(p) not in crit_ids]
    T.CRITIC_PARAMS = [p for p in net.parameters() if id(p) in crit_ids]
    opt = torch.optim.Adam([{"params": T.ACTOR_PARAMS, "lr": 1e-3},
                            {"params": T.CRITIC_PARAMS, "lr": 2e-3}], eps=1e-5)
    pop = T.PopArt()
    env = VecEdgeEnv(8, n_max=64, ticks=TICKS)
    env.reset_from_v1_paths([(EP, {})] * 8)
    Ne = env._ub.n_max
    ema = np.zeros((8, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(8), "tokens": np.zeros(8)}
    h = np.zeros((8, 32))
    T.EPOCHS, T.MB = 4, 4
    curve = []
    for it in range(updates + 1):
        if it in (0, 10, 20, 30):
            sla = eval_sla(policy_fn=T.eval_val_v2.TorchMeanPolicy(net.actor))
            curve.append((it, round(sla, 3)))
            print(f"[{name}] after {it} updates detSLA={sla:.3f}", flush=True)
        if it == updates:
            break
        net.eval()
        ro, h = T.collect_rollout(net, env, None, 2, 128, 8, ema, prev, h)
        if it == 0:
            print(f"[{name}] rollout0 REW(incr) mean_t0={ro.REW[0].mean():.4f} "
                  f"mean_t127={ro.REW[-1].mean():.4f} std_t127={ro.REW[-1].std():.4f}", flush=True)
        net.train()
        st = T.update(net, opt, pop, ro, 32, 0.005 - 0.0045 * it / updates, it / updates, device="cpu")
        if env.tick >= TICKS or bool(env.done_flag.all()):
            env.reset_from_v1_paths([(EP, {})] * 8)
            ema = np.zeros((8, 5))
            prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
                    "deliv": np.zeros(8), "tokens": np.zeros(8)}
            h = np.zeros((8, 32))
    print(f"[{name}] curve={curve}", flush=True)
    return curve


if __name__ == "__main__":
    print(f"Fixed-C2 CondA SLA={eval_sla(baseline='fixed_c2'):.4f}", flush=True)
    run_variant("lam95_nodetach", 0.95, False)
    run_variant("lam99_nodetach", 0.99, False)
    run_variant("lam99_detach", 0.99, True)
