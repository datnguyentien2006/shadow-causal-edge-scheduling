"""Per-node credit assignment micro-sanity (V2.1 Pillar 3).

Fast controlled asymmetric overload: N=6, E=4, two fixed overloaded nodes get
3x fresh burst pressure while the other four stay healthy. Zero-init V2.1 net,
25 short PPO updates through the real train_recurrent_ppo machinery (T=32,
seq_len=32 - PPO chunks must start on multiples of 32 because Rollout.H_INIT is
saved every 32 steps and sized (T//32)*E), then:

  (1) SLA improves (drops) clearly vs the step-0 policy on the same scenario,
  (2) the per-node head separates the two groups by >= 0.08 in the direction
      that the environment itself rewards.

Direction (measured, not assumed): the code-8 allocator already over-serves
congested edges through its (1 + 4*age_n) + 40*occ^4 base weight, so the
SLA-beneficial residual is to pull fresh tokens AWAY from the overloaded nodes
and toward the healthy ones. `_probe_sla` re-measures this on the same batch
with a hand-coded dn pattern: forcing dn toward the overloaded nodes is WORSE
than the opposite (asserted below), and the learned per-node head must agree
with the better direction.

Run: python v2/tests/test_per_node_credit_sanity.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train"):
    sys.path.insert(0, str(ROOT / p))

import train_recurrent_ppo as T  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402
from rb_base import rb_base_np  # noqa: E402

N = 6
E = 4
TICKS = 800
TT = 32       # rollout macros
SEQ = 32      # PPO chunk length: MUST be a multiple of 32 (H_INIT stride)
UPDATES = 25
HEAVY = (0, 1)
HEALTHY = [i for i in range(N) if i not in HEAVY]
CAP = 18.0    # shared token budget: total fresh demand sits above it on purpose


def build_batch(seed=3):
    """Asymmetric overload: nodes HEAVY get 3x fresh burst pressure, others don't."""
    rng = np.random.default_rng(seed)
    arr = np.zeros((E, N, TICKS), dtype=np.int32)
    ab = np.zeros((E, N, TICKS), dtype=np.int32)
    for e in range(E):
        for i in range(N):
            arr[e, i] = rng.poisson(2.0, TICKS).astype(np.int32)
            ab[e, i] = rng.poisson(0.5, TICKS).astype(np.int32)
        for i in HEAVY:
            arr[e, i] = rng.poisson(6.0, TICKS).astype(np.int32)
    return {"arrivals_new": arr, "arrivals_back": ab,
            "capacity": np.full((E, TICKS), CAP, dtype=np.float32),
            "outages": np.ones((E, N, TICKS), dtype=np.int8),
            "b_cap": np.full(E, 100, dtype=np.int32),
            "active_n": np.full(E, N, dtype=np.int32),
            "condB": np.zeros(E, dtype=np.int8),
            "delay_ticks": np.zeros(E, dtype=np.int32),
            "loss_pct": np.zeros(E, dtype=np.int32)}


def fresh(env):
    Ne = env._ub.n_max
    ema = np.zeros((env.E, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(env.E), "tokens": np.zeros(env.E)}
    return ema, prev, np.zeros((env.E, 32))


def eval_sla(net, batch):
    """Deterministic (mean-action) full-episode SLA of the current policy."""
    env = VecEdgeEnv(n_envs=E, n_max=48, ticks=TICKS)
    env.reset_from_episode_arrays(batch)
    ema, prev, h = fresh(env)
    Ne = env._ub.n_max
    for _ in range(TICKS // 5 + 5):
        g, x = T.eval_val_v2.obs_from_env(env, ema, prev)
        with torch.no_grad():
            out = net(torch.from_numpy(g.astype(np.float32)),
                      torch.from_numpy(x.astype(np.float32)),
                      torch.from_numpy(env.node_mask[:, :Ne].astype(np.float32)),
                      torch.from_numpy(h.astype(np.float32)))
        rb = np.clip(out["rb"].numpy().reshape(-1), 0.0, 0.45) - 0.20
        _, _, _, _, done, info = env.step(rb, out["delta_n"].numpy(), out["delta_b"].numpy())
        h = out["h"].numpy()
        if done.all():
            break
    return float(np.mean(info["sla_v3"]))


def _probe_sla(batch, toward_overloaded):
    """Full-episode SLA with a hand-coded dn pattern (Rule-Proactive-Queue rb).

    toward_overloaded=True: dn=+1 on HEAVY, -1 on healthy (push service to the
    congested nodes). False: the opposite. Isolates the dn direction from the
    learned policy.
    """
    env = VecEdgeEnv(n_envs=E, n_max=48, ticks=TICKS)
    env.reset_from_episode_arrays(batch)
    ema, prev, _h = fresh(env)
    Ne = env._ub.n_max
    sgn = 1.0 if toward_overloaded else -1.0
    dn = np.ones((E, N))
    dn[:, HEAVY] = sgn
    dn[:, HEALTHY] = -sgn
    for _ in range(TICKS // 5 + 5):
        g, x = T.eval_val_v2.obs_from_env(env, ema, prev)
        mask = env.node_mask[:, :Ne].astype(np.float64)
        rb = rb_base_np(g, x, mask) - 0.20
        _, _, _, _, done, info = env.step(rb, dn, np.zeros((E, N)))
        if done.all():
            break
    return float(np.mean(info["sla_v3"]))


def mean_dn(net, batch):
    """Deterministic mean delta_n per node (replayed over one final rollout)."""
    env = VecEdgeEnv(n_envs=E, n_max=48, ticks=TICKS)
    env.reset_from_episode_arrays(batch)
    ema, prev, h = fresh(env)
    net.eval()
    ro, _h = T.collect_rollout(net, env, None, 2, TT, E, ema, prev, h)
    G = torch.from_numpy(ro.G)
    X = torch.from_numpy(ro.X)
    M = torch.from_numpy(ro.MASK)
    hh = torch.zeros(E, 32)
    acc = np.zeros((E, N))
    with torch.no_grad():
        for t in range(TT):
            dp = torch.from_numpy(ro.DON[t - 1]) if t > 0 else torch.zeros(E)
            hh = hh * (1.0 - dp).unsqueeze(-1)
            out = net(G[t], X[t], M[t], hh)
            hh = out["h"]
            acc += out["delta_n"].numpy()
    dn = acc / TT
    return float(dn[:, HEAVY].mean()), float(dn[:, HEALTHY].mean()), dn.mean(0)


def main():
    torch.manual_seed(11)
    np.random.seed(11)
    batch = build_batch()
    net = T.PPONet("full", init_gain=0.0, log_std_rb=-1.6, log_std_node=-1.6)
    crit_ids = {id(p) for nm, p in net.named_parameters() if nm.startswith("actor.critic")}
    T.ACTOR_PARAMS = [p for p in net.parameters() if id(p) not in crit_ids]
    T.CRITIC_PARAMS = [p for p in net.parameters() if id(p) in crit_ids]
    opt = torch.optim.Adam([{"params": T.ACTOR_PARAMS, "lr": 1e-3},
                           {"params": T.CRITIC_PARAMS, "lr": 2e-3}], eps=1e-5)
    pop = T.PopArt()
    T.LR0, T.LR_MIN = 1e-2, 1e-3
    T.EPOCHS, T.MB = 4, 4
    env = VecEdgeEnv(n_envs=E, n_max=48, ticks=TICKS)
    env.reset_from_episode_arrays(batch)
    ema, prev, h = fresh(env)
    sla_before = eval_sla(net, batch)
    for it in range(UPDATES):
        net.eval()
        ro, h = T.collect_rollout(net, env, None, 2, TT, E, ema, prev, h)
        net.train()
        st = T.update(net, opt, pop, ro, SEQ, 0.0, it / UPDATES, device="cpu")
        if (it + 1) % 5 == 0:
            print(f"[credit] update {it+1}/{UPDATES} kl_node={st['kl_node']:.5f} "
                  f"ev_node={st['ev_node']:+.3f}", flush=True)
        if env.tick >= TICKS or bool(env.done_flag.all()):
            env.reset_from_episode_arrays(batch)
            ema, prev, h = fresh(env)
    sla_after = eval_sla(net, batch)
    over, healthy, dn = mean_dn(net, batch)
    delta = over - healthy
    probe_toward = _probe_sla(batch, toward_overloaded=True)
    probe_away = _probe_sla(batch, toward_overloaded=False)
    print(f"SLA before={sla_before:.4f} after={sla_after:.4f} drop={sla_before - sla_after:.4f}")
    print(f"mean_dn_overloaded={over:.4f} mean_dn_healthy={healthy:.4f} delta={delta:.4f}")
    print(f"dn per node={np.round(dn, 4).tolist()}")
    print(f"probe SLA dn->overloaded={probe_toward:.4f} dn->healthy={probe_away:.4f}")
    assert sla_after < sla_before * 0.97, (sla_before, sla_after)
    # The better hand-coded direction must be "away from the overloaded nodes":
    # the base allocator already prioritizes congested edges, so the residual's
    # job is rebalancing. This verifies the direction instead of assuming it.
    assert probe_away < probe_toward, (probe_away, probe_toward)
    assert delta <= -0.08, delta
    print("PASS test_per_node_credit_sanity")


if __name__ == "__main__":
    main()
