"""GATE A: overfit proof on PROVEN-HEADROOM real V1 val episodes.

Episodes (audit_v2_blockers Audit 2 constant-action sweep):
  Clean-A       v35_val_N6_faulty/ep001 Cond A: Fixed-C2 246.82, best const
                rb=0 (drb=-0.20) 188.79 -> headroom 58.02 SLA pts.
  Imperfect-B   v35_val_N6_faulty/ep001 Cond B: Fixed-C2 149.80, best const
                dn_alt_pm1.5 124.79 (rb=0: 138.71) -> headroom 25.02 pts.

Training uses FULL-EPISODE rollouts (T=1312 macros, GAE boot=0 only at the
true terminal). Short T=128 chunks provably learn the wrong direction:
constant rb=+0.8 beats rb=0 by 32 SLA pts at macro 256 but loses by 68 at
terminal (diag_gateA_lag). Production
param split (critic_gru belongs to the critic group; the old harness left
it in NEITHER optimizer group).

PASS (both episodes): deterministic SLA beats Fixed-C2 by >=3.0 pts or
>=10%; median post-update approx_kl in [0.003, 0.035]; median clipfrac in
[0.01, 0.28]; median EV (last 10 updates) > 0.50; 0 NaNs.

Run: python v2/tests/test_ppo_overfit_sanity.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train"):
    sys.path.insert(0, str(ROOT / p))

import train_recurrent_ppo as T  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

TICKS = 6550
E = 8
TT = 1312  # full episode (1310 macros) per rollout: GAE horizon = true terminal
SEQ = 32
UPDATES = 35
EP = ROOT / "data" / "traces" / "v35_val_N6_faulty" / "ep001"
COND_B_KW = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3, telemetry_loss_pct=2,
                 grant_delay_ticks=1, edge_buffer_capacity=2000, coupled_stall=True)


def eval_episode(kw, policy_fn=None, baseline=None):
    env = VecEdgeEnv(n_envs=1, n_max=64, ticks=TICKS)
    env.reset_from_v1_paths([(EP, kw)])
    Ne = env._ub.n_max
    if baseline is not None:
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
            mask = env.node_mask[:, :Ne].astype(np.float32)
            rb, dn, db, h = policy_fn(g, x, mask, h)
            _, _, _, _, done, info = env.step(np.asarray(rb).reshape(-1), np.asarray(dn), np.asarray(db))
            if done.all():
                break
    return float(info["sla_v3"][0])


def _fresh_state(env):
    Ne = env._ub.n_max
    ema = np.zeros((env.E, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(env.E), "tokens": np.zeros(env.E)}
    return ema, prev, np.zeros((env.E, 32))


def train_overfit(kw, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    # V2.1 tightened the log_std bounds (rb [-1.80,-0.55], node [-1.60,-0.45]).
    # The pre-V2.1 harness passed -1.6, which the OLD bounds clamped to the
    # effective exploration floor (-1.45 rb / -1.15 node, std 0.235/0.318).
    # Pass those effective values explicitly so the gate remains like-for-like.
    net = T.PPONet("full", init_gain=0.05, log_std_rb=-1.45, log_std_node=-1.15)
    crit_ids = {id(p) for n, p in net.named_parameters() if n.startswith("actor.critic")}
    T.ACTOR_PARAMS = [p for p in net.parameters() if id(p) not in crit_ids]
    T.CRITIC_PARAMS = [p for p in net.parameters() if id(p) in crit_ids]
    opt = torch.optim.Adam([{"params": T.ACTOR_PARAMS, "lr": 1e-3},
                            {"params": T.CRITIC_PARAMS, "lr": 2e-3}], eps=1e-5)
    pop = T.PopArt()
    env = VecEdgeEnv(n_envs=E, n_max=64, ticks=TICKS)
    env.reset_from_v1_paths([(EP, kw)] * E)
    ema, prev, h = _fresh_state(env)
    traj = []
    T.EPOCHS, T.MB = 4, 8
    for it in range(UPDATES):
        net.eval()
        ro, h = T.collect_rollout(net, env, None, 2, TT, E, ema, prev, h)
        net.train()
        st = T.update(net, opt, pop, ro, SEQ, 0.005 - 0.0045 * (it / UPDATES), it / UPDATES, device="cpu")
        traj.append({k: float(st[k]) for k in ("kl", "clipfrac", "ev_A", "ev_B", "grad_actor", "grad_critic")})
        if (it + 1) % 10 == 0:
            print(f"[gateA] update {it+1}/{UPDATES} kl={st['kl']:.5f} clipfrac={st['clipfrac']:.3f} "
                  f"ev_A={st['ev_A']:.3f} ev_B={st['ev_B']:.3f}", flush=True)
        if env.tick >= TICKS or bool(env.done_flag.all()):
            env.reset_from_v1_paths([(EP, kw)] * E)
            ema, prev, h = _fresh_state(env)
    return net, traj


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    out = {}
    ok_all = True
    for name, kw, seed, ev_key in (("clean_A", {}, 21, "ev_A"), ("imperfect_B", COND_B_KW, 22, "ev_B")):
        if only and name != only:
            continue
        fixed = eval_episode(kw, baseline="fixed_c2")
        net, traj = train_overfit(kw, seed)
        pol = T.eval_val_v2.TorchMeanPolicy(net.actor)
        v2 = eval_episode(kw, policy_fn=pol)
        drop = fixed - v2
        kls = np.array([r["kl"] for r in traj])
        cfs = np.array([r["clipfrac"] for r in traj])
        evs = np.array([r[ev_key] for r in traj])
        med_kl = float(np.median(kls))
        med_cf = float(np.median(cfs))
        med_ev_tail = float(np.median(evs[-10:]))
        n_nan = int(sum(0 if np.isfinite(r["kl"]) and np.isfinite(r["clipfrac"]) else 1 for r in traj))
        ok = (drop >= 3.0 or v2 <= 0.90 * fixed) and (0.003 <= med_kl <= 0.035) \
            and (0.01 <= med_cf <= 0.28) and med_ev_tail > 0.50 and n_nan == 0 and np.isfinite(v2)
        out[name] = {"episode": "v35_val_N6_faulty/ep001", "fixed_c2_sla": round(fixed, 4),
                     "v2_sla": round(v2, 4), "sla_drop": round(drop, 4),
                     "drop_pct": round(100.0 * drop / max(fixed, 1e-9), 2),
                     "median_kl_post": round(med_kl, 6), "median_clipfrac_post": round(med_cf, 4),
                     "median_ev_last10": round(med_ev_tail, 4), "n_nan_updates": n_nan,
                     "last_kl": round(float(kls[-1]), 6), "last_clipfrac": round(float(cfs[-1]), 4),
                     "pass": bool(ok)}
        print(f"[gateA] {name}: {out[name]}", flush=True)
        ok_all = ok_all and ok
    p = ROOT / "v2" / "reports" / "ppo_overfit_gate_receipt.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    if only and p.exists():
        prev = json.loads(p.read_text())
        prev.update(out)
        out = prev
        ok_all = bool(out.get("clean_A", {}).get("pass")) and bool(out.get("imperfect_B", {}).get("pass"))
    out["status"] = "PASS" if ok_all else "FAIL"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if not ok_all:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
