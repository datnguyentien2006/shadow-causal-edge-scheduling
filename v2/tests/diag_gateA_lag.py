"""Lag profile of constant rb on faulty ep001 CondA + det actions after 10 upd."""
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
TICKS = 6550

# (a) constant-action SLA trajectories: sla_t at macro buckets
env = VecEdgeEnv(3, n_max=64, ticks=TICKS)
env.reset_from_v1_paths([(EP, {})] * 3)
rb = np.array([-0.20, 0.0, 0.60])
dn = np.zeros((3, env._ub.n_max)); db = np.zeros_like(dn)
buckets = [0, 32, 64, 128, 256, 512, 768, 1024, 1310]
traj = []
for step in range(TICKS // 5 + 5):
    _, _, _, _, done, info = env.step(rb, dn, db)
    if step + 1 in buckets:
        traj.append((step + 1, [round(float(x), 2) for x in info["sla_v3"]]))
    if done.all():
        break
print("macro: sla_t [drb=-0.2(rb0), drb=0(Fixed), drb=+0.6(rb0.8)]", flush=True)
for b, row in traj:
    print(f"  macro {b}: {row}", flush=True)
print(f"pillars@final rb0: fresh={info['pillar_fresh'][0]:.2f} back={info['pillar_back'][0]:.2f} "
      f"plr_off={info['pillar_plr_off'][0]:.2f} plr_on={info['pillar_plr_on'][0]:.2f} undel={info['pillar_undel'][0]:.2f}", flush=True)
print(f"pillars@final Fixed: fresh={info['pillar_fresh'][1]:.2f} back={info['pillar_back'][1]:.2f} "
      f"plr_off={info['pillar_plr_off'][1]:.2f} plr_on={info['pillar_plr_on'][1]:.2f} undel={info['pillar_undel'][1]:.2f}", flush=True)
print(f"pillars@final rb.8: fresh={info['pillar_fresh'][2]:.2f} back={info['pillar_back'][2]:.2f} "
      f"plr_off={info['pillar_plr_off'][2]:.2f} plr_on={info['pillar_plr_on'][2]:.2f} undel={info['pillar_undel'][2]:.2f}", flush=True)

# (b) 10 updates, then deterministic action stats on a fresh full-episode rollout
torch.manual_seed(21); np.random.seed(21)
net = T.PPONet("full", init_gain=0.05, log_std_rb=-1.2, log_std_node=-1.1)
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
T.gae.__defaults__ = (0.999, 0.95)
ro = None
for it in range(10):
    net.eval()
    ro, h = T.collect_rollout(net, env, None, 2, 128, 8, ema, prev, h)
    net.train()
    st = T.update(net, opt, pop, ro, 32, 0.005, it / 40, device="cpu")
    print(f"upd {it}: kl={st['kl']:.5f} cf={st['clipfrac']:.3f} evA={st['ev_A']:.3f} "
          f"g_actor={st['grad_actor']:.3f} g_critic={st['grad_critic']:.3f}", flush=True)

# deterministic forward over last rollout obs
net.eval()
hh = torch.zeros(8, 32); hc = torch.zeros(8, 32)
drbs, dns, dbs = [], [], []
with torch.no_grad():
    for t in range(ro.T):
        dp = torch.from_numpy(ro.DON[t - 1] if t > 0 else np.zeros(8, np.float32))
        hh = hh * (1 - dp).unsqueeze(-1); hc = hc * (1 - dp).unsqueeze(-1)
        out = net.actor(torch.from_numpy(ro.G[t]), torch.from_numpy(ro.X[t]),
                        torch.from_numpy(ro.MASK[t]), hh, hc)
        hh, hc = out["h"], out["hc"]
        drbs.append(out["delta_rb"].numpy().copy())
        dns.append(out["delta_n"].numpy().copy()); dbs.append(out["delta_b"].numpy().copy())
drb = np.asarray(drbs)
print(f"DET after10upd on rollout obs: delta_rb mean={drb.mean():.4f} min={drb.min():.4f} max={drb.max():.4f} "
      f"mean_rb={0.2+drb.mean():.4f}", flush=True)
print(f"  delta_rb by t-bucket means: "
      f"t0-31={drb[:32].mean():.4f} t32-63={drb[32:64].mean():.4f} t64-95={drb[64:96].mean():.4f} t96-127={drb[96:].mean():.4f}", flush=True)
dn = np.asarray(dns); db = np.asarray(dbs)
print(f"  delta_n mean_abs(active)={np.abs(dn[ro.MASK>0]).mean():.4f} range=[{dn.min():.3f},{dn.max():.3f}] "
      f"delta_b mean_abs={np.abs(db[ro.MASK>0]).mean():.4f} range=[{db.min():.3f},{db.max():.3f}]", flush=True)
print(f"  head_rb weight norm={float(net.actor.head_rb.weight.norm()):.4f} bias={float(net.actor.head_rb.bias):.4f} "
      f"W2 norm={float(net.actor.node_mlp[2].weight.norm()):.4f}", flush=True)
