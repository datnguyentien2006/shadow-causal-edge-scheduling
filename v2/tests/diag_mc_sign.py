"""MC credit-sign check: corr(u_rb, G_t - per-t mean G) per phase bucket,
for gamma=1.0 and gamma=0.999, on one full-episode stochastic rollout.
Also bucket-wise pillar decomposition of constant rb0 vs rb.8 trajectories
is in diag_gateA_lag; here we just need the sign of the exact objective."""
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
torch.manual_seed(21); np.random.seed(21)
net = T.PPONet("full", init_gain=0.05, log_std_rb=-1.2, log_std_node=-1.1)
env = VecEdgeEnv(8, n_max=64, ticks=6550)
env.reset_from_v1_paths([(EP, {})] * 8)
Ne = env._ub.n_max
ema = np.zeros((8, 5))
prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
        "deliv": np.zeros(8), "tokens": np.zeros(8)}
net.eval()
ro, _h = T.collect_rollout(net, env, None, 2, 1312, 8, ema, prev, np.zeros((8, 32)))

def mc_returns(gamma):
    T_, E = ro.REW.shape
    G = np.zeros_like(ro.REW, dtype=np.float64)
    run = np.zeros(E)
    for t in reversed(range(T_)):
        run = ro.REW[t].astype(np.float64) + gamma * run * (1.0 - ro.DON[t])
        G[t] = run
    return G

valid = ro.ALIVE > 0
buckets = [(0, 128), (128, 256), (256, 512), (512, 768), (768, 1024), (1024, 1312)]
for gamma in (1.0, 0.999):
    G = mc_returns(gamma)
    Gd = G - G.mean(axis=1, keepdims=True)
    print(f"--- gamma={gamma}: G_t cross-copy std at t512={G[512].std():.3f} t1024={G[1024].std():.3f}", flush=True)
    for a, b in buckets:
        u = ro.U_RB[a:b][valid[a:b]]; ad = Gd[a:b][valid[a:b]]
        if u.size >= 16 and u.std() > 1e-9:
            c = float(np.corrcoef(u, ad)[0, 1])
            q = np.quantile(u, [1/3, 2/3])
            print(f"  t{a}-{b}: corr={c:+.4f} adv_bot={ad[u<=q[0]].mean():+.4f} adv_top={ad[u>=q[1]].mean():+.4f}", flush=True)
# node-action signal: corr(mean delta_n sampled per (t,e), Gd) - informational
G = mc_returns(1.0); Gd = G - G.mean(axis=1, keepdims=True)
udn = np.where(ro.MASK > 0, ro.U_DN, 0.0).sum(2) / np.maximum(ro.MASK.sum(2), 1)
for a, b in buckets:
    u = udn[a:b][valid[a:b]]; ad = Gd[a:b][valid[a:b]]
    if u.size >= 16 and u.std() > 1e-9:
        print(f"  dnmean t{a}-{b}: corr={float(np.corrcoef(u, ad)[0,1]):+.4f}", flush=True)
