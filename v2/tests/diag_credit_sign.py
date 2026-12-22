"""Credit-sign diagnostic: per-phase correlation between sampled u_rb and
GAE advantage (production formula) on one full-episode rollout, plus
copy-level mean-rb vs terminal SLA. Expected from lag sweep: rb↑ better
at macros 128-512 (positive corr), worse after ~640 (negative corr)."""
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
term = [round(float(env._ub.metrics(e)["slaV3"]), 2) for e in range(8)]
print(f"copy terminal SLA (stochastic rollouts): {term}", flush=True)
print(f"copy mean sampled rb_env: {[round(float(0.2+np.clip(ro.U_RB[:,e],-0.2,0.65).mean()),3) for e in range(8)]}", flush=True)

pop = T.PopArt()  # identity denorm at rollout 0
vals_real = ro.VAL.astype(np.float64).copy()
boot = ro.NEXT_VAL.astype(np.float64)
adv, ret = T.gae(ro.REW.astype(np.float64), vals_real, ro.DON.astype(np.float64), ro.ALIVE,
                 gamma=0.999, lam=0.99, boot=boot)
advd = adv.copy()
for t in range(ro.T):
    advd[t] -= advd[t].mean()
valid = ro.ALIVE > 0
print(f"raw adv std={adv.std():.3f} demeaned std={advd.std():.3f} ret mean/std={ret.mean():.2f}/{ret.std():.2f}", flush=True)
buckets = [(0, 128), (128, 256), (256, 384), (384, 512), (512, 768), (768, 1024), (1024, 1312)]
for a, b in buckets:
    u = ro.U_RB[a:b][valid[a:b]]
    ad = advd[a:b][valid[a:b]]
    if u.size < 16 or u.std() < 1e-9:
        print(f"t{a}-{b}: n={u.size} (degenerate)", flush=True)
        continue
    c = float(np.corrcoef(u, ad)[0, 1])
    # tercile contrast
    q = np.quantile(u, [1/3, 2/3])
    lo = ad[u <= q[0]].mean(); hi = ad[u >= q[1]].mean()
    print(f"t{a}-{b}: corr(u_rb, adv_demeaned)={c:+.4f}  adv_bottom_tercile={lo:+.4f} adv_top_tercile={hi:+.4f}", flush=True)
# also without demeaning (raw GAE adv)
for a, b in buckets:
    u = ro.U_RB[a:b][valid[a:b]]; ad = adv[a:b][valid[a:b]]
    if u.size >= 16 and u.std() > 1e-9:
        print(f"raw t{a}-{b}: corr={float(np.corrcoef(u, ad)[0,1]):+.4f}", flush=True)
