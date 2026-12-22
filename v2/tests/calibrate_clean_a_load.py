"""Calibrate Clean-A offered-load scaling: for scale factors x1..x10 applied to
condB==0 arrivals (new+back), report Fixed-C2 SLA_v3 quantiles (Stage-2, 2000t)
and the corresponding offered packets/tick. One-shot, not part of training."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen"):
    sys.path.insert(0, str(ROOT / p))

from procedural_gen import ProceduralEnvGen  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

gen = ProceduralEnvGen(n_max=48, ticks=2000)
rng = np.random.default_rng(777)
batches = []
n_a = 0
while n_a < 48:
    b = gen.generate(stage=2, n_envs=16, seed=int(rng.integers(0, 1 << 30)))
    batches.append(b)
    n_a += int(np.sum(b["condB"] == 0))
print(f"generated {len(batches)} batches, Clean-A envs={n_a}", flush=True)

for scale in (1, 3, 5, 7, 10):
    slas, offered = [], []
    for b in batches:
        bb = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in b.items()}
        mA = bb["condB"] == 0
        if scale != 1:
            bb["arrivals_new"] = bb["arrivals_new"].copy()
            bb["arrivals_back"] = bb["arrivals_back"].copy()
            bb["arrivals_new"][mA] = np.rint(bb["arrivals_new"][mA] * scale).astype(np.int32)
            bb["arrivals_back"][mA] = np.rint(bb["arrivals_back"][mA] * scale).astype(np.int32)
        for e in np.flatnonzero(mA):
            offered.append(float(bb["arrivals_new"][e].sum() + bb["arrivals_back"][e].sum()) / 2000.0)
        env = VecEdgeEnv(16, n_max=48, ticks=2000)
        env.reset_from_episode_arrays(bb)
        info = None
        for _ in range(405):
            _, _, _, _, done, info = env.step_baseline("fixed_c2")
            if done.all():
                break
        slas.extend(float(info["sla_v3"][e]) for e in np.flatnonzero(mA))
    slas = np.array(slas); offered = np.array(offered)
    qs = [round(float(np.percentile(slas, q)), 3) for q in (0, 25, 50, 75, 100)]
    print(f"scale=x{scale}: offered/tick med={np.median(offered):.1f} SLA min/p25/med/p75/max={qs} "
          f"pct>=10={100*np.mean(slas>=10):.1f}", flush=True)
