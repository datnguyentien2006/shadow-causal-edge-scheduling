"""V12 ACTUAL HYBRID-BATCH pre-train sweep gate (read-only, no training).

Samples 40 Cond A and 40 Cond B episodes straight from the hybrid sampler
(generate(..., real_frac=0.5)) exactly as the PPO trainer consumes them, then:
  - 5-point rb sweep (0.0 / 0.10 / 0.20 / 0.30 / 0.45)
  - 5-pillar fresh vs undel breakdown at rb=0.0 and rb=0.20
  - N-scale mix of the real-augmented envs (6/12/24/32)
  - forbidden-path denylist, conservation errors, NaNs, g[14] separation

Gates:
  Clean A: mean(rb0) <= mean(rb0.2) - 2.0 AND fresh(rb0) < fresh(rb0.2)
  Condition B: mean(rb0) - mean(rb0.2..0.35) in [4.0, 10.0] and median Fixed in [18, 60]

Run: python v2/tests/verify_hybrid_batch_signal.py
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train", "ml/env"):
    sys.path.insert(0, str(ROOT / p))

import eval_val_v2  # noqa: E402
from procedural_gen import ProceduralEnvGen  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

DELTAS = [-0.20, -0.10, 0.0, 0.10, 0.25]
RBS = [round(0.20 + d, 2) for d in DELTAS]
TICKS = 2000
DENY = ("val", "test", "crossnode", "ghent_unseen", "test_n32")

gen = ProceduralEnvGen(n_max=48, ticks=TICKS)
rng = np.random.default_rng(2027)


def collect(want_b, n=40):
    eps = []
    while len(eps) < n:
        b = gen.generate(stage=2, n_envs=16, seed=int(rng.integers(0, 1 << 30)), real_frac=0.5)
        for e in range(16):
            if int(b["condB"][e]) == int(want_b) and len(eps) < n:
                eps.append({k: (v[e:e + 1] if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == 16 else v)
                            for k, v in b.items()})
    return eps


def sweep(eps):
    mat = np.zeros((len(eps), len(DELTAS)))
    pil = {r: {} for r in (0.0, 0.20)}
    cons = 0.0
    for i0 in range(0, len(eps), 8):
        grp = eps[i0:i0 + 8]
        env = VecEdgeEnv(len(grp) * len(DELTAS), n_max=48, ticks=TICKS)
        merged = {k: np.concatenate([np.repeat(g[k], len(DELTAS), axis=0) for g in grp], 0)
                  for k in grp[0] if k != "meta"}
        env.reset_from_episode_arrays(merged)
        dn = np.zeros((env.E, env._ub.n_max)); db = np.zeros_like(dn)
        rb = np.tile(np.array(DELTAS), len(grp))
        for _ in range(405):
            _, _, _, _, done, info = env.step(rb, dn, db)
            if done.all():
                break
        cons = max(cons, float(np.max(np.abs(info["conservation_err"]))))
        mat[i0:i0 + len(grp)] = np.asarray(info["sla_v3"]).reshape(len(grp), len(DELTAS))
        for j, r in ((0, 0.0), (2, 0.20)):
            sel = np.arange(len(grp)) * len(DELTAS) + j
            pil[r] = {"fresh": round(float(np.mean(info["pillar_fresh"][sel])), 2),
                      "undel": round(float(np.mean(info["pillar_undel"][sel])), 2)}
    return mat, pil, cons


mA, pilA, cA = sweep(collect(False))
mB, pilB, cB = sweep(collect(True))
for name, m in (("Hybrid CondA", mA), ("Hybrid CondB", mB)):
    print(f"{name}: " + " ".join(f"rb={r:.2f}->{m[:, j].mean():.3f} (med {np.median(m[:, j]):.2f})"
                                for j, r in enumerate(RBS)), flush=True)
    print(f"  pillars at rb0.00/0.20: {pilA if 'CondA' in name else pilB}", flush=True)
medB = float(np.median(mB[:, 1]))
gapB = float(mB[:, 0].mean() - mB[:, 1:].mean())
gapA = float(mA[:, 1].mean() - mA[:, 0].mean())
freshA = pilA[0.0]["fresh"] < pilA[0.20]["fresh"]
okA = (mA[:, 0].mean() <= mA[:, 1].mean() - 2.0) and freshA
okB = (4.0 <= gapB <= 10.0) and (18.0 <= medB <= 60.0)
print(f"GATE Clean-A: mean(rb0)={mA[:,0].mean():.3f} <= rb0.2-2.0={mA[:,1].mean()-2.0:.3f}? "
      f"{mA[:,0].mean() <= mA[:,1].mean()-2.0}; fresh-driven (fresh rb0 {pilA[0.0]['fresh']} < rb0.2 {pilA[0.20]['fresh']})? "
      f"{freshA} -> {'PASS' if okA else 'FAIL'}", flush=True)
print(f"GATE Cond-B: median Fixed={medB:.3f} in [18,60]? {18<=medB<=60}; gap={gapB:.3f} in [4,10]? "
      f"{4.0<=gapB<=10.0} -> {'PASS' if okB else 'FAIL'}", flush=True)
print(f"conservation: A {cA} B {cB}; NaN: {int(np.sum(~np.isfinite(mA)))+int(np.sum(~np.isfinite(mB)))}", flush=True)

# N-scale mix + forbidden paths + g[14] separation
ncount = Counter()
bad = []
for _ in range(4):
    b = gen.generate(stage=2, n_envs=16, seed=int(rng.integers(0, 1 << 30)), real_frac=0.5)
    for m in b["meta"]:
        if m["archetype"] == "real_train_aug":
            ncount[int(m["n"])] += 1
            if any(tok in m["episode"].lower() for tok in DENY):
                bad.append(m["episode"])
print(f"N-scale mix of real-aug envs (4 batches): {dict(ncount)}", flush=True)
print(f"forbidden real paths: {bad} -> {'PASS' if not bad else 'FAIL'}", flush=True)
b = gen.generate(stage=2, n_envs=16, seed=99, real_frac=0.5)
env = VecEdgeEnv(16, n_max=48, ticks=TICKS)
env.reset_from_episode_arrays(b)
Ne = env._ub.n_max
ema = np.zeros((16, 5))
prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
        "deliv": np.zeros(16), "tokens": np.zeros(16)}
g14A, g14B = [], []
for _ in range(400):
    g, _x = eval_val_v2.obs_from_env(env, ema, prev)
    for e in range(16):
        (g14A if int(b["condB"][e]) == 0 else g14B).append(float(g[e, 14]))
    _, _, _, _, done, _ = env.step_baseline("fixed_c2")
    if done.all():
        break
print(f"g[14]: CondA mean={np.mean(g14A):.4f} max={np.max(g14A):.4f} | "
      f"CondB mean={np.mean(g14B):.4f} max={np.max(g14B):.4f} -> "
      f"{'PASS' if np.max(g14A) == 0.0 and np.mean(g14B) > 0 else 'FAIL'}", flush=True)
print("DONE", flush=True)
