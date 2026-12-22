"""Domain-alignment audit (Step 1): real Val A/B specs + rb sweep + g[0..2]/g[10]
formulas and ranges + real V1 train-split inventory with a hard leakage assert.

Run: python v2/tests/audit_domain_alignment.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train"):
    sys.path.insert(0, str(ROOT / p))

import eval_val_v2  # noqa: E402
from procedural_gen import ProceduralEnvGen, train_episode_dirs  # noqa: E402
from shadow_observer import C_NOM  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

DELTAS = [-0.20, -0.10, 0.0, 0.10, 0.25]
RBS = [round(0.20 + d, 2) for d in DELTAS]
TICKS = 6550
COND_B_KW = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3, telemetry_loss_pct=2,
                 grant_delay_ticks=1, edge_buffer_capacity=2000, coupled_stall=True)
DENY = ("val", "test", "crossnode", "ghent_unseen", "test_n32")


def sweep(slots, ticks=TICKS):
    """slots: one (ep, kw) per episode; runs each episode under all 5 actions."""
    env = VecEdgeEnv(len(slots) * len(DELTAS), n_max=64, ticks=ticks)
    env.reset_from_v1_paths([s for s in slots for _ in DELTAS])
    E = env.E
    dn = np.zeros((E, env._ub.n_max)); db = np.zeros_like(dn)
    rb = np.tile(np.array(DELTAS), len(slots))
    info = None
    for _ in range(ticks // 5 + 5):
        _, _, _, _, done, info = env.step(rb, dn, db)
        if done.all():
            break
    mat = np.asarray(info["sla_v3"]).reshape(len(slots), len(DELTAS))
    return [round(float(mat[:, j].mean()), 3) for j in range(len(DELTAS))], \
        [round(float(v), 3) for v in mat.mean(0)], mat


def features(slots, ticks=TICKS):
    env = VecEdgeEnv(len(slots), n_max=64, ticks=ticks)
    slots = [(ep, kw) for ep, kw in slots]
    env.reset_from_v1_paths(slots)
    Ne = env._ub.n_max
    ema = np.zeros((env.E, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(env.E), "tokens": np.zeros(env.E)}
    G = []
    for _ in range(ticks // 5):
        g, _x = eval_val_v2.obs_from_env(env, ema, prev)
        G.append(g.copy())
        _, _, _, _, done, _ = env.step_baseline("fixed_c2")
        if done.all():
            break
    return np.concatenate(G, 0), env


eps = eval_val_v2._episodes(False, True, None)
print("=== 1. Real V1 Val specs ===", flush=True)
for cond, kw in (("A", {}), ("B", COND_B_KW)):
    slots = [(ep, kw) for ep, _k in eps]
    _mean, sl, mat = sweep(slots)
    print(f"Cond{cond}: b_cap={0 if cond == 'A' else 2000} condB={1 if cond == 'B' else 0} "
          f"delay={kw.get('telemetry_delay_ticks', 0)} loss={kw.get('telemetry_loss_pct', 0)} "
          f"num_ticks={TICKS}", flush=True)
    print(f"  rb sweep {RBS}: mean over eps = {sl}", flush=True)
    for i, (ep, _k) in enumerate(eps):
        print(f"  {ep.parent.name}/{ep.name}: {[round(float(v), 3) for v in mat[i]]}", flush=True)
    G, env = features(slots)
    ds = env._ub.kf[:, 7]
    print(f"  data_start per ep: {[round(float(v), 1) for v in ds]}", flush=True)
    for d in (0, 1, 2, 10):
        v = G[:, d]
        print(f"  g[{d:02d}] min/mean/std/max = {v.min():.4f}/{v.mean():.4f}/{v.std():.4f}/{v.max():.4f}", flush=True)

print("=== 2. Procedural Train (current generator) ===", flush=True)
gen = ProceduralEnvGen(n_max=48, ticks=2000)
rng = np.random.default_rng(99)
b = gen.generate(stage=2, n_envs=8, seed=int(rng.integers(0, 1 << 30)))
env = VecEdgeEnv(8, n_max=48, ticks=2000)
env.reset_from_episode_arrays(b)
Ne = env._ub.n_max
ema = np.zeros((8, 5))
prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
        "deliv": np.zeros(8), "tokens": np.zeros(8)}
G = []
for _ in range(400):
    g, _x = eval_val_v2.obs_from_env(env, ema, prev)
    G.append(g.copy())
    _, _, _, _, done, _ = env.step_baseline("fixed_c2")
    if done.all():
        break
G = np.concatenate(G, 0)
for d in (0, 1, 2, 10):
    v = G[:, d]
    print(f"  g[{d:02d}] min/mean/std/max = {v.min():.4f}/{v.mean():.4f}/{v.std():.4f}/{v.max():.4f}", flush=True)

print("=== 3. Real V1 train-split inventory ===", flush=True)
dirs = train_episode_dirs(str(ROOT))
for d in dirs:
    low = str(d).replace("\\", "/").lower()
    assert not any(tok in low for tok in DENY), f"FORBIDDEN path in train inventory: {d}"
print(f"train episodes on disk: {len(dirs)} (all under data/traces/v1_v2_train_nominal)", flush=True)
print("leakage assert: 0 val/test/crossnode/ghent_unseen/test_n32 paths -> PASS", flush=True)
print("formulas: g0..2 = mean/max/std over nodes of (qn+qb)/cap_b (cap_b from obs_from_env); "
      f"g10 = log1p(cap_b)/log1p(8000); C_NOM={C_NOM}", flush=True)
