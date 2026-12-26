"""V11 Step-1 pillar audit + pre-train sweep gate (read-only).

A. 5-pillar SLA_v3 breakdown at rb = 0.0 / 0.20 / 0.35 on:
   (1) 20 Procedural Clean-A episodes, (2) Real Val A faulty ep001 + derated ep000,
   (3) 20 real TRAIN episodes (data/traces/v1_v2_train_nominal) under Cond A and Cond B.
B. Every legitimate real train* directory on disk (denylist assert).
C. 40-episode sweeps (the HARD PRE-TRAIN GATE):
   Clean-A: mean(rb0) <= mean(rb0.20) - 3.0 AND mean(rb0) < mean(rb0.35)
   Imperfect-B: median Fixed SLA in [18,45] and mean(rb0) - mean(rb[0.2..0.35]) in [5.0, 8.5]

Run: python v2/tests/audit_clean_a_inversion.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train", "ml/env"):
    sys.path.insert(0, str(ROOT / p))

from procedural_gen import ProceduralEnvGen, train_episode_dirs  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

RB = [0.0, 0.20, 0.35]
DELTAS = [r - 0.20 for r in RB]
COND_B_KW = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3, telemetry_loss_pct=2,
                 grant_delay_ticks=1, edge_buffer_capacity=2000, coupled_stall=True)
DENY = ("val", "test", "crossnode", "ghent_unseen", "test_n32")
PILLARS = ("pillar_fresh", "pillar_back", "pillar_plr_off", "pillar_plr_on", "pillar_undel")


def run_pillars(batch=None, slots=None, ticks=2000, n_actions=3, label=""):
    E = (batch["condB"].shape[0] if batch is not None else len(slots)) * n_actions
    env = VecEdgeEnv(E, n_max=(48 if batch is not None else 64), ticks=ticks)
    if batch is not None:
        rep = {k: np.repeat(v, n_actions, axis=0) for k, v in batch.items()}
        env.reset_from_episode_arrays(rep)
    else:
        env.reset_from_v1_paths([s for s in slots for _ in range(n_actions)])
    dn = np.zeros((E, env._ub.n_max)); db = np.zeros_like(dn)
    rb = np.tile(np.array(DELTAS), E // n_actions)
    info = None
    for _ in range(ticks // 5 + 5):
        _, _, _, _, done, info = env.step(rb, dn, db)
        if done.all():
            break
    nE = E // n_actions
    rows = []
    for j, r in enumerate(RB):
        sel = np.arange(nE) * n_actions + j
        pil = {p.replace("pillar_", ""): round(float(np.mean(info[p][sel])), 2) for p in PILLARS}
        pil["SLA"] = round(float(np.mean(info["sla_v3"][sel])), 2)
        rows.append((r, pil))
    for r, pil in rows:
        print(f"  {label:34s} rb={r:.2f}: " + " ".join(f"{k}={v}" for k, v in pil.items()), flush=True)
    return {r: pil for r, pil in rows}


print("=== A. pillar breakdown ===", flush=True)
gen = ProceduralEnvGen(n_max=48, ticks=2000)
rng = np.random.default_rng(606)
recA = []
while len(recA) < 20:
    bb = gen.generate(stage=2, n_envs=16, seed=int(rng.integers(0, 1 << 30)))
    for e in range(16):
        if int(bb["condB"][e]) == 0 and len(recA) < 20:
            recA.append({k: (v[e:e + 1] if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == 16 else v)
                         for k, v in bb.items() if k != "meta"})
pa = run_pillars(batch={k: np.concatenate([r[k] for r in recA], 0) for k in recA[0]}, ticks=2000,
                 label="PROC Clean-A (20 eps)")
eps_val = sorted(p for p in (ROOT / "data/traces/v35_val_N6_faulty").iterdir() if p.is_dir())
pv1 = run_pillars(slots=[(eps_val[1], {})], ticks=6550, label="REAL Val A faulty ep001")
pe0 = sorted(p for p in (ROOT / "data/traces/v35_val_N6_derated").iterdir() if p.is_dir())
pv2 = run_pillars(slots=[(pe0[0], {})], ticks=6550, label="REAL Val A derated ep000")
train = train_episode_dirs(str(ROOT))
tr20 = train[::max(1, len(train) // 20)][:20]
ptrA = run_pillars(slots=[(ep, {}) for ep in tr20], ticks=6550, label="REAL TRAIN (20) CondA")
ptrB = run_pillars(slots=[(ep, COND_B_KW) for ep in tr20], ticks=6550, label="REAL TRAIN (20) CondB")

print("=== B. real train* inventory ===", flush=True)
for d in train:
    low = str(d).replace("\\", "/").lower()
    assert not any(tok in low for tok in DENY), f"FORBIDDEN in train inventory: {d}"
print(f"  data/traces/v1_v2_train_nominal: {len(train)} episodes (0 val/test/crossnode/ghent/test_N32)", flush=True)
real_sweep = [r for r in (pv1, pv2)]
print("=== C. HARD PRE-TRAIN SWEEP GATE (40 episodes each) ===", flush=True)


def collect(want_b, n=40):
    eps = []
    while len(eps) < n:
        b = gen.generate(stage=2, n_envs=16, seed=int(rng.integers(0, 1 << 30)))
        for e in range(16):
            if int(b["condB"][e]) == int(want_b) and len(eps) < n:
                eps.append({k: (v[e:e + 1] if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == 16 else v)
                            for k, v in b.items() if k != "meta"})
    return eps


def sweep(eps):
    mat = np.zeros((len(eps), len(DELTAS)))
    cons = 0.0
    for i0 in range(0, len(eps), 8):
        grp = eps[i0:i0 + 8]
        env = VecEdgeEnv(len(grp) * len(DELTAS), n_max=48, ticks=2000)
        merged = {k: np.concatenate([np.repeat(g[k], len(DELTAS), axis=0) for g in grp], 0) for k in grp[0]}
        env.reset_from_episode_arrays(merged)
        dn = np.zeros((env.E, env._ub.n_max)); db = np.zeros_like(dn)
        rb = np.tile(np.array(DELTAS), len(grp))
        for _ in range(405):
            _, _, _, _, done, info = env.step(rb, dn, db)
            if done.all():
                break
        cons = max(cons, float(np.max(np.abs(info["conservation_err"]))))
        mat[i0:i0 + len(grp)] = np.asarray(info["sla_v3"]).reshape(len(grp), len(DELTAS))
    return mat, cons


mA, cA = sweep(collect(False))
mB, cB = sweep(collect(True))
for name, m in (("Clean-A", mA), ("Imperfect-B", mB)):
    print(f"  {name}: " + " ".join(f"rb={r:.2f}->{m[:, j].mean():.3f}" for j, r in enumerate(RB)), flush=True)
okA = (mA[:, 0].mean() <= mA[:, 1].mean() - 3.0) and (mA[:, 0].mean() < mA[:, 2].mean())
gapB = mB[:, 0].mean() - mB[:, 1:].mean()
medB = float(np.median(mB[:, 1]))
okB = (18.0 <= medB <= 45.0) and (5.0 <= gapB <= 8.5)
print(f"  Clean-A GATE: mean(rb0)={mA[:,0].mean():.3f} vs rb0.2={mA[:,1].mean():.3f} rb0.35={mA[:,2].mean():.3f} "
      f"-> {'PASS' if okA else 'FAIL'} (need rb0 <= rb0.2 - 3.0 and rb0 < rb0.35)", flush=True)
print(f"  Imperfect-B GATE: median(rb0.2)={medB:.3f} in [18,45]? {18<=medB<=45}; "
      f"gap rb0-(rb0.2..0.35)={gapB:.3f} in [5.0,8.5]? {5.0<=gapB<=8.5} -> {'PASS' if okB else 'FAIL'}", flush=True)
print(f"  conservation: Clean-A {cA} Imperfect-B {cB}; NaN: {int(np.sum(~np.isfinite(mA)))+int(np.sum(~np.isfinite(mB)))}", flush=True)
print("DONE", flush=True)
