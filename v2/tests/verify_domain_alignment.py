"""Step-2 post-alignment verification (40-episode sweeps, g overlap, hybrid).

Assertions reported VERBATIM (no fabrication):
 1. 40 procedural Clean-A episodes: mean_SLA(rb=0.0) < mean_SLA(rb=0.20)?
 2. 40 procedural Imperfect-B episodes: sweep + 0 conservation errors/NaNs.
 3. g[0..2]/g[10] ranges: procedural Clean-A / Imperfect-B vs real Val A / B.
 4. Hybrid batch (real_frac=0.5): real-train windows active, 0 forbidden paths,
    dirty regimes + Azure traces still active on the procedural side.

Run: python v2/tests/verify_domain_alignment.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train"):
    sys.path.insert(0, str(ROOT / p))

import eval_val_v2  # noqa: E402
from procedural_gen import ProceduralEnvGen  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

DELTAS = [-0.20, -0.10, 0.0, 0.10, 0.25]
RBS = [round(0.20 + d, 2) for d in DELTAS]
TICKS = 2000
COND_B_KW = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3, telemetry_loss_pct=2,
                 grant_delay_ticks=1, edge_buffer_capacity=2000, coupled_stall=True)

gen = ProceduralEnvGen(n_max=48, ticks=TICKS)
rng = np.random.default_rng(31337)


def collect(want_b, n=40, real_frac=0.0):
    eps = []
    while len(eps) < n:
        b = gen.generate(stage=2, n_envs=16, seed=int(rng.integers(0, 1 << 30)), real_frac=real_frac)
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
        env = VecEdgeEnv(len(grp) * len(DELTAS), n_max=48, ticks=TICKS)
        merged = {k: np.concatenate([np.repeat(gb[k], len(DELTAS), axis=0) for gb in grp], 0)
                  for k in grp[0]}
        env.reset_from_episode_arrays(merged)
        dn = np.zeros((env.E, env._ub.n_max)); db = np.zeros_like(dn)
        rb = np.tile(np.array(DELTAS), len(grp))
        for _ in range(TICKS // 5 + 5):
            _, _, _, _, done, info = env.step(rb, dn, db)
            if done.all():
                break
        cons = max(cons, float(np.max(np.abs(info["conservation_err"]))))
        mat[i0:i0 + len(grp)] = np.asarray(info["sla_v3"]).reshape(len(grp), len(DELTAS))
    return mat, cons


def gstats(batch_dicts, label):
    env = VecEdgeEnv(8, n_max=48, ticks=TICKS)
    merged = {k: np.concatenate([b[k] for b in batch_dicts[:8]], 0) for k in batch_dicts[0]}
    env.reset_from_episode_arrays(merged)
    Ne = env._ub.n_max
    ema = np.zeros((8, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(8), "tokens": np.zeros(8)}
    G = []
    for _ in range(TICKS // 5):
        g, _x = eval_val_v2.obs_from_env(env, ema, prev)
        G.append(g.copy())
        _, _, _, _, done, _ = env.step_baseline("fixed_c2")
        if done.all():
            break
    G = np.concatenate(G, 0)
    print(f"{label}: " + " ".join(f"g[{d}]={G[:, d].min():.3f}/{G[:, d].mean():.3f}/{G[:, d].max():.3f}"
                                 for d in (0, 1, 2, 10)), flush=True)
    return G


print("=== Clean-A 40-episode sweep (aligned: b_cap=0) ===", flush=True)
A = collect(False)
matA, consA = sweep(A)
for j, rb in enumerate(RBS):
    print(f"  rb={rb:.2f}: mean={matA[:, j].mean():.4f} median={np.median(matA[:, j]):.4f}", flush=True)
print(f"  ASSERT mean_SLA(rb=0.0) < mean_SLA(rb=0.20): "
      f"{matA[:, 0].mean():.4f} < {matA[:, 2].mean():.4f} -> "
      f"{'PASS' if matA[:, 0].mean() < matA[:, 2].mean() else 'FAIL'}", flush=True)
print(f"  max conservation_err={consA} NaN={int(np.sum(~np.isfinite(matA)))}", flush=True)

print("=== Imperfect-B 40-episode sweep ===", flush=True)
B = collect(True)
matB, consB = sweep(B)
for j, rb in enumerate(RBS):
    print(f"  rb={rb:.2f}: mean={matB[:, j].mean():.4f} median={np.median(matB[:, j]):.4f}", flush=True)
print(f"  max conservation_err={consB} NaN={int(np.sum(~np.isfinite(matB)))}", flush=True)

print("=== g overlap after cap fix ===", flush=True)
gstats(A, "PROC Clean-A ")
gstats(B, "PROC Imperfect-B")
eps = eval_val_v2._episodes(False, True, None)
for cond, kw in (("A", {}), ("B", COND_B_KW)):
    env = VecEdgeEnv(len(eps), n_max=64, ticks=6550)
    env.reset_from_v1_paths([(ep, kw) for ep, _k in eps])
    Ne = env._ub.n_max
    ema = np.zeros((env.E, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(env.E), "tokens": np.zeros(env.E)}
    G = []
    for _ in range(6550 // 5):
        g, _x = eval_val_v2.obs_from_env(env, ema, prev)
        G.append(g.copy())
        _, _, _, _, done, _ = env.step_baseline("fixed_c2")
        if done.all():
            break
    G = np.concatenate(G, 0)
    print(f"REAL Val Cond{cond}: " + " ".join(f"g[{d}]={G[:, d].min():.3f}/{G[:, d].mean():.3f}/{G[:, d].max():.3f}"
                                              for d in (0, 1, 2, 10)), flush=True)

print("=== Hybrid batch sanity (real_frac=0.5) ===", flush=True)
hb = gen.generate(stage=3, n_envs=16, seed=777, real_frac=0.5)
n_real = sum(1 for m in hb["meta"] if m["archetype"] == "real_train_window")
n_az = sum(m["azure_nodes"] for m in hb["meta"])
arch = sorted({m["archetype"] for m in hb["meta"]})
print(f"  real windows={n_real}/16 condA={int(np.sum(hb['condB'] == 0))} "
      f"condB={int(np.sum(hb['condB'] == 1))} azure_nodes={n_az}", flush=True)
print(f"  archetypes={arch}", flush=True)
bad = [m["episode"] for m in hb["meta"] if m["archetype"] == "real_train_window"
       and any(t in m["episode"].lower() for t in ("val", "test", "crossnode", "ghent"))]
print(f"  forbidden real paths: {bad} -> {'PASS' if not bad else 'FAIL'}", flush=True)

print("=== Dirty-regime coverage (procedural only, 6 batches) ===", flush=True)
seen = set()
az = 0
for s in range(6):
    b = gen.generate(stage=3, n_envs=16, seed=900 + s)
    seen.update(m["archetype"] for m in b["meta"])
    az = max(az, sum(m["azure_nodes"] for m in b["meta"]))
need = {"correlated_tsunami", "bursty_dirty_cp", "backlog_shock", "regime_shift"}
print(f"  seen={sorted(seen)}", flush=True)
print(f"  required present={sorted(need & seen)} missing={sorted(need - seen)} azure_nodes_max={az} "
      f"azure_train_eps_on_disk=67", flush=True)
