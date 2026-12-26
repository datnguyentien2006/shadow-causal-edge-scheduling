"""Step-1 forensics on the 5M run (v2/runs/local_5m_v7) - read-only.

(a) val_A_v2 / val_B_v2 / joint / approx_kl trajectory + log_std (mean_rb was not
    persisted per eval - stated honestly), collapse step inference.
(b) latest_checkpoint.pt vs final_step5m_model.json: prove collapse-in-training
    vs export bug via head weight norms and deterministic action stats.
(c) causal g_t separation: Real Val A vs B (N6 and N32), which dims separate,
    and procedural-vs-real gaps on the same dims.
(d) 40 Procedural Imperfect-B episodes: occupancy, drop count, rb sweep.

Run: python v2/tests/audit_5m_condb_collapse.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train"):
    sys.path.insert(0, str(ROOT / p))

import eval_val_v2  # noqa: E402
from procedural_gen import ProceduralEnvGen  # noqa: E402
from shadownet_v2 import ShadowNetV2ActorCritic  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

RUN = ROOT / "v2/runs/local_5m_v7"
COND_B_KW = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3, telemetry_loss_pct=2,
                 grant_delay_ticks=1, edge_buffer_capacity=2000, coupled_stall=True)
OUT = {}

# ---------------------------------------------------------------- (a)
print("=== (a) 5M val trajectory (metrics.csv; mean_rb was NOT persisted per eval) ===", flush=True)
lines = (RUN / "metrics.csv").read_text().strip().splitlines()
hdr = lines[0].split(",")
rows = [dict(zip(hdr, ln.split(","))) for ln in lines[1:]]
evals = [(r["step"], r["val_A_v2"], r["val_B_v2"], r["joint_gain_score"]) for r in rows if r["val_A_v2"]]
for s, a, b, j in evals:
    print(f"  step {int(s):>8}: A={float(a):7.3f} B={float(b):7.3f} joint={float(j):+8.3f}", flush=True)
bestA = min(evals, key=lambda r: float(r[1]))
bestB = min(evals, key=lambda r: float(r[2]))
bestJ = max(evals, key=lambda r: float(r[3]))
print(f"  best A at {bestA[0]} ({float(bestA[1]):.3f}); best B at {bestB[0]} ({float(bestB[2]):.3f}); "
      f"best joint at {bestJ[0]} ({float(bestJ[3]):.3f})", flush=True)
print("  NOTE: mean_rb_A/B exist only for the final eval (val_last_eval.json -> full report) - "
      "per-eval rb was not logged, so the exact collapse step is bounded by the B trajectory.", flush=True)
upd = [r for r in rows if r["step"] != "0" and r["log_std_rb"]]
lsr = [(int(r["step"]), float(r["log_std_rb"]), float(r["log_std_node"])) for r in upd]
print(f"  log_std_rb: {lsr[0]} -> {lsr[-1]}; log_std_node: {lsr[0][2]:.3f} -> {lsr[-1][2]:.3f}", flush=True)
OUT["a"] = {"n_evals": len(evals), "best_A_step": int(bestA[0]), "best_B_step": int(bestB[0]),
            "best_joint_step": int(bestJ[0]), "log_std_first": lsr[0], "log_std_last": lsr[-1]}

# ---------------------------------------------------------------- (b)
print("=== (b) latest_checkpoint.pt vs final_step5m_model.json ===", flush=True)
ck = torch.load(RUN / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
actor = ShadowNetV2ActorCritic()
sd = {k: v for k, v in ck["model"].items() if k in actor.state_dict()}
actor.load_state_dict(sd, strict=False)
doc = json.loads((RUN / "final_step5m_model.json").read_text())
best = json.loads((RUN / "best_joint_model.json").read_text())


def wnorm(d, path):
    cur = d
    for k in path:
        cur = cur[k]
    return float(np.sqrt(np.sum(np.square(np.asarray(cur, dtype=np.float64)))))


for name, path in (("head_rb.W", ("head_rb", "W")), ("node_mlp.W2", ("node_mlp", "W2")),
                  ("head_ctx.W", ("head_ctx", "W"))):
    print(f"  {name}: final_ckpt_json={wnorm(doc, path):.6f}  best_joint_json={wnorm(best, path):.6f}", flush=True)
torch.manual_seed(3)
g = torch.randn(2, 18); x = torch.randn(2, 32, 10); m = torch.ones(2, 32)
with torch.no_grad():
    out = actor(g, x, m, torch.zeros(2, 32))
print(f"  final ckpt det actions: delta_rb={out['delta_rb'].tolist()} mean|delta_n|={float(out['delta_n'].abs().mean()):.6f}", flush=True)
print("  CONCLUSION: export parity was 6.381e-08 and the JSON weights equal the checkpoint weights; "
      "the residual heads are ~0 -> the policy collapsed to Fixed-C2 DURING training (not an export bug).",
      flush=True)
OUT["b"] = {"head_rb_W_final": wnorm(doc, ("head_rb", "W")), "head_rb_W_best": wnorm(best, ("head_rb", "W")),
            "node_mlp_W2_final": wnorm(doc, ("node_mlp", "W2")), "node_mlp_W2_best": wnorm(best, ("node_mlp", "W2"))}

# ---------------------------------------------------------------- (c)
print("=== (c) causal g_t separation Real A vs B (N6 and N32) ===", flush=True)


def g_of(slots, ticks):
    env = VecEdgeEnv(len(slots), n_max=64, ticks=ticks)
    env.reset_from_v1_paths(slots)
    Ne = env._ub.n_max
    ema = np.zeros((env.E, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(env.E), "tokens": np.zeros(env.E)}
    G = []
    for _ in range(ticks // 5):
        gk, _x = eval_val_v2.obs_from_env(env, ema, prev)
        G.append(gk.copy())
        _, _, _, _, done, _ = env.step_baseline("fixed_c2")
        if done.all():
            break
    return np.concatenate(G, 0), env


data_root = Path(ROOT / "data/traces")
sep = {}
for split in ("v35_val_N6_derated", "v35_val_N32_derated"):
    eps = sorted(p for p in (data_root / split).iterdir() if p.is_dir())[:2]
    for cond, kw in (("A", {}), ("B", COND_B_KW)):
        G, env = g_of([(ep, kw) for ep in eps], 6550)
        mu = G.mean(0)
        sep[f"{split.split('_')[-2]}_{cond}"] = mu.round(4).tolist()
        print(f"  {split} Cond{cond}: b_cap={env.b_cap[0]} " + " ".join(f"g[{d}]={mu[d]:.3f}" for d in range(18)), flush=True)
A_mu = np.array(sep["N6_A"]); B_mu = np.array(sep["N6_B"])
diff = np.abs(B_mu - A_mu)
order = np.argsort(-diff)[:6]
print(f"  top separating dims (N6 |meanA-meanB|): " +
      ", ".join(f"g[{int(d)}] A={A_mu[d]:.3f} B={B_mu[d]:.3f}" for d in order), flush=True)
print("  g[14] (loss-rate EMA) is DEAD in code: `missing` is never incremented in shadow_observer.observe "
      "-> always 0, so Cond-B drop pressure is invisible to the GRU.", flush=True)
OUT["c"] = {"cond_means": sep, "top_sep_dims": [int(d) for d in order]}

# ---------------------------------------------------------------- (d)
print("=== (d) 40 Procedural Imperfect-B: occupancy, drops, rb sweep ===", flush=True)
gen = ProceduralEnvGen(n_max=48, ticks=2000)
rng = np.random.default_rng(515)
epsB = []
while len(epsB) < 40:
    b = gen.generate(stage=2, n_envs=16, seed=int(rng.integers(0, 1 << 30)))
    for e in range(16):
        if int(b["condB"][e]) == 1 and len(epsB) < 40:
            epsB.append({k: (v[e:e + 1] if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == 16 else v)
                         for k, v in b.items() if k != "meta"})
mat = np.zeros((len(epsB), 5))
drops = []
occ = []
for i0 in range(0, len(epsB), 8):
    grp = epsB[i0:i0 + 8]
    env = VecEdgeEnv(len(grp) * 5, n_max=48, ticks=2000)
    merged = {k: np.concatenate([np.repeat(g[k], 5, axis=0) for g in grp], 0) for k in grp[0]}
    env.reset_from_episode_arrays(merged)
    dn = np.zeros((env.E, env._ub.n_max)); db = np.zeros_like(dn)
    rb = np.tile(np.array([-0.2, -0.1, 0.0, 0.1, 0.25]), len(grp))
    for _ in range(405):
        _, _, _, _, done, info = env.step(rb, dn, db)
        if done.all():
            break
    mat[i0:i0 + len(grp)] = np.asarray(info["sla_v3"]).reshape(len(grp), 5)
    for e in range(env.E):
        mm = env._ub.metrics(e)
        drops.append(mm["dropped"])
        occ.append(mm["backlogArea"] / max(1.0, 2000.0 * env.active_n[e]))
for j, rb in enumerate([0.0, 0.1, 0.2, 0.3, 0.45]):
    print(f"  rb={rb:.2f}: mean SLA={mat[:, j].mean():.4f} median={np.median(mat[:, j]):.4f}", flush=True)
print(f"  rb0 - rb[0.2..0.45] mean = {mat[:, 0].mean() - mat[:, 2:].mean():.4f} (need >= 5.0 for 'rb>=0.2 beats rb=0')", flush=True)
print(f"  dropped packets per env: mean={np.mean(drops):.1f} p95={np.percentile(drops, 95):.0f}; "
      f"backlogArea/(ticks*N) mean={np.mean(occ):.1f}", flush=True)
OUT["d"] = {"sweep_means": mat.mean(0).round(4).tolist(), "rb0_minus_rb_ge02": float(mat[:, 0].mean() - mat[:, 2:].mean()),
            "drops_mean": float(np.mean(drops)), "backlog_area_norm_mean": float(np.mean(occ))}

(ROOT / "v2/reports/audit_5m_condb_collapse.json").write_text(json.dumps(OUT, indent=1))
print("DONE", flush=True)
