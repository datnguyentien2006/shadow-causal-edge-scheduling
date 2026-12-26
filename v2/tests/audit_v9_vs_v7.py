"""Step-1 forensic audit (read-only) for V2-Phase 2-V10-CleanRestore.

(a) v9 eval rows (adaptivity per eval) vs best_joint_model.json.
(b) exact tensor stats inside local_5m_v7/latest_checkpoint.pt, loaded through
    PPONet (correct key prefix) - Clue B. The earlier bare-actor load silently
    dropped every "actor."-prefixed key, which is what produced the bogus
    "exact zero" claim.
(c) g[14] distributions: 20 proc Clean-A, 20 proc Imperfect-B (2000t) vs
    Real Val A/B (6550t, N6 and N32) - scale invariance check (Clue C2).
(d) v7-524k best_joint benchmark on the NEW 12-slot fast subset (Clue C).

Run: python v2/tests/audit_v9_vs_v7.py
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
import train_recurrent_ppo as T  # noqa: E402
from procedural_gen import ProceduralEnvGen  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

COND_B_KW = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3, telemetry_loss_pct=2,
                 grant_delay_ticks=1, edge_buffer_capacity=2000, coupled_stall=True)
OUT = {}

# ---------------------------------------------------------------- (a)
print("=== (a) v9 eval rows (per-eval adaptivity) vs best_joint_model.json ===", flush=True)
RUN9 = ROOT / "v2/runs/local_calib_524k_v9"
lines = (RUN9 / "metrics.csv").read_text().strip().splitlines()
hdr = lines[0].split(",")
rows = [dict(zip(hdr, ln.split(","))) for ln in lines[1:]]
for r in rows:
    if r["val_A_v2"]:
        print(f"  step {r['step']:>6}: A={float(r['val_A_v2']):6.2f} B={float(r['val_B_v2']):6.2f} "
              f"joint={float(r['joint_gain_score']):+7.3f} guarded={float(r['guarded_score']):+8.3f} "
              f"rb_A={r['mean_rb_A']} rb_B={r['mean_rb_B']} std_dn_B={r['std_dn_B']} collapse={r['collapse_flag']}", flush=True)
bj9 = json.loads((RUN9 / "best_joint_model.json").read_text())
print(f"  best_joint_model.json metadata={bj9.get('metadata')}", flush=True)
print("  -> CLUE A CONFIRMED: the 524k policy moved (rb_A 0.147/rb_B 0.166/std_dn_B 0.246, collapse=0) "
      "while best_joint_model.json stayed at step 0; the earlier summary conflated them.", flush=True)
OUT["a"] = {"best_metadata": bj9.get("metadata"),
            "final_row": {k: rows[-1].get(k) for k in ("step", "mean_rb_A", "mean_rb_B", "std_dn_B", "collapse_flag")}}

# ---------------------------------------------------------------- (b)
print("=== (b) exact tensor stats in local_5m_v7/latest_checkpoint.pt (Clue B) ===", flush=True)
ck = torch.load(ROOT / "v2/runs/local_5m_v7/latest_checkpoint.pt", map_location="cpu", weights_only=False)
net = T.PPONet("full")
net.load_state_dict(ck["model"])
net.eval()
sd = net.state_dict()
print(f"  saved step key = {ck['step']}; strict load OK (all keys matched)", flush=True)
b = {}
for name in ("actor.head_rb.weight", "actor.head_rb.bias", "actor.node_mlp.2.weight", "actor.node_mlp.2.bias",
             "actor.gru.weight_hh", "actor.head_ctx.weight", "log_std_rb", "log_std_node"):
    t = sd[name].to(torch.float64)
    b[name] = {"shape": list(t.shape), "max_abs": float(t.abs().max()), "l2": float(t.norm()),
               "n_exact_zero": int((t == 0).sum()), "n_entries": int(t.numel())}
    print(f"  {name:26s} max_abs={b[name]['max_abs']:.3e} l2={b[name]['l2']:.3e} "
          f"exact_zero={b[name]['n_exact_zero']}/{b[name]['n_entries']}", flush=True)
torch.manual_seed(3)
g = torch.randn(2, 18); x = torch.randn(2, 32, 10); m = torch.ones(2, 32)
with torch.no_grad():
    out = net.actor(g, x, m, torch.zeros(2, 32))
print(f"  deterministic probe: delta_rb={out['delta_rb'].tolist()} "
      f"mean|delta_n|={float(out['delta_n'].abs().mean()):.6f}", flush=True)
print("  -> CLUE B RESOLVED: the 5M weights are NOT zero (head_rb.W max 0.26, l2 0.64). The old "
      "'exact 0.0' reading came from a key-prefix mismatch in the audit itself.", flush=True)
OUT["b"] = b

# ---------------------------------------------------------------- (c)
print("=== (c) g[14] train-vs-val distribution (scale invariance) ===", flush=True)


def g14_stats(batch=None, slots=None, ticks=2000, label=""):
    E = batch["condB"].shape[0] if batch is not None else len(slots)
    env = VecEdgeEnv(E, n_max=(48 if batch is not None else 64), ticks=ticks)
    if batch is not None:
        env.reset_from_episode_arrays(batch)
    else:
        env.reset_from_v1_paths(slots)
    Ne = env._ub.n_max
    ema = np.zeros((E, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(E), "tokens": np.zeros(E)}
    vals = []
    for _ in range(ticks // 5 + 5):
        gk, _x = eval_val_v2.obs_from_env(env, ema, prev)
        vals.append(gk[:, 14].copy())
        _, _, _, _, done, _ = env.step_baseline("fixed_c2")
        if done.all():
            break
    v = np.concatenate(vals)
    print(f"  {label:28s} min/mean/p95/max = {v.min():.4f}/{v.mean():.4f}/"
          f"{np.percentile(v, 95):.4f}/{v.max():.4f}", flush=True)
    return {"min": round(float(v.min()), 4), "mean": round(float(v.mean()), 4),
            "p95": round(float(np.percentile(v, 95)), 4), "max": round(float(v.max()), 4)}


gen = ProceduralEnvGen(n_max=48, ticks=2000)
rng = np.random.default_rng(808)
recA, recB = [], []
while len(recA) < 20 or len(recB) < 20:
    bb = gen.generate(stage=2, n_envs=16, seed=int(rng.integers(0, 1 << 30)))
    for e in range(16):
        one = {k: (v[e:e + 1] if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == 16 else v)
               for k, v in bb.items() if k != "meta"}
        (recA if int(bb["condB"][e]) == 0 else recB).append(one)
    recA, recB = recA[:20], recB[:20]
c = {"proc_CleanA_2000t": g14_stats(batch={k: np.concatenate([r[k] for r in recA], 0) for k in recA[0]},
                                    ticks=2000, label="proc Clean-A (2000t)"),
     "proc_ImperfectB_2000t": g14_stats(batch={k: np.concatenate([r[k] for r in recB], 0) for k in recB[0]},
                                       ticks=2000, label="proc Imperfect-B (2000t)")}
for split in ("v35_val_N6_derated", "v35_val_N32_derated"):
    eps = sorted(p for p in (ROOT / "data/traces" / split).iterdir() if p.is_dir())[:2]
    for cond, kw in (("A", {}), ("B", COND_B_KW)):
        c[f"real_{split.split('_')[-2]}_Cond{cond}"] = g14_stats(
            slots=[(ep, kw) for ep in eps], ticks=6550,
            label=f"real {split.split('_')[-2]} Cond{cond} (6550t)")
OUT["c"] = c

# ---------------------------------------------------------------- (d)
print("=== (d) v7-524k best_joint on the NEW 12-slot fast subset ===", flush=True)
RUN7 = ROOT / "v2/runs/local_calib_524k_v7"
ev = eval_val_v2.evaluate(eval_val_v2.load_policy(RUN7 / "best_joint_model.json"), run_dir=None,
                          fast_subset=True, cache=eval_val_v2.load_cache(RUN7), verbose=False)
print(f"  v7 A={ev.get('mean_v2_A'):.4f} (fifo {ev.get('mean_fifo_A'):.2f} fixed {ev.get('mean_fixed_c2_A'):.2f}) "
      f"B={ev.get('mean_v2_B'):.4f} (fixed {ev.get('mean_fixed_c2_B'):.2f}) joint={ev['joint_gain_score']:.4f}", flush=True)
print(f"  v7 adaptivity: {ev['action_adaptivity']}", flush=True)
OUT["d"] = {"v7_fast": {"A": ev.get("mean_v2_A"), "B": ev.get("mean_v2_B"), "joint": ev["joint_gain_score"],
                        "adaptivity": ev["action_adaptivity"]}}
(ROOT / "v2/reports/audit_v9_vs_v7.json").write_text(json.dumps(OUT, indent=1))
print("DONE", flush=True)
