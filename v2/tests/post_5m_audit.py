"""Post-run scientific audit of the 5M local pilot (read-only).

Runs after v2/runs/local_5m_v7/final_full_val_report.json exists:
 1. export integrity (schema, parity < 1e-6, pure-NumPy latency N=6/N=32)
 2. best_joint vs final-step-5M checkpoint (fast subset; optional full val)
 3. full 160-slot breakdown + adaptivity
 4. training-curve / stability summary from metrics.csv
 5. integrity (V1 freeze, no test splits) + machine-readable receipt

Run: python v2/tests/post_5m_audit.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train"):
    sys.path.insert(0, str(ROOT / p))

import eval_val_v2  # noqa: E402
from json_codec import export_to_json, load_from_json  # noqa: E402
from shadownet_v2 import ShadowNetV2ActorCritic  # noqa: E402

RUN = ROOT / "v2/runs/local_5m_v7"
RECEIPT = {}

# ---------------------------------------------------------------- 1. export integrity
best_path = RUN / "best_joint_model.json"
doc = json.loads(best_path.read_text())
schema = json.loads((ROOT / "v2/contracts/shadownet_v2_schema.json").read_text())
required = schema.get("required") or list((schema.get("properties") or {}).keys())
missing = [k for k in required if k not in doc]
n_params = 0
def count(obj):
    n = 0
    if isinstance(obj, dict):
        for v in obj.values():
            n += count(v)
    elif isinstance(obj, list):
        if obj and isinstance(obj[0], (int, float)):
            n += len(obj)
        else:
            for v in obj:
                n += count(v)
    return n
n_params = count(doc.get("gru", {})) + count(doc.get("head_rb", {})) + count(doc.get("head_ctx", {})) + count(doc.get("node_mlp", {}))
ref, meta = load_from_json(str(best_path))
model = ShadowNetV2ActorCritic()
sd = ref.export_state_dict() if hasattr(ref, "export_state_dict") else None
print(f"[1] best_joint_model.json size={best_path.stat().st_size} B param_count={n_params} "
      f"schema_missing={missing} metadata={doc.get('metadata')}", flush=True)
torch.manual_seed(11)
# NOTE: best_joint_model.json's torch source no longer exists (the 5M run
# overwrote latest_checkpoint.pt), so a live torch<->numpy diff is only
# possible for the final checkpoint (section 2). For best_joint we report the
# export-time parity recorded in metrics.csv.
meta_step = (doc.get("metadata") or {}).get("step")
mlines = (RUN / "metrics.csv").read_text().splitlines()
mhdr = mlines[0].split(",")
mstep_rows = [dict(zip(mhdr, ln.split(","))) for ln in mlines[1:] if ln.startswith(f"{meta_step},")]
parity_at_export = (float(mstep_rows[-1]["export_export_parity"]) if "export_export_parity" in (mstep_rows[-1] if mstep_rows else {})
                   else float(mstep_rows[-1].get("export_parity"))) if mstep_rows and mstep_rows[-1].get("export_parity") else None
print(f"[1] best_joint export-time parity (metrics.csv step {meta_step}) = {parity_at_export} (<1e-6: "
      f"{parity_at_export is not None and parity_at_export < 1e-6})", flush=True)

lat = {}
for N2 in (6, 32):
    x2 = np.random.default_rng(0).standard_normal((1, N2, 10)).astype(np.float64)
    g2 = np.zeros((1, 18)); m2 = np.ones((1, N2)); h2 = np.zeros((1, 32))
    ref.forward(g2, x2, m2, h2)  # warm
    times = []
    for _ in range(2000):
        t0 = time.perf_counter()
        ref.forward(g2, x2, m2, h2)
        times.append((time.perf_counter() - t0) * 1e3)
    times = np.array(times)
    lat[f"N{N2}"] = {"mean_ms": round(float(times.mean()), 4),
                    "p95_ms": round(float(np.percentile(times, 95)), 4),
                    "p99_ms": round(float(np.percentile(times, 99)), 4),
                    "under_0.5ms": bool(np.percentile(times, 99) < 0.5)}
    print(f"[1] latency N={N2}: {lat[f'N{N2}']}", flush=True)
RECEIPT["export"] = {"path": str(best_path.relative_to(ROOT)), "size_b": best_path.stat().st_size,
                     "param_count": n_params, "schema_missing": missing,
                     "parity_at_export_metrics_csv": parity_at_export,
                     "metadata": doc.get("metadata"), "latency": lat}

# ---------------------------------------------------------------- 2. final checkpoint
torch.manual_seed(11)
B, N = 3, 32
g = torch.randn(B, 18); x = torch.randn(B, N, 10); mask = torch.ones(B, N); h0 = torch.zeros(B, 32)
ck_path = RUN / "latest_checkpoint.pt"
ck = torch.load(ck_path, map_location="cpu", weights_only=False)
actor = ShadowNetV2ActorCritic()
sd = {k: v for k, v in ck["model"].items() if k in actor.state_dict()}
actor.load_state_dict(sd, strict=False)
actor.eval()
final_json = RUN / "final_step5m_model.json"
export_to_json(actor, str(final_json), {"step": int(ck["step"]), "source": "post_5m_audit final checkpoint"})
fref, _fmeta = load_from_json(str(final_json))
with torch.no_grad():
    fout = actor(g, x, mask, h0)
fres = fref.forward(g.double().numpy(), x.double().numpy(), mask.double().numpy(), h0.double().numpy())
fpar = max(float(np.max(np.abs(fout[k].numpy().astype(np.float64) - np.asarray(fres[k]))))
           for k in ("delta_rb", "delta_n", "delta_b", "h"))
print(f"[2] final_step5m_model.json exported from step {int(ck['step'])} parity={fpar:.3e}", flush=True)
cache = eval_val_v2.load_cache(RUN)
fast_best = eval_val_v2.evaluate(eval_val_v2.load_policy(best_path), run_dir=None, fast_subset=True, cache=cache, verbose=False)
fast_final = eval_val_v2.evaluate(eval_val_v2.load_policy(final_json), run_dir=None, fast_subset=True, cache=cache, verbose=False)
print(f"[2] fast subset: best joint={fast_best['joint_gain_score']:.4f} A={fast_best.get('mean_v2_A')} B={fast_best.get('mean_v2_B')}", flush=True)
print(f"[2] fast subset: final joint={fast_final['joint_gain_score']:.4f} A={fast_final.get('mean_v2_A')} B={fast_final.get('mean_v2_B')}", flush=True)
full = json.loads((RUN / "final_full_val_report.json").read_text())
run_final_full = (fast_final["joint_gain_score"] > fast_best["joint_gain_score"]
                  or (full.get("mean_v2_A", 1e9) - min(full.get("mean_fifo_A", 1e9), full.get("mean_rl_25_A", 1e9),
                                                        full.get("mean_fixed_c2_A", 1e9)) < 0.5
                      and fast_final.get("mean_v2_A", 1e9) < fast_best.get("mean_v2_A", 1e9)))
final_full = None
if run_final_full:
    final_full = eval_val_v2.evaluate(eval_val_v2.load_policy(final_json), run_dir=None, include_n32=True,
                                      cache=cache, verbose=False)
    (RUN / "final_step5m_full_val_report.json").write_text(json.dumps(final_full, indent=1))
    print(f"[2] final_step5m full val written; joint={final_full['joint_gain_score']:.4f}", flush=True)
RECEIPT["checkpoint_compare"] = {"best_metadata": doc.get("metadata"), "final_step": int(ck["step"]),
                                 "final_parity": fpar, "fast_best_joint": fast_best["joint_gain_score"],
                                 "fast_final_joint": fast_final["joint_gain_score"],
                                 "final_full_val_run": bool(run_final_full),
                                 "final_full_joint": None if final_full is None else final_full["joint_gain_score"]}

# ---------------------------------------------------------------- 3. full breakdown
per = full["per_episode"]
def ep_mean(field, cond=None, splits=None):
    vals = [v[field] for k, v in per.items() if field in v and (cond is None or k.endswith(f"|{cond}"))
            and (splits is None or k.split("|")[1] in splits)]
    return round(float(np.mean(vals)), 4) if vals else None
splits = sorted({k.split("|")[1] for k in per})
breakdown = {s: {c: {"v2": ep_mean("v2", c, {s}), "fixed_c2": ep_mean("fixed_c2", c, {s}),
                   "dpp_c2": ep_mean("dpp_c2", c, {s}), "fifo": ep_mean("fifo", c, {s})}
                for c in ("A", "B")} for s in splits}
print(f"[3] splits={splits}", flush=True)
for s in splits:
    for c in ("A", "B"):
        print(f"[3] {s} Cond{c}: {breakdown[s][c]}", flush=True)
rb_ep = {k: round(float(v["stats"]["mean_rb"]), 4) for k, v in per.items()
         if k in ("ep000|v35_val_N6_derated|A", "ep001|v35_val_N6_derated|A", "ep001|v35_val_N6_faulty|A")}
print(f"[3] per-episode mean_rb Cond A: {rb_ep}", flush=True)
print(f"[3] adaptivity: {full['action_adaptivity']}", flush=True)
print(f"[3] joint={full['joint_gain_score']:.4f} go_verdict={full['go_verdict']}", flush=True)
RECEIPT["full_val"] = {"table_A": {k: full.get(f"mean_{k}_A") for k in ("v2", "fixed_c2", "dpp_c2", "fifo", "rl_25")},
                       "table_B": {k: full.get(f"mean_{k}_B") for k in ("v2", "fixed_c2", "dpp_c2", "fifo", "rl_25")},
                       "joint_gain_score": full["joint_gain_score"], "go_verdict": full["go_verdict"],
                       "collapse_flag": full["action_adaptivity"]["collapse_flag"],
                       "std_dn_B": full["action_adaptivity"]["std_dn_B"],
                       "adaptivity": full["action_adaptivity"], "per_episode_mean_rb_A": rb_ep,
                       "per_split": breakdown}

# ---------------------------------------------------------------- 4. training curve
lines = [ln for ln in (RUN / "metrics.csv").read_text().strip().splitlines() if ln]
hdr = lines[0].split(",")
rows = [dict(zip(hdr, ln.split(","))) for ln in lines[1:]]
upd = [r for r in rows if r["step"] != "0" and r["approx_kl"]]
kl = np.array([float(r["approx_kl"]) for r in upd])
cf = np.array([float(r["clipfrac"]) for r in upd])
q = len(upd) // 4
quarters = [{"range": f"{i*q}-{(i+1)*q}", "median_kl": round(float(np.median(kl[i*q:(i+1)*q])), 6),
             "mean_clipfrac": round(float(np.mean(cf[i*q:(i+1)*q])), 4)} for i in range(4)]
ts = json.loads((RUN / "timing_summary.json").read_text())
png = RUN / "live_curves.png"
curve = {"n_updates": len(upd), "steady_state_total_sps": ts["steady_state_total_sps"],
         "train_wall_min": round(ts["wall_s"] / 60.0, 2),
         "quarters": quarters, "mean_clipfrac": round(float(cf.mean()), 4),
         "n_nan": int(np.sum(~np.isfinite(kl))),
         "ev_A_last": float(upd[-1]["ev_A"]), "ev_B_last": float(upd[-1]["ev_B"]),
         "log_std_rb_last": float(upd[-1]["log_std_rb"]), "log_std_node_last": float(upd[-1]["log_std_node"]),
         "live_curves_png_bytes": png.stat().st_size if png.exists() else 0}
print(f"[4] {curve}", flush=True)
RECEIPT["training_curve"] = curve

# ---------------------------------------------------------------- 5. integrity
import hashlib
guard = json.loads((ROOT / "v2/v1_freeze_guard.json").read_text(encoding="utf-8-sig"))
bad = [n for n, w in guard["models"].items()
       if hashlib.sha256((ROOT / "models" / n).read_bytes()).hexdigest().upper() != w.upper()]
print(f"[5] V1 freeze mismatches={len(bad)}/11", flush=True)
RECEIPT["integrity"] = {"v1_freeze_mismatches": bad,
                        "note": "no locked Test split is referenced anywhere in this audit"}
out = ROOT / "v2/reports/pilot_5m_v7_final_receipt.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(RECEIPT, indent=1))
print(f"[audit] DONE -> {out}", flush=True)
