"""V2-Phase 2B local verification + end-to-end smoke receipts.

Runs (exit 0 only if every check passes):
 1. Zero-step LogP identity (v2/tests/test_ppo_identity.py).
 2. 16,384-step PPO smoke (E=16, T=128, 2000-tick episodes) + --resume to
    20,480, asserting stability/health/validation/export-parity/resume.
 3. Kaggle kit audit (notebook nbformat + ast, dataset zip leakage + gitignore).
 4. V1 freeze + Phase-1 gates {1,2,3,5,7} on the unchanged kernel.

Receipts -> v2/reports/phase2_smoke_receipts.json
"""
import ast
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
RECEIPTS = ROOT / "v2" / "reports" / "phase2_smoke_receipts.json"
SMOKE_DIR = ROOT / "v2" / "runs" / "phase2_smoke"
receipts = {}
FAILS = []


def check(name, ok, **info):
    receipts[name] = {"status": "PASS" if ok else "FAIL", **info}
    print(f"[SMOKE] {name}: {'PASS' if ok else 'FAIL'} {json.dumps(info, default=float)[:400]}", flush=True)
    if not ok:
        FAILS.append(name)
    return ok


def run(cmd, tag):
    print(f"[run] {tag}: {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=str(ROOT))
    tail = (r.stdout or "")[-1500:] + (r.stderr or "")[-1500:]
    print(tail, flush=True)
    return r


def main():
    t0 = time.time()
    (ROOT / "v2" / "reports").mkdir(parents=True, exist_ok=True)
    # ---------------------------------------------------------------- 1 identity
    r = run(f'"{PY}" v2/tests/test_ppo_identity.py', "ppo identity")
    ident = json.loads((ROOT / "v2" / "reports" / "ppo_identity_receipt.json").read_text())
    check("zero_step_identity", r.returncode == 0 and ident["status"] == "PASS",
          max_logp_diff=ident["max_logp_diff"], zero_step_kl=ident["zero_step_kl"],
          zero_step_clipfrac=ident["zero_step_clipfrac"], max_value_diff=ident["max_value_diff"],
          mid_rollout_dones=ident["mid_rollout_dones"])
    # ---------------------------------------------------------------- 2 smoke
    if SMOKE_DIR.exists():
        for p in SMOKE_DIR.iterdir():
            if p.suffix in (".csv", ".pt", ".json"):
                p.unlink()
    base = (f'"{PY}" v2/train/train_recurrent_ppo.py --E 16 --T 128 --train-episode-ticks 2000 '
            f'--eval-every 8192 --val-fast-subset --smoke --run-dir "{SMOKE_DIR}"')
    r1 = run(base + " --steps 16384", "train 16,384")
    ck1 = SMOKE_DIR / "latest_checkpoint.pt"
    pop_before = None
    if ck1.exists():
        import torch
        ck = torch.load(str(ck1), map_location="cpu", weights_only=False)
        pop_before = ck["popart"]["mu"]
        ck["_backup_step"] = int(ck["step"])
    r2 = run(base + f' --steps 20480 --resume "{ck1}"', "resume -> 20,480")
    rows = []
    mpath = SMOKE_DIR / "metrics.csv"
    if mpath.exists():
        lines = [ln for ln in mpath.read_text().strip().splitlines() if ln]
        hdr = lines[0].split(",")
        rows = [dict(zip(hdr, ln.split(","))) for ln in lines[1:]]
    kls = [float(r["approx_kl"]) for r in rows if r.get("approx_kl") not in ("", None)]
    cfs = [float(r["clipfrac"]) for r in rows if r.get("clipfrac") not in ("", None)]
    ggs = [float(r["grad_gru"]) for r in rows if r.get("grad_gru") not in ("", None)]
    gns = [float(r["grad_node"]) for r in rows if r.get("grad_node") not in ("", None)]
    vals = [float(r[k]) for r in rows for k in ("val_A_v2", "val_B_v2") if r.get(k) not in ("", None)]
    exports = [float(r["export_parity"]) for r in rows if r.get("export_parity") not in ("", None)]
    med_kl = float(np.median(kls)) if kls else 9.9
    max_kl = float(np.max(kls)) if kls else 9.9
    mean_cf = float(np.mean(cfs)) if cfs else 9.9
    step0 = rows[0] if rows else {}
    step0_identity = abs(float(step0.get("val_A_v2", 1e9)) - float(step0.get("val_A_fixed_c2", -1e9)))
    pop_after = None
    if (SMOKE_DIR / "latest_checkpoint.pt").exists() and pop_before is not None:
        import torch
        pop_after = torch.load(str(SMOKE_DIR / "latest_checkpoint.pt"), map_location="cpu",
                               weights_only=False)["popart"]["mu"]
    pop_mu_ok = bool(pop_before and pop_after and all(
        abs(pop_after[k] - pop_before[k]) < 0.5 * abs(pop_before[k]) + 1.0 for k in pop_before))
    ok = (r1.returncode == 0 and r2.returncode == 0 and rows and len(rows) >= 10
          and med_kl <= 0.03 and max_kl <= 0.06 and mean_cf <= 0.30
          and min(ggs) > 0 and min(gns) > 0 and np.isfinite(ggs).all() and np.isfinite(gns).all()
          and len(vals) >= 2 and all(np.isfinite(vals)) and min(vals) > 0
          and exports and max(exports) < 1e-6 and step0_identity < 1e-6
          and pop_mu_ok
          and int(rows[-1].get("step", 0)) == 20480)
    check("ppo_smoke_16384_resume_20480", ok,
          n_updates=len(rows), median_kl=med_kl, max_kl=max_kl, mean_clipfrac=mean_cf,
          min_grad_gru=float(min(ggs)) if ggs else None, min_grad_node=float(min(gns)) if gns else None,
          val_nonzero=bool(vals and min(vals) > 0), step0_v2_vs_fixed_c2=step0_identity,
          export_parity_max=float(max(exports)) if exports else None,
          resumed_step=int(rows[-1].get("step", 0)) if rows else None,
          popart_restored=pop_mu_ok)
    # ---------------------------------------------------------------- 3 kaggle kit
    nb_path = ROOT / "v2" / "kaggle" / "kaggle_v2_pilot.ipynb"
    nb_ok, nb_cells = False, 0
    if nb_path.exists():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        nb_ok = nb.get("nbformat") == 4 and nb.get("nbformat_minor", 0) >= 4
        for c in nb.get("cells", []):
            if c.get("cell_type") == "code":
                ast.parse("".join(c["source"]))
                nb_cells += 1
    zpath = ROOT / "v2" / "kaggle" / "dist" / "edge-sched-v2-trainval.zip"
    zip_ok, n_entries, n_bad, comp_mb = False, 0, -1, 0.0
    if zpath.exists():
        with zipfile.ZipFile(zpath) as z:
            names = z.namelist()
        n_entries = len(names)
        bad = [n for n in names if any(t in n.lower() for t in
               ("test_n6", "crossnode", "ghent", "iot_sensor_test", "test_n64", "test_n100"))]
        n_bad = len(bad)
        comp_mb = round(zpath.stat().st_size / 1e6, 1)
        zip_ok = n_entries > 0 and n_bad == 0
    gi = subprocess.run(f'git check-ignore "{zpath}"', shell=True, capture_output=True, text=True, cwd=str(ROOT))
    check("kaggle_kit", nb_ok and nb_cells == 5 and zip_ok and gi.returncode == 0,
          notebook_nbformat_ast=bool(nb_ok), notebook_code_cells=nb_cells,
          zip_entries=n_entries, zip_compressed_mb=comp_mb, zip_test_leakage=n_bad,
          zip_gitignored=bool(gi.returncode == 0))
    # ---------------------------------------------------------------- 4 freeze + gates
    r = run(f'"{PY}" v2/tests/run_v2_phase1_gates.py 1 2 3 5 7', "phase-1 gates 1,2,3,5,7")
    rec = json.loads((ROOT / "v2" / "reports" / "phase1_gate_receipts.json").read_text())
    gate_status = {k: v.get("status") for k, v in rec.items() if isinstance(v, dict) and "status" in v}
    check("v1_freeze_and_gates", r.returncode == 0 and all(s == "PASS" for s in gate_status.values()),
          gates=gate_status)
    receipts["_meta"] = {"elapsed_s": round(time.time() - t0, 1), "fails": FAILS}
    RECEIPTS.write_text(json.dumps(receipts, indent=1, default=float))
    print(f"\nSMOKE: {'ALL PASS' if not FAILS else 'FAIL ' + str(FAILS)} ({RECEIPTS})")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
