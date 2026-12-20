"""Single-process pilot runner: preflight + training + final eval + artifacts.

Runs everything in ONE Python process so Numba compiles each kernel signature
at most once (the canary v3/v4 lesson: multiple subprocess invocations re-JIT
the same kernels and dominate wall-clock on Kaggle's 4-vCPU workers).

Usage:
  python v2/kaggle/run_pilot_single_proc.py                 # 5M-step pilot
  python v2/kaggle/run_pilot_single_proc.py --smoke-steps 4096   # 30 s dry-run
"""
import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def resolve_data_root():
    """Return a dir X with X/traces/... (V2_DATA_ROOT, local data/, or /kaggle/input)."""
    env = os.environ.get("V2_DATA_ROOT")
    if env and (Path(env) / "traces").is_dir():
        return Path(env)
    if (ROOT / "data" / "traces").is_dir():
        return ROOT / "data"
    for cand in Path("/kaggle/input").glob("**/v1_v2_train_nominal"):
        traces = cand.parent
        shim = Path("/kaggle/working/v2_data")
        (shim / "traces").parent.mkdir(parents=True, exist_ok=True)
        if not (shim / "traces").exists():
            os.symlink(traces, shim / "traces")
        return shim
    for z in Path("/kaggle/input").glob("**/*trainval*.zip"):
        dest = Path("/kaggle/working/v2_data/traces")
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dest)
        return dest.parent
    raise SystemExit("edge-sched-v2-trainval dataset not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.time()
    data_root = resolve_data_root()
    os.environ["V2_DATA_ROOT"] = str(data_root)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    os.environ.setdefault("NUMBA_NUM_THREADS", str(min(4, os.cpu_count() or 1)))
    for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train", "v2/tests"):
        sys.path.insert(0, str(ROOT / p))
    import torch
    cuda = torch.cuda.is_available()
    torch.set_num_threads(2 if cuda else 1)
    out = Path(a.out) if a.out else (Path("/kaggle/working/output") if Path("/kaggle/working").exists()
                                    else ROOT / "v2" / "runs" / "pilot_single")
    out.mkdir(parents=True, exist_ok=True)
    run_dir = out / "runs" / "pilot_full_s101"
    print(f"[pilot] data_root={data_root} cuda={cuda} out={out}", flush=True)
    # ---- preflight in-process (identity test writes its receipt) ----
    import test_ppo_identity
    try:
        test_ppo_identity.main()
        preflight = json.loads((ROOT / "v2" / "reports" / "ppo_identity_receipt.json").read_text())
        assert preflight["status"] == "PASS"
    except SystemExit:
        raise SystemExit("PREFLIGHT FAILED: identity test")
    # ---- training in-process ----
    import train_recurrent_ppo
    steps = a.smoke_steps if a.smoke_steps else 5_000_000
    argv = ["train_recurrent_ppo.py", "--run-dir", str(run_dir), "--steps", str(steps),
            "--resume-auto", "--max-wall-hours", "9.5", "--output-dir", str(out),
            "--eval-every", str(min(500_000, max(2048, steps // 2))), "--val-fast-subset"]
    if a.smoke_steps:
        argv += ["--smoke", "--E", "8", "--T", "32"]
    sys.argv = argv
    train_recurrent_ppo.main()
    # ---- final full validation (best JSON) + artifacts ----
    eval_doc = {}
    best = run_dir / "best_joint_model.json"
    if best.exists() and not a.smoke_steps:
        import eval_val_v2
        pol = eval_val_v2.load_policy(best)
        eval_doc = eval_val_v2.evaluate(pol, run_dir=run_dir, include_n32=True,
                                       cache=eval_val_v2.load_cache(run_dir), verbose=False)
    zpath = out / "v2_pilot_artifacts.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob("*"):
            if p.is_file() and p != zpath and p.suffix in (".json", ".csv", ".png", ".pt"):
                z.write(p, arcname=str(p.relative_to(out)))
    summary = {"smoke_steps": a.smoke_steps, "steps_run": steps, "cuda": bool(cuda),
               "preflight": preflight["status"], "final_eval_joint": eval_doc.get("joint_gain_score"),
               "artifacts": str(zpath), "wall_s": round(time.time() - t0, 1)}
    (out / "pilot_launch_receipt.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
