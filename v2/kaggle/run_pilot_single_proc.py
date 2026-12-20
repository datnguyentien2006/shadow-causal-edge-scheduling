"""Single-process pilot/canary runner: preflight + training (+ resume) + receipt.

Everything runs in ONE Python process so Numba compiles each kernel signature
at most once; `--resume-smoke-steps` resumes inside the same process to prove
the --resume path without a second JIT compile.

Usage:
  python v2/kaggle/run_pilot_single_proc.py --total-steps 16384 --resume-smoke-steps 4096 \
      --num-envs 32 --rollout-steps 128 --seq-len 32 --num-minibatches 4 \
      --train-episode-ticks 2000 --eval-every 8192 --val-fast-subset --device cpu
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
    ap.add_argument("--total-steps", "--steps", dest="total_steps", type=int, default=5_000_000)
    ap.add_argument("--resume-smoke-steps", type=int, default=0)
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--rollout-steps", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--num-minibatches", type=int, default=4)
    ap.add_argument("--train-episode-ticks", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=500_000)
    ap.add_argument("--val-fast-subset", action="store_true")
    ap.add_argument("--max-wall-hours", type=float, default=0.0)
    ap.add_argument("--health-abort-step", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--preflight", default="identity", choices=["identity", "none"])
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
    torch.set_num_threads(2 if (cuda and a.device != "cpu") else 1)
    out = Path(a.output_dir) if a.output_dir else (
        Path("/kaggle/working/output") if Path("/kaggle/working").exists()
        else ROOT / "v2" / "runs" / "pilot_single")
    out.mkdir(parents=True, exist_ok=True)
    run_dir = out / "runs" / "pilot_full_s101"
    print(f"[pilot] data_root={data_root} cuda={cuda} device={a.device} out={out}", flush=True)

    receipt = {"commit": os.popen("git -C \"%s\" rev-parse HEAD" % ROOT).read().strip()
               if (ROOT / ".git").exists() else "",
               "data_root": str(data_root), "device_requested": a.device,
               "cuda_available": bool(cuda), "total_steps": a.total_steps,
               "resume_smoke_steps": a.resume_smoke_steps,
               "geometry": {"E": a.num_envs, "T": a.rollout_steps, "seq_len": a.seq_len,
                            "num_minibatches": a.num_minibatches,
                            "chunks_per_minibatch": (a.rollout_steps // a.seq_len) * a.num_envs // a.num_minibatches},
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")}

    if a.preflight == "identity":
        import test_ppo_identity
        tp = time.time()
        test_ppo_identity.main()
        ident = json.loads((ROOT / "v2" / "reports" / "ppo_identity_receipt.json").read_text())
        assert ident["status"] == "PASS", ident
        receipt["preflight_s"] = round(time.time() - tp, 2)
        receipt["preflight"] = {k: ident[k] for k in ("max_logp_diff", "zero_step_kl",
                                                     "zero_step_clipfrac", "max_value_diff")}

    import train_recurrent_ppo as T
    mb_chunks = max(1, ((a.rollout_steps // a.seq_len) * a.num_envs) // max(1, a.num_minibatches))
    common = ["--run-dir", str(run_dir), "--output-dir", str(out),
              "--E", str(a.num_envs), "--T", str(a.rollout_steps), "--seq-len", str(a.seq_len),
              "--train-episode-ticks", str(a.train_episode_ticks), "--eval-every", str(a.eval_every),
              "--variant", a.variant, "--seed", str(a.seed), "--lr", str(a.lr),
              "--epochs", str(a.epochs), "--minibatch", str(mb_chunks),
              "--device", a.device, "--resume-auto"]
    if a.val_fast_subset:
        common.append("--val-fast-subset")
    if a.max_wall_hours > 0:
        common += ["--max-wall-hours", str(a.max_wall_hours)]
    if a.health_abort_step > 0:
        common += ["--health-abort-step", str(a.health_abort_step)]

    def leg(steps, extra):
        sys.argv = ["train_recurrent_ppo.py"] + common + ["--steps", str(steps)] + extra
        T.main()
        tp = json.loads((run_dir / "timing_summary.json").read_text())
        return tp

    tt = time.time()
    leg1 = leg(a.total_steps, [])
    receipt["train_s"] = round(time.time() - tt, 2)
    receipt["phases_leg1"] = leg1
    if a.resume_smoke_steps > 0:
        tr = time.time()
        leg2 = leg(a.total_steps + a.resume_smoke_steps, [])
        receipt["resume_s"] = round(time.time() - tr, 2)
        receipt["phases_resume"] = leg2
        receipt["resume_pass"] = bool(leg2["steps"] == a.resume_smoke_steps)

    best = run_dir / "best_joint_model.json"
    if best.exists():
        from json_codec import load_from_json
        ref, _doc = load_from_json(str(best))
        import numpy as np
        lp = ref.forward(np.random.randn(2, 18), np.random.randn(2, 6, 10), np.ones((2, 6)),
                         np.zeros((2, 32)))
        receipt["best_model_forward_ok"] = bool(np.isfinite(lp["delta_n"]).all())
    receipt["n_env_steps"] = a.total_steps + max(0, a.resume_smoke_steps)
    receipt["wall_s"] = round(time.time() - t0, 1)
    receipt["status"] = "PASS"
    (out / "canary_receipt.json").write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt, indent=1), flush=True)


if __name__ == "__main__":
    main()
