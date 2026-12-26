"""Laptop-safe, crash-proof local pilot runner for ShadowNet-V2.

Engineered for unattended 1-4 h runs on a Windows RTX 4050 laptop:
 - laptop-safe threads (leaves 2 logical CPUs free; the 2-Local shootout winner
   was cpu_8t: CPU beats the RTX 4050 for this tiny model),
 - atomic checkpoints every update (tmp -> os.replace) + best JSON export,
 - Ctrl+C: one press sets a stop flag, the current ~2 s update finishes,
   checkpoint is saved, curves are drawn, exit 0
   ("SAVED CLEANLY AT STEP X - RESUME WITH --resume-auto"),
 - --resume-auto restores model/optim/PopArt/curriculum/best and appends metrics,
 - live_curves.png (val A, val B, action adaptivity, KL/clipfrac) refreshed at eval.

Run (mini-pilot):
  python v2/train/run_local_pilot.py --run-dir v2/runs/local_minipilot_262k \
      --total-steps 262144 --eval-every 65536 --checkpoint-every 131072 \
      --seed 101 --val-fast-subset
Run (full 5M):
  python v2/train/run_local_pilot.py --run-dir v2/runs/local_5m --total-steps 5000000 \
      --eval-every 250000 --resume-auto --val-fast-subset
"""
import argparse
import json
import os
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def plot_curves(run_dir):
    """4-panel live_curves.png from metrics.csv + val_last_eval.json."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[local] matplotlib unavailable: {exc}", flush=True)
        return None
    mpath = run_dir / "metrics.csv"
    if not mpath.exists():
        return None
    lines = [ln for ln in mpath.read_text().strip().splitlines() if ln]
    hdr = lines[0].split(",")
    rows = [dict(zip(hdr, ln.split(","))) for ln in lines[1:]]

    def col(name):
        pts = []
        for r in rows:
            v = r.get(name, "")
            if v not in ("", "None"):
                try:
                    pts.append((float(r["step"]), float(v)))
                except ValueError:
                    pass
        return pts

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    ax = axes[0, 0]
    for k, style in (("val_A_v2", "o-"), ("val_A_fifo", "--"), ("val_A_fixed_c2", "--"), ("val_A_dpp_c2", ":")):
        p = col(k)
        if p:
            ax.plot([x for x, _ in p], [y for _, y in p], style, label=k)
    ax.set_title("Validation Cond A (lower is better)"); ax.legend(fontsize=7)
    ax = axes[0, 1]
    for k, style in (("val_B_v2", "o-"), ("val_B_fixed_c2", "--"), ("val_B_dpp_c2", ":")):
        p = col(k)
        if p:
            ax.plot([x for x, _ in p], [y for _, y in p], style, label=k)
    ax.set_title("Validation Cond B (lower is better)"); ax.legend(fontsize=7)
    ax = axes[1, 0]
    for k in ("approx_kl", "clipfrac"):
        p = col(k)
        if p:
            ax.plot([x for x, _ in p], [y for _, y in p], label=k)
    ax.axhline(0.015, ls="--", c="r", lw=0.8)
    ax.set_title("PPO stability (approx_kl / clipfrac)"); ax.legend(fontsize=7)
    ax = axes[1, 1]
    p = col("joint_gain_score")
    if p:
        ax.plot([x for x, _ in p], [y for _, y in p], "o-")
    ax.axhline(0.0, c="k", lw=0.8)
    ax.set_title("Joint gain score (higher is better)")
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    plt.tight_layout()
    out = run_dir / "live_curves.png"
    plt.savefig(out, dpi=110)
    plt.close(fig)
    return out


def regret_guarded_score(joint_gain_score, val_A_v2, val_B_v2, rpq_A, rpq_B):
    """V2.1 Regret-Guarded Selector score (shared formula).

    Benchmarks against Rule-Proactive-Queue on the stratified 16-slot Val
    subset -- the same formula train_recurrent_ppo.run_eval applies at every
    eval: guarded = joint - 2.0 * hinge, where the hinge sums the Cond A/B
    regression beyond a 0.30-pt tolerance behind Rule-Proactive-Queue.
    """
    pen = 2.0 * (max(0.0, float(val_A_v2) - (float(rpq_A) + 0.30))
                 + max(0.0, float(val_B_v2) - (float(rpq_B) + 0.30)))
    return float(joint_gain_score) - pen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--total-steps", type=int, default=5_000_000)
    ap.add_argument("--eval-every", type=int, default=250_000)
    ap.add_argument("--checkpoint-every", type=int, default=250_000)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--val-fast-subset", action="store_true")
    ap.add_argument("--resume-auto", action="store_true")
    ap.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--torch-threads", type=int, default=8)
    ap.add_argument("--E", type=int, default=32)
    ap.add_argument("--T", type=int, default=128)  # 4096 steps/update -> 128 updates per 524k
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--ent-start", type=float, default=0.0015)
    ap.add_argument("--ent-end", type=float, default=0.0005)
    ap.add_argument("--real-frac", type=float, default=0.6)
    ap.add_argument("--min-lr-ratio", type=float, default=0.12)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--num-minibatches", type=int, default=4)
    ap.add_argument("--train-episode-ticks", type=int, default=2000)
    ap.add_argument("--init-gain", type=float, default=0.0)
    ap.add_argument("--log-std-rb", type=float, default=-1.2)
    ap.add_argument("--log-std-node", type=float, default=-1.1)
    ap.add_argument("--no-include-n32-final", action="store_true",
                    help="skip the automatic full Validation (--include-n32) at completion")
    a = ap.parse_args()

    for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train", "v2/tests"):
        sys.path.insert(0, str(ROOT / p))
    os.environ.setdefault("NUMBA_NUM_THREADS", str(min(10, max(4, (os.cpu_count() or 4) - 2))))
    import train_recurrent_ppo as T

    def _sigint(_s, _f):
        T.STOP_REQUESTED = True
        print("\n[local] Ctrl+C received - finishing this update, then saving...", flush=True)

    signal.signal(signal.SIGINT, _sigint)
    run_dir = Path(a.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    mb = max(1, (a.T // a.seq_len) * a.E // max(1, a.num_minibatches))
    argv = ["train_recurrent_ppo.py", "--run-dir", str(run_dir), "--steps", str(a.total_steps),
            "--E", str(a.E), "--T", str(a.T), "--seq-len", str(a.seq_len), "--minibatch", str(mb),
            "--train-episode-ticks", str(a.train_episode_ticks), "--eval-every", str(a.eval_every),
            "--seed", str(a.seed), "--device", a.device, "--torch-threads", str(a.torch_threads),
            "--output-dir", str(run_dir), "--init-gain", str(a.init_gain),
            "--log-std-rb", str(a.log_std_rb), "--log-std-node", str(a.log_std_node),
            "--gamma", str(a.gamma), "--gae-lambda", str(a.gae_lambda),
            "--ent-start", str(a.ent_start), "--ent-end", str(a.ent_end),
            "--real-frac", str(a.real_frac), "--min-lr-ratio", str(a.min_lr_ratio),
            "--checkpoint-every", str(a.checkpoint_every)]
    if a.val_fast_subset:
        argv.append("--val-fast-subset")
    if a.resume_auto:
        argv.append("--resume-auto")
    sys.argv = argv
    # live_curves.png refreshed at every eval (non-blocking: exceptions are swallowed)
    T.EVAL_CALLBACK = lambda _step, _ev: plot_curves(run_dir)
    T.main()
    png = plot_curves(run_dir)
    wall = json.loads((run_dir / "timing_summary.json").read_text()) if (run_dir / "timing_summary.json").exists() else {}
    step = int(wall.get("steps", 0))
    sps = wall.get("steady_state_total_sps")
    print(f"\n[local] steps={step} steady_state_total_sps={sps} "
          f"projected_5M_minutes={(5_000_000 / sps / 60.0) if sps else float('nan'):.1f}")
    if png:
        print(f"[local] curves -> {png}")
    if step >= a.total_steps:
        ev = json.loads((run_dir / "val_last_eval.json").read_text())
        if (not a.no_include_n32_final) and (run_dir / "best_joint_model.json").exists():
            # automatic FULL Validation on the best exported policy at completion
            import eval_val_v2
            pol = eval_val_v2.load_policy(run_dir / "best_joint_model.json")
            ev = eval_val_v2.evaluate(pol, run_dir=None, include_n32=True,
                                      cache=eval_val_v2.load_cache(run_dir), verbose=False)
            (run_dir / "final_full_val_report.json").write_text(json.dumps(ev, indent=1))
            print(f"[local] final full Validation (--include-n32) -> {run_dir / 'final_full_val_report.json'}", flush=True)
        print("\n" + "=" * 66)
        print("V2-PHASE 2 GO / NO-GO GATE VERDICT:", "GO" if ev.get("go_verdict") else "NO-GO")
        print(f"  Cond A v2={ev.get('mean_v2_A'):.3f} best_base="
              f"{min(ev.get('mean_fifo_A', 1e9), ev.get('mean_rl_25_A', 1e9), ev.get('mean_fixed_c2_A', 1e9)):.3f}")
        print(f"  Cond B v2={ev.get('mean_v2_B'):.3f} fixed={ev.get('mean_fixed_c2_B'):.3f} dpp={ev.get('mean_dpp_c2_B'):.3f}")
        print(f"  joint_gain_score={ev.get('joint_gain_score'):.3f} collapse_flag={ev['action_adaptivity']['collapse_flag']}")
        if ev.get("mean_rule_proactive_A") is not None:
            _gs = regret_guarded_score(ev.get("joint_gain_score", 0.0), ev.get("mean_v2_A", 1e9),
                                       ev.get("mean_v2_B", 1e9), ev["mean_rule_proactive_A"],
                                       ev["mean_rule_proactive_B"])
            print(f"  Rule-Proactive-Queue A={ev.get('mean_rule_proactive_A'):.3f} "
                  f"B={ev.get('mean_rule_proactive_B'):.3f} regret_guarded_score={_gs:.3f}")
        print("=" * 66)


if __name__ == "__main__":
    main()

