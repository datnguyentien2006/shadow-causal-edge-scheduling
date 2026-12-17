"""Export SB3 PPO checkpoints to pure-Java-ready JSON (P3-3, D4).

Actor structure (MlpPolicy [64,64] tanh): obs -> Linear -> Tanh -> Linear -> Tanh
(latent) -> action_net -> logits (discrete) or mean (continuous Box(1)).
Weights exported verbatim (torch Linear [out,in] layout) as nested float lists.
Metadata includes the fixed observation scaling constants (no VecNormalize),
frame-stack layout (W=5, frame-major: oldest frame first, initial frame repeated),
action labels, validation score and source run/seed for provenance.
"""
import argparse
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[2]

PER_EDGE = ["connected", "newCount_C", "backCount_C", "inFlight_C", "newAge_60", "backAge_60",
            "newEmpty", "backEmpty", "spellAge_60", "hasLinkHistory", "lastDownDur_60",
            "sinceReconnect_60", "hasReconnect", "arrNew1s_C", "arrBack1s_C", "arrNew5s_C",
            "arrBack5s_C", "grantNew1s_C", "grantBack1s_C", "grantNew5s_C", "grantBack5s_C"]
GLOBALS = ["connectedFraction", "totalNew_C", "totalBack_C", "tokens_per_capacity_tick"]


def obs_feature_names(n_edges=6, stack=3, continuous=False):
    """Current stacked obs layout: W base frames (18 feats each, frame-major,
    obs_spec order) + prev-action encoding appended unstacked."""
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "ml" / "env"))
    from obs_spec import FEATURE_NAMES, FEATURE_NAMES_CONTINUOUS, BASE_DIM
    names = FEATURE_NAMES_CONTINUOUS if continuous else FEATURE_NAMES
    base = names[:BASE_DIM]
    prev = names[BASE_DIM:]
    return [f"frame{f}_{s}" for f in range(stack) for s in base] + list(prev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model-id", required=True, help="e.g. meta_ppo_balanced")
    ap.add_argument("--weights", default="best_model", choices=["best_model", "final_model"])
    ap.add_argument("--val-score", type=float, default=0.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    run_dir = ROOT / "results" / "rl" / args.run_dir
    meta = json.loads((run_dir / "train_meta.json").read_text())
    model = PPO.load(str(run_dir / f"{args.weights}.zip"), device="cpu")
    pol = model.policy
    linears = [m for m in pol.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    assert len(linears) == 2, f"expected 2 policy_net linears, got {len(linears)}"
    w = {}
    w["W0"] = linears[0].weight.detach().cpu().numpy().tolist()
    w["b0"] = linears[0].bias.detach().cpu().numpy().tolist()
    w["W1"] = linears[1].weight.detach().cpu().numpy().tolist()
    w["b1"] = linears[1].bias.detach().cpu().numpy().tolist()
    w["W_out"] = pol.action_net.weight.detach().cpu().numpy().tolist()
    w["b_out"] = pol.action_net.bias.detach().cpu().numpy().tolist()
    mode = meta["mode"]
    out_path = Path(args.out) if args.out else ROOT / "models" / f"{args.model_id}.json"
    doc = {
        "model_id": args.model_id,
        "source_run": args.run_dir,
        "weights_file": f"{args.weights}.zip",
        "action_type": "discrete" if mode == "discrete_meta" else "continuous",
        "mode": mode,
        "profile": meta["profile"],
        "macro_k": meta["macro_k"],
        "stack_size": int(meta.get("stack_size", 3)),
        "obs_dim": pol.observation_space.shape[0],
        "obs_feature_names": obs_feature_names(stack=int(meta.get("stack_size", 3)), continuous=(mode != "discrete_meta")),
        "obs_scale_constants": {
            "capacity_C": 1200.0, "dt_s": 0.1, "queue_divisor": "C",
            "age_divisor_s": 60.0, "age_clip_s": 600.0, "rate_windows_s": [1.0, 5.0],
            "rate_divisor": "window_seconds * C", "clip": [-10.0, 10.0],
            "frame_stacking": "W=3 consecutive macro-tick observations, oldest first, initial frame repeated at reset",
        },
        "clip_range": [float(model.clip_range(1.0))] if hasattr(model, "clip_range") else [0.2],
        "activation": "tanh",
        "net_arch": [64, 64],
        "action_labels": ["newfirst", "rl_25", "rl_50", "rl_75", "fifo", "drr"] if mode == "discrete_meta" else ["backfill_rate_frac"],
        "val_score": args.val_score,
        "train_seed": meta["seed"],
        "weights_layout": "torch Linear [out,in]; forward: tanh(tanh(x@W0.T+b0)@W1.T+b1)@W_out.T+b_out",
        "weights": w,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc))
    print("wrote", out_path, "obs_dim", doc["obs_dim"], "mode", mode)


if __name__ == "__main__":
    main()