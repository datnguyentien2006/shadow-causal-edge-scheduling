"""Full Validation snapshot (--include-n32) of a trained policy -> JSON receipt.

Run: python v2/tests/snapshot_v7_full_val.py <model.json> <run_dir> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train"):
    sys.path.insert(0, str(ROOT / p))

import eval_val_v2  # noqa: E402

model = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "v2/runs/local_calib_524k_v7/best_joint_model.json")
run_dir = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "v2/runs/local_calib_524k_v7")
out_path = sys.argv[3] if len(sys.argv) > 3 else str(ROOT / "v2/reports/v7_524k_full_val_snapshot.json")

pol = eval_val_v2.load_policy(model)
cache = eval_val_v2.load_cache(run_dir)
# run_dir=None: never clobber the training run's val_last_eval.json
res = eval_val_v2.evaluate(pol, run_dir=None, include_n32=True, fast_subset=False, cache=cache, verbose=False)
per = res["per_episode"]


def mean_of(names, field):
    vals = [v[field] for k, v in per.items() if k.split("|")[1] in names]
    return float(np.mean(vals)) if vals else float("nan")


table = {}
for cond in ("A", "B"):
    table[cond] = {"v2": res.get(f"mean_v2_{cond}"), "fixed_c2": res.get(f"mean_fixed_c2_{cond}"),
                   "dpp_c2": res.get(f"mean_dpp_c2_{cond}"), "fifo": res.get(f"mean_fifo_{cond}"),
                   "rl_25": res.get(f"mean_rl_25_{cond}")}
n32 = {}
for cond in ("A", "B"):
    n32[cond] = {b: mean_of({"v35_val_N32_derated", "v35_val_N32_faulty"}, b)
                 for b in ("v2", "fixed_c2", "dpp_c2", "fifo")}
rb_sep = {}
for key in ("ep000|v35_val_N6_derated|A", "ep001|v35_val_N6_faulty|A", "ep001|v35_val_N6_derated|A"):
    if key in per:
        rb_sep[key] = round(float(per[key]["stats"]["mean_rb"]), 4)
receipt = {"model": model, "n_slots": res["n_slots"], "timing": res["timing"],
           "table_all_val": table, "n32_generalization": n32,
           "joint_gain_score": res["joint_gain_score"], "go_verdict": res["go_verdict"],
           "gain_A_pct": res["gain_A_pct"], "gain_B_pct": res["gain_B_pct"],
           "adaptivity": res["action_adaptivity"], "mean_rb_condA_per_episode": rb_sep,
           "collapse_flag": res["action_adaptivity"]["collapse_flag"]}
Path(out_path).parent.mkdir(parents=True, exist_ok=True)
Path(out_path).write_text(json.dumps(receipt, indent=1))
print(json.dumps(receipt, indent=1))
