"""Sequential Phase-4 ablation training runner (primary-owned execution).

Jobs (per seed): nohist / nooutage / nooccobs (mode param_edge, balanced)
+ meta6 (mode discrete_meta, no ablation, run_name meta_ppo6_s{seed}).
Each job calls train_duel.train_one(run_name, mode, seed, 250000, 4,
deadline_s=2700, ablation=...) — if the installed train_one does not yet
accept the ablation kwarg (plumbing owned by primary in train_duel.py:
make_env_fn/train_one must thread ablation into BackfillSchedulingEnv),
falls back to the no-kwarg call with a WARNING.  On success writes
results/rl/<run_name>/DONE.json {run_name, seed, ablation, mode, wall_s,
best, ts}; aborted_watchdog runs print FAIL and get no DONE.json.
--resume skips jobs whose DONE.json exists.  --dry-run prints the job
list without training (smoke).
"""
import argparse
import inspect
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "ml" / "env"))
from train_duel import train_one  # noqa: E402

OUT = ROOT / "results" / "rl"
JOBS = [  # (key, ablation, mode, run_name_template)
    ("nohist", "nohist", "param_edge", "abl_nohist_s{seed}"),
    ("nooutage", "nooutage", "param_edge", "abl_nooutage_s{seed}"),
    ("nooccobs", "nooccobs", "param_edge", "abl_nooccobs_s{seed}"),
    ("meta6", None, "discrete_meta", "meta_ppo6_s{seed}"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--ablations", default=None,
                    help="comma subset of job keys: nohist,nooutage,nooccobs,meta6 (default all)")
    ap.add_argument("--seeds", default="101,202,303")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    wanted = None
    if args.ablations:
        wanted = {x.strip() for x in args.ablations.split(",") if x.strip()}
    jobs = []
    for seed in seeds:
        for key, ablation, mode, tmpl in JOBS:
            if wanted is not None and key not in wanted:
                continue
            jobs.append((key, ablation, mode, tmpl.format(seed=seed), seed))
    _supports_ablation = "ablation" in inspect.signature(train_one).parameters
    if not _supports_ablation:
        print("[abl] WARNING train_one has no ablation kwarg yet; calling without it "
              "(ablation will NOT be applied) until primary adds train_duel plumbing", flush=True)
    for key, ablation, mode, run_name, seed in jobs:
        run_dir = OUT / run_name
        done_path = run_dir / "DONE.json"
        if args.resume and done_path.exists():
            print(f"[abl] skip done {run_name}", flush=True)
            continue
        print(f"[abl] job {run_name} key={key} mode={mode} ablation={ablation} seed={seed}", flush=True)
        if args.dry_run:
            print(f"[abl] dry-run: would train {run_name}", flush=True)
            continue
        t0 = time.time()
        try:
            if _supports_ablation:
                meta = train_one(run_name, mode, seed, 250000, 4, deadline_s=2700, ablation=ablation)
            else:
                try:
                    meta = train_one(run_name, mode, seed, 250000, 4, deadline_s=2700, ablation=ablation)
                except TypeError:
                    print(f"[abl] WARNING TypeError on ablation kwarg for {run_name}; "
                          f"retrying without ablation kwarg", flush=True)
                    meta = train_one(run_name, mode, seed, 250000, 4, deadline_s=2700)
        except TypeError:
            print(f"[abl] WARNING train_one rejected ablation kwarg for {run_name}; "
                  f"retrying without it", flush=True)
            meta = train_one(run_name, mode, seed, 250000, 4, deadline_s=2700)
        wall = time.time() - t0
        if isinstance(meta, dict) and meta.get("aborted_watchdog"):
            print(f"[abl] FAIL {run_name} aborted_watchdog (no DONE.json)", flush=True)
            continue
        if not isinstance(meta, dict):
            mp = run_dir / "train_meta.json"
            meta = json.loads(mp.read_text()) if mp.exists() else {}
        if meta.get("aborted_watchdog"):
            print(f"[abl] FAIL {run_name} aborted_watchdog (no DONE.json)", flush=True)
            continue
        done_doc = {
            "run_name": run_name, "seed": seed, "ablation": ablation, "mode": mode,
            "wall_s": float(meta.get("wall_s", wall)),
            "best": meta.get("best_val_reward_subset"),
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        run_dir.mkdir(parents=True, exist_ok=True)
        done_path.write_text(json.dumps(done_doc, indent=2))
        print(f"[abl] DONE {run_name} wall={done_doc['wall_s']:.0f}s best={done_doc['best']}", flush=True)


if __name__ == "__main__":
    main()