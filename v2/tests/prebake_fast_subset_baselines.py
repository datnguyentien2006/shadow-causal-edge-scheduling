"""Pre-bake exact unified-kernel baselines for the stratified 16-slot fast subset.

Writes {"version": 3, "cache": {...}} into v2/eval/val_baselines_v1_exact.json
with all FIVE baselines (fifo, fixed_c2, dpp_c2, rl_25, rule_proactive) for every
{N6,N32} x {derated,faulty} x {Cond A,Cond B} slot (8 episodes x 2 conditions).
Strictly Val splits - the held-out test lock is enforced by
eval_val_v2.assert_no_test_path.

Run once: python v2/tests/prebake_fast_subset_baselines.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval"):
    sys.path.insert(0, str(ROOT / p))

import eval_val_v2 as V  # noqa: E402

PRE = ROOT / "v2/eval/val_baselines_v1_exact.json"
BASELINES = ["fifo", "fixed_c2", "dpp_c2", "rl_25", "rule_proactive"]


def main():
    eps = V._episodes(False, True, None)
    slots = [(ep, cond) for ep, _k in eps for cond in ("A", "B")]
    for ep, _ in slots:
        V.assert_no_test_path(ep)  # hard test-split lock
    print(f"fast-subset slots={len(slots)}: "
          f"{[f'{p.parent.name}/{p.name}|{c}' for p, c in slots]}", flush=True)
    cache = {}
    for b in BASELINES:
        for grp in V._chunks(slots, V.GROUP):
            res = V.run_group(grp, baseline=b)
            for (ep, cond), m in zip(grp, res):
                cache.setdefault(f"{ep.name}|{ep.parent.name}|{cond}", {})[b] = m["slaV3"]
            print(f"  {b}: ran {len(grp)} slots", flush=True)
    missing = [(k, b) for k in cache for b in BASELINES if b not in cache[k]]
    assert len(cache) == len(slots), f"cache slots {len(cache)} != {len(slots)}"
    assert not missing, missing
    PRE.write_text(json.dumps({"version": 3, "cache": cache}, indent=1))
    print(f"cache slots={len(cache)} x {len(BASELINES)} baselines -> {PRE}", flush=True)


if __name__ == "__main__":
    main()
