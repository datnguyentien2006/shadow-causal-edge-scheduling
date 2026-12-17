#!/usr/bin/env python3
"""Audit Java vs Python-twin SLA-v3 results (Phase 5A-TURBO Step 1/3 support).

Matches rows on (split, condition, episode_id, controller, seed) restricted to core
controllers present on BOTH sides, then reports per-pair SLA-v3 differences, correlation
(Pearson r + Spearman rho), per-(split,cond,episode) argmin-controller agreement, and
conservation errors. Gates (printed, enforced only with --strict):
mean abs % diff <= 1, r > 0.995, rho > 0.995, argmin agreement == 100%.

Inputs:
  --java   Java-side results CSV in twin schema (default
           results/p5a/test_results_java_preserved.csv)
  --twin   Twin-side results CSV in twin schema (default results/p5a/test_results_twin.csv;
           use --twin results/p5a/spotcheck_numba.csv for spot-check subset audits)
  --spotcheck-java-dir <dir>  optional: recursively finds raw Java *_run.csv summaries,
           maps them into twin schema (slaV3 from pillars; bd=delivBack/genBack with
           bd=1.0 when genBack==0; generated/delivered/queued/dropped likewise), and
           merges them into the Java side. --spotcheck-cond A|B (required with the dir)
           applies to all files in it (run per-condition dirs). Controller comes from
           the summary 'policy' column (param_edge maps to fixed_c2 only with
           --spotcheck-fixed-c2); seed from the 'seed' column (filename s<seed> fallback);
           split/episode_id parsed from 'scenario' ('<split>_<epNNN>').
  --out    audit CSV path (one row per matched pair)
"""
import argparse
import csv
import glob
import math
import os
import statistics
import sys
from collections import defaultdict

CORE_CONTROLLERS = {
    "param_edge_mlp", "dpp_c2", "fixed_c2", "dpp_buf_fixed",
    "tuned_v3", "fifo", "rl_25",
}


def _f(row, col, default=0.0):
    try:
        v = row.get(col, "")
        return float(v) if v not in ("", None) else default
    except (TypeError, ValueError):
        return default


def sla_v3_from_raw(row):
    """SLA v3 pillars from a raw Java _run.csv row (twin schema mirror)."""
    gen_back = _f(row, "genBack")
    bd = (_f(row, "delivBack") / gen_back) if gen_back > 0 else 1.0
    fresh = (_f(row, "newDelayMean") / 0.5 + _f(row, "newDelayP95") / 2.0
             + 25.0 * _f(row, "freshSloMissRate"))
    back = (_f(row, "backDelayMean") / 30.0 + _f(row, "backDelayP95") / 60.0
            + _f(row, "drainMean") / 30.0)
    off = 150.0 * _f(row, "plrOffline")
    on = 150.0 * _f(row, "plrOnline")
    undel = 50.0 * (1.0 - bd)
    return fresh + back + off + on + undel


def conservation_raw(row):
    generated = _f(row, "genNew") + _f(row, "genBack")
    delivered = _f(row, "delivNew") + _f(row, "delivBack")
    queued = _f(row, "leftNew") + _f(row, "leftBack")
    if row.get("droppedNew") not in (None, "") or row.get("droppedBack") not in (None, ""):
        dropped = _f(row, "droppedNew") + _f(row, "droppedBack")
    else:
        dropped = _f(row, "droppedOffline") + _f(row, "droppedOnline")
    return generated - delivered - queued - dropped


def load_twin_schema(path):
    """Rows keyed (split,condition,episode_id,controller,seed) from a twin-schema CSV."""
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            key = (r.get("split", ""), r.get("condition", ""), r.get("episode_id", ""),
                   r.get("controller", ""), str(r.get("seed", "")).strip())
            out[key] = r
    return out


def load_spotcheck_java(d, cond, fixed_c2, twin_mlp_seed="101"):
    """Merge raw Java *_run.csv summaries under dir into twin-schema keyed rows."""
    out = {}
    for path in sorted(glob.glob(os.path.join(d, "**", "*_run.csv"), recursive=True)):
        with open(path, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                scenario = (r.get("scenario") or "").strip()
                if "_ep" in scenario:
                    split, ep_tail = scenario.rsplit("_ep", 1)
                    episode_id = f"{split}/ep{ep_tail}"
                else:
                    split, episode_id = scenario, scenario
                controller = (r.get("policy") or "").strip()
                # Spotcheck design mapping (Java spot summaries carry sim seed 0; twin
                # spotcheck labels the MLP by training seed and baselines as 'fixed'):
                if controller == "param_edge_mlp":
                    seed = twin_mlp_seed
                elif controller == "dpp_c2" or controller == "dpp_buf_fixed":
                    seed = "fixed"
                elif controller == "param_edge":
                    if not fixed_c2:
                        continue  # param_edge without --spotcheck-fixed-c2: skip row
                    controller = "fixed_c2"
                    seed = "fixed"
                else:
                    seed = str(r.get("seed", "")).strip()
                    if not seed:
                        import re
                        m = re.search(r"_s(\d+)_", os.path.basename(path))
                        seed = m.group(1) if m else "fixed"
                key = (split, cond, episode_id, controller, seed)
                out[key] = {
                    "slaV3": sla_v3_from_raw(r),
                    "conservation_err": conservation_raw(r),
                }
    return out


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return float("nan")
    return sxy / math.sqrt(sxx * syy)


def ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0  # 1-based average rank
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman(xs, ys):
    if len(xs) < 2:
        return float("nan")
    return pearson(ranks(xs), ranks(ys))


def pctile(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    idx = int(round(q * (len(sorted_vals) - 1)))
    return sorted_vals[max(0, min(len(sorted_vals) - 1, idx))]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Java vs twin SLA-v3 audit")
    ap.add_argument("--java", default="results/p5a/test_results_java_preserved.csv")
    ap.add_argument("--twin", default="results/p5a/test_results_twin.csv")
    ap.add_argument("--spotcheck-java-dir", default=None)
    ap.add_argument("--spotcheck-cond", choices=["A", "B"], default=None)
    ap.add_argument("--spotcheck-fixed-c2", action="store_true",
                    help="map spotcheck policy 'param_edge' to controller 'fixed_c2'")
    ap.add_argument("--out", default="results/p5a/java_vs_twin_audit.csv")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any gate fails")
    args = ap.parse_args(argv)

    if not os.path.exists(args.twin):
        print(f"ERROR: twin file not found: {args.twin} "
              f"(produce it first, or pass --twin results/p5a/spotcheck_numba.csv)",
              file=sys.stderr)
        return 2
    if not os.path.exists(args.java):
        print(f"ERROR: java file not found: {args.java}", file=sys.stderr)
        return 2

    java = load_twin_schema(args.java)
    twin = load_twin_schema(args.twin)
    if args.spotcheck_java_dir:
        if not args.spotcheck_cond:
            print("ERROR: --spotcheck-java-dir requires --spotcheck-cond A|B", file=sys.stderr)
            return 2
        _mlp_seeds = {k[4] for k in twin if k[3] == "param_edge_mlp"}
        _mlp_seed = next(iter(_mlp_seeds)) if len(_mlp_seeds) == 1 else "101"
        spot = load_spotcheck_java(args.spotcheck_java_dir, args.spotcheck_cond,
                                    args.spotcheck_fixed_c2, _mlp_seed)
        java.update(spot)
        print(f"spotcheck: merged {len(spot)} raw Java summary rows (cond={args.spotcheck_cond})")

    # Restrict to core controllers present on BOTH sides.
    def core(d):
        return {k: v for k, v in d.items() if k[3] in CORE_CONTROLLERS}
    java, twin = core(java), core(twin)
    shared_controllers = {k[3] for k in java} & {k[3] for k in twin}
    keys = sorted(k for k in java if k in twin and k[3] in shared_controllers)
    if not keys:
        print("ERROR: no matched (split,condition,episode_id,controller,seed) core rows "
              "between java and twin inputs", file=sys.stderr)
        return 2

    rows = []
    cons_j_bad = cons_t_bad = 0
    for k in keys:
        jv, tv = float(java[k]["slaV3"]), float(twin[k]["slaV3"])
        diff = jv - tv
        pct = abs(diff) / abs(tv) * 100.0 if tv != 0 else float("nan")
        cj = _f(java[k], "conservation_err", float("nan"))
        ct = _f(twin[k], "conservation_err", float("nan"))
        if math.isfinite(cj) and abs(cj) > 0.5:
            cons_j_bad += 1
        if math.isfinite(ct) and abs(ct) > 0.5:
            cons_t_bad += 1
        rows.append({
            "split": k[0], "condition": k[1], "episode_id": k[2], "controller": k[3],
            "seed": k[4], "engine_java_sla": jv, "engine_twin_sla": tv,
            "sla_diff": diff, "sla_abs_pct_diff": pct,
            "conservation_java": cj, "conservation_twin": ct,
        })

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    js = [r["engine_java_sla"] for r in rows]
    ts = [r["engine_twin_sla"] for r in rows]
    diffs = [r["sla_diff"] for r in rows]
    pcts = sorted(r["sla_abs_pct_diff"] for r in rows if math.isfinite(r["sla_abs_pct_diff"]))
    mean_signed = sum(diffs) / len(diffs)
    mean_abs_pct = sum(pcts) / len(pcts) if pcts else float("nan")
    p95_pct = pctile(pcts, 0.95)
    max_pct = pcts[-1] if pcts else float("nan")
    r_pear = pearson(js, ts)
    r_spear = spearman(js, ts)

    # Per-(split,cond,episode) argmin agreement + mean pairwise Spearman across controllers.
    groups = defaultdict(list)
    for r in rows:
        groups[(r["split"], r["condition"], r["episode_id"])].append(r)
    n_groups = [g for g in groups.values() if len(g) >= 2]
    agree = 0
    pair_rhos = []
    for g in n_groups:
        aj = min(g, key=lambda r: r["engine_java_sla"])["controller"]
        at = min(g, key=lambda r: r["engine_twin_sla"])["controller"]
        if aj == at:
            agree += 1
        pair_rhos.append(spearman([r["engine_java_sla"] for r in g],
                                  [r["engine_twin_sla"] for r in g]))
    argmin_agree = (agree / len(n_groups) * 100.0) if n_groups else float("nan")
    _finite_rhos = [x for x in pair_rhos if math.isfinite(x)]
    mean_pair_rho = (sum(_finite_rhos) / len(_finite_rhos)) if _finite_rhos else float("nan")

    gates = {
        "mean_abs_pct<=1": mean_abs_pct <= 1.0,
        "pearson_r>0.995": r_pear > 0.995,
        "spearman_rho>0.995": r_spear > 0.995,
        "argmin_agreement==100%": (len(n_groups) == 0) or (argmin_agree == 100.0),
    }
    verdict = "PASS" if all(gates.values()) else "FAIL"

    print(f"n_matched={len(rows)} controllers={sorted(shared_controllers)}")
    print(f"mean_signed_diff={mean_signed:.6f} mean_abs_pct={mean_abs_pct:.4f} "
          f"p95_abs_pct={p95_pct:.4f} max_abs_pct={max_pct:.4f}")
    print(f"pearson_r={r_pear:.6f} spearman_rho={r_spear:.6f}")
    if not n_groups:
        print("argmin_agreement=n/a (no multi-controller groups)")
    else:
        print(f"argmin_agreement={argmin_agree:.2f}% over {len(n_groups)} groups; "
          f"mean_pairwise_spearman={mean_pair_rho:.6f}")
    print(f"conservation_errors java={cons_j_bad} twin={cons_t_bad} (|err|>0.5 counts)")
    for name, ok in gates.items():
        print(f"gate {name}: {'PASS' if ok else 'FAIL'}")
    print(f"VERDICT: {verdict}" + ("" if verdict == "PASS" else " (see gates above)"))
    if args.out:
        print(f"wrote {args.out}")

    if args.strict and verdict != "PASS":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())