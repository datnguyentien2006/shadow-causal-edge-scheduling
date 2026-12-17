"""Baseline snapshot on real Val/Test trace episodes (Phase 2 deliverable).

Runs Java iFogSim2 for fifo/rr/ratelimit/newfirst/adaptive on
v1_v2_val/ep000 and v1_v2_test/ep000 (+ crossnode + ghent ep000 for context)
into results/trace_baseline/ and prints a compact comparison table.
Reuses the exact classpath/java of run.ps1. Deterministic (seed 0).
"""
import csv
import glob
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EPISODES = ["data/traces/v1_v2_val/ep000", "data/traces/v1_v2_test/ep000",
            "data/traces/v1_v2_crossnode_test/ep000", "data/traces/v1_v3_unseen_outage_test/ep000"]
POLICIES = ["fifo", "rr", "ratelimit", "newfirst", "adaptive"]
JAVA = ROOT / "tools" / "jdk-21.0.12.1+1" / "bin" / "java.exe"
OUT = ROOT / "results" / "trace_baseline"


def cp():
    jars = sorted(glob.glob(str(ROOT / "iFogSim2-vendor" / "jars" / "**" / "*.jar"), recursive=True))
    return ";".join([str(ROOT / "sim" / "build" / "classes"), str(ROOT / "sim" / "build" / "vendor")] + jars)


def main():
    rows = []
    for ep_rel in EPISODES:
        ep_abs = str((ROOT / ep_rel).resolve())
        label = "_".join(Path(ep_rel).parts[1:3])
        out_dir = OUT / label
        out_dir.mkdir(parents=True, exist_ok=True)
        for pol in POLICIES:
            f = out_dir / f"run_trace_s0_{pol}_run.csv"
            if not f.exists():
                r = subprocess.run([str(JAVA), "-Xmx2g", f"-Dbackfill.traceDir={ep_abs}", "-cp", cp(),
                                    "backfill.run.RunMain", pol, "trace", "0", str(out_dir)],
                                   capture_output=True, text=True, cwd=ROOT, timeout=1200)
                assert r.returncode == 0, r.stdout + r.stderr
            with open(f, newline="") as fh:
                row = next(csv.DictReader(fh))
            row["episode"] = label
            row["backDelivered"] = int(row["delivBack"]) / max(1, int(row["genBack"]))
            rows.append(row)
            print(f"[{label}] {pol:10s} newMean={float(row['newDelayMean']):7.3f} "
                  f"newP95={float(row['newDelayP95']):7.3f} backMean={float(row['backDelayMean']):7.3f} "
                  f"backDel={row['backDelivered']:.3f} peak={row['backlogPeak']} drainMean={float(row['drainMean']):.3f} "
                  f"jain={float(row['jainBackfill']):.3f}", flush=True)
    with open(OUT / "baseline_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("wrote", OUT / "baseline_summary.csv")


if __name__ == "__main__":
    main()