"""Aggregate validation results (P3): per-model/regime means, family best-seed selection, switching stats."""
import csv
import glob
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rl"
CORE = ["newDelayMean", "newDelayP95", "backDelayMean", "backDelayP95", "backlogPeak",
        "drainMean", "jainBackfill", "composite"]


def fnum(r, k):
    try:
        return float(r[k])
    except Exception:
        return float("nan")


def main():
    rows = []
    for path in sorted(OUT.glob("val_*.csv")):
        if path.name == "val_baselines.csv":
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    r["source"] = "baselines"
                    rows.append(r)
        else:
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    r["source"] = path.stem
                    rows.append(r)
    # per model+regime means
    groups = defaultdict(list)
    for r in rows:
        if "delivBack" in r and r.get("genBack"):
            try:
                r["backDelivered"] = int(float(r["delivBack"])) / max(1, int(float(r["genBack"])))
            except Exception:
                r["backDelivered"] = float("nan")
        groups[(r["model"], r["regime"])].append(r)
    summ = []
    for (model, regime), rs in sorted(groups.items()):
        s = {"model": model, "regime": regime, "n_episodes": len(rs)}
        for k in CORE + ["backDelivered"]:
            vals = [fnum(r, k) for r in rs if r.get(k) not in (None, "")]
            vals = [v for v in vals if v == v]  # drop nan
            s[k] = round(st.mean(vals), 4) if vals else ""
        summ.append(s)
    with open(OUT / "val_summary.csv", "w", newline="") as f:
        keys = ["model", "regime", "n_episodes"] + CORE + ["backDelivered"]
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for s in summ:
            w.writerow({k: s.get(k, "") for k in keys})
    print("wrote", OUT / "val_summary.csv", "rows", len(summ))
    # family best seed by mean composite across regimes (RL models only)
    fam_defs = {
        "meta_ppo_balanced": [s for s in summ if s["model"].startswith("meta_ppo_balanced_k10")],
        "meta_ppo_fresh": [s for s in summ if s["model"].startswith("meta_ppo_fresh")],
        "meta_ppo_backfill": [s for s in summ if s["model"].startswith("meta_ppo_backfill")],
        "cont_ppo_balanced": [s for s in summ if s["model"].startswith("cont_ppo")],
        "meta_ppo_k5_balanced": [s for s in summ if s["model"].startswith("meta_ppo_balanced_k5")],
    }
    print("\n--- family best seeds (by mean composite over regimes; lower better) ---")
    fam = {}
    model_comp = {}
    for s in summ:
        model_comp.setdefault(s["model"], []).append(s["composite"])
    for fname, ss in fam_defs.items():
        models = sorted({s["model"] for s in ss})
        best = min(models, key=lambda m: st.mean(model_comp[m]))
        fam[fname] = best
        print(fname, "->", best, "composite_by_regime", model_comp[best])
    (OUT / "family_best.json").write_text(json.dumps(fam, indent=2))
    # switching stats for family-best discrete models
    print("\n--- switching / usage (family-best discrete) ---")
    label = ["fifo", "rr", "ratelimit", "newfirst"]
    for fname, model in fam.items():
        if "cont" in fname:
            continue
        rs = [r for r in rows if r.get("model") == model]
        if not rs:
            continue
        for phase, field in [("overall", "usage"), ("low", "usage_low"), ("high", "usage_high"), ("reconnect", "usage_reconnect")]:
            tot = Counter()
            for r in rs:
                try:
                    d = json.loads(r.get(field) or "{}")
                except Exception:
                    d = {}
                for k, v in d.items():
                    tot[label[int(k)] if str(k).isdigit() and int(k) < 4 else k] += int(v)
            T = sum(tot.values())
            if T:
                print(f"{fname} [{model}] {phase}: " + ", ".join(f"{k}={tot.get(k,0)/T*100:.1f}%" for k in label))
        sw = [fnum(r, "switches_per_min") for r in rs]
        print(f"{fname} switches/min mean={st.mean(sw):.2f} min={min(sw):.2f} max={max(sw):.2f}")


if __name__ == "__main__":
    main()