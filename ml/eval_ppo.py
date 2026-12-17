"""Phase 3.5 validation evaluation (primary-owned): baselines/swept/oracle + RL models on val only.

Groups: v35_val_N6_{derated,faulty}, v35_val_N32_{derated,faulty} (20 eps each).
NEVER touches locked test-family splits. Outputs results/rl/v35_val_*.csv.
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml" / "env"))
from backfill_twin import TwinSim, make_policy, ContinuousRatePolicy  # noqa: E402
from gym_env import BackfillSchedulingEnv  # noqa: E402

TRACES = ROOT / "data" / "traces"
OUT = ROOT / "results" / "rl"
GROUPS = ["v35_val_N6_derated", "v35_val_N6_faulty", "v35_val_N32_derated", "v35_val_N32_faulty"]


def composite(m):
    return float(m["newDelayMean"] + m["backDelayMean"] + 0.01 * m["backlogPeak"])


def episodes(group):
    return sorted(str(p) for p in (TRACES / group).glob("ep*") if p.is_dir())


def run_twin(ep, policy, frac=None, segments=False):
    sim = TwinSim(ep, rate_limit_factor=frac if frac is not None else 0.5)
    pol = ContinuousRatePolicy(frac) if policy == "continuous_rate" else make_policy(policy)
    m = sim.run_to_end(pol)
    seg = sim.segment_stats(60.0) if segments else None
    return m, seg


def eval_baselines():
    rows = []
    seg_data = {}
    for group in GROUPS:
        mode = "derated" if group.endswith("derated") else "faulty"
        for ep in episodes(group):
            epname = group + "/" + Path(ep).name
            for pol in ["fifo", "rr", "ratelimit", "newfirst", "adaptive"]:
                m, seg = run_twin(ep, pol, segments=pol in ("fifo", "rr", "ratelimit", "newfirst"))
                if seg is not None:
                    seg_data.setdefault((group, epname), {})[pol] = seg
                rows.append({"model": pol, "group": group, "capacity_mode": mode, "episode": epname, **m, "composite": composite(m)})
            for frac in [i / 10 for i in range(1, 10)]:
                if abs(frac - 0.5) < 1e-9:
                    continue
                m, _ = run_twin(ep, "continuous_rate", frac=frac)
                rows.append({"model": f"sweptR{frac:.1f}", "group": group, "capacity_mode": mode, "episode": epname, **m, "composite": composite(m)})
            print(f"[base] {epname} done", flush=True)
    for (group, epname), by_pol in seg_data.items():
        mode = "derated" if group.endswith("derated") else "faulty"
        cand = [r for r in rows if r["episode"] == epname and r["model"] in ("fifo", "rr", "ratelimit", "newfirst")]
        best = min(cand, key=lambda r: r["composite"])
        rows.append({"model": "oracle_best_static", "group": group, "capacity_mode": mode, "episode": epname,
                     "newDelayMean": best["newDelayMean"], "backDelayMean": best["backDelayMean"],
                     "backlogPeak": best["backlogPeak"], "composite": best["composite"], "chosen": best["model"]})
        segs = {}
        for pol, seglist in by_pol.items():
            for s in seglist:
                segs.setdefault(s["seg"], {})[pol] = s
        tn = tb = 0; sn = sb = 0.0; peak = 0
        for k, per_pol in segs.items():
            bp = min(per_pol.items(), key=lambda kv: kv[1]["new_mean"] + kv[1]["back_mean"] + 0.01 * kv[1]["backlog_end"])[0]
            s = per_pol[bp]
            sn += s["new_mean"] * s["new_n"]; tn += s["new_n"]
            sb += s["back_mean"] * s["back_n"]; tb += s["back_n"]
            peak = max(peak, s["backlog_end"])
        onm = sn / tn if tn else 0.0; obm = sb / tb if tb else 0.0
        rows.append({"model": "oracle_segment_mixed60s", "group": group, "capacity_mode": mode, "episode": epname,
                     "newDelayMean": onm, "backDelayMean": obm, "backlogPeak": peak,
                     "composite": onm + obm + 0.01 * peak, "chosen": "per-segment-best (non-realizable mix)"})
    return rows


def eval_rl(model_zip, mode, macro_k, profile, tag):
    from stable_baselines3 import PPO
    model = PPO.load(str(model_zip), device="cpu")
    labels = ["fifo", "rr", "ratelimit", "newfirst"]
    rows = []
    for group in GROUPS:
        for ep in episodes(group):
            env = BackfillSchedulingEnv(episode_dir=ep, mode=mode, macro_k=macro_k, profile=profile)
            obs, _ = env.reset(seed=0)
            usage = Counter(); switches = 0; prev = None; done = False; tot_r = 0.0
            acts = []
            phase_usage = {"low": Counter(), "high": Counter(), "reconnect": Counter()}
            while not done:
                act, _ = model.predict(obs, deterministic=True)
                a = int(np.asarray(act).reshape(-1)[0]) if mode == "discrete_meta" else float(np.asarray(act).reshape(-1)[0])
                acts.append(a)
                usage[str(a)] += 1
                if prev is not None and a != prev:
                    switches += 1
                sim = env.sim; now = sim.now
                tot_back = sum(len(e["back_q"]) for e in sim.edges); tot_new = sum(len(e["new_q"]) for e in sim.edges)
                reconnect = any((not (e["last_up_time"] != e["last_up_time"])) and (now - e["last_up_time"] < 10.0) and len(e["back_q"]) > 0 for e in sim.edges)
                phase = "reconnect" if reconnect else ("high" if (tot_back + tot_new) > 10 * 120 else "low")
                phase_usage[phase][str(a)] += 1
                prev = a
                obs, r, term, trunc, _info = env.step(act)
                tot_r += r; done = term or trunc
            m = env.sim.metrics()
            rows.append({"model": tag, "group": group, "episode": Path(ep).parent.name + "/" + Path(ep).name,
                         "reward_sum": tot_r, "switches": switches,
                         "switches_per_min": switches / (655.0 / 60.0),
                         "usage": json.dumps(dict(usage)),
                         "usage_low": json.dumps(dict(phase_usage["low"])),
                         "usage_high": json.dumps(dict(phase_usage["high"])),
                         "usage_reconnect": json.dumps(dict(phase_usage["reconnect"])),
                         "act_mean": float(np.mean(acts)) if acts else 0.0,
                         "act_std": float(np.std(acts)) if acts else 0.0,
                         **m, "composite": composite(m)})
            print(f"[rl] {tag} {group}/{Path(ep).name} comp={composite(m):.1f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["baselines", "model"], required=True)
    ap.add_argument("--model-zip", default="")
    ap.add_argument("--mode", default="discrete_meta")
    ap.add_argument("--macro-k", type=int, default=5)
    ap.add_argument("--profile", default="balanced")
    ap.add_argument("--tag", default="model")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.what == "baselines":
        rows = eval_baselines(); path = OUT / "v35_val_baselines.csv"
    else:
        rows = eval_rl(args.model_zip, args.mode, args.macro_k, args.profile, args.tag)
        path = OUT / f"v35_val_{args.tag}.csv"
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("wrote", path, "rows", len(rows))


if __name__ == "__main__":
    main()