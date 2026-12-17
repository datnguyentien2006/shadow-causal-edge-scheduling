"""Head-to-head duel evaluation (primary-owned): Meta-PPO-6 vs Param-Edge-PPO (best+final)
on Validation only (v35 val_N6/N32 x derated/faulty, Conditions A/B), overall + regimes.
Diagnostics: discrete usage/switches; param action (rb,beta_occ,beta_age) means by regime.
"""
import argparse, csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml" / "env")); sys.path.insert(0, str(ROOT / "ml"))
from gym_env import BackfillSchedulingEnv  # noqa: E402
import eval_p4prep as P35  # noqa: E402

TRACES = ROOT / "data" / "traces"
OUT = ROOT / "results" / "rl"
GROUPS = P35.GROUPS
COND_B = P35.COND_B
LABELS6 = ["newfirst", "rl_25", "rl_50", "rl_75", "fifo", "drr"]


def regime_at(sim, t):
    # reuse P35 regime logic approx: brownout if tokens<60 at tick, storm if reconnect within 5s
    tick = max(0, int(round((t - 0.001) / 0.1)))
    try: toks = sim.tokens_for_tick(tick)
    except Exception: toks = 120
    brown = toks < 60
    storm = False
    for e in sim.edges:
        lu = e.get("last_up_time", float("nan"))
        if lu == lu and 0.0 <= t - lu <= 5.0 and len(e["back_q"]) > 0:
            storm = True; break
    if storm and brown: return "compound"
    if storm: return "reconnect_storm"
    if brown: return "dc_brownout"
    return "normal"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--mode", required=True, choices=["discrete_meta", "param_edge"])
    ap.add_argument("--weights", default="best_model")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    from stable_baselines3 import PPO
    model = PPO.load(str(OUT / a.run_dir / f"{a.weights}.zip"), device="cpu")
    out_path = OUT / f"v35_duel_{a.tag}.csv"
    rows = []
    for group in GROUPS:
        for ep in sorted(str(p) for p in (TRACES / group).glob("ep*") if p.is_dir()):
            obe = {}
            with open(Path(ep) / "outages.csv", newline="") as f:
                for r in csv.DictReader(f):
                    obe.setdefault(int(r["edge_id"]), []).append((int(r["t_start_tick"]) * 0.1, int(r["t_end_tick"]) * 0.1))
            for cond, kw in [("A", {}), ("B", COND_B)]:
                env = BackfillSchedulingEnv(episode_dir=ep, mode=a.mode, macro_k=5, profile="balanced", **kw)
                obs, _ = env.reset(seed=0)
                usage = Counter(); switches = 0; prev = None; done = False; tot = 0.0
                act_by_regime = defaultdict(list)
                while not done:
                    reg = regime_at(env.sim, env.sim.now)
                    act, _ = model.predict(obs, deterministic=True)
                    arr = np.asarray(act).reshape(-1)
                    if a.mode == "discrete_meta":
                        ai = int(arr[0]); usage[LABELS6[ai]] += 1
                        if prev is not None and ai != prev: switches += 1
                        prev = ai
                    else:
                        act_by_regime[reg].append([float(x) for x in arr[:3]])
                    obs, r, term, trunc, _i = env.step(act); tot += r; done = term or trunc
                m = env.sim.metrics()
                regm = P35.stratified_metrics(env.sim, obe)
                row = {"model": a.tag, "group": group, "episode": group + "/" + Path(ep).name, "condition": cond,
                       "slaV3": m.get("slaV3"), "slaV2": m.get("slaV2"), "newDelayMean": m["newDelayMean"],
                       "newDelayP95": m.get("newDelayP95"), "backDelayMean": m["backDelayMean"], "backDelayP95": m.get("backDelayP95"),
                       "drainMean": m.get("drainMean"), "backlogPeak": m["backlogPeak"], "freshSloMissRate": m.get("freshSloMissRate"),
                       "plr": m.get("plr", 0.0), "goodput": m.get("goodput", 0.0), "backDelivered": m["delivBack"] / max(1, m["genBack"]),
                       "reward_sum": tot, "switches": switches, "switches_per_min": switches / (655.0 / 60.0),
                       "usage": json.dumps(dict(usage)),
                       "act_by_regime": json.dumps({k: [float(np.mean([x[i] for x in v])) for i in range(3)] for k, v in act_by_regime.items()}),
                       "regimes": json.dumps(regm)}
                rows.append(row)
                print(f"[duel-eval] {a.tag} {row['episode']} cond={cond} slaV3={row['slaV3']:.2f}", flush=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", out_path, len(rows))


if __name__ == "__main__":
    main()