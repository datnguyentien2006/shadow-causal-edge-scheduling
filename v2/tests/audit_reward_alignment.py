"""Reward-to-SLA alignment audit.

Rolls out 64 diverse Stage-2 procedural episodes (random bounded policy and
Fixed-C2), recording (cumulative dense reward, episode SLA_v3, controllable
SLA, regime). Reports Pearson/Spearman correlation between cumulative reward
and -SLA_v3 separately for Clean-A and Imperfect-B, plus dense-vs-terminal
reward magnitudes.

Run: python v2/tests/audit_reward_alignment.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2" / "env"))
sys.path.insert(0, str(ROOT / "v2" / "gen"))

from procedural_gen import ProceduralEnvGen  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

N_EPISODES = 128
E = 8
MACROS = 60


def _pearson(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x, y):
    def rank(v):
        v = np.asarray(v)
        order = v.argsort()
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        return r
    return _pearson(rank(x), rank(y))


def main():
    rng = np.random.default_rng(7)
    gen = ProceduralEnvGen(n_max=48, ticks=2000)
    rec = {"A": [], "B": []}
    done = 0
    while done < N_EPISODES:
        batch = gen.generate(stage=2, n_envs=E, seed=int(rng.integers(0, 1 << 30)))
        env = VecEdgeEnv(n_envs=E, n_max=48, ticks=2000)
        env.reset_from_episode_arrays(batch)
        cum = np.zeros(E)
        for k in range(MACROS):
            if k % 2 == 0:
                drb = rng.uniform(-0.2, 0.65, E)
                dn = rng.uniform(-2, 2, (E, 48))
                db = rng.uniform(-2, 2, (E, 48))
                _, _, _, rew, _, info = env.step(drb, dn, db)
            else:
                _, _, _, rew, _, info = env.step_baseline("fixed_c2")
            cum += rew
        for e in range(E):
            reg = "B" if int(batch["condB"][e]) else "A"
            rec[reg].append({"cum_reward": float(cum[e]), "sla": float(info["sla_v3"][e]),
                             "ctrl_sla": float(info["controllable_sla_v3"][e]),
                             "dense_mean": float(rew[e])})
        done += E
    out = {}
    ok = True
    for reg, rows in rec.items():
        c = [r["cum_reward"] for r in rows]
        s = [-r["sla"] for r in rows]
        cs = [-r["ctrl_sla"] for r in rows]
        pr = _pearson(c, s)
        sr = _spearman(c, s)
        out[f"clean_A" if reg == "A" else "imperfect_B"] = {
            "n": len(rows), "pearson_r": round(pr, 4), "spearman_rho": round(sr, 4),
            "spearman_rho_vs_controllable": round(_spearman(c, cs), 4),
            "mean_terminal_sla": round(float(np.mean([r["sla"] for r in rows])), 3),
            "mean_cum_reward": round(float(np.mean(c)), 2),
            "reward_std": round(float(np.std(c)), 2)}
        ok = ok and sr >= 0.90
    out["status"] = "PASS" if ok else "FAIL"
    out["target"] = "spearman rho >= 0.90 on both regimes"
    p = ROOT / "v2" / "reports" / "reward_alignment_receipt.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

