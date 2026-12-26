"""Module D - unseen 4-phase non-stationary behavioral probe for one V2 model.

Exact extraction of Module D from v2/tests/audit_foundations_phase2.py so a
single checkpoint can be probed without rerunning the whole audit.

Phases (600 ticks each): P1 calm (rho 0.55) -> P2 localized burst (25% of
nodes at 1.15x base) -> P3 buffer crisis (0.75x base, capacity derated 25%,
observer B_cap switches to 1800) -> P4 recovery (0.45x base). Unseen
procedural episode, N=6 and N=24, Cond A.

Writes v2/reports/<tag>_module_d.json. Never touches locked test splits.

Run: python v2/tests/module_d_probe.py --model <best_joint_model.json> --tag v21_poc_524k
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train", "ml/env"):
    sys.path.insert(0, str(ROOT / p))

import eval_val_v2  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

T_P = 2400
PH = 600


def make_probe(n, seed):
    rng = np.random.default_rng(seed)
    cap = np.full(T_P, 120.0)
    cap[1200:1800] *= 0.75                       # 25% nodes effectively derated 50%
    an = np.zeros((n, T_P), dtype=np.int32)
    base = 120.0 / n
    over = rng.choice(n, size=max(1, n // 4), replace=False)
    for t in range(T_P):
        if t < 600:
            rho = 0.55
            rate = np.full(n, rho * base)
        elif t < 1200:
            rate = np.full(n, 0.55 * base)
            rate[over] = 1.15 * base
        elif t < 1800:
            rate = np.full(n, 0.75 * base)
        else:
            rate = np.full(n, 0.45 * base)
        an[:, t] = rng.poisson(rate)
    bcap = np.zeros(1, dtype=np.int32)
    return {"arrivals_new": an[None], "arrivals_back": np.zeros_like(an)[None],
            "capacity": cap[None].astype(np.float32), "outages": np.ones((1, n, T_P), dtype=np.int8),
            "b_cap": bcap, "active_n": np.array([n]), "condB": np.array([0]),
            "delay_ticks": np.array([0]), "loss_pct": np.array([0]),
            "meta": [{"n": n, "probe": True, "overloaded_nodes": over.tolist()}]}


def probe(model_path, n, seed):
    batch = make_probe(n, seed)
    pol = eval_val_v2.load_policy(model_path)
    env = VecEdgeEnv(1, n_max=48, ticks=T_P)
    b = dict(batch)
    b["b_cap"] = batch["b_cap"].copy()
    env.reset_from_episode_arrays(b)
    Ne = env._ub.n_max
    ema = np.zeros((1, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(1), "tokens": np.zeros(1)}
    h = np.zeros((1, 32))
    done_prev = np.zeros(1)
    over = set(batch["meta"][0]["overloaded_nodes"])
    phases, rb_hist, dn_hist = [], [], []
    for t in range(T_P // 5):
        env.b_cap[0] = 1800 if 1200 <= t * 5 < 1800 else 0
        g, x = eval_val_v2.obs_from_env(env, ema, prev)
        mask = env.node_mask[:, :Ne].astype(np.float32)
        rb, dn, db, hn = pol(g, x, mask, h)
        h = np.where((done_prev == 0)[:, None], hn, h)
        delta_rb = np.asarray(rb).reshape(-1)
        env.step(delta_rb, np.asarray(dn), np.asarray(db))
        done_prev = env.done_flag.astype(np.float64)
        rb_hist.append(float(np.clip(0.20 + delta_rb[0], 0.0, 0.85)))
        dn_hist.append(np.abs(np.asarray(dn)[0, :n]).copy())
        if (t + 1) % (PH // 5) == 0:
            m = env._ub.metrics(0)
            dn = np.asarray(dn_hist)
            mean_abs = dn.mean(1)
            ov = sorted(over)
            he = [i for i in range(n) if i not in over]
            phases.append({"phase": (t + 1) // (PH // 5),
                           "mean_rb": round(float(np.mean(rb_hist)), 3),
                           "std_dn": round(float(np.std(mean_abs)), 4),
                           "mean_dn_overloaded": round(float(dn[:, ov].mean()), 4),
                           "mean_dn_healthy": round(float(dn[:, he].mean()), 4) if he else 0.0,
                           "sla": round(float(m["slaV3"]), 2),
                           "plr": round(float(m["plr"]), 4),
                           "newP95": round(float(m["newDelayP95"]), 2),
                           "undel": round(float(m["pillar_undel"]), 2)})
            rb_hist, dn_hist = [], []
    return phases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="module_d")
    ap.add_argument("--n", type=int, nargs="+", default=[6, 24])
    a = ap.parse_args()
    out = {}
    for n in a.n:
        phases = probe(a.model, n, 500 + n)
        out[f"N{n}"] = phases
        print(f"N{n}: " + " | ".join(
            f"P{ph['phase']} rb={ph['mean_rb']} sdn={ph['std_dn']} "
            f"dnO={ph['mean_dn_overloaded']} dnH={ph['mean_dn_healthy']} "
            f"plr={ph['plr']} p95={ph['newP95']} undel={ph['undel']}" for ph in phases), flush=True)
        rb = [ph["mean_rb"] for ph in phases]
        dnpos = all(ph["mean_dn_overloaded"] > ph["mean_dn_healthy"] for ph in phases)
        print(f"N{n}: rb_range={max(rb) - min(rb):.4f} rb_P2={rb[1]} rb_P3={rb[2]} "
              f"dn_overloaded_gt_healthy_all_phases={dnpos}", flush=True)
    p = ROOT / "v2" / "reports" / f"{a.tag}_module_d.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"model": str(a.model), "phases": out}, indent=1))
    print(f"DONE -> {p}", flush=True)


if __name__ == "__main__":
    main()
