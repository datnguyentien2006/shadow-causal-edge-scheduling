"""Module D v2.1.1 - unseen 4-phase probe WITH real backfill traffic.

Fixes vs the original Module D (audit_foundations_phase2.py, kept intact):
the original probe set arrivals_back == 0, so Qb was identically 0, RPQ's
rb_base could never fire (rb == 0 in all phases), B_cap never bound, and
every policy scored SLA ~0.4 with PLR 0 (100x too mild).

This runner supplies non-zero backfill arrivals in all phases and a
binding finite B_cap for the whole episode (beta = 15 x nominal per-node
capacity; the kernel's overflow cap is fixed at configure time, so the
original probe's mid-episode env.b_cap switching only ever affected the
observer). Backfill queueing is created the way the kernel creates it:
packets generated while a link is DOWN are classified as backfill at
sendup, so the overloaded nodes suffer localized outages in P2/P3 and
reconnect with a real Qb backlog. Phases (600 ticks each, Cond A):
  P1 calm          rho_fresh 0.55, no outages (Qb = 0, RPQ rb = 0)
  P2 localized     25% nodes at 1.6x fresh + outage ticks 700-1000
  P3 buffer crisis 0.75x fresh, capacity x0.5, outage ticks 1300-1700
  P4 recovery      0.45x fresh, all links up (backlog drains, rb falls)
Backfill arrivals run at BACK_FRAC x the fresh rate of the same phase/node
in every phase (including bursts on the overloaded nodes).

Policies: FIFO / Fixed-C2 via env.step_baseline, Rule-Proactive-Queue via
rb_base_np, and any exported ShadowNet JSON via --model (repeatable).

Run: python v2/tests/run_module_d_v21.py --model <path> [--tag v211_poc_524k]
Writes v2/reports/<tag>_module_d.json. Never touches locked test splits.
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
from rb_base import rb_base_np  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

T_P = 2400
PH = 600
CAP_TOT = 120.0
BACK_FRAC = 0.5
BETA_P3 = 15.0


def make_probe_v2(n, seed):
    rng = np.random.default_rng(seed)
    cap = np.full(T_P, CAP_TOT)
    cap[1200:1800] *= 0.75                      # localized derating in P3
    base = CAP_TOT / n
    over = rng.choice(n, size=max(1, n // 4), replace=False)
    an = np.zeros((n, T_P), dtype=np.int32)
    ab = np.zeros((n, T_P), dtype=np.int32)
    for t in range(T_P):
        if t < 600:
            rate = np.full(n, 0.55 * base)
        elif t < 1200:
            rate = np.full(n, 0.55 * base)
            rate[over] = 1.35 * base
        elif t < 1800:
            rate = np.full(n, 0.50 * base)
        else:
            rate = np.full(n, 0.45 * base)
        an[:, t] = rng.poisson(rate)
        ab[:, t] = rng.poisson(rate * BACK_FRAC)
    # Localized outages on the overloaded nodes: packets generated while
    # down become backfill (Qb) at reconnect — the kernel's only Qb source.
    # Windows are short enough that the finite buffer does not saturate
    # before a real Qb backlog forms (admission drops would eat it).
    outages = np.ones((1, n, T_P), dtype=np.int8)
    for i in over:
        outages[0, i, 650:690] = 0
        outages[0, i, 1250:1600] = 0
    bcap_nominal = int(round(BETA_P3 * base))   # beta=15 x nominal cap_node
    return {"arrivals_new": an[None], "arrivals_back": ab[None],
            "capacity": cap[None].astype(np.float32),
            "outages": outages,
            "b_cap": np.array([bcap_nominal], dtype=np.int32), "active_n": np.array([n]),
            "condB": np.array([0]), "delay_ticks": np.array([0]),
            "loss_pct": np.array([0]),
            "meta": [{"n": n, "probe_v2": True, "overloaded_nodes": over.tolist(),
                      "b_cap_p3": bcap_nominal, "back_frac": BACK_FRAC}]}


def _phase_record(env, n, over, rb_hist, dn_signed, phase_idx):
    m = env._ub.metrics(0)
    Ne = env._ub.n_max
    act = env.node_mask[0, :Ne] > 0
    hn = env.sh_hn[0, :Ne][act]
    ds = np.asarray(dn_signed) if dn_signed else np.zeros((1, n))
    healthy = [i for i in range(n) if i not in over]
    return {"phase": phase_idx,
            "mean_rb": round(float(np.mean(rb_hist)), 4) if rb_hist else 0.0,
            "std_rb": round(float(np.std(rb_hist)), 4) if rb_hist else 0.0,
            "mean_dn_signed_overloaded": round(float(ds[:, over].mean()), 4) if len(over) else 0.0,
            "mean_dn_signed_healthy": round(float(ds[:, healthy].mean()), 4) if healthy else 0.0,
            "std_dn_signed_crossnode": round(float(np.mean(np.std(ds, axis=1))), 4),
            "slaV3_cum": round(float(m["slaV3"]), 4),
            "plr": round(float(m["plr"]), 4),
            "newDelayP95": round(float(m["newDelayP95"]), 4),
            "backDelayP95": round(float(m["backDelayP95"]), 4),
            "pillar_fresh": round(float(m["pillar_fresh"]), 4),
            "pillar_back": round(float(m["pillar_back"]), 4),
            "pillar_plr_off": round(float(m["pillar_plr_off"]), 4),
            "pillar_plr_on": round(float(m["pillar_plr_on"]), 4),
            "pillar_undel": round(float(m["pillar_undel"]), 4),
            "worst_node_age": round(float(hn.max()), 4) if hn.size else 0.0,
            "mean_node_age": round(float(hn.mean()), 4) if hn.size else 0.0,
            "peak_qb": round(float(env.sh_qb[0, :n].max()), 2) if n else 0.0}


def probe(policy_name, model_path, n, seed):
    batch = make_probe_v2(n, seed)
    over = sorted(batch["meta"][0]["overloaded_nodes"])
    bcap_p3 = int(batch["meta"][0]["b_cap_p3"])
    env = VecEdgeEnv(1, n_max=48, ticks=T_P)
    b = dict(batch)
    b["b_cap"] = batch["b_cap"].copy()
    env.reset_from_episode_arrays(b)
    Ne = env._ub.n_max
    pol = eval_val_v2.load_policy(model_path) if model_path else None
    ema = np.zeros((1, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(1), "tokens": np.zeros(1)}
    h = np.zeros((1, 32))
    done_prev = np.zeros(1)
    phases, rb_hist, dn_hist = [], [], []
    for t in range(T_P // 5):
        tick = t * 5
        env.b_cap[0] = bcap_p3  # finite whole episode (kernel cap fixed at configure)
        if policy_name in ("fifo", "fixed_c2"):
            env.step_baseline(policy_name)
            rb_exec = 0.20 if policy_name == "fixed_c2" else 0.0
            dn_now = np.zeros(n)
        else:
            g, x = eval_val_v2.obs_from_env(env, ema, prev)
            mask = env.node_mask[:, :Ne].astype(np.float64)
            if policy_name == "rule_proactive":
                drb = rb_base_np(g, x, mask) - 0.20
                dn_now = np.zeros((1, Ne))
                db_now = np.zeros((1, Ne))
                hn = h
            else:
                drb, dn_now_full, db_now, hn = pol(g, x, mask, h)
                dn_now = np.asarray(dn_now_full)[0, :n]
            h = np.where((done_prev == 0)[:, None], hn, h)
            env.step(np.asarray(drb).reshape(-1), np.asarray(dn_now_full) if policy_name != "rule_proactive" else np.zeros((1, Ne)),
                     np.asarray(db_now))
            rb_exec = float(np.clip(0.20 + np.asarray(drb).reshape(-1)[0], 0.0, 0.85))
            if policy_name == "rule_proactive":
                dn_now = np.zeros(n)
        done_prev = env.done_flag.astype(np.float64)
        rb_hist.append(rb_exec)
        dn_hist.append(np.asarray(dn_now).reshape(-1)[:n].copy())
        if (t + 1) % (PH // 5) == 0:
            phases.append(_phase_record(env, n, over, rb_hist, dn_hist, (t + 1) // (PH // 5)))
            rb_hist, dn_hist = [], []
    return {"overloaded_nodes": over, "b_cap_p3": bcap_p3, "phases": phases,
            "total_slaV3": phases[-1]["slaV3_cum"] if phases else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[],
                    help="exported ShadowNet JSON (repeatable); label = basename")
    ap.add_argument("--tag", default="v211_poc_524k")
    ap.add_argument("--n", type=int, nargs="+", default=[6, 24])
    a = ap.parse_args()
    policies = [("fifo", None), ("fixed_c2", None), ("rule_proactive", None)]
    for mp in a.model:
        policies.append((f"model:{Path(mp).stem}", mp))
    out = {"policies": {}, "params": {"T_P": T_P, "PH": PH, "CAP_TOT": CAP_TOT,
                                     "BACK_FRAC": BACK_FRAC, "BETA_P3": BETA_P3}}
    for name, mp in policies:
        out["policies"][name] = {"model": mp}
        for n in a.n:
            r = probe(name if not name.startswith("model:") else "model", mp, n, 500 + n)
            out["policies"][name][f"N{n}"] = r
            print(f"{name} N{n} bcapP3={r['b_cap_p3']} over={r['overloaded_nodes']}", flush=True)
            for ph in r["phases"]:
                print(f"  P{ph['phase']} rb={ph['mean_rb']} sdn={ph['std_dn_signed_crossnode']} "
                      f"dnO={ph['mean_dn_signed_overloaded']:+.3f} dnH={ph['mean_dn_signed_healthy']:+.3f} "
                      f"sla={ph['slaV3_cum']} plr={ph['plr']} p95={ph['newDelayP95']} "
                      f"undel={ph['pillar_undel']} worstAge={ph['worst_node_age']} peakQb={ph['peak_qb']}", flush=True)
            print(f"  -> total SLA={r['total_slaV3']}", flush=True)
    p = ROOT / "v2" / "reports" / f"{a.tag}_module_d.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"DONE -> {p}", flush=True)


if __name__ == "__main__":
    main()
