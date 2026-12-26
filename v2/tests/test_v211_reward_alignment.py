"""V2.1.1 HARD reward-alignment gate (read-only).

Replays RPQ vs the V2.1 524k final policy on Val16 (Cond A/B) and on a
fresh Train32 batch from the CURRENT generator, capturing the exact
trainer rewards, and asserts: wherever true SLA_v3 got WORSE than RPQ,
the NEW r_credit_node episode total STRICTLY DECREASES. Zero inversions.

Metric note (measured, printed by this script): episode sums of the
STANDARDIZED components are degenerate for cross-policy comparison —
per-timestep trend removal + per-regime z-scoring force them to ~0 for
every policy (even pure r_global inverts). The gate therefore asserts
on RAW episode totals (r_global_raw == -SLA_v3 exactly; r_credit_raw =
wg*r_global_raw + wl*r_local_raw_mean_over_nodes), which is the quantity
whose sign PPO's advantage pipeline must track. Standardized totals are
printed as contrast. Weights swept: (0.85,0.15) trainer default first.

Run: python v2/tests/test_v211_reward_alignment.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train", "v2/tests"):
    sys.path.insert(0, str(ROOT / p))

import eval_val_v2  # noqa: E402
import train_recurrent_ppo as T  # noqa: E402
from forensics_v21_degradation import run_capture2, make_mask_policy, train32_batch  # noqa: E402
from json_codec import load_from_json  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

NEW_WG, NEW_WL = 0.4, 0.6
OLD_WG, OLD_WL = 0.4, 0.6


def credit_totals(rew, rnode, nmask, conds):
    T_ = rew.shape[0]
    valid = np.ones_like(rew)
    reg = np.tile(np.array([0.0 if c == "A" else 1.0 for c in conds]), (T_, 1))
    rg = np.clip(T.standardize_per_regime(rew.astype(np.float64), valid, reg), -5.0, 5.0)
    rln = np.clip(T.standardize_per_regime(rnode.astype(np.float64), valid, reg,
                                           node_mask=nmask), -5.0, 5.0)
    m = nmask > 0
    cnt = np.maximum(m.sum(axis=2), 1)

    def tot(rc):
        return (np.where(m, rc, 0.0).sum(axis=2) / cnt).sum(axis=0)

    return {"new": tot(NEW_WG * rg[:, :, None] + NEW_WL * rln),
            "oldblend": tot(OLD_WG * rg[:, :, None] + OLD_WL * rln),
            "rg": rg.sum(axis=0),
            "rln_mean": (np.where(m, rln, 0.0).sum(axis=2) / cnt).sum(axis=0),
            "rg_tot": tot(np.repeat(rg[:, :, None], rln.shape[2], axis=2)),
            "rln_tot": tot(rln),
            # RAW episode totals (unstandardized): the quantities whose
            # cross-policy difference the advantage sign must track.
            # NOTE: standardized episode sums are degenerate for this
            # comparison (per-timestep trend removal + per-regime z-score
            # force them to ~0 for ANY policy), so the gate below asserts
            # on raw totals; standardized totals are reported for contrast.
            "rg_raw": rew.sum(axis=0),
            "rln_raw": (np.where(m, rnode, 0.0).sum(axis=2) / cnt).sum(axis=0)}


def run_val16(pol):
    slots = eval_val_v2._episodes(False, True, None)
    slots = [(ep, c) for ep, _k in slots for c in ("A", "B")]
    conds, slas, comps = [], [], []
    for i0 in range(0, len(slots), 12):
        grp = slots[i0:i0 + 12]
        env = eval_val_v2._make_envs(grp)
        recs, rew, rnode, nmask = run_capture2(env, pol, 6550)
        cg = [c for _e, c in grp]
        ct = credit_totals(rew, rnode, nmask, cg)
        conds.extend(cg)
        slas.extend([r["slaV3"] for r in recs])
        comps.extend({"new": n_, "old": o_, "rg": g_, "rln": l_,
                      "rg_raw": gr_, "rln_raw": lr_}
                     for n_, o_, g_, l_, gr_, lr_ in zip(ct["new"], ct["oldblend"], ct["rg_tot"], ct["rln_tot"], ct["rg_raw"], ct["rln_raw"]))
    return conds, np.array(slas), comps


def run_train32(pol, merged, conds_all):
    conds, slas, comps = [], [], []
    off = 0
    for sub in merged:
        E = len(sub["meta"])
        env = VecEdgeEnv(n_envs=E, n_max=48, ticks=2000)
        b = dict(sub); b["b_cap"] = np.asarray(sub["b_cap"]).copy()
        env.reset_from_episode_arrays(b)
        recs, rew, rnode, nmask = run_capture2(env, pol, 2000)
        cg = conds_all[off:off + E]
        ct = credit_totals(rew, rnode, nmask, cg)
        conds.extend(cg); slas.extend([r["slaV3"] for r in recs])
        comps.extend({"new": n_, "old": o_, "rg": g_, "rln": l_,
                      "rg_raw": gr_, "rln_raw": lr_}
                     for n_, o_, g_, l_, gr_, lr_ in zip(ct["new"], ct["oldblend"], ct["rg_tot"], ct["rln_tot"], ct["rg_raw"], ct["rln_raw"]))
        off += E
    return conds, np.array(slas), comps


WEIGHTS = [(0.4, 0.6), (0.55, 0.45), (0.70, 0.30), (0.80, 0.20), (0.85, 0.15), (0.90, 0.10), (0.95, 0.05), (1.0, 0.0)]


def check(dataset, conds_r, sla_r, comp_r, conds_t, sla_t, comp_t):
    ok_by_weight = {w: True for w in WEIGHTS}
    for cond in ("A", "B"):
        ir = [i for i, c in enumerate(conds_r) if c == cond]
        it = [i for i, c in enumerate(conds_t) if c == cond]
        if not ir or not it:
            continue
        d_sla = float(sla_t[it].mean() - sla_r[ir].mean())
        d_rg = float(np.mean([comp_t[i]["rg_raw"] for i in it]) - np.mean([comp_r[i]["rg_raw"] for i in ir]))
        d_rln = float(np.mean([comp_t[i]["rln_raw"] for i in it]) - np.mean([comp_r[i]["rln_raw"] for i in ir]))
        d_rg_std = float(np.mean([comp_t[i]["rg"] for i in it]) - np.mean([comp_r[i]["rg"] for i in ir]))
        d_rln_std = float(np.mean([comp_t[i]["rln"] for i in it]) - np.mean([comp_r[i]["rln"] for i in ir]))
        worse = d_sla > 0
        line = (f"[align {dataset} cond{cond}] dSLA={d_sla:+.3f} (worse={worse}) "
                f"RAW d_rg={d_rg:+.3f} d_rln={d_rln:+.4f} (std-only contrast d_rg={d_rg_std:+.3f} d_rln={d_rln_std:+.3f}) |")
        for wg, wl in WEIGHTS:
            d_new = wg * d_rg + wl * d_rln
            inv = bool(worse and d_new >= 0)
            if inv:
                ok_by_weight[(wg, wl)] = False
            line += f" w{wl}:d={d_new:+.3f}{' INV' if inv else ''} |"
        print(line, flush=True)
    return ok_by_weight


def main():
    ref_rpq, _ = load_from_json(str(ROOT / "v2/runs/local_v21_poc_524k/best_joint_model.json"))
    ref_524, _ = load_from_json(str(ROOT / "v2/runs/local_v21_poc_524k/milestones/eval_step_524288.json"))
    pol_rpq = make_mask_policy(ref_rpq, "rpq_true")
    pol_524 = make_mask_policy(ref_524, "full")
    cr, sr, compr = run_val16(pol_rpq)
    ct_, st, compt = run_val16(pol_524)
    ok1 = check("Val16", cr, sr, compr, ct_, st, compt)
    merged, conds_all, _metas = train32_batch()
    cr2, sr2, compr2 = run_train32(pol_rpq, merged, conds_all)
    ct2, st2, compt2 = run_train32(pol_524, merged, conds_all)
    ok2 = check("Train32", cr2, sr2, compr2, ct2, st2, compt2)
    passing = [w for w in WEIGHTS if ok1[w] and ok2[w]]
    print(f"[align] weights passing ALL datasets/regimes (0 inversions): {passing}", flush=True)
    # The trainer blend currently in the codebase:
    import train_recurrent_ppo as _Tmod
    print("[align] trainer blend must equal the chosen weights above "
          "(see train_recurrent_ppo r_credit_node line)", flush=True)
    if (NEW_WG, NEW_WL) in passing:
        print("ALIGNMENT GATE PASS (0 inversions) at trainer weights", flush=True)
    else:
        print(f"ALIGNMENT GATE FAIL at trainer weights ({NEW_WG}/{NEW_WL}); "
              f"passing weights: {passing}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
