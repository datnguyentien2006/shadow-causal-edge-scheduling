"""V2.1 forensics (READ-ONLY): root-cause of the +15.1pt Cond-A degradation.

No training code is modified; this script only loads exported JSON policies,
replays them on Val (16-slot stratified subset) and on freshly generated
V2.1-training-distribution episodes, and captures the exact trainer rewards.

Stages:
  1a  Diagnostic 1 for eval_step_131072.json (6 masks + true-RPQ reference)
  1b  Diagnostic 1 for eval_step_524288.json
  2   Diagnostic 2 reward-vs-SLA alignment (Val16 + Train32)
  3   Diagnostic 3 static-rb headroom + per-slot RPQ map
  4   Diagnostic 4 stderr traceback + Module-D mildness quantification

Receipt: v2/reports/v21_forensics_receipt.json (merged across stages).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train", "v2/tests"):
    sys.path.insert(0, str(ROOT / p))

import eval_val_v2  # noqa: E402
from json_codec import load_from_json  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402
from procedural_gen import ProceduralEnvGen, HardRegretSampler  # noqa: E402
import train_recurrent_ppo as T  # noqa: E402  (reward helpers only; no training)

RUN = ROOT / "v2" / "runs" / "local_v21_poc_524k"
RECEIPT = ROOT / "v2" / "reports" / "v21_forensics_receipt.json"
PILLARS = ("pillar_fresh", "pillar_back", "pillar_plr_off", "pillar_plr_on", "pillar_undel")


def load_receipt():
    if RECEIPT.exists():
        return json.loads(RECEIPT.read_text())
    return {}


def save_receipt(d):
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(d, indent=1))
    print(f"[receipt] -> {RECEIPT}", flush=True)


# ---------------------------------------------------------------- policies
def make_mask_policy(ref, mask):
    """Wrap a ShadowNetV2Numpy ref with a surgical action mask.

    Masks act on the policy outputs (delta_rb already embeds rb_base):
      full        : as-is
      rpq_true    : delta_rb = rb_base - 0.20, dn = db = 0   (reference)
      zero_all    : delta_rb = 0 (rb == 0.20), dn = db = 0   (task mask 1 literal)
      drb_only    : delta_rb as-is, dn = db = 0              (task mask 3)
      dn_only     : delta_rb = 0, db = 0                     (task mask 4)
      db_only     : delta_rb = 0, dn = 0                     (task mask 5)
      centered    : delta_rb = 0, dn/db demeaned per (step, env) over
                    active nodes                             (task mask 6)
    """
    def pol(g, x, mask_arr, h):
        out = ref.forward(np.asarray(g, np.float64), np.asarray(x, np.float64),
                          np.asarray(mask_arr, np.float64), np.asarray(h, np.float64))
        drb = np.asarray(out["delta_rb"]).reshape(-1).copy()
        dn = np.asarray(out["delta_n"]).copy()
        db = np.asarray(out["delta_b"]).copy()
        if mask == "full":
            pass
        elif mask == "rpq_true":
            drb = np.asarray(out["rb_base"]).reshape(-1) - 0.20
            dn[:] = 0.0; db[:] = 0.0
        elif mask == "zero_all":
            drb[:] = 0.0; dn[:] = 0.0; db[:] = 0.0
        elif mask == "drb_only":
            dn[:] = 0.0; db[:] = 0.0
        elif mask == "dn_only":
            drb[:] = 0.0; db[:] = 0.0
        elif mask == "db_only":
            drb[:] = 0.0; dn[:] = 0.0
        elif mask == "centered":
            drb[:] = 0.0
            m = np.asarray(mask_arr) > 0
            cnt = np.maximum(m.sum(axis=1, keepdims=True), 1)
            dn = dn - np.where(m, dn, 0.0).sum(axis=1, keepdims=True) / cnt
            db = db - np.where(m, db, 0.0).sum(axis=1, keepdims=True) / cnt
            dn = dn * m; db = db * m
        else:
            raise ValueError(mask)
        return drb, dn, db, np.asarray(out["h"])
    return pol


def static_rb_policy(rb_const):
    def pol(g, x, mask_arr, h):
        B = np.asarray(g).shape[0]
        return (np.full(B, rb_const - 0.20), np.zeros_like(np.asarray(x)[:, :, 0]),
                np.zeros_like(np.asarray(x)[:, :, 0]), np.asarray(h))
    return pol


# ---------------------------------------------------------------- runner
def run_capture(env, pol, ticks, capture_rewards=True):
    """Mirror run_group/collect_rollout: deterministic policy, full episode.

    Returns (per-env metric dicts merged with action stats, rew_raw, rnode_raw,
    alive_steps). rew_raw: (nsteps,E); rnode_raw: (nsteps,E,Ne) masked.
    """
    E = env.E
    Ne = env._ub.n_max
    ema = np.zeros((E, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(E), "tokens": np.zeros(E)}
    h = np.zeros((E, 32))
    done = np.zeros(E, dtype=np.int8)
    rb_hist, dn_s_hist, db_s_hist, dnab_hist = [], [], [], []
    rew_list, rnode_list = [], []
    nsteps = ticks // 5 + 5
    for t in range(nsteps):
        g, x = eval_val_v2.obs_from_env(env, ema, prev)
        mask = env.node_mask[:, :Ne].astype(np.float64)
        c_pre = T._node_cost_from_env(env, Ne) * mask if capture_rewards else None
        drb, dn, db, h_new = pol(g, x, mask, h)
        alive = (done == 0)
        h = np.where(alive[:, None], h_new, h)
        drb = np.asarray(drb).reshape(-1)
        dn = np.asarray(dn); db = np.asarray(db)
        rb_exec = np.clip(0.20 + drb, 0.0, 0.85)
        nn = np.maximum(1, env.active_n)
        rb_hist.append(np.where(alive, rb_exec, np.nan))
        dn_s_hist.append(np.where(alive, np.where(mask > 0, dn, 0.0).sum(1) / np.maximum((mask > 0).sum(1), 1), np.nan))
        db_s_hist.append(np.where(alive, np.where(mask > 0, db, 0.0).sum(1) / np.maximum((mask > 0).sum(1), 1), np.nan))
        dnab_hist.append(np.where(alive, np.abs(dn).sum(1) / nn, np.nan))
        _, _, _, rew, done_new, _ = env.step(drb, dn, db)
        done = np.asarray(done_new).astype(np.int8)
        if capture_rewards:
            c_post = T._node_cost_from_env(env, Ne) * mask
            rew_list.append(np.asarray(rew, dtype=np.float64).copy())
            rnode_list.append((-(c_post - c_pre) * mask))
        if done.all():
            break
    rb_arr = np.array(rb_hist); dn_s = np.array(dn_s_hist); db_s = np.array(db_s_hist); dnab = np.array(dnab_hist)
    out = []
    for e in range(E):
        m = dict(env._ub.metrics(e))
        m["mean_rb_actual"] = float(np.nanmean(rb_arr[:, e]))
        m["mean_dn_signed"] = float(np.nanmean(dn_s[:, e]))
        m["mean_db_signed"] = float(np.nanmean(db_s[:, e]))
        m["std_dn_rungroup"] = float(np.nanstd(dnab[:, e]))
        out.append(m)
    rew_arr = np.array(rew_list) if rew_list else None
    rnode_arr = np.array(rnode_list) if rnode_list else None
    return out, rew_arr, rnode_arr


def agg(records, conds):
    """records: list of metric dicts; conds: list of 'A'/'B' aligned."""
    res = {}
    for cond in ("A", "B"):
        rows = [r for r, c in zip(records, conds) if c == cond]
        if not rows:
            continue
        a = {"slaV3": float(np.mean([r["slaV3"] for r in rows])),
             "plr": float(np.mean([r["plr"] for r in rows])),
             "mean_rb_actual": float(np.mean([r["mean_rb_actual"] for r in rows])),
             "mean_dn_signed": float(np.mean([r["mean_dn_signed"] for r in rows])),
             "mean_db_signed": float(np.mean([r["mean_db_signed"] for r in rows])),
             "std_dn_rungroup": float(np.mean([r["std_dn_rungroup"] for r in rows]))}
        for p in PILLARS:
            a[p] = float(np.mean([r[p] for r in rows]))
        a["pillar_plr_sum"] = a["pillar_plr_off"] + a["pillar_plr_on"]
        res[cond] = a
    return res


def val16_slots():
    eps = eval_val_v2._episodes(False, True, None)
    return [(ep, cond) for ep, _kind in eps for cond in ("A", "B")]


def run_val16(pol, capture_rewards=False):
    slots = val16_slots()
    records, conds, keys = [], [], []
    rew_chunks, rnode_chunks, alive_chunks = [], [], []
    for i0 in range(0, len(slots), 12):
        grp = slots[i0:i0 + 12]
        env = eval_val_v2._make_envs(grp)
        recs, rew, rnode = run_capture(env, pol, 6550, capture_rewards=capture_rewards)
        records.extend(recs)
        conds.extend([c for _ep, c in grp])
        keys.extend([f"{ep.name}|{ep.parent.name}|{c}" for ep, c in grp])
        if capture_rewards:
            rew_chunks.append((rew, [0.0 if c == "A" else 1.0 for _ep, c in grp]))
            rnode_chunks.append(rnode)
    return slots, keys, conds, records, rew_chunks, rnode_chunks


def episode_reward_totals(rew, rnode, nodemask, conds):
    """rew (T,E), rnode (T,E,Ne), nodemask (T,E,Ne), conds list len E.
    Returns per-episode dicts with raw/standardized totals."""
    T_ = rew.shape[0]
    E = rew.shape[1]
    valid = np.ones((T_, E))
    reg = np.tile(np.array([0.0 if c == "A" else 1.0 for c in conds]), (T_, 1))
    rg = np.clip(T.standardize_per_regime(rew.astype(np.float64), valid, reg), -5.0, 5.0)
    rln = np.clip(T.standardize_per_regime(rnode.astype(np.float64), valid, reg,
                                           node_mask=nodemask), -5.0, 5.0)
    rcredit = 0.4 * rg[:, :, None] + 0.6 * rln
    m = nodemask > 0
    cnt = np.maximum(m.sum(axis=2), 1)
    out = []
    for e in range(E):
        out.append({
            "r_global_raw_sum": float(rew[:, e].sum()),
            "r_local_raw_sum_mean_over_nodes": float((np.where(m[:, e], rnode[:, e], 0.0).sum(axis=1) / cnt[:, e]).sum()),
            "r_global_std_sum": float(rg[:, e].sum()),
            "r_local_std_sum_mean_over_nodes": float((np.where(m[:, e], rln[:, e], 0.0).sum(axis=1) / cnt[:, e]).sum()),
            "r_credit_std_sum_mean_over_nodes": float((np.where(m[:, e], rcredit[:, e], 0.0).sum(axis=1) / cnt[:, e]).sum()),
        })
    return out


# capture with node mask: patch run_capture to also return masks
def run_capture2(env, pol, ticks):
    E = env.E; Ne = env._ub.n_max
    ema = np.zeros((E, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(E), "tokens": np.zeros(E)}
    h = np.zeros((E, 32)); done = np.zeros(E, dtype=np.int8)
    rb_hist, dn_s_hist, db_s_hist, dnab_hist = [], [], [], []
    rew_list, rnode_list, mask_list = [], [], []
    for t in range(ticks // 5 + 5):
        g, x = eval_val_v2.obs_from_env(env, ema, prev)
        mask = env.node_mask[:, :Ne].astype(np.float64)
        c_pre = T._node_cost_from_env(env, Ne) * mask
        drb, dn, db, h_new = pol(g, x, mask, h)
        alive = (done == 0)
        h = np.where(alive[:, None], h_new, h)
        drb = np.asarray(drb).reshape(-1); dn = np.asarray(dn); db = np.asarray(db)
        rb_exec = np.clip(0.20 + drb, 0.0, 0.85)
        nn = np.maximum(1, env.active_n)
        act = mask > 0
        rb_hist.append(np.where(alive, rb_exec, np.nan))
        dn_s_hist.append(np.where(alive, np.where(act, dn, 0.0).sum(1) / np.maximum(act.sum(1), 1), np.nan))
        db_s_hist.append(np.where(alive, np.where(act, db, 0.0).sum(1) / np.maximum(act.sum(1), 1), np.nan))
        dnab_hist.append(np.where(alive, np.abs(dn).sum(1) / nn, np.nan))
        _, _, _, rew, done_new, _ = env.step(drb, dn, db)
        done = np.asarray(done_new).astype(np.int8)
        c_post = T._node_cost_from_env(env, Ne) * mask
        rew_list.append(np.asarray(rew, dtype=np.float64).copy())
        rnode_list.append((-(c_post - c_pre) * mask))
        mask_list.append(mask.copy())
        if done.all():
            break
    rb_arr = np.array(rb_hist); dn_s = np.array(dn_s_hist); db_s = np.array(db_s_hist); dnab = np.array(dnab_hist)
    out = []
    for e in range(E):
        m = dict(env._ub.metrics(e))
        m["mean_rb_actual"] = float(np.nanmean(rb_arr[:, e]))
        m["mean_dn_signed"] = float(np.nanmean(dn_s[:, e]))
        m["mean_db_signed"] = float(np.nanmean(db_s[:, e]))
        m["std_dn_rungroup"] = float(np.nanstd(dnab[:, e]))
        out.append(m)
    return out, np.array(rew_list), np.array(rnode_list), np.array(mask_list)


def slim(m):
    keys = ["slaV3", "plr", "newDelayP95", "backDelayP95"] + list(PILLARS) + \
           ["mean_rb_actual", "mean_dn_signed", "mean_db_signed", "std_dn_rungroup"]
    return {k: (round(float(m[k]), 6) if k in m else None) for k in keys}


# ---------------------------------------------------------------- stage 1
MASKS = ["rpq_true", "zero_all", "full", "drb_only", "dn_only", "db_only", "centered"]


def stage1(ckpt_step):
    d = load_receipt()
    model_path = RUN / "milestones" / f"eval_step_{ckpt_step}.json"
    ref, _doc = load_from_json(str(model_path))
    d.setdefault("diagnostic1", {})
    d["diagnostic1"][f"step_{ckpt_step}"] = {"model": str(model_path), "masks": {}}
    for mask in MASKS:
        t0 = time.time()
        pol = make_mask_policy(ref, mask)
        _slots, keys, conds, records, _rw, _rn = run_val16(pol, capture_rewards=False)
        a = agg(records, conds)
        per_slot = {k: slim(r) for k, r in zip(keys, records)}
        d["diagnostic1"][f"step_{ckpt_step}"]["masks"][mask] = {
            "agg": a, "per_slot": per_slot, "wall_s": round(time.time() - t0, 1)}
        print(f"[d1 step={ckpt_step} mask={mask}] A sla={a['A']['slaV3']:.3f} fresh={a['A']['pillar_fresh']:.3f} "
              f"undel={a['A']['pillar_undel']:.3f} rbA={a['A']['mean_rb_actual']:.4f} "
              f"B sla={a['B']['slaV3']:.3f} dnA={a['A']['mean_dn_signed']:+.4f} dbA={a['A']['mean_db_signed']:+.4f} "
              f"wall={time.time()-t0:.0f}s", flush=True)
        save_receipt(d)
    print(f"[d1 step={ckpt_step}] DONE", flush=True)


# ---------------------------------------------------------------- stage 2
def val16_with_rewards(pol):
    slots = val16_slots()
    keys, conds, records, totals = [], [], [], []
    for i0 in range(0, len(slots), 12):
        grp = slots[i0:i0 + 12]
        env = eval_val_v2._make_envs(grp)
        recs, rew, rnode, nmask = run_capture2(env, pol, 6550)
        conds_g = [c for _ep, c in grp]
        tot = episode_reward_totals(rew, rnode, nmask, conds_g)
        records.extend(recs); totals.extend(tot)
        conds.extend(conds_g)
        keys.extend([f"{ep.name}|{ep.parent.name}|{c}" for ep, c in grp])
    return keys, conds, records, totals


def train32_batch():
    gen = ProceduralEnvGen(n_max=48, ticks=2000,
                           regret_sampler=HardRegretSampler({"compound": 2.0, "storm": 1.5}))
    chosen = {"A": [], "B": []}
    batches = []
    seed = 987654
    tries = 0
    while (len(chosen["A"]) < 16 or len(chosen["B"]) < 16) and tries < 6:
        out = gen.generate(stage=2, n_envs=32, seed=seed + tries, real_frac=0.6)
        batches.append(out)
        condB = np.asarray(out["condB"])
        for i in range(len(condB)):
            c = "B" if int(condB[i]) else "A"
            if len(chosen[c]) < 16:
                chosen[c].append((tries, i))
        tries += 1
    idx = [(b, i) for b, i in chosen["A"]] + [(b, i) for b, i in chosen["B"]]
    # merge selections from (possibly several) batches into per-batch sub-batches
    by_batch = {}
    conds_all, metas = [], []
    for (b, i) in idx:
        by_batch.setdefault(b, []).append(i)
    merged = []
    for b, inds in by_batch.items():
        out = batches[b]
        sub = {}
        for k in ("arrivals_new", "arrivals_back", "capacity", "outages", "b_cap",
                  "active_n", "condB", "delay_ticks", "loss_pct"):
            sub[k] = np.asarray(out[k])[inds]
        sub["meta"] = [out["meta"][i] for i in inds]
        merged.append(sub)
        conds_all.extend(["B" if int(x) else "A" for x in np.asarray(out["condB"])[inds]])
        metas.extend(sub["meta"])
    return merged, conds_all, metas


def run_train32(pol, merged, conds_all):
    records, keys, totals = [], [], []
    off = 0
    for sub in merged:
        E = len(sub["meta"])
        env = VecEdgeEnv(n_envs=E, n_max=48, ticks=2000)
        b = dict(sub); b["b_cap"] = np.asarray(sub["b_cap"]).copy()
        env.reset_from_episode_arrays(b)
        recs, rew, rnode, nmask = run_capture2(env, pol, 2000)
        conds_g = conds_all[off:off + E]
        tot = episode_reward_totals(rew, rnode, nmask, conds_g)
        for j, (r, t_) in enumerate(zip(recs, tot)):
            records.append(r); totals.append(t_)
            keys.append(f"train_ep{off+j}|cond{conds_g[j]}|arch={sub['meta'][j].get('archetype')}")
        off += E
    return keys, records, totals


def summarize_diag2(conds, records, totals):
    res = {}
    for cond in ("A", "B"):
        idx = [i for i, c in enumerate(conds) if c == cond]
        rows = [records[i] for i in idx]
        tt = [totals[i] for i in idx]
        a = {"slaV3": float(np.mean([r["slaV3"] for r in rows])),
             "plr": float(np.mean([r["plr"] for r in rows]))}
        for p in PILLARS:
            a[p] = float(np.mean([r[p] for r in rows]))
        for k in tt[0]:
            a[k] = float(np.mean([t[k] for t in tt]))
        a["n"] = len(idx)
        res[cond] = a
    return res


def stage2():
    d = load_receipt()
    refs = {}
    for name, path in [("rpq_true", RUN / "best_joint_model.json"),
                       ("v21_131k", RUN / "milestones" / "eval_step_131072.json"),
                       ("v21_524k", RUN / "milestones" / "eval_step_524288.json")]:
        refs[name], _ = load_from_json(str(path))
    d["diagnostic2"] = {}
    # Val16
    for name, ref in refs.items():
        mask = "rpq_true" if name == "rpq_true" else "full"
        # stage2 rpq comparator: true RPQ == best step0 full (identical); use rpq_true mask on best ref
        pol = make_mask_policy(ref, mask)
        t0 = time.time()
        keys, conds, records, totals = val16_with_rewards(pol)
        s = summarize_diag2(conds, records, totals)
        d["diagnostic2"].setdefault("val16", {})[name] = {
            "summary": s,
            "per_slot": {k: {**slim(r), **t} for k, r, t in zip(keys, records, totals)},
            "wall_s": round(time.time() - t0, 1)}
        print(f"[d2 val16 {name}] A sla={s['A']['slaV3']:.3f} rg_raw={s['A']['r_global_raw_sum']:.2f} "
              f"rl_raw={s['A']['r_local_raw_sum_mean_over_nodes']:.2f} | B sla={s['B']['slaV3']:.3f} "
              f"wall={time.time()-t0:.0f}s", flush=True)
        save_receipt(d)
    # Train32
    merged, conds_all, metas = train32_batch()
    d["diagnostic2"]["train32"] = {"conds": conds_all,
                                   "meta": [{k: v for k, v in m.items()
                                             if k in ("archetype", "rho", "n", "condB", "n_phases", "phase_kinds")}
                                            for m in metas]}
    for name, ref in refs.items():
        mask = "rpq_true" if name == "rpq_true" else "full"
        pol = make_mask_policy(ref, mask)
        t0 = time.time()
        keys, records, totals = run_train32(pol, merged, conds_all)
        s = summarize_diag2(conds_all, records, totals)
        d["diagnostic2"]["train32"].setdefault(name, {
            "summary": s,
            "per_episode": {k: {**slim(r), **t} for k, r, t in zip(keys, records, totals)},
            "wall_s": round(time.time() - t0, 1)})
        print(f"[d2 train32 {name}] A sla={s['A']['slaV3']:.3f} rg_raw={s['A']['r_global_raw_sum']:.2f} "
              f"rl_raw={s['A']['r_local_raw_sum_mean_over_nodes']:.2f} | B sla={s['B']['slaV3']:.3f} "
              f"wall={time.time()-t0:.0f}s", flush=True)
        save_receipt(d)
    print("[d2] DONE", flush=True)


# ---------------------------------------------------------------- stage 3
def stage3():
    d = load_receipt()
    d.setdefault("diagnostic3", {"static_rb": {}})
    # per-slot RPQ from diagnostic1 rpq_true if available (524k/full? use 131k rpq_true records identical)
    src = None
    for st in ("step_131072", "step_524288"):
        m = d.get("diagnostic1", {}).get(st, {}).get("masks", {}).get("rpq_true")
        if m:
            src = m["per_slot"]
            break
    if src:
        d["diagnostic3"]["rpq_per_slot"] = src
        print("[d3] reused rpq_true per-slot from diagnostic1", flush=True)
    else:
        ref, _ = load_from_json(str(RUN / "best_joint_model.json"))
        _s, keys, conds, records, _r, _n = run_val16(make_mask_policy(ref, "rpq_true"))
        d["diagnostic3"]["rpq_per_slot"] = {k: slim(r) for k, r in zip(keys, records)}
    for rbv in (0.0, 0.05, 0.10, 0.20, 0.35):
        t0 = time.time()
        _s, keys, conds, records, _r, _n = run_val16(static_rb_policy(rbv))
        a = agg(records, conds)
        d["diagnostic3"]["static_rb"][str(rbv)] = {
            "agg": a, "per_slot": {k: slim(r) for k, r in zip(keys, records)},
            "wall_s": round(time.time() - t0, 1)}
        print(f"[d3 static rb={rbv}] A sla={a['A']['slaV3']:.3f} undelA={a['A']['pillar_undel']:.3f} "
              f"B sla={a['B']['slaV3']:.3f} wall={time.time()-t0:.0f}s", flush=True)
        save_receipt(d)
    print("[d3] DONE", flush=True)


# ---------------------------------------------------------------- stage 4
def stage4():
    d = load_receipt()
    err_path = RUN / "stderr.log"
    raw = err_path.read_bytes().decode("utf-8", errors="replace").replace("\x00", "")
    # strip any UTF-16-style spacing artifacts conservatively: keep as-is lines
    lines = [ln.rstrip() for ln in raw.splitlines() if ln.strip()]
    d["diagnostic4"] = {"stderr_traceback_lines": lines,
                        "stderr_raw_len_chars": len(raw)}
    print("[d4] traceback lines:", len(lines), flush=True)
    for ln in lines:
        print("  | " + ln, flush=True)
    # Module D mildness quantification
    from module_d_probe import make_probe, T_P, PH
    ref, _ = load_from_json(str(RUN / "best_joint_model.json"))
    pol = make_mask_policy(ref, "rpq_true")
    md = {}
    for n in (6, 24):
        batch = make_probe(n, 500 + n)
        arr = np.asarray(batch["arrivals_new"])[0]
        cap = np.asarray(batch["capacity"])[0]
        rho_phase = []
        for pidx in range(4):
            s, e = pidx * PH, (pidx + 1) * PH
            rho_phase.append(float(arr[:, s:e].sum() / max(cap[s:e].mean() * (e - s), 1e-9)))
        env = VecEdgeEnv(1, n_max=48, ticks=T_P)
        b = dict(batch); b["b_cap"] = np.asarray(batch["b_cap"]).copy()
        env.reset_from_episode_arrays(b)
        Ne = env._ub.n_max
        ema = np.zeros((1, 5))
        prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
                "deliv": np.zeros(1), "tokens": np.zeros(1)}
        h = np.zeros((1, 32)); done_prev = np.zeros(1)
        peak_qb = 0.0; peak_qb_finite_phase = 0.0; rb_max = 0.0
        for t in range(T_P // 5):
            env.b_cap[0] = 1800 if 1200 <= t * 5 < 1800 else 0
            g, x = eval_val_v2.obs_from_env(env, ema, prev)
            mask = env.node_mask[:, :Ne].astype(np.float32)
            drb, dn, db, hn = pol(g, x, mask, h)
            h = np.where((done_prev == 0)[:, None], hn, h)
            rb_max = max(rb_max, float(np.clip(0.20 + drb[0], 0.0, 0.85)))
            env.step(drb, dn, db)
            done_prev = env.done_flag.astype(np.float64)
            qb = env.sh_qb[0, :n]
            peak_qb = max(peak_qb, float(qb.max()) if qb.size else 0.0)
            if env.b_cap[0] > 0:
                peak_qb_finite_phase = max(peak_qb_finite_phase, float(qb.max()) if qb.size else 0.0)
        m = env._ub.metrics(0)
        md[f"N{n}"] = {"realized_rho_by_phase": [round(v, 4) for v in rho_phase],
                       "peak_qb_abs": round(peak_qb, 2),
                       "peak_qb_during_finite_P3": round(peak_qb_finite_phase, 2),
                       "peak_qb_over_bcap1800_P3": round(peak_qb_finite_phase / 1800.0, 4),
                       "rb_max": round(rb_max, 4),
                       "final_slaV3": round(float(m["slaV3"]), 4),
                       "final_plr": round(float(m["plr"]), 4),
                       "genNew_total": float(m.get("genNew", 0)),
                       "capacity_total_tokens_P3": float(cap[1200:1800].sum())}
        print(f"[d4 ModuleD N{n}] rho={md[f'N{n}']['realized_rho_by_phase']} peak_qb={peak_qb:.1f} "
              f"qb/bcapP3={md[f'N{n}']['peak_qb_over_bcap1800_P3']:.4f} rb_max={rb_max:.3f} sla={m['slaV3']:.3f}", flush=True)
    d["diagnostic4"]["module_d"] = md
    save_receipt(d)
    print("[d4] DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["1a", "1b", "2", "3", "4"])
    a = ap.parse_args()
    if a.stage == "1a":
        stage1(131072)
    elif a.stage == "1b":
        stage1(524288)
    elif a.stage == "2":
        stage2()
    elif a.stage == "3":
        stage3()
    elif a.stage == "4":
        stage4()
