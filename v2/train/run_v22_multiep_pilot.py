"""V2.2 Wave2 Multi-Episode GRPO pilot runner (Track B deliverable).

Operational config (memory-safe E8 patch proven in v2.1.4b, same total
rollout count as the blueprint's E16/12-update recommendation):
  K_ep=2 episodes per update, G=4 rollouts/episode, E=K_ep*G=8
  T=1312 (=41*32; 1310 alive macros + 2 masked tail), seq_len=32
  M_rb=40, M_node=40 (decision cadence, residual hold)
  reward_mode="terminal_sla" (G_e == -SLA_v3 final)
  adv_mode="grouped_mc_floored", group_size=4 (groups = envs [0..3], [4..7]),
  sigma_floor=0.5, group_adv_clip=3.0, antithetic_pairs=False
  gamma=1.0, gae_lambda=1.0, EPOCHS=4, MB=64
  n_chunks=(1312//32)*8=328, minibatches/epoch=ceil(328/64)=6 -> 24 nominal
  grad steps/update; seed=101.
Blueprint operational_override_for_memory_budget: E=8, K_ep=2, updates=20,
val every 5 (0,5,10,15,20) -> 20*2*4 = 160 rollouts / 40 episode-uses vs the
blueprint E16/12-update run 12*4*4 = 192 rollouts / 48 episode-uses.

Training sampler (blueprint train_sampler_mix, independent seed namespace):
  - ProceduralEnvGen(n_max=48, ticks=6550, root=repo), stage=2, seeds
    22261000 + batch (disjoint from 2226xxxx audit / 500+n Module D seeds).
    Episodes are synthesized in RAM only; real-trace ingredients come solely
    from the V1 train allowlist (data/traces/v1_v2_train_nominal) via
    procedural_gen (asserted); Val/Test/crossnode/ghent paths are never read.
  - Candidate pool generated in RAM, classified per episode, filtered to avoid
    real_train_aug Cond-B (blueprint Wave1 CHECK B failure) while keeping
    synthetic crisis Cond-B (>=50% synthetic crisis; here 100% of Cond-B).
  - Deterministic schedule: each update pairs one N6 and one N32 episode and
    one Cond-A and one Cond-B episode (4-cycle), so 20 updates cover each
    (Cond, N) stratum 10 times; regime preference pattern 11 faulty_outage /
    6 derated_no_outage / 3 nominal_no_outage per 20 slots (55/30/15);
    node-count rewrite crops an eligible candidate to N=6/32 keeping evenly
    spaced edges and rescaling capacity + b_cap by load_factor so the cropped
    episode's per-node load ratio rho and buffer ratio beta are preserved
    (documented stratum-coverage rewrite, recorded per episode).

Training loop uses the trainer API verbatim via inspect-verified kwargs
(collect_rollout cadence_rb/cadence_node/antithetic_pairs/reward_mode; update
adv_mode/group_size/sigma_floor/group_adv_clip/gae_lambda/gamma).  Missing
kwargs raise -- never a silent fallback.

Evaluation: 40-slot stratified Val selector (v2/eval/val_selector_v22.py) at
update 0, every --val-every updates and at the final update, cadence-matched
(M_rb=40/M_node=40).  Checkpoint selection follows the blueprint objective:
argmin J_sel over evaluated updates subject to CondA_sel <= 41.211168,
CondB_sel <= 48.577386, max_i worst_age_i/worst_age_i(RPQ) <= 1.05; if none
pass, argmin J_sel with violated guards flagged (never a silent fallback).
Checkpoints saved to v2/checkpoints/ as v22_<mode>_uNN.pt/.json,
v22_<mode>_best.pt/.json, v22_<mode>_best_trained.pt/.json and
v22_<mode>_final.pt/.json (torch net state dict + exported actor JSON).

CLI:
  python v2/train/run_v22_multiep_pilot.py --mode smoke --updates 2
  python v2/train/run_v22_multiep_pilot.py --mode pilot          # 20 updates
"""
import argparse
import hashlib
import inspect
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train"):
    _sp = str(ROOT / _p)
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

import train_recurrent_ppo as T  # noqa: E402
import procedural_gen as PG  # noqa: E402
import val_selector_v22 as VS  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

# ---- operational config (recorded verbatim in the receipt) ----------------
K_EP = 2
G_ROLL = 4
E_ENVS = K_EP * G_ROLL  # 8
TT = 1312
SEQ = 32
TICKS = 6550
ALIVE_MACRO_STEPS = 1310
M_RB = 40
M_NODE = 40
EPOCHS = 4
MB = 64
GAMMA = 1.0
GAE_LAMBDA = 1.0
REWARD_MODE = "terminal_sla"
ADV_MODE = "grouped_mc_floored"
GROUP_SIZE = G_ROLL  # 4: groups = [0..3], [4..7]
SIGMA_FLOOR = 0.5
GROUP_ADV_CLIP = 3.0
ANTITHETIC = False
ENT_START = 0.0015
ENT_END = 0.0005
LR0 = 1e-3
LR_MIN = 3e-5
POOL_SEED_BASE = 22261000
POOL_N_PER_BATCH = 4
POOL_TARGETS_GE32 = {("A", "faulty_outage"): 4, ("A", "derated_no_outage"): 3,
                     ("A", "nominal_no_outage"): 1, ("B", "faulty_outage"): 4,
                     ("B", "derated_no_outage"): 3, ("B", "nominal_no_outage"): 2}
POOL_MAX_BATCHES = 320
REGIME_PATTERN = (["faulty_outage"] * 11 + ["derated_no_outage"] * 6
                  + ["nominal_no_outage"] * 3)  # 20 slots: 55% / 30% / 15%

EXPECTED_DEC_RB_PER_ENV = len([t for t in range(ALIVE_MACRO_STEPS) if t % M_RB == 0])
EXPECTED_DEC_NODE_PER_ENV = len([t for t in range(ALIVE_MACRO_STEPS) if t % M_NODE == 0])
N_CHUNKS = (TT // SEQ) * E_ENVS
MINIBATCHES_PER_EPOCH = int(math.ceil(N_CHUNKS / MB))
NOMINAL_GRAD_STEPS = EPOCHS * MINIBATCHES_PER_EPOCH


# ------------------------------------------------------------- trainer API
def require_trainer_contract():
    cp = list(inspect.signature(T.collect_rollout).parameters)
    up = list(inspect.signature(T.update).parameters)
    req_c = ("cadence_rb", "cadence_node", "antithetic_pairs", "reward_mode")
    req_u = ("adv_mode", "gae_lambda", "gamma", "group_size", "sigma_floor",
             "group_adv_clip")
    miss = [f"collect_rollout.{k}" for k in req_c if k not in cp]
    miss += [f"update.{k}" for k in req_u if k not in up]
    try:
        ro_probe = T.Rollout(1, 32, 2)
        fields = sorted(k for k in vars(ro_probe) if k.isupper())
    except Exception as exc:  # noqa: BLE001
        fields = []
        miss.append(f"Rollout(probe failed {type(exc).__name__}: {exc})")
    for k in ("DEC_RB", "DEC_NODE", "RB_EXEC"):
        if k not in fields:
            miss.append(f"Rollout.{k}")
    if miss:
        raise RuntimeError(
            "V2.2 trainer contract NOT satisfied (impl-a edit missing?): "
            + ", ".join(miss)
            + f" | collect_rollout{inspect.signature(T.collect_rollout)}"
            + f" | update{inspect.signature(T.update)}")
    return {"collect_rollout_params": cp, "update_params": up,
            "rollout_fields": fields,
            "has_grouped_return_adv": hasattr(T, "_grouped_return_adv")}


def set_trainer_globals():
    T.EPOCHS = EPOCHS
    T.MB = MB
    T.LR0 = LR0
    T.LR_MIN = LR_MIN
    T.GAMMA = GAMMA
    T.LAMBDA = GAE_LAMBDA
    T.REW_SCALE = 1.0
    return {"EPOCHS": int(T.EPOCHS), "MB": int(T.MB), "LR0": float(T.LR0),
            "LR_MIN": float(T.LR_MIN), "GAMMA": float(T.GAMMA),
            "LAMBDA": float(T.LAMBDA), "REW_SCALE": float(T.REW_SCALE),
            "CLIP_COEF": float(T.CLIP_COEF), "VF_COEF": float(T.VF_COEF),
            "TARGET_KL": float(T.TARGET_KL), "MAX_GRAD_NORM": float(T.MAX_GRAD_NORM)}


def fresh_opt(net):
    crit_ids = {id(p) for n, p in net.named_parameters() if n.startswith("actor.critic")}
    T.ACTOR_PARAMS = [p for p in net.parameters() if id(p) not in crit_ids and p.requires_grad]
    T.CRITIC_PARAMS = [p for p in net.parameters() if id(p) in crit_ids]
    opt = torch.optim.Adam([{"params": T.ACTOR_PARAMS, "lr": LR0},
                            {"params": T.CRITIC_PARAMS, "lr": LR0 * 2.0}], eps=1e-5)
    return opt


def fresh_state(env):
    Ne = env._ub.n_max
    ema = np.zeros((env.E, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(env.E), "tokens": np.zeros(env.E)}
    return ema, prev, np.zeros((env.E, 32))


# ---------------------------------------------------- procedural sampler pool
def assert_train_paths_only():
    """Hard guard: real-trace ingredients come only from the V1 train allowlist."""
    eps = PG.train_episode_dirs(str(ROOT))
    PG.assert_no_test_paths(eps)
    low = [str(p).replace("\\", "/").lower() for p in eps]
    bad = [p for p in low if "traces/v1_v2_train_nominal/" not in p]
    assert not bad, f"non-train path in procedural allowlist: {bad[:3]}"
    return len(eps)


def _classify_regime(batch, e, n):
    out = batch["outages"][e, :n, :]
    cap = batch["capacity"][e, :].astype(np.float64)
    has_outage = bool(np.any(out == 0))
    cap_ratio = float(cap.max() / max(cap.min(), 1e-9)) if cap.size else 1.0
    has_derate = cap_ratio > 1.02
    if has_outage:
        return "faulty_outage", has_outage, cap_ratio
    if has_derate:
        return "derated_no_outage", has_outage, cap_ratio
    return "nominal_no_outage", has_outage, cap_ratio


def build_catalog(gen, base_seed=POOL_SEED_BASE, n_per_batch=POOL_N_PER_BATCH,
                  targets_ge32=None, max_batches=POOL_MAX_BATCHES):
    """Generate candidate pool in RAM and classify each episode (no arrays kept)."""
    targets = targets_ge32 or POOL_TARGETS_GE32
    cands = []
    stats = {"base_seed": int(base_seed), "n_per_batch": int(n_per_batch),
             "batches": 0, "total_generated": 0, "excluded_real_train_aug_B": 0,
             "guarded_real_trace_paths": 0,
             "meta_episode_path_guard": "traces/v1_v2_train_nominal only",
             "targets_ge32": {f"{c}|{r}": int(v) for (c, r), v in targets.items()},
             "targets_met": False}
    ge32 = {(c, r): 0 for c in ("A", "B")
            for r in ("faulty_outage", "derated_no_outage", "nominal_no_outage")}
    b = 0
    while b < max_batches:
        seed = base_seed + b
        batch = gen.generate(stage=2, n_envs=n_per_batch, seed=seed, real_frac=0.0)
        stats["batches"] += 1
        for e in range(n_per_batch):
            m = batch["meta"][e]
            n = int(batch["active_n"][e])
            cond = "A" if int(batch["condB"][e]) == 0 else "B"
            if "episode" in m and m["episode"]:
                PG.assert_no_test_paths([m["episode"]])
                low = str(m["episode"]).replace("\\", "/").lower()
                assert "traces/v1_v2_train_nominal/" in low, (
                    f"non-train real trace referenced by generator: {m['episode']}")
                stats["guarded_real_trace_paths"] += 1
            real_trace = bool(m.get("real_trace", False))
            if real_trace and cond == "B":
                # Blueprint: avoid real_train_aug Cond-B (Wave1 CHECK B misalignment).
                stats["excluded_real_train_aug_B"] += 1
                continue
            regime, has_out, cap_ratio = _classify_regime(batch, e, n)
            cands.append({
                "id": f"s{seed}_e{e}", "pool_idx": len(cands),
                "seed": int(seed), "env": int(e), "cond": cond, "n_src": n,
                "regime": regime, "has_outage": has_out, "cap_ratio": round(cap_ratio, 4),
                "archetype": m.get("archetype"), "control": m.get("control"),
                "real_trace": real_trace, "b_cap_src": int(batch["b_cap"][e]),
                "rho": m.get("rho"), "beta": m.get("beta"),
                "n_phases": m.get("n_phases"), "phase_kinds": m.get("phase_kinds"),
            })
            stats["total_generated"] += 1
            if n >= 32:
                ge32[(cond, regime)] += 1
        b += 1
        stats["targets_met"] = all(ge32[k] >= int(v) for k, v in targets.items())
        if stats["targets_met"]:
            break
    stats["pool_size"] = len(cands)
    stats["n_ge32"] = {f"{c}|{r}": int(ge32[(c, r)]) for c in ("A", "B")
                       for r in ("faulty_outage", "derated_no_outage", "nominal_no_outage")}
    stats["by_cond"] = {c: sum(1 for x in cands if x["cond"] == c) for c in ("A", "B")}
    stats["by_regime"] = {r: sum(1 for x in cands if x["regime"] == r)
                          for r in ("faulty_outage", "derated_no_outage", "nominal_no_outage")}
    b_caps = [x["b_cap_src"] for x in cands if x["cond"] == "B"]
    stats["B_b_cap_ge300_frac"] = (float(np.mean([v >= 300 for v in b_caps])) if b_caps else 0.0)
    stats["B_real_trace_frac"] = (float(np.mean([x["real_trace"] for x in cands if x["cond"] == "B"]))
                                  if b_caps else 0.0)
    return cands, stats


def build_schedule(updates, pool):
    """Deterministic 4-cycle schedule: each update = (Cond A, Cond B) x (N6, N32)
    crossed; regime preference follows REGIME_PATTERN (55/30/15)."""
    assert updates >= 1
    usage = {c["id"]: 0 for c in pool}
    stratum_idx = {(c, n): 0 for c in ("A", "B") for n in (6, 32)}
    schedule, fallbacks = [], []
    for u in range(updates):
        cyc = u % 4
        spec = {0: [("A", 6), ("B", 32)], 1: [("A", 32), ("B", 6)],
                2: [("B", 6), ("A", 32)], 3: [("B", 32), ("A", 6)]}[cyc]
        row = []
        for g, (cond, n_t) in enumerate(spec):
            k = stratum_idx[(cond, n_t)]
            stratum_idx[(cond, n_t)] = k + 1
            pat_idx = (k * 2 + (0 if n_t == 6 else 1)) % len(REGIME_PATTERN)
            desired = REGIME_PATTERN[pat_idx]
            eligible = [c for c in pool if c["cond"] == cond and c["n_src"] >= n_t]
            assert eligible, f"empty candidate pool for cond={cond} n>={n_t}"
            pref = [c for c in eligible if c["regime"] == desired]
            chosen_list = pref
            if cond == "B" and desired == "faulty_outage" and pref:
                p300 = [c for c in pref if c["b_cap_src"] >= 300]
                if p300:
                    chosen_list = p300
                else:
                    fallbacks.append({"update": u + 1, "group": g,
                                      "reason": "no Cond-B faulty_outage b_cap>=300 candidate; used any"})
            if chosen_list:
                chosen = min(chosen_list, key=lambda c: (usage[c["id"]], c["pool_idx"]))
            else:
                fallbacks.append({"update": u + 1, "group": g,
                                  "reason": f"no {cond}/{desired} n>={n_t}; fell back to any eligible"})
                chosen = min(eligible, key=lambda c: (usage[c["id"]], c["pool_idx"]))
            usage[chosen["id"]] += 1
            row.append({"group": g, "cond": cond, "n_target": int(n_t),
                        "desired_regime": desired, "regime_match": bool(chosen["regime"] == desired),
                        "candidate": chosen})
        schedule.append(row)
    meta = {"cycle": "4-cycle (A,N6)-(B,N32) / (A,N32)-(B,N6) / (B,N6)-(A,N32) / (B,N32)-(A,N6)",
            "regime_pattern": REGIME_PATTERN,
            "regime_pattern_frac": {"faulty_outage": 11 / 20.0,
                                    "derated_no_outage": 6 / 20.0,
                                    "nominal_no_outage": 3 / 20.0},
            "expected_decisions_per_env": {"rb": EXPECTED_DEC_RB_PER_ENV,
                                           "node": EXPECTED_DEC_NODE_PER_ENV},
            "fallbacks": fallbacks, "usage": usage,
            "n_distinct_candidates_used": int(sum(1 for v in usage.values() if v > 0))}
    return schedule, meta


def materialize_episode(gen, cand, n_target, batch_cache):
    """Materialize one candidate from its deterministic seed, cropped to n_target.

    Node-count rewrite: if n_src > n_target, take evenly spaced edges and
    rescale capacity and b_cap so the cropped episode's per-node load ratio
    rho and buffer ratio beta are preserved:
      load_factor = (total_sel / n_target) / (total_all / n_src)
      capacity_new[t] = capacity_old[t] * (n_target / n_src) * load_factor
      b_cap_new       = round(b_cap_old * load_factor)
    (=> per-node capacity_new = cap_node_old * load_factor, total load scales
    by the same factor, so rho and beta are unchanged.)  Never pads with
    phantom active nodes.
    """
    seed = int(cand["seed"])
    if seed not in batch_cache:
        batch_cache[seed] = gen.generate(stage=2, n_envs=POOL_N_PER_BATCH,
                                         seed=seed, real_frac=0.0)
    batch = batch_cache[seed]
    e = int(cand["env"])
    src_n = int(batch["active_n"][e])
    assert src_n >= n_target, f"candidate {cand['id']} n_src={src_n} < n_target={n_target}"
    an_src = batch["arrivals_new"][e, :src_n, :]
    ab_src = batch["arrivals_back"][e, :src_n, :]
    if src_n == n_target:
        idx = np.arange(src_n, dtype=np.int64)
        load_factor = 1.0
    else:
        idx = np.round(np.linspace(0, src_n - 1, n_target)).astype(np.int64)
        assert len(set(idx.tolist())) == n_target, f"crop index collision {idx.tolist()}"
        tot_all = float(an_src.sum()) + float(ab_src.sum())
        tot_sel = float(an_src[idx].sum()) + float(ab_src[idx].sum())
        load_factor = ((tot_sel / float(n_target)) / max(1e-12, tot_all / float(src_n))
                       if tot_all > 0 else 1.0)
    Tn = int(batch["arrivals_new"].shape[2])
    an = an_src[idx].astype(np.int32)
    ab = ab_src[idx].astype(np.int32)
    out = batch["outages"][e][idx].astype(np.int8)
    cap_scale = (float(n_target) / float(src_n)) * load_factor
    cap = (batch["capacity"][e].astype(np.float64) * cap_scale).astype(np.float32)
    bc_src = int(batch["b_cap"][e])
    bc = int(max(8, int(round(bc_src * load_factor)))) if bc_src > 0 else 0
    condB = int(batch["condB"][e])
    meta = {"candidate_id": cand["id"], "gen_seed": seed, "gen_env": e,
            "cond": cand["cond"], "n_source": src_n, "n_target": int(n_target),
            "crop": bool(src_n != n_target),
            "crop_edges": [int(i) for i in idx] if src_n != n_target else None,
            "load_factor": round(float(load_factor), 6),
            "cap_scale": round(float(cap_scale), 6), "b_cap_source": bc_src,
            "b_cap_scaled": bc, "condB": condB, "archetype": cand["archetype"],
            "control": cand["control"], "real_trace": cand["real_trace"],
            "regime": cand["regime"], "has_outage": cand["has_outage"],
            "cap_ratio": cand["cap_ratio"], "rho": cand["rho"], "beta": cand["beta"],
            "n_phases": cand["n_phases"], "phase_kinds": cand["phase_kinds"],
            "crop_note": ("rho/beta preserved: per-node capacity scaled by load_factor and "
                          "total load scales identically")}
    assert Tn == TICKS, f"generated episode ticks {Tn} != {TICKS}"
    assert (condB == 0) == (cand["cond"] == "A"), "cond mismatch on materialization"
    return {"arrivals_new": an[None], "arrivals_back": ab[None], "outages": out[None],
            "capacity": cap[None], "b_cap": np.array([bc], dtype=np.int32),
            "active_n": np.array([n_target], dtype=np.int32),
            "condB": np.array([condB], dtype=np.int8),
            "delay_ticks": np.array([int(batch["delay_ticks"][e])], dtype=np.int32),
            "loss_pct": np.array([int(batch["loss_pct"][e])], dtype=np.int32),
            "meta": meta}


def build_padded_grouped_batch(ep_list, G=G_ROLL):
    """Stack K_ep episodes x G copies into one E=K_ep*G padded batch.

    Consecutive groups [k*G:(k+1)*G] share episode k (grouped MC groups).
    Padded nodes (beyond each env's active_n) are zero traffic / outages=1
    and node_mask=False in the env; they never enter the actor policy path.
    """
    K = len(ep_list)
    E = K * G
    Ns = [int(ep["active_n"][0]) for ep in ep_list]
    N_pad = max(Ns)
    assert N_pad <= 48
    Tn = int(ep_list[0]["arrivals_new"].shape[2])
    arrivals_new = np.zeros((E, N_pad, Tn), dtype=np.int32)
    arrivals_back = np.zeros((E, N_pad, Tn), dtype=np.int32)
    outages = np.ones((E, N_pad, Tn), dtype=np.int8)
    capacity = np.zeros((E, Tn), dtype=np.float32)
    b_cap = np.zeros(E, dtype=np.int32)
    active_n = np.zeros(E, dtype=np.int32)
    condB = np.zeros(E, dtype=np.int8)
    delay = np.zeros(E, dtype=np.int32)
    loss = np.zeros(E, dtype=np.int32)
    for k, ep in enumerate(ep_list):
        n = int(ep["active_n"][0])
        for j in range(G):
            e = k * G + j
            arrivals_new[e, :n] = ep["arrivals_new"][0, :n]
            arrivals_back[e, :n] = ep["arrivals_back"][0, :n]
            outages[e, :n] = ep["outages"][0, :n]
            capacity[e] = ep["capacity"][0]
            b_cap[e] = int(ep["b_cap"][0])
            active_n[e] = n
            condB[e] = int(ep["condB"][0])
            delay[e] = int(ep["delay_ticks"][0])
            loss[e] = int(ep["loss_pct"][0])
    return {"arrivals_new": arrivals_new, "arrivals_back": arrivals_back,
            "outages": outages, "capacity": capacity, "b_cap": b_cap,
            "active_n": active_n, "condB": condB, "delay_ticks": delay,
            "loss_pct": loss}


# -------------------------------------------------------------- telemetry
def rollout_stats(ro, expected_dec_rb_per_env=None, expected_dec_node_per_env=None):
    exp_rb = (EXPECTED_DEC_RB_PER_ENV if expected_dec_rb_per_env is None
              else int(expected_dec_rb_per_env))
    exp_node = (EXPECTED_DEC_NODE_PER_ENV if expected_dec_node_per_env is None
                else int(expected_dec_node_per_env))
    valid = np.asarray(ro.ALIVE) > 0
    rb_exec = np.asarray(ro.RB_EXEC, dtype=np.float64)
    rb_valid = rb_exec[valid]
    dec_rb = np.asarray(ro.DEC_RB) > 0
    dec_node = np.asarray(ro.DEC_NODE) > 0
    mask = np.asarray(ro.MASK) > 0
    sel_node = dec_node[:, :, None] & mask & valid[:, :, None]
    dn_c = np.clip(np.asarray(ro.U_DN, dtype=np.float64), -2.0, 2.0)
    dn_vals = dn_c[sel_node] if sel_node.any() else np.zeros(0)
    G_e = (np.asarray(ro.REW, dtype=np.float64) * valid.astype(np.float64)).sum(axis=0)
    finite = bool(
        np.all(np.isfinite(ro.REW)) and np.all(np.isfinite(ro.U_RB))
        and np.all(np.isfinite(ro.RB_EXEC)) and np.all(np.isfinite(ro.OLD_LP))
        and np.all(np.isfinite(ro.VAL)) and np.all(np.isfinite(ro.MASK))
        and np.all(np.isfinite(ro.G)) and np.all(np.isfinite(ro.X)))
    return {
        "n_valid_steps": int(valid.sum()),
        "mean_rb_train": float(rb_valid.mean()) if rb_valid.size else 0.0,
        "p_rb_eq0_train": float((rb_valid == 0.0).mean()) if rb_valid.size else 0.0,
        "std_dn_train": float(dn_vals.std()) if dn_vals.size else 0.0,
        "mean_abs_dn_train": float(np.abs(dn_vals).mean()) if dn_vals.size else 0.0,
        "dec_rb_rows": int(dec_rb.sum()),
        "dec_node_rows": int(dec_node.sum()),
        "dec_rb_rows_expected": int(exp_rb * ro.E),
        "dec_node_rows_expected": int(exp_node * ro.E),
        "dec_rb_rows_match": bool(int(dec_rb.sum()) == exp_rb * ro.E),
        "dec_node_rows_match": bool(int(dec_node.sum()) == exp_node * ro.E),
        "dec_node_entries": int(sel_node.sum()),
        "mean_mu_rb_train": None,
        "mean_mu_rb_train_note": ("rollout.MU_RB absent; deterministic_mean_mu_rb from "
                                  "val_selector evals is the telemetry for mu_rb"),
        "G_e_per_env": [float(v) for v in G_e],
        "G_e_mean": float(np.mean(G_e)),
        "finite": finite,
    }


# ------------------------------------------------------------- checkpoints
def save_checkpoint(net, prefix_path, update, config, meta=None):
    """Atomic .pt (net state dict) + exported actor .json (export_actor parity)."""
    pt = Path(str(prefix_path) + ".pt")
    js = Path(str(prefix_path) + ".json")
    pt.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": "v22_multiep_ppo_net", "net_state_dict": net.state_dict(),
               "update": int(update), "config": config, "meta": meta or {}}
    tmp_pt = pt.with_suffix(".pt.tmp")
    torch.save(payload, str(tmp_pt))
    os.replace(tmp_pt, pt)
    tmp_js = Path(str(js) + ".tmp")
    md = T.export_actor(net, str(tmp_js),
                        {"update": int(update), "source": "v22_multiep_pilot",
                         "mode": config.get("mode"), **(meta or {})})
    os.replace(tmp_js, js)
    return {"pt": str(pt), "json": str(js), "export_parity": float(md),
            "pt_bytes": int(pt.stat().st_size), "json_bytes": int(js.stat().st_size)}


def copy_checkpoint(src_prefix, dst_prefix):
    out = {}
    for ext in (".pt", ".json"):
        src = Path(str(src_prefix) + ext)
        dst = Path(str(dst_prefix) + ext)
        assert src.exists(), f"checkpoint source missing: {src}"
        tmp = Path(str(dst) + ".tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        out[ext[1:]] = str(dst)
    out["source"] = str(src_prefix)
    return out


# --------------------------------------------------- V2.2b Wave2 locked config
V22B_UPDATES_SMOKE = 4      # 1 sweep: all 8 strata once
V22B_UPDATES_PILOT = 60     # 15 sweeps x 4 rounds (SRR locked)
V22B_VAL_EVERY = 10         # selector evals at 0,10,20,30,40,50,60 (pilot)
V22B_M_RB = 131             # Wave1 locked (SNR-probed; Module-D under-power flagged)
V22B_M_NODE = 64            # Wave1 locked
V22B_SIGMA_FLOOR = 0.08     # Wave1 locked (real-trace Cond-B calibration)
V22B_DEADBAND = 0.08        # Wave1 locked (w_k = min(1, std_k/deadband))
V22B_GROUP_ADV_CLIP = 3.0
V22B_ALIVE_MACRO_STEPS = 1310
V22B_EXPECTED_DEC_RB_PER_ENV = len([t for t in range(V22B_ALIVE_MACRO_STEPS)
                                    if t % V22B_M_RB == 0])
V22B_EXPECTED_DEC_NODE_PER_ENV = len([t for t in range(V22B_ALIVE_MACRO_STEPS)
                                      if t % V22B_M_NODE == 0])
V22B_MANIFEST_PATH = ROOT / "v2" / "reports" / "v22b_train_pool_manifest.json"
V22B_TRAINER_CRITIC_STABILITY_KEYS = ("POPART_SIGMA_FLOOR", "VALUE_LOSS_BETA",
                                      "V_TARGET_CLIP", "VF_CLIP")

# --------------------------------------------------- V2.2c Wave2 locked config
V22C_UPDATES_SMOKE = 4      # 1 sweep of 4 rounds: all 8 strata visited once
V22C_UPDATES_PILOT = 48     # 12 sweeps x 4 rounds over the 24-episode strata
V22C_VAL_EVERY = 8          # selector evals 0,8,16,24,32,40,48 (pilot)
V22C_M_RB = 64
V22C_M_NODE = 64
V22C_SIGMA_FLOOR = 0.08
V22C_DEADBAND = 0.08
V22C_GROUP_ADV_CLIP = 3.0
V22C_ALIVE_MACRO_STEPS = 1310
V22C_EXPECTED_DEC_RB_PER_ENV = len([t for t in range(V22C_ALIVE_MACRO_STEPS)
                                    if t % V22C_M_RB == 0])
V22C_EXPECTED_DEC_NODE_PER_ENV = len([t for t in range(V22C_ALIVE_MACRO_STEPS)
                                      if t % V22C_M_NODE == 0])
V22C_MANIFEST_PATH = ROOT / "v2" / "reports" / "v22c_train_pool_manifest.json"
V22C_BIAS_L2_DEFAULT = 0.01
V22C_BIAS_CLAMP_DEFAULT = 0.05
V22C_EV_SANE_ABS_MAX = 1e3
V22C_FRAC_BELOW_FLOOR_B_MAX_MEAN = 0.50


def require_trainer_contract_v22c():
    """V2.2c trainer contract: trust-region rollout/update + bias controls."""
    base = require_trainer_contract()
    cp = list(inspect.signature(T.collect_rollout).parameters)
    up = list(inspect.signature(T.update).parameters)
    miss = []
    if "rb_trust_region" not in cp:
        miss.append("collect_rollout.rb_trust_region")
    for k in ("rb_bias_l2", "rb_bias_clamp"):
        if k not in up:
            miss.append(f"update.{k}")
    if not hasattr(T, "_trust_region_bounds"):
        miss.append("trainer._trust_region_bounds")
    fields = base.get("rollout_fields", [])
    for k in ("B_CAP", "LOW_T", "HIGH_T", "MU_RB"):
        if k not in fields:
            miss.append(f"Rollout.{k}")
    if miss:
        raise RuntimeError(
            "V2.2c trainer contract NOT satisfied (impl-a edit missing?): "
            + ", ".join(miss)
            + f" | collect_rollout{inspect.signature(T.collect_rollout)}"
            + f" | update{inspect.signature(T.update)}"
            + f" | Rollout fields={fields}")
    out = dict(base)
    out["v22c"] = {
        "collect_rollout_params": cp, "update_params": up,
        "rollout_fields": fields,
        "has_trust_region_bounds": True,
        "rb_bias_l2_supported": True, "rb_bias_clamp_supported": True,
    }
    return out


def check_deadband_contract(poll_s=30.0):
    """V2.2b requires trainer.update(deadband=...) to exist (locked deadband=0.08).

    Polls (bounded) if impl-a's trainer edit has not landed yet, then raises --
    never silently falls back to the deadband=0 legacy formula.
    """
    def _has():
        return ("deadband" in inspect.signature(T.update).parameters
                and "deadband" in inspect.signature(T._grouped_return_adv).parameters)

    polled_s = 0.0
    if not _has() and float(poll_s) > 0:
        import importlib
        t0 = time.time()
        print(f"[v22b][WARN] trainer update/_grouped_return_adv missing deadband kwarg "
              f"(impl-a edit pending); polling up to {float(poll_s):.0f}s ...", flush=True)
        while time.time() - t0 < float(poll_s):
            time.sleep(2.0)
            try:
                importlib.reload(T)
            except Exception as exc:  # noqa: BLE001
                print(f"[v22b][poll] reload failed: {type(exc).__name__}: {exc}", flush=True)
            if _has():
                print(f"[v22b][poll] deadband kwarg appeared after {time.time() - t0:.1f}s",
                      flush=True)
                break
        polled_s = time.time() - t0
    if not _has():
        raise RuntimeError(
            "V2.2b locked config requires train_recurrent_ppo.update(deadband=0.08) + "
            "_grouped_return_adv(deadband=...); kwarg missing "
            f"(update params={list(inspect.signature(T.update).parameters)}). "
            "Refusing silent fallback to deadband=0.")
    return {"deadband_supported": True,
            "grouped_return_adv_deadband_supported": True,
            "deadband_value": float(V22B_DEADBAND),
            "poll_s": float(polled_s)}


def _agg_metric(vals):
    v = [float(x) for x in vals if x is not None and np.isfinite(float(x))]
    if not v:
        return None
    return {"min": float(min(v)), "mean": float(np.mean(v)), "max": float(max(v)),
            "last": float(v[-1]), "n": len(v)}


def pick_best_v22b(evaluated):
    """V2.2b best selection (u00 baseline vs trained guard-passing checkpoints).

    Rule (Wave1 locked): choose argmin J_sel among trained (update>0)
    guard-passing checkpoints that STRICTLY beat the u00 zero-init baseline
    (J_sel < u00_J_sel).  If none qualifies, fall back honestly to u00 with
    best_fallback_u00=True / guard_violation_flagged=True.  u00 is never
    reported as a trained selection.
    """
    u00s = [e for e in evaluated if int(e["update"]) == 0]
    trained = [e for e in evaluated if int(e["update"]) > 0]
    trained_pass = [e for e in trained if e["guards_pass"]]
    u00 = u00s[0] if u00s else None
    info = {
        "policy": ("argmin J_sel over trained(update>0) guard-passing checkpoints with "
                   "J_sel < u00_J_sel; else honest u00 fallback (flagged)"),
        "u00_evaluated": u00 is not None,
        "u00_J_sel": float(u00["J_sel"]) if u00 else None,
        "u00_guards_pass": bool(u00["guards_pass"]) if u00 else None,
        "trained_updates_evaluated": [int(e["update"]) for e in trained],
        "trained_guard_pass_updates": [int(e["update"]) for e in trained_pass],
    }
    if u00 is not None:
        better = [e for e in trained_pass if float(e["J_sel"]) < float(u00["J_sel"])]
        info["trained_guard_pass_beating_u00"] = [int(e["update"]) for e in better]
        if better:
            b = min(better, key=lambda e: (float(e["J_sel"]), int(e["update"])))
            decision = {"selected_update": int(b["update"]), "selected_is_trained": True,
                        "best_fallback_u00": False, "guard_violation_flagged": False,
                        "reason": "trained guard-passing checkpoint strictly beats u00 J_sel",
                        "entry": b}
        else:
            decision = {"selected_update": 0, "selected_is_trained": False,
                        "best_fallback_u00": True, "guard_violation_flagged": True,
                        "reason": ("no trained (update>0) guard-passing checkpoint strictly "
                                   "beat u00 J_sel; honest fallback to u00 baseline"),
                        "entry": u00}
    elif trained_pass:
        b = min(trained_pass, key=lambda e: (float(e["J_sel"]), int(e["update"])))
        decision = {"selected_update": int(b["update"]), "selected_is_trained": True,
                    "best_fallback_u00": False, "guard_violation_flagged": False,
                    "reason": "u00 not evaluated; best guard-passing trained checkpoint",
                    "entry": b}
    elif trained:
        b = min(trained, key=lambda e: (float(e["J_sel"]), int(e["update"])))
        decision = {"selected_update": int(b["update"]), "selected_is_trained": True,
                    "best_fallback_u00": False, "guard_violation_flagged": True,
                    "reason": "u00 not evaluated; no trained checkpoint passed guards; "
                              "argmin J_sel flagged",
                    "entry": b}
    else:
        return None, {**info, "selected_update": None, "selected_is_trained": False,
                      "best_fallback_u00": False, "guard_violation_flagged": False,
                      "reason": "no checkpoints evaluated"}
    ent = decision["entry"]
    info.update({k: v for k, v in decision.items() if k != "entry"})
    info["selected_metrics"] = {
        "update": int(ent["update"]), "J_sel": float(ent["J_sel"]),
        "CondA_sel": float(ent["CondA_sel"]), "CondB_sel": float(ent["CondB_sel"]),
        "guards_pass": bool(ent["guards_pass"]),
        "condA_ok": bool(ent["condA_ok"]), "condB_ok": bool(ent["condB_ok"]),
        "age_max_ok": bool(ent["age_max_ok"]), "age_mean_ok": bool(ent["age_mean_ok"]),
    }
    return ent, info


def pick_best_trained_v22b(evaluated):
    """Best checkpoint among trained (update>0) evaluations only."""
    trained = [e for e in evaluated if int(e["update"]) > 0]
    if not trained:
        return None, None
    tp = [e for e in trained if e["guards_pass"]]
    if tp:
        b = min(tp, key=lambda e: (float(e["J_sel"]), int(e["update"])))
        info = {"selected_update": int(b["update"]), "guard_violation_flagged": False,
                "reason": "argmin J_sel among trained guard-passing checkpoints",
                "trained_guard_pass_updates": [int(e["update"]) for e in tp]}
    else:
        b = min(trained, key=lambda e: (float(e["J_sel"]), int(e["update"])))
        info = {"selected_update": int(b["update"]), "guard_violation_flagged": True,
                "reason": "no trained checkpoint passed guards; argmin J_sel flagged",
                "trained_guard_pass_updates": []}
    info["selected_metrics"] = {
        "update": int(b["update"]), "J_sel": float(b["J_sel"]),
        "CondA_sel": float(b["CondA_sel"]), "CondB_sel": float(b["CondB_sel"]),
        "guards_pass": bool(b["guards_pass"]),
    }
    return b, info


def main_v22b(a):
    """V2.2b SRR pilot/smoke runner (Track B)."""
    import train_pool_v22b as P2  # lazy: avoid v22 import coupling
    mode = a.mode
    assert mode in ("smoke", "pilot")
    updates = (int(a.updates) if a.updates is not None
               else (V22B_UPDATES_SMOKE if mode == "smoke" else V22B_UPDATES_PILOT))
    assert 1 <= updates <= V22B_UPDATES_PILOT, (
        f"v22b SRR locked to 1..{V22B_UPDATES_PILOT} updates, got {updates}")
    val_every = int(a.val_every) if a.val_every is not None else V22B_VAL_EVERY
    assert val_every >= 1, f"--val-every must be >= 1, got {val_every}"
    seed = int(a.seed)
    prefix = "v22b_smoke" if mode == "smoke" else "v22b_pilot"
    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = (Path(a.out) if a.out else
                ROOT / "v2" / "reports" / (
                    "v22b_smoke_receipt.json" if mode == "smoke" else "v22b_train_receipt.json"))
    manifest_path = (Path(a.manifest_out) if getattr(a, "manifest_out", "")
                     else V22B_MANIFEST_PATH)
    t_run0 = time.time()

    deadband_contract = check_deadband_contract(
        poll_s=float(getattr(a, "deadband_poll_s", 30.0)))
    contract = require_trainer_contract()
    contract.update(deadband_contract)
    globs = set_trainer_globals()
    critic_stability = {k: float(getattr(T, k)) for k in V22B_TRAINER_CRITIC_STABILITY_KEYS
                        if hasattr(T, k)}
    print(f"[v22b][contract] deadband_supported=True value={V22B_DEADBAND} "
          f"collect_kw=['cadence_rb','cadence_node','antithetic_pairs','reward_mode'] "
          f"update_kw=['adv_mode','group_size','sigma_floor','deadband','group_adv_clip',"
          f"'gae_lambda','gamma'] critic_stability={critic_stability}", flush=True)

    # ---- selector panel + RPQ reference (relative guard thresholds)
    slots, slots_src = VS.load_slots()
    rpq_ref = VS.get_rpq_reference(slots, cache_path=a.rpq_ref, E_batch=a.E_batch,
                                   progress=False)
    sel_rpq_a = float(rpq_ref["weighted_rpq"]["CondA"]["slaV3"])
    sel_rpq_b = float(rpq_ref["weighted_rpq"]["CondB"]["slaV3"])
    guard_thresholds = {
        "sel_rpq_A": sel_rpq_a, "sel_rpq_B": sel_rpq_b,
        "guard_condA": float(sel_rpq_a + VS.GUARD_TOL),
        "guard_condB": float(sel_rpq_b + VS.GUARD_TOL),
        "tolerance": float(VS.GUARD_TOL),
        "age_floor": float(VS.AGE_BONUS_FLOOR),
        "age_max_floored": float(VS.AGE_RATIO_MAX_FLOORED),
        "age_mean_floored": float(VS.AGE_RATIO_MEAN_MAX),
    }
    rpq_for_receipt = {
        "source": rpq_ref.get("source"),
        "blueprint_calibration_max_abs_diff": rpq_ref["blueprint_calibration_max_abs_diff"],
        "J_sel": float(rpq_ref["weighted_rpq"]["overall"]["slaV3"]),
        "CondA_sel": sel_rpq_a, "CondB_sel": sel_rpq_b,
        "N6_sel": float(rpq_ref["weighted_rpq"]["N6"]["slaV3"]),
        "N32_sel": float(rpq_ref["weighted_rpq"]["N32"]["slaV3"]),
        "guard_thresholds_relative": guard_thresholds,
        "guard_constants_full160_legacy": {"CondA": VS.FULL160_RPQ_A,
                                           "CondB": VS.FULL160_RPQ_B,
                                           "tolerance": VS.GUARD_TOL},
    }
    print(f"[v22b][rpq] source={rpq_for_receipt['source']} "
          f"calib={rpq_for_receipt['blueprint_calibration_max_abs_diff']:.3e} "
          f"sel_RPQ_A={sel_rpq_a:.6f} sel_RPQ_B={sel_rpq_b:.6f} "
          f"guardA<={guard_thresholds['guard_condA']:.6f} "
          f"guardB<={guard_thresholds['guard_condB']:.6f} "
          f"age_max<={VS.AGE_RATIO_MAX_FLOORED} age_mean<={VS.AGE_RATIO_MEAN_MAX}",
          flush=True)

    # ---- training pool + SRR schedule
    t_pool0 = time.time()
    pool_res = P2.build_pool(manifest_path=manifest_path, write_manifest=True,
                             progress=False)
    catalog, manifest = pool_res["catalog"], pool_res["manifest"]
    t_pool = time.time() - t_pool0
    assert Path(manifest_path).exists(), f"pool manifest missing: {manifest_path}"
    schedule, sched_meta = P2.build_srr_schedule(updates, catalog)
    pool_summary = {k: manifest.get(k) for k in (
        "module", "version", "wall_s", "T_ticks", "total", "total_new_rt8",
        "restored_real_train_aug_B_count", "strata_counts", "strata_min_count",
        "real_trace_frac", "real_trace_frac_by_stratum", "real_trace_frac_by_cond",
        "rt8_new_distinct_trace_roll_identities")}
    pool_manifest_rec = {
        "path": str(manifest_path),
        "exists": True,
        "sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        "summary": pool_summary,
    }
    print(f"[v22b][pool] manifest={manifest_path} total={manifest['total']} "
          f"rt8={manifest['total_new_rt8']} restored97={manifest['restored_real_train_aug_B_count']} "
          f"real_trace_frac={manifest['real_trace_frac']['overall']} "
          f"strata_counts={manifest['strata_counts']} wall={t_pool:.1f}s", flush=True)
    print(f"[v22b][srr] updates={updates} sweeps={sched_meta['sweeps']} "
          f"episode_uses={sched_meta['episode_uses']} "
          f"distinct_episodes={sched_meta['distinct_episodes_used']} "
          f"strata_visits={sched_meta['strata_visits']}", flush=True)

    # ---- net / optimizer / PopArt
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = T.PPONet("full", init_gain=0.0)
    opt = fresh_opt(net)
    pop = T.PopArt()
    pol_wrap = VS.TorchActorPolicy(net.actor)

    config = {
        "version": "v22b", "mode": mode, "updates": updates, "seed": seed,
        "K_ep": K_EP, "G": G_ROLL, "E": E_ENVS, "T": TT, "seq_len": SEQ,
        "ticks": TICKS, "alive_macro_steps": V22B_ALIVE_MACRO_STEPS,
        "M_rb": V22B_M_RB, "M_node": V22B_M_NODE,
        "EPOCHS": EPOCHS, "MB": MB, "n_chunks": N_CHUNKS,
        "minibatches_per_epoch": MINIBATCHES_PER_EPOCH,
        "nominal_grad_steps_per_update": NOMINAL_GRAD_STEPS,
        "gamma": GAMMA, "gae_lambda": GAE_LAMBDA,
        "reward_mode": REWARD_MODE, "adv_mode": ADV_MODE,
        "group_size": GROUP_SIZE, "sigma_floor": V22B_SIGMA_FLOOR,
        "deadband": V22B_DEADBAND, "group_adv_clip": V22B_GROUP_ADV_CLIP,
        "antithetic_pairs": ANTITHETIC,
        "ent_coef": f"{ENT_START} -> {ENT_END} linear over updates",
        "lr": f"LR0={LR0} -> LR_MIN={LR_MIN} cosine via update(progress)",
        "lr_min_ratio": LR_MIN / LR0,
        "variant": "full", "init_gain": 0.0,
        "log_std_rb_init": float(inspect.signature(T.PPONet.__init__).parameters["log_std_rb"].default),
        "log_std_node_init": float(inspect.signature(T.PPONet.__init__).parameters["log_std_node"].default),
        "sigma_rb_init": float(np.exp(float(inspect.signature(T.PPONet.__init__).parameters["log_std_rb"].default))),
        "sigma_node_init": float(np.exp(float(inspect.signature(T.PPONet.__init__).parameters["log_std_node"].default))),
        "expected_dec_rb_rows": V22B_EXPECTED_DEC_RB_PER_ENV * E_ENVS,
        "expected_dec_node_rows": V22B_EXPECTED_DEC_NODE_PER_ENV * E_ENVS,
        "expected_dec_rb_per_env": V22B_EXPECTED_DEC_RB_PER_ENV,
        "expected_dec_node_per_env": V22B_EXPECTED_DEC_NODE_PER_ENV,
        "val_every": val_every, "no_eval": bool(a.no_eval),
        "val_modes": ["cadence_matched"],
        "selector_cadence_rb": V22B_M_RB,
        "selector_cadence_node": V22B_M_NODE,
        "selector_cadence": {
            "M_rb": V22B_M_RB, "M_node": V22B_M_NODE,
            "note": ("v22b selector evaluations use cadence_rb=131, cadence_node=64 "
                     "(same as v22b training/deployment cadence) via evaluate_selector "
                     "cadence override; the RPQ reference is prediction-only residual=0 "
                     "so its per-slot SLA/ages are cadence-independent and the "
                     "rpq_ref.weighted_rpq guard thresholds remain valid"),
        },
        "selector_E_batch": int(a.E_batch),
        "trainer_module_globals": globs,
        "trainer_critic_stability": critic_stability,
        "trainer_contract": contract,
        "pool_manifest_path": str(manifest_path),
        "srr_protocol": "SRR 15 sweeps x 4 rounds (updated u=4s+r: g0 CondA, g1 CondB)",
        "srr_round_map": sched_meta["round_map"],
        "module_d_cadence_flag": ("M_rb=131 -> <=1 decision per 600-tick Module-D phase "
                                  "(structural under-power, not policy failure)"),
        "operational_note": ("V2.2b Wave2 SRR: 60 updates = 15 sweeps x 4; every update "
                             "1 Cond-A (group0) + 1 Cond-B (group1); within-stratum "
                             "round-robin over [restored V2.2 ids, RT8 j=0..15]; sigma_floor=0.08 "
                             "deadband=0.08; terminal_sla; grouped_mc_floored; antithetic OFF; "
                             "gamma=1 lambda=1; E8/K_ep2/G4/T1312 seq32 MB64 EPOCHS4; seed=101; "
                             "selector evals at M_rb=131/M_node=64."),
    }
    print(f"[v22b][config] mode={mode} updates={updates} seed={seed} E={E_ENVS} K_ep={K_EP} "
          f"G={G_ROLL} T={TT} M_rb={V22B_M_RB} M_node={V22B_M_NODE} gamma={GAMMA} "
          f"gae_lambda={GAE_LAMBDA} adv_mode={ADV_MODE} group_size={GROUP_SIZE} "
          f"sigma_floor={V22B_SIGMA_FLOOR} deadband={V22B_DEADBAND} "
          f"clip={V22B_GROUP_ADV_CLIP} EPOCHS={EPOCHS} MB={MB} n_chunks={N_CHUNKS} "
          f"val_every={val_every} no_eval={bool(a.no_eval)}", flush=True)

    # ---- zero-init RPQ equivalence (both selector eval modes)
    step0_slot = slots[0]
    step0_check = VS.zero_init_rpq_equivalence(
        step0_slot, actor_policy=pol_wrap, rpq_ref=rpq_ref,
        modes=("cadence_matched", "every_step"), E_batch=1,
        cadence_rb=V22B_M_RB, cadence_node=V22B_M_NODE)
    step0_check["slot_key"] = step0_slot["key"]
    step0_check["cadence"] = {"cadence_matched": [V22B_M_RB, V22B_M_NODE],
                              "every_step": [1, 1]}
    step0_check["note"] = (
        "zero-init actor exact RPQ equivalence asserted on calibration slot at "
        "selector cadence 131/64 (cadence_matched) and every_step; the v22_rpq_ref "
        "panel itself uses the exact numpy rb_base_np prediction-only path "
        "(residual=0 -> cadence-independent).")
    print(f"[v22b][step0] zero-init RPQ equivalence slot={step0_slot['key']} "
          f"diffs={step0_check['diffs']} pass={step0_check['pass']}", flush=True)

    env = VecEdgeEnv(n_envs=E_ENVS, n_max=48, ticks=TICKS)
    trajectory, selector_evals, evaluated, checkpoint_files = [], [], [], []
    n_nan = 0
    best_saved = {"update": None, "checkpoint": None}
    best_trained_saved = {"update": None, "checkpoint": None}

    def _refresh_best():
        b, binfo = pick_best_v22b(evaluated)
        if b is not None:
            if best_saved.get("update") != int(b["update"]) or not best_saved.get("checkpoint"):
                cp = copy_checkpoint(b["ckpt_prefix"], ckpt_dir / f"{prefix}_best")
            else:
                cp = best_saved["checkpoint"]
            best_saved.clear()
            best_saved.update({
                "update": int(b["update"]), "selected_update": int(b["update"]),
                "J_sel": float(b["J_sel"]), "guards_pass": bool(b["guards_pass"]),
                "condA_ok": bool(b["condA_ok"]), "condB_ok": bool(b["condB_ok"]),
                "age_max_ok": bool(b["age_max_ok"]), "age_mean_ok": bool(b["age_mean_ok"]),
                "selected_is_trained": bool(b["update"] > 0),
                "best_fallback_u00": bool(binfo.get("best_fallback_u00", False)),
                "guard_violation_flagged": bool(binfo.get("guard_violation_flagged", False)),
                "selection_info": binfo, "checkpoint": cp,
            })
        bt, btinfo = pick_best_trained_v22b(evaluated)
        if bt is not None:
            if (best_trained_saved.get("update") != int(bt["update"])
                    or not best_trained_saved.get("checkpoint")):
                cpt = copy_checkpoint(bt["ckpt_prefix"], ckpt_dir / f"{prefix}_best_trained")
            else:
                cpt = best_trained_saved["checkpoint"]
            best_trained_saved.clear()
            best_trained_saved.update({
                "update": int(bt["update"]), "selected_update": int(bt["update"]),
                "J_sel": float(bt["J_sel"]), "guards_pass": bool(bt["guards_pass"]),
                "guard_violation_flagged": bool(btinfo.get("guard_violation_flagged", False)),
                "selection_info": btinfo, "checkpoint": cpt,
            })

    def evaluate_and_save(u_num, note=""):
        net.eval()
        t_ev0 = time.time()
        sel = VS.evaluate_selector(pol_wrap, mode="cadence_matched", slots=slots,
                                   rpq_ref=rpq_ref, E_batch=a.E_batch,
                                   progress=False, tag=f"u{u_num:02d}",
                                   cadence_rb=V22B_M_RB, cadence_node=V22B_M_NODE)
        assert int(sel["cadence_rb"]) == V22B_M_RB and int(sel["cadence_node"]) == V22B_M_NODE, (
            f"v22b selector eval cadence mismatch: {sel['cadence_rb']}/{sel['cadence_node']}")
        sel_wall = time.time() - t_ev0
        ck = save_checkpoint(
            net, ckpt_dir / f"{prefix}_u{u_num:02d}", u_num, config,
            meta={"version": "v22b", "J_sel": sel["J_sel"],
                  "guards_pass": sel["guards_pass"], "tag": f"u{u_num:02d}"})
        mu_det = {
            "overall": float(sel["aggregates"]["overall"]["mean_mu_rb"]),
            "CondA": float(sel["aggregates"]["CondA"]["mean_mu_rb"]),
            "CondB": float(sel["aggregates"]["CondB"]["mean_mu_rb"]),
            "mean_rb_overall": float(sel["aggregates"]["overall"]["mean_rb"]),
            "mean_rb_CondA": float(sel["aggregates"]["CondA"]["mean_rb"]),
            "mean_rb_CondB": float(sel["aggregates"]["CondB"]["mean_rb"]),
            "cadence_rb": int(sel["cadence_rb"]),
            "cadence_node": int(sel["cadence_node"]),
            "source": "val_selector deterministic cadence_matched (131/64) panel",
        }
        ev_rec = {
            "update": int(u_num), "version": "v22b", "note": note,
            "cadence_rb": int(sel["cadence_rb"]),
            "cadence_node": int(sel["cadence_node"]),
            "J_sel": float(sel["J_sel"]), "CondA_sel": float(sel["CondA_sel"]),
            "CondB_sel": float(sel["CondB_sel"]), "N6_sel": float(sel["N6_sel"]),
            "N32_sel": float(sel["N32_sel"]),
            "guards": sel["guards"], "guards_pass": bool(sel["guards_pass"]),
            "condA_ok": bool(sel["condA_ok"]), "condB_ok": bool(sel["condB_ok"]),
            "age_max_ok": bool(sel["age_max_ok"]), "age_mean_ok": bool(sel["age_mean_ok"]),
            "guard_thresholds": sel["guard_thresholds"],
            "guard_margins": sel["guard_margins"],
            "age_ratio_max_floored": float(sel["age_ratio_max_floored"]),
            "age_ratio_weighted_mean_floored": float(sel["age_ratio_weighted_mean_floored"]),
            "age_ratio_max_raw": float(sel["age_ratio_max_raw"]),
            "mu_rb_det": mu_det,
            "status": sel["status"], "n_nan_fields": int(sel["n_nan_fields"]),
            "finite": bool(sel["finite"]),
            "aggregates": sel["aggregates"], "per_slot": sel["per_slot"],
            "timing": {"selector_eval_wall_s": float(sel["timing"]["selector_eval_wall_s"]),
                       "total_wall_s": float(sel_wall)},
            "checkpoint": ck,
        }
        selector_evals.append(ev_rec)
        entry = {
            "update": int(u_num),
            "cadence_rb": int(sel["cadence_rb"]),
            "cadence_node": int(sel["cadence_node"]),
            "J_sel": float(sel["J_sel"]), "CondA_sel": float(sel["CondA_sel"]),
            "CondB_sel": float(sel["CondB_sel"]), "N6_sel": float(sel["N6_sel"]),
            "N32_sel": float(sel["N32_sel"]),
            "guards_pass": bool(sel["guards_pass"]),
            "condA_ok": bool(sel["condA_ok"]), "condB_ok": bool(sel["condB_ok"]),
            "age_max_ok": bool(sel["age_max_ok"]), "age_mean_ok": bool(sel["age_mean_ok"]),
            "age_ratio_max_floored": float(sel["age_ratio_max_floored"]),
            "age_ratio_weighted_mean_floored": float(sel["age_ratio_weighted_mean_floored"]),
            "age_ratio_max_raw": float(sel["age_ratio_max_raw"]),
            "margins": sel["guard_margins"],
            "mu_rb_det": mu_det,
            "ckpt_prefix": str(ckpt_dir / f"{prefix}_u{u_num:02d}"),
        }
        evaluated.append(entry)
        checkpoint_files.append(ck)
        _refresh_best()
        if trajectory and int(trajectory[-1]["update"]) == int(u_num):
            trajectory[-1]["mu_rb_det"] = mu_det
            trajectory[-1]["selector_J_sel"] = float(sel["J_sel"])
            trajectory[-1]["selector_guards_pass"] = bool(sel["guards_pass"])
            trajectory[-1]["selector_condA_ok"] = bool(sel["condA_ok"])
            trajectory[-1]["selector_condB_ok"] = bool(sel["condB_ok"])
            trajectory[-1]["selector_age_max_ok"] = bool(sel["age_max_ok"])
            trajectory[-1]["selector_age_mean_ok"] = bool(sel["age_mean_ok"])
        print(f"[v22b][selector] update={u_num} cadence={sel['cadence_rb']}/{sel['cadence_node']} "
              f"J_sel={sel['J_sel']:.4f} "
              f"CondA={sel['CondA_sel']:.4f} CondB={sel['CondB_sel']:.4f} "
              f"N32={sel['N32_sel']:.4f} N6={sel['N6_sel']:.4f} "
              f"guards_pass={sel['guards_pass']} "
              f"(condA_ok={sel['condA_ok']} m={sel['guard_margins']['condA']:+.4f} "
              f"condB_ok={sel['condB_ok']} m={sel['guard_margins']['condB']:+.4f} "
              f"age_max_ok={sel['age_max_ok']} flo_max={sel['age_ratio_max_floored']:.4f} "
              f"m={sel['guard_margins']['age_max']:+.4f} "
              f"age_mean_ok={sel['age_mean_ok']} flo_wmean={sel['age_ratio_weighted_mean_floored']:.4f} "
              f"m={sel['guard_margins']['age_mean']:+.4f}) "
              f"mu_rb_det={mu_det['overall']:+.4f} wall={sel_wall:.1f}s "
              f"best_update={best_saved.get('update')} "
              f"best_is_trained={best_saved.get('selected_is_trained')} "
              f"best_fallback_u00={best_saved.get('best_fallback_u00')}", flush=True)
        return sel

    if not a.no_eval:
        evaluate_and_save(0, note="u00 zero-init baseline (deterministic RPQ-equivalent)")

    for u in range(updates):
        u_num = u + 1
        t_u0 = time.time()
        row = schedule[u]
        sweep = int(row[0]["sweep"])
        rnd = int(row[0]["round"])
        eps, ep_metas = [], []
        for item in row:
            ep_entry = item["episode"]
            ep = ep_entry["episode"]
            eps.append(ep)
            ep_metas.append({
                "group": int(item["group"]), "cond": item["cond"],
                "stratum": item["stratum"], "episode_id": item["episode_id"],
                "source": item["source"], "seed": int(item["seed"]),
                "n_target": int(item["n_target"]), "episode": ep.get("meta", {}),
            })
        batch = build_padded_grouped_batch(eps, G=G_ROLL)
        t_mat = time.time() - t_u0
        t_reset0 = time.time()
        env.reset_from_episode_arrays(batch)
        ema, prev, h = fresh_state(env)
        t_reset = time.time() - t_reset0
        net.eval()
        t_roll0 = time.time()
        ro, _h_out = T.collect_rollout(
            net, env, None, 2, TT, E_ENVS, ema, prev, h,
            cadence_rb=V22B_M_RB, cadence_node=V22B_M_NODE,
            antithetic_pairs=ANTITHETIC, reward_mode=REWARD_MODE)
        roll_wall = time.time() - t_roll0
        net.train()
        rstats = rollout_stats(
            ro, expected_dec_rb_per_env=V22B_EXPECTED_DEC_RB_PER_ENV,
            expected_dec_node_per_env=V22B_EXPECTED_DEC_NODE_PER_ENV)
        progress = float(u) / float(max(1, updates))
        ent_coef = ENT_START - (ENT_START - ENT_END) * progress
        t_upd0 = time.time()
        st = T.update(net, opt, pop, ro, SEQ, ent_coef, progress, device="cpu",
                      rew_scale=1.0, gae_lambda=GAE_LAMBDA, gamma=GAMMA,
                      adv_mode=ADV_MODE, group_size=GROUP_SIZE,
                      sigma_floor=V22B_SIGMA_FLOOR, group_adv_clip=V22B_GROUP_ADV_CLIP,
                      deadband=V22B_DEADBAND)
        upd_wall = time.time() - t_upd0
        raw_stats = {k: float(v) for k, v in st.items()
                     if isinstance(v, (int, float, np.integer, np.floating))}
        finite = bool(rstats["finite"] and all(math.isfinite(v) for v in raw_stats.values()))
        if not finite:
            n_nan += 1
        gsa = raw_stats.get("group_std_A")
        gsb = raw_stats.get("group_std_B")
        gsma = raw_stats.get("group_std_mean_A")
        gsmb = raw_stats.get("group_std_mean_B")
        match_ab = (None if gsa is None or gsma is None or gsb is None or gsmb is None
                    else bool(abs(float(gsa) - float(gsma)) < 1e-12
                              and abs(float(gsb) - float(gsmb)) < 1e-12))
        rec = {
            "update": u_num, "version": "v22b",
            "sweep": sweep, "round": rnd, "progress": progress, "ent_coef": ent_coef,
            "episodes": ep_metas,
            "strata_visited": [row[0]["stratum"], row[1]["stratum"]],
            "strata_by_group": {"0": row[0]["stratum"], "1": row[1]["stratum"]},
            "batch": {"E": E_ENVS, "N_pad": int(batch["active_n"].max()),
                      "active_n": [int(x) for x in batch["active_n"]],
                      "condB": [int(x) for x in batch["condB"]],
                      "b_cap": [int(x) for x in batch["b_cap"]],
                      "K_ep": K_EP, "G": G_ROLL},
            "n_valid_steps": rstats["n_valid_steps"],
            "mean_rb_train": rstats["mean_rb_train"],
            "p_rb_eq0_train": rstats["p_rb_eq0_train"],
            "std_dn_train": rstats["std_dn_train"],
            "mean_abs_dn_train": rstats["mean_abs_dn_train"],
            "mean_rb_A": raw_stats.get("mean_rb_A"),
            "mean_rb_B": raw_stats.get("mean_rb_B"),
            "P0_A": raw_stats.get("p0_A"),
            "P0_B": raw_stats.get("p0_B"),
            "p_rb_eq0_train_A": raw_stats.get("p0_A"),
            "p_rb_eq0_train_B": raw_stats.get("p0_B"),
            "mu_proxy_rb_A": raw_stats.get("mu_proxy_rb_A"),
            "mu_proxy_rb_B": raw_stats.get("mu_proxy_rb_B"),
            "mu_rb_A": raw_stats.get("mu_rb_A"),
            "mu_rb_B": raw_stats.get("mu_rb_B"),
            "mu_rb_det": None,
            "mu_rb_proxy_note": ("mu_proxy_rb_A/B = mean latent sample U_RB at DEC_RB alive "
                                 "ticks (noisy); mu_rb_A/B = mean(U_RB-RB_BASE) proxy for "
                                 "residual mu_rb (rollout stores no MU_RB); mu_rb_det = "
                                 "deterministic selector-eval aggregate mean_mu_rb"),
            "dec_rb_rows": rstats["dec_rb_rows"],
            "dec_rb_rows_expected": rstats["dec_rb_rows_expected"],
            "dec_rb_rows_match": rstats["dec_rb_rows_match"],
            "dec_node_rows": rstats["dec_node_rows"],
            "dec_node_rows_expected": rstats["dec_node_rows_expected"],
            "dec_node_rows_match": rstats["dec_node_rows_match"],
            "dec_node_entries": rstats["dec_node_entries"],
            "G_e_per_env": rstats["G_e_per_env"],
            "G_e_mean": rstats["G_e_mean"],
            "group_std_A": gsa, "group_std_B": gsb,
            "group_std_mean_A": gsma, "group_std_mean_B": gsmb,
            "group_std_A_B_match_trainer": match_ab,
            "w_mean_A": raw_stats.get("w_mean_A"),
            "w_mean_B": raw_stats.get("w_mean_B"),
            "frac_below_floor_A": raw_stats.get("frac_below_floor_A"),
            "frac_below_floor_B": raw_stats.get("frac_below_floor_B"),
            "frac_group_std_lt_floor": raw_stats.get("frac_group_std_lt_floor"),
            "group_mean_adv_abs": raw_stats.get("group_mean_adv_abs"),
            "group_adv_abs_max": raw_stats.get("group_adv_abs_max"),
            "adv_group_mean": raw_stats.get("adv_group_mean"),
            "adv_group_std": raw_stats.get("adv_group_std"),
            "n_groups": raw_stats.get("n_groups"),
            "group_std_min": raw_stats.get("group_std_min"),
            "group_std_max": raw_stats.get("group_std_max"),
            "kl": raw_stats.get("kl"), "kl_rb": raw_stats.get("kl_rb"),
            "kl_node": raw_stats.get("kl_node"),
            "clipfrac": raw_stats.get("clipfrac"),
            "clipfrac_rb": raw_stats.get("clipfrac_rb"),
            "clipfrac_node": raw_stats.get("clipfrac_node"),
            "ev_global": raw_stats.get("ev_global"),
            "ev_A": raw_stats.get("ev_A"), "ev_B": raw_stats.get("ev_B"),
            "ev_node": raw_stats.get("ev_node"),
            "loss": raw_stats.get("loss"),
            "grad_actor": raw_stats.get("grad_actor"),
            "grad_critic": raw_stats.get("grad_critic"),
            "grad_gru": raw_stats.get("grad_gru"),
            "grad_node": raw_stats.get("grad_node"),
            "grad_rb": raw_stats.get("grad_rb"),
            "pg_rb": raw_stats.get("pg_rb"), "pg_node": raw_stats.get("pg_node"),
            "anchor": raw_stats.get("anchor"),
            "stop_rb": raw_stats.get("stop_rb"), "stop_node": raw_stats.get("stop_node"),
            "n_steps": int(round(float(raw_stats.get("n_steps", 0.0)))),
            "update_stats_raw": raw_stats,
            "rollout_finite": rstats["finite"], "finite": finite,
            "materialize_s": float(t_mat), "reset_env_s": float(t_reset),
            "rollout_wall_s": float(roll_wall),
            "rollout_env_step_s": float(ro.timing.get("env_step_s", 0.0)),
            "rollout_infer_s": float(ro.timing.get("rollout_infer_s", 0.0)),
            "update_wall_s": float(upd_wall),
            "commit_wall_s": float(time.time() - t_u0),
            "wall_s": float(time.time() - t_run0),
        }
        rec["group_stats_present"] = bool(
            gsma is not None and gsmb is not None
            and raw_stats.get("frac_below_floor_A") is not None
            and raw_stats.get("frac_below_floor_B") is not None)
        trajectory.append(rec)
        _last_ev = evaluated[-1] if evaluated else None
        _j_last = (f"{_last_ev['J_sel']:.4f}(u{_last_ev['update']:02d},"
                   f"guards={_last_ev['guards_pass']})" if _last_ev else "NA")
        print(f"[v22b] upd {u_num}/{updates} sweep={sweep} r={rnd} "
              f"strata=[{rec['strata_visited'][0]},{rec['strata_visited'][1]}] "
              f"J_last={_j_last} "
              f"wall={rec['wall_s']:.1f}s commit={rec['commit_wall_s']:.1f}s "
              f"roll={roll_wall:.1f}s upd={upd_wall:.1f}s "
              f"kl_rb={rec['kl_rb']:.5f} kl_node={rec['kl_node']:.5f} "
              f"gstd_A={gsa:.4f} gstd_B={gsb:.4f} "
              f"frac_lt_A={rec['frac_below_floor_A']:.3f} frac_lt_B={rec['frac_below_floor_B']:.3f} "
              f"w_A={rec['w_mean_A']:.3f} w_B={rec['w_mean_B']:.3f} "
              f"mean_rb_A={rec['mean_rb_A']:.4f} mean_rb_B={rec['mean_rb_B']:.4f} "
              f"P0_A={rec['P0_A']:.3f} P0_B={rec['P0_B']:.3f} "
              f"mu_proxy_A={rec['mu_proxy_rb_A']:+.4f} mu_proxy_B={rec['mu_proxy_rb_B']:+.4f} "
              f"EV={rec['ev_global']:.3f} n_steps={rec['n_steps']} "
              f"dec_rb={rec['dec_rb_rows']}/{rec['dec_rb_rows_expected']} "
              f"dec_node={rec['dec_node_rows']}/{rec['dec_node_rows_expected']} "
              f"finite={finite} eps="
              + ",".join(f"[{e['cond']}|N{e['n_target']}|{e['stratum']}|{e['episode_id']}]"
                         for e in ep_metas), flush=True)
        del ro
        if not a.no_eval and (u_num % val_every == 0 or u_num == updates):
            evaluate_and_save(
                u_num,
                note="scheduled" if u_num % val_every == 0 else "final_update")

    # ---- final checkpoint + refresh best copies
    net.eval()
    final_ck = save_checkpoint(net, ckpt_dir / f"{prefix}_final", updates, config,
                               meta={"version": "v22b", "tag": "final", "updates": updates})
    checkpoint_files.append(final_ck)
    _refresh_best()
    print(f"[v22b][ckpt] final -> {final_ck['pt']} parity={final_ck['export_parity']:.3e}",
          flush=True)
    best_final, best_final_info = pick_best_v22b(evaluated) if evaluated else (None, None)
    if best_final is not None:
        best_saved["selection_info"] = best_final_info
    if best_trained_saved.get("update") is not None and evaluated:
        _, bt_info = pick_best_trained_v22b(evaluated)
        best_trained_saved["selection_info"] = bt_info

    # ---- metrics summary
    def _series(key):
        return [t.get(key) for t in trajectory]

    metrics_summary = {
        "n_updates": int(len(trajectory)),
        "group_std_A": _agg_metric(_series("group_std_A")),
        "group_std_B": _agg_metric(_series("group_std_B")),
        "group_std_mean_A": _agg_metric(_series("group_std_mean_A")),
        "group_std_mean_B": _agg_metric(_series("group_std_mean_B")),
        "frac_below_floor_A": _agg_metric(_series("frac_below_floor_A")),
        "frac_below_floor_B": _agg_metric(_series("frac_below_floor_B")),
        "frac_group_std_lt_floor": _agg_metric(_series("frac_group_std_lt_floor")),
        "w_mean_A": _agg_metric(_series("w_mean_A")),
        "w_mean_B": _agg_metric(_series("w_mean_B")),
        "mean_rb_A": _agg_metric(_series("mean_rb_A")),
        "mean_rb_B": _agg_metric(_series("mean_rb_B")),
        "mean_rb_train": _agg_metric(_series("mean_rb_train")),
        "P0_A": _agg_metric(_series("P0_A")),
        "P0_B": _agg_metric(_series("P0_B")),
        "p_rb_eq0_train": _agg_metric(_series("p_rb_eq0_train")),
        "mu_rb_proxy_A": _agg_metric(_series("mu_proxy_rb_A")),
        "mu_rb_proxy_B": _agg_metric(_series("mu_proxy_rb_B")),
        "mu_rb_proxy_rb_A": _agg_metric(_series("mu_rb_A")),
        "mu_rb_proxy_rb_B": _agg_metric(_series("mu_rb_B")),
        "mu_rb_det_by_eval": {str(e["update"]): e.get("mu_rb_det") for e in selector_evals},
        "mu_rb_det_note": ("deterministic mean_mu_rb from val_selector cadence_matched "
                           "evals at updates [0, val_every, ..., final]"),
        "kl_rb": _agg_metric(_series("kl_rb")),
        "kl_node": _agg_metric(_series("kl_node")),
        "kl": _agg_metric(_series("kl")),
        "clipfrac": _agg_metric(_series("clipfrac")),
        "clipfrac_rb": _agg_metric(_series("clipfrac_rb")),
        "clipfrac_node": _agg_metric(_series("clipfrac_node")),
        "EV": {"ev_global": _agg_metric(_series("ev_global")),
               "ev_A": _agg_metric(_series("ev_A")),
               "ev_B": _agg_metric(_series("ev_B")),
               "ev_node": _agg_metric(_series("ev_node"))},
        "loss": _agg_metric(_series("loss")),
        "n_steps": _agg_metric(_series("n_steps")),
        "group_std_A_B_match_trainer_all": (
            bool(all(t.get("group_std_A_B_match_trainer") is True for t in trajectory))
            if trajectory else None),
    }
    if trajectory:
        metrics_summary["group_std_total"] = {
            "group_std_A_mean_over_updates": float(np.mean([t["group_std_A"] for t in trajectory])),
            "group_std_B_mean_over_updates": float(np.mean([t["group_std_B"] for t in trajectory])),
            "frac_below_floor_A_mean_over_updates": float(np.mean([t["frac_below_floor_A"] for t in trajectory])),
            "frac_below_floor_B_mean_over_updates": float(np.mean([t["frac_below_floor_B"] for t in trajectory])),
        }

    # ---- smoke gate
    smoke_gate = None
    if mode == "smoke":
        kl_rb = [t["kl_rb"] for t in trajectory]
        kl_node = [t["kl_node"] for t in trajectory]
        visits = sched_meta["strata_visits"]
        strata_ok = bool(len(visits) == 8 and all(int(visits[s]) == 1 for s in P2.STRATA))
        u00_ev = [e for e in selector_evals if int(e["update"]) == 0]
        u00_guards_pass = bool(u00_ev[0]["guards_pass"]) if u00_ev else False
        smoke_gate = {
            "n_updates_done": int(len(trajectory)),
            "requested_updates": int(updates),
            "zero_nan_updates": bool(n_nan == 0),
            "n_nan_updates": int(n_nan),
            "kl_rb_by_update": kl_rb, "kl_node_by_update": kl_node,
            "kl_rb_gt_1e-4_all_updates": bool(kl_rb and all(v > 1e-4 for v in kl_rb)),
            "kl_node_gt_1e-4_all_updates": bool(kl_node and all(v > 1e-4 for v in kl_node)),
            "dec_rb_rows_match_all_updates": bool(all(t["dec_rb_rows_match"] for t in trajectory)),
            "dec_node_rows_match_all_updates": bool(all(t["dec_node_rows_match"] for t in trajectory)),
            "dec_rb_rows_by_update": [t["dec_rb_rows"] for t in trajectory],
            "dec_node_rows_by_update": [t["dec_node_rows"] for t in trajectory],
            "expected_dec_rb_rows": V22B_EXPECTED_DEC_RB_PER_ENV * E_ENVS,
            "expected_dec_node_rows": V22B_EXPECTED_DEC_NODE_PER_ENV * E_ENVS,
            "step0_rpq_equivalence_pass": bool(step0_check["pass"]),
            "step0_diffs": step0_check["diffs"],
            "group_stats_present_all_updates": bool(all(t["group_stats_present"] for t in trajectory)),
            "strat_visits": visits,
            "strata_visited_exactly_once": strata_ok,
            "deadband_supported": bool(contract.get("deadband_supported")),
            "u00_guards_pass": bool(u00_guards_pass),
            "selector_evals_done": len(selector_evals),
            "wall_per_update_s": {
                "mean": float(np.mean([t["commit_wall_s"] for t in trajectory])) if trajectory else None,
                "min": float(min(t["commit_wall_s"] for t in trajectory)) if trajectory else None,
                "max": float(max(t["commit_wall_s"] for t in trajectory)) if trajectory else None,
            },
        }
        smoke_gate["pass"] = bool(
            smoke_gate["n_updates_done"] == int(updates)
            and smoke_gate["zero_nan_updates"]
            and smoke_gate["kl_rb_gt_1e-4_all_updates"]
            and smoke_gate["kl_node_gt_1e-4_all_updates"]
            and smoke_gate["dec_rb_rows_match_all_updates"]
            and smoke_gate["dec_node_rows_match_all_updates"]
            and smoke_gate["step0_rpq_equivalence_pass"]
            and smoke_gate["group_stats_present_all_updates"]
            and smoke_gate["strata_visited_exactly_once"]
            and smoke_gate["deadband_supported"]
            and smoke_gate["u00_guards_pass"])
        print(f"[v22b][smoke_gate] {json.dumps(smoke_gate, default=str)}", flush=True)

    # ---- path truth assertions
    for cf in checkpoint_files:
        assert Path(cf["pt"]).exists(), f"missing checkpoint {cf['pt']}"
        assert Path(cf["json"]).exists(), f"missing checkpoint {cf['json']}"
    for label, d in (("best", best_saved), ("best_trained", best_trained_saved)):
        if d.get("checkpoint"):
            assert Path(d["checkpoint"]["pt"]).exists(), f"{label} pt missing"
            assert Path(d["checkpoint"]["json"]).exists(), f"{label} json missing"
    assert Path(manifest_path).exists(), f"pool manifest missing: {manifest_path}"

    status = "COMPLETE"
    if n_nan > 0:
        status = "COMPLETE_NAN_PRESENT"
    if mode == "smoke" and not smoke_gate["pass"]:
        status = "COMPLETE_SMOKE_GATE_FAIL"

    wall_s = float(time.time() - t_run0)
    u00_guards_pass_top = next(
        (bool(e["guards_pass"]) for e in selector_evals if int(e["update"]) == 0), None)
    expected_eval_updates = [0] + sorted(set(
        [u for u in range(1, updates + 1) if u % val_every == 0] + [updates]))
    receipt = {
        "module": "run_v22_multiep_pilot_v22b",
        "version": "v22b",
        "mode": mode,
        "status": status,
        "wall_s": wall_s,
        "wall_time_s": wall_s,
        "n_updates_done": int(len(trajectory)),
        "config": config,
        "pool_manifest": pool_manifest_rec,
        "srr": sched_meta,
        "trainer_contract": contract,
        "trainer_module_globals_set": globs,
        "trainer_critic_stability": critic_stability,
        "selector_panel": {
            "n_slots": len(slots), "slot_source": slots_src,
            "modes": ["cadence_matched"],
            "cadence_rb": V22B_M_RB,
            "cadence_node": V22B_M_NODE,
            "cadence_note": ("v22b selector evals use cadence_rb=131 / cadence_node=64 "
                             "(same as v22b training/deployment cadence); RPQ reference is "
                             "prediction-only residual=0 -> per-slot SLA/ages are "
                             "cadence-independent and rpq_ref.weighted_rpq thresholds remain valid"),
            "rpq_reference": rpq_for_receipt,
            "guard_thresholds": guard_thresholds,
            "expected_eval_updates": expected_eval_updates,
        },
        "selector_cadence": {"cadence_rb": V22B_M_RB, "cadence_node": V22B_M_NODE},
        "step0_check": step0_check,
        "u00_guards_pass": u00_guards_pass_top,
        "trajectory": trajectory,
        "metrics_summary": metrics_summary,
        "selector_evals": selector_evals,
        "evaluated_points": evaluated,
        "best_selection": best_final_info,
        "best": best_saved,
        "best_trained": best_trained_saved,
        "final_checkpoint": final_ck,
        "checkpoint_files": checkpoint_files,
        "n_nan_updates": int(n_nan),
        "smoke_gate": smoke_gate,
        "timing": {
            "pool_build_s": float(t_pool),
            "commit_wall_per_update_s": _agg_metric([t["commit_wall_s"] for t in trajectory]),
            "rollout_wall_per_update_s": _agg_metric([t["rollout_wall_s"] for t in trajectory]),
            "update_wall_per_update_s": _agg_metric([t["update_wall_s"] for t in trajectory]),
            "selector_eval_wall_s": _agg_metric(
                [e["timing"]["selector_eval_wall_s"] for e in selector_evals]),
        },
        "honesty": {
            "notes": [
                "Pool: 128 new RT-8 episodes (16/stratum, seeds 22317717+100*s+j) + 97 "
                "restored V2.2 real_train_aug Cond-B episodes = 225; real_trace_frac=1.0 "
                "every stratum/condition; only data/traces/v1_v2_train_nominal (67 Gate-7 "
                "allowlisted dirs) read; no Val/Test/crossnode/ghent/iot_sensor path opened.",
                "SRR 60-update protocol: 15 sweeps x 4 rounds; each update = 1 Cond-A "
                "(group0) + 1 Cond-B (group1); within-stratum round-robin over [restored "
                "V2.2 ids, RT8 j=0..15]; sweep s uses entry s.",
                "Selector guards (V2.2b): relative to rpq_ref.weighted_rpq "
                "(CondA <= 38.9414+0.50=39.4414, CondB <= 48.7198+0.50=49.2198); floored "
                "age ratios r_i=(age_i+10)/(age_RPQ_i+10): max<=1.15 and weight-mean<=1.05; "
                "raw ratios logged.",
                "Best selection: trained(update>0) guard-passing checkpoint must strictly "
                "beat u00 J_sel; otherwise honest u00 fallback flagged best_fallback_u00=True.",
                "Selector evals run at the v22b training/deployment cadence "
                "M_rb=131/M_node=64 (cadence_matched via evaluate_selector cadence "
                "override). RPQ is prediction-only (residual=0), so baseline SLA/ages "
                "are cadence-independent and relative/floored guards remain valid.",
                "Module-D cadence flag: M_rb=131 gives <=1 decision per 600-tick phase "
                "(structural under-power, not policy failure).",
            ],
            "verified_on_disk": [str(out_path), str(manifest_path)],
            "not_done": ["Full 60-update pilot is run detached by the primary agent, not in "
                         "this implementation turn." if mode != "pilot" else
                         "This receipt is from a local invocation."],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(receipt, indent=1))
    os.replace(tmp, out_path)
    print(f"[v22b][done] mode={mode} status={status} updates={len(trajectory)} "
          f"wall_s={wall_s:.1f} u00_guards_pass={u00_guards_pass_top} "
          f"best_update={best_saved.get('update')} "
          f"best_is_trained={best_saved.get('selected_is_trained')} -> {out_path}",
          flush=True)
    return 0


# ------------------------------------------------------------ V2.2c runner
def v22c_group_stats(ro, row, G=G_ROLL):
    """Per-group rollout stats from Rollout arrays (group0 envs [0..G-1] = Cond A,
    group1 envs [G..2G-1] = Cond B).

    MU_RB (T,E) = latent mean rb_base+mu_rb per tick; MU = MU_RB - RB_BASE.
    Over alive & DEC_RB ticks per group: mu_rb = mean(MU).
    Over alive ticks per group: mean_rb = mean(RB_EXEC), P0 = mean(RB_EXEC==0).
    """
    valid = np.asarray(ro.ALIVE) > 0
    dec_rb = np.asarray(ro.DEC_RB) > 0
    rb_exec = np.asarray(ro.RB_EXEC, dtype=np.float64)
    mu_rb_arr = getattr(ro, "MU_RB", None)
    rb_base_arr = np.asarray(ro.RB_BASE, dtype=np.float64)
    mu_arr = (np.asarray(mu_rb_arr, dtype=np.float64) - rb_base_arr
              if mu_rb_arr is not None else None)
    out = {}
    for g in (0, 1):
        es = slice(g * G, (g + 1) * G)
        gv = valid[:, es]
        gsel = valid[:, es] & dec_rb[:, es]
        rb_g = rb_exec[:, es]
        mu_g = (float(np.mean(mu_arr[:, es][gsel]))
                if (mu_arr is not None and gsel.any()) else None)
        mean_rb_g = float(np.mean(rb_g[gv])) if gv.any() else None
        p0_g = float(np.mean(rb_g[gv] == 0.0)) if gv.any() else None
        out[g] = {
            "group": int(g), "stratum": row[g]["stratum"],
            "episode_id": row[g]["episode_id"], "cond": row[g]["cond"],
            "mu_rb": mu_g, "mean_rb": mean_rb_g, "P0": p0_g,
            "n_alive_env_ticks": int(gv.sum()),
            "n_dec_rb_env_ticks": int(gsel.sum()),
        }
    return out


def main_v22c(a):
    """V2.2c first-principles pool SRR pilot/smoke runner (Track B)."""
    import train_pool_v22c as P3
    mode = a.mode
    assert mode in ("smoke", "pilot")
    updates = (int(a.updates) if a.updates is not None
               else (V22C_UPDATES_SMOKE if mode == "smoke" else V22C_UPDATES_PILOT))
    assert 1 <= updates <= V22C_UPDATES_PILOT, (
        f"v22c locked to 1..{V22C_UPDATES_PILOT} updates, got {updates}")
    val_every = int(a.val_every) if a.val_every is not None else V22C_VAL_EVERY
    assert val_every >= 1, f"--val-every must be >= 1, got {val_every}"
    seed = int(a.seed)
    rb_tr = bool(getattr(a, "rb_trust_region_finite_buffer", False))
    bias_l2 = (float(a.rb_bias_l2) if getattr(a, "rb_bias_l2", None) is not None
               else float(V22C_BIAS_L2_DEFAULT))
    bias_clamp = (float(a.rb_bias_clamp) if getattr(a, "rb_bias_clamp", None) is not None
                  else float(V22C_BIAS_CLAMP_DEFAULT))
    prefix = "v22c_smoke" if mode == "smoke" else "v22c_pilot"
    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = (Path(a.out) if a.out else
                ROOT / "v2" / "reports" / (
                    "v22c_smoke_receipt.json" if mode == "smoke" else "v22c_train_receipt.json"))
    manifest_path = (Path(a.manifest_out) if getattr(a, "manifest_out", "")
                     else V22C_MANIFEST_PATH)
    t_run0 = time.time()

    deadband_contract = check_deadband_contract(
        poll_s=float(getattr(a, "deadband_poll_s", 30.0)))
    contract = require_trainer_contract_v22c()
    contract.update(deadband_contract)
    globs = set_trainer_globals()
    critic_stability = {k: float(getattr(T, k)) for k in V22B_TRAINER_CRITIC_STABILITY_KEYS
                        if hasattr(T, k)}
    print(f"[v22c][contract] deadband_supported=True value={V22C_DEADBAND} "
          f"trust_region_supported=True rb_bias_l2={bias_l2} rb_bias_clamp={bias_clamp} "
          f"collect_kw=['cadence_rb','cadence_node','antithetic_pairs','reward_mode',"
          f"'rb_trust_region'] update_kw=['adv_mode','group_size','sigma_floor','deadband',"
          f"'group_adv_clip','gae_lambda','gamma','rb_bias_l2','rb_bias_clamp'] "
          f"critic_stability={critic_stability}", flush=True)

    # ---- selector panel + RPQ reference (relative guard thresholds)
    slots, slots_src = VS.load_slots()
    rpq_ref = VS.get_rpq_reference(slots, cache_path=a.rpq_ref, E_batch=a.E_batch,
                                   progress=False)
    sel_rpq_a = float(rpq_ref["weighted_rpq"]["CondA"]["slaV3"])
    sel_rpq_b = float(rpq_ref["weighted_rpq"]["CondB"]["slaV3"])
    guard_thresholds = {
        "sel_rpq_A": sel_rpq_a, "sel_rpq_B": sel_rpq_b,
        "guard_condA": float(sel_rpq_a + VS.GUARD_TOL),
        "guard_condB": float(sel_rpq_b + VS.GUARD_TOL),
        "tolerance": float(VS.GUARD_TOL),
        "age_floor": float(VS.AGE_BONUS_FLOOR),
        "age_max_floored": float(VS.AGE_RATIO_MAX_FLOORED),
        "age_mean_floored": float(VS.AGE_RATIO_MEAN_MAX),
    }
    rpq_for_receipt = {
        "source": rpq_ref.get("source"),
        "blueprint_calibration_max_abs_diff": rpq_ref["blueprint_calibration_max_abs_diff"],
        "J_sel": float(rpq_ref["weighted_rpq"]["overall"]["slaV3"]),
        "CondA_sel": sel_rpq_a, "CondB_sel": sel_rpq_b,
        "N6_sel": float(rpq_ref["weighted_rpq"]["N6"]["slaV3"]),
        "N32_sel": float(rpq_ref["weighted_rpq"]["N32"]["slaV3"]),
        "guard_thresholds_relative": guard_thresholds,
        "guard_constants_full160_legacy": {"CondA": VS.FULL160_RPQ_A,
                                           "CondB": VS.FULL160_RPQ_B,
                                           "tolerance": VS.GUARD_TOL},
    }
    print(f"[v22c][rpq] source={rpq_for_receipt['source']} "
          f"calib={rpq_for_receipt['blueprint_calibration_max_abs_diff']:.3e} "
          f"sel_RPQ_A={sel_rpq_a:.6f} sel_RPQ_B={sel_rpq_b:.6f} "
          f"guardA<={guard_thresholds['guard_condA']:.6f} "
          f"guardB<={guard_thresholds['guard_condB']:.6f} "
          f"age_max<={VS.AGE_RATIO_MAX_FLOORED} age_mean<={VS.AGE_RATIO_MEAN_MAX}",
          flush=True)

    # ---- training pool + v22c schedule (reuses validated sweep gate)
    t_pool0 = time.time()
    pool_res = P3.build_pool(manifest_path=manifest_path, write_manifest=True,
                             progress=False, compute_sweep_gate=False,
                             reuse_existing_sweep=True)
    catalog, manifest = pool_res["catalog"], pool_res["manifest"]
    t_pool = time.time() - t_pool0
    assert Path(manifest_path).exists(), f"pool manifest missing: {manifest_path}"
    assert manifest["version"] == "v22c" and manifest["total"] == 192
    assert manifest["sweep_gate"]["pass"] is True, (
        f"v22c sweep_gate not passing: {manifest['sweep_gate'].get('failed_assertions')}")
    schedule, sched_meta = P3.build_v22c_schedule(updates, catalog)
    pool_summary = {k: manifest.get(k) for k in (
        "module", "version", "T_ticks", "total", "strata_counts",
        "strata_min_count", "real_trace_frac", "real_trace_frac_by_stratum",
        "real_trace_frac_by_cond")}
    pool_summary["manifest_wall_s"] = manifest.get("wall_s")
    pool_summary["sweep_gate_pass"] = bool(manifest["sweep_gate"].get("pass"))
    pool_summary["sweep_gate_wall_s"] = manifest["sweep_gate"].get("wall_s")
    pool_summary["sweep_wall_s_reused_from_manifest"] = bool(
        manifest.get("reused_sweep_gate_source") is not None)
    pool_summary["g14_mean_by_stratum"] = {
        s: manifest["strata"][s]["g14"]["mean"] for s in P3.STRATA}
    pool_manifest_rec = {
        "path": str(manifest_path),
        "exists": True,
        "sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        "summary": pool_summary,
    }
    print(f"[v22c][pool] manifest={manifest_path} total={manifest['total']} "
          f"strata_counts={manifest['strata_counts']} "
          f"real_trace_frac={manifest['real_trace_frac']['overall']} "
          f"sweep_gate_pass={manifest['sweep_gate']['pass']} "
          f"reused_sweep={bool(manifest.get('reused_sweep_gate_source'))} wall={t_pool:.1f}s",
          flush=True)
    print(f"[v22c][srr] updates={updates} sweeps={sched_meta['sweeps']} "
          f"episode_uses={sched_meta['episode_uses']} "
          f"distinct_episodes={sched_meta['distinct_episodes_used']} "
          f"strata_visits={sched_meta['strata_visits']}", flush=True)

    # ---- net / optimizer / PopArt
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = T.PPONet("full", init_gain=0.0)
    opt = fresh_opt(net)
    pop = T.PopArt()
    pol_wrap = VS.TorchActorPolicy(net.actor)

    config = {
        "version": "v22c", "mode": mode, "updates": updates, "seed": seed,
        "K_ep": K_EP, "G": G_ROLL, "E": E_ENVS, "T": TT, "seq_len": SEQ,
        "ticks": TICKS, "alive_macro_steps": V22C_ALIVE_MACRO_STEPS,
        "M_rb": V22C_M_RB, "M_node": V22C_M_NODE,
        "EPOCHS": EPOCHS, "MB": MB, "n_chunks": N_CHUNKS,
        "minibatches_per_epoch": MINIBATCHES_PER_EPOCH,
        "nominal_grad_steps_per_update": NOMINAL_GRAD_STEPS,
        "gamma": GAMMA, "gae_lambda": GAE_LAMBDA,
        "reward_mode": REWARD_MODE, "adv_mode": ADV_MODE,
        "group_size": GROUP_SIZE, "sigma_floor": V22C_SIGMA_FLOOR,
        "deadband": V22C_DEADBAND, "group_adv_clip": V22C_GROUP_ADV_CLIP,
        "antithetic_pairs": ANTITHETIC,
        "rb_trust_region_finite_buffer": bool(rb_tr),
        "rb_bias_l2": float(bias_l2), "rb_bias_clamp": float(bias_clamp),
        "ent_coef": f"{ENT_START} -> {ENT_END} linear over updates",
        "lr": f"LR0={LR0} -> LR_MIN={LR_MIN} cosine via update(progress)",
        "lr_min_ratio": LR_MIN / LR0,
        "variant": "full", "init_gain": 0.0,
        "log_std_rb_init": float(inspect.signature(T.PPONet.__init__).parameters["log_std_rb"].default),
        "log_std_node_init": float(inspect.signature(T.PPONet.__init__).parameters["log_std_node"].default),
        "sigma_rb_init": float(np.exp(float(inspect.signature(T.PPONet.__init__).parameters["log_std_rb"].default))),
        "sigma_node_init": float(np.exp(float(inspect.signature(T.PPONet.__init__).parameters["log_std_node"].default))),
        "expected_dec_rb_rows": V22C_EXPECTED_DEC_RB_PER_ENV * E_ENVS,
        "expected_dec_node_rows": V22C_EXPECTED_DEC_NODE_PER_ENV * E_ENVS,
        "expected_dec_rb_per_env": V22C_EXPECTED_DEC_RB_PER_ENV,
        "expected_dec_node_per_env": V22C_EXPECTED_DEC_NODE_PER_ENV,
        "val_every": val_every, "no_eval": bool(a.no_eval),
        "val_modes": ["cadence_matched"],
        "selector_cadence_rb": V22C_M_RB,
        "selector_cadence_node": V22C_M_NODE,
        "selector_cadence": {
            "M_rb": V22C_M_RB, "M_node": V22C_M_NODE,
            "note": ("v22c selector evaluations use cadence_rb=64, cadence_node=64 "
                     "(same as v22c training/deployment cadence) with the same "
                     "rb_trust_region flag as training; the RPQ reference is "
                     "prediction-only residual=0 so its per-slot SLA/ages are "
                     "cadence/trust-region independent and rpq_ref.weighted_rpq "
                     "guard thresholds remain valid"),
        },
        "selector_E_batch": int(a.E_batch),
        "trainer_module_globals": globs,
        "trainer_critic_stability": critic_stability,
        "trainer_contract": contract,
        "pool_manifest_path": str(manifest_path),
        "srr_protocol": ("v22c SRR: updates=4s+r; g0 CondA, g1 CondB; round map "
                         "r0 (N6_derated_A,N32_derated_B) r1 (N6_faulty_A,N32_faulty_B) "
                         "r2 (N32_derated_A,N6_derated_B) r3 (N32_faulty_A,N6_faulty_B)"),
        "srr_round_map": sched_meta["round_map"],
        "operational_note": ("V2.2c first-principles pool: 192 real-trace episodes "
                             "(24/stratum), continuous rho/outage/b_cap/plateau laws, "
                             "no Val constants; M_rb=M_node=64 cadence; trust-region "
                             "finite-buffer Tobit (flag), rb_bias_l2/clamp update-only; "
                             "sigma_floor=0.08 deadband=0.08; terminal_sla; "
                             "grouped_mc_floored; antithetic OFF; gamma=1 lambda=1; "
                             "E8/K_ep2/G4/T1312 seq32 MB64 EPOCHS4; seed=101."),
    }
    print(f"[v22c][config] mode={mode} updates={updates} seed={seed} E={E_ENVS} K_ep={K_EP} "
          f"G={G_ROLL} T={TT} M_rb={V22C_M_RB} M_node={V22C_M_NODE} gamma={GAMMA} "
          f"gae_lambda={GAE_LAMBDA} adv_mode={ADV_MODE} group_size={GROUP_SIZE} "
          f"sigma_floor={V22C_SIGMA_FLOOR} deadband={V22C_DEADBAND} "
          f"clip={V22C_GROUP_ADV_CLIP} rb_trust_region={rb_tr} rb_bias_l2={bias_l2} "
          f"rb_bias_clamp={bias_clamp} EPOCHS={EPOCHS} MB={MB} n_chunks={N_CHUNKS} "
          f"val_every={val_every} no_eval={bool(a.no_eval)}", flush=True)

    # ---- zero-init RPQ equivalence (both selector eval modes; trust region flag)
    step0_slot = slots[0]
    step0_check = VS.zero_init_rpq_equivalence(
        step0_slot, actor_policy=pol_wrap, rpq_ref=rpq_ref,
        modes=("cadence_matched", "every_step"), E_batch=1,
        cadence_rb=V22C_M_RB, cadence_node=V22C_M_NODE,
        rb_trust_region=rb_tr)
    step0_check["slot_key"] = step0_slot["key"]
    step0_check["cadence"] = {"cadence_matched": [V22C_M_RB, V22C_M_NODE],
                              "every_step": [1, 1]}
    step0_check["rb_trust_region"] = bool(rb_tr)
    step0_check["note"] = (
        "zero-init actor exact RPQ equivalence asserted on calibration slot at "
        "selector cadence 64/64 (cadence_matched) and every_step; rb_det=clip(rb_base,"
        "low,high)=rb_base since rb_base within trust bounds for zero residual.")
    print(f"[v22c][step0] zero-init RPQ equivalence slot={step0_slot['key']} "
          f"diffs={step0_check['diffs']} pass={step0_check['pass']} "
          f"rb_trust_region={rb_tr}", flush=True)

    env = VecEdgeEnv(n_envs=E_ENVS, n_max=48, ticks=TICKS)
    trajectory, selector_evals, evaluated, checkpoint_files = [], [], [], []
    n_nan = 0
    best_saved = {"update": None, "checkpoint": None}
    best_trained_saved = {"update": None, "checkpoint": None}

    def _refresh_best():
        b, binfo = pick_best_v22b(evaluated)
        if b is not None:
            if best_saved.get("update") != int(b["update"]) or not best_saved.get("checkpoint"):
                cp = copy_checkpoint(b["ckpt_prefix"], ckpt_dir / f"{prefix}_best")
            else:
                cp = best_saved["checkpoint"]
            best_saved.clear()
            best_saved.update({
                "update": int(b["update"]), "selected_update": int(b["update"]),
                "J_sel": float(b["J_sel"]), "guards_pass": bool(b["guards_pass"]),
                "condA_ok": bool(b["condA_ok"]), "condB_ok": bool(b["condB_ok"]),
                "age_max_ok": bool(b["age_max_ok"]), "age_mean_ok": bool(b["age_mean_ok"]),
                "selected_is_trained": bool(b["update"] > 0),
                "best_fallback_u00": bool(binfo.get("best_fallback_u00", False)),
                "guard_violation_flagged": bool(binfo.get("guard_violation_flagged", False)),
                "selection_info": binfo, "checkpoint": cp,
            })
        bt, btinfo = pick_best_trained_v22b(evaluated)
        if bt is not None:
            if (best_trained_saved.get("update") != int(bt["update"])
                    or not best_trained_saved.get("checkpoint")):
                cpt = copy_checkpoint(bt["ckpt_prefix"], ckpt_dir / f"{prefix}_best_trained")
            else:
                cpt = best_trained_saved["checkpoint"]
            best_trained_saved.clear()
            best_trained_saved.update({
                "update": int(bt["update"]), "selected_update": int(bt["update"]),
                "J_sel": float(bt["J_sel"]), "guards_pass": bool(bt["guards_pass"]),
                "guard_violation_flagged": bool(btinfo.get("guard_violation_flagged", False)),
                "selection_info": btinfo, "checkpoint": cpt,
            })

    def evaluate_and_save(u_num, note=""):
        net.eval()
        t_ev0 = time.time()
        sel = VS.evaluate_selector(pol_wrap, mode="cadence_matched", slots=slots,
                                   rpq_ref=rpq_ref, E_batch=a.E_batch,
                                   progress=False, tag=f"u{u_num:02d}",
                                   cadence_rb=V22C_M_RB, cadence_node=V22C_M_NODE,
                                   rb_trust_region=rb_tr)
        assert int(sel["cadence_rb"]) == V22C_M_RB and int(sel["cadence_node"]) == V22C_M_NODE, (
            f"v22c selector eval cadence mismatch: {sel['cadence_rb']}/{sel['cadence_node']}")
        assert bool(sel.get("rb_trust_region", False)) == bool(rb_tr), (
            f"v22c selector eval rb_trust_region mismatch: {sel.get('rb_trust_region')} vs {rb_tr}")
        sel_wall = time.time() - t_ev0
        ck = save_checkpoint(
            net, ckpt_dir / f"{prefix}_u{u_num:02d}", u_num, config,
            meta={"version": "v22c", "J_sel": sel["J_sel"],
                  "guards_pass": sel["guards_pass"], "tag": f"u{u_num:02d}",
                  "rb_trust_region": bool(rb_tr)})
        assert float(ck["export_parity"]) < 1e-6, (
            f"v22c checkpoint export parity {ck['export_parity']} >= 1e-6")
        # deterministic per-stratum mean mu_rb from selector per-slot results
        by_st = {}
        for sl in slots:
            k = sl["key"]
            by_st.setdefault(sl["stratum"], []).append(
                float(sel["per_slot"][k]["mean_mu_rb"]))
        st_means = {st: float(np.mean(v)) for st, v in sorted(by_st.items())}
        std_sel = (float(np.std([st_means[st] for st in sorted(st_means)], ddof=0))
                   if st_means else None)
        mu_det = {
            "overall": float(sel["aggregates"]["overall"]["mean_mu_rb"]),
            "CondA": float(sel["aggregates"]["CondA"]["mean_mu_rb"]),
            "CondB": float(sel["aggregates"]["CondB"]["mean_mu_rb"]),
            "mean_rb_overall": float(sel["aggregates"]["overall"]["mean_rb"]),
            "mean_rb_CondA": float(sel["aggregates"]["CondA"]["mean_rb"]),
            "mean_rb_CondB": float(sel["aggregates"]["CondB"]["mean_rb"]),
            "per_stratum_mean_mu_rb": st_means,
            "std_mu_rb_across_strata": std_sel,
            "n_strata": int(len(st_means)),
            "cadence_rb": int(sel["cadence_rb"]),
            "cadence_node": int(sel["cadence_node"]),
            "rb_trust_region": bool(rb_tr),
            "source": "val_selector deterministic cadence_matched (64/64) panel",
        }
        ev_rec = {
            "update": int(u_num), "version": "v22c", "note": note,
            "cadence_rb": int(sel["cadence_rb"]),
            "cadence_node": int(sel["cadence_node"]),
            "rb_trust_region": bool(rb_tr),
            "J_sel": float(sel["J_sel"]), "CondA_sel": float(sel["CondA_sel"]),
            "CondB_sel": float(sel["CondB_sel"]), "N6_sel": float(sel["N6_sel"]),
            "N32_sel": float(sel["N32_sel"]),
            "guards": sel["guards"], "guards_pass": bool(sel["guards_pass"]),
            "condA_ok": bool(sel["condA_ok"]), "condB_ok": bool(sel["condB_ok"]),
            "age_max_ok": bool(sel["age_max_ok"]), "age_mean_ok": bool(sel["age_mean_ok"]),
            "guard_thresholds": sel["guard_thresholds"],
            "guard_margins": sel["guard_margins"],
            "age_ratio_max_floored": float(sel["age_ratio_max_floored"]),
            "age_ratio_weighted_mean_floored": float(sel["age_ratio_weighted_mean_floored"]),
            "age_ratio_max_raw": float(sel["age_ratio_max_raw"]),
            "mu_rb_det": mu_det,
            "status": sel["status"], "n_nan_fields": int(sel["n_nan_fields"]),
            "finite": bool(sel["finite"]),
            "aggregates": sel["aggregates"], "per_slot": sel["per_slot"],
            "timing": {"selector_eval_wall_s": float(sel["timing"]["selector_eval_wall_s"]),
                       "total_wall_s": float(sel_wall)},
            "checkpoint": ck,
        }
        selector_evals.append(ev_rec)
        entry = {
            "update": int(u_num),
            "cadence_rb": int(sel["cadence_rb"]),
            "cadence_node": int(sel["cadence_node"]),
            "J_sel": float(sel["J_sel"]), "CondA_sel": float(sel["CondA_sel"]),
            "CondB_sel": float(sel["CondB_sel"]), "N6_sel": float(sel["N6_sel"]),
            "N32_sel": float(sel["N32_sel"]),
            "guards_pass": bool(sel["guards_pass"]),
            "condA_ok": bool(sel["condA_ok"]), "condB_ok": bool(sel["condB_ok"]),
            "age_max_ok": bool(sel["age_max_ok"]), "age_mean_ok": bool(sel["age_mean_ok"]),
            "age_ratio_max_floored": float(sel["age_ratio_max_floored"]),
            "age_ratio_weighted_mean_floored": float(sel["age_ratio_weighted_mean_floored"]),
            "age_ratio_max_raw": float(sel["age_ratio_max_raw"]),
            "margins": sel["guard_margins"],
            "mu_rb_det": mu_det,
            "ckpt_prefix": str(ckpt_dir / f"{prefix}_u{u_num:02d}"),
        }
        evaluated.append(entry)
        checkpoint_files.append(ck)
        _refresh_best()
        if trajectory and int(trajectory[-1]["update"]) == int(u_num):
            trajectory[-1]["mu_rb_det"] = mu_det
            trajectory[-1]["selector_J_sel"] = float(sel["J_sel"])
            trajectory[-1]["selector_guards_pass"] = bool(sel["guards_pass"])
            trajectory[-1]["selector_condA_ok"] = bool(sel["condA_ok"])
            trajectory[-1]["selector_condB_ok"] = bool(sel["condB_ok"])
            trajectory[-1]["selector_age_max_ok"] = bool(sel["age_max_ok"])
            trajectory[-1]["selector_age_mean_ok"] = bool(sel["age_mean_ok"])
            trajectory[-1]["std_mu_rb_across_strata"] = std_sel
            trajectory[-1]["std_mu_rb_across_strata_selector"] = std_sel
            trajectory[-1]["std_mu_rb_across_strata_source"] = (
                "selector_eval_per_slot_8_strata")
            trajectory[-1]["std_mu_rb_across_strata_per_stratum"] = st_means
        print(f"[v22c][selector] update={u_num} cadence={sel['cadence_rb']}/{sel['cadence_node']} "
              f"rb_tr={rb_tr} J_sel={sel['J_sel']:.4f} "
              f"CondA={sel['CondA_sel']:.4f} CondB={sel['CondB_sel']:.4f} "
              f"N32={sel['N32_sel']:.4f} N6={sel['N6_sel']:.4f} "
              f"guards_pass={sel['guards_pass']} "
              f"mu_rb_det={mu_det['overall']:+.4f} std_strata={std_sel:.4f} "
              f"wall={sel_wall:.1f}s best_update={best_saved.get('update')}", flush=True)
        return sel

    if not a.no_eval:
        evaluate_and_save(0, note="u00 zero-init baseline (deterministic RPQ-equivalent)")

    for u in range(updates):
        u_num = u + 1
        t_u0 = time.time()
        row = schedule[u]
        sweep = int(row[0]["sweep"])
        rnd = int(row[0]["round"])
        eps, ep_metas = [], []
        for item in row:
            ep_entry = item["episode"]
            ep = ep_entry["episode"]
            eps.append(ep)
            ep_metas.append({
                "group": int(item["group"]), "cond": item["cond"],
                "stratum": item["stratum"], "episode_id": item["episode_id"],
                "source": item["source"], "seed": int(item["seed"]),
                "n_target": int(item["n_target"]), "episode": ep.get("meta", {}),
            })
        batch = build_padded_grouped_batch(eps, G=G_ROLL)
        t_mat = time.time() - t_u0
        t_reset0 = time.time()
        env.reset_from_episode_arrays(batch)
        ema, prev, h = fresh_state(env)
        t_reset = time.time() - t_reset0
        net.eval()
        t_roll0 = time.time()
        ro, _h_out = T.collect_rollout(
            net, env, None, 2, TT, E_ENVS, ema, prev, h,
            cadence_rb=V22C_M_RB, cadence_node=V22C_M_NODE,
            antithetic_pairs=ANTITHETIC, reward_mode=REWARD_MODE,
            rb_trust_region=bool(rb_tr))
        roll_wall = time.time() - t_roll0
        net.train()
        rstats = rollout_stats(
            ro, expected_dec_rb_per_env=V22C_EXPECTED_DEC_RB_PER_ENV,
            expected_dec_node_per_env=V22C_EXPECTED_DEC_NODE_PER_ENV)
        gstats = v22c_group_stats(ro, row, G=G_ROLL)
        g0, g1 = gstats[0], gstats[1]
        mu_fields = {"mu_rb_A_derated": None, "mu_rb_A_faulty": None, "mu_rb_B": None}
        mean_fields = {"mean_rb_A_derated": None, "mean_rb_A_faulty": None,
                       "mean_rb_B": None}
        p0_fields = {"P0_A_derated": None, "P0_A_faulty": None, "P0_B": None}
        a_key = "A_derated" if "derated" in row[0]["stratum"] else "A_faulty"
        mu_fields[f"mu_rb_{a_key}"] = g0["mu_rb"]
        mean_fields[f"mean_rb_{a_key}"] = g0["mean_rb"]
        p0_fields[f"P0_{a_key}"] = g0["P0"]
        mu_fields["mu_rb_B"] = g1["mu_rb"]
        mean_fields["mean_rb_B"] = g1["mean_rb"]
        p0_fields["P0_B"] = g1["P0"]
        try:
            head_rb_bias = float(net.actor.head_rb.bias.detach().cpu().reshape(-1)[0])
        except Exception:  # noqa: BLE001
            head_rb_bias = None
        _gmu = [v for v in (g0["mu_rb"], g1["mu_rb"]) if v is not None]
        std_2g = float(np.std(_gmu, ddof=0)) if len(_gmu) == 2 else None
        progress = float(u) / float(max(1, updates))
        ent_coef = ENT_START - (ENT_START - ENT_END) * progress
        t_upd0 = time.time()
        st = T.update(net, opt, pop, ro, SEQ, ent_coef, progress, device="cpu",
                      rew_scale=1.0, gae_lambda=GAE_LAMBDA, gamma=GAMMA,
                      adv_mode=ADV_MODE, group_size=GROUP_SIZE,
                      sigma_floor=V22C_SIGMA_FLOOR, group_adv_clip=V22C_GROUP_ADV_CLIP,
                      deadband=V22C_DEADBAND, rb_bias_l2=float(bias_l2),
                      rb_bias_clamp=float(bias_clamp))
        upd_wall = time.time() - t_upd0
        try:
            head_rb_bias_post = float(
                net.actor.head_rb.bias.detach().cpu().reshape(-1)[0])
        except Exception:  # noqa: BLE001
            head_rb_bias_post = None
        raw_stats = {k: float(v) for k, v in st.items()
                     if isinstance(v, (int, float, np.integer, np.floating))}
        finite = bool(rstats["finite"] and all(math.isfinite(v) for v in raw_stats.values()))
        if not finite:
            n_nan += 1
        gsa = raw_stats.get("group_std_A")
        gsb = raw_stats.get("group_std_B")
        rec = {
            "update": u_num, "version": "v22c",
            "sweep": sweep, "round": rnd, "progress": progress, "ent_coef": ent_coef,
            "episodes": ep_metas,
            "strata_visited": [row[0]["stratum"], row[1]["stratum"]],
            "strata_by_group": {"0": row[0]["stratum"], "1": row[1]["stratum"]},
            "batch": {"E": E_ENVS, "N_pad": int(batch["active_n"].max()),
                      "active_n": [int(x) for x in batch["active_n"]],
                      "condB": [int(x) for x in batch["condB"]],
                      "b_cap": [int(x) for x in batch["b_cap"]],
                      "K_ep": K_EP, "G": G_ROLL},
            "rb_trust_region": bool(rb_tr),
            "rb_bias_l2": float(bias_l2), "rb_bias_clamp": float(bias_clamp),
            "n_valid_steps": rstats["n_valid_steps"],
            "mean_rb_train": rstats["mean_rb_train"],
            "p_rb_eq0_train": rstats["p_rb_eq0_train"],
            "std_dn_train": rstats["std_dn_train"],
            "mean_abs_dn_train": rstats["mean_abs_dn_train"],
            # V2.2c per-stratum rollout ledger
            "mu_rb_A_derated": mu_fields["mu_rb_A_derated"],
            "mu_rb_A_faulty": mu_fields["mu_rb_A_faulty"],
            "mu_rb_B": mu_fields["mu_rb_B"],
            "mean_rb_A_derated": mean_fields["mean_rb_A_derated"],
            "mean_rb_A_faulty": mean_fields["mean_rb_A_faulty"],
            "mean_rb_B": mean_fields["mean_rb_B"],
            "P0_A_derated": p0_fields["P0_A_derated"],
            "P0_A_faulty": p0_fields["P0_A_faulty"],
            "P0_B": p0_fields["P0_B"],
            "mu_rb_group_source": ("rollout MU_RB - RB_BASE over alive&DEC_RB ticks "
                                   "per group (group0 envs 0..3 CondA, group1 envs 4..7 CondB)"),
            "group_stats_v22c": {str(k): v for k, v in gstats.items()},
            "head_rb_bias": head_rb_bias,
            "head_rb_bias_post_update": head_rb_bias_post,
            "std_mu_rb_across_strata": std_2g,
            "std_mu_rb_across_strata_rollout2": std_2g,
            "std_mu_rb_across_strata_selector": None,
            "std_mu_rb_across_strata_source": "rollout_group_mu_2_groups",
            "mu_rb_det": None,
            "mean_rb_A": raw_stats.get("mean_rb_A"),
            "mean_rb_B_trainer": raw_stats.get("mean_rb_B"),
            "P0_A": raw_stats.get("p0_A"),
            "P0_B_trainer": raw_stats.get("p0_B"),
            "mu_proxy_rb_A": raw_stats.get("mu_proxy_rb_A"),
            "mu_proxy_rb_B": raw_stats.get("mu_proxy_rb_B"),
            "mu_rb_A": raw_stats.get("mu_rb_A"),
            "mu_rb_B_trainer": raw_stats.get("mu_rb_B"),
            "dec_rb_rows": rstats["dec_rb_rows"],
            "dec_rb_rows_expected": rstats["dec_rb_rows_expected"],
            "dec_rb_rows_match": rstats["dec_rb_rows_match"],
            "dec_node_rows": rstats["dec_node_rows"],
            "dec_node_rows_expected": rstats["dec_node_rows_expected"],
            "dec_node_rows_match": rstats["dec_node_rows_match"],
            "dec_node_entries": rstats["dec_node_entries"],
            "G_e_per_env": rstats["G_e_per_env"],
            "G_e_mean": rstats["G_e_mean"],
            "group_std_A": gsa, "group_std_B": gsb,
            "group_std_mean_A": raw_stats.get("group_std_mean_A"),
            "group_std_mean_B": raw_stats.get("group_std_mean_B"),
            "w_mean_A": raw_stats.get("w_mean_A"),
            "w_mean_B": raw_stats.get("w_mean_B"),
            "frac_below_floor_A": raw_stats.get("frac_below_floor_A"),
            "frac_below_floor_B": raw_stats.get("frac_below_floor_B"),
            "frac_group_std_lt_floor": raw_stats.get("frac_group_std_lt_floor"),
            "group_mean_adv_abs": raw_stats.get("group_mean_adv_abs"),
            "group_adv_abs_max": raw_stats.get("group_adv_abs_max"),
            "n_groups": raw_stats.get("n_groups"),
            "kl": raw_stats.get("kl"), "kl_rb": raw_stats.get("kl_rb"),
            "kl_node": raw_stats.get("kl_node"),
            "clipfrac": raw_stats.get("clipfrac"),
            "clipfrac_rb": raw_stats.get("clipfrac_rb"),
            "clipfrac_node": raw_stats.get("clipfrac_node"),
            "ev_global": raw_stats.get("ev_global"),
            "ev_A": raw_stats.get("ev_A"), "ev_B": raw_stats.get("ev_B"),
            "ev_node": raw_stats.get("ev_node"),
            "loss": raw_stats.get("loss"),
            "n_steps": int(round(float(raw_stats.get("n_steps", 0.0)))),
            "update_stats_raw": raw_stats,
            "rollout_finite": rstats["finite"], "finite": finite,
            "materialize_s": float(t_mat), "reset_env_s": float(t_reset),
            "rollout_wall_s": float(roll_wall),
            "rollout_env_step_s": float(ro.timing.get("env_step_s", 0.0)),
            "rollout_infer_s": float(ro.timing.get("rollout_infer_s", 0.0)),
            "update_wall_s": float(upd_wall),
            "commit_wall_s": float(time.time() - t_u0),
            "wall_s": float(time.time() - t_run0),
        }
        trajectory.append(rec)
        print(f"[v22c] upd {u_num}/{updates} sweep={sweep} r={rnd} "
              f"strata=[{rec['strata_visited'][0]},{rec['strata_visited'][1]}] "
              f"wall={rec['wall_s']:.1f}s roll={roll_wall:.1f}s upd={upd_wall:.1f}s "
              f"kl_rb={rec['kl_rb']:.5f} kl_node={rec['kl_node']:.5f} "
              f"mu_rb_Aderr={rec['mu_rb_A_derated']} mu_rb_Aflt={rec['mu_rb_A_faulty']} "
              f"mu_rb_B={rec['mu_rb_B']} mean_rb_B={rec['mean_rb_B']} "
              f"P0_B={rec['P0_B']} bias={rec['head_rb_bias']}->{rec['head_rb_bias_post_update']} "
              f"ev_A={rec['ev_A']} ev_B={rec['ev_B']} "
              f"dec_rb={rec['dec_rb_rows']}/{rec['dec_rb_rows_expected']} "
              f"dec_node={rec['dec_node_rows']}/{rec['dec_node_rows_expected']} "
              f"finite={finite}", flush=True)
        del ro
        if not a.no_eval and (u_num % val_every == 0 or u_num == updates):
            evaluate_and_save(
                u_num,
                note="scheduled" if u_num % val_every == 0 else "final_update")

    # ---- final checkpoint + refresh best copies
    net.eval()
    final_ck = save_checkpoint(net, ckpt_dir / f"{prefix}_final", updates, config,
                               meta={"version": "v22c", "tag": "final",
                                     "updates": updates,
                                     "rb_trust_region": bool(rb_tr)})
    assert float(final_ck["export_parity"]) < 1e-6, (
        f"v22c final checkpoint export parity {final_ck['export_parity']} >= 1e-6")
    checkpoint_files.append(final_ck)
    _refresh_best()
    print(f"[v22c][ckpt] final -> {final_ck['pt']} parity={final_ck['export_parity']:.3e}",
          flush=True)
    best_final, best_final_info = pick_best_v22b(evaluated) if evaluated else (None, None)
    if best_final is not None:
        best_saved["selection_info"] = best_final_info
    if best_trained_saved.get("update") is not None and evaluated:
        _, bt_info = pick_best_trained_v22b(evaluated)
        best_trained_saved["selection_info"] = bt_info

    # ---- metrics summary
    def _series(key):
        return [t.get(key) for t in trajectory]

    metrics_summary = {
        "n_updates": int(len(trajectory)),
        "mu_rb_A_derated": _agg_metric(_series("mu_rb_A_derated")),
        "mu_rb_A_faulty": _agg_metric(_series("mu_rb_A_faulty")),
        "mu_rb_B": _agg_metric(_series("mu_rb_B")),
        "mean_rb_A_derated": _agg_metric(_series("mean_rb_A_derated")),
        "mean_rb_A_faulty": _agg_metric(_series("mean_rb_A_faulty")),
        "mean_rb_B": _agg_metric(_series("mean_rb_B")),
        "P0_A_derated": _agg_metric(_series("P0_A_derated")),
        "P0_A_faulty": _agg_metric(_series("P0_A_faulty")),
        "P0_B": _agg_metric(_series("P0_B")),
        "head_rb_bias": _agg_metric(_series("head_rb_bias")),
        "head_rb_bias_post_update": _agg_metric(_series("head_rb_bias_post_update")),
        "std_mu_rb_across_strata": _agg_metric(_series("std_mu_rb_across_strata")),
        "std_mu_rb_across_strata_rollout2": _agg_metric(
            _series("std_mu_rb_across_strata_rollout2")),
        "std_mu_rb_across_strata_selector": _agg_metric(
            _series("std_mu_rb_across_strata_selector")),
        "mean_rb_train": _agg_metric(_series("mean_rb_train")),
        "p_rb_eq0_train": _agg_metric(_series("p_rb_eq0_train")),
        "kl_rb": _agg_metric(_series("kl_rb")),
        "kl_node": _agg_metric(_series("kl_node")),
        "kl": _agg_metric(_series("kl")),
        "clipfrac_rb": _agg_metric(_series("clipfrac_rb")),
        "clipfrac_node": _agg_metric(_series("clipfrac_node")),
        "EV": {"ev_global": _agg_metric(_series("ev_global")),
               "ev_A": _agg_metric(_series("ev_A")),
               "ev_B": _agg_metric(_series("ev_B")),
               "ev_node": _agg_metric(_series("ev_node"))},
        "frac_below_floor_A": _agg_metric(_series("frac_below_floor_A")),
        "frac_below_floor_B": _agg_metric(_series("frac_below_floor_B")),
        "w_mean_A": _agg_metric(_series("w_mean_A")),
        "w_mean_B": _agg_metric(_series("w_mean_B")),
        "n_steps": _agg_metric(_series("n_steps")),
        "mu_rb_det_by_eval": {str(e["update"]): e.get("mu_rb_det")
                              for e in selector_evals},
    }

    # ---- smoke gate (v22c)
    smoke_gate = None
    if mode == "smoke":
        kl_rb = [t["kl_rb"] for t in trajectory]
        kl_node = [t["kl_node"] for t in trajectory]
        visits = sched_meta["strata_visits"]
        strata_ok = bool(len(visits) == 8
                         and all(int(visits[s]) == 1 for s in P3.STRATA))
        u00_ev = [e for e in selector_evals if int(e["update"]) == 0]
        u00_guards_pass = bool(u00_ev[0]["guards_pass"]) if u00_ev else False
        evs = [(t.get("ev_A"), t.get("ev_B")) for t in trajectory]
        ev_vals = [float(v) for pair in evs for v in pair if v is not None]
        ev_sane = bool(len(ev_vals) == 2 * len(trajectory)
                       and all(math.isfinite(v) and abs(v) < V22C_EV_SANE_ABS_MAX
                               for v in ev_vals))
        max_abs_ev_A = max((abs(float(t["ev_A"])) for t in trajectory
                            if t.get("ev_A") is not None), default=None)
        max_abs_ev_B = max((abs(float(t["ev_B"])) for t in trajectory
                            if t.get("ev_B") is not None), default=None)
        max_abs_ev = max((abs(v) for v in ev_vals), default=None)
        fbb = [t.get("frac_below_floor_B") for t in trajectory]
        fbb_mean = (float(np.mean([float(v) for v in fbb]))
                    if fbb and all(v is not None for v in fbb) else None)
        fbb_ok = bool(fbb_mean is not None
                      and fbb_mean <= V22C_FRAC_BELOW_FLOOR_B_MAX_MEAN)
        smoke_gate = {
            "n_updates_done": int(len(trajectory)),
            "requested_updates": int(updates),
            "zero_nan_updates": bool(n_nan == 0),
            "n_nan_updates": int(n_nan),
            "kl_rb_by_update": kl_rb, "kl_node_by_update": kl_node,
            "kl_rb_gt_1e-4_all_updates": bool(kl_rb and all(v > 1e-4 for v in kl_rb)),
            "kl_node_gt_1e-4_all_updates": bool(kl_node and all(v > 1e-4 for v in kl_node)),
            "dec_rb_rows_match_all_updates": bool(all(t["dec_rb_rows_match"] for t in trajectory)),
            "dec_node_rows_match_all_updates": bool(all(t["dec_node_rows_match"] for t in trajectory)),
            "dec_rb_rows_by_update": [t["dec_rb_rows"] for t in trajectory],
            "dec_node_rows_by_update": [t["dec_node_rows"] for t in trajectory],
            "expected_dec_rb_rows": V22C_EXPECTED_DEC_RB_PER_ENV * E_ENVS,
            "expected_dec_node_rows": V22C_EXPECTED_DEC_NODE_PER_ENV * E_ENVS,
            "step0_rpq_equivalence_pass": bool(step0_check["pass"]),
            "step0_diffs": step0_check["diffs"],
            "strat_visits": visits,
            "strata_visited_exactly_once": strata_ok,
            "u00_guards_pass": bool(u00_guards_pass),
            "selector_evals_done": len(selector_evals),
            "ev_sane": ev_sane,
            "ev_sane_abs_threshold": float(V22C_EV_SANE_ABS_MAX),
            "max_abs_ev_A": max_abs_ev_A, "max_abs_ev_B": max_abs_ev_B,
            "max_abs_ev": max_abs_ev,
            "ev_A_by_update": [t.get("ev_A") for t in trajectory],
            "ev_B_by_update": [t.get("ev_B") for t in trajectory],
            "ev_global_by_update": [t.get("ev_global") for t in trajectory],
            "frac_below_floor_B_by_update": fbb,
            "frac_below_floor_B_mean": fbb_mean,
            "frac_below_floor_B_mean_le_0.50": fbb_ok,
            "rb_trust_region": bool(rb_tr),
            "rb_bias_l2": float(bias_l2), "rb_bias_clamp": float(bias_clamp),
            "wall_per_update_s": {
                "mean": float(np.mean([t["commit_wall_s"] for t in trajectory])) if trajectory else None,
                "min": float(min(t["commit_wall_s"] for t in trajectory)) if trajectory else None,
                "max": float(max(t["commit_wall_s"] for t in trajectory)) if trajectory else None,
            },
        }
        smoke_gate["pass"] = bool(
            smoke_gate["n_updates_done"] == int(updates)
            and smoke_gate["zero_nan_updates"]
            and smoke_gate["kl_rb_gt_1e-4_all_updates"]
            and smoke_gate["kl_node_gt_1e-4_all_updates"]
            and smoke_gate["dec_rb_rows_match_all_updates"]
            and smoke_gate["dec_node_rows_match_all_updates"]
            and smoke_gate["step0_rpq_equivalence_pass"]
            and smoke_gate["strata_visited_exactly_once"]
            and smoke_gate["u00_guards_pass"]
            and smoke_gate["ev_sane"]
            and smoke_gate["frac_below_floor_B_mean_le_0.50"]
        )
        print(f"[v22c][smoke_gate] {json.dumps(smoke_gate, default=str)}", flush=True)

    # ---- path truth assertions
    for cf in checkpoint_files:
        assert Path(cf["pt"]).exists(), f"missing checkpoint {cf['pt']}"
        assert Path(cf["json"]).exists(), f"missing checkpoint {cf['json']}"
    for label, d in (("best", best_saved), ("best_trained", best_trained_saved)):
        if d.get("checkpoint"):
            assert Path(d["checkpoint"]["pt"]).exists(), f"{label} pt missing"
            assert Path(d["checkpoint"]["json"]).exists(), f"{label} json missing"
    assert Path(manifest_path).exists(), f"pool manifest missing: {manifest_path}"

    status = "COMPLETE"
    if n_nan > 0:
        status = "COMPLETE_NAN_PRESENT"
    if mode == "smoke" and not smoke_gate["pass"]:
        status = "COMPLETE_SMOKE_GATE_FAIL"

    wall_s = float(time.time() - t_run0)
    u00_guards_pass_top = next(
        (bool(e["guards_pass"]) for e in selector_evals if int(e["update"]) == 0), None)
    expected_eval_updates = [0] + sorted(set(
        [u for u in range(1, updates + 1) if u % val_every == 0] + [updates]))
    receipt = {
        "module": "run_v22_multiep_pilot_v22c",
        "version": "v22c",
        "mode": mode,
        "status": status,
        "wall_s": wall_s,
        "wall_time_s": wall_s,
        "n_updates_done": int(len(trajectory)),
        "config": config,
        "pool_manifest": pool_manifest_rec,
        "schedule": sched_meta,
        "srr": sched_meta,
        "trainer_contract": contract,
        "trainer_module_globals_set": globs,
        "trainer_critic_stability": critic_stability,
        "selector_panel": {
            "n_slots": len(slots), "slot_source": slots_src,
            "modes": ["cadence_matched"],
            "cadence_rb": V22C_M_RB, "cadence_node": V22C_M_NODE,
            "rb_trust_region": bool(rb_tr),
            "cadence_note": ("v22c selector evals use cadence_rb=64 / cadence_node=64 "
                             "and the same rb_trust_region flag as training; RPQ "
                             "reference is prediction-only residual=0 -> cadence and "
                             "trust-region independent"),
            "rpq_reference": rpq_for_receipt,
            "guard_thresholds": guard_thresholds,
            "expected_eval_updates": expected_eval_updates,
        },
        "selector_cadence": {"cadence_rb": V22C_M_RB, "cadence_node": V22C_M_NODE,
                             "rb_trust_region": bool(rb_tr)},
        "step0_check": step0_check,
        "u00_guards_pass": u00_guards_pass_top,
        "trajectory": trajectory,
        "metrics_summary": metrics_summary,
        "selector_evals": selector_evals,
        "evaluated_points": evaluated,
        "best_selection": best_final_info,
        "best": best_saved,
        "best_trained": best_trained_saved,
        "final_checkpoint": final_ck,
        "checkpoint_files": checkpoint_files,
        "n_nan_updates": int(n_nan),
        "smoke_gate": smoke_gate,
        "timing": {
            "pool_build_s": float(t_pool),
            "commit_wall_per_update_s": _agg_metric([t["commit_wall_s"] for t in trajectory]),
            "rollout_wall_per_update_s": _agg_metric([t["rollout_wall_s"] for t in trajectory]),
            "update_wall_per_update_s": _agg_metric([t["update_wall_s"] for t in trajectory]),
            "selector_eval_wall_s": _agg_metric(
                [e["timing"]["selector_eval_wall_s"] for e in selector_evals]),
        },
        "honesty": {
            "notes": [
                "Pool: 192 episodes = 8 strata x 24 (v22c_{stratum}_j00..j23), seeds "
                "22400000+100*s_idx+j; traffic+outages ONLY from the 67 Gate-7 "
                "allowlisted train traces; real_trace_frac=1.0; arrivals_back all zeros; "
                "no synthetic fallback; no Val constants in pool construction.",
                "Sweep gate: deterministic first-8-per-stratum (64 episodes) raw-physics "
                "arms rb0.0/rb0.10/rpq/rb0.20/rb0.35; gate reused from the validated "
                "manifest (sweep_gate.pass=true) with matching pool fingerprint.",
                "Schedule: update u -> sweep=u//4, round=u%4; SRR round map; each sweep "
                "uses episode j=sweep per stratum; every episode used at most once "
                "(2*updates distinct episodes).",
                "Trust region: rb_trust_region flag passed to collect_rollout and "
                "val_selector evals; update reads ro.LOW_T/HIGH_T; bias L2/clamp act "
                "only on optimizer/loss (update-only).",
                "Best selection: trained(update>0) guard-passing checkpoint must strictly "
                "beat u00 J_sel; else honest u00 fallback flagged.",
                "Selector evals at updates 0, val_every, final at cadence 64/64.",
            ],
            "verified_on_disk": [str(out_path), str(manifest_path)],
            "not_done": ["Detached smoke/pilot training is run by the primary agent, not "
                         "in this implementation turn."],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(receipt, indent=1))
    os.replace(tmp, out_path)
    print(f"[v22c][done] mode={mode} status={status} updates={len(trajectory)} "
          f"wall_s={wall_s:.1f} u00_guards_pass={u00_guards_pass_top} "
          f"best_update={best_saved.get('update')} "
          f"best_is_trained={best_saved.get('selected_is_trained')} -> {out_path}",
          flush=True)
    return 0


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v22", choices=["v22", "v22b", "v22c"],
                    help="v22 = V2.2 multi-episode pilot; v22b = V2.2b SRR pilot; "
                         "v22c = V2.2c first-principles pool SRR pilot")
    ap.add_argument("--mode", default="pilot", choices=["smoke", "pilot"])
    ap.add_argument("--updates", type=int, default=None,
                    help="PPO updates (v22: smoke 2, pilot 20; v22b: smoke 4, pilot 60; "
                         "v22c: smoke 4, pilot 48)")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--out", default="")
    ap.add_argument("--val-every", type=int, default=None,
                    help="selector eval interval (v22 default 5; v22b default 10)")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--E-batch", type=int, default=8, help="selector eval batch size")
    ap.add_argument("--ckpt-dir", default=str(ROOT / "v2" / "checkpoints"))
    ap.add_argument("--rpq-ref", default=str(VS.RPQ_REF_PATH))
    ap.add_argument("--pool-batches", type=int, default=POOL_MAX_BATCHES)
    ap.add_argument("--manifest-out", default="",
                    help="v22b pool manifest output path (default v2/reports/v22b_train_pool_manifest.json)")
    ap.add_argument("--deadband-poll-s", type=float, default=30.0,
                    help="v22b: bounded poll seconds for trainer deadband kwarg")
    ap.add_argument("--rb-trust-region-finite-buffer", action="store_true",
                    default=False,
                    help="v22c: state-dependent finite-buffer rb trust region")
    ap.add_argument("--rb-bias-l2", type=float, default=None,
                    help="v22c: L2 penalty on head_rb.bias (default None -> 0.01)")
    ap.add_argument("--rb-bias-clamp", type=float, default=None,
                    help="v22c: post-step clamp on head_rb.bias (default None -> 0.05)")
    a = ap.parse_args()
    if a.version == "v22b":
        return main_v22b(a)
    if a.version == "v22c":
        return main_v22c(a)
    mode = a.mode
    updates = int(a.updates) if a.updates is not None else (2 if mode == "smoke" else 20)
    assert updates >= 1, f"--updates must be >= 1, got {updates}"
    if a.val_every is None:
        a.val_every = 5
    assert a.val_every >= 1
    seed = int(a.seed)
    prefix = "v22_smoke" if mode == "smoke" else "v22_pilot"
    ckpt_dir = Path(a.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = (Path(a.out) if a.out else
                ROOT / "v2" / "reports" / ("v22_smoke_receipt.json" if mode == "smoke"
                                           else "v22_train_receipt.json"))
    t_run0 = time.time()

    contract = require_trainer_contract()
    globs = set_trainer_globals()
    n_train_eps = assert_train_paths_only()
    print(f"[contract] trainer OK collect_kw={['cadence_rb','cadence_node','antithetic_pairs','reward_mode']} "
          f"update_kw={['adv_mode','group_size','sigma_floor','group_adv_clip','gae_lambda','gamma']} "
          f"rollout_fields_ok=True train_episodes_allowlisted={n_train_eps}", flush=True)

    config = {
        "mode": mode, "updates": updates, "seed": seed,
        "K_ep": K_EP, "G": G_ROLL, "E": E_ENVS, "T": TT, "seq_len": SEQ,
        "ticks": TICKS, "alive_macro_steps": ALIVE_MACRO_STEPS,
        "M_rb": M_RB, "M_node": M_NODE,
        "EPOCHS": EPOCHS, "MB": MB, "n_chunks": N_CHUNKS,
        "minibatches_per_epoch": MINIBATCHES_PER_EPOCH,
        "nominal_grad_steps_per_update": NOMINAL_GRAD_STEPS,
        "gamma": GAMMA, "gae_lambda": GAE_LAMBDA,
        "reward_mode": REWARD_MODE, "adv_mode": ADV_MODE,
        "group_size": GROUP_SIZE, "sigma_floor": SIGMA_FLOOR,
        "group_adv_clip": GROUP_ADV_CLIP,
        "antithetic_pairs": ANTITHETIC,
        "ent_coef": f"{ENT_START} -> {ENT_END} linear over updates",
        "lr": f"LR0={LR0} -> LR_MIN={LR_MIN} cosine via update(progress)",
        "lr_min_ratio": LR_MIN / LR0,
        "variant": "full", "init_gain": 0.0,
        "log_std_rb_init": float(inspect.signature(T.PPONet.__init__).parameters["log_std_rb"].default),
        "log_std_node_init": float(inspect.signature(T.PPONet.__init__).parameters["log_std_node"].default),
        "sigma_rb_init": float(np.exp(float(inspect.signature(T.PPONet.__init__).parameters["log_std_rb"].default))),
        "sigma_node_init": float(np.exp(float(inspect.signature(T.PPONet.__init__).parameters["log_std_node"].default))),
        "expected_dec_rb_rows": EXPECTED_DEC_RB_PER_ENV * E_ENVS,
        "expected_dec_node_rows": EXPECTED_DEC_NODE_PER_ENV * E_ENVS,
        "val_every": int(a.val_every), "no_eval": bool(a.no_eval),
        "val_modes": ["cadence_matched"],
        "selector_E_batch": int(a.E_batch),
        "trainer_module_globals": globs,
        "trainer_contract": contract,
        "pool_seed_base": POOL_SEED_BASE, "pool_n_per_batch": POOL_N_PER_BATCH,
        "pool_targets_ge32": {f"{c}|{r}": int(v) for (c, r), v in POOL_TARGETS_GE32.items()},
        "pool_max_batches": int(a.pool_batches),
        "operational_override_note": (
            "Overrides blueprint E16/K_ep=4/12-updates with the blueprint's own "
            "operational_override_for_memory_budget: K_ep=2,G=4,E=8,T=1312,MB=64,"
            "EPOCHS=4,updates=20,val every 5, gamma=1.0, gae_lambda=1.0, "
            "grouped_mc_floored(sigma_floor=0.5,group_size=4,clip=3.0), antithetic OFF. "
            "Same total rollout count 20*2*4=160 rollouts / 40 episode-uses vs blueprint "
            "12*4*4=192/48; memory-safe E8 patch proven in v2.1.4b; ~30-45 min budget."),
    }
    print(f"[config] mode={mode} updates={updates} seed={seed} E={E_ENVS} K_ep={K_EP} G={G_ROLL} "
          f"T={TT} M_rb={M_RB} M_node={M_NODE} gamma={GAMMA} gae_lambda={GAE_LAMBDA} "
          f"adv_mode={ADV_MODE} group_size={GROUP_SIZE} sigma_floor={SIGMA_FLOOR} "
          f"clip={GROUP_ADV_CLIP} EPOCHS={EPOCHS} MB={MB} n_chunks={N_CHUNKS} "
          f"minibatches/epoch={MINIBATCHES_PER_EPOCH} nominal_grad_steps={NOMINAL_GRAD_STEPS}",
          flush=True)

    # ---- selector panel + RPQ reference (cached/calibrated) + zero-init check
    slots, slots_src = VS.load_slots()
    rpq_ref = VS.get_rpq_reference(slots, cache_path=a.rpq_ref, E_batch=a.E_batch,
                                   progress=False)
    rpq_for_receipt = {
        "source": rpq_ref.get("source"),
        "blueprint_calibration_max_abs_diff": rpq_ref["blueprint_calibration_max_abs_diff"],
        "J_sel": float(rpq_ref["weighted_rpq"]["overall"]["slaV3"]),
        "CondA_sel": float(rpq_ref["weighted_rpq"]["CondA"]["slaV3"]),
        "CondB_sel": float(rpq_ref["weighted_rpq"]["CondB"]["slaV3"]),
        "N6_sel": float(rpq_ref["weighted_rpq"]["N6"]["slaV3"]),
        "N32_sel": float(rpq_ref["weighted_rpq"]["N32"]["slaV3"]),
        "guard_constants_full160": {"CondA": VS.FULL160_RPQ_A, "CondB": VS.FULL160_RPQ_B,
                                    "tolerance": VS.GUARD_TOL},
    }
    print(f"[rpq] source={rpq_for_receipt['source']} "
          f"calib_max_abs_diff={rpq_for_receipt['blueprint_calibration_max_abs_diff']:.3e} "
          f"J_sel={rpq_for_receipt['J_sel']:.4f} CondA={rpq_for_receipt['CondA_sel']:.4f} "
          f"CondB={rpq_for_receipt['CondB_sel']:.4f} N32={rpq_for_receipt['N32_sel']:.4f} "
          f"N6={rpq_for_receipt['N6_sel']:.4f}", flush=True)

    # ---- net / optimizer / PopArt
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = T.PPONet("full", init_gain=0.0)
    opt = fresh_opt(net)
    pop = T.PopArt()
    pol_wrap = VS.TorchActorPolicy(net.actor)

    # Zero-init RPQ equivalence on one Val slot (both eval modes), asserted exact.
    step0_slot = slots[0]
    step0_check = VS.zero_init_rpq_equivalence(
        step0_slot, actor_policy=pol_wrap, rpq_ref=rpq_ref,
        modes=("cadence_matched", "every_step"), E_batch=1)
    step0_check["slot_key"] = step0_slot["key"]
    step0_check["note"] = (
        "exact 0.0 asserted on this calibration slot; note the full 40-slot panel can "
        "show tiny non-zero drift on borderline rb_base activations from torch float32 "
        "vs numpy float64 (measured +-0.036 SLA pts on 1/40 slots at zero-init), so the "
        "RPQ reference panel itself is computed with the exact numpy rb_base_np path.")
    print(f"[step0] zero-init RPQ equivalence slot={step0_slot['key']} "
          f"diffs={step0_check['diffs']} pass={step0_check['pass']}", flush=True)

    # ---- training sampler pool + schedule
    t_pool0 = time.time()
    gen = PG.ProceduralEnvGen(n_max=48, ticks=TICKS, root=str(ROOT))
    pool, pool_stats = build_catalog(gen, max_batches=int(a.pool_batches))
    t_pool = time.time() - t_pool0
    schedule, sched_meta = build_schedule(updates, pool)
    print(f"[sampler] pool={pool_stats['pool_size']} batches={pool_stats['batches']} "
          f"by_cond={pool_stats['by_cond']} by_regime={pool_stats['by_regime']} "
          f"excluded_realA_B={pool_stats['excluded_real_train_aug_B']} "
          f"n_ge32={pool_stats['n_ge32']} B_bcap300_frac={pool_stats['B_b_cap_ge300_frac']:.2f} "
          f"fallbacks={len(sched_meta['fallbacks'])} wall={t_pool:.1f}s", flush=True)

    env = VecEdgeEnv(n_envs=E_ENVS, n_max=48, ticks=TICKS)
    trajectory = []
    selector_evals = []
    evaluated = []
    n_nan = 0
    best_saved = {"update": None}
    best_trained_saved = {"update": None}
    checkpoint_files = []

    def evaluate_and_save(u_num, note=""):
        """Selector eval on the current net + checkpoint at update u_num."""
        net.eval()
        t_ev0 = time.time()
        sel = VS.evaluate_selector(pol_wrap, mode="cadence_matched", slots=slots,
                                   rpq_ref=rpq_ref, E_batch=a.E_batch,
                                   progress=False, tag=f"u{u_num:02d}")
        sel_wall = time.time() - t_ev0
        ck = save_checkpoint(net, ckpt_dir / f"{prefix}_u{u_num:02d}", u_num,
                             config, meta={"J_sel": sel["J_sel"],
                                           "guards_pass": sel["guards_pass"],
                                           "tag": f"u{u_num:02d}"})
        ev_rec = {
            "update": int(u_num), "note": note,
            "J_sel": sel["J_sel"], "CondA_sel": sel["CondA_sel"],
            "CondB_sel": sel["CondB_sel"], "N6_sel": sel["N6_sel"],
            "N32_sel": sel["N32_sel"],
            "guards": sel["guards"], "guards_pass": sel["guards_pass"],
            "status": sel["status"], "n_nan_fields": sel["n_nan_fields"],
            "finite": sel["finite"],
            "aggregates": sel["aggregates"],
            "per_slot": sel["per_slot"],
            "timing": {"selector_eval_wall_s": sel["timing"]["selector_eval_wall_s"],
                       "total_wall_s": sel_wall},
            "checkpoint": ck,
        }
        selector_evals.append(ev_rec)
        evaluated.append({"update": int(u_num), "J_sel": float(sel["J_sel"]),
                          "CondA_sel": float(sel["CondA_sel"]),
                          "CondB_sel": float(sel["CondB_sel"]),
                          "guards_pass": bool(sel["guards_pass"]),
                          "condA_ok": bool(sel["guards"]["condA"]["ok"]),
                          "condB_ok": bool(sel["guards"]["condB"]["ok"]),
                          "age_ok": bool(sel["guards"]["age"]["ok"]),
                          "max_age_ratio": float(sel["guards"]["age"]["ratio_max"]),
                          "ckpt_prefix": str(ckpt_dir / f"{prefix}_u{u_num:02d}")})
        checkpoint_files.append(ck)
        # Update best / best_trained copies (blueprint objective).
        def pick_best(evs):
            g = [e for e in evs if e["guards_pass"]]
            if g:
                b = min(g, key=lambda e: (e["J_sel"], e["update"]))
                return b, False
            b = min(evs, key=lambda e: (e["J_sel"], e["update"]))
            return b, True
        b, flagged = pick_best(evaluated)
        if best_saved["update"] != b["update"]:
            cp = copy_checkpoint(b["ckpt_prefix"], ckpt_dir / f"{prefix}_best")
            best_saved.clear()
            best_saved.update({"update": b["update"], "J_sel": b["J_sel"],
                               "guards_pass": b["guards_pass"],
                               "guard_violation_flagged": flagged,
                               "checkpoint": cp})
        trained = [e for e in evaluated if e["update"] >= 1]
        if trained:
            bt, flagged_t = pick_best(trained)
            if best_trained_saved.get("update") != bt["update"]:
                cpt = copy_checkpoint(bt["ckpt_prefix"], ckpt_dir / f"{prefix}_best_trained")
                best_trained_saved.clear()
                best_trained_saved.update({"update": bt["update"], "J_sel": bt["J_sel"],
                                           "guards_pass": bt["guards_pass"],
                                           "guard_violation_flagged": flagged_t,
                                           "checkpoint": cpt})
        print(f"[selector] update={u_num} J_sel={sel['J_sel']:.4f} "
              f"CondA={sel['CondA_sel']:.4f} CondB={sel['CondB_sel']:.4f} "
              f"N32={sel['N32_sel']:.4f} N6={sel['N6_sel']:.4f} "
              f"guards_pass={sel['guards_pass']} "
              f"(condA_ok={sel['guards']['condA']['ok']} condB_ok={sel['guards']['condB']['ok']} "
              f"age_ok={sel['guards']['age']['ok']} max_age_ratio={sel['guards']['age']['ratio_max']:.4f}) "
              f"wall={sel_wall:.1f}s best_update={best_saved['update']} "
              f"flag={best_saved['guard_violation_flagged']}", flush=True)
        return sel

    # update-0 baseline eval of the zero-init policy
    if not a.no_eval:
        evaluate_and_save(0, note="zero-init baseline (deterministic ~RPQ; see step0 check)")

    for u in range(updates):
        u_num = u + 1
        t_u0 = time.time()
        row = schedule[u]
        batch_cache = {}
        eps = []
        ep_metas = []
        for item in row:
            ep = materialize_episode(gen, item["candidate"], item["n_target"], batch_cache)
            eps.append(ep)
            ep_metas.append({"group": item["group"], "cond": item["cond"],
                             "n_target": item["n_target"],
                             "desired_regime": item["desired_regime"],
                             "regime_match": item["regime_match"],
                             **ep["meta"]})
        batch = build_padded_grouped_batch(eps, G=G_ROLL)
        t_mat = time.time() - t_u0
        t_reset0 = time.time()
        env.reset_from_episode_arrays(batch)
        ema, prev, h = fresh_state(env)
        t_reset = time.time() - t_reset0

        net.eval()
        t_roll0 = time.time()
        ro, _h_out = T.collect_rollout(
            net, env, None, 2, TT, E_ENVS, ema, prev, h,
            cadence_rb=M_RB, cadence_node=M_NODE,
            antithetic_pairs=ANTITHETIC, reward_mode=REWARD_MODE)
        roll_wall = time.time() - t_roll0
        net.train()

        rstats = rollout_stats(ro)
        progress = float(u) / float(max(1, updates))
        ent_coef = ENT_START - (ENT_START - ENT_END) * progress
        t_upd0 = time.time()
        st = T.update(net, opt, pop, ro, SEQ, ent_coef, progress, device="cpu",
                      rew_scale=1.0, gae_lambda=GAE_LAMBDA, gamma=GAMMA,
                      adv_mode=ADV_MODE, group_size=GROUP_SIZE,
                      sigma_floor=SIGMA_FLOOR, group_adv_clip=GROUP_ADV_CLIP)
        upd_wall = time.time() - t_upd0
        raw_stats = {k: float(v) for k, v in st.items()
                     if isinstance(v, (int, float, np.integer, np.floating))}
        finite = bool(rstats["finite"] and all(math.isfinite(v) for v in raw_stats.values()))
        if not finite:
            n_nan += 1
        rec = {
            "update": u_num, "progress": progress, "ent_coef": ent_coef,
            "episodes": ep_metas,
            "batch": {"E": E_ENVS, "N_pad": int(batch["active_n"].max()),
                      "active_n": [int(x) for x in batch["active_n"]],
                      "condB": [int(x) for x in batch["condB"]],
                      "b_cap": [int(x) for x in batch["b_cap"]],
                      "K_ep": K_EP, "G": G_ROLL},
            "n_valid_steps": rstats["n_valid_steps"],
            "mean_rb_train": rstats["mean_rb_train"],
            "p_rb_eq0_train": rstats["p_rb_eq0_train"],
            "std_dn_train": rstats["std_dn_train"],
            "mean_abs_dn_train": rstats["mean_abs_dn_train"],
            "dec_rb_rows": rstats["dec_rb_rows"],
            "dec_rb_rows_expected": rstats["dec_rb_rows_expected"],
            "dec_rb_rows_match": rstats["dec_rb_rows_match"],
            "dec_node_rows": rstats["dec_node_rows"],
            "dec_node_rows_expected": rstats["dec_node_rows_expected"],
            "dec_node_rows_match": rstats["dec_node_rows_match"],
            "dec_node_entries": rstats["dec_node_entries"],
            "mean_mu_rb_train": rstats["mean_mu_rb_train"],
            "mean_mu_rb_train_note": rstats["mean_mu_rb_train_note"],
            "G_e_per_env": rstats["G_e_per_env"],
            "G_e_mean": rstats["G_e_mean"],
            "rollout_finite": rstats["finite"],
            "kl": raw_stats.get("kl"), "kl_rb": raw_stats.get("kl_rb"),
            "kl_node": raw_stats.get("kl_node"),
            "clipfrac": raw_stats.get("clipfrac"),
            "clipfrac_rb": raw_stats.get("clipfrac_rb"),
            "clipfrac_node": raw_stats.get("clipfrac_node"),
            "ev_global": raw_stats.get("ev_global"),
            "ev_node": raw_stats.get("ev_node"),
            "ev_A": raw_stats.get("ev_A"), "ev_B": raw_stats.get("ev_B"),
            "anchor": raw_stats.get("anchor"),
            "stop_rb": raw_stats.get("stop_rb"),
            "stop_node": raw_stats.get("stop_node"),
            "n_steps": int(round(raw_stats.get("n_steps", 0.0))),
            "grad_actor": raw_stats.get("grad_actor"),
            "grad_critic": raw_stats.get("grad_critic"),
            "grad_gru": raw_stats.get("grad_gru"),
            "grad_node": raw_stats.get("grad_node"),
            "grad_rb": raw_stats.get("grad_rb"),
            "pg_rb": raw_stats.get("pg_rb"), "pg_node": raw_stats.get("pg_node"),
            "loss": raw_stats.get("loss"),
            "group_std_mean_A": raw_stats.get("group_std_mean_A"),
            "group_std_mean_B": raw_stats.get("group_std_mean_B"),
            "frac_group_std_lt_floor": raw_stats.get("frac_group_std_lt_floor"),
            "group_mean_adv_abs": raw_stats.get("group_mean_adv_abs"),
            "n_groups": raw_stats.get("n_groups"),
            "group_std_min": raw_stats.get("group_std_min"),
            "group_std_max": raw_stats.get("group_std_max"),
            "group_adv_abs_max": raw_stats.get("group_adv_abs_max"),
            "adv_group_mean": raw_stats.get("adv_group_mean"),
            "adv_group_std": raw_stats.get("adv_group_std"),
            "update_stats_raw": raw_stats,
            "finite": finite,
            "materialize_s": float(t_mat), "reset_env_s": float(t_reset),
            "rollout_wall_s": float(roll_wall),
            "rollout_env_step_s": float(ro.timing.get("env_step_s", 0.0)),
            "rollout_infer_s": float(ro.timing.get("rollout_infer_s", 0.0)),
            "update_wall_s": float(upd_wall),
            "commit_wall_s": float(time.time() - t_u0),
            "wall_s": float(time.time() - t_run0),
        }
        rec["group_stats_present"] = bool(
            rec["group_std_mean_A"] is not None and rec["group_std_mean_B"] is not None
            and rec["frac_group_std_lt_floor"] is not None)
        trajectory.append(rec)
        gs = (f"gstd_A={rec['group_std_mean_A']:.3f} gstd_B={rec['group_std_mean_B']:.3f} "
              f"frac_lt_floor={rec['frac_group_std_lt_floor']:.3f} "
              if rec["group_stats_present"] else "gstd=NA ")
        print(f"[v22] upd {u_num}/{updates} wall={rec['wall_s']:.1f}s "
              f"commit={rec['commit_wall_s']:.1f}s roll={roll_wall:.1f}s upd={upd_wall:.1f}s "
              f"kl_rb={rec['kl_rb']:.5f} kl_node={rec['kl_node']:.5f} "
              f"{gs}mean_rb={rec['mean_rb_train']:.4f} P0={rec['p_rb_eq0_train']:.3f} "
              f"std_dn={rec['std_dn_train']:.4f} EV={rec['ev_global']:.3f} "
              f"n_steps={rec['n_steps']} "
              f"dec_rb={rec['dec_rb_rows']}/{rec['dec_rb_rows_expected']} "
              f"dec_node={rec['dec_node_rows']}/{rec['dec_node_rows_expected']} "
              f"finite={finite} eps="
              + ",".join(f"[{e['cond']}|N{e['n_target']}|{e['regime']}|{e['candidate_id']}]"
                         for e in ep_metas), flush=True)
        del ro

        # Selector evaluation schedule: 0 (done above), every val_every, and final.
        if not a.no_eval and (u_num % a.val_every == 0 or u_num == updates):
            evaluate_and_save(u_num, note="scheduled" if u_num % a.val_every == 0
                              else "final_update")

    # ---- final checkpoint always saved
    net.eval()
    final_ck = save_checkpoint(net, ckpt_dir / f"{prefix}_final", updates, config,
                               meta={"tag": "final", "updates": updates})
    checkpoint_files.append(final_ck)
    print(f"[ckpt] final -> {final_ck['pt']} parity={final_ck['export_parity']:.3e}", flush=True)

    # ---- receipt assembly
    def _stats(vals):
        vals = [float(v) for v in vals]
        return {"min": float(min(vals)), "mean": float(np.mean(vals)),
                "max": float(max(vals))} if vals else None

    traj_wall_per_update = [t["commit_wall_s"] for t in trajectory]
    smoke_gate = None
    if mode == "smoke":
        kl_rb = [t["kl_rb"] for t in trajectory]
        kl_node = [t["kl_node"] for t in trajectory]
        smoke_gate = {
            "n_updates_done": len(trajectory),
            "zero_nan_updates": bool(n_nan == 0),
            "n_nan_updates": int(n_nan),
            "kl_rb_gt_1e-4_all_updates": bool(kl_rb and all(v > 1e-4 for v in kl_rb)),
            "kl_node_gt_1e-4_all_updates": bool(kl_node and all(v > 1e-4 for v in kl_node)),
            "kl_rb_by_update": kl_rb, "kl_node_by_update": kl_node,
            "dec_rb_rows_match_all_updates": bool(all(t["dec_rb_rows_match"] for t in trajectory)),
            "dec_node_rows_match_all_updates": bool(all(t["dec_node_rows_match"] for t in trajectory)),
            "dec_rb_rows_by_update": [t["dec_rb_rows"] for t in trajectory],
            "dec_node_rows_by_update": [t["dec_node_rows"] for t in trajectory],
            "expected_dec_rb_rows": EXPECTED_DEC_RB_PER_ENV * E_ENVS,
            "expected_dec_node_rows": EXPECTED_DEC_NODE_PER_ENV * E_ENVS,
            "step0_rpq_equivalence_pass": bool(step0_check["pass"]),
            "step0_diffs": step0_check["diffs"],
            "group_stats_present_all_updates": bool(all(t["group_stats_present"] for t in trajectory)),
            "wall_per_update_s": {"mean": float(np.mean(traj_wall_per_update)) if traj_wall_per_update else None,
                                  "min": float(min(traj_wall_per_update)) if traj_wall_per_update else None,
                                  "max": float(max(traj_wall_per_update)) if traj_wall_per_update else None},
            "selector_evals_done": len(selector_evals),
        }
        smoke_gate["pass"] = bool(
            smoke_gate["zero_nan_updates"] and smoke_gate["kl_rb_gt_1e-4_all_updates"]
            and smoke_gate["kl_node_gt_1e-4_all_updates"]
            and smoke_gate["dec_rb_rows_match_all_updates"]
            and smoke_gate["dec_node_rows_match_all_updates"]
            and smoke_gate["step0_rpq_equivalence_pass"])
        print(f"[smoke_gate] {json.dumps(smoke_gate, default=str)}", flush=True)

    # verify all declared checkpoint artifacts exist on disk (path truth)
    for cf in checkpoint_files:
        assert Path(cf["pt"]).exists(), f"missing checkpoint {cf['pt']}"
        assert Path(cf["json"]).exists(), f"missing checkpoint {cf['json']}"
    for key in ("best", "best_trained"):
        d = best_saved if key == "best" else best_trained_saved
        if "checkpoint" in d:
            assert Path(d["checkpoint"]["pt"]).exists()
            assert Path(d["checkpoint"]["json"]).exists()

    status = "COMPLETE"
    if mode == "smoke" and not smoke_gate["pass"]:
        status = "COMPLETE_SMOKE_GATE_FAIL"
    receipt = {
        "module": "v22_multiep_pilot",
        "mode": mode,
        "status": status,
        "wall_time_s": float(time.time() - t_run0),
        "config": config,
        "trainer_contract": contract,
        "trainer_module_globals_set": globs,
        "sampler": {
            "pool_stats": pool_stats,
            "schedule_meta": sched_meta,
            "schedule": [[{"group": it["group"], "cond": it["cond"],
                           "n_target": it["n_target"],
                           "desired_regime": it["desired_regime"],
                           "regime_match": it["regime_match"],
                           "candidate": it["candidate"]} for it in row]
                         for row in schedule],
            "honesty": ("Episode traffic is synthesized in RAM from procedural_gen seeds "
                        "22261000+batch (60/40 real-V1-train / synthetic mix inside the "
                        "generator; real ingredients only from data/traces/v1_v2_train_nominal "
                        "allowlist, asserted). No Val/Test/crossnode/ghent path is ever read "
                        "for training. Node-count rewrite to N=6/32 takes evenly spaced "
                        "edges and rescales capacity+b_cap by load_factor to preserve the "
                        "cropped episode's rho/beta (documented stratum coverage)."),
        },
        "selector_panel": {
            "n_slots": len(slots), "slot_source": slots_src,
            "modes": ["cadence_matched"], "cadence_rb": M_RB, "cadence_node": M_NODE,
            "rpq_reference": rpq_for_receipt,
        },
        "step0_check": step0_check,
        "trajectory": trajectory,
        "selector_evals": selector_evals,
        "evaluated_points": evaluated,
        "best": best_saved,
        "best_trained": best_trained_saved,
        "final_checkpoint": final_ck,
        "checkpoint_files": checkpoint_files,
        "n_nan_updates": int(n_nan),
        "smoke_gate": smoke_gate,
        "timing": {
            "pool_build_s": float(t_pool),
            "commit_wall_per_update_s": _stats(traj_wall_per_update),
            "rollout_wall_per_update_s": _stats([t["rollout_wall_s"] for t in trajectory]),
            "update_wall_per_update_s": _stats([t["update_wall_s"] for t in trajectory]),
            "selector_eval_wall_s": _stats([e["timing"]["selector_eval_wall_s"] for e in selector_evals]),
        },
        "honesty": {
            "notes": [
                "Blueprint E16/K_ep=4/12-update recommendation overridden to memory-safe "
                "E8/K_ep=2/20-update per blueprint operational_override_for_memory_budget "
                "(same 160 rollouts / 40 episode-uses).",
                "Step-0 zero-init exact RPQ equivalence is asserted on one Val slot "
                f"({step0_slot['key']}) in both eval modes; the full 40-slot panel can show "
                "tiny float32/float64 rb_base drift on borderline slots (documented in step0_check).",
                "Guards use published full-160 RPQ constants (+0.50 tolerance); the 40-slot "
                "selector's own RPQ Cond-B mean is 48.7198, i.e. the zero-init/RPQ policy "
                "itself fails the CondB guard (48.5774) on this panel -- reported, not hidden.",
            ],
            "verified_on_disk": [str(out_path)],
            "not_done": ["Full 20-update pilot is run detached by the primary agent (Wave3B), "
                         "not in this implementation turn." if mode != "pilot" else
                         "This receipt is from a local invocation."],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(receipt, indent=1))
    os.replace(tmp, out_path)
    print(f"[done] mode={mode} status={status} wall={receipt['wall_time_s']:.1f}s -> {out_path}",
          flush=True)


if __name__ == "__main__":
    main()
