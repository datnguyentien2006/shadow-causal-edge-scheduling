"""Zero-step LogP identity test for the recurrent PPO trainer.

Collects ONE real rollout (E=4, T=64, seq_len=32, mixed N in [4, 24], with
mid-rollout episode resets), then re-evaluates every chunk through the exact
same forward path the PPO update uses - with NO optimizer step - and asserts:
    max|new_logp - old_logp| < 1e-5
    approx_kl < 1e-9
    clipfrac == 0.0
    max|new_values - old_values| < 1e-5

Run: python v2/tests/test_ppo_identity.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2" / "env"))
sys.path.insert(0, str(ROOT / "v2" / "gen"))
sys.path.insert(0, str(ROOT / "v2" / "models"))
sys.path.insert(0, str(ROOT / "v2" / "eval"))
sys.path.insert(0, str(ROOT / "v2" / "train"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from train_recurrent_ppo import (N_MAX, PPONet, collect_rollout,  # noqa: E402
                                 dist_logp_ent)
from vec_edge_env import VecEdgeEnv  # noqa: E402
from procedural_gen import ProceduralEnvGen  # noqa: E402


def eval_chunks(net, ro, seq_len):
    """Re-evaluate stored chunks through the production chunk_eval path."""
    import torch
    from train_recurrent_ppo import chunk_eval
    dev = torch.device("cpu")
    T, E = ro.T, ro.E
    G = torch.from_numpy(ro.G)
    X = torch.from_numpy(ro.X)
    MASK = torch.from_numpy(ro.MASK)
    U_RB = torch.from_numpy(ro.U_RB)
    U_DN = torch.from_numpy(ro.U_DN)
    U_DB = torch.from_numpy(ro.U_DB)
    DON = torch.from_numpy(ro.DON)
    H_INIT = torch.from_numpy(ro.H_INIT)
    HC_INIT = torch.from_numpy(ro.HC_INIT)
    n_seq = T // seq_len
    idx = torch.arange(n_seq * E)
    t0 = torch.arange(0, T, seq_len).repeat_interleave(E)
    ee = torch.arange(E).repeat(n_seq)
    with torch.no_grad():
        lp, val, _ent = chunk_eval(net, idx, t0, ee, seq_len, G, X, MASK, U_RB, U_DN, U_DB,
                                  DON, H_INIT, HC_INIT, dev)
    lp_out = np.zeros((T, E))
    val_out = np.zeros((T, E))
    for c in range(n_seq * E):
        s = int(t0[c])
        e = int(ee[c])
        lp_out[s:s + seq_len, e] = lp[c].numpy()
        val_out[s:s + seq_len, e] = val[c].numpy()
    return lp_out, val_out


def eval_chunks_factored(net, ro, seq_len, low_t=None, high_t=None):
    """Wave2 Tobit: re-evaluate chunks factored (lp_rb, lp_node) via the
    production chunk_eval_factored path (which passes m_rb to the Tobit
    dist_logp_parts). Returns (lp_rb (T,E), lp_node (T,E,N)) or (None, None)
    if the trainer does not expose the factored keys (documented skip).

    low_t/high_t: optional (T,E) trust-region bound arrays (V2.2c) forwarded
    to chunk_eval_factored as LOW_T/HIGH_T tensors; None keeps legacy scalar
    [0.0, 0.45] bounds.
    """
    import torch
    from train_recurrent_ppo import chunk_eval_factored
    dev = torch.device("cpu")
    T, E = ro.T, ro.E
    G = torch.from_numpy(ro.G)
    X = torch.from_numpy(ro.X)
    MASK = torch.from_numpy(ro.MASK)
    U_RB = torch.from_numpy(ro.U_RB)
    U_DN = torch.from_numpy(ro.U_DN)
    U_DB = torch.from_numpy(ro.U_DB)
    DON = torch.from_numpy(ro.DON)
    H_INIT = torch.from_numpy(ro.H_INIT)
    HC_INIT = torch.from_numpy(ro.HC_INIT)
    n_seq = T // seq_len
    idx = torch.arange(n_seq * E)
    t0 = torch.arange(0, T, seq_len).repeat_interleave(E)
    ee = torch.arange(E).repeat(n_seq)
    _extra = {}
    if low_t is not None:
        _extra["LOW_T"] = torch.from_numpy(np.asarray(low_t, dtype=np.float32))
    if high_t is not None:
        _extra["HIGH_T"] = torch.from_numpy(np.asarray(high_t, dtype=np.float32))
    with torch.no_grad():
        fe = chunk_eval_factored(net, idx, t0, ee, seq_len, G, X, MASK, U_RB, U_DN, U_DB,
                                 DON, H_INIT, HC_INIT, dev, **_extra)
    if "lp_rb" not in fe or "lp_node" not in fe:
        return None, None
    lp_rb_out = np.zeros((T, E))
    lp_node_out = np.zeros((T, E, ro.N))
    for c in range(n_seq * E):
        s = int(t0[c])
        e = int(ee[c])
        lp_rb_out[s:s + seq_len, e] = fe["lp_rb"][c].numpy()
        lp_node_out[s:s + seq_len, e] = fe["lp_node"][c].numpy()
    return lp_rb_out, lp_node_out


def main():
    torch.manual_seed(7)
    np.random.seed(7)
    E, T, SEQ = 4, 64, 32
    net = PPONet("full").eval()
    gen = ProceduralEnvGen(n_max=24, ticks=300)
    batch = gen.generate(stage=1, n_envs=E, seed=7)
    batch["active_n"] = np.array([4, 24, 4, 24], dtype=batch["active_n"].dtype)
    env = VecEdgeEnv(n_envs=E, n_max=24, ticks=300)
    env.reset_from_episode_arrays(batch)
    ema = np.zeros((E, 5))
    prev = {"qn": env.sh_qn[:, :24].copy(), "qb": env.sh_qb[:, :24].copy(),
            "deliv": np.zeros(E), "tokens": np.zeros(E)}
    h = np.zeros((E, 32))
    ro, _ = collect_rollout(net, env, gen, 1, T, E, ema, prev, h)
    n_done = int(ro.DON.sum())
    n_chunks_with_reset = int(sum(1 for t0 in range(0, T, SEQ)
                                 for e in range(E)
                                 if ro.DON[max(0, t0 - 1):t0 + SEQ - 1, e].sum() > 0))
    lp_new, val_new = eval_chunks(net, ro, SEQ)
    valid = ro.ALIVE > 0
    max_lp = float(np.max(np.abs(lp_new - ro.OLD_LP)[valid]))
    max_val = float(np.max(np.abs(val_new - ro.VAL)[valid]))
    ratio = np.exp(lp_new[valid] - ro.OLD_LP[valid])
    approx_kl = float(np.mean(ratio - 1 - np.log(ratio)))
    clipfrac = float(np.mean(np.abs(ratio - 1) > 0.2))
    # Wave2 Tobit both-head identity (explicit): factored lp_rb and lp_node
    # re-evaluated through chunk_eval_factored must reconstruct the stored
    # combined OLD_LP and match the stored per-head OLD_LP_RB/OLD_LP_NODE.
    # This is distribution-agnostic: it pins rollout<->update consistency of
    # the Tobit lp_rb (m_rb path) and the Gaussian lp_node separately.
    lp_rb_new, lp_node_new = eval_chunks_factored(net, ro, SEQ)
    factored = {"available": lp_rb_new is not None}
    max_lp_rb = max_lp_node = max_lp_recon = None
    factored_ok = True
    if lp_rb_new is not None:
        # Combined lp == lp_rb + masked-mean-over-nodes(lp_node) (trainer
        # masked_mean semantics, applied per (t, e) row here).
        _mden = np.maximum(ro.MASK.sum(-1), 1.0)
        _recon = lp_rb_new + (lp_node_new * ro.MASK).sum(-1) / _mden
        max_lp_rb = float(np.max(np.abs(lp_rb_new - ro.OLD_LP_RB)[valid]))
        _nvalid = valid[:, :, None] & (ro.MASK > 0)
        max_lp_node = float(np.max(np.abs(lp_node_new - ro.OLD_LP_NODE)[_nvalid]))
        max_lp_recon = float(np.max(np.abs(_recon - ro.OLD_LP)[valid]))
        factored_ok = (max_lp_rb < 1e-5 and max_lp_node < 1e-5 and max_lp_recon < 1e-5)
        factored.update({"max_lp_rb_diff": max_lp_rb, "max_lp_node_diff": max_lp_node,
                         "max_lp_recon_diff": max_lp_recon,
                         "threshold": 1e-5})
    else:
        factored["note"] = "chunk_eval_factored lp_rb/lp_node keys unavailable; skipped"
    # ---- V2.1.4 decision-mask + terminal_sla/group_mc identity block ----
    # Zero-step identity for a cadence-decided rollout with antithetic pairs
    # and terminal-only reward.  Uses the trainer's actual kwarg names
    # (inspect-verified; raises if absent, never silently falls back).
    import inspect
    import train_recurrent_ppo as _T214
    E2, T2, SEQ2, TICKS2 = E, 288, SEQ, 2000
    gen2 = ProceduralEnvGen(n_max=24, ticks=TICKS2)
    batch2 = gen2.generate(stage=1, n_envs=E2, seed=11)
    batch2["active_n"] = np.array([4, 24, 4, 24], dtype=batch2["active_n"].dtype)
    env2 = VecEdgeEnv(n_envs=E2, n_max=24, ticks=TICKS2)
    env2.reset_from_episode_arrays(batch2)
    ema2 = np.zeros((E2, 5))
    prev2 = {"qn": env2.sh_qn[:, :24].copy(), "qb": env2.sh_qb[:, :24].copy(),
             "deliv": np.zeros(E2), "tokens": np.zeros(E2)}
    h2 = np.zeros((E2, 32))
    cparams = list(inspect.signature(_T214.collect_rollout).parameters)
    uparams = list(inspect.signature(_T214.update).parameters)
    rb_key = ("cadence_rb" if "cadence_rb" in cparams else
              ("decision_cadence_rb" if "decision_cadence_rb" in cparams else None))
    nd_key = ("cadence_node" if "cadence_node" in cparams else
              ("decision_cadence_node" if "decision_cadence_node" in cparams else None))
    contract_ok = bool(
        rb_key is not None and nd_key is not None
        and "antithetic_pairs" in cparams and "reward_mode" in cparams
        and "adv_mode" in uparams and "gae_lambda" in uparams and "gamma" in uparams)
    assert contract_ok, (
        "V2.1.4 trainer contract missing: "
        f"collect_rollout params={cparams}; update params={uparams}")
    collect_kw = {rb_key: 131, nd_key: 64, "antithetic_pairs": True,
                  "reward_mode": "terminal_sla"}
    ro2, _ = _T214.collect_rollout(net, env2, gen2, 1, T2, E2, ema2, prev2, h2,
                                   **collect_kw)
    assert hasattr(ro2, "DEC_RB") and hasattr(ro2, "DEC_NODE"), (
        "V2.1.4 Rollout missing DEC_RB/DEC_NODE")
    lp2, val2 = eval_chunks(net, ro2, SEQ2)
    lp_rb2, lp_node2 = eval_chunks_factored(net, ro2, SEQ2)
    assert lp_rb2 is not None and lp_node2 is not None, (
        "V2.1.4 factored lp_rb/lp_node unavailable")
    valid2 = ro2.ALIVE > 0
    dec_rb = np.asarray(ro2.DEC_RB) > 0
    dec_node = np.asarray(ro2.DEC_NODE) > 0
    mask2 = ro2.MASK > 0
    max_lp2 = float(np.max(np.abs(lp2 - ro2.OLD_LP)[valid2]))
    max_val2 = float(np.max(np.abs(val2 - ro2.VAL)[valid2]))
    max_lp_rb2 = float(np.max(np.abs(lp_rb2 - ro2.OLD_LP_RB)[valid2]))
    node_valid2 = valid2[:, :, None] & mask2
    max_lp_node2 = float(np.max(np.abs(lp_node2 - ro2.OLD_LP_NODE)[node_valid2]))
    mden2 = np.maximum(ro2.MASK.sum(-1), 1.0)
    recon2 = lp_rb2 + (lp_node2 * ro2.MASK).sum(-1) / mden2
    max_recon2 = float(np.max(np.abs(recon2 - ro2.OLD_LP)[valid2]))
    # Per-head zero-step masked KL / clipfrac (BOTH heads).
    ratio_rb2 = np.exp(lp_rb2 - ro2.OLD_LP_RB)
    m_rb2 = dec_rb & valid2
    kl_rb2 = float(np.mean((ratio_rb2 - 1 - np.log(ratio_rb2))[m_rb2]))
    cf_rb2 = float(np.mean((np.abs(ratio_rb2 - 1) > 0.2)[m_rb2]))
    ratio_node2 = np.exp(lp_node2 - ro2.OLD_LP_NODE)
    m_node2 = (dec_node & valid2)[:, :, None] & mask2
    kl_node2 = float(np.mean((ratio_node2 - 1 - np.log(ratio_node2))[m_node2]))
    cf_node2 = float(np.mean((np.abs(ratio_node2 - 1) > 0.2)[m_node2]))
    ratio_comb2 = np.exp(lp2 - ro2.OLD_LP)
    kl_comb2 = float(np.mean((ratio_comb2 - 1 - np.log(ratio_comb2))[valid2]))
    cf_comb2 = float(np.mean((np.abs(ratio_comb2 - 1) > 0.2)[valid2]))
    rb_rows = int(dec_rb.sum())
    node_rows = int(dec_node.sum())
    rb_ticks = [int(t) for t in np.flatnonzero(dec_rb.any(axis=1))]
    node_ticks = [int(t) for t in np.flatnonzero(dec_node.any(axis=1))]
    exp_rb_ticks = list(range(0, T2, 131))
    exp_node_ticks = list(range(0, T2, 64))
    dec_node_entries = int(m_node2.sum())
    dec_masks_non_trivial = bool(
        rb_rows > 0 and node_rows > 0 and rb_rows < T2 * E2 and node_rows < T2 * E2
        and rb_ticks == exp_rb_ticks and node_ticks == exp_node_ticks
        and node_rows > rb_rows and dec_node_entries > node_rows)
    u_rb_off0 = bool(np.all(ro2.U_RB[~dec_rb] == 0.0))
    u_dn_off0 = bool(np.all(ro2.U_DN[~dec_node] == 0.0))
    u_db_off0 = bool(np.all(ro2.U_DB[~dec_node] == 0.0))
    rew_nz_rows = (ro2.REW != 0.0).sum(axis=0)
    rew_terminal_only = bool(np.all(rew_nz_rows <= 1) and np.all(rew_nz_rows >= 1))
    v214_ok = bool(
        max_lp2 == 0.0 and max_lp_rb2 == 0.0 and max_lp_node2 == 0.0
        and kl_rb2 == 0.0 and kl_node2 == 0.0
        and cf_rb2 == 0.0 and cf_node2 == 0.0
        and kl_comb2 == 0.0 and cf_comb2 == 0.0
        and max_recon2 < 1e-5 and max_val2 < 1e-5
        and dec_masks_non_trivial and u_rb_off0 and u_dn_off0 and u_db_off0
        and rew_terminal_only)
    v214 = {
        "available": True,
        "contract": {
            "collect_rollout_params": cparams,
            "update_params": uparams,
            "collect_kwargs": {k: v for k, v in collect_kw.items()},
            "update_adv_mode_supported": "adv_mode" in uparams,
            "update_gae_lambda_supported": "gae_lambda" in uparams,
            "update_gamma_supported": "gamma" in uparams,
            "requested": {"decision_cadence_rb": 131, "decision_cadence_node": 64,
                          "antithetic_pairs": True, "reward_mode": "terminal_sla",
                          "adv_mode": "group_mc",
                          "adv_mode_runtime_note": ("adv_mode is an update() kwarg; the "
                                                    "runner calls update(..., adv_mode='group_mc'); "
                                                    "zero-step chunk re-eval is pre-update")},
        },
        "E": E2, "T": T2, "seq_len": SEQ2, "ticks": TICKS2,
        "reward_mode": "terminal_sla", "antithetic_pairs": True,
        "dec_rb_rows": rb_rows, "dec_node_rows": node_rows,
        "dec_rb_rows_expected": len(exp_rb_ticks) * E2,
        "dec_node_rows_expected": len(exp_node_ticks) * E2,
        "dec_rb_ticks": rb_ticks, "dec_node_ticks": node_ticks,
        "dec_rb_ticks_expected": exp_rb_ticks,
        "dec_node_ticks_expected": exp_node_ticks,
        "dec_node_entries": dec_node_entries,
        "dec_masks_active_non_trivial": dec_masks_non_trivial,
        "u_rb_zero_off_decision": u_rb_off0,
        "u_dn_zero_off_decision": u_dn_off0,
        "u_db_zero_off_decision": u_db_off0,
        "rew_nonzero_rows_per_env": [int(v) for v in rew_nz_rows],
        "rew_terminal_only": rew_terminal_only,
        "max_logp_diff": max_lp2,
        "max_logp_diff_rb_head": max_lp_rb2,
        "max_logp_diff_node_head": max_lp_node2,
        "max_value_diff": max_val2,
        "zero_step_kl_rb": kl_rb2, "zero_step_kl_node": kl_node2,
        "zero_step_clipfrac_rb": cf_rb2, "zero_step_clipfrac_node": cf_node2,
        "zero_step_kl_combined": kl_comb2,
        "zero_step_clipfrac_combined": cf_comb2,
        "factored_recon_max_diff": max_recon2,
        "thresholds": {"max_logp_diff_exact": 0.0, "zero_step_kl_exact": 0.0,
                       "zero_step_clipfrac_exact": 0.0, "recon": 1e-5, "value": 1e-5},
        "status": "PASS" if v214_ok else "FAIL",
    }
    # ---- V2.2 Multi-Episode GRPO block: padded mixed-N + grouped_mc_floored ----
    # E=4 mixed padded batch: envs 0/1 active_n=6 padded to N_pad=32 (mask zeros),
    # env2 active_n=16, env3 active_n=32 (full).  Decision cadence 16/8,
    # terminal_sla, group_size=2 (groups [0,1] and [2,3]), sigma_floor=0.5.
    import math as _math3
    E3, T3, SEQ3, TICKS3 = 4, 128, 32, 640
    gen3 = ProceduralEnvGen(n_max=32, ticks=TICKS3)
    batch3 = gen3.generate(stage=1, n_envs=E3, seed=23, real_frac=1e-9)
    batch3["active_n"] = np.array([6, 6, 16, 32], dtype=batch3["active_n"].dtype)
    batch3["condB"] = np.array([0, 0, 1, 1], dtype=batch3["condB"].dtype)
    env3 = VecEdgeEnv(n_envs=E3, n_max=32, ticks=TICKS3)
    env3.reset_from_episode_arrays(batch3)
    ema3 = np.zeros((E3, 5))
    prev3 = {"qn": env3.sh_qn[:, :32].copy(), "qb": env3.sh_qb[:, :32].copy(),
             "deliv": np.zeros(E3), "tokens": np.zeros(E3)}
    h3 = np.zeros((E3, 32))
    cparams3 = list(inspect.signature(_T214.collect_rollout).parameters)
    uparams3 = list(inspect.signature(_T214.update).parameters)
    assert all(k in cparams3 for k in ("cadence_rb", "cadence_node",
                                       "antithetic_pairs", "reward_mode")), cparams3
    assert all(k in uparams3 for k in ("adv_mode", "gae_lambda", "gamma", "group_size",
                                       "sigma_floor", "group_adv_clip")), uparams3
    assert hasattr(_T214, "_grouped_return_adv"), "trainer missing _grouped_return_adv"
    ro3, _h3 = _T214.collect_rollout(
        net, env3, None, 2, T3, E3, ema3, prev3, h3,
        cadence_rb=16, cadence_node=8, antithetic_pairs=False, reward_mode="terminal_sla")
    lp3, val3 = eval_chunks(net, ro3, SEQ3)
    lp_rb3, lp_node3 = eval_chunks_factored(net, ro3, SEQ3)
    assert lp_rb3 is not None and lp_node3 is not None
    valid3 = np.asarray(ro3.ALIVE) > 0
    dec_rb3 = np.asarray(ro3.DEC_RB) > 0
    dec_node3 = np.asarray(ro3.DEC_NODE) > 0
    mask3 = np.asarray(ro3.MASK) > 0
    m_rb3 = dec_rb3 & valid3
    m_node3 = (dec_node3 & valid3)[:, :, None] & mask3
    max_lp_rb3 = float(np.max(np.abs(lp_rb3 - ro3.OLD_LP_RB)[m_rb3]))
    max_lp_node3 = float(np.max(np.abs(lp_node3 - ro3.OLD_LP_NODE)[m_node3]))
    max_lp_comb3 = float(np.max(np.abs(lp3 - ro3.OLD_LP)[valid3]))
    mden3 = np.maximum(np.asarray(ro3.MASK).sum(-1), 1.0)
    recon3 = lp_rb3 + (lp_node3 * ro3.MASK).sum(-1) / mden3
    max_recon3 = float(np.max(np.abs(recon3 - ro3.OLD_LP)[valid3]))
    ratio_rb3 = np.exp(lp_rb3 - ro3.OLD_LP_RB)
    kl_rb3 = float(np.mean((ratio_rb3 - 1.0 - np.log(ratio_rb3))[m_rb3]))
    cf_rb3 = float(np.mean((np.abs(ratio_rb3 - 1.0) > 0.2)[m_rb3]))
    ratio_node3 = np.exp(lp_node3 - ro3.OLD_LP_NODE)
    kl_node3 = float(np.mean((ratio_node3 - 1.0 - np.log(ratio_node3))[m_node3]))
    cf_node3 = float(np.mean((np.abs(ratio_node3 - 1.0) > 0.2)[m_node3]))
    ratio_comb3 = np.exp(lp3 - ro3.OLD_LP)
    kl_comb3 = float(np.mean((ratio_comb3 - 1.0 - np.log(ratio_comb3))[valid3]))
    cf_comb3 = float(np.mean((np.abs(ratio_comb3 - 1.0) > 0.2)[valid3]))
    # decision masks
    dec_rb_ticks3 = [int(t) for t in np.flatnonzero(dec_rb3.any(axis=1))]
    dec_node_ticks3 = [int(t) for t in np.flatnonzero(dec_node3.any(axis=1))]
    exp_rb3 = list(range(0, T3, 16))
    exp_node3 = list(range(0, T3, 8))
    dec_rb_rows3 = int(dec_rb3.sum())
    dec_node_rows3 = int(dec_node3.sum())
    dec_node_entries3 = int(m_node3.sum())
    exp_rb_rows3 = len(exp_rb3) * E3
    exp_node_rows3 = len(exp_node3) * E3
    exp_node_entries3 = len(exp_node3) * int(batch3["active_n"].sum())
    dec_masks3_ok = bool(
        dec_rb_ticks3 == exp_rb3 and dec_node_ticks3 == exp_node3
        and dec_rb_rows3 == exp_rb_rows3 and dec_node_rows3 == exp_node_rows3
        and dec_node_entries3 == exp_node_entries3
        and dec_rb_rows3 < T3 * E3 and dec_node_rows3 < T3 * E3)
    u_off0_rb3 = bool(np.all(ro3.U_RB[~dec_rb3] == 0.0))
    u_off0_node3 = bool(np.all(ro3.U_DN[~dec_node3] == 0.0)
                        and np.all(ro3.U_DB[~dec_node3] == 0.0))
    # padded node rows: mask exact zeros / active counts 6,6,16,32
    row_active3 = [int(ro3.MASK[0, e].sum()) for e in range(E3)]
    mask_pad_ok3 = bool(
        row_active3 == [6, 6, 16, 32]
        and np.all(ro3.MASK[:, 0, 6:] == 0) and np.all(ro3.MASK[:, 1, 6:] == 0)
        and np.all(ro3.MASK[:, 2, 16:] == 0) and np.all(ro3.MASK[:, 3] == 1))
    # padded rows contribute zero to the combined masked log-prob: arbitrary
    # values on padded node rows must not change masked_mean(lp_node).
    lp_node_fake3 = lp_node3.copy()
    lp_node_fake3[~mask3] = 1e6
    recon_fake3 = lp_rb3 + (lp_node_fake3 * ro3.MASK).sum(-1) / mden3
    padded_zero_contrib3 = bool(float(np.max(np.abs(recon_fake3 - recon3))) == 0.0)
    active_cnt3 = mask3.sum(-1)  # 60 per (t,e)
    lp_comb_manual3 = lp_rb3 + (lp_node3 * mask3).sum(-1) / active_cnt3
    max_comb_manual_diff3 = float(np.max(np.abs(lp_comb_manual3 - ro3.OLD_LP)[valid3]))
    # terminal_sla: one non-zero REW row per env at first done tick; G_e == -SLA
    rew_nz_rows3 = (ro3.REW != 0.0).sum(axis=0)
    rew_terminal_only3 = bool(np.all(rew_nz_rows3 == 1))
    G_e3 = (ro3.REW.astype(np.float64) * valid3.astype(np.float64)).sum(axis=0)
    sla_final3 = np.array([float(env3._ub.metrics(e)["slaV3"]) for e in range(E3)])
    G_vs_sla_max3 = float(np.max(np.abs(G_e3 + sla_final3)))
    # grouped_mc_floored advantages: exact within-group formula, no cross mixing
    reg0_3 = np.asarray(ro3.REG[0], dtype=np.int64)
    a_e3, grp_stats3 = _T214._grouped_return_adv(
        G_e3, reg0_3, group_size=2, sigma_floor=0.5, group_adv_clip=3.0)
    a_exp3 = np.zeros(E3, dtype=np.float64)
    for _k3 in range(2):
        _g3 = G_e3[2 * _k3:2 * _k3 + 2]
        _m3 = float(_g3.mean())
        _v3 = float(np.mean((_g3 - _m3) ** 2))
        _den3 = _math3.sqrt(_v3 + 0.5 ** 2)
        a_exp3[2 * _k3:2 * _k3 + 2] = np.clip((_g3 - _m3) / _den3, -3.0, 3.0)
    max_adv_diff3 = float(np.max(np.abs(a_e3 - a_exp3)))
    group_means3 = [float(a_e3[0:2].mean()), float(a_e3[2:4].mean())]
    max_group_mean_abs3 = max(abs(x) for x in group_means3)
    G_pert_b3 = G_e3.copy()
    G_pert_b3[2:4] += 100.0
    a_pert_b3, _ = _T214._grouped_return_adv(
        G_pert_b3, reg0_3, group_size=2, sigma_floor=0.5, group_adv_clip=3.0)
    G_pert_a3 = G_e3.copy()
    G_pert_a3[0:2] -= 57.0
    a_pert_a3, _ = _T214._grouped_return_adv(
        G_pert_a3, reg0_3, group_size=2, sigma_floor=0.5, group_adv_clip=3.0)
    no_cross_group3 = bool(np.array_equal(a_pert_b3[:2], a_e3[:2])
                           and np.array_equal(a_pert_a3[2:], a_e3[2:]))
    a_flat3, st_flat3 = _T214._grouped_return_adv(
        np.array([5.0, 5.0, 1.0, 1.0]), np.array([0, 0, 1, 1]),
        group_size=2, sigma_floor=0.5, group_adv_clip=3.0)
    zero_var_floor_ok3 = bool(np.all(a_flat3 == 0.0) and np.all(np.isfinite(a_flat3))
                              and float(st_flat3["frac_group_std_lt_floor"]) == 1.0
                              and float(st_flat3["n_groups"]) == 2.0)
    # exercise the real update() path with grouped_mc_floored on this padded batch
    critic_ids3 = {id(p) for _n3, p in net.named_parameters()
                   if _n3.startswith("actor.critic")}
    _T214.ACTOR_PARAMS = [p for p in net.parameters()
                          if id(p) not in critic_ids3 and p.requires_grad]
    _T214.CRITIC_PARAMS = [p for p in net.parameters() if id(p) in critic_ids3]
    opt3 = torch.optim.Adam([{"params": _T214.ACTOR_PARAMS, "lr": 1e-3},
                             {"params": _T214.CRITIC_PARAMS, "lr": 2e-3}], eps=1e-5)
    pop3 = _T214.PopArt()
    st3 = _T214.update(net, opt3, pop3, ro3, SEQ3, 0.0005, 0.0, device="cpu",
                       gae_lambda=1.0, gamma=1.0, adv_mode="grouped_mc_floored",
                       group_size=2, sigma_floor=0.5, group_adv_clip=3.0)
    _grp_keys3 = ("group_std_mean_A", "group_std_mean_B", "frac_group_std_lt_floor",
                  "group_mean_adv_abs", "n_groups", "group_std_min", "group_std_max",
                  "group_adv_abs_max")
    stats_compare3, stats_match3 = {}, True
    for _k3 in _grp_keys3:
        _got3, _exp3 = st3.get(_k3), grp_stats3.get(_k3)
        stats_compare3[_k3] = {"update": _got3, "helper": _exp3}
        if _got3 is None or _exp3 is None or abs(float(_got3) - float(_exp3)) > 1e-9:
            stats_match3 = False
    finite_update3 = bool(all(_math3.isfinite(float(v)) for v in st3.values()))
    v22_ok = bool(
        max_lp_rb3 == 0.0 and max_lp_node3 == 0.0 and kl_rb3 == 0.0 and kl_node3 == 0.0
        and cf_rb3 == 0.0 and cf_node3 == 0.0
        and kl_comb3 == 0.0 and cf_comb3 == 0.0
        and max_lp_comb3 == 0.0 and max_recon3 < 1e-5
        and dec_masks3_ok and u_off0_rb3 and u_off0_node3 and mask_pad_ok3
        and padded_zero_contrib3 and max_comb_manual_diff3 < 1e-5
        and rew_terminal_only3 and G_vs_sla_max3 < 5e-2
        and max_adv_diff3 < 1e-12 and max_group_mean_abs3 < 1e-12
        and no_cross_group3 and zero_var_floor_ok3
        and stats_match3 and finite_update3)
    v22 = {
        "available": True,
        "E": E3, "T": T3, "seq_len": SEQ3, "ticks": TICKS3,
        "active_n": [6, 6, 16, 32], "N_pad": 32,
        "padded_spec": ("envs 0/1 active_n=6 padded to N_pad=32 with mask zeros; "
                        "env2 active_n=16; env3 active_n=32 active"),
        "cadence_rb": 16, "cadence_node": 8,
        "reward_mode": "terminal_sla",
        "adv_mode": "grouped_mc_floored", "group_size": 2,
        "sigma_floor": 0.5, "group_adv_clip": 3.0,
        "max_logp_diff_rb": max_lp_rb3, "max_logp_diff_node": max_lp_node3,
        "max_logp_diff_combined": max_lp_comb3,
        "zero_step_kl_rb": kl_rb3, "zero_step_kl_node": kl_node3,
        "zero_step_kl_combined": kl_comb3,
        "zero_step_clipfrac_rb": cf_rb3, "zero_step_clipfrac_node": cf_node3,
        "zero_step_clipfrac_combined": cf_comb3,
        "factored_recon_max_diff": max_recon3,
        "dec_rb_rows": dec_rb_rows3, "dec_rb_rows_expected": exp_rb_rows3,
        "dec_node_rows": dec_node_rows3, "dec_node_rows_expected": exp_node_rows3,
        "dec_node_entries": dec_node_entries3,
        "dec_node_entries_expected": exp_node_entries3,
        "dec_rb_ticks": dec_rb_ticks3, "dec_node_ticks": dec_node_ticks3,
        "dec_masks_ok": dec_masks3_ok,
        "u_rb_zero_off_decision": u_off0_rb3,
        "u_node_zero_off_decision": u_off0_node3,
        "mask_row_active_nodes": row_active3,
        "mask_padded_zero_ok": mask_pad_ok3,
        "padded_rows_zero_contribution": padded_zero_contrib3,
        "max_combined_manual_diff": max_comb_manual_diff3,
        "rew_nonzero_rows_per_env": [int(v) for v in rew_nz_rows3],
        "rew_terminal_only": rew_terminal_only3,
        "G_e_per_env": [float(v) for v in G_e3],
        "sla_final_per_env": [float(v) for v in sla_final3],
        "G_e_vs_minus_sla_max_abs": G_vs_sla_max3,
        "reg0_per_env": [int(v) for v in reg0_3],
        "assigned_adv_per_env": [float(v) for v in a_e3],
        "assigned_adv_expected": [float(v) for v in a_exp3],
        "max_adv_formula_diff": max_adv_diff3,
        "group_means": group_means3, "max_abs_group_mean": max_group_mean_abs3,
        "no_cross_group_mixing": no_cross_group3,
        "zero_var_floor_keeps_zero_adv": zero_var_floor_ok3,
        "update_group_stats_match_helper": stats_match3,
        "update_group_stats_compare": stats_compare3,
        "update_finite": finite_update3,
        "update_n_steps": int(round(float(st3.get("n_steps", 0.0)))),
        "status": "PASS" if v22_ok else "FAIL",
    }
    # ---- V2.2b deadband block (grouped_mc_floored w_k deadband weighting) ----
    # deadband=0.0 must reproduce the legacy V2.2 formula exactly; deadband=0.08
    # down-weights near-flat groups linearly by w_k=min(1, std_k/0.08) and leaves
    # groups with std_k >= 0.08 unchanged (w_k == 1).
    gsig4 = inspect.signature(_T214._grouped_return_adv)
    usig4 = inspect.signature(_T214.update)
    deadband_supported = bool("deadband" in gsig4.parameters
                              and "deadband" in usig4.parameters)
    assert deadband_supported, (
        f"trainer missing deadband kwarg: _grouped_return_adv{gsig4} update{usig4}")
    DB4 = 0.08
    a_db0_3, st_db0_3 = _T214._grouped_return_adv(
        G_e3, reg0_3, group_size=2, sigma_floor=0.5, group_adv_clip=3.0, deadband=0.0)
    a_default3, st_default3 = _T214._grouped_return_adv(
        G_e3, reg0_3, group_size=2, sigma_floor=0.5, group_adv_clip=3.0)
    default_equals_legacy3 = bool(
        np.array_equal(a_default3, a_db0_3)
        and np.array_equal(a_default3, a_exp3)
        and float(st_default3["w_mean_A"]) == 1.0
        and float(st_default3["w_mean_B"]) == 1.0
        and abs(float(st_default3["group_mean_adv_abs"])
                - float(st_db0_3["group_mean_adv_abs"])) == 0.0)
    a_db3, st_db3 = _T214._grouped_return_adv(
        G_e3, reg0_3, group_size=2, sigma_floor=0.5, group_adv_clip=3.0, deadband=DB4)
    a_exp_db3 = np.zeros(E3, dtype=np.float64)
    w_exp_db3 = []
    for _k4 in range(2):
        _g4 = G_e3[2 * _k4:2 * _k4 + 2]
        _m4 = float(_g4.mean())
        _v4 = float(np.mean((_g4 - _m4) ** 2))
        _sd4 = _math3.sqrt(_v4)
        _w4 = min(1.0, _sd4 / DB4) if DB4 > 0 else 1.0
        w_exp_db3.append(_w4)
        a_exp_db3[2 * _k4:2 * _k4 + 2] = _w4 * np.clip(
            (_g4 - _m4) / _math3.sqrt(_v4 + 0.5 ** 2), -3.0, 3.0)
    max_adv_db_diff3 = float(np.max(np.abs(a_db3 - a_exp_db3)))
    w_mean_match3 = bool(
        abs(float(st_db3["w_mean_A"]) - w_exp_db3[0]) < 1e-12
        and abs(float(st_db3["w_mean_B"]) - w_exp_db3[1]) < 1e-12)
    # explicit group cases: A group near-flat (std 0.005 < deadband -> w=0.0625),
    # B group non-flat (std 4.0 >= deadband -> w=1.0, identical to deadband=0).
    G_tiny4 = np.array([5.0, 5.01, 10.0, 2.0])
    reg_tiny4 = np.array([0, 0, 1, 1], dtype=np.int64)
    a_tiny_db4, st_tiny_db4 = _T214._grouped_return_adv(
        G_tiny4, reg_tiny4, group_size=2, sigma_floor=0.5, group_adv_clip=3.0,
        deadband=DB4)
    a_tiny_0_4, st_tiny_0_4 = _T214._grouped_return_adv(
        G_tiny4, reg_tiny4, group_size=2, sigma_floor=0.5, group_adv_clip=3.0,
        deadband=0.0)
    _stdA4 = float(np.std(G_tiny4[:2]))
    _wA4 = min(1.0, _stdA4 / DB4)
    flat_group_damped4 = bool(
        0.0 < _wA4 < 1.0
        and float(st_tiny_db4["w_mean_A"]) == _wA4
        and float(st_tiny_db4["w_mean_B"]) == 1.0
        and abs(float(st_tiny_db4["frac_below_floor_A"]) - 1.0) == 0.0
        and abs(float(st_tiny_db4["frac_below_floor_B"]) - 0.0) == 0.0
        and np.max(np.abs(a_tiny_db4[:2] - _wA4 * a_tiny_0_4[:2])) < 1e-12
        and np.max(np.abs(a_tiny_db4[:2])) < np.max(np.abs(a_tiny_0_4[:2]))
        and np.array_equal(a_tiny_db4[2:], a_tiny_0_4[2:]))
    a_flat_exact4, st_flat_exact4 = _T214._grouped_return_adv(
        np.array([5.0, 5.0, 1.0, 1.0]), np.array([0, 0, 1, 1]),
        group_size=2, sigma_floor=0.5, group_adv_clip=3.0, deadband=DB4)
    flat_exact_ok4 = bool(np.all(a_flat_exact4 == 0.0)
                          and np.all(np.isfinite(a_flat_exact4))
                          and float(st_flat_exact4["w_mean_A"]) == 0.0
                          and float(st_flat_exact4["w_mean_B"]) == 0.0)
    # exercise the real update() path with deadband=0.08 on the padded batch
    opt4 = torch.optim.Adam([{"params": _T214.ACTOR_PARAMS, "lr": 1e-3},
                             {"params": _T214.CRITIC_PARAMS, "lr": 2e-3}], eps=1e-5)
    pop4 = _T214.PopArt()
    st4 = _T214.update(net, opt4, pop4, ro3, SEQ3, 0.0005, 0.0, device="cpu",
                       gae_lambda=1.0, gamma=1.0, adv_mode="grouped_mc_floored",
                       group_size=2, sigma_floor=0.5, group_adv_clip=3.0,
                       deadband=DB4)
    _grp_keys4 = _grp_keys3 + ("w_mean_A", "w_mean_B", "frac_below_floor_A",
                               "frac_below_floor_B", "group_std_A", "group_std_B")
    stats_compare4, stats_match4 = {}, True
    for _k4 in _grp_keys4:
        _got4, _exp4 = st4.get(_k4), st_db3.get(_k4)
        stats_compare4[_k4] = {"update": _got4, "helper": _exp4}
        if _got4 is None or _exp4 is None or abs(float(_got4) - float(_exp4)) > 1e-9:
            stats_match4 = False
    finite_update4 = bool(all(_math3.isfinite(float(v)) for v in st4.values()))
    v22b_ok = bool(
        default_equals_legacy3 and max_adv_db_diff3 < 1e-12 and w_mean_match3
        and flat_group_damped4 and flat_exact_ok4 and stats_match4 and finite_update4)
    v22b = {
        "available": True,
        "deadband_supported": deadband_supported,
        "deadband": DB4, "sigma_floor": 0.5, "group_size": 2,
        "helper_signature": str(gsig4),
        "update_signature_params": list(usig4.parameters),
        "default_equals_legacy_deadband0": default_equals_legacy3,
        "max_adv_diff_vs_deadband_formula": max_adv_db_diff3,
        "w_mean_match": w_mean_match3,
        "w_mean_A_B_deadband": [float(st_db3["w_mean_A"]), float(st_db3["w_mean_B"])],
        "flat_group_damped": flat_group_damped4,
        "tiny_group_std_A": float(_stdA4), "tiny_group_w_A": float(_wA4),
        "tiny_group_adv_deadband": [float(v) for v in a_tiny_db4],
        "tiny_group_adv_deadband0": [float(v) for v in a_tiny_0_4],
        "flat_exact_zero_adv": flat_exact_ok4,
        "update_group_stats_match_helper_deadband": stats_match4,
        "update_group_stats_compare_deadband": stats_compare4,
        "update_finite_deadband": finite_update4,
        "update_n_steps_deadband": int(round(float(st4.get("n_steps", 0.0)))),
        "status": "PASS" if v22b_ok else "FAIL",
    }
    # ---- V2.2c trust-region finite-buffer block --------------------------
    # Real rollout + update with rb_trust_region=True, M_rb=M_node=64, mixed
    # N=6/N=32 padded batch and b_cap mix (env0/2 CondA b_cap=0; env1/3 CondB
    # b_cap>0).  Checks: stored LOW_T/HIGH_T equal the bounds formula; RB_EXEC
    # inside bounds; rollout OLD_LP_RB equals the chunk_eval_factored
    # recomputation under the same stored bounds (zero-step KL/clipfrac == 0);
    # legacy trust-OFF rollout keeps LOW_T=0/HIGH_T=0.45 and scalar identity;
    # update() reads ro.LOW_T/HIGH_T with rb_bias_l2/rb_bias_clamp (finite,
    # bias clamped); default signatures stay backward compatible.
    E4, T4, SEQ4, TICKS4 = 4, 128, 32, 640
    cparams5 = list(inspect.signature(_T214.collect_rollout).parameters)
    uparams5 = list(inspect.signature(_T214.update).parameters)
    fparams5 = list(inspect.signature(_T214.chunk_eval_factored).parameters)
    sig5_c = inspect.signature(_T214.collect_rollout)
    sig5_u = inspect.signature(_T214.update)
    miss5 = [k for k in ("rb_trust_region",) if k not in cparams5]
    miss5 += [f"update.{k}" for k in ("rb_bias_l2", "rb_bias_clamp") if k not in uparams5]
    miss5 += [f"chunk_eval_factored.{k}" for k in ("LOW_T", "HIGH_T")
              if k not in fparams5]
    if not hasattr(_T214, "_trust_region_bounds"):
        miss5.append("_trust_region_bounds")
    assert not miss5, ("V2.2c trainer contract missing: " + ", ".join(miss5))
    defaults_ok5 = bool(
        sig5_c.parameters["rb_trust_region"].default is False
        and float(sig5_u.parameters["rb_bias_l2"].default) == 0.0
        and sig5_u.parameters["rb_bias_clamp"].default is None
        and float(sig5_u.parameters["deadband"].default) == 0.0
        and int(sig5_u.parameters["group_size"].default) == 1
        and int(sig5_c.parameters["cadence_rb"].default) == 1
        and int(sig5_c.parameters["cadence_node"].default) == 1
        and sig5_c.parameters["antithetic_pairs"].default is False
        and sig5_c.parameters["reward_mode"].default == "dense")
    gen5 = ProceduralEnvGen(n_max=32, ticks=TICKS4)
    batch5 = gen5.generate(stage=1, n_envs=E4, seed=29, real_frac=1e-9)
    batch5["active_n"] = np.array([6, 32, 6, 32], dtype=batch5["active_n"].dtype)
    batch5["condB"] = np.array([0, 1, 0, 1], dtype=batch5["condB"].dtype)
    batch5["b_cap"] = np.array([0, 1800, 0, 2200], dtype=batch5["b_cap"].dtype)
    batch5["delay_ticks"] = np.array([0, 3, 0, 2], dtype=batch5["delay_ticks"].dtype)
    batch5["loss_pct"] = np.array([0, 2, 0, 1], dtype=batch5["loss_pct"].dtype)
    env5 = VecEdgeEnv(n_envs=E4, n_max=32, ticks=TICKS4)
    env5.reset_from_episode_arrays(batch5)
    ema5 = np.zeros((E4, 5))
    prev5 = {"qn": env5.sh_qn[:, :32].copy(), "qb": env5.sh_qb[:, :32].copy(),
             "deliv": np.zeros(E4), "tokens": np.zeros(E4)}
    h5 = np.zeros((E4, 32))
    ro5, _h5 = _T214.collect_rollout(
        net, env5, None, 2, T4, E4, ema5, prev5, h5,
        cadence_rb=64, cadence_node=64, antithetic_pairs=False,
        reward_mode="terminal_sla", rb_trust_region=True)
    valid5 = np.asarray(ro5.ALIVE) > 0
    dec_rb5 = np.asarray(ro5.DEC_RB) > 0
    dec_node5 = np.asarray(ro5.DEC_NODE) > 0
    mask5 = np.asarray(ro5.MASK) > 0
    m_rb5 = dec_rb5 & valid5
    m_node5 = (dec_node5 & valid5)[:, :, None] & mask5
    bcap5_list = [int(v) for v in ro5.B_CAP]
    bcap_mix_ok5 = bool(bcap5_list == [0, 1800, 0, 2200])
    # (ii) stored LOW_T/HIGH_T equal the bounds formula; RB_EXEC in bounds
    rbb32 = np.asarray(ro5.RB_BASE, dtype=np.float32)
    fin5 = (np.asarray(ro5.B_CAP) > 0)[None, :]
    low_exp5 = np.where(fin5, np.float32(0.65) * rbb32,
                        np.float32(0.0)).astype(np.float32)
    high_exp5 = np.where(
        fin5, np.minimum(np.float32(0.45), rbb32 + np.float32(0.10)),
        np.float32(0.45)).astype(np.float32)
    low_t5 = np.asarray(ro5.LOW_T, dtype=np.float32)
    high_t5 = np.asarray(ro5.HIGH_T, dtype=np.float32)
    bounds_low_diff5 = float(np.max(np.abs(low_t5 - low_exp5)))
    bounds_high_diff5 = float(np.max(np.abs(high_t5 - high_exp5)))
    bounds_match5 = bool(bounds_low_diff5 < 1e-6 and bounds_high_diff5 < 1e-6)
    bcap0_bounds_ok5 = bool(
        np.all(low_t5[:, [0, 2]] == 0.0)
        and np.all(high_t5[:, [0, 2]] == np.float32(0.45))
        and np.all(low_t5[:, [1, 3]] >= 0.0)
        and np.all(high_t5[:, [1, 3]] <= np.float32(0.45))
        and bool(np.any(low_t5[:, [1, 3]] > 0.0))
        and bool(np.any(high_t5[:, [1, 3]] < np.float32(0.45))))
    rbe5 = np.asarray(ro5.RB_EXEC, dtype=np.float32)
    viol_lo5 = float(np.max(low_t5 - rbe5))
    viol_hi5 = float(np.max(rbe5 - high_t5))
    rb_exec_in_bounds5 = bool(viol_lo5 <= 1e-6 and viol_hi5 <= 1e-6)
    # (i) zero-step identity under IDENTICAL stored LOW_T/HIGH_T
    lp_rb5, lp_node5 = eval_chunks_factored(
        net, ro5, SEQ4, low_t=ro5.LOW_T, high_t=ro5.HIGH_T)
    max_lp_rb5 = float(np.max(np.abs(lp_rb5 - ro5.OLD_LP_RB)[valid5]))
    max_lp_node5 = float(np.max(np.abs(lp_node5 - ro5.OLD_LP_NODE)[m_node5]))
    mden5 = np.maximum(np.asarray(ro5.MASK).sum(-1), 1.0)
    recon5 = lp_rb5 + (lp_node5 * ro5.MASK).sum(-1) / mden5
    max_recon5 = float(np.max(np.abs(recon5 - ro5.OLD_LP)[valid5]))
    ratio_rb5 = np.exp(lp_rb5 - ro5.OLD_LP_RB)
    kl_rb5 = float(np.mean((ratio_rb5 - 1.0 - np.log(ratio_rb5))[m_rb5]))
    cf_rb5 = float(np.mean((np.abs(ratio_rb5 - 1.0) > 0.2)[m_rb5]))
    ratio_node5 = np.exp(lp_node5 - ro5.OLD_LP_NODE)
    kl_node5 = float(np.mean((ratio_node5 - 1.0 - np.log(ratio_node5))[m_node5]))
    cf_node5 = float(np.mean((np.abs(ratio_node5 - 1.0) > 0.2)[m_node5]))
    identity5_ok = bool(
        max_lp_rb5 < 1e-6 and kl_rb5 < 1e-9 and cf_rb5 == 0.0
        and max_lp_node5 < 1e-6 and kl_node5 < 1e-9 and cf_node5 == 0.0
        and max_recon5 < 1e-5)
    # (iv) legacy trust-OFF rollout keeps LOW_T=0 / HIGH_T=0.45 + scalar identity
    env5b = VecEdgeEnv(n_envs=E4, n_max=32, ticks=TICKS4)
    env5b.reset_from_episode_arrays(batch5)
    ema5b = np.zeros((E4, 5))
    prev5b = {"qn": env5b.sh_qn[:, :32].copy(), "qb": env5b.sh_qb[:, :32].copy(),
              "deliv": np.zeros(E4), "tokens": np.zeros(E4)}
    h5b = np.zeros((E4, 32))
    ro5_off, _h5b = _T214.collect_rollout(
        net, env5b, None, 2, T4, E4, ema5b, prev5b, h5b,
        cadence_rb=64, cadence_node=64, antithetic_pairs=False,
        reward_mode="terminal_sla")
    low_off_ok = bool(np.all(np.asarray(ro5_off.LOW_T) == 0.0)
                      and np.allclose(np.asarray(ro5_off.HIGH_T), 0.45, atol=0.0)
                      and bool(np.all(np.asarray(ro5_off.RB_EXEC) >= 0.0))
                      and bool(np.all(np.asarray(ro5_off.RB_EXEC) <= 0.45)))
    lp_rb5o, lp_node5o = eval_chunks_factored(net, ro5_off, SEQ4)
    valid5o = np.asarray(ro5_off.ALIVE) > 0
    max_lp_rb5o = float(np.max(np.abs(lp_rb5o - ro5_off.OLD_LP_RB)[valid5o]))
    kl_rb5o = float(np.mean((np.exp(lp_rb5o - ro5_off.OLD_LP_RB) - 1.0
                             - np.log(np.exp(lp_rb5o - ro5_off.OLD_LP_RB)))[valid5o]))
    legacy_ok5 = bool(low_off_ok and max_lp_rb5o < 1e-6 and kl_rb5o < 1e-9)
    # (iii) update() on a copy of net with rb_bias_l2=0.01 / rb_bias_clamp=0.05
    net5 = PPONet("full")
    net5.load_state_dict(net.state_dict())
    bias_before5 = float(net5.actor.head_rb.bias.detach().cpu().reshape(-1)[0])
    crit_ids5 = {id(p) for _n5, p in net5.named_parameters()
                 if _n5.startswith("actor.critic")}
    _T214.ACTOR_PARAMS = [p for p in net5.parameters()
                          if id(p) not in crit_ids5 and p.requires_grad]
    _T214.CRITIC_PARAMS = [p for p in net5.parameters() if id(p) in crit_ids5]
    opt5 = torch.optim.Adam([{"params": _T214.ACTOR_PARAMS, "lr": 1e-3},
                             {"params": _T214.CRITIC_PARAMS, "lr": 2e-3}], eps=1e-5)
    pop5 = _T214.PopArt()
    st5 = _T214.update(net5, opt5, pop5, ro5, SEQ4, 0.0005, 0.0, device="cpu",
                       gae_lambda=1.0, gamma=1.0, adv_mode="grouped_mc_floored",
                       group_size=2, sigma_floor=0.5, group_adv_clip=3.0,
                       deadband=0.08, rb_bias_l2=0.01, rb_bias_clamp=0.05)
    update5_finite = bool(all(_math3.isfinite(float(v)) for v in st5.values()))
    ev5_finite = bool(_math3.isfinite(float(st5.get("ev_A", float("nan"))))
                      and _math3.isfinite(float(st5.get("ev_B", float("nan")))))
    bias5 = net5.actor.head_rb.bias.detach().cpu().reshape(-1).numpy()
    bias_after5 = float(bias5[0])
    bias_after5_max_abs = float(np.max(np.abs(bias5)))
    bias5_clamped = bool(bias_after5_max_abs <= 0.05 + 1e-6)
    params5_finite = bool(all(bool(torch.isfinite(p).all())
                              for p in net5.parameters()))
    v22c_tr_ok = bool(
        defaults_ok5 and bcap_mix_ok5 and bounds_match5 and bcap0_bounds_ok5
        and rb_exec_in_bounds5 and identity5_ok and legacy_ok5
        and update5_finite and ev5_finite and bias5_clamped and params5_finite)
    v22c_tr = {
        "available": True,
        "E": E4, "T": T4, "seq_len": SEQ4, "ticks": TICKS4,
        "cadence_rb": 64, "cadence_node": 64,
        "rb_trust_region": True,
        "active_n": [int(v) for v in batch5["active_n"]],
        "condB": [int(v) for v in batch5["condB"]],
        "b_cap": bcap5_list,
        "bcap_mix_ok": bcap_mix_ok5,
        "stored_LOW_T_shape": list(low_t5.shape),
        "bounds_low_max_diff": bounds_low_diff5,
        "bounds_high_max_diff": bounds_high_diff5,
        "bounds_match_formula": bounds_match5,
        "bcap0_envs_full_range_0_045": bcap0_bounds_ok5,
        "rb_exec_min_margin_lo": -viol_lo5,
        "rb_exec_min_margin_hi": -viol_hi5,
        "rb_exec_within_bounds": rb_exec_in_bounds5,
        "max_logp_diff_rb": max_lp_rb5,
        "max_logp_diff_node": max_lp_node5,
        "max_logp_recon_diff": max_recon5,
        "zero_step_kl_rb": kl_rb5, "zero_step_kl_node": kl_node5,
        "zero_step_clipfrac_rb": cf_rb5, "zero_step_clipfrac_node": cf_node5,
        "identity_zero_step_ok": identity5_ok,
        "legacy_trust_off": {
            "low_all_zero": bool(np.all(np.asarray(ro5_off.LOW_T) == 0.0)),
            "high_all_0_45": bool(np.allclose(np.asarray(ro5_off.HIGH_T), 0.45, atol=0.0)),
            "rb_exec_in_0_045": bool(bool(np.all(np.asarray(ro5_off.RB_EXEC) >= 0.0))
                                     and bool(np.all(np.asarray(ro5_off.RB_EXEC) <= 0.45))),
            "max_logp_diff_rb": max_lp_rb5o, "zero_step_kl_rb": kl_rb5o,
            "ok": legacy_ok5,
        },
        "defaults_backward_compatible": defaults_ok5,
        "default_signatures": {
            "collect_rb_trust_region": sig5_c.parameters["rb_trust_region"].default,
            "update_rb_bias_l2": float(sig5_u.parameters["rb_bias_l2"].default),
            "update_rb_bias_clamp": sig5_u.parameters["rb_bias_clamp"].default,
            "update_deadband": float(sig5_u.parameters["deadband"].default),
        },
        "update_trust_region": {
            "rb_bias_l2": 0.01, "rb_bias_clamp": 0.05,
            "head_rb_bias_before": bias_before5,
            "head_rb_bias_after": bias_after5,
            "head_rb_bias_after_max_abs": bias_after5_max_abs,
            "bias_clamped_le_0_05": bias5_clamped,
            "update_finite": update5_finite,
            "ev_A": float(st5.get("ev_A", float("nan"))),
            "ev_B": float(st5.get("ev_B", float("nan"))),
            "ev_finite": ev5_finite,
            "params_finite": params5_finite,
            "n_steps": int(round(float(st5.get("n_steps", 0.0)))),
        },
        "status": "PASS" if v22c_tr_ok else "FAIL",
    }
    res = {"E": E, "T": T, "seq_len": SEQ, "active_n": [4, 24, 4, 24],
           "mid_rollout_dones": n_done, "chunks_containing_reset": n_chunks_with_reset,
           "max_logp_diff": max_lp, "zero_step_kl": approx_kl,
           "zero_step_clipfrac": clipfrac, "max_value_diff": max_val,
           "thresholds": {"max_logp_diff": 1e-5, "kl": 1e-9, "clipfrac": 0.0, "max_value_diff": 1e-5},
           "factored_both_heads": factored,
           "v214_decision_mask": v214,
           "v22_grouped_mc_padded": v22,
           "v22b_deadband": v22b,
           "v22c_tr": v22c_tr}
    ok = (max_lp < 1e-5 and approx_kl < 1e-9 and clipfrac == 0.0 and max_val < 1e-5
          and n_done > 0 and factored_ok and v214_ok and v22_ok and v22b_ok
          and v22c_tr_ok)
    res["status"] = "PASS" if ok else "FAIL"
    out = ROOT / "v2" / "reports" / "ppo_identity_receipt.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
