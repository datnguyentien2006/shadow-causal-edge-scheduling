"""V2.1.4b STEP1 proof-of-life runner (cadence + terminal_sla + group_mc).

V2.1.4b polish (Wave3A smoke follow-up):
  - antithetic pairing OFF by default (E=8 independent i.i.d. rollouts, group_mc
    still centers across all E=8); --antithetic opts in, --no-antithetic is an
    explicit no-op that records antithetic=False.
  - D2 fix: EXPECTED_DEC_RB/NODE_PER_ENV count only alive pre-done steps
    t < ALIVE_MACRO_STEPS (1310): rb=10/env -> 80 rows @E=8, node=21 -> 168.
  - defaults: --updates 12, CHECKPOINTS {0,3,6,9,12}, every-step det_eval runs
    after EVERY update (--every-step-eval every default).
  - BOTH cadence-matched and every-step det_eval logged for EVERY update and
    every run, with all pillars (fresh/back/plr_off/plr_on/undel/plr_total,
    worst/mean node age, mean_rb, mean_mu_rb, p_rb_eq0, std_dn, mean_abs_dn).
  - knockout attribution at final checkpoint on every Joint run under BOTH
    cadence-matched AND every-step eval (full / rb_only / node_only + deltas).

Trains the V2.1.4 trainer contract (impl-a, parallel edit in
``v2/train/train_recurrent_ppo.py``):
  collect_rollout(net, env, dones, lookahead, T, E, ema, prev, h,
                  cadence_rb=1, cadence_node=1, antithetic_pairs=False,
                  reward_mode="dense")
    -> Rollout with DEC_RB (T,E), DEC_NODE (T,E), U_RB/U_DN/U_DB nonzero at
       decision steps only (0 elsewhere), REW terminal-only under
       reward_mode="terminal_sla" (sum still -SLA).
  update(..., adv_mode="group_mc") with group-normalized advantages across the
       E envs once (no per-minibatch renorm) and cadence-masked pg/KL.

This runner ONLY calls the trainer via inspect-verified kwargs; if the
contract is missing it raises (never silently falls back to dense/stepwise).

Config (V2.1.4b): TT=1312 (1310 live macros + 2 masked tail), SEQ=32, E=8
independent i.i.d. rollouts (antithetic_pairs=False default; 4 pairs only with
--antithetic), cadence_rb=131, cadence_node=64, gamma=1.0, gae_lambda=1.0,
EPOCHS=4, MB=64 chunks, reward_mode="terminal_sla", adv_mode="group_mc",
ent_coef 0.0015 -> 0.0005 linear, seed=101.

Tracks (episode set / names identical to the v213 runner):
  Track A: Ep1 v35_val_N6_derated/ep000  Cond A  joint
           Ep2 v35_val_N6_faulty/ep001   Cond A  joint
           Ep2 node_only                 Cond A  freeze_rb_head=True (mu_rb==0)
  Track B: Ep3 v35_val_N6_derated/ep000  Cond B  joint
           Ep4 v35_val_N32_faulty/ep001  Cond B  joint
           Ep4 node_only                 Cond B  freeze_rb_head=True
  Smoke  : Ep1 joint + Ep2 joint only (default 12 updates; override --updates).

Deterministic evaluation det_eval(net, ep_path, cond, mode, cadence_rb=1,
cadence_node=1):
  (a) every-step eval (cadence 1/1) -- deploy check;
  (b) cadence-matched eval (CADENCE_RB/CADENCE_NODE): at decision macros
      t % M == 0 read the deterministic residual mu_rb from the net output and
      hold it across the block, rb_exec_t = clip(rb_base_t + held_offset, 0,
      0.45); hold deterministic node residuals (delta_n, delta_b) across the
      node block.  At init (zero-init net) BOTH modes must give exact RPQ
      SLA (assert step0 diff == 0.0 for BOTH).

Env is reset to a FRESH full episode at the START of every update.
BOTH det_eval modes run after EVERY update (checkpoint markers on
{0,3,6,9,12}); both are recorded per update as eval_cadence and
eval_every_step, with flat eval_cadence_* and eval_every_step_* keys.

Knockout attribution at the final checkpoint on every Joint run: full vs
rb_only (dn=db=0) vs node_only (mu_rb=0), evaluated under BOTH cadence-matched
and every-step deterministic eval (keys "cadence" and "every_step" each with
full/rb_only/node_only + deltas vs full and vs RPQ).

Anti-leakage: only v35_val_* episodes; locked splits (test / crossnode /
ghent / iot_sensor / test_n32) are refused by locate().

Usage:
  .venv_rl\\Scripts\\python.exe v2/tests/run_v214_proof_of_life.py --track A --seed 101
  .venv_rl\\Scripts\\python.exe v2/tests/run_v214_proof_of_life.py --track B --seed 101
  .venv_rl\\Scripts\\python.exe v2/tests/run_v214_proof_of_life.py --track smoke --updates 5
  .venv_rl\\Scripts\\python.exe v2/tests/run_v214_proof_of_life.py --track smoke --updates 0 --out %TEMP%\\v214_struct.json
Writes ONLY v2/reports/v214_pol_track{A,B}.json or v214_smoke_receipt.json
(or --out).  No locked splits, no trainer edits.
"""
import argparse
import gc
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("NUMBA_NUM_THREADS", str(min(4, os.cpu_count() or 1)))

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train"):
    sys.path.insert(0, str(ROOT / _p))

torch.set_num_threads(2)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

import train_recurrent_ppo as T  # noqa: E402
import eval_val_v2 as EV  # noqa: E402
from rb_base import rb_base_np  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

TICKS = 6550
TT = 1312                # 41*32: 1310 live macros + 2 masked tail steps
ALIVE_MACRO_STEPS = TT - 2  # 1310 alive pre-done steps; t=1310,1311 are masked tail
SEQ = 32
E_DEFAULT = 8            # 8 independent i.i.d. envs by default; 4 pairs with --antithetic
CADENCE_RB = 131
CADENCE_NODE = 64
GAMMA = 1.0
GAE_LAMBDA = 1.0
EPOCHS = 4
MB = 64
REWARD_MODE = "terminal_sla"
ADV_MODE = "group_mc"
ANTITHETIC_DEFAULT = False   # V2.1.4b: antithetic pairing off (Wave1: +0.71..0.97 SE)
ENT_START, ENT_END = 0.0015, 0.0005
SEED = 101
CHECKPOINTS = (0, 3, 6, 9, 12)
DEFAULT_UPDATES = 12
# D2: count only alive pre-done decision steps (t < ALIVE_MACRO_STEPS); the
# trainer does not emit decision rows for the 2 masked tail steps.  E=8:
# rb -> 10/env = 80 rows, node -> 21/env = 168 rows (matches actual rollouts).
EXPECTED_DEC_RB_PER_ENV = len([t for t in range(ALIVE_MACRO_STEPS) if t % CADENCE_RB == 0])
EXPECTED_DEC_NODE_PER_ENV = len([t for t in range(ALIVE_MACRO_STEPS) if t % CADENCE_NODE == 0])
PILLAR_KEYS = ("slaV3", "pillar_fresh", "pillar_back", "pillar_plr_off",
               "pillar_plr_on", "pillar_undel")

# Only Val archetypes used by the Wave2/3 proof-of-life tracks.
ALLOWED_SUITES = ("v35_val_N6_derated", "v35_val_N6_faulty", "v35_val_N32_faulty")
# Locked-split tokens forbidden anywhere in the episode path tail.
FORBIDDEN_TOKENS = ("test", "crossnode", "ghent", "iot_sensor", "test_n32")

TRACKS = {
    "A": [
        {"id": "Ep1", "suite": "v35_val_N6_derated", "ep": "ep000", "cond": "A", "mode": "joint"},
        {"id": "Ep2", "suite": "v35_val_N6_faulty", "ep": "ep001", "cond": "A", "mode": "joint"},
        {"id": "Ep2_nodeonly", "suite": "v35_val_N6_faulty", "ep": "ep001", "cond": "A",
         "mode": "node_only", "base_id": "Ep2"},
    ],
    "B": [
        {"id": "Ep3", "suite": "v35_val_N6_derated", "ep": "ep000", "cond": "B", "mode": "joint"},
        {"id": "Ep4", "suite": "v35_val_N32_faulty", "ep": "ep001", "cond": "B", "mode": "joint"},
        {"id": "Ep4_nodeonly", "suite": "v35_val_N32_faulty", "ep": "ep001", "cond": "B",
         "mode": "node_only", "base_id": "Ep4"},
    ],
    "smoke": [
        {"id": "Ep1", "suite": "v35_val_N6_derated", "ep": "ep000", "cond": "A", "mode": "joint"},
        {"id": "Ep2", "suite": "v35_val_N6_faulty", "ep": "ep001", "cond": "A", "mode": "joint"},
    ],
}

REQUIRED_COLLECT_KW = ("cadence_rb", "cadence_node", "antithetic_pairs", "reward_mode")
REQUIRED_UPDATE_KW = ("adv_mode", "gae_lambda", "gamma")
REQUIRED_ROLLOUT_FIELDS = ("DEC_RB", "DEC_NODE")


def locate(suite, ep):
    """Resolve an episode dir; refuses non-Val suites and locked-split tokens."""
    assert suite in ALLOWED_SUITES and suite.startswith("v35_val_"), (
        f"locked/non-Val suite refused: {suite!r} (allowed: {ALLOWED_SUITES})")
    hits = sorted((ROOT / "data" / "traces" / suite).glob(ep))
    assert len(hits) == 1, f"episode glob {suite}/{ep} -> {hits}"
    p = hits[0]
    assert p.is_dir()
    EV.assert_no_test_path(p)
    low = str(p).replace("\\", "/").lower()
    tail = low.rsplit("/traces/", 1)[-1]
    assert tail.startswith(suite.lower()), f"path tail mismatch: {tail}"
    for tok in FORBIDDEN_TOKENS:
        assert tok not in tail, f"locked token '{tok}' in {p}"
    return p


def require_trainer_contract():
    """Inspect the trainer API and raise clearly if V2.1.4 kwargs/fields are absent."""
    cp = list(inspect.signature(T.collect_rollout).parameters)
    up = list(inspect.signature(T.update).parameters)
    miss = []
    for k in REQUIRED_COLLECT_KW:
        if k not in cp:
            miss.append(f"collect_rollout.{k}")
    for k in REQUIRED_UPDATE_KW:
        if k not in up:
            miss.append(f"update.{k}")
    try:
        ro_probe = T.Rollout(1, 32, 2)
        ro_fields = sorted(k for k in vars(ro_probe) if k.isupper())
    except Exception as exc:  # noqa: BLE001
        ro_fields = []
        miss.append(f"Rollout(probe failed {type(exc).__name__}: {exc})")
    for k in REQUIRED_ROLLOUT_FIELDS:
        if k not in ro_fields:
            miss.append(f"Rollout.{k}")
    if miss:
        raise RuntimeError(
            "V2.1.4 trainer contract NOT satisfied (impl-a edit missing?): "
            + ", ".join(miss)
            + f" | collect_rollout{inspect.signature(T.collect_rollout)}"
            + f" | update{inspect.signature(T.update)}")
    return {"collect_rollout_params": cp, "update_params": up,
            "rollout_fields": ro_fields,
            "rollout_has_MU_RB": "MU_RB" in ro_fields,
            "rollout_has_RB_EXEC": "RB_EXEC" in ro_fields}


def probe_trainer_api():
    """Runtime API probe -> JSON-able dict recorded in the report."""
    def _params(fn):
        try:
            return list(inspect.signature(fn).parameters)
        except Exception:
            return []

    sigma_rb_default = None
    sigma_node_default = None
    try:
        _rng = torch.get_rng_state()
        _n = T.PPONet()
        _srb, _snode = _n.stds()
        sigma_rb_default = float(_srb.reshape(-1)[0])
        sigma_node_default = [float(v) for v in _snode.reshape(-1)]
        del _n
        torch.set_rng_state(_rng)
    except Exception as exc:  # noqa: BLE001
        sigma_rb_default = f"probe failed: {type(exc).__name__}: {exc}"

    try:
        _init_params = inspect.signature(T.PPONet.__init__).parameters
        log_std_rb_default = (_init_params["log_std_rb"].default
                              if "log_std_rb" in _init_params else None)
        log_std_node_default = (_init_params["log_std_node"].default
                                if "log_std_node" in _init_params else None)
    except Exception:
        log_std_rb_default = log_std_node_default = None

    update_params = _params(T.update)
    collect_params = _params(T.collect_rollout)
    probe = {
        "PPONet_params": _params(T.PPONet.__init__),
        "collect_rollout_params": collect_params,
        "update_params": update_params,
        "dist_logp_parts_params": _params(T.dist_logp_parts),
        "chunk_eval_factored_params": _params(T.chunk_eval_factored),
        "has_tobit_helpers": [n for n in dir(T) if "tobit" in n.lower() or "censor" in n.lower()],
        "pponet_default_sigma_rb": sigma_rb_default,
        "pponet_default_sigma_node": sigma_node_default,
        "pponet_log_std_rb_default": log_std_rb_default,
        "pponet_log_std_node_default": log_std_node_default,
        "sigma_rb_default_eq_0.20": (
            isinstance(sigma_rb_default, float) and abs(sigma_rb_default - 0.20) < 1e-6),
        "collect_accepts_cadence_rb": "cadence_rb" in collect_params,
        "collect_accepts_cadence_node": "cadence_node" in collect_params,
        "collect_accepts_antithetic_pairs": "antithetic_pairs" in collect_params,
        "collect_accepts_reward_mode": "reward_mode" in collect_params,
        "update_accepts_gae_lambda": "gae_lambda" in update_params,
        "update_accepts_gamma": "gamma" in update_params,
        "update_accepts_adv_mode": "adv_mode" in update_params,
        "trainer_module_LAMBDA": float(getattr(T, "LAMBDA", float("nan"))),
        "trainer_module_GAMMA": float(getattr(T, "GAMMA", float("nan"))),
        "trainer_module_EPOCHS": int(getattr(T, "EPOCHS", -1)),
        "trainer_module_MB": int(getattr(T, "MB", -1)),
        "model_output_keys_note": "mu_rb/resid_rb alias, rb_latent_mean, rb_det, rb_base (Wave2+)",
        "rew_scale_module_default": float(getattr(T, "REW_SCALE", 1.0)),
    }
    try:
        ro = T.Rollout(1, 32, 2)
        probe["rollout_fields"] = sorted(k for k in vars(ro) if k.isupper())
    except Exception as exc:  # noqa: BLE001
        probe["rollout_fields"] = f"probe failed: {type(exc).__name__}: {exc}"
    return probe


def make_net(seed, freeze_rb, variant="full"):
    """Fresh zero-init PPONet with defensive freeze_rb_head handling."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    params = list(inspect.signature(T.PPONet.__init__).parameters)
    kwargs = {}
    if "variant" in params:
        kwargs["variant"] = variant
    if "init_gain" in params:
        kwargs["init_gain"] = 0.0
    freeze_impl = "none"
    if freeze_rb and "freeze_rb_head" in params:
        kwargs["freeze_rb_head"] = True
        freeze_impl = "trainer_ctor_freeze_rb_head"
    net = T.PPONet(**kwargs)
    if freeze_rb and freeze_impl == "none":
        head = getattr(net.actor, "head_rb", None)
        if head is not None:
            with torch.no_grad():
                for p in head.parameters():
                    p.zero_()
            for p in head.parameters():
                p.requires_grad_(False)
            freeze_impl = "fallback_zero_and_freeze_head_rb"
        try:
            net.freeze_rb_head = True
        except Exception:
            pass
    return net, freeze_impl


def fresh_opt(net):
    crit_ids = {id(p) for n, p in net.named_parameters() if n.startswith("actor.critic")}
    T.ACTOR_PARAMS = [p for p in net.parameters() if id(p) not in crit_ids and p.requires_grad]
    T.CRITIC_PARAMS = [p for p in net.parameters() if id(p) in crit_ids]
    opt = torch.optim.Adam([{"params": T.ACTOR_PARAMS, "lr": T.LR0},
                            {"params": T.CRITIC_PARAMS, "lr": T.LR0 * 2.0}], eps=1e-5)
    return opt


def _fresh_state(env):
    Ne = env._ub.n_max
    ema = np.zeros((env.E, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(env.E), "tokens": np.zeros(env.E)}
    return ema, prev, np.zeros((env.E, 32))


def det_eval(net, ep_path, cond, mode="full", cadence_rb=1, cadence_node=1):
    """Deterministic single-episode eval on the exact unified kernel.

    mode: full | rb_only (dn=db=0) | node_only (mu_rb forced 0 => rb=rb_base)
          | rpq (no actor; rb_base_np on causal obs, dn=db=0).
    cadence_rb / cadence_node: 1 => every-step eval (deploy check); M>1 =>
    cadence-matched eval: at decision macros t % M == 0 read the deterministic
    residual mu_rb from the net output and hold its realized action offset
    delta_rb = clip(rb_base_tk + mu_rb, 0, 0.45) - rb_base_tk across the block
    (rb_exec_t = clip(rb_base_t + delta_rb, 0, 0.45)); node actions hold the
    deterministic residuals (delta_n, delta_b) read at the decision tick
    across the node block.  mu_hist records the raw residual mu_rb output;
    mean_held_rb_offset records the realized held rb offset separately.
    """
    assert int(cadence_rb) >= 1 and int(cadence_node) >= 1
    cadence_rb = int(cadence_rb)
    cadence_node = int(cadence_node)
    kw = EV._cond_kw(cond)
    env = VecEdgeEnv(n_envs=1, n_max=64, ticks=TICKS)
    env.reset_from_v1_paths([(ep_path, kw)])
    Ne = env._ub.n_max
    Neff = getattr(env, "_n_eff", Ne)
    ema, prev, h = _fresh_state(env)
    rb_hist, mu_hist, off_hist, dn_hist = [], [], [], []
    actor = None if (net is None or mode == "rpq") else net.actor
    held_rb_offset = 0.0
    held_dn = np.zeros((1, Ne))
    held_db = np.zeros((1, Ne))
    dec_rb_steps = 0
    dec_node_steps = 0
    with torch.no_grad():
        for t in range(TICKS // 5 + 5):
            if bool(env.done_flag.all()):
                break
            g, x = EV.obs_from_env(env, ema, prev)
            mask = env.node_mask[:, :Ne].astype(np.float32).astype(np.float64)
            if mode == "rpq":
                rb_base = np.asarray(rb_base_np(g, x, mask)).reshape(-1)
                rb_det = np.clip(rb_base, 0.0, 0.45)
                mu_raw_val = 0.0
                off_eff = 0.0
                dn = np.zeros((1, Ne))
                db = np.zeros((1, Ne))
            else:
                out = actor(torch.from_numpy(np.asarray(g, np.float32)),
                            torch.from_numpy(np.asarray(x, np.float32)),
                            torch.from_numpy(np.asarray(mask, np.float32)),
                            torch.from_numpy(np.asarray(h, np.float32)))
                h_new = out["h"].cpu().numpy().astype(np.float64)
                if bool(env.done_flag.all()):
                    break
                h = h_new
                mu_rb = out.get("mu_rb", out.get("resid_rb"))
                mu_rb = mu_rb.cpu().numpy().reshape(-1).astype(np.float64)
                rb_base = out["rb_base"].cpu().numpy().reshape(-1).astype(np.float64) \
                    if "rb_base" in out else np.asarray(rb_base_np(g, x, mask)).reshape(-1)
                if t % cadence_rb == 0:
                    # Decision tick: realized deterministic residual offset,
                    # delta = clip(rb_base + mu_rb, 0, 0.45) - rb_base, held
                    # over the block (trainer hold rule, noiseless limit).
                    held_rb_offset = float(np.clip(rb_base[0] + mu_rb[0], 0.0, 0.45)
                                           - rb_base[0])
                    dec_rb_steps += 1
                used_off = 0.0 if mode == "node_only" else held_rb_offset
                rb_det = np.clip(rb_base + used_off, 0.0, 0.45)
                mu_raw_val = 0.0 if mode == "node_only" else float(mu_rb[0])
                off_eff = 0.0 if mode == "node_only" else float(used_off)
                if t % cadence_node == 0:
                    held_dn = out["delta_n"].cpu().numpy().astype(np.float64).copy()
                    held_db = out["delta_b"].cpu().numpy().astype(np.float64).copy()
                    dec_node_steps += 1
                dn = held_dn
                db = held_db
                if mode == "rb_only":
                    dn = np.zeros_like(dn)
                    db = np.zeros_like(db)
            delta_rb = rb_det - 0.20
            rb_hist.append(float(rb_det[0]))
            # Effective mu: raw deterministic residual mu_rb output (0 under
            # node_only); held realized offset is recorded separately.
            mu_hist.append(float(mu_raw_val))
            off_hist.append(float(off_eff))
            nn = max(1, int(env.active_n[0]))
            dn_hist.append(float(np.abs(dn[0, :nn]).sum() / nn))
            rb_c = np.clip(np.asarray(delta_rb[:1], dtype=np.float64), -0.20, 0.65)
            dn_c = np.zeros((1, Neff))
            db_c = np.zeros((1, Neff))
            n = int(min(env.active_n[0], Ne))
            dn_c[0, :n] = np.clip(dn[0, :n], -2.0, 2.0)
            db_c[0, :n] = np.clip(db[0, :n], -2.0, 2.0)
            env._ub.step(rb_c, dn_c, db_c)
            env._advance_clock()
    m = env._ub.metrics(0)
    ages = env.sh_hn[0, :int(env.active_n[0])].astype(np.float64)
    out = {k: float(m[k]) for k in PILLAR_KEYS}
    out["pillar_plr_total"] = out["pillar_plr_off"] + out["pillar_plr_on"]
    out["worst_node_age_final"] = float(ages.max()) if ages.size else 0.0
    out["mean_node_age_final"] = float(ages.mean()) if ages.size else 0.0
    out["mean_rb"] = float(np.mean(rb_hist)) if rb_hist else 0.0
    out["mean_mu_rb"] = float(np.mean(mu_hist)) if mu_hist else 0.0
    out["mean_held_rb_offset"] = float(np.mean(off_hist)) if off_hist else 0.0
    out["p_rb_eq0"] = float(np.mean([v == 0.0 for v in rb_hist])) if rb_hist else 0.0
    out["std_dn"] = float(np.std(dn_hist)) if dn_hist else 0.0
    out["mean_abs_dn"] = float(np.mean(dn_hist)) if dn_hist else 0.0
    out["mode"] = mode
    out["cadence_rb"] = cadence_rb
    out["cadence_node"] = cadence_node
    out["eval_cadence_kind"] = ("every_step" if cadence_rb == 1 and cadence_node == 1
                                else "cadence_matched")
    out["decision_rb_steps"] = int(dec_rb_steps)
    out["decision_node_steps"] = int(dec_node_steps)
    del env
    gc.collect()
    return out


def call_collect_rollout(net, env, ema, prev, h, antithetic=ANTITHETIC_DEFAULT):
    """Trainer.collect_rollout with V2.1.4/2.1.4b kwargs (inspect-verified)."""
    params = list(inspect.signature(T.collect_rollout).parameters)
    miss = [k for k in REQUIRED_COLLECT_KW if k not in params]
    if miss:
        raise RuntimeError(
            f"trainer.collect_rollout missing V2.1.4 kwargs {miss}; params={params}")
    return T.collect_rollout(
        net, env, None, 2, TT, E_DEFAULT, ema, prev, h,
        cadence_rb=CADENCE_RB, cadence_node=CADENCE_NODE,
        antithetic_pairs=bool(antithetic), reward_mode=REWARD_MODE)


def call_update(net, opt, pop, ro, ent_coef, progress):
    """Trainer.update with gamma=1.0 / gae_lambda=1.0 / adv_mode=group_mc.

    kwargs are passed only after inspect confirms they exist (raises
    otherwise, never silently falls back).  Module LAMBDA/GAMMA are
    additionally forced to 1.0 for the call and restored in a finally block.
    """
    params = list(inspect.signature(T.update).parameters)
    miss = [k for k in REQUIRED_UPDATE_KW if k not in params]
    if miss:
        raise RuntimeError(f"trainer.update missing V2.1.4 kwargs {miss}; params={params}")
    kwargs = {"device": "cpu", "gae_lambda": GAE_LAMBDA, "gamma": GAMMA,
              "adv_mode": ADV_MODE}
    prev_lam = float(getattr(T, "LAMBDA"))
    prev_gam = float(getattr(T, "GAMMA"))
    T.LAMBDA = GAE_LAMBDA
    T.GAMMA = GAMMA
    try:
        st = T.update(net, opt, pop, ro, SEQ, ent_coef, progress, **kwargs)
    finally:
        T.LAMBDA = prev_lam
        T.GAMMA = prev_gam
    return st


def _train_rollout_stats(ro):
    """Valid-masked executed rb + decision-masked node residual diagnostics."""
    valid = np.asarray(ro.ALIVE) > 0
    if not valid.any():
        valid = np.ones((ro.T, ro.E), dtype=bool)
    rb_exec = np.asarray(ro.RB_EXEC, dtype=np.float64)
    rb_valid = rb_exec[valid]
    dec_rb = np.asarray(ro.DEC_RB) > 0
    dec_node = np.asarray(ro.DEC_NODE) > 0
    mask = np.asarray(ro.MASK) > 0
    sel_node = dec_node[:, :, None] & mask & valid[:, :, None]
    dn_c = np.clip(np.asarray(ro.U_DN, dtype=np.float64), -2.0, 2.0)
    if sel_node.any():
        dn_vals = dn_c[sel_node]
        std_dn = float(dn_vals.std())
        abs_dn = float(np.abs(dn_vals).mean())
    else:
        std_dn = 0.0
        abs_dn = 0.0
    out = {
        "n_valid_steps": int(valid.sum()),
        "mean_rb_train": float(rb_valid.mean()) if rb_valid.size else 0.0,
        "p_rb_eq0_train": float((rb_valid == 0.0).mean()) if rb_valid.size else 0.0,
        "rb_sum_valid": float(rb_valid.sum()),
        "rb_n_valid": int(rb_valid.size),
        "rb0_n_valid": int((rb_valid == 0.0).sum()),
        "std_dn_train": std_dn,
        "mean_abs_dn_train": abs_dn,
        "dec_rb_rows": int(dec_rb.sum()),
        "dec_node_rows": int(dec_node.sum()),
        "dec_rb_rows_expected": int(EXPECTED_DEC_RB_PER_ENV * ro.E),
        "dec_node_rows_expected": int(EXPECTED_DEC_NODE_PER_ENV * ro.E),
        "dec_node_entries": int(sel_node.sum()),
        "mean_mu_rb_train": None,
        "mean_mu_rb_train_note": "rollout.MU_RB absent",
    }
    if hasattr(ro, "MU_RB"):
        mu_arr = np.asarray(ro.MU_RB, dtype=np.float64)
        if mu_arr.ndim == 2 and mu_arr.shape == (ro.T, ro.E):
            out["mean_mu_rb_train"] = float(mu_arr[valid].mean())
        elif mu_arr.size:
            out["mean_mu_rb_train"] = float(mu_arr.mean())
        out["mean_mu_rb_train_note"] = "rollout.MU_RB"
    return out


def _smoke_gate(run):
    traj = run["trajectory"]
    kl_rb = [t["kl_rb"] for t in traj]
    kl_node = [t["kl_node"] for t in traj]
    final_cad = run["final_cadence"]
    final_ev = run["final_every_step"]
    g = {
        "n_updates_done": run["n_updates_done"],
        "kl_rb_by_update": kl_rb,
        "kl_node_by_update": kl_node,
        "min_kl_rb": min(kl_rb) if kl_rb else None,
        "min_kl_node": min(kl_node) if kl_node else None,
        "kl_rb_gt_1e-4_all_updates": bool(kl_rb and all(v > 1e-4 for v in kl_rb)),
        "kl_node_gt_1e-4_all_updates": bool(kl_node and all(v > 1e-4 for v in kl_node)),
        "n_nan_updates": run["n_nan_updates"],
        "zero_nan_updates": bool(run["n_nan_updates"] == 0),
        "step0_sla_diff_vs_rpq_every_step": run["step0_sla_diff_vs_rpq_every_step"],
        "step0_sla_diff_vs_rpq_cadence": run["step0_sla_diff_vs_rpq_cadence"],
        "step0_diff_eq_zero_every_step": run["step0_diff_eq_zero_every_step"],
        "step0_diff_eq_zero_cadence": run["step0_diff_eq_zero_cadence"],
        "step0_diff_eq_zero_both": run["step0_diff_eq_zero_both"],
        "mean_mu_rb_det_cadence_by_update": [t["mean_mu_rb_det"] for t in traj],
        "mean_mu_rb_det_every_step_by_update": [t["mean_mu_rb_det_every_step"] for t in traj],
        "mean_rb_train_by_update": [t["mean_rb_train"] for t in traj],
        "mean_rb_det_cadence_by_update": [t["eval_cadence"]["mean_rb"] for t in traj],
        "p_rb_eq0_train_by_update": [t["p_rb_eq0_train"] for t in traj],
        "p_rb_eq0_det_cadence_by_update": [t["eval_cadence"]["p_rb_eq0"] for t in traj],
        "std_dn_train_by_update": [t["std_dn_train"] for t in traj],
        "std_dn_det_cadence_by_update": [t["eval_cadence"]["std_dn"] for t in traj],
        "slaV3_det_cadence_by_update": [t["eval_cadence"]["slaV3"] for t in traj],
        "slaV3_det_every_step_by_update": [
            (t["eval_every_step"]["slaV3"] if t["eval_every_step"] is not None else None)
            for t in traj],
        "final_mean_mu_rb_det": float(final_cad["mean_mu_rb"]),
        "final_mean_mu_rb_det_cadence": float(final_cad["mean_mu_rb"]),
        "final_mean_mu_rb_det_every_step": (
            float(final_ev["mean_mu_rb"]) if final_ev is not None else None),
        "final_sla_det_cadence": float(final_cad["slaV3"]),
        "final_sla_det_every_step": (
            float(final_ev["slaV3"]) if final_ev is not None else None),
    }
    common_ok = (g["kl_rb_gt_1e-4_all_updates"] and g["kl_node_gt_1e-4_all_updates"]
                 and g["zero_nan_updates"] and g["step0_diff_eq_zero_both"])
    if run["id"] == "Ep1":
        g["gate_requirement"] = (
            "kl_rb/kl_node > 1e-4 all updates; 0 NaN; step0 diff == 0.0 both modes; "
            "final mean_mu_rb_det > +0.05; final det SLA (every-step AND cadence) < 24.5")
        g["mu_rb_gt_plus_0.05_final"] = bool(final_cad["mean_mu_rb"] > 0.05)
        g["mu_rb_every_step_gt_plus_0.05_final"] = bool(
            final_ev is not None and final_ev["mean_mu_rb"] > 0.05)
        g["sla_cadence_lt_24.5"] = bool(final_cad["slaV3"] < 24.5)
        g["sla_every_step_lt_24.5"] = bool(
            final_ev is not None and final_ev["slaV3"] < 24.5)
        g["ep_gate_pass"] = bool(
            common_ok and g["mu_rb_gt_plus_0.05_final"]
            and g["sla_cadence_lt_24.5"] and g["sla_every_step_lt_24.5"])
    elif run["id"] == "Ep2":
        g["gate_requirement"] = (
            "kl_rb/kl_node > 1e-4 all updates; 0 NaN; step0 diff == 0.0 both modes; "
            "final mean_mu_rb_det < -0.05; final det SLA (every-step AND cadence) <= 190.0")
        g["mu_rb_lt_minus_0.05_final"] = bool(final_cad["mean_mu_rb"] < -0.05)
        g["mu_rb_every_step_lt_minus_0.05_final"] = bool(
            final_ev is not None and final_ev["mean_mu_rb"] < -0.05)
        g["sla_cadence_le_190.0"] = bool(final_cad["slaV3"] <= 190.0)
        g["sla_every_step_le_190.0"] = bool(
            final_ev is not None and final_ev["slaV3"] <= 190.0)
        g["ep_gate_pass"] = bool(
            common_ok and g["mu_rb_lt_minus_0.05_final"]
            and g["sla_cadence_le_190.0"] and g["sla_every_step_le_190.0"])
    else:
        g["ep_gate_pass"] = bool(common_ok)
    return g


def train_run(spec, ep_path, rpq_step0, updates, seed, variant, every_step_eval,
              antithetic=ANTITHETIC_DEFAULT):
    freeze_rb = spec["mode"] == "node_only"
    antithetic = bool(antithetic)
    t_run0 = time.time()
    net, freeze_impl = make_net(seed, freeze_rb=freeze_rb, variant=variant)
    opt = fresh_opt(net)
    pop = T.PopArt()
    # Step-0 RPQ equivalence: BOTH eval modes at init must equal RPQ exactly.
    step0_every = det_eval(net, ep_path, spec["cond"], "full", 1, 1)
    step0_cad = det_eval(net, ep_path, spec["cond"], "full", CADENCE_RB, CADENCE_NODE)
    step0_diff_every = abs(step0_every["slaV3"] - rpq_step0["slaV3"])
    step0_diff_cad = abs(step0_cad["slaV3"] - rpq_step0["slaV3"])
    print(f"[{spec['id']}] step0 SLA every={step0_every['slaV3']:.6f} "
          f"cadence={step0_cad['slaV3']:.6f} RPQ={rpq_step0['slaV3']:.6f} "
          f"diff_every={step0_diff_every:.3e} diff_cadence={step0_diff_cad:.3e} "
          f"freeze={freeze_impl} "
          f"sigma_rb0={float(net.stds()[0].reshape(-1)[0]):.6f}", flush=True)
    assert step0_diff_every == 0.0, (
        f"step0 RPQ equivalence FAIL (every-step) {spec['id']}: "
        f"net0={step0_every['slaV3']} rpq={rpq_step0['slaV3']} diff={step0_diff_every}")
    assert step0_diff_cad == 0.0, (
        f"step0 RPQ equivalence FAIL (cadence) {spec['id']}: "
        f"net0={step0_cad['slaV3']} rpq={rpq_step0['slaV3']} diff={step0_diff_cad}")

    kw = EV._cond_kw(spec["cond"])
    env = VecEdgeEnv(n_envs=E_DEFAULT, n_max=64, ticks=TICKS)
    env.reset_from_v1_paths([(ep_path, kw)] * E_DEFAULT)
    ema, prev, h = _fresh_state(env)
    checkpoint_set = sorted({0} | {c for c in CHECKPOINTS if 0 < c <= updates} | {updates})
    evals_cad = [dict(step0_cad, update=0, checkpoint=True)]
    evals_every = [dict(step0_every, update=0, checkpoint=True)]
    traj = []
    lam_mode = ("update kwarg gae_lambda=1.0 + module LAMBDA forced to 1.0 "
                "during call and restored after")
    gamma_mode = ("update kwarg gamma=1.0 + module GAMMA forced to 1.0 "
                  "during call and restored after")
    adv_mode_desc = "update kwarg adv_mode='group_mc' (group-normalized across E envs once)"
    rb_exec_sum = rb_exec_n = rb0_n = 0
    mu_vals = []
    dn_stds, dn_abs_means = [], []
    n_nan = 0
    total_grad_steps = 0
    eval_formula = "rollout.RB_EXEC"
    for it in range(updates):
        t_upd0 = time.time()
        # Fresh full episode at the START of every update.
        env.reset_from_v1_paths([(ep_path, kw)] * E_DEFAULT)
        ema, prev, h = _fresh_state(env)
        net.eval()
        ro, h = call_collect_rollout(net, env, ema, prev, h, antithetic=antithetic)
        net.train()
        rollout_wall = time.time() - t_upd0
        progress = it / max(1, updates)
        ent_coef = ENT_START - (ENT_START - ENT_END) * progress
        if not hasattr(ro, "RB_EXEC"):
            raise RuntimeError("Rollout.RB_EXEC missing in V2.1.4 trainer")
        train_stats = _train_rollout_stats(ro)
        upd_mean_rb = train_stats["mean_rb_train"]
        upd_p0 = train_stats["p_rb_eq0_train"]
        upd_std_dn = train_stats["std_dn_train"]
        rb_exec_sum += train_stats["rb_sum_valid"]
        rb_exec_n += train_stats["rb_n_valid"]
        rb0_n += train_stats["rb0_n_valid"]
        if train_stats["mean_mu_rb_train"] is not None:
            mu_vals.append(float(train_stats["mean_mu_rb_train"]))
        if train_stats["dec_node_entries"] > 0:
            dn_stds.append(upd_std_dn)
            dn_abs_means.append(train_stats["mean_abs_dn_train"])
        rew_sum_mean = float(np.asarray(ro.REW, dtype=np.float64).sum(0).mean())

        t_u0 = time.time()
        st = call_update(net, opt, pop, ro, ent_coef, progress)
        update_wall = time.time() - t_u0

        # Raw scalar update stats (truthful full record).
        raw_stats = {}
        for k, v in st.items():
            if isinstance(v, (int, float, np.integer, np.floating)):
                raw_stats[k] = float(v)
        rec = {
            "update": it + 1,
            "kl": float(st.get("kl", 0.0)),
            "kl_rb": float(st.get("kl_rb", st.get("kl", 0.0))),
            "kl_node": float(st.get("kl_node", 0.0)),
            "clipfrac": float(st.get("clipfrac", 0.0)),
            "clipfrac_rb": float(st.get("clipfrac_rb", st.get("clipfrac", 0.0))),
            "clipfrac_node": float(st.get("clipfrac_node", 0.0)),
            "pg_rb": float(st.get("pg_rb", 0.0)),
            "pg_node": float(st.get("pg_node", 0.0)),
            "ev_global": float(st.get("ev_global", 0.0)),
            "ev_node": float(st.get("ev_node", 0.0)),
            "ev_A": float(st.get("ev_A", 0.0)),
            "ev_B": float(st.get("ev_B", 0.0)),
            "loss": float(st.get("loss", 0.0)),
            "n_steps": int(round(float(st.get("n_steps", 0.0)))),
            "stop_rb": float(st.get("stop_rb", 0.0)),
            "stop_node": float(st.get("stop_node", 0.0)),
            "anchor": float(st.get("anchor", 0.0)),
            "update_stats_raw": raw_stats,
            "rew_sum_mean": rew_sum_mean,
            "executed_rb_formula": eval_formula,
            "mean_rb_train": upd_mean_rb,
            "p_rb_eq0_train": upd_p0,
            "std_dn_train": upd_std_dn,
            "mean_abs_dn_train": train_stats["mean_abs_dn_train"],
            "mean_mu_rb_train": train_stats["mean_mu_rb_train"],
            "mean_mu_rb_train_note": train_stats["mean_mu_rb_train_note"],
            "n_valid_steps_train": train_stats["n_valid_steps"],
            "dec_rb_rows_rollout": train_stats["dec_rb_rows"],
            "dec_node_rows_rollout": train_stats["dec_node_rows"],
            "dec_rb_rows_expected": train_stats["dec_rb_rows_expected"],
            "dec_node_rows_expected": train_stats["dec_node_rows_expected"],
            "dec_node_entries_rollout": train_stats["dec_node_entries"],
            "reward_mode": REWARD_MODE,
            "adv_mode": ADV_MODE,
            "cadence_rb": CADENCE_RB,
            "cadence_node": CADENCE_NODE,
            "antithetic_pairs": bool(antithetic),
            "n_antithetic_pairs": (E_DEFAULT // 2) if antithetic else 0,
            "E_independent_rollouts": E_DEFAULT if not antithetic else E_DEFAULT // 2,
            "group_mean_centered_envs": E_DEFAULT,
            "ent_coef": float(ent_coef),
            "rollout_env_step_s": float(ro.timing.get("env_step_s", 0.0)),
            "rollout_infer_s": float(ro.timing.get("rollout_infer_s", 0.0)),
            "rollout_wall_s": float(rollout_wall),
            "ppo_update_s": float(update_wall),
        }
        finite = all(math.isfinite(v) for v in rec.values() if isinstance(v, float))
        finite = finite and all(math.isfinite(v) for v in raw_stats.values())
        finite = finite and bool(np.all(np.isfinite(ro.REW)))
        finite = finite and bool(np.all(np.isfinite(ro.U_RB)))
        finite = finite and bool(np.all(np.isfinite(ro.RB_EXEC)))
        rec["finite"] = bool(finite)
        if not finite:
            n_nan += 1
        del ro

        # Det evals after EVERY update: cadence-matched always; every-step at
        # checkpoints (or every update under --every-step-eval every).
        t_ev0 = time.time()
        ev_cad = det_eval(net, ep_path, spec["cond"], "full", CADENCE_RB, CADENCE_NODE)
        ev_cad["update"] = it + 1
        ev_cad["checkpoint"] = bool((it + 1) in checkpoint_set)
        run_every = (every_step_eval == "every") or ((it + 1) in checkpoint_set)
        ev_ev = None
        if run_every:
            ev_ev = det_eval(net, ep_path, spec["cond"], "full", 1, 1)
            ev_ev["update"] = it + 1
            ev_ev["checkpoint"] = bool((it + 1) in checkpoint_set)
        eval_wall = time.time() - t_ev0
        evals_cad.append(ev_cad)
        if ev_ev is not None:
            evals_every.append(ev_ev)
        rec["eval_cadence"] = ev_cad
        rec["eval_every_step"] = ev_ev
        rec["eval_every_step_ran"] = bool(ev_ev is not None)
        rec["mean_mu_rb_det"] = float(ev_cad["mean_mu_rb"])
        rec["mean_rb_det"] = float(ev_cad["mean_rb"])
        rec["p_rb_eq0_det"] = float(ev_cad["p_rb_eq0"])
        rec["std_dn_det"] = float(ev_cad["std_dn"])
        rec["mean_mu_rb_det_every_step"] = (
            float(ev_ev["mean_mu_rb"]) if ev_ev is not None else None)
        rec["mean_rb_det_every_step"] = (
            float(ev_ev["mean_rb"]) if ev_ev is not None else None)
        rec["p_rb_eq0_det_every_step"] = (
            float(ev_ev["p_rb_eq0"]) if ev_ev is not None else None)
        rec["std_dn_det_every_step"] = (
            float(ev_ev["std_dn"]) if ev_ev is not None else None)
        rec["slaV3_det_cadence"] = float(ev_cad["slaV3"])
        rec["slaV3_det_every_step"] = float(ev_ev["slaV3"]) if ev_ev is not None else None
        # Flat cadence/every-step eval keys (backward-comparable to v213);
        # BOTH modes expose every physical pillar + residual diagnostics.
        for _k in ("slaV3", "pillar_fresh", "pillar_back", "pillar_plr_off",
                   "pillar_plr_on", "pillar_undel", "pillar_plr_total",
                   "worst_node_age_final", "mean_node_age_final", "mean_rb",
                   "mean_mu_rb", "mean_held_rb_offset", "p_rb_eq0", "std_dn",
                   "mean_abs_dn"):
            rec[f"eval_cadence_{_k}"] = float(ev_cad[_k])
            rec[f"eval_every_step_{_k}"] = (
                float(ev_ev[_k]) if ev_ev is not None else None)
        rec["eval_wall_s"] = float(eval_wall)
        rec["checkpoint"] = bool((it + 1) in checkpoint_set)
        rec["wall_s"] = float(time.time() - t_run0)
        rec["update_wall_s"] = float(rec["wall_s"] - (traj[-1]["wall_s"] if traj else 0.0))
        total_grad_steps += rec["n_steps"]
        traj.append(rec)
        ev_sla = (f"{rec['slaV3_det_every_step']:.4f}"
                  if rec["slaV3_det_every_step"] is not None else "skip")
        print(f"[{spec['id']}] upd {it+1}/{updates} wall={rec['wall_s']:.1f}s "
              f"eval_cad_SLA={rec['slaV3_det_cadence']:.4f} eval_every_SLA={ev_sla} "
              f"mu_rb_det={ev_cad['mean_mu_rb']:+.4f} "
              f"mean_rb={ev_cad['mean_rb']:.4f}/{upd_mean_rb:.4f} "
              f"P0={ev_cad['p_rb_eq0']:.3f}/{upd_p0:.3f} "
              f"std_dn={upd_std_dn:.4f}/{ev_cad['std_dn']:.4f} "
              f"kl_rb={rec['kl_rb']:.5f} kl_node={rec['kl_node']:.5f} "
              f"EV={rec['ev_global']:.4f} n_steps={rec['n_steps']} "
              f"upd_wall_s={rec['update_wall_s']:.1f}", flush=True)

    final_cad = evals_cad[-1]
    final_ev = evals_every[-1]
    trained_evals = [e for e in evals_cad if e["update"] > 0] or evals_cad
    best_ev = min(trained_evals, key=lambda d: d["slaV3"])
    best_overall = min(evals_cad, key=lambda d: d["slaV3"])

    def _med(key):
        return float(np.median([r[key] for r in traj])) if traj else 0.0

    def _mean(key):
        return float(np.mean([r[key] for r in traj])) if traj else 0.0

    attribution = None
    if spec["mode"] == "joint":
        full_every = final_ev if final_ev is not None else evals_every[-1]
        rpq_sla = float(rpq_step0["slaV3"])
        # Knockout arms under BOTH eval modes:
        #   every-step  (cadence 1/1, deploy check)
        #   cadence-matched (CADENCE_RB/CADENCE_NODE, training cadence)
        rb_only = det_eval(net, ep_path, spec["cond"], "rb_only", 1, 1)
        node_only = det_eval(net, ep_path, spec["cond"], "node_only", 1, 1)
        rb_only_cad = det_eval(net, ep_path, spec["cond"], "rb_only",
                               CADENCE_RB, CADENCE_NODE)
        node_only_cad = det_eval(net, ep_path, spec["cond"], "node_only",
                                 CADENCE_RB, CADENCE_NODE)
        for _d in (rb_only, node_only, rb_only_cad, node_only_cad):
            _d["update"] = updates

        def _knockout_mode(full, rb_arm, node_arm):
            return {
                "eval_kind": full.get("eval_cadence_kind"),
                "cadence_rb": int(full.get("cadence_rb", 1)),
                "cadence_node": int(full.get("cadence_node", 1)),
                "full": dict(full),
                "rb_only": dict(rb_arm),
                "node_only": dict(node_arm),
                "deltas_vs_full_sla": {
                    "rb_only_minus_full": float(rb_arm["slaV3"] - full["slaV3"]),
                    "node_only_minus_full": float(node_arm["slaV3"] - full["slaV3"]),
                },
                "deltas_vs_rpq_sla": {
                    "full_minus_rpq": float(full["slaV3"] - rpq_sla),
                    "rb_only_minus_rpq": float(rb_arm["slaV3"] - rpq_sla),
                    "node_only_minus_rpq": float(node_arm["slaV3"] - rpq_sla),
                },
            }

        att_every = _knockout_mode(full_every, rb_only, node_only)
        att_cad = _knockout_mode(final_cad, rb_only_cad, node_only_cad)
        attribution = {
            "eval_modes": ["cadence_matched", "every_step"],
            "cadence": att_cad,
            "every_step": att_every,
            "cadence_vs_every_step_full_sla_diff": float(
                final_cad["slaV3"] - full_every["slaV3"]),
            "note": (
                "cadence = det_eval at training cadence (M_rb=131, M_node=64); "
                "every_step = det_eval at cadence 1/1 (deploy check). Each mode "
                "has full / rb_only (dn=db=0) / node_only (mu_rb forced 0) arms "
                "plus deltas vs that mode's full and vs RPQ."),
            # Legacy top-level fields (v2.1.4 Wave2 schema; every-step arms).
            "eval_kind": "every_step",
            "full": dict(full_every),
            "rb_only": dict(rb_only),
            "node_only": dict(node_only),
            "cadence_full": dict(final_cad),
            "cadence_eval_kind": "cadence_matched",
            "deltas_vs_full_sla": {
                "rb_only_minus_full": float(rb_only["slaV3"] - full_every["slaV3"]),
                "node_only_minus_full": float(node_only["slaV3"] - full_every["slaV3"]),
                "rb_only_minus_rpq": float(rb_only["slaV3"] - rpq_sla),
                "node_only_minus_rpq": float(node_only["slaV3"] - rpq_sla),
                "cadence_full_minus_every_step_full": float(
                    final_cad["slaV3"] - full_every["slaV3"]),
            },
            "deltas_vs_full_sla_cadence": {
                "rb_only_minus_full": float(rb_only_cad["slaV3"] - final_cad["slaV3"]),
                "node_only_minus_full": float(node_only_cad["slaV3"] - final_cad["slaV3"]),
            },
        }
    res = {
        "id": spec["id"], "mode": spec["mode"], "cond": spec["cond"],
        "suite": spec["suite"], "ep": spec["ep"],
        "freeze_rb_head": bool(freeze_rb), "freeze_impl": freeze_impl,
        "rpq_step0": rpq_step0,
        "step0_net_every_step": step0_every,
        "step0_net_cadence": step0_cad,
        "step0_sla_diff_vs_rpq_every_step": float(step0_diff_every),
        "step0_sla_diff_vs_rpq_cadence": float(step0_diff_cad),
        "step0_diff_eq_zero_every_step": bool(step0_diff_every == 0.0),
        "step0_diff_eq_zero_cadence": bool(step0_diff_cad == 0.0),
        "step0_diff_eq_zero_both": bool(step0_diff_every == 0.0 and step0_diff_cad == 0.0),
        "executed_rb_formula": eval_formula,
        "lambda_mode": lam_mode,
        "gamma_mode": gamma_mode,
        "adv_mode_desc": adv_mode_desc,
        "reward_mode": REWARD_MODE,
        "adv_mode": ADV_MODE,
        "cadence_rb": CADENCE_RB,
        "cadence_node": CADENCE_NODE,
        "E": E_DEFAULT,
        "n_antithetic_pairs": (E_DEFAULT // 2) if antithetic else 0,
        "antithetic_pairs": bool(antithetic),
        "E_independent_rollouts": E_DEFAULT if not antithetic else E_DEFAULT // 2,
        "group_mean_centered_envs": E_DEFAULT,
        "every_step_eval_mode": every_step_eval,
        "mean_mu_rb_train_rollouts": (float(np.mean(mu_vals)) if mu_vals else None),
        "mean_mu_rb_note": ("rollout.MU_RB" if mu_vals else
                            "rollout does not store MU_RB; use per-update deterministic "
                            "eval_cadence/eval_every_step mean_mu_rb"),
        "mean_executed_rb_train_rollouts": rb_exec_sum / max(1, rb_exec_n),
        "p_rb_eq0_train_rollouts": rb0_n / max(1, rb_exec_n),
        "std_dn_train_rollouts_mean_of_per_update_std": (
            float(np.mean(dn_stds)) if dn_stds else 0.0),
        "mean_abs_dn_train_rollouts": (
            float(np.mean(dn_abs_means)) if dn_abs_means else 0.0),
        "median_kl_rb": _med("kl_rb"), "median_kl_node": _med("kl_node"),
        "mean_kl_rb": _mean("kl_rb"), "mean_kl_node": _mean("kl_node"),
        "median_clipfrac_rb": _med("clipfrac_rb"),
        "median_clipfrac_node": _med("clipfrac_node"),
        "mean_clipfrac_rb": _mean("clipfrac_rb"),
        "mean_clipfrac_node": _mean("clipfrac_node"),
        "mean_pg_rb": _mean("pg_rb"), "mean_pg_node": _mean("pg_node"),
        "mean_ev_global": _mean("ev_global"), "mean_ev_node": _mean("ev_node"),
        "mean_ev_A": _mean("ev_A"), "mean_ev_B": _mean("ev_B"),
        "median_ev_global": _med("ev_global"), "median_ev_node": _med("ev_node"),
        "median_ev_A": _med("ev_A"), "median_ev_B": _med("ev_B"),
        "mean_std_dn_train": _mean("std_dn_train"),
        "mean_std_dn_det_cadence": _mean("std_dn_det"),
        "mean_std_dn_det_every_step": (
            float(np.mean([r["std_dn_det_every_step"] for r in traj
                           if r["std_dn_det_every_step"] is not None]))
            if any(r["std_dn_det_every_step"] is not None for r in traj) else None),
        "kl_last": traj[-1]["kl"] if traj else 0.0,
        "total_grad_steps": int(total_grad_steps),
        "n_nan_updates": int(n_nan),
        "n_updates_done": int(len(traj)),
        "evals_cadence": evals_cad,
        "evals_every_step": evals_every,
        "checkpoint_updates": checkpoint_set,
        "best_trained": best_ev,
        "best_overall_incl_step0": best_overall,
        "final_cadence": final_cad,
        "final_every_step": final_ev,
        "final": final_cad,
        "final_alias_note": ("final == final_cadence (training-cadence-matched det eval); "
                             "final_every_step is the every-step deploy-check det eval"),
        "knockout_attribution_final": attribution,
        "trajectory": traj,
        "wall_time_s": float(time.time() - t_run0),
    }
    del net, opt, pop, env
    gc.collect()
    return res


def rss_mb():
    try:
        import psutil
        return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="A", choices=["A", "B", "smoke"])
    ap.add_argument("--updates", type=int, default=DEFAULT_UPDATES,
                    help=f"PPO updates per run (default: {DEFAULT_UPDATES})")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--variant", default="full",
                    help="PPONet variant (full | global_gru_only | no_gru_mlp); default full")
    ap.add_argument("--antithetic", dest="antithetic", action="store_true",
                    default=ANTITHETIC_DEFAULT,
                    help="enable antithetic pairing (E/2 pairs); default OFF "
                         f"({E_DEFAULT} independent i.i.d. rollouts)")
    ap.add_argument("--no-antithetic", dest="antithetic", action="store_false",
                    help="disable antithetic pairing (default; explicit no-op)")
    ap.add_argument("--every-step-eval", default="every",
                    choices=["checkpoints", "every"],
                    help="every-step det_eval schedule: every update (default) "
                         "or checkpoints only")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    antithetic = bool(args.antithetic)
    updates = int(args.updates)
    if updates < 0:
        raise SystemExit(f"--updates must be >= 0, got {updates}")

    if args.out:
        out_path = Path(args.out)
    elif args.track == "smoke":
        out_path = ROOT / "v2" / "reports" / "v214_smoke_receipt.json"
    else:
        out_path = ROOT / "v2" / "reports" / f"v214_pol_track{args.track}.json"

    contract = require_trainer_contract()
    probe_cache = probe_trainer_api()
    trainer_default_epochs = int(getattr(T, "EPOCHS", EPOCHS))
    trainer_default_mb = int(getattr(T, "MB", MB))
    lambda_before = float(getattr(T, "LAMBDA", 0.99))
    gamma_before = float(getattr(T, "GAMMA", 1.0))
    T.EPOCHS = EPOCHS
    T.MB = MB
    n_chunks = max(1, (TT // SEQ) * E_DEFAULT)
    minibatches_per_epoch = max(1, -(-n_chunks // max(1, int(T.MB))))
    steps_per_update = int(T.EPOCHS) * minibatches_per_epoch

    print(f"[contract] V2.1.4 trainer API OK: collect_kw="
          f"{[k for k in REQUIRED_COLLECT_KW if k in contract['collect_rollout_params']]} "
          f"update_kw={[k for k in REQUIRED_UPDATE_KW if k in contract['update_params']]} "
          f"rollout_fields={contract['rollout_fields']}", flush=True)
    print(f"[config] track={args.track} updates={updates} seed={args.seed} E={E_DEFAULT} "
          f"pairs={(E_DEFAULT // 2) if antithetic else 0} "
          f"independent_iid_rollouts={E_DEFAULT if not antithetic else E_DEFAULT // 2} "
          f"cadence_rb={CADENCE_RB} cadence_node={CADENCE_NODE} "
          f"reward_mode={REWARD_MODE} adv_mode={ADV_MODE} antithetic={antithetic} "
          f"every_step_eval={args.every_step_eval} "
          f"gamma={GAMMA} gae_lambda={GAE_LAMBDA} EPOCHS={T.EPOCHS} MB={T.MB} "
          f"steps/update(nominal)={steps_per_update}", flush=True)

    report = {
        "title": "V2.1.4b STEP1 proof-of-life (cadence + terminal_sla + group_mc)",
        "module": "v214_proof_of_life",
        "config": {
            "track": args.track, "updates": updates, "seed": args.seed,
            "E": E_DEFAULT,
            "n_antithetic_pairs": (E_DEFAULT // 2) if antithetic else 0,
            "E_independent_rollouts": E_DEFAULT if not antithetic else E_DEFAULT // 2,
            "group_mean_centered_envs": E_DEFAULT,
            "T_rollout": TT, "alive_macro_steps": ALIVE_MACRO_STEPS,
            "seq_len": SEQ,
            "cadence_rb": CADENCE_RB, "cadence_node": CADENCE_NODE,
            "decision_ticks_expected_per_episode": {
                "rb": EXPECTED_DEC_RB_PER_ENV, "node": EXPECTED_DEC_NODE_PER_ENV},
            "decision_counts_basis": (
                "alive pre-done steps t < 1310 only (t=1310,1311 masked tail); "
                f"E=8 -> rb rows={EXPECTED_DEC_RB_PER_ENV * E_DEFAULT}, "
                f"node rows={EXPECTED_DEC_NODE_PER_ENV * E_DEFAULT}"),
            "expected_dec_rb_rows_E8": EXPECTED_DEC_RB_PER_ENV * E_DEFAULT,
            "expected_dec_node_rows_E8": EXPECTED_DEC_NODE_PER_ENV * E_DEFAULT,
            "gamma": GAMMA, "gae_lambda": GAE_LAMBDA,
            "epochs": int(T.EPOCHS), "minibatch_chunks": int(T.MB),
            "epochs_requested": EPOCHS, "minibatch_requested": MB,
            "trainer_default_epochs": trainer_default_epochs,
            "trainer_default_minibatch_chunks": trainer_default_mb,
            "trainer_gamma_before": gamma_before,
            "trainer_lambda_before": lambda_before,
            "n_chunks": n_chunks,
            "minibatches_per_epoch": minibatches_per_epoch,
            "steps_per_update_nominal": steps_per_update,
            "reward_mode": REWARD_MODE,
            "adv_mode": ADV_MODE,
            "antithetic_pairs": antithetic,
            "antithetic_mode": (
                f"{E_DEFAULT} independent i.i.d. rollouts (antithetic OFF)"
                if not antithetic else
                f"{E_DEFAULT // 2} antithetic pairs ({E_DEFAULT} envs)"),
            "ent_coef": f"{ENT_START} -> {ENT_END} linear",
            "variant": args.variant,
            "ticks": TICKS,
            "device": "cpu",
            "torch_threads": 2,
            "checkpoint_updates": sorted(
                {0} | {c for c in CHECKPOINTS if 0 < c <= updates} | {updates}),
            "checkpoints_marked_in_evals": True,
            "every_step_eval_mode": args.every_step_eval,
            "eval_schedule": (
                "det_eval cadence-matched (cadence_rb=131,cadence_node=64) after EVERY update; "
                "det_eval every-step (cadence 1/1) also after EVERY update when "
                f"mode=every (mode={args.every_step_eval}), else at step0 + checkpoints "
                f"{sorted({0} | {c for c in CHECKPOINTS if 0 < c <= updates} | {updates})}; "
                "both recorded as eval_cadence and eval_every_step with flat "
                "eval_cadence_* and eval_every_step_* keys"),
            "env_reset_policy": "fresh full episode reset at START of every update",
            "rew_scale_module_default": probe_cache["rew_scale_module_default"],
            "contract_checks": {
                "collect_rollout_params": contract["collect_rollout_params"],
                "update_params": contract["update_params"],
                "rollout_fields": contract["rollout_fields"],
                "rollout_has_MU_RB": contract["rollout_has_MU_RB"],
                "rollout_has_RB_EXEC": contract["rollout_has_RB_EXEC"],
                "collect_accepts_cadence_rb": probe_cache["collect_accepts_cadence_rb"],
                "collect_accepts_cadence_node": probe_cache["collect_accepts_cadence_node"],
                "collect_accepts_antithetic_pairs": probe_cache["collect_accepts_antithetic_pairs"],
                "collect_accepts_reward_mode": probe_cache["collect_accepts_reward_mode"],
                "update_accepts_gae_lambda": probe_cache["update_accepts_gae_lambda"],
                "update_accepts_gamma": probe_cache["update_accepts_gamma"],
                "update_accepts_adv_mode": probe_cache["update_accepts_adv_mode"],
                "pponet_default_sigma_rb": probe_cache.get("pponet_default_sigma_rb"),
                "sigma_rb_default_eq_0.20": probe_cache.get("sigma_rb_default_eq_0.20"),
                "lambda_override_mode": (
                    "passed via update kwarg gae_lambda=1.0 AND module LAMBDA forced to 1.0 "
                    "for each update call then restored"),
                "gamma_override_mode": (
                    "passed via update kwarg gamma=1.0 AND module GAMMA forced to 1.0 "
                    "for each update call then restored"),
                "adv_mode_override_mode": (
                    "passed via update kwarg adv_mode='group_mc'"),
                "reward_mode_collect": REWARD_MODE,
                "cadence_rb_collect": CADENCE_RB,
                "cadence_node_collect": CADENCE_NODE,
                "antithetic_pairs_collect": antithetic,
                "group_mean_centered_envs": E_DEFAULT,
            },
        },
        "trainer_api_probe": probe_cache,
        "method_notes": [
            "V2.1.4 trainer path called verbatim via inspect-verified kwargs "
            "(collect_rollout cadence_rb/cadence_node/antithetic_pairs/reward_mode; "
            "update gae_lambda/gamma/adv_mode); missing kwargs raise, never fallback.",
            "T=1312 (=41*32; 1310 live macros + 2 masked tail steps); rollout "
            f"antithetic_pairs={antithetic} -> "
            + (f"{E_DEFAULT} independent i.i.d. rollouts, group_mc centers across all "
               f"E={E_DEFAULT}" if not antithetic
               else f"{E_DEFAULT // 2} antithetic pairs, group_mc centers across all "
                    f"E={E_DEFAULT}")
            + "; seq_len=32, gamma=1.0, gae_lambda=1.0 (module LAMBDA/GAMMA also "
            "forced to 1.0 per update and restored), EPOCHS=4, MB=64 chunks "
            f"(nominal {steps_per_update} grad steps/update; actual n_steps recorded).",
            "Env is reset to a FRESH full episode at the START of EVERY update.",
            "det_eval every-step (cadence 1/1) = deploy check; det_eval cadence-matched "
            "(M_rb=131, M_node=64) holds the deterministic residual mu_rb / delta_n / "
            "delta_b across each block. Step-0 zero-init SLA equals RPQ exactly "
            "(asserted diff == 0.0 for BOTH modes).",
            "eval_cadence runs after EVERY update; eval_every_step runs after EVERY "
            f"update when --every-step-eval every (mode={args.every_step_eval}); "
            "both logged per update as eval_cadence / eval_every_step and as flat "
            "eval_cadence_* / eval_every_step_* keys, with all pillars + diagnostics.",
            "mean_mu_rb_det / mean_rb_det / p_rb_eq0_det / std_dn_det in trajectory = "
            "cadence-matched det eval (training cadence); *_every_step fields and "
            "eval_every_step_* keys = every-step det eval.",
            "D2 expected decision rows count only alive pre-done steps t < 1310: "
            f"rb={EXPECTED_DEC_RB_PER_ENV}/env -> {EXPECTED_DEC_RB_PER_ENV * E_DEFAULT} "
            f"rows @E=8; node={EXPECTED_DEC_NODE_PER_ENV}/env -> "
            f"{EXPECTED_DEC_NODE_PER_ENV * E_DEFAULT} rows @E=8 (t=1310,1311 masked tail).",
            "node_only runs use PPONet(freeze_rb_head=True) when supported (mu_rb==0, "
            "deterministic rb==rb_base); fallback recorded per run.",
            "Knockout attribution at final checkpoint on every Joint run: full vs "
            "rb_only (dn=db=0) vs node_only (mu_rb=0) under BOTH cadence-matched and "
            "every-step det eval (knockout_attribution_final.cadence / .every_step, "
            "each with deltas vs full and vs RPQ); legacy top-level every-step fields "
            "retained.",
            "worst/mean age = max/mean final shadow head ages over active nodes; "
            "pillars are the exact pillar_* fields of unified_batch.metrics.",
        ],
        "runs": [],
    }

    t_start = time.time()

    def _write(status):
        report["status"] = status
        report["wall_time_s"] = float(time.time() - t_start)
        report["rss_mb_at_write"] = rss_mb()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=1, default=str))
        os.replace(tmp, out_path)

    def _restore_trainer_module():
        T.EPOCHS = trainer_default_epochs
        T.MB = trainer_default_mb
        T.LAMBDA = lambda_before
        T.GAMMA = gamma_before

    try:
        for spec in TRACKS[args.track]:
            ep_path = locate(spec["suite"], spec["ep"])
            rpq = det_eval(None, ep_path, spec["cond"], "rpq")
            rpq["cache_rule_proactive_sla"] = None
            rpq["cache_diff_vs_det_rpq"] = None
            print(f"[{spec['id']}] RPQ det SLA={rpq['slaV3']:.6f}", flush=True)
            res = train_run(spec, ep_path, rpq, updates, args.seed, args.variant,
                            args.every_step_eval, antithetic=antithetic)
            report["runs"].append(res)
            _write("PARTIAL")
            print(f"[{spec['id']}] final cadence SLA="
                  f"{res['final_cadence']['slaV3']:.4f} every_step SLA="
                  f"{res['final_every_step']['slaV3']:.4f} "
                  f"best_trained@{res['best_trained']['update']}="
                  f"{res['best_trained']['slaV3']:.4f} RPQ={rpq['slaV3']:.4f} "
                  f"mean_mu_rb_det(cad)={res['final_cadence']['mean_mu_rb']:+.4f} "
                  f"mean_mu_rb_det(every)={res['final_every_step']['mean_mu_rb']:+.4f} "
                  f"n_nan={res['n_nan_updates']}", flush=True)

        _restore_trainer_module()
        report["config"]["trainer_module_after_run"] = {
            "EPOCHS": int(getattr(T, "EPOCHS", -1)),
            "MB": int(getattr(T, "MB", -1)),
            "LAMBDA": float(getattr(T, "LAMBDA", float("nan"))),
            "GAMMA": float(getattr(T, "GAMMA", float("nan"))),
            "restored_to_defaults": bool(
                int(getattr(T, "EPOCHS", -1)) == trainer_default_epochs
                and int(getattr(T, "MB", -1)) == trainer_default_mb
                and float(getattr(T, "LAMBDA", float("nan"))) == lambda_before
                and float(getattr(T, "GAMMA", float("nan"))) == gamma_before),
        }
        report["summary_table"] = [
            {"id": r["id"], "mode": r["mode"], "cond": r["cond"],
             "reward_mode": r["reward_mode"], "adv_mode": r["adv_mode"],
             "cadence_rb": r["cadence_rb"], "cadence_node": r["cadence_node"],
             "antithetic_pairs": r["antithetic_pairs"], "E": r["E"],
             "rpq_step0_sla": r["rpq_step0"]["slaV3"],
             "step0_diff_every_step": r["step0_sla_diff_vs_rpq_every_step"],
             "step0_diff_cadence": r["step0_sla_diff_vs_rpq_cadence"],
             "final_sla_cadence": r["final_cadence"]["slaV3"],
             "final_sla_every_step": r["final_every_step"]["slaV3"],
             "final_pillars_cadence": {
                 k: r["final_cadence"][k] for k in
                 ("pillar_fresh", "pillar_back", "pillar_plr_off",
                  "pillar_plr_on", "pillar_undel", "pillar_plr_total")},
             "final_pillars_every_step": {
                 k: r["final_every_step"][k] for k in
                 ("pillar_fresh", "pillar_back", "pillar_plr_off",
                  "pillar_plr_on", "pillar_undel", "pillar_plr_total")},
             "final_worst_node_age_cadence": r["final_cadence"]["worst_node_age_final"],
             "final_mean_node_age_cadence": r["final_cadence"]["mean_node_age_final"],
             "final_worst_node_age_every_step": r["final_every_step"]["worst_node_age_final"],
             "final_mean_node_age_every_step": r["final_every_step"]["mean_node_age_final"],
             "best_trained_sla_cadence": r["best_trained"]["slaV3"],
             "best_trained_update": r["best_trained"]["update"],
             "final_mean_rb_cadence": r["final_cadence"]["mean_rb"],
             "final_mean_rb_every_step": r["final_every_step"]["mean_rb"],
             "final_mean_mu_rb_cadence": r["final_cadence"]["mean_mu_rb"],
             "final_mean_mu_rb_every_step": r["final_every_step"]["mean_mu_rb"],
             "final_p_rb_eq0_cadence": r["final_cadence"]["p_rb_eq0"],
             "final_p_rb_eq0_every_step": r["final_every_step"]["p_rb_eq0"],
             "final_std_dn_cadence": r["final_cadence"]["std_dn"],
             "final_std_dn_every_step": r["final_every_step"]["std_dn"],
             "knockout": (
                 None if r["knockout_attribution_final"] is None else {
                     "cadence": r["knockout_attribution_final"]["cadence"][
                         "deltas_vs_full_sla"],
                     "every_step": r["knockout_attribution_final"]["every_step"][
                         "deltas_vs_full_sla"],
                     "cadence_vs_rpq": r["knockout_attribution_final"]["cadence"][
                         "deltas_vs_rpq_sla"],
                     "every_step_vs_rpq": r["knockout_attribution_final"]["every_step"][
                         "deltas_vs_rpq_sla"],
                 }),
             "mean_executed_rb_train_rollouts": r["mean_executed_rb_train_rollouts"],
             "p_rb_eq0_train_rollouts": r["p_rb_eq0_train_rollouts"],
             "mean_mu_rb_train_rollouts": r["mean_mu_rb_train_rollouts"],
             "std_dn_train_mean_of_per_update_std":
                 r["std_dn_train_rollouts_mean_of_per_update_std"],
             "median_kl_rb": r["median_kl_rb"], "median_kl_node": r["median_kl_node"],
             "median_clipfrac_rb": r["median_clipfrac_rb"],
             "median_clipfrac_node": r["median_clipfrac_node"],
             "mean_ev_global": r["mean_ev_global"], "mean_ev_node": r["mean_ev_node"],
             "total_grad_steps": r["total_grad_steps"],
             "n_nan_updates": r["n_nan_updates"]}
            for r in report["runs"]]

        if args.track == "smoke":
            report["smoke_gate"] = {r["id"]: _smoke_gate(r) for r in report["runs"]}
        _write("COMPLETE")
    except Exception as exc:
        report["status"] = f"FAILED: {type(exc).__name__}: {exc}"
        try:
            _write(report["status"])
        except Exception:
            pass
        raise
    finally:
        _restore_trainer_module()
    print(json.dumps({"status": report["status"], "out": str(out_path),
                      "wall_time_s": report["wall_time_s"]}, indent=1))


if __name__ == "__main__":
    main()
