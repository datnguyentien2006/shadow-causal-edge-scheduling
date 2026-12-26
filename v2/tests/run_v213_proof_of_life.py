"""V2.1.3 Wave2 Track2B proof-of-life runner (F1/F2/F3).

Trains recurrent PPO on real Val archetypes with the Wave3 trainer
(``v2/train/train_recurrent_ppo.py``; impl-a adds F1 zero rb entropy,
F2 sigma_rb init 0.20, F3 ``update(..., gae_lambda=1.0)``) and records
deterministic SLA_v3 + pillars + ages + Tobit-head diagnostics.

Tracks (episode set / names identical to the v2.1.2 runner):
  Track A: Ep1 v35_val_N6_derated/ep000  Cond A  joint
           Ep2 v35_val_N6_faulty/ep001   Cond A  joint
           Ep2 node_only              Cond A  freeze_rb_head=True (mu_rb==0)
  Track B: Ep3 v35_val_N6_derated/ep000  Cond B  joint
           Ep4 v35_val_N32_faulty/ep001 Cond B  joint
           Ep4 node_only              Cond B  freeze_rb_head=True
  Smoke  : Ep1 joint + Ep2 joint only (use ``--updates 3``); writes
           ``v2/reports/v213_smoke_receipt.json`` with per-update kl_rb /
           kl_node / mean_mu_rb det / mean_rb train / P(rb==0) / SLA evals /
           step0 diff / n_nan so Wave3A can check Ep2 mu_rb < 0 at update 3
           and kl_rb/kl_node > 1e-4.

F3 full-episode rollout config (blueprint v213_w1_blueprint.json):
  T=1312 (=41*32, 1310 live macros + 2 masked tail steps), E=4, seq_len=32,
  gamma=1.0, gae_lambda=1.0, ticks=6550, EPOCHS=6, MB=8, device cpu.
  The env is reset to a FRESH full episode at the START of every update
  (each update = one fresh episode; no reliance on env.tick).

GAE lambda=1.0 handling (documented truthfully in the JSON config):
  * if ``trainer.update`` accepts a ``gae_lambda`` kwarg (inspect), pass
    ``gae_lambda=1.0``;
  * in ALL cases the trainer module ``LAMBDA`` (and ``GAMMA``) are forced to
    1.0 for the duration of the update call and RESTORED afterwards, so
    ``gae`` and ``gae_node`` both see lambda 1.0 even if the kwarg is absent
    or not forwarded to one of the two GAE calls.  ``lambda_mode`` records
    which path was used.

EPOCHS / MB: overridden to 6 / 8 (or --epochs/--minibatch) and restored to
the trainer module defaults after the run; requested/effective/module values
are all recorded.

Deterministic evaluation: det_eval on the exact unified kernel; at step 0 the
fresh zero-init net's deterministic SLA must equal the Rule-Proactive-Queue
(RPQ) SLA with diff == 0.0 exactly (same RPQ path/cache as run_v212; aborts
otherwise).  Full det eval runs after EVERY update (progress visibility);
updates {0,5,10,15,20} are flagged ``checkpoint: true``.

Knockout attribution at the final checkpoint on every Joint run: full
(mu + node) vs rb_only (dn=db=0) vs node_only (mu_rb=0).

Anti-leakage: only v35_val_* episodes; locked splits (test / crossnode /
ghent / iot_sensor) are refused by ``locate``.

Usage:
  .venv_rl\\Scripts\\python.exe v2/tests/run_v213_proof_of_life.py --track A --updates 20 --seed 101
  .venv_rl\\Scripts\\python.exe v2/tests/run_v213_proof_of_life.py --track B --updates 20 --seed 101
  .venv_rl\\Scripts\\python.exe v2/tests/run_v213_proof_of_life.py --track smoke --updates 3
Writes ONLY v2/reports/v213_pol_track{A,B}.json or v213_smoke_receipt.json
(or --out).  No locked splits, no model/trainer edits.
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
E_DEFAULT = 4
TT = 1312            # F3: 41*32, 1310 live macros + 2 masked tail steps
SEQ = 32
ENT_START, ENT_END = 0.0015, 0.0005
DEFAULT_EPOCHS = 6
DEFAULT_MB = 8
GAE_LAMBDA = 1.0
GAMMA = 1.0
CHECKPOINTS = (0, 5, 10, 15, 20)
PILLAR_KEYS = ("slaV3", "pillar_fresh", "pillar_back", "pillar_plr_off",
               "pillar_plr_on", "pillar_undel")
EVAL_FIELDS_IN_TRAJ = (
    "slaV3", "pillar_fresh", "pillar_back", "pillar_plr_off",
    "pillar_plr_on", "pillar_undel", "pillar_plr_total",
    "worst_node_age_final", "mean_node_age_final",
    "mean_rb", "mean_mu_rb", "p_rb_eq0", "std_dn", "mean_abs_dn",
)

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
    probe = {
        "PPONet_params": _params(T.PPONet.__init__),
        "collect_rollout_params": _params(T.collect_rollout),
        "update_params": update_params,
        "dist_logp_parts_params": _params(T.dist_logp_parts),
        "chunk_eval_factored_params": _params(T.chunk_eval_factored),
        "has_tobit_helpers": [n for n in dir(T) if "tobit" in n.lower() or "censor" in n.lower()],
        "pponet_default_sigma_rb": sigma_rb_default,
        "pponet_default_sigma_node": sigma_node_default,
        "pponet_log_std_rb_default": log_std_rb_default,
        "pponet_log_std_node_default": log_std_node_default,
        # log_std_rb (float32 param) exp -> 0.19999998807907104; 1e-6 tol.
        "sigma_rb_default_eq_0.20": (
            isinstance(sigma_rb_default, float) and abs(sigma_rb_default - 0.20) < 1e-6),
        "update_accepts_gae_lambda": "gae_lambda" in update_params,
        "update_accepts_gamma": "gamma" in update_params,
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


def det_eval(net, ep_path, cond, mode="full"):
    """Deterministic single-episode eval on the exact unified kernel.

    mode: full | rb_only (dn=db=0) | node_only (mu_rb forced 0 => rb=rb_base)
          | rpq (no actor; rb_base_np on causal obs, dn=db=0).
    Wave2+ action read: mu = mu_rb or resid_rb alias; m = rb_latent_mean
    or rb_base+mu; deterministic executed rb = clip(m, 0, 0.45).
    """
    kw = EV._cond_kw(cond)
    env = VecEdgeEnv(n_envs=1, n_max=64, ticks=TICKS)
    env.reset_from_v1_paths([(ep_path, kw)])
    Ne = env._ub.n_max
    Neff = getattr(env, "_n_eff", Ne)
    ema, prev, h = _fresh_state(env)
    rb_hist, mu_hist, dn_hist = [], [], []
    actor = None if (net is None or mode == "rpq") else net.actor
    with torch.no_grad():
        for _ in range(TICKS // 5 + 5):
            if bool(env.done_flag.all()):
                break
            g, x = EV.obs_from_env(env, ema, prev)
            mask = env.node_mask[:, :Ne].astype(np.float64)
            if mode == "rpq":
                rb_base = np.asarray(rb_base_np(g, x, mask)).reshape(-1)
                rb_det = np.clip(rb_base, 0.0, 0.45)
                mu_rb = np.zeros_like(rb_det)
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
                if "rb_latent_mean" in out:
                    m_lat = out["rb_latent_mean"].cpu().numpy().reshape(-1).astype(np.float64)
                else:
                    m_lat = rb_base + mu_rb
                if mode == "node_only":
                    rb_det = np.clip(rb_base, 0.0, 0.45)
                elif "rb_det" in out:
                    rb_det = np.clip(out["rb_det"].cpu().numpy().reshape(-1).astype(np.float64),
                                     0.0, 0.45)
                else:
                    rb_det = np.clip(m_lat, 0.0, 0.45)
                dn = out["delta_n"].cpu().numpy().astype(np.float64)
                db = out["delta_b"].cpu().numpy().astype(np.float64)
                if mode == "rb_only":
                    dn = np.zeros_like(dn)
                    db = np.zeros_like(db)
            delta_rb = rb_det - 0.20
            rb_hist.append(float(rb_det[0]))
            # Effective mu: forced 0 under node_only (rb == rb_base).
            mu_hist.append(0.0 if mode == "node_only" else float(mu_rb[0]))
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
    out["p_rb_eq0"] = float(np.mean([v == 0.0 for v in rb_hist])) if rb_hist else 0.0
    out["std_dn"] = float(np.std(dn_hist)) if dn_hist else 0.0
    out["mean_abs_dn"] = float(np.mean(dn_hist)) if dn_hist else 0.0
    out["mode"] = mode
    del env
    gc.collect()
    return out


def _rollout_exec_rb(ro, tobit):
    """Executed rb array from a rollout, Wave2+ first with legacy fallbacks."""
    if hasattr(ro, "RB_EXEC"):
        return np.asarray(ro.RB_EXEC, dtype=np.float64), "rollout.RB_EXEC"
    if tobit:
        return np.clip(np.asarray(ro.U_RB, dtype=np.float64), 0.0, 0.45), "clip(latent U_RB)"
    return np.clip(np.asarray(ro.RB_BASE, dtype=np.float64)
                   + np.asarray(ro.U_RB, dtype=np.float64), 0.0, 0.45), "clip(RB_BASE+U_RB)"


def _lambda_mode_desc(params):
    if "gae_lambda" in params:
        return ("update kwarg gae_lambda=1.0 + module LAMBDA forced to 1.0 "
                "during call and restored after")
    return ("update has no gae_lambda kwarg: module LAMBDA forced to 1.0 "
            "during call and restored after")


def _gamma_mode_desc(params):
    if "gamma" in params:
        return ("update kwarg gamma=1.0 + module GAMMA forced to 1.0 "
                "during call and restored after")
    return ("update has no gamma kwarg: module GAMMA forced to 1.0 "
            "during call and restored after")


def call_update(net, opt, pop, ro, ent_coef, progress):
    """trainer.update with gamma=1.0 / gae_lambda=1.0 enforced (F3).

    Passes ``gae_lambda`` / ``gamma`` kwargs only if the update signature
    accepts them; in all cases the trainer module LAMBDA/GAMMA are forced to
    1.0 for the duration of the call and restored in a finally block.
    Returns (stats, lambda_mode, gamma_mode).
    """
    params = list(inspect.signature(T.update).parameters)
    kwargs = {}
    if "gae_lambda" in params:
        kwargs["gae_lambda"] = GAE_LAMBDA
    if "gamma" in params:
        kwargs["gamma"] = GAMMA
    lam_mode = _lambda_mode_desc(params)
    gamma_mode = _gamma_mode_desc(params)
    prev_lam = float(getattr(T, "LAMBDA"))
    prev_gam = float(getattr(T, "GAMMA"))
    T.LAMBDA = GAE_LAMBDA
    T.GAMMA = GAMMA
    try:
        st = T.update(net, opt, pop, ro, SEQ, ent_coef, progress, device="cpu", **kwargs)
    finally:
        T.LAMBDA = prev_lam
        T.GAMMA = prev_gam
    return st, lam_mode, gamma_mode


def train_run(spec, ep_path, rpq_step0, updates, seed, variant):
    freeze_rb = spec["mode"] == "node_only"
    t_run0 = time.time()
    net, freeze_impl = make_net(seed, freeze_rb=freeze_rb, variant=variant)
    opt = fresh_opt(net)
    pop = T.PopArt()
    tobit = bool(probe_cache["has_tobit_helpers"]) or "m_rb" in probe_cache["dist_logp_parts_params"]
    # Step-0 RPQ equivalence (exact 0.0 assert, per dispatch).
    step0 = det_eval(net, ep_path, spec["cond"], "full")
    step0_diff = abs(step0["slaV3"] - rpq_step0["slaV3"])
    print(f"[{spec['id']}] step0 SLA={step0['slaV3']:.6f} RPQ={rpq_step0['slaV3']:.6f} "
          f"diff={step0_diff:.3e} freeze={freeze_impl} "
          f"sigma_rb0={float(net.stds()[0].reshape(-1)[0]):.6f}", flush=True)
    assert step0_diff == 0.0, (
        f"step0 RPQ equivalence FAIL {spec['id']}: net0={step0['slaV3']} "
        f"rpq={rpq_step0['slaV3']} diff={step0_diff} (expected exactly 0.0)")

    kw = EV._cond_kw(spec["cond"])
    env = VecEdgeEnv(n_envs=E_DEFAULT, n_max=64, ticks=TICKS)
    env.reset_from_v1_paths([(ep_path, kw)] * E_DEFAULT)
    ema, prev, h = _fresh_state(env)
    checkpoint_set = sorted({0} | {c for c in CHECKPOINTS if 0 < c <= updates} | {updates})
    evals = [dict(step0, update=0, checkpoint=True)]
    traj = []
    exec_formula = None
    _uparams = list(inspect.signature(T.update).parameters)
    lam_mode = _lambda_mode_desc(_uparams)
    gamma_mode = _gamma_mode_desc(_uparams)
    rb_exec_sum = rb_exec_n = rb0_n = 0
    mu_sum = mu_n = 0
    dn_stds, dn_abs_means = [], []
    n_nan = 0
    total_grad_steps = 0
    for it in range(updates):
        t_upd0 = time.time()
        # Fresh full episode at the START of every update (F3 rollout math).
        env.reset_from_v1_paths([(ep_path, kw)] * E_DEFAULT)
        ema, prev, h = _fresh_state(env)
        net.eval()
        ro, h = T.collect_rollout(net, env, None, 2, TT, E_DEFAULT, ema, prev, h)
        net.train()
        progress = it / max(1, updates)
        ent_coef = ENT_START - (ENT_START - ENT_END) * progress
        rb_exec, formula = _rollout_exec_rb(ro, tobit)
        exec_formula = formula
        upd_mean_rb = float(rb_exec.mean()) if rb_exec.size else 0.0
        upd_p0 = float((rb_exec == 0.0).mean()) if rb_exec.size else 0.0
        rb_exec_sum += float(rb_exec.sum())
        rb_exec_n += int(rb_exec.size)
        rb0_n += int((rb_exec == 0.0).sum())
        if hasattr(ro, "MU_RB"):
            mu_sum += float(np.asarray(ro.MU_RB, dtype=np.float64).sum())
            mu_n += int(np.asarray(ro.MU_RB).size)
        upd_std_dn = 0.0
        upd_abs_dn = 0.0
        msk = ro.MASK > 0
        if msk.any():
            dn_c = np.clip(ro.U_DN, -2.0, 2.0)
            upd_std_dn = float(dn_c[msk].std())
            upd_abs_dn = float(np.abs(dn_c[msk]).mean())
            dn_stds.append(upd_std_dn)
            dn_abs_means.append(upd_abs_dn)
        rollout_wall = time.time() - t_upd0
        st, lam_mode, gamma_mode = call_update(net, opt, pop, ro, ent_coef, progress)
        update_wall = time.time() - t_upd0 - rollout_wall
        rec = {
            "update": it + 1,
            "kl": float(st.get("kl", 0.0)),
            "kl_rb": float(st.get("kl_rb", st.get("kl", 0.0))),
            "kl_node": float(st.get("kl_node", 0.0)),
            "clipfrac": float(st.get("clipfrac", 0.0)),
            "clipfrac_rb": float(st.get("clipfrac_rb", st.get("clipfrac", 0.0))),
            "clipfrac_node": float(st.get("clipfrac_node", 0.0)),
            "ev_global": float(st.get("ev_global", 0.0)),
            "ev_node": float(st.get("ev_node", 0.0)),
            "ev_A": float(st.get("ev_A", 0.0)),
            "ev_B": float(st.get("ev_B", 0.0)),
            "loss": float(st.get("loss", 0.0)),
            "n_steps": int(round(float(st.get("n_steps", 0.0)))),
            "stop_rb": float(st.get("stop_rb", 0.0)),
            "stop_node": float(st.get("stop_node", 0.0)),
            "rew_sum_mean": float(ro.REW.sum(0).mean()),
            "executed_rb_formula": formula,
            "mean_rb_train": upd_mean_rb,
            "p_rb_eq0_train": upd_p0,
            "std_dn_train": upd_std_dn,
            "mean_abs_dn_train": upd_abs_dn,
            "mean_mu_rb_train": (float(np.mean(ro.MU_RB)) if hasattr(ro, "MU_RB") else None),
            "rollout_env_step_s": float(ro.timing.get("env_step_s", 0.0)),
            "rollout_infer_s": float(ro.timing.get("rollout_infer_s", 0.0)),
            "rollout_wall_s": float(rollout_wall),
            "ppo_update_s": float(update_wall),
        }
        total_grad_steps += rec["n_steps"]
        finite = all(math.isfinite(v) for k, v in rec.items()
                     if isinstance(v, float))
        finite = finite and bool(np.all(np.isfinite(ro.REW))) and bool(np.all(np.isfinite(ro.U_RB)))
        rec["finite"] = bool(finite)
        if not finite:
            n_nan += 1
        del ro

        # Full deterministic eval after EVERY update (progress + gate metrics).
        t_ev0 = time.time()
        ev = det_eval(net, ep_path, spec["cond"], "full")
        ev["update"] = it + 1
        ev["checkpoint"] = bool((it + 1) in checkpoint_set)
        eval_wall = time.time() - t_ev0
        evals.append(ev)
        for _k in EVAL_FIELDS_IN_TRAJ:
            rec[f"eval_{_k}"] = float(ev[_k])
        rec["mean_mu_rb_det"] = float(ev["mean_mu_rb"])
        rec["mean_rb_det"] = float(ev["mean_rb"])
        rec["p_rb_eq0_det"] = float(ev["p_rb_eq0"])
        rec["std_dn_det"] = float(ev["std_dn"])
        rec["eval_wall_s"] = float(eval_wall)
        rec["checkpoint"] = bool((it + 1) in checkpoint_set)
        rec["wall_s"] = float(time.time() - t_run0)
        rec["update_wall_s"] = float(rec["wall_s"] - (traj[-1]["wall_s"] if traj else 0.0))
        rec["eval"] = dict(ev)
        traj.append(rec)
        print(f"[{spec['id']}] upd {it+1}/{updates} wall={rec['wall_s']:.1f}s "
              f"evalSLA={ev['slaV3']:.4f} mu_rb(det)={ev['mean_mu_rb']:+.4f} "
              f"mean_rb(det/train)={ev['mean_rb']:.4f}/{upd_mean_rb:.4f} "
              f"P0(det/train)={ev['p_rb_eq0']:.3f}/{upd_p0:.3f} "
              f"std_dn(train/det)={upd_std_dn:.4f}/{ev['std_dn']:.4f} "
              f"kl_rb={rec['kl_rb']:.5f} kl_node={rec['kl_node']:.5f} "
              f"EV={rec['ev_global']:.4f} n_steps={rec['n_steps']} "
              f"upd_wall_s={rec['update_wall_s']:.1f}", flush=True)

    final_ev = evals[-1]
    trained_evals = [e for e in evals if e["update"] > 0] or evals
    best_ev = min(trained_evals, key=lambda d: d["slaV3"])
    best_overall = min(evals, key=lambda d: d["slaV3"])

    def _med(key):
        return float(np.median([r[key] for r in traj])) if traj else 0.0

    def _mean(key):
        return float(np.mean([r[key] for r in traj])) if traj else 0.0

    attribution = None
    if spec["mode"] == "joint":
        attribution = {
            "full": dict(final_ev),
            "rb_only": dict(det_eval(net, ep_path, spec["cond"], "rb_only"), update=updates),
            "node_only": dict(det_eval(net, ep_path, spec["cond"], "node_only"), update=updates),
        }
        attribution["deltas_vs_full_sla"] = {
            "rb_only_minus_full": attribution["rb_only"]["slaV3"] - final_ev["slaV3"],
            "node_only_minus_full": attribution["node_only"]["slaV3"] - final_ev["slaV3"],
            "rb_only_minus_rpq": attribution["rb_only"]["slaV3"] - rpq_step0["slaV3"],
            "node_only_minus_rpq": attribution["node_only"]["slaV3"] - rpq_step0["slaV3"],
        }
    res = {
        "id": spec["id"], "mode": spec["mode"], "cond": spec["cond"],
        "suite": spec["suite"], "ep": spec["ep"],
        "freeze_rb_head": bool(freeze_rb), "freeze_impl": freeze_impl,
        "rpq_step0": rpq_step0,
        "step0_net": step0,
        "step0_sla_diff_vs_rpq": float(step0_diff),
        "step0_diff_eq_zero": bool(step0_diff == 0.0),
        "executed_rb_formula": exec_formula,
        "lambda_mode": lam_mode,
        "gamma_mode": gamma_mode,
        "mean_mu_rb_train_rollouts": (mu_sum / mu_n) if mu_n else None,
        "mean_mu_rb_note": ("rollout.MU_RB" if mu_n else
                            "rollout does not store MU_RB; use per-update deterministic "
                            "mean_mu_rb in trajectory/evals"),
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
        "mean_ev_global": _mean("ev_global"), "mean_ev_node": _mean("ev_node"),
        "mean_ev_A": _mean("ev_A"), "mean_ev_B": _mean("ev_B"),
        "median_ev_global": _med("ev_global"), "median_ev_node": _med("ev_node"),
        "median_ev_A": _med("ev_A"), "median_ev_B": _med("ev_B"),
        "mean_std_dn_train": _mean("std_dn_train"),
        "mean_std_dn_det": _mean("std_dn_det"),
        "kl_last": traj[-1]["kl"] if traj else 0.0,
        "total_grad_steps": int(total_grad_steps),
        "n_nan_updates": int(n_nan),
        "n_updates_done": int(len(traj)),
        "evals": evals,
        "checkpoint_updates": checkpoint_set,
        "best_trained": best_ev,
        "best_overall_incl_step0": best_overall,
        "final": final_ev,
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


probe_cache = {}


def main():
    global probe_cache
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="A", choices=["A", "B", "smoke"])
    ap.add_argument("--updates", type=int, default=20,
                    help="PPO updates per run (default 20; use '--track smoke --updates 3')")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--variant", default="full",
                    help="PPONet variant (full | global_gru_only | no_gru_mlp); default full")
    ap.add_argument("--epochs", type=int, default=None,
                    help="PPO epochs per update; default 6 (trainer module value recorded)")
    ap.add_argument("--minibatch", type=int, default=None,
                    help="minibatch chunks; default 8 (trainer module value recorded)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.out:
        out_path = Path(args.out)
    elif args.track == "smoke":
        out_path = ROOT / "v2" / "reports" / "v213_smoke_receipt.json"
    else:
        out_path = ROOT / "v2" / "reports" / f"v213_pol_track{args.track}.json"

    probe_cache = probe_trainer_api()
    trainer_default_epochs = int(getattr(T, "EPOCHS", DEFAULT_EPOCHS))
    trainer_default_mb = int(getattr(T, "MB", DEFAULT_MB))
    lambda_before = float(getattr(T, "LAMBDA", 0.99))
    gamma_before = float(getattr(T, "GAMMA", 1.0))
    T.EPOCHS = int(args.epochs) if args.epochs is not None else DEFAULT_EPOCHS
    T.MB = int(args.minibatch) if args.minibatch is not None else DEFAULT_MB
    n_chunks = max(1, (TT // SEQ) * E_DEFAULT)
    minibatches_per_epoch = max(1, -(-n_chunks // max(1, int(T.MB))))
    steps_per_update = int(T.EPOCHS) * minibatches_per_epoch

    # Contract readiness signals (recorded; Wave3A/Wave4 gate on these).
    print(f"[contract] PPONet default sigma_rb={probe_cache.get('pponet_default_sigma_rb')} "
          f"(expect 0.20) update_accepts_gae_lambda="
          f"{probe_cache.get('update_accepts_gae_lambda')} "
          f"trainer_module LAMBDA={lambda_before} GAMMA={gamma_before} "
          f"EPOCHS={trainer_default_epochs} MB={trainer_default_mb} -> "
          f"run EPOCHS={T.EPOCHS} MB={T.MB} steps/update(nominal)={steps_per_update}",
          flush=True)

    cache = {}
    try:
        cache = EV.load_cache(ROOT / "v2" / "runs" / "__proof_of_life_cache__")
    except Exception as exc:  # noqa: BLE001
        print(f"[proof] baseline cache unavailable ({type(exc).__name__}: {exc}); "
              "RPQ from det_eval rpq mode only", flush=True)

    track_title = "smoke" if args.track == "smoke" else f"Track {args.track}"
    report = {
        "title": f"V2.1.3 Wave2 {track_title} proof-of-life (F1/F2/F3)",
        "config": {
            "track": args.track, "updates": args.updates, "seed": args.seed,
            "E": E_DEFAULT, "T_rollout": TT, "seq_len": SEQ,
            "gamma": GAMMA, "gae_lambda": GAE_LAMBDA,
            "epochs": int(T.EPOCHS), "minibatch_chunks": int(T.MB),
            "epochs_requested": args.epochs, "minibatch_requested": args.minibatch,
            "epochs_default": DEFAULT_EPOCHS, "minibatch_default": DEFAULT_MB,
            "trainer_default_epochs": trainer_default_epochs,
            "trainer_default_minibatch_chunks": trainer_default_mb,
            "trainer_gamma_before": gamma_before,
            "trainer_lambda_before": lambda_before,
            "n_chunks": n_chunks,
            "minibatches_per_epoch": minibatches_per_epoch,
            "steps_per_update_nominal": steps_per_update,
            "ent_coef": f"{ENT_START} -> {ENT_END} linear",
            "variant": args.variant,
            "ticks": TICKS,
            "device": "cpu",
            "torch_threads": 2,
            "checkpoint_updates": sorted(
                {0} | {c for c in CHECKPOINTS if 0 < c <= args.updates} | {args.updates}),
            "checkpoints_marked_in_evals": True,
            "eval_schedule": "deterministic full det_eval after EVERY update + step0",
            "env_reset_policy": "fresh full episode reset at START of every update",
            "rew_scale_module_default": probe_cache["rew_scale_module_default"],
            "contract_checks": {
                "pponet_default_sigma_rb": probe_cache.get("pponet_default_sigma_rb"),
                "sigma_rb_default_eq_0.20": probe_cache.get("sigma_rb_default_eq_0.20"),
                "update_accepts_gae_lambda": probe_cache.get("update_accepts_gae_lambda"),
                "update_accepts_gamma": probe_cache.get("update_accepts_gamma"),
                "lambda_override_mode": (
                    "passed via update kwarg gae_lambda=1.0 AND module LAMBDA forced to 1.0 "
                    "for each update call then restored"
                    if probe_cache.get("update_accepts_gae_lambda") else
                    "update has no gae_lambda kwarg: module LAMBDA forced to 1.0 for each "
                    "update call then restored"),
                "gamma_override_mode": (
                    "passed via update kwarg gamma=1.0 AND module GAMMA forced to 1.0 "
                    "for each update call then restored"
                    if probe_cache.get("update_accepts_gamma") else
                    "update has no gamma kwarg: module GAMMA forced to 1.0 for each "
                    "update call then restored"),
            },
        },
        "trainer_api_probe": probe_cache,
        "method_notes": [
            "Update path = trainer.update verbatim (V2.1.3 trainer: F1 zero rb-head "
            "entropy, F2 sigma_rb init 0.20, F3 lambda=1.0 path; trainer-side changes "
            "by impl-a).",
            "F3 full-episode config: T=1312 (=41*32; 1310 live macros + 2 masked tail "
            "steps), E=4, seq_len=32, gamma=1.0, gae_lambda=1.0, ticks=6550, EPOCHS=6, "
            "MB=8 (nominal 126 grad steps/update, early-stop may reduce; actual n_steps "
            "recorded per update).",
            "GAE lambda=1.0: passed as update(..., gae_lambda=1.0) when accepted by "
            "inspect.signature; module LAMBDA/GAMMA additionally forced to 1.0 during "
            "each update call and restored after (covers gae and gae_node). Recorded "
            "in config.contract_checks and per-run lambda_mode/gamma_mode.",
            "EPOCHS/MB overridden per config and restored to trainer module defaults "
            "after the run; requested/effective/module values recorded in config.",
            "Env is reset to a FRESH full episode at the START of EVERY update "
            "(each update = one fresh episode; no reliance on env.tick).",
            "node_only runs use PPONet(freeze_rb_head=True) when supported (mu_rb==0 "
            "forever, deterministic rb==rb_base); fallback recorded per run.",
            "Step-0 SLA diff vs RPQ asserted == 0.0 exactly (det_eval full vs rpq mode "
            "on the same kernel path); prebaked cache RPQ cross-checked when present.",
            "Deterministic full det_eval (SLA_v3 + 5 pillars + plr_total + worst/mean "
            "node age + mean_rb/mean_mu_rb/P(rb==0)/std_dn) runs after EVERY update; "
            "updates in checkpoint_updates are flagged checkpoint=true (evals/traj).",
            "Knockout attribution at final checkpoint on every Joint run: full "
            "(mu+node) vs rb_only (dn=db=0) vs node_only (mu_rb=0), deterministic.",
            "best_trained excludes step0; best_overall_incl_step0 includes it.",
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
            cache_key = f"{ep_path.name}|{spec['suite']}|{spec['cond']}"
            cache_rpq = cache.get(cache_key, {}).get("rule_proactive")
            rpq["cache_rule_proactive_sla"] = cache_rpq
            rpq["cache_diff_vs_det_rpq"] = (
                abs(float(cache_rpq) - rpq["slaV3"]) if cache_rpq is not None else None)
            print(f"[{spec['id']}] RPQ det SLA={rpq['slaV3']:.6f} "
                  f"cache={cache_rpq} cache_diff={rpq['cache_diff_vs_det_rpq']}", flush=True)
            res = train_run(spec, ep_path, rpq, args.updates, args.seed, args.variant)
            report["runs"].append(res)
            _write("PARTIAL")
            print(f"[{spec['id']}] final SLA={res['final']['slaV3']:.4f} "
                  f"best_trained@{res['best_trained']['update']}="
                  f"{res['best_trained']['slaV3']:.4f} RPQ={rpq['slaV3']:.4f} "
                  f"mean_mu_rb(det_final)={res['final']['mean_mu_rb']:+.4f} "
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
             "rpq_step0_sla": r["rpq_step0"]["slaV3"],
             "step0_diff": r["step0_sla_diff_vs_rpq"],
             "final_sla": r["final"]["slaV3"],
             "final_pillars": {k: r["final"][k] for k in
                               ("pillar_fresh", "pillar_back", "pillar_plr_off",
                                "pillar_plr_on", "pillar_undel", "pillar_plr_total")},
             "final_worst_node_age": r["final"]["worst_node_age_final"],
             "final_mean_node_age": r["final"]["mean_node_age_final"],
             "best_trained_sla": r["best_trained"]["slaV3"],
             "best_trained_update": r["best_trained"]["update"],
             "final_mean_rb_det": r["final"]["mean_rb"],
             "final_mean_mu_rb_det": r["final"]["mean_mu_rb"],
             "final_p_rb_eq0_det": r["final"]["p_rb_eq0"],
             "final_std_dn_det": r["final"]["std_dn"],
             "mean_executed_rb_train_rollouts": r["mean_executed_rb_train_rollouts"],
             "p_rb_eq0_train_rollouts": r["p_rb_eq0_train_rollouts"],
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
            smoke_gate = {}
            for r in report["runs"]:
                klr = [t["kl_rb"] for t in r["trajectory"]]
                kln = [t["kl_node"] for t in r["trajectory"]]
                smoke_gate[r["id"]] = {
                    "n_updates_done": r["n_updates_done"],
                    "kl_rb_by_update": klr,
                    "kl_node_by_update": kln,
                    "min_kl_rb": min(klr) if klr else None,
                    "min_kl_node": min(kln) if kln else None,
                    "median_kl_rb": r["median_kl_rb"],
                    "median_kl_node": r["median_kl_node"],
                    "kl_rb_gt_1e-4_all_updates": bool(klr and all(v > 1e-4 for v in klr)),
                    "kl_node_gt_1e-4_all_updates": bool(kln and all(v > 1e-4 for v in kln)),
                    "mean_mu_rb_det_by_update": [t["mean_mu_rb_det"] for t in r["trajectory"]],
                    "mean_mu_rb_det_final": r["final"]["mean_mu_rb"],
                    "mu_rb_lt_0_at_final": bool(r["final"]["mean_mu_rb"] < 0.0),
                    "mean_rb_train_by_update": [t["mean_rb_train"] for t in r["trajectory"]],
                    "mean_rb_det_by_update": [t["mean_rb_det"] for t in r["trajectory"]],
                    "p_rb_eq0_train_by_update": [t["p_rb_eq0_train"] for t in r["trajectory"]],
                    "p_rb_eq0_det_by_update": [t["p_rb_eq0_det"] for t in r["trajectory"]],
                    "std_dn_train_by_update": [t["std_dn_train"] for t in r["trajectory"]],
                    "std_dn_det_by_update": [t["std_dn_det"] for t in r["trajectory"]],
                    "slaV3_det_by_update": [t["eval_slaV3"] for t in r["trajectory"]],
                    "step0_sla_diff_vs_rpq": r["step0_sla_diff_vs_rpq"],
                    "step0_diff_eq_zero": r["step0_diff_eq_zero"],
                    "n_nan_updates": r["n_nan_updates"],
                }
            report["smoke_gate"] = smoke_gate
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
