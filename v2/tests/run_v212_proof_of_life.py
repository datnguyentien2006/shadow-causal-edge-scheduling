"""V2.1.2 Wave2 Track2B proof-of-life runner (Tobit r_b, global-credit PPO).

Trains 60 PPO updates (default) on real Val archetypes with the Wave2
trainer (``v2/train/train_recurrent_ppo.py``: Tobit lp_rb via
``dist_logp_parts(..., m_rb=...)``, ``PPONet(freeze_rb_head=...)`` toggle,
global-only credit inside ``trainer.update`` -- Wave2 FIX3 shared A_global,
local blend disabled) and records deterministic SLA_v3 + pillars at
checkpoints {0, 15, 30, 45, 60}.

Tracks (episode sets; the update path is the same Wave2 trainer for both):

  Track A: Ep1 v35_val_N6_derated/ep000  Cond A  joint
           Ep2 v35_val_N6_faulty/ep001   Cond A  joint
           Ep2 node_only              Cond A  freeze_rb_head=True (mu_rb==0)
  Track B: Ep3 v35_val_N6_derated/ep000  Cond B  joint
           Ep4 v35_val_N32_faulty/ep001 Cond B  joint
           Ep4 node_only              Cond B  freeze_rb_head=True

"joint" = both heads train through trainer.update.  "node_only" (training
control) = freeze the r_b head so mu_rb == 0 forever and only dn/db learn.
Knockout attribution on every joint run at the final checkpoint:
full vs rb_only (dn=db=0) vs node_only (mu_rb forced 0, rb == rb_base),
all deterministic through the exact unified kernel.

Step-0 assert: the fresh zero-init net's deterministic SLA must equal the
Rule-Proactive-Queue (RPQ) SLA with diff == 0.0 (RPQ via the same det_eval
kernel path in ``rpq`` mode = rb_base_np on causal obs, mirroring
``eval_val_v2.run_group(baseline="rule_proactive")``; cross-checked against
the prebaked baseline cache value when present).  Any nonzero diff aborts.

Trainer-API adaptation (impl-a landed in parallel; this runner inspects the
API at runtime and degrades gracefully):
  * PPONet ctor kwargs are filtered by inspect.signature (freeze_rb_head is
    passed only if present; otherwise head_rb is zeroed + frozen manually
    and ``net.freeze_rb_head`` is set if the attribute slot exists).
  * trainer.update is called positionally (net, opt, pop, ro, seq_len,
    ent_coef, progress, device="cpu"); an explicit ``global_only`` kwarg is
    passed only if the signature accepts it.  With the current Wave2
    trainer, global-only credit is built into update() itself (FIX3), which
    is recorded in the report.
  * Deterministic eval reads model outputs defensively: mu_rb (alias
    resid_rb), rb_latent_mean m = rb_base + mu_rb, rb_det = clip(m, 0, .45).
  * Executed-rb training aggregates prefer rollout.RB_EXEC (Wave2), else
    clip(latent U_RB) for Tobit trainers, else legacy clip(RB_BASE+U_RB).
    mean mu_rb over training rollouts is recorded only if the rollout
    stores it (MU_RB); otherwise the per-checkpoint deterministic
    mean_mu_rb series is the recorded source (documented in the report).

Runtime simplifications (equal for every run, documented in JSON):
E=4 identical copies of the single episode, T=128 persistent rollout
chunks. PPO epochs/minibatch default to the trainer module constants
(T.EPOCHS / T.MB, currently 4 / 4 = 16 optimizer steps per update on
16 chunks) -- Wave3A RED fix: the former Wave1 m2b EPOCHS=2, MB=all
(16 chunks, only 2 steps/update) starved the update and left kl_rb at
~1e-6. --epochs/--minibatch override only if passed explicitly. The
runner never overrides trainer GAMMA/LAMBDA (1.0 / 0.99).

Usage:
  .venv_rl\\Scripts\\python.exe v2/tests/run_v212_proof_of_life.py --track A --updates 60 --seed 101
  .venv_rl\\Scripts\\python.exe v2/tests/run_v212_proof_of_life.py --track B --updates 60 --seed 101
Writes ONLY v2/reports/v212_pol_trackA.json (or trackB).  No locked splits.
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
TT = 128
SEQ = 32
ENT_START, ENT_END = 0.0015, 0.0005
CHECKPOINTS = (0, 15, 30, 45, 60)
PILLAR_KEYS = ("slaV3", "pillar_fresh", "pillar_back", "pillar_plr_off",
               "pillar_plr_on", "pillar_undel")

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
}


def locate(suite, ep):
    hits = sorted((ROOT / "data" / "traces" / suite).glob(ep))
    assert len(hits) == 1, f"episode glob {suite}/{ep} -> {hits}"
    p = hits[0]
    assert p.is_dir()
    EV.assert_no_test_path(p)
    low = str(p).replace("\\", "/").lower()
    for tok in ("test", "crossnode", "ghent", "iot_sensor"):
        assert tok not in low.rsplit("/traces/", 1)[-1], f"locked token in {p}"
    return p


def probe_trainer_api():
    """Runtime API probe -> JSON-able dict recorded in the report."""
    def _params(fn):
        try:
            return list(inspect.signature(fn).parameters)
        except Exception:
            return []
    probe = {
        "PPONet_params": _params(T.PPONet.__init__),
        "collect_rollout_params": _params(T.collect_rollout),
        "update_params": _params(T.update),
        "dist_logp_parts_params": _params(T.dist_logp_parts),
        "chunk_eval_factored_params": _params(T.chunk_eval_factored),
        "has_tobit_helpers": [n for n in dir(T) if "tobit" in n.lower() or "censor" in n.lower()],
        "model_output_keys_note": "mu_rb/resid_rb alias, rb_latent_mean, rb_det, rb_base (Wave2)",
        "rew_scale_module_default": float(getattr(T, "REW_SCALE", 1.0)),
        "global_only": (
            "trainer.update accepts an explicit global_only kwarg"
            if "global_only" in _params(T.update) else
            "no global_only kwarg; Wave2 trainer.update implements global-only "
            "credit internally (FIX3: shared A_global for pg_rb+pg_node, local "
            "blend disabled)"),
    }
    try:
        ro = T.Rollout(1, 32, 2)
        probe["rollout_fields"] = sorted(k for k in vars(ro) if k.isupper())
    except Exception as exc:  # noqa: BLE001
        probe["rollout_fields"] = f"probe failed: {type(exc).__name__}: {exc}"
    return probe


def make_net(seed, freeze_rb, variant="full"):
    """Fresh zero-init PPONet with defensive freeze_rb_head handling.

    Returns (net, freeze_impl) where freeze_impl records which path was used.
    """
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
    Wave2-aware action read: mu = mu_rb or resid_rb alias; m = rb_latent_mean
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
                dn = np.zeros((1, Ne)); db = np.zeros((1, Ne))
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
                    dn = np.zeros_like(dn); db = np.zeros_like(db)
            delta_rb = rb_det - 0.20
            rb_hist.append(float(rb_det[0]))
            mu_hist.append(float(mu_rb[0]))
            nn = max(1, int(env.active_n[0]))
            dn_hist.append(float(np.abs(dn[0, :nn]).sum() / nn))
            rb_c = np.clip(np.asarray(delta_rb[:1], dtype=np.float64), -0.20, 0.65)
            dn_c = np.zeros((1, Neff)); db_c = np.zeros((1, Neff))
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
    """Executed rb array from a rollout, Wave2-first with legacy fallbacks."""
    if hasattr(ro, "RB_EXEC"):
        return np.asarray(ro.RB_EXEC, dtype=np.float64), "rollout.RB_EXEC"
    if tobit:
        return np.clip(np.asarray(ro.U_RB, dtype=np.float64), 0.0, 0.45), "clip(latent U_RB)"
    return np.clip(np.asarray(ro.RB_BASE, dtype=np.float64)
                   + np.asarray(ro.U_RB, dtype=np.float64), 0.0, 0.45), "clip(RB_BASE+U_RB)"


def call_update(net, opt, pop, ro, ent_coef, progress, global_only=False):
    """trainer.update with signature-defensive global_only forwarding."""
    kwargs = {}
    params = list(inspect.signature(T.update).parameters)
    if global_only and "global_only" in params:
        kwargs["global_only"] = True
    return T.update(net, opt, pop, ro, SEQ, ent_coef, progress, device="cpu", **kwargs)


def train_run(spec, ep_path, rpq_step0, updates, seed, variant, global_only):
    freeze_rb = spec["mode"] == "node_only"
    net, freeze_impl = make_net(seed, freeze_rb=freeze_rb, variant=variant)
    opt = fresh_opt(net)
    pop = T.PopArt()
    tobit = bool(probe_cache["has_tobit_helpers"]) or "m_rb" in probe_cache["dist_logp_parts_params"]
    # Step-0 RPQ equivalence (exact 0.0 assert, per dispatch).
    step0 = det_eval(net, ep_path, spec["cond"], "full")
    step0_diff = abs(step0["slaV3"] - rpq_step0["slaV3"])
    print(f"[{spec['id']}] step0 SLA={step0['slaV3']:.6f} RPQ={rpq_step0['slaV3']:.6f} "
          f"diff={step0_diff:.3e} freeze={freeze_impl}", flush=True)
    assert step0_diff == 0.0, (
        f"step0 RPQ equivalence FAIL {spec['id']}: net0={step0['slaV3']} "
        f"rpq={rpq_step0['slaV3']} diff={step0_diff} (expected exactly 0.0)")

    kw = EV._cond_kw(spec["cond"])
    env = VecEdgeEnv(n_envs=E_DEFAULT, n_max=64, ticks=TICKS)
    env.reset_from_v1_paths([(ep_path, kw)] * E_DEFAULT)
    ema, prev, h = _fresh_state(env)
    eval_at = sorted({c for c in CHECKPOINTS if 0 <= c <= updates} | {updates})
    evals = [dict(step0, update=0)]
    traj = []
    exec_formula = None
    rb_exec_sum = rb_exec_n = rb0_n = 0
    mu_sum = mu_n = 0
    dn_stds, dn_abs_means = [], []
    n_nan = 0
    for it in range(updates):
        if env.tick >= TICKS or bool(env.done_flag.all()):
            env.reset_from_v1_paths([(ep_path, kw)] * E_DEFAULT)
            ema, prev, h = _fresh_state(env)
        net.eval()
        ro, h = T.collect_rollout(net, env, None, 2, TT, E_DEFAULT, ema, prev, h)
        net.train()
        progress = it / max(1, updates)
        ent_coef = ENT_START - (ENT_START - ENT_END) * progress
        rb_exec, formula = _rollout_exec_rb(ro, tobit)
        exec_formula = formula
        rb_exec_sum += float(rb_exec.sum()); rb_exec_n += int(rb_exec.size)
        rb0_n += int((rb_exec == 0.0).sum())
        if hasattr(ro, "MU_RB"):
            mu_sum += float(np.asarray(ro.MU_RB, dtype=np.float64).sum())
            mu_n += int(np.asarray(ro.MU_RB).size)
        msk = ro.MASK > 0
        if msk.any():
            dn_c = np.clip(ro.U_DN, -2.0, 2.0)
            dn_stds.append(float(dn_c[msk].std()))
            dn_abs_means.append(float(np.abs(dn_c[msk]).mean()))
        st = call_update(net, opt, pop, ro, ent_coef, progress, global_only=global_only)
        rec = {"update": it + 1,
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
               "rew_sum_mean": float(ro.REW.sum(0).mean())}
        finite = all(math.isfinite(v) for k, v in rec.items() if k != "update")
        finite = finite and bool(np.all(np.isfinite(ro.REW))) and bool(np.all(np.isfinite(ro.U_RB)))
        if not finite:
            n_nan += 1
        traj.append(rec)
        del ro
        if (it + 1) in eval_at:
            ev = det_eval(net, ep_path, spec["cond"], "full")
            ev["update"] = it + 1
            evals.append(ev)
            print(f"[{spec['id']}] upd {it+1} detSLA={ev['slaV3']:.3f} "
                  f"mean_rb={ev['mean_rb']:.4f} mean_mu_rb={ev['mean_mu_rb']:.4f} "
                  f"P(rb=0)={ev['p_rb_eq0']:.3f} kl_rb={rec['kl_rb']:.5f}", flush=True)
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
        "mean_mu_rb_train_rollouts": (mu_sum / mu_n) if mu_n else None,
        "mean_mu_rb_note": ("rollout.MU_RB" if mu_n else
                            "rollout does not store MU_RB; use per-checkpoint "
                            "deterministic mean_mu_rb in evals"),
        "mean_executed_rb_train_rollouts": rb_exec_sum / max(1, rb_exec_n),
        "p_rb_eq0_train_rollouts": rb0_n / max(1, rb_exec_n),
        "std_dn_train_rollouts_mean_of_per_update_std": float(np.mean(dn_stds)) if dn_stds else 0.0,
        "mean_abs_dn_train_rollouts": float(np.mean(dn_abs_means)) if dn_abs_means else 0.0,
        "median_kl_rb": _med("kl_rb"), "median_kl_node": _med("kl_node"),
        "median_clipfrac_rb": _med("clipfrac_rb"), "median_clipfrac_node": _med("clipfrac_node"),
        "mean_ev_global": _mean("ev_global"), "mean_ev_node": _mean("ev_node"),
        "mean_ev_A": _mean("ev_A"), "mean_ev_B": _mean("ev_B"),
        "kl_last": traj[-1]["kl"] if traj else 0.0,
        "n_nan_updates": int(n_nan),
        "n_updates_done": int(len(traj)),
        "evals": evals,
        "best_trained": best_ev,
        "best_overall_incl_step0": best_overall,
        "final": final_ev,
        "knockout_attribution_final": attribution,
        "trajectory": traj,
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
    ap.add_argument("--track", default="A", choices=["A", "B"])
    ap.add_argument("--updates", type=int, default=60)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--variant", default="full",
                    help="PPONet variant (full | global_gru_only | no_gru_mlp); "
                         "default full -- Wave2 global-only credit lives in update()")
    ap.add_argument("--global-only", action="store_true",
                    help="request explicit global_only kwarg if trainer.update accepts it")
    ap.add_argument("--epochs", type=int, default=None,
                    help="trainer EPOCHS; default = trainer module constant T.EPOCHS")
    ap.add_argument("--minibatch", type=int, default=None,
                    help="minibatch chunks; default = trainer module constant T.MB")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out_path = Path(args.out) if args.out else (
        ROOT / "v2" / "reports" / f"v212_pol_track{args.track}.json")
    probe_cache = probe_trainer_api()
    # Wave3A RED fix: default to trainer module constants (EPOCHS=4, MB=4,
    # 16 steps/update on 16 chunks), not the former Wave1 2/all-chunks
    # (2 steps/update, kl_rb ~1e-6). Capture defaults before any override.
    # GAMMA/LAMBDA are deliberately NOT touched (trainer 1.0 / 0.99).
    trainer_default_epochs = int(getattr(T, "EPOCHS", 4))
    trainer_default_mb = int(getattr(T, "MB", 4))
    T.EPOCHS = int(args.epochs) if args.epochs is not None else trainer_default_epochs
    T.MB = int(args.minibatch) if args.minibatch is not None else trainer_default_mb
    n_chunks = max(1, (TT // SEQ) * E_DEFAULT)
    steps_per_update = int(T.EPOCHS) * max(1, -(-n_chunks // max(1, int(T.MB))))

    # Prebaked/cache RPQ cross-check values (existing eval path cache).
    cache = {}
    try:
        cache = EV.load_cache(ROOT / "v2" / "runs" / "__proof_of_life_cache__")
    except Exception as exc:  # noqa: BLE001
        print(f"[proof] baseline cache unavailable ({type(exc).__name__}: {exc}); "
              "RPQ from det_eval rpq mode only", flush=True)

    report = {
        "title": f"V2.1.2 Wave2 proof-of-life Track {args.track} (Tobit r_b)",
        "config": {
            "track": args.track, "updates": args.updates, "seed": args.seed,
            "E": E_DEFAULT, "T_rollout": TT, "seq_len": SEQ,
            "epochs": T.EPOCHS, "minibatch_chunks": T.MB,
            "trainer_default_epochs": trainer_default_epochs,
            "trainer_default_minibatch_chunks": trainer_default_mb,
            "trainer_gamma": float(getattr(T, "GAMMA")),
            "trainer_lambda": float(getattr(T, "LAMBDA")),
            "n_chunks": n_chunks, "steps_per_update": steps_per_update,
            "ent_coef": f"{ENT_START} -> {ENT_END} linear",
            "variant": args.variant, "global_only_requested": bool(args.global_only),
            "ticks": TICKS, "device": "cpu", "torch_threads": 2,
            "checkpoint_updates": list(CHECKPOINTS),
            "rew_scale_module_default": probe_cache["rew_scale_module_default"],
        },
        "trainer_api_probe": probe_cache,
        "method_notes": [
            "Update path = trainer.update verbatim (Wave2: Tobit lp_rb via m_rb, "
            "FIX3 global-only credit shared A_global, rew_scale from module default).",
            "node_only runs use PPONet(freeze_rb_head=True) when supported "
            "(mu_rb==0 forever, deterministic rb==rb_base); fallback recorded per run.",
            "Step-0 SLA diff vs RPQ asserted == 0.0 exactly (det_eval full vs rpq "
            "mode on the same kernel path); cache RPQ cross-checked when present.",
            "Runtime simplifications: E=4 copies, T=128 persistent chunks, "
            "EPOCHS/MB = trainer module defaults (4/4, 16 steps/update) unless "
            "explicitly overridden; GAMMA/LAMBDA untouched (1.0/0.99); "
            "ent 0.0015->0.0005.",
            "best_trained excludes step0; best_overall_incl_step0 includes it.",
            "worst/mean age = max/mean final shadow head ages over active nodes; "
            "pillars are the exact pillar_* fields of unified_batch.metrics.",
        ],
        "runs": [],
    }

    def _write(status):
        report["status"] = status
        report["wall_time_s"] = float(time.time() - t_start)
        report["rss_mb_at_write"] = rss_mb()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=1, default=str))
        os.replace(tmp, out_path)

    t_start = time.time()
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
            res = train_run(spec, ep_path, rpq, args.updates, args.seed,
                            args.variant, args.global_only)
            report["runs"].append(res)
            _write("PARTIAL")
            print(f"[{spec['id']}] final SLA={res['final']['slaV3']:.3f} "
                  f"best_trained@{res['best_trained']['update']}="
                  f"{res['best_trained']['slaV3']:.3f} RPQ={rpq['slaV3']:.3f} "
                  f"n_nan={res['n_nan_updates']}", flush=True)
        report["summary_table"] = [
            {"id": r["id"], "mode": r["mode"], "cond": r["cond"],
             "rpq_step0_sla": r["rpq_step0"]["slaV3"],
             "step0_diff": r["step0_sla_diff_vs_rpq"],
             "final_sla": r["final"]["slaV3"],
             "best_trained_sla": r["best_trained"]["slaV3"],
             "best_trained_update": r["best_trained"]["update"],
             "final_mean_rb": r["final"]["mean_rb"],
             "final_mean_mu_rb": r["final"]["mean_mu_rb"],
             "final_p_rb_eq0": r["final"]["p_rb_eq0"],
             "median_kl_rb": r["median_kl_rb"], "median_kl_node": r["median_kl_node"],
             "median_clipfrac_rb": r["median_clipfrac_rb"],
             "median_clipfrac_node": r["median_clipfrac_node"],
             "mean_ev_global": r["mean_ev_global"], "mean_ev_node": r["mean_ev_node"],
             "n_nan_updates": r["n_nan_updates"]}
            for r in report["runs"]]
        _write("COMPLETE")
    except Exception as exc:
        report["status"] = f"FAILED: {type(exc).__name__}: {exc}"
        try:
            _write(report["status"])
        except Exception:
            pass
        raise
    print(json.dumps({"status": report["status"], "out": str(out_path),
                      "wall_time_s": report["wall_time_s"]}, indent=1))


if __name__ == "__main__":
    main()
