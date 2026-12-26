"""V2.1.2 Wave1 Track2 Module2B: TRUE RPQ single-episode overfit A/B.

Goal: starting from EXACT step-0 RPQ (zero-init heads => resid_rb=0,
delta_n=delta_b=0, executed rb == rb_base), run 60 PPO updates on EACH of
4 real Val archetypes under two pipelines and compare deterministic SLA_v3
+ pillars vs the RPQ step-0 reference (NOT Fixed-C2).

  Ep1 v35_val_N6_derated/ep000  Cond A
  Ep2 v35_val_N6_faulty/ep001   Cond A   (RPQ SLA claimed 188.79)
  Ep3 v35_val_N6_derated/ep000  Cond B
  Ep4 v35_val_N32_faulty/ep001  Cond B

  Pipeline A (current V2.1.1 as-is): 0.4 global / 0.6 local blend,
    per-timestep detrend + per-regime z-score (trainer.standardize_per_regime
    inside trainer.update), trainer clipping. This pipeline calls the
    EXISTING trainer collect_rollout + update code paths unchanged.
  Pipeline B (clean global-only, no-detrend): blend 1.0/0.0 (pg_node coef 0,
    no per-node value loss), NO per-episode detrend/z-score before or after
    GAE (raw scaled step rewards from the env, sum = -SLA_v3; GAE gamma/lambda
    = trainer defaults; ONLY minibatch advantage normalization inside the
    update), bounded residual handling identical to the model definition:
    resid_rb = 0.45*tanh(head_rb(h)) is the Gaussian MEAN, training samples
    u_rb ~ N(resid_rb, sigma_rb), logp is evaluated on the PRE-CLIP u_rb,
    and only the executed rb = clip(rb_base + u_rb, 0, 0.45) enters the env.
    At init head_rb == 0 => resid_rb == 0 => deterministic (mean) delta_rb
    maps exactly to rb_base (step-0 RPQ equivalence asserted <1e-6).

Pipeline B's update is a minimal faithful adaptation copied into this
script (trainer file is NOT edited): it reuses trainer.collect_rollout,
trainer.chunk_eval_factored, trainer.dist_logp_parts (via the factored
chunk eval), trainer.gae, trainer.PopArt (critic-only target scaling,
exactly as in trainer.update) and trainer gradient clipping / target-KL
early-stop constants. Documented simplifications (METHOD_LIMITATIONS in
the JSON): T=128 persistent rollout chunks (trainer default) instead of
full-episode T=1312 rollouts; EPOCHS=2 with MB = all chunks (16) instead of
EPOCHS=4/MB=4 (equal update budget for A and B, runtime); ent_coef decays
0.0015->0.0005 over the 60 updates (trainer main defaults); Pipeline B
drops the per-node value loss and the node-policy loss by construction
(global-only), so node-head means receive no gradient in B (exploration
noise on dn/db is still executed during rollouts, as in A).

Deterministic evals run the exact unified kernel on the single episode
(via VecEdgeEnv._ub.step + _advance_clock, skipping only the read-only
per-macro metrics computation; final pillars come from env._ub.metrics(0),
the same function eval_val_v2 uses). Intermediate metrics are pure reads
of kernel summary state and do not affect dynamics.

Run: .venv_rl\\Scripts\\python.exe v2/tests/audit_v212_m2b_rpq_overfit.py
Writes ONLY: v2/reports/v212_audit_m2b_rpq_overfit.json (besides this file).
No locked test splits are touched (assert_no_test_path from eval_val_v2).
"""
import argparse
import gc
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

OUT_PATH = ROOT / "v2" / "reports" / "v212_audit_m2b_rpq_overfit.json"
TICKS = 6550
E = 4
TT = 128            # trainer-default rollout chunk (persistent env)
SEQ = 32
UPDATES = 60
EPOCHS = 2          # documented runtime simplification (trainer default 4)
MB = 16             # all chunks per minibatch when E=4, T=128 (16 chunks)
EVAL_EVERY = 10
SEED = 101

EPISODES = [
    {"id": "Ep1", "suite": "v35_val_N6_derated", "ep": "ep000", "cond": "A"},
    {"id": "Ep2", "suite": "v35_val_N6_faulty", "ep": "ep001", "cond": "A",
     "rpq_claimed_sla": 188.79},
    {"id": "Ep3", "suite": "v35_val_N6_derated", "ep": "ep000", "cond": "B"},
    {"id": "Ep4", "suite": "v35_val_N32_faulty", "ep": "ep001", "cond": "B"},
]

PILLAR_KEYS = ("slaV3", "pillar_fresh", "pillar_back", "pillar_plr_off",
               "pillar_plr_on", "pillar_undel")


def cond_kw(cond):
    return EV._cond_kw(cond)


def locate(suite, ep):
    hits = sorted((ROOT / "data" / "traces" / suite).glob(ep))
    assert len(hits) == 1, f"episode glob {suite}/{ep} -> {hits}"
    p = hits[0]
    assert p.is_dir()
    EV.assert_no_test_path(p)  # raises on any locked test-split token
    low = str(p).replace("\\", "/").lower()
    for tok in ("test", "crossnode", "ghent", "iot_sensor"):
        assert tok not in low.rsplit("/traces/", 1)[-1], f"locked token in {p}"
    return p


def _fresh_net():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    net = T.PPONet("full", init_gain=0.0)  # exact RPQ step-0 (zero heads)
    crit_ids = {id(p) for n, p in net.named_parameters() if n.startswith("actor.critic")}
    T.ACTOR_PARAMS = [p for p in net.parameters() if id(p) not in crit_ids]
    T.CRITIC_PARAMS = [p for p in net.parameters() if id(p) in crit_ids]
    opt = torch.optim.Adam([{"params": T.ACTOR_PARAMS, "lr": T.LR0},
                            {"params": T.CRITIC_PARAMS, "lr": T.LR0 * 2.0}], eps=1e-5)
    return net, opt, T.PopArt()


def _fresh_state(env):
    Ne = env._ub.n_max
    ema = np.zeros((env.E, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(env.E), "tokens": np.zeros(env.E)}
    return ema, prev, np.zeros((env.E, 32))


def det_eval(net, ep_path, cond, mode="full"):
    """Deterministic single-episode eval on the exact kernel.

    mode: full | rb_only (dn=db=0) | node_only (delta_rb = rb_base-0.20, i.e.
    resid_rb forced to 0) | rpq (rb_base_np, dn=db=0, no actor call).
    Returns SLA_v3 + exact pillars from env._ub.metrics(0) (same dict
    eval_val_v2.run_group reports), action stats in run_group semantics,
    and final shadow node-age summaries (worst/mean over active nodes).
    """
    kw = cond_kw(cond)
    env = VecEdgeEnv(n_envs=1, n_max=64, ticks=TICKS)
    env.reset_from_v1_paths([(ep_path, kw)])
    Ne = env._ub.n_max
    Neff = getattr(env, "_n_eff", Ne)
    ema, prev, h = _fresh_state(env)
    rb_hist, dn_hist = [], []
    actor = None if (net is None or mode == "rpq") else net.actor
    with torch.no_grad():
        for _ in range(TICKS // 5 + 5):
            if bool(env.done_flag.all()):
                break
            g, x = EV.obs_from_env(env, ema, prev)
            mask = env.node_mask[:, :Ne].astype(np.float64)
            if mode == "rpq":
                delta_rb = np.asarray(rb_base_np(g, x, mask)).reshape(-1) - 0.20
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
                delta_rb = out["delta_rb"].cpu().numpy().reshape(-1).astype(np.float64)
                dn = out["delta_n"].cpu().numpy().astype(np.float64)
                db = out["delta_b"].cpu().numpy().astype(np.float64)
                if mode == "rb_only":
                    dn = np.zeros_like(dn); db = np.zeros_like(db)
                elif mode == "node_only":
                    delta_rb = np.asarray(rb_base_np(g, x, mask)).reshape(-1) - 0.20
            rb_hist.append(float(np.clip(0.20 + delta_rb[0], 0.0, 0.85)))
            nn = max(1, int(env.active_n[0]))
            dn_hist.append(float(np.abs(dn[0, :nn]).sum() / nn))
            # Exact VecEdgeEnv.step dynamics, minus the read-only per-macro
            # metrics computation (final metrics read at the end instead).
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
    out["std_dn"] = float(np.std(dn_hist)) if dn_hist else 0.0
    out["mean_abs_dn"] = float(np.mean(dn_hist)) if dn_hist else 0.0
    out["mode"] = mode
    del env
    gc.collect()
    return out


def update_B(net, opt, pop, ro, ent_coef, progress):
    """Pipeline B update (adapted copy of trainer.update core, global-only).

    Raw advantages from GAE on raw env rewards (no detrend, no z-score);
    normalization ONLY inside each minibatch. pg_rb only; no node loss;
    global value loss only (PopArt-normalized targets, as trainer).
    """
    dev = torch.device("cpu")
    T_, E_, N_ = ro.T, ro.E, ro.N
    vals_real = np.zeros_like(ro.VAL, dtype=np.float64)
    boot_real = np.zeros(E_, dtype=np.float64)
    for e in range(E_):
        reg = int(ro.REG[0, e])
        vals_real[:, e] = pop.denorm(reg, ro.VAL[:, e].astype(np.float64))
        boot_real[e] = pop.denorm(reg, float(ro.NEXT_VAL[e]))
    adv, ret = T.gae(ro.REW.astype(np.float64), vals_real,
                     ro.DON.astype(np.float64), ro.ALIVE, boot=boot_real)
    valid = ro.ALIVE.astype(np.float64)
    for e in range(E_):
        pop.track(int(ro.REG[0, e]), ret[:, e][valid[:, e] > 0])
    _gm = valid > 0
    if _gm.sum() > 1:
        _y, _yhat = ret[_gm], vals_real[_gm]
        _den = float(((_y - _y.mean()) ** 2).sum())
        ev_global = 1.0 - float(((_y - _yhat) ** 2).sum()) / _den if _den > 0 else 0.0
    else:
        ev_global = 0.0
    G = torch.from_numpy(ro.G).to(dev); X = torch.from_numpy(ro.X).to(dev)
    MASK = torch.from_numpy(ro.MASK).to(dev)
    U_RB = torch.from_numpy(ro.U_RB).to(dev); U_DN = torch.from_numpy(ro.U_DN).to(dev)
    U_DB = torch.from_numpy(ro.U_DB).to(dev)
    OLD_LP_RB = torch.from_numpy(ro.OLD_LP_RB).to(dev)
    DON = torch.from_numpy(ro.DON).to(dev)
    ADV = torch.from_numpy(adv.astype(np.float32)).to(dev)
    RET = torch.from_numpy(ret.astype(np.float32)).to(dev)
    VALID = torch.from_numpy(valid.astype(np.float32)).to(dev)
    H_INIT = torch.from_numpy(ro.H_INIT).to(dev); HC_INIT = torch.from_numpy(ro.HC_INIT).to(dev)
    n_seq = T_ // SEQ
    n_chunks = n_seq * E_
    chunk_t0 = torch.arange(0, T_, SEQ).repeat_interleave(E_)
    chunk_e = torch.arange(E_).repeat(n_seq)
    offs = torch.arange(SEQ)
    lr = T.LR0 - (T.LR0 - T.LR_MIN) * progress
    for gi, g in enumerate(opt.param_groups):
        g["lr"] = lr * (1.0 if gi == 0 else 2.0)
    kl_list, cf_list, loss_list = [], [], []
    stop = False
    for _epoch in range(EPOCHS):
        perm = torch.randperm(n_chunks)
        for k0 in range(0, n_chunks, MB):
            idx = perm[k0:k0 + MB]
            t0 = chunk_t0[idx].to(dev); ee = chunk_e[idx].to(dev)
            B = int(idx.shape[0])
            fe = T.chunk_eval_factored(net, idx, t0, ee, SEQ, G, X, MASK,
                                       U_RB, U_DN, U_DB, DON, H_INIT, HC_INIT, dev)
            t_idx = t0.unsqueeze(1) + offs.to(dev)
            e_idx = ee.unsqueeze(1).expand(B, SEQ)
            v_mask = VALID[t_idx, e_idx]
            denom = v_mask.sum().clamp(min=1.0)
            a_mb = ADV[t_idx, e_idx]
            sel = v_mask > 0
            if int(sel.sum()) > 1:
                a_norm = (a_mb - a_mb[sel].mean()) / (a_mb[sel].std() + 1e-8)
            else:
                a_norm = a_mb
            ratio_rb = (fe["lp_rb"] - OLD_LP_RB[t_idx, e_idx]).exp()
            pg_rb = -torch.min(ratio_rb * a_norm,
                               ratio_rb.clamp(1 - T.CLIP_COEF, 1 + T.CLIP_COEF) * a_norm)
            pg_rb = (pg_rb * v_mask).sum() / denom
            regs = ro.REG[t0.cpu().numpy(), ee.cpu().numpy()]
            mu_b = torch.tensor([pop.mu["clean_A" if int(r) == 0 else "imperfect_B"] for r in regs],
                                device=dev, dtype=torch.float32).unsqueeze(1)
            sig_b = torch.tensor([pop.sigma["clean_A" if int(r) == 0 else "imperfect_B"] for r in regs],
                                 device=dev, dtype=torch.float32).unsqueeze(1)
            v_norm = (RET[t_idx, e_idx] - mu_b) / sig_b
            v_loss = (((fe["value"] - v_norm) ** 2) * v_mask).sum() / denom
            ent_rb_mb = (fe["ent_rb"] * v_mask).sum() / denom
            loss = pg_rb + T.VF_COEF * v_loss - ent_coef * ent_rb_mb
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(T.ACTOR_PARAMS, T.MAX_GRAD_NORM)
            torch.nn.utils.clip_grad_norm_(T.CRITIC_PARAMS, T.MAX_GRAD_NORM * 2.0)
            opt.step()
            with torch.no_grad():
                kl_rb = float((((ratio_rb - 1 - ratio_rb.log()) * v_mask).sum() / denom).item())
                cf_rb = float((((ratio_rb - 1.0).abs() > T.CLIP_COEF).float() * v_mask).sum().div(denom).item())
            kl_list.append(kl_rb); cf_list.append(cf_rb); loss_list.append(float(loss))
            if kl_rb > 1.5 * T.TARGET_KL:
                stop = True
                break
        if stop:
            break
    # Honest post-update KL/clipfrac on all chunks (mirrors trainer.update).
    kl_post, cf_post = 0.0, 0.0
    with torch.no_grad():
        idx = torch.arange(n_chunks)
        t0 = chunk_t0[idx].to(dev); ee = chunk_e[idx].to(dev)
        fe = T.chunk_eval_factored(net, idx, t0, ee, SEQ, G, X, MASK,
                                   U_RB, U_DN, U_DB, DON, H_INIT, HC_INIT, dev)
        ti = t0.unsqueeze(1) + offs.to(dev)
        ei = ee.unsqueeze(1).expand(n_chunks, SEQ)
        ratio = (fe["lp_rb"] - OLD_LP_RB[ti, ei]).exp()
        vm = VALID[ti, ei]
        den = vm.sum().clamp(min=1.0)
        kl_post = float((((ratio - 1 - ratio.log()) * vm).sum() / den).item())
        cf_post = float((((ratio - 1.0).abs() > T.CLIP_COEF).float() * vm).sum().div(den).item())
        if not (math.isfinite(kl_post) and math.isfinite(cf_post)):
            kl_post = float(np.mean(kl_list)) if kl_list else 0.0
            cf_post = float(np.mean(cf_list)) if cf_list else 0.0
    return {"kl": float(kl_post), "clipfrac": float(cf_post),
            "ev_global": float(ev_global), "ev_node": 0.0,
            "kl_rb": float(kl_post), "kl_node": 0.0,
            "loss": float(np.mean(loss_list)) if loss_list else 0.0,
            "adv_raw_mean_abs": float(np.abs(adv[valid > 0]).mean()) if (valid > 0).any() else 0.0}


def train_pipeline(pipeline, ep_path, cond, report_ep):
    net, opt, pop = _fresh_net()
    T.EPOCHS, T.MB = EPOCHS, MB
    kw = cond_kw(cond)
    env = VecEdgeEnv(n_envs=E, n_max=64, ticks=TICKS)
    env.reset_from_v1_paths([(ep_path, kw)] * E)
    ema, prev, h = _fresh_state(env)
    traj, evals = [], []
    rb_exec_sum, rb_exec_n = 0.0, 0
    dn_stds = []
    n_nan = 0
    for it in range(UPDATES):
        if env.tick >= TICKS or bool(env.done_flag.all()):
            env.reset_from_v1_paths([(ep_path, kw)] * E)
            ema, prev, h = _fresh_state(env)
        net.eval()
        ro, h = T.collect_rollout(net, env, None, 2, TT, E, ema, prev, h)
        net.train()
        progress = it / UPDATES
        ent_coef = 0.0015 - (0.0015 - 0.0005) * progress
        # rollout executed-action aggregates (clipped path, masked)
        rb_exec = np.clip(ro.RB_BASE + ro.U_RB, 0.0, 0.45)
        rb_exec_sum += float(rb_exec.sum()); rb_exec_n += int(rb_exec.size)
        m = ro.MASK > 0
        if m.any():
            dn_stds.append(float(np.clip(ro.U_DN, -2.0, 2.0)[m].std()))
        if pipeline == "A":
            st = T.update(net, opt, pop, ro, SEQ, ent_coef, progress, device="cpu")
            rec = {"update": it + 1, "kl": st["kl"], "kl_rb": st.get("kl_rb", st["kl"]),
                   "kl_node": st.get("kl_node", 0.0), "clipfrac": st["clipfrac"],
                   "ev_global": st.get("ev_global", 0.0), "ev_node": st.get("ev_node", 0.0),
                   "ev_A": st.get("ev_A", 0.0), "ev_B": st.get("ev_B", 0.0),
                   "loss": st.get("loss", 0.0),
                   "rew_sum_mean": float(ro.REW.sum(0).mean())}
        else:
            st = update_B(net, opt, pop, ro, ent_coef, progress)
            rec = {"update": it + 1, "kl": st["kl"], "kl_rb": st["kl_rb"], "kl_node": 0.0,
                   "clipfrac": st["clipfrac"], "ev_global": st["ev_global"], "ev_node": 0.0,
                   "ev_A": st["ev_global"] if cond == "A" else 0.0,
                   "ev_B": st["ev_global"] if cond == "B" else 0.0,
                   "loss": st["loss"], "adv_raw_mean_abs": st["adv_raw_mean_abs"],
                   "rew_sum_mean": float(ro.REW.sum(0).mean())}
        finite = all(math.isfinite(float(v)) for k, v in rec.items() if k != "update")
        finite = finite and bool(np.all(np.isfinite(ro.REW)))
        if not finite:
            n_nan += 1
        traj.append(rec)
        del ro
        if (it + 1) % EVAL_EVERY == 0 or it + 1 == UPDATES:
            ev = det_eval(net, ep_path, cond, "full")
            ev["update"] = it + 1
            evals.append(ev)
            print(f"[{report_ep['id']}-{cond}-Pipe{pipeline}] upd {it+1} "
                  f"detSLA={ev['slaV3']:.3f} mean_rb={ev['mean_rb']:.4f} std_dn={ev['std_dn']:.4f} "
                  f"kl={rec['kl']:.5f} ev_g={rec['ev_global']:.3f}", flush=True)
    final_ev = evals[-1]
    best_ev = min(evals, key=lambda d: d["slaV3"])
    attribution = None
    if pipeline == "B":
        # Head attribution at end-of-overfit (deterministic): full (reuse
        # final_ev), delta_rb only (dn=db=0), dn+db only (resid_rb=0).
        attribution = {
            "full": final_ev,
            "delta_rb_only": det_eval(net, ep_path, cond, "rb_only"),
            "dn_db_only": det_eval(net, ep_path, cond, "node_only"),
        }
        for kk in ("delta_rb_only", "dn_db_only"):
            attribution[kk]["update"] = UPDATES
    kls = [r["kl"] for r in traj]
    res = {
        "pipeline": pipeline,
        "blend": "0.4 global / 0.6 local (trainer.update as-is)" if pipeline == "A"
                 else "1.0 global / 0.0 local (pg_node=0, no node value loss)",
        "advantage_processing": "per-timestep detrend + per-regime z-score (trainer.standardize_per_regime) + global standardize (trainer.update as-is)" if pipeline == "A"
                 else "raw env rewards -> GAE (no detrend/z-score before or after GAE); minibatch advantage normalization only",
        "mean_executed_rb_train_rollouts": rb_exec_sum / max(1, rb_exec_n),
        "std_dn_train_rollouts_mean_of_per_update_std": float(np.mean(dn_stds)) if dn_stds else 0.0,
        "kl_mean": float(np.mean(kls)), "kl_last": float(kls[-1]),
        "ev_global_mean": float(np.mean([r["ev_global"] for r in traj])),
        "ev_global_last": float(traj[-1]["ev_global"]),
        "ev_node_mean": float(np.mean([r["ev_node"] for r in traj])),
        "clipfrac_mean": float(np.mean([r["clipfrac"] for r in traj])),
        "n_nan_updates": int(n_nan),
        "evals": evals,
        "best": best_ev,
        "final": final_ev,
        "trajectory": traj,
        "head_attribution_B_end_of_overfit": attribution,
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


_BASE_WALL = 0.0


def main():
    global _BASE_WALL
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="Ep1,Ep2,Ep3,Ep4")
    ap.add_argument("--pipelines", default="A,B")
    ap.add_argument("--merge", action="store_true",
                    help="load existing report JSON and fill only missing episode/pipeline entries (chunked execution)")
    args = ap.parse_args()
    sel_ids = [s.strip() for s in args.episodes.split(",") if s.strip()]
    sel_pipes = [s.strip() for s in args.pipelines.split(",") if s.strip()]
    t_start = time.time()
    report = {
        "title": "V2.1.2 Wave1 Track2 Module2B TRUE RPQ single-episode overfit",
        "branch_context": "v2-adapter-ai (per dispatch; no git commands run by this script)",
        "config": {
            "seed": SEED, "E": E, "T_rollout": TT, "seq_len": SEQ,
            "updates_per_episode_pipeline": UPDATES,
            "epochs": EPOCHS, "minibatch_chunks": MB,
            "eval_every_updates": EVAL_EVERY, "ticks": TICKS,
            "gamma": T.GAMMA, "gae_lambda": T.LAMBDA, "clip_coef": T.CLIP_COEF,
            "target_kl": T.TARGET_KL, "lr0": T.LR0, "lr_min": T.LR_MIN,
            "init_gain": 0.0, "device": "cpu", "torch_threads": 2,
            "ent_coef": "0.0015 -> 0.0005 linear over 60 updates",
        },
        "pipeline_B_residual_handling": (
            "resid_rb = 0.45*tanh(head_rb(h)) (model definition, unchanged) is the Gaussian mean; "
            "u_rb ~ N(resid_rb, sigma_rb) sampled pre-clip; logp evaluated on u_rb (pre-clip); "
            "executed rb = clip(rb_base + u_rb, 0, 0.45) enters env only. At init resid_rb==0 "
            "exactly, so deterministic delta_rb == rb_base - 0.20 (step-0 RPQ equivalence)."),
        "METHOD_LIMITATIONS": [
            "Runtime simplifications, equal for A and B: T=128 persistent rollout chunks (trainer default) instead of full-episode T=1312 Gate-A rollouts; EPOCHS=2 (trainer default 4) with MB=16 = all chunks (trainer default MB=4); E=4 copies of the single episode (trainer memory-safe default is E=32 for multi-episode training).",
            "Pipeline A uses trainer.update verbatim given those module-level EPOCHS/MB values; blend 0.4/0.6, standardize_per_regime detrend+z-score, clipping 0.2 and target-KL stop are untouched trainer code.",
            "Pipeline B is a minimal faithful adaptation inside this script reusing trainer.collect_rollout + chunk_eval_factored + gae + PopArt + clip/target-KL constants; it drops pg_node and the per-node value loss by construction (global-only) and normalizes advantages only per minibatch. PopArt (critic target scaling only) is retained as in trainer.update; it does not standardize advantages.",
            "Deterministic evals skip only the read-only per-macro metrics computation (env._ub.step + _advance_clock directly); final pillars are env._ub.metrics(0), identical to eval_val_v2. Step-0 equivalence is cross-checked against the rule_proactive kernel path semantics (rb_base_np on the same causal obs).",
            "Best = minimum deterministic SLA_v3 over eval cadence {10,20,...,60} (step-0 RPQ reported separately as rpq_step0).",
            "worst/mean node age = max/mean of final shadow head ages (env.sh_hn over active nodes) at episode end; the five SLA pillars are the exact pillar_* fields of eval_val_v2/unified_batch metrics.",
        ],
        "episodes": [],
    }
    if args.merge and OUT_PATH.exists():
        report = json.loads(OUT_PATH.read_text())
        _BASE_WALL = float(report.get("wall_time_s", 0.0) or 0.0)
        print(f"[merge] loaded {len(report.get('episodes', []))} episodes, base_wall={_BASE_WALL:.1f}s", flush=True)
    try:
        for spec in [s for s in EPISODES if s["id"] in sel_ids]:
            ep_path = locate(spec["suite"], spec["ep"])
            _existing = {r["id"]: r for r in report["episodes"]}
            rep = _existing.get(spec["id"])
            t_ep = time.time()
            if rep is not None and "rpq_step0" in rep:
                rpq = rep["rpq_step0"]
                print(f"[{spec['id']}] reusing stored step0 RPQ SLA={rpq['slaV3']:.6f}", flush=True)
                abs_diff = rep["step0_equivalence"]["abs_diff_sla"]
                rel_diff = rep["step0_equivalence"]["rel_diff_sla"]
                assert rep["step0_equivalence"]["pass_lt_1e6"]
                _skip_step0 = True
            else:
                _skip_step0 = False
                rep = dict(spec)
                rep["path"] = str(ep_path.relative_to(ROOT)).replace("\\", "/")
            if not _skip_step0:
              rpq = det_eval(None, ep_path, spec["cond"], "rpq")
            net0, _, _ = _fresh_net()
            step0 = det_eval(net0, ep_path, spec["cond"], "full")
            del net0
            gc.collect()
            abs_diff = abs(step0["slaV3"] - rpq["slaV3"])
            rel_diff = abs_diff / max(1.0, abs(rpq["slaV3"]))
            rep["rpq_step0"] = rpq
            rep["step0_net"] = step0
            rep["step0_equivalence"] = {
                "abs_diff_sla": float(abs_diff), "rel_diff_sla": float(rel_diff),
                "pass_lt_1e6": bool(abs_diff < 1e-6 or rel_diff < 1e-6),
                "rpq_claimed_sla": spec.get("rpq_claimed_sla"),
                "claim_diff": (float(rpq["slaV3"] - spec["rpq_claimed_sla"])
                               if "rpq_claimed_sla" in spec else None),
            }
            print(f"[{spec['id']}] RPQ step0 SLA={rpq['slaV3']:.6f} "
                  f"net0 SLA={step0['slaV3']:.6f} absdiff={abs_diff:.3e} rel={rel_diff:.3e}", flush=True)
            assert abs_diff < 1e-6 or rel_diff < 1e-6, \
                f"step0 RPQ equivalence FAIL {spec['id']}: abs={abs_diff} rel={rel_diff}"
            for pipe in sel_pipes:
                _key = f"pipeline_{pipe}"
                if _key in rep and len(rep[_key].get("trajectory", [])) == UPDATES:
                    print(f"[{spec['id']}-Pipe{pipe}] already complete in merged report, skipping", flush=True)
                    continue
                res = train_pipeline(pipe, ep_path, spec["cond"], rep)
                rep[_key] = res
                print(f"[{spec['id']}-Pipe{pipe}] best@{res['best']['update']} "
                      f"SLA={res['best']['slaV3']:.3f} final SLA={res['final']['slaV3']:.3f} "
                      f"RPQ={rpq['slaV3']:.3f}", flush=True)
                if pipe == "B" and rep["pipeline_B"].get("head_attribution_B_end_of_overfit"):
                    att = rep["pipeline_B"]["head_attribution_B_end_of_overfit"]
                    rep["attribution_deltas_B"] = {
                        "delta_rb_only_minus_full_sla": att["delta_rb_only"]["slaV3"] - att["full"]["slaV3"],
                        "dn_db_only_minus_full_sla": att["dn_db_only"]["slaV3"] - att["full"]["slaV3"],
                        "dn_db_only_minus_rpq_sla": att["dn_db_only"]["slaV3"] - rpq["slaV3"],
                        "delta_rb_only_minus_rpq_sla": att["delta_rb_only"]["slaV3"] - rpq["slaV3"],
                    }
                if rep not in report["episodes"]:
                    report["episodes"].append(rep)
                _write(report, t_start, ok=False)
            if "pipeline_B" in rep and rep["pipeline_B"].get("head_attribution_B_end_of_overfit"):
                att = rep["pipeline_B"]["head_attribution_B_end_of_overfit"]
                rep["attribution_deltas_B"] = {
                    "delta_rb_only_minus_full_sla": att["delta_rb_only"]["slaV3"] - att["full"]["slaV3"],
                    "dn_db_only_minus_full_sla": att["dn_db_only"]["slaV3"] - att["full"]["slaV3"],
                    "dn_db_only_minus_rpq_sla": att["dn_db_only"]["slaV3"] - rpq["slaV3"],
                    "delta_rb_only_minus_rpq_sla": att["delta_rb_only"]["slaV3"] - rpq["slaV3"],
                }
            rep["wall_time_episode_s"] = float(rep.get("wall_time_episode_s", 0.0)) + (time.time() - t_ep)
            if rep not in report["episodes"]:
                report["episodes"].append(rep)
            _write(report, t_start, ok=False)
        report["summary_table"] = [
            {"episode": r["id"], "suite": r["suite"], "ep": r["ep"], "cond": r["cond"],
             "rpq_step0_sla": r["rpq_step0"]["slaV3"],
             "step0_equiv_abs_diff": r["step0_equivalence"]["abs_diff_sla"],
             "A_best_sla": r["pipeline_A"]["best"]["slaV3"],
             "A_best_update": r["pipeline_A"]["best"]["update"],
             "A_final_sla": r["pipeline_A"]["final"]["slaV3"],
             "B_best_sla": r["pipeline_B"]["best"]["slaV3"],
             "B_best_update": r["pipeline_B"]["best"]["update"],
             "B_final_sla": r["pipeline_B"]["final"]["slaV3"],
             "A_kl_last": r["pipeline_A"]["kl_last"], "B_kl_last": r["pipeline_B"]["kl_last"],
             "A_n_nan": r["pipeline_A"]["n_nan_updates"], "B_n_nan": r["pipeline_B"]["n_nan_updates"],
             "B_attribution_full_sla": r["pipeline_B"]["head_attribution_B_end_of_overfit"]["full"]["slaV3"],
             "B_attribution_rb_only_sla": r["pipeline_B"]["head_attribution_B_end_of_overfit"]["delta_rb_only"]["slaV3"],
             "B_attribution_node_only_sla": r["pipeline_B"]["head_attribution_B_end_of_overfit"]["dn_db_only"]["slaV3"]}
            for r in report["episodes"] if "pipeline_A" in r and "pipeline_B" in r]
        _complete = len(report["summary_table"]) == 4
        report["status"] = "COMPLETE" if _complete else f"PARTIAL ({len(report['summary_table'])}/4 episodes complete)"
    except Exception as exc:
        report["status"] = f"FAILED: {type(exc).__name__}: {exc}"
        _write(report, t_start, ok=False)
        raise
    _write(report, t_start, ok=_complete)
    print(json.dumps({"status": report["status"],
                      "wall_time_s": report["wall_time_s"], "exit_code": 0}, indent=1))


def _clean(rep):
    rep = json.loads(json.dumps(rep, default=lambda o: None))
    return rep


def _write(report, t_start, ok):
    _order = {s["id"]: i for i, s in enumerate(EPISODES)}
    report["episodes"] = sorted(report["episodes"], key=lambda r: _order.get(r["id"], 99))
    report["wall_time_s"] = _BASE_WALL + (time.time() - t_start)
    report["rss_mb_at_write"] = rss_mb()
    report["exit_code"] = 0 if ok else 1
    # strip any non-serializable refs
    clean = _clean(report)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(clean, indent=1))


if __name__ == "__main__":
    main()
