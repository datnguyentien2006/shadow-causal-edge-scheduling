"""V2 Phase-2 root-cause forensic audit (4 parts, BEFORE any training-code fix).

Audit 4 runs FIRST (cold numba compile must land in its timing):
  cold validate() timing + cache key lookup/hit/miss, then a warm re-eval.
Audit 1: 1 real PPO update with per-minibatch (pre-step) ratio/k3/clipfrac
  captured by wrapping chunk_eval, PLUS post-update replay with the exact
  stored raw_u / h_init; advantage/reward-trajectory diagnostics; rollout
  stochastic vs deterministic action ranges actually sent to VecEdgeEnv.
  Audit 1b replicates the exact overfit-B setup (T=32, procedural 174.90 ep).
Audit 2: constant-action headroom sweep on real V1 val episodes (Cond A/B)
  + the old procedural 174.90 episode, one batched env per (episode,cond).
Audit 3: ProceduralEnvGen Stage-2 Clean-A vs Imperfect-B Fixed-C2 SLA_v3
  quantiles (n>=100 each, 2000 ticks) + Spearman(sum dense reward, -SLA)
  vs Spearman(discounted return gamma=0.995/0.999, -SLA).

Run: python v2/tests/audit_v2_blockers.py
"""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train"):
    sys.path.insert(0, str(ROOT / p))

import train_recurrent_ppo as T  # noqa: E402
import eval_val_v2  # noqa: E402
from procedural_gen import ProceduralEnvGen  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

RECEIPT = {}


def _stats(a):
    a = np.asarray(a, dtype=np.float64).ravel()
    return {"min": round(float(a.min()), 6), "mean": round(float(a.mean()), 6),
            "max": round(float(a.max()), 6)}


def _spearman(x, y):
    def rank(v):
        v = np.asarray(v, dtype=np.float64)
        order = v.argsort(kind="mergesort")
        r = np.empty(len(v), dtype=np.float64)
        sv = v[order]
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and sv[j + 1] == sv[i]:
                j += 1
            r[order[i:j + 1]] = 0.5 * (i + j)
            i = j + 1
        return r
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def _code_lines(path, needles):
    lines = Path(path).read_text().splitlines()
    out = []
    for i, ln in enumerate(lines, 1):
        if any(n in ln for n in needles):
            out.append(f"{i}: {ln.strip()}")
    return out


# ---------------------------------------------------------------- Audit 4
def audit4():
    print("=== AUDIT 4: val_eval cache + cold/warm validate() timing ===", flush=True)
    run_dir = ROOT / "v2" / "runs" / "audit4_cold"
    run_dir.mkdir(parents=True, exist_ok=True)
    for f in ("val_baselines_cache.json", "val_last_eval.json"):
        p = run_dir / f
        if p.exists():
            p.unlink()
    eps = eval_val_v2._episodes(False, True, None)
    slots = [(ep, cond) for ep, _k in eps for cond in ("A", "B")]
    cache = eval_val_v2.load_cache(run_dir)
    keys = [f"{ep.name}|{ep.parent.name}|{cond}" for ep, cond in slots]
    lookup = {}
    for k in keys:
        have = cache.get(k, {})
        lookup[k] = {"present_baselines": sorted(have.keys()),
                     "missing_baselines": [b for b in ("fixed_c2", "dpp_c2", "fifo", "rl_25")
                                           if b not in have]}
    print(f"[audit4] fast-subset slots={len(slots)} cache_slots_loaded={len(cache)}", flush=True)
    for k, v in lookup.items():
        print(f"[audit4] key={k} present={v['present_baselines']} missing={v['missing_baselines']}", flush=True)
    pol = eval_val_v2.TorchMeanPolicy(T.PPONet("full", init_gain=0.0).actor)
    t0 = time.time()
    res1 = eval_val_v2.evaluate(pol, run_dir=run_dir, fast_subset=True,
                                cache=copy.deepcopy(cache), verbose=False)
    wall1 = time.time() - t0
    print(f"[audit4] COLD validate wall={wall1:.2f}s timing={res1['timing']}", flush=True)
    cache2 = eval_val_v2.load_cache(run_dir)
    lookup2 = {k: sorted(cache2.get(k, {}).keys()) for k in keys}
    t1 = time.time()
    res2 = eval_val_v2.evaluate(pol, run_dir=run_dir, fast_subset=True,
                                cache=cache2, verbose=False)
    wall2 = time.time() - t1
    print(f"[audit4] WARM validate wall={wall2:.2f}s timing={res2['timing']}", flush=True)
    print(f"[audit4] warm keys present={lookup2}", flush=True)
    out = {"cache_key_lookup_cold": lookup, "cold_wall_s": round(wall1, 2),
           "cold_timing": res1["timing"], "warm_wall_s": round(wall2, 2),
           "warm_timing": res2["timing"],
           "warm_cache_keys": {k: sorted(v) for k, v in lookup2.items()},
           "full_cache_after_cold": cache2,
           "mean_fixed_c2_A": res1.get("mean_fixed_c2_A"), "mean_v2_A_zero_init": res1.get("mean_v2_A")}
    # do_eval gating inspection (train loop)
    out["train_do_eval_lines"] = _code_lines(ROOT / "v2/train/train_recurrent_ppo.py",
                                             ["do_eval", "eval_every", "last_eval ="])
    for ln in out["train_do_eval_lines"]:
        print(f"[audit4] train: {ln}", flush=True)
    return out


# ---------------------------------------------------------------- Audit 1
def _wrap_chunk_eval(ro, sink):
    orig = T.chunk_eval

    def wrapped(net, idx, t0, ee, seq_len, G, X, MASK, U_RB, U_DN, U_DB, DON, H_INIT, HC_INIT, dev):
        lp, val, ent = orig(net, idx, t0, ee, seq_len, G, X, MASK, U_RB, U_DN, U_DB, DON,
                            H_INIT, HC_INIT, dev)
        with torch.no_grad():
            offs = torch.arange(seq_len)
            t_idx = t0.unsqueeze(1) + offs.to(dev)
            e_idx = ee.unsqueeze(1).expand(int(idx.shape[0]), seq_len)
            old = torch.from_numpy(ro.OLD_LP).to(dev)[t_idx, e_idx]
            valid = torch.from_numpy(ro.ALIVE).to(dev)[t_idx, e_idx]
            lr_ = (lp - old)
            ratio = lr_.exp()
            m = valid > 0
            vals = lr_[m].cpu().numpy()
            rvals = ratio[m].cpu().numpy()
            sink.append({
                "call": len(sink),
                "log_ratio_min_mean_max": _stats(vals),
                "ratio_min_mean_max": _stats(rvals),
                "k3_k1_mean": round(float(np.mean((rvals - 1.0) - np.log(rvals))), 8),
                "clipfrac": round(float(np.mean(np.abs(rvals - 1.0) > 0.2)), 6),
                "max_abs_log_ratio": round(float(np.max(np.abs(vals))), 6),
            })
        return lp, val, ent
    return orig, wrapped


def _replay_stats(net, ro, seq_len):
    dev = torch.device("cpu")
    G = torch.from_numpy(ro.G); X = torch.from_numpy(ro.X); MASK = torch.from_numpy(ro.MASK)
    U_RB = torch.from_numpy(ro.U_RB); U_DN = torch.from_numpy(ro.U_DN); U_DB = torch.from_numpy(ro.U_DB)
    DON = torch.from_numpy(ro.DON); H_INIT = torch.from_numpy(ro.H_INIT); HC_INIT = torch.from_numpy(ro.HC_INIT)
    n_seq = ro.T // seq_len
    idx = torch.arange(n_seq * ro.E)
    t0 = torch.arange(0, ro.T, seq_len).repeat_interleave(ro.E)
    ee = torch.arange(ro.E).repeat(n_seq)
    with torch.no_grad():
        lp, _val, _ent = T.chunk_eval(net, idx, t0, ee, seq_len, G, X, MASK, U_RB, U_DN, U_DB,
                                      DON, H_INIT, HC_INIT, dev)
    lp_out = np.zeros((ro.T, ro.E))
    for c in range(n_seq * ro.E):
        s, e = int(t0[c]), int(ee[c])
        lp_out[s:s + seq_len, e] = lp[c].numpy()
    valid = ro.ALIVE > 0
    lr_ = lp_out[valid] - ro.OLD_LP[valid]
    ratio = np.exp(lr_)
    full = lp_out - ro.OLD_LP
    am = int(np.argmax(np.abs(full)))
    at, ae = np.unravel_index(am, full.shape)
    return {"log_ratio_min_mean_max": _stats(lr_), "ratio_min_mean_max": _stats(ratio),
            "k3_mean": round(float(np.mean((ratio - 1.0) - lr_)), 8),
            "k2_half_mean_sq": round(float(0.5 * np.mean(lr_ ** 2)), 8),
            "signed_mean_old_minus_new": round(float(np.mean(-lr_)), 8),
            "clipfrac": round(float(np.mean(np.abs(ratio - 1.0) > 0.2)), 6),
            "max_abs_log_ratio": round(float(np.max(np.abs(lr_))), 6),
            "argmax_t_e": [int(at), int(ae)],
            "frac_abs_log_ratio_gt_1": round(float(np.mean(np.abs(lr_) > 1.0)), 6),
            "p99_abs_log_ratio": round(float(np.percentile(np.abs(lr_), 99)), 6)}


def _det_actions(net, ro, seq_len):
    """Deterministic (mean) actions forwarded over stored rollout obs."""
    net.eval()
    h = torch.zeros(ro.E, 32); hc = torch.zeros(ro.E, 32)
    drbs, dns, dbs = [], [], []
    with torch.no_grad():
        for t in range(ro.T):
            dp = torch.from_numpy(ro.DON[t - 1] if t > 0 else np.zeros(ro.E, np.float32))
            h = h * (1.0 - dp).unsqueeze(-1); hc = hc * (1.0 - dp).unsqueeze(-1)
            out = net.actor(torch.from_numpy(ro.G[t]), torch.from_numpy(ro.X[t]),
                            torch.from_numpy(ro.MASK[t]), h, hc)
            h, hc = out["h"], out["hc"]
            drbs.append(out["delta_rb"].numpy().copy())
            dns.append(out["delta_n"].numpy().copy()); dbs.append(out["delta_b"].numpy().copy())
    drb = np.asarray(drbs); dn = np.asarray(dns); db = np.asarray(dbs)
    return {"delta_rb": _stats(drb), "mean_rb": round(float(0.20 + drb.mean()), 6),
            "delta_n_active_mean_abs": round(float(np.abs(dn[ro.MASK > 0]).mean()), 6),
            "delta_n_min_max": [round(float(dn.min()), 4), round(float(dn.max()), 4)],
            "delta_b_min_max": [round(float(db.min()), 4), round(float(db.max()), 4)]}


def _rollout_actions(ro):
    a_rb = np.clip(ro.U_RB, -0.20, 0.65)
    return {"stochastic_clipped_delta_rb": _stats(a_rb),
            "mean_rb_passed_to_env": round(float(0.20 + a_rb.mean()), 6),
            "frac_raw_u_rb_clipped_low": round(float(np.mean(ro.U_RB < -0.20)), 4),
            "frac_raw_u_rb_clipped_high": round(float(np.mean(ro.U_RB > 0.65)), 4),
            "raw_u_dn_min_max": [round(float(ro.U_DN.min()), 4), round(float(ro.U_DN.max()), 4)],
            "raw_u_db_min_max": [round(float(ro.U_DB.min()), 4), round(float(ro.U_DB.max()), 4)]}


def _adv_diag(ro, pop):
    vals_real = np.zeros_like(ro.VAL, dtype=np.float64)
    for e in range(ro.E):
        vals_real[:, e] = pop.denorm(int(ro.REG[0, e]), ro.VAL[:, e].astype(np.float64))
    adv, ret = T.gae(ro.REW.astype(np.float64), vals_real, ro.DON.astype(np.float64), ro.ALIVE)
    rew_by_t = ro.REW.mean(1)
    adv_by_bucket = {}
    bounds = [(0, 32), (32, 64), (64, 96), (96, ro.T)]
    for a, b in bounds:
        if a < ro.T:
            adv_by_bucket[f"t{a}-{min(b, ro.T)-1}"] = round(float(adv[a:b].mean()), 4)
    return {"reward_mean_t0": round(float(rew_by_t[0]), 4),
            "reward_mean_t31": round(float(rew_by_t[min(31, ro.T - 1)]), 4),
            "reward_mean_t_last": round(float(rew_by_t[-1]), 4),
            "reward_std_across_t_of_tmean": round(float(rew_by_t.std()), 4),
            "reward_std_across_envs_at_t0": round(float(ro.REW[0].std()), 4),
            "reward_std_across_envs_at_tlast": round(float(ro.REW[-1].std()), 4),
            "raw_adv_std": round(float(adv.std()), 4),
            "raw_adv_mean_by_t_bucket": adv_by_bucket,
            "ret_mean_std": [round(float(ret.mean()), 3), round(float(ret.std()), 3)]}


COND_B_KW = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3, telemetry_loss_pct=2,
                 grant_delay_ticks=1, edge_buffer_capacity=2000, coupled_stall=True)


def _fresh_opt(net, lr=1e-3):
    crit_ids = set()
    for n, p in net.named_parameters():
        if n.startswith("actor.critic"):
            crit_ids.add(id(p))
    actor_params = [p for p in net.parameters() if id(p) not in crit_ids]
    critic_params = [p for p in net.parameters() if id(p) in crit_ids]
    T.ACTOR_PARAMS = actor_params
    T.CRITIC_PARAMS = critic_params
    return torch.optim.Adam([{"params": actor_params, "lr": lr},
                             {"params": critic_params, "lr": lr * 2.0}], eps=1e-5)


def audit1():
    print("=== AUDIT 1: per-minibatch pre-step vs post-update replay KL ===", flush=True)
    ep = ROOT / "data/traces/v35_val_N6_faulty/ep001"
    torch.manual_seed(0); np.random.seed(0)
    net = T.PPONet("full", init_gain=0.01, log_std_rb=-0.9, log_std_node=-1.1)
    opt = _fresh_opt(net, 1e-3)
    pop = T.PopArt()
    E, TT, SEQ = 8, 128, 32
    env = VecEdgeEnv(E, n_max=64, ticks=6550)
    env.reset_from_v1_paths([(ep, COND_B_KW)] * E)
    ema = np.zeros((E, 5))
    prev = {"qn": env.sh_qn[:, :env._ub.n_max].copy(), "qb": env.sh_qb[:, :env._ub.n_max].copy(),
            "deliv": np.zeros(E), "tokens": np.zeros(E)}
    h = np.zeros((E, 32))
    net.eval()
    det_before = None
    ro, _ = T.collect_rollout(net, env, None, 1, TT, E, ema, prev, h)
    det_before = _det_actions(net, ro, SEQ)
    roll_act = _rollout_actions(ro)
    adv_diag = _adv_diag(ro, T.PopArt())  # fresh pop: denorm = identity at rollout 0
    sink = []
    orig, wrapped = _wrap_chunk_eval(ro, sink)
    T.EPOCHS, T.MB = 4, 4
    net.train()
    t_upd = time.time()
    stats = T.update(net, opt, pop, ro, SEQ, 0.005, 0.0, device="cpu")
    upd_s = time.time() - t_upd
    T.chunk_eval = orig
    replay = _replay_stats(net, ro, SEQ)
    det_after = _det_actions(net, ro, SEQ)
    print(f"[audit1] update_s={upd_s:.1f} logged_stats_kl_mean(pre-step)={stats['kl']:.8f} "
          f"clipfrac={stats['clipfrac']:.4f}", flush=True)
    print(f"[audit1] replay_after: {replay}", flush=True)
    for s in sink[:3] + sink[-3:]:
        print(f"[audit1] minibatch {s}", flush=True)
    print(f"[audit1] det_before={det_before}", flush=True)
    print(f"[audit1] det_after={det_after}", flush=True)
    print(f"[audit1] rollout_actions={roll_act}", flush=True)
    print(f"[audit1] adv_diag={adv_diag}", flush=True)
    code = _code_lines(ROOT / "v2/train/train_recurrent_ppo.py",
                       ["ratio = ", "kl = float", "cf = float", "pg = -torch.min",
                        "a_rb = np.clip", "a_dn = np.clip", "adv[m] = ", "adv = (adv - a_mean)",
                        "next_v = values", "lr = LR0", "clip_grad_norm_"])
    for ln in code:
        print(f"[audit1] code {ln}", flush=True)
    return {"setting": "faulty ep001 CondB E=8 T=128 seq=32 epochs=4 MB=4 lr=1e-3(broadcast in update)",
            "logged_kl_mean_pre_step": round(float(stats["kl"]), 8),
            "logged_clipfrac_pre_step": round(float(stats["clipfrac"]), 6),
            "logged_grad_actor": round(float(stats["grad_actor"]), 4),
            "logged_grad_critic": round(float(stats["grad_critic"]), 4),
            "per_minibatch_pre_step": sink, "replay_after_update": replay,
            "deterministic_actions_before": det_before, "deterministic_actions_after": det_after,
            "rollout_stochastic_actions_to_env": roll_act, "advantage_diag": adv_diag,
            "code_lines": code}


def make_old_174_batch():
    """Exact replication of test_ppo_overfit_sanity.make_spec(seed=12, want_b=True)."""
    gen = ProceduralEnvGen(n_max=48, ticks=2000)
    rng = np.random.default_rng(12)
    best, best_load = None, -1
    for _ in range(40):
        batch = gen.generate(stage=2, n_envs=1, seed=int(rng.integers(0, 1 << 30)))
        if bool(int(batch["condB"][0])) != True:  # noqa: E712
            continue
        load = int(batch["arrivals_new"].sum() + batch["arrivals_back"].sum())
        if load > best_load:
            best, best_load = batch, load
    return best, best_load


def audit1b():
    print("=== AUDIT 1b: overfit-B 174.90ep replication (T=32, 5 updates) ===", flush=True)
    batch, load = make_old_174_batch()
    print(f"[audit1b] old-ep reproduced load={load} condB={int(batch['condB'][0])} "
          f"active_n={int(batch['active_n'][0])}", flush=True)
    torch.manual_seed(12); np.random.seed(12)
    net = T.PPONet("full", init_gain=0.01, log_std_rb=-0.9, log_std_node=-1.1)
    # EXACT overfit-test param split (critic_gru falls in NEITHER group)
    T.ACTOR_PARAMS = [p for n, p in net.named_parameters() if not n.startswith("actor.critic")]
    T.CRITIC_PARAMS = list(net.actor.critic.parameters())
    opt = torch.optim.Adam([{"params": T.ACTOR_PARAMS, "lr": 1e-3},
                            {"params": T.CRITIC_PARAMS, "lr": 2e-3}], eps=1e-5)
    pop = T.PopArt()
    E = 8
    rep = {k: (np.repeat(v[:1], E, axis=0) if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == 1 else v)
           for k, v in batch.items() if k != "meta"}
    env = VecEdgeEnv(n_envs=E, n_max=48, ticks=2000)
    traj = []
    T.EPOCHS, T.MB = 4, 4
    for it in range(5):
        env.reset_from_episode_arrays(rep)
        ema = np.zeros((E, 5))
        prev = {"qn": env.sh_qn[:, :48].copy(), "qb": env.sh_qb[:, :48].copy(),
                "deliv": np.zeros(E), "tokens": np.zeros(E)}
        h = np.zeros((E, 32))
        net.eval()
        ro, _h = T.collect_rollout(net, env, None, 2, 32, E, ema, prev, h)
        sink = []
        orig, wrapped = _wrap_chunk_eval(ro, sink)
        T.chunk_eval = wrapped
        net.train()
        stats = T.update(net, opt, pop, ro, 32, 0.005 - 0.0045 * (it / 35), it / 35, device="cpu")
        T.chunk_eval = orig
        replay = _replay_stats(net, ro, 32)
        det = _det_actions(net, ro, 32)
        pre_k3 = [s["k3_k1_mean"] for s in sink]
        row = {"update": it, "logged_kl_mean": round(float(stats["kl"]), 8),
               "per_minibatch_pre_k3": pre_k3, "replay_k3_after": replay["k3_mean"],
               "replay_max_abs_log_ratio": replay["max_abs_log_ratio"],
               "det_mean_rb": det["mean_rb"], "det_delta_rb": det["delta_rb"],
               "grad_actor": round(float(stats["grad_actor"]), 4),
               "rew_t0_t31_envmean": [round(float(ro.REW[0].mean()), 4), round(float(ro.REW[-1].mean()), 4)]}
        traj.append(row)
        print(f"[audit1b] {row}", flush=True)
    return {"reproduced_load": int(load), "trajectory_5_updates": traj,
            "param_split_note": "overfit-test split: actor.critic_gru in NEITHER optimizer group"}


# ---------------------------------------------------------------- Audit 2
ACTIONS = [("drb=-0.20_rb0.00", -0.20, "zero"), ("drb=-0.10_rb0.10", -0.10, "zero"),
           ("drb=+0.00_FixedC2", 0.0, "zero"), ("drb=+0.30_rb0.50", 0.30, "zero"),
           ("drb=+0.60_rb0.80", 0.60, "zero"), ("drb=0_dn_alt_pm1.5", 0.0, "alt"),
           ("drb=0_dn_uniform+1.5_diag", 0.0, "uniform")]


def _sweep_env(env, ticks):
    E = env.E
    rb = np.array([a[1] for a in ACTIONS], dtype=np.float64)
    dn = np.zeros((E, env._ub.n_max))
    for j, (_n, _d, kind) in enumerate(ACTIONS):
        if kind == "alt":
            dn[j, :64:2] = 1.5; dn[j, 1:64:2] = -1.5
        elif kind == "uniform":
            dn[j] = 1.5
    db = np.zeros_like(dn)
    info = None
    for _ in range(ticks // 5 + 5):
        _, _, _, _, done, info = env.step(rb, dn, db)
        if done.all():
            break
    return {ACTIONS[j][0]: round(float(info["sla_v3"][j]), 4) for j in range(E)}


def audit2():
    print("=== AUDIT 2: constant-action headroom sweep ===", flush=True)
    results = {}
    eps = eval_val_v2._episodes(False, True, None)
    for ep, _kind in eps:
        for cond, kw in (("A", {}), ("B", COND_B_KW)):
            env = VecEdgeEnv(len(ACTIONS), n_max=64, ticks=6550)
            env.reset_from_v1_paths([(ep, kw)] * len(ACTIONS))
            row = _sweep_env(env, 6550)
            key = f"{ep.parent.name}/{ep.name}|Cond{cond}"
            results[key] = row
            fixed = row["drb=+0.00_FixedC2"]
            best_name = min((k for k in row if "diag" not in k), key=lambda k: row[k])
            print(f"[audit2] {key} fixed={fixed:.3f} best={best_name}={row[best_name]:.3f} "
                  f"headroom={fixed - row[best_name]:.3f} row={row}", flush=True)
    # old procedural 174.90 episode
    batch, _load = make_old_174_batch()
    E = len(ACTIONS)
    rep = {k: (np.repeat(v[:1], E, axis=0) if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == 1 else v)
           for k, v in batch.items() if k != "meta"}
    env = VecEdgeEnv(E, n_max=48, ticks=2000)
    env.reset_from_episode_arrays(rep)
    row = _sweep_env(env, 2000)
    results["procedural_old174.90|CondB"] = row
    fixed = row["drb=+0.00_FixedC2"]
    best_name = min((k for k in row if "diag" not in k), key=lambda k: row[k])
    print(f"[audit2] procedural_old174.90 fixed={fixed:.3f} best={best_name}={row[best_name]:.3f} "
          f"headroom={fixed - row[best_name]:.3f} row={row}", flush=True)
    picks = {}
    for cond in ("A", "B"):
        cand = [(k, v["drb=+0.00_FixedC2"] - min(x for kk, x in v.items() if "diag" not in kk))
                for k, v in results.items() if k.endswith(f"|Cond{cond}") and "/" in k]
        picks[f"Cond{cond}"] = max(cand, key=lambda z: z[1])
    print(f"[audit2] PICKS (max headroom): {picks}", flush=True)
    return {"sweep_by_episode_cond": results,
            "proven_headroom_picks": {k: {"episode": v[0], "headroom_sla_pts": round(float(v[1]), 4)}
                                      for k, v in picks.items()},
            "actions": [a[0] for a in ACTIONS]}


# ---------------------------------------------------------------- Audit 3
def audit3():
    print("=== AUDIT 3: procedural Clean-A vs Imperfect-B (Stage2, 2000 ticks, Fixed-C2) ===", flush=True)
    gen = ProceduralEnvGen(n_max=48, ticks=2000)
    rng = np.random.default_rng(2026)
    rec = {"A": [], "B": []}
    E = 16
    batches = 0
    while (len(rec["A"]) < 100 or len(rec["B"]) < 100) and batches < 60:
        batches += 1
        batch = gen.generate(stage=2, n_envs=E, seed=int(rng.integers(0, 1 << 30)))
        env = VecEdgeEnv(E, n_max=48, ticks=2000)
        env.reset_from_episode_arrays(batch)
        rewards = [[] for _ in range(E)]
        done_prev = np.zeros(E, bool)
        info = None
        gamma_d = {g: np.power(g, np.arange(500)) for g in (0.995, 0.999)}
        for _step in range(405):
            _, _, _, rew, done, info = env.step_baseline("fixed_c2")
            for e in range(E):
                if not done_prev[e]:
                    rewards[e].append(float(rew[e]))
            done_prev = np.asarray(done, bool)
            if done.all():
                break
        for e in range(E):
            reg = "B" if int(batch["condB"][e]) else "A"
            r = np.asarray(rewards[e])
            rec[reg].append({
                "sla": round(float(info["sla_v3"][e]), 4),
                "sum_dense": round(float(r.sum()), 3),
                "disc_0995": round(float(np.sum(r * gamma_d[0.995][:len(r)])), 3),
                "disc_0999": round(float(np.sum(r * gamma_d[0.999][:len(r)])), 3),
                "n_macros": int(len(r)),
                "conservation_err": round(float(info["conservation_err"][e]), 3)})
        print(f"[audit3] batch {batches}: A={len(rec['A'])} B={len(rec['B'])}", flush=True)
    out = {}
    for reg, rows in rec.items():
        sla = np.array([r["sla"] for r in rows])
        neg = -sla
        out[reg] = {
            "n": len(rows),
            "sla_min_p25_median_p75_max": [round(float(np.percentile(sla, q)), 4) for q in (0, 25, 50, 75, 100)],
            "pct_sla_ge_10": round(float(np.mean(sla >= 10.0) * 100), 2),
            "mean_sla": round(float(sla.mean()), 4),
            "spearman_sum_dense_vs_negSLA": round(_spearman([r["sum_dense"] for r in rows], neg), 4),
            "spearman_disc0995_vs_negSLA": round(_spearman([r["disc_0995"] for r in rows], neg), 4),
            "spearman_disc0999_vs_negSLA": round(_spearman([r["disc_0999"] for r in rows], neg), 4),
            "max_abs_conservation_err": round(float(np.max(np.abs([r["conservation_err"] for r in rows]))), 6)}
        print(f"[audit3] {reg}: {out[reg]}", flush=True)
    out["n_batches"] = batches
    return out


def main():
    t_all = time.time()
    RECEIPT["audit4_val_cache"] = audit4()
    RECEIPT["audit1"] = audit1()
    RECEIPT["audit1b_overfit_replication"] = audit1b()
    RECEIPT["audit2_headroom"] = audit2()
    RECEIPT["audit3_procedural"] = audit3()
    RECEIPT["total_wall_s"] = round(time.time() - t_all, 2)
    p = ROOT / "v2/reports/audit_v2_blockers_receipt.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    # full cache is bulky but needed for the prebake fix; keep it in the receipt
    p.write_text(json.dumps(RECEIPT, indent=1))
    print(f"[audit] DONE wall={RECEIPT['total_wall_s']}s -> {p}", flush=True)


if __name__ == "__main__":
    main()
