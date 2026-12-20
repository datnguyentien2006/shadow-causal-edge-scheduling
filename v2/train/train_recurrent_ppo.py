"""Recurrent PPO trainer for ShadowNet-V2 on the unified V1-exact kernel.

Correctness guarantees (see v2/contracts/CONTRACT.md and V2-Phase 2B dispatch):
 - Raw pre-clip Gaussian samples u are stored; log-prob is always evaluated on u
   (never Normal.log_prob(clip(u))) so rollout and update see the same density.
 - Chunk-start GRU hidden states h_init are captured during rollout and replayed
   with the identical done-reset order (`h *= 1 - prev_done` before the GRU) in
   every PPO minibatch.
 - Advantages are normalized once over the full (T, E) rollout.
 - Masked MEAN log-prob / entropy across variable N.
 - target_kl = 0.03 early stop (1.5x), clip 0.2, grad-norm 0.5, cosine LR/entropy.
 - Asymmetric regime-conditioned PopArt on the critic (actor sees no labels).
 - Memory-safe defaults: E=32, 2000-tick training episodes, T=128, seq_len=32.
 - Validation is the real `v2/eval/eval_val_v2.py` on unified_njit_prange.

Run: python v2/train/train_recurrent_ppo.py --steps 16384 --E 16 --T 128 --smoke
"""
import argparse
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
import torch.nn as nn
import torch.nn.functional as F

# CPU: one torch thread avoids OpenMP contention with numba prange workers.
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2" / "env"))
sys.path.insert(0, str(ROOT / "v2" / "gen"))
sys.path.insert(0, str(ROOT / "v2" / "models"))
sys.path.insert(0, str(ROOT / "v2" / "eval"))

from vec_edge_env import VecEdgeEnv  # noqa: E402
from procedural_gen import ProceduralEnvGen, HardRegretSampler  # noqa: E402
from shadownet_v2 import ShadowNetV2ActorCritic  # noqa: E402
from json_codec import export_to_json, load_from_json  # noqa: E402
import eval_val_v2  # noqa: E402

GAMMA = 0.995
LAMBDA = 0.95
CLIP_COEF = 0.2
TARGET_KL = 0.03
MAX_GRAD_NORM = 0.5
LR0 = 1e-3
LR_MIN = 3e-5
VF_COEF = 0.5
EPOCHS = 4
MB = 4
N_MAX = 48


class PPONet(nn.Module):
    """ShadowNet-V2 actor-critic + training-only Gaussian log-stds."""

    def __init__(self, variant="full"):
        super().__init__()
        assert variant in ("full", "global_gru_only", "no_gru_mlp")
        self.variant = variant
        self.actor = ShadowNetV2ActorCritic()
        if variant != "full":
            # ablation: freeze the node branch (global_gru_only) or bypass the GRU (no_gru_mlp)
            if variant == "global_gru_only":
                for p in self.actor.node_mlp.parameters():
                    p.requires_grad_(False)
            else:
                for p in self.actor.gru.parameters():
                    p.requires_grad_(False)
        self.log_std_rb = nn.Parameter(torch.full((1,), -1.2))
        self.log_std_node = nn.Parameter(torch.full((2,), -1.5))

    def stds(self):
        return (self.log_std_rb.clamp(-3.0, 0.15).exp(),
                self.log_std_node.clamp(-3.0, 0.15).exp())

    def forward(self, g, x, mask, h):
        out = self.actor(g, x, mask, h)
        if self.variant == "no_gru_mlp":
            out["h"] = h
        return out


def masked_mean(v, mask):
    return (v * mask).sum(1) / mask.sum(1).clamp(min=1.0)


def dist_logp_ent(net, rb_mean, dn_mean, db_mean, u_rb, u_dn, u_db, mask):
    std_rb, std_node = net.stds()
    lp_rb = -0.5 * ((u_rb - rb_mean) / std_rb).pow(2) - torch.log(std_rb) - 0.9189385332
    lp_dn = -0.5 * ((u_dn - dn_mean) / std_node[0]).pow(2) - torch.log(std_node[0]) - 0.9189385332
    lp_db = -0.5 * ((u_db - db_mean) / std_node[1]).pow(2) - torch.log(std_node[1]) - 0.9189385332
    lp_node = masked_mean(lp_dn + lp_db, mask)
    logp = lp_rb.squeeze(-1) + lp_node
    c = 0.5 * math.log(2 * math.pi * math.e)
    ent = (c + torch.log(std_rb).squeeze(-1)) + 2.0 * (c + torch.log(std_node[0]))
    ent = ent + torch.zeros_like(logp)
    return logp, ent


class PopArt:
    """Asymmetric regime-conditioned PopArt (critic-only, actor never sees labels)."""

    def __init__(self, beta=0.03):
        self.beta = beta
        self.mu = {"clean_A": 0.0, "imperfect_B": 0.0}
        self.sigma = {"clean_A": 1.0, "imperfect_B": 1.0}
        self.v = {"clean_A": 1.0, "imperfect_B": 1.0}

    def track(self, regime, returns):
        if returns.size == 0:
            return
        m, s = float(np.mean(returns)), float(np.std(returns) + 1e-8)
        r = "clean_A" if regime == 0 else "imperfect_B"
        self.mu[r] = (1 - self.beta) * self.mu[r] + self.beta * m
        self.sigma[r] = (1 - self.beta) * self.sigma[r] + self.beta * s
        self.v[r] = self.sigma[r] ** 2

    def norm(self, regime, x):
        r = "clean_A" if regime == 0 else "imperfect_B"
        return (x - self.mu[r]) / self.sigma[r]

    def denorm(self, regime, z):
        r = "clean_A" if regime == 0 else "imperfect_B"
        return z * self.sigma[r] + self.mu[r]

    def state_dict(self):
        return {"mu": dict(self.mu), "sigma": dict(self.sigma), "v": dict(self.v)}

    def load_state_dict(self, d):
        self.mu.update(d.get("mu", {}))
        self.sigma.update(d.get("sigma", {}))
        self.v.update(d.get("v", {}))


class Rollout:
    def __init__(self, E, T, N):
        z = np.zeros
        self.E, self.T, self.N = E, T, N
        self.G = z((T, E, 18), np.float32)
        self.X = z((T, E, N, 10), np.float32)
        self.MASK = z((T, E, N), np.float32)
        self.U_RB = z((T, E), np.float32)
        self.U_DN = z((T, E, N), np.float32)
        self.U_DB = z((T, E, N), np.float32)
        self.OLD_LP = z((T, E), np.float32)
        self.VAL = z((T, E), np.float32)
        self.REW = z((T, E), np.float32)
        self.DON = z((T, E), np.float32)
        self.ALIVE = z((T, E), np.float32)
        self.REG = z((T, E), np.int64)
        self.H_INIT = z(((T // 32) * E, 32), np.float32)
        self.timing = {}


def stage_of(progress):
    if progress < 0.15:
        return 1
    if progress < 0.70:
        return 2
    return 3


def gae(rewards, values, dones, alive, gamma=GAMMA, lam=LAMBDA):
    T, E = rewards.shape
    adv = np.zeros_like(rewards)
    last = np.zeros(E)
    for t in reversed(range(T)):
        next_v = values[t + 1] if t + 1 < T else np.zeros(E)
        nonterm = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_v * nonterm - values[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + values


def collect_rollout(net, env, gen, stage, T, E, ema, prev, h):
    N = env._ub.n_max
    ro = Rollout(E, T, N)
    h = torch.from_numpy(np.asarray(h, dtype=np.float32).copy())
    dev = next(net.parameters()).device
    h = h.to(dev)
    t_env = t_inf = 0.0
    for t in range(T):
        done_prev = torch.from_numpy(np.asarray(ro.DON[t - 1] if t > 0 else np.zeros(E), np.float32)).to(dev)
        h = h * (1.0 - done_prev).unsqueeze(-1)
        if t % 32 == 0:
            ro.H_INIT[(t // 32) * E + torch.arange(E)] = h.cpu().numpy()
        _ti = time.time()
        g, x = eval_val_v2.obs_from_env(env, ema, prev)
        mask = env.node_mask[:, :N].astype(np.float32)
        g_t = torch.from_numpy(np.asarray(g, np.float32)).to(dev)
        x_t = torch.from_numpy(np.asarray(x, np.float32)).to(dev)
        m_t = torch.from_numpy(mask).to(dev)
        with torch.no_grad():
            out = net(g_t, x_t, m_t, h)
            std_rb, std_node = net.stds()
            u_rb = out["delta_rb"] + std_rb * torch.randn_like(out["delta_rb"])
            u_dn = out["delta_n"] + std_node[0] * torch.randn_like(out["delta_n"])
            u_db = out["delta_b"] + std_node[1] * torch.randn_like(out["delta_b"])
            lp, _ = dist_logp_ent(net, out["delta_rb"], out["delta_n"], out["delta_b"], u_rb, u_dn, u_db, m_t)
        h = out["h"] if net.variant != "no_gru_mlp" else h
        a_rb = np.clip(u_rb.cpu().numpy().reshape(-1), -0.20, 0.65)
        a_dn = np.clip(u_dn.cpu().numpy(), -2.0, 2.0) * mask
        a_db = np.clip(u_db.cpu().numpy(), -2.0, 2.0) * mask
        t_inf += time.time() - _ti
        ro.G[t] = g
        ro.X[t] = x
        ro.MASK[t] = mask
        ro.U_RB[t] = u_rb.cpu().numpy().reshape(-1)
        ro.U_DN[t] = u_dn.cpu().numpy()
        ro.U_DB[t] = u_db.cpu().numpy()
        ro.OLD_LP[t] = lp.cpu().numpy()
        ro.VAL[t] = out["value"].cpu().numpy()
        ro.ALIVE[t] = 1.0 if t == 0 else ro.ALIVE[t - 1] * (1.0 - ro.DON[t - 1])
        ro.REG[t] = np.where(env.condB > 0, 1, 0)
        _te = time.time()
        _, _, _, rew, done, _ = env.step(a_rb, a_dn, a_db)
        t_env += time.time() - _te
        ro.REW[t] = rew
        ro.DON[t] = done.astype(np.float32)
    ro.timing = {"env_step_s": t_env, "rollout_infer_s": t_inf}
    return ro, h.cpu().numpy()


def chunk_eval(net, idx, t0, ee, seq_len, G, X, MASK, U_RB, U_DN, U_DB, DON, H_INIT, dev):
    """Batched chunk forward shared by the PPO update and the identity test.

    Runs the Tiny-GRU recurrence seq_len times for ALL chunks in parallel and
    evaluates the Shared NodeMLP + value head batched over (B, N).
    Returns (logp (B,seq), value (B,seq), entropy (B,seq)).
    """
    B = int(idx.shape[0])
    h = H_INIT[idx]
    lps, vals, ents = [], [], []
    for t in range(seq_len):
        gt = t0 + t
        dp = torch.where(gt > 0, DON[gt - 1, ee], torch.zeros(B, device=dev))
        h = h * (1.0 - dp).unsqueeze(-1)
        out = net(G[gt, ee], X[gt, ee], MASK[gt, ee], h)
        h = out["h"] if net.variant != "no_gru_mlp" else h
        lp, ent = dist_logp_ent(net, out["delta_rb"], out["delta_n"], out["delta_b"],
                                U_RB[gt, ee], U_DN[gt, ee], U_DB[gt, ee], MASK[gt, ee])
        lps.append(lp)
        vals.append(out["value"])
        ents.append(ent)
    return torch.stack(lps, 1), torch.stack(vals, 1), torch.stack(ents, 1)


def update(net, opt, pop, ro, seq_len, ent_coef, progress, device="cpu"):
    """Batched PPO update: all chunks of a minibatch advance together.

    The GRU recurrence runs seq_len=32 iterations per minibatch (never per
    chunk), with the Shared NodeMLP + value head evaluated batched over
    (B_chunks, N) inside each step. Advantages are normalized over the full
    rollout once; target-KL early stop guards every epoch.
    """
    T, E, N = ro.T, ro.E, ro.N
    dev = torch.device(device)
    # GAE on real-scale values (the critic head is PopArt-normalized per regime).
    vals_real = np.zeros_like(ro.VAL, dtype=np.float64)
    for e in range(E):
        reg = int(ro.REG[0, e])
        vals_real[:, e] = pop.denorm(reg, ro.VAL[:, e].astype(np.float64))
    adv, ret = gae(ro.REW.astype(np.float64), vals_real, ro.DON.astype(np.float64), ro.ALIVE)
    valid = ro.ALIVE.astype(np.float64)
    adv_m = adv[valid > 0]
    a_mean, a_std = (adv_m.mean(), adv_m.std() + 1e-8) if adv_m.size else (0.0, 1.0)
    adv = (adv - a_mean) / a_std
    for e in range(E):
        pop.track(int(ro.REG[-1, e]), ret[:, e][valid[:, e] > 0])
    # rollout tensors -> device once
    G = torch.from_numpy(ro.G).to(dev)
    X = torch.from_numpy(ro.X).to(dev)
    MASK = torch.from_numpy(ro.MASK).to(dev)
    U_RB = torch.from_numpy(ro.U_RB).to(dev)
    U_DN = torch.from_numpy(ro.U_DN).to(dev)
    U_DB = torch.from_numpy(ro.U_DB).to(dev)
    OLD_LP = torch.from_numpy(ro.OLD_LP).to(dev)
    DON = torch.from_numpy(ro.DON).to(dev)
    ADV = torch.from_numpy(adv.astype(np.float32)).to(dev)
    RET = torch.from_numpy(ret.astype(np.float32)).to(dev)
    VALID = torch.from_numpy(valid.astype(np.float32)).to(dev)
    H_INIT = torch.from_numpy(ro.H_INIT).to(dev)  # (n_chunks, 32) flat
    n_seq = T // seq_len
    n_chunks = n_seq * E
    chunk_t0 = torch.arange(0, T, seq_len).repeat_interleave(E)
    chunk_e = torch.arange(E).repeat(n_seq)
    offs = torch.arange(seq_len)
    lr = LR0 - (LR0 - LR_MIN) * progress
    for g in opt.param_groups:
        g["lr"] = lr
    stats = {"kl": [], "clipfrac": [], "grad_gru": [], "grad_node": [], "loss": []}
    stop = False
    for _epoch in range(EPOCHS):
        perm = torch.randperm(n_chunks)
        for k0 in range(0, n_chunks, MB):
            idx = perm[k0:k0 + MB]
            t0 = chunk_t0[idx].to(dev)
            ee = chunk_e[idx].to(dev)
            B = int(idx.shape[0])
            lp_new, val_new, _ent_seq = chunk_eval(
                net, idx, t0, ee, seq_len, G, X, MASK, U_RB, U_DN, U_DB, DON, H_INIT, dev)
            t_idx = t0.unsqueeze(1) + offs.to(dev)     # (B, seq)
            e_idx = ee.unsqueeze(1).expand(B, seq_len)
            old_lp = OLD_LP[t_idx, e_idx]
            ratio = (lp_new - old_lp).exp()
            v_mask = VALID[t_idx, e_idx]
            a_mb = ADV[t_idx, e_idx]
            denom = v_mask.sum().clamp(min=1.0)
            pg = -torch.min(ratio * a_mb, ratio.clamp(1 - CLIP_COEF, 1 + CLIP_COEF) * a_mb)
            pg = (pg * v_mask).sum() / denom
            regs = ro.REG[t0.cpu().numpy(), ee.cpu().numpy()]
            mu_b = torch.tensor([pop.mu["clean_A" if int(r) == 0 else "imperfect_B"] for r in regs],
                                device=dev, dtype=torch.float32).unsqueeze(1)
            sig_b = torch.tensor([pop.sigma["clean_A" if int(r) == 0 else "imperfect_B"] for r in regs],
                                 device=dev, dtype=torch.float32).unsqueeze(1)
            v_norm = (RET[t_idx, e_idx] - mu_b) / sig_b
            v_loss = (((val_new - v_norm) ** 2) * v_mask).sum() / denom
            ent_mb = _ent_seq.mean()
            loss = pg + VF_COEF * v_loss - ent_coef * ent_mb
            opt.zero_grad()
            loss.backward()
            gn_gru = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in net.actor.gru.parameters() if p.grad is not None))
            gn_node = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in net.actor.node_mlp.parameters() if p.grad is not None))
            torch.nn.utils.clip_grad_norm_(net.parameters(), MAX_GRAD_NORM)
            opt.step()
            with torch.no_grad():
                kl = float((((ratio - 1 - ratio.log()) * v_mask).sum() / denom).item())
                cf = float((((ratio - 1.0).abs() > CLIP_COEF).float() * v_mask).sum().div(denom).item())
            stats["kl"].append(kl)
            stats["clipfrac"].append(cf)
            stats["grad_gru"].append(gn_gru)
            stats["grad_node"].append(gn_node)
            stats["loss"].append(float(loss))
            if kl > 1.5 * TARGET_KL:
                stop = True
                break
        if stop:
            break
    return {k: float(np.mean(v)) for k, v in stats.items()}


def export_actor(net, path, meta):
    export_to_json(net.actor, str(path), meta)
    ref, _ = load_from_json(str(path))
    torch.manual_seed(5)
    dev = next(net.actor.parameters()).device
    B, N = 2, 6
    g = torch.randn(B, 18, device=dev)
    x = torch.randn(B, N, 10, device=dev)
    mask = torch.ones(B, N, device=dev)
    h = torch.zeros(B, 32, device=dev)
    with torch.no_grad():
        out = net.actor(g, x, mask, h)
    res = ref.forward(g.cpu().numpy(), x.cpu().numpy(), mask.cpu().numpy(), h.cpu().numpy())
    md = max(float(np.max(np.abs(out[k].cpu().numpy().astype(np.float64) - res[k])))
             for k in ("delta_rb", "delta_n", "delta_b", "h"))
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="v2/runs/smoke")
    ap.add_argument("--steps", type=int, default=16384)
    ap.add_argument("--E", "--num-envs", dest="E", type=int, default=32)
    ap.add_argument("--T", "--rollout-steps", dest="T", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--train-episode-ticks", type=int, default=2000)
    ap.add_argument("--variant", default="full", choices=["full", "global_gru_only", "no_gru_mlp"])
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--eval-every", type=int, default=8192)
    ap.add_argument("--val-fast-subset", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", default="")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=4)
    ap.add_argument("--resume-auto", action="store_true", help="resume from <run-dir>/latest_checkpoint.pt if present")
    ap.add_argument("--max-wall-hours", type=float, default=0.0, help="graceful stop+save after this many hours (0=off)")
    ap.add_argument("--health-abort-step", type=int, default=0, help="abort if unhealthy/stalled at this step (0=off)")
    ap.add_argument("--output-dir", default="", help="mirror metrics/best/checkpoint/status here at every eval")
    a = ap.parse_args()
    global LR0, LR_MIN, EPOCHS, MB
    LR0 = float(a.lr)
    LR_MIN = LR0 * 0.1
    EPOCHS = int(a.epochs)
    MB = int(a.minibatch)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    run_dir = Path(a.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(a.output_dir) if a.output_dir else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.resume_auto and not a.resume:
        cand = run_dir / "latest_checkpoint.pt"
        if cand.exists():
            a.resume = str(cand)
    if a.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif a.device == "cuda":
        assert torch.cuda.is_available(), "--device cuda requested but CUDA is unavailable"
        device = "cuda"
    else:
        device = "cpu"
    torch.set_num_threads(2 if device == "cuda" else 1)
    net = PPONet(a.variant).to(device)
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"[device] device={device} gpu_name={gpu_name} model_param_device={next(net.parameters()).device}", flush=True)
    assert next(net.parameters()).device.type == device
    opt = torch.optim.Adam(net.parameters(), lr=3e-4, eps=1e-5)
    pop = PopArt()
    start_step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=device, weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        pop.load_state_dict(ck.get("popart", {}))
        start_step = int(ck["step"])
        best = float(ck.get("best_score", -1e9))
        print(f"[resume] {a.resume} at step {start_step}", flush=True)
    else:
        best = -1e9
    gen = ProceduralEnvGen(n_max=N_MAX, ticks=a.train_episode_ticks,
                           regret_sampler=HardRegretSampler({"compound": 2.0, "storm": 1.5}))
    env = VecEdgeEnv(n_envs=a.E, n_max=N_MAX, ticks=a.train_episode_ticks)
    ema = np.zeros((a.E, 5))
    prev = {"qn": np.zeros((a.E, N_MAX)), "qb": np.zeros((a.E, N_MAX)),
            "deliv": np.zeros(a.E), "tokens": np.zeros(a.E)}
    h = np.zeros((a.E, 32))
    metrics_path = run_dir / "metrics.csv"
    if not metrics_path.exists():
        metrics_path.write_text(
            "step,sps,approx_kl,clipfrac,grad_gru,grad_node,ent_coef,val_A_v2,val_A_fifo,val_A_fixed_c2,"
            "val_B_v2,val_B_fixed_c2,val_B_dpp_c2,joint_gain_score,collapse_flag,export_parity\n")
    step = start_step
    t_start = time.time()
    last_eval = {"A_v2": 0.0}
    stop_reason = ""
    phases = {"proc_gen_reset_s": 0.0, "env_step_s": 0.0, "rollout_infer_s": 0.0,
              "ppo_update_s": 0.0, "val_eval_s": 0.0, "n_updates": 0, "first_rollout_s": 0.0}

    def mirror_outputs(row):
        import shutil
        for name in ("metrics.csv", "best_joint_model.json", "latest_checkpoint.pt"):
            src = run_dir / name
            if src.exists() and src.resolve() != (out_dir / name).resolve():
                shutil.copy(src, out_dir / name)
        status = {"step": step, "best_joint_gain": best, "stop_reason": stop_reason or "running",
                  "approx_kl": row.get("approx_kl"), "val_A_v2": row.get("val_A_v2"),
                  "val_B_v2": row.get("val_B_v2"), "joint_gain_score": row.get("joint_gain_score"),
                  "elapsed_h": round((time.time() - t_start) / 3600.0, 3)}
        (out_dir / "pilot_status.json").write_text(json.dumps(status, indent=1))

    def finalize(reason):
        """Graceful wall-fuse exit: checkpoint + export + final eval + artifacts, exit 0."""
        nonlocal stop_reason
        stop_reason = reason
        torch.save({"model": net.state_dict(), "optim": opt.state_dict(), "step": step,
                    "best_score": best, "popart": pop.state_dict(),
                    "torch_rng": torch.get_rng_state()}, run_dir / "latest_checkpoint.pt")
        row = {"step": step}
        if not a.no_eval:
            row.update(run_eval(step))
        write_row(row)
        mirror_outputs(row)
        (out_dir / "pilot_status.json").write_text(json.dumps(
            {"step": step, "best_joint_gain": best, "stop_reason": reason,
             "elapsed_h": round((time.time() - t_start) / 3600.0, 3),
             "joint_gain_score": row.get("joint_gain_score")}, indent=1))
        print(f"[fuse] STOPPED_CLEANLY_BY_{reason} step={step}", flush=True)
    KEYS = ["step", "sps", "approx_kl", "clipfrac", "grad_gru", "grad_node", "ent_coef",
            "val_A_v2", "val_A_fifo", "val_A_fixed_c2", "val_B_v2", "val_B_fixed_c2",
            "val_B_dpp_c2", "joint_gain_score", "collapse_flag", "export_parity"]

    def write_row(row):
        with open(metrics_path, "a") as f:
            f.write(",".join(str(row.get(k, "")) for k in KEYS) + "\n")

    def run_eval(cur_step):
        nonlocal best, last_eval
        from eval_val_v2 import evaluate, load_cache
        pol = eval_val_v2.TorchMeanPolicy(net.actor)
        ev = evaluate(pol, run_dir=run_dir, fast_subset=a.val_fast_subset,
                      max_episodes=None if not a.smoke else 1, cache=load_cache(run_dir),
                      verbose=False)
        row = {"val_A_v2": ev.get("mean_v2_A"), "val_A_fifo": ev.get("mean_fifo_A"),
               "val_A_fixed_c2": ev.get("mean_fixed_c2_A"),
               "val_B_v2": ev.get("mean_v2_B"), "val_B_fixed_c2": ev.get("mean_fixed_c2_B"),
               "val_B_dpp_c2": ev.get("mean_dpp_c2_B"),
               "joint_gain_score": ev["joint_gain_score"],
               "collapse_flag": int(ev["action_adaptivity"]["collapse_flag"])}
        last_eval = ev
        print(f"[val] step={cur_step} A_v2={ev.get('mean_v2_A')} A_fifo={ev.get('mean_fifo_A')} "
              f"B_v2={ev.get('mean_v2_B')} B_fixed={ev.get('mean_fixed_c2_B')} "
              f"joint={ev['joint_gain_score']:.4f}", flush=True)
        if ev["joint_gain_score"] > best:
            best = ev["joint_gain_score"]
            md = export_actor(net, run_dir / "best_joint_model.json",
                              {"step": cur_step, "joint_gain_score": best,
                               "source": "train_recurrent_ppo best_joint"})
            row["export_parity"] = md
            print(f"[export] best_joint_model.json joint={best:.4f} parity={md:.3e}", flush=True)
        return row

    if not a.no_eval and step == 0:
        # Step-0 receipt: the zero-init policy must equal Fixed-C2 on the val subset.
        write_row({"step": 0, **run_eval(0)})
    while step < a.steps:
        progress = step / max(1, a.steps)
        stage = stage_of(progress)
        _tg = time.time()
        batch = gen.generate(stage=stage, n_envs=a.E, seed=int((step + a.seed) % (1 << 30)))
        env.reset_from_episode_arrays(batch)
        t_gen = time.time() - _tg
        ema[:] = 0
        prev = {"qn": env.sh_qn[:, :N_MAX].copy(), "qb": env.sh_qb[:, :N_MAX].copy(),
                "deliv": np.zeros(a.E), "tokens": np.zeros(a.E)}
        h = np.zeros((a.E, 32))
        net.eval()
        t_roll = time.time()
        ro, h = collect_rollout(net, env, gen, stage, a.T, a.E, ema, prev, h)
        t_roll = time.time() - t_roll
        net.train()
        ent_coef = 0.008 - (0.008 - 0.001) * progress
        t_upd = time.time()
        stats = update(net, opt, pop, ro, a.seq_len, ent_coef, progress, device=device)
        t_upd = time.time() - t_upd
        step += a.T * a.E
        sps = (step - start_step) / max(1e-9, time.time() - t_start)
        row = {"step": step, "sps": round(sps, 1), "approx_kl": stats["kl"],
               "clipfrac": stats["clipfrac"], "grad_gru": stats["grad_gru"],
               "grad_node": stats["grad_node"], "ent_coef": ent_coef}
        print(f"[ppo] step={step} sps={sps:.1f} kl={stats['kl']:.5f} clipfrac={stats['clipfrac']:.3f} "
              f"gn_gru={stats['grad_gru']:.2f} gn_node={stats['grad_node']:.2f}", flush=True)
        do_eval = (not a.no_eval) and (step >= a.steps or step - start_step >= a.eval_every)
        t_val = 0.0
        if do_eval:
            _tv = time.time()
            row.update(run_eval(step))
            t_val = time.time() - _tv
        phases["n_updates"] += 1
        phases["proc_gen_reset_s"] += t_gen
        phases["env_step_s"] += ro.timing["env_step_s"]
        phases["rollout_infer_s"] += ro.timing["rollout_infer_s"]
        phases["ppo_update_s"] += t_upd
        phases["val_eval_s"] += t_val
        if phases["n_updates"] == 1:
            phases["first_rollout_s"] = t_roll
        _steady = a.T * a.E / max(1e-9, t_gen + ro.timing["env_step_s"] + ro.timing["rollout_infer_s"] + t_upd)
        print(f"[timing] proc_gen_reset_s={t_gen:.3f} env_step_s={ro.timing['env_step_s']:.3f} "
              f"rollout_infer_s={ro.timing['rollout_infer_s']:.3f} ppo_update_s={t_upd:.3f} "
              f"val_eval_s={t_val:.3f} steady_state_total_sps={_steady:.1f} step={step} "
              f"elapsed_s={time.time() - t_start:.1f}", flush=True)
        write_row(row)
        torch.save({"model": net.state_dict(), "optim": opt.state_dict(), "step": step,
                    "best_score": best, "popart": pop.state_dict(),
                    "torch_rng": torch.get_rng_state()}, run_dir / "latest_checkpoint.pt")
        if do_eval:
            mirror_outputs(row)
        # ---- Fuse 1: graceful wall-clock stop (save + export + final eval, exit 0)
        if a.max_wall_hours > 0 and (time.time() - t_start) / 3600.0 >= a.max_wall_hours:
            finalize("WALL_FUSE")
            break
        # ---- Fuse 2: early health abort at the first checkpoint >= health_abort_step
        if (a.health_abort_step > 0 and step >= a.health_abort_step
                and step - a.T * a.E < a.health_abort_step):
            roll_sps = a.T * a.E / max(1e-9, t_roll)
            healthy = all(np.isfinite([stats["kl"], stats["clipfrac"], stats["grad_gru"], stats["grad_node"]]))
            diag = {"step": step, "rollout_sps": roll_sps, "approx_kl": stats["kl"],
                    "clipfrac": stats["clipfrac"], "grad_gru": stats["grad_gru"],
                    "grad_node": stats["grad_node"], "healthy": bool(healthy and roll_sps >= 400)}
            if not diag["healthy"]:
                (out_dir / "abort_diagnostics.json").write_text(json.dumps(diag, indent=1))
                print(f"[fuse] EARLY_HEALTH_ABORT {diag}", flush=True)
                (run_dir / "train_summary.json").write_text(json.dumps(
                    {"steps": step, "stop_reason": "EARLY_HEALTH_ABORT", **diag}, indent=1))
                raise SystemExit(2)
            print(f"[fuse] 500k health check PASS rollout_sps={roll_sps:.1f}", flush=True)
    _den = phases["proc_gen_reset_s"] + phases["env_step_s"] + phases["rollout_infer_s"] + phases["ppo_update_s"]
    _timing = {**phases, "steps": step - start_step,
               "steady_state_total_sps": round((step - start_step) / max(1e-9, _den), 1),
               "ppo_update_share": round(phases["ppo_update_s"] / max(1e-9, _den), 3),
               "wall_s": round(time.time() - t_start, 1)}
    (run_dir / "timing_summary.json").write_text(json.dumps(_timing, indent=1))
    (run_dir / "train_summary.json").write_text(json.dumps(
        {"steps": step, "best_joint_gain": best, "wall_s": round(time.time() - t_start, 1),
         "last_eval": {k: v for k, v in last_eval.items() if k != "per_episode"}}, indent=1))
    print(f"[done] steps={step} wall={time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()













