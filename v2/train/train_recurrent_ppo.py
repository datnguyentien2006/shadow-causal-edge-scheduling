"""Recurrent PPO trainer for ShadowNet-V2 on the unified V1-exact kernel.

Correctness guarantees (see v2/contracts/CONTRACT.md and V2-Phase 2B dispatch):
 - Raw pre-clip Gaussian samples u are stored; log-prob is always evaluated on u
   (never Normal.log_prob(clip(u))) so rollout and update see the same density.
 - Chunk-start GRU hidden states h_init are captured during rollout and replayed
   with the identical done-reset order (`h *= 1 - prev_done` before the GRU) in
   every PPO minibatch.
 - Wave2: raw-reward linear GAE (gamma=1.0, lam=0.99 defaults); advantage
   normalization is per-minibatch (detached, valid-masked) only, shared by
   both heads (global-only credit: pg_node uses broadcast A_global).
 - Wave2 Tobit r_b: latent Z ~ N(rb_base+mu_rb, sigma), executed clip(Z,0,0.45),
   censored logp/entropy on Z; U_RB stores latent Z, RB_EXEC the executed rb.
 - Masked MEAN log-prob / entropy across variable N.
 - target_kl = 0.015 early stop (1.5x), clip 0.2, grad-norm 0.5, cosine LR/entropy.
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

# Wave2 defaults gamma=1.0/lam=0.99 (Task suggested 0.995/0.95; blueprint:
# keep gamma=1.0 -- reward sum is exactly terminal -SLA, discounting would
# bias that objective -- and lam=0.99 once the critic is healthy; lam<1 only
# trades a little bias for variance reduction on T=128 truncated chunks).
GAMMA = 1.0
REW_SCALE = 1.0  # raw-reward GAE scale c (Wave2 FIX1): rewards used linearly, unstandardized
STOP_REQUESTED = False
EVAL_CALLBACK = None  # optional (step, eval_dict) hook, e.g. live-curve refresh
ACTOR_PARAMS = []
CRITIC_PARAMS = []
LAMBDA = 0.99  # Wave2 (see GAMMA note); CLI --gae-lambda overrides.
# V2.1.3 F2 (v213_w1_blueprint): sigma_rb init 0.20, clamp [0.08, 0.28]
# so the Tobit score kernel spans the Ep1 rb 0.15-0.45 benefit region.
LOG_STD_RB_MIN, LOG_STD_RB_MAX = -2.5257286443082556, -1.2729656758128873
# V2.1.3 F1: r_b-head entropy is strictly zero (ent_rb_mb stays computed).
ENT_RB_COEF = 0.0
LOG_STD_NODE_MIN, LOG_STD_NODE_MAX = -1.60, -0.45
CLIP_COEF = 0.2
TARGET_KL = 0.015  # v11: gentler early stop (v10 jumped 131k -> 262k on Cond A)
MAX_GRAD_NORM = 0.5
LR0 = 1e-3
LR_MIN = 3e-5
VF_COEF = 0.5
EPOCHS = 4
MB = 4
N_MAX = 48
# V2.2b critic-stability (cures the V2.2 EV -9.3e7 outlier):
# - POPART_SIGMA_FLOOR: a regime PopArt scale can never fall below 1.0
#   (a (near-)constant regime batch gives std 0 -> 1e-8 -> normalized return
#   targets explode ~1e8 and the critic output with them).
# - VALUE_LOSS_BETA: Huber (smooth-L1) transition point on normalized value
#   errors (bounded gradient 1.0; replaces unbounded MSE).
# - V_TARGET_CLIP: clamp PopArt-normalized return targets to [-10, 10].
# - VF_CLIP: PPO-style value-clip half-width in current normalized units
#   (0.0 disables the clip; override per update via vf_clip=...).
POPART_SIGMA_FLOOR = 1.0
VALUE_LOSS_BETA = 1.0
V_TARGET_CLIP = 10.0
VF_CLIP = 0.5


class PPONet(nn.Module):
    """ShadowNet-V2 actor-critic + training-only Gaussian log-stds."""

    def __init__(self, variant="full", init_gain=0.0, log_std_rb=-1.6094379124341003, log_std_node=-1.5,
                 freeze_rb_head=False):
        super().__init__()
        assert variant in ("full", "global_gru_only", "no_gru_mlp")
        self.variant = variant
        self.freeze_rb_head = bool(freeze_rb_head)
        self.actor = ShadowNetV2ActorCritic(init_gain=0.0 if freeze_rb_head else init_gain)
        if self.freeze_rb_head:
            # Wave2 FIX3 diagnostic: mu_rb == 0 forever, deterministic
            # rb_exec == rb_base (no sampling; lp_rb/pg/kl/ent_rb == 0).
            with torch.no_grad():
                self.actor.head_rb.weight.zero_()
                self.actor.head_rb.bias.zero_()
            for p in self.actor.head_rb.parameters():
                p.requires_grad_(False)
        if variant != "full":
            # ablation: freeze the node branch (global_gru_only) or bypass the GRU (no_gru_mlp)
            if variant == "global_gru_only":
                for p in self.actor.node_mlp.parameters():
                    p.requires_grad_(False)
            else:
                for p in self.actor.gru.parameters():
                    p.requires_grad_(False)
        self.log_std_rb = nn.Parameter(torch.full((1,), float(log_std_rb)))
        self.log_std_node = nn.Parameter(torch.full((2,), float(log_std_node)))

    def stds(self):
        # Exploration floors (524k v5 receipt: unclamped log-std random-walks;
        # a floor keeps the policy from freezing -> honest KL stays > 0).
        return (self.log_std_rb.clamp(LOG_STD_RB_MIN, LOG_STD_RB_MAX).exp(),
                self.log_std_node.clamp(LOG_STD_NODE_MIN, LOG_STD_NODE_MAX).exp())

    def forward(self, g, x, mask, h, hc=None):
        out = self.actor(g, x, mask, h, hc)
        if self.variant == "no_gru_mlp":
            out["h"] = h
        return out


def masked_mean(v, mask):
    return (v * mask).sum(1) / mask.sum(1).clamp(min=1.0)


RB_LO, RB_HI = 0.0, 0.45


def _tobit_rb_logp_ent(m, z, sigma, low_t=None, high_t=None):
    """Censored (Tobit) Gaussian logp + exact entropy for executed rb=clip(Z,0,0.45).

    m = latent mean (rb_base + mu_rb), z = stored latent sample. Classification
    is on z: z<=lo lower-censored, z>=hi upper-censored, else interior Gaussian.
    Entropy (blueprint): H = -pL*logpL - pU*logpU + pint*(log sigma + 0.91894)
    + 0.5*[(Phi(beta)-Phi(alpha)) - (beta*phi(beta) - alpha*phi(alpha))],
    alpha=(lo-m)/sigma, beta=(hi-m)/sigma.

    low_t/high_t: optional per-element trust-region bounds (broadcastable to
    m/z/sigma). None keeps the scalar legacy range [RB_LO, RB_HI] exactly.
    """
    lo = RB_LO if low_t is None else low_t
    hi = RB_HI if high_t is None else high_t
    alpha = (lo - m) / sigma
    beta = (hi - m) / sigma
    logp_lo = torch.special.log_ndtr(alpha)
    logp_hi = torch.special.log_ndtr((m - hi) / sigma)  # log_ndtr(-beta)
    interior = -0.5 * ((z - m) / sigma).pow(2) - torch.log(sigma) - 0.9189385332
    lp = torch.where(z <= lo, logp_lo, torch.where(z >= hi, logp_hi, interior))
    Phi_a, Phi_b = torch.special.ndtr(alpha), torch.special.ndtr(beta)
    phi_a = torch.exp(-0.5 * alpha.pow(2)) / math.sqrt(2 * math.pi)
    phi_b = torch.exp(-0.5 * beta.pow(2)) / math.sqrt(2 * math.pi)
    p_lo, p_hi = Phi_a, 1.0 - Phi_b
    p_int = Phi_b - Phi_a
    ent = (-p_lo * logp_lo - p_hi * logp_hi
           + p_int * (torch.log(sigma) + 0.9189385332)  # 0.91894 per blueprint
           + 0.5 * (p_int - (beta * phi_b - alpha * phi_a)))
    return lp, ent


def _trust_region_bounds(rb_base_t, bcap_t, enabled=True):
    """State-dependent Tobit trust-region bounds per env/decision element.

    enabled False -> legacy unscaled clip range [0.0, 0.45].
    enabled True  -> b_cap == 0 (unbounded buffer): [0.0, 0.45];
                     b_cap > 0 (finite buffer): [0.65*rb_base,
                                                 min(0.45, rb_base+0.10)].
    Accepts torch tensors or array-likes/scalars; returns (low_t, high_t)
    tensors with rb_base_t's dtype/device (broadcastable shape of rb_base_t).
    """
    rb_base_t = torch.as_tensor(rb_base_t)
    if not enabled:
        return torch.zeros_like(rb_base_t), torch.full_like(rb_base_t, 0.45)
    bcap_t = torch.as_tensor(bcap_t, device=rb_base_t.device)
    finite = bcap_t > 0
    low_t = torch.where(finite, 0.65 * rb_base_t, torch.zeros_like(rb_base_t))
    high_t = torch.where(finite,
                         torch.minimum(torch.full_like(rb_base_t, 0.45), rb_base_t + 0.10),
                         torch.full_like(rb_base_t, 0.45))
    return low_t, high_t


def dist_logp_parts(net, resid_mean, dn_mean, db_mean, u_rb, u_dn, u_db, mask,
                    rb_base=None, m_rb=None, low_t=None, high_t=None):
    """Factored log-probs. Wave2 Tobit for r_b when rb_base/m_rb is given:
    latent mean m = m_rb (or rb_base + resid_mean), u_rb is the latent Z.
    low_t/high_t: optional per-element Tobit trust-region bounds (None keeps
    the scalar range [0.0, 0.45]).
    Legacy callers (neither given) keep the pre-Wave2 resid-space Gaussian.
    Frozen r_b head: lp_rb == ent_rb == 0 exactly. Returns
    (lp_rb (B,), lp_node (B,N), ent_rb (B,), ent_node (B,)).
    """
    std_rb, std_node = net.stds()
    if getattr(net, "freeze_rb_head", False):
        lp_rb = torch.zeros_like(u_rb.reshape(-1).float())
        ent_rb = torch.zeros_like(lp_rb)
    elif m_rb is not None or rb_base is not None:
        m = m_rb if m_rb is not None else rb_base + resid_mean
        _lp, _ent = _tobit_rb_logp_ent(m, u_rb, std_rb, low_t=low_t, high_t=high_t)
        lp_rb = _lp.reshape(-1)
        ent_rb = _ent.reshape(-1) + torch.zeros_like(lp_rb)
    else:
        lp_rb = -0.5 * ((u_rb - resid_mean) / std_rb).pow(2) - torch.log(std_rb) - 0.9189385332
        lp_rb = lp_rb.reshape(-1)
        c0 = 0.5 * math.log(2 * math.pi * math.e)
        ent_rb = (c0 + torch.log(std_rb)).reshape(()) + torch.zeros_like(lp_rb)
    lp_dn = -0.5 * ((u_dn - dn_mean) / std_node[0]).pow(2) - torch.log(std_node[0]) - 0.9189385332
    lp_db = -0.5 * ((u_db - db_mean) / std_node[1]).pow(2) - torch.log(std_node[1]) - 0.9189385332
    lp_node = lp_dn + lp_db
    c = 0.5 * math.log(2 * math.pi * math.e)
    ent_node_per = (c + torch.log(std_node[0])) + (c + torch.log(std_node[1]))
    ent_node = masked_mean(lp_node * 0.0 + ent_node_per, mask)
    return lp_rb.reshape(-1), lp_node, ent_rb, ent_node


def dist_logp_ent(net, resid_mean, dn_mean, db_mean, u_rb, u_dn, u_db, mask,
                  rb_base=None, m_rb=None, low_t=None, high_t=None):
    """Legacy combined logp/entropy wrapper: lp = lp_rb + masked_mean(lp_node)."""
    lp_rb, lp_node, ent_rb, ent_node = dist_logp_parts(
        net, resid_mean, dn_mean, db_mean, u_rb, u_dn, u_db, mask,
        rb_base=rb_base, m_rb=m_rb, low_t=low_t, high_t=high_t)
    logp = lp_rb + masked_mean(lp_node, mask)
    ent = ent_rb + ent_node
    return logp, ent + torch.zeros_like(logp)


class PopArt:
    """Asymmetric regime-conditioned PopArt (critic-only, actor never sees labels).

    V2.2b safety: sigma is floored at POPART_SIGMA_FLOOR (1.0) in track() and
    load_state_dict(), mu/sigma are kept finite, and v == sigma^2 is restored
    after every update. A (near-)constant return batch (e.g. one env in a
    regime, or identical episode returns) has np.std == 0 -> the old code set
    sigma = 1e-8 and collapsed it by the EMA, making normalized targets
    (RET - mu)/sigma ~ 1e8 and blowing up critic values / EV.
    """

    def __init__(self, beta=0.03):
        self.beta = beta
        self.mu = {"clean_A": 0.0, "imperfect_B": 0.0}
        self.sigma = {"clean_A": 1.0, "imperfect_B": 1.0}
        self.v = {"clean_A": 1.0, "imperfect_B": 1.0}
        self.n_seen = {"clean_A": 0, "imperfect_B": 0}

    def track(self, regime, returns):
        """First observation initializes exactly (mu=mean, sigma=std), then EMA.

        Without the exact first init the critic regresses returns of order
        -100..-400 against a sigma of 1.0 for dozens of updates; that huge
        normalized value loss backprops into the shared GRU and drifts the
        policy while approx_kl still looks tiny.
        """
        returns = np.asarray(returns, dtype=np.float64).reshape(-1)
        returns = returns[np.isfinite(returns)]
        if returns.size == 0:
            return
        m, s = float(np.mean(returns)), float(np.std(returns) + 1e-8)
        r = "clean_A" if regime == 0 else "imperfect_B"
        if self.n_seen[r] == 0:
            self.mu[r], self.sigma[r] = m, s
        else:
            self.mu[r] = (1 - self.beta) * self.mu[r] + self.beta * m
            self.sigma[r] = (1 - self.beta) * self.sigma[r] + self.beta * s
        # V2.2b safety: floor sigma at POPART_SIGMA_FLOOR and keep both finite.
        if not math.isfinite(float(self.mu[r])):
            self.mu[r] = m if math.isfinite(m) else 0.0
        if (not math.isfinite(float(self.sigma[r]))
                or float(self.sigma[r]) < POPART_SIGMA_FLOOR):
            self.sigma[r] = POPART_SIGMA_FLOOR
        self.v[r] = float(self.sigma[r]) ** 2
        self.n_seen[r] += 1

    def state_dict(self):
        return {"mu": dict(self.mu), "sigma": dict(self.sigma), "v": dict(self.v),
                "n_seen": dict(self.n_seen)}

    def load_state_dict(self, d):
        self.mu.update(d.get("mu", {}))
        self.sigma.update(d.get("sigma", {}))
        self.v.update(d.get("v", {}))
        self.n_seen.update(d.get("n_seen", {}))
        # V2.2b safety: repair pre-fix checkpoints whose sigma collapsed or is
        # non-finite so resumed training can never emit exploded targets.
        for _r in ("clean_A", "imperfect_B"):
            _mu = float(self.mu.get(_r, 0.0))
            _sg = float(self.sigma.get(_r, 1.0))
            self.mu[_r] = _mu if math.isfinite(_mu) else 0.0
            if (not math.isfinite(_sg)) or _sg < POPART_SIGMA_FLOOR:
                _sg = POPART_SIGMA_FLOOR
            self.sigma[_r] = _sg
            self.v[_r] = _sg ** 2

    def norm(self, regime, x):
        r = "clean_A" if regime == 0 else "imperfect_B"
        return (x - self.mu[r]) / self.sigma[r]

    def denorm(self, regime, z):
        r = "clean_A" if regime == 0 else "imperfect_B"
        return z * self.sigma[r] + self.mu[r]



class Rollout:
    def __init__(self, E, T, N):
        z = np.zeros
        self.E, self.T, self.N = E, T, N
        self.G = z((T, E, 18), np.float32)
        self.X = z((T, E, N, 10), np.float32)
        self.MASK = z((T, E, N), np.float32)
        self.U_RB = z((T, E), np.float32)  # Wave2: stored LATENT Z (Tobit), not clipped
        self.RB_EXEC = z((T, E), np.float32)  # executed clip(Z,0,0.45) for diagnostics
        self.U_DN = z((T, E, N), np.float32)
        self.U_DB = z((T, E, N), np.float32)
        self.OLD_LP = z((T, E), np.float32)          # combined (compat)
        self.OLD_LP_RB = z((T, E), np.float32)       # V2.1 factored r_b head
        self.OLD_LP_NODE = z((T, E, N), np.float32)  # V2.1 factored node head
        self.RB_BASE = z((T, E), np.float32)
        self.VAL = z((T, E), np.float32)
        self.VAL_NODE = z((T, E, N), np.float32)
        self.R_NODE = z((T, E, N), np.float32)
        self.NEXT_VAL_NODE = z((E, N), np.float32)
        self.REW = z((T, E), np.float32)
        self.DON = z((T, E), np.float32)
        self.ALIVE = z((T, E), np.float32)
        # V2.1.4 decision-cadence masks: 1 where ALIVE>0 and t%cadence==0.
        self.DEC_RB = z((T, E), np.float32)
        self.DEC_NODE = z((T, E), np.float32)
        self.REG = z((T, E), np.int64)
        self.H_INIT = z(((T // 32) * E, 32), np.float32)
        self.HC_INIT = z(((T // 32) * E, 32), np.float32)
        self.NEXT_VAL = z((E,), np.float32)  # critic value at obs_T (chunk-boundary bootstrap)
        # V22c: per-env b_cap, per-(tick,env) trust-region clip bounds fed to
        # the Tobit logp (same tensors in rollout and update), latent mean.
        self.B_CAP = np.zeros((E,), np.int32)
        self.LOW_T = z((T, E), np.float32)
        self.HIGH_T = z((T, E), np.float32)
        self.MU_RB = z((T, E), np.float32)
        self.timing = {}


def stage_of(progress):
    if progress < 0.15:
        return 1
    if progress < 0.70:
        return 2
    return 3


def gae(rewards, values, dones, alive, gamma=None, lam=None, boot=None):
    gamma = GAMMA if gamma is None else gamma
    lam = LAMBDA if lam is None else lam
    T, E = rewards.shape
    adv = np.zeros_like(rewards)
    last = np.zeros(E)
    for t in reversed(range(T)):
        next_v = values[t + 1] if t + 1 < T else (boot if boot is not None else np.zeros(E))
        nonterm = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_v * nonterm - values[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + values


def gae_node(rewards, values, dones, boot=None, gamma=None, lam=None):
    """Per-node GAE: rewards/values (T,E,N), dones (T,E), boot (E,N)."""
    gamma = GAMMA if gamma is None else gamma
    lam = LAMBDA if lam is None else lam
    T = rewards.shape[0]
    adv = np.zeros_like(rewards)
    last = np.zeros_like(rewards[0])
    for t in reversed(range(T)):
        next_v = values[t + 1] if t + 1 < T else (boot if boot is not None else np.zeros_like(values[0]))
        nonterm = (1.0 - dones[t])[:, None]
        delta = rewards[t] + gamma * next_v * nonterm - values[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + values


def _draw_eps_like(ref, paired):
    """Standard-normal noise shaped like ref; antithetic pair mirroring.

    paired: env 2p uses +eps_p and env 2p+1 uses -eps_p (draw only E/2
    normals). Non-paired keeps the exact torch.randn_like stream call.
    """
    E = int(ref.shape[0])
    if paired and E % 2 == 0:
        h = torch.randn_like(ref[: E // 2])
        return torch.stack([h, -h], dim=1).reshape(ref.shape)
    return torch.randn_like(ref)


def _node_cost_from_env(env, N):
    """C_i causal shadow cost (V2.1 Pillar 3; V2.1.1 capped terms) from
    current shadow queues.

    qb/fill terms apply ONLY when b_cap>0 (finite-buffer overflow pressure);
    with an unbounded buffer they are exactly 0 (see below).
    C_i = 0.35*log1p(qn_i/C_NOM) + [finite] 0.30*log1p(qb_i/C_NOM)
        + 0.20*log1p(age_n_i)/4 + [finite] 0.15*fill_i   (C_NOM = 1200 fixed)
    """
    C_NOM = 1200.0
    qn = env.sh_qn[:, :N].astype(np.float64)
    qb = env.sh_qb[:, :N].astype(np.float64)
    age_n = np.maximum(0.0, env.sh_hn[:, :N].astype(np.float64))
    bcap = env.b_cap.astype(np.float64)[:, None]
    fill_fin = np.clip(qb / np.maximum(bcap, 1.0), 0.0, 2.0) / 2.0
    # V2.1.1 reward-hack cure: qb/fill pressure exists ONLY under a finite
    # buffer (overflow/drop risk). With b_cap == 0 there is no overflow to
    # penalize, and charging log1p(qb) there rewarded backfill-clearing via
    # rb>0 while fresh delay exploded (Val-A forensics: r_local rose as
    # SLA_v3 worsened +16pts). Unbounded episodes keep only the fresh-queue
    # occupancy + head-age terms, which track SLA_v3's fresh pillar.
    qb_pen = np.where(bcap > 0, 0.30 * np.log1p(qb / C_NOM), 0.0)
    fill_pen = np.where(bcap > 0, 0.15 * fill_fin, 0.0)
    return (0.35 * np.log1p(qn / C_NOM) + qb_pen
            + 0.20 * np.log1p(age_n) / 4.0 + fill_pen)


def standardize_per_regime(x, valid, reg, node_mask=None):
    """Existing pipeline: per-timestep trend removal + per-regime z-score.

    x: (T,E) or (T,E,N); valid: (T,E) bool/float; reg: (T,E) 0/1.
    node_mask: (T,E,N) optional (required for the 3-D case) restricting the
    statistics to active nodes. Returns a float64 copy, same shape.
    """
    x = np.asarray(x, dtype=np.float64).copy()
    valid_b = np.asarray(valid) > 0
    if x.ndim == 3:
        vm = valid_b[:, :, None] & (np.asarray(node_mask) > 0)

        def _sel(regv):
            return vm & (np.asarray(reg) == regv)[:, :, None]
    else:
        def _sel(regv):
            return valid_b & (np.asarray(reg) == regv)
    # 1) remove common per-timestep trend across envs within each regime
    #    (per node for the 3-D case).
    for regv in (0.0, 1.0):
        m = _sel(regv)
        for t in range(x.shape[0]):
            mt = m[t]
            if x.ndim == 3:
                cnt = mt.sum(0)
                ok = cnt >= 2
                if ok.any():
                    mean_t = np.where(mt, x[t], 0.0).sum(0) / np.maximum(cnt, 1)
                    x[t][:, ok] = x[t][:, ok] - mean_t[ok]
            elif mt.sum() >= 2:
                x[t, mt] -= x[t, mt].mean()
    # 2) per-regime standardization over valid entries.
    for regv in (0.0, 1.0):
        m = _sel(regv)
        if m.sum() >= 16:
            x[m] = (x[m] - x[m].mean()) / (x[m].std() + 1e-8)
    return x


def collect_rollout(net, env, gen, stage, T, E, ema, prev, h,
                    cadence_rb=1, cadence_node=1, antithetic_pairs=False,
                    reward_mode="dense", rb_trust_region=False):
    """Collect one T-step rollout.

    V2.1.4 options (all default to the pre-V2.1.4 behavior):
      cadence_rb / cadence_node: decision cadence M. Fresh latents are drawn
        only at decision ticks (ALIVE>0 and t % M == 0); the realized residual
        offset from the decision tick is held over the block for the env action.
        DEC_RB / DEC_NODE record the decision masks.
      antithetic_pairs: envs 2p / 2p+1 share Gaussian noise with opposite signs
        (draw only E/2 normals per decision tick; only when E is even).
      reward_mode: "dense" keeps env.step's dense incremental reward; "terminal_sla"
        replaces it with G_e = sum_t dense*ALIVE placed at the first done tick
        (gamma=1, lambda=1 GAE yields G_t == G_e on all alive ticks before done).
    """
    cadence_rb = max(1, int(cadence_rb))
    cadence_node = max(1, int(cadence_node))
    assert reward_mode in ("dense", "terminal_sla"), f"bad reward_mode {reward_mode!r}"
    paired = bool(antithetic_pairs) and (E % 2 == 0)
    N = env._ub.n_max
    ro = Rollout(E, T, N)
    ro.B_CAP = np.asarray(env.b_cap, dtype=np.int32)[:E].copy()
    h = torch.from_numpy(np.asarray(h, dtype=np.float32).copy())
    dev = next(net.parameters()).device
    h = h.to(dev)
    hc = torch.zeros_like(h)
    t_env = t_inf = 0.0
    # V2.1.4 decision-cadence residual hold state (numpy; masked from gradient).
    delta_rb_held = np.zeros(E, dtype=np.float64)
    off_dn_held = np.zeros((E, N), dtype=np.float32)
    off_db_held = np.zeros((E, N), dtype=np.float32)
    for t in range(T):
        done_prev = torch.from_numpy(np.asarray(ro.DON[t - 1] if t > 0 else np.zeros(E), np.float32)).to(dev)
        h = h * (1.0 - done_prev).unsqueeze(-1)
        hc = hc * (1.0 - done_prev).unsqueeze(-1)
        if t % 32 == 0:
            ro.H_INIT[(t // 32) * E + torch.arange(E)] = h.cpu().numpy()
            ro.HC_INIT[(t // 32) * E + torch.arange(E)] = hc.cpu().numpy()
        _ti = time.time()
        g, x = eval_val_v2.obs_from_env(env, ema, prev)
        mask = env.node_mask[:, :N].astype(np.float32)
        g_t = torch.from_numpy(np.asarray(g, np.float32)).to(dev)
        x_t = torch.from_numpy(np.asarray(x, np.float32)).to(dev)
        m_t = torch.from_numpy(mask).to(dev)
        # Pre-step per-node cost from causal shadow state (Pillar 3).
        _c_pre = _node_cost_from_env(env, N) * mask
        alive_t = (np.ones(E, dtype=np.float32) if t == 0 else
                   (ro.ALIVE[t - 1] * (1.0 - ro.DON[t - 1])).astype(np.float32))
        dec_rb_t = (alive_t > 0) & ((t % cadence_rb) == 0)
        dec_node_t = (alive_t > 0) & ((t % cadence_node) == 0)
        ro.DEC_RB[t] = dec_rb_t.astype(np.float32)
        ro.DEC_NODE[t] = dec_node_t.astype(np.float32)
        with torch.no_grad():
            out = net(g_t, x_t, m_t, h, hc)
            std_rb, std_node = net.stds()
            # Wave2 Tobit sampling: latent Z ~ N(m, sigma_rb), m = rb_base+mu_rb.
            _m_rb = out.get("rb_latent_mean", out["rb_base"] + out["resid_rb"])
            # V22c trust-region bounds (same float32 tensors stored on the
            # rollout and fed to dist_logp_parts here and in update).
            low_t, high_t = _trust_region_bounds(
                out["rb_base"].reshape(-1).float(),
                torch.from_numpy(ro.B_CAP).to(dev), rb_trust_region)
            ro.LOW_T[t] = low_t.detach().cpu().numpy().astype(np.float32)
            ro.HIGH_T[t] = high_t.detach().cpu().numpy().astype(np.float32)
            ro.MU_RB[t] = _m_rb.detach().cpu().numpy().astype(np.float32)
            if rb_trust_region:
                _low_np = low_t.detach().cpu().numpy().astype(np.float64)
                _high_np = high_t.detach().cpu().numpy().astype(np.float64)
            else:
                # Disabled = exact legacy float64 clamps (stored RB_EXEC is
                # float32; float32(0.45) == stored HIGH_T, so bit-identical).
                _low_np, _high_np = 0.0, 0.45
            dec_node_dev = torch.from_numpy(dec_node_t).to(dev)
            # ---- r_b: fresh latent only at decision slots.
            if getattr(net, "freeze_rb_head", False):
                u_rb_slot = out["rb_base"].clone()  # deterministic: rb_exec == rb_base
            elif (t % cadence_rb) == 0:
                u_rb_slot = _m_rb + std_rb * _draw_eps_like(_m_rb, paired)
            else:
                u_rb_slot = None
            _rb_base_np = out["rb_base"].cpu().numpy().reshape(-1).astype(np.float64)
            if u_rb_slot is not None:
                _u_slot_np = u_rb_slot.cpu().numpy().reshape(-1).astype(np.float64)
                _u_clip_np = np.clip(_u_slot_np, _low_np, _high_np)
                _delta_new = _u_clip_np - _rb_base_np
                delta_rb_held = np.where(dec_rb_t, _delta_new, delta_rb_held)
                _u_rb_store = np.where(dec_rb_t, _u_slot_np, 0.0)
                _rb_exec = np.where(
                    dec_rb_t, _u_clip_np,
                    np.clip(_rb_base_np + delta_rb_held, _low_np, _high_np))
            else:
                _u_rb_store = np.zeros(E, dtype=np.float64)
                _rb_exec = np.clip(_rb_base_np + delta_rb_held, _low_np, _high_np)
            # ---- node: fresh latents only at decision slots; hold offsets.
            if (t % cadence_node) == 0:
                eps_dn = _draw_eps_like(out["delta_n"], paired)
                eps_db = _draw_eps_like(out["delta_b"], paired)
                u_dn_dec = out["delta_n"] + std_node[0] * eps_dn
                u_db_dec = out["delta_b"] + std_node[1] * eps_db
                off_dn_new = (u_dn_dec - out["delta_n"]).cpu().numpy().astype(np.float32)
                off_db_new = (u_db_dec - out["delta_b"]).cpu().numpy().astype(np.float32)
                off_dn_held = np.where(dec_node_t[:, None], off_dn_new, off_dn_held)
                off_db_held = np.where(dec_node_t[:, None], off_db_new, off_db_held)
                _off_dn = torch.from_numpy(off_dn_held).to(dev)
                _off_db = torch.from_numpy(off_db_held).to(dev)
                _dec_n2 = dec_node_dev.unsqueeze(-1)
                u_dn_t = torch.where(_dec_n2, u_dn_dec, out["delta_n"] + _off_dn)
                u_db_t = torch.where(_dec_n2, u_db_dec, out["delta_b"] + _off_db)
            else:
                u_dn_t = out["delta_n"] + torch.from_numpy(off_dn_held).to(dev)
                u_db_t = out["delta_b"] + torch.from_numpy(off_db_held).to(dev)
            # Stored latents are nonzero only at decision ticks AND active nodes
            # (V2.2: mixed-N padded nodes get exact zeros so no padded-latent
            # term ever enters the node-head logp path).
            _dec_n2 = dec_node_dev.unsqueeze(-1)
            u_dn_store = torch.where(_dec_n2, u_dn_t, torch.zeros_like(u_dn_t)) * m_t
            u_db_store = torch.where(_dec_n2, u_db_t, torch.zeros_like(u_db_t)) * m_t
            u_rb_store = torch.from_numpy(_u_rb_store.astype(np.float32)).to(dev)
            lp_rb_t, lp_node_t, _er, _en = dist_logp_parts(
                net, out["resid_rb"], out["delta_n"], out["delta_b"],
                u_rb_store, u_dn_store, u_db_store, m_t, m_rb=_m_rb,
                low_t=low_t, high_t=high_t)
            lp = lp_rb_t + masked_mean(lp_node_t, m_t)
        h = out["h"] if net.variant != "no_gru_mlp" else h
        hc = out["hc"]
        # Executed action enters only the env/reward path: rb_exec = clip(Z,0,0.45)
        # at decision ticks and clip(rb_base + held offset,0,0.45) inside the hold;
        # env expects delta = rb-0.20.
        a_rb = _rb_exec - 0.20
        a_dn = np.clip(u_dn_t.cpu().numpy(), -2.0, 2.0) * mask
        a_db = np.clip(u_db_t.cpu().numpy(), -2.0, 2.0) * mask
        t_inf += time.time() - _ti
        ro.G[t] = g
        ro.X[t] = x
        ro.MASK[t] = mask
        ro.U_RB[t] = _u_rb_store  # latent Z at DEC_RB ticks, 0 elsewhere
        ro.RB_EXEC[t] = _rb_exec
        ro.U_DN[t] = u_dn_store.cpu().numpy()
        ro.U_DB[t] = u_db_store.cpu().numpy()
        ro.OLD_LP[t] = lp.cpu().numpy()
        ro.OLD_LP_RB[t] = lp_rb_t.cpu().numpy()
        ro.OLD_LP_NODE[t] = lp_node_t.cpu().numpy()
        ro.RB_BASE[t] = _rb_base_np
        ro.VAL[t] = out["value"].cpu().numpy()
        ro.VAL_NODE[t] = out["v_node"].cpu().numpy()
        ro.ALIVE[t] = alive_t
        ro.REG[t] = np.where(env.condB > 0, 1, 0)
        _te = time.time()
        _, _, _, rew, done, _ = env.step(a_rb, a_dn, a_db)
        t_env += time.time() - _te
        ro.REW[t] = rew
        ro.DON[t] = done.astype(np.float32)
        # Post-step causal shadow state -> per-node raw reward -(C(t+1)-C(t)).
        ro.R_NODE[t] = (-(_node_cost_from_env(env, N) - _c_pre) * mask).astype(np.float32)
    ro.CADENCE_RB = cadence_rb
    ro.CADENCE_NODE = cadence_node
    ro.ANTITHETIC = bool(paired)
    ro.REWARD_MODE = reward_mode
    if reward_mode == "terminal_sla":
        # Terminal-only return: G_e = sum_{alive} dense reward == -SLA_v3, then
        # zero everywhere except the first done tick. With gamma=1, lambda=1,
        # the linear GAE gives G_t == G_e for every alive t <= t_done.
        _alive_b = ro.ALIVE > 0
        G_e = (ro.REW.astype(np.float64) * _alive_b.astype(np.float64)).sum(axis=0)
        don_b = ro.DON > 0
        any_done = don_b.any(axis=0)
        first_done = np.argmax(don_b, axis=0).astype(np.int64)
        any_alive = _alive_b.any(axis=0)
        last_alive = (T - 1 - np.argmax(_alive_b[::-1], axis=0)).astype(np.int64)
        t_place = np.where(any_done, first_done,
                           np.where(any_alive, last_alive, T - 1)).astype(np.int64)
        ro.REW = np.zeros((T, E), dtype=np.float32)
        for e in range(E):
            ro.REW[int(t_place[e]), e] = np.float32(G_e[e])
    # Bootstrap value at obs_T (state after the last env step). Without this,
    # GAE treats every chunk boundary as terminal: critic targets become a
    # function of chunk position (unpredictable from state -> EV ~ 0) and
    # delayed consequences (e.g. fresh-queue harm landing ~600 macros later)
    # are invisible to the actor. Snapshot/restore prev+ema so the next
    # collect recomputes obs_T cleanly (no zeroed deltas, no double EMA).
    _prev_snap = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in prev.items()}
    _ema_snap = ema.copy()
    _dp = torch.from_numpy(ro.DON[T - 1] if T > 0 else np.zeros(E, np.float32)).to(dev)
    _hb = h * (1.0 - _dp).unsqueeze(-1)
    _hcb = hc * (1.0 - _dp).unsqueeze(-1)
    _gb, _xb = eval_val_v2.obs_from_env(env, ema, prev)
    _mb = env.node_mask[:, :N].astype(np.float32)
    with torch.no_grad():
        _out_b = net(torch.from_numpy(np.asarray(_gb, np.float32)).to(dev),
                     torch.from_numpy(np.asarray(_xb, np.float32)).to(dev),
                     torch.from_numpy(_mb).to(dev), _hb, _hcb)
    ro.NEXT_VAL = _out_b["value"].cpu().numpy().astype(np.float32)
    ro.NEXT_VAL_NODE = _out_b["v_node"].cpu().numpy().astype(np.float32)
    prev.clear(); prev.update(_prev_snap)
    ema[:] = _ema_snap
    ro.timing = {"env_step_s": t_env, "rollout_infer_s": t_inf}
    return ro, h.cpu().numpy()


def chunk_eval_factored(net, idx, t0, ee, seq_len, G, X, MASK, U_RB, U_DN, U_DB, DON, H_INIT, HC_INIT, dev,
                        LOW_T=None, HIGH_T=None):
    """Factored chunk forward (V2.1 Pillar 3) used by the PPO update.

    Same GRU replay as chunk_eval, but returns every head separately:
    lp_rb (B,seq), lp_node (B,seq,N), value (B,seq), v_node (B,seq,N),
    ent_rb/ent_node (B,seq), resid_rb (B,seq), combined lp/ent (compat).
    LOW_T/HIGH_T: optional (T,E) trust-region bound tensors (V22c); per tick
    lo = LOW_T[gt, ee], hi = HIGH_T[gt, ee] are threaded into the Tobit logp.
    None keeps the scalar legacy range [0.0, 0.45].
    """
    B = int(idx.shape[0])
    h = H_INIT[idx]
    hc = HC_INIT[idx]
    lp_rbs, lp_nodes, vals, vnodes, ent_rbs, ent_nodes, resids, lps, ents = [], [], [], [], [], [], [], [], []
    for t in range(seq_len):
        gt = t0 + t
        dp = torch.where(gt > 0, DON[gt - 1, ee], torch.zeros(B, device=dev))
        h = h * (1.0 - dp).unsqueeze(-1)
        hc = hc * (1.0 - dp).unsqueeze(-1)
        out = net(G[gt, ee], X[gt, ee], MASK[gt, ee], h, hc)
        h = out["h"] if net.variant != "no_gru_mlp" else h
        hc = out["hc"]
        lo = None if LOW_T is None else LOW_T[gt, ee]
        hi = None if HIGH_T is None else HIGH_T[gt, ee]
        lp_rb, lp_node, ent_rb, ent_node = dist_logp_parts(
            net, out["resid_rb"], out["delta_n"], out["delta_b"],
            U_RB[gt, ee], U_DN[gt, ee], U_DB[gt, ee], MASK[gt, ee],
            m_rb=out.get("rb_latent_mean", out["rb_base"] + out["resid_rb"]),
            low_t=lo, high_t=hi)
        lp_rbs.append(lp_rb)
        lp_nodes.append(lp_node)
        vals.append(out["value"])
        vnodes.append(out["v_node"])
        ent_rbs.append(ent_rb)
        ent_nodes.append(ent_node)
        resids.append(out["resid_rb"])
        lps.append(lp_rb + masked_mean(lp_node, MASK[gt, ee]))
        ents.append(ent_rb + ent_node)
    return {"lp_rb": torch.stack(lp_rbs, 1), "lp_node": torch.stack(lp_nodes, 1),
            "value": torch.stack(vals, 1), "v_node": torch.stack(vnodes, 1),
            "ent_rb": torch.stack(ent_rbs, 1), "ent_node": torch.stack(ent_nodes, 1),
            "resid_rb": torch.stack(resids, 1),
            "lp": torch.stack(lps, 1), "ent": torch.stack(ents, 1)}


def chunk_eval(net, idx, t0, ee, seq_len, G, X, MASK, U_RB, U_DN, U_DB, DON, H_INIT, HC_INIT, dev):
    """Batched chunk forward shared by the PPO update and the identity test.

    Runs the Tiny-GRU recurrence seq_len times for ALL chunks in parallel and
    evaluates the Shared NodeMLP + value head batched over (B, N).
    Returns (logp (B,seq), value (B,seq), entropy (B,seq)) -- legacy combined
    logp (lp_rb + masked_mean(lp_node)) for backward compatibility.
    """
    fe = chunk_eval_factored(net, idx, t0, ee, seq_len, G, X, MASK, U_RB, U_DN, U_DB,
                             DON, H_INIT, HC_INIT, dev)
    return fe["lp"], fe["value"], fe["ent"]


def _grouped_return_adv(G_e, reg0, group_size=1, sigma_floor=0.5, group_adv_clip=3.0,
                        deadband=0.0):
    """V2.2b Multi-Episode GRPO: within-group floored/deadbanded standardized MC advantage.

    G_e: (E,) float64 episode returns (== -SLA_v3 final). Groups are consecutive
    env indices [k*G:(k+1)*G], E divisible by G=group_size. Per group k:
      mean_k = (1/G) sum_j G_j;  var_k = (1/G) sum_j (G_j - mean_k)^2
      std_k  = sqrt(var_k)
      w_k    = 1.0 if deadband <= 0 else min(1.0, std_k / deadband)
      A_i    = w_k * clip((G_i - mean_k) / sqrt(var_k + sigma_floor^2), -clip, +clip)
    deadband=0.0 reproduces the V2.2 formula exactly (w_k == 1.0). For
    deadband > 0, groups whose within-group return dispersion is below the
    deadband are down-weighted linearly (std_k/deadband) so near-flat groups
    (e.g. real-trace Cond-B groups with std 0.07..0.5 against the old
    sigma_floor=0.5) are no longer amplified to +/-clip purely by a tiny
    numerical scale. sigma_floor keeps near-zero-variance groups from blowing
    up; there is no cross-group mixing. The group's regime (for the A/B
    diagnostics) is reg0[k*G], the first env of the group (0=A, 1=B).
    """
    G_e = np.asarray(G_e, dtype=np.float64).reshape(-1)
    E = int(G_e.shape[0])
    G = int(group_size)
    assert G >= 1, f"bad group_size {group_size!r}"
    assert E % G == 0, f"E={E} must be divisible by group_size G={G}"
    assert float(sigma_floor) >= 0.0, f"bad sigma_floor {sigma_floor!r}"
    assert float(group_adv_clip) > 0.0, f"bad group_adv_clip {group_adv_clip!r}"
    db = float(deadband)
    assert db >= 0.0, f"bad deadband {deadband!r}"
    n_groups = E // G
    reg_arr = np.asarray(reg0, dtype=np.int64).reshape(-1)
    assert reg_arr.shape[0] >= E, "reg0 must have one entry per env"
    a_e = np.zeros(E, dtype=np.float64)
    g_std = np.zeros(n_groups, dtype=np.float64)
    g_w = np.ones(n_groups, dtype=np.float64)
    g_reg = np.zeros(n_groups, dtype=np.int64)
    for k in range(n_groups):
        lo, hi = k * G, (k + 1) * G
        gk = G_e[lo:hi]
        mean_k = float(gk.mean())
        var_k = float(np.mean((gk - mean_k) ** 2))
        std_k = math.sqrt(var_k)
        g_std[k] = std_k
        g_reg[k] = int(reg_arr[lo])
        w_k = 1.0 if db <= 0.0 else min(1.0, std_k / db)
        g_w[k] = w_k
        denom = math.sqrt(var_k + float(sigma_floor) ** 2)
        a_e[lo:hi] = w_k * np.clip((gk - mean_k) / denom,
                                   -float(group_adv_clip), float(group_adv_clip))
    _isA = g_reg == 0
    _isB = ~_isA

    def _stat_or0(v, sel):
        return float(v[sel].mean()) if (n_groups and sel.any()) else 0.0

    stats = {
        "group_std_mean_A": _stat_or0(g_std, _isA),
        "group_std_mean_B": _stat_or0(g_std, _isB),
        "frac_group_std_lt_floor": (float((g_std < float(sigma_floor)).mean())
                                    if n_groups else 0.0),
        "group_mean_adv_abs": float(np.abs(a_e).mean()) if E else 0.0,
        "n_groups": float(n_groups),
        "group_std_min": float(g_std.min()) if n_groups else 0.0,
        "group_std_max": float(g_std.max()) if n_groups else 0.0,
        "group_adv_abs_max": float(np.abs(a_e).max()) if E else 0.0,
        # V2.2b deadband / per-condition diagnostics (all finite floats).
        # w_mean_A/B: mean deadband weight w_k over groups of each regime
        #   (== 1.0 everywhere when deadband <= 0).
        # frac_below_floor_A/B: fraction of each regime's groups with
        #   std_k < sigma_floor (per-regime split of frac_group_std_lt_floor).
        # group_std_A/B: mean within-group return std per regime (same value
        #   as group_std_mean_A/B; kept under the V2.2b report schema).
        "w_mean_A": _stat_or0(g_w, _isA),
        "w_mean_B": _stat_or0(g_w, _isB),
        "frac_below_floor_A": _stat_or0((g_std < float(sigma_floor)).astype(np.float64), _isA),
        "frac_below_floor_B": _stat_or0((g_std < float(sigma_floor)).astype(np.float64), _isB),
        "group_std_A": _stat_or0(g_std, _isA),
        "group_std_B": _stat_or0(g_std, _isB),
    }
    return a_e, stats


def _action_telemetry(ro):
    """V2.2b per-condition executed-action telemetry from a rollout (diagnostics only).

    Causal rollout quantities; never fed back as policy features.
      mean_rb_A/B : mean executed r_b (ro.RB_EXEC, == clip(Z, 0, 0.45) at decision
                    ticks and the held offset between them) over ALIVE ticks.
      p0_A/B      : fraction of those ALIVE ticks with RB_EXEC == 0.0 (the
                    lower-censored Tobit atom).
      mu_proxy_rb_A/B : mean stored latent sample ro.U_RB over ALIVE DEC_RB
                    decision ticks. U_RB = rb_base + mu_rb + sigma_rb*eps at
                    t % cadence == 0, so this is a noisy Monte-Carlo proxy for
                    E[rb_base + mu_rb] (not mu_rb alone).
      mu_rb_A/B   : mean of ro.MU_RB over ALIVE decision ticks when the rollout
                    provides MU_RB (deterministic decision latent mean);
                    otherwise mean of the latent residual U_RB - RB_BASE over
                    those ticks (proxy mu_rb + sigma_rb*eps).
    Empty masks / non-finite entries map to 0.0; all returned values are finite.
    """
    T, E = int(ro.T), int(ro.E)
    alive = np.asarray(getattr(ro, "ALIVE", np.zeros((T, E))), dtype=np.float64) > 0
    reg = np.asarray(getattr(ro, "REG", np.zeros((T, E))), dtype=np.int64)

    def _get(name, default):
        v = getattr(ro, name, None)
        if v is None:
            return default
        return np.asarray(v, dtype=np.float64)

    rb_exec = _get("RB_EXEC", np.zeros((T, E), dtype=np.float64))
    u_rb = _get("U_RB", np.zeros((T, E), dtype=np.float64))
    rb_base = _get("RB_BASE", np.zeros((T, E), dtype=np.float64))
    dec = getattr(ro, "DEC_RB", None)
    dec_rb = ((np.asarray(dec, dtype=np.float64) > 0) if dec is not None
              else np.ones((T, E), dtype=bool))
    mu_mat = None
    _mu_attr = getattr(ro, "MU_RB", None)
    if _mu_attr is not None:
        _m = np.asarray(_mu_attr, dtype=np.float64)
        if _m.shape == (T, E):
            mu_mat = _m
        elif _m.shape == (E,):
            mu_mat = np.broadcast_to(_m[None, :], (T, E))
        elif _m.shape == (T, 1):
            mu_mat = np.broadcast_to(_m, (T, E))
        elif _m.size == 1:
            mu_mat = np.broadcast_to(_m.reshape(1, 1), (T, E))

    def _fmean(vals):
        vals = np.asarray(vals, dtype=np.float64).reshape(-1)
        vals = vals[np.isfinite(vals)]
        return float(vals.mean()) if vals.size else 0.0

    out = {}
    for regv, name in ((0, "A"), (1, "B")):
        m_all = alive & (reg == regv)
        m_dec = m_all & dec_rb
        out["mean_rb_" + name] = _fmean(rb_exec[m_all]) if m_all.any() else 0.0
        out["p0_" + name] = float((rb_exec[m_all] == 0.0).mean()) if m_all.any() else 0.0
        out["mu_proxy_rb_" + name] = _fmean(u_rb[m_dec]) if m_dec.any() else 0.0
        if mu_mat is not None:
            out["mu_rb_" + name] = _fmean(mu_mat[m_dec]) if m_dec.any() else 0.0
        else:
            out["mu_rb_" + name] = (_fmean((u_rb - rb_base)[m_dec])
                                    if m_dec.any() else 0.0)
    return out


def update(net, opt, pop, ro, seq_len, ent_coef, progress, device="cpu", rew_scale=None,
           gae_lambda=None, gamma=None, adv_mode=None, group_size=1, sigma_floor=0.5,
           group_adv_clip=3.0, deadband=0.0, vf_clip=None,
           rb_bias_l2=0.0, rb_bias_clamp=None):
    """Batched PPO update: all chunks of a minibatch advance together.

    The GRU recurrence runs seq_len=32 iterations per minibatch (never per
    chunk), with the Shared NodeMLP + value head evaluated batched over
    (B_chunks, N) inside each step. Advantages are normalized over the full
    rollout once; target-KL early stop guards every epoch.

    V2.1.3 F3: gae_lambda/gamma override the module LAMBDA/GAMMA for this call
    only (None keeps the module defaults, so T=128 behavior is unchanged).
    Full-episode MC passes gae_lambda=1.0 (gamma=1.0 is already the default).

    V2.1.4: adv_mode "gae_critic" (default) keeps per-minibatch advantage
    standardization; "group_mc" uses the update-group-relative advantage
    (G_e - mean)/(std + 1e-8) of G_e = sum_t REW*ALIVE, with no per-minibatch
    re-normalization. Policy terms are decision-masked via ro.DEC_RB/ro.DEC_NODE
    (default masks = all alive ticks when the rollout ran at cadence 1).

    V2.2 Multi-Episode GRPO: adv_mode "grouped_mc_floored" (opt-in; all kwargs
    default to legacy behavior) splits the E envs into K_ep = E // group_size
    consecutive groups [k*G:(k+1)*G]. Per group: within-group mean/var of the
    episode MC return G_e (= -SLA_v3 final, independent of dense/terminal_sla
    reward mode) and
      w_k = 1.0 if deadband <= 0 else min(1.0, std_k / deadband)
      A_i = w_k * clip((G_i-mean_k)/sqrt(var_k+sigma_floor^2), -clip, +clip)
    (deadband=0.0 keeps the V2.2 formula exactly). ADV is A_i on alive ticks;
    RET is G_i on alive ticks (critic targets). No per-minibatch
    re-normalization. PopArt tracks RET once per regime over live entries (same
    safe path as group_mc / terminal_sla), never per-env. Group stats plus the
    per-condition executed-action telemetry (_action_telemetry) are returned in
    the stats dict.

    V2.2b critic stabilization: value losses use Huber (smooth_l1, beta=1.0)
    instead of unbounded MSE on PopArt-normalized returns clamped to
    [-V_TARGET_CLIP, V_TARGET_CLIP], with PPO-style value clipping (half-width
    vf_clip or module VF_CLIP; <= 0 disables). PopArt.sigma is floored at
    POPART_SIGMA_FLOOR (1.0) so a collapsed scale can never explode targets.
    The per-node critic uses the same Huber loss on raw (T,E,N) node returns.

    V22c (all default off): rb_bias_l2 > 0 adds rb_bias_l2 * head_rb.bias^2 to
    the loss; rb_bias_clamp clamps head_rb.bias to [-c, c] after each step.
    Per-element Tobit trust-region bounds come from ro.LOW_T/ro.HIGH_T when
    present (the exact tensors used at rollout), else the legacy scalars.
    """
    if adv_mode is None:
        adv_mode = getattr(ro, "ADV_MODE", "gae_critic")
    assert adv_mode in ("gae_critic", "group_mc", "grouped_mc_floored"), \
        f"bad adv_mode {adv_mode!r}"
    _vf_clip = VF_CLIP if vf_clip is None else float(vf_clip)
    rew_scale = REW_SCALE if rew_scale is None else float(rew_scale)
    T, E, N = ro.T, ro.E, ro.N
    dev = torch.device(device)
    # GAE on real-scale values (the critic head is PopArt-normalized per regime).
    vals_real = np.zeros_like(ro.VAL, dtype=np.float64)
    boot_real = np.zeros(E, dtype=np.float64)
    for e in range(E):
        reg = int(ro.REG[0, e])
        vals_real[:, e] = pop.denorm(reg, ro.VAL[:, e].astype(np.float64))
        boot_real[e] = pop.denorm(reg, float(getattr(ro, "NEXT_VAL", np.zeros(E))[e]))
    # Wave2 FIX1: raw reward (sum == -SLA) x linear scale -> GAE. NO global
    # post-GAE detrend/z, NO per-regime standardization (those destroyed the
    # action signal; standardization now happens per-minibatch below).
    adv, ret = gae(ro.REW.astype(np.float64) * float(rew_scale), vals_real,
                   ro.DON.astype(np.float64), ro.ALIVE, boot=boot_real,
                   gamma=gamma, lam=gae_lambda)
    valid = ro.ALIVE.astype(np.float64)
    _adv_group_diag = None
    _grp_stats = None
    if adv_mode == "grouped_mc_floored":
        # V2.2 Multi-Episode GRPO: G_e = sum over alive ticks of REW (== -SLA_v3
        # final; holds for both dense and terminal_sla reward modes), grouped by
        # consecutive env index [k*G:(k+1)*G]. ADV = A_i, RET = G_e on alive
        # ticks; the GAE arrays computed above are ignored for policy ADV.
        _alive_b = ro.ALIVE > 0
        G_e = (ro.REW.astype(np.float64) * _alive_b.astype(np.float64)).sum(axis=0)
        _reg0 = np.asarray(ro.REG[0], dtype=np.int64)
        a_e, _grp_stats = _grouped_return_adv(
            G_e, _reg0, group_size=group_size, sigma_floor=sigma_floor,
            group_adv_clip=group_adv_clip, deadband=deadband)
        # V2.2b per-condition executed-action telemetry (diagnostics; see
        # _action_telemetry docstring for exact definitions). Finite floats.
        _grp_stats.update(_action_telemetry(ro))
        adv = np.where(_alive_b, a_e[None, :], 0.0)
        ret = np.where(_alive_b, G_e[None, :], ret)
        _alive_env = _alive_b.any(axis=0)
        if _alive_env.any():
            _ae_v = a_e[_alive_env]
            _adv_group_diag = (float(_ae_v.mean()), float(_ae_v.std()))
        else:
            _adv_group_diag = (0.0, 0.0)
    elif adv_mode == "group_mc":
        # V2.1.4 group-relative advantage: one normalization per update across
        # the valid rollout envs (no per-minibatch re-standardization). RET is
        # the broadcast group return G_e (critic / PopArt / EV targets) on all
        # alive ticks; ADV is A_e = (G_e - mean_G)/(std_G + 1e-8) on them.
        _alive_b = ro.ALIVE > 0
        G_e = (ro.REW.astype(np.float64) * _alive_b.astype(np.float64)).sum(axis=0)
        _any_alive = _alive_b.any(axis=0)
        _n_valid_e = int(_any_alive.sum())
        if _n_valid_e > 1:
            _gv = G_e[_any_alive]
            _gm, _gs = float(_gv.mean()), float(_gv.std())
        elif _n_valid_e == 1:
            _gm, _gs = float(G_e[_any_alive][0]), 0.0
        else:
            _gm, _gs = 0.0, 0.0
        a_e = (G_e - _gm) / (_gs + 1e-8)
        _adv_group_diag = (float(a_e[_any_alive].mean()) if _n_valid_e else 0.0,
                           float(a_e[_any_alive].std()) if _n_valid_e else 0.0)
        adv = np.where(_alive_b, a_e[None, :], 0.0)
        ret = np.where(_alive_b, G_e[None, :], ret)
    reg_mask = (ro.REG > 0).astype(np.float64)
    if adv_mode in ("group_mc", "grouped_mc_floored") or getattr(ro, "REWARD_MODE", "dense") == "terminal_sla":
        # Terminal-only / group returns are constant per env across its alive
        # ticks. Tracking them env-by-env would initialize PopArt sigma to
        # std(constant)=0 (+1e-8) and blow v_norm up by 1e8. Track the regime
        # return distribution once across all live entries of its envs instead.
        _reg0 = np.asarray(ro.REG[0], dtype=np.int64)
        for _regv in (0, 1):
            _env_sel = (_reg0 == _regv)
            if not _env_sel.any():
                continue
            _rv = ret[:, _env_sel][valid[:, _env_sel] > 0]
            pop.track(_regv, _rv)
    else:
        for e in range(E):
            pop.track(int(ro.REG[0, e]), ret[:, e][valid[:, e] > 0])
    # V2.2b: pop.track enforces sigma >= POPART_SIGMA_FLOOR (1.0) and finite
    # mu/sigma on every call (see PopArt.track); the minibatch loop below also
    # clamps sig_b/mu_b defensively so normalized critic targets stay bounded.
    ev = {}
    # V22c clean EV: pooled valid-return variance over both regimes as the
    # denominator, floored at 1.0 (returns are -SLA in tens of points). The
    # old per-regime numerator/denominator blew up to ~-2e10 when the E
    # copies of a group carried near-identical episode returns.
    _all_valid = valid > 0
    _y_all = np.asarray(ret[_all_valid], dtype=np.float64)
    if _y_all.size > 1:
        _den_pool = max(1.0, float(((_y_all - _y_all.mean()) ** 2).sum()))
    else:
        _den_pool = 1.0
    for _reg, _name in ((0.0, "A"), (1.0, "B")):
        _m = (valid > 0) & (reg_mask == _reg)
        if _m.sum() > 1:
            _y = ret[_m]
            _yhat = vals_real[_m]
            _ev = 1.0 - float(((_y - _yhat) ** 2).sum()) / _den_pool
            ev[_name] = _ev if math.isfinite(_ev) else 0.0
        else:
            ev[_name] = 0.0
    # ---- Wave2 FIX3 global-only credit: local blend disabled (local=0) ----
    # pg_node uses broadcast A_global (below). The training-only critic_node
    # still learns from RAW per-node rewards via linear GAE (no pre-GAE
    # standardize_per_regime, no post-GAE/double standardization); its
    # gradients are detached from the actor trunk by construction.
    _vn_mask = (valid > 0)[:, :, None] & (ro.MASK > 0)
    _adv_node_unused, ret_node = gae_node(
        getattr(ro, "R_NODE", np.zeros((T, E, N))).astype(np.float64),
        getattr(ro, "VAL_NODE", np.zeros((T, E, N))).astype(np.float64),
        ro.DON.astype(np.float64),
        boot=getattr(ro, "NEXT_VAL_NODE", np.zeros((E, N))).astype(np.float64),
        gamma=gamma, lam=gae_lambda)
    adv_node = _adv_node_unused  # kept for tensor compat; pg_node does NOT use it
    if _vn_mask.sum() > 1:
        _y = ret_node[_vn_mask]
        _yhat = getattr(ro, "VAL_NODE", np.zeros((T, E, N))).astype(np.float64)[_vn_mask]
        _den = max(1.0, float(((_y - _y.mean()) ** 2).sum()))
        _ev = 1.0 - float(((_y - _yhat) ** 2).sum()) / _den
        ev_node = _ev if math.isfinite(_ev) else 0.0
    else:
        ev_node = 0.0
    _gm = valid > 0
    if _gm.sum() > 1:
        _y, _yhat = ret[_gm], vals_real[_gm]
        _den = max(1.0, float(((_y - _y.mean()) ** 2).sum()))
        _ev = 1.0 - float(((_y - _yhat) ** 2).sum()) / _den
        ev_global = _ev if math.isfinite(_ev) else 0.0
    else:
        ev_global = 0.0
    # rollout tensors -> device once
    G = torch.from_numpy(ro.G).to(dev)
    X = torch.from_numpy(ro.X).to(dev)
    MASK = torch.from_numpy(ro.MASK).to(dev)
    U_RB = torch.from_numpy(ro.U_RB).to(dev)
    U_DN = torch.from_numpy(ro.U_DN).to(dev)
    U_DB = torch.from_numpy(ro.U_DB).to(dev)
    OLD_LP = torch.from_numpy(ro.OLD_LP).to(dev)
    OLD_LP_RB = torch.from_numpy(getattr(ro, "OLD_LP_RB", ro.OLD_LP)).to(dev)
    OLD_LP_NODE = torch.from_numpy(getattr(ro, "OLD_LP_NODE", np.zeros((T, E, N), np.float32))).to(dev)
    DON = torch.from_numpy(ro.DON).to(dev)
    ADV = torch.from_numpy(adv.astype(np.float32)).to(dev)
    ADV_NODE = torch.from_numpy(adv_node.astype(np.float32)).to(dev)
    RET_NODE = torch.from_numpy(ret_node.astype(np.float32)).to(dev)
    RET = torch.from_numpy(ret.astype(np.float32)).to(dev)
    VALID = torch.from_numpy(valid.astype(np.float32)).to(dev)
    # V2.2b: rollout-time real-scale critic values (ro.VAL de-normalized with
    # the PopArt stats in force when the rollout was collected, i.e. BEFORE
    # pop.track above). Used to reconstruct the old normalized value under the
    # CURRENT PopArt stats for PPO-style value clipping.
    VALS_REAL = torch.from_numpy(vals_real.astype(np.float32)).to(dev)
    # V22c per-element Tobit trust-region bounds: stored on the rollout by
    # collect_rollout (exact same float32 tensors used for OLD_LP_RB); absent
    # on legacy rollouts -> None -> scalar [0.0, 0.45] legacy path.
    _lt = getattr(ro, "LOW_T", None)
    _ht = getattr(ro, "HIGH_T", None)
    LOW_T = None if _lt is None else torch.from_numpy(np.asarray(_lt, dtype=np.float32)).to(dev)
    HIGH_T = None if _ht is None else torch.from_numpy(np.asarray(_ht, dtype=np.float32)).to(dev)
    # V2.1.4 decision masks (fallback = ones -> cadence-1 behavior unchanged).
    DEC_RB = torch.from_numpy(np.asarray(getattr(ro, "DEC_RB", np.ones((T, E), np.float32)),
                                         dtype=np.float32)).to(dev)
    DEC_NODE = torch.from_numpy(np.asarray(getattr(ro, "DEC_NODE", np.ones((T, E), np.float32)),
                                           dtype=np.float32)).to(dev)
    H_INIT = torch.from_numpy(ro.H_INIT).to(dev)  # (n_chunks, 32) flat
    HC_INIT = torch.from_numpy(ro.HC_INIT).to(dev)
    n_seq = T // seq_len
    n_chunks = n_seq * E
    chunk_t0 = torch.arange(0, T, seq_len).repeat_interleave(E)
    chunk_e = torch.arange(E).repeat(n_seq)
    offs = torch.arange(seq_len)
    lr = LR0 - (LR0 - LR_MIN) * progress
    for _gi, g in enumerate(opt.param_groups):
        g["lr"] = lr * (1.0 if _gi == 0 else 2.0)
    stats = {"kl": [], "clipfrac": [], "grad_gru": [], "grad_node": [], "grad_actor": [],
             "grad_critic": [], "loss": [], "ev_A": [ev["A"]], "ev_B": [ev["B"]],
             "ev_global": [ev_global], "ev_node": [ev_node],
             "kl_rb": [], "kl_node": [], "clipfrac_rb": [], "clipfrac_node": [], "anchor": [],
             "pg_rb": [], "pg_node": [], "grad_rb": [], "n_steps": [0],
             "max_kl_rb_pre": [0.0], "max_kl_node_pre": [0.0]}
    if _adv_group_diag is not None:
        stats["adv_group_mean"] = [float(_adv_group_diag[0])]
        stats["adv_group_std"] = [float(_adv_group_diag[1])]
    if _grp_stats is not None:
        # V2.2 Multi-Episode GRPO group diagnostics (single value -> mean = it).
        for _gk, _gv in _grp_stats.items():
            stats[_gk] = [float(_gv)]
    # Wave3A RED fix (per-head KL early stop): the former joint stop
    # ``max(kl_rb, kl_node) > 1.5*TARGET_KL -> break`` let a transient
    # minibatch KL spike in ONE head (e.g. the node head, whose grad
    # dominates the shared actor trunk: Ep1 smoke grad_node/grad_actor
    # > 0.8) truncate the remaining epochs for BOTH heads. That starves
    # the Tobit r_b head first: with only a couple of Adam steps per
    # update its latent-mean move is ~lr*SNR per step and the resulting
    # KL ~ 0.5*(dm/sigma)^2 stays at ~1e-6 (QA Ep1 2-epoch/MB-all smoke:
    # median kl_rb 2.7e-06 despite nonzero head motion). Stops are now
    # per-head: a saturated head's pg+entropy terms are masked out
    # (coefficient 0, TARGET_KL unchanged) while the other head keeps
    # training; the epoch loop breaks only when BOTH heads saturate.
    # The shared GRU/head_ctx trunk still couples the heads (a masked
    # head's mean can drift via trunk updates from the other head);
    # this fix removes the outright truncation, not the coupling.
    stop_rb = False
    stop_node = False
    stop = False
    for _epoch in range(EPOCHS):
        perm = torch.randperm(n_chunks)
        for k0 in range(0, n_chunks, MB):
            idx = perm[k0:k0 + MB]
            t0 = chunk_t0[idx].to(dev)
            ee = chunk_e[idx].to(dev)
            B = int(idx.shape[0])
            fe = chunk_eval_factored(
                net, idx, t0, ee, seq_len, G, X, MASK, U_RB, U_DN, U_DB, DON, H_INIT, HC_INIT, dev,
                LOW_T=LOW_T, HIGH_T=HIGH_T)
            val_new = fe["value"]
            t_idx = t0.unsqueeze(1) + offs.to(dev)     # (B, seq)
            e_idx = ee.unsqueeze(1).expand(B, seq_len)
            v_mask = VALID[t_idx, e_idx]                         # critic (all live ticks)
            denom = v_mask.sum().clamp(min=1.0)
            # V2.1.4 decision-masked policy: rb head only at DEC_RB ticks,
            # node head only at DEC_NODE ticks (mask includes per-node MASK).
            v_mask_rb = v_mask * DEC_RB[t_idx, e_idx]
            denom_rb = v_mask_rb.sum().clamp(min=1.0)
            v_mask_node = v_mask * DEC_NODE[t_idx, e_idx]
            denom_node_tick = v_mask_node.sum().clamp(min=1.0)
            mask_node = MASK[t_idx, e_idx] * v_mask_node.unsqueeze(-1)   # (B,seq,N)
            denom_node = mask_node.sum().clamp(min=1.0)
            # Factored PPO: separate clip per head, SHARED A_global (Wave2).
            # Advantage normalization AFTER GAE only: per-minibatch, detached,
            # decision-masked (rb ticks); same normalized A feeds pg_rb/pg_node.
            # group_mc / grouped_mc_floored advantages are normalized ONCE per
            # update (or within-group) -> no per-minibatch re-standardization.
            ratio_rb = (fe["lp_rb"] - OLD_LP_RB[t_idx, e_idx]).exp()
            a_raw = ADV[t_idx, e_idx]
            if adv_mode in ("group_mc", "grouped_mc_floored"):
                a_mb = a_raw.detach()
            else:
                _am = (a_raw * v_mask_rb).sum() / denom_rb
                _av = (((a_raw - _am) ** 2) * v_mask_rb).sum() / denom_rb
                a_mb = ((a_raw - _am) / (_av.clamp(min=1e-12).sqrt() + 1e-8)).detach()
            pg_rb = -torch.min(ratio_rb * a_mb,
                               ratio_rb.clamp(1 - CLIP_COEF, 1 + CLIP_COEF) * a_mb)
            pg_rb = (pg_rb * v_mask_rb).sum() / denom_rb
            ratio_node = (fe["lp_node"] - OLD_LP_NODE[t_idx, e_idx]).exp()
            a_node_mb = a_mb.unsqueeze(-1)  # broadcast A_global to active nodes
            pg_node = -torch.min(ratio_node * a_node_mb,
                                 ratio_node.clamp(1 - CLIP_COEF, 1 + CLIP_COEF) * a_node_mb)
            pg_node = (pg_node * mask_node).sum() / denom_node
            regs = ro.REG[t0.cpu().numpy(), ee.cpu().numpy()]
            mu_b = torch.tensor([pop.mu["clean_A" if int(r) == 0 else "imperfect_B"] for r in regs],
                                device=dev, dtype=torch.float32).unsqueeze(1)
            mu_b = mu_b.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
            sig_b = torch.tensor([max(float(pop.sigma["clean_A" if int(r) == 0 else "imperfect_B"]),
                                      POPART_SIGMA_FLOOR) for r in regs],
                                 device=dev, dtype=torch.float32).unsqueeze(1)
            # V2.2b critic stability: PopArt-normalized return target clamped to
            # [-V_TARGET_CLIP, V_TARGET_CLIP]; old normalized value reconstructed
            # under the current stats so both live on the same scale.
            v_norm = torch.clamp((RET[t_idx, e_idx] - mu_b) / sig_b,
                                 -V_TARGET_CLIP, V_TARGET_CLIP)
            old_norm = torch.clamp((VALS_REAL[t_idx, e_idx] - mu_b) / sig_b,
                                   -V_TARGET_CLIP, V_TARGET_CLIP)
            # Huber (smooth-L1, beta=VALUE_LOSS_BETA) value loss on normalized
            # error; PPO-style pessimistic value clip with half-width _vf_clip.
            v_hub = F.smooth_l1_loss(val_new, v_norm, reduction="none", beta=VALUE_LOSS_BETA)
            if _vf_clip > 0.0:
                v_clipped = old_norm + (val_new - old_norm).clamp(-_vf_clip, _vf_clip)
                v_hub_clip = F.smooth_l1_loss(v_clipped, v_norm, reduction="none",
                                              beta=VALUE_LOSS_BETA)
                v_loss = (torch.maximum(v_hub, v_hub_clip) * v_mask).sum() / denom
            else:
                v_loss = (v_hub * v_mask).sum() / denom
            # Per-node critic: same Huber loss on raw (real-scale, unnormalized)
            # GAE node returns; no PopArt applies to RET_NODE.
            v_loss_node = (F.smooth_l1_loss(fe["v_node"], RET_NODE[t_idx, e_idx],
                                            reduction="none", beta=VALUE_LOSS_BETA)
                           * mask_node).sum() / denom_node
            ent_rb_mb = (fe["ent_rb"] * v_mask_rb).sum() / denom_rb
            # fe["ent_node"] is already a per-tick masked mean over active nodes:
            # mask it by decision ticks (denom_node_tick) so cadence 1 equals the
            # pre-V2.1.4 tick-weighted entropy exactly.
            ent_node_mb = (fe["ent_node"] * v_mask_node).sum() / denom_node_tick
            _sig_rb_det = net.stds()[0].detach()
            # anchor keeps the all-live mask (diagnostic only; coef 0.0 in loss)
            anchor = ((fe["resid_rb"] ** 2) / (2.0 * _sig_rb_det ** 2) * v_mask).sum() / denom
            _coef_rb = 0.0 if stop_rb else 1.0
            _coef_node = 0.0 if stop_node else 1.0
            loss = (_coef_rb * (pg_rb - ENT_RB_COEF * ent_coef * ent_rb_mb)
                    + _coef_node * (pg_node - ent_coef * ent_node_mb)
                    + VF_COEF * (v_loss + v_loss_node) + 0.0 * anchor)
            if float(rb_bias_l2) != 0.0:
                loss = loss + float(rb_bias_l2) * net.actor.head_rb.bias.pow(2).sum()
            opt.zero_grad()
            loss.backward()
            gn_gru = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in net.actor.gru.parameters() if p.grad is not None))
            gn_node = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in net.actor.node_mlp.parameters() if p.grad is not None))
            gn_actor = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in ACTOR_PARAMS if p.grad is not None))
            gn_critic = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in CRITIC_PARAMS if p.grad is not None))
            gn_rb = math.sqrt(sum(float(p.grad.pow(2).sum())
                                  for p in list(net.actor.head_rb.parameters()) + [net.log_std_rb]
                                  if p.grad is not None))
            torch.nn.utils.clip_grad_norm_(ACTOR_PARAMS, MAX_GRAD_NORM)
            torch.nn.utils.clip_grad_norm_(CRITIC_PARAMS, MAX_GRAD_NORM * 2.0)
            opt.step()
            if rb_bias_clamp is not None and float(rb_bias_clamp) > 0.0:
                with torch.no_grad():
                    net.actor.head_rb.bias.clamp_(-float(rb_bias_clamp), float(rb_bias_clamp))
            with torch.no_grad():
                kl_rb = float((((ratio_rb - 1 - ratio_rb.log()) * v_mask_rb).sum() / denom_rb).item())
                cf_rb = float((((ratio_rb - 1.0).abs() > CLIP_COEF).float() * v_mask_rb).sum().div(denom_rb).item())
                kl_node = float((((ratio_node - 1 - ratio_node.log()) * mask_node).sum() / denom_node).item())
                cf_node = float((((ratio_node - 1.0).abs() > CLIP_COEF).float() * mask_node).sum().div(denom_node).item())
            stats["kl"].append(kl_rb + kl_node)  # total policy KL (rb + node heads)
            stats["clipfrac"].append(cf_rb)
            stats["kl_rb"].append(kl_rb)
            stats["kl_node"].append(kl_node)
            stats["clipfrac_rb"].append(cf_rb)
            stats["clipfrac_node"].append(cf_node)
            stats["anchor"].append(float(anchor.detach()))
            stats["grad_gru"].append(gn_gru)
            stats["grad_node"].append(gn_node)
            stats["grad_actor"].append(gn_actor)
            stats["grad_critic"].append(gn_critic)
            stats["loss"].append(float(loss))
            stats["pg_rb"].append(float(pg_rb.detach()))
            stats["pg_node"].append(float(pg_node.detach()))
            stats["grad_rb"].append(gn_rb)
            stats["n_steps"][0] += 1
            stats["max_kl_rb_pre"][0] = max(stats["max_kl_rb_pre"][0], kl_rb)
            stats["max_kl_node_pre"][0] = max(stats["max_kl_node_pre"][0], kl_node)
            # Per-head saturation (see stop_rb/stop_node note above): mask
            # only the saturated head from the NEXT minibatch on; break
            # the whole update only when both heads are saturated.
            if kl_rb > 1.5 * TARGET_KL:
                stop_rb = True
            if kl_node > 1.5 * TARGET_KL:
                stop_node = True
            if stop_rb and stop_node:
                stop = True
                break
        if stop:
            break
    # Honest post-update KL/clipfrac: the per-minibatch values above are
    # PRE-step (epoch-0 ratios are ~1 by construction) and underestimate the
    # final policy movement ~4x (audit: logged 0.020 vs replay 0.080).
    # Re-evaluate a fixed chunk subsample once with the updated net.
    stats["kl_pre_mean"] = list(stats["kl"])
    stats["clipfrac_pre_mean"] = list(stats["clipfrac"])
    with torch.no_grad():
        _idx = torch.unique(torch.linspace(0, n_chunks - 1, min(MB, n_chunks)).long())
        _t0 = chunk_t0[_idx].to(dev)
        _ee = chunk_e[_idx].to(dev)
        _fe = chunk_eval_factored(
            net, _idx, _t0, _ee, seq_len, G, X, MASK, U_RB, U_DN, U_DB, DON, H_INIT, HC_INIT, dev,
            LOW_T=LOW_T, HIGH_T=HIGH_T)
        _ti = _t0.unsqueeze(1) + offs.to(dev)
        _ei = _ee.unsqueeze(1).expand(int(_idx.shape[0]), seq_len)
        _ratio_rb = (_fe["lp_rb"] - OLD_LP_RB[_ti, _ei]).exp()
        _ratio_node = (_fe["lp_node"] - OLD_LP_NODE[_ti, _ei]).exp()
        _vm = VALID[_ti, _ei] * DEC_RB[_ti, _ei]
        _den = _vm.sum().clamp(min=1.0)
        _vmn = VALID[_ti, _ei] * DEC_NODE[_ti, _ei]
        _mn = MASK[_ti, _ei] * _vmn.unsqueeze(-1)
        _den_n = _mn.sum().clamp(min=1.0)
        _k_rb = float((((_ratio_rb - 1 - _ratio_rb.log()) * _vm).sum() / _den).item())
        _cf_rb = float((((_ratio_rb - 1.0).abs() > CLIP_COEF).float() * _vm).sum().div(_den).item())
        _k_node = float((((_ratio_node - 1 - _ratio_node.log()) * _mn).sum() / _den_n).item())
        _cf_node = float((((_ratio_node - 1.0).abs() > CLIP_COEF).float() * _mn).sum().div(_den_n).item())
        if not np.all(np.isfinite([_k_rb, _cf_rb, _k_node, _cf_node])):
            _k_rb = float(np.mean(stats["kl_rb"])) if stats["kl_rb"] else 0.0
            _cf_rb = float(np.mean(stats["clipfrac_rb"])) if stats["clipfrac_rb"] else 0.0
            _k_node = float(np.mean(stats["kl_node"])) if stats["kl_node"] else _k_rb
            _cf_node = float(np.mean(stats["clipfrac_node"])) if stats["clipfrac_node"] else _cf_rb
        # stats["kl"] is the TOTAL post-update policy KL (rb + node heads), the
        # V2.1 equivalent of the pre-V2.1 single-head KL; per-head values stay
        # in kl_rb/kl_node. stats["clipfrac"] keeps the rb-head value (compat).
        stats["kl"] = [_k_rb + _k_node]
        stats["clipfrac"] = [_cf_rb]
        stats["kl_rb"] = [_k_rb]
        stats["clipfrac_rb"] = [_cf_rb]
        stats["kl_node"] = [_k_node]
        stats["clipfrac_node"] = [_cf_node]
        if not stats["anchor"]:
            stats["anchor"] = [0.0]
    stats["stop_rb"] = [float(stop_rb)]
    stats["stop_node"] = [float(stop_node)]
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
    ap.add_argument("--torch-threads", type=int, default=0, help="0 = auto")
    ap.add_argument("--init-gain", type=float, default=0.0, help="orthogonal gain for head_rb/NodeMLP.W2 (0 = exact zeros; V2.1 default: deterministic rb == rb_base)")
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="discount (Wave2 default 1.0: reward sum is exactly -SLA; suggested 0.995 rejected as objective bias)")
    ap.add_argument("--gae-lambda", type=float, default=0.99,
                    help="GAE lambda (Wave2 default 0.99; suggested 0.95 rejected: blueprint keeps lam near 1 when critic healthy)")
    ap.add_argument("--rew-scale", type=float, default=1.0, help="raw-reward linear GAE scale c (default 1.0)")
    ap.add_argument("--freeze-rb-head", action="store_true",
                    help="diagnostic: freeze head_rb at 0, deterministic rb==rb_base, lp_rb/pg/kl/ent_rb == 0")
    ap.add_argument("--ent-start", type=float, default=0.0015)
    ap.add_argument("--ent-end", type=float, default=0.0005)
    ap.add_argument("--real-frac", type=float, default=0.0,
                    help="fraction of envs drawn from REAL V1 train-split windows (hybrid)")
    ap.add_argument("--min-lr-ratio", type=float, default=0.35,
                    help="cosine LR floor as a fraction of LR0 (v6: 0.1 let 2nd-half KL collapse)")
    ap.add_argument("--checkpoint-every", type=int, default=4096,
                    help="save latest_checkpoint.pt at most every N steps (always saved at eval/exit)")
    ap.add_argument("--log-std-rb", type=float, default=-1.6094379124341003)
    ap.add_argument("--log-std-node", type=float, default=-1.5)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=4)
    ap.add_argument("--resume-auto", action="store_true", help="resume from <run-dir>/latest_checkpoint.pt if present")
    ap.add_argument("--max-wall-hours", type=float, default=0.0, help="graceful stop+save after this many hours (0=off)")
    ap.add_argument("--health-abort-step", type=int, default=0, help="abort if unhealthy/stalled at this step (0=off)")
    ap.add_argument("--output-dir", default="", help="mirror metrics/best/checkpoint/status here at every eval")
    a = ap.parse_args()
    # Rollout.H_INIT is stored every 32 macros and sized (T//32)*E, so PPO
    # chunk starts must land on its stride. Fail loudly instead of IndexError.
    assert a.T % 32 == 0, f"T={a.T} must be a multiple of 32 (H_INIT stride)"
    assert a.seq_len % 32 == 0 and a.seq_len <= a.T, \
        f"seq_len={a.seq_len} must be a multiple of 32 and <= T={a.T}"
    global LR0, LR_MIN, EPOCHS, MB, GAMMA, LAMBDA, REW_SCALE
    if a.gamma is not None:
        GAMMA = float(a.gamma)
    if a.gae_lambda is not None:
        LAMBDA = float(a.gae_lambda)
    REW_SCALE = float(a.rew_scale)
    LR0 = float(a.lr)
    LR_MIN = LR0 * float(a.min_lr_ratio)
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
    torch.set_num_threads(a.torch_threads if a.torch_threads > 0 else (2 if device == "cuda" else min(4, os.cpu_count() or 1)))
    net = PPONet(a.variant, init_gain=a.init_gain, log_std_rb=a.log_std_rb,
                 log_std_node=a.log_std_node, freeze_rb_head=a.freeze_rb_head).to(device)
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"[device] device={device} gpu_name={gpu_name} model_param_device={next(net.parameters()).device}", flush=True)
    assert next(net.parameters()).device.type == device
    global ACTOR_PARAMS, CRITIC_PARAMS
    critic_params = (list(net.actor.critic.parameters()) + list(net.actor.critic_gru.parameters())
                     + list(net.actor.critic_node.parameters()))
    _crit_ids = {id(p) for p in critic_params}
    actor_params = [p for p in net.parameters() if id(p) not in _crit_ids]
    ACTOR_PARAMS = actor_params
    CRITIC_PARAMS = critic_params
    opt = torch.optim.Adam([{"params": actor_params, "lr": LR0},
                           {"params": critic_params, "lr": LR0 * 2.0}], eps=1e-5)
    pop = PopArt()
    start_step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=device, weights_only=False)
        # V2.1 adds the training-only critic_node head. Pre-V2.1 checkpoints
        # legitimately lack exactly those keys; allow that and nothing else.
        _sd = net.state_dict()
        _missing = [k for k in _sd if k not in ck["model"]]
        assert all(k.startswith("actor.critic_node.") for k in _missing), _missing
        _unexpected = [k for k in ck["model"] if k not in _sd]
        assert not _unexpected, _unexpected
        net.load_state_dict(ck["model"], strict=False)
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
            "step,sps,approx_kl,clipfrac,grad_gru,grad_node,grad_actor,grad_critic,ent_coef,"
            "ev_A,ev_B,log_std_rb,log_std_node,mean_rb_A,mean_rb_B,std_dn_A,std_dn_B,"
            "val_A_v2,val_A_fifo,val_A_fixed_c2,val_B_v2,val_B_fixed_c2,val_B_dpp_c2,"
            "joint_gain_score,guarded_score,collapse_flag,export_parity,"
            "kl_rb,kl_node,clipfrac_rb,clipfrac_node,ev_global,ev_node,anchor,"
            "val_A_rule_proactive,val_B_rule_proactive\n")
    step = start_step
    last_eval_step = start_step
    last_ck_step = start_step
    persistent = False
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
        _ck_tmp = run_dir / "latest_checkpoint.pt.tmp"
        torch.save({"model": net.state_dict(), "optim": opt.state_dict(), "step": step,
                    "best_score": best, "popart": pop.state_dict(),
                    "torch_rng": torch.get_rng_state()}, _ck_tmp)
        os.replace(_ck_tmp, run_dir / "latest_checkpoint.pt")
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
    KEYS = ["step", "sps", "approx_kl", "clipfrac", "grad_gru", "grad_node", "grad_actor", "grad_critic", "ent_coef",
            "ev_A", "ev_B", "log_std_rb", "log_std_node", "mean_rb_A", "mean_rb_B", "std_dn_A", "std_dn_B",
            "val_A_v2", "val_A_fifo", "val_A_fixed_c2", "val_B_v2", "val_B_fixed_c2",
            "val_B_dpp_c2", "joint_gain_score", "guarded_score", "collapse_flag", "export_parity",
            "kl_rb", "kl_node", "clipfrac_rb", "clipfrac_node", "ev_global", "ev_node", "anchor",
            "val_A_rule_proactive", "val_B_rule_proactive"]

    def write_row(row):
        line = ",".join(str(row.get(k, "")) for k in KEYS)
        assert len(line.split(",")) == len(KEYS), "metrics header/row width mismatch"
        with open(metrics_path, "a") as f:
            f.write(line + "\n")

    def run_eval(cur_step):
        nonlocal best, last_eval
        from eval_val_v2 import evaluate, load_cache
        pol = eval_val_v2.TorchMeanPolicy(net.actor)
        ev = evaluate(pol, run_dir=run_dir, fast_subset=a.val_fast_subset,
                      max_episodes=None if not a.smoke else 1, cache=load_cache(run_dir),
                      verbose=False)
        if a.val_fast_subset:
            _bs = float(ev["timing"]["baselines_s"])
            assert _bs < 0.5, (f"baseline_cache MISS on fast subset (baselines_s={_bs:.2f}); "
                               f"prebake v2/eval/val_baselines_v1_exact.json required")
            print(f"[val-cache] baseline_cache=HIT baselines_s={_bs:.2f}", flush=True)
        _ad = ev["action_adaptivity"]
        row = {"val_A_v2": ev.get("mean_v2_A"), "val_A_fifo": ev.get("mean_fifo_A"),
               "val_A_fixed_c2": ev.get("mean_fixed_c2_A"),
               "val_B_v2": ev.get("mean_v2_B"), "val_B_fixed_c2": ev.get("mean_fixed_c2_B"),
               "val_B_dpp_c2": ev.get("mean_dpp_c2_B"),
               "val_A_rule_proactive": ev.get("mean_rule_proactive_A"),
               "val_B_rule_proactive": ev.get("mean_rule_proactive_B"),
               "joint_gain_score": ev["joint_gain_score"],
               "mean_rb_A": round(float(_ad["mean_rb_A"]), 4),
               "mean_rb_B": round(float(_ad["mean_rb_B"]), 4),
               "std_dn_A": round(float(_ad["std_dn_A"]), 4),
               "std_dn_B": round(float(_ad["std_dn_B"]), 4),
               "collapse_flag": int(_ad["collapse_flag"])}
        last_eval = ev
        print(f"[val] step={cur_step} A_v2={ev.get('mean_v2_A')} A_fifo={ev.get('mean_fifo_A')} "
              f"B_v2={ev.get('mean_v2_B')} B_fixed={ev.get('mean_fixed_c2_B')} "
              f"joint={ev['joint_gain_score']:.4f}", flush=True)
        # V2.1 Regret-Guarded Selector: benchmark against Rule-Proactive-Queue
        # (the strongest 0-param audit baseline) on the stratified 16-slot Val
        # subset. 2.0x hinge if Cond A or Cond B regresses more than 0.30 pts
        # behind Rule-Proactive-Queue; fall back to Fixed-C2 only if the
        # RPQ baseline is absent from the eval dict.
        _rpq_A = float(ev.get("mean_rule_proactive_A", ev.get("mean_fixed_c2_A", 1e9)))
        _rpq_B = float(ev.get("mean_rule_proactive_B", ev.get("mean_fixed_c2_B", 1e9)))
        _pen = 2.0 * (max(0.0, float(row["val_B_v2"]) - (_rpq_B + 0.30))
                     + max(0.0, float(row["val_A_v2"]) - (_rpq_A + 0.30)))
        _guarded = float(ev["joint_gain_score"]) - _pen
        row["guarded_score"] = round(_guarded, 6)
        if _guarded > best:
            best = _guarded
            # atomic export: tmp -> os.replace so a crash never leaves a torn model
            _tmp_model = run_dir / "best_joint_model.json.tmp"
            md = export_actor(net, _tmp_model,
                              {"step": cur_step, "joint_gain_score": ev["joint_gain_score"],
                               "guarded_score": _guarded,
                               "source": "train_recurrent_ppo best_joint guarded"})
            os.replace(_tmp_model, run_dir / "best_joint_model.json")
            row["export_parity"] = md
            print(f"[export] best_joint_model.json joint={ev['joint_gain_score']:.4f} "
                  f"guarded={_guarded:.4f} parity={md:.3e}", flush=True)
        if EVAL_CALLBACK is not None:
            try:
                EVAL_CALLBACK(cur_step, ev)
            except Exception as exc:  # plotting must never block training
                print(f"[eval-callback] skipped: {exc}", flush=True)
        # milestone JSON snapshot per eval: the mid-run policy stays inspectable
        # (v9 lesson: never conflate step 0 with the final step).
        _ms = run_dir / "milestones"
        _ms.mkdir(exist_ok=True)
        _mp = _ms / f"eval_step_{int(cur_step)}.json.tmp"
        export_actor(net, _mp, {"step": int(cur_step), "joint_gain_score": float(ev["joint_gain_score"]),
                                "guarded_score": float(row.get("guarded_score", ev["joint_gain_score"])),
                                "source": "milestone eval export"})
        os.replace(_mp, _ms / f"eval_step_{int(cur_step)}.json")
        return row

    if not a.no_eval and step == 0:
        # Step-0 receipt: the zero-init residual policy must equal the
        # Rule-Proactive-Queue base on the val subset.
        write_row({"step": 0, **run_eval(0)})
    while step < a.steps:
        if STOP_REQUESTED:
            print(f"[stop] SIGINT received at step {step} - checkpoint saved; resume with --resume-auto", flush=True)
            stop_reason = "SIGINT"
            break
        progress = step / max(1, a.steps)
        stage = stage_of(progress)
        if not persistent:
            # Fresh episode batch only at episode boundaries. (Previously every
            # rollout reset to tick 0, so training only ever saw the first
            # T*5 = 640 of every 2000-tick episode.)
            _tg = time.time()
            batch = gen.generate(stage=stage, n_envs=a.E, seed=int((step + a.seed) % (1 << 30)),
                                 real_frac=a.real_frac)
            env.reset_from_episode_arrays(batch)
            t_gen = time.time() - _tg
            ema[:] = 0
            prev = {"qn": env.sh_qn[:, :N_MAX].copy(), "qb": env.sh_qb[:, :N_MAX].copy(),
                    "deliv": np.zeros(a.E), "tokens": np.zeros(a.E)}
            h = np.zeros((a.E, 32))
        else:
            t_gen = 0.0
        net.eval()
        t_roll = time.time()
        ro, h = collect_rollout(net, env, gen, stage, a.T, a.E, ema, prev, h)
        t_roll = time.time() - t_roll
        net.train()
        ent_coef = a.ent_start - (a.ent_start - a.ent_end) * progress
        t_upd = time.time()
        stats = update(net, opt, pop, ro, a.seq_len, ent_coef, progress, device=device)
        t_upd = time.time() - t_upd
        step += a.T * a.E
        sps = (step - start_step) / max(1e-9, time.time() - t_start)
        row = {"step": step, "sps": round(sps, 1), "approx_kl": stats["kl"],
               "clipfrac": stats["clipfrac"], "grad_gru": stats["grad_gru"],
               "grad_node": stats["grad_node"], "grad_actor": stats["grad_actor"],
               "grad_critic": stats["grad_critic"], "ent_coef": ent_coef,
               "ev_A": stats.get("ev_A"), "ev_B": stats.get("ev_B"),
               "kl_rb": stats.get("kl_rb"), "kl_node": stats.get("kl_node"),
               "clipfrac_rb": stats.get("clipfrac_rb"), "clipfrac_node": stats.get("clipfrac_node"),
               "ev_global": stats.get("ev_global"), "ev_node": stats.get("ev_node"),
               "anchor": stats.get("anchor"),
               "log_std_rb": round(float(net.log_std_rb), 4),
               "log_std_node": round(float(net.log_std_node[0]), 4)}
        print(f"[ppo] step={step} sps={sps:.1f} kl={stats['kl']:.5f} clipfrac={stats['clipfrac']:.3f} "
              f"kl_rb={stats.get('kl_rb', float('nan')):.5f} kl_node={stats.get('kl_node', float('nan')):.5f} "
              f"clipfrac_rb={stats.get('clipfrac_rb', float('nan')):.3f} "
              f"clipfrac_node={stats.get('clipfrac_node', float('nan')):.3f} "
              f"ev_node={stats.get('ev_node', float('nan')):.3f} anchor={stats.get('anchor', float('nan')):.4g} "
              f"gn_gru={stats['grad_gru']:.2f} gn_node={stats['grad_node']:.2f}", flush=True)
        # Gate on SINCE-LAST-EVAL (the old `step - start_step >= eval_every`
        # stayed true forever: an eval ran on EVERY update after the first
        # threshold - 97 evals x ~7 s = the 689 s "cache miss" mystery).
        do_eval = (not a.no_eval) and (step >= a.steps or step - last_eval_step >= a.eval_every)
        t_val = 0.0
        if do_eval:
            _tv = time.time()
            row.update(run_eval(step))
            last_eval_step = step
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
        if do_eval or (step - last_ck_step) >= a.checkpoint_every:
            _ck_tmp = run_dir / "latest_checkpoint.pt.tmp"
            torch.save({"model": net.state_dict(), "optim": opt.state_dict(), "step": step,
                        "best_score": best, "popart": pop.state_dict(),
                        "torch_rng": torch.get_rng_state()}, _ck_tmp)
            os.replace(_ck_tmp, run_dir / "latest_checkpoint.pt")
            last_ck_step = step
        for _ms in (1_000_000, 2_000_000, 3_000_000, 4_000_000):
            if step >= _ms > step - a.T * a.E:
                _dst = run_dir / f"ckpt_{_ms // 1_000_000}m.pt"
                if not _dst.exists() and (run_dir / "latest_checkpoint.pt").exists():
                    import shutil
                    shutil.copy(run_dir / "latest_checkpoint.pt", _dst)
                    print(f"[ckpt] milestone {_dst.name}", flush=True)
        if env.tick >= a.train_episode_ticks or bool(env.done_flag.all()):
            persistent = False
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
    if step != last_ck_step or not (run_dir / "latest_checkpoint.pt").exists():
        # final atomic checkpoint (covers SIGINT / step-budget exit) -> --resume-auto
        _ck_tmp = run_dir / "latest_checkpoint.pt.tmp"
        torch.save({"model": net.state_dict(), "optim": opt.state_dict(), "step": step,
                    "best_score": best, "popart": pop.state_dict(),
                    "torch_rng": torch.get_rng_state()}, _ck_tmp)
        os.replace(_ck_tmp, run_dir / "latest_checkpoint.pt")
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
















