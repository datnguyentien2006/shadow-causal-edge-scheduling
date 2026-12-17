"""Gymnasium environment over the Python backfill twin (Phase 3.5).

Modes:
  discrete_meta     - action = Discrete(6) over {newfirst, rl_25, rl_50, rl_75, fifo, drr},
                      held for a macro-tick of K micro-ticks (default K=10 => 1.0 s)
  continuous_rate   - action = Box[0,1], backfill quota fraction R(t) per micro-tick
  param_edge        - action = Box[0,1] shape (3,) = (r_b, beta_occ, beta_age) for
                      ParamEdgePolicy (per-edge proportional BACK allocation, see
                      backfill_twin.ParamEdgePolicy), held for the macro
                      (default pack: macro_k=5).  Uses the continuous obs layout.

Observation (locked Phase-4 blind-center frame, mirroring Java
CausalTelemetry via ml/env/obs_spec.py exactly): 22 features (discrete) or
19 (continuous, prev-action one-hot replaced by the prev_R scalar).  The
first 18 base features are frame-stacked with W=3 (initial base frame
repeated at reset) and the previous-action encoding (4-dim one-hot
discrete / 1-dim prev_R continuous) is appended unstacked, giving obs
dims 18*3+4=58 (discrete) / 18*3+1=55 (continuous) for the default stack,
Box(-10, 10).  For param_edge the single appended scalar is prev_r_b --
the first action component (r_b) of the previously executed macro action
(0.0 at reset) -- replacing prev_R; frame_dim is 19 as in continuous
mode and the stacked obs is 55 dims at W=3.  Base features [15..17] are
TOTAL buffer-occupancy stats ((Qn+Qb)/cap) over observed-up shadow edges
(0 when the buffer capacity is infinite).  All features are over
center-observed (shadow) state and center ledgers only; in imperfect
mode the env is blind to live queue
mutations on edges whose reports have not synced.  No hidden parameters
(load factor, seeds, future trace, effective capacity) are observable.

Reward v2.4 (locked potential-based Delta-Phi macro cost + alarms):
with Phi_t the SLA_v3 potential from CUMULATIVE simulator counters at
macro end t (reward-side only, never observation features; identical
formulas on kernel and Python paths):

  Phi_t = w_new*(newMeanCum/0.5 + newP95Cum/2.0 + 25.0*missCum)
        + w_back*(backMeanCum/30.0 + backP95Cum/60.0 + drainMeanCum/30.0)
        + drop_coef*plrCum + 50.0*(1 - backDeliveredCum)
  c_t = (Phi_t - Phi_{t-1})
      + online_drop_coef * (plrOnlineCum_t - plrOnlineCum_{t-1})
      + occ_coef * mean_up(max(0, occ_i - 0.85))
      + queue_weight*0.002*(sumObsQn+sumObsQb)/Cnom
      + w_sw*switch_indicator
  reward = -c_t

Cumulative means use cumulative delay sums / delivered counts; P95s use
the existing 12k reservoirs (sorted index floor(0.95*(held-1)+0.5), 0 if
none); missCum = cumulative fresh-miss rate (delay>1.0s share of
delivered new); drainMeanCum = mean of completed drain durations so
far; plrCum = cumulative drops/generated; backDeliveredCum =
delivBackCum/genBackCum (1.0 if none generated); plrOnlineCum =
cumulative ONLINE (finite-buffer sendup) drops/generated, its per-macro
delta telescoping to the final online PLR.  occ_i is the observed-up
TOTAL shadow occupancy ((shadowNewCount+shadowBackCount)/bufferCap;
term is 0 when the buffer capacity is infinite) — forensic rationale:
online sendup drops occur with Qn~cap while Qb/cap~0.02, so backfill-only
occupancy is blind to the saturation variable.  Phi_{-1}=0 and plrOnlineCum_{-1}=0
at reset.  Undiscounted return telescopes to -(Phi_T) - online_coef *
plrOnlineCum_T minus shaping/switch terms, i.e. approx
-SLA_v3 - online_drop_coef*onlinePLR by construction (exact except
reservoir-P95 approximation and the shaping terms).  Profiles scale
w_new/w_back only.  Defaults: drop_coef=150.0 (Phi PLR coefficient),
online_drop_coef=100.0, occ_coef=5.0 (Spearman-tuned, see spearman_a3), queue_weight=1.0 (scales only
the 0.002 shaping term), w_sw=0.05.  Step info carries phi_prev/phi_now,
online_drop_term, occ_excess_term and plr_online_cum plus the earlier
diagnostics on both engine paths.
dropsThisMacro/generatedThisMacro are simulator-truth counter diffs over
the macro (finite-buffer sendup drops + TTL expiries; generated =
sendups) — reward-side only, never observation features (observations
remain blind/causal).  Deprecated w_drop/drop_penalty_coef/drop_penalty
kwargs are accepted for compat but IGNORED.  alpha_n/alpha_b are retained
for backward compatibility but do not enter the cost.  switch_indicator
= 1 only when the discrete macro action differs from the previously
chosen macro action (0 on the first step after reset and always 0 in
continuous and param_edge modes).  Engine path (numba step kernel vs Python fallback)
is exposed as env.engine_path and in step info["engine_path"].  When
the step kernel is active, obs aggregation (obs_spec formulas) and
the reward-v2.3 cost are computed inside the njit kernel from kernel
arrays (_obs_reward_nb via TwinSim._kernel_obs_reward) and returned
as the flat stacked float32 obs + scalar reward; the Python fallback
path is bitwise-identical on the spot-checked episodes.  Kernel env
steps use light sync (scalars only), so sim._shadow / tick lists /
recent_deliveries materialize on the next full _kernel_sync() or
run_to_end finish rather than after every env step.

Canonical mode (episode_dir / split_dir) replays one generated episode
(TwinSim loads capacity.csv when present, else constant 120 tokens/tick).
Sampler mode (use_sampler=True) builds each reset episode in memory from
data/raw_train_cache (see ml/data/prepare_traces.py v35 generation): N in
{4,8,16,32}, rotation 0..15, a random chronological window in the Train
segment, rho_target ~ U(0.45, 1.15) per-episode scaling from the window mean
(deterministic largest-remainder rounding preserving the scaled total, then
the Phase-3 base/remainder tick spread preserving each minute), Irish
train-pool outages (65% independent per-edge session starts / 35% correlated
regional groups of 4 edges sharing the session start), and DC supply (75%
faulty raw-u / 25% steady u_cap-clipped-u from the train DC pool, where
u is the overloaded-host fraction (util>=90%) and u_cap=(0.90-0.80)/beta).
Previous-action features carry the last macro action actually chosen
(discrete) / prev R (continuous) / prev_r_b, the first action component
(param_edge); with prev_action_mode="fallback" the
discrete feature instead uses the Java SchedulerEntity outcome-based
fallback from the last tick (code 0 at reset when nothing granted yet).

Control plane (Phase 4): canonical mode defaults to IDEAL / infinite
buffer / no TTL / no coupled stall (legacy parity) unless the
control_plane_* / telemetry_* / grant_* / switch_* / edge_buffer_capacity /
packet_ttl_s / coupled_stall kwargs are set.  Sampler mode with the
default (control_plane_mode=None) samples per reset after all legacy
draws: 50% ideal (all knobs off) and 50% imperfect (delay {1,3,5} ticks
weighted 0.5/0.3/0.2, loss U{0..5}%, grant delay {0,1,3}, switch lag
{0,1,2} ticks x {0,25,50}%, buffer {0,2000,10000}, TTL {0,30,120} s,
coupled stall 50%); the sampled values are reported in reset info.
"""
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

try:
    from backfill_twin import (DT, TOKENS, C_CAPACITY, TwinSim, make_policy,
                               ContinuousRatePolicy, ParamEdgePolicy, LaggyRouterPolicy,
                               expand_timestamps, K_EMIT, K_SENDUP, K_LINK,
                               K_GRANT, K_NORTH, K_ARRIVE, K_TICK)
    from obs_spec import build_dc_context_from_sim, extract_frame_from_views
except ImportError:  # package-style import (ml.env.gym_env)
    from .backfill_twin import (DT, TOKENS, C_CAPACITY, TwinSim, make_policy,
                                ContinuousRatePolicy, ParamEdgePolicy, LaggyRouterPolicy,
                                expand_timestamps, K_EMIT, K_SENDUP, K_LINK,
                                K_GRANT, K_NORTH, K_ARRIVE, K_TICK)
    from .obs_spec import build_dc_context_from_sim, extract_frame_from_views

PROFILES = {
    "balanced": {"w_new": 1.0, "w_back": 1.0},
    "fresh": {"w_new": 2.0, "w_back": 0.5},
    "fresh_priority": {"w_new": 2.0, "w_back": 0.5},
    "backfill": {"w_new": 0.5, "w_back": 2.0},
    "backfill_priority": {"w_new": 0.5, "w_back": 2.0},
}
DISCRETE_ACTIONS = ["newfirst", "rl_25", "rl_50", "rl_75", "fifo", "drr"]
# Prev-action obs encoding (4 codes, dims unchanged): fifo->0, drr->1 (rr family),
# rl_*->2 (ratelimit family), newfirst->3.
PREV_ACTION_CODE_BY_NAME = {"fifo": 0, "drr": 1, "rl_25": 2, "rl_50": 2, "rl_75": 2, "newfirst": 3}
FRAME_DIM_DISCRETE = 22
FRAME_DIM_CONTINUOUS = 19
BASE_DIM = 18  # stacked base features; prev-action encoding appended unstacked
DEFAULT_STACK = 3
EPISODE_S = 655.0
WINDOW_MINUTES = 605
WARMUP_TICKS = 500
TOTAL_TICKS = 6550
DC_SAMPLE_TICKS = 3000  # 300 s PlanetLab samples at dt=0.1 s (see prepare_traces.py)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SAMPLER_CACHE = ROOT / "data" / "raw_train_cache"


def _macro_mean_p95(delays):
    """(mean, P95) over one macro's delivered delays; (0, 0) if none.

    P95 index rule: floor(0.95*(n-1)+0.5) on sorted delays (reward v2.1).
    """
    if not delays:
        return 0.0, 0.0
    s = sorted(float(d) for d in delays)
    return float(sum(s) / len(s)), float(s[int(math.floor(0.95 * (len(s) - 1) + 0.5))])


def _phi_potential_from_sim(sim, w_new, w_back, drop_coef, dropped_total):
    """Cumulative SLA_v3 potential Phi_t from simulator counters (reward v2.3).

    Identical formula to the kernel _obs_reward_nb: cumulative means from
    reg delay sums, reservoir P95s (index floor(0.95*(held-1)+0.5) on sorted
    samples), cumulative fresh-miss rate, cumulative drain mean, cumulative
    PLR, cumulative back-delivered ratio (1.0 if no back generated)."""
    r = sim.reg
    dn = int(r["deliv_new"]); db = int(r["deliv_back"])

    def _p95cum(is_new):
        samples, held = sim._reservoirs[is_new]
        if held == 0:
            return 0.0
        s = sorted(samples[:held])
        return float(s[int(math.floor(0.95 * (held - 1) + 0.5))])

    new_mean = float(r["sum_new"]) / max(1, dn)
    back_mean = float(r["sum_back"]) / max(1, db)
    miss_rate = int(r.get("fresh_miss_new", 0)) / max(1, dn)
    drains = r["drain_durations"]
    drain_mean = sum(drains) / len(drains) if drains else 0.0
    gen_tot = int(r["gen_new"]) + int(r["gen_back"])
    plr = dropped_total / max(1, gen_tot)
    gb = int(r["gen_back"])
    back_deliv = 1.0 if gb == 0 else int(r["deliv_back"]) / max(1, gb)
    return (w_new * (new_mean / 0.5 + _p95cum(True) / 2.0 + 25.0 * miss_rate)
            + w_back * (back_mean / 30.0 + _p95cum(False) / 60.0 + drain_mean / 30.0)
            + float(drop_coef) * plr + 50.0 * (1.0 - back_deliv))


def _clamp(v, lo, hi):
    return float(max(lo, min(hi, v)))


def extract_obs(sim, now, continuous=False, prev_action=None, prev_R=None):
    """Locked Phase-4 frame from obs_spec (19 discrete / 16 continuous features).

    prev_action=None asks obs_spec.build_dc_context_from_sim for the Java
    outcome-based fallback from the last completed tick; an explicit int is
    used verbatim (the env passes the last macro action actually chosen).
    """
    tokens_now = sim.tokens_for_tick(int(sim.tick_counter)) if hasattr(sim, "tokens_for_tick") else TOKENS
    dc = build_dc_context_from_sim(sim, tokens_now=tokens_now, prev_action=prev_action, prev_R=prev_R)
    return extract_frame_from_views(sim.views, float(now), int(tokens_now), dc,
                                    capacity_c=float(C_CAPACITY), dt=float(DT),
                                    continuous=bool(continuous), prev_R=prev_R)


# ------------------------------------------------------------------ sampler helpers
_SAMPLER_CACHE = {}


def _load_sampler_cache(cache_dir):
    cache_dir = Path(cache_dir)
    key = str(cache_dir.resolve())
    if key in _SAMPLER_CACHE:
        return _SAMPLER_CACHE[key]
    meta_path = cache_dir / "sampler_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"sampler cache not found: {meta_path} (run ml/data/prepare_traces.py --v35-only)")
    meta = json.loads(meta_path.read_text())
    counts = {}
    for n_str, fname in meta.get("counts_files", {}).items():
        n = int(n_str)
        with np.load(cache_dir / fname) as z:
            per_rot = {}
            for r in range(16):
                for cand in (f"rot{r}", str(r), f"rotation{r}", f"rotation_{r}"):
                    if cand in z.files:
                        per_rot[r] = np.array(z[cand])
                        break
                else:
                    raise KeyError(f"rotation {r} missing in {fname} (keys={z.files})")
            counts[n] = per_rot
    sess_name = meta.get("irish_sessions_file", "irish_train_sessions.json")
    sess_doc = json.loads((cache_dir / sess_name).read_text())
    sessions_raw = sess_doc["sessions"] if isinstance(sess_doc, dict) else sess_doc
    sessions = [(float(s["duration_s"]), [(float(a), float(b)) for a, b in s["intervals_s"]])
                for s in sessions_raw]
    if not sessions:
        raise ValueError("sampler cache has no Irish train sessions")
    dc_meta = json.loads((cache_dir / meta.get("dc_meta_file", "dc_meta.json")).read_text())
    with np.load(cache_dir / meta.get("dc_cache_file", "dc_cache.npz")) as z:
        train_u = np.array(z["train_u"], dtype=np.float64)
    cache = {
        "meta": meta,
        "counts": counts,
        "sessions": sessions,
        "train_u": train_u,
        "beta": float(dc_meta["beta"]),
        "median_u_train": float(dc_meta["median_u_train"]),
        "u_cap": float(dc_meta.get("u_cap", 0.10 / float(dc_meta["beta"]))),
        "dc_meta": dc_meta,
    }
    _SAMPLER_CACHE[key] = cache
    return cache


def _scaled_minute_counts(raw_window, rho_target):
    """Deterministic (largest-remainder, sum-preserving) scaling to rho_target.

    raw_window: int array [605, N] raw per-minute counts.  The scale is
    rho_target*C / (window mean total per minute) -- one traffic minute is
    replayed over 10 ticks = 1 sim second (60x compression, as in Phase 3),
    so the scaled mean total per traffic minute is rho_target*C units; the scaled total is
    round-half-up(raw_total * scale) and integer minute counts sum to it
    exactly (floors plus the largest fractional remainders, ties broken by
    flattened (minute, edge) index order via a stable argsort).
    """
    raw = np.asarray(raw_window, dtype=np.float64)
    raw_total = float(raw.sum())
    if raw_total <= 0:
        raise ValueError("sampler window has zero raw arrivals; cannot scale")
    mean_per_min = raw_total / raw.shape[0]
    scale = float(rho_target) * float(C_CAPACITY) / mean_per_min  # per traffic-minute (=1 sim s)
    scaled = raw * scale
    total_target = int(math.floor(raw_total * scale + 0.5))
    floors = np.floor(scaled).astype(np.int64)
    remainder = total_target - int(floors.sum())
    if remainder > 0:
        order = np.argsort(-(scaled - floors).ravel(), kind="stable")
        flat = floors.ravel()
        flat[order[:remainder]] += 1
    elif remainder < 0:  # defensive; floors.sum() <= total_target by construction
        order = np.argsort((scaled - floors).ravel(), kind="stable")
        flat = floors.ravel()
        flat[order[:-remainder]] -= 1
    return floors


def _timestamps_from_minute_counts(scaled):
    """Phase-3 tick spread: minute count over 10 ticks (base/remainder), warmup zero.

    Vectorized tick-count construction + backfill_twin.expand_timestamps
    (numba when available); per-unit float formula is unchanged
    (t0 = tick*DT, step = DT/cnt, t = t0 + j*step), so timestamps are
    identical to the legacy per-unit loop.
    """
    scaled = np.asarray(scaled, dtype=np.int64)
    minutes, n = scaled.shape
    base = scaled // 10
    rem = scaled % 10
    per_tick = base[:, None, :] + (np.arange(10)[None, :, None] < rem[:, None, :])
    tick_counts = per_tick.reshape(minutes * 10, n)  # tick 500 + index
    cohorts = []
    for e in range(n):
        nz = np.flatnonzero(tick_counts[:, e] > 0)
        cohorts.append(list(zip((nz + WARMUP_TICKS).tolist(),
                                tick_counts[nz, e].astype(np.int64).tolist())))
    return expand_timestamps(cohorts)


def _fill_sessions(sessions, start_idx, limit=EPISODE_S):
    ivs = []
    off = 0.0
    i = int(start_idx) % len(sessions)
    while off < limit:
        dur, s_ivs = sessions[i]
        for a, b in s_ivs:
            A, B = off + float(a), off + float(b)
            if A >= limit:
                break
            if B > A:
                ivs.append((A, min(B, float(limit))))
        off += float(dur)
        i = (i + 1) % len(sessions)
    return [(a, b) for a, b in ivs if b > a]


class BackfillSchedulingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, episode_dir=None, split_dir=None, episode_index=0,
                 mode="discrete_meta", macro_k=10, profile="balanced",
                 alpha_n=1.0, alpha_b=1.0, w_sw=0.05, switch_penalty=None,
                 seed=0, stack_size=DEFAULT_STACK,
                 use_sampler=False, sampler_cache_dir=None, sampler=False,
                 prev_action_mode="explicit",
                 control_plane_mode=None, telemetry_delay_ticks=0,
                 telemetry_loss_pct=0, grant_delay_ticks=0,
                 switch_lag_ticks=0, switch_lag_pct=0,
                 edge_buffer_capacity=0, packet_ttl_s=0.0,
                 coupled_stall=False, drop_coef=150.0, queue_weight=1.0,
                 occ_coef=5.0, online_drop_coef=100.0, imperfect_prob=0.5,
                 w_drop=1.0, drop_penalty_coef=None, ablation=None,
                 **_deprecated):
        # Deprecated Phase-3 reward kwargs (sla_new_s, sla_back_s,
        # starvation_weight, backlog_weight, ...) are accepted and ignored.
        # Phase-4 control-plane kwargs pass through to TwinSim.  With
        # control_plane_mode=None (default): canonical episodes run IDEAL
        # with infinite buffers / no TTL / no stall (legacy parity), while
        # sampler resets sample the control plane per reset (50% ideal,
        # 50% imperfect with small-set delay/loss/buffer/TTL draws; see
        # _sample_episode).  An explicit "ideal"/"imperfect" is honoured
        # in both modes.  Ideal mode bypasses telemetry delay/loss/
        # staleness for the shadow; physical kwargs (grant delay, switch
        # lag, buffer, TTL, coupled stall) apply whenever they are set.
        super().__init__()
        if sampler:
            use_sampler = True
        mode_alias = {"discrete": "discrete_meta", "continuous": "continuous_rate"}
        mode = mode_alias.get(mode, mode)
        assert mode in ("discrete_meta", "continuous_rate", "param_edge"), mode
        assert profile in PROFILES, profile
        assert prev_action_mode in ("explicit", "fallback"), prev_action_mode
        assert ablation in (None, "nohist", "nooutage", "nooccobs"), ablation
        self.mode = mode
        self.macro_k = int(macro_k)
        self.profile = PROFILES[profile]
        self.profile_name = profile
        self.alpha_n = float(alpha_n)
        self.alpha_b = float(alpha_b)
        self.w_sw = float(switch_penalty) if switch_penalty is not None else float(w_sw)
        self._seed_default = int(seed)
        self._stack_size = int(stack_size)
        assert self._stack_size >= 1
        self._stack_arr = np.zeros((self._stack_size, BASE_DIM), dtype=np.float32)
        self.use_sampler = bool(use_sampler)
        self.sampler_cache_dir = Path(sampler_cache_dir) if sampler_cache_dir else DEFAULT_SAMPLER_CACHE
        self.prev_action_mode = prev_action_mode
        # param_edge shares the continuous obs layout (frame_dim 16, obs 46
        # at W=3); its single prev scalar is prev_r_b (first action comp.),
        # carried in _prev_R for the shared continuous obs/kernel paths.
        self._param_edge = (mode == "param_edge")
        self._continuous = self._param_edge or (mode == "continuous_rate")
        frame_dim = FRAME_DIM_CONTINUOUS if self._continuous else FRAME_DIM_DISCRETE
        self.frame_dim = frame_dim
        self._prev_enc_dim = 1 if self._continuous else 4
        self.obs_dim = BASE_DIM * self._stack_size + self._prev_enc_dim
        self.control_plane_mode = control_plane_mode
        self._canonical_sim_kwargs = {
            "control_plane_mode": "ideal" if control_plane_mode is None else control_plane_mode,
            "telemetry_delay_ticks": int(telemetry_delay_ticks),
            "telemetry_loss_pct": int(telemetry_loss_pct),
            "grant_delay_ticks": int(grant_delay_ticks),
            "switch_lag_ticks": int(switch_lag_ticks),
            "switch_lag_pct": int(switch_lag_pct),
            "edge_buffer_capacity": int(edge_buffer_capacity),
            "packet_ttl_s": float(packet_ttl_s),
            "coupled_stall": bool(coupled_stall),
        }
        # Reward v2 coefficients (deprecated w_drop/drop_penalty_coef/drop_penalty
        # kwargs are accepted for compat but IGNORED; see reward docstring).
        self.drop_coef = float(drop_coef)
        self.queue_weight = float(queue_weight)
        self.occ_coef = float(occ_coef)
        self.online_drop_coef = float(online_drop_coef)
        self._plr_online_prev = 0.0
        self.imperfect_prob = float(imperfect_prob)  # sampler imperfect-episode probability (duel: 0.75)
        self.w_drop = float(drop_penalty_coef) if drop_penalty_coef is not None else float(w_drop)
        self.engine_path = "python"
        self.ablation = ablation
        self._router = None
        self._cur_prev_enc = np.zeros(self._prev_enc_dim, dtype=np.float32)
        if not self._continuous:
            self._cur_prev_enc[0] = 1.0  # reset code 0 (fifo/idle), matches frame
        obs_dim = self.obs_dim
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(obs_dim,), dtype=np.float32)
        if self._param_edge:
            self.action_space = spaces.Box(low=0.0, high=1.0, shape=(3,), dtype=np.float32)
        elif self._continuous:
            self.action_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        else:
            self.action_space = spaces.Discrete(len(DISCRETE_ACTIONS))
        self._max_macro_steps = int(np.ceil(TOTAL_TICKS / self.macro_k))
        self.sim = None
        self.policies = {}
        self._cont_policy = ContinuousRatePolicy(0.5)
        self._param_edge_policy = ParamEdgePolicy(0.5, 0.0, 0.0)
        self._prev_param_edge = (0.0, 0.0, 0.0)  # last executed (r_b, beta_occ, beta_age)
        self._prev_chosen = None        # last macro action actually chosen (discrete)
        self._prev_feature_action = 0   # code 0 (idle/fifo) at reset
        self._phi_prev = 0.0  # Phi_{-1} = 0 at reset (reward v2.3)
        self._plr_online_prev = 0.0  # online-PLR at previous macro end (v2.4)
        self._prev_R = 0.0
        self._macro_step = 0
        self._last_sampler_info = {}
        self.n_edges = None
        if self.use_sampler:
            self._episodes = []
        else:
            if split_dir is not None:
                self._episodes = sorted(str(p) for p in Path(split_dir).glob("ep*") if p.is_dir())
                if not self._episodes:
                    self._episodes = sorted(str(p) for p in Path(split_dir).glob("c*_ep*") if p.is_dir())
                assert self._episodes, f"no episodes in {split_dir}"
            else:
                assert episode_dir is not None, "episode_dir/split_dir required unless use_sampler=True"
                self._episodes = [str(episode_dir)]
            self.episode_index = int(episode_index)
            meta = json.loads((Path(self._episodes[self.episode_index % len(self._episodes)]) / "meta.json").read_text())
            self.n_edges = int(meta["num_edges"])

    # -- internal event draining (stop just before the next tick) --
    def _advance_to_tick_boundary(self):
        import heapq as _hq
        sim = self.sim
        while sim.heap:
            t, _, kind, _ = sim.heap[0]
            if kind == K_TICK or t > EPISODE_S + 1e-9:
                break
            tt, _, kk, payload = _hq.heappop(sim.heap)
            sim.now = tt
            if kk == K_EMIT:
                sim._on_emit(payload[0], payload[1])
            elif kk == K_SENDUP:
                sim._on_sendup(payload, tt)
            elif kk == K_LINK:
                sim._on_link(payload[0], payload[1], tt)
            elif kk == K_GRANT:
                sim._on_grant(payload[0], payload[1], tt)
            elif kk == K_NORTH:
                sim._north_update(payload, tt)
            elif kk == K_ARRIVE:
                sim._on_arrive(payload, tt)
            elif kk == K_TICK:
                _hq.heappush(sim.heap, (tt, sim.seq + 1, kk, payload)); sim.seq += 1
                break

    def _obs_now(self):
        if self._continuous:
            return extract_obs(self.sim, self.sim.now, continuous=True, prev_R=self._prev_R)
        pa = None if self.prev_action_mode == "fallback" else self._prev_feature_action
        return extract_obs(self.sim, self.sim.now, continuous=False, prev_action=pa)

    def _apply_ablation_mask(self, obs):
        """Ablation masking of the RETURNED obs only (physics/reward untouched).

        nohist: zero all but the last stacked base frame; nooutage: zero base
        features [8,9,10] (fracDownDetected/fracReconnected5s/meanDownElapsed_60,
        obs_spec FEATURE_NAMES order) in every frame; nooccobs: zero base
        features [15,16,17] (buffer-occupancy) in every frame.  Prev-action
        encoding and unmasked channels are untouched; dtype/shape preserved.
        """
        if self.ablation is None:
            return obs
        out = np.array(obs, copy=True)
        _W = int(self._stack_size)
        if self.ablation == "nohist":
            if _W > 1:
                out[:( _W - 1) * BASE_DIM] = 0.0
        elif self.ablation == "nooutage":
            for _f in range(_W):
                out[_f * BASE_DIM + 8:_f * BASE_DIM + 11] = 0.0
        elif self.ablation == "nooccobs":
            for _f in range(_W):
                out[_f * BASE_DIM + 15:_f * BASE_DIM + 18] = 0.0
        return out

    def _stacked_obs(self, frame=None):
        if frame is not None:
            frame = np.asarray(frame, dtype=np.float32)
            if self._stack_size > 1:
                self._stack_arr[:-1] = self._stack_arr[1:].copy()
            self._stack_arr[-1] = frame[:BASE_DIM]
            self._cur_prev_enc = frame[BASE_DIM:].astype(np.float32)
        obs = np.concatenate([self._stack_arr.reshape(-1),
                                np.asarray(self._cur_prev_enc, dtype=np.float32)]).astype(np.float32)
        assert obs.shape == self.observation_space.shape, (obs.shape, self.observation_space.shape)
        return obs

    def _reset_common(self, seed_value):
        self.policies = {k: make_policy(k) for k in DISCRETE_ACTIONS}
        self._prev_chosen = None
        self._prev_feature_action = 0
        self._phi_prev = 0.0
        self._plr_online_prev = 0.0
        self._prev_R = 0.0
        self._prev_param_edge = (0.0, 0.0, 0.0)
        self._macro_step = 0
        self._router = None
        self.sim.recent_deliveries.clear()
        _kernel_started = False
        if hasattr(self.sim, "_kernel_begin"):
            _kernel_started = bool(self.sim._kernel_begin())
        self.engine_path = getattr(self.sim, "engine_path", "python")
        frame0 = None
        if _kernel_started:
            self.sim._kernel_step_macro(None, 0)
            self.engine_path = getattr(self.sim, "engine_path", self.engine_path)
            if getattr(self.sim, "_kernel_active", False):
                _pc0 = -1 if (not self._continuous and self.prev_action_mode == "fallback") else int(self._prev_feature_action)
                frame0 = self.sim._kernel_obs_reward(
                    continuous=self._continuous, prev_code=_pc0, prev_R=0.0,
                    stack_arr=self._stack_arr, stacked=False)[0]
            else:
                self._advance_to_tick_boundary()
        else:
            self._advance_to_tick_boundary()
        if frame0 is None:
            frame0 = self._obs_now()
        self._stack_arr[:] = np.asarray(frame0[:BASE_DIM], dtype=np.float32)  # initial base frame repeated
        self._cur_prev_enc = frame0[BASE_DIM:].astype(np.float32)
        return self._apply_ablation_mask(self._stacked_obs())

    def _sample_episode(self, rng):
        """One domain-randomised episode from raw_train_cache (fixed RNG draw order)."""
        cache = _load_sampler_cache(self.sampler_cache_dir)
        meta = cache["meta"]
        train_len = int(meta.get("train_segment_minutes", [0, 11310])[1])
        n_choices = [4, 8, 16, 32]
        n_edges = int(n_choices[int(rng.integers(0, len(n_choices)))])
        rotation = int(rng.integers(0, 16))
        start_minute = int(rng.integers(0, train_len - WINDOW_MINUTES + 1))
        rho_target = float(rng.uniform(0.45, 1.15))
        raw_window = np.asarray(cache["counts"][n_edges][rotation][start_minute:start_minute + WINDOW_MINUTES])
        if raw_window.shape[0] != WINDOW_MINUTES:
            raise ValueError(f"sampler window shape {raw_window.shape}, expected ({WINDOW_MINUTES}, {n_edges})")
        scaled = _scaled_minute_counts(raw_window, rho_target)
        timestamps = _timestamps_from_minute_counts(scaled)
        sessions = cache["sessions"]
        independent = bool(rng.random() < 0.65)
        if independent:
            starts = [int(rng.integers(0, len(sessions))) for _ in range(n_edges)]
        else:
            starts = []
            group_start = {}
            for e in range(n_edges):
                g = e // 4  # regional groups of 4 edges share session + offset
                if g not in group_start:
                    group_start[g] = int(rng.integers(0, len(sessions)))
                starts.append(group_start[g])
        outages = [_fill_sessions(sessions, s) for s in starts]
        train_u = cache["train_u"]
        dc_faulty = bool(rng.random() < 0.75)
        day_idx = int(rng.integers(0, train_u.shape[0]))
        u_start = int(rng.integers(0, train_u.shape[1]))
        sample_idx = (u_start + np.arange(TOTAL_TICKS) // DC_SAMPLE_TICKS) % train_u.shape[1]
        u = train_u[day_idx, sample_idx].astype(np.float64)
        if not dc_faulty:
            u = np.minimum(u, cache["u_cap"])  # steady clip at u_cap=(0.90-0.80)/beta
        eff = np.floor(np.clip(0.9 - cache["beta"] * u, 0.0, 0.9) * (float(C_CAPACITY) * DT) + 0.5)
        eff_tokens = np.clip(eff, 0, 108).astype(np.int64).tolist()
        build_seed = int(rng.integers(0, 2**31 - 1))
        # Phase-4 control-plane sampling (appended after all legacy draws so
        # the pre-existing sampler RNG stream is unchanged).  Default
        # (control_plane_mode=None): 50% ideal (all physical knobs off,
        # legacy) / 50% imperfect from small documented sets:
        # delay {1,3,5} w=(0.5,0.3,0.2), loss U{0..5}%, grant delay {0,1,3},
        # switch lag ticks {0,1,2} x pct {0,25,50}, buffer {0,2000,10000},
        # TTL {0,30,120} s, coupled stall 50%.  An explicit env
        # control_plane_mode honours the constructor kwargs instead.
        if self.control_plane_mode is None:
            imperfect = bool(rng.random() < self.imperfect_prob)
            if imperfect:
                sim_kwargs = {
                    "control_plane_mode": "imperfect",
                    "telemetry_delay_ticks": int(rng.choice([1, 3, 5], p=[0.5, 0.3, 0.2])),
                    "telemetry_loss_pct": int(rng.integers(0, 6)),
                    "grant_delay_ticks": int(rng.choice([0, 1, 3])),
                    "switch_lag_ticks": int(rng.choice([0, 1, 2])),  # Java validates switchLagTicks <= 2
                    "switch_lag_pct": int(rng.choice([0, 25, 50])),
                    "edge_buffer_capacity": int(rng.choice([0, 2000, 10000])),
                    "packet_ttl_s": float(rng.choice([0.0, 30.0, 120.0])),
                    "coupled_stall": bool(rng.random() < 0.5),
                }
            else:
                sim_kwargs = {
                    "control_plane_mode": "ideal",
                    "telemetry_delay_ticks": 0, "telemetry_loss_pct": 0,
                    "grant_delay_ticks": 0, "switch_lag_ticks": 0,
                    "switch_lag_pct": 0, "edge_buffer_capacity": 0,
                    "packet_ttl_s": 0.0, "coupled_stall": False,
                }
        else:
            sim_kwargs = dict(self._canonical_sim_kwargs)
        sim = TwinSim.from_arrays(timestamps, outages, eff_tokens, n_edges, seed=build_seed, **sim_kwargs)
        info = {
            "sampler_N": int(n_edges),
            "sampler_rotation": int(rotation),
            "sampler_window_start_minute": int(start_minute),
            "sampler_rho_target": float(rho_target),
            "sampler_outage_mode": "independent" if independent else "correlated",
            "sampler_dc_mode": "faulty" if dc_faulty else "steady",
            "sampler_dc_day": int(day_idx),
            "sampler_u_start_sample": int(u_start),
            "sampler_control_plane_mode": sim_kwargs["control_plane_mode"],
            "sampler_telemetry_delay_ticks": int(sim_kwargs["telemetry_delay_ticks"]),
            "sampler_telemetry_loss_pct": int(sim_kwargs["telemetry_loss_pct"]),
            "sampler_grant_delay_ticks": int(sim_kwargs["grant_delay_ticks"]),
            "sampler_switch_lag_ticks": int(sim_kwargs["switch_lag_ticks"]),
            "sampler_switch_lag_pct": int(sim_kwargs["switch_lag_pct"]),
            "sampler_edge_buffer_capacity": int(sim_kwargs["edge_buffer_capacity"]),
            "sampler_packet_ttl_s": float(sim_kwargs["packet_ttl_s"]),
            "sampler_coupled_stall": bool(sim_kwargs["coupled_stall"]),
        }
        return sim, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed if seed is not None else self._seed_default)
        s = int(seed) if seed is not None else self._seed_default
        if self.use_sampler:
            self.sim, self._last_sampler_info = self._sample_episode(self.np_random)
            self.n_edges = int(self.sim.n)
            obs = self._reset_common(s)
            return obs, dict(self._last_sampler_info)
        if options is not None and "episode_index" in options:
            ep = self._episodes[int(options["episode_index"]) % len(self._episodes)]
        elif len(self._episodes) == 1:
            ep = self._episodes[self.episode_index % len(self._episodes)]
        elif seed is not None:
            ep = self._episodes[abs(s) % len(self._episodes)]
        else:
            ep = self._episodes[self.episode_index % len(self._episodes)]
        self.sim = TwinSim(ep, seed=s, **self._canonical_sim_kwargs)
        self.n_edges = int(self.sim.n)
        self._last_sampler_info = {}
        obs = self._reset_common(s)
        return obs, {}

    def step(self, action):
        sim = self.sim
        assert sim is not None, "call reset() first"
        sim.recent_deliveries.clear()
        switch_indicator = 0
        chosen_r = None
        dropped_start = (int(getattr(sim, "dropped_new", 0)) + int(getattr(sim, "dropped_back", 0))
                         + int(getattr(sim, "dropped_ttl_new", 0)) + int(getattr(sim, "dropped_ttl_back", 0)))
        tokens_start_idx = len(getattr(sim, "tick_tokens", []) or [])
        gen_start = int(sim.reg.get("gen_new", 0) + sim.reg.get("gen_back", 0)) if hasattr(sim, "reg") else 0
        if self._param_edge:
            _arr = np.asarray(action, dtype=np.float32).reshape(-1)
            if _arr.shape[0] != 3:
                raise ValueError(f"param_edge action must have shape (3,), got {_arr.shape}")
            _rb = _clamp(float(_arr[0]), 0.0, 1.0)
            _bo = _clamp(float(_arr[1]), 0.0, 1.0)
            _ba = _clamp(float(_arr[2]), 0.0, 1.0)
            self._param_edge_policy.rb = _rb
            self._param_edge_policy.beta_occ = _bo
            self._param_edge_policy.beta_age = _ba
            chosen_r = _rb  # prev_r_b: first action component (see obs doc)
            self._prev_param_edge = (_rb, _bo, _ba)
            policy = self._param_edge_policy
            self._router = None
        elif self._continuous:
            frac = _clamp(float(np.asarray(action, dtype=np.float32).reshape(-1)[0]), 0.0, 1.0)
            sim.ctx["r_frac"] = frac
            chosen_r = frac
            policy = self._cont_policy
            self._router = None
        else:
            a = int(action)
            if not (0 <= a < len(DISCRETE_ACTIONS)):
                raise ValueError(f"discrete action out of range: {a}")
            chosen_policy = self.policies[DISCRETE_ACTIONS[a]]
            if self._prev_chosen is not None and a != self._prev_chosen:
                switch_indicator = 1
                # Switch event at the current tick: lagging edges (per the
                # sim switch-lag schedule) keep the previous underlying
                # policy for switch_lag_ticks micro-ticks via a router.
                router = LaggyRouterPolicy(policies_by_edge={e: chosen_policy for e in range(sim.n)},
                                           new_policy=chosen_policy)
                policy = sim.switch_policy(router, sim.tick_counter)
                self._router = policy
            elif self._router is not None:
                policy = self._router  # unchanged action: lag may still be running
            else:
                policy = chosen_policy
            self._prev_chosen = a
        _use_kernel_obs = bool(getattr(sim, "_kernel_active", False))
        _kernel_obs_pre = None
        if _use_kernel_obs:
            _ki0 = sim._k_ki
            _kernel_obs_pre = (int(_ki0[26] + _ki0[27] + _ki0[28] + _ki0[29]),
                               int(_ki0[9] + _ki0[10]), int(_ki0[3]), int(_ki0[19]),
                               int(_ki0[10]), int(_ki0[12]))
        _ran_kernel = False
        if getattr(sim, "_kernel_active", False):
            _ran_kernel = bool(sim._kernel_step_macro(policy, self.macro_k, sync=False))
            self.engine_path = getattr(sim, "engine_path", self.engine_path)
        if not _ran_kernel:
            for _ in range(self.macro_k):
                if sim.finished:
                    break
                sim.step_until_next_tick(policy)
            self._advance_to_tick_boundary()
        self._macro_step += 1
        # previous-action features now describe the action just executed
        if self._continuous:
            self._prev_R = float(chosen_r)
        else:
            self._prev_feature_action = int(PREV_ACTION_CODE_BY_NAME[DISCRETE_ACTIONS[int(self._prev_chosen)]])
        if _ran_kernel and _use_kernel_obs:
            _prev_code_k = -1 if (not self._continuous and self.prev_action_mode == "fallback") else int(self._prev_feature_action)
            obs_k, _aux = sim._kernel_obs_reward(
                continuous=self._continuous, prev_code=_prev_code_k,
                prev_R=float(self._prev_R), stack_arr=self._stack_arr, stacked=True,
                w_new=float(self.profile["w_new"]), w_back=float(self.profile["w_back"]),
                w_q=float(self.queue_weight), drop_coef=float(self.drop_coef),
                w_sw=float(self.w_sw), switch_ind=int(switch_indicator),
                starts=_kernel_obs_pre, phi_prev=float(self._phi_prev),
                occ_coef=float(self.occ_coef), online_coef=float(self.online_drop_coef),
                plr_online_prev=float(self._plr_online_prev))
            assert obs_k.shape == self.observation_space.shape, (obs_k.shape, self.observation_space.shape)
            self._cur_prev_enc = obs_k[-self._prev_enc_dim:].astype(np.float32)
            _phi_prev_used = float(self._phi_prev)
            self._phi_prev = float(_aux[26])
            self._plr_online_prev = float(_aux[31])
            _cost_k = float(_aux[13])
            _info_k = {
                "cost": _cost_k,
                "sumQn": int(_aux[0]), "sumQb": int(_aux[1]),
                "maxAgeQn": float(_aux[2]), "maxAgeQb": float(_aux[3]),
                "maxAgeObsUpQn": float(_aux[2]), "maxAgeObsUpQb": float(_aux[3]),
                "switch_indicator": int(switch_indicator),
                "dropped_this_macro": int(_aux[4]),
                "generated_this_macro": int(_aux[5]),
                "tokens_this_macro": int(_aux[6]),
                "queue_term": float(_aux[7]),
                "drop_term": float(_aux[8]),
                "drop_penalty": float(_aux[8]),
                "engine_path": str(getattr(self, "engine_path", "python")),
                "mean_new_delay": float(_aux[11]),
                "mean_back_delay": float(_aux[12]),
                "delivered_new": int(_aux[9]), "delivered_back": int(_aux[10]),
                "fresh_miss_rate": float(_aux[16]),
                "fresh_term": float(_aux[17]),
                "fresh_miss_new": int(_aux[18]),
                "deliveredNewMean": float(_aux[11]),
                "deliveredNewP95": float(_aux[19]),
                "deliveredBackMean": float(_aux[12]),
                "deliveredBackP95": float(_aux[20]),
                "delay_sum_new": float(_aux[22]),
                "delay_sum_back": float(_aux[23]),
                "missed_new": int(_aux[18]),
                "undeliv_back": int(_aux[24]),
                "undelivered_growth": float(_aux[21]),
                "undelivered_term": float(_aux[25]),
                "phi_prev": float(_phi_prev_used),
                "phi_now": float(_aux[26]),
                "online_drop_term": float(_aux[29]),
                "occ_excess_term": float(_aux[30]),
                "plr_online_cum": float(_aux[31]),
                "total_queued": int(_aux[0] + _aux[1]),
            }
            _info_k.update(self._last_sampler_info)
            return self._apply_ablation_mask(obs_k), float(_aux[14]), bool(sim.finished), bool(self._macro_step >= self._max_macro_steps), _info_k
        frame = self._obs_now()  # also syncs shadow housekeeping for this tick
        # Reward v2.1 at macro end: delivered-delay pillars (simulator
        # truth) + drop/growth terms + tiny queue shaping (see docstring).
        now = float(sim.now)
        shadow = getattr(sim, "_shadow", None) or []
        sum_qn = 0
        sum_qb = 0
        max_age_qn = 0.0
        max_age_qb = 0.0
        _buf_cap = int(getattr(sim, "edge_buffer_capacity", 0) or 0)
        _occ_excess_sum = 0.0
        _up_count = 0
        for s in shadow:
            if not s.get("believed_up"):
                continue
            sum_qn += int(s.get("newCount", 0))
            sum_qb += int(s.get("backCount", 0))
            if _buf_cap > 0:
                _occ_i = (int(s.get("newCount", 0)) + int(s.get("backCount", 0))) / _buf_cap  # TOTAL occ
                _up_count += 1
                _ex_i = _occ_i - 0.85
                if _ex_i > 0.0:
                    _occ_excess_sum += _ex_i
            hn = s.get("headNewGen"); hb = s.get("headBackGen")
            if hn is not None:
                max_age_qn = max(max_age_qn, _clamp(now - float(hn), 0.0, 600.0))
            if hb is not None:
                max_age_qb = max(max_age_qb, _clamp(now - float(hb), 0.0, 600.0))
        dropped_end = (int(getattr(sim, "dropped_new", 0)) + int(getattr(sim, "dropped_back", 0))
                       + int(getattr(sim, "dropped_ttl_new", 0)) + int(getattr(sim, "dropped_ttl_back", 0)))
        dropped_this_macro = max(0, dropped_end - dropped_start)
        tokens_this_macro = int(sum((getattr(sim, "tick_tokens", []) or [])[tokens_start_idx:]))
        gen_end = int(sim.reg.get("gen_new", 0) + sim.reg.get("gen_back", 0)) if hasattr(sim, "reg") else 0
        generated_this_macro = max(0, gen_end - gen_start)
        queue_term = float(self.queue_weight) * 0.002 * (sum_qn + sum_qb) / float(C_CAPACITY)  # v2.3 tuning: shaping sum ~1-3 vs SLA~45 (was 0.05: dominated return, Spearman 0.57)
        drop_term = float(self.drop_coef) * (dropped_end / max(1, gen_end))  # Phi plr component (diagnostic)
        # Reward v2.2 volume-weighted terms (simulator-truth
        # recent_deliveries this macro only; see module docstring).
        new_delays = [d for (_, d, isn) in sim.recent_deliveries if isn]
        back_delays = [d for (_, d, isn) in sim.recent_deliveries if not isn]
        mean_n, p95_n = _macro_mean_p95(new_delays)
        mean_b, p95_b = _macro_mean_p95(back_delays)
        delay_sum_new = float(sum(new_delays))
        delay_sum_back = float(sum(back_delays))
        fresh_miss_new = sum(1 for d in new_delays if d > 1.0)
        fresh_miss_rate = fresh_miss_new / max(1, len(new_delays))
        fresh_term = 25.0 * fresh_miss_rate * float(self.profile["w_new"])
        _gb_end = int(sim.reg.get("gen_back", 0)) if hasattr(sim, "reg") else 0
        _db_end = int(sim.reg.get("deliv_back", 0)) if hasattr(sim, "reg") else 0
        undeliv_back = _gb_end - _db_end
        undelivered_frac = undeliv_back / max(1, _gb_end)
        undelivered_term = 50.0 * undelivered_frac / 1310.0
        # Reward v2.4: Delta-Phi + online-drop Delta + occupancy excess + shaping.
        phi_now = _phi_potential_from_sim(sim, float(self.profile["w_new"]),
                                          float(self.profile["w_back"]),
                                          float(self.drop_coef), dropped_end)
        _phi_prev_used = float(self._phi_prev)
        _dropped_online_end = int(getattr(sim, "dropped_new", 0)) + int(getattr(sim, "dropped_back", 0))
        plr_online_now = _dropped_online_end / max(1, gen_end)
        online_drop_term = float(self.online_drop_coef) * (plr_online_now - float(self._plr_online_prev))
        occ_excess_term = float(self.occ_coef) * _occ_excess_sum / max(1, _up_count) if _buf_cap > 0 else 0.0
        cost = (phi_now - self._phi_prev) + float(online_drop_term) + float(occ_excess_term) + float(queue_term) + self.w_sw * switch_indicator
        self._phi_prev = float(phi_now)
        self._plr_online_prev = float(plr_online_now)
        reward = -float(cost)
        terminated = bool(sim.finished)
        truncated = bool(self._macro_step >= self._max_macro_steps)
        obs = self._stacked_obs(frame)
        info = {
            "cost": float(cost),
            "sumQn": int(sum_qn), "sumQb": int(sum_qb),
            "maxAgeQn": float(max_age_qn), "maxAgeQb": float(max_age_qb),
            "maxAgeObsUpQn": float(max_age_qn), "maxAgeObsUpQb": float(max_age_qb),
            "switch_indicator": int(switch_indicator),
            "dropped_this_macro": int(dropped_this_macro),
            "generated_this_macro": int(generated_this_macro),
            "tokens_this_macro": int(tokens_this_macro),
            "queue_term": float(queue_term),
            "drop_term": float(drop_term),
            "drop_penalty": float(drop_term),
            "engine_path": str(getattr(self, "engine_path", "python")),
            "mean_new_delay": float(np.mean(new_delays)) if new_delays else 0.0,
            "mean_back_delay": float(np.mean(back_delays)) if back_delays else 0.0,
            "delivered_new": len(new_delays), "delivered_back": len(back_delays),
            "fresh_miss_rate": float(fresh_miss_rate),
            "fresh_term": float(fresh_term),
            "fresh_miss_new": int(fresh_miss_new),
            "deliveredNewMean": float(mean_n),
            "deliveredNewP95": float(p95_n),
            "deliveredBackMean": float(mean_b),
            "deliveredBackP95": float(p95_b),
            "delay_sum_new": float(delay_sum_new),
            "delay_sum_back": float(delay_sum_back),
            "missed_new": int(fresh_miss_new),
            "undeliv_back": int(undeliv_back),
            "undelivered_growth": float(undelivered_frac),
            "undelivered_term": float(undelivered_term),
            "phi_prev": float(_phi_prev_used),
            "phi_now": float(phi_now),
            "online_drop_term": float(online_drop_term),
            "occ_excess_term": float(occ_excess_term),
            "plr_online_cum": float(plr_online_now),
            "total_queued": int(sum_qn + sum_qb),
        }
        info.update(self._last_sampler_info)
        return self._apply_ablation_mask(obs), float(reward), terminated, truncated, info


# Phase 3.5 name (same class; sampler mode via use_sampler=True)
BackfillSchedulingEnv35 = BackfillSchedulingEnv