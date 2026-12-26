"""Vectorized @njit(parallel=True) edge-scheduling environment (V2).

The ONE engine is `v1_unified_njit.step_batch_unified_njit`: V1's verified
event-driven kernel transplanted verbatim and driven over prange(E) with
per-env contiguous workspace (`unified_batch.UnifiedBatch`). There is no
delegation to a Python engine and no second simulator: parity with V1's
`TwinSim` is exact by construction (same heap order, same float expressions,
same JavaRandom reservoir stream, same telemetry pipe/loss RNG).

Residual action hook (inside the code-8 allocator):
    rb  = clip(0.20 + delta_rb, 0.0, 0.85)
    w_i = w_base_i * exp(delta_n_i) / exp(delta_b_i)
Zero deltas reproduce V1 `ParamEdgePolicy(0.2, 0.0, 0.75)` bit-exactly.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

from unified_batch import (DT, EPS, KF_NOW, KI_FINISHED, KI_TICK, TOKENS, UnifiedBatch)

K_MACRO = 5
C_NOM = 1200.0
DELAY_MAX = 80


class VecEdgeEnv:
    """Parallel E-environment driver on the unified V1-exact njit kernel."""

    def __init__(self, n_envs, n_max=48, ticks=6550):
        self.E = int(n_envs)
        self.n_max = int(n_max)
        self.ticks = int(ticks)
        self.tick = 0
        self.engine_mode = "unified_njit_prange"
        self._ub = None
        self._reset_compat_arrays()

    # ------------------------------------------------------------------ setup
    def _reset_compat_arrays(self):
        E, N, T = self.E, self.n_max, self.ticks
        self.active_n = np.zeros(E, dtype=np.int64)
        self.node_mask = np.zeros((E, N), dtype=np.int64)
        self.b_cap = np.zeros(E, dtype=np.int64)
        self.condB = np.zeros(E, dtype=np.int8)
        # shadow-facing compatibility views (filled from the kernel state)
        self.sh_qn = np.zeros((E, N))
        self.sh_qb = np.zeros((E, N))
        self.sh_hn = np.zeros((E, N))
        self.sh_hb = np.zeros((E, N))
        self.sh_up = np.zeros((E, N), dtype=np.int64)
        self.last_recv = np.zeros((E, N), dtype=np.int64)
        self.sh_seq = np.zeros((E, N), dtype=np.int64)
        self.pend_tick = np.zeros((E, N, 1), dtype=np.int64)
        self.delay_ticks = np.zeros(E, dtype=np.int64)
        self.loss_pct = np.zeros(E, dtype=np.int64)
        self.done_flag = np.zeros(E, dtype=np.int8)
        self._prev_sla = np.zeros(E)

    def reset_from_episode_arrays(self, batch):
        """Configure all slots from a V2 batch dict.

        Required keys: arrivals_new (E,N,T), capacity (E,T), active_n (E),
        b_cap (E).  Optional: outages (E,N,T 1=up/0=down), delay_ticks,
        loss_pct, condB, timestamps (per-env per-edge lists; used verbatim
        when present), outage_intervals (per-env per-edge (a,b) lists).

        Counts are converted to V1 emission timestamps with V1's exact
        expansion (base = tick*DT, step = DT/count, t = base + k*step) and
        new+back arrival counts are merged into the single V1 emission
        stream (V1 decides the class at sendup from link state).
        """
        E, N, T = self.E, self.n_max, self.ticks
        self._reset_compat_arrays()
        specs = []
        for e in range(E):
            n = int(batch["active_n"][e])
            self.active_n[e] = n
            self.node_mask[e, :n] = 1
            self.b_cap[e] = int(batch["b_cap"][e])
            self.delay_ticks[e] = int(batch["delay_ticks"][e]) if "delay_ticks" in batch else 3
            self.loss_pct[e] = int(batch["loss_pct"][e]) if "loss_pct" in batch else 2
            self.condB[e] = int(batch["condB"][e]) if "condB" in batch else 1
            if "timestamps" in batch:
                ts = [np.asarray(x, dtype=np.float64) for x in batch["timestamps"][e]]
            else:
                an = np.asarray(batch["arrivals_new"][e, :n, :T])
                ab = np.asarray(batch["arrivals_back"][e, :n, :T]) if "arrivals_back" in batch else np.zeros_like(an)
                ts = []
                for i in range(n):
                    out = []
                    for t in range(T):
                        c = int(an[i, t]) + int(ab[i, t])
                        if c <= 0:
                            continue
                        base = t * DT
                        stepv = DT / c
                        for k in range(c):
                            out.append(base + k * stepv)
                    ts.append(np.asarray(out, dtype=np.float64))
            if "outage_intervals" in batch:
                ivs = [list(x) for x in batch["outage_intervals"][e]]
            else:
                ivs = []
                om = batch.get("outages")
                for i in range(n):
                    runs = []
                    if om is not None:
                        row = np.asarray(om[e, i, :T])
                        t = 0
                        while t < T:
                            if row[t] == 0:
                                s = t
                                while t < T and row[t] == 0:
                                    t += 1
                                runs.append((s * DT, t * DT))
                            else:
                                t += 1
                    ivs.append(runs)
            capv = np.asarray(batch["capacity"][e, :T], dtype=np.float64) if "capacity" in batch else None
            imperfect = bool(int(self.condB[e]))
            specs.append(dict(
                timestamps=ts, outages=ivs, capacity=capv, n_edges=n, seed=0,
                mode_imp=1 if imperfect else 0,
                delay_ticks=int(self.delay_ticks[e]) if imperfect else 0,
                loss_pct=int(self.loss_pct[e]) if imperfect else 0,
                grant_delay_ticks=1 if imperfect else 0,
                buffer_cap=int(self.b_cap[e]),
                coupled_stall=imperfect,
                ttl_s=0.0))
        self._n_eff = max(1, min(N, int(max(int(x) for x in self.active_n))))
        self._ub = self._reuse_ub(E, T)
        self._ub.configure(specs)
        self.tick = 0
        self.done_flag[:] = 0
        self._sync_compat()

    def _reuse_ub(self, E, T):
        """V2.1.1: reuse the UnifiedBatch workspace across resets when the
        shape contract matches, so configure() can grow-only reuse buffers
        instead of freeing/reallocating gigabytes every episode."""
        ub = getattr(self, "_ub", None)
        if ub is None or ub.E != E or ub.n_max != self._n_eff or ub.ticks != T:
            return UnifiedBatch(E, self._n_eff, ticks=T, k_macro=K_MACRO)
        return ub

    def reset_from_v1_paths(self, ep_specs):
        """Configure slots directly from V1 episodes for exact-parity gates.

        ep_specs: list of (ep_dir, sim_kw) where sim_kw uses TwinSim names
        (control_plane_mode, telemetry_delay_ticks, telemetry_loss_pct,
        grant_delay_ticks, edge_buffer_capacity, coupled_stall, packet_ttl_s).
        """
        from backfill_twin import load_capacity, load_episode

        E, N, T = self.E, self.n_max, self.ticks
        self._reset_compat_arrays()
        specs = []
        for e, (ep_dir, kw) in enumerate(ep_specs):
            meta, ts, outages = load_episode(str(ep_dir))
            capv = load_capacity(str(ep_dir))
            n = int(meta["num_edges"])
            self.active_n[e] = n
            self.node_mask[e, :n] = 1
            self.b_cap[e] = int(kw.get("edge_buffer_capacity", 0))
            self.condB[e] = 1 if str(kw.get("control_plane_mode", "ideal")) == "imperfect" else 0
            self.delay_ticks[e] = int(kw.get("telemetry_delay_ticks", 0))
            self.loss_pct[e] = int(kw.get("telemetry_loss_pct", 0))
            specs.append(dict(
                timestamps=ts, outages=outages, capacity=capv, n_edges=n, seed=0,
                mode_imp=int(self.condB[e]),
                delay_ticks=int(kw.get("telemetry_delay_ticks", 0)),
                loss_pct=int(kw.get("telemetry_loss_pct", 0)),
                grant_delay_ticks=int(kw.get("grant_delay_ticks", 0)),
                buffer_cap=int(kw.get("edge_buffer_capacity", 0)),
                coupled_stall=bool(kw.get("coupled_stall", False)),
                ttl_s=float(kw.get("packet_ttl_s", 0.0))))
        self._n_eff = max(1, min(N, int(max(int(x) for x in self.active_n))))
        self._ub = self._reuse_ub(E, T)
        self._ub.configure(specs)
        self.tick = 0
        self.done_flag[:] = 0
        self._sync_compat()

    # ------------------------------------------------------------------ core
    def step(self, delta_rb, delta_n, delta_b):
        """Advance one macro step (K=5 ticks) with ShadowNet-V2 deltas."""
        E, N = self.E, self.n_max
        rb = np.clip(np.asarray(delta_rb[:E], dtype=np.float64), -0.20, 0.65)
        Ne = getattr(self, "_n_eff", N)
        dn = np.zeros((E, Ne))
        db = np.zeros((E, Ne))
        nn = np.minimum(np.asarray(self.active_n), N)
        for e in range(E):
            n = int(nn[e])
            dn[e, :n] = np.clip(delta_n[e, :n], -2.0, 2.0)
            db[e, :n] = np.clip(delta_b[e, :n], -2.0, 2.0)
        self._ub.step(rb, dn, db)
        self._advance_clock()
        return self._macro_outputs()

    def step_mode(self, mode):
        """Advance one macro step with a built-in baseline mode.

        1 = Fixed-C2 (V1 ParamEdgePolicy 0.2/0.0/0.75), 3 = FIFO,
        2 = proportional rate (factor 0.5), 4 = buffer-aware.
        """
        E, N = self.E, self.n_max
        z = np.zeros(E)
        zn = np.zeros((E, getattr(self, "_n_eff", N)))
        if int(mode) == 1:
            self._ub.step(z, zn, zn)          # code 8, rb = 0.20, bo = 0, ba = 0.75
        else:
            code = {3: 0, 2: 4, 4: 7}.get(int(mode))
            if code is None:
                raise ValueError(f"unknown mode {mode}")
            self._ub.step_code(code, z, zn, zn)
        self._advance_clock()
        return self._macro_outputs()

    def step_baseline(self, name):
        """One macro step for a named validation baseline.

        fixed_c2: V1 ParamEdgePolicy(0.2, 0.0, 0.75)   fifo: drain oldest global
        rl_25:    V1 ProportionalRatePolicy(factor=0.25)
        dpp_c2:   delay-priority proportional rb from shadow state (V2 heuristic)
        """
        E, N = self.E, self.n_max
        z = np.zeros(E)
        zn = np.zeros((E, getattr(self, "_n_eff", N)))
        name = str(name)
        if name == "fixed_c2":
            self._ub.step(z, zn, zn)
        elif name == "fifo":
            self._ub.step_code(0, z, zn, zn)
        elif name == "rl_25":
            self._ub.step_code(4, z, zn, zn, frac=0.25)
        elif name == "dpp_c2":
            rb = np.zeros(E)
            for e in range(E):
                n = int(self.active_n[e])
                sqn = float(self.sh_qn[e, :n].sum()) if n else 0.0
                sqb = float(self.sh_qb[e, :n].sum()) if n else 0.0
                age_n = float(self.sh_hn[e, :n].max()) if n else 0.0
                age_b = float(self.sh_hb[e, :n].max()) if n else 0.0
                p_new = sqn / C_NOM + np.log1p(age_n)
                p_back = sqb / C_NOM + np.log1p(age_b)
                s = p_back / (p_back + p_new + 1e-9) if (p_back + p_new) > 0 else 0.05
                rb[e] = min(max(s, 0.05), 1.0) - 0.20
            self._ub.step_code(8, rb, zn, zn)
        else:
            raise ValueError(f"unknown baseline {name}")
        self._advance_clock()
        return self._macro_outputs()

    def _advance_clock(self):
        self.tick = int(self._ub.ki[0, KI_TICK])
        self.done_flag[:] = ((self._ub.ki[:, KI_FINISHED] != 0) | (self._ub.ki[:, KI_TICK] >= self.ticks)).astype(np.int8)
        self._sync_compat()

    def _sync_compat(self):
        """Mirror kernel shadow state into the legacy attribute names."""
        ub = self._ub
        if ub is None:
            return
        now = ub.kf[:, KF_NOW]
        Ne = ub.n_max
        self.sh_qn[:, :Ne] = ub.sh_newc
        self.sh_qb[:, :Ne] = ub.sh_backc
        hn = now[:, None] - ub.sh_headn
        hb = now[:, None] - ub.sh_headb
        hn[~np.isfinite(hn)] = 0.0
        hb[~np.isfinite(hb)] = 0.0
        self.sh_hn[:, :Ne] = np.maximum(0.0, hn)
        self.sh_hb[:, :Ne] = np.maximum(0.0, hb)
        self.sh_up[:, :Ne] = ub.sh_bel
        self.last_recv[:, :Ne] = np.maximum(0, ub.sh_gentick)
        self.sh_seq[:, :Ne] = np.maximum(0, ub.sh_gentick)
        self.pend_tick[:, :Ne, 0] = np.maximum(0, ub.sh_gentick)

    # ------------------------------------------------------------------ outputs
    def _macro_outputs(self):
        E = self.E
        info = {k: np.zeros(E) for k in (
            "sla_v3", "controllable_sla_v3", "pillar_fresh", "pillar_back", "pillar_plr_off",
            "pillar_plr_on", "pillar_undel", "freshSloMissRate", "newDelayMean", "backDelayMean",
            "newDelayP95", "backDelayP95", "plr", "plr_off", "plr_on", "goodput",
            "backDelivered", "conservation_err")}
        for e in range(E):
            m = self._ub.metrics(e)
            info["sla_v3"][e] = m["slaV3"]
            info["controllable_sla_v3"][e] = m["slaV3Controllable"]
            info["pillar_fresh"][e] = m["pillar_fresh"]
            info["pillar_back"][e] = m["pillar_back"]
            info["pillar_plr_off"][e] = m["pillar_plr_off"]
            info["pillar_plr_on"][e] = m["pillar_plr_on"]
            info["pillar_undel"][e] = m["pillar_undel"]
            info["freshSloMissRate"][e] = m["freshSloMissRate"]
            info["newDelayMean"][e] = m["newDelayMean"]
            info["backDelayMean"][e] = m["backDelayMean"]
            info["newDelayP95"][e] = m["newDelayP95"]
            info["backDelayP95"][e] = m["backDelayP95"]
            info["plr"][e] = m["plr"]
            info["plr_off"][e] = m["plrOffline"]
            info["plr_on"][e] = m["plrOnline"]
            info["goodput"][e] = m["goodput"]
            info["backDelivered"][e] = m["backDelivered"]
            info["conservation_err"][e] = m["conservation_err"]
        info["regime_label"] = np.where(self.condB > 0, 1, 0)
        # Incremental dense reward: -(SLA_t - SLA_{t-1}); telescopes to -SLA_T.
        # (The old -SLA_t level reward is exactly 0 for the first ~32 macros and
        # ramps 0 -> -74 within one rollout: a clock trend, not action credit.)
        reward = -(info["sla_v3"] - self._prev_sla)
        self._prev_sla = info["sla_v3"].copy()
        return None, None, self.node_mask.copy(), reward, self.done_flag.copy(), info



