"""Per-environment workspace + driver for the unified V1-exact njit kernel.

Owns all (E, ...) contiguous workspace arrays consumed by
`v1_unified_njit.step_batch_unified_njit` and exposes a slot-wise API:
`configure(specs)` allocates, `step(actions)` advances one K=5 macro step with
ShadowNet-V2 residual actions, `readout(e)` returns the V1 metrics view.

Inputs per env (spec dict):
  timestamps: list per edge of emission times (s), sorted ascending.
  outages:    list per edge of (start_s, end_s) DOWN intervals.
  capacity:   per-tick token budget (len == ticks) or None (constant TOKENS).
  n_edges, mode_imp, delay_ticks, loss_pct, grant_delay_ticks, buffer_cap,
  coupled_stall, ttl_s, seed.

Physics is V1's kernel verbatim; the only V2 extension is the residual hook in
the code-8 allocator (rb = clip(0.20 + d_rb, 0, 0.85), w *= exp(d_n/d_b)).
"""
import math

import numpy as np

from v1_unified_njit import step_batch_unified_njit

DT = 0.1
EPS = 0.001
SENSOR_LATENCY = 0.005
INGEST_DELAY = 0.0015
NET_DELAY = 1000.0 / 5_000_000.0
UPLINK_LATENCY = 0.01
C_CAPACITY = 1200.0
TOKENS = int(round(C_CAPACITY * DT))

KI_SEQ, KI_SIZE, KI_NEXT_UID, KI_TICK, KI_TICK_START_DONE = 0, 1, 2, 3, 4
KI_QN_TOT, KI_QB_TOT = 5, 6
KI_GEN_NEW, KI_GEN_BACK, KI_DELIV_NEW, KI_DELIV_BACK = 9, 10, 11, 12
KI_OUTAGES, KI_RESTORES = 13, 14
KI_RESN_NEW, KI_RESN_BACK, KI_HELD_NEW, KI_HELD_BACK = 15, 16, 17, 18
KI_DELIV_COUNT = 19
KI_DROP_NEW, KI_DROP_BACK, KI_DROP_TTL_NEW, KI_DROP_TTL_BACK = 26, 27, 28, 29
KI_SEED = 36
KI_FINISHED = 34
KI_FRESH_MISS_NEW = 40
KI_DROP_OFFLINE, KI_DROP_ONLINE = 41, 42

KF_SUM_NEW, KF_SUM_BACK, KF_BACKLOG_AREA, KF_DATA_START, KF_NOW = 0, 1, 2, 3, 4


def _java_random_seed(seed):
    """JavaRandom(seed)._seed for the 48-bit LCG."""
    return (int(seed) ^ 0x5DEECE66D) & 0xFFFFFFFFFFFF


class UnifiedBatch:
    """Allocates and drives E independent V1-exact kernel slots."""

    def __init__(self, E, n_max, ticks=6550, k_macro=5):
        self.E = int(E)
        self.n_max = int(n_max)
        self.ticks = int(ticks)
        self.k_macro = int(k_macro)
        self.configured = False

    # ------------------------------------------------------------------ setup
    def configure(self, specs):
        """Allocate every workspace from a list of E spec dicts (see module doc)."""
        assert len(specs) == self.E, "need exactly E specs"
        E, N, T, K = self.E, self.n_max, self.ticks, self.k_macro
        self.specs = specs
        self.n_edges = np.array([int(s.get("n_edges", N)) for s in specs], dtype=np.int64)
        self._edge_mask = np.zeros((E, N), dtype=np.int64)
        for _e in range(E):
            self._edge_mask[_e, :int(self.n_edges[_e])] = 1
        counts = []
        for s in specs:
            ts = s["timestamps"]
            counts.append([len(ts[e]) if e < len(ts) else 0 for e in range(N)])
        self._counts = counts
        total_units = [sum(c) for c in counts]
        self.total_units = int(max(1, max(total_units)))
        cap = int(max(1, max(max(c) if c else 1 for c in counts)))
        self.cap = cap
        n_ints = [sum(len(x) for x in s["outages"]) for s in specs]
        self.total_int = int(max(1, max(n_ints)))
        m1 = self.total_units
        self.m1 = m1
        self.ts_len = int(max(1, max(total_units)))
        self.out_len = int(max(1, 2 * self.total_int))
        heap = [max(1, total_units[e] + 2 * (2 * n_ints[e]) + 2 * total_units[e] + 100000) for e in range(E)]
        self.heap_cap = int(max(heap))
        self.pend_max = int(max(1, T * N + 5))
        self.grant_max = self.pend_max
        self.drains_max = int(max(1, self.total_int + 5))
        self.max_tokens = 1
        for s in specs:
            capv = s.get("capacity")
            if capv is not None and len(capv):
                self.max_tokens = max(self.max_tokens, int(max(int(x) for x in capv)))
            else:
                self.max_tokens = max(self.max_tokens, TOKENS)
        z = np.zeros
        f = np.empty
        i64 = np.int64
        f64 = np.float64
        # episode sources
        self.ts_flat = z((E, self.ts_len), dtype=f64)
        self.ts_off = z((E, N + 1), dtype=i64)
        self.out_flat = z((E, self.out_len), dtype=f64)
        self.out_off = z((E, N + 1), dtype=i64)
        self.base_tokens = z((E, T), dtype=i64)
        # heap
        self.ht = f((E, self.heap_cap), dtype=f64); self.hs = f((E, self.heap_cap), dtype=i64)
        self.hk = f((E, self.heap_cap), dtype=i64); self.hp = f((E, self.heap_cap), dtype=i64)
        # units
        self.u_gen = f((E, m1), dtype=f64); self.u_isnew = f((E, m1), dtype=i64)
        self.u_edge = f((E, m1), dtype=i64); self.u_live = z((E, m1), dtype=np.bool_)
        # rings
        self.new_ring = f((E, N, cap), dtype=i64); self.back_ring = f((E, N, cap), dtype=i64)
        self.inf_ring = f((E, N, cap), dtype=i64)
        self.new_head = z((E, N), dtype=i64); self.back_head = z((E, N), dtype=i64); self.inf_head = z((E, N), dtype=i64)
        self.new_len = z((E, N), dtype=i64); self.back_len = z((E, N), dtype=i64); self.inf_len = z((E, N), dtype=i64)
        self.link_up = z((E, N), dtype=i64); self.busy = z((E, N), dtype=i64)
        # grants
        self.grant_pool = f((E, T * self.max_tokens + 5), dtype=i64)
        self.grant_edge = f((E, self.grant_max), dtype=i64)
        self.grant_start = f((E, self.grant_max), dtype=i64)
        self.grant_len = f((E, self.grant_max), dtype=i64)
        self.cur_grant = f((E, N, self.max_tokens), dtype=i64)
        self.grant_cnt = z((E, N), dtype=i64)
        # reservoir + deliveries
        self.samples_new = f((E, 12000), dtype=f64); self.samples_back = f((E, 12000), dtype=f64)
        self.drains_arr = f((E, self.drains_max), dtype=f64)
        self.d_time = f((E, m1), dtype=f64); self.d_delay = f((E, m1), dtype=f64)
        self.d_isnew = f((E, m1), dtype=i64)
        self.tb_time = f((E, T), dtype=f64); self.tb_new = f((E, T), dtype=i64); self.tb_back = f((E, T), dtype=i64)
        self.gen_new_edge = z((E, N), dtype=i64); self.gen_back_edge = z((E, N), dtype=i64)
        self.deliv_back_edge = z((E, N), dtype=i64)
        self.grant_new_edge = z((E, N), dtype=i64); self.grant_back_edge = z((E, N), dtype=i64)
        self.drain_active = z((E, N), dtype=i64); self.drain_start = z((E, N), dtype=f64)
        self.gen_sum_new = z((E, N), dtype=f64); self.gen_sum_back = z((E, N), dtype=f64)
        # snapshots
        self.snap_gen_new = f((E, T, N), dtype=i64); self.snap_gen_back = f((E, T, N), dtype=i64)
        self.snap_grant_new = f((E, T, N), dtype=i64); self.snap_grant_back = f((E, T, N), dtype=i64)
        self.snap_sh_new = f((E, T, N), dtype=i64); self.snap_sh_back = f((E, T, N), dtype=i64)
        self.snap_sh_tot = f((E, T), dtype=i64); self.snap_deliv = f((E, T), dtype=i64)
        self.tick_tokens = f((E, T), dtype=i64)
        self.hist_new = z((E, T), dtype=i64); self.hist_back = z((E, T), dtype=i64)
        # shadow telemetry
        self.sh_bel = z((E, N), dtype=i64); self.sh_det = z((E, N), dtype=i64)
        self.sh_first = np.full((E, N), np.nan); self.sh_reconn = np.full((E, N), np.nan)
        self.sh_newc = z((E, N), dtype=i64); self.sh_backc = z((E, N), dtype=i64)
        self.sh_headn = np.full((E, N), np.nan); self.sh_headb = np.full((E, N), np.nan)
        self.sh_meann = np.full((E, N), np.nan); self.sh_meanb = np.full((E, N), np.nan)
        self.sh_cumnew = z((E, N), dtype=i64); self.sh_cumb = z((E, N), dtype=i64)
        self.sh_gentick = np.full((E, N), -1, dtype=i64); self.sh_link = z((E, N), dtype=i64)
        self.sh_inflight = z((E, N), dtype=i64)
        self.sh_belchange = np.full((E, N), np.nan); self.sh_downdur = z((E, N), dtype=f64)
        self.pend_arr = f((E, self.pend_max), dtype=i64); self.pend_edge = f((E, self.pend_max), dtype=i64)
        self.pend_inflight = f((E, self.pend_max), dtype=i64)
        self.pend_newc = f((E, self.pend_max), dtype=i64); self.pend_backc = f((E, self.pend_max), dtype=i64)
        self.pend_headn = f((E, self.pend_max), dtype=f64); self.pend_headb = f((E, self.pend_max), dtype=f64)
        self.pend_meann = f((E, self.pend_max), dtype=f64); self.pend_meanb = f((E, self.pend_max), dtype=f64)
        self.pend_cumnew = f((E, self.pend_max), dtype=i64); self.pend_cumb = f((E, self.pend_max), dtype=i64)
        self.pend_link = f((E, self.pend_max), dtype=i64); self.pend_gentick = f((E, self.pend_max), dtype=i64)
        self.led_tick = f((E, T + 5), dtype=i64); self.led_rem = f((E, T + 5), dtype=i64)
        self.ki = z((E, 64), dtype=i64); self.kf = z((E, 8), dtype=f64)
        self.emit_ptr = z((E, N), dtype=i64); self.drop_cum = z((E, T), dtype=i64)
        # knobs (per env)
        self.mode_imp = z(E, dtype=i64); self.ttl_s = z(E, dtype=f64)
        self.delay_ticks = z(E, dtype=i64); self.loss_pct = z(E, dtype=i64)
        self.grant_delay_s = z(E, dtype=f64); self.buffer_cap = z(E, dtype=i64)
        self.stall_flag = z(E, dtype=i64); self.w1 = z(E, dtype=i64); self.knee = z(E, dtype=f64)
        self.eps = np.full(E, EPS); self.sensor = np.full(E, SENSOR_LATENCY)
        self.ingest = np.full(E, INGEST_DELAY); self.net_d = np.full(E, NET_DELAY)
        self.uplink = np.full(E, UPLINK_LATENCY); self.end_s = np.full(E, T * DT)
        self.dt = np.full(E, DT)
        # plan buffers
        self.seg_code = z((E, K, 1), dtype=i64); self.seg_frac = z((E, K, 1), dtype=f64)
        self.seg_mask = z((E, K, 1, N), dtype=i64); self.nseg = z((E, K), dtype=i64)
        self.seg_p2 = z((E, K, 1), dtype=f64); self.seg_p3 = z((E, K, 1), dtype=f64)
        self.seg_dn = z((E, K, 1, N), dtype=f64); self.seg_db = z((E, K, 1, N), dtype=f64)
        self.max_ticks = np.full(E, K, dtype=i64)
        self.rr_cursor = z(E, dtype=i64); self.drr_cursor = z(E, dtype=i64)
        self.drr_deficit = z((E, N), dtype=i64); self.drr_len = z(E, dtype=i64)
        self.summ_i = z((E, 24), dtype=i64); self.summ_f = z((E, 8), dtype=f64)
        # per-env sources
        for e, s in enumerate(specs):
            self._configure_env(e, s)
        self.configured = True

    def _configure_env(self, e, spec):
        N = self.n_max
        n = int(spec.get("n_edges", N))
        ts = spec["timestamps"]
        off = 0
        self.ts_off[e, 0] = 0
        for i in range(N):
            lst = ts[i] if i < len(ts) else []
            ln = len(lst)
            if ln:
                self.ts_flat[e, off:off + ln] = np.asarray(lst, dtype=np.float64)
            off += ln
            self.ts_off[e, i + 1] = off
        oo = 0
        self.out_off[e, 0] = 0
        outs = spec["outages"]
        for i in range(N):
            ivs = outs[i] if i < len(outs) else []
            for (a, b) in ivs:
                self.out_flat[e, 2 * oo] = float(a)
                self.out_flat[e, 2 * oo + 1] = float(b)
                oo += 1
            self.out_off[e, i + 1] = oo
        capv = spec.get("capacity")
        if capv is not None and len(capv):
            cv = np.asarray(capv[:self.ticks], dtype=np.float64)
            toks = np.maximum(0, np.floor(cv + 0.5)).astype(np.int64)
            self.base_tokens[e, :len(toks)] = toks
            if len(toks) < self.ticks:
                self.base_tokens[e, len(toks):] = int(toks[-1]) if len(toks) else TOKENS
        else:
            self.base_tokens[e, :] = TOKENS
        self.mode_imp[e] = int(spec.get("mode_imp", 1))
        self.ttl_s[e] = float(spec.get("ttl_s", 0.0))
        self.delay_ticks[e] = int(spec.get("delay_ticks", 0))
        self.loss_pct[e] = int(spec.get("loss_pct", 0))
        self.grant_delay_s[e] = float(spec.get("grant_delay_ticks", 0)) * DT if self.mode_imp[e] == 1 else 0.0
        self.buffer_cap[e] = int(spec.get("buffer_cap", 0))
        self.stall_flag[e] = 1 if spec.get("coupled_stall", False) else 0
        self.w1[e] = max(1, int(math.floor(1.0 / DT + 0.5)))
        self.knee[e] = 0.6 * C_CAPACITY
        self.link_up[e, :] = 1
        self.ki[e, KI_SEED] = _java_random_seed(int(spec.get("seed", 0)) * 7919 + 13)
        self.kf[e, KF_DATA_START] = -1.0
        self.n_edges[e] = n

    # ------------------------------------------------------------------ step
    def step(self, delta_rb, delta_n, delta_b):
        """One macro step with the ShadowNet-V2 residual action (code 8).

        Residual hook: rb = clip(0.20 + d_rb, 0, 0.85); per-edge weights are
        multiplied by exp(d_n)/exp(d_b) inside the code-8 allocator.
        Zero deltas reproduce V1 ParamEdgePolicy(0.2, 0.0, 0.75) exactly.
        """
        self.step_code(8, delta_rb, delta_n, delta_b)

    def step_code(self, code, delta_rb, delta_n, delta_b, frac=None):
        """One macro step with a V1 kernel policy code (0 fifo, 4 prop, 7 bufaware, 8 param_edge).

        Plan building is fully vectorized over (E, K, N) - no per-env Python loop.
        """
        E, K = self.E, self.k_macro
        code = int(code)
        rb = np.clip(0.20 + np.asarray(delta_rb[:E], dtype=np.float64), 0.0, 0.85)
        if code == 8:
            frac_v = rb
        elif code == 4:
            frac_v = np.full(E, 0.5 if frac is None else float(frac))
        else:
            frac_v = np.zeros(E)
        self.seg_code[:, :, 0] = code
        self.seg_frac[:, :, 0] = frac_v[:, None]
        self.seg_p2[:, :, 0] = 0.0
        self.seg_p3[:, :, 0] = 0.75 if code == 8 else 0.0
        self.nseg[:, :] = 1
        self.seg_mask[:, :, 0, :] = self._edge_mask[:, None, :]
        self.seg_dn[:, :, 0, :] = np.asarray(delta_n)[:, None, :]
        self.seg_db[:, :, 0, :] = np.asarray(delta_b)[:, None, :]
        step_batch_unified_njit(
            E, self.ts_flat, self.ts_off, self.out_flat, self.out_off, self.base_tokens,
            self.ht, self.hs, self.hk, self.hp, self.u_gen, self.u_isnew, self.u_edge, self.u_live,
            self.new_ring, self.back_ring, self.inf_ring,
            self.new_head, self.back_head, self.inf_head,
            self.new_len, self.back_len, self.inf_len, self.link_up, self.busy,
            self.grant_pool, self.grant_edge, self.grant_start, self.grant_len,
            self.cur_grant, self.grant_cnt,
            self.samples_new, self.samples_back, self.drains_arr,
            self.d_time, self.d_delay, self.d_isnew, self.tb_time, self.tb_new, self.tb_back,
            self.gen_new_edge, self.gen_back_edge, self.deliv_back_edge,
            self.grant_new_edge, self.grant_back_edge,
            self.drain_active, self.drain_start, self.gen_sum_new, self.gen_sum_back,
            self.snap_gen_new, self.snap_gen_back, self.snap_grant_new, self.snap_grant_back,
            self.snap_sh_new, self.snap_sh_back, self.snap_sh_tot, self.snap_deliv,
            self.tick_tokens, self.hist_new, self.hist_back,
            self.sh_bel, self.sh_det, self.sh_first, self.sh_reconn, self.sh_newc, self.sh_backc,
            self.sh_headn, self.sh_headb, self.sh_meann, self.sh_meanb, self.sh_cumnew, self.sh_cumb,
            self.sh_gentick, self.sh_link, self.sh_inflight, self.sh_belchange, self.sh_downdur,
            self.pend_arr, self.pend_edge, self.pend_inflight, self.pend_newc, self.pend_backc,
            self.pend_headn, self.pend_headb, self.pend_meann, self.pend_meanb,
            self.pend_cumnew, self.pend_cumb, self.pend_link, self.pend_gentick,
            self.led_tick, self.led_rem, self.ki, self.kf,
            self.seg_code, self.seg_frac, self.seg_mask, self.nseg, self.max_ticks,
            self.rr_cursor, self.drr_cursor, self.drr_deficit, self.drr_len,
            self.mode_imp, self.ttl_s, self.delay_ticks, self.loss_pct, self.grant_delay_s,
            self.buffer_cap, self.stall_flag, self.w1, self.knee,
            self.eps, self.sensor, self.ingest, self.net_d, self.uplink, self.end_s, self.dt,
            self.emit_ptr, self.drop_cum,
            self.seg_p2, self.seg_p3, self.seg_dn, self.seg_db,
            self.summ_i, self.summ_f)
        return self.summ_i, self.summ_f

    # ------------------------------------------------------------------ adversarial
    def mutate_live(self, e, edge, add_new=500, add_back=500):
        """Inject packets into an edge's LIVE queues (Gate-3 adversarial test only).

        Mirrors TwinSim.mutate_live: queue entries + gen_time_sum are added with
        fresh uids, but generation counters are NOT incremented (the mutation is
        outside the accounting on purpose - only shadow causality is tested).
        """
        t = float(self.kf[e, KF_NOW])
        for is_new, count in ((1, int(add_new)), (0, int(add_back))):
            for _ in range(count):
                uid = int(self.ki[e, KI_NEXT_UID])
                self.ki[e, KI_NEXT_UID] += 1
                self.u_gen[e, uid] = t
                self.u_isnew[e, uid] = is_new
                self.u_edge[e, uid] = edge
                self.u_live[e, uid] = True
                if is_new:
                    ring, head, ln = self.new_ring, self.new_head, self.new_len
                    self.gen_sum_new[e, edge] += t
                else:
                    ring, head, ln = self.back_ring, self.back_head, self.back_len
                    self.gen_sum_back[e, edge] += t
                idx = head[e, edge] + ln[e, edge]
                if idx >= self.cap:
                    idx -= self.cap
                ring[e, edge, idx] = uid
                ln[e, edge] += 1

    # ------------------------------------------------------------------ readout
    def p95(self, e, is_new):
        samples = self.samples_new[e] if is_new else self.samples_back[e]
        held = int(self.summ_i[e, 10 if is_new else 11])
        if held <= 0:
            return 0.0
        s = np.sort(samples[:held])
        return float(s[int(math.floor(0.95 * (len(s) - 1) + 0.5))])

    def metrics(self, e):
        """V1 metrics() view from the kernel summary (same formulas)."""
        si, sf = self.summ_i[e], self.summ_f[e]
        gen_new, gen_back = int(si[1]), int(si[2])
        deliv_new, deliv_back = int(si[3]), int(si[4])
        gen = gen_new + gen_back
        deliv = deliv_new + deliv_back
        left = int(np.count_nonzero(self.u_live[e, :int(self.ki[e, 2])]))
        drop_off = int(self.ki[e, KI_DROP_OFFLINE])
        drop_on = int(self.ki[e, KI_DROP_ONLINE])
        dropped = (int(self.ki[e, KI_DROP_NEW]) + int(self.ki[e, KI_DROP_BACK])
                   + int(self.ki[e, KI_DROP_TTL_NEW]) + int(self.ki[e, KI_DROP_TTL_BACK]))
        new_mean = float(sf[KF_SUM_NEW]) / deliv_new if deliv_new else 0.0
        back_mean = float(sf[KF_SUM_BACK]) / deliv_back if deliv_back else 0.0
        pn = self.p95(e, True)
        pb = self.p95(e, False)
        back_deliv = (deliv_back / gen_back) if gen_back else 1.0
        fresh_rate = (int(si[21]) / deliv_new) if deliv_new else 0.0
        drain_mean = (float(self.kf[e, 5]) / int(si[14])) if int(si[14]) else 0.0
        plr_off = (drop_off / gen) if gen else 0.0
        plr_on = (drop_on / gen) if gen else 0.0
        fresh = new_mean / 0.5 + pn / 2.0 + 25.0 * fresh_rate
        back = back_mean / 30.0 + pb / 60.0 + drain_mean / 30.0
        sla = fresh + back + 150.0 * plr_off + 150.0 * plr_on + 50.0 * (1.0 - back_deliv)
        return {
            "genNew": gen_new, "genBack": gen_back,
            "delivNew": deliv_new, "delivBack": deliv_back,
            "left": left, "dropped": dropped,
            "conservation_err": float(gen - deliv - left - dropped),
            "newDelayMean": new_mean, "backDelayMean": back_mean,
            "newDelayP95": pn, "backDelayP95": pb,
            "backDelivered": back_deliv,
            "goodput": (deliv / gen) if gen else 0.0,
            "plrOffline": plr_off, "plrOnline": plr_on,
            "plr": (dropped / gen) if gen else 0.0,
            "freshSloMissRate": fresh_rate,
            "drainMean": drain_mean, "drains": int(si[14]),
            "backlogArea": float(sf[KF_BACKLOG_AREA]), "backlogPeak": int(si[5]),
            "outages": int(si[6]), "restoresWithBacklog": int(si[7]),
            "dataStart": float(sf[KF_DATA_START]) if sf[KF_DATA_START] >= 0 else 0.0,
            "pillar_fresh": fresh, "pillar_back": back,
            "pillar_plr_off": 150.0 * plr_off, "pillar_plr_on": 150.0 * plr_on,
            "pillar_undel": 50.0 * (1.0 - back_deliv),
            "slaV3": sla, "slaV3Controllable": sla - 150.0 * plr_off,
            "tick": int(si[15]), "finished": bool(int(self.ki[e, KI_FINISHED])),
        }



