"""Shadow-causal control-plane observer and feature builder (Numba @njit).

HARD CAUSALITY GUARD: this module's functions accept ONLY shadow-side
buffers - per-node last received heartbeat (seqno, sent tick, recv tick),
frozen report queue/head-age values, believed-up flags, sink delivery and
token counters, B_cap and node_mask. They NEVER receive live edge queues,
live arrival rates, true outage booleans or the true delay/loss config.
Ideal-mode runs feed the same function with fresh per-tick shadow updates.

Feature definitions: see v2/contracts/CONTRACT.md section 1.
"""
import numpy as np
from numba import njit

C_NOM = 1200.0
CLIP = 10.0
EMA_ALPHA = 0.05


@njit(cache=True)
def _clip10(v):
    if np.isnan(v) or np.isinf(v):
        return 0.0
    if v > CLIP:
        return CLIP
    if v < -CLIP:
        return -CLIP
    return v


@njit(cache=True)
def observe(tick, dt, active_n, node_mask,
            sh_qn, sh_qb, sh_head_n_age, sh_head_b_age, sh_believed_up,
            prev_sh_qn, prev_sh_qb,
            heart_seq, heart_sent, heart_recv, last_recv_tick,
            sink_deliv_cum, sink_deliv_prev, tokens_cum, tokens_prev,
            cap_b, ema_state):
    """Build g_t (E,18) and x_local (E,N_MAX,10).

    ema_state: (E,5) float64, updated in place:
      0 hat_delay_norm, 1 jitter, 2 loss_rate, 3 sink_ratio, 4 prev_mean_lag.
    All inputs are shadow-side. Returns (g, x_local).
    """
    E = sh_qn.shape[0]
    NMAX = sh_qn.shape[1]
    g = np.zeros((E, 18))
    x = np.zeros((E, NMAX, 10))
    for e in range(E):
        n = active_n[e]
        if n <= 0:
            continue
        mean_occ = 0.0
        max_occ = 0.0
        cnt = 0
        for i in range(NMAX):
            if node_mask[e, i] == 0:
                continue
            cnt += 1
            cap = cap_b[e]
            occ = (sh_qn[e, i] + sh_qb[e, i]) / cap if cap > 0 else 0.0
            mean_occ += occ
            if occ > max_occ:
                max_occ = occ
        if cnt > 0:
            mean_occ /= cnt
        var_occ = 0.0
        mean_qn = 0.0
        mean_qb = 0.0
        var_qn = 0.0
        var_qb = 0.0
        growth_n = 0.0
        growth_b = 0.0
        frac_silent = 0.0
        max_silent = 0.0
        mean_age_b = 0.0
        for i in range(NMAX):
            if node_mask[e, i] == 0:
                continue
            cap = cap_b[e]
            occ = (sh_qn[e, i] + sh_qb[e, i]) / cap if cap > 0 else 0.0
            var_occ += (occ - mean_occ) ** 2
            mean_qn += np.log1p(sh_qn[e, i] / C_NOM)
            mean_qb += np.log1p(sh_qb[e, i] / C_NOM)
            growth_n += sh_qn[e, i] - prev_sh_qn[e, i]
            growth_b += sh_qb[e, i] - prev_sh_qb[e, i]
            silent = tick - last_recv_tick[e, i]
            if silent > 5:
                frac_silent += 1.0
            if silent > max_silent:
                max_silent = silent
            mean_age_b += np.log1p(max(0.0, sh_head_b_age[e, i]) + max(0.0, silent) * dt) / 4.0
        if cnt > 0:
            var_occ /= cnt
            mean_qn /= cnt
            mean_qb /= cnt
            frac_silent /= cnt
            mean_age_b /= cnt
        for i in range(NMAX):
            if node_mask[e, i] == 0:
                continue
            qn_n = np.log1p(sh_qn[e, i] / C_NOM)
            qb_n = np.log1p(sh_qb[e, i] / C_NOM)
            var_qn += (qn_n - mean_qn) ** 2
            var_qb += (qb_n - mean_qb) ** 2
        if cnt > 0:
            var_qn = np.sqrt(var_qn / cnt)
            var_qb = np.sqrt(var_qb / cnt)
            growth_n /= cnt
            growth_b /= cnt
        std_occ = np.sqrt(var_occ)
        # control-plane observer from RECEIVED heartbeats only
        lag_sum = 0.0
        lag_n = 0
        missing = 0
        expected = 0
        for i in range(NMAX):
            if node_mask[e, i] == 0 or heart_seq[e, i] <= 0:
                continue
            lag_sum += heart_recv[e, i] - heart_sent[e, i]
            lag_n += 1
        mean_lag = lag_sum / lag_n if lag_n > 0 else ema_state[e, 4]
        if lag_n > 0:
            ema_state[e, 0] = EMA_ALPHA * (mean_lag / 30.0) + (1 - EMA_ALPHA) * ema_state[e, 0]
            ema_state[e, 1] = EMA_ALPHA * (abs(mean_lag - ema_state[e, 4]) / 30.0) + (1 - EMA_ALPHA) * ema_state[e, 1]
            ema_state[e, 4] = mean_lag
        for i in range(NMAX):
            if node_mask[e, i] == 0:
                continue
            expected += 1
            # causal loss proxy: a stale last-received heartbeat (shadow-side
            # counter only). Previously `missing` was never incremented, so
            # g[14] was identically 0 and Cond-B drop pressure was invisible.
            if tick - last_recv_tick[e, i] > 10:
                missing += 1
        if expected > 0:
            ema_state[e, 2] = EMA_ALPHA * (missing / expected) + (1 - EMA_ALPHA) * ema_state[e, 2]
        tok_d = tokens_cum[e] - tokens_prev[e]
        del_d = sink_deliv_cum[e] - sink_deliv_prev[e]
        ratio = del_d / tok_d if tok_d > 0 else ema_state[e, 3]
        ema_state[e, 3] = EMA_ALPHA * ratio + (1 - EMA_ALPHA) * ema_state[e, 3]
        g[e, 0] = _clip10(mean_occ)
        g[e, 1] = _clip10(max_occ)
        g[e, 2] = _clip10(std_occ)
        g[e, 3] = _clip10(mean_qn)
        g[e, 4] = _clip10(mean_qb)
        g[e, 5] = _clip10(var_qn)
        g[e, 6] = _clip10(var_qb)
        g[e, 7] = _clip10(growth_n)
        g[e, 8] = _clip10(growth_b)
        g[e, 9] = _clip10(frac_silent)
        g[e, 10] = _clip10(np.log1p(cap_b[e]) / np.log1p(8000.0))
        g[e, 11] = _clip10(np.log(max(1.0, float(n))) / np.log(100.0))
        g[e, 12] = _clip10(ema_state[e, 0])
        g[e, 13] = _clip10(ema_state[e, 1])
        g[e, 14] = _clip10(ema_state[e, 2])
        g[e, 15] = _clip10(ema_state[e, 3])
        g[e, 16] = _clip10(max_silent / 300.0)
        g[e, 17] = _clip10(mean_age_b)
        for i in range(NMAX):
            if node_mask[e, i] == 0:
                continue
            cap = cap_b[e]
            occ = (sh_qn[e, i] + sh_qb[e, i]) / cap if cap > 0 else 0.0
            x[e, i, 0] = _clip10(np.log1p(sh_qn[e, i] / C_NOM))
            x[e, i, 1] = _clip10(np.log1p(sh_qb[e, i] / C_NOM))
            x[e, i, 2] = _clip10(occ)
            x[e, i, 3] = _clip10(sh_qn[e, i] - prev_sh_qn[e, i])
            x[e, i, 4] = _clip10(sh_qb[e, i] - prev_sh_qb[e, i])
            x[e, i, 5] = _clip10(np.log1p(max(0.0, sh_head_n_age[e, i])) / 4.0)
            x[e, i, 6] = _clip10(np.log1p(max(0.0, sh_head_b_age[e, i])) / 4.0)
            x[e, i, 7] = _clip10((tick - last_recv_tick[e, i]) / 300.0)
            x[e, i, 8] = _clip10(sh_qn[e, i] / max(1.0, float(tick)))
            x[e, i, 9] = _clip10((occ - mean_occ) / (std_occ + 1e-4))
    return g, x
