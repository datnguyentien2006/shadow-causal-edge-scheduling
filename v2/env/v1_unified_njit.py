"""Unified @njit training kernel for ShadowNet-V2 (V1-Phase-1F).

Line-for-line transplant of V1's verified njit step kernel from
ml/env/backfill_twin.py (module-level functions inside the `if _numba is not None`
block, lines 1232-3362), extended with:
  * a V2 residual C2 hook: per-edge exp(delta_n)/exp(delta_b) multipliers and
    rb = clip(0.20 + delta_rb, 0.0, 0.85) applied inside the code-8 allocator
    (zero deltas => exp(0) = 1.0 => bit-identical to V1 ParamEdgePolicy);
  * step_batch_unified_njit: prange(E) wrapper over per-env contiguous
    workspace slices (all environments run lock-free in one njit call).

ml/ is imported read-only; this file owns the kernel used for training.
"""
import math

import numba
import numpy as np
from numba import njit, prange

@numba.njit(cache=True, inline='always')
def _less(ht, hs, i, j):
    return ht[i] < ht[j] or (ht[i] == ht[j] and hs[i] < hs[j])

@numba.njit(cache=True, inline='always')
def _swap(ht, hs, hk, hp, i, j):
    tt = ht[i]; ht[i] = ht[j]; ht[j] = tt
    ts = hs[i]; hs[i] = hs[j]; hs[j] = ts
    tk = hk[i]; hk[i] = hk[j]; hk[j] = tk
    tp = hp[i]; hp[i] = hp[j]; hp[j] = tp

@numba.njit(cache=True, inline='always')
def _sift_down(ht, hs, hk, hp, size, i):
    while True:
        left = 2 * i + 1
        right = left + 1
        smallest = i
        if left < size and _less(ht, hs, left, smallest):
            smallest = left
        if right < size and _less(ht, hs, right, smallest):
            smallest = right
        if smallest == i:
            return
        _swap(ht, hs, hk, hp, i, smallest)
        i = smallest

@numba.njit(cache=True, inline='always')
def _hpush(ht, hs, hk, hp, size, t, seq, kind, pay):
    i = size
    ht[i] = t; hs[i] = seq; hk[i] = kind; hp[i] = pay
    size += 1
    while i > 0:
        parent = (i - 1) // 2
        if _less(ht, hs, i, parent):
            _swap(ht, hs, hk, hp, i, parent)
            i = parent
        else:
            break
    return size

@numba.njit(cache=True, inline='always')
def _hpop(ht, hs, hk, hp, size):
    t = ht[0]; seq = hs[0]; kind = hk[0]; pay = hp[0]
    size -= 1
    if size > 0:
        ht[0] = ht[size]; hs[0] = hs[size]; hk[0] = hk[size]; hp[0] = hp[size]
        _sift_down(ht, hs, hk, hp, size, 0)
    return t, seq, kind, pay, size

@numba.njit(cache=True, inline='always')
def _push_back(ring, head, length, e, cap, uid):
    idx = head[e] + length[e]
    if idx >= cap:
        idx -= cap
    ring[e, idx] = uid
    length[e] += 1

@numba.njit(cache=True, inline='always')
def _push_front(ring, head, length, e, cap, uid):
    h = head[e] - 1
    if h < 0:
        h += cap
    head[e] = h
    ring[e, h] = uid
    length[e] += 1

@numba.njit(cache=True, inline='always')
def _pop_front(ring, head, length, e, cap):
    uid = ring[e, head[e]]
    h = head[e] + 1
    if h >= cap:
        h -= cap
    head[e] = h
    length[e] -= 1
    return uid

@numba.njit(cache=True, inline='always')
def _pop_back(ring, head, length, e, cap):
    uid = ring[e, head[e] + length[e] - 1]
    length[e] -= 1
    return uid

@numba.njit(cache=True, inline='always')
def _next_int_nb(bound, seed):
    # Inline copy of the Python _on_arrive JavaRandom.next_int stream.
    if bound & -bound == bound:
        seed = (seed * np.uint64(25214903917) + np.uint64(11)) & np.uint64(0xFFFFFFFFFFFF)
        return (bound * np.int64(seed >> np.uint64(17))) >> 31, seed
    while True:
        seed = (seed * np.uint64(25214903917) + np.uint64(11)) & np.uint64(0xFFFFFFFFFFFF)
        bits = np.int64(seed >> np.uint64(17))
        val = bits % bound
        x = (bits - val + (bound - 1)) & np.int64(0xFFFFFFFF)
        if x >= np.int64(0x80000000):
            x -= np.int64(0x100000000)
        if x >= 0:
            return val, seed

@numba.njit(cache=True, inline='always')
def _north_nb(e, t, link_up, busy, new_ring, back_ring, inf_ring,
              new_head, back_head, inf_head, new_len, back_len, inf_len,
              u_isnew, u_gen, ht, hs, hk, hp, seq, size, eps, net_d, uplink, cap, qn_tot, qb_tot,
              gen_sum_new, gen_sum_back):
    if link_up[e] == 0:
        while inf_len[e] > 0:
            uid = _pop_back(inf_ring, inf_head, inf_len, e, cap)
            if u_isnew[uid] == 1:
                _push_front(new_ring, new_head, new_len, e, cap, uid)
                qn_tot += 1; gen_sum_new[e] += u_gen[uid]
            else:
                _push_front(back_ring, back_head, back_len, e, cap, uid)
                qb_tot += 1; gen_sum_back[e] += u_gen[uid]
        busy[e] = 0
        return seq, size, qn_tot, qb_tot, 0
    if inf_len[e] == 0:
        busy[e] = 0
        return seq, size, qn_tot, qb_tot, 0
    uid = _pop_front(inf_ring, inf_head, inf_len, e, cap)
    busy[e] = 1
    if size >= ht.shape[0]:
        return seq, size, qn_tot, qb_tot, 1
    seq += 1
    size = _hpush(ht, hs, hk, hp, size, t + net_d, seq, 4, e)
    if size >= ht.shape[0]:
        return seq, size, qn_tot, qb_tot, 1
    seq += 1
    size = _hpush(ht, hs, hk, hp, size, t + net_d + uplink, seq, 5, uid)
    return seq, size, qn_tot, qb_tot, 0

@numba.njit(cache=True)
def _merge_grant_nb(limit, which, n_e, link_up, new_ring, back_ring,
                    new_head, back_head, new_len, back_len, cap, u_gen,
                    cur_grant, grant_cnt, qn_tot, qb_tot, mask2d, seg_row):
    # drain_oldest_global equivalent, batched runs (Phase 4-Diag
    # speedup): find the global minimum head by (genTime, edgeIndex,
    # queueOrder[new<back]) and the second minimum over the other
    # queues, then grant the maximal run from the best queue whose
    # genTimes still precede that second head under the same order
    # (queue genTimes are nondecreasing, mirroring the Python batched
    # drain).  The grant sequence is identical to the unit-by-unit
    # rescan; the per-unit grant_cnt capacity check is preserved.
    granted = 0; gn = 0; gb = 0; status = 0
    while granted < limit:
        best_e = -1; best_qo = 0; best_gen = 0.0
        for e in range(n_e):
            if mask2d[seg_row, e] == 0 or link_up[e] == 0:
                continue
            if which != 1 and new_len[e] > 0:
                gt = u_gen[new_ring[e, new_head[e]]]
                if best_e < 0 or gt < best_gen:
                    best_e = e; best_qo = 0; best_gen = gt
            if which != 0 and back_len[e] > 0:
                gt = u_gen[back_ring[e, back_head[e]]]
                if best_e < 0 or gt < best_gen:
                    best_e = e; best_qo = 1; best_gen = gt
        if best_e < 0:
            break
        second_e = -1; second_qo = 0; second_gen = 0.0
        for e in range(n_e):
            if mask2d[seg_row, e] == 0 or link_up[e] == 0:
                continue
            if which != 1 and new_len[e] > 0 and not (e == best_e and best_qo == 0):
                gt = u_gen[new_ring[e, new_head[e]]]
                if second_e < 0 or gt < second_gen:
                    second_e = e; second_qo = 0; second_gen = gt
            if which != 0 and back_len[e] > 0 and not (e == best_e and best_qo == 1):
                gt = u_gen[back_ring[e, back_head[e]]]
                if second_e < 0 or gt < second_gen:
                    second_e = e; second_qo = 1; second_gen = gt
        if best_qo == 0:
            qlen = new_len[best_e]
        else:
            qlen = back_len[best_e]
        max_run = limit - granted
        if max_run > qlen:
            max_run = qlen
        run = 1
        while run < max_run:
            if best_qo == 0:
                pos = new_head[best_e] + run
                ring = new_ring
            else:
                pos = back_head[best_e] + run
                ring = back_ring
            if pos >= cap:
                pos -= cap
            ut = u_gen[ring[best_e, pos]]
            if second_e < 0 or ut < second_gen or (ut == second_gen and (best_e < second_e or (best_e == second_e and best_qo < second_qo))):
                run += 1
            else:
                break
        for _r in range(run):
            if grant_cnt[best_e] >= cur_grant.shape[1]:
                status = 2
                break
            if best_qo == 0:
                uid = _pop_front(new_ring, new_head, new_len, best_e, cap)
                qn_tot -= 1; gn += 1
            else:
                uid = _pop_front(back_ring, back_head, back_len, best_e, cap)
                qb_tot -= 1; gb += 1
            cur_grant[best_e, grant_cnt[best_e]] = uid
            grant_cnt[best_e] += 1
            granted += 1
        if status != 0:
            break
    return granted, gn, gb, qn_tot, qb_tot, status
@numba.njit(cache=True)
def _edge_merge_nb(e, take_limit, new_ring, back_ring,
                   new_head, back_head, new_len, back_len, cap, u_gen,
                   cur_grant, grant_cnt, qn_tot, qb_tot):
    # drain_edge_merged equivalent for one edge: merged oldest-first,
    # exact genTime tie takes NEW (Python: tn <= tb -> new).
    got = 0; gn = 0; gb = 0; status = 0
    while got < take_limit:
        has_new = new_len[e] > 0
        has_back = back_len[e] > 0
        if not has_new and not has_back:
            break
        if has_new and has_back:
            take_new = u_gen[new_ring[e, new_head[e]]] <= u_gen[back_ring[e, back_head[e]]]
        elif has_new:
            take_new = True
        else:
            take_new = False
        if grant_cnt[e] >= cur_grant.shape[1]:
            status = 2
            break
        if take_new:
            uid = _pop_front(new_ring, new_head, new_len, e, cap)
            qn_tot -= 1; gn += 1
        else:
            uid = _pop_front(back_ring, back_head, back_len, e, cap)
            qb_tot -= 1; gb += 1
        cur_grant[e, grant_cnt[e]] = uid
        grant_cnt[e] += 1
        got += 1
    return got, gn, gb, qn_tot, qb_tot, status

@numba.njit(cache=True, inline='always')
def _splitmix_nb(x):
    z = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return (z ^ (z >> np.uint64(31))) & np.uint64(0xFFFFFFFFFFFFFFFF)

@numba.njit(cache=True)
def _housekeeping_nb(tick, ki, mode_imp, ttl_s, delay_ticks, loss_pct, eps, dt,
                     new_ring, back_ring, new_head, back_head, new_len, back_len, cap_r,
                     u_gen, u_live, gen_sum_new, gen_sum_back,
                     gen_new_edge, gen_back_edge, link_up, inf_len,
                     sh_bel, sh_det, sh_first, sh_reconn, sh_newc, sh_backc,
                     sh_headn, sh_headb, sh_meann, sh_meanb, sh_cumnew, sh_cumb,
                     sh_gentick, sh_link, sh_inflight, sh_belchange, sh_downdur,
                     pend_arr, pend_edge, pend_inflight, pend_newc, pend_backc,
                     pend_headn, pend_headb, pend_meann, pend_meanb,
                     pend_cumnew, pend_cumb, pend_link, pend_gentick):
    # ki slots: 4=TICK_START_DONE 5=QN_TOT 6=QB_TOT 25=SHADOW_GEN_TOTAL
    #           28=DROP_TTL_NEW 29=DROP_TTL_BACK 32=PEND_HEAD 33=PEND_TAIL
    #           41=DROP_OFFLINE 42=DROP_ONLINE (diagnostic PLR split)
    if tick <= ki[4]:
        return 0
    ki[4] = tick
    n_e = link_up.shape[0]
    tick_time = np.float64(tick) * dt
    if ttl_s > 0.0:
        threshold = (tick_time + eps) - ttl_s
        for e in range(n_e):
            _expired = 0
            while new_len[e] > 0 and u_gen[new_ring[e, new_head[e]]] < threshold:
                uid = _pop_front(new_ring, new_head, new_len, e, cap_r)
                gen_sum_new[e] -= u_gen[uid]
                u_live[uid] = False
                ki[28] += 1
                ki[5] -= 1
                _expired += 1
            while back_len[e] > 0 and u_gen[back_ring[e, back_head[e]]] < threshold:
                uid = _pop_front(back_ring, back_head, back_len, e, cap_r)
                gen_sum_back[e] -= u_gen[uid]
                u_live[uid] = False
                ki[29] += 1
                ki[6] -= 1
                _expired += 1
            # TTL prefix expiry: classify by link_up[e] at drop time
            # (diagnostic PLR split; ki[41]=offline, ki[42]=online).
            if _expired > 0:
                if link_up[e] == 1:
                    ki[42] += _expired
                else:
                    ki[41] += _expired
    if mode_imp == 0:
        for e in range(n_e):
            nn = new_len[e]; nb = back_len[e]
            if nn > 0:
                headn = u_gen[new_ring[e, new_head[e]]]
                meann = gen_sum_new[e] / np.float64(nn)
            else:
                headn = np.nan; meann = np.nan
            if nb > 0:
                headb = u_gen[back_ring[e, back_head[e]]]
                meanb = gen_sum_back[e] / np.float64(nb)
            else:
                headb = np.nan; meanb = np.nan
            link_snap = link_up[e]
            ki[25] += (gen_new_edge[e] + gen_back_edge[e]) - (sh_cumnew[e] + sh_cumb[e])
            sh_newc[e] = nn; sh_backc[e] = nb
            sh_headn[e] = headn; sh_headb[e] = headb
            sh_meann[e] = meann; sh_meanb[e] = meanb
            sh_cumnew[e] = gen_new_edge[e]; sh_cumb[e] = gen_back_edge[e]
            sh_gentick[e] = tick
            sh_link[e] = link_snap
            sh_inflight[e] = inf_len[e]
            if link_snap == 1:
                if sh_det[e] == 1:
                    sh_reconn[e] = tick_time
                    if sh_first[e] == sh_first[e]:
                        sh_downdur[e] = tick_time - sh_first[e]
                    sh_belchange[e] = tick_time
                    sh_first[e] = np.nan
                sh_bel[e] = 1
                sh_det[e] = 0
            else:
                if sh_det[e] == 0:
                    sh_det[e] = 1
                    sh_first[e] = tick_time
                    sh_belchange[e] = tick_time
                sh_bel[e] = 0
        return 0
    for e in range(n_e):
        if link_up[e] == 0:
            continue
        if loss_pct > 0:
            _h = _splitmix_nb(np.uint64(0x9E3779B97F4A7C15) ^ (np.uint64(tick) * np.uint64(31) + np.uint64(e) * np.uint64(7) + np.uint64(101)))
            if np.int64(_h % np.uint64(10000)) < np.int64(loss_pct) * np.int64(100):
                continue
        tail = ki[33]
        if tail >= pend_arr.shape[0]:
            return 1
        nn = new_len[e]; nb = back_len[e]
        pend_arr[tail] = tick + delay_ticks
        pend_edge[tail] = e
        pend_inflight[tail] = inf_len[e]
        pend_newc[tail] = nn; pend_backc[tail] = nb
        if nn > 0:
            pend_headn[tail] = u_gen[new_ring[e, new_head[e]]]
            pend_meann[tail] = gen_sum_new[e] / np.float64(nn)
        else:
            pend_headn[tail] = np.nan; pend_meann[tail] = np.nan
        if nb > 0:
            pend_headb[tail] = u_gen[back_ring[e, back_head[e]]]
            pend_meanb[tail] = gen_sum_back[e] / np.float64(nb)
        else:
            pend_headb[tail] = np.nan; pend_meanb[tail] = np.nan
        pend_cumnew[tail] = gen_new_edge[e]; pend_cumb[tail] = gen_back_edge[e]
        pend_link[tail] = link_up[e]
        pend_gentick[tail] = tick
        ki[33] = tail + 1
    while ki[32] < ki[33] and pend_arr[ki[32]] <= tick:
        idx = ki[32]
        ki[32] = idx + 1
        e = pend_edge[idx]
        ki[25] += (pend_cumnew[idx] + pend_cumb[idx]) - (sh_cumnew[e] + sh_cumb[e])
        sh_newc[e] = pend_newc[idx]; sh_backc[e] = pend_backc[idx]
        sh_headn[e] = pend_headn[idx]; sh_headb[e] = pend_headb[idx]
        sh_meann[e] = pend_meann[idx]; sh_meanb[e] = pend_meanb[idx]
        sh_cumnew[e] = pend_cumnew[idx]; sh_cumb[e] = pend_cumb[idx]
        sh_gentick[e] = tick
        sh_link[e] = pend_link[idx]
        sh_inflight[e] = pend_inflight[idx]
    for e in range(n_e):
        arrival = sh_gentick[e]
        fresh = False
        if arrival >= 0 and sh_link[e] == 1 and np.float64(tick - arrival) * dt <= 1.0 + 1e-9:
            fresh = True
        if fresh:
            if sh_det[e] == 1:
                sh_reconn[e] = tick_time
                if sh_first[e] == sh_first[e]:
                    sh_downdur[e] = tick_time - sh_first[e]
                sh_belchange[e] = tick_time
            sh_det[e] = 0
            sh_first[e] = np.nan
            sh_bel[e] = 1
        else:
            if sh_det[e] == 0:
                sh_det[e] = 1
                sh_first[e] = tick_time
                sh_belchange[e] = tick_time
            sh_bel[e] = 0
    return 0
@numba.njit(cache=True)
def _merge_grant_shadow_nb(limit, which, n_e, sh_bel, sh_headn, sh_headb,
                           new_ring, back_ring, new_head, back_head,
                           new_len, back_len, cap, cur_grant, grant_cnt,
                           qn_tot, qb_tot, mask2d, seg_row):
    # drain_oldest_global over TwinShadowView (imperfect): frozen shadow
    # heads, strict-< scan (edge asc, new before back) picks ONE best
    # queue; bulk grant of `limit` there, live sink clips actual pops to
    # the live queue length.  Returns ACCOUNTED granted (= limit when a
    # best queue exists, as Python shadow drain returns) plus actual
    # class counts for sink/cum accounting.
    gn = 0; gb = 0; status = 0
    if limit <= 0:
        return 0, gn, gb, qn_tot, qb_tot, status
    best_e = -1; best_qo = 0; best_t = 0.0
    for e in range(n_e):
        if mask2d[seg_row, e] == 0 or sh_bel[e] == 0:
            continue
        if which != 1:
            t = sh_headn[e]
            if t == t and (best_e < 0 or t < best_t):
                best_e = e; best_qo = 0; best_t = t
        if which != 0:
            t = sh_headb[e]
            if t == t and (best_e < 0 or t < best_t):
                best_e = e; best_qo = 1; best_t = t
    if best_e < 0:
        return 0, gn, gb, qn_tot, qb_tot, status
    live_len = new_len[best_e] if best_qo == 0 else back_len[best_e]
    k = limit if limit < live_len else live_len
    if grant_cnt[best_e] + k > cur_grant.shape[1]:
        status = 2
        return limit, gn, gb, qn_tot, qb_tot, status
    for _ in range(k):
        if best_qo == 0:
            uid = _pop_front(new_ring, new_head, new_len, best_e, cap)
            qn_tot -= 1; gn += 1
        else:
            uid = _pop_front(back_ring, back_head, back_len, best_e, cap)
            qb_tot -= 1; gb += 1
        cur_grant[best_e, grant_cnt[best_e]] = uid
        grant_cnt[best_e] += 1
    return limit, gn, gb, qn_tot, qb_tot, status

@numba.njit(cache=True)
def _edge_merge_shadow_nb(e, take_limit, sh_headn, sh_headb,
                          new_ring, back_ring, new_head, back_head,
                          new_len, back_len, cap, cur_grant, grant_cnt,
                          qn_tot, qb_tot):
    # drain_edge_merged over TwinShadowView: frozen shadow heads decide
    # the class (tie -> new); one bulk grant of take_limit to that live
    # queue (sink clips actual pops).  Returns ACCOUNTED take_limit
    # (Python shadow drain returns int(limit)) plus actual counts.
    gn = 0; gb = 0; status = 0
    if take_limit <= 0:
        return 0, gn, gb, qn_tot, qb_tot, status
    tn = sh_headn[e]; tb = sh_headb[e]
    has_new = tn == tn
    has_back = tb == tb
    if not has_new and not has_back:
        return 0, gn, gb, qn_tot, qb_tot, status
    take_new = (not has_back) or (has_new and tn <= tb)
    live_len = new_len[e] if take_new else back_len[e]
    k = take_limit if take_limit < live_len else live_len
    if grant_cnt[e] + k > cur_grant.shape[1]:
        return take_limit, gn, gb, qn_tot, qb_tot, 2
    for _ in range(k):
        if take_new:
            uid = _pop_front(new_ring, new_head, new_len, e, cap)
            qn_tot -= 1; gn += 1
        else:
            uid = _pop_front(back_ring, back_head, back_len, e, cap)
            qb_tot -= 1; gb += 1
        cur_grant[e, grant_cnt[e]] = uid
        grant_cnt[e] += 1
    return take_limit, gn, gb, qn_tot, qb_tot, status
@numba.njit(cache=True)
def _kernel_step_impl(ts_flat, ts_off, out_flat, out_off, base_tokens,
                      ht, hs, hk, hp, u_gen, u_isnew, u_edge, u_live,
                      new_ring, back_ring, inf_ring, new_head, back_head, inf_head,
                      new_len, back_len, inf_len, link_up, busy,
                      grant_pool, grant_edge, grant_start, grant_len, cur_grant, grant_cnt,
                      samples_new, samples_back, drains_arr,
                      d_time, d_delay, d_isnew, tb_time, tb_new, tb_back,
                      gen_new_edge, gen_back_edge, deliv_back_edge, grant_new_edge, grant_back_edge,
                      drain_active, drain_start, gen_sum_new, gen_sum_back,
                      snap_gen_new, snap_gen_back, snap_grant_new, snap_grant_back,
                      snap_sh_new, snap_sh_back, snap_sh_tot, snap_deliv,
                      k_tick_tokens, hist_new, hist_back,
                      sh_bel, sh_det, sh_first, sh_reconn, sh_newc, sh_backc,
                      sh_headn, sh_headb, sh_meann, sh_meanb, sh_cumnew, sh_cumb,
                      sh_gentick, sh_link, sh_inflight, sh_belchange, sh_downdur,
                      pend_arr, pend_edge, pend_inflight, pend_newc, pend_backc,
                      pend_headn, pend_headb, pend_meann, pend_meanb,
                      pend_cumnew, pend_cumb, pend_link, pend_gentick,
                      led_tick, led_rem, ki, kf,
                      seg_code, seg_frac, seg_mask, nseg_arr, max_ticks,
                      rr_cursor_in, drr_cursor_in, drr_deficit, drr_len_in,
                      mode_imp, ttl_s, delay_ticks, loss_pct, grant_delay_s,
                      buffer_cap, stall_flag, w1, knee,
                      eps, sensor, ingest, net_d, uplink, end_s, dt, emit_ptr, drop_cum,
                      seg_p2, seg_p3, seg_dn, seg_db):
    # ki slots: 0 SEQ,1 HEAP_SIZE,2 NEXT_UID,3 TICK_COUNTER,4 TICK_START_DONE,
    # 5 QN_TOT,6 QB_TOT,7 GRANT_POOL_POS,8 GRANT_IDX_COUNT,9 GEN_NEW,10 GEN_BACK,
    # 11 DELIV_NEW,12 DELIV_BACK,13 OUTAGES,14 RESTORES,15 RESN_NEW,16 RESN_BACK,
    # 17 HELD_NEW,18 HELD_BACK,19 DELIV_COUNT,20 DRAIN_COUNT,21 TICKS_DONE,
    # 22 LAST_GN,23 LAST_GB,24 DELIVERED_TOTAL,25 SHADOW_GEN_TOTAL,26 DROP_NEW,
    # 27 DROP_BACK,28 DROP_TTL_NEW,29 DROP_TTL_BACK,30 LEDGER_HEAD,31 LEDGER_TAIL,
    # 32 PEND_HEAD,33 PEND_TAIL,34 FINISHED,35 SEEDED,36 RNG_SEED,37 BACKLOG_PEAK,
    # 38 STATUS,39 DRR_LEN,40 FRESH_MISS_NEW,41 DROP_OFFLINE,42 DROP_ONLINE
    # (diagnostic PLR split by link state at drop time).  kf slots: 0 SUM_NEW,1 SUM_BACK,2 BACKLOG_AREA,
    # 3 DATA_START,4 NOW.
    n_e = link_up.shape[0]
    cap_r = new_ring.shape[1]
    seq = ki[0]
    size = ki[1]
    if ki[35] == 0:
        # Chunked emit feeding (Phase 4-Diag speedup): only each
        # edge's head emit enters the heap; the next emit of that
        # edge is pushed when its head pops.  Emit seqs are the
        # Python edge-major seed seqs (flat index + 1), the outage
        # and tick seqs below follow exactly as in the all-seeded
        # heap, and per-edge timestamps are sorted (checked in
        # _kernel_begin), so the (time, seq) pop order is identical
        # to seeding every emit while the heap stays small.
        seq = ts_off[n_e]
        for e in range(n_e):
            emit_ptr[e] = ts_off[e]
            if ts_off[e + 1] > ts_off[e]:
                ht[size] = ts_flat[ts_off[e]]; hs[size] = ts_off[e] + 1; hk[size] = 0; hp[size] = e
                size += 1
                emit_ptr[e] = ts_off[e] + 1
        for e in range(n_e):
            for j in range(out_off[e], out_off[e + 1]):
                seq += 1
                ht[size] = out_flat[2 * j] + eps; hs[size] = seq; hk[size] = 2; hp[size] = e * 2
                size += 1
                seq += 1
                ht[size] = out_flat[2 * j + 1] + eps; hs[size] = seq; hk[size] = 2; hp[size] = e * 2 + 1
                size += 1
        seq += 1
        ht[size] = eps; hs[size] = seq; hk[size] = 6; hp[size] = 0
        size += 1
        for i in range(size // 2 - 1, -1, -1):
            _sift_down(ht, hs, hk, hp, size, i)
        ki[35] = 1
    rr_state = rr_cursor_in
    drr_state = drr_cursor_in
    ki[39] = drr_len_in
    order_arr = np.empty(n_e if n_e > 0 else 1, dtype=np.int64)
    sub_arr = np.empty(n_e if n_e > 0 else 1, dtype=np.int64)
    pe_w = np.empty(n_e if n_e > 0 else 1, dtype=np.float64)
    pe_alloc = np.empty(n_e if n_e > 0 else 1, dtype=np.int64)
    pe_frac = np.empty(n_e if n_e > 0 else 1, dtype=np.float64)
    pe_bc = np.empty(n_e if n_e > 0 else 1, dtype=np.int64)
    pe_order = np.empty(n_e if n_e > 0 else 1, dtype=np.int64)
    pe_head = np.empty(n_e if n_e > 0 else 1, dtype=np.float64)
    seed_u = np.uint64(ki[36])
    status = 0
    ticks_this = 0
    while size > 0 and status == 0:
        if ticks_this >= max_ticks:
            if hk[0] == 6 or ht[0] > end_s + 1e-9:
                break
        elif ht[0] > end_s + 1e-9:
            ki[34] = 1
            break
        t, _seq_e, kind, pay, size = _hpop(ht, hs, hk, hp, size)
        kf[4] = t
        if kind == 1:  # sendup
            e = pay
            uid = ki[2]
            ki[2] += 1
            if uid >= u_gen.shape[0]:
                status = 1
                break
            is_new = link_up[e]
            u_gen[uid] = t; u_edge[uid] = e; u_isnew[uid] = is_new
            if is_new == 1:
                ki[9] += 1; gen_new_edge[e] += 1
            else:
                ki[10] += 1; gen_back_edge[e] += 1
            if kf[3] < 0.0:
                kf[3] = t
            dropped = False
            if buffer_cap > 0 and (new_len[e] + back_len[e]) >= buffer_cap:
                dropped = True
                # Admission drop: is_new IS link_up[e] at sendup;
                # classify the diagnostic PLR split accordingly.
                if is_new == 1:
                    ki[26] += 1
                    ki[42] += 1
                else:
                    ki[27] += 1
                    ki[41] += 1
            if not dropped:
                u_live[uid] = True
                if is_new == 1:
                    _push_back(new_ring, new_head, new_len, e, cap_r, uid)
                    ki[5] += 1; gen_sum_new[e] += t
                else:
                    _push_back(back_ring, back_head, back_len, e, cap_r, uid)
                    ki[6] += 1; gen_sum_back[e] += t
        elif kind == 5:  # arrive
            uid = pay
            if u_live[uid]:
                u_live[uid] = False
                d = t - u_gen[uid]
                if d < 0.0:
                    d = 0.0
                if ki[19] >= d_time.shape[0]:
                    status = 1
                    break
                d_time[ki[19]] = t; d_delay[ki[19]] = d; d_isnew[ki[19]] = u_isnew[uid]
                ki[19] += 1
                ki[24] += 1
                if ki[30] < ki[31]:
                    led_rem[ki[30]] -= 1
                    if led_rem[ki[30]] <= 0:
                        ki[30] += 1
                if u_isnew[uid] == 1:
                    ki[15] += 1
                    if ki[17] < 12000:
                        samples_new[ki[17]] = d; ki[17] += 1
                    else:
                        _j, seed_u = _next_int_nb(ki[15], seed_u)
                        if _j < 12000:
                            samples_new[_j] = d
                    ki[11] += 1; kf[0] += d
                    if d > 1.0:
                        ki[40] += 1
                else:
                    ki[16] += 1
                    if ki[18] < 12000:
                        samples_back[ki[18]] = d; ki[18] += 1
                    else:
                        _j, seed_u = _next_int_nb(ki[16], seed_u)
                        if _j < 12000:
                            samples_back[_j] = d
                    ki[12] += 1; kf[1] += d; deliv_back_edge[u_edge[uid]] += 1
        elif kind == 6:  # tick
            tick = ki[3]
            status = _housekeeping_nb(tick, ki, mode_imp, ttl_s, delay_ticks, loss_pct, eps, dt,
                                       new_ring, back_ring, new_head, back_head, new_len, back_len, cap_r,
                                       u_gen, u_live, gen_sum_new, gen_sum_back,
                                       gen_new_edge, gen_back_edge, link_up, inf_len,
                                       sh_bel, sh_det, sh_first, sh_reconn, sh_newc, sh_backc,
                                       sh_headn, sh_headb, sh_meann, sh_meanb, sh_cumnew, sh_cumb,
                                       sh_gentick, sh_link, sh_inflight, sh_belchange, sh_downdur,
                                       pend_arr, pend_edge, pend_inflight, pend_newc, pend_backc,
                                       pend_headn, pend_headb, pend_meann, pend_meanb,
                                       pend_cumnew, pend_cumb, pend_link, pend_gentick)
            if status != 0:
                break
            tidx = tick
            if tidx >= base_tokens.shape[0]:
                tidx = base_tokens.shape[0] - 1
            base = base_tokens[tidx]
            tokens = base
            if stall_flag == 1 and base > 0:
                paused = False
                for lag in range(3):
                    tt = tick - lag
                    if tt < 0:
                        continue
                    _end = tt if tt < tick else tick
                    _start = tt - w1
                    if _start < 0:
                        _start = 0
                    if _end <= _start:
                        wr = 0.0
                    else:
                        _s = 0.0
                        for _i in range(_start, _end):
                            _s += np.float64(hist_back[_i])
                        wr = _s / (np.float64(w1) * dt)
                    if wr > knee and (_splitmix_nb(np.uint64(tt) ^ np.uint64(0x51AB)) % np.uint64(250)) == np.uint64(0):
                        paused = True
                        break
                if paused:
                    tokens = 0
                else:
                    _start = tick - w1
                    if _start < 0:
                        _start = 0
                    if tick <= _start:
                        wr = 0.0
                    else:
                        _s = 0.0
                        for _i in range(_start, tick):
                            _s += np.float64(hist_back[_i])
                        wr = _s / (np.float64(w1) * dt)
                    if wr > knee:
                        factor = 1.0 / (1.0 + (wr - knee) / knee)
                        tokens = np.int64(np.floor(np.float64(base) * factor + 0.5))
            for e in range(n_e):
                snap_gen_new[tick, e] = gen_new_edge[e]
                snap_gen_back[tick, e] = gen_back_edge[e]
                snap_grant_new[tick, e] = grant_new_edge[e]
                snap_grant_back[tick, e] = grant_back_edge[e]
                snap_sh_new[tick, e] = sh_cumnew[e]
                snap_sh_back[tick, e] = sh_cumb[e]
                grant_cnt[e] = 0
            snap_sh_tot[tick] = ki[25]
            snap_deliv[tick] = ki[24]
            k_tick_tokens[tick] = tokens
            g_new = 0; g_back = 0
            remaining = tokens
            for seg in range(nseg_arr[ticks_this]):
                code = seg_code[ticks_this, seg]
                frac = seg_frac[ticks_this, seg]
                if code == 5:
                    m = 0
                    for e in range(n_e):
                        if seg_mask[ticks_this, seg, e] == 1:
                            sub_arr[m] = e
                            m += 1
                    if m > 0 and ki[39] != m:
                        drr_state = drr_state % m
                        ki[39] = m
                    if remaining <= 0 or m == 0:
                        continue
                    active_count = 0
                    for p in range(m):
                        e = sub_arr[p]
                        if mode_imp == 1:
                            _act = sh_bel[e] == 1 and (sh_newc[e] + sh_backc[e]) > 0
                        else:
                            _act = link_up[e] == 1 and (new_len[e] + back_len[e]) > 0
                        if _act:
                            active_count += 1
                    if active_count == 0:
                        continue
                    quantum = remaining // active_count
                    if quantum < 1:
                        quantum = 1
                    while True:
                        progress = False
                        start_cursor = drr_state
                        last_granted = -1
                        for k in range(m):
                            pos = (start_cursor + k) % m
                            e = sub_arr[pos]
                            if remaining <= 0:
                                break
                            if mode_imp == 1:
                                _inact = sh_bel[e] == 0 or (sh_newc[e] + sh_backc[e]) == 0
                            else:
                                _inact = link_up[e] == 0 or (new_len[e] + back_len[e]) == 0
                            if _inact:
                                drr_deficit[pos] = 0
                                continue
                            drr_deficit[pos] += quantum
                            take = drr_deficit[pos] if drr_deficit[pos] < remaining else remaining
                            if mode_imp == 1:
                                got, _gn, _gb, ki[5], ki[6], status = _edge_merge_shadow_nb(
                                    e, take, sh_headn, sh_headb, new_ring, back_ring, new_head, back_head,
                                    new_len, back_len, cap_r, cur_grant, grant_cnt, ki[5], ki[6])
                            else:
                                got, _gn, _gb, ki[5], ki[6], status = _edge_merge_nb(
                                    e, take, new_ring, back_ring, new_head, back_head,
                                    new_len, back_len, cap_r, u_gen, cur_grant, grant_cnt, ki[5], ki[6])
                            g_new += _gn; g_back += _gb
                            if status != 0:
                                break
                            drr_deficit[pos] -= got
                            remaining -= got
                            if got > 0:
                                progress = True
                                last_granted = pos
                        if status != 0:
                            break
                        if last_granted >= 0:
                            drr_state = (last_granted + 1) % m
                        if not progress:
                            break
                    if status != 0:
                        break
                    continue
                if remaining <= 0:
                    break
                if code == 1:
                    m = 0
                    for e in range(n_e):
                        if seg_mask[ticks_this, seg, e] == 1:
                            sub_arr[m] = e
                            m += 1
                    if m == 0:
                        continue
                    order_len = 0
                    for k in range(m):
                        pos = (rr_state + k) % m
                        e = sub_arr[pos]
                        if mode_imp == 1:
                            _act = sh_bel[e] == 1 and (sh_newc[e] + sh_backc[e]) > 0
                        else:
                            _act = link_up[e] == 1 and (new_len[e] + back_len[e]) > 0
                        if _act:
                            order_arr[order_len] = pos
                            order_len += 1
                    if order_len == 0:
                        continue
                    last_granted = -1
                    while remaining > 0:
                        granted_pass = 0
                        share = remaining // order_len
                        if share < 1:
                            share = 1
                        for oi in range(order_len):
                            if remaining <= 0:
                                break
                            pos = order_arr[oi]
                            e = sub_arr[pos]
                            if mode_imp == 1:
                                _inact = sh_bel[e] == 0 or (sh_newc[e] + sh_backc[e]) == 0
                            else:
                                _inact = link_up[e] == 0 or (new_len[e] + back_len[e]) == 0
                            if _inact:
                                continue
                            take = share if share < remaining else remaining
                            if mode_imp == 1:
                                got, _gn, _gb, ki[5], ki[6], status = _edge_merge_shadow_nb(
                                    e, take, sh_headn, sh_headb, new_ring, back_ring, new_head, back_head,
                                    new_len, back_len, cap_r, cur_grant, grant_cnt, ki[5], ki[6])
                            else:
                                got, _gn, _gb, ki[5], ki[6], status = _edge_merge_nb(
                                    e, take, new_ring, back_ring, new_head, back_head,
                                    new_len, back_len, cap_r, u_gen, cur_grant, grant_cnt, ki[5], ki[6])
                            g_new += _gn; g_back += _gb
                            if status != 0:
                                break
                            remaining -= got
                            granted_pass += got
                            if got > 0:
                                last_granted = pos
                        if status != 0 or granted_pass == 0:
                            break
                    if status == 0 and last_granted >= 0:
                        rr_state = (last_granted + 1) % m
                    if status != 0:
                        break
                    continue
                if code == 7:
                    # bufaware == BufAwarePolicy.allocate on this
                    # segment: quota = min(remaining,
                    # floor(0.5*remaining+0.5)); segment edges with
                    # backCount > 0 (shadow counts in imperfect
                    # mode, live otherwise) ordered by occupancy
                    # desc (count/buffer_cap if buffer_cap > 0 else
                    # count), tie edgeIndex asc; BACK grants per
                    # edge up to quota (accounted takes, live pops
                    # clipped in imperfect mode); then NEW remainder.
                    quota7 = np.int64(np.floor(0.5 * np.float64(remaining) + 0.5))
                    if quota7 > remaining:
                        quota7 = remaining
                    if quota7 < 0:
                        quota7 = np.int64(0)
                    m7 = 0
                    for e in range(n_e):
                        if seg_mask[ticks_this, seg, e] == 1:
                            sub_arr[m7] = e
                            m7 += 1
                    for a7 in range(1, m7):
                        e7 = sub_arr[a7]
                        if mode_imp == 1:
                            _bc7 = sh_backc[e7]
                        else:
                            _bc7 = back_len[e7]
                        if buffer_cap > 0:
                            _occ7 = np.float64(_bc7) / np.float64(buffer_cap)
                        else:
                            _occ7 = np.float64(_bc7)
                        b7 = a7 - 1
                        while b7 >= 0:
                            _pe7 = sub_arr[b7]
                            if mode_imp == 1:
                                _pbc7 = sh_backc[_pe7]
                            else:
                                _pbc7 = back_len[_pe7]
                            if buffer_cap > 0:
                                _pocc7 = np.float64(_pbc7) / np.float64(buffer_cap)
                            else:
                                _pocc7 = np.float64(_pbc7)
                            if _pocc7 < _occ7 or (_pocc7 == _occ7 and _pe7 > e7):
                                sub_arr[b7 + 1] = _pe7
                                b7 -= 1
                            else:
                                break
                        sub_arr[b7 + 1] = e7
                    acct7 = np.int64(0)
                    quota_rem7 = quota7
                    for p7 in range(m7):
                        if quota_rem7 <= 0:
                            break
                        e = sub_arr[p7]
                        if mode_imp == 1:
                            if sh_bel[e] == 0:
                                continue
                            _bcnt7 = sh_backc[e]
                        else:
                            if link_up[e] == 0:
                                continue
                            _bcnt7 = back_len[e]
                        if _bcnt7 <= 0:
                            continue
                        take7 = quota_rem7 if quota_rem7 < _bcnt7 else _bcnt7
                        _klive7 = back_len[e]
                        k7 = take7 if take7 < _klive7 else _klive7
                        if grant_cnt[e] + k7 > cur_grant.shape[1]:
                            status = 2
                            break
                        for _u7 in range(k7):
                            uid7 = _pop_front(back_ring, back_head, back_len, e, cap_r)
                            ki[6] -= 1
                            g_back += 1
                            cur_grant[e, grant_cnt[e]] = uid7
                            grant_cnt[e] += 1
                        acct7 += take7
                        quota_rem7 -= take7
                    if status != 0:
                        break
                    rem7 = remaining - acct7
                    if rem7 > 0:
                        if mode_imp == 1:
                            _g7, _gn7, _gb7, ki[5], ki[6], status = _merge_grant_shadow_nb(
                                rem7, 0, n_e, sh_bel, sh_headn, sh_headb, new_ring, back_ring,
                                new_head, back_head, new_len, back_len, cap_r, cur_grant, grant_cnt,
                                ki[5], ki[6], seg_mask[ticks_this], seg)
                        else:
                            _g7, _gn7, _gb7, ki[5], ki[6], status = _merge_grant_nb(
                                rem7, 0, n_e, link_up, new_ring, back_ring, new_head, back_head,
                                new_len, back_len, cap_r, u_gen, cur_grant, grant_cnt, ki[5], ki[6],
                                seg_mask[ticks_this], seg)
                        g_new += _gn7
                        g_back += _gb7
                        acct7 += _g7
                    remaining -= acct7
                    if status != 0:
                        break
                    continue
                if code == 8:
                    # param_edge == ParamEdgePolicy.allocate on this
                    # segment: rb = frac, beta_occ = seg_p2,
                    # beta_age = seg_p3.  quota = min(remaining,
                    # floor(rb*remaining+0.5)); candidates are segment
                    # edges connected (believed-up in imperfect mode)
                    # with backCount > 0 (shadow counts in imperfect
                    # mode, live otherwise).  w_i = max(0,1-bo-ba)
                    # w_i = 1.0 + bo*20*occ_i^4 + ba*log1p(age_b_i)/4
                    # (additive decoupling; bo=ba=0 => uniform)
                    # occ_i = bc/buffer_cap if buffer_cap>0 else
                    # bc/1200, age_b_i = max(0, t-headBack) else 0.
                    # raw_i = quota*w_i/sumW, base_i = floor(raw_i),
                    # alloc_i = min(base_i, bc_i); remainder POST-CAP
                    # quota-sum(alloc_i) in ONE pass by frac desc,
                    # tie edgeIndex asc, +1 while alloc_i < bc_i
                    # (Java semantics).  sumW<=0 -> equal weights
                    # w_i=1, sumW=candidate count (Java fallback).
                    # Phase1 BACK alloc_i (live pops clipped in
                    # imperfect mode; accounted = requested alloc_i).
                    # Phase2 NEW proportional C2 (see below),
                    # Phase3 BACK oldest-global spillover.
                    _rb8 = frac
                    _bo8 = seg_p2[ticks_this, seg]
                    _ba8 = seg_p3[ticks_this, seg]
                    quota8 = np.int64(np.floor(_rb8 * np.float64(remaining) + 0.5))
                    if quota8 > remaining:
                        quota8 = remaining
                    if quota8 < 0:
                        quota8 = np.int64(0)
                    m8 = 0
                    sumw8 = 0.0
                    for e in range(n_e):
                        if seg_mask[ticks_this, seg, e] == 0:
                            continue
                        if mode_imp == 1:
                            if sh_bel[e] == 0:
                                continue
                            _bc8 = sh_backc[e]
                            _hb8 = sh_headb[e]
                        else:
                            if link_up[e] == 0:
                                continue
                            _bc8 = back_len[e]
                            if _bc8 > 0:
                                _hb8 = u_gen[back_ring[e, back_head[e]]]
                            else:
                                _hb8 = np.nan
                        if _bc8 <= 0:
                            continue
                        if _hb8 == _hb8:
                            _age8 = t - _hb8
                            if _age8 < 0.0:
                                _age8 = 0.0
                        else:
                            _age8 = 0.0
                        if buffer_cap > 0:
                            _occ8 = np.float64(_bc8) / np.float64(buffer_cap)
                        else:
                            _occ8 = np.float64(_bc8) / 1200.0
                        _w8 = (1.0 + _bo8 * 20.0 * _occ8 * _occ8 * _occ8 * _occ8 + _ba8 * np.log1p(_age8) / 4.0) * math.exp(seg_db[ticks_this, seg, e])
                        sub_arr[m8] = e
                        pe_w[m8] = _w8
                        pe_bc[m8] = _bc8
                        pe_alloc[m8] = np.int64(0)
                        pe_frac[m8] = 0.0
                        pe_order[m8] = m8
                        sumw8 += _w8
                        m8 += 1
                    acct8 = np.int64(0)
                    if sumw8 <= 0.0 and m8 > 0:
                        for i8 in range(m8):
                            pe_w[i8] = 1.0
                        sumw8 = np.float64(m8)
                    if quota8 > 0 and m8 > 0 and sumw8 > 0.0:
                        used8 = np.int64(0)
                        for i8 in range(m8):
                            _raw8 = np.float64(quota8) * pe_w[i8] / sumw8
                            _fl8 = np.floor(_raw8)
                            _b8 = np.int64(_fl8)
                            pe_frac[i8] = _raw8 - _fl8
                            pe_alloc[i8] = _b8 if _b8 < pe_bc[i8] else pe_bc[i8]
                            used8 += pe_alloc[i8]
                        rem8 = quota8 - used8  # POST-CAP (Java)
                        if rem8 > 0:
                            for a8 in range(1, m8):
                                _ci8 = pe_order[a8]
                                _ce8 = sub_arr[_ci8]
                                _cf8 = pe_frac[_ci8]
                                _bidx8 = a8 - 1
                                while _bidx8 >= 0:
                                    _oi8 = pe_order[_bidx8]
                                    _oe8 = sub_arr[_oi8]
                                    _of8 = pe_frac[_oi8]
                                    if _of8 < _cf8 or (_of8 == _cf8 and _oe8 > _ce8):
                                        pe_order[_bidx8 + 1] = _oi8
                                        _bidx8 -= 1
                                    else:
                                        break
                                pe_order[_bidx8 + 1] = _ci8
                            for oi8 in range(m8):
                                if rem8 <= 0:
                                    break
                                _ii8 = pe_order[oi8]
                                if pe_alloc[_ii8] < pe_bc[_ii8]:
                                    pe_alloc[_ii8] += 1
                                    rem8 -= 1
                    for i8 in range(m8):
                        _a8 = pe_alloc[i8]
                        if _a8 <= 0:
                            continue
                        e = sub_arr[i8]
                        _klive8 = back_len[e]
                        _k8 = _a8 if _a8 < _klive8 else _klive8
                        if grant_cnt[e] + _k8 > cur_grant.shape[1]:
                            status = 2
                            break
                        for _u8 in range(_k8):
                            uid8 = _pop_front(back_ring, back_head, back_len, e, cap_r)
                            ki[6] -= 1
                            g_back += 1
                            cur_grant[e, grant_cnt[e]] = uid8
                            grant_cnt[e] += 1
                        acct8 += _a8
                    if status != 0:
                        break
                    _rem8 = remaining - acct8
                    _acctn8 = np.int64(0)
                    # C2 Phase2: proportional NEW allocation over
                    # segment candidates (mirror ParamEdgePolicy):
                    # occN=(nc+bc)/cap (0 if cap<=0), age_n from new
                    # head, w=(1+4*age_n)+bo*40*occN^4, floor +
                    # post-cap largest-remainder capped at nc,
                    # sink grants per candidate, snapshot-fill rollover NEW.
                    mn8n = 0
                    sumwn8 = 0.0
                    if _rem8 > 0:
                        for e in range(n_e):
                            if seg_mask[ticks_this, seg, e] == 0:
                                continue
                            if mode_imp == 1:
                                if sh_bel[e] == 0:
                                    continue
                                _nc8n = sh_newc[e]; _bc8n = sh_backc[e]; _hn8n = sh_headn[e]
                            else:
                                if link_up[e] == 0:
                                    continue
                                _nc8n = new_len[e]; _bc8n = back_len[e]
                                if _nc8n > 0:
                                    _hn8n = u_gen[new_ring[e, new_head[e]]]
                                else:
                                    _hn8n = np.nan
                            if _nc8n <= 0:
                                continue
                            if _hn8n == _hn8n:
                                _agen8 = t - _hn8n
                                if _agen8 < 0.0:
                                    _agen8 = 0.0
                            else:
                                _agen8 = 0.0
                            if buffer_cap > 0:
                                _occn8 = np.float64(_nc8n + _bc8n) / np.float64(buffer_cap)
                            else:
                                _occn8 = 0.0
                            _wn8 = ((1.0 + 4.0 * _agen8) + _bo8 * 40.0 * _occn8 * _occn8 * _occn8 * _occn8) * math.exp(seg_dn[ticks_this, seg, e])
                            sub_arr[mn8n] = e
                            pe_w[mn8n] = _wn8
                            pe_bc[mn8n] = _nc8n
                            pe_alloc[mn8n] = np.int64(0)
                            pe_frac[mn8n] = 0.0
                            pe_order[mn8n] = mn8n
                            pe_head[mn8n] = _hn8n
                            sumwn8 += _wn8
                            mn8n += 1
                    if _rem8 > 0 and mn8n == 0:
                        if mode_imp == 1:
                            _g8, _gn8, _gb8, ki[5], ki[6], status = _merge_grant_shadow_nb(
                                _rem8, 0, n_e, sh_bel, sh_headn, sh_headb, new_ring, back_ring,
                                new_head, back_head, new_len, back_len, cap_r, cur_grant, grant_cnt,
                                ki[5], ki[6], seg_mask[ticks_this], seg)
                        else:
                            _g8, _gn8, _gb8, ki[5], ki[6], status = _merge_grant_nb(
                                _rem8, 0, n_e, link_up, new_ring, back_ring, new_head, back_head,
                                new_len, back_len, cap_r, u_gen, cur_grant, grant_cnt, ki[5], ki[6],
                                seg_mask[ticks_this], seg)
                        g_new += _gn8
                        g_back += _gb8
                        _acctn8 = _g8
                    elif _rem8 > 0:
                        if sumwn8 <= 0.0:
                            for i8 in range(mn8n):
                                pe_w[i8] = 1.0
                            sumwn8 = np.float64(mn8n)
                        usedn8 = np.int64(0)
                        for i8 in range(mn8n):
                            _rawn8 = np.float64(_rem8) * pe_w[i8] / sumwn8
                            _fln8 = np.floor(_rawn8)
                            _bn8 = np.int64(_fln8)
                            pe_frac[i8] = _rawn8 - _fln8
                            pe_alloc[i8] = _bn8 if _bn8 < pe_bc[i8] else pe_bc[i8]
                            usedn8 += pe_alloc[i8]
                        remn8 = _rem8 - usedn8  # POST-CAP
                        if remn8 > 0:
                            for a8 in range(1, mn8n):
                                _ci8 = pe_order[a8]
                                _ce8 = sub_arr[_ci8]
                                _cf8 = pe_frac[_ci8]
                                _bidx8 = a8 - 1
                                while _bidx8 >= 0:
                                    _oi8 = pe_order[_bidx8]
                                    _oe8 = sub_arr[_oi8]
                                    _of8 = pe_frac[_oi8]
                                    if _of8 < _cf8 or (_of8 == _cf8 and _oe8 > _ce8):
                                        pe_order[_bidx8 + 1] = _oi8
                                        _bidx8 -= 1
                                    else:
                                        break
                                pe_order[_bidx8 + 1] = _ci8
                            for oi8 in range(mn8n):
                                if remn8 <= 0:
                                    break
                                _ii8 = pe_order[oi8]
                                if pe_alloc[_ii8] < pe_bc[_ii8]:
                                    pe_alloc[_ii8] += 1
                                    remn8 -= 1
                        acctn8 = np.int64(0)
                        for i8 in range(mn8n):
                            _an8 = pe_alloc[i8]
                            if _an8 <= 0:
                                continue
                            e = sub_arr[i8]
                            _kliven8 = new_len[e]
                            _kn8 = _an8 if _an8 < _kliven8 else _kliven8
                            if grant_cnt[e] + _kn8 > cur_grant.shape[1]:
                                status = 2
                                break
                            for _un8 in range(_kn8):
                                uidn8 = _pop_front(new_ring, new_head, new_len, e, cap_r)
                                ki[5] -= 1
                                g_new += 1
                                cur_grant[e, grant_cnt[e]] = uidn8
                                grant_cnt[e] += 1
                            acctn8 += _an8
                        if status == 0:
                            _left8 = _rem8 - acctn8
                            if _left8 > 0:
                                # Snapshot-fill rollover (mirror Python):
                                # order candidates by (snapshot head asc,
                                # edge asc), NaN heads last; fill each up
                                # to remaining_i = snapNc_i - alloc_i.
                                for a8 in range(mn8n):
                                    pe_order[a8] = a8
                                for a8 in range(1, mn8n):
                                    _ci8 = pe_order[a8]
                                    _ch8 = pe_head[_ci8]; _ce8 = sub_arr[_ci8]
                                    _bidx8 = a8 - 1
                                    while _bidx8 >= 0:
                                        _oi8 = pe_order[_bidx8]
                                        _oh8 = pe_head[_oi8]; _oe8 = sub_arr[_oi8]
                                        _oi_after = (_oh8 != _oh8 and _ch8 == _ch8) or (_oh8 == _oh8 and _ch8 == _ch8 and (_oh8 > _ch8 or (_oh8 == _ch8 and _oe8 > _ce8)))
                                        if _oi_after:
                                            pe_order[_bidx8 + 1] = _oi8
                                            _bidx8 -= 1
                                        else:
                                            break
                                    pe_order[_bidx8 + 1] = _ci8
                                for oi8 in range(mn8n):
                                    if _left8 <= 0:
                                        break
                                    _ii8 = pe_order[oi8]
                                    _rem_i8 = pe_bc[_ii8] - pe_alloc[_ii8]
                                    if _rem_i8 <= 0:
                                        continue
                                    _g8r = _rem_i8 if _rem_i8 < _left8 else _left8
                                    e = sub_arr[_ii8]
                                    _kliven8 = new_len[e]
                                    _kn8 = _g8r if _g8r < _kliven8 else _kliven8
                                    if grant_cnt[e] + _kn8 > cur_grant.shape[1]:
                                        status = 2
                                        break
                                    for _un8 in range(_kn8):
                                        uidn8 = _pop_front(new_ring, new_head, new_len, e, cap_r)
                                        ki[5] -= 1
                                        g_new += 1
                                        cur_grant[e, grant_cnt[e]] = uidn8
                                        grant_cnt[e] += 1
                                    acctn8 += _g8r
                                    _left8 -= _g8r
                        _acctn8 = acctn8
                    if status != 0:
                        break
                    _rem2_8 = remaining - acct8 - _acctn8
                    _acctb8 = np.int64(0)
                    if _rem2_8 > 0:
                        if mode_imp == 1:
                            _g8b, _gn8b, _gb8b, ki[5], ki[6], status = _merge_grant_shadow_nb(
                                _rem2_8, 1, n_e, sh_bel, sh_headn, sh_headb, new_ring, back_ring,
                                new_head, back_head, new_len, back_len, cap_r, cur_grant, grant_cnt,
                                ki[5], ki[6], seg_mask[ticks_this], seg)
                        else:
                            _g8b, _gn8b, _gb8b, ki[5], ki[6], status = _merge_grant_nb(
                                _rem2_8, 1, n_e, link_up, new_ring, back_ring, new_head, back_head,
                                new_len, back_len, cap_r, u_gen, cur_grant, grant_cnt, ki[5], ki[6],
                                seg_mask[ticks_this], seg)
                        g_new += _gn8b
                        g_back += _gb8b
                        _acctb8 = _g8b
                    remaining -= acct8 + _acctn8 + _acctb8
                    if status != 0:
                        break
                    continue
                if code == 0:
                    if mode_imp == 1:
                        _g, _gn, _gb, ki[5], ki[6], status = _merge_grant_shadow_nb(
                            remaining, 2, n_e, sh_bel, sh_headn, sh_headb, new_ring, back_ring,
                            new_head, back_head, new_len, back_len, cap_r, cur_grant, grant_cnt,
                            ki[5], ki[6], seg_mask[ticks_this], seg)
                    else:
                        _g, _gn, _gb, ki[5], ki[6], status = _merge_grant_nb(
                            remaining, 2, n_e, link_up, new_ring, back_ring, new_head, back_head,
                            new_len, back_len, cap_r, u_gen, cur_grant, grant_cnt, ki[5], ki[6],
                            seg_mask[ticks_this], seg)
                    g_new += _gn; g_back += _gb
                    remaining -= _g
                else:
                    if code == 2 or code == 3 or code == 4:
                        quota = np.int64(np.floor(frac * np.float64(remaining) + 0.5))
                    else:
                        quota = np.int64(np.round(frac * np.float64(remaining)))
                    if quota > remaining:
                        quota = remaining
                    if quota < 0:
                        quota = 0
                    if mode_imp == 1:
                        gb_total, _gn1, _gb1, ki[5], ki[6], status = _merge_grant_shadow_nb(
                            quota, 1, n_e, sh_bel, sh_headn, sh_headb, new_ring, back_ring,
                            new_head, back_head, new_len, back_len, cap_r, cur_grant, grant_cnt,
                            ki[5], ki[6], seg_mask[ticks_this], seg)
                    else:
                        gb_total, _gn1, _gb1, ki[5], ki[6], status = _merge_grant_nb(
                            quota, 1, n_e, link_up, new_ring, back_ring, new_head, back_head,
                            new_len, back_len, cap_r, u_gen, cur_grant, grant_cnt, ki[5], ki[6],
                            seg_mask[ticks_this], seg)
                    g_new += _gn1; g_back += _gb1
                    granted_seg = gb_total
                    if status == 0:
                        if mode_imp == 1:
                            _g2, _gn2, _gb2, ki[5], ki[6], status = _merge_grant_shadow_nb(
                                remaining - gb_total, 0, n_e, sh_bel, sh_headn, sh_headb, new_ring, back_ring,
                                new_head, back_head, new_len, back_len, cap_r, cur_grant, grant_cnt,
                                ki[5], ki[6], seg_mask[ticks_this], seg)
                        else:
                            _g2, _gn2, _gb2, ki[5], ki[6], status = _merge_grant_nb(
                                remaining - gb_total, 0, n_e, link_up, new_ring, back_ring, new_head, back_head,
                                new_len, back_len, cap_r, u_gen, cur_grant, grant_cnt, ki[5], ki[6],
                                seg_mask[ticks_this], seg)
                        g_new += _gn2; g_back += _gb2
                        granted_seg += _g2
                    remaining -= granted_seg
                if status != 0:
                    break
            if status != 0:
                break
            hist_new[tick] = g_new; hist_back[tick] = g_back
            ki[22] = g_new; ki[23] = g_back
            total_granted = g_new + g_back
            if total_granted > 0:
                if ki[31] >= led_tick.shape[0]:
                    status = 5
                    break
                led_tick[ki[31]] = tick; led_rem[ki[31]] = total_granted; ki[31] += 1
            for e in range(n_e):
                c = grant_cnt[e]
                if c > 0:
                    if ki[7] + c > grant_pool.shape[0] or ki[8] >= grant_edge.shape[0] or size >= ht.shape[0]:
                        status = 3
                        break
                    grant_edge[ki[8]] = e
                    grant_start[ki[8]] = ki[7]
                    grant_len[ki[8]] = c
                    for k in range(c):
                        _u = cur_grant[e, k]
                        grant_pool[ki[7] + k] = _u
                        if u_isnew[_u] == 1:
                            grant_new_edge[e] += 1
                            gen_sum_new[e] -= u_gen[_u]
                        else:
                            grant_back_edge[e] += 1
                            gen_sum_back[e] -= u_gen[_u]
                    ki[7] += c
                    seq += 1
                    size = _hpush(ht, hs, hk, hp, size, t + eps + grant_delay_s, seq, 3, ki[8])
                    ki[8] += 1
            if status != 0:
                break
            tot = ki[5] + ki[6]
            kf[2] += np.float64(tot) * dt
            if tot > ki[37]:
                ki[37] = tot
            for e in range(n_e):
                if drain_active[e] == 1 and new_len[e] == 0 and back_len[e] == 0:
                    dv = t - drain_start[e]
                    if dv < 0.0:
                        dv = 0.0
                    drains_arr[ki[20]] = dv
                    kf[5] += dv
                    ki[20] += 1
                    drain_active[e] = 0
            tb_time[tick] = t; tb_new[tick] = ki[5]; tb_back[tick] = ki[6]
            drop_cum[tick] = ki[26] + ki[27] + ki[28] + ki[29]
            ki[3] = tick + 1
            ki[21] += 1
            ticks_this += 1
            if size >= ht.shape[0]:
                status = 1
                break
            seq += 1
            size = _hpush(ht, hs, hk, hp, size, t + dt, seq, 6, 0)
        elif kind == 0:  # emit
            e = pay
            if size >= ht.shape[0]:
                status = 1
                break
            seq += 1
            size = _hpush(ht, hs, hk, hp, size, t + sensor + ingest, seq, 1, e)
            _nxt = emit_ptr[e]
            if _nxt < ts_off[e + 1]:
                if size >= ht.shape[0]:
                    status = 1
                    break
                size = _hpush(ht, hs, hk, hp, size, ts_flat[_nxt], _nxt + 1, 0, e)
                emit_ptr[e] = _nxt + 1
        elif kind == 2:  # link
            e = pay // 2
            up = pay % 2
            if link_up[e] != up:
                link_up[e] = up
                if up == 1:
                    if new_len[e] + back_len[e] + inf_len[e] > 0:
                        ki[14] += 1
                        drain_active[e] = 1
                        drain_start[e] = t
                    if inf_len[e] > 0:
                        if size >= ht.shape[0]:
                            status = 1
                            break
                        seq += 1
                        size = _hpush(ht, hs, hk, hp, size, t + eps, seq, 4, e)
                else:
                    ki[13] += 1
        elif kind == 3:  # grant
            e = grant_edge[pay]
            start = grant_start[pay]
            ln = grant_len[pay]
            if link_up[e] == 0:
                for k in range(ln - 1, -1, -1):
                    uid = grant_pool[start + k]
                    if u_isnew[uid] == 1:
                        _push_front(new_ring, new_head, new_len, e, cap_r, uid)
                        ki[5] += 1; gen_sum_new[e] += u_gen[uid]
                    else:
                        _push_front(back_ring, back_head, back_len, e, cap_r, uid)
                        ki[6] += 1; gen_sum_back[e] += u_gen[uid]
            else:
                for k in range(ln):
                    _push_back(inf_ring, inf_head, inf_len, e, cap_r, grant_pool[start + k])
                if busy[e] == 0:
                    seq, size, ki[5], ki[6], _st = _north_nb(
                        e, t, link_up, busy, new_ring, back_ring, inf_ring,
                        new_head, back_head, inf_head, new_len, back_len, inf_len,
                        u_isnew, u_gen, ht, hs, hk, hp, seq, size, eps, net_d, uplink, cap_r, ki[5], ki[6],
                        gen_sum_new, gen_sum_back)
                    if _st != 0:
                        status = _st
                        break
        elif kind == 4:  # north
            e = pay
            seq, size, ki[5], ki[6], _st = _north_nb(
                e, t, link_up, busy, new_ring, back_ring, inf_ring,
                new_head, back_head, inf_head, new_len, back_len, inf_len,
                u_isnew, u_gen, ht, hs, hk, hp, seq, size, eps, net_d, uplink, cap_r, ki[5], ki[6],
                gen_sum_new, gen_sum_back)
            if _st != 0:
                status = _st
                break
    if status == 0:
        status = _housekeeping_nb(ki[3], ki, mode_imp, ttl_s, delay_ticks, loss_pct, eps, dt,
                                  new_ring, back_ring, new_head, back_head, new_len, back_len, cap_r,
                                  u_gen, u_live, gen_sum_new, gen_sum_back,
                                  gen_new_edge, gen_back_edge, link_up, inf_len,
                                  sh_bel, sh_det, sh_first, sh_reconn, sh_newc, sh_backc,
                                  sh_headn, sh_headb, sh_meann, sh_meanb, sh_cumnew, sh_cumb,
                                  sh_gentick, sh_link, sh_inflight, sh_belchange, sh_downdur,
                                  pend_arr, pend_edge, pend_inflight, pend_newc, pend_backc,
                                  pend_headn, pend_headb, pend_meann, pend_meanb,
                                  pend_cumnew, pend_cumb, pend_link, pend_gentick)
    ki[0] = seq
    ki[1] = size
    ki[36] = np.int64(seed_u)
    ki[38] = status
    return status, rr_state, drr_state
@numba.njit(cache=True, inline='always')
def _clip10_nb(v):
    if v != v:
        return 0.0
    if v < -10.0:
        return -10.0
    if v > 10.0:
        return 10.0
    return v

@numba.njit(cache=True, inline='always')
def _log1p_nonneg_nb(x):
    if x != x or x < 0.0:
        return 0.0
    return np.log1p(x)

@numba.njit(cache=True, inline='always')
def _cv_nb(counts, bel):
    cnt = 0; s = 0.0
    for e in range(counts.shape[0]):
        if bel[e] == 1:
            cnt += 1; s += np.float64(counts[e])
    if cnt < 2:
        return 0.0
    mean = s / np.float64(cnt)
    if mean <= 0.0:
        return 0.0
    var = 0.0
    for e in range(counts.shape[0]):
        if bel[e] == 1:
            d = np.float64(counts[e]) - mean
            var += d * d
    var = var / np.float64(cnt)
    return np.sqrt(var) / mean

@numba.njit(cache=True)
def _obs_reward_nb(sh_bel, sh_det, sh_first, sh_reconn, sh_newc, sh_backc,
                   sh_headn, sh_headb, sh_meann, sh_meanb,
                   snap_grant_new, snap_grant_back, snap_sh_tot, snap_deliv,
                   k_tick_tokens, grant_new_edge, grant_back_edge,
                   d_delay, d_isnew, led_tick, ki, kf,
                   stack_arr, obs_out, aux,
                   continuous, prev_code, prev_R, stacked,
                   w_new, w_back, w_q, drop_coef, w_sw, switch_ind,
                   dropped_start, gen_back_start, deliv_back_start,
                   gen_start, tick_start, deliv_start, w1, dt, cap_c,
                   samples_new, samples_back, phi_prev,
                   buffer_cap, occ_coef, online_coef, plr_online_prev):
    # In-kernel mirror of obs_spec.extract_frame_from_views +
    # build_dc_context_from_sim windows + gym_env reward-v2 cost,
    # evaluated on the kernel shadow/snapshot arrays at the macro
    # boundary (tick = ki[3], housekeeping for that tick already
    # applied by _kernel_step_impl).  Writes the 15 base features
    # (or the W-stacked flat obs when stacked == 1, shifting
    # stack_arr rows in place) plus the prev-action encoding into
    # obs_out (float32), and reward/info auxiliaries into aux:
    # 0 sumQn, 1 sumQb, 2 maxAgeQn(clamp600), 3 maxAgeQb(clamp600),
    # 4 droppedThis, 5 generatedThis, 6 tokensThis, 7 queueTerm,
    # 8 dropTerm, 9 delivNewThis, 10 delivBackThis,
    # 11 meanNewDelayThis, 12 meanBackDelayThis, 13 cost, 14 reward,
    # 15 maxAgeQn(unclamped), 16 freshMissRateThis, 17 freshTerm,
    # 18 freshMissNewCountThis, 19 deliveredNewP95This,
    # 20 deliveredBackP95This, 21 undeliveredGrowthThis.
    # Array NaN encodes a missing shadow
    # head/mean/time, exactly as None does in the Python shadow.
    n_e = sh_bel.shape[0]
    now = kf[4]
    tick = ki[3]
    sum_new_i = np.int64(0); sum_back_i = np.int64(0)
    max_age_n = 0.0; max_age_b = 0.0
    pooled_n_num = 0.0; pooled_n_den = np.int64(0)
    pooled_b_num = 0.0; pooled_b_den = np.int64(0)
    down_det = np.int64(0); recon5 = np.int64(0); down_elapsed_sum = 0.0
    _up_count = np.int64(0); _occ_max = 0.0; _occ_sum = 0.0; _occ_near = np.int64(0); _occ_excess_sum = 0.0
    for e in range(n_e):
        if sh_bel[e] == 1:
            nc = sh_newc[e]; bc = sh_backc[e]
            sum_new_i += nc; sum_back_i += bc
            if buffer_cap > 0:
                _occ = np.float64(nc + bc) / np.float64(buffer_cap)  # TOTAL occupancy (Qn+Qb)/cap
                if _occ > _occ_max:
                    _occ_max = _occ
                _occ_sum += _occ
                _up_count += 1
                if _occ >= 0.70:
                    _occ_near += 1
                _ex = _occ - 0.85
                if _ex > 0.0:
                    _occ_excess_sum += _ex
            hn = sh_headn[e]
            if hn == hn:
                age = now - hn
                if age < 0.0:
                    age = 0.0
                if age > max_age_n:
                    max_age_n = age
            hb = sh_headb[e]
            if hb == hb:
                age = now - hb
                if age < 0.0:
                    age = 0.0
                if age > max_age_b:
                    max_age_b = age
            if nc > 0:
                mg = sh_meann[e]
                if mg == mg:
                    _a = now - mg
                    if _a < 0.0:
                        _a = 0.0
                    pooled_n_num += np.float64(nc) * _a
                    pooled_n_den += nc
            if bc > 0:
                mg = sh_meanb[e]
                if mg == mg:
                    _a = now - mg
                    if _a < 0.0:
                        _a = 0.0
                    pooled_b_num += np.float64(bc) * _a
                    pooled_b_den += bc
        if sh_det[e] == 1:
            down_det += 1
            df = sh_first[e]
            if df == df:
                _a = now - df
                if _a < 0.0:
                    _a = 0.0
                down_elapsed_sum += _a
        rt = sh_reconn[e]
        if rt == rt and (now - rt) <= 5.0:
            recon5 += 1
    mean_age_n = pooled_n_num / np.float64(pooled_n_den) if pooled_n_den > 0 else 0.0
    mean_age_b = pooled_b_num / np.float64(pooled_b_den) if pooled_b_den > 0 else 0.0
    idx = tick - w1
    snap_deliv_at = np.int64(0); snap_sh_at = np.int64(0)
    snap_gn = np.int64(0); snap_gb = np.int64(0)
    if idx >= 0 and idx < tick:
        snap_deliv_at = snap_deliv[idx]
        snap_sh_at = snap_sh_tot[idx]
        for e in range(n_e):
            snap_gn += snap_grant_new[idx, e]
            snap_gb += snap_grant_back[idx, e]
    delivered1s = ki[24] - snap_deliv_at
    if delivered1s < 0:
        delivered1s = np.int64(0)
    realized1s = np.float64(delivered1s) / (np.float64(w1) * dt)
    observed1s = ki[25] - snap_sh_at
    if observed1s < 0:
        observed1s = np.int64(0)
    cum_gn = np.int64(0); cum_gb = np.int64(0)
    for e in range(n_e):
        cum_gn += grant_new_edge[e]
        cum_gb += grant_back_edge[e]
    grants1s = (cum_gn - snap_gn) + (cum_gb - snap_gb)
    if grants1s < 0:
        grants1s = np.int64(0)
    back_grants1s = cum_gb - snap_gb
    if back_grants1s < 0:
        back_grants1s = np.int64(0)
    center_delay_ms = 0.0
    if ki[30] < ki[31]:
        _cd = np.float64(tick - led_tick[ki[30]]) * dt * 1000.0
        if _cd > 0.0:
            center_delay_ms = _cd
    if n_e > 0:
        f8 = np.float64(down_det) / np.float64(n_e)
        f9 = np.float64(recon5) / np.float64(n_e)
    else:
        f8 = 0.0; f9 = 0.0
    feat = np.empty(18, dtype=np.float64)
    feat[0] = _log1p_nonneg_nb(np.float64(sum_new_i) / cap_c)
    feat[1] = _log1p_nonneg_nb(np.float64(sum_back_i) / cap_c)
    feat[2] = _cv_nb(sh_newc, sh_bel)
    feat[3] = _cv_nb(sh_backc, sh_bel)
    feat[4] = _log1p_nonneg_nb(max_age_n)
    feat[5] = _log1p_nonneg_nb(mean_age_n)
    feat[6] = _log1p_nonneg_nb(max_age_b)
    feat[7] = _log1p_nonneg_nb(mean_age_b)
    feat[8] = f8
    feat[9] = f9
    feat[10] = (down_elapsed_sum / np.float64(down_det)) / 60.0 if down_det > 0 else 0.0
    feat[11] = realized1s / cap_c
    _den12 = np.float64(observed1s) if observed1s > 1 else 1.0
    feat[12] = np.float64(grants1s) / _den12
    feat[13] = _log1p_nonneg_nb(center_delay_ms)
    _den14 = np.float64(grants1s) if grants1s > 1 else 1.0
    feat[14] = np.float64(back_grants1s) / _den14
    feat[15] = _occ_max
    feat[16] = _occ_sum / np.float64(_up_count) if _up_count > 0 else 0.0
    feat[17] = np.float64(_occ_near) / np.float64(_up_count) if _up_count > 0 else 0.0
    if stacked == 1:
        _W = stack_arr.shape[0]
        for _i in range(_W - 1):
            for _j in range(18):
                stack_arr[_i, _j] = stack_arr[_i + 1, _j]
        for _j in range(18):
            stack_arr[_W - 1, _j] = np.float32(_clip10_nb(feat[_j]))
        for _i in range(_W):
            for _j in range(18):
                obs_out[_i * 18 + _j] = stack_arr[_i, _j]
        off = _W * 18
    else:
        for _j in range(18):
            obs_out[_j] = np.float32(_clip10_nb(feat[_j]))
        off = 18
    if continuous == 1:
        obs_out[off] = np.float32(_clip10_nb(prev_R))
    else:
        if prev_code >= 0:
            _code = prev_code
        elif ki[22] <= 0 and ki[23] <= 0:
            _code = np.int64(0)
        elif ki[23] <= 0:
            _code = np.int64(1)
        elif ki[22] <= 0:
            _code = np.int64(2)
        else:
            _code = np.int64(3)
        obs_out[off] = np.float32(1.0) if _code == 0 else np.float32(0.0)
        obs_out[off + 1] = np.float32(1.0) if _code == 1 else np.float32(0.0)
        obs_out[off + 2] = np.float32(1.0) if _code == 2 else np.float32(0.0)
        obs_out[off + 3] = np.float32(1.0) if _code == 3 else np.float32(0.0)
    _maxn_cl = max_age_n if max_age_n < 600.0 else 600.0
    _maxb_cl = max_age_b if max_age_b < 600.0 else 600.0
    queue_term = w_q * 0.002 * np.float64(sum_new_i + sum_back_i) / cap_c  # v2.3 tuning: shaping sum ~1-3 (was 0.05)
    dropped_now = ki[26] + ki[27] + ki[28] + ki[29]
    dropped_macro = dropped_now - dropped_start
    if dropped_macro < 0:
        dropped_macro = np.int64(0)
    gen_macro = (ki[9] + ki[10]) - gen_start
    if gen_macro < 0:
        gen_macro = np.int64(0)
    _gden = np.float64(gen_macro) if gen_macro > 1 else 1.0
    drop_term = drop_coef * np.float64(dropped_macro) / 500000.0  # v2.2 diagnostic (info); v2.3 cost uses Phi plr term
    tokens_macro = np.int64(0)
    for _t in range(tick_start, tick):
        tokens_macro += k_tick_tokens[_t]
    dn = np.int64(0); db = np.int64(0); sdn = 0.0; sdb = 0.0; missn = np.int64(0)
    for _di in range(deliv_start, ki[19]):
        if d_isnew[_di] == 1:
            dn += 1; sdn += d_delay[_di]
            if d_delay[_di] > 1.0:
                missn += 1
        else:
            db += 1; sdb += d_delay[_di]
    # Reward v2.1 (SLA_v3 pillars, per macro; simulator-truth
    # reward-side only from kernel delivery arrays, never obs):
    # fresh_miss = deliveredNewThisMacro with delay > 1.0 s /
    # max(1, deliveredNewThisMacro).  P95 index rule
    # floor(0.95*(n-1)+0.5) on sorted macro delays, 0 if none.
    _fden = np.float64(dn) if dn > 1 else 1.0
    fresh_rate = np.float64(missn) / _fden
    fresh_term = 25.0 * fresh_rate * w_new
    _meann = sdn / np.float64(dn) if dn > 0 else 0.0
    _meanb = sdb / np.float64(db) if db > 0 else 0.0
    _p95n = 0.0; _p95b = 0.0
    if dn > 0:
        _bufn = np.empty(dn, dtype=np.float64)
        _fn = np.int64(0)
        for _di in range(deliv_start, ki[19]):
            if d_isnew[_di] == 1:
                _bufn[_fn] = d_delay[_di]
                _fn += 1
        _p95n = np.sort(_bufn)[np.int64(np.floor(0.95 * np.float64(dn - 1) + 0.5))]
    if db > 0:
        _bufb = np.empty(db, dtype=np.float64)
        _fb = np.int64(0)
        for _di in range(deliv_start, ki[19]):
            if d_isnew[_di] == 0:
                _bufb[_fb] = d_delay[_di]
                _fb += 1
        _p95b = np.sort(_bufb)[np.int64(np.floor(0.95 * np.float64(db - 1) + 0.5))]
    # Reward v2.3 potential Phi from CUMULATIVE counters/reservoirs
    # (identical formulas to gym_env Python path; P95 per macro
    # above stays info-only).  gen_back_start/deliv_back_start unused.
    _dn_cum = ki[11]; _db_cum = ki[12]
    _meann_cum = kf[0] / (np.float64(_dn_cum) if _dn_cum > 1 else 1.0)
    _meanb_cum = kf[1] / (np.float64(_db_cum) if _db_cum > 1 else 1.0)
    _p95n_cum = 0.0
    if ki[17] > 0:
        _p95n_cum = np.sort(samples_new[:ki[17]])[np.int64(np.floor(0.95 * np.float64(ki[17] - 1) + 0.5))]
    _p95b_cum = 0.0
    if ki[18] > 0:
        _p95b_cum = np.sort(samples_back[:ki[18]])[np.int64(np.floor(0.95 * np.float64(ki[18] - 1) + 0.5))]
    _miss_cum = np.float64(ki[40]) / (np.float64(_dn_cum) if _dn_cum > 1 else 1.0)
    _drain_mean_cum = kf[5] / np.float64(ki[20]) if ki[20] > 0 else 0.0
    _gen_tot_cum = ki[9] + ki[10]
    _plr_cum = np.float64(ki[26] + ki[27] + ki[28] + ki[29]) / (np.float64(_gen_tot_cum) if _gen_tot_cum > 1 else 1.0)
    if ki[10] == 0:
        _back_deliv_cum = 1.0
    else:
        _back_deliv_cum = np.float64(ki[12]) / np.float64(ki[10])
    phi_now = (w_new * (_meann_cum / 0.5 + _p95n_cum / 2.0 + 25.0 * _miss_cum)
               + w_back * (_meanb_cum / 30.0 + _p95b_cum / 60.0 + _drain_mean_cum / 30.0)
               + drop_coef * _plr_cum + 50.0 * (1.0 - _back_deliv_cum))
    drop_term = drop_coef * _plr_cum
    _undeliv = ki[10] - ki[12]
    _gdenb = np.float64(ki[10]) if ki[10] > 1 else 1.0
    undelivered_frac = np.float64(_undeliv) / _gdenb
    undelivered_term = 50.0 * undelivered_frac / 1310.0
    _plr_online_cum = np.float64(ki[26] + ki[27]) / (np.float64(_gen_tot_cum) if _gen_tot_cum > 1 else 1.0)
    online_drop_term = online_coef * (_plr_online_cum - plr_online_prev)
    _occ_den = np.float64(_up_count) if _up_count > 1 else 1.0
    occ_excess_term = occ_coef * _occ_excess_sum / _occ_den
    cost = (phi_now - phi_prev) + online_drop_term + occ_excess_term + queue_term + w_sw * np.float64(switch_ind)
    aux[0] = np.float64(sum_new_i)
    aux[1] = np.float64(sum_back_i)
    aux[2] = _maxn_cl
    aux[3] = _maxb_cl
    aux[4] = np.float64(dropped_macro)
    aux[5] = np.float64(gen_macro)
    aux[6] = np.float64(tokens_macro)
    aux[7] = queue_term
    aux[8] = drop_term
    aux[9] = np.float64(dn)
    aux[10] = np.float64(db)
    aux[11] = sdn / np.float64(dn) if dn > 0 else 0.0
    aux[12] = sdb / np.float64(db) if db > 0 else 0.0
    aux[13] = cost
    aux[14] = -cost
    aux[15] = max_age_n
    aux[16] = fresh_rate
    aux[17] = fresh_term
    aux[18] = np.float64(missn)
    aux[19] = _p95n
    aux[20] = _p95b
    aux[21] = undelivered_frac
    aux[22] = sdn
    aux[23] = sdb
    aux[24] = np.float64(_undeliv)
    aux[25] = undelivered_term
    aux[26] = phi_now
    aux[27] = phi_prev
    aux[28] = _plr_cum
    aux[29] = online_drop_term
    aux[30] = occ_excess_term
    aux[31] = _plr_online_cum
    return 0
@numba.njit(cache=True)
def _fifo_kernel_impl(ts_flat, ts_off, out_flat, out_off, tokens_arr,
            ht, hs, hk, hp, u_gen, u_isnew, u_edge, u_live,
            new_ring, back_ring, inf_ring, new_head, back_head, inf_head,
            new_len, back_len, inf_len, link_up, busy,
            grant_pool, grant_edge, grant_start, grant_len, cur_grant, grant_cnt,
            samples_new, samples_back, drains_arr,
            d_time, d_delay, d_isnew, left_uids, tb_time, tb_new, tb_back,
            gen_new_edge, gen_back_edge, deliv_back_edge, grant_new_edge, grant_back_edge,
            drain_active, drain_start,
            n_e, cap, rng_seed, eps, sensor, ingest, net_d, uplink, end_s, dt,
            pol_code, pol_frac, pol_nominal, rr_cursor_in, drr_cursor_in, drr_deficit):
    seq = np.int64(0)
    size = 0
    for e in range(n_e):
        for idx in range(ts_off[e], ts_off[e + 1]):
            seq += 1
            ht[size] = ts_flat[idx]; hs[size] = seq; hk[size] = 0; hp[size] = e
            size += 1
    for e in range(n_e):
        for j in range(out_off[e], out_off[e + 1]):
            seq += 1
            ht[size] = out_flat[2 * j] + eps; hs[size] = seq; hk[size] = 2; hp[size] = e * 2
            size += 1
            seq += 1
            ht[size] = out_flat[2 * j + 1] + eps; hs[size] = seq; hk[size] = 2; hp[size] = e * 2 + 1
            size += 1
    seq += 1
    ht[size] = eps; hs[size] = seq; hk[size] = 6; hp[size] = 0
    size += 1
    for i in range(size // 2 - 1, -1, -1):
        _sift_down(ht, hs, hk, hp, size, i)
    seed = rng_seed
    rr_state = rr_cursor_in
    drr_state = drr_cursor_in
    order_arr = np.empty(n_e if n_e > 0 else 1, dtype=np.int64)
    mask_all = np.ones((1, n_e if n_e > 0 else 1), dtype=np.int64)
    dummy_sum_new = np.zeros(n_e if n_e > 0 else 1, dtype=np.float64)
    dummy_sum_back = np.zeros(n_e if n_e > 0 else 1, dtype=np.float64)
    next_uid = 0
    tick_counter = 0
    qn_tot = 0
    qb_tot = 0
    grant_pool_pos = 0
    grant_idx_count = 0
    gen_new = 0; gen_back = 0; deliv_new = 0; deliv_back = 0
    fresh_miss_new = 0
    sum_new = 0.0; sum_back = 0.0
    backlog_area = 0.0; backlog_peak = 0
    outages = 0; restores = 0
    data_start = -1.0
    resn_new = np.int64(0); resn_back = np.int64(0)
    held_new = 0; held_back = 0
    deliv_count = 0; drain_count = 0
    last_grant_new = 0; last_grant_back = 0
    status = 0
    while size > 0 and status == 0:
        t, _seq_e, kind, pay, size = _hpop(ht, hs, hk, hp, size)
        if t > end_s + 1e-9:
            break
        if kind == 1:  # sendup
            e = pay
            uid = next_uid
            next_uid += 1
            if uid >= u_gen.shape[0]:
                status = 1
                break
            is_new = link_up[e]
            u_gen[uid] = t; u_edge[uid] = e; u_isnew[uid] = is_new; u_live[uid] = True
            if is_new == 1:
                _push_back(new_ring, new_head, new_len, e, cap, uid)
                qn_tot += 1; gen_new += 1; gen_new_edge[e] += 1
            else:
                _push_back(back_ring, back_head, back_len, e, cap, uid)
                qb_tot += 1; gen_back += 1; gen_back_edge[e] += 1
            if data_start < 0.0:
                data_start = t
        elif kind == 5:  # arrive
            uid = pay
            if u_live[uid]:
                u_live[uid] = False
                d = t - u_gen[uid]
                if d < 0.0:
                    d = 0.0
                if deliv_count >= d_time.shape[0]:
                    status = 1
                    break
                d_time[deliv_count] = t; d_delay[deliv_count] = d; d_isnew[deliv_count] = u_isnew[uid]
                deliv_count += 1
                if u_isnew[uid] == 1:
                    resn_new += 1
                    if held_new < 12000:
                        samples_new[held_new] = d; held_new += 1
                    else:
                        _j, seed = _next_int_nb(resn_new, seed)
                        if _j < 12000:
                            samples_new[_j] = d
                    deliv_new += 1; sum_new += d
                    if d > 1.0:
                        fresh_miss_new += 1
                else:
                    resn_back += 1
                    if held_back < 12000:
                        samples_back[held_back] = d; held_back += 1
                    else:
                        _j, seed = _next_int_nb(resn_back, seed)
                        if _j < 12000:
                            samples_back[_j] = d
                    deliv_back += 1; sum_back += d; deliv_back_edge[u_edge[uid]] += 1
        elif kind == 6:  # tick
            tidx = tick_counter
            if tidx >= tokens_arr.shape[0]:
                tidx = tokens_arr.shape[0] - 1
            tokens = tokens_arr[tidx]
            for e in range(n_e):
                grant_cnt[e] = 0
            granted = 0; g_new = 0; g_back = 0
            # --- policy allocation (kernel == Python paths) ---
            # fifo(0): _merge_grant_nb(which=2) == drain_oldest_global BOTH,
            #   unit-by-unit global min (genTime, edgeIndex, queueOrder).
            # ratelimit(2)/newfirst(3): BACK quota=min(half_up(frac*tokensNow),
            #   tokensNow) with frac 0.5/0.05 realized-token scaling (Java
            #   Phase 4-Prep), then NEW with the remainder. Codes 4/6 unchanged.
            # proportional(4): BACK quota=min(floor(frac*tokens+0.5),tokens)
            #   (Java Math.round half-up), then NEW remainder.
            # continuous(6): BACK quota=min(round_half_even(frac*tokens),tokens)
            #   (Python round() semantics of ContinuousRatePolicy), then NEW.
            # rr(1): RoundRobinPolicy.allocate verbatim â€” order snapshot from
            #   the persistent cursor, share=max(1,remaining//active) per pass,
            #   _edge_merge_nb (drain_edge_merged) per edge, cursor=(last+1)%n.
            # drr(5): Java DrrPolicy literal â€” Q=max(1,tokens//activeCount) at
            #   tick start, rounds from the persistent cursor, inactive edges
            #   zero deficit, earn Q / drain merged / pay got, cursor past the
            #   last grantee per round; deficit[]+cursor persist across ticks.
            if pol_code == 1:
                if n_e > 0 and tokens > 0:
                    order_len = 0
                    for k in range(n_e):
                        i = (rr_state + k) % n_e
                        if link_up[i] == 1 and (new_len[i] + back_len[i]) > 0:
                            order_arr[order_len] = i
                            order_len += 1
                    if order_len > 0:
                        remaining = tokens
                        last_granted = -1
                        while remaining > 0:
                            granted_pass = 0
                            share = remaining // order_len
                            if share < 1:
                                share = 1
                            for oi in range(order_len):
                                if remaining <= 0:
                                    break
                                i = order_arr[oi]
                                if link_up[i] == 0 or (new_len[i] + back_len[i]) == 0:
                                    continue
                                take = share if share < remaining else remaining
                                got, _gn, _gb, qn_tot, qb_tot, status = _edge_merge_nb(
                                    i, take, new_ring, back_ring, new_head, back_head,
                                    new_len, back_len, cap, u_gen, cur_grant, grant_cnt, qn_tot, qb_tot)
                                g_new += _gn; g_back += _gb
                                if status != 0:
                                    break
                                remaining -= got
                                granted_pass += got
                                if got > 0:
                                    last_granted = i
                            if status != 0 or granted_pass == 0:
                                break
                        if status == 0 and last_granted >= 0:
                            rr_state = (last_granted + 1) % n_e
            elif pol_code == 5:
                if n_e > 0 and tokens > 0:
                    remaining = tokens
                    active_count = 0
                    for e in range(n_e):
                        if link_up[e] == 1 and (new_len[e] + back_len[e]) > 0:
                            active_count += 1
                    if active_count > 0:
                        quantum = tokens // active_count
                        if quantum < 1:
                            quantum = 1
                        while True:
                            progress = False
                            start_cursor = drr_state
                            last_granted = -1
                            for k in range(n_e):
                                i = (start_cursor + k) % n_e
                                if remaining <= 0:
                                    break
                                if link_up[i] == 0 or (new_len[i] + back_len[i]) == 0:
                                    drr_deficit[i] = 0
                                    continue
                                drr_deficit[i] += quantum
                                take = drr_deficit[i] if drr_deficit[i] < remaining else remaining
                                got, _gn, _gb, qn_tot, qb_tot, status = _edge_merge_nb(
                                    i, take, new_ring, back_ring, new_head, back_head,
                                    new_len, back_len, cap, u_gen, cur_grant, grant_cnt, qn_tot, qb_tot)
                                g_new += _gn; g_back += _gb
                                if status != 0:
                                    break
                                drr_deficit[i] -= got
                                remaining -= got
                                if got > 0:
                                    progress = True
                                    last_granted = i
                            if status != 0:
                                break
                            if last_granted >= 0:
                                drr_state = (last_granted + 1) % n_e
                            if not progress:
                                break
            elif pol_code == 0:
                _g, _gn, _gb, qn_tot, qb_tot, status = _merge_grant_nb(
                    tokens, 2, n_e, link_up, new_ring, back_ring, new_head, back_head,
                    new_len, back_len, cap, u_gen, cur_grant, grant_cnt, qn_tot, qb_tot, mask_all, 0)
                g_new += _gn; g_back += _gb
            else:
                if pol_code == 2 or pol_code == 3:
                    # realized-token scaling (Java Phase 4-Prep): half-up
                    # round(frac*tokensNow) capped at tokensNow; frac is
                    # 0.5 (ratelimit) / 0.05 (newfirst) from sim params,
                    # passed as pol_frac.  Identical formula to code 4.
                    quota = np.int64(np.floor(pol_frac * np.float64(tokens) + 0.5))
                    if quota > tokens:
                        quota = tokens
                elif pol_code == 4:
                    quota = np.int64(np.floor(pol_frac * np.float64(tokens) + 0.5))
                    if quota > tokens:
                        quota = tokens
                else:
                    quota = np.int64(np.round(pol_frac * np.float64(tokens)))
                    if quota > tokens:
                        quota = tokens
                if quota < 0:
                    quota = 0
                gb_total, _gn1, _gb1, qn_tot, qb_tot, status = _merge_grant_nb(
                    quota, 1, n_e, link_up, new_ring, back_ring, new_head, back_head,
                    new_len, back_len, cap, u_gen, cur_grant, grant_cnt, qn_tot, qb_tot, mask_all, 0)
                g_new += _gn1; g_back += _gb1
                if status == 0:
                    _g2, _gn2, _gb2, qn_tot, qb_tot, status = _merge_grant_nb(
                        tokens - gb_total, 0, n_e, link_up, new_ring, back_ring, new_head, back_head,
                        new_len, back_len, cap, u_gen, cur_grant, grant_cnt, qn_tot, qb_tot, mask_all, 0)
                    g_new += _gn2; g_back += _gb2
            if status != 0:
                break
            last_grant_new = g_new; last_grant_back = g_back
            for e in range(n_e):
                c = grant_cnt[e]
                if c > 0:
                    # per-edge class split of this tick's grants is not
                    # tracked separately here; totals are taken from the
                    # granted units' classes below.
                    if grant_pool_pos + c > grant_pool.shape[0] or grant_idx_count >= grant_edge.shape[0] or size >= ht.shape[0]:
                        status = 3
                        break
                    grant_edge[grant_idx_count] = e
                    grant_start[grant_idx_count] = grant_pool_pos
                    grant_len[grant_idx_count] = c
                    for k in range(c):
                        _u = cur_grant[e, k]
                        grant_pool[grant_pool_pos + k] = _u
                        if u_isnew[_u] == 1:
                            grant_new_edge[e] += 1
                        else:
                            grant_back_edge[e] += 1
                    grant_pool_pos += c
                    seq += 1
                    size = _hpush(ht, hs, hk, hp, size, t + eps, seq, 3, grant_idx_count)
                    grant_idx_count += 1
            if status != 0:
                break
            tot = qn_tot + qb_tot
            backlog_area += tot * dt
            if tot > backlog_peak:
                backlog_peak = tot
            for e in range(n_e):
                if drain_active[e] == 1 and new_len[e] == 0 and back_len[e] == 0:
                    dv = t - drain_start[e]
                    if dv < 0.0:
                        dv = 0.0
                    drains_arr[drain_count] = dv
                    drain_count += 1
                    drain_active[e] = 0
            if tick_counter >= tb_time.shape[0]:
                status = 4
                break
            tb_time[tick_counter] = t; tb_new[tick_counter] = qn_tot; tb_back[tick_counter] = qb_tot
            tick_counter += 1
            if size >= ht.shape[0]:
                status = 1
                break
            seq += 1
            size = _hpush(ht, hs, hk, hp, size, t + dt, seq, 6, 0)
        elif kind == 0:  # emit (payload ts == event time t)
            e = pay
            if size >= ht.shape[0]:
                status = 1
                break
            seq += 1
            size = _hpush(ht, hs, hk, hp, size, t + sensor + ingest, seq, 1, e)
        elif kind == 2:  # link
            e = pay // 2
            up = pay % 2
            if link_up[e] != up:
                link_up[e] = up
                if up == 1:
                    if new_len[e] + back_len[e] + inf_len[e] > 0:
                        restores += 1
                        drain_active[e] = 1
                        drain_start[e] = t
                    if inf_len[e] > 0:
                        if size >= ht.shape[0]:
                            status = 1
                            break
                        seq += 1
                        size = _hpush(ht, hs, hk, hp, size, t + eps, seq, 4, e)
                else:
                    outages += 1
        elif kind == 3:  # grant
            e = grant_edge[pay]
            start = grant_start[pay]
            ln = grant_len[pay]
            if link_up[e] == 0:
                for k in range(ln - 1, -1, -1):
                    uid = grant_pool[start + k]
                    if u_isnew[uid] == 1:
                        _push_front(new_ring, new_head, new_len, e, cap, uid)
                        qn_tot += 1
                    else:
                        _push_front(back_ring, back_head, back_len, e, cap, uid)
                        qb_tot += 1
            else:
                for k in range(ln):
                    _push_back(inf_ring, inf_head, inf_len, e, cap, grant_pool[start + k])
                if busy[e] == 0:
                    seq, size, qn_tot, qb_tot, _st = _north_nb(
                        e, t, link_up, busy, new_ring, back_ring, inf_ring,
                        new_head, back_head, inf_head, new_len, back_len, inf_len,
                        u_isnew, u_gen, ht, hs, hk, hp, seq, size, eps, net_d, uplink, cap, qn_tot, qb_tot, dummy_sum_new, dummy_sum_back)
                    if _st != 0:
                        status = _st
                        break
        elif kind == 4:  # north
            e = pay
            seq, size, qn_tot, qb_tot, _st = _north_nb(
                e, t, link_up, busy, new_ring, back_ring, inf_ring,
                new_head, back_head, inf_head, new_len, back_len, inf_len,
                u_isnew, u_gen, ht, hs, hk, hp, seq, size, eps, net_d, uplink, cap, qn_tot, qb_tot, dummy_sum_new, dummy_sum_back)
            if _st != 0:
                status = _st
                break
    left_count = 0
    for uid in range(next_uid):
        if u_live[uid]:
            left_uids[left_count] = uid
            left_count += 1
    return (status, gen_new, gen_back, deliv_new, deliv_back, sum_new, sum_back,
            backlog_area, backlog_peak, outages, restores, data_start,
            resn_new, resn_back, held_new, held_back, left_count, deliv_count,
            drain_count, tick_counter, last_grant_new, last_grant_back, seed, rr_state, drr_state,
            fresh_miss_new)

# ---------------------------------------------------------------------------
# V2 batch wrapper: one prange(E) call drives E independent V1-exact DES.
# Every argument is a (E, ...) workspace; per-env slices are contiguous views
# so the kernel writes straight through (no copies, no Python objects).
# summ_i row layout: status, gen_new, gen_back, deliv_new, deliv_back,
#   backlog_peak, outages, restores, resn_new, resn_back, held_new, held_back,
#   left_count, deliv_count, drain_count, tick_counter, last_grant_new,
#   last_grant_back, seed, rr_state, drr_state, fresh_miss_new.
# summ_f row layout: sum_new, sum_back, backlog_area, data_start.
# ---------------------------------------------------------------------------


@njit(parallel=True, cache=True)
def step_batch_unified_njit(
        E,
        ts_flat, ts_off, out_flat, out_off, base_tokens,
        ht, hs, hk, hp, u_gen, u_isnew, u_edge, u_live,
        new_ring, back_ring, inf_ring, new_head, back_head, inf_head,
        new_len, back_len, inf_len, link_up, busy,
        grant_pool, grant_edge, grant_start, grant_len, cur_grant, grant_cnt,
        samples_new, samples_back, drains_arr,
        d_time, d_delay, d_isnew, tb_time, tb_new, tb_back,
        gen_new_edge, gen_back_edge, deliv_back_edge, grant_new_edge, grant_back_edge,
        drain_active, drain_start, gen_sum_new, gen_sum_back,
        snap_gen_new, snap_gen_back, snap_grant_new, snap_grant_back,
        snap_sh_new, snap_sh_back, snap_sh_tot, snap_deliv,
        k_tick_tokens, hist_new, hist_back,
        sh_bel, sh_det, sh_first, sh_reconn, sh_newc, sh_backc,
        sh_headn, sh_headb, sh_meann, sh_meanb, sh_cumnew, sh_cumb,
        sh_gentick, sh_link, sh_inflight, sh_belchange, sh_downdur,
        pend_arr, pend_edge, pend_inflight, pend_newc, pend_backc,
        pend_headn, pend_headb, pend_meann, pend_meanb,
        pend_cumnew, pend_cumb, pend_link, pend_gentick,
        led_tick, led_rem, ki, kf,
        seg_code, seg_frac, seg_mask, nseg_arr, max_ticks,
        rr_cursor_in, drr_cursor_in, drr_deficit, drr_len_in,
        mode_imp, ttl_s, delay_ticks, loss_pct, grant_delay_s,
        buffer_cap, stall_flag, w1, knee,
        eps, sensor, ingest, net_d, uplink, end_s, dt, emit_ptr, drop_cum,
        seg_p2, seg_p3, seg_dn, seg_db,
        summ_i, summ_f):
    for e in prange(E):
        status, rr_state, drr_state = _kernel_step_impl(
            ts_flat[e], ts_off[e], out_flat[e], out_off[e], base_tokens[e],
            ht[e], hs[e], hk[e], hp[e],
            u_gen[e], u_isnew[e], u_edge[e], u_live[e],
            new_ring[e], back_ring[e], inf_ring[e],
            new_head[e], back_head[e], inf_head[e],
            new_len[e], back_len[e], inf_len[e], link_up[e], busy[e],
            grant_pool[e], grant_edge[e], grant_start[e], grant_len[e],
            cur_grant[e], grant_cnt[e],
            samples_new[e], samples_back[e], drains_arr[e],
            d_time[e], d_delay[e], d_isnew[e], tb_time[e], tb_new[e], tb_back[e],
            gen_new_edge[e], gen_back_edge[e], deliv_back_edge[e],
            grant_new_edge[e], grant_back_edge[e],
            drain_active[e], drain_start[e], gen_sum_new[e], gen_sum_back[e],
            snap_gen_new[e], snap_gen_back[e], snap_grant_new[e], snap_grant_back[e],
            snap_sh_new[e], snap_sh_back[e], snap_sh_tot[e], snap_deliv[e],
            k_tick_tokens[e], hist_new[e], hist_back[e],
            sh_bel[e], sh_det[e], sh_first[e], sh_reconn[e], sh_newc[e], sh_backc[e],
            sh_headn[e], sh_headb[e], sh_meann[e], sh_meanb[e], sh_cumnew[e], sh_cumb[e],
            sh_gentick[e], sh_link[e], sh_inflight[e], sh_belchange[e], sh_downdur[e],
            pend_arr[e], pend_edge[e], pend_inflight[e], pend_newc[e], pend_backc[e],
            pend_headn[e], pend_headb[e], pend_meann[e], pend_meanb[e],
            pend_cumnew[e], pend_cumb[e], pend_link[e], pend_gentick[e],
            led_tick[e], led_rem[e], ki[e], kf[e],
            seg_code[e], seg_frac[e], seg_mask[e], nseg_arr[e], max_ticks[e],
            rr_cursor_in[e], drr_cursor_in[e], drr_deficit[e], drr_len_in[e],
            mode_imp[e], ttl_s[e], delay_ticks[e], loss_pct[e], grant_delay_s[e],
            buffer_cap[e], stall_flag[e], w1[e], knee[e],
            eps[e], sensor[e], ingest[e], net_d[e], uplink[e], end_s[e], dt[e],
            emit_ptr[e], drop_cum[e],
            seg_p2[e], seg_p3[e], seg_dn[e], seg_db[e])
        # same slot mapping as V1 _kernel_sync_light (ki/kf layout in the kernel)
        summ_i[e, 0] = status
        summ_i[e, 1] = ki[e, 9]; summ_i[e, 2] = ki[e, 10]
        summ_i[e, 3] = ki[e, 11]; summ_i[e, 4] = ki[e, 12]
        summ_i[e, 5] = ki[e, 37]; summ_i[e, 6] = ki[e, 13]; summ_i[e, 7] = ki[e, 14]
        summ_i[e, 8] = ki[e, 15]; summ_i[e, 9] = ki[e, 16]
        summ_i[e, 10] = ki[e, 17]; summ_i[e, 11] = ki[e, 18]
        summ_i[e, 12] = 0; summ_i[e, 13] = ki[e, 19]; summ_i[e, 14] = ki[e, 20]
        summ_i[e, 15] = ki[e, 3]; summ_i[e, 16] = ki[e, 22]; summ_i[e, 17] = ki[e, 23]
        summ_i[e, 18] = ki[e, 36]; summ_i[e, 19] = rr_state; summ_i[e, 20] = drr_state
        summ_i[e, 21] = ki[e, 40]
        summ_f[e, 0] = kf[e, 0]; summ_f[e, 1] = kf[e, 1]
        summ_f[e, 2] = kf[e, 2]; summ_f[e, 3] = kf[e, 3]



