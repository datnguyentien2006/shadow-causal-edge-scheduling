"""Verified High-Fidelity Surrogate: Python twin of the Java iFogSim2
backfill simulator (Phase 2, Task 4; Phase-4 control-plane extension).

Replicates the 18 physical subtleties audited in docs/AI_PAPER_PLAN_PHASE1.md SS2.4:
sensor latency + ingest delay before t_gen stamping, stale-link classification
(link state changes take effect one DES hop = 0.001 s after the outage boundary),
live-view sequential pops during a tick, per-edge 0.2 ms north serialisation with
+0.0102 s delivery, ghost arrivals after link-down, silent return of unsent
in-flight units on link loss, pre-CPU delivery timestamp, post-grant tick snapshot
excluding in-flight units, drain-start overwrite rule, warmup/tail windowing
(50 s + 600 s + 5 s = 655 s), and scheduler-owned causal telemetry ring snapshots.

Phase-4 additions (defaults preserve exact Phase-3/3.5 behaviour):
  * control-plane modes: ideal (shadow = live truth at tick start) and
    imperfect/blind (per-tick telemetry reports generated from true edge
    state, delivered after telemetry_delay_ticks, dropped when the link
    is down at generation or by splitmix64 loss; staleness >= 1 s or a
    down report marks the edge detected-down with frozen report data).
    See TwinSim._process_tick_start and ml/env/obs_spec.py.
  * grant_delay_ticks (issued grants reach edges late), switch lag via
    LaggyRouterPolicy / TwinSim.switch_policy (lagging edges keep the
    previous underlying policy for switch_lag_ticks micro-ticks),
    edge_buffer_capacity (drop at sendup when queued >= cap),
    packet_ttl_s (expire queue prefixes at tick start), and
    coupled_stall (backfill write-rate knee + GC-pause token model).
    metrics() reports droppedNew/droppedBack/droppedTTLNew/
    droppedTTLBack/plr/goodput plus the diagnostic PLR split
    droppedOffline/droppedOnline (by the dropping edge's true link state
    at drop time), plrOffline/plrOnline, and slaV3Controllable
    (= slaV3 - 150*plrOffline); generated == delivered + left + dropped
    holds per class. The split is diagnostic only (no physics change):
    droppedOffline + droppedOnline == droppedTotal by construction.

Percentiles are NOT exact-population statistics: like Java, the twin
maintains a 12,000-entry reservoir sample per class replicated with the
Java Random stream (same seeds/draw order), so p50/p95/p99 mirror Java
reservoir values. Means/counts must match exactly in ideal parity.
"""
import csv
import heapq
import itertools
import json
import math
import sys
from collections import deque
from pathlib import Path

_MASK64 = (1 << 64) - 1


def splitmix64(x):
    """SplitMix64 mixer (identical to obs_spec.splitmix64; keep in sync).

    z = x + 0x9E3779B97F4A7C15 (mod 2^64); Stafford mix13 multipliers.
    Java long overflow has identical two's-complement bits to Python's
    masked arithmetic below.
    """
    z = (int(x) + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def splitmix64_loss(tick, edge, loss_pct):
    """Telemetry-loss test, mirroring Java SchedulerEntity.telemetryLost:
    loss iff unsigned(splitmix64(golden ^ (tick*31+edge*7+101)) % 10000) < lossPct*100
    (basis points: lossPct integer percent 0..5, so 2% drops 2% of reports).
    Fixed on both sides together (was %100, which dropped 100% for any pct>=1).
    """
    if loss_pct <= 0:
        return False
    h = splitmix64(0x9E3779B97F4A7C15 ^ (int(tick) * 31 + int(edge) * 7 + 101))
    return (h % 10000) < (int(loss_pct) * 100)  # basis points; mirrors Java (fixed from %100)


def switch_lag_hash(edge, switch_index):
    """Hash deciding whether an edge lags a policy switch (mirrors Java
    SchedulerEntity.switchPolicy):
    splitmix64(golden ^ (switchIndex*31 + edge*7 + 777)) % 100 < switchLagPct.
    switchIndex starts at 1 for the first switch (Java policySwitchCount)."""
    return splitmix64(0x9E3779B97F4A7C15 ^ (int(switch_index) * 31 + int(edge) * 7 + 777))

# --- SimParams defaults (mirrored constants; twin never reads hidden params at runtime) ---
C_CAPACITY = 1200.0
DT = 0.1
TOKENS = int(round(C_CAPACITY * DT))            # 120
SENSOR_LATENCY = 0.005
INGEST_DELAY = 0.0015                            # measured Java offset: dataStart 50.0065 for first ts 50.0
EPS = 0.001                                      # CloudSim minTimeBetweenEvents (BackfillSim init 0.001)
NET_DELAY = 1000.0 / 5_000_000.0                 # 0.0002 s per-tuple serialisation
UPLINK_LATENCY = 0.01
WARMUP_S = 50.0
END_S = 655.0                                    # 50 + 600 + 5
RATE_LIMIT_FACTOR = 0.5
BACKFILL_QUOTA_FACTOR = 0.05

# Integer event-kind codes for the scheduler heap (tuple ordering is decided by
# (time, seq) since seq is globally unique, so kind values never affect order).
K_EMIT = 0
K_SENDUP = 1
K_LINK = 2
K_GRANT = 3
K_NORTH = 4
K_ARRIVE = 5
K_TICK = 6


def tokens_for(factor):
    return max(1, int(round(C_CAPACITY * DT * factor)))


# ------------------------------------------------------------------ episode loading

_NUMBA_EXPAND = None


def _numba_expand():
    """Lazily built numba kernel for timestamp expansion (None if unavailable).

    Uses exactly the legacy float formula (base = tick*DT, step = DT/c,
    t = base + k*step) so results are bit-identical to the Python loop.
    """
    global _NUMBA_EXPAND
    if _NUMBA_EXPAND == "failed":
        return None
    if _NUMBA_EXPAND is not None:
        return _NUMBA_EXPAND
    try:
        import numba
        import numpy as _np

        @numba.njit(cache=True)
        def _expand(ticks, counts, out):
            off = 0
            for i in range(ticks.shape[0]):
                c = counts[i]
                base = ticks[i] * 0.1
                step = 0.1 / c
                for k in range(c):
                    out[off + k] = base + k * step
                off += c

        _NUMBA_EXPAND = (_expand, _np)
        return _NUMBA_EXPAND
    except Exception:
        _NUMBA_EXPAND = "failed"
        return None


def expand_timestamps(per_edge_cohorts):
    """Per-edge (tick,count) cohorts -> sorted emission timestamps (floats).

    Cohorts must be in increasing tick order per edge (traffic.csv order);
    within a tick, times increase with k, so the result is sorted.
    """
    kernel = _numba_expand()
    out_all = []
    if kernel is not None:
        expand, _np = kernel
        for cohorts in per_edge_cohorts:
            total = sum(c for _t, c in cohorts)
            if total == 0:
                out_all.append([])
                continue
            ticks = _np.array([t for t, _c in cohorts], dtype=_np.int64)
            counts = _np.array([c for _t, c in cohorts], dtype=_np.int64)
            arr = _np.empty(total, dtype=_np.float64)
            expand(ticks, counts, arr)
            out_all.append(arr.tolist())
        return out_all
    for cohorts in per_edge_cohorts:
        ts = []
        for tick, c in cohorts:
            base = tick * DT
            step = DT / c
            ts.extend(base + k * step for k in range(c))
        ts.sort()
        out_all.append(ts)
    return out_all


def load_episode(ep_dir):
    """Manual fast CSV parsing (same cohorts/order as DictReader version):
    traffic rows are split per line into per-edge (tick, count) cohorts, which
    expand_timestamps then expands with the identical float formula."""
    ep_dir = Path(ep_dir)
    meta = json.loads((ep_dir / "meta.json").read_text())
    n = int(meta["num_edges"])
    traffic = {}   # edge -> list of (tick, count)
    _get = traffic.get
    _setdefault = traffic.setdefault
    with open(ep_dir / "traffic.csv", newline="") as f:
        first = True
        for line in f:
            if first:
                first = False
                if line.startswith("tick,"):
                    continue
            parts = line.split(",")
            if len(parts) < 3:
                continue
            c = int(parts[2])
            if c:
                e = int(parts[1])
                lst = _get(e)
                if lst is None:
                    _setdefault(e, [(int(parts[0]), c)])
                else:
                    lst.append((int(parts[0]), c))
    timestamps = expand_timestamps([traffic.get(e, []) for e in range(n)])
    outages = [[] for _ in range(n)]
    dt = DT
    with open(ep_dir / "outages.csv", newline="") as f:
        first = True
        for line in f:
            if first:
                first = False
                if line.startswith("edge_id,"):
                    continue
            parts = line.split(",")
            if len(parts) < 3:
                continue
            e = int(parts[0])
            if e < n:
                outages[e].append((int(parts[1]) * dt, int(parts[2]) * dt))
    for e in range(n):
        outages[e].sort()
    return meta, timestamps, outages


def load_capacity(ep_dir):
    """Load capacity.csv (tick,eff_tokens) from an episode dir, or None if absent.

    Mirrors Java CapacityLoader: piecewise-constant by tick (missing ticks inherit
    the previous row, the first row fills leading gaps, past-the-end clamps in
    tokens_for_tick).  A present-but-malformed file fails fast (ValueError) -- a
    real trace episode must never silently fall back to the constant budget.
    Absence returns None, preserving exact Phase-3 constant-120 behaviour.
    """
    path = Path(ep_dir) / "capacity.csv"
    if not path.exists():
        return None
    rows = {}
    with open(path, newline="") as f:
        rdr = csv.reader(f)
        for row in rdr:
            if not row or all(not c.strip() for c in row):
                continue
            if row[0].strip() == "tick":
                continue
            if len(row) < 2:
                raise ValueError(f"malformed capacity.csv row {row!r} in {path}")
            try:
                tick = int(row[0].strip()); eff = float(row[1].strip())
            except ValueError as e:
                raise ValueError(f"malformed capacity.csv row {row!r} in {path}: {e}") from e
            if tick < 0 or not math.isfinite(eff) or eff < 0:
                raise ValueError(f"invalid capacity.csv row tick={tick} eff_tokens={eff} in {path}")
            rows[tick] = eff  # duplicate tick: last row wins (Java TreeMap.put)
    if not rows:
        raise ValueError(f"capacity.csv has no data rows: {path}")
    out = []
    prev = rows[min(rows)]
    for k in range(max(rows) + 1):
        if k in rows:
            prev = rows[k]
        out.append(float(prev))
    return out


def _capacity_tokens_at(eff_tokens, tick):
    """Per-tick budget: constant TOKENS, or eff_tokens[tick] clamped, Java Math.round."""
    if eff_tokens is None:
        return TOKENS
    if len(eff_tokens) == 0:
        return 0
    idx = max(0, min(int(tick), len(eff_tokens) - 1))
    return max(0, int(math.floor(float(eff_tokens[idx]) + 0.5)))


# ------------------------------------------------------------------ views / sink
class TwinView:
    __slots__ = ("sim", "idx", "_e")
    is_shadow_view = False

    def __init__(self, sim, idx):
        self.sim, self.idx = sim, idx
        self._e = sim.edges[idx]  # cached edge dict (never replaced) - twin speed

    @property
    def edge(self):
        return self._e

    def edgeIndex(self): return self.idx
    def connected(self): return self.edge["link_up"]
    def newCount(self): return len(self.edge["new_q"])
    def backCount(self): return len(self.edge["back_q"])
    def newHeadGenTime(self):
        return self.edge["new_q"][0][0] if self.edge["new_q"] else None
    def backHeadGenTime(self):
        return self.edge["back_q"][0][0] if self.edge["back_q"] else None
    def hasAny(self): return bool(self.edge["new_q"] or self.edge["back_q"])
    def inFlightCount(self): return len(self.edge["inflight"])
    def hasLinkHistory(self): return self.edge["has_link_change"]
    def lastLinkChangeTime(self): return self.edge["last_link_change"]
    def timeSinceLinkChange(self, now):
        return (now - self.edge["last_link_change"]) if self.edge["has_link_change"] else float("nan")
    def lastDownDuration(self): return self.edge["last_down_duration"]
    def downElapsed(self, now):
        """Seconds the (live) link has been continuously down; 0 if up/unknown."""
        ed = self.edge
        if ed["link_up"]:
            return 0.0
        start = ed["last_down_start"]
        if start != start:  # NaN
            return 0.0
        return max(0.0, float(now) - start)
    def lastUpTime(self): return self.edge["last_up_time"]
    def timeSinceReconnect(self, now):
        u = self.edge["last_up_time"]
        return float("nan") if u != u else now - u   # NaN check
    def recentArrivalsNew(self, w): return self.sim.window_count(self.idx, w, "gen_new_snap", self.edge["gen_new"])
    def recentArrivalsBack(self, w): return self.sim.window_count(self.idx, w, "gen_back_snap", self.edge["gen_back"])
    def recentGrantedNew(self, w): return self.sim.window_count(self.idx, w, "grant_new_snap", self.sim.cum_grant_new[self.idx])
    def recentGrantedBack(self, w): return self.sim.window_count(self.idx, w, "grant_back_snap", self.sim.cum_grant_back[self.idx])
    def totalGeneratedNew(self): return self.edge["gen_new"]
    def totalGeneratedBack(self): return self.edge["gen_back"]
    # ---- Phase 3.5 age statistics (mirror Java EdgeServerDevice) ----
    def meanAgeNew(self, now):
        q = self.edge["new_q"]
        if not q:
            return float("nan")
        return float(now) - self.edge["gen_time_sum_new"] / len(q)
    def meanAgeBack(self, now):
        q = self.edge["back_q"]
        if not q:
            return float("nan")
        return float(now) - self.edge["gen_time_sum_back"] / len(q)
    @staticmethod
    def _p95_age(q, now):
        if not q:
            return float("nan")
        skip = int(math.floor(0.05 * (len(q) - 1)))
        return float(now) - q[skip][0]
    def p95AgeNew(self, now): return self._p95_age(self.edge["new_q"], now)
    def p95AgeBack(self, now): return self._p95_age(self.edge["back_q"], now)
    def dcContext(self): return self.sim._lazy_dc_context()


class TwinShadowView:
    """IMPERFECT-mode policy view over the center shadow (mirrors Java
    buildShadowViews): queue/head/mean/genCum signals come from the last
    delivered report (frozen while detected-down; zeros/None when never
    reported), connectivity is believed_up, recent arrivals are shadow
    generation deltas, recent grants are center-known grants, p95 = NaN."""
    __slots__ = ("sim", "idx", "_s")
    is_shadow_view = True

    def __init__(self, sim, idx):
        self.sim, self.idx = sim, idx
        self._s = sim._shadow[idx]

    @property
    def edge(self):
        return self._s

    def edgeIndex(self): return self.idx
    def connected(self): return self._s["believed_up"]
    def observedUp(self): return self._s["believed_up"]
    def downDetected(self): return self._s["down_detected"]
    def downElapsed(self, now):
        if not self._s["down_detected"] or self._s["down_first_time"] is None:
            return 0.0
        return max(0.0, float(now) - self._s["down_first_time"])
    def downElapsedSeconds(self, now): return self.downElapsed(now)
    def newCount(self): return self._s["newCount"]
    def backCount(self): return self._s["backCount"]
    def newHeadGenTime(self): return self._s["headNewGen"]
    def backHeadGenTime(self): return self._s["headBackGen"]
    def hasAny(self): return bool(self._s["newCount"] or self._s["backCount"])
    def inFlightCount(self): return self._s.get("_inFlight", 0)
    def hasLinkHistory(self): return self._s.get("_believed_change_time") is not None
    def lastLinkChangeTime(self):
        v = self._s.get("_believed_change_time")
        return float("nan") if v is None else v
    def timeSinceLinkChange(self, now):
        v = self._s.get("_believed_change_time")
        return float("nan") if v is None else float(now) - v
    def lastDownDuration(self): return self._s.get("_detected_down_duration", 0.0)
    def lastUpTime(self):
        v = self._s["reconnect_detect_time"]
        return float("nan") if v is None else v
    def timeSinceReconnect(self, now):
        v = self._s["reconnect_detect_time"]
        return float("nan") if v is None else float(now) - v
    def recentArrivalsNew(self, w):
        return self.sim.window_count(self.idx, w, "shadow_gen_new_snap", self._s["genCumNew"])
    def recentArrivalsBack(self, w):
        return self.sim.window_count(self.idx, w, "shadow_gen_back_snap", self._s["genCumBack"])
    def recentGrantedNew(self, w):
        return self.sim.window_count(self.idx, w, "grant_new_snap", self.sim.cum_grant_new[self.idx])
    def recentGrantedBack(self, w):
        return self.sim.window_count(self.idx, w, "grant_back_snap", self.sim.cum_grant_back[self.idx])
    def totalGeneratedNew(self): return self._s["genCumNew"]
    def totalGeneratedBack(self): return self._s["genCumBack"]
    def meanAgeNew(self, now):
        if self._s["newCount"] == 0 or self._s["meanGenNew"] is None:
            return float("nan")
        return float(now) - self._s["meanGenNew"]
    def meanAgeBack(self, now):
        if self._s["backCount"] == 0 or self._s["meanGenBack"] is None:
            return float("nan")
        return float(now) - self._s["meanGenBack"]
    def p95AgeNew(self, now): return float("nan")
    def p95AgeBack(self, now): return float("nan")
    def dcContext(self): return self.sim._lazy_dc_context()


class TwinSink:
    def __init__(self, sim):
        self.sim = sim
        self.granted = {}      # edge -> list of units
        self.counts = [0, 0]   # [new, back]

    def grant(self, edge_index, is_new, count):
        if count <= 0:
            return
        sim = self.sim
        e = sim.edges[edge_index]
        q = e["new_q"] if is_new else e["back_q"]
        if sim.control_plane_mode == "imperfect":
            # Blind center (mirrors Java SchedulerEntity sink): a stale shadow
            # report may overstate the live queue — grant/pop only what the
            # device actually holds and count only actual pops.
            if count > len(q):
                count = len(q)
                if count <= 0:
                    return
        elif count > len(q):
            raise RuntimeError(f"policy over-granted edge {edge_index} request={count} available={len(q)}")
        lst = self.granted.setdefault(edge_index, [])
        _pop = q.popleft
        _append = lst.append
        if is_new:
            s = e["gen_time_sum_new"]
            for _ in range(count):
                unit = _pop()
                s -= unit[0]
                _append(unit)
            e["gen_time_sum_new"] = s
        else:
            s = e["gen_time_sum_back"]
            for _ in range(count):
                unit = _pop()
                s -= unit[0]
                _append(unit)
            e["gen_time_sum_back"] = s
        self.counts[0 if is_new else 1] += count
        if is_new:
            sim.cum_grant_new[edge_index] += count
        else:
            sim.cum_grant_back[edge_index] += count


# ------------------------------------------------------------------ shared drain helpers (mirror Java exactly)
def any_data(views):
    return any(v.connected() and v.hasAny() for v in views)


def drain_oldest_global(views, sink, limit, which):
    # Heap-merge equivalent of Java's repeated rescan: minimum by (headTime, edgeIndex,
    # queueOrder[new<back]) reproduces the strict-< scan order exactly (ties included).
    # Batched runs: after popping the minimum head, grant the maximal run of units
    # from that same queue that still precedes the next heap head under the same
    # (time, edgeIndex, queueOrder) ordering (queue gen times are nondecreasing),
    # which is exactly the unit-by-unit merge order with fewer heap operations.
    granted = 0
    limit = int(limit)
    if limit <= 0:
        return 0
    if views and getattr(views[0], "is_shadow_view", False):
        # Java imperfect drain over shadow views: heads/counts are FROZEN
        # report values within the tick, so the strict-< scan picks the
        # same best queue on every iteration and burns the whole limit
        # there (the blind sink clips actual pops to live availability).
        # One bulk grant to that queue reproduces decisions + pops exactly.
        best_t = None; best_idx = None; best_new = True
        for v in views:
            if not v.connected():
                continue
            if which != "BACK":
                t = v.newHeadGenTime()
                if t is not None and (best_t is None or t < best_t):
                    best_t, best_idx, best_new = t, v.idx, True
            if which != "NEW":
                t = v.backHeadGenTime()
                if t is not None and (best_t is None or t < best_t):
                    best_t, best_idx, best_new = t, v.idx, False
        if best_idx is None:
            return 0
        sink.grant(best_idx, best_new, limit)
        return limit
    heap = []
    _push = heapq.heappush
    _pop = heapq.heappop
    # Local edge-dict queue access; views may be a subset (router groups) whose
    # objects carry their original idx, used for sink grants and tie ordering.
    by_idx = {}
    for v in views:
        by_idx[v.idx] = v._e
        if not v._e["link_up"]:
            continue
        if which != "BACK":
            q = v._e["new_q"]
            if q:
                _push(heap, (q[0][0], v.idx, 0))
        if which != "NEW":
            q = v._e["back_q"]
            if q:
                _push(heap, (q[0][0], v.idx, 1))
    while granted < limit and heap:
        t, idx, qo = _pop(heap)
        ed = by_idx[idx]
        q = ed["new_q"] if qo == 0 else ed["back_q"]
        if not q:
            continue
        cur = q[0][0]
        if cur != t:
            continue  # stale entry (defensive; not expected in normal flow)
        # Maximal run from this queue ahead of the next heap head (if any).
        remaining = limit - granted
        run = 1
        if len(heap) > 0:
            nt, nidx, nqo = heap[0]
            for unit in itertools.islice(q, 1, remaining):
                ut = unit[0]
                if ut < nt or (ut == nt and (idx, qo) < (nidx, nqo)):
                    run += 1
                else:
                    break
        else:
            run = min(remaining, len(q))
        sink.grant(idx, qo == 0, run)
        granted += run
        if q:
            _push(heap, (q[0][0], idx, qo))
    return granted


def drain_edge_merged(view, limit, sink):
    if getattr(view, "is_shadow_view", False):
        # Frozen shadow heads: the merged choice is the same on every
        # iteration in Java (grant 1 x limit, sink clips to live queue).
        tn, tb = view.newHeadGenTime(), view.backHeadGenTime()
        if tn is None and tb is None:
            return 0
        take_new = (tb is None) or (tn is not None and tn <= tb)
        sink.grant(view.edgeIndex(), take_new, int(limit))
        return int(limit)
    granted = 0
    _ed = view._e; qn = _ed["new_q"]; qb = _ed["back_q"]; idx = view.idx
    for _ in range(limit):
        tn = qn[0][0] if qn else None
        tb = qb[0][0] if qb else None
        if tn is None and tb is None:
            break
        take_new = (tb is None) or (tn is not None and tn <= tb)
        sink.grant(idx, take_new, 1)
        granted += 1
    return granted


# ------------------------------------------------------------------ policies (mirror Java classes)
class FifoPolicy:
    key = "fifo"
    def allocate(self, now, tokens, views, sink, ctx):
        drain_oldest_global(views, sink, int(tokens), "BOTH")


class RoundRobinPolicy:
    key = "rr"
    def __init__(self):
        self.cursor = 0
    def allocate(self, now, tokens, views, sink, ctx):
        n = len(views)
        remaining = int(tokens)
        if remaining <= 0:
            return
        order = []
        for k in range(n):
            i = (self.cursor + k) % n
            v = views[i]
            if v.connected() and v.hasAny():
                order.append(i)
        active = len(order)
        if active == 0:
            return
        last_granted = -1
        while remaining > 0:
            granted_pass = 0
            share = max(1, remaining // active)
            for i in order:
                if remaining <= 0:
                    break
                v = views[i]
                if not v.connected() or not v.hasAny():
                    continue
                take = min(share, remaining)
                got = drain_edge_merged(views[i], take, sink)
                remaining -= got
                granted_pass += got
                if got > 0:
                    last_granted = i
            if granted_pass == 0:
                break
        if last_granted >= 0:
            self.cursor = (last_granted + 1) % n


class RateLimitPolicy:
    key = "ratelimit"
    def allocate(self, now, tokens, views, sink, ctx):
        # Phase 4-Prep realized scaling (mirror Java): reserve from CURRENT tokens,
        # half-up round(factor*tokensNow), capped at tokensNow (60 at constant 120).
        tok = int(tokens)
        if tok <= 0:
            return
        reserved = min(int(math.floor(float(ctx.get("rate_limit_factor", 0.5)) * tok + 0.5)), tok)
        granted_back = drain_oldest_global(views, sink, reserved, "BACK")
        remaining = int(tokens) - granted_back
        if remaining > 0:
            drain_oldest_global(views, sink, remaining, "NEW")


class NewFirstPolicy:
    key = "newfirst"
    def allocate(self, now, tokens, views, sink, ctx):
        # Phase 4-Prep realized scaling (mirror Java): quota from CURRENT tokens,
        # half-up round(quotaFactor*tokensNow), capped at tokensNow (6 at constant 120).
        tok = int(tokens)
        if tok <= 0:
            return
        quota = min(int(math.floor(float(ctx.get("quota_factor", 0.05)) * tok + 0.5)), tok)
        granted_back = drain_oldest_global(views, sink, quota, "BACK")
        remaining = int(tokens) - granted_back
        if remaining > 0:
            drain_oldest_global(views, sink, remaining, "NEW")


class ContinuousRatePolicy:
    """Ablation: per-tick backfill quota = round(R_frac * tokens), remainder to new."""
    key = "continuous_rate"
    def __init__(self, frac=0.5):
        self.frac = frac
    def allocate(self, now, tokens, views, sink, ctx):
        q = min(int(round(ctx.get("r_frac", self.frac) * int(tokens))), int(tokens))
        granted_back = drain_oldest_global(views, sink, q, "BACK")
        remaining = int(tokens) - granted_back
        if remaining > 0:
            drain_oldest_global(views, sink, remaining, "NEW")


class ProportionalRatePolicy:
    """Mirror of Java ProportionalRatePolicy (keys rl_25/rl_50/rl_75):
    reserved = Math.round(factor * tokensNow) (half-up), capped at tokensNow;
    reserve-back-then-new via drain_oldest_global (BACK quota, then NEW)."""
    def __init__(self, factor):
        factor = float(factor)
        if not (0.0 <= factor <= 1.0):
            raise ValueError(f"proportional rate factor must be in [0, 1], got {factor}")
        self.factor = factor
        self.key = "rl_" + str(int(math.floor(factor * 100.0 + 0.5)))

    def allocate(self, now, tokens, views, sink, ctx):
        tok = int(tokens)
        if tok <= 0:
            return
        reserved = min(int(math.floor(self.factor * tok + 0.5)), tok)
        granted_back = drain_oldest_global(views, sink, reserved, "BACK")
        remaining = tok - granted_back
        if remaining > 0:
            drain_oldest_global(views, sink, remaining, "NEW")


class DrrPolicy:
    """Mirror of Java DrrPolicy (key "drr"), literal spec: per tick,
    Q = max(1, tokensAtStart // activeCount); rounds scan from the persistent
    cursor; inactive edges zero their deficit; active edges earn Q, drain up
    to min(deficit, remaining) merged (drain_edge_merged), pay what they
    granted; cursor advances past the last grantee per round.  Deficit and
    cursor are policy-owned state (never telemetry)."""
    key = "drr"

    def __init__(self):
        self.deficit = []
        self.cursor = 0

    def allocate(self, now, tokens, views, sink, ctx):
        n = len(views)
        if n == 0:
            return
        if len(self.deficit) != n:
            grown = [0] * n
            for i in range(min(len(self.deficit), n)):
                grown[i] = self.deficit[i]
            self.deficit = grown
            self.cursor %= n
        remaining = int(tokens)
        if remaining <= 0:
            return
        remaining_at_start = remaining
        active_count = 0
        for v in views:
            if v.connected() and v.hasAny():
                active_count += 1
        if active_count == 0:
            return
        quantum = max(1, remaining_at_start // active_count)
        while True:
            progress = False
            start_cursor = self.cursor
            last_granted = -1
            for k in range(n):
                i = (start_cursor + k) % n
                if remaining <= 0:
                    break
                v = views[i]
                if not v.connected() or not v.hasAny():
                    self.deficit[i] = 0
                    continue
                self.deficit[i] += quantum
                take = min(self.deficit[i], remaining)
                got = drain_edge_merged(v, take, sink)
                self.deficit[i] -= got
                remaining -= got
                if got > 0:
                    progress = True
                    last_granted = i
            if last_granted >= 0:
                self.cursor = (last_granted + 1) % n
            if not progress:
                break

class BufAwarePolicy:
    """Mirror of Java BufAwarePolicy (key "bufaware", Phase 4-Diag):
    quota = min(tokens, floor(0.5*tokens + 0.5)); connected edges with
    backCount > 0 ordered by occupancy desc (backCount /
    edge_buffer_capacity when capacity > 0 else backCount as float),
    tie edgeIndex asc; grant BACK per edge in that order up to quota
    (take = min(remaining quota, backCount())); then the NEW remainder
    (tokens - granted_back) via drain_oldest_global.  Views are live
    (ideal) or shadow (imperfect) exactly as the twin dispatches them;
    the sink clips shadow grants to live queues in imperfect mode and
    the accounted takes drive the remainder, mirroring the other
    reserve-then-new policies."""
    key = "bufaware"

    def allocate(self, now, tokens, views, sink, ctx):
        tok = int(tokens)
        if tok <= 0:
            return
        cap = 0
        if isinstance(ctx, dict):
            cap = int(ctx.get("edge_buffer_capacity", 0) or 0)
        quota = min(tok, int(math.floor(0.5 * tok + 0.5)))

        def _occ(v):
            bc = int(v.backCount())
            return (bc / float(cap)) if cap > 0 else float(bc)

        eligible = [v for v in views if v.connected() and int(v.backCount()) > 0]
        eligible.sort(key=lambda v: (-_occ(v), int(v.idx)))
        granted_back = 0
        remaining_q = quota
        for v in eligible:
            if remaining_q <= 0:
                break
            take = min(remaining_q, int(v.backCount()))
            if take > 0:
                sink.grant(int(v.idx), False, take)
                granted_back += take
                remaining_q -= take
        remaining = tok - granted_back
        if remaining > 0:
            drain_oldest_global(views, sink, remaining, "NEW")


class ParamEdgePolicy:
    """Parameterized proportional-per-edge backfill policy (key "param_edge",
    Phase 4-Duel; mirrors Java ParamEdgePolicy on post-cap remainder
    redistribution and the sumW<=0 equal-weight fallback, props
    backfill.paramEdgeRb / .paramEdgeBetaOcc / .paramEdgeBetaAge).

    Per tick, with tok = int(tokens):
      quota = min(tok, floor(rb*tok + 0.5))   (half-up, capped at tok)
      candidates = connected edges with backCount > 0, from the views as
        given (live views in ideal mode, shadow views in imperfect mode)
      w_i = 1.0 + beta_occ*20*occ_i^4 + beta_age*log1p(age_b_i)/4.0
        (additive decoupling: the constant 1.0 base term is NOT reduced by
        the betas, so bo=ba=0 is uniform — backward compatible)
        occ_i = backCount_i/bufferCap if bufferCap > 0 else backCount_i/1200.0
          (bufferCap = edge_buffer_capacity from ctx, falling back to
          view.sim.edge_buffer_capacity for stub contexts)
        age_b_i = max(0, now - headBackGenTime_i), 0 if none
      raw_i = quota*w_i/sumW; base_i = floor(raw_i); alloc_i starts at
        min(base_i, backCount_i).  The remainder quota - sum(alloc_i)
        (POST-CAP, as in Java) is distributed in ONE pass in
        largest-fractional-part order (ties by edgeIndex ascending), +1
        to each candidate still below its backCount_i cap until the
        remainder is exhausted; capped base excess IS redistributed by
        this pass (single pass, at most +1 per candidate).
      If sumW <= 0, fall back to equal weights w_i = 1 (Java degenerate
        fallback: totalW = candidate count) and proceed as above.
      Phase 1: grant BACK alloc_i per candidate via the sink (in
        imperfect mode the sink clips to the live queue; accounting uses
        the granted -- i.e. requested alloc_i -- counts, exactly as
        BufAwarePolicy's accounted takes, because a blind-center policy
        cannot observe the live clipped amount).
      Phase 2 (C2): proportional NEW allocation over connected edges with
        newCount > 0 (views as given; shadow views in imperfect mode):
        occN_i = (newCount_i + backCount_i)/cap if cap > 0 else 0.0 (TOTAL
        occupancy), age_n_i = max(0, now - newHeadGenTime_i) (0 if none),
        w_new_i = (1.0 + 4.0*age_n_i) + beta_occ*40.0*occN_i^4; allocate
        rem = tok - grantedBack proportionally (floor + largest-remainder
        post-cap pass capped at newCount_i, exactly as Phase 1; equal
        weights if sumW <= 0), sink.grant(idx, True, a) per candidate.
        Rollover rem - grantedNew uses SNAPSHOT-FILL from Phase-2-start
        snapshot heads/counts (ordered by snapshot head asc, edge asc;
        fill each candidate up to snapNewCount-alloc before moving on) —
        this mirrors Java's frozen-snapshot-head drain rescan (bulk to
        min-head edge, phantom accounting), which diverges from Python's
        advancing-head heap-merge once caps bind.  With no NEW
        candidates Phase 2 is drain_oldest_global NEW directly.
      Phase 3: if budget still remains (NEW exhausted), BACK
        oldest-global spillover with the leftover.
    The env mutates rb/beta_occ/beta_age per macro step; the step kernel
    (code 8) reads the same three parameters per segment and implements
    the identical phases/rounding.
    """
    key = "param_edge"

    def __init__(self, rb=0.5, beta_occ=0.0, beta_age=0.0):
        self.rb = float(rb)
        self.beta_occ = float(beta_occ)
        self.beta_age = float(beta_age)

    def allocate(self, now, tokens, views, sink, ctx):
        tok = int(tokens)
        if tok <= 0:
            return
        quota = min(tok, int(math.floor(self.rb * tok + 0.5)))
        if quota < 0:
            quota = 0
        cap = 0
        if isinstance(ctx, dict):
            cap = int(ctx.get("edge_buffer_capacity", 0) or 0)
        if cap <= 0:
            for v in views:
                _c = getattr(getattr(v, "sim", None), "edge_buffer_capacity", 0) or 0
                if _c:
                    cap = int(_c)
                    break
        candidates = [v for v in views if v.connected() and int(v.backCount()) > 0]
        allocs = [0] * len(candidates)
        if quota > 0 and candidates:
            weights = []
            sum_w = 0.0
            for v in candidates:
                bc = int(v.backCount())
                occ = (bc / float(cap)) if cap > 0 else (bc / 1200.0)
                tb = v.backHeadGenTime()
                age_b = 0.0 if tb is None else max(0.0, float(now) - float(tb))
                w = 1.0 + self.beta_occ * 20.0 * occ * occ * occ * occ + self.beta_age * math.log1p(age_b) / 4.0
                weights.append(w)
                sum_w += w
            if sum_w <= 0.0:
                weights = [1.0] * len(candidates)
                sum_w = float(len(candidates))
            if sum_w > 0.0:
                bases = []
                fracs = []
                for v, w in zip(candidates, weights):
                    raw = quota * w / sum_w
                    b = int(math.floor(raw))
                    bases.append(b)
                    fracs.append(raw - math.floor(raw))
                    bc = int(v.backCount())
                    allocs[len(bases) - 1] = b if b < bc else bc
                remainder = quota - sum(allocs)  # POST-CAP (Java): capped excess redistributed below
                if remainder > 0:
                    order = sorted(range(len(candidates)),
                                   key=lambda i: (-fracs[i], int(candidates[i].idx)))
                    for i in order:
                        if remainder <= 0:
                            break
                        if allocs[i] < int(candidates[i].backCount()):
                            allocs[i] += 1
                            remainder -= 1
        granted_back = 0
        for v, a in zip(candidates, allocs):
            if a > 0:
                sink.grant(int(v.idx), False, int(a))
                granted_back += int(a)
        rem = tok - granted_back
        granted_new = 0
        if rem > 0:
            # C2 Phase 2: proportional NEW allocation (see docstring).
            new_cands = [v for v in views if v.connected() and int(v.newCount()) > 0]
            if not new_cands:
                granted_new = drain_oldest_global(views, sink, rem, "NEW")
            else:
                weights2 = []
                sum_w2 = 0.0
                snap_heads2 = []
                snap_ncs2 = []
                for v in new_cands:
                    nc2 = int(v.newCount()); bc2 = int(v.backCount())
                    occ2 = ((nc2 + bc2) / float(cap)) if cap > 0 else 0.0
                    tn2 = v.newHeadGenTime()
                    snap_heads2.append(tn2)
                    snap_ncs2.append(nc2)
                    age_n2 = 0.0 if tn2 is None else max(0.0, float(now) - float(tn2))
                    w2 = (1.0 + 4.0 * age_n2) + self.beta_occ * 40.0 * occ2 * occ2 * occ2 * occ2
                    weights2.append(w2)
                    sum_w2 += w2
                if sum_w2 <= 0.0:
                    weights2 = [1.0] * len(new_cands)
                    sum_w2 = float(len(new_cands))
                allocs2 = []
                fracs2 = []
                for v, w2 in zip(new_cands, weights2):
                    raw2 = rem * w2 / sum_w2
                    b2 = int(math.floor(raw2))
                    fracs2.append(raw2 - math.floor(raw2))
                    allocs2.append(min(b2, int(v.newCount())))
                rem_left = rem - sum(allocs2)  # POST-CAP (as Phase 1)
                if rem_left > 0:
                    order2 = sorted(range(len(new_cands)),
                                    key=lambda i: (-fracs2[i], int(new_cands[i].idx)))
                    for i in order2:
                        if rem_left <= 0:
                            break
                        if allocs2[i] < int(new_cands[i].newCount()):
                            allocs2[i] += 1
                            rem_left -= 1
                for v, a2 in zip(new_cands, allocs2):
                    if a2 > 0:
                        sink.grant(int(v.idx), True, int(a2))
                        granted_new += int(a2)
                left = rem - granted_new
                if left > 0:
                    # Snapshot-fill rollover (parity rationale): Java's drain
                    # rescans FROZEN per-tick snapshot heads (bulk to the
                    # min-head edge), whereas Python drain_oldest_global
                    # heap-merges ADVANCING live heads — the distributions
                    # diverge once proportional caps bind.  Fill from the
                    # Phase-2-start snapshot instead: order candidates by
                    # (snapshot headTime asc, edge idx asc) and grant each
                    # up to remaining_i = snapNewCount_i - alloc_i.
                    _roll_order = sorted(
                        range(len(new_cands)),
                        key=lambda i: (snap_heads2[i] is None,
                                       snap_heads2[i] if snap_heads2[i] is not None else 0.0,
                                       int(new_cands[i].idx)))
                    for i in _roll_order:
                        if left <= 0:
                            break
                        _rem_i = snap_ncs2[i] - allocs2[i]
                        if _rem_i <= 0:
                            continue
                        _g = min(_rem_i, left)
                        sink.grant(int(new_cands[i].idx), True, int(_g))
                        granted_new += int(_g)
                        left -= int(_g)
        rem2 = tok - granted_back - int(granted_new)
        if rem2 > 0:
            drain_oldest_global(views, sink, rem2, "BACK")


class AdaptiveHeuristicPolicy:
    key = "adaptive"
    def __init__(self):
        self.rr = RoundRobinPolicy()
    def allocate(self, now, tokens, views, sink, ctx):
        tok = int(tokens)
        if tok <= 0:
            return
        w1 = max(1, int(round(1.0 / ctx["dt"])))
        arr1s = 0
        tot_back_conn = 0
        oldest_back_age = 0.0
        for v in views:
            arr1s += v.recentArrivalsNew(w1) + v.recentArrivalsBack(w1)
            if v.connected():
                tot_back_conn += v.backCount()
            tb = v.backHeadGenTime()
            if tb is not None:
                oldest_back_age = max(oldest_back_age, now - tb)
        rho_hat = arr1s / max(1.0, w1 * tok)
        if tot_back_conn == 0:
            drain_oldest_global(views, sink, tok, "BOTH")
            return
        if rho_hat >= 1.00:
            self._reserve_then_new(views, sink, tok, int(-(-0.05 * tok // 1)) if False else _ceil(0.05 * tok))
        elif oldest_back_age > 60.0 or tot_back_conn > 20 * tok:
            drain_oldest_global(views, sink, tok, "BOTH")
        elif rho_hat >= 0.85:
            self._reserve_then_new(views, sink, tok, (tok + 1) // 2)  # Java Math.round half-up for 0.50*tok
        elif rho_hat >= 0.60:
            self.rr.allocate(now, tokens, views, sink, ctx)
        else:
            self._reserve_then_new(views, sink, tok, (tok + 1) // 2)  # Java Math.round half-up for 0.50*tok
    @staticmethod
    def _reserve_then_new(views, sink, tok, quota):
        q = min(max(0, quota), tok)
        granted_back = drain_oldest_global(views, sink, q, "BACK")
        remaining = tok - granted_back
        if remaining > 0:
            drain_oldest_global(views, sink, remaining, "NEW")


class LaggyRouterPolicy:
    """Per-edge policy router with switch-lag schedule (Phase 4).

    On a switch event at tick T (TwinSim.switch_policy configures this
    object, or begin_switch is called directly), each edge independently
    lags with probability switch_lag_pct percent, decided by the Java
    SchedulerEntity hash splitmix64(golden ^ (switchIndex*31+edge*7+777))
    % 100 < switchLagPct (switchIndex starts at 1):
    lagging edges keep the OLD underlying policy until tick
    T + lagTicks (exclusive); all other edges use the new policy
    immediately.  switchIndex increments per switch event (first = 1).

    Allocation order (documented divergence candidate vs Java, whose
    SchedulerEntity does a preliminary old-policy allocation): Phase 1
    allocates the old policy over the lagging-edge subset with the full
    remaining token budget; Phase 2 allocates the new policies grouped
    by policy identity in ascending first-edge order, each group over
    its edge subset with the remaining budget.  With lagPct == 0 this
    degenerates to the plain new policy over all views (legacy exact).
    The old policy must be an underlying policy, not another router
    (TwinSim.switch_policy unwraps routers to their new policy).
    """

    key = "laggy_router"

    def __init__(self, policies_by_edge=None, old_policy=None, new_policy=None,
                 lag_ticks=0, lag_pct=0, switch_tick=0, switch_index=0):
        self.policies_by_edge = dict(policies_by_edge or {})
        self._new_default = new_policy
        if new_policy is not None and not self.policies_by_edge:
            self._new_default = new_policy
        self.old_policy = old_policy
        self.lag_ticks = int(lag_ticks)
        self.lag_pct = int(lag_pct)
        self.switch_tick = int(switch_tick)
        self.switch_index = int(switch_index)
        self._lag_edges = None  # computed lazily once the edge count is known

    def begin_switch(self, old_policy, tick, lag_ticks=None, lag_pct=None, switch_index=None):
        self.old_policy = old_policy
        self.switch_tick = int(tick)
        if lag_ticks is not None:
            self.lag_ticks = int(lag_ticks)
        if lag_pct is not None:
            self.lag_pct = int(lag_pct)
        if switch_index is not None:
            self.switch_index = int(switch_index)
        self._lag_edges = None
        return self

    def _ensure_lag_set(self, n):
        if self._lag_edges is None:
            if self.lag_pct <= 0 or self.old_policy is None:
                self._lag_edges = set()
            else:
                self._lag_edges = {
                    e for e in range(n)
                    if (switch_lag_hash(e, self.switch_index) % 100) < self.lag_pct
                }
        return self._lag_edges

    def _new_for_edge(self, edge):
        pol = self.policies_by_edge.get(edge, self._new_default)
        if pol is None:
            pol = self.old_policy
        return pol

    def _unwrap_new(self):
        if self._new_default is not None:
            return self._new_default
        for _e in sorted(self.policies_by_edge):
            return self.policies_by_edge[_e]
        return self.old_policy

    def allocate(self, now, tokens, views, sink, ctx):
        tick = int(ctx.get("tick", 0)) if isinstance(ctx, dict) else 0
        idxs = [v.idx for v in views]
        lag_set = self._ensure_lag_set(max(idxs) + 1 if idxs else 0)
        still_lagging = (tick < self.switch_tick + self.lag_ticks)
        remaining = int(tokens)
        if remaining <= 0:
            return

        def _subset(edges):
            wanted = set(edges)
            return [views[i] for i, v in enumerate(views) if v.idx in wanted]

        if still_lagging and self.old_policy is not None:
            lag_edges = [e for e in idxs if e in lag_set]
            if lag_edges:
                before = sink.counts[0] + sink.counts[1]
                self.old_policy.allocate(now, remaining, _subset(lag_edges), sink, ctx)
                remaining -= (sink.counts[0] + sink.counts[1] - before)
                if remaining <= 0:
                    return
        # Phase 2: switched edges grouped by new-policy identity (ascending).
        groups = []
        group_pos = {}
        for e in sorted(idxs):
            if still_lagging and e in lag_set and self.old_policy is not None:
                continue
            pol = self._new_for_edge(e)
            if pol is None:
                continue
            key = id(pol)
            if key not in group_pos:
                group_pos[key] = len(groups)
                groups.append((pol, []))
            groups[group_pos[key]][1].append(e)
        for pol, edges in groups:
            if remaining <= 0:
                break
            before = sink.counts[0] + sink.counts[1]
            pol.allocate(now, remaining, _subset(edges), sink, ctx)
            remaining -= (sink.counts[0] + sink.counts[1] - before)


RouterPolicy = LaggyRouterPolicy


def _ceil(x):
    import math
    return int(math.ceil(x))


class JavaRandom:
    """Port of java.util.Random (48-bit LCG) for UnitRegistry reservoir parity."""
    _MASK48 = (1 << 48) - 1
    def __init__(self, seed):
        self._seed = (seed ^ 0x5DEECE66D) & self._MASK48
    def _next(self, bits):
        self._seed = (self._seed * 0x5DEECE66D + 0xB) & self._MASK48
        return self._seed >> (48 - bits)
    def next_int(self, bound):
        seed = self._seed
        if bound & -bound == bound:  # power of two (next(31): seed >> 17)
            seed = (seed * 0x5DEECE66D + 0xB) & 0xFFFFFFFFFFFF
            self._seed = seed
            return (bound * (seed >> 17)) >> 31
        while True:
            seed = (seed * 0x5DEECE66D + 0xB) & 0xFFFFFFFFFFFF
            bits = seed >> 17
            val = bits % bound
            # Java int overflow semantics for the rejection test:
            x = (bits - val + (bound - 1)) & 0xFFFFFFFF
            if x >= 0x80000000:
                x -= 0x100000000
            if x >= 0:
                self._seed = seed
                return val


POLICY_CLASSES = {"fifo": FifoPolicy, "rr": RoundRobinPolicy, "ratelimit": RateLimitPolicy,
                  "newfirst": NewFirstPolicy, "adaptive": AdaptiveHeuristicPolicy,
                  "rl_25": lambda: ProportionalRatePolicy(0.25),
                  "rl_50": lambda: ProportionalRatePolicy(0.50),
                  "rl_75": lambda: ProportionalRatePolicy(0.75),
                  "drr": DrrPolicy, "bufaware": BufAwarePolicy,
                  "param_edge": lambda: ParamEdgePolicy(0.5, 0.0, 0.0)}


def make_policy(key):
    return POLICY_CLASSES[key]()


_OBS_SPEC_MODULE = None


def _load_obs_spec():
    """Load sibling obs_spec.py by path (robust to sys.path / package import styles)."""
    global _OBS_SPEC_MODULE
    if _OBS_SPEC_MODULE is not None:
        return _OBS_SPEC_MODULE
    try:
        from obs_spec import build_dc_context_from_sim as _b
        _OBS_SPEC_MODULE = sys.modules["obs_spec"]
        return _OBS_SPEC_MODULE
    except Exception:
        pass
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("obs_spec", Path(__file__).resolve().parent / "obs_spec.py")
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    _OBS_SPEC_MODULE = _mod
    return _mod


# ------------------------------------------------------------------ numba fifo kernel
# Optional fast path for run_to_end with the fifo policy under ideal/default
# knobs only (see TwinSim._run_kernel).  It replays the identical event
# semantics as the Python engine: same heap order (time, seq) with the same
# seed/push seq allocation order, same float expressions in the same order,
# same batched-equivalent global-oldest merge at ticks, same JavaRandom
# reservoir stream.  Any failure falls back to the Python engine (the kernel
# only mutates wrapper-owned arrays, never sim state).  Kind codes below must
# match K_EMIT..K_TICK above.
_FIFO_KERNEL = None


try:
    import numba
    import numpy as np

    _numba = numba
except Exception:  # numba/numpy unavailable: Python engine path is used
    numba = None
    _numba = None
    np = None

if _numba is not None:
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
                              seg_p2, seg_p3):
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
                                _w8 = 1.0 + _bo8 * 20.0 * _occ8 * _occ8 * _occ8 * _occ8 + _ba8 * np.log1p(_age8) / 4.0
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
                                    _wn8 = (1.0 + 4.0 * _agen8) + _bo8 * 40.0 * _occn8 * _occn8 * _occn8 * _occn8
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
                    # rr(1): RoundRobinPolicy.allocate verbatim — order snapshot from
                    #   the persistent cursor, share=max(1,remaining//active) per pass,
                    #   _edge_merge_nb (drain_edge_merged) per edge, cursor=(last+1)%n.
                    # drr(5): Java DrrPolicy literal — Q=max(1,tokens//activeCount) at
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

        _FIFO_KERNEL_IMPL = _fifo_kernel_impl
else:
    _FIFO_KERNEL_IMPL = None


def _fifo_kernel_build():
    """Module-level numba fifo kernel (cacheable across processes) or None."""
    if _FIFO_KERNEL_IMPL is None:
        return None
    return (_FIFO_KERNEL_IMPL, np)


# ------------------------------------------------------------------ telemetry snapshot store
class TwinSim:
    def __init__(self, ep_dir=None, rate_limit_factor=RATE_LIMIT_FACTOR, quota_factor=BACKFILL_QUOTA_FACTOR, seed=0,
                 timestamps=None, outages=None, eff_tokens=None, num_edges=None, meta=None,
                 control_plane_mode="ideal", telemetry_delay_ticks=0, telemetry_loss_pct=0,
                 grant_delay_ticks=0, switch_lag_ticks=0, switch_lag_pct=0,
                 edge_buffer_capacity=0, packet_ttl_s=0.0, coupled_stall=False):
        # ---- Phase-4 control-plane / physical knobs (defaults = legacy exact) ----
        _mode = str(control_plane_mode).lower()
        if _mode not in ("ideal", "imperfect"):
            raise ValueError(f"control_plane_mode must be 'ideal' or 'imperfect', got {control_plane_mode!r}")
        if int(telemetry_delay_ticks) < 0 or int(grant_delay_ticks) < 0 or int(switch_lag_ticks) < 0:
            raise ValueError("telemetry/grant/switch-lag tick delays must be >= 0")
        if not (0 <= int(telemetry_loss_pct) <= 5):
            raise ValueError(f"telemetry_loss_pct must be an int percent in 0..5, got {telemetry_loss_pct!r}")
        if not (0 <= int(switch_lag_pct) <= 100):
            raise ValueError(f"switch_lag_pct must be in 0..100, got {switch_lag_pct!r}")
        if int(edge_buffer_capacity) < 0:
            raise ValueError("edge_buffer_capacity must be >= 0 (0 = infinite)")
        if float(packet_ttl_s) < 0:
            raise ValueError("packet_ttl_s must be >= 0 (0 = off)")
        self.control_plane_mode = _mode
        self.telemetry_delay_ticks = int(telemetry_delay_ticks)
        self.telemetry_loss_pct = int(telemetry_loss_pct)
        self.grant_delay_ticks = int(grant_delay_ticks)
        self.switch_lag_ticks = int(switch_lag_ticks)
        self.switch_lag_pct = int(switch_lag_pct)
        self.edge_buffer_capacity = int(edge_buffer_capacity)
        self.packet_ttl_s = float(packet_ttl_s)
        self.coupled_stall = bool(coupled_stall)
        self._w1 = max(1, int(math.floor(1.0 / DT + 0.5)))
        self._reservoir_rng = JavaRandom(seed * 7919 + 13)
        self._reservoirs = {True: ([], 0), False: ([], 0)}  # is_new -> (samples, held)
        self._res_n = {True: 0, False: 0}
        if timestamps is None:
            if ep_dir is None:
                raise ValueError("TwinSim requires ep_dir (canonical loading) or timestamps (from_arrays)")
            self.meta, timestamps, outages = load_episode(ep_dir)
            if eff_tokens is None:
                eff_tokens = load_capacity(ep_dir)  # None when absent -> constant TOKENS (Phase-3 parity)
            self.n = int(self.meta["num_edges"])
        else:
            outages = outages if outages is not None else [[] for _ in range(len(timestamps))]
            self.n = int(num_edges) if num_edges is not None else len(timestamps)
            self.meta = dict(meta) if meta is not None else {"num_edges": self.n}
            self.meta.setdefault("num_edges", self.n)
            timestamps = [list(timestamps[e]) if e < len(timestamps) else [] for e in range(self.n)]
            outages = [list(outages[e]) if e < len(outages) else [] for e in range(self.n)]
        self.eff_tokens = None if eff_tokens is None else [float(x) for x in list(eff_tokens)]
        self.ctx = {"dt": DT, "rate_limit_tokens": tokens_for(rate_limit_factor),
                    "quota_tokens": tokens_for(quota_factor), "r_frac": rate_limit_factor,
                    "rate_limit_factor": float(rate_limit_factor),
                    "quota_factor": float(quota_factor),
                    "edge_buffer_capacity": int(self.edge_buffer_capacity)}
        self.edges = []
        for e in range(self.n):
            self.edges.append({
                "new_q": deque(), "back_q": deque(), "inflight": deque(),
                "link_up": True, "busy": False,
                "gen_new": 0, "gen_back": 0,
                "gen_time_sum_new": 0.0, "gen_time_sum_back": 0.0,
                "has_link_change": False, "last_link_change": float("nan"),
                "last_down_start": float("nan"), "last_down_duration": 0.0,
                "last_up_time": float("nan"),
            })
        self.cum_grant_new = [0] * self.n
        self.cum_grant_back = [0] * self.n
        self.cum_gen_new = [0] * self.n
        self.cum_gen_back = [0] * self.n
        self.gen_new_snap = []     # per-tick snapshot lists (index = tickCounter)
        self.gen_back_snap = []
        self.grant_new_snap = []
        self.grant_back_snap = []
        self.shadow_gen_snap = []  # per-tick believed genCum totals (tick-start)
        self.delivered_snap = []   # per-tick cumulative deliveries (tick-start)
        self.shadow_gen_total = 0
        self._delivered_total = 0
        self._grant_issue_back_hist = []
        self._grant_issue_new_hist = []
        self.grant_ledger = deque()  # [issue_time, remaining] FIFO, center delay
        self.dropped_new = 0
        self.dropped_back = 0
        self.dropped_ttl_new = 0
        self.dropped_ttl_back = 0
        self._tick_start_done = -1
        self._shadow_pending = deque()  # (arrival_tick, edge, snapshot)
        self._shadow = [{
            "believed_up": False, "down_detected": False,
            "down_first_time": None, "reconnect_detect_time": None,
            "newCount": 0, "backCount": 0,
            "headNewGen": None, "headBackGen": None,
            "meanGenNew": None, "meanGenBack": None,
            "genCumNew": 0, "genCumBack": 0, "_gen_tick": None,
            "_link_up": False, "_inFlight": 0,
            "_believed_change_time": None, "_detected_down_duration": 0.0,
        } for _ in range(self.n)]
        self.shadow_gen_new_snap = []
        self.shadow_gen_back_snap = []
        self._switch_index = 1  # Java policySwitchCount starts at 1 on first switch
        self._last_policy = None
        self._active_policy = None
        self.tick_counter = 0
        self.now = 0.0
        self.heap = []
        self.seq = 0
        self.live = {}             # unit_id -> unit (gen, is_new, edge)
        self.next_uid = 0
        # registry counters/metrics (mirror UnitRegistry)
        self.reg = {
            "gen_new": 0, "gen_back": 0, "deliv_new": 0, "deliv_back": 0,
            "sum_new": 0.0, "sum_back": 0.0, "delays_new": [], "delays_back": [],
            "backlog_area": 0.0, "backlog_peak": 0, "arrivals_tick": 0,
            "outages": 0, "restores": 0, "drain_starts": [None] * self.n,
            "drain_durations": [], "gen_back_edge": [0] * self.n, "deliv_back_edge": [0] * self.n,
            "data_start": -1.0, "fresh_miss_new": 0,
            # Diagnostic PLR split (link state at drop time); see metrics().
            "dropped_offline": 0, "dropped_online": 0,
        }
        self.recent_deliveries = deque()   # (t, delay, is_new) since last drained by env
        self.tick_backlog = []             # (t, backlog_new, backlog_back) post-grant per tick
        self.dropped_cum_tick = []         # cumulative drops (all causes) post-grant per tick, aligned tick_backlog
        # seed events: sensor emits, link device events, first tick (built then heapified; same seq order as pushes)
        _ev = []
        def _nxt():
            self.seq += 1
            return self.seq
        for e, ts_list in enumerate(timestamps):
            for ts in ts_list:
                _ev.append((ts, _nxt(), K_EMIT, (e, ts)))
        for e, ivs in enumerate(outages):
            for a, b in ivs:
                _ev.append((a + EPS, _nxt(), K_LINK, (e, False)))
                _ev.append((b + EPS, _nxt(), K_LINK, (e, True)))
        _ev.append((EPS, _nxt(), K_TICK, None))
        heapq.heapify(_ev)
        self.heap = _ev
        self._timestamps = timestamps
        self._outages = outages
        self.views = [TwinView(self, i) for i in range(self.n)]
        self._shadow_views = [TwinShadowView(self, i) for i in range(self.n)]
        self.finished = False
        self.last_tick_info = None
        # Phase 3.5: per-tick token history + tick-start DcContext (SchedulerEntity mirror)
        self.tick_tokens = []
        self.current_dc_context = None
        self.engine_path = "python"
        self._kernel_active = None
        self._k_started = False
        # Lazy DcContext cache (built on first dcContext() access per tick)
        self._dc_snapshot_tick = -1
        self._dc_cache_tick = -1
        self._dc_cached = None
        self._dc_snapshot = None
        self._last_tick_new = 0
        self._last_tick_back = 0

    def _back_write_rate(self, tick):
        """Back grants issued in the last w1 ticks before tick, per second."""
        hist = self._grant_issue_back_hist
        end = min(int(tick), len(hist))
        start = max(0, int(tick) - self._w1)
        if end <= start:
            return 0.0
        return sum(hist[start:end]) / float(self._w1 * DT)

    def tokens_for_tick(self, tick):
        """Budget for a tick: eff_tokens clamped (Java CapacityLoader.tokensAt), else TOKENS.

        Coupled stall (Phase 4, only when coupled_stall=True): with
        writeRate1s = back grants issued over the last 10 ticks (units/s),
        knee = 0.6*Cnom, factor = 1/(1+(writeRate-knee)/knee) above the
        knee else 1, and a GC pause (0 tokens for 3 ticks) triggered when
        writeRate > knee and splitmix64(tick ^ 0x51AB) % 250 == 0.
        tokens = 0 if paused else round-half-up(base * factor).
        """
        base = _capacity_tokens_at(self.eff_tokens, tick)
        if not self.coupled_stall or base <= 0:
            return base
        tick = int(tick)
        knee = 0.6 * C_CAPACITY
        for lag in (0, 1, 2):
            tt = tick - lag
            if tt < 0:
                continue
            if self._back_write_rate(tt) > knee and splitmix64(tt ^ 0x51AB) % 250 == 0:
                return 0
        wr = self._back_write_rate(tick)
        if wr <= knee:
            return base
        factor = 1.0 / (1.0 + (wr - knee) / knee)
        return int(math.floor(base * factor + 0.5))

    @classmethod
    def from_arrays(cls, timestamps, outages, eff_tokens=None, n_edges=None, seed=0,
                    rate_limit_factor=RATE_LIMIT_FACTOR, quota_factor=BACKFILL_QUOTA_FACTOR,
                    **sim_kwargs):
        """In-memory constructor for the sampler env (canonical-dir loading stays default).

        timestamps: per-edge emission times (s), as load_episode returns.
        outages: per-edge (start_s, end_s) DOWN intervals.
        eff_tokens: per-tick budget array (tick,eff_tokens), or None for constant TOKENS.
        n_edges: edge count (defaults to len(timestamps)).
        """
        n = int(n_edges) if n_edges is not None else len(timestamps)
        eff = None if eff_tokens is None else [float(x) for x in list(eff_tokens)]
        meta = {"num_edges": n, "source": "from_arrays",
                "capacity_mode": "trace" if eff is not None else "constant"}
        return cls(ep_dir=None, rate_limit_factor=rate_limit_factor, quota_factor=quota_factor,
                   seed=seed, timestamps=timestamps, outages=outages, eff_tokens=eff,
                   num_edges=n, meta=meta, **sim_kwargs)

    def _push(self, t, kind, payload):
        self.seq += 1
        heapq.heappush(self.heap, (t, self.seq, kind, payload))

    def window_count(self, edge, w, snap_name, cum_now):
        target = self.tick_counter - w
        if target < 0:
            base = 0
        else:
            base = getattr(self, snap_name)[target][edge]
        return max(0, int(cum_now - base))

    def _lazy_dc_context(self):
        """Tick-start DcContext built on first dcContext() access (cache per tick).

        Tick-start snapshot refs are captured in _do_tick (gen/grant snapshot
        lists for the tick, previous-tick grant counts, this tick's tokens), so
        the built context is identical to the former unconditional tick-start
        build regardless of when in the tick it is first accessed.  Static
        policies that never access dcContext() pay nothing.
        """
        tick = self._dc_snapshot_tick
        if tick < 0:
            return None
        if self._dc_cache_tick == tick:
            return self._dc_cached
        (gen_new, gen_back, grant_new, grant_back, last_new, last_back, tokens,
         shadow_total, delivered_total, ledger_head, shadow_copies) = self._dc_snapshot
        w1 = max(1, int(math.floor(1.0 / DT + 0.5)))

        def _win(cur, snap_list, w):
            base_tick = tick - w
            if base_tick < 0:
                return sum(cur)
            base = snap_list[base_tick]
            return sum(c - b for c, b in zip(cur, base))

        def _snap_scalar(snap_list, idx):
            if idx < 0 or idx >= len(snap_list):
                return 0
            entry = snap_list[idx]
            return int(sum(entry)) if isinstance(entry, (list, tuple)) else int(entry)

        grants1s = max(0, _win(grant_new, self.grant_new_snap, w1) + _win(grant_back, self.grant_back_snap, w1))
        back_grants1s = max(0, _win(grant_back, self.grant_back_snap, w1))
        # Phase-4 builder semantics (obs_spec.build_dc_context_from_sim at tick start):
        # arrivals are shadow-observed, arrivals5s mirrors arrivals1s.
        observed_arrivals1s = max(0, shadow_total - _snap_scalar(self.shadow_gen_snap, tick - w1))
        arrivals1s = observed_arrivals1s
        arrivals5s = arrivals1s
        delivered1s = max(0, delivered_total - _snap_scalar(self.delivered_snap, tick - w1))
        realized_throughput1s = delivered1s / float(w1 * DT) if w1 * DT > 0 else 0.0
        center_delay_ms = max(0.0, (tick - ledger_head) * DT * 1000.0) if ledger_head is not None else 0.0
        _obs = _load_obs_spec()
        dc = _obs.compute_dc_context(
            tokens, self.tick_tokens[:tick + 1], arrivals1s, arrivals5s,
            grants1s, back_grants1s, _obs.fallback_prev_action_of(last_new, last_back), dt=DT,
            shadow=shadow_copies, observed_arrivals1s=observed_arrivals1s,
            realized_throughput1s=realized_throughput1s, center_delay_ms=center_delay_ms,
            grants_issued1s=grants1s)
        self._dc_cache_tick = tick
        self._dc_cached = dc
        self.current_dc_context = dc
        return dc

    # ---------------- event handlers ----------------
    def _on_emit(self, e, ts):
        self.seq += 1
        heapq.heappush(self.heap, (ts + SENSOR_LATENCY + INGEST_DELAY, self.seq, K_SENDUP, e))

    def _record_drop_split(self, count, link_up):
        # Diagnostic PLR split (metrics only, no physics change): classify
        # count packets dropped on an edge whose TRUE link state at drop
        # time was down (offline) or up (online). Every Python-path drop
        # site (_on_sendup admission, _expire_ttl prefixes) calls this
        # exactly once per dropped packet, so droppedOffline +
        # droppedOnline == droppedTotal by construction.
        if count <= 0:
            return
        _key = "dropped_online" if link_up else "dropped_offline"
        self.reg[_key] = int(self.reg.get(_key, 0)) + int(count)

    def _on_sendup(self, e, t):
        ed = self.edges[e]
        is_new = ed["link_up"]
        uid = self.next_uid; self.next_uid += 1
        unit = (t, is_new, e, uid)
        reg = self.reg
        if is_new:
            ed["gen_new"] += 1; reg["gen_new"] += 1; self.cum_gen_new[e] += 1
        else:
            ed["gen_back"] += 1; reg["gen_back"] += 1; self.cum_gen_back[e] += 1
            reg["gen_back_edge"][e] += 1
        if reg["data_start"] < 0:
            reg["data_start"] = t
        # Finite edge buffer: drop at sendup when total queued >= capacity.
        # The unit still counts as generated (conservation in metrics()).
        _cap = self.edge_buffer_capacity
        if _cap:
            if len(ed["new_q"]) + len(ed["back_q"]) >= _cap:
                if is_new:
                    self.dropped_new += 1
                else:
                    self.dropped_back += 1
                # Admission drop: classify by link state at drop time
                # (is_new IS ed["link_up"] at sendup by construction).
                self._record_drop_split(1, ed["link_up"])
                return
        self.live[uid] = unit
        if is_new:
            ed["new_q"].append(unit)
            ed["gen_time_sum_new"] += t
        else:
            ed["back_q"].append(unit)
            ed["gen_time_sum_back"] += t

    def _on_link(self, e, up, t):
        ed = self.edges[e]
        if ed["link_up"] == up:
            return
        ed["link_up"] = up
        ed["has_link_change"] = True
        ed["last_link_change"] = t
        if up:
            if ed["last_down_start"] == ed["last_down_start"]:  # not NaN
                ed["last_down_duration"] = t - ed["last_down_start"]
            ed["last_up_time"] = t
            backlog = len(ed["new_q"]) + len(ed["back_q"]) + len(ed["inflight"])
            if backlog > 0:
                self.reg["restores"] += 1
                self.reg["drain_starts"][e] = t
            if ed["inflight"]:
                self.seq += 1
                heapq.heappush(self.heap, (t + EPS, self.seq, K_NORTH, e))
        else:
            ed["last_down_start"] = t
            self.reg["outages"] += 1

    def _transmit_next(self, e, t):
        ed = self.edges[e]
        unit = ed["inflight"].popleft()
        ed["busy"] = True
        heap = self.heap
        self.seq += 1
        heapq.heappush(heap, (t + NET_DELAY, self.seq, K_NORTH, e))
        self.seq += 1
        heapq.heappush(heap, (t + NET_DELAY + UPLINK_LATENCY, self.seq, K_ARRIVE, unit))

    def _north_update(self, e, t):
        ed = self.edges[e]
        if not ed["link_up"]:
            # return granted-but-unsent units preserving order (popLast + addFirst)
            inflight = ed["inflight"]
            qn = ed["new_q"]; qb = ed["back_q"]
            sn = ed["gen_time_sum_new"]; sb = ed["gen_time_sum_back"]
            while inflight:
                unit = inflight.pop()
                if unit[1]:
                    qn.appendleft(unit); sn += unit[0]
                else:
                    qb.appendleft(unit); sb += unit[0]
            ed["gen_time_sum_new"] = sn; ed["gen_time_sum_back"] = sb
            ed["busy"] = False
            return
        inflight = ed["inflight"]
        if not inflight:
            ed["busy"] = False
            return
        # inline _transmit_next: hand the head in-flight unit to the wire
        unit = inflight.popleft()
        ed["busy"] = True
        heap = self.heap
        self.seq += 1
        heapq.heappush(heap, (t + NET_DELAY, self.seq, K_NORTH, e))
        self.seq += 1
        heapq.heappush(heap, (t + NET_DELAY + UPLINK_LATENCY, self.seq, K_ARRIVE, unit))

    def _on_grant(self, e, units, t):
        ed = self.edges[e]
        if not ed["link_up"]:
            qn = ed["new_q"]; qb = ed["back_q"]
            sn = ed["gen_time_sum_new"]; sb = ed["gen_time_sum_back"]
            for unit in reversed(units):
                if unit[1]:
                    qn.appendleft(unit); sn += unit[0]
                else:
                    qb.appendleft(unit); sb += unit[0]
            ed["gen_time_sum_new"] = sn; ed["gen_time_sum_back"] = sb
            return
        ed["inflight"].extend(units)
        if not ed["busy"]:
            self._north_update(e, t)

    def _on_arrive(self, unit, t):
        gen, is_new, e, uid = unit
        if self.live.pop(uid, None) is None:
            return
        delay = max(0.0, t - gen)
        reg = self.reg
        reg["arrivals_tick"] += 1
        self._delivered_total += 1
        # Center FIFO ledger consumption (one issued unit delivered).
        ledger = self.grant_ledger
        if ledger:
            head = ledger[0]
            head[1] -= 1
            if head[1] <= 0:
                ledger.popleft()
        _res_n = self._res_n
        _n = _res_n[is_new] + 1
        _res_n[is_new] = _n
        _samples, _held = self._reservoirs[is_new]
        if _held < 12000:
            _samples.append(delay); _held += 1
            self._reservoirs[is_new] = (_samples, _held)
        else:
            # Inline JavaRandom.next_int(_n) (identical stream to the class).
            rng = self._reservoir_rng
            seed = rng._seed
            bound = _n
            if bound & -bound == bound:
                seed = (seed * 0x5DEECE66D + 0xB) & 0xFFFFFFFFFFFF
                _j = (bound * (seed >> 17)) >> 31
                rng._seed = seed
            else:
                while True:
                    seed = (seed * 0x5DEECE66D + 0xB) & 0xFFFFFFFFFFFF
                    bits = seed >> 17
                    _j = bits % bound
                    x = (bits - _j + (bound - 1)) & 0xFFFFFFFF
                    if x >= 0x80000000:
                        x -= 0x100000000
                    if x >= 0:
                        break
                rng._seed = seed
            if _j < 12000:
                _samples[_j] = delay
        if is_new:
            reg["deliv_new"] += 1; reg["sum_new"] += delay
            if delay > 1.0:
                reg["fresh_miss_new"] = reg.get("fresh_miss_new", 0) + 1
        else:
            reg["deliv_back"] += 1; reg["sum_back"] += delay
            reg["deliv_back_edge"][e] += 1
        self.recent_deliveries.append((t, delay, is_new))

    # ---------------- Phase-4 tick-start housekeeping + center shadow ----------------
    def _make_snapshot(self, ed):
        nq = ed["new_q"]; bq = ed["back_q"]
        nn = len(nq); nb = len(bq)
        return {
            "inFlight": len(ed["inflight"]),
            "newCount": nn, "backCount": nb,
            "headNewGen": (nq[0][0] if nn else None),
            "headBackGen": (bq[0][0] if nb else None),
            "meanGenNew": (ed["gen_time_sum_new"] / nn if nn else None),
            "meanGenBack": (ed["gen_time_sum_back"] / nb if nb else None),
            "genCumNew": ed["gen_new"], "genCumBack": ed["gen_back"],
            "linkUp": ed["link_up"],
        }

    def _apply_shadow_report(self, e, snap, tick_time, arrival_tick, set_belief=True):
        sh = self._shadow[e]
        self.shadow_gen_total += (snap["genCumNew"] + snap["genCumBack"]) - (sh["genCumNew"] + sh["genCumBack"])
        sh["newCount"] = snap["newCount"]; sh["backCount"] = snap["backCount"]
        sh["headNewGen"] = snap["headNewGen"]; sh["headBackGen"] = snap["headBackGen"]
        sh["meanGenNew"] = snap["meanGenNew"]; sh["meanGenBack"] = snap["meanGenBack"]
        sh["genCumNew"] = snap["genCumNew"]; sh["genCumBack"] = snap["genCumBack"]
        sh["_gen_tick"] = arrival_tick  # arrival tick (Java freshness basis)
        sh["_link_up"] = snap["linkUp"]
        sh["_inFlight"] = snap.get("inFlight", 0)
        if not set_belief:
            return
        if snap["linkUp"]:
            if sh["down_detected"]:
                sh["reconnect_detect_time"] = tick_time
                if sh["down_first_time"] is not None:
                    sh["_detected_down_duration"] = tick_time - sh["down_first_time"]
                sh["_believed_change_time"] = tick_time
                sh["down_first_time"] = None
            sh["believed_up"] = True
            sh["down_detected"] = False
        else:
            if not sh["down_detected"]:
                sh["down_detected"] = True
                sh["down_first_time"] = tick_time
                sh["_believed_change_time"] = tick_time
            sh["believed_up"] = False

    def _expire_ttl(self, tick_time):
        if self.packet_ttl_s <= 0:
            return
        threshold = (tick_time + EPS) - self.packet_ttl_s  # tick event clock ~= EPS + tick*DT (Java)
        live = self.live
        for ed in self.edges:
            _expired = 0
            q = ed["new_q"]
            while q and q[0][0] < threshold:
                unit = q.popleft()
                ed["gen_time_sum_new"] -= unit[0]
                live.pop(unit[3], None)
                self.dropped_ttl_new += 1
                _expired += 1
            q = ed["back_q"]
            while q and q[0][0] < threshold:
                unit = q.popleft()
                ed["gen_time_sum_back"] -= unit[0]
                live.pop(unit[3], None)
                self.dropped_ttl_back += 1
                _expired += 1
            # TTL prefix expiry: classify by this edge's link state NOW.
            self._record_drop_split(_expired, ed["link_up"])

    def _process_tick_start(self, tick):
        """Idempotent per-tick housekeeping: TTL expiry, then shadow update.

        Ideal mode: the shadow snapshot is the live truth at tick start
        (delay/loss/staleness bypassed).  Imperfect mode: a report is
        generated from true state each tick, dropped if the link is down
        at generation or by splitmix64 loss, and delivered after
        telemetry_delay_ticks; belief follows fresh reports, a down
        report, or staleness >= 1.0 s (frozen last report while down).
        Safe to call early at an env tick boundary: the tick's live
        state is final at that point, and _do_tick reuses the result.
        """
        tick = int(tick)
        if tick <= self._tick_start_done:
            return
        self._tick_start_done = tick
        tick_time = tick * DT
        self._expire_ttl(tick_time)
        if self.control_plane_mode == "ideal":
            for e, ed in enumerate(self.edges):
                self._apply_shadow_report(e, self._make_snapshot(ed), tick_time, tick)
            return
        delay = self.telemetry_delay_ticks
        for e, ed in enumerate(self.edges):
            if not ed["link_up"]:
                continue  # report dropped: link down at generation
            if splitmix64_loss(tick, e, self.telemetry_loss_pct):
                continue
            self._shadow_pending.append((tick + delay, e, self._make_snapshot(ed), tick))
        pending = self._shadow_pending
        while pending and pending[0][0] <= tick:
            _arrival, e, snap, _gen_tick = pending.popleft()
            self._apply_shadow_report(e, snap, tick_time, tick, set_belief=False)
        # Java updateBeliefs: fresh = last report arrived <=1.0 s ago (arrival
        # basis) and linkUp; otherwise detected-down (from the first tick
        # when no report has ever arrived). Reconnect tick on down->up.
        for sh in self._shadow:
            arrival = sh["_gen_tick"]
            fresh = (arrival is not None and sh["_link_up"]
                     and (tick - arrival) * DT <= 1.0 + 1e-9)
            if fresh:
                if sh["down_detected"]:
                    sh["reconnect_detect_time"] = tick_time
                    if sh["down_first_time"] is not None:
                        sh["_detected_down_duration"] = tick_time - sh["down_first_time"]
                    sh["_believed_change_time"] = tick_time
                sh["down_detected"] = False
                sh["down_first_time"] = None
                sh["believed_up"] = True
            else:
                if not sh["down_detected"]:
                    sh["down_detected"] = True
                    sh["down_first_time"] = tick_time
                    sh["_believed_change_time"] = tick_time
                sh["believed_up"] = False

    @staticmethod
    def _underlying_policy(policy):
        if isinstance(policy, LaggyRouterPolicy):
            return policy._unwrap_new()
        return policy

    def switch_policy(self, new_policy, tick_index=None):
        """Register a macro policy switch at tick_index (default: current tick).

        A LaggyRouterPolicy (or dict edge->policy) is configured with the
        sim switch-lag schedule and the previous underlying policy as its
        old policy; the sim-wide switch index increments per event.
        Returns the effective policy to pass to step_until_next_tick.
        """
        tick = self.tick_counter if tick_index is None else int(tick_index)
        old = self._underlying_policy(self._last_policy)
        if isinstance(new_policy, LaggyRouterPolicy):
            new_policy.begin_switch(old_policy=old, tick=tick,
                                    lag_ticks=self.switch_lag_ticks,
                                    lag_pct=self.switch_lag_pct,
                                    switch_index=self._switch_index)
            self._switch_index += 1
            effective = new_policy
        elif isinstance(new_policy, dict):
            effective = LaggyRouterPolicy(
                policies_by_edge=new_policy, old_policy=old,
                lag_ticks=self.switch_lag_ticks, lag_pct=self.switch_lag_pct,
                switch_tick=tick, switch_index=self._switch_index)
            self._switch_index += 1
        else:
            effective = new_policy
        self._active_policy = effective
        return effective

    def _do_tick(self, policy, t):
        self.ctx["tick"] = self.tick_counter
        # Tick-start housekeeping (TTL expiry + center shadow), idempotent.
        self._process_tick_start(self.tick_counter)
        # per-tick budget: eff_tokens[tickCounter] clamped when capacity present, else TOKENS
        tokens = self.tokens_for_tick(self.tick_counter)
        # snapshot at tick start (before allocate)
        self.gen_new_snap.append(list(self.cum_gen_new))
        self.gen_back_snap.append(list(self.cum_gen_back))
        self.grant_new_snap.append(list(self.cum_grant_new))
        self.grant_back_snap.append(list(self.cum_grant_back))
        self.shadow_gen_snap.append(self.shadow_gen_total)
        self.shadow_gen_new_snap.append([s["genCumNew"] for s in self._shadow])
        self.shadow_gen_back_snap.append([s["genCumBack"] for s in self._shadow])
        self.delivered_snap.append(self._delivered_total)
        # SchedulerEntity order: record this tick's tokens, then build tick-start DcContext
        # (arrivals/grants windows exclude the current allocation; prevAction = fallback
        # from the previous tick's grants via obs_spec.build_dc_context_from_sim).
        self.tick_tokens.append(int(tokens))
        # Lazy DcContext: capture tick-start snapshot refs only; the context dict
        # is built on first dcContext() access (see _lazy_dc_context).
        self._dc_snapshot_tick = self.tick_counter
        self._dc_cache_tick = -1
        self._dc_cached = None
        self.current_dc_context = None
        _ledger = self.grant_ledger
        self._dc_snapshot = (self.gen_new_snap[-1], self.gen_back_snap[-1],
                             self.grant_new_snap[-1], self.grant_back_snap[-1],
                             int(self._last_tick_new), int(self._last_tick_back), int(tokens),
                             int(self.shadow_gen_total), int(self.delivered_snap[-1]),
                             (int(_ledger[0][0]) if _ledger else None),
                             [dict(s) for s in self._shadow])
        sink = TwinSink(self)
        # IMPERFECT: policies allocate over shadow views (blind center);
        # IDEAL: live views with strict over-grant failure (legacy exact).
        _views = self._shadow_views if self.control_plane_mode == "imperfect" else self.views
        policy.allocate(t, tokens, _views, sink, self.ctx)
        total = sink.counts[0] + sink.counts[1]
        if total > tokens:
            raise RuntimeError(f"policy granted {total} > budget {tokens}")
        self._last_tick_new = sink.counts[0]
        self._last_tick_back = sink.counts[1]
        self._grant_issue_new_hist.append(sink.counts[0])
        self._grant_issue_back_hist.append(sink.counts[1])
        if total > 0:
            self.grant_ledger.append([self.tick_counter, total])  # issue tick (Java ledger)
        self._last_policy = policy
        self._active_policy = policy
        # Java iterates a HashMap<Integer,...> (buckets 0..N-1 => ascending edge order
        # for small integer keys); mirror that scheduling order for delivery-order parity.
        _grant_at = t + EPS + (self.grant_delay_ticks * DT if self.control_plane_mode == "imperfect" else 0.0)
        _heap = self.heap
        for e in sorted(sink.granted.keys()):
            self.seq += 1
            heapq.heappush(_heap, (_grant_at, self.seq, K_GRANT, (e, sink.granted[e])))
        # post-grant snapshot (mirror UnitRegistry.onTick; in-flight excluded)
        tot_new = sum(len(ed["new_q"]) for ed in self.edges)
        tot_back = sum(len(ed["back_q"]) for ed in self.edges)
        tot = tot_new + tot_back
        self.reg["backlog_area"] += tot * DT
        if tot > self.reg["backlog_peak"]:
            self.reg["backlog_peak"] = tot
        for i, ed in enumerate(self.edges):
            if self.reg["drain_starts"][i] is not None:
                if len(ed["new_q"]) + len(ed["back_q"]) == 0:
                    self.reg["drain_durations"].append(max(0.0, t - self.reg["drain_starts"][i]))
                    self.reg["drain_starts"][i] = None
        self.reg["arrivals_tick"] = 0
        self.tick_backlog.append((t, tot_new, tot_back))
        self.dropped_cum_tick.append(int(self.dropped_new) + int(self.dropped_back)
                                     + int(self.dropped_ttl_new) + int(self.dropped_ttl_back))
        self.last_tick_info = {"t": t, "granted_new": sink.counts[0], "granted_back": sink.counts[1],
                               "backlog_new": tot_new, "backlog_back": tot_back}
        self.tick_counter += 1
        self.seq += 1
        heapq.heappush(_heap, (t + DT, self.seq, K_TICK, None))

    def step_until_next_tick(self, policy):
        """Process events until (and including) the next scheduler tick. Returns True if a tick ran."""
        heap = self.heap
        _pop = heapq.heappop
        _push = heapq.heappush
        _sendup = self._on_sendup
        _arrive = self._on_arrive
        _link = self._on_link
        _grant = self._on_grant
        _north = self._north_update
        _tick = self._do_tick
        while heap:
            top = heap[0]
            t = top[0]
            if t > END_S + 1e-9:
                self.finished = True
                return False
            _pop(heap)
            self.now = t
            kind = top[2]
            payload = top[3]
            if kind == K_SENDUP:
                _sendup(payload, t)
            elif kind == K_ARRIVE:
                _arrive(payload, t)
            elif kind == K_TICK:
                _tick(policy, t)
                return True
            elif kind == K_EMIT:
                # inline _on_emit (payload ts == event time t by construction)
                self.seq += 1
                _push(heap, (t + SENSOR_LATENCY + INGEST_DELAY, self.seq, K_SENDUP, payload[0]))
            elif kind == K_LINK:
                _link(payload[0], payload[1], t)
            elif kind == K_GRANT:
                _grant(payload[0], payload[1], t)
            elif kind == K_NORTH:
                _north(payload, t)
        self.finished = True
        return False

    def _fifo_kernel_applicable(self):
        if self.control_plane_mode != "ideal":
            return False
        if (self.telemetry_delay_ticks or self.telemetry_loss_pct or self.grant_delay_ticks
                or self.switch_lag_ticks or self.switch_lag_pct or self.edge_buffer_capacity
                or self.packet_ttl_s or self.coupled_stall):
            return False
        return hasattr(self, "_timestamps") and hasattr(self, "_outages")

    def _kernel_policy_params(self, policy):
        """Map a static policy object to kernel (code, frac, nominal_cap,
        p2, p3) or None.

        Codes: 0 fifo, 1 rr, 2 ratelimit (realized frac 0.5), 3 newfirst (realized frac 0.05),
        4 proportional (frac of CURRENT tokens, Java Math.round), 5 drr,
        6 continuous (frac, Python round()), 7 bufaware, 8 param_edge
        (frac=rb, p2=beta_occ, p3=beta_age; step kernel only, the
        whole-episode fifo kernel rejects it).  Exact-type checks only:
        subclasses, LaggyRouterPolicy and AdaptiveHeuristicPolicy fall back
        to the Python engine.  Allocation-order equivalence per policy is
        documented at the kernel tick dispatch.
        """
        t = type(policy)
        if t is FifoPolicy:
            return (0, 0.0, 0, 0.0, 0.0)
        if t is RoundRobinPolicy:
            return (1, 0.0, 0, 0.0, 0.0)
        if t is RateLimitPolicy:
            return (2, float(self.ctx.get("rate_limit_factor", 0.5)), 0, 0.0, 0.0)
        if t is NewFirstPolicy:
            return (3, float(self.ctx.get("quota_factor", 0.05)), 0, 0.0, 0.0)
        if t is ProportionalRatePolicy:
            return (4, float(policy.factor), 0, 0.0, 0.0)
        if t is DrrPolicy:
            return (5, 0.0, 0, 0.0, 0.0)
        if t is ContinuousRatePolicy:
            return (6, float(self.ctx.get("r_frac", policy.frac)), 0, 0.0, 0.0)
        if t is BufAwarePolicy:
            return (7, 0.0, 0, 0.0, 0.0)
        if t is ParamEdgePolicy:
            return (8, float(policy.rb), 0, float(policy.beta_occ), float(policy.beta_age))
        return None

    def _run_kernel(self, policy):
        """Numba static-policy fast path for run_to_end (see _fifo_kernel_build).

        Returns True iff the kernel ran and standard sim state was
        materialized for metrics()/segment_stats().  Any failure (numba
        unavailable, sizing guards, kernel status) returns False and the
        caller falls back to the Python engine with sim state untouched
        (the kernel only mutates wrapper-owned arrays).  Conditions:
        policy mapped by _kernel_policy_params, ideal control plane, all
        Phase-4 knobs off (no TTL/buffer/loss/delays/switch-lag/stall).
        RR cursor and DRR deficit/cursor are read from the policy object
        at kernel start and written back on success.
        """
        if not self._fifo_kernel_applicable():
            return False
        pol = self._kernel_policy_params(policy)
        if pol is None:
            return False
        pol_code, pol_frac, pol_nominal = pol[0], pol[1], pol[2]
        if pol_code == 7 or pol_code == 8:
            # bufaware / param_edge: no codes 7/8 in the whole-episode
            # kernel; the step kernel (run_to_end fallback below)
            # implements them identically.
            return False
        built = _fifo_kernel_build()
        if built is None:
            return False
        kernel, np = built
        rr_cursor_in = np.int64(policy.cursor) if pol_code == 1 else np.int64(0)
        _n_pre = int(self.n)
        if pol_code == 5:
            _def = list(getattr(policy, "deficit", []) or [])
            drr_deficit_arr = np.zeros(_n_pre, dtype=np.int64)
            _m = min(len(_def), _n_pre)
            if _m > 0:
                drr_deficit_arr[:_m] = np.asarray(_def[:_m], dtype=np.int64)
            drr_cursor_in = np.int64(policy.cursor % _n_pre) if _n_pre > 0 else np.int64(0)
        else:
            drr_deficit_arr = np.zeros(_n_pre, dtype=np.int64)
            drr_cursor_in = np.int64(0)
        try:
            ts_lists = self._timestamps
            out_lists = self._outages
            n = int(self.n)
            counts = [len(x) for x in ts_lists]
            total_units = int(sum(counts))
            cap = max(1, max(counts) if counts else 1)
            # Turbo 5A memory-plumbing only: guard 3M -> 16M (measured max
            # 12.54M at N100, headroom included). Per-worker at W4 the
            # dynamically-sized rings are ~(n,cap) int64 ~300MB plus heap
            # arrays ~200-400MB worst-case. Logic identical for
            # previously-eligible sizes; no kernel/obs/allocator changes.
            if n * cap > 16000000 or total_units > 2000000000:
                return False
            ts_flat = (np.concatenate([np.asarray(x, dtype=np.float64) for x in ts_lists])
                       if total_units else np.empty(0, dtype=np.float64))
            ts_off = np.empty(n + 1, dtype=np.int64)
            ts_off[0] = 0
            np.cumsum(np.asarray(counts, dtype=np.int64), out=ts_off[1:])
            n_ints = [len(x) for x in out_lists]
            total_int = int(sum(n_ints))
            out_flat = (np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in out_lists])
                        if total_int else np.empty(0, dtype=np.float64))
            out_off = np.empty(n + 1, dtype=np.int64)
            out_off[0] = 0
            np.cumsum(np.asarray(n_ints, dtype=np.int64), out=out_off[1:])
            tokens_arr = np.array([self.tokens_for_tick(k) for k in range(6550)], dtype=np.int64)
            seeded = total_units + 2 * total_int + 1
            heap_cap = seeded + 2 * total_units + 100000
            ht = np.empty(heap_cap, dtype=np.float64)
            hs = np.empty(heap_cap, dtype=np.int64)
            hk = np.empty(heap_cap, dtype=np.int64)
            hp = np.empty(heap_cap, dtype=np.int64)
            m1 = max(1, total_units)
            u_gen = np.empty(m1, dtype=np.float64)
            u_isnew = np.empty(m1, dtype=np.int64)
            u_edge = np.empty(m1, dtype=np.int64)
            u_live = np.zeros(m1, dtype=np.bool_)
            new_ring = np.empty((n, cap), dtype=np.int64)
            back_ring = np.empty((n, cap), dtype=np.int64)
            inf_ring = np.empty((n, cap), dtype=np.int64)
            new_head = np.zeros(n, dtype=np.int64); back_head = np.zeros(n, dtype=np.int64); inf_head = np.zeros(n, dtype=np.int64)
            new_len = np.zeros(n, dtype=np.int64); back_len = np.zeros(n, dtype=np.int64); inf_len = np.zeros(n, dtype=np.int64)
            link_up = np.ones(n, dtype=np.int64); busy = np.zeros(n, dtype=np.int64)
            grant_pool = np.empty(max(1, int(tokens_arr.sum()) + 5), dtype=np.int64)
            grant_edge = np.empty(6550 * n + 5, dtype=np.int64)
            grant_start = np.empty(6550 * n + 5, dtype=np.int64)
            grant_len = np.empty(6550 * n + 5, dtype=np.int64)
            cur_grant = np.empty((n, max(1, int(tokens_arr.max()))), dtype=np.int64)
            samples_new = np.empty(12000, dtype=np.float64)
            samples_back = np.empty(12000, dtype=np.float64)
            drains_arr = np.empty(total_int + 5, dtype=np.float64)
            d_time = np.empty(m1, dtype=np.float64)
            d_delay = np.empty(m1, dtype=np.float64)
            d_isnew = np.empty(m1, dtype=np.int64)
            left_uids = np.empty(m1, dtype=np.int64)
            tb_time = np.empty(6550, dtype=np.float64)
            tb_new = np.empty(6550, dtype=np.int64)
            tb_back = np.empty(6550, dtype=np.int64)
            gen_new_edge = np.zeros(n, dtype=np.int64)
            gen_back_edge = np.zeros(n, dtype=np.int64)
            deliv_back_edge = np.zeros(n, dtype=np.int64)
            grant_new_edge = np.zeros(n, dtype=np.int64)
            grant_back_edge = np.zeros(n, dtype=np.int64)
            drain_active = np.zeros(n, dtype=np.int64)
            drain_start = np.zeros(n, dtype=np.float64)
            out = kernel(ts_flat, ts_off, out_flat, out_off, tokens_arr,
                         ht, hs, hk, hp, u_gen, u_isnew, u_edge, u_live,
                         new_ring, back_ring, inf_ring, new_head, back_head, inf_head,
                         new_len, back_len, inf_len, link_up, busy,
                         grant_pool, grant_edge, grant_start, grant_len, cur_grant,
                         np.zeros(n, dtype=np.int64),
                         samples_new, samples_back, drains_arr,
                         d_time, d_delay, d_isnew, left_uids, tb_time, tb_new, tb_back,
                         gen_new_edge, gen_back_edge, deliv_back_edge, grant_new_edge, grant_back_edge,
                         drain_active, drain_start,
                         np.int64(n), np.int64(cap), np.uint64(self._reservoir_rng._seed),
                         float(EPS), float(SENSOR_LATENCY), float(INGEST_DELAY),
                         float(NET_DELAY), float(UPLINK_LATENCY), float(END_S), float(DT),
                         np.int64(pol_code), float(pol_frac), np.int64(pol_nominal),
                         rr_cursor_in, drr_cursor_in, drr_deficit_arr)
        except Exception:
            self._fifo_kernel_failed = True
            return False
        if out[0] != 0:
            self._fifo_kernel_failed = True
            return False
        (status, gen_new, gen_back, deliv_new, deliv_back, sum_new, sum_back,
         area, peak, outages_c, restores_c, data_start, resn_new, resn_back,
         held_new, held_back, left_count, deliv_count, drain_count,
         ticks_done, last_gn, last_gb, final_seed, rr_cursor_out, drr_cursor_out,
         fresh_miss_new) = out
        if pol_code == 1:
            policy.cursor = int(rr_cursor_out)
        elif pol_code == 5:
            policy.deficit = [int(x) for x in drr_deficit_arr]
            policy.cursor = int(drr_cursor_out)
        r = self.reg
        r["gen_new"] = int(gen_new); r["gen_back"] = int(gen_back)
        r["deliv_new"] = int(deliv_new); r["deliv_back"] = int(deliv_back)
        r["sum_new"] = float(sum_new); r["sum_back"] = float(sum_back)
        r["backlog_area"] = float(area); r["backlog_peak"] = int(peak)
        r["outages"] = int(outages_c); r["restores"] = int(restores_c)
        r["data_start"] = float(data_start)
        r["fresh_miss_new"] = int(fresh_miss_new)
        r["gen_back_edge"] = [int(x) for x in gen_back_edge]
        r["deliv_back_edge"] = [int(x) for x in deliv_back_edge]
        r["drain_durations"] = drains_arr[:int(drain_count)].tolist()
        r["drain_starts"] = [float(drain_start[e]) if drain_active[e] else None for e in range(n)]
        r["arrivals_tick"] = 0
        self._reservoirs = {True: (samples_new[:int(held_new)].tolist(), int(held_new)),
                            False: (samples_back[:int(held_back)].tolist(), int(held_back))}
        self._res_n = {True: int(resn_new), False: int(resn_back)}
        self._reservoir_rng._seed = int(final_seed)
        self.live = {int(uid): (float(u_gen[uid]), bool(u_isnew[uid]), int(u_edge[uid]), int(uid))
                     for uid in left_uids[:int(left_count)]}
        self.dropped_new = 0; self.dropped_back = 0
        self.dropped_ttl_new = 0; self.dropped_ttl_back = 0
        # Terminal kernel is knobs-off only (no buffer/TTL): drops are 0,
        # so the diagnostic PLR split fields are zero too.
        r["dropped_offline"] = 0; r["dropped_online"] = 0
        self._delivered_total = int(deliv_new + deliv_back)
        self.cum_gen_new = [int(x) for x in gen_new_edge]
        self.cum_gen_back = [int(x) for x in gen_back_edge]
        self.cum_grant_new = [int(x) for x in grant_new_edge]
        self.cum_grant_back = [int(x) for x in grant_back_edge]
        self.recent_deliveries = deque(zip(d_time[:int(deliv_count)].tolist(),
                                           d_delay[:int(deliv_count)].tolist(),
                                           d_isnew[:int(deliv_count)].astype(bool).tolist()))
        self.tick_backlog = [(float(tb_time[i]), int(tb_new[i]), int(tb_back[i])) for i in range(int(ticks_done))]
        self.dropped_cum_tick = [0] * int(ticks_done)  # _fifo_kernel_applicable: buffer/TTL off -> no drops
        self.tick_tokens = [int(x) for x in tokens_arr[:int(ticks_done)]]
        self.tick_counter = int(ticks_done)
        self._last_tick_new = int(last_gn)
        self._last_tick_back = int(last_gb)
        if int(ticks_done) > 0:
            _lt = int(ticks_done) - 1
            self.last_tick_info = {"t": float(tb_time[_lt]), "granted_new": int(last_gn),
                                   "granted_back": int(last_gb), "backlog_new": int(tb_new[_lt]),
                                   "backlog_back": int(tb_back[_lt])}
        self.heap = []
        self.finished = True
        return True
    def _kernel_begin(self):
        """Initialize the steppable numba kernel state (env/run_to_end paths).

        Idempotent.  Returns True iff the kernel is active for this sim.
        Sets self.engine_path ("numba" or "python:<reason>").  The kernel
        covers ideal+imperfect, buffer/TTL/stall/grant-delay/telemetry and
        switch-lag router plans; unsupported sizing/numba absence falls
        back to the Python engine for the whole episode.
        """
        if getattr(self, "_kernel_active", None) is not None:
            return bool(self._kernel_active)
        self.engine_path = "python"

        def _fail(reason):
            self._kernel_active = False
            self.engine_path = "python:" + reason
            return False

        if getattr(self, "_timestamps", None) is None or getattr(self, "_outages", None) is None:
            return _fail("no-arrays")
        if int(self.tick_counter) != 0 or int(self.next_uid) != 0:
            return _fail("mid-episode")
        built = _fifo_kernel_build()
        if built is None:
            return _fail("no-numba")
        _kernel_fn, np = built
        try:
            ts_lists = self._timestamps
            out_lists = self._outages
            n = int(self.n)
            if n <= 0:
                return _fail("no-edges")
            counts = [len(x) for x in ts_lists]
            total_units = int(sum(counts))
            cap = max(1, max(counts) if counts else 1)
            # Turbo 5A memory-plumbing only: guard 3M -> 16M (measured max
            # 12.54M at N100, headroom included). Per-worker at W4 the
            # dynamically-sized rings are ~(n,cap) int64 ~300MB plus heap
            # arrays ~200-400MB worst-case. Logic identical for
            # previously-eligible sizes; no kernel/obs/allocator changes.
            if n * cap > 16000000 or total_units > 2000000000:
                return _fail("sizing")
            ts_flat = (np.concatenate([np.asarray(x, dtype=np.float64) for x in ts_lists])
                       if total_units else np.empty(0, dtype=np.float64))
            ts_off = np.empty(n + 1, dtype=np.int64); ts_off[0] = 0
            np.cumsum(np.asarray(counts, dtype=np.int64), out=ts_off[1:])
            n_ints = [len(x) for x in out_lists]
            total_int = int(sum(n_ints))
            out_flat = (np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in out_lists])
                        if total_int else np.empty(0, dtype=np.float64))
            out_off = np.empty(n + 1, dtype=np.int64); out_off[0] = 0
            np.cumsum(np.asarray(n_ints, dtype=np.int64), out=out_off[1:])
            for _e_chk in range(n):
                _seg_chk = ts_flat[ts_off[_e_chk]:ts_off[_e_chk + 1]]
                if _seg_chk.shape[0] > 1 and bool(np.any(np.diff(_seg_chk) < 0)):
                    return _fail("emit-unsorted")
            base_tokens = np.array([_capacity_tokens_at(self.eff_tokens, k) for k in range(6550)], dtype=np.int64)
            seeded = total_units + 2 * total_int + 1
            heap_cap = seeded + 2 * total_units + 100000
            self._k_ts_flat = ts_flat; self._k_ts_off = ts_off
            self._k_out_flat = out_flat; self._k_out_off = out_off
            self._k_base_tokens = base_tokens
            self._k_ht = np.empty(heap_cap, dtype=np.float64)
            self._k_hs = np.empty(heap_cap, dtype=np.int64)
            self._k_hk = np.empty(heap_cap, dtype=np.int64)
            self._k_hp = np.empty(heap_cap, dtype=np.int64)
            m1 = max(1, total_units)
            self._k_u_gen = np.empty(m1, dtype=np.float64)
            self._k_u_isnew = np.empty(m1, dtype=np.int64)
            self._k_u_edge = np.empty(m1, dtype=np.int64)
            self._k_u_live = np.zeros(m1, dtype=np.bool_)
            self._k_new_ring = np.empty((n, cap), dtype=np.int64)
            self._k_back_ring = np.empty((n, cap), dtype=np.int64)
            self._k_inf_ring = np.empty((n, cap), dtype=np.int64)
            self._k_new_head = np.zeros(n, dtype=np.int64); self._k_back_head = np.zeros(n, dtype=np.int64); self._k_inf_head = np.zeros(n, dtype=np.int64)
            self._k_new_len = np.zeros(n, dtype=np.int64); self._k_back_len = np.zeros(n, dtype=np.int64); self._k_inf_len = np.zeros(n, dtype=np.int64)
            self._k_link_up = np.array([1 if ed["link_up"] else 0 for ed in self.edges], dtype=np.int64)
            self._k_busy = np.array([1 if ed["busy"] else 0 for ed in self.edges], dtype=np.int64)
            self._k_grant_pool = np.empty(max(1, int(base_tokens.sum()) + 5), dtype=np.int64)
            self._k_grant_edge = np.empty(6550 * n + 5, dtype=np.int64)
            self._k_grant_start = np.empty(6550 * n + 5, dtype=np.int64)
            self._k_grant_len = np.empty(6550 * n + 5, dtype=np.int64)
            self._k_cur_grant = np.empty((n, max(1, int(base_tokens.max()))), dtype=np.int64)
            self._k_grant_cnt = np.zeros(n, dtype=np.int64)
            self._k_samples_new = np.empty(12000, dtype=np.float64)
            self._k_samples_back = np.empty(12000, dtype=np.float64)
            self._k_drains_arr = np.empty(total_int + 5, dtype=np.float64)
            self._k_d_time = np.empty(m1, dtype=np.float64)
            self._k_d_delay = np.empty(m1, dtype=np.float64)
            self._k_d_isnew = np.empty(m1, dtype=np.int64)
            self._k_tb_time = np.empty(6550, dtype=np.float64)
            self._k_tb_new = np.empty(6550, dtype=np.int64)
            self._k_tb_back = np.empty(6550, dtype=np.int64)
            self._k_gen_new_edge = np.zeros(n, dtype=np.int64)
            self._k_gen_back_edge = np.zeros(n, dtype=np.int64)
            self._k_deliv_back_edge = np.zeros(n, dtype=np.int64)
            self._k_grant_new_edge = np.zeros(n, dtype=np.int64)
            self._k_grant_back_edge = np.zeros(n, dtype=np.int64)
            self._k_drain_active = np.zeros(n, dtype=np.int64)
            self._k_drain_start = np.zeros(n, dtype=np.float64)
            self._k_drop_cum = np.zeros(6550, dtype=np.int64)
            self._k_emit_ptr = np.zeros(n, dtype=np.int64)
            self._k_gen_sum_new = np.array([float(ed["gen_time_sum_new"]) for ed in self.edges], dtype=np.float64)
            self._k_gen_sum_back = np.array([float(ed["gen_time_sum_back"]) for ed in self.edges], dtype=np.float64)
            self._k_snap_gen_new = np.empty((6550, n), dtype=np.int64)
            self._k_snap_gen_back = np.empty((6550, n), dtype=np.int64)
            self._k_snap_grant_new = np.empty((6550, n), dtype=np.int64)
            self._k_snap_grant_back = np.empty((6550, n), dtype=np.int64)
            self._k_snap_sh_new = np.empty((6550, n), dtype=np.int64)
            self._k_snap_sh_back = np.empty((6550, n), dtype=np.int64)
            self._k_snap_sh_tot = np.empty(6550, dtype=np.int64)
            self._k_snap_deliv = np.empty(6550, dtype=np.int64)
            self._k_tick_tokens = np.empty(6550, dtype=np.int64)
            self._k_hist_new = np.zeros(6550, dtype=np.int64)
            self._k_hist_back = np.zeros(6550, dtype=np.int64)

            def _f(v):
                return float("nan") if v is None else float(v)

            _sh = self._shadow
            self._k_sh_bel = np.array([1 if s["believed_up"] else 0 for s in _sh], dtype=np.int64)
            self._k_sh_det = np.array([1 if s["down_detected"] else 0 for s in _sh], dtype=np.int64)
            self._k_sh_first = np.array([_f(s["down_first_time"]) for s in _sh], dtype=np.float64)
            self._k_sh_reconn = np.array([_f(s["reconnect_detect_time"]) for s in _sh], dtype=np.float64)
            self._k_sh_newc = np.array([int(s["newCount"]) for s in _sh], dtype=np.int64)
            self._k_sh_backc = np.array([int(s["backCount"]) for s in _sh], dtype=np.int64)
            self._k_sh_headn = np.array([_f(s["headNewGen"]) for s in _sh], dtype=np.float64)
            self._k_sh_headb = np.array([_f(s["headBackGen"]) for s in _sh], dtype=np.float64)
            self._k_sh_meann = np.array([_f(s["meanGenNew"]) for s in _sh], dtype=np.float64)
            self._k_sh_meanb = np.array([_f(s["meanGenBack"]) for s in _sh], dtype=np.float64)
            self._k_sh_cumnew = np.array([int(s["genCumNew"]) for s in _sh], dtype=np.int64)
            self._k_sh_cumb = np.array([int(s["genCumBack"]) for s in _sh], dtype=np.int64)
            self._k_sh_gentick = np.array([(-1 if s["_gen_tick"] is None else int(s["_gen_tick"])) for s in _sh], dtype=np.int64)
            self._k_sh_link = np.array([1 if s["_link_up"] else 0 for s in _sh], dtype=np.int64)
            self._k_sh_inflight = np.array([int(s["_inFlight"]) for s in _sh], dtype=np.int64)
            self._k_sh_belchange = np.array([_f(s["_believed_change_time"]) for s in _sh], dtype=np.float64)
            self._k_sh_downdur = np.array([float(s["_detected_down_duration"]) for s in _sh], dtype=np.float64)
            _np_max = 6550 * n + 5
            self._k_pend_arr = np.empty(_np_max, dtype=np.int64)
            self._k_pend_edge = np.empty(_np_max, dtype=np.int64)
            self._k_pend_inflight = np.empty(_np_max, dtype=np.int64)
            self._k_pend_newc = np.empty(_np_max, dtype=np.int64)
            self._k_pend_backc = np.empty(_np_max, dtype=np.int64)
            self._k_pend_headn = np.empty(_np_max, dtype=np.float64)
            self._k_pend_headb = np.empty(_np_max, dtype=np.float64)
            self._k_pend_meann = np.empty(_np_max, dtype=np.float64)
            self._k_pend_meanb = np.empty(_np_max, dtype=np.float64)
            self._k_pend_cumnew = np.empty(_np_max, dtype=np.int64)
            self._k_pend_cumb = np.empty(_np_max, dtype=np.int64)
            self._k_pend_link = np.empty(_np_max, dtype=np.int64)
            self._k_pend_gentick = np.empty(_np_max, dtype=np.int64)
            self._k_led_tick = np.empty(6555, dtype=np.int64)
            self._k_led_rem = np.empty(6555, dtype=np.int64)
            ki = np.zeros(64, dtype=np.int64)
            kf = np.zeros(8, dtype=np.float64)  # slot5 = cumulative drain-duration sum
            ki[4] = int(self._tick_start_done)
            ki[36] = int(self._reservoir_rng._seed)
            kf[3] = float(self.reg["data_start"])
            self._k_ki = ki
            self._k_kf = kf
        except Exception:
            return _fail("alloc")
        self._kernel_active = True
        self.engine_path = "numba"
        self._k_started = False
        self._k_synced_ticks = 0
        self._k_synced_deliv = 0
        self._k_synced_drains = 0
        return True

    def _kernel_macro_plans(self, policy, K):
        """Per-tick segment plans for one macro call (see _kernel_step_impl).

        Returns (seg_code, seg_frac, seg_mask, nseg_arr, seg_p2, seg_p3,
        rr_obj, drr_obj) or
        None if any segment policy is unmappable / more than one distinct
        RR or DRR object appears (env-constructed policies never do).
        LaggyRouter plans replicate LaggyRouterPolicy.allocate grouping:
        phase 1 old policy over the lagging subset (while still lagging),
        phase 2 new-policy groups by identity in ascending first-edge order,
        each segment receiving the remaining budget with its edge mask.
        """
        import numpy as _np
        n = int(self.n)
        K = int(K)
        per_tick = []
        rr_objs = {}
        drr_objs = {}
        if type(policy) is LaggyRouterPolicy:
            lag_set = policy._ensure_lag_set(n)
            for j in range(K):
                tick = int(self.tick_counter) + j
                still = tick < int(policy.switch_tick) + int(policy.lag_ticks)
                segs = []
                if still and policy.old_policy is not None:
                    lag_edges = [e for e in range(n) if e in lag_set]
                    if lag_edges:
                        segs.append((policy.old_policy, lag_edges))
                groups = {}
                order = []
                for e in range(n):
                    if still and e in lag_set and policy.old_policy is not None:
                        continue
                    pol = policy._new_for_edge(e)
                    if pol is None:
                        continue
                    gid = id(pol)
                    if gid not in groups:
                        groups[gid] = (pol, [])
                        order.append(gid)
                    groups[gid][1].append(e)
                for gid in order:
                    pol, edges = groups[gid]
                    segs.append((pol, edges))
                per_tick.append(segs)
        else:
            _pp = self._kernel_policy_params(policy)
            if _pp is None:
                return None
            _cache = getattr(self, '_k_plan_cache', None)
            if _cache is None:
                _cache = {}
                self._k_plan_cache = _cache
            _ckey = (_pp[0], float(_pp[1]), float(_pp[3]), float(_pp[4]), int(K), int(n))
            _hit = _cache.get(_ckey)
            if _hit is not None:
                _sc, _sf, _sm, _ns, _sp2, _sp3 = _hit
                return (_sc, _sf, _sm, _ns, _sp2, _sp3,
                        policy if _pp[0] == 1 else None,
                        policy if _pp[0] == 5 else None)
            per_tick = [[(policy, list(range(n)))]] * K
        smax = max((len(s) for s in per_tick), default=0)
        seg_code = _np.zeros((K, max(1, smax)), dtype=_np.int64)
        seg_frac = _np.zeros((K, max(1, smax)), dtype=_np.float64)
        seg_p2 = _np.zeros((K, max(1, smax)), dtype=_np.float64)
        seg_p3 = _np.zeros((K, max(1, smax)), dtype=_np.float64)
        seg_mask = _np.zeros((K, max(1, smax), n), dtype=_np.int64)
        nseg_arr = _np.zeros(K, dtype=_np.int64)
        for j, segs in enumerate(per_tick):
            nseg_arr[j] = len(segs)
            for si, (pol, edges) in enumerate(segs):
                pp = self._kernel_policy_params(pol)
                if pp is None:
                    return None
                code, frac, _nom = pp[0], pp[1], pp[2]
                seg_code[j, si] = code
                seg_frac[j, si] = frac
                seg_p2[j, si] = float(pp[3])
                seg_p3[j, si] = float(pp[4])
                for e in edges:
                    seg_mask[j, si, e] = 1
                if code == 1:
                    rr_objs[id(pol)] = pol
                elif code == 5:
                    drr_objs[id(pol)] = pol
        if len(rr_objs) > 1 or len(drr_objs) > 1:
            return None
        if type(policy) is not LaggyRouterPolicy:
            _pp2 = self._kernel_policy_params(policy)
            _cache2 = getattr(self, '_k_plan_cache', None)
            if _cache2 is not None and _pp2 is not None:
                _cache2[(_pp2[0], float(_pp2[1]), float(_pp2[3]), float(_pp2[4]), int(K), int(n))] = (seg_code, seg_frac, seg_mask, nseg_arr, seg_p2, seg_p3)
        return (seg_code, seg_frac, seg_mask, nseg_arr, seg_p2, seg_p3,
                (next(iter(rr_objs.values())) if rr_objs else None),
                (next(iter(drr_objs.values())) if drr_objs else None))

    def _kernel_step_macro(self, policy, K, sync=True):
        """Advance K ticks (+ boundary events/housekeeping) on the step kernel.

        sync=False runs _kernel_sync_light instead of the full Python
        materialization (env kernel-obs path; a later full sync catches
        up via the _k_synced_* pointers).  Returns True iff the kernel
        ran this call.  Returns False only when
        deactivating to the Python engine *before* any kernel tick/event
        processing (unsupported policy at episode start); mid-episode
        unsupported plans raise RuntimeError rather than diverge silently.
        """
        if not getattr(self, "_kernel_active", False):
            return False
        import numpy as _np
        K = int(K)
        rr_obj = None
        drr_obj = None
        if K > 0:
            plans = self._kernel_macro_plans(policy, K)
            if plans is None:
                if self._k_started or int(self._k_ki[2]) > 0 or int(self._k_ki[19]) > 0:
                    raise RuntimeError("kernel step: unsupported policy after kernel start")
                self._kernel_active = False
                self.engine_path = "python:unsupported-policy"
                return False
            seg_code, seg_frac, seg_mask, nseg_arr, seg_p2, seg_p3, rr_obj, drr_obj = plans
        else:
            seg_code = _np.zeros((0, 1), dtype=_np.int64)
            seg_frac = _np.zeros((0, 1), dtype=_np.float64)
            seg_p2 = _np.zeros((0, 1), dtype=_np.float64)
            seg_p3 = _np.zeros((0, 1), dtype=_np.float64)
            seg_mask = _np.zeros((0, 1, int(self.n)), dtype=_np.int64)
            nseg_arr = _np.zeros(0, dtype=_np.int64)
        rr_cursor_in = _np.int64(rr_obj.cursor) if rr_obj is not None else _np.int64(0)
        if drr_obj is not None:
            _def = list(getattr(drr_obj, "deficit", []) or [])
            drr_deficit_arr = _np.zeros(int(self.n), dtype=_np.int64)
            _m = min(len(_def), int(self.n))
            if _m > 0:
                drr_deficit_arr[:_m] = _np.asarray(_def[:_m], dtype=_np.int64)
            drr_len_in = _np.int64(len(_def))
            drr_cursor_in = _np.int64(drr_obj.cursor % int(self.n)) if int(self.n) > 0 else _np.int64(0)
        else:
            drr_deficit_arr = _np.zeros(int(self.n), dtype=_np.int64)
            drr_len_in = _np.int64(0)
            drr_cursor_in = _np.int64(0)
        grant_delay_s = float(self.grant_delay_ticks * DT) if self.control_plane_mode == "imperfect" else 0.0
        try:
            status, rr_out, drr_out = _kernel_step_impl(
                self._k_ts_flat, self._k_ts_off, self._k_out_flat, self._k_out_off, self._k_base_tokens,
                self._k_ht, self._k_hs, self._k_hk, self._k_hp,
                self._k_u_gen, self._k_u_isnew, self._k_u_edge, self._k_u_live,
                self._k_new_ring, self._k_back_ring, self._k_inf_ring,
                self._k_new_head, self._k_back_head, self._k_inf_head,
                self._k_new_len, self._k_back_len, self._k_inf_len, self._k_link_up, self._k_busy,
                self._k_grant_pool, self._k_grant_edge, self._k_grant_start, self._k_grant_len,
                self._k_cur_grant, self._k_grant_cnt,
                self._k_samples_new, self._k_samples_back, self._k_drains_arr,
                self._k_d_time, self._k_d_delay, self._k_d_isnew, self._k_tb_time, self._k_tb_new, self._k_tb_back,
                self._k_gen_new_edge, self._k_gen_back_edge, self._k_deliv_back_edge,
                self._k_grant_new_edge, self._k_grant_back_edge,
                self._k_drain_active, self._k_drain_start, self._k_gen_sum_new, self._k_gen_sum_back,
                self._k_snap_gen_new, self._k_snap_gen_back, self._k_snap_grant_new, self._k_snap_grant_back,
                self._k_snap_sh_new, self._k_snap_sh_back, self._k_snap_sh_tot, self._k_snap_deliv,
                self._k_tick_tokens, self._k_hist_new, self._k_hist_back,
                self._k_sh_bel, self._k_sh_det, self._k_sh_first, self._k_sh_reconn,
                self._k_sh_newc, self._k_sh_backc, self._k_sh_headn, self._k_sh_headb,
                self._k_sh_meann, self._k_sh_meanb, self._k_sh_cumnew, self._k_sh_cumb,
                self._k_sh_gentick, self._k_sh_link, self._k_sh_inflight, self._k_sh_belchange, self._k_sh_downdur,
                self._k_pend_arr, self._k_pend_edge, self._k_pend_inflight, self._k_pend_newc, self._k_pend_backc,
                self._k_pend_headn, self._k_pend_headb, self._k_pend_meann, self._k_pend_meanb,
                self._k_pend_cumnew, self._k_pend_cumb, self._k_pend_link, self._k_pend_gentick,
                self._k_led_tick, self._k_led_rem, self._k_ki, self._k_kf,
                seg_code, seg_frac, seg_mask, nseg_arr, _np.int64(K),
                rr_cursor_in, drr_cursor_in, drr_deficit_arr, drr_len_in,
                _np.int64(1 if self.control_plane_mode == "imperfect" else 0),
                float(self.packet_ttl_s), _np.int64(self.telemetry_delay_ticks),
                _np.int64(self.telemetry_loss_pct), float(grant_delay_s),
                _np.int64(self.edge_buffer_capacity), _np.int64(1 if self.coupled_stall else 0),
                _np.int64(self._w1), float(0.6 * C_CAPACITY),
                float(EPS), float(SENSOR_LATENCY), float(INGEST_DELAY),
                float(NET_DELAY), float(UPLINK_LATENCY), float(END_S), float(DT),
                self._k_emit_ptr, self._k_drop_cum, seg_p2, seg_p3)
        except Exception:
            if not self._k_started:
                self._kernel_active = False
                self.engine_path = "python:kernel-call-failed"
                return False
            raise
        self._k_started = True
        if int(status) != 0:
            raise RuntimeError(f"kernel step status {int(status)}")
        if rr_obj is not None:
            rr_obj.cursor = int(rr_out)
        if drr_obj is not None:
            drr_obj.deficit = [int(x) for x in drr_deficit_arr[:int(self._k_ki[39])]]
            drr_obj.cursor = int(drr_out)
        if policy is not None:
            self._last_policy = policy
            self._active_policy = policy
        if sync:
            self._kernel_sync()
        else:
            self._kernel_sync_light()
        return True

    def _kernel_obs_reward(self, continuous=False, prev_code=0, prev_R=0.0,
                           stack_arr=None, stacked=False,
                           w_new=0.0, w_back=0.0, w_q=0.0, drop_coef=0.0, w_sw=0.0,
                           switch_ind=0, starts=None, phi_prev=0.0,
                           occ_coef=5.0, online_coef=100.0, plr_online_prev=0.0):
        """In-kernel obs + reward-v2.2 at the current macro boundary.

        Must be called after _kernel_step_macro (kernel active) with the
        pre-step (dropped_total, generated_total, tick, delivery_count,
        gen_back_total, deliv_back_total) starts tuple captured from
        _k_ki before the macro (a legacy 4-tuple is accepted with the
        back counters read at call time; starts=None re-reads the
        current kernel counters, giving zero diffs - used at reset for
        the initial frame).  prev_code=-1 selects the Java
        outcome-based fallback code from the last tick grants (ki[22]/[23]);
        otherwise prev_code is used verbatim (discrete mode).  When
        stacked=True, stack_arr (W x 15 float32) is shifted in place by the
        kernel and the flat stacked obs is returned; otherwise the single
        19/16-feature frame is returned and stack_arr is untouched.
        Returns (obs float32 ndarray, aux float64[32]; see _obs_reward_nb).
        """
        if not getattr(self, '_kernel_active', False):
            raise RuntimeError('kernel obs requested without an active step kernel')
        import numpy as _np
        ki = self._k_ki
        if starts is None:
            starts = (int(ki[26] + ki[27] + ki[28] + ki[29]), int(ki[9] + ki[10]),
                      int(ki[3]), int(ki[19]), int(ki[10]), int(ki[12]))
        _starts6 = tuple(int(x) for x in starts)
        if len(_starts6) == 4:
            _starts6 = _starts6 + (int(ki[10]), int(ki[12]))
        (_dropped_start, _gen_start, _tick_start, _deliv_start,
         _gen_back_start, _deliv_back_start) = _starts6[:6]
        _W = 0 if stack_arr is None else int(stack_arr.shape[0])
        _BW = int(stack_arr.shape[1]) if stack_arr is not None else 18
        if stacked:
            _obs_dim = _W * _BW + (1 if continuous else 4)
        else:
            _obs_dim = (1 if continuous else 4) + _BW
        obs_out = _np.empty(_obs_dim, dtype=_np.float32)
        aux = _np.empty(32, dtype=_np.float64)
        _stack = _np.zeros((0, _BW), dtype=_np.float32) if stack_arr is None else stack_arr
        _obs_reward_nb(
            self._k_sh_bel, self._k_sh_det, self._k_sh_first, self._k_sh_reconn,
            self._k_sh_newc, self._k_sh_backc, self._k_sh_headn, self._k_sh_headb,
            self._k_sh_meann, self._k_sh_meanb,
            self._k_snap_grant_new, self._k_snap_grant_back, self._k_snap_sh_tot, self._k_snap_deliv,
            self._k_tick_tokens, self._k_grant_new_edge, self._k_grant_back_edge,
            self._k_d_delay, self._k_d_isnew, self._k_led_tick, self._k_ki, self._k_kf,
            _stack, obs_out, aux,
            _np.int64(1 if continuous else 0), _np.int64(prev_code), float(prev_R),
            _np.int64(1 if stacked else 0),
            float(w_new), float(w_back), float(w_q), float(drop_coef), float(w_sw),
            _np.int64(switch_ind), _np.int64(_dropped_start), _np.int64(_gen_back_start),
            _np.int64(_deliv_back_start), _np.int64(_gen_start),
            _np.int64(_tick_start), _np.int64(_deliv_start),
            _np.int64(self._w1), float(DT), float(C_CAPACITY),
            self._k_samples_new, self._k_samples_back, float(phi_prev),
            _np.int64(self.edge_buffer_capacity), float(occ_coef),
            float(online_coef), float(plr_online_prev))
        return obs_out, aux

    def _kernel_sync_light(self):
        """Scalar-only materialization after a kernel macro (env fast path).

        Updates the Python-visible scalars the next env step / macro plan
        needs (tick counter, clock, registry counters, drop counters,
        cumulative grant/gen lists, last-tick info, finished flag) without
        rebuilding tick lists, delivery tuples, snapshot views, shadow
        dicts or edge dicts.  The _k_synced_* pointers are left untouched,
        so a later _kernel_sync() (run_to_end finish, tests) materializes
        everything since the last full sync exactly once.
        """
        ki = self._k_ki; kf = self._k_kf; n = int(self.n)
        self.tick_counter = int(ki[3])
        self.now = float(kf[4])
        self._tick_start_done = int(ki[4])
        self._delivered_total = int(ki[24])
        self.shadow_gen_total = int(ki[25])
        self._reservoir_rng._seed = int(ki[36])
        r = self.reg
        r["gen_new"] = int(ki[9]); r["gen_back"] = int(ki[10])
        r["deliv_new"] = int(ki[11]); r["deliv_back"] = int(ki[12])
        r["sum_new"] = float(kf[0]); r["sum_back"] = float(kf[1])
        r["backlog_area"] = float(kf[2]); r["backlog_peak"] = int(ki[37])
        r["outages"] = int(ki[13]); r["restores"] = int(ki[14])
        r["data_start"] = float(kf[3])
        r["gen_back_edge"] = [int(x) for x in self._k_gen_back_edge]
        r["deliv_back_edge"] = [int(x) for x in self._k_deliv_back_edge]
        _nd = int(ki[20])
        if _nd > self._k_synced_drains:
            r["drain_durations"].extend(float(x) for x in self._k_drains_arr[self._k_synced_drains:_nd].tolist())
            self._k_synced_drains = _nd
        r["drain_starts"] = [float(self._k_drain_start[e]) if self._k_drain_active[e] else None for e in range(n)]
        r["arrivals_tick"] = 0
        self.dropped_new = int(ki[26]); self.dropped_back = int(ki[27])
        self.dropped_ttl_new = int(ki[28]); self.dropped_ttl_back = int(ki[29])
        self.reg["fresh_miss_new"] = int(ki[40])
        # Diagnostic PLR split counters (ki[41]=offline, ki[42]=online).
        self.reg["dropped_offline"] = int(ki[41]); self.reg["dropped_online"] = int(ki[42])
        self.cum_gen_new = [int(x) for x in self._k_gen_new_edge]
        self.cum_gen_back = [int(x) for x in self._k_gen_back_edge]
        self.cum_grant_new = [int(x) for x in self._k_grant_new_edge]
        self.cum_grant_back = [int(x) for x in self._k_grant_back_edge]
        _tc = int(ki[3])
        if _tc > 0:
            self.ctx["tick"] = _tc - 1
        self._last_tick_new = int(ki[22])
        self._last_tick_back = int(ki[23])
        if _tc > 0:
            _lt = _tc - 1
            self.last_tick_info = {"t": float(self._k_tb_time[_lt]), "granted_new": int(ki[22]),
                                   "granted_back": int(ki[23]), "backlog_new": int(self._k_tb_new[_lt]),
                                   "backlog_back": int(self._k_tb_back[_lt])}
        self.finished = bool(int(ki[34]))

    def _kernel_sync(self):
        """Materialize Python-visible sim state from step-kernel arrays."""
        ki = self._k_ki; kf = self._k_kf; n = int(self.n)

        def _opt(v):
            fv = float(v)
            return None if math.isnan(fv) else fv

        self.tick_counter = int(ki[3])
        self.now = float(kf[4])
        self._tick_start_done = int(ki[4])
        self._delivered_total = int(ki[24])
        self.shadow_gen_total = int(ki[25])
        self._reservoir_rng._seed = int(ki[36])
        r = self.reg
        r["gen_new"] = int(ki[9]); r["gen_back"] = int(ki[10])
        r["deliv_new"] = int(ki[11]); r["deliv_back"] = int(ki[12])
        r["sum_new"] = float(kf[0]); r["sum_back"] = float(kf[1])
        r["backlog_area"] = float(kf[2]); r["backlog_peak"] = int(ki[37])
        r["outages"] = int(ki[13]); r["restores"] = int(ki[14])
        r["data_start"] = float(kf[3])
        r["gen_back_edge"] = [int(x) for x in self._k_gen_back_edge]
        r["deliv_back_edge"] = [int(x) for x in self._k_deliv_back_edge]
        _nd = int(ki[20])
        if _nd > self._k_synced_drains:
            r["drain_durations"].extend(float(x) for x in self._k_drains_arr[self._k_synced_drains:_nd].tolist())
            self._k_synced_drains = _nd
        r["drain_starts"] = [float(self._k_drain_start[e]) if self._k_drain_active[e] else None for e in range(n)]
        r["arrivals_tick"] = 0
        self.dropped_new = int(ki[26]); self.dropped_back = int(ki[27])
        self.dropped_ttl_new = int(ki[28]); self.dropped_ttl_back = int(ki[29])
        self.reg['fresh_miss_new'] = int(ki[40])
        # Diagnostic PLR split counters (ki[41]=offline, ki[42]=online).
        self.reg['dropped_offline'] = int(ki[41]); self.reg['dropped_online'] = int(ki[42])
        self.cum_gen_new = [int(x) for x in self._k_gen_new_edge]
        self.cum_gen_back = [int(x) for x in self._k_gen_back_edge]
        self.cum_grant_new = [int(x) for x in self._k_grant_new_edge]
        self.cum_grant_back = [int(x) for x in self._k_grant_back_edge]
        _st = int(self._k_synced_ticks); _tc = int(ki[3])
        if _tc > _st:
            self.tick_tokens.extend(int(x) for x in self._k_tick_tokens[_st:_tc].tolist())
            self._grant_issue_new_hist.extend(int(x) for x in self._k_hist_new[_st:_tc].tolist())
            self._grant_issue_back_hist.extend(int(x) for x in self._k_hist_back[_st:_tc].tolist())
            self.tick_backlog.extend((float(self._k_tb_time[i]), int(self._k_tb_new[i]), int(self._k_tb_back[i]))
                                      for i in range(_st, _tc))
            self.dropped_cum_tick.extend(int(x) for x in self._k_drop_cum[_st:_tc].tolist())
            self.ctx["tick"] = _tc - 1
            self._k_synced_ticks = _tc
        _sd = int(self._k_synced_deliv); _dc = int(ki[19])
        if _dc > _sd:
            self.recent_deliveries.extend(zip(self._k_d_time[_sd:_dc].tolist(),
                                               self._k_d_delay[_sd:_dc].tolist(),
                                               self._k_d_isnew[_sd:_dc].astype(bool).tolist()))
            self._k_synced_deliv = _dc
        self.gen_new_snap = self._k_snap_gen_new[:_tc]
        self.gen_back_snap = self._k_snap_gen_back[:_tc]
        self.grant_new_snap = self._k_snap_grant_new[:_tc]
        self.grant_back_snap = self._k_snap_grant_back[:_tc]
        self.shadow_gen_new_snap = self._k_snap_sh_new[:_tc]
        self.shadow_gen_back_snap = self._k_snap_sh_back[:_tc]
        self.shadow_gen_snap = self._k_snap_sh_tot[:_tc]
        self.delivered_snap = self._k_snap_deliv[:_tc]
        for e in range(n):
            s = self._shadow[e]
            s["believed_up"] = bool(self._k_sh_bel[e])
            s["down_detected"] = bool(self._k_sh_det[e])
            s["down_first_time"] = _opt(self._k_sh_first[e])
            s["reconnect_detect_time"] = _opt(self._k_sh_reconn[e])
            s["newCount"] = int(self._k_sh_newc[e])
            s["backCount"] = int(self._k_sh_backc[e])
            s["headNewGen"] = _opt(self._k_sh_headn[e])
            s["headBackGen"] = _opt(self._k_sh_headb[e])
            s["meanGenNew"] = _opt(self._k_sh_meann[e])
            s["meanGenBack"] = _opt(self._k_sh_meanb[e])
            s["genCumNew"] = int(self._k_sh_cumnew[e])
            s["genCumBack"] = int(self._k_sh_cumb[e])
            s["_gen_tick"] = None if int(self._k_sh_gentick[e]) < 0 else int(self._k_sh_gentick[e])
            s["_link_up"] = bool(self._k_sh_link[e])
            s["_inFlight"] = int(self._k_sh_inflight[e])
            s["_believed_change_time"] = _opt(self._k_sh_belchange[e])
            s["_detected_down_duration"] = float(self._k_sh_downdur[e])
        for e, ed in enumerate(self.edges):
            ed["link_up"] = bool(self._k_link_up[e])
            ed["busy"] = bool(self._k_busy[e])
            ed["gen_time_sum_new"] = float(self._k_gen_sum_new[e])
            ed["gen_time_sum_back"] = float(self._k_gen_sum_back[e])
            ed["gen_new"] = int(self._k_gen_new_edge[e])
            ed["gen_back"] = int(self._k_gen_back_edge[e])
        if int(ki[30]) < int(ki[31]):
            self.grant_ledger = deque([[int(self._k_led_tick[int(ki[30])]), int(self._k_led_rem[int(ki[30])])]])
        else:
            self.grant_ledger = deque()
        self._last_tick_new = int(ki[22])
        self._last_tick_back = int(ki[23])
        if _tc > 0:
            _lt = _tc - 1
            self.last_tick_info = {"t": float(self._k_tb_time[_lt]), "granted_new": int(ki[22]),
                                   "granted_back": int(ki[23]), "backlog_new": int(self._k_tb_new[_lt]),
                                   "backlog_back": int(self._k_tb_back[_lt])}
        self.finished = bool(int(ki[34]))

    def _kernel_finish_sync(self):
        """Terminal materialization for metrics() after a step-kernel run."""
        self._kernel_sync()
        ki = self._k_ki
        self._reservoirs = {True: (self._k_samples_new[:int(ki[17])].tolist(), int(ki[17])),
                            False: (self._k_samples_back[:int(ki[18])].tolist(), int(ki[18]))}
        self._res_n = {True: int(ki[15]), False: int(ki[16])}
        self.live = {int(uid): (float(self._k_u_gen[uid]), bool(self._k_u_isnew[uid]),
                                int(self._k_u_edge[uid]), int(uid))
                     for uid in range(int(ki[2])) if bool(self._k_u_live[uid])}

    def _kernel_step_run_to_end(self, policy):
        """Drive an episode to completion on the step kernel (run_to_end)."""
        if not self._kernel_begin():
            return False
        while not self.finished:
            if not self._kernel_step_macro(policy, 50):
                return False
        self._kernel_finish_sync()
        return True
    def run_to_end(self, policy):
        if self._run_kernel(policy):
            return self.metrics()
        if self._kernel_step_run_to_end(policy):
            return self.metrics()
        steps = 0
        while not self.finished:
            if not self.step_until_next_tick(policy):
                break
            steps += 1
        return self.metrics()

    def metrics(self):
        r = self.reg
        left_new = sum(1 for u in self.live.values() if u[1])
        left_back = len(self.live) - left_new
        def pcts(is_new):
            samples, held = self._reservoirs[is_new]
            if held == 0:
                return (0.0, 0.0, 0.0)
            s = sorted(samples[:held])
            import math as _m
            return tuple(float(s[int(_m.floor(q * (len(s) - 1) + 0.5))]) for q in (0.50, 0.95, 0.99))
        pn, pb = pcts(True), pcts(False)  # Java 12k-reservoir percentiles (replicated RNG stream)
        # Jain over edges with genBack>0 (mirror UnitRegistry)
        ratios = [r["deliv_back_edge"][i] / r["gen_back_edge"][i]
                  for i in range(self.n) if r["gen_back_edge"][i] > 0]
        if not ratios or sum(ratios) == 0:
            jain = 1.0
        else:
            jain = (sum(ratios) ** 2) / (len(ratios) * sum(x * x for x in ratios))
        drains = r["drain_durations"]
        dropped_new = int(getattr(self, "dropped_new", 0))
        dropped_back = int(getattr(self, "dropped_back", 0))
        dropped_ttl_new = int(getattr(self, "dropped_ttl_new", 0))
        dropped_ttl_back = int(getattr(self, "dropped_ttl_back", 0))
        gen_total = r["gen_new"] + r["gen_back"]
        deliv_total = r["deliv_new"] + r["deliv_back"]
        dropped_total = dropped_new + dropped_back + dropped_ttl_new + dropped_ttl_back
        # SLA v2 (locked Phase-4-Unlock calibration):
        # SLA_v2 = newMean + newP95 + backMean + backP95 + drainMean
        #        + 1000*PLR + 300*(1-backDelivered) + 0.01*backlogPeak
        # PLR = dropped/generated, so the per-packet drop cost is 1000/generated
        # (~500 s-delay equivalent at generated ~2).  backDelivered is
        # delivBack/genBack, defined as 1.0 when genBack == 0 (no backfill
        # generated -> no penalty term).
        _back_deliv = (r["deliv_back"] / r["gen_back"]) if r["gen_back"] else 1.0
        _plr = (dropped_total / gen_total) if gen_total else 0.0
        _drain_mean = sum(drains) / len(drains) if drains else 0.0
        _new_mean = r["sum_new"] / r["deliv_new"] if r["deliv_new"] else 0.0
        _back_mean = r["sum_back"] / r["deliv_back"] if r["deliv_back"] else 0.0
        sla_v2 = (_new_mean + pn[1] + _back_mean + pb[1] + _drain_mean
                  + 1000.0 * _plr + 300.0 * (1.0 - _back_deliv)
                  + 0.01 * r["backlog_peak"])
        # SLA v3 (Phase 4-Diag): backlogPeak stays a diagnostic column only.
        _fresh_miss_new = int(r.get("fresh_miss_new", 0))
        _fresh_rate = (_fresh_miss_new / r["deliv_new"]) if r["deliv_new"] else 0.0
        sla_v3 = (_new_mean / 0.5 + pn[1] / 2.0 + 25.0 * _fresh_rate
                  + _back_mean / 30.0 + pb[1] / 60.0 + _drain_mean / 30.0
                  + 150.0 * _plr + 50.0 * (1.0 - _back_deliv))
        # Diagnostic PLR split by the dropping edge's link state at drop
        # time (counters incremented at every drop site in both engines;
        # see _record_drop_split / ki[41,42]).  droppedOffline +
        # droppedOnline == droppedTotal by construction, hence
        # plrOffline + plrOnline == plr.  slaV3Controllable removes the
        # offline (uncontrollable) drop penalty from slaV3; diagnostic
        # only -- slaV3 itself and all behavior are unchanged.
        _dropped_offline = int(r.get("dropped_offline", 0) or 0)
        _dropped_online = int(r.get("dropped_online", 0) or 0)
        _plr_offline = (_dropped_offline / gen_total) if gen_total else 0.0
        _plr_online = (_dropped_online / gen_total) if gen_total else 0.0
        sla_v3_controllable = sla_v3 - 150.0 * _plr_offline
        return {
            "genNew": r["gen_new"], "genBack": r["gen_back"],
            "delivNew": r["deliv_new"], "delivBack": r["deliv_back"],
            "leftNew": left_new, "leftBack": left_back,
            "droppedNew": dropped_new, "droppedBack": dropped_back,
            "droppedTTLNew": dropped_ttl_new, "droppedTTLBack": dropped_ttl_back,
            "plr": (dropped_total / gen_total) if gen_total else 0.0,
            "droppedOffline": _dropped_offline, "droppedOnline": _dropped_online,
            "plrOffline": _plr_offline, "plrOnline": _plr_online,
            "goodput": (deliv_total / gen_total) if gen_total else 0.0,
            "newDelayMean": r["sum_new"] / r["deliv_new"] if r["deliv_new"] else 0.0,
            "newDelayP50": pn[0], "newDelayP95": pn[1], "newDelayP99": pn[2],
            "backDelayMean": r["sum_back"] / r["deliv_back"] if r["deliv_back"] else 0.0,
            "backDelayP50": pb[0], "backDelayP95": pb[1], "backDelayP99": pb[2],
            "backlogArea": r["backlog_area"], "backlogPeak": r["backlog_peak"],
            "outages": r["outages"], "restoresWithBacklog": r["restores"],
            "drains": len(drains),
            "drainMean": sum(drains) / len(drains) if drains else 0.0,
            "drainMax": max(drains) if drains else 0.0,
            "jainBackfill": jain,
            "dataStart": r["data_start"] if r["data_start"] >= 0 else 0.0,
            "dataEnd": END_S,
            "backDelivered": _back_deliv,
            "slaV2": sla_v2,
            "freshSloMissRate": _fresh_rate,
            "slaV3": sla_v3,
            "slaV3Controllable": sla_v3_controllable,
        }


    def segment_stats(self, seg_len=60.0):
        """Per-segment delivered-delay means/P95 + end backlog (for hindsight
        oracle; deliveries retained).  Adds (Phase 4-Diag): newP95/backP95
        (same reservoir index rule as metrics(): sorted index
        floor(0.95*(len-1)+0.5), 0.0 when empty), freshMissRate (share of
        delivered new units in the segment with delay > 1.0 s, 0.0 when
        none), and droppedInSegment (delta of the per-tick cumulative drop
        counter dropped_cum_tick, aligned with tick_backlog, between the
        last tick before the segment start and the last tick before its
        end).  Existing fields are unchanged."""
        from bisect import bisect_left as _bisect_left
        import math as _m
        segs = {}
        for t, d, isn in self.recent_deliveries:
            k = int(t // seg_len)
            segs.setdefault(k, {"new": [], "back": []})["new" if isn else "back"].append(d)
        _times = [x[0] for x in self.tick_backlog]
        _cum = list(getattr(self, "dropped_cum_tick", []) or [])

        def _cum_before(boundary):
            idx = _bisect_left(_times, boundary) - 1
            if idx < 0 or not _cum:
                return 0
            return int(_cum[min(idx, len(_cum) - 1)])

        def _p95(vals):
            if not vals:
                return 0.0
            s = sorted(vals)
            return float(s[int(_m.floor(0.95 * (len(s) - 1) + 0.5))])

        out = []
        nseg = int(END_S // seg_len) + 1
        bi = 0
        for k in range(nseg):
            end = (k + 1) * seg_len
            while bi + 1 < len(self.tick_backlog) and self.tick_backlog[bi + 1][0] < end:
                bi += 1
            bl = self.tick_backlog[bi] if self.tick_backlog else (0.0, 0, 0)
            nd = segs.get(k, {}).get("new", []); bd = segs.get(k, {}).get("back", [])
            out.append({"seg": k, "t0": k * seg_len,
                        "new_mean": (sum(nd) / len(nd) if nd else 0.0), "new_n": len(nd),
                        "newP95": _p95(nd),
                        "back_mean": (sum(bd) / len(bd) if bd else 0.0), "back_n": len(bd),
                        "backP95": _p95(bd),
                        "freshMissRate": (sum(1 for d in nd if d > 1.0) / len(nd) if nd else 0.0),
                        "droppedInSegment": int(_cum_before(end) - _cum_before(k * seg_len)),
                        "backlog_end": bl[1] + bl[2]})
        return out


def run_episode(ep_dir, policy_key, rate_limit_factor=RATE_LIMIT_FACTOR, seed=0,
                param_edge=None, **sim_kwargs):
    """Run one canonical episode; sim_kwargs pass through to TwinSim.

    policy_key may be a policy key string or a policy object (e.g. a
    pre-configured LaggyRouterPolicy; static runs do not switch, so its
    lag schedule has no effect unless TwinSim.switch_policy is called).
    policy_key="param_edge" constructs ParamEdgePolicy from the
    param_edge=(rb, beta_occ, beta_age) triple (mirrors the Java
    -Dbackfill.paramEdgeRb/.paramEdgeBetaOcc/.paramEdgeBetaAge props);
    param_edge=None falls back to the POLICY_CLASSES default.
    """
    sim = TwinSim(ep_dir, rate_limit_factor=rate_limit_factor, seed=seed, **sim_kwargs)
    if hasattr(policy_key, "allocate"):
        pol = policy_key
    elif policy_key == "continuous_rate":
        pol = ContinuousRatePolicy(rate_limit_factor)
    elif policy_key == "param_edge":
        if param_edge is None:
            pol = make_policy(policy_key)
        else:
            _pe = tuple(float(x) for x in param_edge)
            if len(_pe) != 3:
                raise ValueError(f"param_edge must be (rb, beta_occ, beta_age), got {param_edge!r}")
            pol = ParamEdgePolicy(*_pe)
    else:
        pol = make_policy(policy_key)
    return sim.run_to_end(pol)
