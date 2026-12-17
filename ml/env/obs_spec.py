"""Causal observation spec — Phase 4 blind-center 22/19-feature frame.

Pure-Python mirror of Java CausalTelemetry (sim/src/backfill/policy/
CausalTelemetry.java, Phase-4 revision).  This module reads ONLY center-
observed (shadow) state plus center ledgers (grants issued, deliveries,
shadow generation counters).  It never reads SimParams.loadFactor /
rateOfEdge / dropRateOfEdge / downMeanOfEdge / seed, never reads the true
(live) edge queues in imperfect mode, and contains NO effective-capacity
(Ceff) features and NO sorting-based features (no Gini / top-k shares).

Single frame (22 discrete / 19 continuous; C = nominal capacity units/s;
every feature clipped to [-10, 10] with NaN mapped to 0).  "Shadow" is the
center's believed per-edge state (last arrived telemetry report; frozen
while an edge is detected-down).  Queue sums, CVs and ages are over
OBSERVED-UP edges only (mirrors Java CausalTelemetry: IDEAL = actually
connected, IMPERFECT = believed-up from a fresh up-report); detected-down
edges contribute only to fracDownDetected / meanDownElapsed.  Ages are
seconds from observed head / mean generation times to now, clamped at
>= 0 before log1p:

  [0]  log1p(sumObsQn / C)          sum of shadow newCount over observed-up edges
  [1]  log1p(sumObsQb / C)          sum of shadow backCount over observed-up edges
  [2]  cvObsQn                     population-std/mean of shadow newCount
                                   over believed-up edges; 0 if <2 such
                                   edges or mean == 0
  [3]  cvObsQb                     same for backCount
  [4]  log1p(maxObsAgeQn)          max over shadow edges with a new head
                                   of (now - headNewGen); 0 if none
  [5]  log1p(meanObsAgeQn)         pooled mean age over shadow new units:
                                   sum(count_i * (now - meanGenNew_i)) /
                                   sum(count_i) over edges with count>0;
                                   0 if no units
  [6]  log1p(maxObsAgeQb)          same, back queue / headBackGen
  [7]  log1p(meanObsAgeQb)         same, pooled back
  [8]  fracDownDetected            (# edges believed detected-down) / N
  [9]  fracReconnected5s           (# edges whose down->up belief
                                   transition (detect time) is <= 5 s ago) / N
  [10] meanDownElapsed/60          mean over currently detected-down edges
                                   of (now - firstDetectedDownTime), /60;
                                   0 if none
  [11] realizedThroughput1s/C      deliveries observed at center in the
                                   last 1 s (w1 ticks), per second, / C
  [12] servedToDemand1s            grantsIssued1s /
                                   max(1, observedArrivals1s), where
                                   observedArrivals1s is the delta of the
                                   shadow generation-counter total over
                                   the last 1 s of tick-start ring snapshots
  [13] log1p(centerDelayMs)        center FIFO ledger of issued grants
                                   minus deliveries; age of the oldest
                                   outstanding issued unit in ms (0 empty)
  [14] backfillGrantShare1s        backGrants1s / max(grants1s, 1)
                                   (center grant ledger, last 1 s)
  [15] maxUpBufOcc                 max over observed-up edges of
                                   TOTAL occupancy occ_i =
                                   (shadowNewCount_i + shadowBackCount_i)
                                   / bufferCap
  [16] meanUpBufOcc                mean of the same over observed-up edges
  [17] fracUpBufNearFull           fraction of observed-up edges with
                                   occ_i >= 0.70
                                   (all three 0.0 when bufferCap <= 0
                                   (infinite buffer) or no observed-up edges;
                                   bufferCap = episode edge_buffer_capacity.
                                   TOTAL (Qn+Qb) occupancy, not backfill-only:
                                   online sendup drops saturate on Qn while
                                   Qb/cap stays ~0.02 — see gym reward doc.)
  [18..21] prevAction one-hot (0 fifo, 1 rr, 2 ratelimit, 3 newfirst).
           Continuous mode replaces [18..21] with the single prev_R scalar
           (previous continuous backfill quota fraction; 0.0 when none).

DcContext precedence (preserved from Phase 3.5): explicit context >
first non-null view dcContext() > derived-from-views.  Inside a context,
an explicit prevAction / prev_R wins; otherwise the Phase-3.5
outcome-based fallback from the last tick's grants is used
(0/0 -> fifo(0), back==0 -> rr(1), new==0 -> ratelimit(2), else
newfirst(3)).  When no context carries a shadow, the shadow is derived
from live views (ideal-mode derivation; used by unit stubs).

DcContext dict schema (new keys; legacy effCap* keys may still be present
for diagnostics/back-compat but are NOT features and are ignored here):
  shadow               list of per-edge dicts (see below) or None
  grantsIssued1s       int, center-issued grants (new+back) last 1 s
  backGrants1s         int, center-issued back grants last 1 s
  observedArrivals1s   int, shadow generation counter delta last 1 s
  realizedThroughput1s float, delivered units/s over the last 1 s
  centerDelayMs        float, oldest outstanding issued-grant age (ms)
  prevAction           int 0..3 (optional)
  prev_R               float (optional, continuous mode)

Shadow per-edge dict schema:
  believed_up (bool), down_detected (bool),
  down_first_time (float s | None), reconnect_detect_time (float s | None),
  newCount, backCount (int),
  headNewGen, headBackGen (float s | None),
  meanGenNew, meanGenBack (float s | None; mean generation time of the
  queued units in the report), genCumNew, genCumBack (int; cumulative
  generated counters from the report).

build_dc_context_from_sim mirrors SchedulerEntity tick-start semantics:
shadow housekeeping for the current tick is applied (idempotently),
arrivals/grants/deliveries windows are cumulativeNow -
cumulative[tick-W] over tick-start snapshot rings (so the current tick's
allocation is excluded), and prevAction defaults to the outcome-based
fallback from the last completed tick unless explicitly supplied.
"""
import math

import numpy as np

C_CAPACITY = 1200.0
DT = 0.1
NOMINAL_TOKENS = 120  # round(C_CAPACITY * DT); legacy diagnostic ratios only

FEATURE_NAMES = [
    "log1pSumObsQn_C", "log1pSumObsQb_C", "cvObsQn", "cvObsQb",
    "log1pMaxObsAgeQn", "log1pMeanObsAgeQn", "log1pMaxObsAgeQb", "log1pMeanObsAgeQb",
    "fracDownDetected", "fracReconnected5s", "meanDownElapsed_60",
    "realizedThroughput1s_C", "servedToDemand1s", "log1pCenterDelayMs",
    "backfillGrantShare1s",
    "maxUpBufOcc", "meanUpBufOcc", "fracUpBufNearFull",
    "prevActionFifo", "prevActionRr", "prevActionRatelimit", "prevActionNewfirst",
]
BASE_DIM = 18
FEATURE_NAMES_CONTINUOUS = FEATURE_NAMES[:BASE_DIM] + ["prev_R"]
FEATURE_DIM = 22
FEATURE_DIM_CONTINUOUS = 19

PREV_FIFO = 0
PREV_RR = 1
PREV_RATELIMIT = 2
PREV_NEWFIRST = 3

_MASK64 = (1 << 64) - 1


def splitmix64(x):
    """SplitMix64 mixer (identical to backfill_twin.splitmix64; keep in sync).

    z = x + 0x9E3779B97F4A7C15 (mod 2^64); Stafford mix13 multipliers.
    Java long overflow has identical two's-complement bits.
    """
    z = (int(x) + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def java_round(x):
    """Java Math.round(double): floor(x + 0.5) (half-up), returned as int."""
    return int(math.floor(float(x) + 0.5))


def _clip10(v):
    v = float(v)
    return 0.0 if math.isnan(v) else max(-10.0, min(10.0, v))


def _log1p_nonneg(x):
    v = float(x)
    if math.isnan(v) or v < 0.0:
        v = 0.0
    return math.log1p(v)


def fallback_prev_action_of(granted_new, granted_back):
    """Java CausalTelemetry.fallbackPrevActionOf: 0/0->0, new-only->1, back-only->2, mixed->3."""
    if granted_new <= 0 and granted_back <= 0:
        return PREV_FIFO
    if granted_back <= 0:
        return PREV_RR
    if granted_new <= 0:
        return PREV_RATELIMIT
    return PREV_NEWFIRST


def _get(view, name, *args, default=None):
    fn = getattr(view, name, None)
    if fn is None:
        return default
    return fn(*args)


def _dc_field(dc, name, default=None):
    if dc is None:
        return default
    if isinstance(dc, dict):
        return dc.get(name, default)
    return getattr(dc, name, default)


def _windows(dt):
    dtv = float(dt) if dt and float(dt) > 0 else 0.1
    return max(1, java_round(1.0 / dtv)), max(1, java_round(5.0 / dtv))


def compute_dc_context(tokens_now, token_history_including_current,
                       arrivals1s, arrivals5s, grants1s, backGrants1s,
                       prev_action, prev_R=None, dt=DT, nominal_tokens=NOMINAL_TOKENS,
                       shadow=None, observed_arrivals1s=None,
                       realized_throughput1s=0.0, center_delay_ms=0.0,
                       grants_issued1s=None):
    """Pure DcContext computation (Phase-4 keys plus legacy diagnostics).

    Legacy effCapRatio* fields are computed exactly as in Phase 3.5
    (diagnostics only; they are not observation features any more).
    grantsIssued1s defaults to grants1s when not supplied separately.
    """
    nominal = max(1, int(nominal_tokens))
    w1, w5 = _windows(dt)
    hist = list(token_history_including_current)

    def _mean_ratio(window):
        count = min(window, len(hist))
        if count <= 0:
            return 0.0
        return (sum(hist[-count:]) / count) / nominal

    dc = {
        "effCapRatioNow": float(tokens_now) / nominal,
        "effCapRatio1s": _mean_ratio(w1),
        "effCapRatio5s": _mean_ratio(w5),
        "arrivals1s": int(arrivals1s),
        "arrivals5s": int(arrivals5s),
        "grants1s": int(grants1s),
        "backGrants1s": int(backGrants1s),
        "grantsIssued1s": int(grants1s if grants_issued1s is None else grants_issued1s),
        "backGrantsIssued1s": int(backGrants1s),
        "observedArrivals1s": int(arrivals1s if observed_arrivals1s is None else observed_arrivals1s),
        "realizedThroughput1s": float(realized_throughput1s or 0.0),
        "centerDelayMs": float(center_delay_ms or 0.0),
        "shadow": shadow,
        "prevAction": int(prev_action),
    }
    if prev_R is not None:
        dc["prev_R"] = float(prev_R)
    return dc


def _snap_total_at(snap_list, idx):
    """Total of a per-tick snapshot at idx; 0 for idx<0 / missing.

    Entries may be per-edge lists (summed) or scalars (delivered/shadow
    total rings already store cluster totals).
    """
    if idx < 0 or idx >= len(snap_list):
        return 0
    entry = snap_list[idx]
    if isinstance(entry, (list, tuple)) or hasattr(entry, "__len__"):
        return int(sum(entry))
    return int(entry)



def _snap_or_empty(v):
    """Return v unchanged unless None (ndarray snapshots are truthy-ambiguous; never use `or []` on them)."""
    return [] if v is None else v

def build_dc_context_from_sim(sim, tokens_now=None, prev_action=None, prev_R=None,
                              at_tick_start=False):
    """Build a DcContext dict from a TwinSim (mirrors SchedulerEntity.buildDcContext).

    Tick-start semantics: shadow housekeeping for tick sim.tick_counter
    is applied first (idempotent in TwinSim), then arrivals/grants/
    deliveries windows use cumulativeNow - cumulative[tick-W] over the
    tick-start snapshot rings, excluding the current tick's allocation.
    When prev_action is None the outcome-based fallback from the last
    completed tick's granted counts is used (0/0 -> code 0 at reset).
    Legacy effCapRatio* diagnostics keep the Phase-3.5 token-history
    definition (current tick appended when not at_tick_start).
    """
    views = list(_snap_or_empty(getattr(sim, "views", [])))
    dt = DT
    ctx = getattr(sim, "ctx", None)
    if isinstance(ctx, dict) and ctx.get("dt"):
        dt = float(ctx["dt"])
    w1, _w5 = _windows(dt)
    tick = int(getattr(sim, "tick_counter", 0))

    process = getattr(sim, "_process_tick_start", None)
    if callable(process):
        process(tick)

    if tokens_now is None:
        fn = getattr(sim, "tokens_for_tick", None)
        tokens_now = int(fn(tick)) if callable(fn) else NOMINAL_TOKENS
    tokens_now = int(tokens_now)

    cum_grant_new = int(sum(_snap_or_empty(getattr(sim, "cum_grant_new", []))))
    cum_grant_back = int(sum(_snap_or_empty(getattr(sim, "cum_grant_back", []))))
    grant_new_snap = _snap_or_empty(getattr(sim, "grant_new_snap", []))
    grant_back_snap = _snap_or_empty(getattr(sim, "grant_back_snap", []))
    grants1s = max(0, (cum_grant_new - _snap_total_at(grant_new_snap, tick - w1))
                   + (cum_grant_back - _snap_total_at(grant_back_snap, tick - w1)))
    back_grants1s = max(0, cum_grant_back - _snap_total_at(grant_back_snap, tick - w1))

    shadow_gen_total = int(getattr(sim, "shadow_gen_total", 0))
    shadow_snap = _snap_or_empty(getattr(sim, "shadow_gen_snap", []))
    observed_arrivals1s = max(0, shadow_gen_total - _snap_total_at(shadow_snap, tick - w1)) \
        if hasattr(sim, "shadow_gen_total") else 0

    delivered_total = int(getattr(sim, "_delivered_total", 0))
    if not delivered_total and hasattr(sim, "reg"):
        reg = sim.reg
        delivered_total = int(reg.get("deliv_new", 0) + reg.get("deliv_back", 0))
    delivered_snap = _snap_or_empty(getattr(sim, "delivered_snap", []))
    delivered1s = max(0, delivered_total - _snap_total_at(delivered_snap, tick - w1))
    realized_throughput1s = delivered1s / float(w1 * dt) if w1 * dt > 0 else 0.0

    center_delay_ms = 0.0
    ledger = getattr(sim, "grant_ledger", None)
    if ledger:
        # Ledger entries store the ISSUE TICK (mirrors Java GrantLedgerEntry):
        # age = (currentTick - issueTick) * dt seconds, in ms.
        center_delay_ms = max(0.0, (tick - int(ledger[0][0])) * dt * 1000.0)

    raw_shadow = getattr(sim, "_shadow", None)
    if raw_shadow is None:
        shadow = None
    else:
        shadow = [dict(s) for s in raw_shadow]

    arrivals1s = observed_arrivals1s
    arrivals5s = arrivals1s

    if prev_action is None:
        last = getattr(sim, "last_tick_info", None) or {}
        if isinstance(last, dict) and last:
            prev_action = fallback_prev_action_of(int(last.get("granted_new", 0)), int(last.get("granted_back", 0)))
        else:
            prev_action = fallback_prev_action_of(
                int(getattr(sim, "_last_tick_new", 0)), int(getattr(sim, "_last_tick_back", 0)))

    history = list(_snap_or_empty(getattr(sim, "tick_tokens", [])))
    if not at_tick_start:
        history.append(tokens_now)
    _dc = compute_dc_context(tokens_now, history, arrivals1s, arrivals5s,
                              grants1s, back_grants1s, int(prev_action),
                              prev_R=prev_R, dt=dt, shadow=shadow,
                              observed_arrivals1s=observed_arrivals1s,
                              realized_throughput1s=realized_throughput1s,
                              center_delay_ms=center_delay_ms,
                              grants_issued1s=grants1s)
    _dc["edgeBufferCapacity"] = int(getattr(sim, "edge_buffer_capacity", 0) or 0)
    return _dc


def _derive_shadow_from_views(views, now):
    """Ideal-mode shadow derivation from live EdgeQueueView-like objects."""
    out = []
    for v in views:
        connected = bool(_get(v, "connected", default=False))
        nc = int(_get(v, "newCount", default=0))
        bc = int(_get(v, "backCount", default=0))
        head_new = _get(v, "newHeadGenTime", default=None)
        head_back = _get(v, "backHeadGenTime", default=None)
        mean_new = _get(v, "meanAgeNew", now, default=float("nan"))
        mean_back = _get(v, "meanAgeBack", now, default=float("nan"))
        mean_gen_new = None
        if nc > 0 and mean_new is not None and not (isinstance(mean_new, float) and math.isnan(mean_new)):
            mean_gen_new = float(now) - float(mean_new)
        mean_gen_back = None
        if bc > 0 and mean_back is not None and not (isinstance(mean_back, float) and math.isnan(mean_back)):
            mean_gen_back = float(now) - float(mean_back)
        since_recon = _get(v, "timeSinceReconnect", now, default=float("nan"))
        reconnect_time = None
        if since_recon is not None and not (isinstance(since_recon, float) and math.isnan(float(since_recon))):
            reconnect_time = float(now) - float(since_recon)
        down_elapsed = _get(v, "downElapsed", now, default=0.0)
        down_first = None
        if not connected and down_elapsed:
            down_first = float(now) - float(down_elapsed)
        gen_new = _get(v, "totalGeneratedNew", default=0)
        gen_back = _get(v, "totalGeneratedBack", default=0)
        out.append({
            "believed_up": connected,
            "down_detected": not connected,
            "down_first_time": down_first,
            "reconnect_detect_time": reconnect_time,
            "newCount": nc, "backCount": bc,
            "headNewGen": (None if head_new is None else float(head_new)),
            "headBackGen": (None if head_back is None else float(head_back)),
            "meanGenNew": mean_gen_new, "meanGenBack": mean_gen_back,
            "genCumNew": int(gen_new or 0), "genCumBack": int(gen_back or 0),
        })
    return out


def _sfield(s, name, default=None):
    if isinstance(s, dict):
        return s.get(name, default)
    return getattr(s, name, default)


def _cv(counts):
    """Population std / mean; 0 if fewer than 2 values or mean == 0."""
    n = len(counts)
    if n < 2:
        return 0.0
    mean = sum(counts) / n
    if mean <= 0.0:
        return 0.0
    var = sum((float(c) - mean) ** 2 for c in counts) / n
    return math.sqrt(var) / mean


def extract_frame_from_views(views, now, tokens_now, dc_context_dict=None,
                             capacity_c=C_CAPACITY, dt=DT, continuous=False, prev_R=None):
    """22-feature (discrete) or 19-feature (continuous) Phase-4 frame.

    views: iterable of EdgeQueueView/TwinView-like objects.  In imperfect
    mode their LIVE state is ignored whenever the context carries a
    shadow; live views are only used to derive an ideal shadow when no
    context shadow is supplied.  tokens_now is retained for signature
    compatibility and is not a feature (no Ceff features in Phase 4).
    prev_R: explicit previous continuous action (overrides dc prev_R).
    Returns a float32 numpy vector clipped to [-10, 10] (NaN -> 0).
    """
    views = list(views)
    n = len(views)
    cap = max(1.0, float(capacity_c))
    dtv = float(dt) if dt and float(dt) > 0 else 0.1
    w1, _w5 = _windows(dtv)
    now = float(now)

    ctx = dc_context_dict
    if ctx is None:
        for v in views:
            cand = _get(v, "dcContext", default=None)
            if cand is not None:
                ctx = cand
                break

    shadow = _dc_field(ctx, "shadow", None) if ctx is not None else None
    if shadow is None:
        shadow = _derive_shadow_from_views(views, now)
    shadow = list(shadow)
    if len(shadow) != n:
        shadow = _derive_shadow_from_views(views, now)

    sum_new = 0.0
    sum_back = 0.0
    up_new_counts = []
    up_back_counts = []
    max_age_new = 0.0
    max_age_back = 0.0
    pooled_new_num = pooled_new_den = 0.0
    pooled_back_num = pooled_back_den = 0.0
    down_detected_count = 0
    reconnected5s_count = 0
    down_elapsed_sum = 0.0
    # Buffer-occupancy features [15..17]: cap from dc context, else the
    # first view's sim.edge_buffer_capacity; 0 when cap <= 0 / no up edges.
    _buf_cap = _dc_field(ctx, "edgeBufferCapacity", None) if ctx is not None else None
    if _buf_cap is None:
        _buf_cap = 0
        for _v in views:
            _c = getattr(getattr(_v, "sim", None), "edge_buffer_capacity", None)
            if _c:
                _buf_cap = int(_c)
                break
    _buf_cap = int(_buf_cap or 0)
    _occ_max = 0.0; _occ_sum = 0.0; _occ_near = 0; _occ_n = 0

    for s in shadow:
        nc = int(_sfield(s, "newCount", 0) or 0)
        bc = int(_sfield(s, "backCount", 0) or 0)
        believed_up = bool(_sfield(s, "believed_up", False))
        if believed_up:
            up_new_counts.append(nc)
            up_back_counts.append(bc)
            sum_new += nc
            sum_back += bc
            if _buf_cap > 0:
                _occ = (nc + bc) / _buf_cap  # TOTAL occupancy (Qn+Qb)/cap
                if _occ > _occ_max:
                    _occ_max = _occ
                _occ_sum += _occ
                _occ_n += 1
                if _occ >= 0.70:
                    _occ_near += 1
            head_new = _sfield(s, "headNewGen", None)
            if head_new is not None:
                max_age_new = max(max_age_new, max(0.0, now - float(head_new)))
            head_back = _sfield(s, "headBackGen", None)
            if head_back is not None:
                max_age_back = max(max_age_back, max(0.0, now - float(head_back)))
            if nc > 0:
                mean_gen_new = _sfield(s, "meanGenNew", None)
                if mean_gen_new is not None:
                    pooled_new_num += nc * max(0.0, now - float(mean_gen_new))
                    pooled_new_den += nc
            if bc > 0:
                mean_gen_back = _sfield(s, "meanGenBack", None)
                if mean_gen_back is not None:
                    pooled_back_num += bc * max(0.0, now - float(mean_gen_back))
                    pooled_back_den += bc
        if bool(_sfield(s, "down_detected", False)):
            down_detected_count += 1
            down_first = _sfield(s, "down_first_time", None)
            if down_first is not None:
                down_elapsed_sum += max(0.0, now - float(down_first))
        reconnect_time = _sfield(s, "reconnect_detect_time", None)
        if reconnect_time is not None:
            age_recon = now - float(reconnect_time)
            if age_recon <= 5.0:
                reconnected5s_count += 1

    mean_age_new = pooled_new_num / pooled_new_den if pooled_new_den > 0 else 0.0
    mean_age_back = pooled_back_num / pooled_back_den if pooled_back_den > 0 else 0.0

    if ctx is not None:
        grants1s = int(_dc_field(ctx, "grantsIssued1s", None) or _dc_field(ctx, "grants1s", 0) or 0)
        back_grants1s = int(_dc_field(ctx, "backGrants1s", 0) or 0)
        observed_arrivals1s = int(_dc_field(ctx, "observedArrivals1s", None) or 0)
        if _dc_field(ctx, "observedArrivals1s", None) is None:
            observed_arrivals1s = int(_dc_field(ctx, "arrivals1s", 0) or 0)
        realized_throughput1s = float(_dc_field(ctx, "realizedThroughput1s", 0.0) or 0.0)
        center_delay_ms = float(_dc_field(ctx, "centerDelayMs", 0.0) or 0.0)
        prev_raw = _dc_field(ctx, "prevAction", None)
        dc_prev_r = _dc_field(ctx, "prev_R", None)
        if prev_raw is None:
            pn = sum(int(_get(v, "recentGrantedNew", 1, default=0)) for v in views)
            pb = sum(int(_get(v, "recentGrantedBack", 1, default=0)) for v in views)
            prev_action = fallback_prev_action_of(pn, pb)
        else:
            prev_action = int(prev_raw)
    else:
        grants1s = 0
        back_grants1s = 0
        observed_arrivals1s = 0
        for v in views:
            grants1s += int(_get(v, "recentGrantedNew", w1, default=0)) + int(_get(v, "recentGrantedBack", w1, default=0))
            back_grants1s += int(_get(v, "recentGrantedBack", w1, default=0))
            observed_arrivals1s += int(_get(v, "recentArrivalsNew", w1, default=0)) + int(_get(v, "recentArrivalsBack", w1, default=0))
        realized_throughput1s = 0.0
        center_delay_ms = 0.0
        pn = sum(int(_get(v, "recentGrantedNew", 1, default=0)) for v in views)
        pb = sum(int(_get(v, "recentGrantedBack", 1, default=0)) for v in views)
        prev_action = fallback_prev_action_of(pn, pb)
        dc_prev_r = None
    prev_action = max(PREV_FIFO, min(PREV_NEWFIRST, int(prev_action)))

    out = [
        _log1p_nonneg(sum_new / cap),
        _log1p_nonneg(sum_back / cap),
        _cv(up_new_counts),
        _cv(up_back_counts),
        _log1p_nonneg(max_age_new),
        _log1p_nonneg(mean_age_new),
        _log1p_nonneg(max_age_back),
        _log1p_nonneg(mean_age_back),
        0.0 if n == 0 else down_detected_count / n,
        0.0 if n == 0 else reconnected5s_count / n,
        0.0 if down_detected_count == 0 else (down_elapsed_sum / down_detected_count) / 60.0,
        realized_throughput1s / cap,
        grants1s / max(1, observed_arrivals1s),
        _log1p_nonneg(center_delay_ms),
        back_grants1s / max(grants1s, 1),
        _occ_max if _occ_n > 0 else 0.0,
        (_occ_sum / _occ_n) if _occ_n > 0 else 0.0,
        (_occ_near / _occ_n) if _occ_n > 0 else 0.0,
    ]
    if continuous:
        r_val = prev_R if prev_R is not None else dc_prev_r
        out.append(0.0 if r_val is None else float(r_val))
    else:
        out += [
            1.0 if prev_action == PREV_FIFO else 0.0,
            1.0 if prev_action == PREV_RR else 0.0,
            1.0 if prev_action == PREV_RATELIMIT else 0.0,
            1.0 if prev_action == PREV_NEWFIRST else 0.0,
        ]
    return np.array([_clip10(x) for x in out], dtype=np.float64).astype(np.float32)
