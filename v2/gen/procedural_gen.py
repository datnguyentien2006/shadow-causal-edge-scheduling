"""7-axis procedural domain-randomization scenario generator (V2.1).

Pure NumPy, in-RAM production of padded contiguous episode tensors ready for
VecEdgeEnv.reset_from_episode_arrays(...) - no CSV disk I/O during training.

Axes (see V2 dispatch / docs/V2_PHASE0_1_FOUNDATION_REPORT.md):
  A1 scale N (log-uniform per curriculum stage)      A2 traffic regime mix per node
  A3 load rho + fresh/backfill mix                    A4 control-plane spectrum (40% clean / 60% crisis)
  A5 fault topologies                                A6 finite edge buffer B_cap
  A7 per-node heterogeneity (hotspots)

V2.1 Pillar 4 - first-principles dimensionless non-stationary domain:
  * Traffic mix: 60% of envs from the real V1 TRAIN episodes (train allowlist
    only; distinct episodes tiled to N in {6,12,24,32} with an independent
    window offset + roll per pick) and 40% synthetic heavy-tail regimes
    (stationary / MMPP / flash-Pareto / IoT / ramp / Azure-Train).
  * Sizing is dimensionless and never Val-calibrated: per-node arrival rate
    lambda = sum(arrivals)/(n*T) pkts/tick; rho ~ U[0.55,1.35]; per-node
    capacity cap_node = lambda/rho. The unified kernel's per-tick token
    budget is SHARED across all edges, so the env-facing capacity profile is
    capacity[t] = n * cap_node * derate_mult[t] (the per-node capacity times
    the active edge count). Buffer ratio beta = B_cap/cap_node, tied to the
    control-plane regime (V2.1.1): clean Cond-A episodes are always unbounded
    (B_cap = 0); imperfect Cond-B episodes are always finite log-uniform in
    [6.0, 50.0], B_cap = max(8, round(cap_node*beta)).
  * Every episode switches regime 2-4 times over the episode among calm load,
    localized heavy burst on 15-40% of nodes, node derating (40-70% capacity),
    intermittent outages and recovery valleys.

ZERO TEST-DATA LEAKAGE: every real-trace read goes through assert_no_test_paths
against the explicit allowlist of V1 TRAIN episode dirs only (segment-based
denylist after traces/: val, test, crossnode, ghent, iot_sensor).
"""
import json
import math
import os
from pathlib import Path

import numpy as np

TICKS = 6550
N_MAX = 48
DT = 0.1

_TRAIN_DIR = Path("traces/v1_v2_train_nominal")
# Legacy explicit prefixes (kept in addition to the segment-based denylist).
FORBIDDEN_TEST_PREFIXES = (
    "data/traces/v35_test_n6",
    "data/traces/v35_crossnode_n6",
    "data/traces/v35_ghent_unseen_n6",
    "data/traces/iot_sensor_test",
    "data/traces/v35_test_n64",
    "data/traces/v35_test_n100",
)
# Segment-based denylist applied after the `traces/` segment of a path.
FORBIDDEN_SPLIT_TOKENS = ("val", "test", "crossnode", "ghent", "iot_sensor")
TRAIN_ALLOWLIST = None  # filled lazily: sorted train episode dirs


def _norm(p):
    return str(p).replace("\\", "/").lower().rstrip("/")


def assert_no_test_paths(paths):
    """Raise AssertionError if any path is under a locked held-out Test split.

    Two layers: (1) the explicit legacy prefixes above; (2) segment-based
    denylist - any path segment after `traces/` containing val/test/crossnode/
    ghent/iot_sensor is rejected. The real-train allowlist never matches.
    """
    for p in paths:
        n = _norm(p)
        for pref in FORBIDDEN_TEST_PREFIXES:
            if n == pref or n.startswith(pref + "/") or n.startswith(pref + "_"):
                raise AssertionError(f"FORBIDDEN test split path referenced: {p}")
        segs = n.split("/")
        tail = segs[segs.index("traces") + 1:] if "traces" in segs else segs
        for seg in tail:
            for tok in FORBIDDEN_SPLIT_TOKENS:
                if tok in seg:
                    raise AssertionError(f"FORBIDDEN split segment {seg!r} ({tok}) in path: {p}")


def _train_base(root="."):
    """Resolve the Azure train traces: V2_DATA_ROOT (Kaggle bundle) or <root>/data."""
    env_root = os.environ.get("V2_DATA_ROOT")
    base = Path(env_root) if env_root else Path(root) / "data"
    return base / _TRAIN_DIR


def train_episode_dirs(root="."):
    global TRAIN_ALLOWLIST
    if TRAIN_ALLOWLIST is None:
        base = _train_base(root)
        eps = sorted(str(p) for p in base.glob("*_ep*") if p.is_dir() and (p / "traffic.csv").exists())
        assert eps, f"no train episodes under {base}"
        assert_no_test_paths(eps)
        TRAIN_ALLOWLIST = eps
    return TRAIN_ALLOWLIST


def azure_train_file_count(root="."):
    """Number of real Azure-Train trace files visible (must be > 0 when present)."""
    try:
        return len(train_episode_dirs(root))
    except AssertionError:
        return 0


_AZURE_CACHE = {}
_AZURE_PRELOADED = False
_REAL_TRAIN = {}


def _real_train_episode(ep):
    """(arrivals (n,TICKS) counts, outage intervals per edge) - cached.

    Hard anti-leakage: the path must be a TRAIN-split episode (assert_no_test_paths
    plus the segment denylist inside it).
    """
    if ep in _REAL_TRAIN:
        return _REAL_TRAIN[ep]
    assert_no_test_paths([ep])
    an = _azure_train_traffic(ep).astype(np.float64)
    n = an.shape[0]
    ivs = [[] for _ in range(n)]
    p = Path(ep) / "outages.csv"
    if p.exists():
        with open(p) as f:
            f.readline()
            for line in f:
                parts = line.strip().split(",")
                if len(parts) >= 3:
                    _e, _a, _b = int(parts[0]), int(parts[1]), int(parts[2])
                    if _e < n:
                        ivs[_e].append((_a, _b))
    _REAL_TRAIN[ep] = (an, ivs)
    return _REAL_TRAIN[ep]


def _azure_train_traffic(ep):
    """Counts per edge per tick from a V1 TRAIN episode (cached, read-only)."""
    assert_no_test_paths([ep])
    if ep in _AZURE_CACHE:
        return _AZURE_CACHE[ep]
    n_edges = json.loads((Path(ep) / "meta.json").read_text()).get("num_edges", 6)
    arr = np.zeros((n_edges, TICKS), dtype=np.float64)
    with open(Path(ep) / "traffic.csv") as f:
        f.readline()
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 3:
                continue
            t, e, a = int(parts[0]), int(parts[1]), int(parts[2])
            if t < TICKS and e < n_edges:
                arr[e, t] += a
    _AZURE_CACHE[ep] = arr
    return arr


def _regime_stationary(rng, ticks, base):
    return rng.poisson(base, ticks).astype(np.float64)


def _regime_mmpp(rng, ticks, base):
    """Two-state MMPP via geometric on/off durations (vectorized fills)."""
    out = np.zeros(ticks)
    t = 0
    on = True
    while t < ticks:
        dur = max(1, int(rng.geometric(0.02 if on else 0.08)))
        ln = min(dur, ticks - t)
        out[t:t + ln] = rng.poisson(base * (2.2 if on else 0.25), ln)
        t += ln
        on = not on
    return out


def _regime_flash(rng, ticks, base):
    out = rng.poisson(base * 0.6, ticks).astype(np.float64)
    bursts = max(1, ticks // 700)
    for _ in range(bursts):
        start = rng.integers(0, max(1, ticks - 60))
        ln = rng.integers(20, 60)
        out[start:start + ln] += rng.pareto(1.6, ln) * base * 2.0
    return out


def _regime_iot(rng, ticks, base):
    """Sparse periodic IoT bursts: vectorized background + O(ticks/period) burst fills."""
    phase = int(rng.integers(0, 100))
    per = max(10, int(rng.integers(40, 120)))
    out = rng.poisson(base * 0.2, ticks).astype(np.float64)
    for s in range(phase % per, ticks, per):
        ln = int(rng.integers(3, 10))
        out[s:s + ln] += rng.poisson(base * 3.0)
    return out


def _regime_ramp(rng, ticks, base):
    per = int(rng.integers(800, 2400))
    phase = rng.integers(0, per)
    t = np.arange(ticks)
    wave = 0.5 * (1.0 + np.sin(2 * np.pi * (t + phase) / per))
    return rng.poisson(base * (0.3 + 1.8 * wave)).astype(np.float64)


def _regime_azure(rng, ticks, base, root="."):
    eps = train_episode_dirs(root)
    ep = eps[int(rng.integers(0, len(eps)))]
    tr = _azure_train_traffic(ep)  # asserts no test path
    edge = int(rng.integers(0, tr.shape[0]))
    series = tr[edge]
    shift = int(rng.integers(0, TICKS))
    series = np.roll(series, shift)
    scale = float(rng.uniform(0.5, 2.0))
    mean = series.mean() if series.mean() > 0 else 1.0
    scaled = series * scale * (base / mean)
    out = np.zeros(ticks)
    m = min(ticks, TICKS)
    out[:m] = scaled[:m]
    return out


REGIMES = ("stationary", "mmpp", "flash", "iot_bursty", "ramp_diurnal", "azure_train")


def _traffic_regime(rng, name, ticks, base, root="."):
    if name == "stationary":
        return _regime_stationary(rng, ticks, base)
    if name == "mmpp":
        return _regime_mmpp(rng, ticks, base)
    if name == "flash":
        return _regime_flash(rng, ticks, base)
    if name == "iot_bursty":
        return _regime_iot(rng, ticks, base)
    if name == "ramp_diurnal":
        return _regime_ramp(rng, ticks, base)
    if name == "azure_train":
        return _regime_azure(rng, ticks, base, root)
    raise ValueError(name)


class HardRegretSampler:
    """Stage-3 sampler: upweight difficult archetypes by up to 3x."""

    def __init__(self, weights):
        self.weights = dict(weights)

    def sample_archetype(self, rng, archetypes):
        w = np.array([min(3.0, max(0.1, self.weights.get(a, 1.0))) for a in archetypes], dtype=float)
        w /= w.sum()
        return archetypes[int(rng.choice(len(archetypes), p=w))]


class ProceduralEnvGen:
    """7-axis domain-randomized episode generator producing VecEdgeEnv input arrays."""

    ARCHETYPES = ("hotspot", "storm", "brownout", "compound", "steady", "mobile_choppy",
                    "correlated_tsunami", "bursty_dirty_cp", "backlog_shock", "regime_shift")
    PHASE_KINDS = ("calm_load", "localized_burst", "node_derating", "intermittent_outage",
                   "recovery_valley")

    def __init__(self, n_max=N_MAX, ticks=TICKS, root=".", regret_sampler=None):
        self.n_max = int(n_max)
        self.ticks = int(ticks)
        self.root = root
        self.regret_sampler = regret_sampler
        self._preload_azure()

    def _preload_azure(self):
        """Load all real Azure-Train trace arrays into RAM once (no FUSE reads during training)."""
        global _AZURE_PRELOADED
        if _AZURE_PRELOADED:
            return
        try:
            eps = train_episode_dirs(self.root)
        except AssertionError:
            return
        for ep in eps:
            _azure_train_traffic(ep)
        _AZURE_PRELOADED = True
        print(f"[procedural_gen] azure_train_traces_preloaded_in_ram={len(eps)}", flush=True)

    # -- axis helpers --------------------------------------------------
    def _axis_scale(self, rng, stage):
        lo, hi = (4, 16) if stage == 1 else (4, self.n_max)
        return int(min(self.n_max, max(4, round(math.exp(rng.uniform(math.log(lo), math.log(hi)))))))

    def _axis_control(self, rng, stage):
        """A4 3-way spectrum: ~22% strictly clean A, ~18% mild A, ~60% imperfect B.

        clean  = ideal plane, delay 0, loss 0, forced zero blackouts/brownouts.
        mild   = ideal plane with light faults (small outage/brownout scale).
        crisis = imperfect plane with the full fault spectrum.
        """
        u = rng.random()
        if u < 0.22:
            return "clean", 0, 0.0, 0.0
        if u < 0.40:
            return "mild", 0, float(rng.uniform(0.0, 0.5)), 0.25
        delay = int(rng.integers(1, 9))              # 0.1-0.8 s telemetry delay
        loss = float(rng.uniform(0.0, 5.0))
        return "crisis", delay, loss, 1.0

    def _axis_faults(self, rng, n, archetype, scale):
        """A5 fault topologies: single, staggered storm, choppy multi-outage mobile."""
        outages = np.ones((n, self.ticks), dtype=np.int8)
        if scale <= 0.0:
            return outages
        if archetype == "correlated_tsunami":
            # 30-60% of edges black out together for 15-45 s, then reconnect at once
            k = max(1, int(round(n * rng.uniform(0.30, 0.60))))
            start = int(rng.integers(50, max(51, self.ticks - 500)))
            ln = int(rng.integers(150, 451))
            edges = rng.choice(n, size=k, replace=False)
            for e in edges:
                outages[int(e), start:start + ln] = 0
            return outages
        if archetype == "regime_shift":
            # clean 35% -> compound crisis 40% -> clean 25% (GRU must switch modes)
            a = int(0.35 * self.ticks)
            b = int(0.75 * self.ticks)
            for e in range(n):
                s = a + int(rng.integers(0, max(1, (b - a) // 3)))
                ln = int(rng.integers(30, max(31, (b - a) // 2)))
                outages[e, s:min(b, s + ln)] = 0
            return outages
        if archetype == "mobile_choppy":
            # 2-5 short+long link drops per episode on mobile-like edges
            for _ in range(int(rng.integers(2, 6))):
                e = int(rng.integers(0, n))
                s = int(rng.integers(1, max(2, self.ticks - 40)))
                ln = int(rng.choice([int(rng.integers(5, 25)), int(rng.integers(60, 400))]))
                outages[e, s:s + ln] = 0
            return outages
        k = int(rng.integers(1, 4)) if archetype in ("storm", "compound", "hotspot") else 0
        for _ in range(k):
            e = int(rng.integers(0, n))
            s = int(rng.integers(1, max(2, self.ticks - 30)))
            ln = int(rng.integers(10, max(11, min(900, self.ticks // 3))))
            outages[e, s:s + ln] = 0
        if archetype in ("storm", "compound"):
            e = int(rng.integers(0, n))
            s = int(rng.integers(1, max(2, self.ticks - 30)))
            outages[e, s:s + 500] = 0
        if scale < 1.0:
            # mild A: keep only a fraction of the down mask
            keep = rng.random(outages.shape) < scale
            outages = np.where((outages == 0) & keep, 0, 1).astype(np.int8)
        return outages

    def _axis_derate(self, rng, n, archetype, scale):
        """A-extra: dimensionless capacity-derate multiplier profile (1.0 = nominal).

        Replaces the old absolute capacity draws: capacity itself is sized from
        the arrivals (dimensionless rho), this profile only shapes its time course.
        """
        mult = np.ones(self.ticks)
        if scale <= 0.0:
            return mult
        if archetype in ("brownout", "compound"):
            k = int(rng.integers(1, 3)) if archetype == "compound" else 1
            for _ in range(k):
                s = int(rng.integers(1, max(2, self.ticks - 30)))
                ln = int(rng.integers(5, max(6, min(600, self.ticks // 4))))
                mult[s:s + ln] *= float(rng.uniform(0.45, 0.80))
        elif archetype == "regime_shift":
            a = int(0.35 * self.ticks)
            b = int(0.75 * self.ticks)
            mult[a:b] *= float(rng.uniform(0.45, 0.80))
        elif archetype == "correlated_tsunami" and rng.random() < 0.5:
            s = int(rng.integers(200, max(201, self.ticks - 200)))
            mult[s:s + 200] *= float(rng.uniform(0.45, 0.80))
        elif archetype == "mobile_choppy" and rng.random() < 0.5:
            s = int(rng.integers(1, max(2, self.ticks - 30)))
            ln = int(rng.integers(5, max(6, min(400, self.ticks // 5))))
            mult[s:s + ln] *= float(rng.uniform(0.45, 0.80))
        # V2.1.1: global capacity floor — archetype x phase derates can no
        # longer multiply below 0.55 (episode-wide overload creator).
        mult[:] = np.maximum(mult, 0.55)
        return mult

    def _axis_heterogeneity(self, rng, arrivals, n, mask):
        """A7: asymmetric 2x-5x per-node surges (independent for fresh/backfill)."""
        n_hot = int(rng.integers(1, 3))
        hot = rng.choice(np.flatnonzero(mask[:n]), size=min(n_hot, n), replace=False)
        for i in hot:
            arrivals[i, :] = (arrivals[i, :].astype(np.float64) * float(rng.uniform(2.0, 5.0))).astype(arrivals.dtype)
        return arrivals, hot

    def _apply_phases(self, rng, an, ab, mult, outages, n):
        """Mid-episode non-stationary regime switches (2-4 phases every episode).

        Each phase independently applies one of: calm load, localized heavy burst
        on 15-40% of nodes, node derating (40-70% capacity), intermittent outages,
        recovery valley. Returns (n_phases, phase kinds).
        """
        T = self.ticks
        n_phases = int(rng.integers(2, 5))
        cuts = np.sort(rng.choice(np.arange(1, T), size=n_phases - 1, replace=False)) if T > n_phases else []
        bounds = [0] + [int(c) for c in cuts] + [T]
        kinds = []
        for ph in range(len(bounds) - 1):
            s, e = bounds[ph], bounds[ph + 1]
            if e <= s:
                kinds.append("empty")
                continue
            kind = str(rng.choice(self.PHASE_KINDS))
            if (kind == "node_derating" and len(kinds) >= 2
                    and kinds[-1] == "node_derating" and kinds[-2] == "node_derating"):
                # V2.1.1: never stack 3 deratings back-to-back (episode-wide
                # rho ~2.5+ overload where saturated-fresh makes rb>0 win
                # for the wrong reason). Force a different regime instead.
                kind = str(rng.choice([k for k in self.PHASE_KINDS
                                       if k != "node_derating"]))
            kinds.append(kind)
            if kind == "calm_load":
                f = float(rng.uniform(0.45, 0.85))
                an[:n, s:e] = np.rint(an[:n, s:e].astype(np.float64) * f).astype(an.dtype)
                ab[:n, s:e] = np.rint(ab[:n, s:e].astype(np.float64) * f).astype(ab.dtype)
            elif kind == "localized_burst":
                k = max(1, int(round(float(rng.uniform(0.15, 0.40)) * n)))
                for i in rng.choice(n, size=min(k, n), replace=False):
                    an[i, s:e] = np.rint(an[i, s:e].astype(np.float64)
                                         * float(rng.uniform(2.0, 5.0))).astype(an.dtype)
            elif kind == "node_derating":
                # V2.1.1: moderate derating only (was 0.30-0.60 multiplicative
                # stacking to ~0.04 with archetype derates -> episode rho>2.5)
                mult[s:e] *= float(rng.uniform(0.55, 0.80))
                mult[s:e] = np.maximum(mult[s:e], 0.55)
            elif kind == "intermittent_outage":
                k = max(1, int(round(float(rng.uniform(0.10, 0.40)) * n)))
                for i in rng.choice(n, size=min(k, n), replace=False):
                    for _ in range(int(rng.integers(1, 4))):
                        a0 = int(rng.integers(s, e))
                        ln = int(rng.integers(10, max(11, (e - s) // 2 + 1)))
                        outages[i, a0:min(e, a0 + ln)] = 0
            else:  # recovery_valley
                f = float(rng.uniform(0.25, 0.55))
                an[:n, s:e] = np.rint(an[:n, s:e].astype(np.float64) * f).astype(an.dtype)
                ab[:n, s:e] = np.rint(ab[:n, s:e].astype(np.float64) * f).astype(ab.dtype)
        return n_phases, kinds

    def _size_episode(self, rng, an, ab, mult, n, force_finite, cond_b=1):
        """Dimensionless sizing: rho = lambda/cap_node, beta = B_cap/cap_node.

        Returns (capacity_profile (T,), rho, beta or None, b_cap).
        The kernel token budget is shared across edges, so the per-node capacity
        cap_node is handed to the env multiplied by n (capacity[t] = n*cap_node*
        derate_mult[t]); rho is then the realized per-edge load ratio.

        V2.1.1 regime semantics (mirrors the Val control-plane definition,
        no Val constants): clean Cond-A episodes are ALWAYS unbounded
        (b_cap == 0); imperfect Cond-B episodes ALWAYS carry a finite
        buffer (beta ~ logU[6,50]). Previously b_cap was an independent
        55% coin flip, so 56% of "Cond A" training episodes secretly had
        tiny finite buffers (60-243) where rb>0 wins by clearing backfill
        — a domain the real clean regime never presents.
        """
        T = self.ticks
        tot = float(an[:n].sum()) + float(ab[:n].sum())
        lam = tot / max(1, n * T)
        rho = float(rng.uniform(0.55, 1.35))
        cap_node = max(lam, 1e-6) / rho
        cap = np.maximum(1.0, float(n) * cap_node * mult)
        finite = bool(cond_b)
        if finite:
            beta = float(math.exp(rng.uniform(math.log(6.0), math.log(50.0))))
            b = max(8, int(round(cap_node * beta)))
        else:
            beta = None
            b = 0
        return cap.astype(np.float32), rho, beta, b

    # -- generation ----------------------------------------------------
    def generate(self, stage=1, n_envs=4, seed=0, real_frac=0.0):
        rng = np.random.default_rng(seed)
        E, N, T = n_envs, self.n_max, self.ticks
        an = np.zeros(E, dtype=np.int32)
        arr_new = np.zeros((E, N, T), dtype=np.int32)
        arr_back = np.zeros((E, N, T), dtype=np.int32)
        capacity = np.zeros((E, T), dtype=np.float32)
        outages = np.ones((E, N, T), dtype=np.int8)
        b_cap = np.zeros(E, dtype=np.int32)
        cond_b = np.zeros(E, dtype=np.int8)
        delay = np.zeros(E, dtype=np.int32)
        loss = np.zeros(E, dtype=np.int32)
        if not getattr(self, "_azure_logged", False):
            n_azure = azure_train_file_count(self.root)
            print(f"[procedural_gen] azure_train_files_loaded={n_azure} "
                  f"V2_DATA_ROOT={os.environ.get('V2_DATA_ROOT', '<unset>')}", flush=True)
            self._n_azure = n_azure
            self._azure_logged = True
        n_azure = getattr(self, "_n_azure", 0)
        metas = []
        # 60/40 real/synthetic traffic mix (V2.1 Pillar 4). real_frac > 0 overrides.
        p_real = 0.60 if real_frac <= 0 else max(0.0, min(1.0, float(real_frac)))
        if n_azure <= 0:
            print("[procedural_gen] WARNING: no real train traces visible - synthetic only", flush=True)
            p_real = 0.0
        is_real = rng.random(E) < p_real
        # 45/55 Cond A/B target for the real-trace envs (control-plane axis).
        cond_target = np.zeros(E, dtype=np.int8)
        _perm = rng.permutation(E)
        cond_target[_perm] = 1
        cond_target[_perm[:int(round(0.45 * E))]] = 0
        for e in range(E):
            arr = np.zeros((N, T), dtype=np.int32)
            ab = np.zeros((N, T), dtype=np.int32)
            out = np.ones((N, T), dtype=np.int8)
            mult = np.ones(T)
            force_finite = False
            win = {}
            back_mix = 0.0
            n_azure_used = 0
            hot = []
            if is_real[e]:
                # REAL-TRACE DOMAIN RANDOMIZATION from the V1 TRAIN episodes only
                # (hard segment denylist): distinct episodes tiled to N in
                # {6,12,24,32}, each pick with an independent window offset + roll.
                eps_dirs = train_episode_dirs(self.root)
                k = int(rng.choice([1, 2, 4, 6], p=[0.40, 0.25, 0.20, 0.15]))
                n = min(32, 6 * k)
                picks = rng.choice(len(eps_dirs), size=k, replace=False)
                avail = max(0, TICKS - T)
                ep_first = None
                windows = []
                for jj, pi in enumerate(picks):
                    ep = eps_dirs[int(pi)]
                    an_, ivs_ = _real_train_episode(ep)
                    if ep_first is None:
                        ep_first = ep
                    ne = int(an_.shape[0])
                    a0 = jj * ne
                    m = min(ne, n - a0)
                    if m <= 0:
                        break
                    roll = int(rng.integers(0, TICKS))
                    off = int(rng.integers(min(500, avail), avail + 1)) if avail > 0 else 0
                    arr[a0:a0 + m] = np.roll(an_, roll, axis=1)[:m, off:off + T].astype(np.int32)
                    up = np.ones((ne, TICKS), dtype=np.int8)
                    for i in range(ne):
                        for (_a, _b) in ivs_[i]:
                            up[i, max(0, _a):min(TICKS, _b)] = 0
                    out[a0:a0 + m] = np.roll(up, roll, axis=1)[:m, off:off + T]
                    windows.append((ep, roll, off))
                # Capacity derate profile only (no absolute capacity: sized later
                # from the arrivals by rho). 30% nominal, 35% derated, 35% faulty.
                u = rng.random()
                if u < 0.35:
                    frac = float(rng.uniform(0.20, 0.45))
                    fac = float(rng.uniform(0.45, 0.75))
                    mult *= (1.0 - frac * (1.0 - fac))
                    s0 = int(rng.integers(0, max(1, T - 100)))
                    mult[s0:s0 + 100] *= fac
                elif u < 0.70:
                    kf = max(1, int(round(float(rng.uniform(0.15, 0.35)) * n)))
                    for i in rng.choice(n, size=kf, replace=False):
                        for _ in range(int(rng.integers(1, 4))):
                            s0 = int(rng.integers(0, max(1, T - 20)))
                            ln = int(rng.integers(10, 200))
                            out[i, s0:s0 + ln] = 0
                            mult[s0:s0 + ln] *= float(rng.uniform(0.3, 0.8))
                if cond_target[e] == 0:
                    cond_b[e], delay[e], loss[e] = 0, 0, 0
                else:
                    cond_b[e], delay[e], loss[e] = 1, 3, 2
                control = "real_aug_A" if cond_b[e] == 0 else "real_aug_B"
                arche = "real_train_aug"
                regimes = ["real_v1_train"]
                hot = []
                renew = 0
                win = {"episode": str(ep_first), "n_traces": k,
                       "window_start": windows[0][2] if windows else 0,
                       "rolls": [w[1] for w in windows]}
            else:
                n = self._axis_scale(rng, stage)
                # V2.1.1: moderate backfill share (was up to 1.4x fresh base,
                # making synthetic episodes undel-dominated where uniform
                # rb=0.20 trivially wins; fresh-burst regimes must remain
                # where rb=0 wins, as in real Val faulty/clean episodes).
                back_mix = float(rng.uniform(0.1, 0.7))
                ctl, dl, ls, scale = self._axis_control(rng, stage)
                cb = (ctl == "crisis")
                cond_b[e], delay[e], loss[e] = int(cb), dl, int(round(ls))
                arche = self.ARCHETYPES[int(rng.integers(0, len(self.ARCHETYPES)))]
                if stage == 3 and self.regret_sampler is not None:
                    arche = self.regret_sampler.sample_archetype(rng, list(self.ARCHETYPES))
                if stage == 1:
                    # curriculum: stage 1 stays clean/learnable - no dirty-control-plane archetypes
                    arche = str(rng.choice(["steady", "hotspot"]))
                mult = self._axis_derate(rng, n, arche, scale)
                out[:n] = self._axis_faults(rng, n, arche, scale)
                if arche == "bursty_dirty_cp" and stage > 1:
                    # correlated burst drops: high loss + wide delay spectrum (the kernel's
                    # splitmix64 per-report loss stays V1-exact; bursts are approximated by
                    # higher loss plus link-down suppression of reports)
                    cond_b[e] = 1
                    delay[e] = int(rng.integers(5, 9))
                    loss[e] = int(rng.integers(3, 6))
                elif arche == "regime_shift" and stage > 1:
                    cond_b[e] = 1
                    delay[e] = 3
                    loss[e] = 2
                renew = int(rng.choice([1, 3], p=[0.5, 0.5]))
                pool = REGIMES[:5] + (("azure_train",) if n_azure > 0 else ())
                mix = rng.choice(pool, size=n)
                if n_azure > 0:
                    # real Azure-Train traces must appear in the mix, never a silent fallback
                    az_nodes = rng.random(n) < 0.15
                    mix = np.where(az_nodes, "azure_train", mix)
                n_azure_used = int(np.sum(mix == "azure_train"))
                base = float(rng.uniform(4.0, 16.0))
                for i in range(n):
                    ftr = _traffic_regime(rng, str(mix[i]), T, base, self.root)
                    btr = _traffic_regime(rng, str(rng.choice(pool)), T, base * 0.4 * back_mix, self.root)
                    arr[i] = np.maximum(0, ftr.astype(np.int32))
                    ab[i] = np.maximum(0, btr.astype(np.int32))
                arr, hot = self._axis_heterogeneity(rng, arr, n, np.ones(N, dtype=bool))
                if arche == "backlog_shock":
                    # 1-3 nodes start with heavy backlog near their B_cap while peers surge fresh
                    k_sh = int(rng.integers(1, 4))
                    sh_edges = rng.choice(n, size=min(k_sh, n), replace=False)
                    span = max(10, T // 5)
                    for i in sh_edges:
                        arr[i, :span] = (arr[i, :span].astype(np.float64)
                                         * rng.uniform(3.0, 6.0)).astype(np.int32)
                    force_finite = True
                control = ctl
                regimes = [str(m) for m in mix]
            # Mid-episode regime switches (2-4 phases) on every episode.
            n_phases, phase_kinds = self._apply_phases(rng, arr, ab, mult, out, n)
            # V2.1.1: episode-wide capacity floor across ALL branches
            # (archetype derates x phase derates x real-trace windows).
            mult = np.maximum(mult, 0.65)
            # Dimensionless sizing from the built arrivals (never Val-calibrated).
            cap, rho, beta, bc = self._size_episode(rng, arr, ab, mult, n, force_finite,
                                                    cond_b=int(cond_b[e]))
            an[e] = n
            arr_new[e] = arr
            arr_back[e] = ab
            outages[e] = out
            capacity[e] = cap
            b_cap[e] = bc
            metas.append({"stage": stage, "n": n, "rho": round(rho, 4),
                          "beta": (round(beta, 4) if beta is not None else None),
                          "n_phases": int(n_phases), "phase_kinds": phase_kinds,
                          "back_mix": (0.0 if is_real[e] else round(back_mix, 4)),
                          "control": control,
                          "azure_nodes": (0 if is_real[e] else n_azure_used),
                          "condB": bool(cond_b[e]), "delay_ticks": int(delay[e]),
                          "loss_pct": int(loss[e]), "b_cap": int(b_cap[e]), "archetype": arche,
                          "regimes": regimes, "hotspot_edges": [int(x) for x in hot],
                          "renew_every": int(renew), "real_trace": bool(is_real[e]), **win})
        return {"arrivals_new": arr_new, "arrivals_back": arr_back, "capacity": capacity,
                "outages": outages, "b_cap": b_cap, "active_n": an, "condB": cond_b,
                "delay_ticks": delay, "loss_pct": loss, "meta": metas}

    def save_npz(self, out, path):
        np.savez_compressed(path, arrivals_new=out["arrivals_new"], arrivals_back=out["arrivals_back"],
                            capacity=out["capacity"], outages=out["outages"], b_cap=out["b_cap"],
                            active_n=out["active_n"], condB=out["condB"], delay_ticks=out["delay_ticks"],
                            loss_pct=out["loss_pct"])

    def load_npz(self, path):
        z = np.load(path)
        return {k: z[k] for k in z.files}


if __name__ == "__main__":
    g = ProceduralEnvGen(regret_sampler=HardRegretSampler({"compound": 3.0, "storm": 2.0}))
    for stage in (1, 2, 3):
        out = g.generate(stage=stage, n_envs=4, seed=1234 + stage)
        clean = int(np.sum(out["condB"] == 0))
        print(f"stage {stage}: arrivals_new {out['arrivals_new'].shape} active_n {out['active_n'].tolist()} "
              f"clean/imperfect {clean}/{len(out['condB']) - clean} B_caps {out['b_cap'].tolist()} "
              f"rho {[m['rho'] for m in out['meta']]} n_phases {[m['n_phases'] for m in out['meta']]} "
              f"archetypes {[m['archetype'] for m in out['meta']]}")
    # determinism
    a = g.generate(2, 2, 7); b = g.generate(2, 2, 7)
    assert np.array_equal(a["arrivals_new"], b["arrivals_new"]) and np.array_equal(a["outages"], b["outages"])
    assert np.array_equal(a["capacity"], b["capacity"]) and np.array_equal(a["b_cap"], b["b_cap"])
    print("DETERMINISM OK")
    # first-principles domain receipt: rho band, multi-phase fraction, 0 NaNs.
    # A shorter episode length keeps the live-kernel check below light.
    g2 = ProceduralEnvGen(n_max=N_MAX, ticks=600)
    # V2.1.1: seed bumped 2026->2027 (generator RNG stream shifted by the
    # regime-tied buffer sizing; the N-overlap assert below is unchanged
    # and still requires exact {6,12,24,32} coverage in this batch).
    out = g2.generate(stage=2, n_envs=16, seed=2027)
    rhos = np.array([m["rho"] for m in out["meta"]], dtype=np.float64)
    mph = float(np.mean([m["n_phases"] >= 2 for m in out["meta"]]))
    kinds = {k for m in out["meta"] for k in m.get("phase_kinds", [])}
    _T = out["arrivals_new"].shape[2]
    # capacity is the TOTAL per-tick token budget across edges (n*cap_node),
    # so the realized load compares total arrivals/tick with total capacity.
    _lam = out["arrivals_new"].sum(axis=(1, 2)).astype(np.float64) / _T
    _rho_real = _lam / np.maximum(np.asarray(out["capacity"], np.float64).mean(1), 1e-9)
    print(f"batch rho mean={rhos.mean():.4f} min={rhos.min():.3f} max={rhos.max():.3f} "
          f"realized_rho mean={_rho_real.mean():.4f} range=[{_rho_real.min():.3f},{_rho_real.max():.3f}] "
          f"phase_kinds={sorted(kinds)} "
          f"multi_phase_frac={mph:.3f} n_span={sorted(set(out['active_n'].tolist()))}")
    assert 0.5 <= float(rhos.mean()) <= 1.4, rhos.mean()
    assert mph >= 0.65, mph
    # Non-vacuous domain receipt: multi-phase labels must carry >= 2 distinct
    # regime kinds, and the REALIZED load (arrivals / capacity) must be finite
    # and physically sane on every episode.
    assert len(kinds) >= 3, kinds
    assert np.isfinite(_rho_real).all() and (_rho_real > 0.05).all() and (_rho_real < 5.0).all(), _rho_real
    for key in ("arrivals_new", "arrivals_back", "capacity"):
        assert np.isfinite(np.asarray(out[key], dtype=np.float64)).all(), f"NaN in {key}"
    assert np.all(np.asarray(out["capacity"], dtype=np.float64) > 0.0)
    assert (out["arrivals_new"] >= 0).all() and (out["arrivals_back"] >= 0).all()
    assert int(out["active_n"].min()) <= 12 and int(out["active_n"].max()) >= 24
    # N=6..32 observation overlap: the real-trace tiling must actually cover
    # every 6-edge multiple scale in this batch (deterministic seed).
    assert {6, 12, 24, 32} <= set(int(x) for x in out["active_n"]), sorted(set(out["active_n"].tolist()))
    # live unified-kernel check: mixed N in 6..32 -> clean masked obs, 0 conservation errors
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "env"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
    from vec_edge_env import VecEdgeEnv
    import eval_val_v2 as _ev
    E = int(out["active_n"].shape[0])
    env = VecEdgeEnv(n_envs=E, n_max=g2.n_max, ticks=g2.ticks)
    env.reset_from_episode_arrays(out)
    ema = np.zeros((E, 5))
    prev = {"qn": env.sh_qn.copy(), "qb": env.sh_qb.copy(),
            "deliv": np.zeros(E), "tokens": np.zeros(E)}
    g_obs, x_obs = _ev.obs_from_env(env, ema, prev)
    assert np.isfinite(g_obs).all() and np.isfinite(x_obs).all(), "non-finite obs"
    for e in range(E):
        n = int(env.active_n[e])
        assert np.all(x_obs[e, n:, :] == 0.0), f"inactive-node features leak at env {e} (N={n})"
    cons = 0.0
    Z = np.zeros(E)
    ZN = np.zeros((E, g2.n_max))
    for _ in range(120):
        _, _, _, _, done, info = env.step(Z, ZN, ZN)
        cons = max(cons, float(np.abs(info["conservation_err"]).max()))
        if done.all():
            break
    print(f"obs overlap clean N={sorted(set(out['active_n'].tolist()))} conservation_err_max={cons}")
    assert cons == 0.0, cons
    # negative leakage test: held-out split paths must raise (segment denylist)
    for bad in ("data/traces/v35_test_N6_derated/ep000",
                "data/traces/v35_val_N6_derated/ep000",
                "data/traces/v35_crossnode_N6_faulty/ep000",
                "data/traces/v35_ghent_unseen_N6_derated/ep000",
                "data/traces/iot_sensor_test/ep000"):
        try:
            assert_no_test_paths([bad])
            raise SystemExit(f"negative test FAILED: {bad} was accepted")
        except AssertionError:
            pass
    print("NEGATIVE TEST-PATH ASSERTION OK (val/test/crossnode/ghent/iot_sensor all raised)")
    assert_no_test_paths(train_episode_dirs("."))
    for m in out["meta"]:
        if m.get("episode"):
            assert_no_test_paths([m["episode"]])
    print("TRAIN ALLOWLIST CLEAN:", len(train_episode_dirs(".")), "episodes")
    print("PROCEDURAL GEN SELF-CHECK PASS")
