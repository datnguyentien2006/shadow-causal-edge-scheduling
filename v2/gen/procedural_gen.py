"""7-axis procedural domain-randomization scenario generator (V2).

Pure NumPy, in-RAM production of padded contiguous episode tensors ready for
VecEdgeEnv.reset_from_episode_arrays(...) - no CSV disk I/O during training.

Axes (see V2 dispatch / docs/V2_PHASE0_1_FOUNDATION_REPORT.md):
  A1 scale N (log-uniform per curriculum stage)      A2 traffic regime mix per node
  A3 load rho + fresh/backfill mix                    A4 control-plane spectrum (40% clean / 60% crisis)
  A5 fault topologies                                A6 finite edge buffer B_cap
  A7 per-node heterogeneity (hotspots)

ZERO TEST-DATA LEAKAGE: every real-trace read goes through assert_no_test_paths
against the explicit allowlist of V1 TRAIN episode dirs only.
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
FORBIDDEN_TEST_PREFIXES = (
    "data/traces/v35_test_n6",
    "data/traces/v35_crossnode_n6",
    "data/traces/v35_ghent_unseen_n6",
    "data/traces/iot_sensor_test",
    "data/traces/v35_test_n64",
    "data/traces/v35_test_n100",
)
TRAIN_ALLOWLIST = None  # filled lazily: sorted train episode dirs


def _norm(p):
    return str(p).replace("\\", "/").lower().rstrip("/")


def assert_no_test_paths(paths):
    """Raise AssertionError if any path is under a locked held-out Test split."""
    for p in paths:
        n = _norm(p)
        for pref in FORBIDDEN_TEST_PREFIXES:
            if n == pref or n.startswith(pref + "/") or n.startswith(pref + "_"):
                raise AssertionError(f"FORBIDDEN test split path referenced: {p}")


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
    """(arrivals (n,TICKS) counts, outage intervals per edge, capacity_C) - cached.

    Hard anti-leakage: the path must be a TRAIN-split episode (explicit denylist).
    """
    if ep in _REAL_TRAIN:
        return _REAL_TRAIN[ep]
    assert_no_test_paths([ep])
    low = _norm(ep)
    for tok in ("val", "crossnode", "ghent_unseen", "test_n32", "iot_sensor_test"):
        assert tok not in low, f"FORBIDDEN path token {tok!r} in real-train source: {ep}"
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
    meta = json.loads((Path(ep) / "meta.json").read_text())
    _REAL_TRAIN[ep] = (an, ivs, float(meta.get("capacity_C", 1200.0)))
    return _REAL_TRAIN[ep]


def _azure_train_traffic(ep):
    """Counts per edge per tick from a V1 TRAIN episode (cached, read-only)."""
    assert_no_test_paths([ep])
    if ep in _AZURE_CACHE:
        return _AZURE_CACHE[ep]
    n_edges = json.loads((Path(ep) / "meta.json").read_text()).get("num_edges", 6)
    arr = np.zeros((n_edges, TICKS), dtype=np.float64)
    with open(Path(ep) / "traffic.csv") as f:
        hdr = f.readline()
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

    def _axis_capacity(self, rng, n, archetype, scale):
        cap = np.full(self.ticks, 120.0)
        if scale <= 0.0:
            return cap
        if archetype in ("brownout", "compound"):
            k = int(rng.integers(1, 3)) if archetype == "compound" else 1
            for _ in range(k):
                s = int(rng.integers(1, max(2, self.ticks - 30)))
                ln = int(rng.integers(5, max(6, min(600, self.ticks // 4))))
                fac = float(rng.uniform(0.20, 0.75))
                cap[s:s + ln] *= fac
        elif archetype == "regime_shift":
            a = int(0.35 * self.ticks)
            b = int(0.75 * self.ticks)
            cap[a:b] *= float(rng.uniform(0.25, 0.75))
        elif archetype == "correlated_tsunami" and rng.random() < 0.5:
            s = int(rng.integers(200, max(201, self.ticks - 200)))
            cap[s:s + 200] *= float(rng.uniform(0.25, 0.75))
        elif archetype == "mobile_choppy" and rng.random() < 0.5:
            s = int(rng.integers(1, max(2, self.ticks - 30)))
            ln = int(rng.integers(5, max(6, min(400, self.ticks // 5))))
            cap[s:s + ln] *= float(rng.uniform(0.20, 0.75))
        return cap

    def _axis_heterogeneity(self, rng, arrivals, n, mask):
        """A7: asymmetric 2x-5x per-node surges (independent for fresh/backfill)."""
        n_hot = int(rng.integers(1, 3))
        hot = rng.choice(np.flatnonzero(mask[:n]), size=min(n_hot, n), replace=False)
        for i in hot:
            arrivals[i, :] = (arrivals[i, :].astype(np.float64) * float(rng.uniform(2.0, 5.0))).astype(arrivals.dtype)
        return arrivals, hot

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
        n_real = int(round(float(real_frac) * E)) if real_frac > 0 else 0
        real_set = set(int(v) for v in rng.choice(E, size=n_real, replace=False)) if n_real else set()
        # Exact ~45% Cond A / ~55% Cond B for the hybrid batch (the raw procedural
        # draw gave 2/14 in one 16-env batch - too noisy for balanced signal).
        cond_target = np.zeros(E, dtype=np.int8)
        if real_frac > 0:
            _perm = rng.permutation(E)
            cond_target[_perm] = 1
            cond_target[_perm[:int(round(0.45 * E))]] = 0
        for e in range(E):
            if e in real_set:
                # 50% hybrid: REAL V1 train-split window (2000 ticks from offset >= 500,
                # post-warmup) so queue states and g[0..2]/g[10] match real episodes.
                eps_dirs = train_episode_dirs(self.root)
                ep = eps_dirs[int(rng.integers(0, len(eps_dirs)))]
                an_, ivs_, cap_c = _real_train_episode(ep)
                n = int(an_.shape[0])
                an[e] = n
                off = int(rng.integers(500, max(501, an_.shape[1] - self.ticks + 1)))
                arr_new[e, :n] = an_[:, off:off + self.ticks].astype(np.int32)
                arr_back[e, :n] = 0
                capacity[e] = cap_c
                outages[e, :n] = 1
                for i in range(n):
                    for (_a, _b) in ivs_[i]:
                        aa = max(_a, off) - off
                        bb = min(_b, off + self.ticks) - off
                        if bb > aa:
                            outages[e, i, aa:bb] = 0
                if cond_target[e] == 0:
                    cond_b[e], b_cap[e], delay[e], loss[e] = 0, 0, 0, 0
                else:
                    cond_b[e], b_cap[e], delay[e], loss[e] = 1, 2000, 3, 2
                metas.append({"stage": stage, "n": n, "rho": 0.0, "back_mix": 0.0,
                              "control": "real_train_A" if cond_b[e] == 0 else "real_train_B",
                              "azure_nodes": 0, "condB": bool(cond_b[e]), "delay_ticks": delay[e],
                              "loss_pct": loss[e], "b_cap": int(b_cap[e]), "archetype": "real_train_window",
                              "episode": str(ep), "window_start": off, "regimes": ["real_v1_train"],
                              "hotspot_edges": [], "renew_every": 0})
                continue
            n = self._axis_scale(rng, stage)
            an[e] = n
            mask = np.zeros(N, dtype=bool); mask[:n] = True
            rho = float(rng.uniform(0.15, 1.75))
            back_mix = float(rng.uniform(0.2, 1.4))
            ctl, dl, ls, scale = self._axis_control(rng, stage)
            cb = (ctl == "crisis")
            cond_b[e], delay[e], loss[e] = int(cb), dl, int(round(ls))
            b_cap[e] = int(rng.choice([500, 1000, 2000, 4000, 8000]))
            arche = self.ARCHETYPES[int(rng.integers(0, len(self.ARCHETYPES)))]
            if stage == 3 and self.regret_sampler is not None:
                arche = self.regret_sampler.sample_archetype(rng, list(self.ARCHETYPES))
            if stage == 1:
                # curriculum: stage 1 stays clean/learnable - no dirty-control-plane archetypes
                arche = str(rng.choice(["steady", "hotspot"]))
            capacity[e] = self._axis_capacity(rng, n, arche, scale)
            outages[e, :n] = self._axis_faults(rng, n, arche, scale)[:n]
            if arche == "bursty_dirty_cp" and stage > 1:
                # correlated burst drops: high loss + wide delay spectrum (the kernel s
                # splitmix64 per-report loss stays V1-exact; bursts are approximated by
                # higher loss plus link-down suppression of reports)
                cond_b[e] = 1
                delay[e] = int(rng.integers(5, 9))
                loss[e] = int(rng.integers(3, 6))
            elif arche == "regime_shift" and stage > 1:
                cond_b[e] = 1
                delay[e] = 3
                loss[e] = 2
            renew = rng.choice([1, 3], p=[0.5, 0.5])
            pool = REGIMES[:5] + (("azure_train",) if n_azure > 0 else ())
            mix = rng.choice(pool, size=n)
            if n_azure > 0:
                # real Azure-Train traces must appear in the mix, never a silent fallback
                az_nodes = rng.random(n) < 0.15
                mix = np.where(az_nodes, "azure_train", mix)
            n_azure_used = int(np.sum(mix == "azure_train"))
            for i in range(n):
                base = max(1.0, 2.0 * rho)
                ftr = _traffic_regime(rng, str(mix[i]), T, base, self.root)
                btr = _traffic_regime(rng, str(rng.choice(pool)), T, base * 0.4 * back_mix, self.root)
                arr_new[e, i] = np.maximum(0, ftr.astype(np.int32))
                arr_back[e, i] = np.maximum(0, btr.astype(np.int32))
            arrn, hot = self._axis_heterogeneity(rng, arr_new[e], n, mask)
            arr_new[e] = arrn.astype(np.int32)
            if arche == "backlog_shock":
                # 1-3 nodes start with heavy backlog near their B_cap while peers surge fresh
                k_sh = int(rng.integers(1, 4))
                sh_edges = rng.choice(np.flatnonzero(mask[:n]), size=min(k_sh, n), replace=False)
                span = max(10, self.ticks // 5)
                for i in sh_edges:
                    arr_new[e, i, :span] = (arr_new[e, i, :span].astype(np.float64)
                                            * rng.uniform(3.0, 6.0)).astype(np.int32)
                b_cap[e] = int(rng.choice([500, 1000, 2000]))
            if int(cond_b[e]) == 0:
                # Clean-A congestion targeting (audit_v2_blockers Audit 3: unscaled
                # Clean-A median Fixed-C2 SLA_v3 = 0.22, only 16.7% >= 10 - no
                # gradient signal). Scale arrivals up toward the REAL Val Cond A
                # operating point measured from disk: 81.3 pkts/tick at capacity
                # 96-108 (util 0.75-0.85) -> ~90/tick against the procedural 120
                # capacity. Never scale down.
                _cur = float(arr_new[e].sum() + arr_back[e].sum()) / max(1, self.ticks)
                # Target keeps median Fixed-C2 SLA in the useful 15-70 band
                # (audit: 105-165 -> median ~56; 80-110 -> median ~0.6, no signal).
                # NOTE (honest): the rb direction stays inverted vs real Val Cond A
                # mean even after load matching and backfill reduction; real val is
                # itself mixed per episode, so the generator is not over-fitted.
                _fac = min(8.0, float(rng.uniform(105.0, 165.0)) / max(_cur, 1e-9))
                if _fac > 1.0:
                    arr_new[e] = np.rint(arr_new[e].astype(np.float64) * _fac).astype(np.int32)
                    arr_back[e] = np.rint(arr_back[e].astype(np.float64) * _fac).astype(np.int32)
                # Real V1 Cond A is UNBOUNDED (b_cap=0). A finite buffer made
                # rb=0.0 overflow the fresh ring -> PLR penalty -> rb-up looked
                # better procedurally while real val prefers rb=0 (61.70 vs 75.54).
                b_cap[e] = 0
            if real_frac > 0:
                # enforce the batch-level 45/55 regime balance on procedural envs
                if cond_target[e] == 0:
                    cond_b[e], delay[e], loss[e], b_cap[e] = 0, 0, 0, 0
                else:
                    cond_b[e] = 1
                    delay[e] = max(int(delay[e]), 1)
                    loss[e] = max(int(loss[e]), 1)
                    if b_cap[e] == 0:
                        b_cap[e] = 2000
            metas.append({"stage": stage, "n": n, "rho": rho, "back_mix": back_mix, "control": ctl,
                          "azure_nodes": n_azure_used,
                          "condB": bool(cond_b[e]), "delay_ticks": int(delay[e]), "loss_pct": int(loss[e]),
                          "b_cap": int(b_cap[e]), "archetype": arche,
                          "regimes": [str(m) for m in mix], "hotspot_edges": [int(x) for x in hot],
                          "renew_every": int(renew)})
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
        out = g.generate(stage=stage, n_envs=3, seed=1234 + stage)
        clean = int(np.sum(out["condB"] == 0))
        print(f"stage {stage}: arrivals_new {out['arrivals_new'].shape} active_n {out['active_n'].tolist()} "
              f"clean/imperfect {clean}/{len(out['condB']) - clean} B_caps {out['b_cap'].tolist()} "
              f"archetypes {[m['archetype'] for m in out['meta']]}")
    # determinism
    a = g.generate(2, 2, 7); b = g.generate(2, 2, 7)
    assert np.array_equal(a["arrivals_new"], b["arrivals_new"]) and np.array_equal(a["outages"], b["outages"])
    print("DETERMINISM OK")
    # negative leakage test: a fake test path must raise
    try:
        assert_no_test_paths(["data/traces/v35_test_N6_derated/ep000"])
        raise SystemExit("negative test FAILED: test path was accepted")
    except AssertionError:
        print("NEGATIVE TEST-PATH ASSERTION OK (raised)")
    assert_no_test_paths(train_episode_dirs("."))
    print("TRAIN ALLOWLIST CLEAN:", len(train_episode_dirs(".")), "episodes")
    print("PROCEDURAL GEN SELF-CHECK PASS")








