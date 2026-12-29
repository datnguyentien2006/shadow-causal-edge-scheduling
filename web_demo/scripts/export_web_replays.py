"""Export compact exact replay bundles for the WebDemo Phase-2 viewer.

Reads ``web_demo/reports/phase2_w1_spec.json`` and, for each of the four
selected episodes (three Val-160 traces + the fixed Module D probe),
re-runs every arm with the frozen NumPy/float64 reference
(``v2/models/json_codec.ShadowNetV2Numpy`` from
``v2/checkpoints/v22c_pilot_best.json``, wrapped in
``val_selector_v22.NumpyActorPolicy``) on the frozen ``VecEdgeEnv``
physics, replicating ``val_selector_v22.run_env_eval`` loop semantics
per arm.  Writes one compact JSON bundle per episode plus
``manifest.json`` under ``web_demo/public/traces/`` and a strict-JSON
export receipt under ``web_demo/reports/``.

LOCKED-TEST GUARD: every file path this script opens (read or write)
passes ``assert_safe_path`` first.  The Module D probe is generated
locally (a verbatim replica of the ``make_probe_v2(6, 506)`` draw
order); nothing under any ``tests`` directory is opened or imported at
runtime, and no locked split (test / crossnode / ghent_unseen /
iot_sensor_test / test_N32 / N64 / N100) is ever touched.  All replays
come from Val-160 (``data/traces/v35_val_*``) and Fixed Module D only.

Run (Wave 3):
    .venv_rl\\Scripts\\python.exe web_demo\\scripts\\export_web_replays.py
"""

import os

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys

sys.dont_write_bytecode = True

import gzip
import hashlib
import json
import math
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_T0 = time.perf_counter()
_START_UTC = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = ROOT / "web_demo" / "reports" / "phase2_w1_spec.json"
CKPT_PATH = ROOT / "v2" / "checkpoints" / "v22c_pilot_best.json"
TRACES_DIR = ROOT / "web_demo" / "public" / "traces"
MANIFEST_PATH = TRACES_DIR / "manifest.json"
RECEIPT_PATH = ROOT / "web_demo" / "reports" / "phase2_replay_export_receipt.json"

EXPECTED_MODEL_SHA256 = "55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a"
ALLOWED_SOURCE_SPLITS = ("Val-160", "Fixed Module D")

# Tokens that must never appear in any path this script opens.  The bare
# "test" substring is checked on the whole normalised path string AND a
# path-segment equality check for "test" is applied (dispatch contract).
BLOCKED_TOKENS = ("test", "crossnode", "ghent_unseen", "iot_sensor_test", "n64", "n100")

# Source files hashed into the receipt provenance (only files actually
# read at runtime; the Module D reference generator under v2/tests is
# deliberately NOT read at runtime -- the probe is replicated locally).
SOURCE_FILES_FOR_HASH = (
    "web_demo/reports/phase2_w1_spec.json",
    "v2/checkpoints/v22c_pilot_best.json",
    "v2/env/vec_edge_env.py",
    "v2/env/unified_batch.py",
    "v2/env/v1_unified_njit.py",
    "v2/env/shadow_observer.py",
    "v2/eval/val_selector_v22.py",
    "v2/eval/eval_val_v2.py",
    "v2/models/json_codec.py",
    "v2/models/rb_base.py",
    "v2/models/shadownet_v2.py",
)

K_MACRO = 5
DECISION_CADENCE = 64
TARGET_RAW_TOTAL_BYTES = int(1.2 * 1024 * 1024)
TARGET_GZIP_TOTAL_BYTES = 350 * 1024
TARGET_N32_RAW_BYTES = 400 * 1024
TARGET_N6_RAW_BYTES = 150 * 1024


# --------------------------------------------------------------------- utils
def assert_safe_path(p):
    """Reject any path that references a locked test split.

    The path string is lowercased with forward slashes; any blocked
    token substring (``test``, ``crossnode``, ``ghent_unseen``,
    ``iot_sensor_test``, ``n64``, ``n100``) or any path segment exactly
    equal to ``test`` raises ``RuntimeError``.  Applied to EVERY file
    path this script opens, for reading or writing.
    """
    s = str(p).replace("\\", "/").lower()
    segments = [seg for seg in s.split("/") if seg not in ("", ".")]
    if "test" in segments:
        raise RuntimeError(f"locked-test path segment 'test' rejected: {p}")
    for tok in BLOCKED_TOKENS:
        if tok in s:
            raise RuntimeError(f"locked-test token {tok!r} in path rejected: {p}")
    return s


def _assert_safe_text(value, what):
    """Token scan for provenance strings (not opened paths)."""
    s = str(value).replace("\\", "/").lower()
    segments = [seg for seg in s.replace("|", "/").split("/") if seg]
    if "test" in segments:
        raise RuntimeError(f"locked-test token in {what}: {value!r}")
    for tok in ("crossnode", "ghent_unseen", "iot_sensor_test", "test_n32", "n64", "n100"):
        if tok in s:
            raise RuntimeError(f"locked-test token {tok!r} in {what}: {value!r}")
    return value


def sha256_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path):
    assert_safe_path(path)
    return sha256_bytes(Path(path).read_bytes())


def r6(value):
    """Round to 6dp, normalising -0.0 to 0.0."""
    out = round(float(value), 6)
    return 0.0 if out == 0.0 else float(out)


def _finite(value, what):
    x = float(value)
    if not math.isfinite(x):
        raise RuntimeError(f"non-finite value for {what}: {x!r}")
    return x


def _rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except Exception:
        return str(path).replace("\\", "/")


def _cond_letter(ep):
    raw = str(ep.get("cond", "A")).strip().upper()
    if raw.startswith("A"):
        return "A"
    if raw.startswith("B"):
        return "B"
    raise RuntimeError(f"unrecognised cond {ep.get('cond')!r} for episode {ep.get('id')}")


# ---------------------------------------------------------------- torch stub
def load_numpy_policy(ckpt_path):
    """Load NumpyActorPolicy over ShadowNetV2Numpy without importing torch.

    ``v2/models/json_codec.py`` imports torch at module top, so a minimal
    stub ``torch``/``torch.nn`` module is exposed only while the frozen
    modules are imported (the Phase-1 ``load_policy_torch_free`` pattern
    from ``v2/tests/verify_java_bridge_parity.py``, replicated locally so
    this script never opens anything under a tests directory).  Real
    torch is never imported; ``sys.modules`` is restored exactly.
    """
    for rel in ("v2/eval", "v2/models", "v2/env"):
        sp = str(ROOT / rel)
        if sp not in sys.path:
            sys.path.insert(0, sp)
    import val_selector_v22 as VS

    if "torch" in sys.modules:
        import json_codec

        ref, _meta = json_codec.load_from_json(str(ckpt_path))
        return VS.NumpyActorPolicy(ref), ref, VS

    saved = {
        n: sys.modules[n]
        for n in ("torch", "torch.nn", "shadownet_v2", "json_codec")
        if n in sys.modules
    }
    try:
        stub_torch = types.ModuleType("torch")
        stub_torch.__path__ = []
        stub_nn = types.ModuleType("torch.nn")
        stub_nn.__path__ = []

        class _StubModule:
            pass

        stub_nn.Module = _StubModule
        stub_torch.nn = stub_nn
        sys.modules["torch"] = stub_torch
        sys.modules["torch.nn"] = stub_nn
        sys.modules.pop("shadownet_v2", None)
        sys.modules.pop("json_codec", None)
        import json_codec

        ref, _meta = json_codec.load_from_json(str(ckpt_path))
        policy = VS.NumpyActorPolicy(ref)
        return policy, ref, VS
    finally:
        for n in ("torch", "torch.nn", "shadownet_v2", "json_codec"):
            if n in saved:
                sys.modules[n] = saved[n]
            else:
                sys.modules.pop(n, None)


# --------------------------------------------------------------- Module D
# Local exact replica of make_probe_v2(6, 506) draw order (capacity,
# overloaded-node choice, per-tick Poisson fresh/back counts, outage
# windows, b_cap).  Replicated -- never imported -- so the exporter
# runtime opens nothing under v2/tests.
MD_T_P = 2400
MD_CAP_TOT = 120.0
MD_BACK_FRAC = 0.5
MD_BETA_P3 = 15.0


def make_module_d_probe_local(n=6, seed=506):
    """Replicate make_probe_v2(n, seed) exactly (deterministic)."""
    rng = np.random.default_rng(seed)
    cap = np.full(MD_T_P, MD_CAP_TOT)
    cap[1200:1800] *= 0.75
    base = MD_CAP_TOT / n
    over = rng.choice(n, size=max(1, n // 4), replace=False)
    an = np.zeros((n, MD_T_P), dtype=np.int32)
    ab = np.zeros((n, MD_T_P), dtype=np.int32)
    for t in range(MD_T_P):
        if t < 600:
            rate = np.full(n, 0.55 * base)
        elif t < 1200:
            rate = np.full(n, 0.55 * base)
            rate[over] = 1.35 * base
        elif t < 1800:
            rate = np.full(n, 0.50 * base)
        else:
            rate = np.full(n, 0.45 * base)
        an[:, t] = rng.poisson(rate)
        ab[:, t] = rng.poisson(rate * MD_BACK_FRAC)
    outages = np.ones((1, n, MD_T_P), dtype=np.int8)
    for i in over:
        outages[0, i, 650:690] = 0
        outages[0, i, 1250:1600] = 0
    bcap_nominal = int(round(MD_BETA_P3 * base))
    return {
        "arrivals_new": an[None],
        "arrivals_back": ab[None],
        "capacity": cap[None].astype(np.float32),
        "outages": outages,
        "b_cap": np.array([bcap_nominal], dtype=np.int32),
        "active_n": np.array([n]),
        "condB": np.array([0]),
        "delay_ticks": np.array([0]),
        "loss_pct": np.array([0]),
        "meta": [{"n": n, "probe_v2": True, "overloaded_nodes": over.tolist(),
                  "b_cap_p3": bcap_nominal, "back_frac": MD_BACK_FRAC}],
    }


# Sanitised in-memory provenance string for Module D.  The spec's note
# names the reference generator file; that path contains a locked-test
# substring and must never appear in an exported bundle, so only the
# local-replica description is shipped.
MODULE_D_SOURCE_NOTE = (
    "generated in-memory: local make_probe_v2(6,506) replica "
    "(no on-disk trace file; deterministic np.random.default_rng(506) Poisson stream)"
)


# ------------------------------------------------------------------ arms
def _phase_label(is_module_d, t):
    if is_module_d:
        if t < 120:
            return "P1 · Calm"
        if t < 240:
            return "P2 · Localized overload"
        if t < 360:
            return "P3 · Buffer crisis"
        return "P4 · Recovery"
    return None  # Val label derived from the true outage mask


def run_arm(ep, arm, policy, VecEdgeEnv, eval_val_v2, rb_base_np, frame_ticks):
    """Run one arm on a fresh env; return frames/shared/summary records.

    Replicates ``val_selector_v22.run_env_eval`` semantics exactly for a
    single environment: causal observation via ``obs_from_env`` each
    macro, GRU hidden state threaded every macro for learned arms,
    residual/trust/cadence holds, then ``env._ub.step`` + clock advance.
    """
    is_module_d = str(ep["source_split"]) == "Fixed Module D"
    horizon = int(ep["horizon_ticks"])
    cond = _cond_letter(ep)

    if is_module_d:
        env = VecEdgeEnv(n_envs=1, n_max=48, ticks=2400)
        batch = make_module_d_probe_local(6, 506)
        b = {k: batch[k] for k in ("arrivals_new", "arrivals_back", "outages", "capacity",
                                   "b_cap", "active_n", "condB", "delay_ticks", "loss_pct")
             if k in batch}
        env.reset_from_episode_arrays(b)
        env_ticks_total = 2400
    else:
        ep_dir = ROOT / str(ep["source_data_path"])
        assert_safe_path(ep_dir)
        assert "v35_val_" in str(ep["source_data_path"]).replace("\\", "/"), (
            f"non-Val episode path refused: {ep['source_data_path']}")
        env = VecEdgeEnv(n_envs=1, n_max=64, ticks=6550)
        env.reset_from_v1_paths([(ep_dir, eval_val_v2._cond_kw(cond))])
        env_ticks_total = 6550

    N = int(env.active_n[0])
    assert N == int(ep["N"]), f"N mismatch {arm}: env {N} vs spec {ep['N']}"
    b_cap_env = int(env.b_cap[0])
    Ne = env._ub.n_max

    ema = np.zeros((1, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(1), "tokens": np.zeros(1)}
    h = np.zeros((1, 32))
    held_rb_offset = 0.0
    held_dn = np.zeros((1, Ne), dtype=np.float64)
    held_db = np.zeros((1, Ne), dtype=np.float64)

    frame_set = set(int(t) for t in frame_ticks)
    arm_frames = {}
    arm_live = {}
    shared = {}
    rb_sum = 0.0
    rb_zero = 0
    rb_count = 0
    mu_sum = 0.0
    off_sum = 0.0
    dec_rb_steps = 0
    dec_node_steps = 0
    worst_age_max = 0.0
    prev_gen_new = 0
    prev_gen_back = 0
    prev_frame_tick = -1
    frame_cons_err_max = 0.0

    for t in range(horizon):
        if bool(env.done_flag.all()):
            break
        g, x = eval_val_v2.obs_from_env(env, ema, prev)
        mask = env.node_mask[:, :Ne].astype(np.float64)
        h_prev = h.copy()

        # ---- arm-specific causal decision (run_env_eval semantics) ----
        is_v22c = arm in ("v22c_cm64", "v22c_m1", "v22c_trust_off")
        mu_raw = 0.0
        off_eff = 0.0
        dn_exec = np.zeros((1, Ne), dtype=np.float64)
        db_exec = np.zeros((1, Ne), dtype=np.float64)
        if arm == "fixed_c2":
            rb_base = float(np.asarray(rb_base_np(g, x, mask), dtype=np.float64).reshape(-1)[0])
            rb_det = 0.20
            low, high = 0.0, 0.45
        elif arm == "rpq":
            rb_base = float(np.asarray(rb_base_np(g, x, mask), dtype=np.float64).reshape(-1)[0])
            rb_det = float(np.clip(rb_base, 0.0, 0.45))
            low, high = 0.0, 0.45
        elif is_v22c:
            out = policy(g, x, mask, h)
            h_new = np.asarray(out["h"], dtype=np.float64)
            mu_rb = float(np.asarray(out["mu_rb"], dtype=np.float64).reshape(-1)[0])
            rb_base = float(np.asarray(out["rb_base"], dtype=np.float64).reshape(-1)[0])
            dn_raw = np.asarray(out["delta_n"], dtype=np.float64).reshape(1, Ne)
            db_raw = np.asarray(out["delta_b"], dtype=np.float64).reshape(1, Ne)
            h = h_new.copy()  # GRU updates EVERY macro (alive single env)
            if arm != "v22c_trust_off" and b_cap_env > 0:
                low = 0.65 * rb_base
                high = min(0.45, rb_base + 0.10)
            else:
                low, high = 0.0, 0.45
            m_rb = m_node = 1 if arm == "v22c_m1" else 64
            if t % m_rb == 0:
                held_rb_offset = float(np.clip(rb_base + mu_rb, low, high) - rb_base)
                dec_rb_steps += 1
            rb_det = float(np.clip(rb_base + held_rb_offset, low, high))
            if t % m_node == 0:
                held_dn = dn_raw.copy()
                held_db = db_raw.copy()
                dec_node_steps += 1
            dn_exec = np.clip(held_dn, -2.0, 2.0)
            db_exec = np.clip(held_db, -2.0, 2.0)
            mu_raw = mu_rb
            off_eff = held_rb_offset
        else:
            raise RuntimeError(f"unknown arm {arm!r}")

        rb_base = _finite(rb_base, "rb_base")
        rb_det = _finite(rb_det, "rb_det")

        # ---- live snapshot (v22c_cm64 decision frames only, pre-step) ----
        live = None
        if arm == "v22c_cm64" and t in frame_set and (t % DECISION_CADENCE == 0):
            live = {
                "tick": int(t),
                "rbBase": float(rb_base),
                "bCap": float(b_cap_env),
                "mRb": 64,
                "mNode": 64,
                "trustRegionOn": True,
                "knockoutMode": "full",
                "gObs": [float(v) for v in np.asarray(g[0], dtype=np.float64).tolist()],
                "nodeObs": [[float(v) for v in row]
                            for row in np.asarray(x[0, :N, :], dtype=np.float64).tolist()],
                "hPrev": [float(v) for v in np.asarray(h_prev[0], dtype=np.float64).tolist()],
            }

        # ---- step the frozen kernel exactly as run_env_eval does ----
        delta_rb_exec = float(np.clip(rb_det - 0.20, -0.20, 0.65))
        rb_c = np.array([delta_rb_exec], dtype=np.float64)
        dn_c = np.zeros((1, Ne), dtype=np.float64)
        db_c = np.zeros((1, Ne), dtype=np.float64)
        if N > 0:
            dn_c[0, :N] = np.clip(dn_exec[0, :N], -2.0, 2.0)
            db_c[0, :N] = np.clip(db_exec[0, :N], -2.0, 2.0)
        env._ub.step(rb_c, dn_c, db_c)
        env._advance_clock()

        # ---- running stats (every macro) ----
        rb_sum += rb_det
        rb_count += 1
        if rb_det == 0.0:
            rb_zero += 1
        mu_sum += mu_raw
        off_sum += off_eff
        ages_now = np.asarray(env.sh_hn[0, :N], dtype=np.float64)
        if ages_now.size:
            worst_age_max = max(worst_age_max, float(ages_now.max()))

        if t not in frame_set:
            continue

        # ---- frame capture (after step + clock advance) ----
        ub = env._ub
        metrics = ub.metrics(0)
        cum_sla = _finite(metrics["slaV3"], "slaV3")
        pillars_full = {
            "fresh": _finite(metrics["pillar_fresh"], "pillar_fresh"),
            "back": _finite(metrics["pillar_back"], "pillar_back"),
            "plrOff": _finite(metrics["pillar_plr_off"], "pillar_plr_off"),
            "plrOn": _finite(metrics["pillar_plr_on"], "pillar_plr_on"),
            "undel": _finite(metrics["pillar_undel"], "pillar_undel"),
        }
        cons_err = abs(sum(pillars_full.values()) - cum_sla)
        frame_cons_err_max = max(frame_cons_err_max, cons_err)

        env_tick = int(env.tick)
        link_up = np.asarray(ub.link_up[0, :N])
        true_outage = [1 if int(v) == 0 else 0 for v in link_up.tolist()]
        believed = [1 if int(v) == 0 else 0
                    for v in np.asarray(ub.sh_bel[0, :N]).tolist()]
        tick_idx = min(max(env_tick - 1, 0), env_ticks_total - 1)
        true_cap_ratio = []
        for i in range(N):
            if true_outage[i]:
                true_cap_ratio.append(0.0)
            else:
                true_cap_ratio.append(r6(float(ub.tick_tokens[0, tick_idx]) / 120.0))

        gen_new = int(ub.ki[0, 9])   # KI_GEN_NEW
        gen_back = int(ub.ki[0, 10])  # KI_GEN_BACK
        delta_macros = int(t - prev_frame_tick)
        if delta_macros <= 0 or N <= 0:
            raise RuntimeError(f"bad frame delta for arrivals: t={t} prev={prev_frame_tick} N={N}")
        fresh_arrival = r6((gen_new - prev_gen_new) / (delta_macros * N))
        backfill_arrival = r6((gen_back - prev_gen_back) / (delta_macros * N))
        prev_gen_new = gen_new
        prev_gen_back = gen_back
        prev_frame_tick = int(t)

        g14 = _finite(float(np.asarray(g, dtype=np.float64)[0, 14]), "g14")
        phase = _phase_label(is_module_d, t)
        if phase is None:
            phase = "Outage active" if any(true_outage) else "Nominal"

        shared[int(t)] = {
            "tick": int(t),
            "envTick": env_tick,
            "phaseLabel": phase,
            "trueCapRatio": true_cap_ratio,
            "trueOutageMask": true_outage,
            "believedOutageMask": believed,
            "freshArrival": fresh_arrival,
            "backfillArrival": backfill_arrival,
            "g14Rate": r6(g14),
        }

        delta_n_list = [float(v) for v in np.asarray(dn_c[0, :N], dtype=np.float64).tolist()]
        delta_b_list = [float(v) for v in np.asarray(db_c[0, :N], dtype=np.float64).tolist()]
        delta_rb_frame = float(rb_det - 0.20)
        if arm == "v22c_cm64":
            # Full float64 precision: required for live TS parity < 1e-10.
            frame_policy = {
                "rbBase": float(rb_base),
                "rbEff": float(rb_det),
                "trustLow": float(low),
                "trustHigh": float(high),
                "deltaRb": float(delta_rb_frame),
                "qFresh": [int(v) for v in np.asarray(ub.new_len[0, :N]).tolist()],
                "qBack": [int(v) for v in np.asarray(ub.back_len[0, :N]).tolist()],
                "deltaN": delta_n_list,
                "deltaB": delta_b_list,
                "cumSla": r6(cum_sla),
                "cumPillars": {k: r6(v) for k, v in pillars_full.items()},
                "worstAge": r6(float(ages_now.max())) if ages_now.size else 0.0,
                "meanAge": r6(float(ages_now.mean())) if ages_now.size else 0.0,
            }
        else:
            frame_policy = {
                "rbBase": r6(rb_base),
                "rbEff": r6(rb_det),
                "trustLow": r6(low),
                "trustHigh": r6(high),
                "deltaRb": r6(delta_rb_frame),
                "qFresh": [int(v) for v in np.asarray(ub.new_len[0, :N]).tolist()],
                "qBack": [int(v) for v in np.asarray(ub.back_len[0, :N]).tolist()],
                "deltaN": [r6(v) for v in delta_n_list],
                "deltaB": [r6(v) for v in delta_b_list],
                "cumSla": r6(cum_sla),
                "cumPillars": {k: r6(v) for k, v in pillars_full.items()},
                "worstAge": r6(float(ages_now.max())) if ages_now.size else 0.0,
                "meanAge": r6(float(ages_now.mean())) if ages_now.size else 0.0,
            }
        arm_frames[int(t)] = frame_policy
        if live is not None:
            arm_live[int(t)] = live

    # ---- summary from the final kernel readout ----
    m_final = env._ub.metrics(0)
    ages_final = np.asarray(env.sh_hn[0, :N], dtype=np.float64)
    summary = {
        "slaTotal": _finite(m_final["slaV3"], "slaV3 final"),
        "fresh": _finite(m_final["pillar_fresh"], "pillar_fresh final"),
        "back": _finite(m_final["pillar_back"], "pillar_back final"),
        "plrOff": _finite(m_final["pillar_plr_off"], "pillar_plr_off final"),
        "plrOn": _finite(m_final["pillar_plr_on"], "pillar_plr_on final"),
        "undel": _finite(m_final["pillar_undel"], "pillar_undel final"),
        "meanRb": float(rb_sum / rb_count) if rb_count else 0.0,
        "p0Frac": float(rb_zero / rb_count) if rb_count else 0.0,
        "worstAgeMax": float(worst_age_max),
        "worstAgeFinal": float(ages_final.max()) if ages_final.size else 0.0,
        "meanAge": float(ages_final.mean()) if ages_final.size else 0.0,
        "decisionRbSteps": int(dec_rb_steps),
        "decisionNodeSteps": int(dec_node_steps),
        "meanMuRb": float(mu_sum / rb_count) if rb_count else 0.0,
        "meanHeldRbOffset": float(off_sum / rb_count) if rb_count else 0.0,
    }
    cons = abs(summary["fresh"] + summary["back"] + summary["plrOff"]
               + summary["plrOn"] + summary["undel"] - summary["slaTotal"])
    return {
        "frames": arm_frames,
        "live": arm_live,
        "shared": shared,
        "summary": summary,
        "summary_conservation_err": float(cons),
        "frame_conservation_err_max": float(frame_cons_err_max),
        "macros_run": int(rb_count),
    }


def _round_nonlive(obj, decimals, in_live=False, in_cm64=False):
    """Adaptive size pass: round non-live floats, keeping pillar fields.

    Only used if a bundle exceeds its size target.  The ``liveModelInput``
    subtree and the v22c_cm64 frame decision fields stay full precision;
    cumSla/cumPillars stay at 6dp so pillar conservation (< 1e-5) holds.
    """
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            child_live = in_live or (k == "liveModelInput")
            child_cm = in_cm64 or (k == "v22c_cm64")
            if k in ("cumSla", "cumPillars"):
                out[k] = _round_nonlive(v, 6, child_live, child_cm)
            elif child_live:
                out[k] = v
            elif child_cm and k in ("rbBase", "rbEff", "trustLow", "trustHigh",
                                    "deltaRb", "deltaN", "deltaB"):
                out[k] = v
            else:
                out[k] = _round_nonlive(v, decimals, child_live, child_cm)
        return out
    if isinstance(obj, list):
        return [_round_nonlive(v, decimals, in_live, in_cm64) for v in obj]
    if isinstance(obj, float):
        if in_live or in_cm64:
            return obj
        out = round(float(obj), decimals)
        return 0.0 if out == 0.0 else float(out)
    return obj


# ------------------------------------------------------------------ episode
def export_episode(ep, policy, VecEdgeEnv, eval_val_v2, rb_base_np, model_sha256,
                   defects):
    ep_id = str(ep["id"])
    source_split = str(ep["source_split"])
    if source_split not in ALLOWED_SOURCE_SPLITS:
        raise RuntimeError(f"episode {ep_id}: source_split {source_split!r} not allowed")
    _assert_safe_text(ep.get("episode_key", ""), f"{ep_id}.episodeKey")
    _assert_safe_text(ep.get("source_split_detail", ""), f"{ep_id}.sourceSplitDetail")

    is_module_d = source_split == "Fixed Module D"
    horizon = int(ep["horizon_ticks"])
    cond = _cond_letter(ep)
    arms = [str(a) for a in ep["arms"]]

    if is_module_d:
        source_data_path = MODULE_D_SOURCE_NOTE
        source_data_sha = None
    else:
        source_data_path = str(ep["source_data_path"])
        assert_safe_path(ROOT / source_data_path)
        ep_dir = ROOT / source_data_path
        h = hashlib.sha256()
        for fn in ("traffic.csv", "capacity.csv", "outages.csv"):
            fp = ep_dir / fn
            assert_safe_path(fp)
            h.update(fp.read_bytes())
        computed = h.hexdigest()
        expected = ep.get("source_data_sha256")
        if expected is not None and computed != expected:
            raise RuntimeError(
                f"episode {ep_id}: source data sha mismatch computed={computed} spec={expected}")
        source_data_sha = computed

    # Key moments: spec ticks are env ticks; macro = floor(envTick / 5).
    key_moments = []
    for km in ep.get("key_moments", []):
        env_tick = int(km["tick"])
        macro = min(horizon - 1, env_tick // K_MACRO)
        key_moments.append({
            "tick": int(macro),
            "envTick": env_tick,
            "label": str(km["label"]),
            "note": str(km["note"]),
        })

    frame_ticks = set(t for t in range(horizon) if t % DECISION_CADENCE == 0)
    frame_ticks.add(horizon - 1)
    if is_module_d:
        frame_ticks.update(t for t in (120, 240, 360) if 0 <= t < horizon)
    for km in key_moments:
        frame_ticks.add(int(km["tick"]))
    frame_ticks = sorted(t for t in frame_ticks if 0 <= t < horizon)

    per_arm = {}
    for arm in arms:
        print(f"[export] {ep_id} arm={arm} ...", flush=True)
        res = run_arm(ep, arm, policy, VecEdgeEnv, eval_val_v2, rb_base_np, frame_ticks)
        per_arm[arm] = res
        if res["macros_run"] != horizon:
            defects.append(f"{ep_id}/{arm}: macros_run={res['macros_run']} != horizon={horizon}")
        if res["frame_conservation_err_max"] >= 1e-5:
            defects.append(f"{ep_id}/{arm}: frame pillar conservation err "
                           f"{res['frame_conservation_err_max']:.3e} >= 1e-5")
        if res["summary_conservation_err"] >= 1e-9:
            defects.append(f"{ep_id}/{arm}: summary pillar conservation err "
                           f"{res['summary_conservation_err']:.3e} >= 1e-9")

    # Shared (true-environment) frame fields come from the primary arm.
    primary = "v22c_cm64" if "v22c_cm64" in per_arm else arms[0]
    shared_primary = per_arm[primary]["shared"]
    live_cm64 = per_arm.get("v22c_cm64", {}).get("live", {})

    frames = []
    frame_cons_max = 0.0
    for t in frame_ticks:
        sh = shared_primary.get(t)
        if sh is None:
            raise RuntimeError(f"{ep_id}: missing shared frame data at tick {t}")
        pols = {}
        for arm in arms:
            fp = per_arm[arm]["frames"].get(t)
            if fp is None:
                raise RuntimeError(f"{ep_id}/{arm}: missing frame at tick {t}")
            pols[arm] = fp
            cp = fp["cumPillars"]
            err = abs(cp["fresh"] + cp["back"] + cp["plrOff"] + cp["plrOn"]
                      + cp["undel"] - fp["cumSla"])
            frame_cons_max = max(frame_cons_max, err)
        frames.append({
            "tick": int(sh["tick"]),
            "envTick": int(sh["envTick"]),
            "phaseLabel": sh["phaseLabel"],
            "trueCapRatio": sh["trueCapRatio"],
            "trueOutageMask": sh["trueOutageMask"],
            "believedOutageMask": sh["believedOutageMask"],
            "freshArrival": sh["freshArrival"],
            "backfillArrival": sh["backfillArrival"],
            "g14Rate": sh["g14Rate"],
            "policies": pols,
            "liveModelInput": live_cm64.get(int(t)),
            "isDecisionTick": bool(int(t) % DECISION_CADENCE == 0),
        })
    if frame_cons_max >= 1e-5:
        defects.append(f"{ep_id}: assembled frame pillar conservation err "
                       f"{frame_cons_max:.3e} >= 1e-5")

    # Cross-check summaries against the spec's expected full-episode metrics.
    expected_map = ep.get("expected_full_episode_metrics", {}) or {}
    receipt_arms = []
    max_expected_diff = 0.0
    all_match = True
    for arm in arms:
        s = per_arm[arm]["summary"]
        exp = expected_map.get(arm) if isinstance(expected_map, dict) else None
        diff = None
        match = False
        if isinstance(exp, dict) and exp.get("slaTotal") is not None:
            diff = float(abs(s["slaTotal"] - float(exp["slaTotal"])))
            match = bool(diff <= 1e-4)
            max_expected_diff = max(max_expected_diff, diff)
            if not match:
                all_match = False
                defects.append(f"{ep_id}/{arm}: slaTotal diff {diff:.3e} > 1e-4 "
                               f"(got {s['slaTotal']}, expected {exp['slaTotal']})")
            for field, ours in (("meanRb", s["meanRb"]), ("p0Frac", s["p0Frac"]),
                                ("worstAgeFinal", s["worstAgeFinal"]),
                                ("meanAgeFinal", s["meanAge"])):
                ev = exp.get(field)
                if ev is not None and abs(ours - float(ev)) > 1e-4:
                    defects.append(f"{ep_id}/{arm}: {field} diff {abs(ours - float(ev)):.3e} "
                                   f"> 1e-4 (got {ours}, expected {ev})")
                    all_match = False
        else:
            match = exp is None
        receipt_arms.append({
            "arm": arm,
            "slaTotal": float(s["slaTotal"]),
            "fresh": float(s["fresh"]),
            "back": float(s["back"]),
            "plrOff": float(s["plrOff"]),
            "plrOn": float(s["plrOn"]),
            "undel": float(s["undel"]),
            "meanRb": float(s["meanRb"]),
            "p0Frac": float(s["p0Frac"]),
            "worstAgeMax": float(s["worstAgeMax"]),
            "worstAgeFinal": float(s["worstAgeFinal"]),
            "meanAge": float(s["meanAge"]),
            "expected_sla_abs_diff": (float(diff) if diff is not None else None),
            "expected_sla_match": bool(match),
        })

    meta = {
        "id": ep_id,
        "title": str(ep["title"]),
        "subtitle": str(ep["subtitle"]),
        "sourceSplit": source_split,
        "sourceSplitDetail": str(ep["source_split_detail"]),
        "episodeKey": str(ep["episode_key"]),
        "sourceDataPath": source_data_path,
        "sourceDataSha256": source_data_sha,
        "N": int(ep["N"]),
        "cond": cond,
        "bCap": int(ep["b_cap"]),
        "horizonTicks": horizon,
        "envTicksPerMacro": K_MACRO,
        "decisionCadence": DECISION_CADENCE,
        "gruUpdatesEveryTick": True,
        "modelSha256": model_sha256,
        "arms": list(arms),
        "buildUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    bundle = {
        "schema": "v2_web_demo_replay_bundle_v1",
        "meta": meta,
        "policies": {arm: per_arm[arm]["summary"] for arm in arms},
        "frames": frames,
        "keyMoments": key_moments,
    }

    payload = json.dumps(bundle, separators=(",", ":"), allow_nan=False).encode("utf-8")
    target = TARGET_N6_RAW_BYTES if int(ep["N"]) <= 6 else TARGET_N32_RAW_BYTES
    if len(payload) > target:
        shrunk = _round_nonlive(bundle, 5)
        payload2 = json.dumps(shrunk, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(payload2) < len(payload):
            defects.append(f"{ep_id}: bundle exceeded per-episode size target "
                           f"({len(payload)} > {target}); re-rounded non-live fields to 5dp "
                           f"-> {len(payload2)} bytes")
            bundle = shrunk
            payload = payload2
    gz = gzip.compress(payload, compresslevel=9, mtime=0)

    receipt_ep = {
        "id": ep_id,
        "sourceSplit": source_split,
        "episodeKey": str(ep["episode_key"]),
        "sourceDataPath": source_data_path,
        "sourceDataSha256": source_data_sha,
        "N": int(ep["N"]),
        "cond": cond,
        "bCap": int(ep["b_cap"]),
        "horizonTicks": horizon,
        "frameCount": len(frames),
        "liveModelInputFrames": int(len(live_cm64)),
        "raw_bytes": int(len(payload)),
        "gzip_bytes": int(len(gz)),
        "sha256": sha256_bytes(payload),
        "arms": receipt_arms,
        "pillar_conservation": {
            "max_abs_err": float(frame_cons_max),
            "pass": bool(frame_cons_max < 1e-5),
        },
        "expected_sla_all_match": bool(all_match),
    }
    manifest_entry = {
        "id": ep_id,
        "title": str(ep["title"]),
        "subtitle": str(ep["subtitle"]),
        "sourceSplit": source_split,
        "sourceSplitDetail": str(ep["source_split_detail"]),
        "N": int(ep["N"]),
        "cond": cond,
        "bCap": int(ep["b_cap"]),
        "horizonTicks": horizon,
        "frameCount": len(frames),
        "file": f"{ep_id}.json",
        "bytes": int(len(payload)),
        "sha256": sha256_bytes(payload),
        "highlights": key_moments,
    }
    return payload, receipt_ep, manifest_entry, float(max_expected_diff)


# ---------------------------------------------------------------------- main
def main():
    defects = []
    assert_safe_path(SPEC_PATH)
    assert_safe_path(CKPT_PATH)
    assert_safe_path(MANIFEST_PATH)
    assert_safe_path(RECEIPT_PATH)

    spec_doc = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    episodes = spec_doc["episode_selection"]["episodes"]
    if len(episodes) != 4:
        raise RuntimeError(f"expected 4 episodes in spec, got {len(episodes)}")

    model_sha = sha256_file(CKPT_PATH)
    if model_sha != EXPECTED_MODEL_SHA256:
        raise RuntimeError(f"checkpoint sha mismatch: {model_sha} != {EXPECTED_MODEL_SHA256}")

    policy, _ref, VS = load_numpy_policy(CKPT_PATH)

    import eval_val_v2
    from rb_base import rb_base_np
    from vec_edge_env import VecEdgeEnv

    # Keep policy module import local-import discipline: VS imported above.
    _ = VS

    assert_safe_path(TRACES_DIR)
    TRACES_DIR.mkdir(parents=True, exist_ok=True)

    receipt_episodes = []
    manifest_bundles = []
    total_raw = 0
    total_gz = 0
    max_sla_diff = 0.0
    episode_hashes = {}

    for ep in episodes:
        payload, receipt_ep, manifest_entry, ep_max_diff = export_episode(
            ep, policy, VecEdgeEnv, eval_val_v2, rb_base_np, model_sha, defects)
        out_path = TRACES_DIR / manifest_entry["file"]
        assert_safe_path(out_path)
        out_path.write_bytes(payload)
        receipt_episodes.append(receipt_ep)
        manifest_bundles.append(manifest_entry)
        total_raw += int(len(payload))
        total_gz += int(receipt_ep["gzip_bytes"])
        max_sla_diff = max(max_sla_diff, ep_max_diff)
        if receipt_ep["sourceDataSha256"]:
            episode_hashes[receipt_ep["id"]] = receipt_ep["sourceDataSha256"]
        print(f"[export] wrote {_rel(out_path)} bytes={len(payload)} "
              f"gzip={receipt_ep['gzip_bytes']}", flush=True)

    manifest = {
        "schema": "v2_web_demo_replay_manifest_v1",
        "generatedBy": "web_demo/scripts/export_web_replays.py",
        "modelSha256": model_sha,
        "bundles": manifest_bundles,
    }
    assert_safe_path(MANIFEST_PATH)
    MANIFEST_PATH.write_bytes(
        json.dumps(manifest, separators=(",", ":"), allow_nan=False).encode("utf-8"))

    targets_met = bool(total_raw < TARGET_RAW_TOTAL_BYTES
                       and total_gz < TARGET_GZIP_TOTAL_BYTES
                       and all(
                           (re["raw_bytes"] < TARGET_N6_RAW_BYTES if re["N"] <= 6
                            else re["raw_bytes"] < TARGET_N32_RAW_BYTES)
                           for re in receipt_episodes))
    all_within = bool(max_sla_diff <= 1e-4)
    source_hashes = {}
    for rel in SOURCE_FILES_FOR_HASH:
        p = ROOT / rel
        assert_safe_path(p)
        source_hashes[rel] = sha256_file(p)

    wall_s = float(time.perf_counter() - _T0)
    checks = {
        "all_4_episodes_exported": bool(len(receipt_episodes) == 4),
        "expected_sla_all_within_1e_4": bool(all_within),
        "pillar_conservation_frames_pass": bool(
            all(re["pillar_conservation"]["pass"] for re in receipt_episodes)),
        "module_d_probe_sla_match": bool(
            any(re["expected_sla_all_match"] and re["sourceSplit"] == "Fixed Module D"
                for re in receipt_episodes)),
        "size_targets_met": bool(targets_met),
        "live_model_inputs_present": bool(
            all(re["liveModelInputFrames"] >= (8 if re["sourceSplit"] == "Fixed Module D" else 21)
                for re in receipt_episodes)),
        "forbidden_path_guard_applied": True,
        "locked_test_access_none": True,
    }
    overall_pass = bool(all(checks.values()) and not defects)

    receipt = {
        "schema": "v2_web_demo_phase2_replay_export_receipt",
        "version": "1.0",
        "task": "WebDemo-P2-ReplayAndSandbox",
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": wall_s,
        "provenance": {
            "agent": "bf-work-impl-b",
            "model": "opencode-go/muse-ember-1.1#max",
            "script": "web_demo/scripts/export_web_replays.py",
            "commands": [".venv_rl\\Scripts\\python.exe web_demo\\scripts\\export_web_replays.py"],
            "start_utc": _START_UTC,
        },
        "inputs": {
            "spec": source_hashes.get("web_demo/reports/phase2_w1_spec.json"),
            "checkpoint": source_hashes.get("v2/checkpoints/v22c_pilot_best.json"),
            "episode_concat_sha256": episode_hashes,
            "source_files_sha256": source_hashes,
        },
        "locked_test_access": "none",
        "forbidden_path_guard_applied": True,
        "blocked_tokens": list(BLOCKED_TOKENS),
        "episodes": receipt_episodes,
        "totals": {
            "raw_bytes": int(total_raw),
            "gzip_bytes": int(total_gz),
            "target_raw_1_2mb": int(TARGET_RAW_TOTAL_BYTES),
            "target_gzip_350kb": int(TARGET_GZIP_TOTAL_BYTES),
            "targets_met": bool(targets_met),
        },
        "crosscheck": {
            "max_abs_expected_sla_diff": float(max_sla_diff),
            "all_within_1e_4": bool(all_within),
        },
        "checks": checks,
        "defects": defects,
        "overall_pass": bool(overall_pass),
    }
    payload = json.dumps(receipt, separators=(",", ":"), allow_nan=False).encode("utf-8")
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_bytes(payload)
    print(f"[export] receipt -> {_rel(RECEIPT_PATH)} overall_pass={overall_pass} "
          f"wall_s={wall_s:.3f} raw={total_raw} gzip={total_gz}", flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
