"""Verify pure-TypeScript ShadowNetV2 engine parity against the NumPy reference.

Self-contained deterministic orchestrator (Wave 2 Track 2B):

  * pins the frozen checkpoint copy under web_demo/public/models (bytes,
    SHA-256, embedded sha256_self, tensor shapes, 6023 params, finiteness)
    and proves it byte-identical to v2/checkpoints/v22c_pilot_best.json;
  * builds deterministic synthetic fixtures (seed 2026; N in {6,32,64,100},
    conditions A/B, cadences M64/M1, 130 ticks) plus 8 step-0 zero-head cases
    and 4 knockout/contract checks — synthetic only, never locked test paths;
  * bundles web_demo/src/engine/index.ts with esbuild into
    web_demo/.parity_build/engine.mjs and runs web_demo/tests/run_ts_parity.mjs
    against the REAL TS engine (provenance: bundle + source hashes in output);
  * independently recomputes every expected scalar with the torch-free pure
    NumPy policy (v2/tests/verify_java_bridge_parity.py loaded read-only via
    importlib) and gates all diffs at < 1e-12 (target 1e-15);
  * validates the V8 latency block (N=6/32/64/100, 5000 warmup + 10000 timed);
  * writes a strict-JSON receipt to
    web_demo/reports/phase1_ts_parity_receipt.json and deletes the temporary
    fixtures + build directory afterwards.

Bytecode discipline: PYTHONDONTWRITEBYTECODE is pinned before any local
imports so importing the v2 reference module never writes __pycache__ there.
"""

import os

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import sys

sys.dont_write_bytecode = True

import time

_T0 = time.perf_counter()

import copy
import hashlib
import importlib.util
import json
import math
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_START_UTC = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

ROOT = Path(__file__).resolve().parents[2]
CKPT_WEB = ROOT / "web_demo" / "public" / "models" / "v22c_pilot_best.json"
CKPT_FROZEN = ROOT / "v2" / "checkpoints" / "v22c_pilot_best.json"
ENGINE_ENTRY = ROOT / "web_demo" / "src" / "engine" / "index.ts"
ENGINE_SRC_DIR = ROOT / "web_demo" / "src" / "engine"
FIXTURES_TMP = ROOT / "web_demo" / "reports" / "phase1_ts_parity_fixtures.json"
BUILD_DIR = ROOT / "web_demo" / ".parity_build"
ENGINE_MJS = BUILD_DIR / "engine.mjs"
TS_OUT = BUILD_DIR / "ts_outputs.json"
RECEIPT = ROOT / "web_demo" / "reports" / "phase1_ts_parity_receipt.json"
RUNNER_SCRIPT = ROOT / "web_demo" / "tests" / "run_ts_parity.mjs"
REF_SCRIPT = ROOT / "v2" / "tests" / "verify_java_bridge_parity.py"

EXPECTED_CKPT_SHA256 = "55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a"
EXPECTED_CKPT_BYTES = 164059
EXPECTED_SHA256_SELF = "9103db2695c3e6d75bd262f9123f8648e7d687befd2cabc83623b2689668a567"
EXPECTED_ACTOR_PARAM_COUNT = 6023
EXPECTED_PARAM_BREAKDOWN_LOCAL = {"gru": 4992, "head_rb": 33, "head_ctx": 396, "node_mlp": 602}
EXPECTED_DIMS_LOCAL = {
    "g_dim": 18,
    "local_dim": 10,
    "z_ctx_dim": 12,
    "node_input_dim": 22,
    "gru_hidden": 32,
    "node_hidden": 24,
    "delta_out": 2,
}
EXPECTED_TENSOR_SHAPES_LOCAL = {
    "gru": {
        "W_ir": (32, 18),
        "b_ir": (32,),
        "W_hr": (32, 32),
        "b_hr": (32,),
        "W_iz": (32, 18),
        "b_iz": (32,),
        "W_hz": (32, 32),
        "b_hz": (32,),
        "W_in": (32, 18),
        "b_in": (32,),
        "W_hn": (32, 32),
        "b_hn": (32,),
    },
    "head_rb": {"W": (1, 32), "b": (1,)},
    "head_ctx": {"W": (12, 32), "b": (12,)},
    "node_mlp": {"W1": (24, 22), "b1": (24,), "W2": (2, 24), "b2": (2,)},
}

SEED = 2026
NS = [6, 32, 64, 100]
CONDITIONS = ["A", "B"]
CADENCE_LIST = [("M64", 64, 64), ("M1", 1, 1)]
CADENCES_JSON = {"M64": {"m_rb": 64, "m_node": 64}, "M1": {"m_rb": 1, "m_node": 1}}
TICKS = 130
B_CAP_BY_CONDITION = {"A": 0.0, "B": 2000.0}
PARITY_TOL = 1e-12
TARGET = 1e-15

OUTPUT_FIELDS = (
    "mu_rb",
    "rb_base",
    "delta_rb",
    "rb_eff",
    "delta_rb_exec",
    "delta_n_raw",
    "delta_b_raw",
    "delta_n",
    "delta_b",
    "h_next",
)
SCALAR_OUTPUT_FIELDS = ("mu_rb", "rb_base", "delta_rb", "rb_eff", "delta_rb_exec")
DELTA_ARRAY_FIELDS = ("delta_n_raw", "delta_b_raw", "delta_n", "delta_b")
REQUIRED_GATE_FIELDS = ("delta_rb", "rb_eff", "delta_n", "delta_b", "h_next")
STEP0_ACTION_FIELDS = ("rb_base", "rb_eff", "delta_rb", "delta_rb_exec", "delta_n", "delta_b")

EXPECTED_SCENARIO_SCALARS_TOTAL = 497120
EXPECTED_SCENARIO_SCALARS_BY_N = {6: 31720, 32: 85800, 64: 152360, 100: 227240}
EXPECTED_STEP0_SCALARS_TOTAL = 1096

REQUIRED_ENGINE_FILES = {
    "web_demo/src/engine/types.ts",
    "web_demo/src/engine/rpq.ts",
    "web_demo/src/engine/shadowNetV2.ts",
    "web_demo/src/engine/index.ts",
}

ENV = os.environ.copy()
ENV["PYTHONDONTWRITEBYTECODE"] = "1"

CHECK_NAMES = (
    "checkpoint_sha256_match",
    "checkpoint_bytes_match",
    "checkpoint_identical_to_frozen_source",
    "checkpoint_sha256_self_match",
    "checkpoint_param_count_6023_python",
    "checkpoint_param_count_6023_ts",
    "checkpoint_tensors_validated",
    "esbuild_compile_rc0",
    "node_runner_rc0",
    "engine_bundle_matches_ts_sources",
    "fixture_counts_ok",
    "all_16_scenarios_checked",
    "parity_all_scenarios_below_1e12",
    "scenario_scalar_values_497120",
    "all_8_step0_cases_checked",
    "step0_actions_exact_zero",
    "step0_h_next_below_1e12",
    "step0_scalar_values_1096",
    "all_4_knockout_checks_checked",
    "knockout_all_pass",
    "clamp_flags_contract_pass",
    "nan_inf_zero",
    "latency_benchmark_valid",
    "ts_output_strict_json",
    "wall_s_present",
    "temp_cleanup_ok",
)


def _relpath(path):
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def _sha256_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path):
    return _sha256_bytes(Path(path).read_bytes())


def _reject_json_constant(token):
    raise ValueError(f"non-finite JSON constant: {token}")


def _strict_json_loads(text):
    return json.loads(text, parse_constant=_reject_json_constant)


def _strict_json_write(path, obj):
    payload = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode("utf-8")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(payload)
    return _sha256_bytes(payload), len(payload)


def _run_cmd(cmd, cwd=ROOT, timeout=900):
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(x) for x in cmd],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=ENV,
        timeout=timeout,
    )
    wall = time.perf_counter() - t0
    return {
        "cmd": [str(x) for x in cmd],
        "returncode": int(proc.returncode),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "wall_s": float(wall),
    }


def _load_ref_module():
    spec = importlib.util.spec_from_file_location("v2_java_bridge_parity_ref", str(REF_SCRIPT))
    assert spec is not None and spec.loader is not None, f"cannot load ref module spec for {REF_SCRIPT}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fin(value):
    """Finite float for receipt records; sentinel keeps strict JSON writable."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return 1e308
    return x if math.isfinite(x) else 1e308


def _count_nonfinite(obj):
    if isinstance(obj, bool):
        return 0
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, (list, tuple)):
        return sum(_count_nonfinite(v) for v in obj)
    if isinstance(obj, dict):
        return sum(_count_nonfinite(v) for v in obj.values())
    return 0


def _sanitize_finite(obj):
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 1e308
    if isinstance(obj, list):
        return [_sanitize_finite(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _sanitize_finite(v) for k, v in obj.items()}
    return obj


def _find_node():
    found = shutil.which("node")
    if found:
        return Path(found)
    fallback = Path(r"C:\Program Files\nodejs\node.exe")
    if fallback.is_file():
        return fallback
    return Path("node")


def _query_npm_version(node_exe, commands):
    attempts = []
    npm_which = shutil.which("npm")
    if npm_which:
        attempts.append([npm_which, "-v"])
    try:
        cli = Path(node_exe).parent / "node_modules" / "npm" / "bin" / "npm-cli.js"
    except Exception:
        cli = None
    if cli is not None and cli.is_file():
        attempts.append([str(node_exe), str(cli), "-v"])
    for cmd in attempts:
        try:
            res = _run_cmd(cmd, timeout=60)
            commands.append(subprocess.list2cmdline([str(x) for x in cmd]))
            if res["returncode"] == 0 and (res["stdout"] or "").strip():
                return res["stdout"].strip().splitlines()[0].strip()
        except Exception:
            continue
    return None


def _esbuild_version():
    pkg = ROOT / "web_demo" / "node_modules" / "esbuild" / "package.json"
    try:
        if pkg.is_file():
            doc = json.loads(pkg.read_text(encoding="utf-8"))
            ver = doc.get("version")
            return str(ver) if ver is not None else None
    except Exception:
        return None
    return None


def verify_checkpoint_web(ref):
    assert CKPT_WEB.is_file(), f"checkpoint missing: {CKPT_WEB}"
    assert CKPT_FROZEN.is_file(), f"frozen checkpoint missing: {CKPT_FROZEN}"
    raw = CKPT_WEB.read_bytes()
    file_sha = _sha256_bytes(raw)
    file_bytes = len(raw)
    assert file_sha == EXPECTED_CKPT_SHA256, (
        f"checkpoint sha mismatch: got {file_sha}, expected {EXPECTED_CKPT_SHA256}"
    )
    assert file_bytes == EXPECTED_CKPT_BYTES, (
        f"checkpoint bytes mismatch: got {file_bytes}, expected {EXPECTED_CKPT_BYTES}"
    )
    frozen_raw = CKPT_FROZEN.read_bytes()
    frozen_sha = _sha256_bytes(frozen_raw)
    assert frozen_sha == EXPECTED_CKPT_SHA256, (
        f"frozen checkpoint sha mismatch: got {frozen_sha}, expected {EXPECTED_CKPT_SHA256}"
    )
    assert raw == frozen_raw, "web_demo checkpoint copy is not byte-identical to frozen source"

    doc = _strict_json_loads(raw.decode("utf-8"))
    assert doc.get("schema_version") == "shadownet_v2.0", (
        f"unexpected schema_version: {doc.get('schema_version')!r}"
    )
    expected_dims = getattr(ref, "EXPECTED_DIMS", EXPECTED_DIMS_LOCAL)
    assert doc.get("dims") == expected_dims, f"unexpected dims: {doc.get('dims')!r}"
    for group in ("gru", "head_rb", "head_ctx", "node_mlp"):
        assert group in doc and isinstance(doc[group], dict), f"missing tensor group {group}"
    embedded = doc.get("sha256_self")
    computed = ref._canonical_weights_sha(doc)
    assert embedded == EXPECTED_SHA256_SELF, (
        f"embedded sha256_self mismatch: got {embedded!r}, expected {EXPECTED_SHA256_SELF}"
    )
    assert computed == EXPECTED_SHA256_SELF, (
        f"recomputed sha256_self mismatch: got {computed}, expected {EXPECTED_SHA256_SELF}"
    )
    assert doc.get("base_policy", {}).get("resid_scale") == 1.0, "base_policy.resid_scale != 1.0"
    assert doc.get("base_policy", {}).get("kind") == "rule_proactive_queue_v1", (
        "unexpected base_policy.kind"
    )
    assert doc.get("action_bounds", {}).get("rb") == [0.0, 0.45], "unexpected action_bounds.rb"

    tensor_shapes = getattr(ref, "EXPECTED_TENSOR_SHAPES", EXPECTED_TENSOR_SHAPES_LOCAL)
    expected_breakdown = getattr(ref, "EXPECTED_PARAM_BREAKDOWN", EXPECTED_PARAM_BREAKDOWN_LOCAL)
    breakdown = {}
    for group, tensors in tensor_shapes.items():
        assert set(doc[group].keys()) == set(tensors.keys()), (
            f"tensor keys mismatch in {group}: {sorted(doc[group].keys())}"
        )
        count = 0
        for name, shape in tensors.items():
            arr = np.asarray(doc[group][name], dtype=np.float64)
            assert arr.shape == shape, (
                f"shape mismatch {group}.{name}: got {arr.shape}, expected {shape}"
            )
            assert np.all(np.isfinite(arr)), f"non-finite weights in {group}.{name}"
            count += int(arr.size)
        breakdown[group] = int(count)
    assert breakdown == expected_breakdown, (
        f"parameter breakdown mismatch: got {breakdown}, expected {expected_breakdown}"
    )
    total = int(sum(breakdown.values()))
    assert total == EXPECTED_ACTOR_PARAM_COUNT, (
        f"actor parameter count mismatch: got {total}, expected {EXPECTED_ACTOR_PARAM_COUNT}"
    )
    return {
        "doc": doc,
        "sha256": file_sha,
        "bytes": int(file_bytes),
        "sha256_self": str(embedded),
        "param_breakdown": breakdown,
        "actor_param_count": total,
        "frozen_sha256": frozen_sha,
        "matches_frozen_source": True,
    }


def build_fixtures_local(ref, checkpoint_sha):
    rng = np.random.default_rng(SEED)
    trajectories = []
    trajectories_by_id = {}

    for n_nodes in NS:
        for condition in CONDITIONS:
            tid = f"N{n_nodes}_Cond{condition}"
            g_seq, x_seq, mask = ref.build_synthetic_features(rng, n_nodes, condition, TICKS)
            steps = []
            for t in range(TICKS):
                steps.append(
                    {
                        "t": int(t),
                        "g": [float(v) for v in g_seq[t]],
                        "x": [[float(v) for v in row] for row in x_seq[t]],
                        "mask": [float(v) for v in mask],
                    }
                )
            traj_entry = {
                "trajectory_id": tid,
                "N": int(n_nodes),
                "condition": condition,
                "b_cap": float(B_CAP_BY_CONDITION[condition]),
                "ticks": int(TICKS),
                "steps": steps,
            }
            trajectories.append(traj_entry)
            trajectories_by_id[tid] = traj_entry

    scenarios = []
    for n_nodes in NS:
        for condition in CONDITIONS:
            tid = f"N{n_nodes}_Cond{condition}"
            for cadence, m_rb, m_node in CADENCE_LIST:
                scenarios.append(
                    {
                        "scenario_id": f"{tid}_{cadence}",
                        "trajectory_id": tid,
                        "N": int(n_nodes),
                        "condition": condition,
                        "cadence": cadence,
                        "m_rb": int(m_rb),
                        "m_node": int(m_node),
                        "trust_region": True,
                        "b_cap": float(B_CAP_BY_CONDITION[condition]),
                    }
                )

    step0_cases = []
    for n_nodes in NS:
        for condition in CONDITIONS:
            tid = f"N{n_nodes}_Cond{condition}"
            first = trajectories_by_id[tid]["steps"][0]
            g = [float(v) for v in first["g"]]
            g[10] = 0.0
            g[14] = 0.0
            step0_cases.append(
                {
                    "case_id": tid,
                    "N": int(n_nodes),
                    "condition": condition,
                    "b_cap": float(B_CAP_BY_CONDITION[condition]),
                    "g": g,
                    "x": [[float(v) for v in row] for row in first["x"]],
                    "mask": [float(v) for v in first["mask"]],
                }
            )

    knockout_checks = [
        {
            "check_id": "ablation_rb_only_N64_CondB_M64",
            "trajectory_id": "N64_CondB",
            "N": 64,
            "condition": "B",
            "mode": "rb_only",
            "m_rb": 64,
            "m_node": 64,
            "trust_region": True,
            "b_cap": 2000.0,
        },
        {
            "check_id": "ablation_node_only_N64_CondB_M64",
            "trajectory_id": "N64_CondB",
            "N": 64,
            "condition": "B",
            "mode": "node_only",
            "m_rb": 64,
            "m_node": 64,
            "trust_region": True,
            "b_cap": 2000.0,
        },
        {
            "check_id": "ablation_trust_region_off_N64_CondB_M64",
            "trajectory_id": "N64_CondB",
            "N": 64,
            "condition": "B",
            "mode": "full",
            "m_rb": 64,
            "m_node": 64,
            "trust_region": False,
            "b_cap": 2000.0,
        },
        {
            "check_id": "contract_trust_region_on_clamp_flags_N64_CondB_M64",
            "trajectory_id": "N64_CondB",
            "N": 64,
            "condition": "B",
            "mode": "full",
            "m_rb": 64,
            "m_node": 64,
            "trust_region": True,
            "b_cap": 2000.0,
        },
    ]

    fixture_doc = {
        "schema": "v2_web_demo_phase1_ts_parity_fixtures_v1",
        "checkpoint_sha256": str(checkpoint_sha),
        "seed": int(SEED),
        "Ns": [int(n) for n in NS],
        "conditions": list(CONDITIONS),
        "ticks": int(TICKS),
        "cadences": copy.deepcopy(CADENCES_JSON),
        "trajectories": trajectories,
        "scenarios": scenarios,
        "step0_zero_head": step0_cases,
        "knockout_checks": knockout_checks,
    }
    assert len(trajectories) == 8, f"expected 8 trajectories, got {len(trajectories)}"
    assert len(scenarios) == 16, f"expected 16 scenarios, got {len(scenarios)}"
    assert len(step0_cases) == 8, f"expected 8 step0 cases, got {len(step0_cases)}"
    assert len(knockout_checks) == 4, f"expected 4 knockout checks, got {len(knockout_checks)}"
    json.dumps(fixture_doc, allow_nan=False)
    return fixture_doc


def _policy_step_local(policy, g, x, mask, h, n_nodes):
    out = policy(
        np.asarray(g, dtype=np.float64).reshape(1, 18),
        np.asarray(x, dtype=np.float64).reshape(1, n_nodes, 10),
        np.asarray(mask, dtype=np.float64).reshape(1, n_nodes),
        np.asarray(h, dtype=np.float64).reshape(1, 32),
    )
    assert out.get("rb_base") is not None, "policy did not return rb_base"
    mu = float(np.asarray(out["mu_rb"], dtype=np.float64).reshape(-1)[0])
    rb_base = float(np.asarray(out["rb_base"], dtype=np.float64).reshape(-1)[0])
    dn_raw = np.asarray(out["delta_n"], dtype=np.float64).reshape(n_nodes)
    db_raw = np.asarray(out["delta_b"], dtype=np.float64).reshape(n_nodes)
    h_next = np.asarray(out["h"], dtype=np.float64).reshape(1, 32)
    vals = np.concatenate(
        [np.asarray([mu, rb_base], dtype=np.float64), dn_raw.reshape(-1), db_raw.reshape(-1), h_next.reshape(-1)]
    )
    assert np.all(np.isfinite(vals)), "non-finite policy output"
    return mu, rb_base, dn_raw, db_raw, h_next


def python_rollout(policy, traj_steps, n, b_cap, m_rb, m_node, trust_region_on=True):
    assert len(traj_steps) == TICKS, f"expected {TICKS} trajectory steps, got {len(traj_steps)}"
    h = np.zeros((1, 32), dtype=np.float64)
    held_rb_offset = 0.0
    held_dn = np.zeros((1, n), dtype=np.float64)
    held_db = np.zeros((1, n), dtype=np.float64)
    counts = {"dec_rb": 0, "hold_rb": 0, "dec_node": 0, "hold_node": 0}
    records = []
    for t in range(TICKS):
        step = traj_steps[t]
        assert int(step["t"]) == t, f"step index mismatch at {t}: {step.get('t')!r}"
        g = np.asarray(step["g"], dtype=np.float64).reshape(1, 18)
        x = np.asarray(step["x"], dtype=np.float64).reshape(1, n, 10)
        mask = np.asarray(step["mask"], dtype=np.float64).reshape(1, n)
        assert np.all(np.isfinite(g)) and np.all(np.isfinite(x)) and np.all(np.isfinite(mask))

        mu_rb, rb_base, dn_raw, db_raw, h_next = _policy_step_local(policy, g, x, mask, h, n)
        delta_rb = float(np.clip(rb_base + mu_rb, 0.0, 0.45) - 0.20)

        if trust_region_on and b_cap > 0.0:
            low = 0.65 * rb_base
            high = min(0.45, rb_base + 0.10)
        else:
            low = 0.0
            high = 0.45

        is_dec_rb = (t % m_rb == 0)
        if is_dec_rb:
            candidate = rb_base + mu_rb
            held_rb_offset = float(np.clip(candidate, low, high) - rb_base)
            counts["dec_rb"] += 1
        else:
            candidate = rb_base + held_rb_offset
            counts["hold_rb"] += 1
        was_clamped_low = bool(candidate < low)
        was_clamped_high = bool(candidate > high)
        rb_eff = float(np.clip(rb_base + held_rb_offset, low, high))
        delta_rb_exec = float(np.clip(rb_eff - 0.20, -0.20, 0.65))

        is_dec_node = (t % m_node == 0)
        if is_dec_node:
            held_dn = np.clip(dn_raw, -2.0, 2.0).reshape(1, n)
            held_db = np.clip(db_raw, -2.0, 2.0).reshape(1, n)
            counts["dec_node"] += 1
        else:
            counts["hold_node"] += 1
        dn_exec = np.clip(held_dn, -2.0, 2.0).reshape(n)
        db_exec = np.clip(held_db, -2.0, 2.0).reshape(n)

        records.append(
            {
                "t": int(t),
                "mu_rb": float(mu_rb),
                "rb_base": float(rb_base),
                "delta_rb": float(delta_rb),
                "rb_eff": float(rb_eff),
                "delta_rb_exec": float(delta_rb_exec),
                "delta_n_raw": [float(v) for v in dn_raw.reshape(n)],
                "delta_b_raw": [float(v) for v in db_raw.reshape(n)],
                "delta_n": [float(v) for v in dn_exec],
                "delta_b": [float(v) for v in db_exec],
                "h_next": [float(v) for v in h_next.reshape(32)],
                "trust_low": float(low),
                "trust_high": float(high),
                "was_clamped_low": bool(was_clamped_low),
                "was_clamped_high": bool(was_clamped_high),
                "is_decision_tick_rb": bool(is_dec_rb),
                "is_decision_tick_node": bool(is_dec_node),
                "ticks_until_next_rb_decision": int(m_rb - (t % m_rb)),
                "h_l2_norm": float(np.sqrt(np.sum(h_next * h_next))),
            }
        )
        h = h_next
    return records, counts


def _make_policy_variant(ref, policy_full, base_doc, zero_rb_head, zero_node_head):
    doc = copy.deepcopy(base_doc)
    if zero_rb_head:
        doc["head_rb"]["W"] = np.zeros_like(
            np.asarray(doc["head_rb"]["W"], dtype=np.float64), dtype=np.float64
        ).tolist()
        doc["head_rb"]["b"] = np.zeros_like(
            np.asarray(doc["head_rb"]["b"], dtype=np.float64), dtype=np.float64
        ).tolist()
    if zero_node_head:
        doc["node_mlp"]["W2"] = np.zeros_like(
            np.asarray(doc["node_mlp"]["W2"], dtype=np.float64), dtype=np.float64
        ).tolist()
        doc["node_mlp"]["b2"] = np.zeros_like(
            np.asarray(doc["node_mlp"]["b2"], dtype=np.float64), dtype=np.float64
        ).tolist()
    doc["sha256_self"] = ref._canonical_weights_sha(doc)
    return type(policy_full)(type(policy_full.ref)(doc))


def _traj_by_id(fixture_doc):
    out = {}
    trajs = fixture_doc.get("trajectories")
    if isinstance(trajs, list):
        for entry in trajs:
            out[str(entry["trajectory_id"])] = entry
    elif isinstance(trajs, dict):
        for key, entry in trajs.items():
            out[str(entry.get("trajectory_id", key))] = entry
    return out


def _compare_ten_fields(ts_steps, exp_records, label, defects):
    field_max = {field: 0.0 for field in OUTPUT_FIELDS}
    scalar_count = 0
    structure_ok = True
    if not isinstance(ts_steps, list):
        defects.append(f"{label}: TS steps is not a list (type={type(ts_steps).__name__})")
        return field_max, 0, False
    if len(ts_steps) != len(exp_records):
        defects.append(f"{label}: step count mismatch ts={len(ts_steps)} expected={len(exp_records)}")
        structure_ok = False
    t_mismatches = 0
    len_seen = set()
    nonfinite_seen = set()
    n_iter = min(len(ts_steps), len(exp_records))
    for idx in range(n_iter):
        ts = ts_steps[idx]
        exp = exp_records[idx]
        if not isinstance(ts, dict):
            defects.append(f"{label}: step {idx} is not an object")
            structure_ok = False
            continue
        tval = ts.get("t", idx)
        try:
            if int(tval) != idx:
                t_mismatches += 1
        except Exception:
            t_mismatches += 1
        for field in SCALAR_OUTPUT_FIELDS:
            scalar_count += 1
            tsv = ts.get(field)
            if isinstance(tsv, bool) or not isinstance(tsv, (int, float)):
                if field not in len_seen:
                    defects.append(f"{label}: step {idx} field {field} missing/non-numeric: {tsv!r}")
                    len_seen.add(field)
                field_max[field] = max(field_max[field], 1.0)
                structure_ok = False
                continue
            tv = float(tsv)
            ev = float(exp[field])
            if not (math.isfinite(tv) and math.isfinite(ev)):
                if field not in nonfinite_seen:
                    defects.append(f"{label}: step {idx} field {field} non-finite ts={tv!r}")
                    nonfinite_seen.add(field)
                field_max[field] = max(field_max[field], 1.0)
                continue
            field_max[field] = max(field_max[field], abs(tv - ev))
        for field in DELTA_ARRAY_FIELDS + ("h_next",):
            ev_list = exp[field]
            scalar_count += len(ev_list)
            tsv = ts.get(field)
            if not isinstance(tsv, (list, tuple)):
                if field not in len_seen:
                    defects.append(f"{label}: step {idx} field {field} missing/non-array")
                    len_seen.add(field)
                field_max[field] = max(field_max[field], 1.0)
                structure_ok = False
                continue
            if len(tsv) != len(ev_list):
                if field not in len_seen:
                    defects.append(
                        f"{label}: step {idx} field {field} length mismatch ts={len(tsv)} expected={len(ev_list)}"
                    )
                    len_seen.add(field)
                field_max[field] = max(field_max[field], 1.0)
                structure_ok = False
                continue
            tv_arr = np.asarray(tsv, dtype=np.float64)
            ev_arr = np.asarray(ev_list, dtype=np.float64)
            if not (np.all(np.isfinite(tv_arr)) and np.all(np.isfinite(ev_arr))):
                if field not in nonfinite_seen:
                    defects.append(f"{label}: step {idx} field {field} contains non-finite values")
                    nonfinite_seen.add(field)
                field_max[field] = max(field_max[field], 1.0)
                continue
            diff = float(np.max(np.abs(tv_arr - ev_arr))) if ev_arr.size else 0.0
            field_max[field] = max(field_max[field], diff)
    if t_mismatches:
        defects.append(f"{label}: {t_mismatches} step(s) with mismatched t index")
        structure_ok = False
    # Un-compared expected scalars (length mismatch) are deliberately not
    # counted; scalar totals therefore only reach the success constants when
    # every step/field was actually compared.
    clean_max = {field: _fin(field_max[field]) if field_max[field] < 1e307 else 1.0 for field in OUTPUT_FIELDS}
    return clean_max, int(scalar_count), bool(structure_ok)


def _expected_decision_counts(m_rb, m_node):
    dec_rb = sum(1 for t in range(TICKS) if t % m_rb == 0)
    dec_node = sum(1 for t in range(TICKS) if t % m_node == 0)
    return {
        "dec_rb": dec_rb,
        "hold_rb": TICKS - dec_rb,
        "dec_node": dec_node,
        "hold_node": TICKS - dec_node,
    }


def compare_scenarios(policy_full, fixture_doc, ts_out, defects):
    traj_map = _traj_by_id(fixture_doc)
    fixture_scenarios = fixture_doc["scenarios"]
    expected_ids = [str(sc["scenario_id"]) for sc in fixture_scenarios]
    ts_scenarios = ts_out.get("scenarios") if isinstance(ts_out, dict) else None
    if not isinstance(ts_scenarios, dict):
        defects.append("TS output scenarios missing or not an object map")
        ts_scenarios = {}
    keys_ok = set(ts_scenarios.keys()) == set(expected_ids) and len(ts_scenarios) == 16
    if not keys_ok:
        defects.append(
            "TS scenario keys mismatch: "
            f"missing={sorted(set(expected_ids) - set(ts_scenarios.keys()))}, "
            f"extra={sorted(set(ts_scenarios.keys()) - set(expected_ids))}"
        )

    overall_by_field = {field: 0.0 for field in OUTPUT_FIELDS}
    scenario_records = []
    scalar_total = 0
    scalar_by_n = {n: 0 for n in NS}
    field_max_by_n = {n: {field: 0.0 for field in OUTPUT_FIELDS} for n in NS}
    ids_by_n = {n: [] for n in NS}
    pass_by_n = {n: True for n in NS}

    for sc in fixture_scenarios:
        sid = str(sc["scenario_id"])
        n_nodes = int(sc["N"])
        condition = str(sc["condition"])
        cadence = str(sc["cadence"])
        m_rb = int(sc["m_rb"])
        m_node = int(sc["m_node"])
        b_cap = float(sc["b_cap"])
        ids_by_n[n_nodes].append(sid)
        entry = ts_scenarios.get(sid)
        if entry is None:
            defects.append(f"scenario {sid}: missing from TS output")
            field_max = {field: 1.0 for field in OUTPUT_FIELDS}
            scenario_records.append(
                {
                    "scenario_id": sid,
                    "N": n_nodes,
                    "condition": condition,
                    "cadence": cadence,
                    "m_rb": m_rb,
                    "m_node": m_node,
                    "ticks": 0,
                    "max_abs_diff_by_field": field_max,
                    "max_abs_diff_required": 1.0,
                    "pass": False,
                }
            )
            pass_by_n[n_nodes] = False
            continue
        try:
            traj = traj_map[str(sc["trajectory_id"])]
            expected, counts = python_rollout(policy_full, traj["steps"], n_nodes, b_cap, m_rb, m_node, True)
            exp_counts = _expected_decision_counts(m_rb, m_node)
            counts_ok = counts == exp_counts
            if not counts_ok:
                defects.append(f"scenario {sid}: cadence counts {counts} != expected {exp_counts}")
            cond_a_ok = True
            if condition == "A":
                ts_rb_ok = all(
                    isinstance(s, dict) and float(s.get("rb_base", 1.0)) == 0.0 for s in entry.get("steps", [])
                )
                exp_rb_ok = all(rec["rb_base"] == 0.0 for rec in expected)
                cond_a_ok = bool(ts_rb_ok and exp_rb_ok)
                if not cond_a_ok:
                    defects.append(f"scenario {sid}: CondA rb_base must be exactly 0.0 (ts_ok={ts_rb_ok}, exp_ok={exp_rb_ok})")
            ts_steps = entry.get("steps") if isinstance(entry, dict) else None
            field_max, scalar_count, struct_ok = _compare_ten_fields(ts_steps or [], expected, sid, defects)
            ticks_ok = isinstance(ts_steps, list) and len(ts_steps) == TICKS
            if isinstance(entry, dict) and entry.get("ticks") is not None and int(entry.get("ticks")) != TICKS:
                defects.append(f"scenario {sid}: TS ticks field {entry.get('ticks')!r} != {TICKS}")
                ticks_ok = False
            max_required = max(field_max[f] for f in REQUIRED_GATE_FIELDS)
            scen_pass = bool(
                struct_ok and counts_ok and cond_a_ok and ticks_ok and all(field_max[f] < PARITY_TOL for f in OUTPUT_FIELDS)
            )
        except Exception as exc:
            defects.append(f"scenario {sid}: recheck error {type(exc).__name__}: {exc}")
            field_max = {field: 1.0 for field in OUTPUT_FIELDS}
            scalar_count = 0
            max_required = 1.0
            scen_pass = False
        scalar_total += int(scalar_count)
        scalar_by_n[n_nodes] += int(scalar_count)
        for field in OUTPUT_FIELDS:
            overall_by_field[field] = max(overall_by_field[field], float(field_max[field]))
            field_max_by_n[n_nodes][field] = max(field_max_by_n[n_nodes][field], float(field_max[field]))
        if not scen_pass:
            pass_by_n[n_nodes] = False
        scenario_records.append(
            {
                "scenario_id": sid,
                "N": n_nodes,
                "condition": condition,
                "cadence": cadence,
                "m_rb": m_rb,
                "m_node": m_node,
                "ticks": int(TICKS),
                "max_abs_diff_by_field": {f: float(field_max[f]) for f in OUTPUT_FIELDS},
                "max_abs_diff_required": float(max_required),
                "pass": bool(scen_pass),
            }
        )

    by_n = {}
    for n_nodes in NS:
        max_req_n = max(field_max_by_n[n_nodes][f] for f in REQUIRED_GATE_FIELDS)
        pass_n = bool(
            pass_by_n[n_nodes]
            and len(ids_by_n[n_nodes]) == 4
            and scalar_by_n[n_nodes] == EXPECTED_SCENARIO_SCALARS_BY_N[n_nodes]
            and all(field_max_by_n[n_nodes][f] < PARITY_TOL for f in OUTPUT_FIELDS)
        )
        by_n[str(n_nodes)] = {
            "max_abs_diff_by_field": {f: float(field_max_by_n[n_nodes][f]) for f in OUTPUT_FIELDS},
            "max_abs_diff_required": float(max_req_n),
            "scalar_values_checked": int(scalar_by_n[n_nodes]),
            "scenarios": list(ids_by_n[n_nodes]),
            "pass": bool(pass_n),
        }

    all_below = bool(
        keys_ok
        and len(scenario_records) == 16
        and all(rec["pass"] for rec in scenario_records)
        and all(overall_by_field[field] < PARITY_TOL for field in OUTPUT_FIELDS)
        and all(v["pass"] for v in by_n.values())
        and scalar_total == EXPECTED_SCENARIO_SCALARS_TOTAL
    )
    return {
        "keys_ok": bool(keys_ok),
        "overall_by_field": {f: float(overall_by_field[f]) for f in OUTPUT_FIELDS},
        "max_required_overall": float(max(overall_by_field[f] for f in REQUIRED_GATE_FIELDS)),
        "by_N": by_n,
        "scenario_records": scenario_records,
        "scalar_total": int(scalar_total),
        "all_below": bool(all_below),
    }


def compare_step0(ref, zero_policy, fixture_doc, ts_out, defects):
    fixture_cases = fixture_doc["step0_zero_head"]
    expected_ids = [str(c["case_id"]) for c in fixture_cases]
    ts_cases = ts_out.get("step0_zero_head") if isinstance(ts_out, dict) else None
    if not isinstance(ts_cases, dict):
        defects.append("TS output step0_zero_head missing or not an object map")
        ts_cases = {}
    keys_ok = set(ts_cases.keys()) == set(expected_ids) and len(ts_cases) == 8
    if not keys_ok:
        defects.append(
            "TS step0 keys mismatch: "
            f"missing={sorted(set(expected_ids) - set(ts_cases.keys()))}, "
            f"extra={sorted(set(ts_cases.keys()) - set(expected_ids))}"
        )

    details = []
    overall_actions = 0.0
    overall_h = 0.0
    scalar_total = 0
    for case in fixture_cases:
        cid = str(case["case_id"])
        n_nodes = int(case["N"])
        condition = str(case["condition"])
        entry = ts_cases.get(cid)
        if entry is None:
            defects.append(f"step0 case {cid}: missing from TS output")
            details.append(
                {
                    "case_id": cid,
                    "N": n_nodes,
                    "condition": condition,
                    "max_abs_diff_actions": 1.0,
                    "max_abs_diff_h_next": 1.0,
                    "n_scalar_values_checked": 0,
                    "pass": False,
                }
            )
            overall_actions = max(overall_actions, 1.0)
            overall_h = max(overall_h, 1.0)
            continue
        try:
            expected = ref.compute_step0_zero_head(
                zero_policy,
                np.asarray(case["g"], dtype=np.float64),
                np.asarray(case["x"], dtype=np.float64),
                np.asarray(case["mask"], dtype=np.float64),
                float(case["b_cap"]),
                n_nodes,
            )
            action_diffs = []
            struct_ok = True
            for field in ("rb_base", "rb_eff", "delta_rb", "delta_rb_exec"):
                tsv = entry.get(field)
                if isinstance(tsv, bool) or not isinstance(tsv, (int, float)) or not math.isfinite(float(tsv)):
                    defects.append(f"step0 case {cid}: field {field} missing/non-finite: {tsv!r}")
                    action_diffs.append(1.0)
                    struct_ok = False
                else:
                    action_diffs.append(abs(float(tsv) - float(expected[field])))
            for field in ("delta_n", "delta_b"):
                tsv = entry.get(field)
                ev = np.asarray(expected[field], dtype=np.float64)
                if not isinstance(tsv, (list, tuple)) or len(tsv) != int(ev.size):
                    defects.append(f"step0 case {cid}: field {field} length/non-array mismatch")
                    action_diffs.append(1.0)
                    struct_ok = False
                else:
                    tv = np.asarray(tsv, dtype=np.float64)
                    if not np.all(np.isfinite(tv)):
                        defects.append(f"step0 case {cid}: field {field} contains non-finite values")
                        action_diffs.append(1.0)
                        struct_ok = False
                    else:
                        action_diffs.append(float(np.max(np.abs(tv - ev))) if ev.size else 0.0)
            max_actions = float(max(action_diffs)) if action_diffs else 0.0

            tsv_h = entry.get("h_next")
            ev_h = np.asarray(expected["h_next"], dtype=np.float64)
            if not isinstance(tsv_h, (list, tuple)) or len(tsv_h) != 32:
                defects.append(f"step0 case {cid}: h_next length/non-array mismatch")
                h_diff = 1.0
                struct_ok = False
            else:
                tv_h = np.asarray(tsv_h, dtype=np.float64)
                if not np.all(np.isfinite(tv_h)):
                    defects.append(f"step0 case {cid}: h_next contains non-finite values")
                    h_diff = 1.0
                    struct_ok = False
                else:
                    h_diff = float(np.max(np.abs(tv_h - ev_h)))
            case_scalars = 36 + 2 * n_nodes
            case_pass = bool(struct_ok and max_actions == 0.0 and h_diff < PARITY_TOL)
        except Exception as exc:
            defects.append(f"step0 case {cid}: recheck error {type(exc).__name__}: {exc}")
            max_actions = 1.0
            h_diff = 1.0
            case_scalars = 0
            case_pass = False
        scalar_total += int(case_scalars)
        overall_actions = max(overall_actions, float(max_actions))
        overall_h = max(overall_h, float(h_diff))
        details.append(
            {
                "case_id": cid,
                "N": n_nodes,
                "condition": condition,
                "max_abs_diff_actions": _fin(max_actions),
                "max_abs_diff_h_next": _fin(h_diff),
                "n_scalar_values_checked": int(case_scalars),
                "pass": bool(case_pass),
            }
        )

    overall_pass = bool(
        keys_ok
        and len(details) == 8
        and all(d["pass"] for d in details)
        and overall_actions == 0.0
        and overall_h < PARITY_TOL
        and scalar_total == EXPECTED_STEP0_SCALARS_TOTAL
    )
    return {
        "keys_ok": bool(keys_ok),
        "pass": bool(overall_pass),
        "details": details,
        "max_actions": float(overall_actions),
        "max_h": float(overall_h),
        "scalar_total": int(scalar_total),
    }


def _knockout_kind(check):
    cid = str(check.get("check_id", ""))
    mode = str(check.get("mode", "full"))
    trust = bool(check.get("trust_region", True))
    if cid == "contract_trust_region_on_clamp_flags_N64_CondB_M64" or (mode == "full" and trust):
        return "contract"
    if mode == "rb_only":
        return "rb_only"
    if mode == "node_only":
        return "node_only"
    if mode == "full" and not trust:
        return "trust_off"
    return "full"


def _empty_knockout_extra(kind):
    if kind == "rb_only":
        return {
            "delta_n_raw_all_zero_exact": False,
            "delta_b_raw_all_zero_exact": False,
            "delta_n_all_zero_exact": False,
            "delta_b_all_zero_exact": False,
            "arrays_all_zero_exact": False,
        }
    if kind == "node_only":
        return {"mu_rb_all_zero_exact": False}
    if kind == "trust_off":
        return {
            "trust_low_all_zero_exact": False,
            "trust_high_all_045_exact": False,
            "trust_bounds_all_exact": False,
        }
    if kind == "contract":
        return {
            "trust_bound_max_abs_diff": 1.0,
            "trust_bounds_match": False,
            "clamp_flag_mismatch_count": -1,
            "clamp_low_count": 0,
            "clamp_high_count": 0,
            "total_clamp_event_count": 0,
            "decision_tick_mismatch_count": -1,
            "ticks_until_next_rb_decision_mismatch_count": -1,
            "h_l2_max_abs_diff_vs_expected": 1.0,
            "h_l2_max_abs_diff_vs_ts_h_next": 1.0,
            "at_least_one_clamp_event": False,
            "contract_pass": False,
        }
    return {}


def compare_knockout(policies, fixture_doc, ts_out, defects):
    traj_map = _traj_by_id(fixture_doc)
    fixture_checks = fixture_doc["knockout_checks"]
    expected_ids = [str(c["check_id"]) for c in fixture_checks]
    ts_checks = ts_out.get("knockout_checks") if isinstance(ts_out, dict) else None
    if not isinstance(ts_checks, dict):
        defects.append("TS output knockout_checks missing or not an object map")
        ts_checks = {}
    keys_ok = set(ts_checks.keys()) == set(expected_ids) and len(ts_checks) == 4
    if not keys_ok:
        defects.append(
            "TS knockout keys mismatch: "
            f"missing={sorted(set(expected_ids) - set(ts_checks.keys()))}, "
            f"extra={sorted(set(ts_checks.keys()) - set(expected_ids))}"
        )

    check_records = []
    scalar_total = 0
    contract_pass_overall = False
    for check in fixture_checks:
        cid = str(check["check_id"])
        kind = _knockout_kind(check)
        mode = str(check["mode"])
        trust_on = bool(check["trust_region"])
        n_nodes = int(check["N"])
        entry = ts_checks.get(cid)
        if entry is None:
            defects.append(f"knockout check {cid}: missing from TS output")
            check_records.append(
                {
                    "check_id": cid,
                    "mode": mode,
                    "trust_region": trust_on,
                    "N": n_nodes,
                    "ticks": 0,
                    "max_abs_diff_by_field": {f: 1.0 for f in OUTPUT_FIELDS},
                    "max_abs_diff_required": 1.0,
                    "scalar_values_checked": 0,
                    "pass": False,
                    "extra_contract": _empty_knockout_extra(kind),
                }
            )
            continue
        try:
            if kind == "rb_only":
                policy = policies["node_zero"]
            elif kind == "node_only":
                policy = policies["rb_zero"]
            else:
                policy = policies["full"]
            traj = traj_map[str(check["trajectory_id"])]
            expected, _counts = python_rollout(
                policy,
                traj["steps"],
                n_nodes,
                float(check["b_cap"]),
                int(check["m_rb"]),
                int(check["m_node"]),
                trust_on,
            )
            ts_steps = entry.get("steps") if isinstance(entry, dict) else None
            field_max, scalar_count, struct_ok = _compare_ten_fields(ts_steps or [], expected, cid, defects)
            max_required = max(field_max[f] for f in REQUIRED_GATE_FIELDS)
            numeric_ok = bool(struct_ok and all(field_max[f] < PARITY_TOL for f in OUTPUT_FIELDS))

            extra = {}
            extra_ok = False
            if kind == "rb_only":
                def _all_zero(field_name):
                    return all(
                        isinstance(s, dict)
                        and isinstance(s.get(field_name), (list, tuple))
                        and all(float(v) == 0.0 for v in s[field_name])
                        for s in (ts_steps or [])
                    ) and len(ts_steps or []) == TICKS

                flags = {
                    "delta_n_raw_all_zero_exact": bool(_all_zero("delta_n_raw")),
                    "delta_b_raw_all_zero_exact": bool(_all_zero("delta_b_raw")),
                    "delta_n_all_zero_exact": bool(_all_zero("delta_n")),
                    "delta_b_all_zero_exact": bool(_all_zero("delta_b")),
                }
                flags["arrays_all_zero_exact"] = bool(all(flags.values()))
                extra = flags
                extra_ok = bool(flags["arrays_all_zero_exact"])
                if not extra_ok:
                    defects.append(f"knockout {cid}: rb_only delta arrays must be exactly 0.0: {flags}")
            elif kind == "node_only":
                mu_ok = (
                    len(ts_steps or []) == TICKS
                    and all(isinstance(s, dict) and float(s.get("mu_rb", 1.0)) == 0.0 for s in (ts_steps or []))
                )
                extra = {"mu_rb_all_zero_exact": bool(mu_ok)}
                extra_ok = bool(mu_ok)
                if not extra_ok:
                    defects.append(f"knockout {cid}: node_only mu_rb must be exactly 0.0 on all ticks")
            elif kind == "trust_off":
                low_ok = len(ts_steps or []) == TICKS and all(
                    isinstance(s, dict) and float(s.get("trust_low", 1.0)) == 0.0 for s in (ts_steps or [])
                )
                high_ok = len(ts_steps or []) == TICKS and all(
                    isinstance(s, dict) and float(s.get("trust_high", -1.0)) == 0.45 for s in (ts_steps or [])
                )
                extra = {
                    "trust_low_all_zero_exact": bool(low_ok),
                    "trust_high_all_045_exact": bool(high_ok),
                    "trust_bounds_all_exact": bool(low_ok and high_ok),
                }
                extra_ok = bool(low_ok and high_ok)
                if not extra_ok:
                    defects.append(f"knockout {cid}: trust-off bounds must be exactly 0.0/0.45: {extra}")
            elif kind == "contract":
                trust_diff_max = 0.0
                clamp_mismatch = 0
                decision_mismatch = 0
                ticks_until_mismatch = 0
                hl2_diff_exp = 0.0
                hl2_diff_ts = 0.0
                clamp_low_count = 0
                clamp_high_count = 0
                diag_struct_ok = isinstance(ts_steps, list) and len(ts_steps) == TICKS
                if diag_struct_ok:
                    for idx in range(TICKS):
                        ts = ts_steps[idx]
                        exp = expected[idx]
                        if not isinstance(ts, dict):
                            diag_struct_ok = False
                            continue
                        trust_diff_max = max(
                            trust_diff_max,
                            abs(float(ts.get("trust_low", float("nan"))) - float(exp["trust_low"])),
                            abs(float(ts.get("trust_high", float("nan"))) - float(exp["trust_high"])),
                        )
                        if bool(ts.get("was_clamped_low")) != bool(exp["was_clamped_low"]):
                            clamp_mismatch += 1
                        if bool(ts.get("was_clamped_high")) != bool(exp["was_clamped_high"]):
                            clamp_mismatch += 1
                        if bool(ts.get("was_clamped_low")):
                            clamp_low_count += 1
                        if bool(ts.get("was_clamped_high")):
                            clamp_high_count += 1
                        if bool(ts.get("is_decision_tick_rb")) != bool(exp["is_decision_tick_rb"]):
                            decision_mismatch += 1
                        if bool(ts.get("is_decision_tick_node")) != bool(exp["is_decision_tick_node"]):
                            decision_mismatch += 1
                        if int(ts.get("ticks_until_next_rb_decision", -1)) != int(exp["ticks_until_next_rb_decision"]):
                            ticks_until_mismatch += 1
                        hl2_diff_exp = max(
                            hl2_diff_exp,
                            abs(float(ts.get("h_l2_norm", float("nan"))) - float(exp["h_l2_norm"])),
                        )
                        ts_h = ts.get("h_next") or []
                        recomputed = math.sqrt(sum(float(v) * float(v) for v in ts_h)) if len(ts_h) == 32 else float("nan")
                        hl2_diff_ts = max(
                            hl2_diff_ts,
                            abs(float(ts.get("h_l2_norm", float("nan"))) - float(recomputed)),
                        )
                trust_match = bool(diag_struct_ok and (trust_diff_max == 0.0 or trust_diff_max < 1e-15))
                total_clamps = int(clamp_low_count + clamp_high_count)
                at_least_one = bool(total_clamps > 0)
                contract_ok = bool(
                    diag_struct_ok
                    and numeric_ok
                    and trust_match
                    and clamp_mismatch == 0
                    and decision_mismatch == 0
                    and ticks_until_mismatch == 0
                    and hl2_diff_exp < 1e-12
                    and hl2_diff_ts < 1e-12
                    and at_least_one
                )
                extra = {
                    "trust_bound_max_abs_diff": _fin(trust_diff_max),
                    "trust_bounds_match": bool(trust_match),
                    "clamp_flag_mismatch_count": int(clamp_mismatch),
                    "clamp_low_count": int(clamp_low_count),
                    "clamp_high_count": int(clamp_high_count),
                    "total_clamp_event_count": int(total_clamps),
                    "decision_tick_mismatch_count": int(decision_mismatch),
                    "ticks_until_next_rb_decision_mismatch_count": int(ticks_until_mismatch),
                    "h_l2_max_abs_diff_vs_expected": _fin(hl2_diff_exp),
                    "h_l2_max_abs_diff_vs_ts_h_next": _fin(hl2_diff_ts),
                    "at_least_one_clamp_event": bool(at_least_one),
                    "contract_pass": bool(contract_ok),
                }
                extra_ok = bool(contract_ok)
                if not contract_ok:
                    defects.append(
                        f"knockout {cid}: clamp/contract diagnostics failed trust_match={trust_match} "
                        f"clamp_mismatch={clamp_mismatch} decision_mismatch={decision_mismatch} "
                        f"ticks_until_mismatch={ticks_until_mismatch} hl2_exp={hl2_diff_exp:.3e} "
                        f"hl2_ts={hl2_diff_ts:.3e} total_clamps={total_clamps}"
                    )
                contract_pass_overall = bool(contract_ok)
            else:
                extra = {}
                extra_ok = True

            check_pass = bool(numeric_ok and extra_ok)
            if kind == "contract":
                check_pass = bool(check_pass and extra.get("contract_pass") is True)
        except Exception as exc:
            defects.append(f"knockout check {cid}: recheck error {type(exc).__name__}: {exc}")
            field_max = {f: 1.0 for f in OUTPUT_FIELDS}
            scalar_count = 0
            max_required = 1.0
            extra = _empty_knockout_extra(kind)
            check_pass = False
        scalar_total += int(scalar_count)
        check_records.append(
            {
                "check_id": cid,
                "mode": mode,
                "trust_region": trust_on,
                "N": n_nodes,
                "ticks": int(TICKS),
                "max_abs_diff_by_field": {f: float(field_max[f]) for f in OUTPUT_FIELDS},
                "max_abs_diff_required": float(max_required),
                "scalar_values_checked": int(scalar_count),
                "pass": bool(check_pass),
                "extra_contract": extra,
            }
        )

    overall_pass = bool(keys_ok and len(check_records) == 4 and all(r["pass"] for r in check_records))
    return {
        "keys_ok": bool(keys_ok),
        "pass": bool(overall_pass),
        "checks": check_records,
        "scalar_total": int(scalar_total),
        "clamp_contract_pass": bool(contract_pass_overall),
    }


def validate_latency(ts_out, defects):
    latency_obj = ts_out.get("latency") if isinstance(ts_out, dict) else None
    if not isinstance(latency_obj, dict):
        defects.append("TS output latency missing or not an object")
        return "", {}, False
    method_note = latency_obj.get("method_note")
    if not isinstance(method_note, str) or not method_note:
        defects.append("TS latency method_note missing/empty")
        method_note = str(method_note or "")
    bench = latency_obj.get("benchmark")
    if not isinstance(bench, dict):
        defects.append("TS latency benchmark missing or not an object")
        return method_note, {}, False
    valid = True
    if set(bench.keys()) != {str(n) for n in NS}:
        defects.append(f"latency benchmark keys mismatch: got {sorted(bench.keys())}, expected {[str(n) for n in NS]}")
        valid = False
    for n_nodes in NS:
        key = str(n_nodes)
        stats = bench.get(key)
        if not isinstance(stats, dict):
            defects.append(f"latency[{key}] missing or not an object")
            valid = False
            continue

        def _num(field_name):
            val = stats.get(field_name)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                defects.append(f"latency[{key}].{field_name} missing/non-numeric: {val!r}")
                return None
            return float(val)

        n_val = _num("N")
        warmup = _num("warmup_iters")
        timed = _num("timed_iters")
        mean = _num("mean_ms")
        mn = _num("min_ms")
        p50 = _num("p50_ms")
        p95 = _num("p95_ms")
        p99 = _num("p99_ms")
        mx = _num("max_ms")
        amort_ms = _num("amortized_per64_ms")
        amort_us = _num("amortized_per64_us")
        sink = _num("sink")
        if None in (n_val, warmup, timed, mean, mn, p50, p95, p99, mx, amort_ms, amort_us, sink):
            valid = False
            continue
        if int(n_val) != n_nodes:
            defects.append(f"latency[{key}].N={n_val} != {n_nodes}")
            valid = False
        if int(warmup) != 5000 or warmup != 5000.0:
            defects.append(f"latency[{key}].warmup_iters={warmup} != 5000")
            valid = False
        if int(timed) != 10000 or timed != 10000.0:
            defects.append(f"latency[{key}].timed_iters={timed} != 10000")
            valid = False
        positive = {"mean_ms": mean, "min_ms": mn, "p50_ms": p50, "p95_ms": p95, "p99_ms": p99,
                    "max_ms": mx, "amortized_per64_ms": amort_ms, "amortized_per64_us": amort_us}
        for fname, val in positive.items():
            if not (math.isfinite(val) and val > 0.0):
                defects.append(f"latency[{key}].{fname} must be positive finite, got {val!r}")
                valid = False
        if not math.isfinite(sink):
            defects.append(f"latency[{key}].sink must be finite, got {sink!r}")
            valid = False
        if not (mn <= p50 <= p95 <= p99 <= mx):
            defects.append(
                f"latency[{key}] ordering violated min={mn} p50={p50} p95={p95} p99={p99} max={mx}"
            )
            valid = False
        if not (mn <= mean <= mx):
            defects.append(f"latency[{key}] mean {mean} outside [min={mn}, max={mx}]")
            valid = False
        if abs(amort_ms - (mean / 64.0)) >= 1e-12:
            defects.append(
                f"latency[{key}].amortized_per64_ms={amort_ms!r} != mean/64={mean / 64.0!r}"
            )
            valid = False
        if abs(amort_us - (amort_ms * 1000.0)) >= 1e-12:
            defects.append(
                f"latency[{key}].amortized_per64_us={amort_us!r} != amortized_per64_ms*1000={amort_ms * 1000.0!r}"
            )
            valid = False
    return method_note, _sanitize_finite(copy.deepcopy(bench)), bool(valid)


def _disk_engine_source_files():
    if not ENGINE_SRC_DIR.is_dir():
        raise FileNotFoundError(f"engine source directory missing: {ENGINE_SRC_DIR}")
    entries = []
    for p in ENGINE_SRC_DIR.rglob("*"):
        if p.is_file():
            entries.append({"path": _relpath(p), "sha256": _sha256_file(p)})
    entries.sort(key=lambda e: e["path"])
    return entries


def main():
    defects = []
    checks = {name: False for name in CHECK_NAMES}
    commands = []

    ckpt_info = None
    fixture_doc = None
    fixture_sha = None
    fixture_bytes = 0
    persisted_doc = None
    compile_res = None
    runner_res = None
    compiled_sha256 = None
    ts_out = None
    ts_param_count = None
    ts_breakdown = None
    bundle_matches = False
    disk_source_files = []
    scenario_result = None
    step0_result = None
    knockout_result = None
    latency_method = ""
    latency_benchmark = {}
    latency_valid = False
    nan_inf_count_report = 1
    node_exe = _find_node()
    node_version_str = None
    v8_version_str = None
    npm_version_str = None
    esbuild_version_str = _esbuild_version()

    try:
        # Toolchain probes (cheap, read-only).
        try:
            ver_res = _run_cmd([str(node_exe), "-p", "process.version + ' ' + process.versions.v8"], timeout=60)
            commands.append(subprocess.list2cmdline(ver_res["cmd"]))
            if ver_res["returncode"] == 0 and (ver_res["stdout"] or "").strip():
                parts = ver_res["stdout"].strip().split()
                if len(parts) >= 2:
                    node_version_str = parts[0]
                    v8_version_str = parts[1]
        except Exception as exc:
            defects.append(f"node version probe failed: {type(exc).__name__}: {exc}")
        try:
            npm_version_str = _query_npm_version(str(node_exe), commands)
        except Exception:
            npm_version_str = None

        ref = _load_ref_module()

        ckpt_info = verify_checkpoint_web(ref)
        checks["checkpoint_sha256_match"] = bool(ckpt_info["sha256"] == EXPECTED_CKPT_SHA256)
        checks["checkpoint_bytes_match"] = bool(ckpt_info["bytes"] == EXPECTED_CKPT_BYTES)
        checks["checkpoint_identical_to_frozen_source"] = bool(ckpt_info["matches_frozen_source"])
        checks["checkpoint_sha256_self_match"] = bool(ckpt_info["sha256_self"] == EXPECTED_SHA256_SELF)
        checks["checkpoint_param_count_6023_python"] = bool(
            ckpt_info["actor_param_count"] == EXPECTED_ACTOR_PARAM_COUNT
        )
        checks["checkpoint_tensors_validated"] = True
        print(
            f"[ts-parity] checkpoint ok sha={ckpt_info['sha256'][:12]} bytes={ckpt_info['bytes']} "
            f"params={ckpt_info['actor_param_count']}",
            flush=True,
        )

        fixture_doc = build_fixtures_local(ref, ckpt_info["sha256"])
        fixture_sha, fixture_bytes = _strict_json_write(FIXTURES_TMP, fixture_doc)
        persisted_raw = FIXTURES_TMP.read_bytes()
        assert _sha256_bytes(persisted_raw) == fixture_sha, "persisted fixture sha mismatch"
        persisted_doc = _strict_json_loads(persisted_raw.decode("utf-8"))
        counts_ok = bool(
            len(persisted_doc.get("trajectories", [])) == 8
            and len(persisted_doc.get("scenarios", [])) == 16
            and len(persisted_doc.get("step0_zero_head", [])) == 8
            and len(persisted_doc.get("knockout_checks", [])) == 4
        )
        checks["fixture_counts_ok"] = counts_ok
        if not counts_ok:
            defects.append("fixture counts mismatch after persistence reload")
        print(
            f"[ts-parity] fixtures written path={_relpath(FIXTURES_TMP)} bytes={fixture_bytes} sha={str(fixture_sha)[:12]}",
            flush=True,
        )

        # Compile the real TS engine with esbuild into BUILD_DIR/engine.mjs.
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        if ENGINE_MJS.exists():
            ENGINE_MJS.unlink()
        esbuild_bin = ROOT / "web_demo" / "node_modules" / "esbuild" / "bin" / "esbuild"
        compile_cmd = [
            str(node_exe),
            str(esbuild_bin),
            "--bundle",
            str(ENGINE_ENTRY),
            "--format=esm",
            "--platform=node",
            "--target=node20",
            f"--outfile={ENGINE_MJS}",
        ]
        compile_res = _run_cmd(compile_cmd, timeout=300)
        commands.append(subprocess.list2cmdline(compile_res["cmd"]))
        if compile_res["returncode"] != 0 or not ENGINE_MJS.is_file():
            fallback_exe = ROOT / "web_demo" / "node_modules" / ".bin" / "esbuild.cmd"
            if fallback_exe.is_file():
                fallback_cmd = [
                    str(fallback_exe),
                    "--bundle",
                    str(ENGINE_ENTRY),
                    "--format=esm",
                    "--platform=node",
                    "--target=node20",
                    f"--outfile={ENGINE_MJS}",
                ]
                try:
                    fallback_res = _run_cmd(fallback_cmd, timeout=300)
                    commands.append(subprocess.list2cmdline(fallback_res["cmd"]))
                    if fallback_res["returncode"] == 0 and ENGINE_MJS.is_file():
                        compile_res = fallback_res
                except Exception as exc:
                    defects.append(f"esbuild fallback via esbuild.cmd failed: {type(exc).__name__}: {exc}")
        checks["esbuild_compile_rc0"] = bool(
            compile_res is not None and compile_res["returncode"] == 0 and ENGINE_MJS.is_file()
        )
        if not checks["esbuild_compile_rc0"]:
            rc = compile_res["returncode"] if compile_res else "none"
            out_tail = str((compile_res or {}).get("stdout", ""))[-2000:]
            err_tail = str((compile_res or {}).get("stderr", ""))[-2000:]
            raise RuntimeError(
                f"esbuild compile failed rc={rc}: stdout={out_tail!r} stderr={err_tail!r}"
            )
        compiled_sha256 = _sha256_file(ENGINE_MJS)
        print(f"[ts-parity] esbuild ok rc=0 wall={(compile_res or {}).get('wall_s', 0):.3f}s", flush=True)

        # Run the Node runner against the prebuilt engine bundle.
        if TS_OUT.exists():
            TS_OUT.unlink()
        runner_cmd = [
            str(node_exe),
            str(RUNNER_SCRIPT),
            "--weights",
            str(CKPT_WEB),
            "--fixtures",
            str(FIXTURES_TMP),
            "--out",
            str(TS_OUT),
            "--engine",
            str(ENGINE_MJS),
        ]
        runner_res = _run_cmd(runner_cmd, timeout=900)
        commands.append(subprocess.list2cmdline(runner_res["cmd"]))
        checks["node_runner_rc0"] = bool(runner_res["returncode"] == 0)
        if runner_res["returncode"] != 0:
            raise RuntimeError(
                "node TS parity runner failed "
                f"rc={runner_res['returncode']}: stdout={str(runner_res.get('stdout', ''))[-2000:]!r} "
                f"stderr={str(runner_res.get('stderr', ''))[-2000:]!r}"
            )
        assert TS_OUT.is_file(), f"runner output not written: {TS_OUT}"
        ts_out = _strict_json_loads(TS_OUT.read_bytes().decode("utf-8"))
        assert isinstance(ts_out, dict), "TS output root must be a JSON object"
        checks["ts_output_strict_json"] = True
        print(
            f"[ts-parity] runner ok rc=0 wall={runner_res.get('wall_s', 0):.3f}s",
            flush=True,
        )

        # Provenance: weights, params, and engine bundle vs on-disk TS sources.
        ts_param_count = ts_out.get("actor_param_count")
        ts_breakdown = ts_out.get("param_breakdown")
        checks["checkpoint_param_count_6023_ts"] = bool(ts_param_count == EXPECTED_ACTOR_PARAM_COUNT)
        if ts_out.get("weights_sha256") != EXPECTED_CKPT_SHA256:
            defects.append(
                f"TS weights_sha256 mismatch: got {ts_out.get('weights_sha256')!r}, expected {EXPECTED_CKPT_SHA256}"
            )
        if ts_out.get("weights_bytes") != EXPECTED_CKPT_BYTES:
            defects.append(
                f"TS weights_bytes mismatch: got {ts_out.get('weights_bytes')!r}, expected {EXPECTED_CKPT_BYTES}"
            )
        if ts_out.get("weights_sha256_self") != EXPECTED_SHA256_SELF:
            defects.append(
                f"TS weights_sha256_self mismatch: got {ts_out.get('weights_sha256_self')!r}, expected {EXPECTED_SHA256_SELF}"
            )
        if ts_param_count != EXPECTED_ACTOR_PARAM_COUNT:
            defects.append(f"TS actor_param_count mismatch: got {ts_param_count!r}, expected {EXPECTED_ACTOR_PARAM_COUNT}")
        if ts_breakdown != EXPECTED_PARAM_BREAKDOWN_LOCAL:
            defects.append(f"TS param_breakdown mismatch: got {ts_breakdown!r}, expected {EXPECTED_PARAM_BREAKDOWN_LOCAL}")
        if ts_out.get("schema") != "v2_web_demo_phase1_ts_parity_outputs_v1":
            defects.append(f"TS output schema mismatch: got {ts_out.get('schema')!r}")

        bundle = ts_out.get("engine_bundle")
        if not isinstance(bundle, dict):
            defects.append("TS output engine_bundle missing or not an object")
            bundle = {}
        try:
            disk_source_files = _disk_engine_source_files()
        except Exception as exc:
            defects.append(f"engine source enumeration failed: {type(exc).__name__}: {exc}")
            disk_source_files = []
        runner_source_files = bundle.get("source_files")
        normalized_runner_files = None
        if isinstance(runner_source_files, list):
            normalized_runner_files = sorted(
                (
                    {"path": str(e.get("path")), "sha256": str(e.get("sha256"))}
                    for e in runner_source_files
                    if isinstance(e, dict)
                ),
                key=lambda e: e["path"],
            )
            if len(normalized_runner_files) != len(runner_source_files):
                defects.append("engine_bundle.source_files contains non-object entries")
        disk_paths = {e["path"] for e in disk_source_files}
        missing_required = sorted(REQUIRED_ENGINE_FILES - disk_paths)
        bundle_path_ok = True
        bundle_path_val = bundle.get("path")
        if isinstance(bundle_path_val, str) and bundle_path_val:
            try:
                bundle_path_ok = Path(bundle_path_val).resolve() == ENGINE_MJS.resolve()
                if not bundle_path_ok:
                    defects.append(f"engine_bundle.path mismatch: got {bundle_path_val!r}, expected {ENGINE_MJS}")
            except Exception:
                bundle_path_ok = False
        bundle_matches = bool(
            bundle.get("sha256") == compiled_sha256
            and bundle.get("compiled_by") == "prebuilt_arg"
            and bundle.get("source_entry") == "web_demo/src/engine/index.ts"
            and normalized_runner_files is not None
            and normalized_runner_files == disk_source_files
            and not missing_required
            and bundle_path_ok
        )
        checks["engine_bundle_matches_ts_sources"] = bool(bundle_matches)
        if not bundle_matches:
            defects.append(
                "engine_bundle does not match on-disk TS sources / compiled bundle "
                f"(sha_match={bundle.get('sha256') == compiled_sha256}, "
                f"compiled_by={bundle.get('compiled_by')!r}, "
                f"source_entry={bundle.get('source_entry')!r}, "
                f"missing_required={missing_required}, path_ok={bundle_path_ok}, "
                f"runner_files={None if normalized_runner_files is None else len(normalized_runner_files)}, "
                f"disk_files={len(disk_source_files)})"
            )

        # Independent NumPy reference recheck.
        policy_full, pol_info = ref.load_policy_torch_free(str(CKPT_WEB))
        assert pol_info.get("format") == "json", f"unexpected policy format: {pol_info.get('format')!r}"
        base_doc = _strict_json_loads(CKPT_WEB.read_bytes().decode("utf-8"))
        zero_policy, _zero_doc = ref.make_zero_head_policy(policy_full, base_doc)
        node_zero_policy = _make_policy_variant(ref, policy_full, base_doc, False, True)
        rb_zero_policy = _make_policy_variant(ref, policy_full, base_doc, True, False)
        policies = {"full": policy_full, "node_zero": node_zero_policy, "rb_zero": rb_zero_policy}
        print("[ts-parity] torch-free pure-NumPy policies loaded", flush=True)

        scenario_result = compare_scenarios(policy_full, persisted_doc, ts_out, defects)
        checks["all_16_scenarios_checked"] = bool(
            scenario_result["keys_ok"] and len(scenario_result["scenario_records"]) == 16
        )
        checks["parity_all_scenarios_below_1e12"] = bool(scenario_result["all_below"])
        checks["scenario_scalar_values_497120"] = bool(
            scenario_result["scalar_total"] == EXPECTED_SCENARIO_SCALARS_TOTAL
        )
        if scenario_result["scalar_total"] != EXPECTED_SCENARIO_SCALARS_TOTAL:
            defects.append(
                f"scenario scalar count mismatch: got {scenario_result['scalar_total']}, "
                f"expected {EXPECTED_SCENARIO_SCALARS_TOTAL}"
            )

        step0_result = compare_step0(ref, zero_policy, persisted_doc, ts_out, defects)
        checks["all_8_step0_cases_checked"] = bool(step0_result["keys_ok"] and len(step0_result["details"]) == 8)
        checks["step0_actions_exact_zero"] = bool(step0_result["max_actions"] == 0.0)
        checks["step0_h_next_below_1e12"] = bool(step0_result["max_h"] < PARITY_TOL)
        checks["step0_scalar_values_1096"] = bool(step0_result["scalar_total"] == EXPECTED_STEP0_SCALARS_TOTAL)

        knockout_result = compare_knockout(policies, persisted_doc, ts_out, defects)
        checks["all_4_knockout_checks_checked"] = bool(
            knockout_result["keys_ok"] and len(knockout_result["checks"]) == 4
        )
        checks["knockout_all_pass"] = bool(knockout_result["pass"])
        checks["clamp_flags_contract_pass"] = bool(knockout_result["clamp_contract_pass"])

        latency_method, latency_benchmark, latency_valid = validate_latency(ts_out, defects)
        checks["latency_benchmark_valid"] = bool(latency_valid)

        independent_nonfinite = _count_nonfinite(
            {
                "scenarios": ts_out.get("scenarios"),
                "step0_zero_head": ts_out.get("step0_zero_head"),
                "knockout_checks": ts_out.get("knockout_checks"),
                "latency": ts_out.get("latency"),
            }
        )
        runner_nonfinite = ts_out.get("nan_inf_count")
        runner_nonfinite_int = (
            int(runner_nonfinite)
            if isinstance(runner_nonfinite, int) and not isinstance(runner_nonfinite, bool)
            else 0
        )
        nan_inf_count_report = int(max(runner_nonfinite_int, int(independent_nonfinite)))
        checks["nan_inf_zero"] = bool(runner_nonfinite == 0 and independent_nonfinite == 0)
        if not checks["nan_inf_zero"]:
            defects.append(
                f"nan_inf_count nonzero: runner={runner_nonfinite!r} independent={independent_nonfinite}"
            )
    except Exception as exc:
        defects.append(f"{type(exc).__name__}: {exc}")

    # Cleanup: temporary fixtures + build dir (never the receipt).
    cleanup_errors = []
    try:
        if FIXTURES_TMP.exists():
            FIXTURES_TMP.unlink()
    except Exception as exc:
        cleanup_errors.append(f"fixture cleanup failed: {type(exc).__name__}: {exc}")
    try:
        if BUILD_DIR.exists():
            shutil.rmtree(BUILD_DIR)
    except Exception as exc:
        cleanup_errors.append(f"build dir cleanup failed: {type(exc).__name__}: {exc}")
    cleanup_ok = bool(not FIXTURES_TMP.exists() and not BUILD_DIR.exists())
    if cleanup_errors:
        defects.extend(cleanup_errors)
    checks["temp_cleanup_ok"] = bool(cleanup_ok)
    fixture_deleted = bool(not FIXTURES_TMP.exists())
    deleted_paths = [_relpath(FIXTURES_TMP), _relpath(BUILD_DIR)]

    wall_s = float(time.perf_counter() - _T0)
    checks["wall_s_present"] = bool(math.isfinite(wall_s) and wall_s > 0.0)

    overall_pass = bool(not defects and all(bool(v) for v in checks.values()))
    if not overall_pass and not defects:
        defects.append("overall checks failed without a specific recorded defect")

    # Parity section defaults (structurally complete even on early failure).
    if scenario_result is None:
        scenario_result = {
            "overall_by_field": {f: 0.0 for f in OUTPUT_FIELDS},
            "max_required_overall": 0.0,
            "by_N": {},
            "scenario_records": [],
            "scalar_total": 0,
            "all_below": False,
        }
    if step0_result is None:
        step0_result = {
            "pass": False,
            "details": [],
            "max_actions": 0.0,
            "max_h": 0.0,
            "scalar_total": 0,
        }
    if knockout_result is None:
        knockout_result = {"pass": False, "checks": [], "scalar_total": 0, "clamp_contract_pass": False}

    # disk_source_files may be empty if provenance never ran; enumerate now if
    # the directory exists (sources are never deleted — only .parity_build is).
    if not disk_source_files:
        try:
            disk_source_files = _disk_engine_source_files()
        except Exception:
            disk_source_files = []

    if ts_out is not None and (not v8_version_str or not node_version_str):
        v8_version_str = str(ts_out.get("v8_version") or v8_version_str or "")
        node_version_str = str(ts_out.get("node_version") or node_version_str or "")

    parity_pass = bool(
        scenario_result.get("all_below")
        and step0_result.get("pass")
        and knockout_result.get("pass")
        and checks.get("nan_inf_zero")
    )
    scenario_scalars = int(scenario_result.get("scalar_total", 0))
    step0_scalars = int(step0_result.get("scalar_total", 0))
    knockout_scalars = int(knockout_result.get("scalar_total", 0))

    def _input_entry(path, sha_override=None, bytes_override=None):
        p = Path(path)
        entry = {"path": _relpath(p)}
        if sha_override is not None:
            entry["sha256"] = sha_override
        elif p.is_file():
            entry["sha256"] = _sha256_file(p)
        else:
            entry["sha256"] = None
        if bytes_override is not None:
            entry["bytes"] = int(bytes_override)
        elif p.is_file():
            entry["bytes"] = int(p.stat().st_size)
        else:
            entry["bytes"] = 0
        return entry

    inputs = []
    if ckpt_info is not None:
        inputs.append(
            {"path": _relpath(CKPT_WEB), "sha256": ckpt_info["sha256"], "bytes": int(ckpt_info["bytes"])}
        )
        inputs.append(
            {"path": _relpath(CKPT_FROZEN), "sha256": ckpt_info.get("frozen_sha256"), "bytes": int(ckpt_info["bytes"])}
        )
    if fixture_sha is not None:
        inputs.append(
            {"path": _relpath(FIXTURES_TMP), "sha256": fixture_sha, "bytes": int(fixture_bytes)}
        )
    script_path = Path(__file__).resolve()
    inputs.append(_input_entry(script_path))
    inputs.append(_input_entry(RUNNER_SCRIPT))

    receipt = {
        "schema": "v2_web_demo_phase1_ts_parity_receipt",
        "version": "1.0",
        "task": "WebDemo-P1-TSEngineAndParity",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "start_utc": _START_UTC,
        "wall_s": float(wall_s),
        "provenance": {
            "agent": "bf-work-impl-b",
            "model": "opencode-go/muse-ember-1.1#max",
            "script": "web_demo/tests/verify_ts_parity.py",
            "runner": "web_demo/tests/run_ts_parity.mjs",
            "commands": commands,
            "inputs": inputs,
        },
        "toolchain": {
            "node_path": str(node_exe),
            "node_version": node_version_str,
            "npm_version": npm_version_str,
            "python_version": platform.python_version(),
            "numpy_version": str(np.__version__),
            "esbuild_version": esbuild_version_str,
            "v8_version": v8_version_str,
            "platform": platform.platform(),
        },
        "checkpoint": {
            "path": "web_demo/public/models/v22c_pilot_best.json",
            "frozen_source": "v2/checkpoints/v22c_pilot_best.json",
            "bytes": int(ckpt_info["bytes"]) if ckpt_info else 0,
            "sha256": ckpt_info["sha256"] if ckpt_info else None,
            "sha256_self": ckpt_info["sha256_self"] if ckpt_info else None,
            "matches_frozen_source": bool(checks["checkpoint_identical_to_frozen_source"]),
            "actor_param_count_python": int(ckpt_info["actor_param_count"]) if ckpt_info else 0,
            "actor_param_count_ts": ts_param_count if ts_param_count is not None else None,
            "param_breakdown": (
                {k: int(v) for k, v in ckpt_info["param_breakdown"].items()} if ckpt_info else {}
            ),
            "tensors_validated": bool(checks["checkpoint_tensors_validated"]),
        },
        "engine": {
            "entry": "web_demo/src/engine/index.ts",
            "compiled_path": "web_demo/.parity_build/engine.mjs",
            "compiled_sha256": compiled_sha256,
            "compiled_by": "esbuild",
            "source_files": disk_source_files,
            "executed_by_runner": bool(runner_res is not None and runner_res.get("returncode") == 0 and ts_out is not None),
            "runner_verified_source_hashes": bool(bundle_matches),
        },
        "fixtures": {
            "schema": "v2_web_demo_phase1_ts_parity_fixtures_v1",
            "seed": int(SEED),
            "Ns": [int(n) for n in NS],
            "conditions": list(CONDITIONS),
            "cadences": copy.deepcopy(CADENCES_JSON),
            "ticks": int(TICKS),
            "trajectories": int(len((persisted_doc or {}).get("trajectories", []))) if persisted_doc else 8,
            "scenarios": int(len((persisted_doc or {}).get("scenarios", []))) if persisted_doc else 16,
            "step0_cases": int(len((persisted_doc or {}).get("step0_zero_head", []))) if persisted_doc else 8,
            "knockout_checks": int(len((persisted_doc or {}).get("knockout_checks", []))) if persisted_doc else 4,
            "fixture_path_written": "web_demo/reports/phase1_ts_parity_fixtures.json",
            "fixture_sha256": fixture_sha,
            "fixture_bytes": int(fixture_bytes),
            "deleted_after_verify": bool(fixture_deleted),
            "deleted_paths": deleted_paths,
            "synthetic_only": True,
            "locked_test_access": "none",
        },
        "parity": {
            "overall_pass": bool(parity_pass),
            "tolerance": float(PARITY_TOL),
            "target": float(TARGET),
            "n_scenarios": 16,
            "n_ticks_per_scenario": int(TICKS),
            "scenario_scalar_values_checked": int(scenario_scalars),
            "step0_scalar_values_checked": int(step0_scalars),
            "knockout_scalar_values_checked": int(knockout_scalars),
            "total_scalar_values_checked": int(scenario_scalars + step0_scalars + knockout_scalars),
            "nan_inf_count": int(nan_inf_count_report),
            "max_abs_diff_overall_by_field": {
                f: float(scenario_result["overall_by_field"].get(f, 0.0)) for f in OUTPUT_FIELDS
            },
            "max_abs_diff_required_overall": float(scenario_result.get("max_required_overall", 0.0)),
            "all_16_scenarios_below_1e12": bool(scenario_result.get("all_below")),
            "by_N": scenario_result.get("by_N", {}),
            "scenarios": scenario_result.get("scenario_records", []),
            "step0_zero_head_rpq": {
                "pass": bool(step0_result.get("pass")),
                "cases_count": int(len(step0_result.get("details", []))),
                "max_abs_diff_actions": float(step0_result.get("max_actions", 0.0)),
                "max_abs_diff_h_next": float(step0_result.get("max_h", 0.0)),
                "n_scalar_values_checked": int(step0_result.get("scalar_total", 0)),
                "details": step0_result.get("details", []),
            },
            "knockout_and_ablation": {
                "pass": bool(knockout_result.get("pass")),
                "checks": knockout_result.get("checks", []),
                "total_scalar_values_checked": int(knockout_scalars),
            },
        },
        "latency": {
            "method_note": latency_method,
            "warmup_iters": 5000,
            "timed_iters": 10000,
            "benchmark": latency_benchmark,
        },
        "checks": {name: bool(checks.get(name, False)) for name in CHECK_NAMES},
        "defects": defects,
        "overall_pass": bool(overall_pass),
    }

    write_ok = True
    try:
        _receipt_sha, _receipt_bytes = _strict_json_write(RECEIPT, receipt)
    except Exception as exc:
        write_ok = False
        print(f"[ts-parity] FAIL receipt write failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    if overall_pass and write_ok:
        max_abs_diff = float(scenario_result.get("max_required_overall", 0.0))
        print(
            f"[ts-parity] PASS wall_s={wall_s:.3f} max_abs_diff={max_abs_diff:.3e} "
            f"step0_actions={float(step0_result.get('max_actions', 0.0)):.3e}",
            flush=True,
        )
        return 0
    print(
        f"[ts-parity] FAIL wall_s={wall_s:.3f} defects={len(defects)}: {'; '.join(defects[:5])}",
        file=sys.stderr,
        flush=True,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
