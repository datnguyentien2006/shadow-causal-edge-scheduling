"""Verify pure-Java ShadowNet-V2 inference parity against the NumPy JSON actor.

The script is self-contained and deterministic:
  * verifies the pinned JSON checkpoint hash, bytes, embedded weights hash,
    tensor shapes, and 6023 actor-parameter element count;
  * builds deterministic synthetic fixtures (seed 2026) for N in
    {6, 32, 64, 100}, conditions A/B, and cadences M64 (64/64) and M1 (1/1);
  * computes golden sequential cadence/trust-region outputs with the exact
    pure-NumPy JSON actor path (torch-free loader);
  * compiles v2/java_bridge with the repo-local JDK 21 and runs
    VerifyJavaParity into a temp output outside the repository;
  * independently re-runs the NumPy reference on the fixture inputs and
    compares every Java output scalar/array element, plus step-0 zero-head
    cases and the warmed-JVM latency block;
  * writes a strict-JSON receipt to v2/reports/v2_java_bridge_parity_receipt.json.

Only synthetic fixtures and the pinned checkpoint JSON are used. No external
dataset paths are read or referenced.
"""
import os

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import sys

sys.dont_write_bytecode = True

import time

_T0 = time.perf_counter()

import copy
import hashlib
import json
import math
import re
import subprocess
import tempfile
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
JDK_HOME = ROOT / "tools" / "jdk-21.0.12.1+1"
JAVAC = JDK_HOME / "bin" / "javac.exe"
JAVA = JDK_HOME / "bin" / "java.exe"
CKPT_PATH = ROOT / "v2" / "checkpoints" / "v22c_pilot_best.json"
FIXTURES_PATH = ROOT / "v2" / "reports" / "v2_java_parity_fixtures.json"
RECEIPT_PATH = ROOT / "v2" / "reports" / "v2_java_bridge_parity_receipt.json"
JAVA_BRIDGE_DIR = ROOT / "v2" / "java_bridge"
JAVA_BUILD_DIR = JAVA_BRIDGE_DIR / "build"

EXPECTED_CKPT_SHA256 = "55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a"
EXPECTED_CKPT_BYTES = 164059
EXPECTED_SHA256_SELF = "9103db2695c3e6d75bd262f9123f8648e7d687befd2cabc83623b2689668a567"
EXPECTED_ACTOR_PARAM_COUNT = 6023
EXPECTED_PARAM_BREAKDOWN = {"gru": 4992, "head_rb": 33, "head_ctx": 396, "node_mlp": 602}

EXPECTED_DIMS = {
    "g_dim": 18,
    "local_dim": 10,
    "z_ctx_dim": 12,
    "node_input_dim": 22,
    "gru_hidden": 32,
    "node_hidden": 24,
    "delta_out": 2,
}

EXPECTED_TENSOR_SHAPES = {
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

REQUIRED_JAVA_FILES = [
    "MiniJsonParser.java",
    "RuleProactiveQueue.java",
    "ShadowNetV2Inference.java",
    "IFogSim2ShadowNetAdapter.java",
    "VerifyJavaParity.java",
]
README_FILE = "README.md"

SEED = 2026
NS = [6, 32, 64, 100]
CONDITIONS = ["A", "B"]
CADENCE_LIST = [("M64", 64, 64), ("M1", 1, 1)]
CADENCES_JSON = {"M64": {"m_rb": 64, "m_node": 64}, "M1": {"m_rb": 1, "m_node": 1}}
TICKS = 130
B_CAP_BY_CONDITION = {"A": 0.0, "B": 2000.0}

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
STEP0_EXPECTED_FIELDS = (
    "rb_base",
    "rb_eff",
    "delta_rb",
    "delta_rb_exec",
    "delta_n",
    "delta_b",
    "h_next",
)
PARITY_TOL = 1e-6

ENV = os.environ.copy()
ENV["PYTHONDONTWRITEBYTECODE"] = "1"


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


def _canonical_weights_sha(doc):
    payload = json.dumps(
        {k: doc[k] for k in ("gru", "head_rb", "head_ctx", "node_mlp")},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _sha256_bytes(payload)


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


def verify_checkpoint():
    assert CKPT_PATH.is_file(), f"checkpoint missing: {CKPT_PATH}"
    raw = CKPT_PATH.read_bytes()
    file_sha = _sha256_bytes(raw)
    file_bytes = len(raw)
    assert file_sha == EXPECTED_CKPT_SHA256, (
        f"checkpoint sha mismatch: got {file_sha}, expected {EXPECTED_CKPT_SHA256}"
    )
    assert file_bytes == EXPECTED_CKPT_BYTES, (
        f"checkpoint bytes mismatch: got {file_bytes}, expected {EXPECTED_CKPT_BYTES}"
    )
    doc = _strict_json_loads(raw.decode("utf-8"))
    assert doc.get("schema_version") == "shadownet_v2.0", (
        f"unexpected schema_version: {doc.get('schema_version')!r}"
    )
    assert doc.get("dims") == EXPECTED_DIMS, f"unexpected dims: {doc.get('dims')!r}"
    embedded = doc.get("sha256_self")
    computed = _canonical_weights_sha(doc)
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

    breakdown = {}
    for group, tensors in EXPECTED_TENSOR_SHAPES.items():
        assert group in doc and isinstance(doc[group], dict), f"missing tensor group {group}"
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
    assert breakdown == EXPECTED_PARAM_BREAKDOWN, (
        f"parameter breakdown mismatch: got {breakdown}, expected {EXPECTED_PARAM_BREAKDOWN}"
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
    }


def load_policy_torch_free(path):
    """Equivalent of the frozen pure-NumPy loader: NumpyActorPolicy + ShadowNetV2Numpy.

    A minimal stub torch module is exposed only while VS.load_policy imports
    json_codec/shadownet_v2, then sys.modules is restored exactly. Real torch is
    never imported by this process.
    """
    for rel in ("v2/eval", "v2/models", "v2/env"):
        sp = str(ROOT / rel)
        if sp not in sys.path:
            sys.path.insert(0, sp)
    import val_selector_v22 as VS

    if "torch" in sys.modules:
        pol, info = VS.load_policy(str(path))
        assert info.get("format") == "json", f"unexpected policy format: {info.get('format')!r}"
        return pol, info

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
        pol, info = VS.load_policy(str(path))
        assert info.get("format") == "json", f"unexpected policy format: {info.get('format')!r}"
        return pol, info
    finally:
        for n in ("torch", "torch.nn", "shadownet_v2", "json_codec"):
            if n in saved:
                sys.modules[n] = saved[n]
            else:
                sys.modules.pop(n, None)


def make_zero_head_policy(base_policy, base_doc):
    doc = copy.deepcopy(base_doc)
    w = np.asarray(doc["head_rb"]["W"], dtype=np.float64)
    b = np.asarray(doc["head_rb"]["b"], dtype=np.float64)
    w2 = np.asarray(doc["node_mlp"]["W2"], dtype=np.float64)
    b2 = np.asarray(doc["node_mlp"]["b2"], dtype=np.float64)
    doc["head_rb"]["W"] = np.zeros_like(w, dtype=np.float64).tolist()
    doc["head_rb"]["b"] = np.zeros_like(b, dtype=np.float64).tolist()
    doc["node_mlp"]["W2"] = np.zeros_like(w2, dtype=np.float64).tolist()
    doc["node_mlp"]["b2"] = np.zeros_like(b2, dtype=np.float64).tolist()
    doc["sha256_self"] = _canonical_weights_sha(doc)
    zero_ref = type(base_policy.ref)(doc)
    zero_policy = type(base_policy)(zero_ref)
    return zero_policy, doc


def _smooth_scalar(rng, theta, lo, hi, noise_frac=0.01):
    span = hi - lo
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    center = 0.5 * (lo + hi)
    vals = (
        center
        + 0.26 * span * np.sin(theta + phase)
        + 0.08 * span * np.sin(2.0 * theta + 0.5 * phase)
        + noise_frac * span * rng.standard_normal(theta.shape[0])
    )
    return np.clip(vals, lo, hi).astype(np.float64)


def _smooth_node(rng, theta, n_nodes, lo, hi, base_margin=0.10, amp_frac=0.08, noise_frac=0.008):
    span = hi - lo
    base = rng.uniform(lo + base_margin * span, hi - base_margin * span, size=n_nodes)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=n_nodes)
    vals = (
        base[None, :]
        + amp_frac * span * np.sin(theta[:, None] + phase[None, :])
        + noise_frac * span * rng.standard_normal((theta.shape[0], n_nodes))
    )
    return np.clip(vals, lo, hi).astype(np.float64)


def build_synthetic_features(rng, n_nodes, condition, ticks=TICKS):
    theta = 2.0 * np.pi * np.arange(ticks, dtype=np.float64) / float(ticks)
    x = np.zeros((ticks, n_nodes, 10), dtype=np.float64)
    x[:, :, 0] = _smooth_node(rng, theta, n_nodes, 0.05, 0.90, 0.08, 0.06, 0.005)
    if condition == "A":
        x[:, :, 1] = _smooth_node(rng, theta, n_nodes, -0.30, 0.80, 0.10, 0.08, 0.006)
    else:
        trend = 0.5 * (1.0 - np.cos(theta))
        span = 1.40 - 0.05
        node_gain = rng.uniform(0.85, 1.0, size=n_nodes)
        node_phase = rng.uniform(0.0, 2.0 * np.pi, size=n_nodes)
        vals = (
            0.05
            + span * trend[:, None] * node_gain[None, :]
            + 0.010
            * span
            * np.sin(theta[:, None] + node_phase[None, :])
            * (0.25 + 0.75 * trend[:, None])
            + 0.002 * span * rng.standard_normal((ticks, n_nodes))
        )
        x[:, :, 1] = np.clip(vals, 0.05, 1.40).astype(np.float64)
    x[:, :, 2] = _smooth_node(rng, theta, n_nodes, 0.0, 2.0, 0.10, 0.08, 0.008)
    x[:, :, 3] = _smooth_node(rng, theta, n_nodes, -0.4, 0.4, 0.10, 0.08, 0.008)
    x[:, :, 4] = _smooth_node(rng, theta, n_nodes, -0.4, 0.4, 0.10, 0.08, 0.008)
    x[:, :, 5] = _smooth_node(rng, theta, n_nodes, 0.0, 1.0, 0.10, 0.08, 0.008)
    x[:, :, 6] = _smooth_node(rng, theta, n_nodes, 0.0, 1.0, 0.10, 0.08, 0.008)
    x[:, :, 7] = _smooth_node(rng, theta, n_nodes, 0.0, 0.6, 0.10, 0.08, 0.008)
    x[:, :, 8] = _smooth_node(rng, theta, n_nodes, 0.0, 1.0, 0.10, 0.08, 0.008)
    x[:, :, 9] = _smooth_node(rng, theta, n_nodes, -2.0, 2.0, 0.10, 0.08, 0.008)

    g = np.zeros((ticks, 18), dtype=np.float64)
    g[:, 0] = _smooth_scalar(rng, theta, 0.05, 0.95)
    g[:, 1] = _smooth_scalar(rng, theta, 0.10, 1.00)
    g[:, 2] = _smooth_scalar(rng, theta, 0.00, 0.50)
    g[:, 3] = _smooth_scalar(rng, theta, 0.00, 1.00)
    g[:, 4] = _smooth_scalar(rng, theta, 0.00, 1.00)
    g[:, 5] = _smooth_scalar(rng, theta, 0.00, 0.50)
    g[:, 6] = _smooth_scalar(rng, theta, 0.00, 0.50)
    g[:, 7] = _smooth_scalar(rng, theta, 0.00, 0.60)
    g[:, 8] = _smooth_scalar(rng, theta, 0.00, 1.00)
    g[:, 9] = _smooth_scalar(rng, theta, 0.00, 0.30)
    if condition == "A":
        g[:, 10] = 0.0
        g[:, 14] = 0.0
    else:
        g[:, 10] = np.clip(
            0.15 + 0.70 * (0.5 + 0.5 * np.cos(theta)) + 0.004 * rng.standard_normal(ticks),
            0.15,
            0.85,
        )
        g[:, 14] = np.clip(
            0.22 * (0.5 - 0.5 * np.cos(theta)) + 0.0008 * rng.standard_normal(ticks),
            0.0,
            0.22,
        )
        g[0, 10] = 0.85
        g[0, 14] = 0.0
    g[:, 11] = math.log(float(n_nodes)) / math.log(100.0)
    g[:, 12] = _smooth_scalar(rng, theta, -1.0, 1.0)
    g[:, 13] = _smooth_scalar(rng, theta, -1.0, 1.0)
    g[:, 15] = _smooth_scalar(rng, theta, -1.0, 1.0)
    g[:, 16] = _smooth_scalar(rng, theta, 0.0, 0.5)
    g[:, 17] = _smooth_scalar(rng, theta, 0.0, 1.0)
    g = np.clip(g, -3.0, 3.0).astype(np.float64)
    if condition == "A":
        g[:, 10] = 0.0
        g[:, 14] = 0.0
    mask = np.ones(n_nodes, dtype=np.float64)
    assert np.all(np.isfinite(g)), "non-finite synthetic g"
    assert np.all(np.isfinite(x)), "non-finite synthetic x"
    assert np.all(np.isfinite(mask)), "non-finite synthetic mask"
    return g, x, mask


def _policy_step(policy, g, x, mask, h, n_nodes):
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


def compute_expected_steps(policy, steps, n_nodes, condition, m_rb, m_node):
    assert len(steps) == TICKS, f"expected {TICKS} steps, got {len(steps)}"
    b_cap = 2000.0 if condition == "B" else 0.0
    h = np.zeros((1, 32), dtype=np.float64)
    held_rb_offset = 0.0
    held_dn = np.zeros((1, n_nodes), dtype=np.float64)
    held_db = np.zeros((1, n_nodes), dtype=np.float64)
    counts = {"dec_rb": 0, "hold_rb": 0, "dec_node": 0, "hold_node": 0}
    expected = []
    for t in range(TICKS):
        step = steps[t]
        assert int(step["t"]) == t, f"step index mismatch at {t}: {step.get('t')!r}"
        g = np.asarray(step["g"], dtype=np.float64).reshape(1, 18)
        x = np.asarray(step["x"], dtype=np.float64).reshape(1, n_nodes, 10)
        mask = np.asarray(step["mask"], dtype=np.float64).reshape(1, n_nodes)
        assert np.all(np.isfinite(g)) and np.all(np.isfinite(x)) and np.all(np.isfinite(mask))

        mu_rb, rb_base, dn_raw, db_raw, h_next = _policy_step(
            policy, g, x, mask, h, n_nodes
        )
        delta_rb = float(np.clip(rb_base + mu_rb, 0.0, 0.45) - 0.20)
        if b_cap > 0.0:
            low = 0.65 * rb_base
            high = min(0.45, rb_base + 0.10)
        else:
            low = 0.0
            high = 0.45
        if t % m_rb == 0:
            held_rb_offset = float(np.clip(rb_base + mu_rb, low, high) - rb_base)
            counts["dec_rb"] += 1
        else:
            counts["hold_rb"] += 1
        rb_eff = float(np.clip(rb_base + held_rb_offset, low, high))
        delta_rb_exec = float(np.clip(rb_eff - 0.20, -0.20, 0.65))

        if t % m_node == 0:
            held_dn = np.clip(dn_raw, -2.0, 2.0).reshape(1, n_nodes)
            held_db = np.clip(db_raw, -2.0, 2.0).reshape(1, n_nodes)
            counts["dec_node"] += 1
        else:
            counts["hold_node"] += 1
        dn_exec = np.clip(held_dn, -2.0, 2.0).reshape(n_nodes)
        db_exec = np.clip(held_db, -2.0, 2.0).reshape(n_nodes)

        rec = {
            "t": int(t),
            "mu_rb": float(mu_rb),
            "rb_base": float(rb_base),
            "delta_rb": float(delta_rb),
            "rb_eff": float(rb_eff),
            "delta_rb_exec": float(delta_rb_exec),
            "delta_n_raw": [float(v) for v in dn_raw.reshape(n_nodes)],
            "delta_b_raw": [float(v) for v in db_raw.reshape(n_nodes)],
            "delta_n": [float(v) for v in dn_exec],
            "delta_b": [float(v) for v in db_exec],
            "h_next": [float(v) for v in h_next.reshape(32)],
        }
        expected.append(rec)
        h = h_next
    return expected, counts


def compute_step0_zero_head(zero_policy, g_in, x_in, mask_in, b_cap, n_nodes):
    g = np.asarray(g_in, dtype=np.float64).reshape(1, 18)
    x = np.asarray(x_in, dtype=np.float64).reshape(1, n_nodes, 10)
    mask = np.asarray(mask_in, dtype=np.float64).reshape(1, n_nodes)
    assert g[0, 10] == 0.0, "step0 g[10] must be forced to 0.0"
    assert g[0, 14] == 0.0, "step0 g[14] must be forced to 0.0"
    h0 = np.zeros((1, 32), dtype=np.float64)
    mu_rb, rb_base, dn_raw, db_raw, h_next = _policy_step(
        zero_policy, g, x, mask, h0, n_nodes
    )
    assert rb_base == 0.0, f"step0 zero-head rb_base must be exact 0.0, got {rb_base!r}"
    assert mu_rb == 0.0, f"step0 zero-head mu_rb must be exact 0.0, got {mu_rb!r}"
    assert np.all(dn_raw == 0.0), "step0 zero-head delta_n_raw must be exact 0.0"
    assert np.all(db_raw == 0.0), "step0 zero-head delta_b_raw must be exact 0.0"
    assert abs(float(np.max(np.abs(dn_raw)))) == 0.0
    assert abs(float(np.max(np.abs(db_raw)))) == 0.0
    if b_cap > 0.0:
        low = 0.65 * rb_base
        high = min(0.45, rb_base + 0.10)
    else:
        low = 0.0
        high = 0.45
    held_rb_offset = float(np.clip(rb_base + mu_rb, low, high) - rb_base)
    rb_eff = float(np.clip(rb_base + held_rb_offset, low, high))
    delta_rb = float(np.clip(rb_base + mu_rb, 0.0, 0.45) - 0.20)
    delta_rb_exec = float(np.clip(rb_eff - 0.20, -0.20, 0.65))
    dn_exec = np.clip(dn_raw, -2.0, 2.0)
    db_exec = np.clip(db_raw, -2.0, 2.0)
    assert rb_eff == 0.0, f"step0 rb_eff must be exact 0.0, got {rb_eff!r}"
    assert delta_rb == -0.20, f"step0 delta_rb must be exact -0.20, got {delta_rb!r}"
    assert delta_rb_exec == -0.20, (
        f"step0 delta_rb_exec must be exact -0.20, got {delta_rb_exec!r}"
    )
    assert np.all(dn_exec == 0.0) and np.all(db_exec == 0.0)
    return {
        "rb_base": float(rb_base),
        "rb_eff": float(rb_eff),
        "delta_rb": float(delta_rb),
        "delta_rb_exec": float(delta_rb_exec),
        "delta_n": [float(v) for v in dn_exec.reshape(n_nodes)],
        "delta_b": [float(v) for v in db_exec.reshape(n_nodes)],
        "h_next": [float(v) for v in h_next.reshape(32)],
    }


def build_fixtures(policy, zero_policy, doc, checkpoint_sha, actor_param_count):
    rng = np.random.default_rng(SEED)
    trajectories = []
    trajectories_by_id = {}
    scenarios = []
    all_rb_bases = []
    n6_b_rb_bases = []

    for n_nodes in NS:
        for condition in CONDITIONS:
            tid = f"N{n_nodes}_Cond{condition}"
            g_seq, x_seq, mask = build_synthetic_features(rng, n_nodes, condition, TICKS)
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
                "ticks": int(TICKS),
                "b_cap": float(B_CAP_BY_CONDITION[condition]),
                "steps": steps,
            }
            trajectories.append(traj_entry)
            trajectories_by_id[tid] = traj_entry

            for cadence, m_rb, m_node in CADENCE_LIST:
                sid = f"{tid}_{cadence}"
                expected, counts = compute_expected_steps(
                    policy, steps, n_nodes, condition, m_rb, m_node
                )
                assert len(expected) == TICKS
                assert expected[0]["t"] == 0 and expected[64]["t"] == 64 and expected[128]["t"] == 128
                if cadence == "M64":
                    assert counts["dec_rb"] == 3 and counts["dec_node"] == 3
                    assert counts["hold_rb"] == TICKS - 3 and counts["hold_node"] == TICKS - 3
                else:
                    assert counts["dec_rb"] == TICKS and counts["dec_node"] == TICKS
                    assert counts["hold_rb"] == 0 and counts["hold_node"] == 0
                if condition == "A":
                    assert all(rec["rb_base"] == 0.0 for rec in expected), (
                        f"CondA expected rb_base==0.0 for {sid}"
                    )
                all_rb_bases.extend(rec["rb_base"] for rec in expected)
                if tid == "N6_CondB":
                    n6_b_rb_bases.extend(rec["rb_base"] for rec in expected)
                scenarios.append(
                    {
                        "scenario_id": sid,
                        "trajectory_id": tid,
                        "N": int(n_nodes),
                        "condition": condition,
                        "cadence": cadence,
                        "m_rb": int(m_rb),
                        "m_node": int(m_node),
                        "trust_region": True,
                        "b_cap": float(B_CAP_BY_CONDITION[condition]),
                        "expected_steps": expected,
                    }
                )

    assert len(trajectories) == 8, f"expected 8 trajectories, got {len(trajectories)}"
    assert len(scenarios) == 16, f"expected 16 scenarios, got {len(scenarios)}"
    assert any(v == 0.0 for v in all_rb_bases), "no inactive rb_base ticks generated"
    assert any(v > 0.0 for v in all_rb_bases), "no active rb_base ticks generated"
    assert any(0.15 <= v <= 0.35 for v in all_rb_bases), "no active rb_base in [0.15,0.35]"
    assert max(all_rb_bases) - min(all_rb_bases) > 0.05, "rb_base range not exercised"
    assert max(n6_b_rb_bases) - min(n6_b_rb_bases) > 0.05, (
        "N6 CondB rb_base range not exercised"
    )

    step0_cases = []
    for n_nodes in NS:
        for condition in CONDITIONS:
            tid = f"N{n_nodes}_Cond{condition}"
            first = trajectories_by_id[tid]["steps"][0]
            g = np.asarray(first["g"], dtype=np.float64).copy()
            g[10] = 0.0
            g[14] = 0.0
            x = np.asarray(first["x"], dtype=np.float64)
            mask = np.asarray(first["mask"], dtype=np.float64)
            b_cap = float(B_CAP_BY_CONDITION[condition])
            expected = compute_step0_zero_head(zero_policy, g, x, mask, b_cap, n_nodes)
            step0_cases.append(
                {
                    "case_id": tid,
                    "N": int(n_nodes),
                    "condition": condition,
                    "b_cap": b_cap,
                    "g": [float(v) for v in g],
                    "x": [[float(v) for v in row] for row in x],
                    "mask": [float(v) for v in mask],
                    "expected": expected,
                }
            )
    assert len(step0_cases) == 8

    fixture_doc = {
        "fixture_version": "v2_java_parity_fixtures_v1",
        "module": "v2_java_parity_fixtures",
        "version": "1.0",
        "checkpoint_sha256": checkpoint_sha,
        "actor_param_count": int(actor_param_count),
        "seed": int(SEED),
        "dtype": "float64",
        "Ns": [int(n) for n in NS],
        "conditions": list(CONDITIONS),
        "cadences": copy.deepcopy(CADENCES_JSON),
        "ticks_per_scenario": int(TICKS),
        "ticks": int(TICKS),
        "b_cap_by_condition": copy.deepcopy(B_CAP_BY_CONDITION),
        "trajectories": trajectories,
        "scenarios": scenarios,
        "step0_zero_head_rpq": step0_cases,
    }
    # Validate strict JSON serializability before touching disk.
    json.dumps(fixture_doc, allow_nan=False)
    return fixture_doc


def _get_trajectory_steps(fixture_doc, trajectory_id):
    trajs = fixture_doc["trajectories"]
    if isinstance(trajs, dict):
        entry = trajs[trajectory_id]
    elif isinstance(trajs, list):
        matches = [e for e in trajs if isinstance(e, dict) and e.get("trajectory_id") == trajectory_id]
        assert len(matches) == 1, f"trajectory lookup failed for {trajectory_id}"
        entry = matches[0]
    else:
        raise TypeError("unexpected trajectories container type")
    return entry["steps"], int(entry["N"]), str(entry["condition"])


def _normalize_output_step(item, n_nodes, idx):
    assert isinstance(item, dict), f"output step {idx} is not an object"
    missing = [f for f in OUTPUT_FIELDS if f not in item]
    assert not missing, f"output step {idx} missing fields: {missing}"
    tval = item.get("t", idx)
    tval = _as_number(tval, "t")
    assert int(tval) == idx, f"output step index mismatch: got {tval}, expected {idx}"
    norm = {"t": int(idx)}
    for field in OUTPUT_FIELDS:
        if field in DELTA_ARRAY_FIELDS:
            norm[field] = _as_vec(item[field], n_nodes, field)
        elif field == "h_next":
            norm[field] = _as_vec(item[field], 32, field)
        else:
            norm[field] = _as_number(item[field], field)
    return norm


def _extract_scenario_outputs(entry, n_ticks, n_nodes):
    assert isinstance(entry, dict), "scenario entry must be object"
    raw = entry.get("outputs")
    if raw is None and all(f in entry for f in OUTPUT_FIELDS):
        raw = entry
    assert raw is not None, "scenario entry missing outputs"
    if isinstance(raw, list):
        assert len(raw) == n_ticks, f"expected {n_ticks} outputs, got {len(raw)}"
        raw_steps = raw
    elif isinstance(raw, dict):
        field_arrays = {}
        for field in OUTPUT_FIELDS:
            assert field in raw, f"outputs missing field {field}"
            val = raw[field]
            if isinstance(val, list) and len(val) == n_ticks:
                field_arrays[field] = val
            else:
                raise ValueError(f"outputs[{field!r}] is not a length-{n_ticks} list")
        t_seq = raw.get("t")
        raw_steps = []
        for i in range(n_ticks):
            item = {field: field_arrays[field][i] for field in OUTPUT_FIELDS}
            if isinstance(t_seq, list) and len(t_seq) == n_ticks:
                item["t"] = t_seq[i]
            raw_steps.append(item)
    else:
        raise TypeError(f"unsupported outputs type: {type(raw).__name__}")
    return [_normalize_output_step(item, n_nodes, i) for i, item in enumerate(raw_steps)]


def _as_number(value, name):
    if isinstance(value, bool):
        raise TypeError(f"{name}: bool is not numeric")
    if isinstance(value, (int, float)):
        x = float(value)
    elif isinstance(value, (list, tuple)):
        assert len(value) == 1, f"{name}: expected scalar, got list len {len(value)}"
        return _as_number(value[0], name)
    else:
        raise TypeError(f"{name}: unsupported numeric type {type(value).__name__}")
    assert math.isfinite(x), f"{name}: non-finite value {x!r}"
    return x


def _as_vec(value, length, name):
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name}: expected list, got {type(value).__name__}")
    arr = np.asarray(value, dtype=np.float64)
    assert arr.size == length, f"{name}: expected {length} elements, got {arr.size}"
    arr = arr.reshape(length)
    assert np.all(np.isfinite(arr)), f"{name}: non-finite element"
    return arr


def _pick_direct_number(obj, keys):
    if not isinstance(obj, dict):
        return None
    for key in keys:
        if key in obj:
            val = obj[key]
            if isinstance(val, dict):
                nums = [
                    abs(float(v))
                    for v in val.values()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                ]
                if nums:
                    return float(max(nums))
            else:
                return abs(_as_number(val, key))
    for sub in ("summary", "metrics", "parity"):
        if isinstance(obj.get(sub), dict):
            got = _pick_direct_number(obj[sub], keys)
            if got is not None:
                return got
    vals = []
    for key, val in obj.items():
        if any(token in str(key).lower() for token in keys if isinstance(token, str)):
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                vals.append(abs(float(val)))
            elif isinstance(val, dict):
                vals.extend(
                    abs(float(v))
                    for v in val.values()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                )
    if vals:
        return float(max(vals))
    return None


def _extract_java_reported_max(scenario_entry):
    keys = (
        "max_abs_diff",
        "max_abs_diff_vs_expected",
        "max_abs_diff_all",
        "max_abs_diff_required",
        "max_abs_diff_by_field",
        "reported_max_abs_diff",
        "parity_max_abs_diff",
        "maxAbsDiff",
    )
    got = _pick_direct_number(scenario_entry, keys)
    assert got is not None, (
        f"Java scenario entry missing self-reported max_abs_diff; keys={sorted(scenario_entry.keys())}"
    )
    return float(got)


def _find_recursive_value(obj, candidate_keys):
    if isinstance(obj, dict):
        for key in candidate_keys:
            if key in obj:
                return obj[key]
        for val in obj.values():
            got = _find_recursive_value(val, candidate_keys)
            if got is not None:
                return got
    elif isinstance(obj, list):
        for val in obj:
            got = _find_recursive_value(val, candidate_keys)
            if got is not None:
                return got
    return None


def _extract_java_actor_param_count(java_out):
    val = _find_recursive_value(
        java_out,
        (
            "actor_param_count_java",
            "actor_param_count",
            "actor_params",
            "param_count",
            "parameter_count",
            "params",
        ),
    )
    assert val is not None, "Java output missing actor parameter count"
    num = _as_number(val, "actor_param_count")
    assert float(num).is_integer(), f"non-integer actor param count: {num!r}"
    return int(round(num))


def _extract_java_overall_pass(java_out):
    val = _find_recursive_value(
        java_out, ("overall_pass", "all_pass", "pass", "ok")
    )
    assert val is not None, "Java output missing overall_pass boolean"
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    raise TypeError(f"unsupported overall_pass type: {type(val).__name__}")


def _extract_latency_benchmark(java_out):
    raw = java_out.get("latency")
    assert isinstance(raw, dict), "Java output missing latency object"
    method = raw.get("method")
    if not (isinstance(method, str) and method):
        method_note = raw.get("method_note")
        if isinstance(method_note, str) and method_note:
            method = method_note
        else:
            method = "System.nanoTime warmed-up JVM"
    if isinstance(raw.get("benchmark"), dict):
        bench = raw["benchmark"]
    elif isinstance(raw.get("benchmark"), list):
        bench = {
            str(item.get("N")): item
            for item in raw["benchmark"]
            if isinstance(item, dict) and "N" in item
        }
    else:
        bench = {
            k: v
            for k, v in raw.items()
            if isinstance(v, dict)
        }
    if not isinstance(method, str):
        method = str(raw.get("method", "System.nanoTime warmed-up JVM"))

    expected_keys = [str(n) for n in NS]
    found = {}
    for n_nodes in NS:
        key = str(n_nodes)
        if key in bench:
            found[key] = bench[key]
        elif f"N{n_nodes}" in bench:
            found[key] = bench[f"N{n_nodes}"]
        else:
            raise KeyError(f"latency benchmark missing N={n_nodes}; keys={sorted(bench.keys())}")
    assert set(k for k, v in bench.items() if isinstance(v, dict)) == set(expected_keys), (
        f"latency benchmark N keys mismatch: {sorted(bench.keys())}"
    )
    normalized = {}
    for key in expected_keys:
        stats = found[key]
        assert isinstance(stats, dict), f"latency[{key}] is not an object"
        warmup = _metric_from_stats(stats, ("warmup_iters", "warmup_iterations", "warmup"), "warmup_iters")
        timed = _metric_from_stats(stats, ("timed_iters", "timed_iterations", "timed"), "timed_iters")
        assert int(round(warmup)) == 5000 and warmup == 5000.0, (
            f"latency[{key}].warmup_iters != 5000: {warmup!r}"
        )
        assert int(round(timed)) == 20000 and timed == 20000.0, (
            f"latency[{key}].timed_iters != 20000: {timed!r}"
        )
        mean = _metric_from_stats(stats, ("mean_ms", "meanMs", "mean"), "mean")
        p50 = _metric_from_stats(stats, ("p50_ms", "p50Ms", "p50"), "p50")
        p95 = _metric_from_stats(stats, ("p95_ms", "p95Ms", "p95"), "p95")
        p99 = _metric_from_stats(stats, ("p99_ms", "p99Ms", "p99"), "p99")
        amort = _metric_from_stats(
            stats, ("amortized_per64_ms", "amortizedPer64Ms", "amortized_per64"), "amortized_per64_ms"
        )
        for label, val in (
            ("mean", mean),
            ("p50", p50),
            ("p95", p95),
            ("p99", p99),
            ("amortized_per64_ms", amort),
        ):
            assert val > 0.0 and math.isfinite(val), f"latency[{key}].{label} must be positive finite"
        assert abs(amort - (mean / 64.0)) <= 1e-12, (
            f"latency[{key}].amortized_per64_ms={amort!r} != mean/64={mean / 64.0!r}"
        )
        assert p50 <= p95 <= p99, (
            f"latency[{key}] percentiles not ordered: p50={p50}, p95={p95}, p99={p99}"
        )
        max_metric = None
        for max_key in ("max_ms", "maxMs", "max"):
            if max_key in stats and stats[max_key] is not None:
                max_metric = _as_number(stats[max_key], f"latency[{key}].{max_key}")
                break
        if max_metric is not None:
            assert max_metric > 0.0 and math.isfinite(max_metric), (
                f"latency[{key}].max must be positive finite"
            )
            assert mean <= max_metric, (
                f"latency[{key}].mean={mean} > max={max_metric}"
            )
            assert p99 <= max_metric + 1e-9, (
                f"latency[{key}].p99={p99} > max={max_metric}"
            )
        normalized[key] = copy.deepcopy(stats)
    return str(method), normalized


def _metric_from_stats(stats, candidates, label):
    for key in candidates:
        if key in stats and stats[key] is not None:
            return _as_number(stats[key], label)
    raise KeyError(f"latency stats missing {label}; keys={sorted(stats.keys())}")


def _extract_step0_cases(java_out):
    raw = java_out.get("step0_zero_head_rpq")
    if raw is None:
        raw = java_out.get("step0_zero_head")
    assert raw is not None, "Java output missing step0_zero_head_rpq"
    cases = {}
    summary = {}

    def _add_case(cid, entry):
        cid = str(cid)
        assert cid not in cases, f"duplicate step0 case {cid}"
        assert isinstance(entry, dict), f"step0 case {cid} is not object"
        cases[cid] = entry

    if isinstance(raw, list):
        for entry in raw:
            assert isinstance(entry, dict), "step0 case entry not object"
            cid = entry.get("case_id", entry.get("id"))
            assert cid is not None, "step0 list entry missing case_id"
            _add_case(cid, entry)
    elif isinstance(raw, dict):
        if "cases" in raw:
            c = raw["cases"]
            if isinstance(c, dict):
                for cid, entry in c.items():
                    _add_case(cid, entry)
            elif isinstance(c, list):
                for entry in c:
                    assert isinstance(entry, dict)
                    cid = entry.get("case_id", entry.get("id"))
                    assert cid is not None
                    _add_case(cid, entry)
            else:
                raise TypeError("unsupported step0 cases container")
            for key, val in raw.items():
                if key != "cases":
                    summary[key] = val
        else:
            for key, val in raw.items():
                if isinstance(val, dict) and (
                    "outputs" in val
                    or "rb_base" in val
                    or "rb_eff" in val
                    or "delta_rb" in val
                ):
                    _add_case(key, val)
                else:
                    summary[key] = val
    else:
        raise TypeError("unsupported step0_zero_head_rpq container type")
    return cases, summary


def _case_output_block(case_entry):
    for key in ("outputs", "output", "result", "actual"):
        if isinstance(case_entry.get(key), dict):
            return case_entry[key]
    return case_entry


def _extract_recheck_expected(fixture_doc, zero_policy):
    cases = fixture_doc["step0_zero_head_rpq"]
    assert isinstance(cases, list), "fixture step0_zero_head_rpq must be a list"
    out = {}
    for case in cases:
        cid = str(case["case_id"])
        n_nodes = int(case["N"])
        b_cap = float(case["b_cap"])
        exp = compute_step0_zero_head(
            zero_policy,
            np.asarray(case["g"], dtype=np.float64),
            np.asarray(case["x"], dtype=np.float64),
            np.asarray(case["mask"], dtype=np.float64),
            b_cap,
            n_nodes,
        )
        out[cid] = {"case": case, "expected": exp}
    return out


def _extract_java_outputs_and_validate(java_out, fixture_doc, policy, zero_policy):
    fixture_scenarios = fixture_doc["scenarios"]
    assert isinstance(fixture_scenarios, list), "fixture scenarios must be a list"
    expected_sids = [str(sc["scenario_id"]) for sc in fixture_scenarios]
    assert len(expected_sids) == 16 and len(set(expected_sids)) == 16

    java_scenarios = java_out.get("scenarios")
    assert isinstance(java_scenarios, dict), "Java output scenarios must be an object map"
    assert set(java_scenarios.keys()) == set(expected_sids), (
        "Java scenario keys mismatch: "
        f"missing={sorted(set(expected_sids) - set(java_scenarios.keys()))}, "
        f"extra={sorted(set(java_scenarios.keys()) - set(expected_sids))}"
    )

    scenario_receipts = {}
    overall_by_field = {field: 0.0 for field in OUTPUT_FIELDS}
    n_scalar_values_checked = 0
    java_reported_consistency = True

    for sc in fixture_scenarios:
        sid = str(sc["scenario_id"])
        n_nodes = int(sc["N"])
        condition = str(sc["condition"])
        cadence = str(sc["cadence"])
        m_rb = int(sc["m_rb"])
        m_node = int(sc["m_node"])
        entry = java_scenarios[sid]
        java_steps = _extract_scenario_outputs(entry, TICKS, n_nodes)
        assert len(java_steps) == TICKS

        steps, traj_n, traj_cond = _get_trajectory_steps(fixture_doc, str(sc["trajectory_id"]))
        assert traj_n == n_nodes and traj_cond == condition
        ref_steps, _counts = compute_expected_steps(
            policy, steps, n_nodes, condition, m_rb, m_node
        )
        assert len(ref_steps) == TICKS

        field_max = {field: 0.0 for field in OUTPUT_FIELDS}
        for t in range(TICKS):
            jstep = java_steps[t]
            rstep = ref_steps[t]
            for field in SCALAR_OUTPUT_FIELDS:
                diff = abs(float(jstep[field]) - float(rstep[field]))
                field_max[field] = max(field_max[field], diff)
                n_scalar_values_checked += 1
            for field in DELTA_ARRAY_FIELDS:
                jv = np.asarray(jstep[field], dtype=np.float64)
                rv = np.asarray(rstep[field], dtype=np.float64)
                diff = float(np.max(np.abs(jv - rv))) if jv.size else 0.0
                field_max[field] = max(field_max[field], diff)
                n_scalar_values_checked += int(jv.size)
            jv = np.asarray(jstep["h_next"], dtype=np.float64)
            rv = np.asarray(rstep["h_next"], dtype=np.float64)
            diff = float(np.max(np.abs(jv - rv)))
            field_max["h_next"] = max(field_max["h_next"], diff)
            n_scalar_values_checked += int(jv.size)

        for field in OUTPUT_FIELDS:
            assert math.isfinite(field_max[field]), f"non-finite diff in {sid}.{field}"
            overall_by_field[field] = max(overall_by_field[field], field_max[field])

        max_required = max(field_max[field] for field in REQUIRED_GATE_FIELDS)
        max_all = max(field_max.values())
        scenario_pass = bool(all(field_max[field] < PARITY_TOL for field in OUTPUT_FIELDS))
        assert max_required < PARITY_TOL, (
            f"parity failure {sid}: required max_abs_diff={max_required:.6g} >= {PARITY_TOL}"
        )
        assert scenario_pass, f"parity failure {sid}: max_abs_diff={max_all:.6g} >= {PARITY_TOL}"

        reported = _extract_java_reported_max(entry)
        assert 0.0 <= reported < PARITY_TOL, (
            f"Java reported max_abs_diff fails gate for {sid}: {reported!r}"
        )
        reported_delta = abs(reported - max_all)
        if reported_delta > 1e-6:
            java_reported_consistency = False
        assert reported_delta <= 1e-6, (
            f"Java reported max_abs_diff vs Python recheck mismatch for {sid}: "
            f"reported={reported:.12g}, python={max_all:.12g}, delta={reported_delta:.3g}"
        )

        scenario_receipts[sid] = {
            "N": int(n_nodes),
            "condition": condition,
            "cadence": cadence,
            "m_rb": int(m_rb),
            "m_node": int(m_node),
            "ticks": int(TICKS),
            "java_reported_max_abs_diff": float(reported),
            "python_recheck_max_abs_diff_by_field": {
                field: float(field_max[field]) for field in OUTPUT_FIELDS
            },
            "python_recheck_max_required": float(max_required),
            "pass": bool(scenario_pass),
        }

    by_n = {}
    for n_nodes in NS:
        sids = [
            sid
            for sid, rec in scenario_receipts.items()
            if int(rec["N"]) == int(n_nodes)
        ]
        assert len(sids) == 4, f"expected 4 scenarios for N={n_nodes}, got {len(sids)}"
        field_max_n = {field: 0.0 for field in OUTPUT_FIELDS}
        for sid in sids:
            fields = scenario_receipts[sid]["python_recheck_max_abs_diff_by_field"]
            for field in OUTPUT_FIELDS:
                field_max_n[field] = max(field_max_n[field], float(fields[field]))
        max_req_n = max(field_max_n[field] for field in REQUIRED_GATE_FIELDS)
        pass_n = bool(all(field_max_n[field] < PARITY_TOL for field in OUTPUT_FIELDS))
        assert pass_n, f"parity failure for N={n_nodes}: max={max(field_max_n.values())}"
        by_n[str(n_nodes)] = {
            "max_abs_diff_by_field": field_max_n,
            "max_abs_diff_required": float(max_req_n),
            "pass": pass_n,
        }

    all_below = bool(
        all(field_max < PARITY_TOL for field_max in overall_by_field.values())
        and all(rec["pass"] for rec in scenario_receipts.values())
        and all(rec["pass"] for rec in by_n.values())
    )
    assert all_below, f"overall parity gate failed: {overall_by_field}"

    # Step-0 zero-head cases: fresh Python recomputation versus Java outputs.
    java_cases, java_summary = _extract_step0_cases(java_out)
    fresh_cases = _extract_recheck_expected(fixture_doc, zero_policy)
    expected_case_ids = set(fresh_cases.keys())
    assert expected_case_ids == {f"N{n}_Cond{c}" for n in NS for c in CONDITIONS}
    assert set(java_cases.keys()) == expected_case_ids, (
        "Java step0 case keys mismatch: "
        f"missing={sorted(expected_case_ids - set(java_cases.keys()))}, "
        f"extra={sorted(set(java_cases.keys()) - expected_case_ids)}"
    )

    step0_details = []
    step0_max_actions = 0.0
    step0_max_h = 0.0
    step0_n_values = 0
    for cid in sorted(expected_case_ids):
        case = fresh_cases[cid]["case"]
        exp = fresh_cases[cid]["expected"]
        n_nodes = int(case["N"])
        entry = java_cases[cid]
        block = _case_output_block(entry)
        missing = [f for f in STEP0_EXPECTED_FIELDS if f not in block]
        assert not missing, f"Java step0 case {cid} missing fields: {missing}"
        java_vals = {}
        for field in ("rb_base", "rb_eff", "delta_rb", "delta_rb_exec"):
            java_vals[field] = _as_number(block[field], f"{cid}.{field}")
        java_vals["delta_n"] = _as_vec(block["delta_n"], n_nodes, f"{cid}.delta_n")
        java_vals["delta_b"] = _as_vec(block["delta_b"], n_nodes, f"{cid}.delta_b")
        java_vals["h_next"] = _as_vec(block["h_next"], 32, f"{cid}.h_next")
        if "mu_rb" in block:
            assert _as_number(block["mu_rb"], f"{cid}.mu_rb") == 0.0, (
                f"Java step0 {cid}.mu_rb must be exact 0.0"
            )

        actions_diffs = []
        for field in ("rb_base", "rb_eff", "delta_rb", "delta_rb_exec"):
            actions_diffs.append(abs(float(java_vals[field]) - float(exp[field])))
            step0_n_values += 1
        for field in ("delta_n", "delta_b"):
            jv = java_vals[field]
            rv = np.asarray(exp[field], dtype=np.float64)
            actions_diffs.append(float(np.max(np.abs(jv - rv))) if jv.size else 0.0)
            step0_n_values += int(jv.size)
        max_actions = float(max(actions_diffs)) if actions_diffs else 0.0
        h_diff = abs(float(np.max(np.abs(java_vals["h_next"] - np.asarray(exp["h_next"], dtype=np.float64)))))
        step0_n_values += 32
        assert max_actions == 0.0, f"Java step0 {cid} action diff not exact 0.0: {max_actions!r}"
        assert h_diff < PARITY_TOL, f"Java step0 {cid} h_next diff {h_diff:.6g} >= {PARITY_TOL}"

        reported_actions = _pick_direct_number(
            entry,
            (
                "max_abs_diff_actions",
                "max_abs_diff_action",
                "actions_max_abs_diff",
            ),
        )
        reported_h = _pick_direct_number(
            entry,
            (
                "max_abs_diff_h_next",
                "h_next_max_abs_diff",
            ),
        )
        if reported_actions is not None:
            assert reported_actions == 0.0, (
                f"Java-reported step0 {cid} max_abs_diff_actions != 0.0: {reported_actions!r}"
            )
        if reported_h is not None:
            assert reported_h < PARITY_TOL, (
                f"Java-reported step0 {cid} max_abs_diff_h_next >= {PARITY_TOL}: {reported_h!r}"
            )
        step0_max_actions = max(step0_max_actions, max_actions)
        step0_max_h = max(step0_max_h, h_diff)
        step0_details.append(
            {
                "case_id": cid,
                "N": int(n_nodes),
                "condition": str(case["condition"]),
                "max_abs_diff_actions": float(max_actions),
                "max_abs_diff_h_next": float(h_diff),
                "java_reported_max_abs_diff_actions": reported_actions,
                "java_reported_max_abs_diff_h_next": reported_h,
                "pass": bool(max_actions == 0.0 and h_diff < PARITY_TOL),
            }
        )

    assert step0_max_actions == 0.0, f"step0 overall action diff != 0.0: {step0_max_actions!r}"
    assert step0_max_h < PARITY_TOL, f"step0 overall h_next diff >= {PARITY_TOL}: {step0_max_h:.6g}"
    for key in ("max_abs_diff_actions", "max_abs_diff_action", "actions_max_abs_diff"):
        if key in java_summary:
            val = _as_number(java_summary[key], f"step0 summary {key}")
            assert val == 0.0, f"Java step0 summary {key} != 0.0: {val!r}"
    for key in ("max_abs_diff_h_next", "h_next_max_abs_diff"):
        if key in java_summary:
            val = _as_number(java_summary[key], f"step0 summary {key}")
            assert val < PARITY_TOL, f"Java step0 summary {key} >= {PARITY_TOL}: {val!r}"

    parity = {
        "all_below_1e6": bool(all_below),
        "max_abs_diff_overall_by_field": {
            field: float(overall_by_field[field]) for field in OUTPUT_FIELDS
        },
        "by_N": by_n,
        "scenarios": scenario_receipts,
        "step0_zero_head_rpq": {
            "pass": bool(step0_max_actions == 0.0 and step0_max_h < PARITY_TOL),
            "cases_count": int(len(step0_details)),
            "max_abs_diff_actions": float(step0_max_actions),
            "max_abs_diff_h_next": float(step0_max_h),
            "n_scalar_values_checked": int(step0_n_values),
            "details": step0_details,
        },
        "python_independent_recheck": {
            "n_scalar_values_checked": int(n_scalar_values_checked),
            "all_pass": bool(all_below and step0_max_actions == 0.0 and step0_max_h < PARITY_TOL),
            "max_abs_diff": float(max(overall_by_field.values())),
        },
    }
    latency_method, latency_benchmark = _extract_latency_benchmark(java_out)
    return {
        "parity": parity,
        "latency_method": latency_method,
        "latency_benchmark": latency_benchmark,
        "java_reported_consistency": bool(java_reported_consistency),
        "step0_n_values": int(step0_n_values),
    }


def main():
    print("[java-parity] start", flush=True)
    assert JAVAC.is_file(), f"repo-local javac missing: {JAVAC}"
    assert JAVA.is_file(), f"repo-local java missing: {JAVA}"

    ckpt = verify_checkpoint()
    doc = ckpt["doc"]
    print(
        f"[java-parity] checkpoint ok sha={ckpt['sha256'][:12]} bytes={ckpt['bytes']} "
        f"params={ckpt['actor_param_count']}",
        flush=True,
    )

    policy, pol_info = load_policy_torch_free(CKPT_PATH)
    assert pol_info.get("format") == "json"
    zero_policy, _zero_doc = make_zero_head_policy(policy, doc)
    print("[java-parity] torch-free pure-NumPy policy loaded", flush=True)

    fixture_doc = build_fixtures(
        policy, zero_policy, doc, ckpt["sha256"], ckpt["actor_param_count"]
    )
    fixture_sha, fixture_bytes = _strict_json_write(FIXTURES_PATH, fixture_doc)
    print(
        f"[java-parity] fixtures written path={_relpath(FIXTURES_PATH)} "
        f"bytes={fixture_bytes} sha={fixture_sha[:12]}",
        flush=True,
    )

    # Verify Java bridge sources exist.
    for name in REQUIRED_JAVA_FILES + [README_FILE]:
        p = JAVA_BRIDGE_DIR / name
        assert p.is_file(), f"missing Java bridge file: {p}"
    all_java_files = sorted(JAVA_BRIDGE_DIR.glob("*.java"))
    for name in REQUIRED_JAVA_FILES:
        assert (JAVA_BRIDGE_DIR / name) in all_java_files, f"required source not in glob: {name}"
    java_source_hashes = [
        {
            "path": _relpath(p),
            "sha256": _sha256_file(p),
            "bytes": int(p.stat().st_size),
        }
        for p in all_java_files
    ]
    print(f"[java-parity] Java sources present count={len(all_java_files)}", flush=True)

    # Capture tool versions (read-only).
    javac_ver_res = _run_cmd([JAVAC, "-version"], timeout=120)
    assert javac_ver_res["returncode"] == 0, f"javac -version failed: {javac_ver_res}"
    java_ver_res = _run_cmd([JAVA, "-version"], timeout=120)
    assert java_ver_res["returncode"] == 0, f"java -version failed: {java_ver_res}"
    javac_version = (javac_ver_res["stdout"] + javac_ver_res["stderr"]).strip()
    java_version = (java_ver_res["stdout"] + java_ver_res["stderr"]).strip()
    assert javac_version, "empty javac -version output"
    assert java_version, "empty java -version output"

    # Clean only compiled .class artifacts under v2/java_bridge/build.
    JAVA_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    for cls in JAVA_BUILD_DIR.rglob("*.class"):
        cls.unlink()
    for d in sorted(
        [d for d in JAVA_BUILD_DIR.rglob("*") if d.is_dir()],
        key=lambda p: len(p.parts),
        reverse=True,
    ):
        try:
            d.rmdir()
        except OSError:
            pass

    compile_cmd = [str(JAVAC), "-Xlint:all", "-d", str(JAVA_BUILD_DIR)] + [
        str(p) for p in all_java_files
    ]
    compile_res = _run_cmd(compile_cmd, timeout=600)
    compile_combined = (compile_res["stdout"] or "") + (
        ("\n" if compile_res["stdout"] and compile_res["stderr"] else "")
        + (compile_res["stderr"] or "")
    )
    warnings_count = len(re.findall(r"(?i)\bwarning\b", compile_combined))
    errors_count = len(re.findall(r"(?i)\berror\b", compile_combined))
    assert compile_res["returncode"] == 0, (
        f"javac failed rc={compile_res['returncode']}: {compile_combined}"
    )
    assert warnings_count == 0 and errors_count == 0, (
        f"javac emitted warnings/errors (warnings={warnings_count}, errors={errors_count}): "
        f"{compile_combined}"
    )
    print(
        f"[java-parity] compile ok rc=0 wall={compile_res['wall_s']:.3f}s "
        f"warnings={warnings_count}",
        flush=True,
    )

    temp_dir = Path(os.environ.get("TEMP") or tempfile.gettempdir()) / "opencode"
    temp_dir.mkdir(parents=True, exist_ok=True)
    java_out_path = temp_dir / "v2_java_bridge_verify_java.json"
    if java_out_path.exists():
        java_out_path.unlink()
    try:
        java_out_path.resolve().relative_to(ROOT)
    except ValueError:
        pass
    else:
        raise AssertionError(f"temp Java output path must be outside repo: {java_out_path}")

    java_cmd = [
        str(JAVA),
        "-cp",
        str(JAVA_BUILD_DIR),
        "VerifyJavaParity",
        "--weights",
        str(CKPT_PATH),
        "--fixtures",
        str(FIXTURES_PATH),
        "--out",
        str(java_out_path),
    ]
    java_res = _run_cmd(java_cmd, timeout=600)
    assert java_res["returncode"] == 0, (
        f"VerifyJavaParity failed rc={java_res['returncode']}: "
        f"stdout={java_res['stdout']!r} stderr={java_res['stderr']!r}"
    )
    assert java_out_path.is_file(), f"Java output not written: {java_out_path}"
    java_raw = java_out_path.read_bytes()
    java_out_sha = _sha256_bytes(java_raw)
    java_out_bytes = len(java_raw)
    java_out = _strict_json_loads(java_raw.decode("utf-8"))
    assert isinstance(java_out, dict), "Java output root must be a JSON object"
    java_overall_pass = _extract_java_overall_pass(java_out)
    assert java_overall_pass is True, f"Java overall_pass is not true: {java_overall_pass!r}"
    java_actor_param_count = _extract_java_actor_param_count(java_out)
    assert java_actor_param_count == EXPECTED_ACTOR_PARAM_COUNT, (
        f"Java actor param count mismatch: got {java_actor_param_count}, "
        f"expected {EXPECTED_ACTOR_PARAM_COUNT}"
    )
    java_actor_param_python_fixture = _find_recursive_value(
        java_out, ("actor_param_count_python_fixture",)
    )
    if java_actor_param_python_fixture is not None:
        assert int(round(_as_number(java_actor_param_python_fixture, "fixture_actor_param_count"))) == EXPECTED_ACTOR_PARAM_COUNT
    java_receipt_wall_s = _as_number(
        java_out.get("wall_s", java_res["wall_s"]), "java_receipt_wall_s"
    )
    # If Java reports checkpoint metadata, it must match the pinned values.
    java_ckpt_info = _find_recursive_value(java_out, ("checkpoint",))
    if isinstance(java_ckpt_info, dict):
        if "sha256" in java_ckpt_info:
            assert str(java_ckpt_info["sha256"]) == EXPECTED_CKPT_SHA256, (
                "Java-reported checkpoint sha256 mismatch"
            )
        if "bytes" in java_ckpt_info:
            assert int(_as_number(java_ckpt_info["bytes"], "checkpoint.bytes")) == EXPECTED_CKPT_BYTES
        if "sha256_self" in java_ckpt_info:
            assert str(java_ckpt_info["sha256_self"]) == EXPECTED_SHA256_SELF, (
                "Java-reported sha256_self mismatch"
            )
    print(
        f"[java-parity] Java verify ok rc=0 wall={java_res['wall_s']:.3f}s "
        f"output_bytes={java_out_bytes}",
        flush=True,
    )

    # Re-read the fixture file from disk so the independent recheck starts from
    # the persisted inputs, not just the in-memory construction.
    persisted_fixture_raw = FIXTURES_PATH.read_bytes()
    persisted_fixture_sha = _sha256_bytes(persisted_fixture_raw)
    assert persisted_fixture_sha == fixture_sha
    fixture_doc_disk = _strict_json_loads(persisted_fixture_raw.decode("utf-8"))
    recheck = _extract_java_outputs_and_validate(
        java_out, fixture_doc_disk, policy, zero_policy
    )
    print(
        "[java-parity] independent NumPy recheck ok "
        f"scenarios={len(recheck['parity']['scenarios'])} "
        f"scalars={recheck['parity']['python_independent_recheck']['n_scalar_values_checked']} "
        f"max_abs_diff={recheck['parity']['python_independent_recheck']['max_abs_diff']:.3e}",
        flush=True,
    )

    script_path = Path(__file__).resolve()
    script_bytes = script_path.read_bytes()
    script_sha = _sha256_bytes(script_bytes)
    wall_s = float(time.perf_counter() - _T0)

    checks = {
        "checkpoint_file_sha256": bool(ckpt["sha256"] == EXPECTED_CKPT_SHA256),
        "checkpoint_bytes": bool(ckpt["bytes"] == EXPECTED_CKPT_BYTES),
        "checkpoint_sha256_self": bool(ckpt["sha256_self"] == EXPECTED_SHA256_SELF),
        "checkpoint_param_count": bool(ckpt["actor_param_count"] == EXPECTED_ACTOR_PARAM_COUNT),
        "checkpoint_param_breakdown": bool(ckpt["param_breakdown"] == EXPECTED_PARAM_BREAKDOWN),
        "fixture_deterministic_synthetic": True,
        "fixture_strict_json": True,
        "java_sources_present": True,
        "javac_returncode_zero": bool(compile_res["returncode"] == 0),
        "javac_zero_warnings_errors": bool(warnings_count == 0 and errors_count == 0),
        "java_returncode_zero": bool(java_res["returncode"] == 0),
        "java_output_strict_json": True,
        "java_actor_param_count": bool(java_actor_param_count == EXPECTED_ACTOR_PARAM_COUNT),
        "java_overall_pass": bool(java_overall_pass is True),
        "parity_all_scenarios_below_1e6": bool(recheck["parity"]["all_below_1e6"]),
        "step0_zero_head_actions_exact_zero": bool(
            recheck["parity"]["step0_zero_head_rpq"]["max_abs_diff_actions"] == 0.0
        ),
        "step0_zero_head_h_next_below_1e6": bool(
            recheck["parity"]["step0_zero_head_rpq"]["max_abs_diff_h_next"] < PARITY_TOL
        ),
        "python_independent_recheck": bool(
            recheck["parity"]["python_independent_recheck"]["all_pass"]
        ),
        "java_reported_consistency": bool(recheck["java_reported_consistency"]),
        "latency_object_valid": True,
    }
    assert all(bool(v) for v in checks.values()), f"check summary has false values: {checks}"

    receipt = {
        "module": "v2_java_bridge_parity_receipt",
        "version": "1.0",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": float(wall_s),
        "provenance": {
            "agent": "bf-work-impl-b",
            "model": "opencode-go/deepseek-v4.1-flash",
            "script": _relpath(script_path),
            "commands": [
                subprocess.list2cmdline([str(x) for x in javac_ver_res["cmd"]]),
                subprocess.list2cmdline([str(x) for x in java_ver_res["cmd"]]),
                subprocess.list2cmdline(compile_res["cmd"]),
                subprocess.list2cmdline(java_res["cmd"]),
            ],
            "inputs": [
                {
                    "path": _relpath(CKPT_PATH),
                    "sha256": ckpt["sha256"],
                    "bytes": int(ckpt["bytes"]),
                },
                {
                    "path": _relpath(FIXTURES_PATH),
                    "sha256": fixture_sha,
                    "bytes": int(fixture_bytes),
                },
                {
                    "path": _relpath(script_path),
                    "sha256": script_sha,
                    "bytes": int(len(script_bytes)),
                },
            ],
            "synthetic_fixture_seed": int(SEED),
            "external_dataset_access": False,
            "note": "Synthetic fixtures only; no external dataset paths accessed.",
        },
        "toolchain": {
            "javac_path": str(JAVAC),
            "javac_version": javac_version,
            "java_path": str(JAVA),
            "java_version": java_version,
            "compile_returncode": int(compile_res["returncode"]),
            "compile_stdout": compile_res["stdout"],
            "compile_stderr": compile_res["stderr"],
            "warnings_count": int(warnings_count),
            "compile_wall_s": float(compile_res["wall_s"]),
            "java_returncode": int(java_res["returncode"]),
            "java_stdout": java_res["stdout"],
            "java_stderr": java_res["stderr"],
            "java_wall_s": float(java_res["wall_s"]),
        },
        "checkpoint": {
            "path": _relpath(CKPT_PATH),
            "sha256": ckpt["sha256"],
            "bytes": int(ckpt["bytes"]),
            "sha256_self": ckpt["sha256_self"],
            "actor_param_count_python": int(ckpt["actor_param_count"]),
            "actor_param_count_java": int(java_actor_param_count),
            "param_breakdown": {
                k: int(v) for k, v in ckpt["param_breakdown"].items()
            },
        },
        "fixtures": {
            "path": _relpath(FIXTURES_PATH),
            "sha256": fixture_sha,
            "bytes": int(fixture_bytes),
            "seed": int(SEED),
            "trajectories": int(len(fixture_doc_disk["trajectories"])),
            "scenarios": int(len(fixture_doc_disk["scenarios"])),
            "ticks_per_scenario": int(TICKS),
            "Ns": [int(n) for n in NS],
            "conditions": list(CONDITIONS),
            "cadences": {
                "M64": {"m_rb": 64, "m_node": 64},
                "M1": {"m_rb": 1, "m_node": 1},
            },
            "step0_cases": int(len(fixture_doc_disk["step0_zero_head_rpq"])),
            "scratch_exclude_from_commit": True,
        },
        "parity": recheck["parity"],
        "latency": {
            "method": recheck["latency_method"],
            "benchmark": recheck["latency_benchmark"],
            "source": (
                "VerifyJavaParity warmed-up JVM; 5000 warmup + 20000 timed; "
                "System.nanoTime; amortized_per64=mean/64"
            ),
        },
        "java_verify_receipt": {
            "path_temp": str(java_out_path),
            "sha256": java_out_sha,
            "bytes": int(java_out_bytes),
            "overall_pass": bool(java_overall_pass),
            "wall_s": float(java_receipt_wall_s),
        },
        "input_sha256": {
            "checkpoint": ckpt["sha256"],
            "fixtures": fixture_sha,
            "python_script": script_sha,
            "java_sources": java_source_hashes,
        },
        "checks": checks,
        "defects": [],
    }
    receipt_sha, receipt_bytes = _strict_json_write(RECEIPT_PATH, receipt)
    print(
        f"[java-parity] receipt written path={_relpath(RECEIPT_PATH)} "
        f"bytes={receipt_bytes} sha={receipt_sha[:12]} wall_s={wall_s:.3f}",
        flush=True,
    )
    print(
        f"[java-parity] PASS wall_s={wall_s:.3f} "
        f"max_abs_diff={recheck['parity']['python_independent_recheck']['max_abs_diff']:.3e} "
        f"step0_actions={recheck['parity']['step0_zero_head_rpq']['max_abs_diff_actions']:.3e}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
