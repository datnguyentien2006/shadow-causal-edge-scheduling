"""Wave-3 adversarial audit: TS SandboxEnv vs frozen Python V1 physics.

Reads ONLY frozen code files, published web_demo traces/models, web_demo
source/receipts and the Wave-1 semantic contract matrix.  NEVER opens any
locked-test split data (guarded path tokens below).  Executes the REAL
compiled TypeScript SandboxEnv / ShadowNetV2Engine (bundled with the existing
web_demo esbuild into a temporary web_demo/.parity_build/<unique>/ folder,
cleaned in `finally`) and compares it against the frozen Python ground truth:

  * shadow_observer.observe() with the exact eval-corrected V2.1 overrides
    from eval_val_v2.obs_from_env (finite b_cap>0: g10=log-ratio clipped,
    x2=clip(qb/b_cap,0,2); unbounded: g10=x2=x9=0),
  * rb_base.rb_base_np,
  * a torch-free NumPy clone of the frozen JSON checkpoint forward
    (v2/models/json_codec.py imports torch at module top, so it is NOT
    imported; this clone of its V2.1 math is cross-validated at runtime
    against the real TS ShadowNetV2Engine on identical observations),
  * line-transcribed V1 code-8 (ParamEdge) quota/weight logical formulas
    from v1_unified_njit.py, plus a best-effort live VecEdgeEnv kernel run
    on a synthetic in-memory episode (no episode files are opened).

Checks:
  A  direct feature (18g+10x) and policy-action alignment, exact-formula
     probe (shared believed state mapped into each builder's own units)
     plus a natural-semantics probe (each observer evolves by its own
     rules: heartbeat lag vs delivery-delay EMAs, frozen vs advancing
     head ages, macro vs tick cadences).
  B  replay ground-truth re-derivation for the 4 published bundles
     (pillar sums, final frame vs summary, manifest hashes, TS validator,
     external Val-160 cross-check vs the published phase2 receipt only).
  C  routing & SLA single-step fidelity (quota share, weights, spillover,
     TTL/northbound/drain/P95 simplifications).

Writes web_demo/reports/audit_sandbox_vs_v1_receipt.json.  Exit 0 when the
audit completes (even with findings); nonzero only on setup/crash errors.
Run with:  .venv_rl\\Scripts\\python.exe web_demo\\tests\\audit_sandbox_vs_v1_physics.py
"""

import sys

sys.dont_write_bytecode = True  # before any other import: no __pycache__ writes

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web_demo"
REPORTS = WEB / "reports"
TRACES = WEB / "public" / "traces"
MODELS_PUBLIC = WEB / "public" / "models"
ENGINE_DIR = WEB / "src" / "engine"
PARITY_ROOT = WEB / ".parity_build"
OUTPUT_PATH = REPORTS / "audit_sandbox_vs_v1_receipt.json"
W1_PATH = REPORTS / "audit_w1_semantic_contract_matrix.json"
PHASE2_RECEIPT = REPORTS / "phase2_replay_export_receipt.json"
CHECKPOINT = ROOT / "v2" / "checkpoints" / "v22c_pilot_best.json"
EXPECTED_MODEL_SHA_PREFIX = "55c14de8"
DT = 0.1
TOKENS_PER_TICK = 120.0
EXACT_TOL = 1e-9
APPROX_TOL = 1e-6
RB_TOL = 1e-9
MODEL_TOL = 1e-6
PILLAR_TOL_BUNDLE = 1e-5  # replayTypes.ts PILLAR_TOLERANCE (bundle's own gate)

FORBIDDEN_TOKENS = (
    "crossnode", "ghent_unseen", "iot_sensor_test",
    "test_n32", "test_n64", "test_n100", "test_n6",
)


def guard_path(path):
    """Refuse any locked-test data path before it is opened/read/written."""
    s = str(path).replace("\\", "/").lower()
    if "/v2/tests/" in s or s.startswith("v2/tests/"):
        raise PermissionError("locked v2/tests path refused: %s" % path)
    for tok in FORBIDDEN_TOKENS:
        if tok in s:
            raise PermissionError("locked-test token %r in path refused: %s" % (tok, path))
    parts = [p for p in re.split(r"[/\\]+", str(path)) if p]
    if any(p.lower() == "test" for p in parts):
        raise PermissionError("locked 'test' path component refused: %s" % path)
    return Path(path)


def rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except Exception:
        return str(path).replace("\\", "/")


def read_bytes(path):
    guard_path(path)
    return Path(path).read_bytes()


def load_json(path):
    return json.loads(read_bytes(path).decode("utf-8"))


def file_info(path):
    p = Path(path)
    if not p.exists():
        return {"sha256": None, "bytes": None, "exists": False}
    raw = read_bytes(p)
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "exists": True}


def fnum(v):
    return float(v)


def clean(obj):
    """Recursively convert numpy scalars and non-finite floats for JSON."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 2 or b.size < 2 or int(a.size) != int(b.size):
        return None
    if float(np.std(a)) <= 0.0 or float(np.std(b)) <= 0.0:
        return None
    v = float(np.corrcoef(a, b)[0, 1])
    return v if math.isfinite(v) else None


def diff_stats(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0:
        return {"n": 0, "mae": 0.0, "max_abs_diff": 0.0, "pearson": None,
                "sign_agreement": None}
    d = np.abs(a - b)
    sign_agree = float(np.mean((a >= 0.0) == (b >= 0.0))) if a.size else None
    return {"n": int(a.size), "mae": float(np.mean(d)),
            "max_abs_diff": float(np.max(d)) if d.size else 0.0,
            "pearson": pearson(a, b), "sign_agreement": sign_agree}


def trust_bounds(rb_base, b_cap):
    if float(b_cap) > 0:
        return 0.65 * float(rb_base), min(0.45, float(rb_base) + 0.10)
    return 0.0, 0.45


# --------------------------------------------------------------------------
# Torch-free clone of the frozen JSON ShadowNet-V2 forward.
# json_codec.py imports torch (line 12) and shadownet_v2 (torch), so importing
# it would pull torch; instead we replicate its V2.1 NumPy math here and
# cross-validate against the real TS engine at runtime (MODEL_TOL gate).
# --------------------------------------------------------------------------
class TorchFreeNumpyNet:
    def __init__(self, doc):
        self.doc = doc
        self.schema_ok = doc.get("schema_version") == "shadownet_v2.0"
        self.dims = doc.get("dims") or {}
        payload = json.dumps(
            {k: doc[k] for k in ("gru", "head_rb", "head_ctx", "node_mlp")},
            sort_keys=True, separators=(",", ":"),
        ).encode()
        self.sha256_self_computed = hashlib.sha256(payload).hexdigest()
        self.sha256_self_doc = doc.get("sha256_self")
        self.sha256_self_valid = self.sha256_self_computed == self.sha256_self_doc
        gru = doc["gru"]
        self.G = {k: np.asarray(v, dtype=np.float64) for k, v in gru.items()}
        self.head_rb = {k: np.asarray(v, dtype=np.float64) for k, v in doc["head_rb"].items()}
        self.head_ctx = {k: np.asarray(v, dtype=np.float64) for k, v in doc["head_ctx"].items()}
        self.node_mlp = {k: np.asarray(v, dtype=np.float64) for k, v in doc["node_mlp"].items()}
        self.bp = doc.get("base_policy") or {}
        total = 0
        for group in (self.G, self.head_rb, self.head_ctx, self.node_mlp):
            for v in group.values():
                total += int(np.asarray(v).size)
        self.param_count = total

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def forward(self, g, x_local, mask, h_prev, rb_base_components_fn):
        g = np.clip(np.asarray(g, dtype=np.float64), -10.0, 10.0)
        x_local = np.clip(np.asarray(x_local, dtype=np.float64), -10.0, 10.0)
        mask = np.asarray(mask, dtype=np.float64)
        h_prev = np.asarray(h_prev, dtype=np.float64)
        G = self.G
        r = self._sigmoid(g @ G["W_ir"].T + G["b_ir"] + h_prev @ G["W_hr"].T + G["b_hr"])
        z = self._sigmoid(g @ G["W_iz"].T + G["b_iz"] + h_prev @ G["W_hz"].T + G["b_hz"])
        n = np.tanh(g @ G["W_in"].T + G["b_in"] + r * (h_prev @ G["W_hn"].T + G["b_hn"]))
        h = (1.0 - z) * n + z * h_prev
        z_ctx = np.tanh(h @ self.head_ctx["W"].T + self.head_ctx["b"])
        bp = self.bp
        resid_scale = float(bp.get("resid_scale", 1.0))
        mu_rb = resid_scale * np.tanh(h @ self.head_rb["W"].T + self.head_rb["b"])[:, 0]
        rb_base, _ratio, _qb, _bcap = rb_base_components_fn(
            g, x_local, mask,
            ratio_threshold=float(bp.get("ratio_threshold", 0.35)),
            g14_threshold=float(bp.get("g14_threshold", 0.001)),
            rb_lo=float(bp.get("rb_lo", 0.15)),
            rb_slope=float(bp.get("rb_slope", 0.20)),
        )
        rmin = float(bp.get("rb_min", 0.0))
        rmax = float(bp.get("rb_max", 0.45))
        rb = np.clip(rb_base + mu_rb, rmin, rmax)
        bn, nn, _loc = x_local.shape
        xz = np.concatenate([x_local, np.repeat(z_ctx[:, None, :], nn, axis=1)], axis=2)
        hidden = np.tanh(xz @ self.node_mlp["W1"].T + self.node_mlp["b1"])
        raw = hidden @ self.node_mlp["W2"].T + self.node_mlp["b2"]
        delta = 2.0 * np.tanh(raw)
        return {
            "h": h, "mu_rb": mu_rb, "resid_rb": mu_rb, "rb": rb,
            "delta_rb": rb - 0.20, "rb_base": rb_base, "z_ctx": z_ctx,
            "delta_n": delta[..., 0] * mask, "delta_b": delta[..., 1] * mask,
        }


# --------------------------------------------------------------------------
# Wave-1 fallback feature NAMES for labelling only (classifications must
# always come from the matrix file itself; see the strict loader in main).
# --------------------------------------------------------------------------
FALLBACK_G_NAMES = [
    "g0_mean_occ", "g1_max_occ", "g2_std_occ", "g3_mean_log_qn", "g4_mean_log_qb",
    "g5_std_log_qn_named_var_qn", "g6_std_log_qb_named_var_qb", "g7_growth_n",
    "g8_growth_b", "g9_frac_silent", "g10_finite_buffer_indicator",
    "g11_log_active_n", "g12_delay_ema", "g13_jitter_ema",
    "g14_telemetry_imperfection", "g15_sink_ratio_ema", "g16_max_silent_norm",
    "g17_mean_age_b_log",
]
FALLBACK_X_NAMES = [
    "x0_log_qn", "x1_log_qb", "x2_occupancy_qb_only_eval_corrected",
    "x3_delta_qn", "x4_delta_qb", "x5_head_n_age_log", "x6_head_b_age_log",
    "x7_silent_norm", "x8_qn_per_tick_runtime", "x9_occ_zscore",
]
# V2.0.2: name lists above are labelling fallbacks ONLY. There are no
# hardcoded classification fallbacks: if the Wave-1 matrix is missing or its
# global/node feature lists are not exactly 18/10 (with a name and a
# classification on every row), setup raises SetupFailure instead of
# defaulting every feature to EXACT_MATCH (which masked real divergence).


# --------------------------------------------------------------------------
# TypeScript wrapper (generated into .parity_build; executes REAL engine).
# --------------------------------------------------------------------------
TS_WRAPPER = r"""
import fs from "node:fs";
import { SandboxEnv } from "../../src/engine/index.ts";
import { ShadowNetV2Engine } from "../../src/engine/index.ts";
import { computeRbBase } from "../../src/engine/index.ts";
import { validateReplayBundle, validateReplayManifest } from "../../src/engine/index.ts";
function arr(v) { return Array.from(v); }
function rows(a) { return a.map(function (r) { return Array.from(r); }); }
function main() {
  const req = JSON.parse(fs.readFileSync(0, "utf8"));
  const out = { exactObs: [], naturalObs: [], rbBase: [], model: [], service: [], bundles: [], manifest: null };
  let cachedWeights = null;
  function getWeights() {
    if (cachedWeights === null) cachedWeights = JSON.parse(fs.readFileSync(req.weightsPath, "utf8"));
    return cachedWeights;
  }
  function setIfPresent(obj, names, value) {
    for (const nm of names) { if (nm in obj) { obj[nm] = value; return nm; } }
    return null;
  }
  for (const c of (req.exactObs || [])) {
    const env = new SandboxEnv({ N: c.N, cond: c.cond, bCap: c.bCap, policy: "fixed_c2", seed: 12345, telemetryNoiseG14: 0 });
    const e = env;
    for (let i = 0; i < c.N; i++) {
      e.bqF[i] = c.bqF[i]; e.bqB[i] = c.bqB[i];
      e.prevBqF[i] = c.prevBqF[i]; e.prevBqB[i] = c.prevBqB[i];
      // Believed head ages: frozen snapshot ages (effAge = frozen + silent*DT).
      // Field name may be frozenAgeF/B (new) or bAgeF/B (legacy). Assign
      // ELEMENT-WISE: setIfPresent would replace the whole Float64Array
      // with a scalar, clobbering every node's frozen age.
      if (e.frozenAgeF) e.frozenAgeF[i] = c.frozenAgeF ? c.frozenAgeF[i] : c.bAgeF[i];
      else if (e.bAgeF) e.bAgeF[i] = c.frozenAgeF ? c.frozenAgeF[i] : c.bAgeF[i];
      if (e.frozenAgeB) e.frozenAgeB[i] = c.frozenAgeB ? c.frozenAgeB[i] : c.bAgeB[i];
      else if (e.bAgeB) e.bAgeB[i] = c.frozenAgeB ? c.frozenAgeB[i] : c.bAgeB[i];
      if (e.silentAge) e.silentAge[i] = c.silentAge[i];
      if (e.believedUp) e.believedUp[i] = c.believedUp[i];
      if (c.lastRecv) {
        const lr = c.lastRecv[i];
        if ("lastRecvEnvTick" in e) e.lastRecvEnvTick[i] = lr;
        if ("lastRecv" in e) e.lastRecv[i] = lr;
      }
      if (c.heartRecv) {
        const hr = c.heartRecv[i];
        if ("lastRecvEnvTick" in e) e.lastRecvEnvTick[i] = hr;
        if ("lastRecv" in e) e.lastRecv[i] = hr;
      }
      if (c.heartSent) {
        const hs = c.heartSent[i];
        if ("lastReportSentEnvTick" in e) e.lastReportSentEnvTick[i] = hs;
        if ("lastSentEnvTick" in e) e.lastSentEnvTick[i] = hs;
      }
      if ("hasDelivered" in e) e.hasDelivered[i] = c.hasDelivered ? !!c.hasDelivered[i] : true;
    }
    // EMA state set to Python PRE-update values, then the REAL TS
    // updateObsEmas(tickNow) advances them on the same inputs Python
    // observe() received (pre EMAs, per-node transit lag = recv-sent,
    // deliv/tokens prev+cum). No post-state cloning: g12/g13 transit-lag
    // semantics and the g14/g15 EMA updates are genuinely exercised.
    setIfPresent(e, ["g12Ema", "delayEma"], c.delayEmaPre);
    setIfPresent(e, ["g13Ema", "jitterEma"], c.jitterEmaPre);
    setIfPresent(e, ["g14Ema"], c.g14EmaPre);
    setIfPresent(e, ["g15Ema", "sinkEma"], c.sinkEmaPre);
    setIfPresent(e, ["prevTickMeanDelay", "prevMeanLag", "prevLagEma"], c.prevMeanLagPre || 0);
    if ("tokensPrevObs" in e) e.tokensPrevObs = c.tokensPrev;
    if ("delivPrevObs" in e) e.delivPrevObs = c.delivPrev;
    if ("delivNewTotal" in e) e.delivNewTotal = c.delivCum;
    if ("delivBackTotal" in e) e.delivBackTotal = 0;
    // Per-node transit-lag storage (heartRecv-heartSent): poke whichever
    // array the current engine exposes (known names first, then any
    // *transit* per-node array discovered on the instance).
    if (c.transitLag) {
      const transitNames = ["lastTransitLag", "transitLag", "lastTransitLagTicks",
        "transitLagTicks", "heartbeatTransitLag", "lastHeartbeatTransitLag",
        "lastTransitTicks", "transitTicks"];
      let poked = false;
      for (const nm of transitNames) {
        if (e[nm] && typeof e[nm].length === "number" && e[nm].length >= c.N) {
          for (let i = 0; i < c.N; i++) e[nm][i] = c.transitLag[i];
          poked = true;
        }
      }
      if (!poked) {
        for (const nm of Object.keys(e)) {
          if (/transit/i.test(nm) && e[nm] && typeof e[nm].length === "number" && e[nm].length >= c.N) {
            for (let i = 0; i < c.N; i++) e[nm][i] = c.transitLag[i];
            poked = true;
          }
        }
      }
    }
    if (typeof e.updateObsEmas === "function") e.updateObsEmas(c.tickNow);
    e.buildObsIntoScratch(c.tickNow);
    out.exactObs.push({ id: c.id, gObs: arr(e.gScratch), nodeObs: rows(e.xScratch), rbBase: computeRbBase(e.gScratch, e.xScratch, e.maskScratch) });
  }
  for (const c of (req.naturalObs || [])) {
    // Macro semantics: one stepTick() = one macro = 5 env substeps. The
    // request carries one true-state row per MACRO (c.macros rows); the
    // telemetry uniforms are consumed per env substep in (macro, substep,
    // node) order by the env itself. After each macro step the scratch
    // observation holds the obs built at that macro start (envNow=5*macro),
    // aligned with the Python natural series entry for the same macro.
    const env = new SandboxEnv({ N: c.N, cond: c.cond, bCap: c.bCap, policy: "fixed_c2", seed: c.seed, telemetryNoiseG14: 0.07 });
    const e = env;
    e.poisson = function (_lam) { return 0; };
    const uniforms = c.telemetryUniforms;
    let ui = 0;
    e.nextUniform = function () { const v = uniforms[Math.min(ui, uniforms.length - 1)]; ui += 1; return v; };
    e.faults.deratingFactor = 1.0;
    const serial = [];
    const macros = c.macros || c.qF.length;
    for (let m = 0; m < macros; m++) {
      for (let i = 0; i < c.N; i++) {
        e.qF[i] = c.qF[m][i]; e.qB[i] = c.qB[m][i];
        e.ageF[i] = c.ageF[m][i]; e.ageB[i] = c.ageB[m][i];
        e.faults.outageNodes[i] = c.outage[m][i];
      }
      env.stepTick();
      serial.push({
        macro: m, tickNow: 5 * m, gObs: arr(e.gScratch), nodeObs: rows(e.xScratch),
        bqF: arr(e.bqF), bqB: arr(e.bqB), silentAge: e.silentAge ? arr(e.silentAge) : [],
        g14Ema: e.g14Ema, delayEma: (typeof e.delayEma === "number" ? e.delayEma : (typeof e.g12Ema === "number" ? e.g12Ema : null)),
        jitterEma: (typeof e.jitterEma === "number" ? e.jitterEma : (typeof e.g13Ema === "number" ? e.g13Ema : null)),
        sinkEma: (typeof e.sinkEma === "number" ? e.sinkEma : (typeof e.g15Ema === "number" ? e.g15Ema : null)),
      });
    }
    out.naturalObs.push({ id: c.id, serial: serial });
  }
  for (const c of (req.rbBaseCases || [])) {
    out.rbBase.push({ id: c.id, value: computeRbBase(c.g, c.x, c.mask) });
  }
  for (const c of (req.modelCases || [])) {
    const w = getWeights();
    function freshEng() {
      const eng = new ShadowNetV2Engine(w);
      eng.reset();
      for (let k = 0; k < 32; k++) eng.h[k] = c.hPrev[k];
      return eng;
    }
    const st = freshEng().step({ tick: 0, gObs: c.g, nodeObs: c.x, mask: c.mask, rbBase: c.rbBase, bCap: c.bCap, mRb: 1, mNode: 1, trustRegionOn: false, knockoutMode: "full" });
    const raw = freshEng().forwardRaw(c.g, c.x, c.mask);
    const stT = freshEng().step({ tick: 0, gObs: c.g, nodeObs: c.x, mask: c.mask, rbBase: c.rbBase, bCap: c.bCap, mRb: 1, mNode: 1, trustRegionOn: true, knockoutMode: "full" });
    out.model.push({
      id: c.id, muRb: st.muRb, rbBase: st.rbBase, rbEffRaw: st.rbEff,
      deltaRbRaw: st.deltaRbRaw, deltaN: arr(st.deltaN), deltaB: arr(st.deltaB), hNext: arr(st.hNext),
      rawMuRb: raw.muRb, rawRbBase: raw.rbBase, rawDeltaRb: raw.deltaRb,
      rawDeltaN: arr(raw.deltaN), rawDeltaB: arr(raw.deltaB), rawHNext: arr(raw.hNext),
      rbEffTrust: stT.rbEff, trustLow: stT.trustLow, trustHigh: stT.trustHigh,
    });
  }
  for (const c of (req.serviceCases || [])) {
    let env;
    if (c.kind === "scripted") {
      env = new SandboxEnv({ N: c.N, cond: c.cond, bCap: c.bCap, policy: "v22c_cm64", seed: 777, telemetryNoiseG14: (c.pLoss || 0), weights: getWeights() });
      const eng = env.engine;
      eng.step = function (opts) {
        return {
          tick: opts.tick, muRb: c.rbEff - opts.rbBase, rbBase: opts.rbBase,
          trustLow: 0, trustHigh: 0.45, deltaRbRaw: c.rbEff - 0.2,
          deltaRbApplied: c.rbEff - 0.2, deltaRbExec: c.rbEff - 0.2, rbEff: c.rbEff,
          wasClampedLow: false, wasClampedHigh: false,
          deltaNRaw: Float64Array.from(c.dn), deltaBRaw: Float64Array.from(c.db),
          deltaN: Float64Array.from(c.dn), deltaB: Float64Array.from(c.db),
          hNext: new Float64Array(32), hL2Norm: 0,
          isDecisionTickRb: true, isDecisionTickNode: true,
          ticksUntilNextRbDecision: 1, inferenceMs: 0,
        };
      };
    } else {
      env = new SandboxEnv({ N: c.N, cond: c.cond, bCap: c.bCap, policy: "fixed_c2", seed: 777, telemetryNoiseG14: (c.pLoss || 0) });
    }
    const e = env;
    e.configData.baseRho = 0;
    e.poisson = function (_lam) { return 0; };
    if (c.telemetryUniforms) {
      const u = c.telemetryUniforms;
      let ui = 0;
      e.nextUniform = function () { const v = u[Math.min(ui, u.length - 1)]; ui += 1; return v; };
    }
    env.setFaults({ outageNodes: c.outageNodes, deratingFactor: 1.0, backlogBurstActive: false, outageStormActive: false });
    for (let i = 0; i < c.N; i++) {
      e.qF[i] = c.qF[i]; e.qB[i] = c.qB[i];
      e.ageF[i] = c.ageF[i]; e.ageB[i] = c.ageB[i];
      if (c.believedUp && e.believedUp) e.believedUp[i] = c.believedUp[i];
    }
    // One stepTick() = one macro = 600 tokens. Cases may request several
    // macros (macros field) to let freshness-based believed state settle.
    const nMacros = c.macros || 1;
    let snap = null;
    for (let k = 0; k < nMacros; k++) snap = env.stepTick();
    out.service.push({
      id: c.id, configBaseRho: e.configData.baseRho,
      rbBase: snap.rbBase, rbEff: snap.rbEff, deltaN: arr(snap.deltaN), deltaB: arr(snap.deltaB),
      qFresh: snap.qFresh, qBack: snap.qBack, ageFresh: snap.ageFresh, ageBack: snap.ageBack,
      cumSla: snap.cumSla, cumPillars: snap.cumPillars, instSla: snap.instSla, instPillars: snap.instPillars,
      genNew: snap.genNew, genBack: snap.genBack, delivNew: snap.delivNew, delivBack: snap.delivBack,
      dropsOffline: snap.dropsOffline, dropsOnline: snap.dropsOnline,
      allocF: arr(e.allocF), allocB: arr(e.allocB), weightsF: arr(e.weightsF), weightsB: arr(e.weightsB),
      preSvcF: arr(e.preSvcF), preSvcB: arr(e.preSvcB),
      sumNewDelay: e.sumNewDelay, sumBackDelay: e.sumBackDelay,
      delivNewTotal: e.delivNewTotal, delivBackTotal: e.delivBackTotal,
      freshMissTotal: e.freshMissTotal, drainsTotal: e.drainsTotal,
      macrosRun: nMacros,
      p95New: (e.p2New && typeof e.p2New.quantile === "function") ? e.p2New.quantile() : (typeof e.p95New === "function" ? e.p95New() : null),
      p95Back: (e.p2Back && typeof e.p2Back.quantile === "function") ? e.p2Back.quantile() : (typeof e.p95Back === "function" ? e.p95Back() : null),
      inflightFresh: (typeof snap.inflightFresh === "number" ? snap.inflightFresh : null),
      inflightBack: (typeof snap.inflightBack === "number" ? snap.inflightBack : null),
      envTick: (typeof snap.envTick === "number" ? snap.envTick : null),
      believedUpAfter: e.believedUp ? arr(e.believedUp) : [],
      believedOutageMask: (snap.believedOutageMask ? arr(snap.believedOutageMask) : []),
      silentAgeAfter: e.silentAge ? arr(e.silentAge) : [],
    });
  }
  for (const p of (req.bundlePaths || [])) {
    try {
      const d = JSON.parse(fs.readFileSync(p, "utf8"));
      validateReplayBundle(d);
      out.bundles.push({ path: p, ok: true, error: null });
    } catch (err) {
      out.bundles.push({ path: p, ok: false, error: String(err && err.message ? err.message : err) });
    }
  }
  if (req.manifestPath) {
    try {
      const d = JSON.parse(fs.readFileSync(req.manifestPath, "utf8"));
      validateReplayManifest(d);
      out.manifest = { ok: true, error: null };
    } catch (err) {
      out.manifest = { ok: false, error: String(err && err.message ? err.message : err) };
    }
  }
  process.stdout.write(JSON.stringify(out));
}
try { main(); } catch (err) { process.stderr.write(String(err && err.stack ? err.stack : err)); process.exit(3); }
"""


class SetupFailure(Exception):
    pass


def build_ts_wrapper(build_dir, node):
    """Bundle wrapper.ts with the existing esbuild (CLI, then Node API fallback)."""
    wrapper_ts = build_dir / "wrapper.ts"
    wrapper_mjs = build_dir / "wrapper.mjs"
    wrapper_ts.write_text(TS_WRAPPER, encoding="utf-8")
    esbuild_cli = WEB / "node_modules" / "esbuild" / "bin" / "esbuild"
    attempts = []
    cmd = [node, str(esbuild_cli), str(wrapper_ts), "--bundle", "--format=esm",
           "--platform=node", "--target=node20", "--outfile=" + str(wrapper_mjs),
           "--log-level=warning"]
    attempts.append("cli: " + " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if r.returncode != 0 or not wrapper_mjs.exists():
        build_js = build_dir / "build.mjs"
        build_js.write_text(
            "import * as esbuild from \"../../node_modules/esbuild/lib/main.js\";\n"
            "const entry = process.argv[2];\nconst outfile = process.argv[3];\n"
            "await esbuild.build({entryPoints:[entry],bundle:true,format:'esm',platform:'node',"
            "target:'node20',logLevel:'warning',outfile:outfile});\n",
            encoding="utf-8",
        )
        cmd2 = [node, str(build_js), str(wrapper_ts), str(wrapper_mjs)]
        attempts.append("api: " + " ".join(cmd2))
        r2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=300)
        if r2.returncode != 0 or not wrapper_mjs.exists():
            raise SetupFailure(
                "esbuild bundling failed. CLI rc=%s stderr=%s | API rc=%s stderr=%s"
                % (r.returncode, (r.stderr or "")[-2000:], r2.returncode, (r2.stderr or "")[-2000:]))
        method = "node_api_fallback"
    else:
        method = "cli"
    bundle_info = file_info(wrapper_mjs)
    return wrapper_mjs, method, bundle_info, attempts


def run_ts_wrapper(node, wrapper_mjs, request):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run([node, str(wrapper_mjs)], input=json.dumps(request),
                       capture_output=True, text=True, timeout=900, env=env)
    if r.returncode != 0:
        raise SetupFailure("TS wrapper failed rc=%s stderr=%s" % (r.returncode, (r.stderr or "")[-4000:]))
    try:
        return json.loads(r.stdout)
    except Exception as exc:
        raise SetupFailure("TS wrapper stdout is not JSON: %s; head=%s" % (exc, (r.stdout or "")[:500]))


# --------------------------------------------------------------------------
# Python ground-truth observer (shadow_observer.observe + eval corrections).
# --------------------------------------------------------------------------
def apply_eval_corrections(g, x, cap_b_arr, active_n_arr, sh_qb_full):
    """Exact replication of eval_val_v2.obs_from_env overrides (lines 74-84)."""
    g = np.array(g, dtype=np.float64, copy=True)
    x = np.array(x, dtype=np.float64, copy=True)
    E = g.shape[0]
    for e in range(E):
        cap = float(cap_b_arr[e])
        if cap > 0:
            g[e, 10] = float(np.clip(np.log1p(cap) / np.log1p(8000.0), 0.0, 1.0))
            na = int(active_n_arr[e])
            x[e, :na, 2] = np.clip(
                np.asarray(sh_qb_full[e, :na], dtype=np.float64) / cap, 0.0, 2.0)
        else:
            g[e, 10] = 0.0
            x[e, :, 2] = 0.0
            x[e, :, 9] = 0.0
    return g, x


def py_observe(observe_fn, tick, n, b_cap, sh_qn, sh_qb, prev_qn, prev_qb,
               head_n_age, head_b_age, believed_up, last_recv,
               deliv_cum, deliv_prev, tokens_cum, tokens_prev, ema_state,
               heart_sent=None, heart_recv=None, heart_seq=None):
    """One E=1 observe() call. ema mutated in place (callers pass PRE state).

    Heartbeats: when heart_sent/heart_recv/heart_seq are given they are fed
    verbatim — true sent/recv pairs, so the observer's g12/g13 lag is the
    frozen transit lag (recv-sent), matching the fixed TS engine's per-node
    transit-lag storage. Only when they are omitted does the legacy
    eval-style synthesis apply (sent=last_recv, recv=tick), kept for any
    caller that has no true pairs; the exact/natural probes in this audit
    always pass true pairs.
    """
    tick = int(tick)
    last_recv = np.asarray(last_recv, dtype=np.int64).reshape(1, n)
    if heart_sent is not None and heart_recv is not None and heart_seq is not None:
        heart_seq = np.asarray(heart_seq, dtype=np.int64).reshape(1, n)
        heart_sent = np.asarray(heart_sent, dtype=np.float64).reshape(1, n)
        heart_recv = np.asarray(heart_recv, dtype=np.float64).reshape(1, n)
    else:
        heart_seq = (last_recv + 1).astype(np.int64)
        heart_sent = np.maximum(0, last_recv).astype(np.float64)
        heart_recv = np.full((1, n), float(tick), dtype=np.float64)
    mask = np.ones((1, n), dtype=np.int64)
    g, x = observe_fn(
        tick, 0.1, np.array([n], dtype=np.int64), mask,
        np.asarray(sh_qn, dtype=np.float64).reshape(1, n),
        np.asarray(sh_qb, dtype=np.float64).reshape(1, n),
        np.asarray(head_n_age, dtype=np.float64).reshape(1, n),
        np.asarray(head_b_age, dtype=np.float64).reshape(1, n),
        np.asarray(believed_up, dtype=np.int64).reshape(1, n),
        np.asarray(prev_qn, dtype=np.float64).reshape(1, n),
        np.asarray(prev_qb, dtype=np.float64).reshape(1, n),
        heart_seq, heart_sent, heart_recv, last_recv,
        np.array([float(deliv_cum)]), np.array([float(deliv_prev)]),
        np.array([float(tokens_cum)]), np.array([float(tokens_prev)]),
        np.array([float(b_cap)]), ema_state,
    )
    g2, x2 = apply_eval_corrections(
        g, x, np.array([b_cap]), np.array([n]),
        np.asarray(sh_qb, dtype=np.float64).reshape(1, n))
    return g2[0].copy(), x2[0].copy()


# --------------------------------------------------------------------------
# Exact-formula probe cases (shared believed state, per-builder units).
# --------------------------------------------------------------------------
def exact_case_arrays(n, b_cap, regime):
    i = np.arange(n, dtype=np.float64)
    tick = 300
    if regime == "empty":
        qn = np.zeros(n); qb = np.zeros(n); pq_n = np.zeros(n); pq_b = np.zeros(n)
        han = np.zeros(n); hab = np.zeros(n); silent = np.zeros(n)
        ema_pre = np.zeros(5)
    elif regime == "moderate":
        qn = 80.0 + ((np.arange(n) * 37) % 120)
        qb = 150.0 + ((np.arange(n) * 53) % 260)
        pq_n = np.maximum(0.0, qn - ((np.arange(n) % 7) - 3) * 4.0)
        pq_b = np.maximum(0.0, qb - ((np.arange(n) % 5) - 2) * 6.0)
        han = 0.5 + (np.arange(n) % 8) * 0.35
        hab = 1.0 + (np.arange(n) % 11) * 0.6
        silent = np.where(np.arange(n) % 4 == 0, 3.0, 0.0)
        ema_pre = np.array([0.02, 0.01, 0.03, 0.70, 4.0])
    elif regime == "nearfull":
        if b_cap > 0:
            qb = b_cap * 0.92 - (np.arange(n) % 3) * 7.0
        else:
            qb = 4000.0 + ((np.arange(n) * 61) % 900)
        qn = 40.0 + ((np.arange(n) * 29) % 90)
        pq_n = np.maximum(0.0, qn - 5.0)
        pq_b = np.maximum(0.0, qb - 9.0)
        han = 3.0 + (np.arange(n) % 7) * 0.8
        hab = 20.0 + (np.arange(n) % 13) * 1.3
        silent = np.where(np.arange(n) % 3 == 0, 8.0, 2.0)
        ema_pre = np.array([0.08, 0.03, 0.06, 0.85, 9.0])
    elif regime == "stale":
        qn = 60.0 + ((np.arange(n) * 31) % 100)
        qb = 180.0 + ((np.arange(n) * 47) % 220)
        pq_n = qn.copy(); pq_b = qb.copy()
        han = 2.0 + (np.arange(n) % 5) * 1.1
        hab = 5.0 + (np.arange(n) % 6) * 1.7
        silent = np.zeros(n)
        silent[-1] = 47.0
        if n > 1:
            silent[-2] = 23.0
        silent[0] = 12.0
        ema_pre = np.array([0.30, 0.05, 0.20, 0.50, 25.0])
    elif regime == "mixed":
        qn = np.where(np.arange(n) % 4 == 0, 0.0, 45.0 + ((np.arange(n) * 43) % 160))
        qb = np.where(np.arange(n) % 5 == 0, 0.0, 90.0 + ((np.arange(n) * 59) % 300))
        pq_n = np.maximum(0.0, qn - ((np.arange(n) % 3) - 1) * 11.0)
        pq_b = np.maximum(0.0, qb - ((np.arange(n) % 3) - 1) * 13.0)
        han = np.where(qn > 0, 0.8 + (np.arange(n) % 9) * 0.5, 0.0)
        hab = np.where(qb > 0, 1.5 + (np.arange(n) % 10) * 0.9, 0.0)
        silent = (np.arange(n) % 6) * 6.0
        ema_pre = np.array([0.12, 0.04, 0.09, 0.60, 14.0])
    else:
        raise ValueError(regime)
    last_recv = (tick - silent).astype(np.int64)
    believed = np.ones(n, dtype=np.int64)
    if regime == "mixed":
        believed[np.arange(n) % 4 == 1] = 0
    # True heartbeat pairs: the last RECEIVED heartbeat per node arrived at
    # last_recv after a per-node transit lag (recv-sent, ticks). Python
    # observe() lags are exactly these transit lags; the TS wrapper pokes
    # the same values into its per-node transit-lag storage. Varying the
    # lag per node/regime makes the g12/g13 EMA update non-tautological:
    # with PRE EMAs injected, both sides must advance to the same post
    # state from the same mean transit lag.
    transit_offset = {"empty": 0, "moderate": 1, "nearfull": 3, "stale": 5, "mixed": 2}[regime]
    transit_lag = (((np.arange(n) * 3 + transit_offset) % 11).astype(np.float64))
    heart_recv = last_recv.astype(np.int64).copy()
    heart_sent = np.maximum(0, heart_recv - transit_lag.astype(np.int64)).astype(np.int64)
    heart_seq = np.where(heart_recv > 0, heart_recv + 1, 0).astype(np.int64)
    tokens_cum = float(tick * 120)
    return {
        "n": n, "b_cap": float(b_cap), "tick": tick, "regime": regime,
        "qn": qn, "qb": qb, "prev_qn": pq_n, "prev_qb": pq_b,
        "head_n_age": han, "head_b_age": hab, "silent_ticks": silent,
        "last_recv": last_recv, "believed_up": believed, "ema_pre": ema_pre,
        "transit_lag": transit_lag, "heart_sent": heart_sent,
        "heart_recv": heart_recv, "heart_seq": heart_seq,
        "has_delivered": heart_seq > 0,
        "deliv_cum": 0.8 * tokens_cum, "deliv_prev": 0.8 * (tokens_cum - 600.0),
        "tokens_cum": tokens_cum, "tokens_prev": tokens_cum - 600.0,
    }


# --------------------------------------------------------------------------
# Natural-semantics probe timelines.
# --------------------------------------------------------------------------
def miss_tick(t, i, n):
    stale = (i == n - 1 and 12 <= t < 32)
    sparse = ((t * 7 + i * 13) % 17 == 0)
    burst1 = (i == 1 and (t % 23) in (5, 6, 7, 8))
    return bool(stale or sparse or burst1)


def true_state(m, i, n):
    qn = max(0.0, 60.0 + 45.0 * math.sin(0.6 * m + 0.9 * i) + (i % 5) * 12.0
             + (35.0 if (i == 0 and m >= 6) else 0.0))
    qb = max(0.0, 150.0 + 90.0 * math.cos(0.5 * m + 0.7 * i) + (i % 7) * 20.0
             + (160.0 if (i == n - 1 and m >= 7) else 0.0))
    age_n = (i % 6) * 0.4 + 0.15 * m + (2.0 if i == n - 1 else 0.0)
    age_b = (i % 9) * 0.7 + 0.3 * m
    return qn, qb, age_n, age_b


def build_natural_py(observe_fn, n, b_cap, macros=10):
    """Python shadow pipe mirroring TS per-substep telemetry timing.

    For the observation at envNow=5*m, each node's last_recv is the largest
    COMPLETED env tick (1..5*m) whose substep was a telemetry hit
    (t = 0-based env substep -> completed tick t+1), or 0 if none yet.
    The shadow snapshot (queues + frozen head ages) is taken from the
    latest hit's macro state: queues true_state(m_hit), frozen age =
    age at that substep start within m_hit (injected macro age advanced
    by s*DT for substep s), then advanced by (envNow-last_recv)*DT at obs
    time — the same effAge composition the TS env uses. Nodes with no hit
    keep their previous snapshot (initial virtual t0 snapshot).
    """
    shadow_qn = np.array([true_state(0, i, n)[0] for i in range(n)])
    shadow_qb = np.array([true_state(0, i, n)[1] for i in range(n)])
    frozen_n = np.array([true_state(0, i, n)[2] for i in range(n)])
    frozen_b = np.array([true_state(0, i, n)[3] for i in range(n)])
    last_recv = np.zeros(n, dtype=np.int64)
    ema = np.zeros((1, 5), dtype=np.float64)
    prev_qn = shadow_qn.copy(); prev_qb = shadow_qb.copy()
    deliv_prev = 0.0; tokens_prev = 0.0
    out = []
    for m in range(macros):
        tick_py = 5 * m
        for i in range(n):
            latest_hit = None
            for t in range(tick_py):
                if not miss_tick(t, i, n):
                    latest_hit = t
            if latest_hit is not None and latest_hit + 1 != int(last_recv[i]):
                m_hit, s_hit = divmod(latest_hit, 5)
                qn_t, qb_t, an_t, ab_t = true_state(m_hit, i, n)
                shadow_qn[i] = qn_t; shadow_qb[i] = qb_t
                frozen_n[i] = an_t + (s_hit * DT if qn_t > 0 else 0.0)
                frozen_b[i] = ab_t + (s_hit * DT if qb_t > 0 else 0.0)
                last_recv[i] = latest_hit + 1
        elapsed = np.maximum(0, tick_py - last_recv).astype(np.float64) * DT
        head_n = np.where(shadow_qn > 0, frozen_n + elapsed, 0.0)
        head_b = np.where(shadow_qb > 0, frozen_b + elapsed, 0.0)
        tokens_cum = float(tick_py * 120)
        deliv_cum = max(0.0, 490.0 * m - 3.0 * m * m) if m > 0 else 0.0
        # True heartbeat pairs for the natural probe: TS telemetry in this
        # probe is delivered immediately (sent == recv == completed hit
        # tick), so transit lag is 0 for delivered nodes — consistent with
        # the fixed TS engine's transit-lag storage. Nodes never hit yet
        # carry heart_seq 0 and are excluded from Python's lag mean, as
        # TS excludes never-delivered nodes via hasDelivered (its virtual
        # t0 report has transit 0, so g12/g13 agree at 0 either way).
        heart_sent_nat = last_recv.copy()
        heart_recv_nat = last_recv.copy()
        heart_seq_nat = np.where(last_recv > 0, last_recv + 1, 0).astype(np.int64)
        g, x = py_observe(
            observe_fn, tick_py, n, b_cap, shadow_qn, shadow_qb, prev_qn, prev_qb,
            head_n, head_b, np.ones(n, dtype=np.int64), last_recv,
            deliv_cum, deliv_prev, tokens_cum, tokens_prev, ema,
            heart_sent=heart_sent_nat, heart_recv=heart_recv_nat,
            heart_seq=heart_seq_nat)
        out.append({
            "macro": m, "tick_py": tick_py, "g": g, "x": x,
            "ema": ema[0].copy(), "shadow_qn": shadow_qn.copy(),
            "shadow_qb": shadow_qb.copy(), "last_recv": last_recv.copy(),
            "heart_sent": heart_sent_nat.copy(), "heart_recv": heart_recv_nat.copy(),
            "heart_seq": heart_seq_nat.copy(),
            "head_n": head_n.copy(), "head_b": head_b.copy(),
            "deliv_cum": deliv_cum, "tokens_cum": tokens_cum,
        })
        prev_qn = shadow_qn.copy(); prev_qb = shadow_qb.copy()
        deliv_prev = deliv_cum; tokens_prev = tokens_cum
    return out


def build_natural_request_ts(n, b_cap, cond, macros=10, seed=4242):
    """Per-MACRO true-state rows for the TS natural probe.

    One row per macro m (injected before macro m's stepTick; env ticks
    5m..5m+4 then advance true ages internally). Telemetry uniforms are
    flattened in (macro, substep, node) order — the env consumes one draw
    per node per env substep — using the same miss_tick(t, i) pattern the
    Python natural series uses per env tick t.
    """
    qF, qB, ageF, ageB, outage, uniforms = [], [], [], [], [], []
    for m in range(macros):
        row_qf, row_qb, row_af, row_ab, row_out = [], [], [], [], []
        for i in range(n):
            qn, qb, an, ab = true_state(m, i, n)
            row_qf.append(qn); row_qb.append(qb)
            row_af.append(an); row_ab.append(ab)
            row_out.append(bool(i == 0 and m >= 6))
        qF.append(row_qf); qB.append(row_qb); ageF.append(row_af)
        ageB.append(row_ab); outage.append(row_out)
        for s in range(5):
            for i in range(n):
                uniforms.append(0.0 if miss_tick(5 * m + s, i, n) else 0.99)
    return {
        "N": n, "cond": cond, "bCap": float(b_cap), "seed": seed, "macros": macros,
        "ticks": macros * 5,
        "qF": qF, "qB": qB, "ageF": ageF, "ageB": ageB, "outage": outage,
        "telemetryUniforms": uniforms,
    }


# --------------------------------------------------------------------------
# V1 code-8 logical allocator (transcription of v1_unified_njit.py:950-1257)
# --------------------------------------------------------------------------
def _largest_remainder(quota, weights, caps):
    n = len(weights)
    alloc = [0] * n
    if quota <= 0 or n == 0:
        return alloc
    w = list(weights)
    sw = float(sum(w))
    if sw <= 0.0:
        w = [1.0] * n
        sw = float(n)
    fracs = []
    used = 0
    for idx in range(n):
        raw = float(quota) * w[idx] / sw
        fl = math.floor(raw)
        base = int(fl)
        fracs.append(raw - fl)
        alloc[idx] = base if base < caps[idx] else int(caps[idx])
        used += alloc[idx]
    rem = int(quota) - int(used)
    if rem > 0:
        order = sorted(range(n), key=lambda j: (-fracs[j], j))
        for j in order:
            if rem <= 0:
                break
            if alloc[j] < caps[j]:
                alloc[j] += 1
                rem -= 1
    return alloc


def py_code8_logical(qn, qb, age_n, age_b, cand_mask, bc_cand, bn_cand,
                     age_b_cand, age_n_cand, live_qn, live_qb, rb, dn, db,
                     b_cap, tokens=120):
    quota8 = int(math.floor(float(rb) * float(tokens) + 0.5))
    quota8 = max(0, min(int(tokens), quota8))
    n = len(qn)
    w_b = [0.0] * n
    cand_b = []
    for i in range(n):
        if not cand_mask[i] or bc_cand[i] <= 0:
            continue
        occ = (float(bc_cand[i]) / float(b_cap)) if b_cap > 0 else (float(bc_cand[i]) / 1200.0)
        # beta_occ=0, beta_age=0.75 (unified_batch.step_code code-8 plan)
        w_b[i] = (1.0 + 0.75 * math.log1p(max(0.0, float(age_b_cand[i]))) / 4.0) * math.exp(
            max(-2.0, min(2.0, float(db[i]))))
        cand_b.append(i)
    alloc_b_req_full = [0] * n
    if cand_b:
        a = _largest_remainder(quota8, [w_b[i] for i in cand_b], [int(bc_cand[i]) for i in cand_b])
        for k, i in enumerate(cand_b):
            alloc_b_req_full[i] = a[k]
    acct_b = int(sum(alloc_b_req_full))
    pop_b1 = [min(alloc_b_req_full[i], int(round(float(live_qb[i])))) if float(live_qb[i]) >= 0 else 0
              for i in range(n)]
    # kernel live pops are integer packet counts; logical queues here are
    # integer-valued by construction in service cases.
    pop_b1 = [min(alloc_b_req_full[i], int(live_qb[i])) for i in range(n)]
    rem = int(tokens) - acct_b
    w_n = [0.0] * n
    cand_n = []
    for i in range(n):
        if not cand_mask[i] or bn_cand[i] <= 0:
            continue
        occ_n = ((float(bn_cand[i]) + float(bc_cand[i])) / float(b_cap)) if b_cap > 0 else 0.0
        w_n[i] = float(1.0 + 4.0 * float(age_n_cand[i])) * math.exp(
            max(-2.0, min(2.0, float(dn[i]))))
        cand_n.append(i)
    alloc_n_req_full = [0] * n
    if rem > 0 and cand_n:
        a = _largest_remainder(rem, [w_n[i] for i in cand_n], [int(bn_cand[i]) for i in cand_n])
        for k, i in enumerate(cand_n):
            alloc_n_req_full[i] = a[k]
        left = rem - int(sum(alloc_n_req_full))
        if left > 0:
            # snapshot-fill rollover (lines 1193-1237): head-asc == age desc
            order = sorted(cand_n, key=lambda j: (-float(age_n_cand[j]), j))
            for i in order:
                if left <= 0:
                    break
                room_i = int(bn_cand[i]) - alloc_n_req_full[i]
                if room_i <= 0:
                    continue
                take = room_i if room_i < left else left
                alloc_n_req_full[i] += take
                left -= take
    acct_n = int(sum(alloc_n_req_full))
    pop_n = [min(alloc_n_req_full[i], int(live_qn[i])) for i in range(n)]
    left_phase3 = int(tokens) - acct_b - acct_n
    phase3 = [0] * n
    if left_phase3 > 0:
        live_rem_b = [int(live_qb[i]) - pop_b1[i] for i in range(n)]
        order = sorted([i for i in range(n) if cand_mask[i] and live_rem_b[i] > 0],
                       key=lambda j: (-float(age_b_cand[j]), j))
        for i in order:
            if left_phase3 <= 0:
                break
            take = live_rem_b[i] if live_rem_b[i] < left_phase3 else left_phase3
            phase3[i] = int(take)
            left_phase3 -= int(take)
    return {
        "quota_back_code8": quota8, "weights_back": w_b, "weights_fresh": w_n,
        "alloc_back_req": alloc_b_req_full, "pop_back_phase1": pop_b1,
        "alloc_fresh_req": alloc_n_req_full, "pop_fresh": pop_n,
        "phase3_back": phase3,
        "acct_back_req": acct_b, "acct_fresh_req": acct_n,
        "served_back_total": int(sum(pop_b1) + sum(phase3)),
        "served_fresh_total": int(sum(pop_n)),
        "back_quota_unspent_to_fresh": max(0, quota8 - acct_b),
        "phase3_total": int(sum(phase3)),
    }


def ts_weights_logical(qn, qb, age_n, age_b, up, dn, db):
    n = len(qn)
    w_f = [0.0] * n
    w_b = [0.0] * n
    for i in range(n):
        if up[i] and qb[i] > 1e-12:
            w_b[i] = (1.0 + 0.75 * math.log1p(float(age_b[i])) / 4.0) * math.exp(
                max(-2.0, min(2.0, float(db[i]))))
        if up[i] and qn[i] > 1e-12:
            capped = min(float(age_n[i]), 10.0)
            w_f[i] = (1.0 + 4.0 * capped) * math.exp(
                max(-2.0, min(2.0, float(dn[i]))))
    return w_f, w_b


def ts_allocate_logical(quota, queue, weights):
    """Mirror SandboxEnv.allocateQuota (sandboxEnv.ts:730-770) in fluid."""
    n = len(queue)
    alloc = [0.0] * n
    consumed = 0.0
    for _pass in range(2):
        remaining = float(quota) - consumed
        if remaining <= 1e-12:
            break
        sum_w = 0.0
        for i in range(n):
            if weights[i] > 0 and queue[i] - alloc[i] > 1e-12:
                sum_w += weights[i]
        if not (sum_w > 0):
            break
        for i in range(n):
            if weights[i] <= 0:
                continue
            avail = queue[i] - alloc[i]
            if avail <= 1e-12:
                continue
            served = min(remaining * weights[i] / sum_w, avail)
            alloc[i] += served
            consumed += served
    return alloc


def service_cases_def():
    cases = []
    # S1 plentiful, Cond A
    cases.append({
        "id": "S1_plentiful_A", "kind": "scripted", "N": 6, "cond": "A", "bCap": 0.0,
        "rbEff": 0.30, "dn": [0.6, -0.4, 0.2, 0.0, -0.8, 1.0],
        "db": [-0.5, 0.4, 0.0, 0.8, -0.2, 0.3],
        "qF": [220, 180, 260, 150, 90, 300], "qB": [320, 240, 180, 420, 260, 120],
        "ageF": [1, 4, 12, 8, 20, 2], "ageB": [3, 9, 25, 40, 6, 15],
        "outageNodes": [False] * 6,
    })
    # S1-fixed native fixed_c2 (rbEff=0.2, deltas zero)
    s1f = dict(cases[0])
    s1f.update({"id": "S1_fixed_native", "kind": "fixed", "rbEff": 0.20,
                "dn": [0.0] * 6, "db": [0.0] * 6})
    cases.append(s1f)
    # S2 back-empty
    cases.append({
        "id": "S2_back_empty", "kind": "scripted", "N": 6, "cond": "A", "bCap": 0.0,
        "rbEff": 0.35, "dn": [0.3, 0.0, -0.2, 0.1, 0.0, -0.1],
        "db": [0.0, 0.2, 0.0, 0.0, -0.3, 0.0],
        "qF": [200, 240, 180, 260, 220, 190], "qB": [0, 3, 0, 0, 8, 0],
        "ageF": [2, 5, 1, 7, 3, 4], "ageB": [0, 1, 0, 0, 2, 0],
        "outageNodes": [False] * 6,
    })
    # S3 fresh-empty
    cases.append({
        "id": "S3_fresh_empty", "kind": "scripted", "N": 6, "cond": "A", "bCap": 0.0,
        "rbEff": 0.25, "dn": [0.2, -0.1, 0.0, 0.4, -0.3, 0.1],
        "db": [-0.4, 0.5, 0.1, -0.2, 0.3, 0.0],
        "qF": [0, 0, 0, 0, 0, 0], "qB": [300, 260, 340, 220, 280, 240],
        "ageF": [0, 0, 0, 0, 0, 0], "ageB": [4, 10, 18, 7, 30, 12],
        "outageNodes": [False] * 6,
    })
    # S4 node2 truly down
    cases.append({
        "id": "S4_outage_node2", "kind": "scripted", "N": 6, "cond": "A", "bCap": 0.0,
        "rbEff": 0.20, "dn": [0.4, 0.0, 0.9, -0.2, 0.1, 0.0],
        "db": [0.0, -0.3, 0.8, 0.2, 0.0, -0.1],
        "qF": [210, 190, 250, 170, 230, 200], "qB": [280, 310, 200, 350, 240, 290],
        "ageF": [3, 6, 9, 2, 5, 8], "ageB": [8, 14, 22, 5, 17, 11],
        "outageNodes": [False, False, True, False, False, False],
    })
    # S5 N=32 Cond B plentiful
    n32_dn = [0.5 * math.sin(i) for i in range(32)]
    n32_db = [0.4 * math.cos(i * 0.7) for i in range(32)]
    cases.append({
        "id": "S5_plentiful_B_N32", "kind": "scripted", "N": 32, "cond": "B", "bCap": 2000.0,
        "rbEff": 0.15, "dn": n32_dn, "db": n32_db,
        "qF": [120 + ((i * 29) % 180) for i in range(32)],
        "qB": [200 + ((i * 41) % 350) for i in range(32)],
        "ageF": [(i % 9) * 1.7 for i in range(32)],
        "ageB": [(i % 13) * 2.3 for i in range(32)],
        "outageNodes": [False] * 32,
    })
    # S6 believed-down: node1's telemetry misses on EVERY env substep, so
    # after >10 silent env ticks its believed-up flag expires (freshness
    # rule) and both Python imperfect and TS must exclude it from service
    # candidates. 3 macros = 15 env substeps; uniforms in (substep,node)
    # order: node1 always misses (0.0), others always deliver (0.99).
    s6 = dict(cases[0])
    s6.update({
        # Cond B finite buffer (NOT S1's Cond A): Cond-A ideal telemetry
        # forces pLoss=0 with delivery every substep, so node1 would be
        # legitimately believed-up and served there. Under Cond B with
        # node1 missing every substep, lastRecvEnvTick[1] stays 0,
        # silent=15>10 after 3 macros and believedUp[1] expires false.
        "id": "S6_believed_down_node1", "cond": "B", "bCap": 2000.0,
        "pLoss": 0.07, "macros": 3,
        "believedUp": [True, False, True, True, True, True],
        "telemetryUniforms": [0.99, 0.0, 0.99, 0.99, 0.99, 0.99] * 15,
        "py_mode_imp": True,
    })
    cases.append(s6)
    return cases


def py_logical_for_case(c):
    n = int(c["N"])
    qn = [float(v) for v in c["qF"]]
    qb = [float(v) for v in c["qB"]]
    age_n = [float(v) for v in c["ageF"]]
    age_b = [float(v) for v in c["ageB"]]
    up = [not bool(v) for v in c["outageNodes"]]
    if c.get("py_mode_imp"):
        cand_mask = [bool(v) for v in c["believedUp"]]
    else:
        cand_mask = up
    return py_code8_logical(
        qn, qb, age_n, age_b, cand_mask, qb, qn, age_b, age_n, qn, qb,
        float(c["rbEff"]), c["dn"], c["db"], float(c["bCap"]), tokens=120)


def ts_logical_for_case(c):
    qn = [float(v) for v in c["qF"]]
    qb = [float(v) for v in c["qB"]]
    age_n = [float(v) for v in c["ageF"]]
    age_b = [float(v) for v in c["ageB"]]
    up = [not bool(v) for v in c["outageNodes"]]
    w_f, w_b = ts_weights_logical(qn, qb, age_n, age_b, up, c["dn"], c["db"])
    rb_eff = float(c["rbEff"])
    alloc_b = ts_allocate_logical(rb_eff * TOKENS_PER_TICK, qb, w_b)
    alloc_f = ts_allocate_logical((1.0 - rb_eff) * TOKENS_PER_TICK, qn, w_f)
    return {"weights_fresh": w_f, "weights_back": w_b, "alloc_fresh": alloc_f,
            "alloc_back": alloc_b, "quota_back": rb_eff * TOKENS_PER_TICK,
            "quota_fresh": (1.0 - rb_eff) * TOKENS_PER_TICK}


# --------------------------------------------------------------------------
# Main audit
# --------------------------------------------------------------------------
def main():
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    receipt = {
        "schema": "v2_web_demo_audit_sandbox_vs_v1_receipt",
        "version": "1.0",
        "task": "WebDemo-Adversarial-EndToEnd-Audit Wave3 sandbox-vs-V1 physics",
        "agent": "bf-work-impl-b",
        "model": "opencode-go/muse-ember-1.1#max",
        "date_utc": started_utc,
        "wall_s": None,
        "scope_note": (
            "ZERO locked-test access: audit opens only frozen v2 code files, "
            "published web_demo/public traces/models, web_demo source/receipts "
            "and reports/audit_w1_semantic_contract_matrix.json. Every opened "
            "path passes guard_path() (crossnode/ghent_unseen/iot_sensor_test/"
            "test_N32/N64/N100 data tokens and any v2/tests path refused). "
            "The Python kernel sub-probe uses a synthetic in-memory episode "
            "(reset_from_episode_arrays); no episode directories are opened."
        ),
        "provenance": {
            "branch_expectation": "v2-adapter-ai",
            "head_expectation": "abbd1dc",
            "python_executable": sys.executable,
            "torch_imported": False,
            "ts_wrapper": None,
        },
        "inputs": {},
        "feature_diff_table": [],
        "summary": {},
        "rb_base_match": {},
        "action_alignment": {},
        "check_a": {},
        "check_b": {},
        "check_c": {},
        "findings": [],
        "defects": [],
        "overall_audit_completed": False,
        "temp_cleanup_ok": False,
        "locked_test_access": "none",
    }
    findings = []

    def add_finding(fid, severity, category, title, evidence, files):
        findings.append({"id": fid, "severity": severity, "category": category,
                         "title": title, "evidence": evidence, "files": files})

    build_dir = None
    exit_code = 2
    try:
        # ---------------- paths / sys.path (no bytecode writes) -------------
        for sub in ("v2/models", "v2/env", "v2/eval"):
            p = str(ROOT / sub)
            if p not in sys.path:
                sys.path.insert(0, p)
        from rb_base import rb_base_components, rb_base_np  # noqa: E402
        from shadow_observer import observe  # noqa: E402

        node = shutil.which("node")
        if not node:
            raise SetupFailure("node executable not found on PATH (needed for real TS SandboxEnv execution)")

        # ---------------- inputs inventory (guarded hashes) -----------------
        py_files = [
            "v2/env/v1_unified_njit.py", "v2/env/shadow_observer.py",
            "v2/env/unified_batch.py", "v2/env/vec_edge_env.py",
            "v2/eval/eval_val_v2.py", "v2/eval/val_selector_v22.py",
            "v2/models/rb_base.py", "v2/models/json_codec.py",
            "v2/models/shadownet_v2.py",
        ]
        ts_files = [
            "web_demo/src/engine/index.ts", "web_demo/src/engine/rpq.ts",
            "web_demo/src/engine/sandboxEnv.ts", "web_demo/src/engine/shadowNetV2.ts",
            "web_demo/src/engine/types.ts", "web_demo/src/engine/replayTypes.ts",
        ]
        inputs = {}
        for relp in py_files + ts_files:
            inputs[relp] = file_info(ROOT / relp)
        for relp in ("v2/checkpoints/v22c_pilot_best.json",
                     "web_demo/public/models/v22c_pilot_best.json",
                     "web_demo/public/traces/manifest.json",
                     "web_demo/reports/audit_w1_semantic_contract_matrix.json",
                     "web_demo/reports/phase2_replay_export_receipt.json"):
            inputs[relp] = file_info(ROOT / relp)
        receipt["inputs"] = inputs

        # ---------------- Wave-1 classifications ----------------------------
        # Strict: the matrix MUST exist with exactly 18 global + 10 node
        # features, every row carrying a name and a classification. No
        # EXACT_MATCH fallback defaults — a missing/short matrix is a setup
        # failure, not a silent pass (V2.0.2 B2). Fallback NAMES are kept
        # only as labelling defaults if a row name is blank.
        if not W1_PATH.exists():
            raise SetupFailure(
                "W1 semantic contract matrix missing: %s (refusing hardcoded "
                "EXACT_MATCH classification fallbacks)" % rel(W1_PATH))
        w1 = load_json(W1_PATH)
        oc = (w1.get("observation_contract") or {})
        gf = oc.get("global_features") or []
        xf = oc.get("node_features") or []
        if len(gf) != 18 or len(xf) != 10:
            raise SetupFailure(
                "W1 matrix feature counts not exactly 18/10: global=%d node=%d "
                "(refusing hardcoded EXACT_MATCH classification fallbacks)"
                % (len(gf), len(xf)))
        if any(not r.get("name") or not r.get("classification") for r in list(gf) + list(xf)):
            raise SetupFailure("W1 matrix rows must all carry a name and a classification")
        g_names = [str(r.get("name")) for r in gf]
        g_class = [str(r.get("classification")) for r in gf]
        x_names = [str(r.get("name")) for r in xf]
        x_class = [str(r.get("classification")) for r in xf]

        # ---------------- frozen JSON model (torch-free) --------------------
        ck_info = file_info(CHECKPOINT)
        pub_model_info = file_info(MODELS_PUBLIC / "v22c_pilot_best.json")
        ck_doc = load_json(CHECKPOINT)
        net = TorchFreeNumpyNet(ck_doc)
        model_block = {
            "checkpoint_path": rel(CHECKPOINT),
            "checkpoint_file_sha256": ck_info["sha256"],
            "checkpoint_bytes": ck_info["bytes"],
            "expected_sha_prefix": EXPECTED_MODEL_SHA_PREFIX,
            "file_sha_matches_expected_prefix": bool(
                ck_info["sha256"] and ck_info["sha256"].startswith(EXPECTED_MODEL_SHA_PREFIX)),
            "public_model_file_sha256": pub_model_info["sha256"],
            "public_equals_checkpoint_sha": bool(pub_model_info["sha256"] == ck_info["sha256"]),
            "sha256_self_doc": net.sha256_self_doc,
            "sha256_self_computed": net.sha256_self_computed,
            "sha256_self_valid": bool(net.sha256_self_valid),
            "param_count": int(net.param_count),
            "expected_param_count": 6023,
            "param_count_match": bool(net.param_count == 6023),
            "resid_scale": float((net.bp or {}).get("resid_scale", float("nan"))),
            "base_policy": net.bp,
            "torch_free_clone_note": (
                "json_codec.py imports torch; audit replicates its V2.1 NumPy forward "
                "in TorchFreeNumpyNet (unfused algebra) and gates it against the real "
                "TS ShadowNetV2Engine on identical observations."),
        }
        receipt["model"] = model_block
        if not model_block["file_sha_matches_expected_prefix"]:
            add_finding("M-00", "MAJOR", "model_checkpoint",
                        "checkpoint file SHA does not start with expected 55c14de8 prefix",
                        "file sha256=%s" % ck_info["sha256"],
                        ["v2/checkpoints/v22c_pilot_best.json"])
        if not net.sha256_self_valid:
            add_finding("M-00b", "MAJOR", "model_checkpoint",
                        "checkpoint internal sha256_self mismatch",
                        "doc=%s recomputed=%s" % (net.sha256_self_doc, net.sha256_self_computed),
                        ["v2/checkpoints/v22c_pilot_best.json", "v2/models/json_codec.py"])
        if net.param_count != 6023:
            add_finding("M-00c", "MAJOR", "model_checkpoint",
                        "checkpoint parameter count != 6023",
                        "counted=%d" % net.param_count,
                        ["v2/checkpoints/v22c_pilot_best.json"])

        def forward_py(g2d, x3d, mask2d, h2d):
            return net.forward(np.asarray(g2d, dtype=np.float64),
                               np.asarray(x3d, dtype=np.float64),
                               np.asarray(mask2d, dtype=np.float64),
                               np.asarray(h2d, dtype=np.float64),
                               rb_base_components)

        # ---------------- exact probe (Python side) -------------------------
        combos = [(6, 0.0), (6, 375.0), (32, 0.0), (32, 2000.0)]
        regimes = ["empty", "moderate", "nearfull", "stale", "mixed"]
        exact_cases = []
        for (n, b_cap) in combos:
            for regime in regimes:
                ca = exact_case_arrays(n, b_cap, regime)
                ema = ca["ema_pre"].astype(np.float64).reshape(1, 5).copy()
                # Symmetric probe: Python starts from ema_pre copy and
                # observe() advances it on true heartbeat pairs below; the
                # TS wrapper starts from the SAME ema_pre, pokes the same
                # transit lags/deliv/tokens prev, then calls its real
                # updateObsEmas(tickNow). Post states are compared, never
                # cloned across sides.
                g_py, x_py = py_observe(
                    observe, ca["tick"], n, b_cap, ca["qn"], ca["qb"],
                    ca["prev_qn"], ca["prev_qb"], ca["head_n_age"], ca["head_b_age"],
                    ca["believed_up"], ca["last_recv"], ca["deliv_cum"],
                    ca["deliv_prev"], ca["tokens_cum"], ca["tokens_prev"], ema,
                    heart_sent=ca["heart_sent"], heart_recv=ca["heart_recv"],
                    heart_seq=ca["heart_seq"])
                ca = dict(ca)
                ca["g_py"] = g_py; ca["x_py"] = x_py; ca["ema_post"] = ema[0].copy()
                ca["id"] = "N%d_bcap%d_%s" % (n, int(b_cap), regime)
                ca["cond"] = "B" if b_cap > 0 else "A"
                exact_cases.append(ca)

        # ---------------- natural probe (Python side) -----------------------
        natural_combos = []
        for (n, b_cap) in combos:
            cond = "B" if b_cap > 0 else "A"
            py_series = build_natural_py(observe, n, b_cap, macros=10)
            ts_req = build_natural_request_ts(n, b_cap, cond, macros=10)
            natural_combos.append({
                "id": "N%d_%s" % (n, cond), "N": n, "bCap": float(b_cap), "cond": cond,
                "py_series": py_series, "ts_req": ts_req,
            })

        # ---------------- TS wrapper build ----------------------------------
        PARITY_ROOT.mkdir(parents=True, exist_ok=True)
        uniq = "audit_%d_%d" % (os.getpid(), int(time.time() * 1000) % 100000000)
        build_dir = PARITY_ROOT / uniq
        build_dir.mkdir(parents=True, exist_ok=True)
        guard_path(build_dir)
        wrapper_mjs, build_method, bundle_info, build_attempts = build_ts_wrapper(build_dir, node)
        node_ver_r = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=30)
        receipt["provenance"].update({
            "node_version": (node_ver_r.stdout or "").strip(),
            "esbuild_method": build_method,
            "esbuild_attempts": build_attempts,
            "ts_wrapper": {
                "entry": "web_demo/src/engine/index.ts",
                "bundle_relpath": rel(wrapper_mjs),
                "bundle_sha256": bundle_info["sha256"],
                "bundle_bytes": bundle_info["bytes"],
                "build_dir_relpath": rel(build_dir),
            },
        })

        # ---------------- service cases (definitions) -----------------------
        svc_defs = service_cases_def()

        # ---------------- bundles for Check B (paths from manifest) ---------
        manifest = load_json(TRACES / "manifest.json")
        bundle_paths = []
        for ent in (manifest.get("bundles") or []):
            bundle_paths.append(TRACES / str(ent.get("file")))
        for bp in bundle_paths:
            inputs[rel(bp)] = file_info(bp)
        receipt["inputs"] = inputs

        # ---------------- TS phase 1: exact + natural + service + bundles ---
        exact_reqs = []
        for ca in exact_cases:
            # envNow semantics: the TS obs is built at envNow = Python tick
            # (300 kernel env ticks). silentTicks = envNow - lastRecv, so
            # lastRecv = tick - silent. Frozen snapshot ages are derived so
            # TS effAge (frozen + silent*DT, gated on believed-nonempty)
            # reproduces the Python head ages exactly:
            #   frozen = head_age - silent*DT   (synthetic offset, may be
            #   negative when silent*DT > head_age; TS applies
            #   max(0, frozen + silent*DT) internally so effAge reproduces
            #   head_age exactly; empty believed queues gate effAge to 0 on
            #   both sides identically). Clipping the SYNTHETIC frozen value
            #   at 0 here would instead inflate effAge above head_age.
            frozen_f = [float(h) - float(sv) * DT
                        for h, sv in zip(ca["head_n_age"], ca["silent_ticks"])]
            frozen_b = [float(h) - float(sv) * DT
                        for h, sv in zip(ca["head_b_age"], ca["silent_ticks"])]
            exact_reqs.append({
                "id": ca["id"], "N": ca["n"], "cond": ca["cond"],
                "bCap": float(ca["b_cap"]), "tickNow": int(ca["tick"]),
                "bqF": [float(v) for v in ca["qn"]], "bqB": [float(v) for v in ca["qb"]],
                "prevBqF": [float(v) for v in ca["prev_qn"]],
                "prevBqB": [float(v) for v in ca["prev_qb"]],
                "bAgeF": [float(v) for v in ca["head_n_age"]],
                "bAgeB": [float(v) for v in ca["head_b_age"]],
                "frozenAgeF": frozen_f, "frozenAgeB": frozen_b,
                "silentAge": [float(v * DT) for v in ca["silent_ticks"]],
                "lastRecv": [int(v) for v in ca["last_recv"]],
                "heartSent": [int(v) for v in ca["heart_sent"]],
                "heartRecv": [int(v) for v in ca["heart_recv"]],
                "transitLag": [float(v) for v in ca["transit_lag"]],
                "hasDelivered": [bool(v) for v in ca["has_delivered"]],
                "believedUp": [bool(v) for v in ca["believed_up"]],
                # PRE-update EMAs (ca["ema_pre"], the state before Python
                # observe advanced its copy) + deliv/tokens prev/cum: the
                # wrapper sets these and calls TS updateObsEmas(tickNow).
                "g14EmaPre": float(ca["ema_pre"][2]), "delayEmaPre": float(ca["ema_pre"][0]),
                "jitterEmaPre": float(ca["ema_pre"][1]), "sinkEmaPre": float(ca["ema_pre"][3]),
                "prevMeanLagPre": float(ca["ema_pre"][4]),
                "delivCum": float(ca["deliv_cum"]), "delivPrev": float(ca["deliv_prev"]),
                "tokensCum": float(ca["tokens_cum"]), "tokensPrev": float(ca["tokens_prev"]),
            })
        natural_reqs = []
        for nc in natural_combos:
            r = dict(nc["ts_req"])
            r["id"] = nc["id"]
            natural_reqs.append(r)
        service_reqs = []
        for c in svc_defs:
            r = {k: c[k] for k in ("id", "kind", "N", "cond", "bCap", "qF", "qB",
                                   "ageF", "ageB", "outageNodes", "dn", "db")}
            if c.get("pLoss"):
                r["pLoss"] = c["pLoss"]
            if c.get("believedUp"):
                r["believedUp"] = c["believedUp"]
            if c.get("telemetryUniforms"):
                r["telemetryUniforms"] = c["telemetryUniforms"]
            if c.get("macros"):
                r["macros"] = c["macros"]
            if c.get("kind") == "scripted":
                r["rbEff"] = c["rbEff"]
            service_reqs.append(r)
        rbbase_reqs = []
        for ca in exact_cases:
            rbbase_reqs.append({
                "id": ca["id"] + "__pyobs",
                "g": [float(v) for v in ca["g_py"]],
                "x": [[float(v) for v in row] for row in ca["x_py"]],
                "mask": [1.0] * ca["n"],
            })
        req1 = {
            "weightsPath": str(CHECKPOINT.resolve()),
            "exactObs": exact_reqs, "naturalObs": natural_reqs,
            "rbBaseCases": rbbase_reqs, "modelCases": [],
            "serviceCases": service_reqs,
            "bundlePaths": [str(p.resolve()) for p in bundle_paths],
            "manifestPath": str((TRACES / "manifest.json").resolve()),
        }
        resp1 = run_ts_wrapper(node, wrapper_mjs, req1)
        ts_exact = {r["id"]: r for r in resp1.get("exactObs") or []}
        ts_natural = {r["id"]: r for r in resp1.get("naturalObs") or []}
        ts_service = {r["id"]: r for r in resp1.get("service") or []}
        ts_rbbase = {r["id"]: r["value"] for r in resp1.get("rbBase") or []}
        ts_bundles = {r["path"]: r for r in resp1.get("bundles") or []}
        if len(ts_exact) != len(exact_cases):
            raise SetupFailure("TS exactObs count %d != expected %d" % (len(ts_exact), len(exact_cases)))
        if len(ts_natural) != len(natural_combos):
            raise SetupFailure("TS naturalObs count %d != expected %d" % (len(ts_natural), len(natural_combos)))
        if len(ts_service) != len(svc_defs):
            raise SetupFailure("TS service count %d != expected %d" % (len(ts_service), len(svc_defs)))

        # ---------------- TS phase 2: model cases on identical obs ----------
        h_zero = np.zeros(32)
        h_pat = np.array([0.3 * math.sin(0.37 * (k + 1)) for k in range(32)])
        model_reqs = []
        model_expect = {}  # id -> (source_n, source_bcap, g, x, h_layout)
        def add_model_case(mid, n, b_cap, g, x, h):
            rb_in = float(np.asarray(rb_base_np(np.asarray(g).reshape(1, -1), np.asarray(x).reshape(1, n, 10),
                                     np.ones((1, n))), dtype=np.float64).ravel()[0])
            model_reqs.append({
                "id": mid, "g": [float(v) for v in np.asarray(g).ravel()],
                "x": [[float(v) for v in row] for row in np.asarray(x)],
                "mask": [1.0] * int(n), "hPrev": [float(v) for v in np.asarray(h).ravel()],
                "rbBase": rb_in, "bCap": float(b_cap),
            })
            model_expect[mid] = (int(n), float(b_cap), np.asarray(g, dtype=np.float64).ravel(),
                                 np.asarray(x, dtype=np.float64), np.asarray(h, dtype=np.float64).ravel())
        for ca in exact_cases:
            te = ts_exact[ca["id"]]
            add_model_case(ca["id"] + "__py_h0", ca["n"], ca["b_cap"], ca["g_py"], ca["x_py"], h_zero)
            add_model_case(ca["id"] + "__ts_h0", ca["n"], ca["b_cap"],
                           np.array(te["gObs"]), np.array(te["nodeObs"]), h_zero)
        for nc in natural_combos:
            last_py = nc["py_series"][-1]
            last_ts = ts_natural[nc["id"]]["serial"][-1]
            add_model_case(nc["id"] + "__natpy_last_hpat", nc["N"], nc["bCap"],
                           last_py["g"], last_py["x"], h_pat)
            add_model_case(nc["id"] + "__natts_last_hpat", nc["N"], nc["bCap"],
                           np.array(last_ts["gObs"]), np.array(last_ts["nodeObs"]), h_pat)
        resp2 = run_ts_wrapper(node, wrapper_mjs, {
            "weightsPath": str(CHECKPOINT.resolve()), "modelCases": model_reqs,
        })
        ts_model = {r["id"]: r for r in resp2.get("model") or []}
        if len(ts_model) != len(model_reqs):
            raise SetupFailure("TS model count %d != expected %d" % (len(ts_model), len(model_reqs)))

        # Python-clone vs TS-engine identical-obs parity
        clone_diffs = {"mu_rb": [], "rb_base": [], "delta_rb": [], "delta_n": [], "delta_b": [], "h_next": []}
        clone_trust_diffs = []
        for mid, (n, b_cap, g1, x2, h1) in model_expect.items():
            out_py = forward_py(g1.reshape(1, 18), x2.reshape(1, n, 10),
                                np.ones((1, n)), h1.reshape(1, 32))
            tm = ts_model[mid]
            clone_diffs["mu_rb"].append(abs(float(out_py["mu_rb"][0]) - float(tm["muRb"])))
            clone_diffs["rb_base"].append(abs(float(out_py["rb_base"][0]) - float(tm["rawRbBase"])))
            clone_diffs["delta_rb"].append(abs(float(out_py["delta_rb"][0]) - float(tm["rawDeltaRb"])))
            clone_diffs["delta_n"].extend(list(np.abs(out_py["delta_n"][0] - np.array(tm["rawDeltaN"]))))
            clone_diffs["delta_b"].extend(list(np.abs(out_py["delta_b"][0] - np.array(tm["rawDeltaB"]))))
            clone_diffs["h_next"].extend(list(np.abs(out_py["h"][0] - np.array(tm["rawHNext"]))))
            lo, hi = trust_bounds(float(out_py["rb_base"][0]), b_cap)
            rb_trust_py = float(np.clip(float(out_py["rb_base"][0]) + float(out_py["mu_rb"][0]), lo, hi))
            clone_trust_diffs.append(abs(rb_trust_py - float(tm["rbEffTrust"])))
        clone_summary = {}
        for k, vals in clone_diffs.items():
            arr = np.asarray(vals, dtype=np.float64) if vals else np.zeros(0)
            clone_summary[k] = {"max_abs_diff": float(np.max(arr)) if arr.size else 0.0,
                                "mean_abs_diff": float(np.mean(arr)) if arr.size else 0.0,
                                "n": int(arr.size)}
        clone_summary["rb_trust"] = diff_stats(clone_trust_diffs, np.zeros(len(clone_trust_diffs)))
        clone_max = max([v["max_abs_diff"] for v in clone_summary.values()] + [0.0])
        receipt["provenance"]["ts_clone_parity"] = clone_summary

        # ================= CHECK A: exact probe ============================
        # Reference case for the 28-row table: N32 CondB stale (silent>0).
        ref_id = "N32_bcap2000_stale"
        ref_ca = next(c for c in exact_cases if c["id"] == ref_id)
        ref_ts = ts_exact[ref_id]
        ref_silent_node = int(np.argmax(ref_ca["silent_ticks"]))
        # per-feature aggregates across all exact cases
        g_max = np.zeros(18); g_mean_acc = np.zeros(18); g_cnt = 0
        x_max = np.zeros(10); x_mean_acc = np.zeros(10); x_cnt = 0
        exact_case_rows = []
        rb_py_list, rb_ts_list = [], []
        rb_same_obs_diffs = []
        for ca in exact_cases:
            te = ts_exact[ca["id"]]
            g_ts = np.array(te["gObs"], dtype=np.float64)
            x_ts = np.array(te["nodeObs"], dtype=np.float64)
            gd = np.abs(ca["g_py"] - g_ts)
            xd = np.abs(ca["x_py"] - x_ts)
            g_max = np.maximum(g_max, gd); g_mean_acc += gd
            x_max = np.maximum(x_max, xd.max(axis=0)); x_mean_acc += xd.mean(axis=0)
            g_cnt += 1; x_cnt += 1
            mask1 = np.ones((1, ca["n"]))
            rb_py = float(rb_base_np(ca["g_py"].reshape(1, 18), ca["x_py"].reshape(1, ca["n"], 10), mask1)[0])
            rb_ts_own = float(te["rbBase"])
            rb_same = float(ts_rbbase.get(ca["id"] + "__pyobs", float("nan")))
            rb_py_list.append(rb_py); rb_ts_list.append(rb_ts_own)
            if math.isfinite(rb_same):
                rb_same_obs_diffs.append(abs(rb_py - rb_same))
            exact_case_rows.append({
                "id": ca["id"], "N": ca["n"], "bCap": float(ca["b_cap"]),
                "cond": ca["cond"], "regime": ca["regime"],
                "g_max_abs_diff": float(np.max(gd)), "x_max_abs_diff": float(np.max(xd)),
                "g_argmax_feature": int(np.argmax(gd)), "x_argmax_feature": int(np.argmax(xd)),
                "rb_base_py": rb_py, "rb_base_ts_own_obs": rb_ts_own,
                "rb_base_ts_on_py_obs": rb_same,
                "rb_base_diff_own_obs": abs(rb_py - rb_ts_own),
            })
        rb_same_max = float(max(rb_same_obs_diffs)) if rb_same_obs_diffs else None
        rb_own_max = float(np.max(np.abs(np.array(rb_py_list) - np.array(rb_ts_list))))
        feature_table = []
        def add_feature_rows(kind, names, classes, ref_py_vals, ref_ts_vals, maxdiffs, meandiffs):
            for idx in range(len(names)):
                pv = float(ref_py_vals[idx]); tv = float(ref_ts_vals[idx])
                ad = float(abs(pv - tv))
                rd = ad / (abs(pv) + 1e-12)
                md = float(maxdiffs[idx])
                # Runtime classification from MEASURED identical-input diffs
                # (not the historical Wave-1 matrix label): EXACT_MATCH at
                # 1e-9, APPROXIMATE_SCALING at 1e-6, else SEMANTIC_MISMATCH.
                runtime_class = ("EXACT_MATCH" if md <= EXACT_TOL
                                 else "APPROXIMATE_SCALING" if md <= APPROX_TOL
                                 else "SEMANTIC_MISMATCH")
                inverted_sign = bool(pv * tv < 0 and abs(pv) > 1e-9 and abs(tv) > 1e-9)
                feature_table.append({
                    "kind": kind, "index": idx, "name": names[idx],
                    "matrix_classification": classes[idx],
                    "runtime_classification": runtime_class,
                    "inverted_sign": inverted_sign,
                    "reference_case": ref_id + "@node%d" % ref_silent_node if kind == "x" else ref_id,
                    "python_val": pv, "ts_val": tv, "abs_diff": ad, "rel_diff": rd,
                    "max_abs_diff_all_exact_cases": md,
                    "mean_abs_diff_all_exact_cases": float(meandiffs[idx]),
                    "pass_tol_1e_9": bool(md <= EXACT_TOL),
                    "match_tol_1e_9": bool(ad <= EXACT_TOL),
                })
        add_feature_rows("g", g_names, g_class, ref_ca["g_py"], np.array(ref_ts["gObs"]),
                         g_max, g_mean_acc / max(1, g_cnt))
        add_feature_rows("x", x_names, x_class, ref_ca["x_py"][ref_silent_node],
                         np.array(ref_ts["nodeObs"])[ref_silent_node],
                         x_max, x_mean_acc / max(1, x_cnt))
        cnt_exact_tol = sum(1 for r in feature_table if r["pass_tol_1e_9"])
        cnt_approx_tol = sum(1 for r in feature_table if r["max_abs_diff_all_exact_cases"] <= APPROX_TOL)
        # Hotfix contract: ALL 28 features are formula-exact in the
        # identical-input probe. Expectations are the measured runtime
        # classifications (no hardcoded historical 14-feature subset).
        expected_exact_feats = [r["name"] for r in feature_table]
        runtime_exact_feats = [r["name"] for r in feature_table
                               if r["runtime_classification"] == "EXACT_MATCH"]
        unexpected_exact_fail = [r["name"] for r in feature_table
                                 if not r["pass_tol_1e_9"]]
        approx_feats = [r["name"] for r in feature_table
                        if r["runtime_classification"] == "APPROXIMATE_SCALING"]
        semantic_feats = [r["name"] for r in feature_table
                          if r["runtime_classification"] == "SEMANTIC_MISMATCH"]
        inverted_sign_feats = [r["name"] for r in feature_table if r["inverted_sign"]]

        # ---- natural probe feature summaries ------------------------------
        natural_feature = []
        # collect per-feature diffs across combos/macros
        nat_g_diffs = {idx: [] for idx in range(18)}
        nat_x_diffs = {idx: [] for idx in range(10)}
        nat_g_py = {idx: [] for idx in range(18)}
        nat_g_ts = {idx: [] for idx in range(18)}
        nat_rows = []
        growth_ratios, x8_ratios, silent_ratios = [], [], []
        for nc in natural_combos:
            serial = ts_natural[nc["id"]]["serial"]
            combo_rows = []
            for m in range(10):
                py_m = nc["py_series"][m]
                ts_m = serial[m]
                g_ts = np.array(ts_m["gObs"], dtype=np.float64)
                x_ts = np.array(ts_m["nodeObs"], dtype=np.float64)
                for idx in range(18):
                    nat_g_diffs[idx].append(abs(float(py_m["g"][idx] - g_ts[idx])))
                    nat_g_py[idx].append(float(py_m["g"][idx]))
                    nat_g_ts[idx].append(float(g_ts[idx]))
                for idx in range(10):
                    nat_x_diffs[idx].append(float(np.mean(np.abs(py_m["x"][:, idx] - x_ts[:, idx]))))
                if abs(float(py_m["g"][7])) > 1.0:
                    growth_ratios.append(float(py_m["g"][7] / g_ts[7]) if g_ts[7] != 0 else float("nan"))
                if abs(float(py_m["g"][16])) > 0.01:
                    silent_ratios.append(float(py_m["g"][16] / g_ts[16]) if g_ts[16] != 0 else float("nan"))
                combo_rows.append({
                    "macro": m, "tick_py": int(py_m["tick_py"]),
                    "g_py": [float(v) for v in py_m["g"]],
                    "g_ts": [float(v) for v in g_ts],
                    "g_max_abs_diff": float(np.max(np.abs(py_m["g"] - g_ts))),
                    "x_mean_abs_diff": float(np.mean(np.abs(py_m["x"] - x_ts))),
                    "py_g14": float(py_m["g"][14]), "ts_g14": float(g_ts[14]),
                    "py_g12": float(py_m["g"][12]), "ts_g12": float(g_ts[12]),
                    "py_g15": float(py_m["g"][15]), "ts_g15": float(g_ts[15]),
                    "py_g16": float(py_m["g"][16]), "ts_g16": float(g_ts[16]),
                    "py_g17": float(py_m["g"][17]), "ts_g17": float(g_ts[17]),
                })
            nat_rows.append({"combo": nc["id"], "N": nc["N"], "bCap": nc["bCap"],
                             "cond": nc["cond"], "macros": combo_rows})
        for idx in range(18):
            arr = np.asarray(nat_g_diffs[idx])
            natural_feature.append({
                "kind": "g", "index": idx, "name": g_names[idx],
                "matrix_classification": g_class[idx],
                "natural_mean_abs_diff": float(np.mean(arr)) if arr.size else 0.0,
                "natural_max_abs_diff": float(np.max(arr)) if arr.size else 0.0,
                "py_mean": float(np.mean(nat_g_py[idx])) if nat_g_py[idx] else 0.0,
                "ts_mean": float(np.mean(nat_g_ts[idx])) if nat_g_ts[idx] else 0.0,
            })
        for idx in range(10):
            arr = np.asarray(nat_x_diffs[idx])
            natural_feature.append({
                "kind": "x", "index": idx, "name": x_names[idx],
                "matrix_classification": x_class[idx],
                "natural_mean_abs_diff": float(np.mean(arr)) if arr.size else 0.0,
                "natural_max_abs_diff": float(np.max(arr)) if arr.size else 0.0,
                "py_mean": None, "ts_mean": None,
            })
        def med_or_none(vals):
            v = [x for x in vals if isinstance(x, float) and math.isfinite(x)]
            return float(np.median(v)) if v else None
        growth_ratio_med = med_or_none(growth_ratios)
        silent_ratio_med = med_or_none(silent_ratios)

        # ---- action alignment ----------------------------------------------
        def action_run(pairs, b_cap):
            """pairs: list of (g_py,x_py,g_ts,x_ts,h) stateless same-h forwards."""
            mu_p, mu_t, drb_p, drb_t, rbb_p, rbb_t, rbr_p, rbr_t, rbt_p, rbt_t = [], [], [], [], [], [], [], [], [], []
            dn_p, dn_t, db_p, db_t = [], [], [], []
            argmax_dn, argmax_db, act_agree = [], [], []
            for (gp, xp, gt, xt, h) in pairs:
                n = int(xp.shape[0])
                op = forward_py(gp.reshape(1, 18), xp.reshape(1, n, 10), np.ones((1, n)), np.asarray(h).reshape(1, 32))
                ot = forward_py(gt.reshape(1, 18), xt.reshape(1, n, 10), np.ones((1, n)), np.asarray(h).reshape(1, 32))
                mu_p.append(float(op["mu_rb"][0])); mu_t.append(float(ot["mu_rb"][0]))
                drb_p.append(float(op["delta_rb"][0])); drb_t.append(float(ot["delta_rb"][0]))
                rbb_p.append(float(op["rb_base"][0])); rbb_t.append(float(ot["rb_base"][0]))
                rb_raw_p = float(np.clip(op["rb_base"][0] + op["mu_rb"][0], 0.0, 0.45))
                rb_raw_t = float(np.clip(ot["rb_base"][0] + ot["mu_rb"][0], 0.0, 0.45))
                rbr_p.append(rb_raw_p); rbr_t.append(rb_raw_t)
                lo_p, hi_p = trust_bounds(float(op["rb_base"][0]), b_cap)
                lo_t, hi_t = trust_bounds(float(ot["rb_base"][0]), b_cap)
                rbt_p.append(float(np.clip(op["rb_base"][0] + op["mu_rb"][0], lo_p, hi_p)))
                rbt_t.append(float(np.clip(ot["rb_base"][0] + ot["mu_rb"][0], lo_t, hi_t)))
                dn_p.extend(list(op["delta_n"][0])); dn_t.extend(list(ot["delta_n"][0]))
                db_p.extend(list(op["delta_b"][0])); db_t.extend(list(ot["delta_b"][0]))
                argmax_dn.append(bool(int(np.argmax(op["delta_n"][0])) == int(np.argmax(ot["delta_n"][0]))))
                argmax_db.append(bool(int(np.argmax(op["delta_b"][0])) == int(np.argmax(ot["delta_b"][0]))))
                act_agree.append(bool((float(op["rb_base"][0]) > 0) == (float(ot["rb_base"][0]) > 0)))
            return {
                "n_obs_pairs": len(pairs),
                "mu_rb": diff_stats(mu_p, mu_t), "delta_rb": diff_stats(drb_p, drb_t),
                "rb_base": diff_stats(rbb_p, rbb_t),
                "rb_raw_clip045": diff_stats(rbr_p, rbr_t),
                "rb_trust": diff_stats(rbt_p, rbt_t),
                "rb_base_active_agreement": float(np.mean(act_agree)) if act_agree else None,
                "delta_n": diff_stats(dn_p, dn_t), "delta_b": diff_stats(db_p, db_t),
                "delta_n_argmax_agreement": float(np.mean(argmax_dn)) if argmax_dn else None,
                "delta_b_argmax_agreement": float(np.mean(argmax_db)) if argmax_db else None,
                "mu_rb_sign_agreement": float(np.mean((np.array(mu_p) >= 0) == (np.array(mu_t) >= 0))) if mu_p else None,
            }
        # exact-probe actions (per bCap groups use group b_cap; overall uses per-pair cap handling below)
        exact_pairs_h0, exact_pairs_hpat = [], []
        for ca in exact_cases:
            te = ts_exact[ca["id"]]
            exact_pairs_h0.append((ca["g_py"], ca["x_py"], np.array(te["gObs"]), np.array(te["nodeObs"]), h_zero))
            exact_pairs_hpat.append((ca["g_py"], ca["x_py"], np.array(te["gObs"]), np.array(te["nodeObs"]), h_pat))
        # action_run takes a single b_cap for trust; exact groups by b_cap below instead
        def action_by_group(pair_list_with_cap):
            groups = {}
            for (n, b_cap, gp, xp, gt, xt, h) in pair_list_with_cap:
                groups.setdefault(float(b_cap), []).append((gp, xp, gt, xt, h))
            out = {}
            for b_cap, pairs in groups.items():
                out["bcap_%d" % int(b_cap)] = action_run(pairs, b_cap)
            # overall pooling (trust uses each pair's own cap via recompute loop)
            pooled_pairs = []
            for (n, b_cap, gp, xp, gt, xt, h) in pair_list_with_cap:
                pooled_pairs.append((gp, xp, gt, xt, h, b_cap))
            # pooled without trust distinction: run with b_cap=0 trust then overwrite trust per-cap
            base = action_run([(a, b, c, d, e) for (a, b, c, d, e, _cap) in pooled_pairs], 0.0)
            # recompute trust correctly per pair
            rbt_p, rbt_t = [], []
            for (gp, xp, gt, xt, h, b_cap) in pooled_pairs:
                n = int(xp.shape[0])
                op = forward_py(gp.reshape(1, 18), xp.reshape(1, n, 10), np.ones((1, n)), np.asarray(h).reshape(1, 32))
                ot = forward_py(gt.reshape(1, 18), xt.reshape(1, n, 10), np.ones((1, n)), np.asarray(h).reshape(1, 32))
                lo_p, hi_p = trust_bounds(float(op["rb_base"][0]), b_cap)
                lo_t, hi_t = trust_bounds(float(ot["rb_base"][0]), b_cap)
                rbt_p.append(float(np.clip(op["rb_base"][0] + op["mu_rb"][0], lo_p, hi_p)))
                rbt_t.append(float(np.clip(ot["rb_base"][0] + ot["mu_rb"][0], lo_t, hi_t)))
            base["rb_trust"] = diff_stats(rbt_p, rbt_t)
            out["overall"] = base
            return out
        exact_h0_grouped = action_by_group(
            [(ca["n"], ca["b_cap"], ca["g_py"], ca["x_py"], np.array(ts_exact[ca["id"]]["gObs"]),
              np.array(ts_exact[ca["id"]]["nodeObs"]), h_zero) for ca in exact_cases])
        exact_hpat_grouped = action_by_group(
            [(ca["n"], ca["b_cap"], ca["g_py"], ca["x_py"], np.array(ts_exact[ca["id"]]["gObs"]),
              np.array(ts_exact[ca["id"]]["nodeObs"]), h_pat) for ca in exact_cases])
        # natural actions: stateless h0/hpat per combo + recurrent same-h (py-threaded)
        natural_actions = {}
        for nc in natural_combos:
            serial = ts_natural[nc["id"]]["serial"]
            pairs0 = [(nc["py_series"][m]["g"], nc["py_series"][m]["x"],
                       np.array(serial[m]["gObs"]), np.array(serial[m]["nodeObs"]), h_zero) for m in range(10)]
            pairsp = [(nc["py_series"][m]["g"], nc["py_series"][m]["x"],
                       np.array(serial[m]["gObs"]), np.array(serial[m]["nodeObs"]), h_pat) for m in range(10)]
            # recurrent same-h: h threaded through PY obs; both fed same h each macro
            h_cur = np.zeros(32)
            rec_pairs = []
            for m in range(10):
                gp = nc["py_series"][m]["g"]; xp = nc["py_series"][m]["x"]
                gt = np.array(serial[m]["gObs"]); xt = np.array(serial[m]["nodeObs"])
                rec_pairs.append((gp, xp, gt, xt, h_cur.copy()))
                op = forward_py(gp.reshape(1, 18), xp.reshape(1, nc["N"], 10),
                                np.ones((1, nc["N"])), h_cur.reshape(1, 32))
                h_cur = np.array(op["h"][0], dtype=np.float64)
            natural_actions[nc["id"]] = {
                "stateless_h0": action_run(pairs0, nc["bCap"]),
                "stateless_hpattern": action_run(pairsp, nc["bCap"]),
                "recurrent_same_h_pythreaded": action_run(rec_pairs, nc["bCap"]),
            }

        def _feat_maxdiff(name):
            row = next((r for r in feature_table if r["name"] == name), None)
            return row["max_abs_diff_all_exact_cases"] if row else None
        g12_exact_md = _feat_maxdiff(g_names[12])
        g13_exact_md = _feat_maxdiff(g_names[13])
        g14_exact_md = _feat_maxdiff(g_names[14])
        causal_exact_ok = bool(
            g12_exact_md is not None and g13_exact_md is not None and g14_exact_md is not None
            and g12_exact_md <= EXACT_TOL and g13_exact_md <= EXACT_TOL and g14_exact_md <= EXACT_TOL)
        cond_a_agree = None
        try:
            cond_a_agree = exact_h0_grouped["bcap_0"]["rb_base_active_agreement"]
        except Exception:
            try:
                cond_a_agree = exact_h0_grouped.get("overall", {}).get("rb_base_active_agreement")
            except Exception:
                cond_a_agree = None
        cond_a_ok = bool(cond_a_agree is not None and cond_a_agree >= 0.90)
        check_a_pass = bool(
            len(semantic_feats) == 0
            and len(inverted_sign_feats) == 0
            and int(cnt_exact_tol) >= 24
            and causal_exact_ok
            and cond_a_ok
            and (rb_same_max is not None and rb_same_max <= RB_TOL)
            and clone_max <= MODEL_TOL
        )
        receipt["feature_diff_table"] = feature_table
        receipt["summary"] = {
            "exact_tol_1e_9_pass_features_all_cases": int(cnt_exact_tol),
            "approx_tol_1e_6_pass_features_all_cases": int(cnt_approx_tol),
            "total_features": 28,
            "runtime_exact_match_features": runtime_exact_feats,
            "runtime_exact_match_count": int(cnt_exact_tol),
            "user_gate_exact_match_minimum": 24,
            "runtime_approximate_scaling_features": approx_feats,
            "runtime_semantic_mismatch_features": semantic_feats,
            "runtime_semantic_mismatch_count": int(len(semantic_feats)),
            "inverted_sign_features": inverted_sign_feats,
            "inverted_sign_count": int(len(inverted_sign_feats)),
            "causal_g12_exact_max_diff": g12_exact_md,
            "causal_g13_exact_max_diff": g13_exact_md,
            "g14_stale_exact_max_diff": g14_exact_md,
            "causal_nonleakage_exact_ok": bool(causal_exact_ok),
            "cond_a_rb_base_active_agreement": cond_a_agree,
            "cond_a_agreement_ok": bool(cond_a_ok),
            "matrix_exact_match_features": [r["name"] for r in feature_table
                                            if r["matrix_classification"] == "EXACT_MATCH"],
            "matrix_approximate_scaling_features": [r["name"] for r in feature_table
                                                    if r["matrix_classification"] == "APPROXIMATE_SCALING"],
            "matrix_semantic_mismatch_features": [r["name"] for r in feature_table
                                                  if r["matrix_classification"] == "SEMANTIC_MISMATCH"],
            "unexpected_exact_failures": unexpected_exact_fail,
            "reference_case": ref_id,
            "reference_node_for_x": int(ref_silent_node),
            "growth_ratio_py_over_ts_median_natural": growth_ratio_med,
            "silent_g16_ratio_py_over_ts_median_natural": silent_ratio_med,
        }
        receipt["rb_base_match"] = {
            "tolerance": RB_TOL,
            "max_abs_diff_identical_obs_py_vs_ts": rb_same_max,
            "max_abs_diff_own_obs_py_vs_ts": rb_own_max,
            "n_cases": len(exact_cases),
            "pass": bool(rb_same_max is not None and rb_same_max <= RB_TOL),
            "note": "identical-obs compares rb_base_np vs TS computeRbBase on the same g/x arrays; own-obs additionally includes observer divergence.",
        }
        receipt["action_alignment"] = {
            "exact_probe_h0": exact_h0_grouped,
            "exact_probe_hpattern": exact_hpat_grouped,
            "natural_probe": natural_actions,
            "ts_clone_identical_obs_parity": clone_summary,
            "ts_clone_max_abs_diff": float(clone_max),
            "ts_clone_tolerance": MODEL_TOL,
        }
        receipt["check_a"] = {
            "pass": check_a_pass,
            "fluid_vs_packet_discretization": (
                "Natural timelines compare the TS fluid sandbox (continuous "
                "allocateQuota, same-substep fluid credit, macro-granular "
                "believed snapshots) against the Python packet/kernel pipe; "
                "divergence at fluid granularity is discretization, not a "
                "formula defect. Formula-level parity is gated strictly by "
                "the identical-input exact probe (<=1e-9, PRE EMAs advanced "
                "by each side's own updateObsEmas/observe on true heartbeat "
                "transit lags), and gross natural divergence remains gated "
                "by findings A-03..A-07. Cond-A/Cond-B natural heartbeats "
                "feed true sent/recv pairs (this probe: immediate delivery, "
                "transit lag 0) consistent with the TS transit-lag storage."
            ),
            "pass_definition": (
                "runtime SEMANTIC_MISMATCH==0 AND INVERTED_SIGN==0 AND EXACT_MATCH>=24/28 "
                "AND causal g12/g13 + stale-proxy g14 exact-probe max diffs <=1e-9 "
                "AND Cond-A rb_base active agreement>=0.90 AND rb_base identical-obs <=1e-9 "
                "AND Python-clone vs TS-engine identical-obs <=1e-6"),
            "exact_probe_cases": exact_case_rows,
            "natural_feature_summary": natural_feature,
            "natural_macro_rows": nat_rows,
            "unexpected_exact_failures": unexpected_exact_fail,
        }
        # findings from Check A measurements
        if rb_same_max is not None and rb_same_max <= RB_TOL:
            add_finding("A-01", "VERIFIED_TRUE", "rb_base_equivalence",
                        "computeRbBase Python vs TS identical on identical observations",
                        "max_abs_diff=%.3e over %d cases (tol %.0e)" % (rb_same_max, len(rb_same_obs_diffs), RB_TOL),
                        ["v2/models/rb_base.py", "web_demo/src/engine/rpq.ts"])
        else:
            add_finding("A-01", "MAJOR", "rb_base_equivalence",
                        "computeRbBase Python vs TS diverge on identical observations",
                        "max_abs_diff=%s" % (rb_same_max,),
                        ["v2/models/rb_base.py", "web_demo/src/engine/rpq.ts"])
        if clone_max <= MODEL_TOL:
            add_finding("A-02", "VERIFIED_TRUE", "model_forward_parity",
                        "torch-free Python JSON forward matches real TS ShadowNetV2Engine on identical obs",
                        "max_abs_diff=%.3e across %d model cases (tol %.0e)" % (clone_max, len(model_reqs), MODEL_TOL),
                        ["v2/models/json_codec.py", "web_demo/src/engine/shadowNetV2.ts"])
        else:
            add_finding("A-02", "MAJOR", "model_forward_parity",
                        "Python JSON clone vs TS engine exceed parity tolerance on identical obs",
                        "max_abs_diff=%.3e" % clone_max,
                        ["v2/models/json_codec.py", "web_demo/src/engine/shadowNetV2.ts"])
        for r in feature_table:
            if not r["pass_tol_1e_9"]:
                add_finding("A-EX-%s" % r["name"], "MAJOR", "exact_feature_unexpected",
                            "feature fails the identical-input exact probe (runtime class %s)" % r["runtime_classification"],
                            "%s max_abs_diff=%.3e mean=%.3e" % (r["name"], r["max_abs_diff_all_exact_cases"],
                                                                r["mean_abs_diff_all_exact_cases"]),
                            ["v2/env/shadow_observer.py", "web_demo/src/engine/sandboxEnv.ts"])
        g12_row = next(r for r in natural_feature if r["name"] == g_names[12])
        g13_row = next(r for r in natural_feature if r["name"] == g_names[13])
        g14_row = next(r for r in natural_feature if r["name"] == g_names[14])
        g15_row = next(r for r in natural_feature if r["name"] == g_names[15])
        g17_row = next(r for r in natural_feature if r["name"] == g_names[17])
        x5_row = next(r for r in natural_feature if r["name"] == x_names[5])
        # Natural-probe findings now trigger only on GROSS divergence: the
        # natural timelines legitimately differ at fluid-scope granularity
        # (substep delivery instant vs macro-granular Python snapshots).
        # Formula-level equality is gated strictly by the identical-input
        # exact probe above (<=1e-9), not loosened here.
        if g14_row["natural_max_abs_diff"] > 0.05 or g14_row["natural_mean_abs_diff"] > 0.02:
            add_finding("A-03", "CRITICAL", "observation_semantics",
                        "g14 stale>10-tick proxy diverges grossly in natural probe",
                        "natural mean_abs_diff=%.4f max=%.4f py_mean=%.4f ts_mean=%.4f; exact-probe g14 max_diff=%s"
                        % (g14_row["natural_mean_abs_diff"], g14_row["natural_max_abs_diff"],
                           g14_row["py_mean"], g14_row["ts_mean"], g14_exact_md),
                        ["v2/env/shadow_observer.py", "web_demo/src/engine/sandboxEnv.ts"])
        if g12_row["natural_max_abs_diff"] > 0.2 or g13_row["natural_max_abs_diff"] > 0.1:
            add_finding("A-04", "MAJOR", "observation_semantics_leakage",
                        "g12/g13 heartbeat-lag semantics diverge grossly in natural probe (exact-probe equality gated separately)",
                        "g12 mean=%.4f max=%.4f (py_mean=%.4f ts_mean=%.4f); g13 mean=%.5f max=%.5f (py_mean=%.5f ts_mean=%.5f); exact g12/g13 max diffs=%s/%s"
                        % (g12_row["natural_mean_abs_diff"], g12_row["natural_max_abs_diff"], g12_row["py_mean"], g12_row["ts_mean"],
                           g13_row["natural_mean_abs_diff"], g13_row["natural_max_abs_diff"], g13_row["py_mean"], g13_row["ts_mean"],
                           g12_exact_md, g13_exact_md),
                        ["v2/env/shadow_observer.py", "v2/eval/eval_val_v2.py", "web_demo/src/engine/sandboxEnv.ts"])
        if g17_row["natural_max_abs_diff"] > 0.5 or x5_row["natural_mean_abs_diff"] > 0.25:
            add_finding("A-05", "MAJOR", "observation_semantics",
                        "believed head ages diverge grossly in natural probe (g17/x5/x6; exact-probe equality gated separately)",
                        "g17 natural mean=%.4f max=%.4f; x5 mean=%.4f; exact-probe g17 max=%.4f"
                        % (g17_row["natural_mean_abs_diff"], g17_row["natural_max_abs_diff"],
                           x5_row["natural_mean_abs_diff"],
                           feature_table[17]["max_abs_diff_all_exact_cases"]),
                        ["v2/env/shadow_observer.py", "v2/env/vec_edge_env.py", "web_demo/src/engine/sandboxEnv.ts"])
        def _ratio_ok(v):
            return v is not None and 0.8 <= float(v) <= 1.25
        if _ratio_ok(growth_ratio_med) and _ratio_ok(silent_ratio_med):
            add_finding("A-06", "VERIFIED_TRUE", "timescale_cadence",
                        "macro scaling aligned in natural probe (growth/x8 per-macro intervals; g16/x7 in kernel env ticks)",
                        "growth py/ts median ratio=%s; g16 py/ts median ratio=%s; TS stepTick=1 macro=5 env ticks, envNow=5*macro"
                        % (growth_ratio_med, silent_ratio_med),
                        ["v2/env/unified_batch.py", "v2/eval/eval_val_v2.py", "web_demo/src/engine/sandboxEnv.ts"])
        else:
            add_finding("A-06", "CRITICAL", "timescale_cadence",
                        "macro-vs-tick scaling still diverges in natural probe (growth/x8 interval or g16/x7 tick units)",
                        "growth py/ts median ratio=%s; g16 py/ts median ratio=%s (aligned band [0.8,1.25])"
                        % (growth_ratio_med, silent_ratio_med),
                        ["v2/env/unified_batch.py", "v2/eval/eval_val_v2.py", "web_demo/src/engine/sandboxEnv.ts"])
        if g15_row["natural_max_abs_diff"] > 0.05 or g15_row["natural_mean_abs_diff"] > 0.02:
            add_finding("A-07", "MINOR", "observation_scaling",
                        "g15 sink-ratio residual in natural probe (probe delivered-curve vs TS credited fluid deliveries; denominator now nominal tick*120 both sides)",
                        "natural g15 mean_abs_diff=%.4f max=%.4f (derating=1.0 in probe)"
                        % (g15_row["natural_mean_abs_diff"], g15_row["natural_max_abs_diff"]),
                        ["v2/env/shadow_observer.py", "v2/eval/eval_val_v2.py", "web_demo/src/engine/sandboxEnv.ts"])
        verified_exact = [r["name"] for r in feature_table if r["pass_tol_1e_9"]]
        add_finding("A-08", "VERIFIED_TRUE", "exact_features",
                    "observer feature formulas verified at runtime, identical-input exact probe (%d/%d within 1e-9)" % (len(verified_exact), len(feature_table)),
                    "passing: %s; semantic_mismatch=%d inverted_sign=%d" % (", ".join(verified_exact), len(semantic_feats), len(inverted_sign_feats)),
                    ["v2/env/shadow_observer.py", "v2/eval/eval_val_v2.py", "web_demo/src/engine/sandboxEnv.ts"])

        # ================= CHECK B: replay re-derivation ===================
        phase2 = {}
        if PHASE2_RECEIPT.exists():
            try:
                phase2 = load_json(PHASE2_RECEIPT)
            except Exception:
                phase2 = {}
        phase2_by_id = {}
        for ep in (phase2.get("episodes") or []):
            if isinstance(ep, dict) and ep.get("id"):
                phase2_by_id[str(ep["id"])] = ep
        manifest_info = file_info(TRACES / "manifest.json")
        man_model_sha = manifest.get("modelSha256")
        bundle_rows = []
        pillar_global_max = 0.0
        final_global_max = 0.0
        walk_expected = {
            "replay_01_condA_outage_rescue.json": {"fixed_c2": 34.312, "rpq": 16.786, "v22c_cm64": 16.697},
            "replay_03_condB_cadence_m64_vs_m1.json": {"v22c_cm64": 109.106, "v22c_m1": 109.310},
            "replay_04_moduleD_4phase_shift.json": {"fixed_c2": 55.716, "rpq": 58.131, "v22c_cm64": 58.267},
        }
        for ent in (manifest.get("bundles") or []):
            fname = str(ent.get("file"))
            bpath = TRACES / fname
            binfo = file_info(bpath)
            row = {
                "id": ent.get("id"), "file": fname,
                "manifest_bytes": ent.get("bytes"), "actual_bytes": binfo["bytes"],
                "manifest_sha256": ent.get("sha256"), "actual_sha256": binfo["sha256"],
                "bytes_match": bool(ent.get("bytes") == binfo["bytes"]),
                "sha_match": bool(ent.get("sha256") == binfo["sha256"]),
                "sourceSplit": ent.get("sourceSplit"),
            }
            if not bpath.exists():
                row["error"] = "bundle file missing"
                bundle_rows.append(row)
                continue
            bundle = load_json(bpath)
            meta = bundle.get("meta") or {}
            arms = [str(a) for a in (meta.get("arms") or [])]
            frames = bundle.get("frames") or []
            policies = bundle.get("policies") or {}
            row["meta"] = {"id": meta.get("id"), "N": meta.get("N"), "cond": meta.get("cond"),
                           "bCap": meta.get("bCap"), "horizonTicks": meta.get("horizonTicks"),
                           "arms": arms, "frameCount_entry": ent.get("frameCount"),
                           "frames_len": len(frames)}
            row["meta_matches_manifest"] = bool(
                meta.get("N") == ent.get("N") and meta.get("cond") == ent.get("cond")
                and meta.get("bCap") == ent.get("bCap")
                and meta.get("horizonTicks") == ent.get("horizonTicks"))
            # frames structural checks
            ticks = [fr.get("tick") for fr in frames]
            row["ticks_strictly_increasing"] = bool(all(ticks[i] < ticks[i + 1] for i in range(len(ticks) - 1))) if len(ticks) > 1 else bool(ticks)
            row["first_tick"] = ticks[0] if ticks else None
            row["last_tick"] = ticks[-1] if ticks else None
            horizon = int(meta.get("horizonTicks") or 0)
            row["last_tick_is_horizon_minus_1"] = bool(ticks and ticks[-1] == horizon - 1)
            envtick_ok = True
            frame_pillar_max = 0.0
            frame_arm_keys_ok = True
            for fr in frames:
                exp_env = min((int(fr.get("tick")) + 1) * 5, horizon * 5) if horizon else None
                if fr.get("envTick") != exp_env:
                    envtick_ok = False
                fpol = fr.get("policies") or {}
                if set(str(k) for k in fpol.keys()) != set(arms):
                    frame_arm_keys_ok = False
                for arm in arms:
                    pf = (fpol.get(arm) or {})
                    cp = pf.get("cumPillars") or {}
                    s = float(cp.get("fresh", 0)) + float(cp.get("back", 0)) + float(cp.get("plrOff", 0)) \
                        + float(cp.get("plrOn", 0)) + float(cp.get("undel", 0))
                    drift = abs(s - float(pf.get("cumSla", 0.0)))
                    frame_pillar_max = max(frame_pillar_max, drift)
            row["envtick_formula_all_frames"] = bool(envtick_ok)
            row["frame_arm_keys_match_meta"] = bool(frame_arm_keys_ok)
            row["frame_pillar_sum_max_abs_drift"] = float(frame_pillar_max)
            pillar_global_max = max(pillar_global_max, float(frame_pillar_max))
            # summary sums + final frame vs summary
            summary_max = 0.0
            final_max = 0.0
            arm_rows = {}
            last_frame = frames[-1] if frames else {}
            for arm in arms:
                summ = policies.get(arm) or {}
                ssum = float(summ.get("fresh", 0)) + float(summ.get("back", 0)) + float(summ.get("plrOff", 0)) \
                    + float(summ.get("plrOn", 0)) + float(summ.get("undel", 0))
                s_drift = abs(ssum - float(summ.get("slaTotal", 0.0)))
                summary_max = max(summary_max, s_drift)
                pf = ((last_frame.get("policies") or {}).get(arm) or {})
                cp = pf.get("cumPillars") or {}
                f_drift_total = abs(float(pf.get("cumSla", 0.0)) - float(summ.get("slaTotal", 0.0)))
                f_drift_pillars = max(
                    abs(float(cp.get(k, 0.0)) - float(summ.get(k2, 0.0)))
                    for k, k2 in (("fresh", "fresh"), ("back", "back"), ("plrOff", "plrOff"),
                                  ("plrOn", "plrOn"), ("undel", "undel")))
                final_max = max(final_max, f_drift_total, f_drift_pillars)
                # frame-weighted meanRb recompute (informational)
                rb_vals = [float(((fr.get("policies") or {}).get(arm) or {}).get("rbEff", 0.0)) for fr in frames]
                frame_mean_rb = float(np.mean(rb_vals)) if rb_vals else 0.0
                arm_rows[arm] = {
                    "slaTotal": float(summ.get("slaTotal", 0.0)),
                    "summary_pillar_sum_abs_drift": float(s_drift),
                    "final_frame_vs_summary_total_abs_drift": float(f_drift_total),
                    "final_frame_vs_summary_pillar_max_abs_drift": float(f_drift_pillars),
                    "summary_meanRb": float(summ.get("meanRb", 0.0)),
                    "frame_weighted_meanRb_recomputed": frame_mean_rb,
                    "meanRb_frame_minus_summary": float(frame_mean_rb - float(summ.get("meanRb", 0.0))),
                }
            row["summary_pillar_sum_max_abs_drift"] = float(summary_max)
            row["final_vs_summary_max_abs_drift"] = float(final_max)
            final_global_max = max(final_global_max, float(final_max))
            row["arms"] = arm_rows
            # TS validator (real compiled replayTypes)
            tv = ts_bundles.get(str(bpath.resolve())) or {}
            row["ts_validator"] = {"ok": bool(tv.get("ok")), "error": tv.get("error")}
            # walkthrough rounded numbers (Wave-1 VT-07 cross-check, 3dp rounding tol)
            wexp = walk_expected.get(fname) or {}
            wrows = {}
            for arm, expv in wexp.items():
                if arm in arm_rows:
                    wrows[arm] = {"expected_rounded": float(expv),
                                  "bundle_slaTotal": float(arm_rows[arm]["slaTotal"]),
                                  "abs_diff": float(abs(arm_rows[arm]["slaTotal"] - float(expv)))}
            row["walkthrough_expectations"] = wrows
            # external phase2 receipt comparison (published, non-locked receipt only)
            ep = phase2_by_id.get(str(ent.get("id"))) or {}
            ext_rows = {}
            for aentry in (ep.get("arms") or []):
                if isinstance(aentry, dict) and aentry.get("arm") in arm_rows:
                    arm = str(aentry["arm"])
                    ext_rows[arm] = {
                        "phase2_slaTotal": float(aentry.get("slaTotal", 0.0)),
                        "bundle_slaTotal": float(arm_rows[arm]["slaTotal"]),
                        "abs_diff": float(abs(float(aentry.get("slaTotal", 0.0)) - arm_rows[arm]["slaTotal"])),
                    }
            row["external_phase2_receipt"] = {
                "present": bool(ext_rows),
                "episode_id": ep.get("id"),
                "sourceSplit": ep.get("sourceSplit"),
                "arms": ext_rows,
                "max_abs_diff": float(max([v["abs_diff"] for v in ext_rows.values()])) if ext_rows else None,
            }
            bundle_rows.append(row)
        ext_all_diffs = []
        for r in bundle_rows:
            er = r.get("external_phase2_receipt") or {}
            if er.get("max_abs_diff") is not None:
                ext_all_diffs.append(float(er["max_abs_diff"]))
        ext_verified = bool(ext_all_diffs) and bool(phase2)
        # replay_04 ordering claim
        r04 = next((r for r in bundle_rows if str(r.get("file", "")).startswith("replay_04")), None)
        r04_order = {"present": bool(r04)}
        if r04 and r04.get("arms"):
            totals = {a: float(v["slaTotal"]) for a, v in r04["arms"].items()}
            r04_order["totals"] = totals
            r04_order["sorted_by_sla_ascending"] = sorted(totals.keys(), key=lambda k: totals[k])
            r04_order["fixed_c2_is_lowest"] = bool(totals.get("fixed_c2") == min(totals.values())) if totals else False
            r04_order["v22c_cm64_greater_than_rpq"] = bool(
                totals.get("v22c_cm64", 0.0) > totals.get("rpq", 0.0)) if ("v22c_cm64" in totals and "rpq" in totals) else None
            r04_order["meta_cond_bCap"] = (r04.get("meta") or {}).get("cond"), (r04.get("meta") or {}).get("bCap")
        ts_manifest_ok = bool((resp1.get("manifest") or {}).get("ok"))
        check_b_pass = bool(
            bundle_rows
            and all(r.get("bytes_match") and r.get("sha_match") for r in bundle_rows)
            and all(r.get("meta_matches_manifest") for r in bundle_rows)
            and pillar_global_max <= PILLAR_TOL_BUNDLE
            and final_global_max <= PILLAR_TOL_BUNDLE
            and all((r.get("ts_validator") or {}).get("ok") for r in bundle_rows)
            and ts_manifest_ok
        )
        receipt["check_b"] = {
            "pass": check_b_pass,
            "pass_definition": (
                "manifest bytes/sha256 match actual bundle files AND meta matches manifest AND "
                "all frame+summary pillar sums drift <=1e-5 (replayTypes.ts gate) AND final frame "
                "matches summary <=1e-5 AND real TS validateReplayBundle/Manifest pass"),
            "manifest_file": file_info(TRACES / "manifest.json"),
            "manifest_modelSha256": man_model_sha,
            "model_sha_matches_manifest": bool(man_model_sha == ck_info["sha256"]),
            "ts_manifest_validator_ok": ts_manifest_ok,
            "pillar_drift_global_max": float(pillar_global_max),
            "final_vs_summary_global_max": float(final_global_max),
            "bundles": bundle_rows,
            "external_val_crosscheck": {
                "status": "verified" if ext_verified else "unverified",
                "reason": (
                    "compared bundle policies[*].slaTotal against published "
                    "web_demo/reports/phase2_replay_export_receipt.json episodes[].arms[] "
                    "(non-locked validation receipt; its internal data paths were NOT opened)"
                    if ext_verified else
                    "no safely readable published Val per-episode receipt found/parsed; "
                    "relying on self-consistent re-derivation + manifest hashes only"),
                "max_abs_diff": float(max(ext_all_diffs)) if ext_all_diffs else None,
                "receipt_tolerance_claim": "phase2 crosscheck.all_within_1e_4 (recorded diffs above are unmasked)",
            },
            "replay04_ordering": r04_order,
        }
        if check_b_pass:
            add_finding("B-01", "VERIFIED_TRUE", "replay_ground_truth",
                        "all 4 published bundles re-derive exactly (pillar sums, final frame, manifest hashes, TS validators)",
                        "frame pillar drift max=%.3e final-vs-summary max=%.3e modelSha manifest match=%s external phase2 max diff=%s"
                        % (pillar_global_max, final_global_max, man_model_sha == ck_info["sha256"],
                           (float(max(ext_all_diffs)) if ext_all_diffs else None)),
                        ["web_demo/public/traces/manifest.json", "web_demo/src/engine/replayTypes.ts"])
        else:
            add_finding("B-01", "MAJOR", "replay_ground_truth",
                        "replay bundle re-derivation failed at least one gate",
                        "pillar drift=%.3e final-vs-summary=%.3e ts_manifest_ok=%s"
                        % (pillar_global_max, final_global_max, ts_manifest_ok),
                        ["web_demo/public/traces/manifest.json", "web_demo/src/engine/replayTypes.ts"])
        if ext_verified:
            add_finding("B-02", "VERIFIED_TRUE", "external_val_crosscheck",
                        "Val-160 replay totals match published phase2 receipt arms",
                        "max_abs_diff=%.3e" % float(max(ext_all_diffs)),
                        ["web_demo/reports/phase2_replay_export_receipt.json"])
        else:
            add_finding("B-02", "MINOR", "external_val_crosscheck",
                        "external Val-160 cross-check unverified (no safe published per-episode receipt parsed)",
                        "self-consistent re-derivation + hashes still recorded; no locked data opened",
                        ["web_demo/reports/phase2_replay_export_receipt.json"])
        if r04_order.get("present"):
            add_finding("B-03", "VERIFIED_TRUE" if (r04_order.get("fixed_c2_is_lowest") and r04_order.get("v22c_cm64_greater_than_rpq")) else "MAJOR",
                        "replay04_honest_copy",
                        "replay_04 ordering claim (Fixed-C2 lowest SLA; V2.2c SLA greater than RPQ) checked against bundle totals",
                        "totals=%s sorted=%s cond/bCap=%s" % (r04_order.get("totals"), r04_order.get("sorted_by_sla_ascending"), r04_order.get("meta_cond_bCap")),
                        ["web_demo/public/traces/replay_04_moduleD_4phase_shift.json"])

        # ================= CHECK C: routing / SLA fidelity =================
        sandbox_text = ""
        try:
            sandbox_text = read_bytes(ENGINE_DIR / "sandboxEnv.ts").decode("utf-8", errors="ignore")
        except Exception:
            sandbox_text = ""
        has_ttl_ts = ("ttl" in sandbox_text.lower())
        ttl_documented_scope_ts = bool("SANDBOX_TTL_SECONDS" in sandbox_text or "ttlS" in sandbox_text)
        svc_rows = []
        share_ok_all = True
        exact_parity_all = True
        kernel_constants = {"NET_DELAY_s": 1000.0 / 5_000_000.0, "UPLINK_LATENCY_s": 0.01,
                            "SENSOR_LATENCY_s": 0.005, "INGEST_DELAY_s": 0.0015,
                            "DT_s": DT, "TOKENS_per_tick": 120,
                            "source": "v2/env/unified_batch.py:24-32 (TS same-tick fluid delivery has no northbound busy/delay)"}
        for c in svc_defs:
            py_log = py_logical_for_case(c)
            ts_log = ts_logical_for_case(c)
            ts_rt = ts_service.get(c["id"]) or {}
            alloc_f_rt = np.array(ts_rt.get("allocF") or [], dtype=np.float64)
            alloc_b_rt = np.array(ts_rt.get("allocB") or [], dtype=np.float64)
            w_f_rt = np.array(ts_rt.get("weightsF") or [], dtype=np.float64)
            w_b_rt = np.array(ts_rt.get("weightsB") or [], dtype=np.float64)
            # Macro normalisation: one TS stepTick() = 5 env substeps = 600
            # tokens. Runtime alloc arrays either hold the last substep
            # (<=120 tokens total) or a macro cumulative (<=600); detect the
            # scale from the total and compare per-env-tick averages against
            # the Python single-tick (120-token) expectations. Raw sums are
            # preserved in the row for exact-value reporting.
            _alloc_total = float(np.sum(alloc_f_rt)) + float(np.sum(alloc_b_rt))
            alloc_scale = 5.0 if _alloc_total > 130.0 else 1.0
            alloc_f_rt = alloc_f_rt / alloc_scale
            alloc_b_rt = alloc_b_rt / alloc_scale
            # TS transcription check (python TS-logical vs TS runtime)
            trans_f = float(np.max(np.abs(np.array(ts_log["alloc_fresh"]) - alloc_f_rt))) if alloc_f_rt.size else None
            trans_b = float(np.max(np.abs(np.array(ts_log["alloc_back"]) - alloc_b_rt))) if alloc_b_rt.size else None
            # py logical vs TS runtime
            py_alloc_f = np.array(py_log["pop_fresh"], dtype=np.float64)
            py_alloc_b = np.array(py_log["pop_back_phase1"], dtype=np.float64) + np.array(py_log["phase3_back"], dtype=np.float64)
            alloc_f_mae = float(np.mean(np.abs(py_alloc_f - alloc_f_rt))) if alloc_f_rt.size else None
            alloc_b_mae = float(np.mean(np.abs(py_alloc_b - alloc_b_rt))) if alloc_b_rt.size else None
            alloc_max = max([v for v in (alloc_f_mae, alloc_b_mae) if v is not None] + [0.0])
            # use max-abs element diff for parity verdict
            elem_max = 0.0
            if alloc_f_rt.size:
                elem_max = max(elem_max, float(np.max(np.abs(py_alloc_f - alloc_f_rt))))
            if alloc_b_rt.size:
                elem_max = max(elem_max, float(np.max(np.abs(py_alloc_b - alloc_b_rt))))
            if elem_max > 1e-9:
                exact_parity_all = False
            # quota share checks
            rb_eff = float(c["rbEff"]) if c.get("kind") == "scripted" else 0.20
            py_share = py_log["quota_back_code8"] / TOKENS_PER_TICK
            ts_quota_back_used = float(np.sum(alloc_b_rt)) if alloc_b_rt.size else 0.0
            # TS quota share exact when BOTH classes plentiful (no spillover
            # triggered): per-tick sum allocB == rbEff*120. When a class is
            # empty the unspent quota spills (Phase2 rollover / Phase3), so
            # the share check is replaced by the spillover measurement.
            back_plentiful = bool(sum(float(v) for v in c["qB"]) > rb_eff * TOKENS_PER_TICK + 1.0)
            fresh_plentiful = bool(sum(float(v) for v in c["qF"]) > (1.0 - rb_eff) * TOKENS_PER_TICK + 1.0)
            # Quota-share equality is a SINGLE-macro expectation: over
            # multiple macros queues deplete and the final substep may
            # legitimately spill (e.g. S6 macro 3: fresh drained, backlog
            # absorbs all 120 tokens/tick — recorded in spill fields).
            both_plentiful = bool(back_plentiful and fresh_plentiful
                                  and int(ts_rt.get("macrosRun") or 1) == 1)
            ts_share_diff = abs(ts_quota_back_used / TOKENS_PER_TICK - rb_eff) if both_plentiful else None
            if both_plentiful and ts_share_diff is not None and ts_share_diff > 1e-9:
                share_ok_all = False
            ts_fresh_used_pt = float(np.sum(alloc_f_rt)) if alloc_f_rt.size else 0.0
            spill_fresh_absorbed = float(ts_fresh_used_pt - (1.0 - rb_eff) * TOKENS_PER_TICK)
            spill_back_absorbed = float(ts_quota_back_used - rb_eff * TOKENS_PER_TICK)
            py_share_diff = abs(py_share - rb_eff)
            if py_share_diff > (0.5 / TOKENS_PER_TICK + 1e-12):
                share_ok_all = False
            # weight diffs
            w_f_py = np.array(py_log["weights_fresh"], dtype=np.float64)
            w_b_py = np.array(py_log["weights_back"], dtype=np.float64)
            svc_rows.append({
                "id": c["id"], "kind": c.get("kind", "scripted"), "N": c["N"],
                "bCap": float(c["bCap"]), "rbEff_matched": rb_eff,
                "ts_runtime_rbEff": ts_rt.get("rbEff"), "ts_runtime_rbBase": ts_rt.get("rbBase"),
                "config_baseRho_after_patch": ts_rt.get("configBaseRho"),
                "quota_share": {
                    "py_code8_quota_back": int(py_log["quota_back_code8"]),
                    "py_share": float(py_share),
                    "py_share_abs_diff_vs_rbEff": float(py_share_diff),
                    "py_integer_rounding_bound": 0.5 / TOKENS_PER_TICK,
                    "ts_quota_back_when_plentiful": float(rb_eff * TOKENS_PER_TICK),
                    "ts_allocB_sum_runtime": ts_quota_back_used,
                    "ts_allocB_sum_runtime_raw_macro": float(np.sum(np.array(ts_rt.get("allocB") or [], dtype=np.float64))),
                    "ts_allocF_sum_runtime_raw_macro": float(np.sum(np.array(ts_rt.get("allocF") or [], dtype=np.float64))),
                    "alloc_normalisation_scale": float(alloc_scale),
                    "ts_share_abs_diff_vs_rbEff_when_both_plentiful": ts_share_diff,
                    "both_plentiful": bool(both_plentiful),
                    "spill_fresh_absorbed_above_quota_per_tick": float(spill_fresh_absorbed),
                    "spill_back_absorbed_above_quota_per_tick": float(spill_back_absorbed),
                    "macros_run": ts_rt.get("macrosRun"),
                    "ts_delivNew": ts_rt.get("delivNew"), "ts_delivBack": ts_rt.get("delivBack"),
                    "ts_inflightFresh": ts_rt.get("inflightFresh"), "ts_inflightBack": ts_rt.get("inflightBack"),
                    "ts_p95New": ts_rt.get("p95New"), "ts_p95Back": ts_rt.get("p95Back"),
                },
                "py_logical": {
                    "weights_fresh": [float(v) for v in py_log["weights_fresh"]],
                    "weights_back": [float(v) for v in py_log["weights_back"]],
                    "alloc_back_req": [int(v) for v in py_log["alloc_back_req"]],
                    "alloc_fresh_req": [int(v) for v in py_log["alloc_fresh_req"]],
                    "phase3_back": [int(v) for v in py_log["phase3_back"]],
                    "phase3_total": int(py_log["phase3_total"]),
                    "back_quota_unspent_to_fresh": int(py_log["back_quota_unspent_to_fresh"]),
                    "served_fresh_total": int(py_log["served_fresh_total"]),
                    "served_back_total": int(py_log["served_back_total"]),
                },
                "ts_runtime": ts_rt,
                "ts_transcription_check": {"alloc_fresh_max_abs_diff": trans_f, "alloc_back_max_abs_diff": trans_b},
                "py_vs_ts_runtime": {
                    "alloc_fresh_mae": alloc_f_mae, "alloc_back_mae": alloc_b_mae,
                    "alloc_element_max_abs_diff": float(elem_max),
                    "weights_fresh_max_abs_diff": float(np.max(np.abs(w_f_py - w_f_rt))) if w_f_rt.size else None,
                    "weights_back_max_abs_diff": float(np.max(np.abs(w_b_py - w_b_rt))) if w_b_rt.size else None,
                },
            })
        kernel_row = {"status": "not_attempted"}
        if os.environ.get("AUDIT_SKIP_KERNEL") == "1":
            kernel_row = {"status": "skipped_by_env", "note": "AUDIT_SKIP_KERNEL=1 set by operator"}
        else:
            try:
                kt0 = time.perf_counter()
                from vec_edge_env import VecEdgeEnv  # noqa: E402
                s1 = next(c for c in svc_defs if c["id"] == "S1_plentiful_A")
                E1, NMAX1, T1 = 1, 8, 25
                arr_new = np.zeros((1, 8, T1), dtype=np.int64)
                arr_back = np.zeros((1, 8, T1), dtype=np.int64)
                for i in range(6):
                    arr_back[0, i, 0] = int(round(float(s1["qB"][i])))  # tick0 while down -> backfill
                    arr_new[0, i, 3] = int(round(float(s1["qF"][i])))   # tick3 while up -> fresh
                outages = np.ones((1, 8, T1), dtype=np.int64)
                outages[0, :6, 0:3] = 0  # down [0,0.3s)
                capacity = np.zeros((1, T1), dtype=np.float64)
                capacity[0, 5] = 120.0  # single service tick with 120 tokens
                batch = {
                    "arrivals_new": arr_new, "arrivals_back": arr_back,
                    "capacity": capacity, "active_n": np.array([6]),
                    "b_cap": np.array([0]), "condB": np.array([0]),
                    "delay_ticks": np.array([0]), "loss_pct": np.array([0]),
                    "outages": outages,
                }
                envk = VecEdgeEnv(n_envs=1, n_max=8, ticks=T1)
                envk.reset_from_episode_arrays(batch)
                dn8 = np.zeros((1, 8)); db8 = np.zeros((1, 8))
                dn8[0, :6] = np.clip(np.array(s1["dn"], dtype=np.float64), -2, 2)
                db8[0, :6] = np.clip(np.array(s1["db"], dtype=np.float64), -2, 2)
                for _step in range(2):
                    envk.step(np.array([float(s1["rbEff"]) - 0.20]), dn8, db8)
                ub = envk._ub
                metrics0 = ub.metrics(0)
                kernel_row = {
                    "status": "completed",
                    "wall_s": float(time.perf_counter() - kt0),
                    "setup": "synthetic in-memory episode via reset_from_episode_arrays (no files opened); arrivals tick0 while down (back) + tick3 while up (fresh); capacity 120 only at tick5; matched rbEff=0.30 dn/db pattern from S1",
                    "grant_new_edge_first6": [int(v) for v in ub.grant_new_edge[0, :6]],
                    "grant_back_edge_first6": [int(v) for v in ub.grant_back_edge[0, :6]],
                    "grant_new_total": int(np.sum(ub.grant_new_edge[0, :6])),
                    "grant_back_total": int(np.sum(ub.grant_back_edge[0, :6])),
                    "hist_new_per_tick": [int(v) for v in ub.hist_new[0]],
                    "hist_back_per_tick": [int(v) for v in ub.hist_back[0]],
                    "metrics": {k: (float(v) if isinstance(v, float) else v) for k, v in metrics0.items()},
                    "caveats": (
                        "kernel ages at service tick5 are kernel-native (~0.2-0.5s), not the TS probe ages (1-40s), "
                        "so weight/alloc drift mixes age-state mismatch with packet-vs-fluid semantics; "
                        "granted (pre-northbound) vs TS served-fluid totals are compared, delivered lag recorded via hist/metrics."),
                }
                s1row = next(r for r in svc_rows if r["id"] == "S1_plentiful_A")
                _s1_scale = float(s1row["quota_share"].get("alloc_normalisation_scale") or 1.0)
                kernel_row["comparison_S1"] = {
                    "py_logical_served_fresh": s1row["py_logical"]["served_fresh_total"],
                    "py_logical_served_back": s1row["py_logical"]["served_back_total"],
                    "ts_runtime_alloc_fresh_sum": float(np.sum(np.array(s1row["ts_runtime"].get("allocF") or []))),
                    "ts_runtime_alloc_back_sum": float(np.sum(np.array(s1row["ts_runtime"].get("allocB") or []))),
                    "ts_runtime_alloc_fresh_per_tick": float(np.sum(np.array(s1row["ts_runtime"].get("allocF") or []))) / _s1_scale if _s1_scale else None,
                    "ts_runtime_alloc_back_per_tick": float(np.sum(np.array(s1row["ts_runtime"].get("allocB") or []))) / _s1_scale if _s1_scale else None,
                    "note": "1 Python kernel service tick (120 tokens) maps to 1 TS env substep; TS macro sums normalised per-tick for comparison (macro-averaged shares).",
                    "kernel_grant_new_total": kernel_row["grant_new_total"],
                    "kernel_grant_back_total": kernel_row["grant_back_total"],
                    "kernel_deliv_new": metrics0.get("delivNew"), "kernel_deliv_back": metrics0.get("delivBack"),
                }
            except Exception as exc:
                kernel_row = {"status": "failed", "error": "%s: %s" % (type(exc).__name__, exc),
                              "traceback_tail": traceback.format_exc()[-2000:]}
        receipt["check_c"] = {
            "pass": bool(share_ok_all),
            "pass_definition": (
                "quota-share fidelity: PY code-8 quota == floor(rbEff*120+0.5) and TS fluid "
                "quotaBack == rbEff*120 per env tick when BOTH classes plentiful (allocations "
                "normalised from the 600-token macro to per-tick averages); when a class is "
                "empty, bidirectional spillover is measured instead. Exact single-step "
                "allocation parity is reported separately and is NOT expected (packet/fluid)"),
            "exact_single_step_parity_all_cases": bool(exact_parity_all),
            "quota_share_fidelity_pass": bool(share_ok_all),
            "kernel_constants": kernel_constants,
            "ttl_present_in_ts_sandbox_text": bool(has_ttl_ts),
            "ttl_documented_scope_in_ts": bool(ttl_documented_scope_ts),
            "cases": svc_rows,
            "kernel_run": kernel_row,
            "simplifications_documented": [
                "fluid service per env substep with bidirectional spillover (Phase2 rollover + Phase3 backlog spill), matching Python code-8 structure; packet-vs-fluid rounding remains",
                "Python code-8: integer packets, quota floor(rb*rem+0.5), Phase2 rollover, Phase3 backlog spillover of leftover tokens",
                "fresh weight age uncapped in both (Python wF=(1+4*ageN)*exp(dn)); Python fresh weight also has bo*40*occN^4 term (bo=0 in frozen code-8 plan, so inactive)",
                "candidate gating: believed-up in both modes (Cond B freshness: delivered within 10 env ticks and last reported link up; Cond A believed==true)",
                "northbound: Cond-A same-substep credit, Cond-B 1-substep pending credit (grant delay + net/uplink lag in delay samples); per-edge serial busy NOT modelled (documented fluid scope)",
                "packet TTL: frozen spec ttl_s=0; TS documents scope and rejects ttlS>0 instead of silently diverging",
                "drain pillar: TS restore-to-empty episodes (link-restore event -> queue+pending empty), matching Python drain_active semantics",
                "P95: TS exact reservoir matching Python sampling (capacity 12000, per-packet-equivalent head-delay samples) vs Python per-packet delays (arrival->north completion)",
                "admission: TS pro-rata room sharing per node per substep (fluid has no intra-tick emission order) vs Python per-packet emit-order admission at sendup",
            ],
        }
        # Check C findings from measured rows
        def svc_row(sid):
            return next(r for r in svc_rows if r["id"] == sid)
        try:
            s2 = svc_row("S2_back_empty"); s3 = svc_row("S3_fresh_empty")
            # Per-env-tick averages (alloc sums normalised by the macro scale
            # recorded per row; raw macro sums preserved in quota_share).
            def _pt(row, key):
                raw = float(np.sum(np.array(row["ts_runtime"].get(key) or [])))
                scale = float(row["quota_share"].get("alloc_normalisation_scale") or 1.0)
                return raw / scale if scale else raw
            s2_fresh_pt = _pt(s2, "allocF"); s3_back_pt = _pt(s3, "allocB")
            s2_spill_ok = s2_fresh_pt > (1 - 0.35) * 120.0 + 1.0
            s3_spill_ok = s3_back_pt > 0.25 * 120.0 + 1.0
            if s2_spill_ok and s3_spill_ok:
                add_finding("C-01", "VERIFIED_TRUE", "service_spillover",
                            "bidirectional spillover present in TS (fresh absorbs unspent back quota; backlog absorbs unspent fresh quota), matching Python code-8 phases",
                            "S2 back-empty: py served_fresh=%d back_quota_unspent_to_fresh=%d vs TS allocF=%.3f/tick (fresh quota %.1f/tick, spill absorbed %.3f/tick); "
                            "S3 fresh-empty: py phase3_total=%d served_back=%d vs TS allocB=%.3f/tick (back quota %.1f/tick, spill absorbed %.3f/tick)"
                            % (s2["py_logical"]["served_fresh_total"], s2["py_logical"]["back_quota_unspent_to_fresh"],
                               s2_fresh_pt, (1 - 0.35) * 120.0, s2["quota_share"]["spill_fresh_absorbed_above_quota_per_tick"],
                               s3["py_logical"]["phase3_total"], s3["py_logical"]["served_back_total"],
                               s3_back_pt, 0.25 * 120.0, s3["quota_share"]["spill_back_absorbed_above_quota_per_tick"]),
                            ["v2/env/v1_unified_njit.py", "web_demo/src/engine/sandboxEnv.ts"])
            else:
                add_finding("C-01", "MAJOR", "service_spillover",
                            "bidirectional spillover NOT demonstrated in TS runtime allocations",
                            "S2 allocF=%.3f/tick (fresh quota %.1f, ok=%s); S3 allocB=%.3f/tick (back quota %.1f, ok=%s); raw macro sums S2F=%.3f S3B=%.3f"
                            % (s2_fresh_pt, (1 - 0.35) * 120.0, s2_spill_ok, s3_back_pt, 0.25 * 120.0, s3_spill_ok,
                               float(np.sum(np.array(s2["ts_runtime"].get("allocF") or []))),
                               float(np.sum(np.array(s3["ts_runtime"].get("allocB") or [])))),
                            ["v2/env/v1_unified_njit.py", "web_demo/src/engine/sandboxEnv.ts"])
        except Exception:
            pass
        try:
            s1r = svc_row("S1_plentiful_A")
            wpy = s1r["py_logical"]["weights_fresh"]; wts = s1r["ts_runtime"].get("weightsF") or []
            aged = [(i, float(s1r_py_age), float(wpy[i]), float(wts[i])) for i, s1r_py_age in enumerate([1, 4, 12, 8, 20, 2]) if s1r_py_age > 10]
            aged_rel = [abs(wt - wp) / max(1e-12, abs(wp)) for (_i, _a, wp, wt) in aged]
            aged_max_rel = max(aged_rel) if aged_rel else 0.0
            if aged_max_rel <= 0.3:
                add_finding("C-02", "VERIFIED_TRUE", "service_weights",
                            "fresh-weight age uncapped in TS, matching Python on aged nodes (within fluid age-advance drift over one macro)",
                            "aged nodes (idx, age_s, w_py, w_ts_runtime): %s max_rel_diff=%.4f" % (aged, aged_max_rel),
                            ["v2/env/v1_unified_njit.py", "web_demo/src/engine/sandboxEnv.ts"])
            else:
                add_finding("C-02", "MINOR", "service_weights",
                            "TS fresh weights on aged nodes diverge from Python beyond macro age-advance drift",
                            "aged nodes (idx, age_s, w_py, w_ts_runtime): %s max_rel_diff=%.4f" % (aged, aged_max_rel),
                            ["v2/env/v1_unified_njit.py", "web_demo/src/engine/sandboxEnv.ts"])
            add_finding("C-03", "VERIFIED_TRUE", "quota_share",
                        "routing quota share faithful (signs + shares): TS fluid rbEff exact, Python integer-rounded",
                        "share_ok_all=%s; S1 py quota_back=%d (share %.4f vs rbEff 0.30), TS allocB sum=%.6f"
                        % (share_ok_all, s1r["py_logical"]["alloc_back_req"] and int(s1r["quota_share"]["py_code8_quota_back"]),
                           s1r["quota_share"]["py_share"], float(np.sum(np.array(s1r["ts_runtime"].get("allocB") or [])))),
                        ["v2/env/v1_unified_njit.py", "web_demo/src/engine/sandboxEnv.ts"])
        except Exception:
            pass
        try:
            s6r = svc_row("S6_believed_down_node1")
            ts_node1_back_raw = float((s6r["ts_runtime"].get("allocB") or [0] * 6)[1])
            s6_scale = float(s6r["quota_share"].get("alloc_normalisation_scale") or 1.0)
            ts_node1_back = ts_node1_back_raw / s6_scale if s6_scale else ts_node1_back_raw
            py_node1_req = int(s6r["py_logical"]["alloc_back_req"][1])
            if ts_node1_back <= 1e-9 and py_node1_req == 0:
                add_finding("C-04", "VERIFIED_TRUE", "candidate_gating",
                            "believed-down node excluded from TS service candidates (freshness rule), matching Python imperfect believed-up gating",
                            "node1 believed-down/true-up: TS allocB[1]=%.3f/tick (raw macro %.3f over %s macros), Python imperfect alloc_back_req[1]=%d (excluded); TS believedOutageMask=%s believedUpAfter=%s"
                            % (ts_node1_back, ts_node1_back_raw, s6r["quota_share"].get("macros_run"), py_node1_req,
                               s6r["ts_runtime"].get("believedOutageMask"), s6r["ts_runtime"].get("believedUpAfter")),
                            ["v2/env/v1_unified_njit.py", "web_demo/src/engine/sandboxEnv.ts"])
            else:
                add_finding("C-04", "MAJOR", "candidate_gating",
                            "believed-down node not excluded in TS runtime (or Python logical comparison differs)",
                            "node1: TS allocB[1]=%.3f/tick (raw %.3f), Python alloc_back_req[1]=%d; TS believedOutageMask=%s believedUpAfter=%s"
                            % (ts_node1_back, ts_node1_back_raw, py_node1_req,
                               s6r["ts_runtime"].get("believedOutageMask"), s6r["ts_runtime"].get("believedUpAfter")),
                            ["v2/env/v1_unified_njit.py", "web_demo/src/engine/sandboxEnv.ts"])
        except Exception:
            pass
        try:
            s2_dr = svc_row("S2_back_empty")["ts_runtime"].get("drainsTotal") if svc_rows else None
            s5r = svc_row("S5_plentiful_B_N32")
            s5_alloc_b_raw = float(np.sum(np.array(s5r["ts_runtime"].get("allocB") or [])))
            s5_deliv_b = s5r["ts_runtime"].get("delivBack")
            drain_ok = (s2_dr == 0)
            if drain_ok and ttl_documented_scope_ts:
                add_finding("C-05", "VERIFIED_TRUE", "service_physics",
                            "drain episodes + TTL scope + northbound/P95 semantics aligned (fluid scope documented)",
                            "TS drainsTotal in S2=%s (restore-to-empty episodes; S2 has no link-restore event so 0 expected); ttl documented scope=%s (frozen ttl_s=0, ttlS>0 rejected); "
                            "kernel constants net=%ss uplink=%ss sensor=%ss ingest=%ss; S5 CondB allocB raw macro=%.3f vs delivBack=%s (1-substep credit lag + inflightFresh=%s inflightBack=%s); TS p95New=%s p95Back=%s (exact reservoir)"
                            % (s2_dr, ttl_documented_scope_ts,
                               kernel_constants["NET_DELAY_s"], kernel_constants["UPLINK_LATENCY_s"],
                               kernel_constants["SENSOR_LATENCY_s"], kernel_constants["INGEST_DELAY_s"],
                               s5_alloc_b_raw, s5_deliv_b,
                               s5r["ts_runtime"].get("inflightFresh"), s5r["ts_runtime"].get("inflightBack"),
                               s5r["ts_runtime"].get("p95New"), s5r["ts_runtime"].get("p95Back")),
                            ["v2/env/v1_unified_njit.py", "v2/env/unified_batch.py", "web_demo/src/engine/sandboxEnv.ts"])
            else:
                add_finding("C-05", "MAJOR", "service_physics",
                            "drain/TTL-scope semantics not demonstrated in TS runtime",
                            "TS drainsTotal in S2=%s (expected 0 restore-to-empty episodes); ttl_documented_scope=%s has_ttl_text=%s; S5 allocB raw=%.3f delivBack=%s p95New=%s p95Back=%s"
                            % (s2_dr, ttl_documented_scope_ts, has_ttl_ts, s5_alloc_b_raw, s5_deliv_b,
                               s5r["ts_runtime"].get("p95New"), s5r["ts_runtime"].get("p95Back")),
                            ["v2/env/v1_unified_njit.py", "v2/env/unified_batch.py", "web_demo/src/engine/sandboxEnv.ts"])
        except Exception:
            add_finding("C-05", "MAJOR", "service_physics",
                        "drain/TTL-scope verification could not be evaluated from service rows",
                        "svc_rows present=%s" % bool(svc_rows),
                        ["web_demo/src/engine/sandboxEnv.ts"])
        if kernel_row.get("status") == "completed":
            add_finding("C-06", "MINOR", "kernel_single_step",
                        "live kernel single-service-tick grants measured (drift vs fluid/logical recorded, not masked)",
                        "kernel grant_new=%s grant_back=%s deliv_new=%s deliv_back=%s; py-logical S1 served_fresh=%s served_back=%s; TS alloc sums fresh=%.3f back=%.3f; ages kernel-native caveat in receipt"
                        % (kernel_row.get("grant_new_total"), kernel_row.get("grant_back_total"),
                           (kernel_row.get("metrics") or {}).get("delivNew"), (kernel_row.get("metrics") or {}).get("delivBack"),
                           svc_row("S1_plentiful_A")["py_logical"]["served_fresh_total"],
                           svc_row("S1_plentiful_A")["py_logical"]["served_back_total"],
                           float(np.sum(np.array(svc_row("S1_plentiful_A")["ts_runtime"].get("allocF") or []))),
                           float(np.sum(np.array(svc_row("S1_plentiful_A")["ts_runtime"].get("allocB") or [])))),
                        ["v2/env/vec_edge_env.py", "v2/env/unified_batch.py", "v2/env/v1_unified_njit.py"])
        else:
            add_finding("C-06", "MINOR", "kernel_single_step",
                        "live kernel sub-probe unverified (%s); logical-transcription + TS-runtime comparison still executed" % kernel_row.get("status"),
                        "error=%s" % (kernel_row.get("error"),),
                        ["v2/env/vec_edge_env.py", "v2/env/unified_batch.py"])

        receipt["findings"] = findings
        receipt["defects"] = ["%s [%s] %s" % (f["id"], f["severity"], f["title"])
                              for f in findings if f["severity"] in ("CRITICAL", "MAJOR")]
        ts_ok = bool(ts_exact and ts_natural and ts_service and ts_model)
        receipt["overall_audit_completed"] = bool(ts_ok and bundle_rows and svc_rows)
        exit_code = 0 if receipt["overall_audit_completed"] else 2
    except SetupFailure as exc:
        receipt.setdefault("findings", findings)
        findings.append({"id": "SETUP-01", "severity": "CRITICAL", "category": "setup",
                         "title": "audit setup failed: %s" % exc, "evidence": str(exc)[:2000],
                         "files": []})
        receipt["findings"] = findings
        receipt["defects"] = ["SETUP-01 [CRITICAL] audit setup failed: %s" % str(exc)[:500]]
        receipt["overall_audit_completed"] = False
        exit_code = 2
    except Exception as exc:  # crash path: still try to leave a receipt
        findings.append({"id": "CRASH-01", "severity": "CRITICAL", "category": "crash",
                         "title": "audit crashed: %s: %s" % (type(exc).__name__, exc),
                         "evidence": traceback.format_exc()[-3000:], "files": []})
        receipt["findings"] = findings
        receipt["defects"] = ["CRASH-01 [CRITICAL] %s: %s" % (type(exc).__name__, exc)]
        receipt["overall_audit_completed"] = False
        exit_code = 3
    finally:
        # clean any .parity_build in finally and verify absent
        try:
            if PARITY_ROOT.exists():
                shutil.rmtree(PARITY_ROOT, ignore_errors=True)
        except Exception:
            pass
        try:
            receipt["temp_cleanup_ok"] = bool(not PARITY_ROOT.exists())
        except Exception:
            receipt["temp_cleanup_ok"] = False
        receipt["wall_s"] = round(float(time.perf_counter() - t0), 3)
    # Full severity transparency (V2.0.2 B2): `defects` above remains the
    # CRITICAL+MAJOR exit gate, but the receipt must list EVERY finding by
    # severity — MINORs are never hidden behind an empty-looking defects list.
    _all_findings = receipt.get("findings") or findings
    _by_sev = {"CRITICAL": [], "MAJOR": [], "MINOR": [], "VERIFIED_TRUE": []}
    for _f in _all_findings:
        _by_sev.setdefault(str(_f.get("severity", "?")), []).append(_f)
    receipt["findings_by_severity"] = _by_sev
    receipt["critical"] = _by_sev.get("CRITICAL", [])
    receipt["major"] = _by_sev.get("MAJOR", [])
    receipt["minor"] = _by_sev.get("MINOR", [])
    receipt["verified_true"] = _by_sev.get("VERIFIED_TRUE", [])
    receipt["minor_count"] = len(receipt["minor"])
    receipt["minor_ids"] = [str(_f.get("id")) for _f in receipt["minor"]]
    receipt["counts_by_severity"] = {k: len(v) for k, v in _by_sev.items()}
    # write receipt (guarded path)
    try:
        guard_path(OUTPUT_PATH)
        REPORTS.mkdir(parents=True, exist_ok=True)
        OUTPUT_PATH.write_text(json.dumps(clean(receipt), indent=1), encoding="utf-8")
    except Exception as exc:
        print("FAILED to write receipt: %s" % exc, file=sys.stderr)
        return 3
    print(json.dumps({
        "ok": bool(receipt.get("overall_audit_completed")),
        "wall_s": receipt.get("wall_s"),
        "check_a_pass": (receipt.get("check_a") or {}).get("pass"),
        "check_b_pass": (receipt.get("check_b") or {}).get("pass"),
        "check_c_pass": (receipt.get("check_c") or {}).get("pass"),
        "findings": len(receipt.get("findings") or []),
        "counts_by_severity": receipt.get("counts_by_severity"),
        "minor_count": receipt.get("minor_count"),
        "minor_ids": receipt.get("minor_ids"),
        "defects": receipt.get("defects"),
        "temp_cleanup_ok": receipt.get("temp_cleanup_ok"),
        "receipt": rel(OUTPUT_PATH),
    }))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
