#!/usr/bin/env node
// verify_phase3_ui_controller.mjs — Phase-3 (Wave 2B) UI controller verifier.
//
// Suite A: replay bundle load/validation + sparse-frame interpolation
//   finiteness, ranges, pillar conservation, exact integer anchors.
// Suite B: live TypeScript replay parity via evaluateLiveReplayBundle
//   on every decision frame (gate max_abs_diff_overall < 1e-10).
// Suite C: sandbox presets through makeSandboxRace + stepRaceWithProbe
//   (192 macros each; one stepTick() = one macro = 5 env substeps since
//   Hotfix V2.0.1): finiteness, conservation, identical exogenous
//   streams, measurable deltas, plus explicit live fault injection.
// Suite D: production dist assets (hashes, budgets, no external CDN).
// Freeze: 12 truly-frozen core/model/trace hashes vs the restored Wave-1
//   contract snapshot (sandboxEnv.ts is the authorized V2.0.2 fluid engine,
//   tracked separately and never gated against its historical hash), V1
//   freeze guard 11/11, and a locked-token scan of web_demo/src.
//
// Compiles the real TypeScript (engine + controller pure helpers) with
// esbuild into web_demo/.parity_build/, imports it, always removes the
// build directory, and writes web_demo/reports/phase3_verification_receipt.json.
// Exit 0 iff overall PASS.

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';
import { fileURLToPath, pathToFileURL } from 'node:url';

const T0 = performance.now();
const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const webDemoRoot = path.resolve(scriptDir, '..');
const repoRoot = path.resolve(webDemoRoot, '..');

const MANIFEST_PATH = path.join(webDemoRoot, 'public', 'traces', 'manifest.json');
const TRACES_DIR = path.join(webDemoRoot, 'public', 'traces');
const WEIGHTS_PATH = path.join(webDemoRoot, 'public', 'models', 'v22c_pilot_best.json');
const CONTRACT_PATH = path.join(webDemoRoot, 'reports', 'phase3_w1_ui_contract.json');
const V1_GUARD_PATH = path.join(repoRoot, 'v2', 'v1_freeze_guard.json');
const DIST_DIR = path.join(webDemoRoot, 'dist');
const BUILD_DIR = path.join(webDemoRoot, '.parity_build');
const ENTRY_PATH = path.join(BUILD_DIR, 'entry_p3.ts');
const BUNDLE_PATH = path.join(BUILD_DIR, 'bundle_p3.mjs');
const RECEIPT_PATH = path.join(webDemoRoot, 'reports', 'phase3_verification_receipt.json');
const SRC_DIR = path.join(webDemoRoot, 'src');

const EXPECTED_MODEL_SHA256 =
  '55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a';
const EXPECTED_IDS = [
  'replay_01_condA_outage_rescue',
  'replay_02_condB_safe_trust_region',
  'replay_03_condB_cadence_m64_vs_m1',
  'replay_04_moduleD_4phase_shift',
];
const EXPECTED_FILES = {
  replay_01_condA_outage_rescue: 'replay_01_condA_outage_rescue.json',
  replay_02_condB_safe_trust_region: 'replay_02_condB_safe_trust_region.json',
  replay_03_condB_cadence_m64_vs_m1: 'replay_03_condB_cadence_m64_vs_m1.json',
  replay_04_moduleD_4phase_shift: 'replay_04_moduleD_4phase_shift.json',
};
const EXPECTED_FRAMES = {
  replay_01_condA_outage_rescue: 24,
  replay_02_condB_safe_trust_region: 24,
  replay_03_condB_cadence_m64_vs_m1: 24,
  replay_04_moduleD_4phase_shift: 12,
};
const EXPECTED_LIVE = {
  replay_01_condA_outage_rescue: 21,
  replay_02_condB_safe_trust_region: 21,
  replay_03_condB_cadence_m64_vs_m1: 21,
  replay_04_moduleD_4phase_shift: 8,
};
const ENGINE_FILES = [
  'types.ts', 'rpq.ts', 'shadowNetV2.ts', 'replayTypes.ts',
  'sandboxEnv.ts', 'shadowRace.ts', 'index.ts',
];
// Truly-frozen 12 (abbd1dc snapshot): 6 engine files below plus the model,
// manifest and 4 replay bundles. sandboxEnv.ts (the 13th historical entry)
// is the authorized V2.0.2 fluid engine — tracked separately, never gated
// against its historical hash.
const SANDBOX_ENGINE_REL = 'web_demo/src/engine/sandboxEnv.ts';
const EXPECTED_FROZEN12 = [
  'web_demo/src/engine/types.ts',
  'web_demo/src/engine/rpq.ts',
  'web_demo/src/engine/shadowNetV2.ts',
  'web_demo/src/engine/replayTypes.ts',
  'web_demo/src/engine/shadowRace.ts',
  'web_demo/src/engine/index.ts',
  'web_demo/public/models/v22c_pilot_best.json',
  'web_demo/public/traces/manifest.json',
  'web_demo/public/traces/replay_01_condA_outage_rescue.json',
  'web_demo/public/traces/replay_02_condB_safe_trust_region.json',
  'web_demo/public/traces/replay_03_condB_cadence_m64_vs_m1.json',
  'web_demo/public/traces/replay_04_moduleD_4phase_shift.json',
];
const FORBIDDEN_SUBSTRINGS = [
  'crossnode', 'ghent_unseen', 'iot_sensor_test', 'test_n32', 'n64', 'n100',
];
const PARITY_GATE = 1e-10;
const CONSERVATION_GATE = 1e-9;
const INTERP_CONSERVATION_GATE = 1e-4;
const JS_RAW_BUDGET = 500 * 1024;
const JS_GZIP_BUDGET = 160 * 1024;
// Macros per preset (post-Hotfix: 192 stepTick() calls = 192 macros = 960 env ticks).
const TICKS_PER_PRESET = 192;

function sha256Hex(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function safeNum(x) {
  const v = typeof x === 'number' ? x : Number(x);
  return Number.isFinite(v) ? v : 1e308;
}

function countNonFinite(value, seen = new Set()) {
  if (typeof value === 'number') return Number.isFinite(value) ? 0 : 1;
  if (Array.isArray(value)) {
    let n = 0;
    for (const v of value) n += countNonFinite(v, seen);
    return n;
  }
  if (value !== null && typeof value === 'object') {
    if (seen.has(value)) return 0;
    seen.add(value);
    let n = 0;
    for (const v of Object.values(value)) n += countNonFinite(v, seen);
    return n;
  }
  return 0;
}

function arraysObjectIsEqual(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (!Object.is(a[i], b[i])) return false;
  }
  return true;
}

function streamsIdentical(left, right) {
  return (
    Object.is(left.freshArrival, right.freshArrival) &&
    Object.is(left.backfillArrival, right.backfillArrival) &&
    Object.is(left.g14Rate, right.g14Rate) &&
    arraysObjectIsEqual(left.trueOutageMask, right.trueOutageMask) &&
    arraysObjectIsEqual(left.trueCapRatio, right.trueCapRatio) &&
    arraysObjectIsEqual(left.believedOutageMask, right.believedOutageMask)
  );
}

function pillarErr(side) {
  const p = side.cumPillars;
  return Math.abs(p.fresh + p.back + p.plrOff + p.plrOn + p.undel - side.cumSla);
}

function walkFiles(dir, out = []) {
  if (!fs.existsSync(dir)) return out;
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  for (const ent of entries) {
    const full = path.join(dir, ent.name);
    if (ent.isDirectory()) walkFiles(full, out);
    else if (ent.isFile()) out.push(full);
  }
  return out;
}

// ------------------------------------------------------------------- suites
function runSuiteA(mod, weights, defects) {
  const out = {
    bundles_checked: 0,
    samples_checked: 0,
    all_finite: false,
    max_pillar_conservation_err: 0,
    load_valid: false,
    pass: false,
    per_bundle: [],
  };
  const {
    validateReplayManifest, validateReplayBundle, interpolateReplaySnapshot,
    evaluateLiveReplayBundle, REPLAY_SCENARIO_META,
  } = mod;

  let manifest = null;
  try {
    manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
    validateReplayManifest(manifest);
  } catch (err) {
    defects.push(`Suite A: manifest load/validation failed: ${err.message}`);
    return out;
  }
  if (!Array.isArray(manifest.bundles) || manifest.bundles.length !== 4) {
    defects.push('Suite A: manifest must contain exactly 4 bundles');
    return out;
  }

  let totalFrames = 0;
  let totalLive = 0;
  let allFinite = true;
  let maxConsErr = 0;
  let loadValid = true;
  let samplesTotal = 0;
  const liveMaps = new Map();

  for (const id of EXPECTED_IDS) {
    const entry = manifest.bundles.find((b) => b.id === id);
    const rec = {
      id, frames: 0, live_frames: 0, samples: 0, pass: false,
    };
    out.per_bundle.push(rec);
    if (!entry) {
      defects.push(`Suite A/${id}: missing manifest entry`);
      loadValid = false;
      continue;
    }
    let bundle = null;
    try {
      const raw = fs.readFileSync(path.join(TRACES_DIR, EXPECTED_FILES[id]));
      bundle = JSON.parse(raw.toString('utf8'));
      validateReplayBundle(bundle);
    } catch (err) {
      defects.push(`Suite A/${id}: bundle load/validation failed: ${err.message}`);
      loadValid = false;
      continue;
    }
    rec.frames = bundle.frames.length;
    const liveCount = bundle.frames.filter((f) => f.liveModelInput !== null).length;
    rec.live_frames = liveCount;
    totalFrames += rec.frames;
    totalLive += liveCount;
    if (rec.frames !== EXPECTED_FRAMES[id]) {
      defects.push(`Suite A/${id}: frame count ${rec.frames} != ${EXPECTED_FRAMES[id]}`);
      loadValid = false;
    }
    if (liveCount !== EXPECTED_LIVE[id]) {
      defects.push(`Suite A/${id}: live frames ${liveCount} != ${EXPECTED_LIVE[id]}`);
      loadValid = false;
    }
    const policyKeys = Object.keys(bundle.policies).sort();
    const armKeys = [...bundle.meta.arms].sort();
    if (policyKeys.join(',') !== armKeys.join(',')) {
      defects.push(`Suite A/${id}: policy keys ${policyKeys} != meta.arms ${armKeys}`);
      loadValid = false;
    }

    let liveMap = null;
    try {
      liveMap = evaluateLiveReplayBundle(weights, bundle);
      liveMaps.set(id, liveMap);
    } catch (err) {
      defects.push(`Suite A/${id}: evaluateLiveReplayBundle failed: ${err.message}`);
      loadValid = false;
      continue;
    }

    const meta = REPLAY_SCENARIO_META[id];
    const leftArm = meta?.defaultLeftArm ?? bundle.meta.arms[0];
    const rightArm = meta?.defaultRightArm ?? bundle.meta.arms[bundle.meta.arms.length - 1];
    let bundleSamples = 0;
    let bundleFinite = true;
    let bundleConsMax = 0;
    let bundleOk = true;
    const fracs = [0, 0.25, 0.5, 0.75, 1.0];
    for (let interval = 0; interval < bundle.frames.length - 1; interval += 1) {
      for (const frac of fracs) {
        const cursor = interval + frac;
        let snap = null;
        try {
          snap = interpolateReplaySnapshot(bundle, cursor, liveMap, leftArm, rightArm);
        } catch (err) {
          defects.push(`Suite A/${id}: interpolation at cursor ${cursor} threw: ${err.message}`);
          bundleOk = false;
          bundleFinite = false;
          continue;
        }
        bundleSamples += 1;
        samplesTotal += 1;
        const nf = countNonFinite(snap);
        if (nf !== 0) {
          bundleFinite = false;
          bundleOk = false;
          if (bundleSamples < 5) {
            defects.push(`Suite A/${id}: cursor ${cursor} has ${nf} non-finite values`);
          }
        }
        if (snap.N !== bundle.meta.N || snap.left.nodes.length !== bundle.meta.N || snap.right.nodes.length !== bundle.meta.N) {
          bundleOk = false;
          defects.push(`Suite A/${id}: cursor ${cursor} node count mismatch`);
        }
        for (const side of [snap.left, snap.right]) {
          if (!(side.rbEff >= -1e-12 && side.rbEff <= 0.45 + 1e-9)) {
            bundleOk = false;
            defects.push(`Suite A/${id}: cursor ${cursor} rbEff out of range: ${side.rbEff}`);
          }
          const errVal = pillarErr(side);
          bundleConsMax = Math.max(bundleConsMax, errVal);
          if (!(errVal < INTERP_CONSERVATION_GATE)) {
            bundleOk = false;
            defects.push(`Suite A/${id}: cursor ${cursor} pillar err ${errVal}`);
          }
        }
        const isInteger = Number.isInteger(cursor);
        if (isInteger) {
          const frame = bundle.frames[cursor];
          const close = (label, a, b) => {
            if (!(Math.abs(a - b) <= 1e-9)) {
              bundleOk = false;
              defects.push(`Suite A/${id}: integer cursor ${cursor} ${label} ${a} != recorded ${b}`);
            }
          };
          close('tick', snap.tick, frame.tick);
          close('envTick', snap.envTick, frame.envTick);
          close('freshArrival', snap.freshArrival, frame.freshArrival);
          close('backfillArrival', snap.backfillArrival, frame.backfillArrival);
          close('g14Rate', snap.g14Rate, frame.g14Rate);
          for (const [view, arm] of [[snap.left, leftArm], [snap.right, rightArm]]) {
            const fp = frame.policies[arm];
            close(`${arm}.cumSla`, view.cumSla, fp.cumSla);
            close(`${arm}.rbBase`, view.rbBase, fp.rbBase);
            close(`${arm}.rbEff`, view.rbEff, fp.rbEff);
            close(`${arm}.trustLow`, view.trustLow, fp.trustLow);
            close(`${arm}.trustHigh`, view.trustHigh, fp.trustHigh);
            close(`${arm}.deltaRb`, view.deltaRb, fp.deltaRb);
            close(`${arm}.worstAge`, view.worstAge, fp.worstAge);
            close(`${arm}.meanAge`, view.meanAge, fp.meanAge);
            close(`${arm}.fresh`, view.cumPillars.fresh, fp.cumPillars.fresh);
            close(`${arm}.back`, view.cumPillars.back, fp.cumPillars.back);
            close(`${arm}.plrOff`, view.cumPillars.plrOff, fp.cumPillars.plrOff);
            close(`${arm}.plrOn`, view.cumPillars.plrOn, fp.cumPillars.plrOn);
            close(`${arm}.undel`, view.cumPillars.undel, fp.cumPillars.undel);
            for (let nodeIdx = 0; nodeIdx < bundle.meta.N; nodeIdx += 1) {
              close(`${arm}.qFresh[${nodeIdx}]`, view.nodes[nodeIdx].qFresh, fp.qFresh[nodeIdx]);
              close(`${arm}.qBack[${nodeIdx}]`, view.nodes[nodeIdx].qBack, fp.qBack[nodeIdx]);
              close(`${arm}.deltaN[${nodeIdx}]`, view.nodes[nodeIdx].deltaN, fp.deltaN[nodeIdx]);
              close(`${arm}.deltaB[${nodeIdx}]`, view.nodes[nodeIdx].deltaB, fp.deltaB[nodeIdx]);
            }
          }
        }
      }
    }
    rec.samples = bundleSamples;
    maxConsErr = Math.max(maxConsErr, bundleConsMax);
    if (!bundleFinite) allFinite = false;
    rec.pass = Boolean(bundleOk && bundleFinite && rec.frames === EXPECTED_FRAMES[id] && liveCount === EXPECTED_LIVE[id]);
    out.bundles_checked += 1;
  }

  out.samples_checked = samplesTotal;
  out.total_frames = totalFrames;
  out.total_live_frames = totalLive;
  out.all_finite = Boolean(allFinite && out.per_bundle.every((b) => b.pass || b.samples > 0) && totalFrames === 84);
  out.max_pillar_conservation_err = safeNum(maxConsErr);
  out.load_valid = Boolean(loadValid && totalFrames === 84 && totalLive === 71);
  out.pass = Boolean(out.load_valid && out.all_finite && out.per_bundle.length === 4 && out.per_bundle.every((b) => b.pass));
  if (!out.all_finite) {
    defects.push('Suite A: interpolation finiteness/count gate failed');
  }
  return { suite: out, liveMaps, bundlesById: null };
}

function loadBundleById(id) {
  const raw = fs.readFileSync(path.join(TRACES_DIR, EXPECTED_FILES[id]));
  return JSON.parse(raw.toString('utf8'));
}

function runSuiteB(mod, weights, liveMaps, defects) {
  const { evaluateLiveReplayBundle } = mod;
  const out = {
    live_decision_frames_checked: 0,
    scalar_comparisons: 0,
    max_abs_diff_overall: 0,
    per_bundle: [],
    pass: false,
  };
  let overallMax = 0;
  let totalFrames = 0;
  let totalScalars = 0;
  for (const id of EXPECTED_IDS) {
    const bundle = loadBundleById(id);
    let liveMap = liveMaps.get(id) ?? null;
    if (!liveMap) {
      try {
        liveMap = evaluateLiveReplayBundle(weights, bundle);
      } catch (err) {
        defects.push(`Suite B/${id}: evaluateLiveReplayBundle failed: ${err.message}`);
        out.per_bundle.push({ id, live_frames: 0, max_abs_diff: safeNum(1e308), pass: false });
        continue;
      }
    }
    let maxDiff = 0;
    for (const result of liveMap.values()) {
      maxDiff = Math.max(maxDiff, result.maxAbsDiff);
    }
    const scalars = liveMap.size * (3 + 2 * bundle.meta.N);
    totalFrames += liveMap.size;
    totalScalars += scalars;
    overallMax = Math.max(overallMax, maxDiff);
    const pass = Boolean(liveMap.size === EXPECTED_LIVE[id] && maxDiff < PARITY_GATE);
    if (!pass) {
      defects.push(`Suite B/${id}: live frames ${liveMap.size} or max diff ${maxDiff} failed gate`);
    }
    out.per_bundle.push({
      id,
      live_frames: liveMap.size,
      max_abs_diff: safeNum(maxDiff),
      pass,
    });
  }
  out.live_decision_frames_checked = totalFrames;
  out.scalar_comparisons = totalScalars;
  out.max_abs_diff_overall = safeNum(overallMax);
  out.pass = Boolean(totalFrames === 71 && overallMax < PARITY_GATE && out.per_bundle.every((b) => b.pass));
  return out;
}

function runPresetRace(mod, weights, preset, ticks, defects, label) {
  const { makeSandboxRace, stepRaceWithProbe } = mod;
  let handle = null;
  try {
    handle = makeSandboxRace(preset, weights);
  } catch (err) {
    defects.push(`${label}: makeSandboxRace failed: ${err.message}`);
    return null;
  }
  const { runner, probe, leftSpec, rightSpec } = handle;
  let nanInf = 0;
  let consMax = 0;
  let streamsOk = true;
  let probeMaxDiff = 0;
  let lastRace = null;
  let lastProbeOut = null;
  for (let stepIdx = 0; stepIdx < ticks; stepIdx += 1) {
    let stepped = null;
    try {
      stepped = stepRaceWithProbe(runner, probe, rightSpec);
    } catch (err) {
      defects.push(`${label}: step ${stepIdx} threw: ${err.message}`);
      return null;
    }
    lastRace = stepped.race;
    lastProbeOut = stepped.probeOut;
    nanInf += countNonFinite(lastRace);
    consMax = Math.max(consMax, pillarErr(lastRace.left), pillarErr(lastRace.right));
    if (!streamsIdentical(lastRace.left, lastRace.right)) streamsOk = false;
    if (stepped.probeOut) {
      const out = stepped.probeOut;
      probeMaxDiff = Math.max(probeMaxDiff, Math.abs(out.rbEff - lastRace.right.rbEff));
      probeMaxDiff = Math.max(probeMaxDiff, Math.abs(out.deltaRbApplied - lastRace.right.deltaRb));
      const dnLen = Math.min(out.deltaN.length, lastRace.right.deltaN.length);
      for (let i = 0; i < dnLen; i += 1) {
        probeMaxDiff = Math.max(probeMaxDiff, Math.abs(out.deltaN[i] - lastRace.right.deltaN[i]));
      }
      const dbLen = Math.min(out.deltaB.length, lastRace.right.deltaB.length);
      for (let i = 0; i < dbLen; i += 1) {
        probeMaxDiff = Math.max(probeMaxDiff, Math.abs(out.deltaB[i] - lastRace.right.deltaB[i]));
      }
    }
  }
  return {
    runner, probe, leftSpec, rightSpec, lastRace, lastProbeOut, nanInf,
    conservationMaxErr: consMax, streamsOk, probeMaxDiff,
  };
}

function runSuiteC(mod, weights, defects) {
  const {
    SANDBOX_PRESETS, makeSandboxRace, stepRaceWithProbe, makeDefaultFaults,
    snapshotToStage,
  } = mod;
  const out = {
    ticks_per_preset: TICKS_PER_PRESET,
    presets: [],
    brain_snapshot_consistency_pass: false,
    outage_rescue_right_wins: false,
    probe_brain_note:
      'probe_engine_max_diff is informational only; Brain gauge uses snapshot-exact rbEff/deltaRb/top-deltaN; probe supplies muRb/hL2Norm/inferenceMs live diagnostics',
    fault_injection_sla_delta_condb: 0,
    fault_injection_sla_delta_sum_condb: 0,
    live_fault_streams_identical: false,
    live_fault_sla_before: 0,
    live_fault_sla_after: 0,
    fault_injection_pass: false,
    pass: false,
  };
  if (!Array.isArray(SANDBOX_PRESETS) || SANDBOX_PRESETS.length !== 4) {
    defects.push(`Suite C: SANDBOX_PRESETS length ${Array.isArray(SANDBOX_PRESETS) ? SANDBOX_PRESETS.length : 'missing'} != 4`);
    return out;
  }

  for (const preset of SANDBOX_PRESETS) {
    const run = runPresetRace(mod, weights, preset, TICKS_PER_PRESET, defects, `Suite C/${preset.id}`);
    if (!run || !run.lastRace) {
      out.presets.push({
        id: preset.id, label: preset.label, N: preset.N, cond: preset.cond,
        left: preset.left, right: preset.right,
        sla_left: null, sla_right: null, delta_sla: null, delta_worst_age: null,
        conservation_max_err: safeNum(1e308), nan_inf_count: 1,
        streams_identical: false, probe_engine_max_diff: safeNum(1e308),
        brain_snapshot_exact: false, pass: false,
      });
      continue;
    }
    const finalRace = run.lastRace;
    const slaLeft = finalRace.left.cumSla;
    const slaRight = finalRace.right.cumSla;
    const deltaSla = raceDeltaSla(finalRace);
    const deltaWorst = finalRace.right.worstAge - finalRace.left.worstAge;
    const measurable =
      Math.abs(deltaSla) > 1e-6 || Math.abs(deltaWorst) > 1e-6;
    // Snapshot-exact brain consistency: gauge-critical brain fields must be
    // identical (===) to the env snapshot on the final step. The mirror
    // probe diff above stays informational only.
    let brainExact = false;
    try {
      const isRightM1 = run.rightSpec.policy === 'v22c_m1';
      const mRb = isRightM1 ? 1 : 64;
      const stage = snapshotToStage(finalRace, {
        leftLabel: run.leftSpec.label ?? run.leftSpec.policy,
        rightLabel: run.rightSpec.label ?? run.rightSpec.policy,
        leftIsAI:
          run.leftSpec.policy === 'v22c_cm64' || run.leftSpec.policy === 'v22c_m1',
        rightIsAI:
          run.rightSpec.policy === 'v22c_cm64' || run.rightSpec.policy === 'v22c_m1',
        probe: run.lastProbeOut,
        decisionPulse:
          finalRace.tick < 0 ? 0 : Math.floor(finalRace.tick / mRb) + 1,
        mRb,
        mNode: isRightM1 ? 1 : 64,
        trustRegionOn: run.rightSpec.trustRegionOn ?? true,
        cond: preset.cond,
        bCap: run.runner.right.config.bCap,
      });
      let argmaxIdx = -1;
      let argmaxVal = Number.NEGATIVE_INFINITY;
      let argminIdx = -1;
      let argminVal = Number.POSITIVE_INFINITY;
      for (let i = 0; i < finalRace.right.deltaN.length; i += 1) {
        const v = finalRace.right.deltaN[i];
        if (v > argmaxVal) { argmaxVal = v; argmaxIdx = i; }
        if (v < argminVal) { argminVal = v; argminIdx = i; }
      }
      if (argmaxIdx < 0) argmaxVal = 0;
      if (argminIdx < 0) argminVal = 0;
      brainExact = Boolean(
        stage.brain.rbEff === finalRace.right.rbEff &&
        stage.brain.deltaRbApplied === finalRace.right.deltaRb &&
        stage.right.rbEff === finalRace.right.rbEff &&
        stage.brain.topDeltaNIdx === argmaxIdx &&
        stage.brain.topDeltaNVal === argmaxVal &&
        stage.brain.suppressedNodeIdx === argminIdx &&
        stage.brain.suppressedDeltaNVal === argminVal,
      );
      if (!brainExact) {
        defects.push(
          `Suite C/${preset.id}: brain snapshot mismatch ` +
          `(brainRbEff=${stage.brain.rbEff} vs ${finalRace.right.rbEff}, ` +
          `brainDeltaRb=${stage.brain.deltaRbApplied} vs ${finalRace.right.deltaRb}, ` +
          `top=${stage.brain.topDeltaNIdx}/${stage.brain.topDeltaNVal} vs ${argmaxIdx}/${argmaxVal})`,
        );
      }
    } catch (err) {
      defects.push(`Suite C/${preset.id}: brain consistency check threw: ${err.message}`);
      brainExact = false;
    }
    const pass = Boolean(
      run.nanInf === 0 &&
      run.conservationMaxErr < CONSERVATION_GATE &&
      run.streamsOk &&
      measurable &&
      brainExact &&
      Number.isFinite(deltaSla) &&
      Number.isFinite(deltaWorst),
    );
    if (!pass) {
      defects.push(
        `Suite C/${preset.id}: failed (nan=${run.nanInf} cons=${run.conservationMaxErr} ` +
        `streams=${run.streamsOk} measurable=${measurable} brainExact=${brainExact} deltaSla=${deltaSla} deltaWorst=${deltaWorst})`,
      );
    }
    out.presets.push({
      id: preset.id,
      label: preset.label,
      N: preset.N,
      cond: preset.cond,
      left: preset.left,
      right: preset.right,
      sla_left: safeNum(slaLeft),
      sla_right: safeNum(slaRight),
      delta_sla: safeNum(deltaSla),
      delta_worst_age: safeNum(deltaWorst),
      conservation_max_err: safeNum(run.conservationMaxErr),
      nan_inf_count: run.nanInf,
      streams_identical: Boolean(run.streamsOk),
      probe_engine_max_diff: safeNum(run.probeMaxDiff),
      brain_snapshot_exact: Boolean(brainExact),
      pass,
    });
  }

  // Explicit Cond-B fault injection: nominal vs backlog burst, same seed.
  let faultPass = false;
  try {
    const condb = SANDBOX_PRESETS.find((p) => p.id === 'condb_buffer_stress');
    if (!condb) throw new Error('condb_buffer_stress preset missing');
    // V2.0.2 recalibration golden (impl-a final calibration): ρ=0.87 with
    // backlog burst + rotating outage storm at derating 1.0. The fault
    // races below still override faults to isolate the burst variable.
    const condbCalibrated = Boolean(
      condb.label === 'Cond-B Buffer Stress (N=32, ρ=0.87 + Backlog Burst)' &&
      condb.blurb === 'Trust-OFF vs Trust-ON under finite b_cap=2000 + burst + rotating outage storm' &&
      condb.N === 32 && condb.cond === 'B' && condb.baseRho === 0.87 &&
      condb.faults && condb.faults.backlogBurstActive === true &&
      condb.faults.outageStormActive === true && condb.faults.deratingFactor === 1.0,
    );
    out.condb_preset_calibration = {
      label: condb.label, blurb: condb.blurb, baseRho: condb.baseRho,
      faults: condb.faults ? {
        backlogBurstActive: condb.faults.backlogBurstActive,
        outageStormActive: condb.faults.outageStormActive,
        deratingFactor: condb.faults.deratingFactor,
      } : null,
      pass: condbCalibrated,
    };
    if (!condbCalibrated) {
      defects.push(
        `Suite C condb_buffer_stress calibration drift: label='${condb.label}' blurb='${condb.blurb}' `
        + `baseRho=${condb.baseRho} faults=${JSON.stringify(condb.faults)} `
        + `(expected ρ=0.87, burst+storm on, derating 1.0)`,
      );
    }
    const nominalFaults = makeDefaultFaults(32);
    const handleA = makeSandboxRace(condb, weights, {
      faults: {
        outageNodes: [...nominalFaults.outageNodes],
        outageStormActive: false,
        deratingFactor: 1.0,
        backlogBurstActive: false,
      },
    });
    const handleB = makeSandboxRace(condb, weights, {
      faults: { backlogBurstActive: true, outageStormActive: false, deratingFactor: 1.0 },
    });
    let raceA = null;
    let raceB = null;
    for (let i = 0; i < TICKS_PER_PRESET; i += 1) {
      raceA = stepRaceWithProbe(handleA.runner, handleA.probe, handleA.rightSpec).race;
    }
    for (let i = 0; i < TICKS_PER_PRESET; i += 1) {
      raceB = stepRaceWithProbe(handleB.runner, handleB.probe, handleB.rightSpec).race;
    }
    const rightDelta = raceB.right.cumSla - raceA.right.cumSla;
    const sumDelta =
      raceB.left.cumSla + raceB.right.cumSla - (raceA.left.cumSla + raceA.right.cumSla);
    out.fault_injection_sla_delta_condb = safeNum(rightDelta);
    out.fault_injection_sla_delta_sum_condb = safeNum(sumDelta);
    faultPass = Boolean(
      condbCalibrated &&
      Math.abs(rightDelta) > 0.01 &&
      Number.isFinite(rightDelta) &&
      countNonFinite(raceA) === 0 &&
      countNonFinite(raceB) === 0,
    );
    if (!faultPass) {
      defects.push(
        `Suite C fault injection: |right delta| ${Math.abs(rightDelta)} <= 0.01 (sum delta ${sumDelta})`,
      );
    }
  } catch (err) {
    defects.push(`Suite C fault injection threw: ${err.message}`);
  }

  // Live setFaults after ticks have run: finite, changing, streams intact.
  let liveFaultOk = false;
  try {
    const condb = SANDBOX_PRESETS.find((p) => p.id === 'condb_buffer_stress');
    const nominalFaults = makeDefaultFaults(32);
    const handle = makeSandboxRace(condb, weights, {
      faults: {
        outageNodes: [...nominalFaults.outageNodes],
        outageStormActive: false,
        deratingFactor: 1.0,
        backlogBurstActive: false,
      },
    });
    let race = null;
    for (let i = 0; i < 16; i += 1) {
      race = stepRaceWithProbe(handle.runner, handle.probe, handle.rightSpec).race;
    }
    const slaBefore = race.left.cumSla + race.right.cumSla;
    const toggled = new Array(32).fill(false);
    toggled[0] = true;
    toggled[5] = true;
    handle.runner.setFaults({ outageStormActive: true, outageNodes: toggled });
    let streamsOk = true;
    let nanInf = 0;
    for (let i = 0; i < 32; i += 1) {
      race = stepRaceWithProbe(handle.runner, handle.probe, handle.rightSpec).race;
      nanInf += countNonFinite(race);
      if (!streamsIdentical(race.left, race.right)) streamsOk = false;
    }
    const slaAfter = race.left.cumSla + race.right.cumSla;
    out.live_fault_sla_before = safeNum(slaBefore);
    out.live_fault_sla_after = safeNum(slaAfter);
    out.live_fault_streams_identical = Boolean(streamsOk);
    liveFaultOk = Boolean(
      streamsOk && nanInf === 0 && Number.isFinite(slaAfter) && slaAfter !== slaBefore,
    );
    if (!liveFaultOk) {
      defects.push(
        `Suite C live faults: streams=${streamsOk} nan=${nanInf} before=${slaBefore} after=${slaAfter}`,
      );
    }
  } catch (err) {
    defects.push(`Suite C live faults threw: ${err.message}`);
  }

  out.fault_injection_pass = Boolean(faultPass && liveFaultOk);
  out.brain_snapshot_consistency_pass = Boolean(
    out.presets.length === 4 && out.presets.every((p) => p.brain_snapshot_exact === true),
  );
  const outageRec = out.presets.find((p) => p.id === 'outage_rescue');
  out.outage_rescue_right_wins = Boolean(
    outageRec && typeof outageRec.delta_sla === 'number' && outageRec.delta_sla < -1.0,
  );
  if (!out.outage_rescue_right_wins) {
    defects.push(
      `Suite C outage_rescue: expected delta_sla < -1.0 (V2.2c wins), got ${outageRec ? outageRec.delta_sla : 'missing'}`,
    );
  }
  if (!out.brain_snapshot_consistency_pass) {
    defects.push('Suite C: brain snapshot consistency failed for at least one preset');
  }
  out.pass = Boolean(
    out.presets.length === 4 &&
    out.presets.every((p) => p.pass) &&
    out.brain_snapshot_consistency_pass &&
    out.outage_rescue_right_wins &&
    out.fault_injection_pass,
  );
  return out;
}

function raceDeltaSla(race) {
  return race.right.cumSla - race.left.cumSla;
}

function runSuiteD(defects) {
  const out = {
    index_html_exists: false,
    model_sha_ok: false,
    traces_ok: false,
    js_raw_bytes: 0,
    js_gzip_bytes: 0,
    css_raw_bytes: 0,
    js_raw_budget_bytes: JS_RAW_BUDGET,
    js_gzip_budget_bytes: JS_GZIP_BUDGET,
    assets: [],
    no_external_cdn: false,
    pass: false,
  };
  const indexPath = path.join(DIST_DIR, 'index.html');
  let indexText = '';
  if (fs.existsSync(indexPath)) {
    out.index_html_exists = true;
    indexText = fs.readFileSync(indexPath, 'utf8');
    if (!indexText.includes('id="root"')) {
      defects.push('Suite D: dist/index.html missing id="root"');
      out.index_html_exists = false;
    }
    if (!/assets\/[A-Za-z0-9_-]+\.js/.test(indexText)) {
      defects.push('Suite D: dist/index.html missing hashed JS asset reference');
      out.index_html_exists = false;
    }
  } else {
    defects.push(`Suite D: missing dist/index.html at ${indexPath} (run npm run build first)`);
  }

  const distModel = path.join(DIST_DIR, 'models', 'v22c_pilot_best.json');
  if (fs.existsSync(distModel)) {
    const distSha = sha256Hex(fs.readFileSync(distModel));
    const publicSha = sha256Hex(fs.readFileSync(WEIGHTS_PATH));
    out.model_sha_ok = Boolean(distSha === EXPECTED_MODEL_SHA256 && distSha === publicSha);
    if (!out.model_sha_ok) {
      defects.push(`Suite D: dist model sha ${distSha} != expected ${EXPECTED_MODEL_SHA256}`);
    }
  } else {
    defects.push(`Suite D: missing dist model at ${distModel}`);
  }

  let tracesOk = true;
  const traceNames = ['manifest.json', ...Object.values(EXPECTED_FILES)];
  for (const name of traceNames) {
    const distFile = path.join(DIST_DIR, 'traces', name);
    const publicFile = path.join(TRACES_DIR, name);
    if (!fs.existsSync(distFile)) {
      defects.push(`Suite D: missing dist trace ${name}`);
      tracesOk = false;
      continue;
    }
    if (!fs.existsSync(publicFile)) {
      defects.push(`Suite D: missing public trace ${name}`);
      tracesOk = false;
      continue;
    }
    const distSha = sha256Hex(fs.readFileSync(distFile));
    const publicSha = sha256Hex(fs.readFileSync(publicFile));
    if (distSha !== publicSha) {
      defects.push(`Suite D: dist trace ${name} hash != public hash`);
      tracesOk = false;
    }
  }
  out.traces_ok = Boolean(tracesOk);

  const assetsDir = path.join(DIST_DIR, 'assets');
  let jsRaw = 0;
  let jsGzip = 0;
  let cssRaw = 0;
  let hasCss = false;
  if (fs.existsSync(assetsDir)) {
    const files = fs.readdirSync(assetsDir).sort();
    for (const name of files) {
      const full = path.join(assetsDir, name);
      if (!fs.statSync(full).isFile()) continue;
      const buf = fs.readFileSync(full);
      const gz = zlib.gzipSync(buf, { level: 9 }).length;
      out.assets.push({ file: `assets/${name}`, bytes: buf.length, gzip_bytes: gz });
      if (name.endsWith('.js')) {
        jsRaw += buf.length;
        jsGzip += gz;
      } else if (name.endsWith('.css')) {
        cssRaw += buf.length;
        hasCss = true;
      }
    }
  } else {
    defects.push(`Suite D: missing dist/assets directory at ${assetsDir}`);
  }
  out.js_raw_bytes = jsRaw;
  out.js_gzip_bytes = jsGzip;
  out.css_raw_bytes = cssRaw;
  if (!hasCss) {
    defects.push('Suite D: no CSS asset in dist/assets');
  }
  if (!(jsRaw > 0 && jsRaw < JS_RAW_BUDGET)) {
    defects.push(`Suite D: JS raw bytes ${jsRaw} outside (0, ${JS_RAW_BUDGET})`);
  }
  if (!(jsGzip > 0 && jsGzip < JS_GZIP_BUDGET)) {
    defects.push(`Suite D: JS gzip bytes ${jsGzip} outside (0, ${JS_GZIP_BUDGET})`);
  }

  const externalRe = /<(?:script|link)\b[^>]*(?:src|href)\s*=\s*["']https?:\/\//i;
  out.no_external_cdn = Boolean(out.index_html_exists && !externalRe.test(indexText));
  if (!out.no_external_cdn) {
    defects.push('Suite D: external CDN reference or missing index.html');
  }

  out.pass = Boolean(
    out.index_html_exists &&
    out.model_sha_ok &&
    out.traces_ok &&
    hasCss &&
    jsRaw > 0 && jsRaw < JS_RAW_BUDGET &&
    jsGzip > 0 && jsGzip < JS_GZIP_BUDGET &&
    out.no_external_cdn,
  );
  return out;
}

function runFreezeAndScan(defects) {
  const inputsSha = {};
  const freeze = {
    v1_freeze_checked: 0,
    v1_freeze_mismatches: [],
    // Legacy receipt keys, now gated on the truly-frozen 12 (kept for
    // downstream compatibility): engine_hashes_unchanged === frozen12 pass,
    // contract_hashes_checked === number of frozen keys actually hashed.
    engine_hashes_unchanged: false,
    contract_hashes_checked: 0,
    frozen12_checked: 0,
    frozen12_mismatches: [],
    authorized_sandbox_v202: null,
  };

  // Contract freeze snapshot (Wave-1 binding baseline).
  let contractHashes = {};
  try {
    const contract = JSON.parse(fs.readFileSync(CONTRACT_PATH, 'utf8'));
    contractHashes = contract?.freeze_snapshot?.sha256 ?? {};
  } catch (err) {
    defects.push(`Freeze: cannot read contract snapshot: ${err.message}`);
  }
  let engineUnchanged = true;
  let checked = 0;
  const frozen12Keys = [];
  for (const [relKey, expectedSha] of Object.entries(contractHashes)) {
    const full = path.join(repoRoot, ...relKey.split('/'));
    if (relKey === SANDBOX_ENGINE_REL) {
      // Authorized V2.0.2 fluid engine: hash recorded separately, historical
      // drift expected and never gated (see authorized_sandbox_v202).
      let actual = null;
      let bytes = null;
      if (fs.existsSync(full)) {
        const buf = fs.readFileSync(full);
        actual = sha256Hex(buf);
        bytes = buf.length;
      } else {
        defects.push(`Freeze: missing authorized sandbox engine ${relKey}`);
        engineUnchanged = false;
      }
      inputsSha[relKey] = actual;
      freeze.authorized_sandbox_v202 = {
        path: relKey,
        historical_snapshot_sha256: expectedSha,
        disk_sha256: actual,
        disk_bytes: bytes,
        matches_historical_snapshot: actual === expectedSha,
        classification: 'authorized_sandbox_v202',
      };
      continue;
    }
    frozen12Keys.push(relKey);
    if (!fs.existsSync(full)) {
      defects.push(`Freeze: missing frozen file ${relKey}`);
      freeze.frozen12_mismatches.push(relKey);
      engineUnchanged = false;
      inputsSha[relKey] = null;
      continue;
    }
    const actual = sha256Hex(fs.readFileSync(full));
    inputsSha[relKey] = actual;
    checked += 1;
    if (actual !== expectedSha) {
      defects.push(`Freeze: hash drift for ${relKey}: got ${actual}, expected ${expectedSha}`);
      freeze.frozen12_mismatches.push(relKey);
      engineUnchanged = false;
    }
  }
  const frozen12SetOk =
    frozen12Keys.length === 12 &&
    EXPECTED_FROZEN12.every((p) => frozen12Keys.includes(p)) &&
    frozen12Keys.every((p) => EXPECTED_FROZEN12.includes(p));
  if (!frozen12SetOk) {
    defects.push(
      `Freeze: contract snapshot minus ${SANDBOX_ENGINE_REL} must list exactly the frozen 12 `
      + `(listed ${frozen12Keys.length}: ${frozen12Keys.join(', ') || 'none'})`,
    );
    engineUnchanged = false;
  }
  if (!freeze.authorized_sandbox_v202) {
    defects.push(`Freeze: contract snapshot has no separate ${SANDBOX_ENGINE_REL} entry to track`);
    engineUnchanged = false;
  }
  freeze.frozen12_checked = checked;
  freeze.contract_hashes_checked = checked;
  freeze.engine_hashes_unchanged = Boolean(engineUnchanged && checked === 12 && frozen12SetOk);
  if (!freeze.engine_hashes_unchanged) {
    defects.push('Freeze: frozen-12 engine/weights/traces hashes changed vs contract snapshot');
  }

  // Engine files (incl. sandboxEnv.ts as authorized_sandbox_v202 input hash)
  // + weights + manifest + bundles explicit input hashes.
  for (const name of ENGINE_FILES) {
    const key = `web_demo/src/engine/${name}`;
    const full = path.join(webDemoRoot, 'src', 'engine', name);
    if (fs.existsSync(full)) inputsSha[key] = sha256Hex(fs.readFileSync(full));
  }
  if (fs.existsSync(WEIGHTS_PATH)) {
    inputsSha['web_demo/public/models/v22c_pilot_best.json'] = sha256Hex(fs.readFileSync(WEIGHTS_PATH));
  }
  if (fs.existsSync(MANIFEST_PATH)) {
    inputsSha['web_demo/public/traces/manifest.json'] = sha256Hex(fs.readFileSync(MANIFEST_PATH));
  }
  for (const id of EXPECTED_IDS) {
    const full = path.join(TRACES_DIR, EXPECTED_FILES[id]);
    if (fs.existsSync(full)) {
      inputsSha[`web_demo/public/traces/${EXPECTED_FILES[id]}`] = sha256Hex(fs.readFileSync(full));
    }
  }

  // V1 freeze guard (UTF-8 BOM tolerant).
  try {
    const guardText = fs.readFileSync(V1_GUARD_PATH, 'utf8').replace(/^\uFEFF/, '');
    const guard = JSON.parse(guardText);
    const models = guard?.models ?? {};
    const names = Object.keys(models);
    freeze.v1_freeze_checked = names.length;
    for (const name of names) {
      const full = path.join(repoRoot, 'models', name);
      if (!fs.existsSync(full)) {
        freeze.v1_freeze_mismatches.push(name);
        defects.push(`Freeze V1: missing model file ${name}`);
        continue;
      }
      const actual = sha256Hex(fs.readFileSync(full)).toUpperCase();
      if (actual !== String(models[name]).toUpperCase()) {
        freeze.v1_freeze_mismatches.push(name);
        defects.push(`Freeze V1: mismatch for ${name}`);
      }
    }
    if (names.length !== 11) {
      defects.push(`Freeze V1: expected 11 models, found ${names.length}`);
    }
  } catch (err) {
    defects.push(`Freeze V1: cannot verify guard: ${err.message}`);
  }

  // Locked-token scan of web_demo/src/** (case-insensitive). Substring
  // tokens must be zero. Standalone word matches are classified
  // transparently: a regex `.test(` method call, the mandated replay-04
  // badge copy ("Stress Test"), and the required D-19 provenance tag
  // ("locked-test aggregate") are recorded as excluded occurrences with
  // context instead of being silently skipped; any other standalone
  // occurrence is a hard hit.
  const hits = [];
  const excludedWordTest = [];
  const srcFiles = walkFiles(SRC_DIR);
  for (const full of srcFiles) {
    let text = '';
    try {
      text = fs.readFileSync(full, 'utf8');
    } catch {
      continue;
    }
    const rel = path.relative(webDemoRoot, full).split(path.sep).join('/');
    const low = text.toLowerCase();
    for (const tok of FORBIDDEN_SUBSTRINGS) {
      if (low.includes(tok)) hits.push({ file: rel, token: tok });
    }
    const wordRe = /\btest\b/gi;
    let match = null;
    while ((match = wordRe.exec(text)) !== null) {
      const idx = match.index;
      const before = idx > 0 ? text[idx - 1] : '';
      const windowText = text.slice(Math.max(0, idx - 12), idx + 4);
      const context = text.slice(Math.max(0, idx - 24), idx + 28).replace(/\s+/g, ' ').trim();
      if (before === '.') {
        excludedWordTest.push({ file: rel, token: 'word:test', kind: 'regex_method_call', context });
      } else if (/stress\s+test/i.test(windowText)) {
        excludedWordTest.push({ file: rel, token: 'word:test', kind: 'required_badge_copy', context });
      } else if (/locked-test/i.test(windowText)) {
        // Required D-19 provenance tag only ("440-slot (Paper locked-test
        // aggregate)"); recorded transparently here, never silently skipped.
        // The locked split-name substrings remain hard hits below.
        excludedWordTest.push({ file: rel, token: 'word:test', kind: 'required_locked_test_tag_copy', context });
      } else {
        hits.push({ file: rel, token: 'word:test', context });
      }
    }
  }
  for (const hit of hits) {
    defects.push(`Locked-token scan: ${hit.file} contains ${hit.token}`);
  }
  const scanPass = hits.length === 0;
  const freezePass = Boolean(
    freeze.engine_hashes_unchanged &&
    freeze.v1_freeze_checked === 11 &&
    freeze.v1_freeze_mismatches.length === 0,
  );
  return { inputsSha, freeze, freezePass, scanPass, scanHits: hits, scanExcluded: excludedWordTest };
}

async function main() {
  const defects = [];
  let mod = null;
  let weights = null;
  let suiteA = {
    bundles_checked: 0, samples_checked: 0, all_finite: false,
    max_pillar_conservation_err: 0, load_valid: false, pass: false, per_bundle: [],
  };
  let suiteB = {
    live_decision_frames_checked: 0, scalar_comparisons: 0,
    max_abs_diff_overall: 0, per_bundle: [], pass: false,
  };
  let suiteC = {
    ticks_per_preset: TICKS_PER_PRESET, presets: [],
    fault_injection_sla_delta_condb: 0, fault_injection_sla_delta_sum_condb: 0,
    live_fault_streams_identical: false, live_fault_sla_before: 0,
    live_fault_sla_after: 0, fault_injection_pass: false, pass: false,
  };
  let suiteD = null;
  let freezeInfo = null;
  let tempCleanupOk = false;

  try {
    const weightsRaw = fs.readFileSync(WEIGHTS_PATH);
    const weightsSha = sha256Hex(weightsRaw);
    if (weightsSha !== EXPECTED_MODEL_SHA256) {
      defects.push(`Weights sha ${weightsSha} != ${EXPECTED_MODEL_SHA256}`);
    }
    weights = JSON.parse(weightsRaw.toString('utf8'));

    fs.mkdirSync(BUILD_DIR, { recursive: true });
    const entryText = [
      "export * from '../src/engine/index';",
      "export * from '../src/hooks/useSimulationController';",
      '',
    ].join('\n');
    fs.writeFileSync(ENTRY_PATH, entryText, 'utf8');

    let esbuild = null;
    const esbuildMain = path.join(webDemoRoot, 'node_modules', 'esbuild', 'lib', 'main.js');
    if (fs.existsSync(esbuildMain)) {
      esbuild = await import(pathToFileURL(esbuildMain).href);
    } else {
      esbuild = await import('esbuild');
    }
    if (!esbuild || typeof esbuild.build !== 'function') {
      throw new Error('esbuild build API unavailable');
    }
    await esbuild.build({
      entryPoints: [ENTRY_PATH],
      bundle: true,
      format: 'esm',
      platform: 'node',
      target: 'node20',
      outfile: BUNDLE_PATH,
      external: ['react'],
      define: { 'import.meta.env.BASE_URL': '"./"' },
      logLevel: 'silent',
    });
    if (!fs.existsSync(BUNDLE_PATH)) throw new Error('esbuild did not produce bundle');
    mod = await import(pathToFileURL(BUNDLE_PATH).href + '?v=' + Date.now());
    for (const name of [
      'ShadowNetV2Engine', 'validateReplayManifest', 'validateReplayBundle',
      'interpolateReplaySnapshot', 'evaluateLiveReplayBundle',
      'SANDBOX_PRESETS', 'REPLAY_SCENARIO_META', 'makeSandboxRace',
      'stepRaceWithProbe', 'snapshotToStage', 'makeDefaultFaults',
    ]) {
      if (mod[name] === undefined) defects.push(`compiled export missing: ${name}`);
    }

    const resultA = runSuiteA(mod, weights, defects);
    suiteA = resultA.suite;
    suiteB = runSuiteB(mod, weights, resultA.liveMaps ?? new Map(), defects);
    suiteC = runSuiteC(mod, weights, defects);
  } catch (err) {
    defects.push(`fatal: ${err && err.stack ? err.stack : String(err)}`);
  } finally {
    try {
      fs.rmSync(BUILD_DIR, { recursive: true, force: true });
    } catch {
      // recorded via existence check below
    }
    tempCleanupOk = !fs.existsSync(BUILD_DIR);
    if (!tempCleanupOk) defects.push('temp build directory .parity_build not removed');
  }

  suiteD = runSuiteD(defects);
  freezeInfo = runFreezeAndScan(defects);

  const checks = {
    replay_load_valid: Boolean(suiteA.load_valid),
    interpolation_pass: Boolean(suiteA.pass && suiteA.all_finite),
    live_parity_pass: Boolean(suiteB.pass),
    sandbox_presets_pass: Boolean(
      suiteC.presets.length === 4 && suiteC.presets.every((p) => p.pass),
    ),
    fault_injection_pass: Boolean(suiteC.fault_injection_pass),
    dist_pass: Boolean(suiteD && suiteD.pass),
    freeze_pass: Boolean(freezeInfo.freezePass),
    locked_token_scan_pass: Boolean(freezeInfo.scanPass),
    temp_cleanup_ok: Boolean(tempCleanupOk),
  };
  const overallPass = Boolean(
    Object.values(checks).every(Boolean) && defects.length === 0,
  );

  const wallS = (performance.now() - T0) / 1000;
  const receipt = {
    schema: 'v2_web_demo_phase3_verification_receipt',
    version: '1.0',
    task: 'WebDemo-P3-ArbitrationStageUI',
    date_utc: new Date().toISOString(),
    wall_s: safeNum(wallS > 0 ? wallS : 1e-9),
    overall_pass: overallPass,
    defects: [...defects],
    inputs_sha256: freezeInfo.inputsSha,
    freeze_check: freezeInfo.freeze,
    checks,
    locked_token_scan: {
      files_scanned: walkFiles(SRC_DIR).length,
      hits: freezeInfo.scanHits,
      excluded_word_test_occurrences: freezeInfo.scanExcluded,
      pass: Boolean(freezeInfo.scanPass),
    },
    suite_a_replay_interpolation: suiteA,
    suite_b_live_replay_parity: suiteB,
    suite_c_sandbox_presets: suiteC,
    suite_d_dist_bundle: suiteD,
    temp_cleanup_ok: Boolean(tempCleanupOk),
  };

  fs.mkdirSync(path.dirname(RECEIPT_PATH), { recursive: true });
  fs.writeFileSync(RECEIPT_PATH, JSON.stringify(receipt, null, 2) + '\n', 'utf8');
  console.log(
    `phase3 verification: overall_pass=${overallPass} defects=${defects.length} ` +
    `parity_max=${suiteB.max_abs_diff_overall} wall_s=${receipt.wall_s.toFixed(3)}`,
  );
  process.exitCode = overallPass ? 0 : 1;
}

await main();
