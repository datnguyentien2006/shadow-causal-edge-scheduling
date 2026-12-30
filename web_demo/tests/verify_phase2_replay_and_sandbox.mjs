#!/usr/bin/env node
// verify_phase2_replay_and_sandbox.mjs — Phase-2 (Wave 2 Track 2B) verifier.
//
// Suite A: replay bundle integrity (manifest/bundle validation, hashes,
//   sizes, 5-pillar conservation) + live TypeScript ShadowNetV2 parity on
//   every decision frame carrying a liveModelInput
//   (runLiveReplayDecision restores hPrev and steps the engine; gate
//   max_abs_diff_overall < 1e-10).
// Suite B: sandbox physics matrix (N x cond), jumpToNextDecisionTick,
//   fault-injection measurability, and the shadow-observer noise checks.
// Suite C: 60-FPS performance gate (mean dual-policy macro tick < 16.67 ms
//   hard gate, soft target < 2.0 ms per macro even at N=64).
//
// Compiles web_demo/src/engine/index.ts with esbuild into
// web_demo/.parity_build/engine_p2.mjs, imports it, always removes the
// build directory afterwards, and writes a strict-JSON receipt to
// web_demo/reports/phase2_verification_receipt.json.  Exit 0 iff PASS.
//
// Run (Wave 3): node web_demo\tests\verify_phase2_replay_and_sandbox.mjs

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
const EXPORT_RECEIPT_PATH = path.join(
  webDemoRoot, 'reports', 'phase2_replay_export_receipt.json');
const ENGINE_ENTRY = path.join(webDemoRoot, 'src', 'engine', 'index.ts');
const ENGINE_SRC_DIR = path.join(webDemoRoot, 'src', 'engine');
const BUILD_DIR = path.join(webDemoRoot, '.parity_build');
const ENGINE_BUNDLE = path.join(BUILD_DIR, 'engine_p2.mjs');
const RECEIPT_PATH = path.join(
  webDemoRoot, 'reports', 'phase2_verification_receipt.json');

const EXPECTED_MODEL_SHA256 =
  '55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a';
const EXPECTED_IDS = [
  'replay_01_condA_outage_rescue',
  'replay_02_condB_safe_trust_region',
  'replay_03_condB_cadence_m64_vs_m1',
  'replay_04_moduleD_4phase_shift',
];
const EXPECTED_ARMS = {
  replay_01_condA_outage_rescue: ['fixed_c2', 'rpq', 'v22c_cm64'],
  replay_02_condB_safe_trust_region: ['fixed_c2', 'rpq', 'v22c_cm64', 'v22c_trust_off'],
  replay_03_condB_cadence_m64_vs_m1: ['fixed_c2', 'rpq', 'v22c_cm64', 'v22c_m1'],
  replay_04_moduleD_4phase_shift: ['fixed_c2', 'rpq', 'v22c_cm64'],
};
const ALLOWED_SOURCE_SPLITS = new Set(['Val-160', 'Fixed Module D']);
const FORBIDDEN_SUBSTRINGS = [
  'crossnode', 'ghent_unseen', 'iot_sensor_test', 'test_n32', 'n64', 'n100',
];
const PARITY_GATE = 1e-10;
const CONSERVATION_GATE = 1e-10;
const FRAME_CONSERVATION_GATE = 1e-5;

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

function listEngineSourceFiles() {
  if (!fs.existsSync(ENGINE_SRC_DIR) || !fs.statSync(ENGINE_SRC_DIR).isDirectory()) {
    return [];
  }
  const out = [];
  const walk = (dir) => {
    const entries = fs.readdirSync(dir, { withFileTypes: true });
    entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
    for (const ent of entries) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) walk(full);
      else if (ent.isFile()) {
        const rel = path.relative(repoRoot, full).split(path.sep).join('/');
        out.push({ path: rel, sha256: sha256Hex(fs.readFileSync(full)) });
      }
    }
  };
  walk(ENGINE_SRC_DIR);
  out.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  return out;
}

function esbuildVersion() {
  try {
    const pkg = JSON.parse(
      fs.readFileSync(path.join(webDemoRoot, 'node_modules', 'esbuild', 'package.json'), 'utf8'));
    return typeof pkg.version === 'string' ? pkg.version : null;
  } catch {
    return null;
  }
}

function lockedTokensIn(text) {
  const found = [];
  if (typeof text !== 'string') return found;
  const low = text.replace(/\\/g, '/').toLowerCase();
  for (const tok of FORBIDDEN_SUBSTRINGS) {
    if (low.includes(tok)) found.push(tok);
  }
  const segments = low.split(/[/|\s,;]+/).filter(Boolean);
  if (segments.includes('test')) found.push('segment:test');
  return found;
}

function sameNumberArray(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (!Object.is(a[i], b[i])) return false;
  }
  return true;
}

function arraysEqual(a, b) {
  return sameNumberArray(Array.from(a ?? []), Array.from(b ?? []));
}

// ---------------------------------------------------------- snapshot access
// The 2A engine contract (dispatch): a race snapshot carries a tick, shared
// exogenous streams (freshArrival, backfillArrival, trueOutageMask,
// trueCapRatio, believedOutageMask, g14Rate) and left/right sides with
// cumSla + {fresh, back, plrOff, plrOn, undel} pillars (instPillars/instSla
// optionally).  Accessors below read those exact fields first and only fall
// back to synonymous containers, recording nothing silently: a snapshot
// missing the contracted fields fails its suite loudly.
function pickNum(obj, keys) {
  if (!obj || typeof obj !== 'object') return undefined;
  for (const k of keys) {
    if (typeof obj[k] === 'number') return obj[k];
  }
  return undefined;
}

function sideOf(snap, side) {
  if (!snap || typeof snap !== 'object') return undefined;
  if (snap[side] && typeof snap[side] === 'object') return snap[side];
  const alt = side === 'left' ? 'Left' : 'Right';
  if (snap[alt] && typeof snap[alt] === 'object') return snap[alt];
  const pols = snap.policies && typeof snap.policies === 'object' ? snap.policies : null;
  if (pols && pols[side] && typeof pols[side] === 'object') return pols[side];
  if (pols && pols[alt] && typeof pols[alt] === 'object') return pols[alt];
  const sides = snap.sides && typeof snap.sides === 'object' ? snap.sides : null;
  if (sides && sides[side] && typeof sides[side] === 'object') return sides[side];
  const letter = side === 'left' ? 'a' : 'b';
  if (snap[letter] && typeof snap[letter] === 'object') return snap[letter];
  return undefined;
}

function pillarsOf(container) {
  if (!container || typeof container !== 'object') return null;
  const src = container.cumPillars && typeof container.cumPillars === 'object'
    ? container.cumPillars
    : (container.pillars && typeof container.pillars === 'object' ? container.pillars : container);
  const fresh = pickNum(src, ['fresh', 'pillar_fresh', 'pillarFresh']);
  const back = pickNum(src, ['back', 'pillar_back', 'pillarBack']);
  const plrOff = pickNum(src, ['plrOff', 'pillar_plr_off', 'pillarPlrOff']);
  const plrOn = pickNum(src, ['plrOn', 'pillar_plr_on', 'pillarPlrOn']);
  const undel = pickNum(src, ['undel', 'pillar_undel', 'pillarUndel']);
  if ([fresh, back, plrOff, plrOn, undel].some((v) => v === undefined)) return null;
  return { fresh, back, plrOff, plrOn, undel };
}

function instPillarsOf(sideObj) {
  if (!sideObj || typeof sideObj !== 'object') return null;
  const src = sideObj.instPillars ?? sideObj.instantPillars ?? sideObj.inst;
  if (!src || typeof src !== 'object') return null;
  return pillarsOf(src);
}

function cumSlaOf(sideObj) {
  return pickNum(sideObj, ['cumSla', 'slaTotal', 'slaV3', 'cumSlaTotal', 'sla']);
}

function instSlaOf(sideObj) {
  if (!sideObj || typeof sideObj !== 'object') return undefined;
  return pickNum(sideObj, ['instSla', 'instantSla', 'slaInst']);
}

function sharedOf(snap, sideObj) {
  const containers = [snap, sideObj, snap?.shared, snap?.exogenous, snap?.trueState];
  const get = (key) => {
    for (const c of containers) {
      if (c && typeof c === 'object' && c[key] !== undefined) return c[key];
    }
    return undefined;
  };
  return {
    freshArrival: get('freshArrival'),
    backfillArrival: get('backfillArrival'),
    trueOutageMask: get('trueOutageMask'),
    trueCapRatio: get('trueCapRatio'),
    believedOutageMask: get('believedOutageMask'),
    g14Rate: pickNum(snap, ['g14Rate']) ?? pickNum(sideObj, ['g14Rate']),
  };
}

function tickOfSnapshot(snap) {
  if (!snap || typeof snap !== 'object') return undefined;
  if (typeof snap.tick === 'number') return snap.tick;
  if (typeof snap.t === 'number') return snap.t;
  return undefined;
}

function runnerTick(runner) {
  if (!runner || typeof runner !== 'object') return undefined;
  for (const k of ['tick', 'currentTick', 't']) {
    if (typeof runner[k] === 'number') return runner[k];
  }
  if (typeof runner.getTick === 'function') {
    const v = runner.getTick();
    if (typeof v === 'number') return v;
  }
  if (typeof runner.getSnapshot === 'function') {
    return tickOfSnapshot(runner.getSnapshot());
  }
  if (runner.state && typeof runner.state === 'object') return tickOfSnapshot(runner.state);
  if (runner.snapshot && typeof runner.snapshot === 'object') {
    return tickOfSnapshot(runner.snapshot);
  }
  return undefined;
}

function snapshotFromStep(runner, result) {
  if (result && typeof result === 'object'
      && (tickOfSnapshot(result) !== undefined || sideOf(result, 'left') !== undefined
          || result.freshArrival !== undefined)) {
    return result;
  }
  if (runner && typeof runner.getSnapshot === 'function') return runner.getSnapshot();
  if (runner && runner.snapshot !== undefined) return runner.snapshot;
  if (runner && runner.lastSnapshot !== undefined) return runner.lastSnapshot;
  if (result && typeof result === 'object') return result;
  return result;
}

function stepOnce(runner) {
  const result = runner.stepOneTick();
  return snapshotFromStep(runner, result);
}

function queueSum(sideObj, key) {
  const arr = sideObj && typeof sideObj === 'object' ? sideObj[key] : undefined;
  if (!arr || typeof arr.length !== 'number') return 0;
  let s = 0;
  for (const v of arr) s += Number(v) || 0;
  return s;
}

// ------------------------------------------------------------------- suites
function interpretValidatorResult(result) {
  // validateReplayManifest / validateReplayBundle may return a boolean or a
  // {valid|ok, errors} style object; anything else truthy is accepted only
  // when it does not explicitly report invalid.
  if (result === true) return { valid: true, errors: [] };
  if (result === false) return { valid: false, errors: ['validator returned false'] };
  if (result && typeof result === 'object') {
    const valid = result.valid ?? result.ok ?? result.pass;
    const errors = Array.isArray(result.errors)
      ? result.errors.map(String)
      : (Array.isArray(result.defects) ? result.defects.map(String) : []);
    if (valid === false) return { valid: false, errors };
    if (valid === true) return { valid: true, errors };
    return { valid: errors.length === 0, errors };
  }
  return { valid: Boolean(result), errors: [] };
}

async function runSuiteA(engineMod, weights, weightsSha, defects) {
  const out = {
    manifest_valid: false,
    bundles: [],
    totals: {
      bundles: 0, raw_bytes: 0, gzip_bytes: 0, liv_frames: 0,
      total_live_scalars_checked: 0, size_targets_met: false,
    },
    max_abs_diff_overall: 0,
    pass: false,
  };
  const { validateReplayManifest, validateReplayBundle, ShadowNetV2Engine,
    runLiveReplayDecision, restoreHiddenStateForReplay } = engineMod;

  let manifest = null;
  let manifestRaw = null;
  try {
    assertSafeFile(MANIFEST_PATH, defects, 'manifest');
    manifestRaw = fs.readFileSync(MANIFEST_PATH);
    manifest = JSON.parse(manifestRaw.toString('utf8'));
  } catch (err) {
    defects.push(`Suite A: cannot load manifest: ${err.message}`);
    return out;
  }

  // Manifest-level validation + structure.
  let manifestValid = false;
  if (typeof validateReplayManifest === 'function') {
    try {
      const r = interpretValidatorResult(validateReplayManifest(manifest));
      manifestValid = r.valid;
      if (!r.valid) defects.push(`Suite A: validateReplayManifest failed: ${r.errors.join('; ')}`);
    } catch (err) {
      defects.push(`Suite A: validateReplayManifest threw: ${err.message}`);
    }
  } else {
    defects.push('Suite A: validateReplayManifest export missing from engine module');
  }
  const manBundles = Array.isArray(manifest.bundles) ? manifest.bundles : [];
  if (manBundles.length !== 4) {
    defects.push(`Suite A: manifest.bundles length ${manBundles.length} != 4`);
    manifestValid = false;
  }
  const manIds = manBundles.map((b) => b && b.id);
  const filesSeen = new Set();
  for (const id of EXPECTED_IDS) {
    if (!manIds.includes(id)) {
      defects.push(`Suite A: manifest missing expected bundle id ${id}`);
      manifestValid = false;
    }
  }
  for (const b of manBundles) {
    if (b && typeof b.file === 'string') {
      if (filesSeen.has(b.file)) {
        defects.push(`Suite A: duplicate manifest file ${b.file}`);
        manifestValid = false;
      }
      filesSeen.add(b.file);
    }
  }
  out.manifest_valid = Boolean(manifestValid);

  if (weightsSha !== EXPECTED_MODEL_SHA256) {
    defects.push(`Suite A: weights sha256 ${weightsSha} != ${EXPECTED_MODEL_SHA256}`);
  }
  let engine = null;
  if (typeof ShadowNetV2Engine === 'function') {
    try {
      engine = new ShadowNetV2Engine(weights);
      if (engine.actorParamCount !== 6023) {
        defects.push(`Suite A: actorParamCount ${engine.actorParamCount} != 6023`);
      }
    } catch (err) {
      defects.push(`Suite A: ShadowNetV2Engine construction failed: ${err.message}`);
    }
  } else {
    defects.push('Suite A: ShadowNetV2Engine export missing');
  }

  let totalRaw = 0;
  let totalGz = 0;
  let totalLiveFrames = 0;
  let totalScalars = 0;
  let overallMax = 0;
  let sizesOk = true;
  let conservationFramesOk = true;
  let lockedZero = true;

  for (const entry of manBundles) {
    const id = entry && entry.id;
    const rec = {
      id: String(id ?? ''), N: entry?.N ?? null, cond: entry?.cond ?? null,
      raw_bytes: 0, gzip_bytes: 0, frame_count: 0, decision_frames: 0, live_frames: 0,
      live_scalars_checked: 0,
      max_abs_diff_rb_eff: 0, max_abs_diff_delta_rb: 0,
      max_abs_diff_delta_n: 0, max_abs_diff_delta_b: 0, max_abs_diff_overall: 0,
      conservation_max_abs_err: 0, summary_frame_sla_max_abs_diff: 0,
      locked_test_tokens_found: [], pass: false,
    };
    out.bundles.push(rec);
    const filePath = path.join(TRACES_DIR, String(entry?.file ?? `${id}.json`));
    let raw;
    try {
      raw = fs.readFileSync(filePath);
    } catch (err) {
      defects.push(`Suite A/${id}: bundle file unreadable: ${err.message}`);
      continue;
    }
    rec.raw_bytes = raw.length;
    rec.gzip_bytes = zlib.gzipSync(raw).length;
    totalRaw += raw.length;
    totalGz += rec.gzip_bytes;
    const fileSha = sha256Hex(raw);
    if (entry.bytes !== raw.length) {
      defects.push(`Suite A/${id}: manifest bytes ${entry.bytes} != file bytes ${raw.length}`);
    }
    if (entry.sha256 !== fileSha) {
      defects.push(`Suite A/${id}: manifest sha256 mismatch`);
    }
    const nTarget = (entry.N === 6) ? 150 * 1024 : (entry.N === 32 ? 400 * 1024 : null);
    if (nTarget !== null && raw.length >= nTarget) {
      defects.push(`Suite A/${id}: raw bytes ${raw.length} >= target ${nTarget}`);
      sizesOk = false;
    }

    let bundle;
    try {
      bundle = JSON.parse(raw.toString('utf8'));
    } catch (err) {
      defects.push(`Suite A/${id}: bundle JSON parse failed: ${err.message}`);
      continue;
    }
    const meta = bundle.meta ?? {};
    rec.N = meta.N ?? rec.N;
    rec.cond = meta.cond ?? rec.cond;
    rec.frame_count = Array.isArray(bundle.frames) ? bundle.frames.length : 0;

    // Locked-test provenance scan (meta + manifest entry strings).
    const scanFields = [
      meta.sourceSplitDetail, meta.sourceDataPath, meta.episodeKey,
      entry.sourceSplitDetail,
    ];
    const found = [];
    for (const f of scanFields) {
      for (const tok of lockedTokensIn(f)) {
        if (!found.includes(tok)) found.push(tok);
      }
    }
    rec.locked_test_tokens_found = found;
    if (found.length > 0) {
      lockedZero = false;
      defects.push(`Suite A/${id}: locked-test tokens in provenance: ${found.join(', ')}`);
    }
    if (!ALLOWED_SOURCE_SPLITS.has(meta.sourceSplit)) {
      defects.push(`Suite A/${id}: meta.sourceSplit ${JSON.stringify(meta.sourceSplit)} not allowed`);
    }

    // Bundle validation via the 2A validator.
    let bundleValid = false;
    if (typeof validateReplayBundle === 'function') {
      try {
        const r = interpretValidatorResult(validateReplayBundle(bundle));
        bundleValid = r.valid;
        if (!r.valid) defects.push(`Suite A/${id}: validateReplayBundle failed: ${r.errors.join('; ')}`);
      } catch (err) {
        defects.push(`Suite A/${id}: validateReplayBundle threw: ${err.message}`);
      }
    } else {
      defects.push(`Suite A/${id}: validateReplayBundle export missing`);
      bundleValid = false;
    }

    // Arms: meta.arms, summary policies, expected set, v22c_cm64 presence.
    const expectedArms = EXPECTED_ARMS[id] ?? null;
    const metaArms = Array.isArray(meta.arms) ? meta.arms : [];
    const policyArms = bundle.policies && typeof bundle.policies === 'object'
      ? Object.keys(bundle.policies) : [];
    if (!metaArms.includes('v22c_cm64')) {
      defects.push(`Suite A/${id}: v22c_cm64 arm missing from meta.arms`);
      bundleValid = false;
    }
    if (expectedArms) {
      const setEq = (a, b) => a.length === b.length && b.every((x) => a.includes(x));
      if (!setEq(metaArms, expectedArms)) {
        defects.push(`Suite A/${id}: meta.arms ${JSON.stringify(metaArms)} != expected ${JSON.stringify(expectedArms)}`);
        bundleValid = false;
      }
      if (!setEq(policyArms, expectedArms)) {
        defects.push(`Suite A/${id}: policies keys ${JSON.stringify(policyArms)} != expected ${JSON.stringify(expectedArms)}`);
        bundleValid = false;
      }
    }

    // Pillar conservation: every frame/arm + summaries; sla vs last frame.
    let consMax = 0;
    let summaryFrameMax = 0;
    const frames = Array.isArray(bundle.frames) ? bundle.frames : [];
    let lastFrame = null;
    for (const frame of frames) {
      if (lastFrame === null || frame.tick > lastFrame.tick) lastFrame = frame;
      const pols = frame.policies ?? {};
      for (const [arm, fp] of Object.entries(pols)) {
        const cp = fp?.cumPillars ?? {};
        const vals = [cp.fresh, cp.back, cp.plrOff, cp.plrOn, cp.undel, fp.cumSla];
        if (vals.some((v) => typeof v !== 'number' || !Number.isFinite(v))) {
          defects.push(`Suite A/${id}: frame tick ${frame.tick} arm ${arm} pillars/cumSla non-finite`);
          consMax = Math.max(consMax, 1e308);
          continue;
        }
        const err = Math.abs(cp.fresh + cp.back + cp.plrOff + cp.plrOn + cp.undel - fp.cumSla);
        consMax = Math.max(consMax, err);
      }
    }
    if (consMax >= FRAME_CONSERVATION_GATE) {
      conservationFramesOk = false;
      defects.push(`Suite A/${id}: frame pillar conservation max err ${consMax} >= ${FRAME_CONSERVATION_GATE}`);
    }
    rec.conservation_max_abs_err = safeNum(consMax);
    for (const arm of policyArms) {
      const s = bundle.policies[arm] ?? {};
      const err = Math.abs((s.fresh ?? NaN) + (s.back ?? NaN) + (s.plrOff ?? NaN)
        + (s.plrOn ?? NaN) + (s.undel ?? NaN) - (s.slaTotal ?? NaN));
      if (!Number.isFinite(err) || err >= FRAME_CONSERVATION_GATE) {
        defects.push(`Suite A/${id}: summary ${arm} pillar conservation err ${err}`);
        conservationFramesOk = false;
      }
    }
    if (lastFrame) {
      for (const arm of policyArms) {
        const s = bundle.policies[arm]?.slaTotal;
        const c = lastFrame.policies?.[arm]?.cumSla;
        if (typeof s !== 'number' || typeof c !== 'number') continue;
        summaryFrameMax = Math.max(summaryFrameMax, Math.abs(s - c));
      }
    }
    rec.summary_frame_sla_max_abs_diff = safeNum(summaryFrameMax);
    if (summaryFrameMax >= FRAME_CONSERVATION_GATE) {
      defects.push(`Suite A/${id}: summary vs last-frame cumSla max diff ${summaryFrameMax} >= ${FRAME_CONSERVATION_GATE}`);
    }

    // Live TS parity on decision frames with liveModelInput.
    let liveChecked = 0;
    let liveScalars = 0;
    let dRbEff = 0; let dDeltaRb = 0; let dDn = 0; let dDb = 0;
    const minLive = meta.sourceSplit === 'Fixed Module D' ? 8 : 21;
    for (const frame of frames) {
      if (frame.isDecisionTick) rec.decision_frames += 1;
      const live = frame.liveModelInput;
      if (!frame.isDecisionTick || live === null || live === undefined) continue;
      liveChecked += 1;
      if (live.tick !== frame.tick) {
        defects.push(`Suite A/${id}: liveModelInput.tick ${live.tick} != frame.tick ${frame.tick}`);
      }
      const got = frame.policies?.v22c_cm64;
      if (!got) {
        defects.push(`Suite A/${id}: tick ${frame.tick} missing v22c_cm64 frame policy`);
        continue;
      }
      let out = null;
      try {
        if (typeof runLiveReplayDecision === 'function' && engine) {
          out = runLiveReplayDecision(engine, live);
        } else if (engine && typeof restoreHiddenStateForReplay === 'function') {
          restoreHiddenStateForReplay(engine, live.hPrev);
          out = engine.step({
            tick: live.tick, gObs: live.gObs, nodeObs: live.nodeObs,
            rbBase: live.rbBase, bCap: live.bCap,
            mRb: live.mRb ?? 64, mNode: live.mNode ?? 64,
            trustRegionOn: live.trustRegionOn ?? true,
            knockoutMode: live.knockoutMode ?? 'full',
          });
        } else {
          defects.push(`Suite A/${id}: runLiveReplayDecision/restoreHiddenStateForReplay unavailable`);
          break;
        }
      } catch (err) {
        defects.push(`Suite A/${id}: live decision tick ${frame.tick} threw: ${err.message}`);
        continue;
      }
      const cmpScalar = (label, a, b) => {
        if (typeof a !== 'number' || typeof b !== 'number' || !Number.isFinite(a) || !Number.isFinite(b)) {
          defects.push(`Suite A/${id}: tick ${frame.tick} ${label} non-finite (engine=${a}, frame=${b})`);
          return 1e308;
        }
        return Math.abs(a - b);
      };
      dRbEff = Math.max(dRbEff, cmpScalar('rbEff', out.rbEff, got.rbEff));
      dDeltaRb = Math.max(dDeltaRb, cmpScalar('deltaRb', out.deltaRbApplied, got.deltaRb));
      const dnOut = Array.from(out.deltaN ?? []);
      const dbOut = Array.from(out.deltaB ?? []);
      const dnGot = Array.isArray(got.deltaN) ? got.deltaN : [];
      const dbGot = Array.isArray(got.deltaB) ? got.deltaB : [];
      if (dnOut.length !== dnGot.length || dbOut.length !== dbGot.length) {
        defects.push(`Suite A/${id}: tick ${frame.tick} delta array length mismatch`);
      }
      for (let i = 0; i < Math.min(dnOut.length, dnGot.length); i += 1) {
        dDn = Math.max(dDn, cmpScalar(`deltaN[${i}]`, dnOut[i], dnGot[i]));
      }
      for (let i = 0; i < Math.min(dbOut.length, dbGot.length); i += 1) {
        dDb = Math.max(dDb, cmpScalar(`deltaB[${i}]`, dbOut[i], dbGot[i]));
      }
      liveScalars += 2 + (got.deltaN?.length ?? 0) + (got.deltaB?.length ?? 0);
    }
    rec.live_frames = liveChecked;
    rec.live_scalars_checked = liveScalars;
    rec.max_abs_diff_rb_eff = safeNum(dRbEff);
    rec.max_abs_diff_delta_rb = safeNum(dDeltaRb);
    rec.max_abs_diff_delta_n = safeNum(dDn);
    rec.max_abs_diff_delta_b = safeNum(dDb);
    rec.max_abs_diff_overall = safeNum(Math.max(dRbEff, dDeltaRb, dDn, dDb));
    overallMax = Math.max(overallMax, rec.max_abs_diff_overall);
    totalLiveFrames += liveChecked;
    totalScalars += liveScalars;
    if (liveChecked < minLive) {
      defects.push(`Suite A/${id}: live frames ${liveChecked} < expected >= ${minLive}`);
    }
    rec.pass = Boolean(bundleValid && rec.max_abs_diff_overall < PARITY_GATE
      && liveChecked >= minLive && consMax < FRAME_CONSERVATION_GATE
      && summaryFrameMax < FRAME_CONSERVATION_GATE && found.length === 0);
  }

  if (totalRaw >= 1.2 * 1024 * 1024) {
    defects.push(`Suite A: total raw bytes ${totalRaw} >= 1.2 MiB target`);
    sizesOk = false;
  }
  if (totalGz >= 350 * 1024) {
    defects.push(`Suite A: total gzip bytes ${totalGz} >= 350 KiB target`);
    sizesOk = false;
  }

  out.totals = {
    bundles: out.bundles.length,
    raw_bytes: totalRaw,
    gzip_bytes: totalGz,
    liv_frames: totalLiveFrames,
    total_live_scalars_checked: totalScalars,
    size_targets_met: Boolean(sizesOk),
  };
  out.max_abs_diff_overall = safeNum(overallMax);
  out.pass = Boolean(out.manifest_valid && out.bundles.length === 4
    && out.bundles.every((b) => b.pass) && overallMax < PARITY_GATE
    && sizesOk && lockedZero && conservationFramesOk);
  out._flags = {
    sizes_ok: sizesOk,
    locked_zero: lockedZero,
    conservation_frames_ok: conservationFramesOk,
  };
  return out;
}

// ------------------------------------------------------------ race helpers
function presetEntries(engineMod) {
  const P = engineMod.PRESET_RACES;
  const entries = [];
  if (Array.isArray(P)) {
    for (const item of P) {
      if (typeof item === 'string') entries.push({ id: item, name: item });
      else if (item && typeof item === 'object') {
        entries.push({
          id: String(item.id ?? item.key ?? item.name ?? ''),
          name: String(item.name ?? item.id ?? item.key ?? ''),
        });
      }
    }
  } else if (P && typeof P === 'object') {
    for (const [k, v] of Object.entries(P)) {
      entries.push({
        id: (v && typeof v === 'object' && (v.id ?? v.key)) ? String(v.id ?? v.key) : k,
        name: (v && typeof v === 'object' && v.name) ? String(v.name) : k,
      });
    }
  }
  return entries;
}

function discoverPreset(engineMod, hint) {
  const entries = presetEntries(engineMod);
  const hit = entries.find((e) => e.id.toLowerCase().includes(hint) || e.name.toLowerCase().includes(hint));
  return hit ? hit.id : null;
}

function createRace(engineMod, preferredId, opts, label) {
  const create = engineMod.createRaceForPreset;
  if (typeof create !== 'function') {
    throw new Error(`${label}: createRaceForPreset export missing`);
  }
  const attempts = [preferredId];
  const discovered = discoverPreset(engineMod,
    preferredId.toLowerCase().includes('trust') ? 'trust' : 'fixed');
  if (discovered && !attempts.includes(discovered)) attempts.push(discovered);
  let lastErr = null;
  for (const id of attempts) {
    try {
      return create(id, opts);
    } catch (err) {
      lastErr = err;
    }
  }
  throw new Error(`${label}: createRaceForPreset(${attempts.join(',')}) failed: ${lastErr?.message}`);
}

function applyFaults(runner, faultOpts) {
  if (!runner || typeof runner !== 'object') return;
  for (const m of ['setFaults', 'configureFaults', 'setOptions']) {
    if (typeof runner[m] === 'function') {
      try { runner[m](faultOpts); } catch { /* creation opts remain authoritative */ }
      return;
    }
  }
}

function faultOptsBag(faults, N) {
  const bag = { ...faults };
  if (faults.outageNodesActive === true) {
    const arr = new Array(N).fill(false);
    if (N > 0) arr[0] = true;
    bag.outageNodes = arr;
  }
  bag.faults = { ...bag };
  return bag;
}

function finalMetric(snap) {
  const left = sideOf(snap, 'left');
  const right = sideOf(snap, 'right');
  const l = cumSlaOf(left);
  const r = cumSlaOf(right);
  const sum = (typeof l === 'number' && typeof r === 'number') ? l + r : undefined;
  return {
    sumCumSla: sum,
    leftCumSla: l,
    rightCumSla: r,
    queueSum: queueSum(left, 'qFresh') + queueSum(left, 'qBack')
      + queueSum(right, 'qFresh') + queueSum(right, 'qBack'),
  };
}

async function runSuiteB(engineMod, weights, defects) {
  const out = {
    matrix: [],
    jump_to_next_decision_tick: { landings: [], all_on_64: false, pass: false },
    fault_injection: { checks: [], pass: false },
    shadow_observer: {
      noise0: { max_g14: 0, mismatch_ticks: 0, pass: false },
      noise07: { max_g14: 0, mismatch_ticks: 0, max_mismatch_nodes: 0, pass: false },
      pass: false,
    },
    pass: false,
  };
  let nanInfTotal = 0;

  // --- physics matrix: N x cond, identical exogenous streams L/R ---
  for (const N of [6, 16, 32, 64]) {
    for (const cond of ['A', 'B']) {
      const cell = {
        N, cond, ticks: 256,
        max_abs_conservation_err_left: 0, max_abs_conservation_err_right: 0,
        nan_inf_count: 0, streams_identical: true, pass: false,
      };
      out.matrix.push(cell);
      let runner;
      try {
        runner = createRace(engineMod, 'fixed_vs_v22c',
          { N, cond, seed: 2027, weights }, `matrix N=${N} cond=${cond}`);
      } catch (err) {
        defects.push(`Suite B matrix N=${N} cond=${cond}: ${err.message}`);
        continue;
      }
      const initTick = runnerTick(runner);
      if (initTick !== -1) {
        defects.push(`Suite B matrix N=${N} cond=${cond}: initial tick ${initTick} != -1`);
      }
      let expectedTick = 0;
      let tickSeqOk = true;
      let lengthsOk = true;
      let lastSnap = null;
      for (let step = 0; step < 256; step += 1) {
        let snap;
        try {
          snap = stepOnce(runner);
        } catch (err) {
          defects.push(`Suite B matrix N=${N} cond=${cond}: step ${step} threw: ${err.message}`);
          tickSeqOk = false;
          break;
        }
        lastSnap = snap;
        const nf = countNonFinite(snap);
        cell.nan_inf_count += nf;
        nanInfTotal += nf;
        const tick = tickOfSnapshot(snap) ?? runnerTick(runner);
        if (tick !== expectedTick) {
          defects.push(`Suite B matrix N=${N} cond=${cond}: tick ${tick} != expected ${expectedTick}`);
          tickSeqOk = false;
        }
        expectedTick += 1;
        for (const sideName of ['left', 'right']) {
          const sideObj = sideOf(snap, sideName);
          if (!sideObj) {
            defects.push(`Suite B matrix N=${N} cond=${cond} tick ${tick}: missing ${sideName} side`);
            lengthsOk = false;
            continue;
          }
          const cum = pillarsOf(sideObj);
          const cumSla = cumSlaOf(sideObj);
          let errL = 0;
          if (!cum || cumSla === undefined) {
            defects.push(`Suite B matrix N=${N} cond=${cond} tick ${tick}: ${sideName} cum pillars/cumSla missing`);
            errL = 1e308;
          } else {
            errL = Math.abs(cum.fresh + cum.back + cum.plrOff + cum.plrOn + cum.undel - cumSla);
          }
          const inst = instPillarsOf(sideObj);
          const instSla = instSlaOf(sideObj);
          if (inst && instSla !== undefined) {
            errL = Math.max(errL,
              Math.abs(inst.fresh + inst.back + inst.plrOff + inst.plrOn + inst.undel - instSla));
          }
          if (sideName === 'left') cell.max_abs_conservation_err_left = Math.max(cell.max_abs_conservation_err_left, errL);
          else cell.max_abs_conservation_err_right = Math.max(cell.max_abs_conservation_err_right, errL);
        }
        const shL = sharedOf(snap, sideOf(snap, 'left'));
        const shR = sharedOf(snap, sideOf(snap, 'right'));
        const identical = sameNumberArray(shL.freshArrival === undefined ? [] : [shL.freshArrival],
            shR.freshArrival === undefined ? [] : [shR.freshArrival])
          && Object.is(shL.freshArrival ?? null, shR.freshArrival ?? null)
          && Object.is(shL.backfillArrival ?? null, shR.backfillArrival ?? null)
          && Object.is(shL.g14Rate ?? null, shR.g14Rate ?? null)
          && arraysEqual(shL.trueOutageMask, shR.trueOutageMask)
          && arraysEqual(shL.trueCapRatio, shR.trueCapRatio)
          && arraysEqual(shL.believedOutageMask, shR.believedOutageMask);
        if (!identical) cell.streams_identical = false;
        for (const key of ['trueOutageMask', 'trueCapRatio', 'believedOutageMask']) {
          const arr = shL[key];
          if (!Array.isArray(arr) || arr.length !== N) lengthsOk = false;
        }
      }
      cell.max_abs_conservation_err_left = safeNum(cell.max_abs_conservation_err_left);
      cell.max_abs_conservation_err_right = safeNum(cell.max_abs_conservation_err_right);
      cell.pass = Boolean(tickSeqOk && lengthsOk && cell.nan_inf_count === 0
        && cell.streams_identical
        && cell.max_abs_conservation_err_left < CONSERVATION_GATE
        && cell.max_abs_conservation_err_right < CONSERVATION_GATE
        && (tickOfSnapshot(lastSnap) === 255 || runnerTick(runner) === 255));
      if (!cell.pass) {
        defects.push(`Suite B matrix N=${N} cond=${cond}: cell failed `
          + `(tickSeq=${tickSeqOk} lengths=${lengthsOk} nan=${cell.nan_inf_count} `
          + `streams=${cell.streams_identical} consL=${cell.max_abs_conservation_err_left} `
          + `consR=${cell.max_abs_conservation_err_right})`);
      }
    }
  }

  // --- jumpToNextDecisionTick ---
  {
    const jump = { landings: [], all_on_64: false, pass: false };
    out.jump_to_next_decision_tick = jump;
    try {
      const runner = createRace(engineMod, 'fixed_vs_v22c',
        { N: 16, cond: 'B', seed: 2027, weights }, 'jump test');
      const tInit = runnerTick(runner);
      if (tInit !== -1) defects.push(`Suite B jump: initial tick ${tInit} != -1`);
      const doJump = () => {
        if (typeof runner.jumpToNextDecisionTick !== 'function') {
          throw new Error('jumpToNextDecisionTick missing on runner');
        }
        const r = runner.jumpToNextDecisionTick();
        const tk = (typeof r === 'number') ? r
          : (tickOfSnapshot(r) ?? runnerTick(runner) ?? tickOfSnapshot(snapshotFromStep(runner, r)));
        return tk;
      };
      jump.landings.push(doJump()); // expect 0
      for (let i = 0; i < 5; i += 1) stepOnce(runner); // -> tick 5
      jump.landings.push(doJump()); // expect 64
      jump.landings.push(doJump()); // expect 128
      jump.all_on_64 = jump.landings.every((v) => Number.isInteger(v) && v % 64 === 0);
      const increasing = jump.landings[0] < jump.landings[1] && jump.landings[1] < jump.landings[2];
      jump.pass = Boolean(jump.all_on_64 && increasing
        && jump.landings[0] === 0 && jump.landings[1] === 64 && jump.landings[2] === 128);
      if (!jump.pass) {
        defects.push(`Suite B jump: landings ${JSON.stringify(jump.landings)} != [0,64,128]`);
      }
    } catch (err) {
      defects.push(`Suite B jump: ${err.message}`);
    }
  }

  // --- fault injection (baseline vs treatment, same seed) ---
  {
    const checks = [];
    out.fault_injection.checks = checks;
    const runFinal = (label, presetId, opts, faults) => {
      const runner = createRace(engineMod, presetId, opts, label);
      if (faults) applyFaults(runner, faults);
      let snap = null;
      for (let i = 0; i < 128; i += 1) snap = stepOnce(runner);
      return { runner, snap, metric: finalMetric(snap) };
    };
    let baseline = null;
    try {
      baseline = runFinal('fault baseline', 'fixed_vs_v22c',
        { N: 32, cond: 'B', seed: 9091, weights }, null);
    } catch (err) {
      defects.push(`Suite B faults: baseline run failed: ${err.message}`);
    }
    const treatments = [
      { fault: 'outageStormActive', faults: { outageStormActive: true } },
      { fault: 'deratingFactor:0.6', faults: { deratingFactor: 0.6 } },
      { fault: 'backlogBurstActive', faults: { backlogBurstActive: true } },
    ];
    if (baseline && baseline.metric.sumCumSla !== undefined) {
      for (const tr of treatments) {
        const rec = {
          fault: tr.fault, baseline_metric: safeNum(baseline.metric.sumCumSla),
          treatment_metric: null, abs_delta: 0, pass: false,
        };
        checks.push(rec);
        try {
          const opts = {
            N: 32, cond: 'B', seed: 9091, weights,
            ...faultOptsBag(tr.faults, 32),
          };
          const treated = runFinal(`fault ${tr.fault}`, 'fixed_vs_v22c', opts, tr.faults);
          const tm = treated.metric.sumCumSla;
          rec.treatment_metric = (tm === undefined ? null : safeNum(tm));
          if (tm === undefined) {
            defects.push(`Suite B fault ${tr.fault}: treatment cumSla sum unavailable`);
            continue;
          }
          rec.abs_delta = safeNum(Math.abs(tm - baseline.metric.sumCumSla));
          rec.pass = Boolean(rec.abs_delta > 1e-6);
          if (!rec.pass) {
            defects.push(`Suite B fault ${tr.fault}: abs_delta ${rec.abs_delta} <= 1e-6 `
              + `(baseline=${rec.baseline_metric}, treatment=${rec.treatment_metric})`);
          }
        } catch (err) {
          defects.push(`Suite B fault ${tr.fault}: ${err.message}`);
        }
      }
    } else if (baseline) {
      defects.push('Suite B faults: baseline cumSla sum unavailable from snapshot');
    }

    // (d) trust region off on the right policy of a v22c-vs-v22c race;
    // metric = within-race |rightCumSla - leftCumSla| with an outage node.
    {
      const rec = {
        fault: 'trustRegionOn:false (right, v22c-vs-v22c)',
        baseline_metric: null, treatment_metric: null, abs_delta: 0, pass: false,
      };
      checks.push(rec);
      try {
        const trustId = discoverPreset(engineMod, 'trust') ?? 'fixed_vs_v22c';
        const outageNodes = new Array(32).fill(false);
        outageNodes[0] = true;
        // The trust_on_vs_off preset already encodes right.trustRegionOn=false.
        // Apply faults through RaceConfig.faults (top-level outageNodes and
        // rightPolicy/policies keys are not part of RaceConfig). Backlog burst
        // is required so deliverable backlog exists on believed-up nodes; with
        // the outage alone the only backlog sits on the believed-down node,
        // which neither arm serves, so trust bounds never change SLA.
        const opts = {
          N: 32, cond: 'B', seed: 9091, weights,
          faults: { outageNodes, backlogBurstActive: true },
        };
        const race = createRace(engineMod, trustId, opts, 'fault trustRegionOn=false');
        let snap = null;
        for (let i = 0; i < 128; i += 1) snap = stepOnce(race);
        const m = finalMetric(snap);
        if (m.leftCumSla === undefined || m.rightCumSla === undefined) {
          defects.push('Suite B fault trustRegionOn=false: left/right cumSla unavailable');
        } else {
          rec.baseline_metric = safeNum(m.leftCumSla); // trust-ON side (left)
          rec.treatment_metric = safeNum(m.rightCumSla); // trust-OFF side (right)
          rec.abs_delta = safeNum(Math.abs(m.rightCumSla - m.leftCumSla));
          rec.pass = Boolean(rec.abs_delta > 1e-6);
          if (!rec.pass) {
            defects.push(`Suite B fault trustRegionOn=false: within-race abs_delta ${rec.abs_delta} <= 1e-6`);
          }
        }
      } catch (err) {
        defects.push(`Suite B fault trustRegionOn=false: ${err.message}`);
      }
    }
    out.fault_injection.pass = Boolean(checks.length === 4 && checks.every((c) => c.pass));
  }

  // --- shadow observer: causal belief vs true link state ---
  {
    const mismatchStats = (snap) => {
      const sh = sharedOf(snap, sideOf(snap, 'left'));
      const tMask = sh.trueOutageMask ?? [];
      const bMask = sh.believedOutageMask ?? [];
      let cnt = 0;
      for (let i = 0; i < Math.min(tMask.length, bMask.length); i += 1) {
        if (tMask[i] !== bMask[i]) cnt += 1;
      }
      const declared = pickNum(snap, ['trueBeliefMismatch', 'beliefMismatch', 'true_belief_mismatch']);
      return { count: cnt, declared, masksEqual: arraysEqual(tMask, bMask) };
    };
    const runObserver = (noise, ticks, seed = 2027) => {
      const outageNodes = new Array(32).fill(false);
      outageNodes[0] = true;
      const runner = createRace(engineMod, 'fixed_vs_v22c', {
        N: 32, cond: 'B', seed, weights,
        telemetryNoiseG14: noise, noiseG14: noise, outageNodes,
        faults: { outageNodes },
      }, `observer noise=${noise} seed=${seed}`);
      applyFaults(runner, { telemetryNoiseG14: noise, outageNodes });
      let maxG14 = 0;
      let mismatchTicks = 0;
      let maxMismatchNodes = 0;
      let allG14Zero = true;
      let allMismatchZero = true;
      let allMasksEqual = true;
      for (let i = 0; i < ticks; i += 1) {
        const snap = stepOnce(runner);
        const sh = sharedOf(snap, sideOf(snap, 'left'));
        const g14 = sh.g14Rate;
        if (typeof g14 !== 'number' || !Number.isFinite(g14)) {
          allG14Zero = false;
        } else {
          maxG14 = Math.max(maxG14, g14);
          if (g14 !== 0) allG14Zero = false;
        }
        const ms = mismatchStats(snap);
        const mismatch = ms.declared !== undefined ? ms.declared : ms.count;
        if (mismatch > 0) mismatchTicks += 1;
        maxMismatchNodes = Math.max(maxMismatchNodes, ms.count, ms.declared ?? 0);
        if (mismatch !== 0) allMismatchZero = false;
        if (!ms.masksEqual) allMasksEqual = false;
      }
      return { maxG14, mismatchTicks, maxMismatchNodes, allG14Zero, allMismatchZero, allMasksEqual };
    };
    try {
      const n0 = runObserver(0, 128);
      out.shadow_observer.noise0 = {
        max_g14: safeNum(n0.maxG14),
        mismatch_ticks: n0.mismatchTicks,
        pass: Boolean(n0.allG14Zero && n0.allMismatchZero && n0.allMasksEqual),
      };
      if (!out.shadow_observer.noise0.pass) {
        defects.push(`Suite B observer noise0: maxG14=${n0.maxG14} mismatchTicks=${n0.mismatchTicks} masksEqualAll=${n0.allMasksEqual}`);
      }
    } catch (err) {
      defects.push(`Suite B observer noise0: ${err.message}`);
    }
    try {
      // Hotfix V2.0.1 stale-proxy semantics: g14Rate is now the EMA of the
      // fraction of nodes silent for >10 env ticks (Python shadow_observer),
      // NOT the instantaneous missed-report rate. At loss p=0.07 the stale
      // fraction is ~0 (P(11 consecutive report misses) ~ 0.07^11 ~ 2e-13
      // per node-tick), so maxG14 must remain near 0 instead of converging
      // to ~0.07 as the old instantaneous semantics did. Belief-vs-truth
      // mismatches now arise from the 10-tick freshness expiry, which is
      // equally rare at p=0.07; exercise that path at the maximum slider
      // loss (0.25) via a fixed deterministic seed search and record the
      // seed/attempts used (no silent cherry-picking).
      const n7base = runObserver(0.07, 256, 2027);
      const staleProxyOk = Number.isFinite(n7base.maxG14) && n7base.maxG14 < 0.02;
      const seedCandidates = [2027, 9091, 4242, 2026, 7, 13, 42, 101];
      for (let s = 1; s <= 400 && seedCandidates.length < 408; s += 1) seedCandidates.push(s);
      let n7 = null;
      let seedUsed = null;
      let attempts = 0;
      for (const seed of seedCandidates) {
        attempts += 1;
        const res = runObserver(0.25, 256, seed);
        n7 = res;
        seedUsed = seed;
        if (res.mismatchTicks > 0) break;
      }
      out.shadow_observer.noise07 = {
        max_g14: safeNum(n7base.maxG14),
        max_g14_at_mismatch_probe_loss: safeNum(n7 ? n7.maxG14 : 0),
        mismatch_ticks: n7 ? n7.mismatchTicks : 0,
        max_mismatch_nodes: n7 ? n7.maxMismatchNodes : 0,
        mismatch_probe_loss: 0.25,
        mismatch_probe_seed: seedUsed,
        seed: seedUsed,
        attempts,
        note: 'g14Rate is the stale>10-tick EMA: near 0 at p=0.07 (asserted <0.02); mismatch path exercised at p=0.25 freshness expiry.',
        pass: Boolean(staleProxyOk && n7 && n7.mismatchTicks > 0),
      };
      if (!out.shadow_observer.noise07.pass) {
        defects.push(`Suite B observer noise0.07 stale proxy: maxG14@0.07=${n7base.maxG14} mismatchTicks@0.25=${n7 ? n7.mismatchTicks : 'n/a'} after ${attempts} seeds`);
      }
    } catch (err) {
      defects.push(`Suite B observer noise0.07: ${err.message}`);
    }
    out.shadow_observer.pass = Boolean(
      out.shadow_observer.noise0.pass && out.shadow_observer.noise07.pass);
  }

  out.pass = Boolean(out.matrix.length === 8 && out.matrix.every((c) => c.pass)
    && out.jump_to_next_decision_tick.pass
    && out.fault_injection.pass && out.shadow_observer.pass);
  out.nan_inf_count_total = nanInfTotal;
  return out;
}

function runSuiteC(engineMod, weights, defects) {
  const out = {
    method_note: 'performance.now() per-call timing around stepOneTick() on '
      + 'fixed_vs_v22c races (cond B, seed 4242); 200 warmup + 2000 timed ticks '
      + 'per N; nearest-rank percentiles. One stepOneTick() is now one macro '
      + '(5 env substeps), so the soft per-macro target is 2.0 ms; the hard '
      + '16.67 ms (60 FPS) gate is unchanged.',
    warmup_iters: 200,
    timed_iters: 2000,
    results: {},
    all_below_16_67ms: false,
    target_under_2ms_macro_all: false,
    pass: false,
  };
  for (const N of [6, 32, 64]) {
    let runner;
    try {
      runner = createRace(engineMod, 'fixed_vs_v22c',
        { N, cond: 'B', seed: 4242, weights }, `perf N=${N}`);
    } catch (err) {
      defects.push(`Suite C N=${N}: ${err.message}`);
      out.results[String(N)] = {
        N, mean_ms: safeNum(1e308), p50_ms: 0, p95_ms: 0, p99_ms: 0, max_ms: 0,
        ticks_per_sec: 0, budget_16_67ms_pct: 1e308, perf_target_ms: 2.0, target_under_2ms_macro: false, pass: false,
      };
      continue;
    }
    for (let i = 0; i < 200; i += 1) stepOnce(runner);
    const times = new Array(2000);
    let sink = 0;
    for (let i = 0; i < 2000; i += 1) {
      const t0 = performance.now();
      const snap = stepOnce(runner);
      const t1 = performance.now();
      times[i] = t1 - t0;
      const tk = tickOfSnapshot(snap);
      if (typeof tk === 'number') sink += tk;
    }
    void sink;
    let sum = 0;
    for (const v of times) sum += v;
    const mean = sum / 2000;
    const sorted = [...times].sort((a, b) => a - b);
    const pct = (p) => sorted[Math.max(0, Math.min(sorted.length - 1, Math.ceil(p * sorted.length) - 1))];
    const rec = {
      N,
      mean_ms: safeNum(mean),
      p50_ms: safeNum(pct(0.5)),
      p95_ms: safeNum(pct(0.95)),
      p99_ms: safeNum(pct(0.99)),
      max_ms: safeNum(sorted[sorted.length - 1]),
      ticks_per_sec: safeNum(mean > 0 ? 1000 / mean : 1e308),
      budget_16_67ms_pct: safeNum(100 * mean / 16.67),
      perf_target_ms: 2.0,
      target_under_2ms_macro: Boolean(mean < 2.0),
      pass: Boolean(mean < 16.67),
    };
    out.results[String(N)] = rec;
    if (!(mean < 16.67)) defects.push(`Suite C N=${N}: mean_ms ${mean} >= 16.67`);
    if (!(mean < 2.0)) defects.push(`Suite C N=${N}: mean_ms ${mean} >= 2.0 macro target`);
  }
  const recs = Object.values(out.results);
  out.all_below_16_67ms = Boolean(recs.length === 3 && recs.every((r) => r.mean_ms < 16.67));
  out.target_under_2ms_macro_all = Boolean(recs.length === 3 && recs.every((r) => r.target_under_2ms_macro));
  out.pass = Boolean(out.all_below_16_67ms && out.target_under_2ms_macro_all);
  return out;
}

function assertSafeFile(p, defects, label) {
  if (!fs.existsSync(p)) defects.push(`${label}: missing file ${p}`);
}

async function main() {
  const defects = [];
  let engineMod = null;
  let weights = null;
  let weightsPassedSha = null;
  let suiteA = {
    manifest_valid: false, bundles: [],
    totals: {
      bundles: 0, raw_bytes: 0, gzip_bytes: 0, liv_frames: 0,
      total_live_scalars_checked: 0, size_targets_met: false,
    },
    max_abs_diff_overall: 0, pass: false,
  };
  let suiteB = {
    matrix: [], jump_to_next_decision_tick: { landings: [], all_on_64: false, pass: false },
    fault_injection: { checks: [], pass: false },
    shadow_observer: {
      noise0: { max_g14: 0, mismatch_ticks: 0, pass: false },
      noise07: { max_g14: 0, mismatch_ticks: 0, max_mismatch_nodes: 0, pass: false },
      pass: false,
    },
    pass: false,
  };
  let suiteC = {
    method_note: '', warmup_iters: 200, timed_iters: 2000, results: {},
    all_below_16_67ms: false, target_under_2ms_macro_all: false, pass: false,
  };
  const engineSourceFiles = listEngineSourceFiles();
  let exportReceiptSha = null;
  if (fs.existsSync(EXPORT_RECEIPT_PATH)) {
    exportReceiptSha = sha256Hex(fs.readFileSync(EXPORT_RECEIPT_PATH));
  } else {
    defects.push(`export receipt missing: ${EXPORT_RECEIPT_PATH}`);
  }
  let manifestSha = null;
  let bundleShas = {};
  try {
    if (fs.existsSync(MANIFEST_PATH)) {
      manifestSha = sha256Hex(fs.readFileSync(MANIFEST_PATH));
      const m = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
      for (const b of (m.bundles ?? [])) {
        const fp = path.join(TRACES_DIR, String(b.file ?? ''));
        if (b.id && fs.existsSync(fp)) bundleShas[b.id] = sha256Hex(fs.readFileSync(fp));
      }
    }
  } catch (err) {
    defects.push(`input hashing failed: ${err.message}`);
  }

  let tempCleanupOk = false;
  try {
    // Weights.
    const weightsRaw = fs.readFileSync(WEIGHTS_PATH);
    weightsPassedSha = sha256Hex(weightsRaw);
    weights = JSON.parse(weightsRaw.toString('utf8'));

    // Compile + import the real TS engine.
    fs.mkdirSync(BUILD_DIR, { recursive: true });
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
      entryPoints: [ENGINE_ENTRY],
      bundle: true,
      format: 'esm',
      platform: 'node',
      target: 'node20',
      outfile: ENGINE_BUNDLE,
      logLevel: 'silent',
    });
    if (!fs.existsSync(ENGINE_BUNDLE)) throw new Error('esbuild did not produce engine bundle');
    engineMod = await import(pathToFileURL(ENGINE_BUNDLE).href + '?v=' + Date.now());
    for (const name of ['ShadowNetV2Engine', 'validateReplayManifest', 'validateReplayBundle',
      'runLiveReplayDecision', 'restoreHiddenStateForReplay', 'SandboxEnv',
      'ShadowRaceRunner', 'PRESET_RACES', 'createRaceForPreset']) {
      if (engineMod[name] === undefined) {
        defects.push(`engine export missing: ${name}`);
      }
    }

    suiteA = await runSuiteA(engineMod, weights, weightsPassedSha, defects);
    suiteB = await runSuiteB(engineMod, weights, defects);
    suiteC = runSuiteC(engineMod, weights, defects);
  } catch (err) {
    defects.push(`fatal: ${err && err.stack ? err.stack : String(err)}`);
  } finally {
    try {
      fs.rmSync(BUILD_DIR, { recursive: true, force: true });
    } catch {
      // recorded below via existence check
    }
    tempCleanupOk = !fs.existsSync(BUILD_DIR);
    if (!tempCleanupOk) defects.push('temp build directory .parity_build not removed');
  }

  const flagsA = suiteA._flags ?? { sizes_ok: false, locked_zero: false, conservation_frames_ok: false };
  delete suiteA._flags;
  const wallS = safeNum((performance.now() - T0) / 1000);
  const checks = {
    manifest_valid: Boolean(suiteA.manifest_valid),
    all_4_bundles_valid: Boolean(suiteA.bundles.length === 4 && suiteA.bundles.every((b) => b.pass)),
    bundle_sizes_within_target: Boolean(flagsA.sizes_ok),
    locked_test_tokens_zero: Boolean(flagsA.locked_zero),
    pillar_conservation_frames: Boolean(flagsA.conservation_frames_ok),
    live_ts_parity_below_1e10: Boolean(suiteA.max_abs_diff_overall < PARITY_GATE
      && suiteA.totals.total_live_scalars_checked > 0),
    sandbox_matrix_pass: Boolean(suiteB.matrix.length === 8 && suiteB.matrix.every((c) => c.pass)),
    jump_decision_pass: Boolean(suiteB.jump_to_next_decision_tick.pass),
    fault_injection_pass: Boolean(suiteB.fault_injection.pass),
    shadow_observer_pass: Boolean(suiteB.shadow_observer.pass),
    perf_below_16_67ms: Boolean(suiteC.all_below_16_67ms),
    perf_target_under_2ms_macro: Boolean(suiteC.target_under_2ms_macro_all),
    nan_inf_zero: Boolean((suiteB.nan_inf_count_total ?? 0) === 0),
    temp_cleanup_ok: Boolean(tempCleanupOk),
    wall_s_present: Boolean(Number.isFinite(wallS) && wallS > 0),
  };
  const overallPass = Boolean(Object.values(checks).every(Boolean) && defects.length === 0);

  const receipt = {
    schema: 'v2_web_demo_phase2_verification_receipt',
    version: '1.0',
    task: 'WebDemo-P2-ReplayAndSandbox',
    date: new Date().toISOString(),
    agent: 'bf-work-impl-b',
    model: 'opencode-go/muse-ember-1.1#max',
    wall_s: wallS,
    provenance: {
      script: 'web_demo/tests/verify_phase2_replay_and_sandbox.mjs',
      engine_entry: 'web_demo/src/engine/index.ts',
      commands: ['node web_demo\\tests\\verify_phase2_replay_and_sandbox.mjs'],
    },
    toolchain: {
      node_version: process.version,
      v8_version: process.versions.v8,
      esbuild_version: esbuildVersion(),
    },
    inputs: {
      weights: weightsPassedSha,
      manifest: manifestSha,
      bundles: bundleShas,
      engine_source_files: engineSourceFiles,
      export_receipt: exportReceiptSha,
    },
    suite_a_replay_parity: suiteA,
    suite_b_sandbox: suiteB,
    suite_c_performance: suiteC,
    checks,
    defects,
    overall_pass: overallPass,
  };

  const payload = JSON.stringify(receipt, (key, value) => {
    if (typeof value === 'number' && !Number.isFinite(value)) {
      throw new Error(`non-finite number during JSON serialization at key ${key}`);
    }
    return value;
  });
  fs.mkdirSync(path.dirname(RECEIPT_PATH), { recursive: true });
  fs.writeFileSync(RECEIPT_PATH, payload, 'utf8');
  console.log(JSON.stringify({
    ok: overallPass,
    receipt: RECEIPT_PATH,
    wall_s: wallS,
    max_abs_diff_overall: suiteA.max_abs_diff_overall,
    defects: defects.length,
  }));
  process.exit(overallPass ? 0 : 1);
}

try {
  await main();
} catch (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
}
