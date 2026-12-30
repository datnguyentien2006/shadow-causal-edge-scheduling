#!/usr/bin/env node
// verify_phase4_walkthrough_i18n.mjs — Phase-4 WebDemo walkthrough/i18n verifier.
//
// Checks (all evidence from disk / compiled modules):
//   i18n: en/vi key parity, non-empty values, real Vietnamese diacritics,
//     and coverage of every dynamic controller/bundle domain string.
//   walkthrough: 4 steps, zones, translation keys, replay bundle bindings
//     (frame counts, key-moment frame/tick agreement, arm validity),
//     sandbox step-4 preset, and prev/next/getByNumber navigation helpers.
//     Sandbox preset #3 must be untouched.
//   a11y_polish: static checks for the paper drawer dialog semantics,
//     reduced-motion handling in CSS + canvas, global keyboard shortcuts
//     in App, EN/VI + tour + paper controls in TopBar, no duplicate
//     keyboard listener in PlaybackBar, and a locked-token scan of src/**
//     reimplementing the Phase-3 rules.
//   dist_bundle: production assets exist, relative paths, JS/CSS raw+gzip
//     budgets, model/trace hashes match public/, no external CDN, and
//     package.json carries no new dependencies.
//   paper_facts: the honest paper numbers must be present in web_demo/src/**
//     (drawer/dictionary copy) with their D-19 provenance tags, the false
//     consulted-once / bare-0µs / untagged-0.665 claims must be absent, and
//     the Ghent delta must be phrased without the locked-split token.
//   frozen_files: the 12 truly-frozen core/model/trace files must match the
//     restored Phase-4 audit snapshot; sandboxEnv.ts is tracked separately
//     as authorized_sandbox_v202 and never gated on its historical hash.
//
// Compiles translations + walkthrough steps + engine + the pure controller
// helpers with esbuild into web_demo/.parity_build/, imports the bundle,
// always removes the build directory, and writes
// web_demo/reports/phase4_verification_receipt.json.
// Exit 0 iff overall PASS (zero defects).

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';
import { fileURLToPath, pathToFileURL } from 'node:url';

const T0 = performance.now();
const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const webDemoRoot = path.resolve(scriptDir, '..');

const BUILD_DIR = path.join(webDemoRoot, '.parity_build');
const ENTRY_PATH = path.join(BUILD_DIR, 'entry_p4.ts');
const BUNDLE_PATH = path.join(BUILD_DIR, 'bundle_p4.mjs');
const RECEIPT_PATH = path.join(webDemoRoot, 'reports', 'phase4_verification_receipt.json');
const SRC_DIR = path.join(webDemoRoot, 'src');
const DIST_DIR = path.join(webDemoRoot, 'dist');
const TRACES_DIR = path.join(webDemoRoot, 'public', 'traces');
const MANIFEST_PATH = path.join(TRACES_DIR, 'manifest.json');
const MODEL_PUBLIC = path.join(webDemoRoot, 'public', 'models', 'v22c_pilot_best.json');
const AUDIT_PATH = path.join(webDemoRoot, 'reports', 'phase4_w1_ux_audit.json');

const EXPECTED_MODEL_SHA256 =
  '55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a';
const TRACE_FILES = [
  'manifest.json',
  'replay_01_condA_outage_rescue.json',
  'replay_02_condB_safe_trust_region.json',
  'replay_03_condB_cadence_m64_vs_m1.json',
  'replay_04_moduleD_4phase_shift.json',
];
const ENGINE_FILES = [
  'types.ts', 'rpq.ts', 'shadowNetV2.ts', 'replayTypes.ts',
  'sandboxEnv.ts', 'shadowRace.ts', 'index.ts',
];
const MODIFIED_UI_FILES = [
  'src/index.css',
  'src/main.tsx',
  'src/App.tsx',
  'src/components/TopBar.tsx',
  'src/components/ArbitrationStage.tsx',
  'src/components/BrainInspector.tsx',
  'src/components/PolicyRacePanel.tsx',
  'src/components/TelemetryStrip.tsx',
  'src/components/PlaybackBar.tsx',
  'src/hooks/useSimulationController.ts',
];
const IMPL_A_FILES = [
  'src/i18n/translations.ts',
  'src/i18n/LocaleContext.tsx',
  'src/walkthrough/walkthroughSteps.ts',
  'src/components/WalkthroughBanner.tsx',
  'src/components/PaperInfoDrawer.tsx',
];
const FORBIDDEN_SUBSTRINGS = [
  'crossnode', 'ghent_unseen', 'iot_sensor_test', 'test_n32', 'n64', 'n100',
];
// Truly-frozen 12 in the restored abbd1dc audit snapshot (repo-relative).
// sandboxEnv.ts is the 13th historical entry, tracked separately below as
// authorized_sandbox_v202 — never compared to its historical hash.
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
const JS_RAW_BUDGET = 500 * 1024;
const JS_GZIP_BUDGET = 160 * 1024;
const CSS_RAW_BUDGET = 60 * 1024;
const CSS_GZIP_BUDGET = 15 * 1024;
const VALID_ZONES = ['stage', 'brain', 'race', 'telemetry'];
const PHASE_LABELS = [
  'Nominal',
  'Outage active',
  'P1 · Calm',
  'P2 · Localized overload',
  'P3 · Buffer crisis',
  'P4 · Recovery',
  'Awaiting first tick',
];
const EXPECTED_STEP_BINDINGS = [
  {
    number: 1,
    bundleId: 'replay_01_condA_outage_rescue',
    leftArm: 'fixed_c2',
    rightArm: 'v22c_cm64',
    keyMomentTick: 2,
    keyMomentFrameIndex: 1,
    frames: 24,
  },
  {
    number: 2,
    bundleId: 'replay_02_condB_safe_trust_region',
    leftArm: 'v22c_trust_off',
    rightArm: 'v22c_cm64',
    keyMomentTick: 64,
    keyMomentFrameIndex: 2,
    frames: 24,
  },
  {
    number: 3,
    bundleId: 'replay_03_condB_cadence_m64_vs_m1',
    leftArm: 'v22c_m1',
    rightArm: 'v22c_cm64',
    // Frame 4 (tick 192) is the first frame where rb_eff AND cumSla both
    // visibly diverge between M=64 and M=1 (frame 2/tick 64 is identical).
    keyMomentTick: 192,
    keyMomentFrameIndex: 4,
    frames: 24,
  },
  { number: 4, presetId: 'large_n_extrapolation' },
];

function sha256Hex(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function toPosix(p) {
  return p.split(path.sep).join('/');
}

function fileInfo(rel) {
  const full = path.join(webDemoRoot, rel);
  if (!fs.existsSync(full)) {
    return { path: rel, sha256: null, bytes: null, missing: true };
  }
  const buf = fs.readFileSync(full);
  return { path: rel, sha256: sha256Hex(buf), bytes: buf.length, missing: false };
}

function readText(rel) {
  const full = path.join(webDemoRoot, rel);
  if (!fs.existsSync(full)) return '';
  return fs.readFileSync(full, 'utf8');
}

function walkFiles(dir, out = []) {
  if (!fs.existsSync(dir)) return out;
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, ent.name);
    if (ent.isDirectory()) walkFiles(full, out);
    else if (ent.isFile()) out.push(full);
  }
  return out;
}

function scanLockedTokens() {
  const hits = [];
  const excluded = [];
  const files = walkFiles(SRC_DIR);
  for (const full of files) {
    let text = '';
    try {
      text = fs.readFileSync(full, 'utf8');
    } catch {
      continue;
    }
    const rel = toPosix(path.relative(webDemoRoot, full));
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
        excluded.push({ file: rel, token: 'word:test', kind: 'regex_method_call', context });
      } else if (/stress\s+test/i.test(windowText)) {
        excluded.push({ file: rel, token: 'word:test', kind: 'required_badge_copy', context });
      } else if (/locked-test/i.test(windowText)) {
        // Required D-19 provenance tag only ("440-slot (Paper locked-test
        // aggregate)"); recorded transparently, never silently skipped.
        excluded.push({ file: rel, token: 'word:test', kind: 'required_locked_test_tag_copy', context });
      } else {
        hits.push({ file: rel, token: 'word:test', context });
      }
    }
  }
  return { filesScanned: files.length, hits, excluded, pass: hits.length === 0 };
}

function getDicts(mod) {
  const i18n = (mod && mod.i18n) || {};
  const candidates = [
    i18n,
    i18n.translations,
    i18n.TRANSLATIONS,
    i18n.dictionaries,
    i18n.default,
    (mod && mod.translations) || {},
    mod || {},
  ];
  for (const cand of candidates) {
    if (cand && cand.en && cand.vi && typeof cand.en === 'object' && typeof cand.vi === 'object') {
      return { en: cand.en, vi: cand.vi };
    }
  }
  return { en: null, vi: null };
}

function stepNumberOf(step, index) {
  const raw = step ? (step.number ?? step.n ?? step.stepNumber) : undefined;
  const n = typeof raw === 'number' ? raw : Number.parseInt(String(raw ?? ''), 10);
  return Number.isFinite(n) ? n : index + 1;
}

function normalizeStepNumber(value) {
  if (value === null || value === undefined) return null;
  if (typeof value === 'number') return value;
  if (typeof value === 'object') {
    const raw = value.number ?? value.n ?? value.stepNumber;
    const n = typeof raw === 'number' ? raw : Number.parseInt(String(raw ?? ''), 10);
    return Number.isFinite(n) ? n : null;
  }
  return null;
}

function runI18nChecks(mod, manifest, defects) {
  const result = {
    key_count_en: 0,
    key_count_vi: 0,
    missing_in_vi: [],
    extra_in_vi: [],
    empty_en: [],
    empty_vi: [],
    keys_equal: false,
    diacritics_vi_count: 0,
    domain_coverage_checked: 0,
    domain_coverage_missing: [],
    pass: false,
  };
  const { en, vi } = getDicts(mod);
  if (!en || !vi) {
    defects.push('i18n: could not locate en/vi dictionaries in compiled translations module');
    return result;
  }
  const enKeys = Object.keys(en);
  const viKeys = Object.keys(vi);
  result.key_count_en = enKeys.length;
  result.key_count_vi = viKeys.length;
  const enSet = new Set(enKeys);
  const viSet = new Set(viKeys);
  result.missing_in_vi = enKeys.filter((k) => !viSet.has(k));
  result.extra_in_vi = viKeys.filter((k) => !enSet.has(k));
  result.empty_en = enKeys.filter((k) => typeof en[k] !== 'string' || en[k].trim() === '');
  result.empty_vi = viKeys.filter((k) => typeof vi[k] !== 'string' || vi[k].trim() === '');
  result.keys_equal =
    result.missing_in_vi.length === 0 &&
    result.extra_in_vi.length === 0 &&
    result.empty_en.length === 0 &&
    result.empty_vi.length === 0;
  if (!result.keys_equal) {
    defects.push(
      `i18n: key parity failed (missing_in_vi=${result.missing_in_vi.length} extra_in_vi=${result.extra_in_vi.length} empty_en=${result.empty_en.length} empty_vi=${result.empty_vi.length})`,
    );
  }
  if (enKeys.length < 80) {
    defects.push(`i18n: key count ${enKeys.length} below required minimum 80`);
  }
  const diacriticRe =
    /[àáâãèéêìíòóôõùúăđĩũơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]/i;
  result.diacritics_vi_count = viKeys.filter(
    (k) => typeof vi[k] === 'string' && diacriticRe.test(vi[k]),
  ).length;
  if (result.diacritics_vi_count < 60) {
    defects.push(
      `i18n: only ${result.diacritics_vi_count} Vietnamese values carry diacritics (need >= 60)`,
    );
  }

  const domainStrings = [];
  const presets = Array.isArray(mod.SANDBOX_PRESETS) ? mod.SANDBOX_PRESETS : [];
  if (presets.length !== 4) {
    defects.push(`i18n domain coverage: expected 4 sandbox presets, found ${presets.length}`);
  }
  for (const preset of presets) {
    if (preset.label) domainStrings.push(preset.label);
    if (preset.blurb) domainStrings.push(preset.blurb);
  }
  const meta = mod.REPLAY_SCENARIO_META || {};
  const metaIds = Object.keys(meta);
  if (metaIds.length !== 4) {
    defects.push(`i18n domain coverage: expected 4 replay scenario metas, found ${metaIds.length}`);
  }
  for (const id of metaIds) {
    if (meta[id].badge) domainStrings.push(meta[id].badge);
    if (meta[id].honestNote) domainStrings.push(meta[id].honestNote);
  }
  const armIds = ['fixed_c2', 'rpq', 'v22c_cm64', 'v22c_trust_off', 'v22c_m1'];
  for (const arm of armIds) {
    const label =
      typeof mod.replayArmLabel === 'function'
        ? mod.replayArmLabel(arm)
        : {
            fixed_c2: 'Fixed-C2',
            rpq: 'RPQ',
            v22c_cm64: 'V2.2c (M=64)',
            v22c_trust_off: 'V2.2c Trust-OFF',
            v22c_m1: 'V2.2c (M=1)',
          }[arm];
    if (label) domainStrings.push(label);
  }
  if (manifest && Array.isArray(manifest.bundles)) {
    for (const entry of manifest.bundles) {
      if (entry.title) domainStrings.push(entry.title);
      for (const moment of entry.highlights || []) {
        if (moment.label) domainStrings.push(moment.label);
        if (moment.note) domainStrings.push(moment.note);
      }
    }
  }
  domainStrings.push(...PHASE_LABELS);

  const missing = [];
  for (const str of domainStrings) {
    if (
      !Object.prototype.hasOwnProperty.call(vi, str) ||
      typeof vi[str] !== 'string' ||
      vi[str].trim() === ''
    ) {
      missing.push(str);
    }
  }
  result.domain_coverage_checked = domainStrings.length;
  result.domain_coverage_missing = missing;
  if (missing.length > 0) {
    defects.push(
      `i18n domain coverage: ${missing.length}/${domainStrings.length} dynamic strings missing from vi dictionary`,
    );
  }
  result.pass =
    result.keys_equal &&
    enKeys.length >= 80 &&
    result.diacritics_vi_count >= 60 &&
    missing.length === 0;
  return result;
}

function runWalkthroughChecks(mod, manifest, defects) {
  const result = {
    step_count: 0,
    steps: [],
    navigation: { pass: false, details: {} },
    preset3_unchanged: false,
    pass: false,
  };
  const walk = (mod && mod.walk) || {};
  const steps = Array.isArray(walk.WALKTHROUGH_STEPS) ? walk.WALKTHROUGH_STEPS : [];
  result.step_count = steps.length;
  const { en, vi } = getDicts(mod);
  const manifestById = new Map();
  if (manifest && Array.isArray(manifest.bundles)) {
    for (const entry of manifest.bundles) manifestById.set(entry.id, entry);
  }
  const keyFields = ['titleKey', 'bodyKey', 'takeawayKey', 'metricKey', 'tryItKey', 'honestNoteKey'];

  steps.forEach((step, index) => {
    const number = stepNumberOf(step, index);
    const expected = EXPECTED_STEP_BINDINGS[index] || null;
    const bundleId = step.bundleId ?? step.replayId ?? step.bundle ?? null;
    const leftArm = step.leftArm ?? step.left ?? step.leftArmId ?? null;
    const rightArm = step.rightArm ?? step.right ?? step.rightArmId ?? null;
    const keyMomentTick = step.keyMomentTick ?? step.tick ?? null;
    const keyMomentFrameIndex = step.keyMomentFrameIndex ?? step.frameIndex ?? null;
    const presetId = step.presetId ?? step.sandboxPresetId ?? null;
    const info = {
      number,
      spotlightZone: step.spotlightZone ?? null,
      secondaryZones: Array.isArray(step.secondaryZones) ? [...step.secondaryZones] : [],
      bundleId,
      leftArm,
      rightArm,
      keyMomentTick,
      keyMomentFrameIndex,
      presetId,
      translation_keys: {},
      frames: null,
      frame_tick_at_key_index: null,
      bindings_match_expected: false,
      pass: false,
    };

    if (number !== index + 1) {
      defects.push(`walkthrough: step at index ${index} has number ${number}, expected ${index + 1}`);
    }
    if (!VALID_ZONES.includes(info.spotlightZone)) {
      defects.push(`walkthrough step ${number}: invalid spotlightZone ${String(info.spotlightZone)}`);
    }
    for (const zone of info.secondaryZones) {
      if (!VALID_ZONES.includes(zone)) {
        defects.push(`walkthrough step ${number}: invalid secondary zone ${String(zone)}`);
      }
    }
    let keysOk = en !== null && vi !== null;
    for (const field of keyFields) {
      const value = step[field];
      if (value === undefined || value === null) {
        info.translation_keys[field] = null;
        continue;
      }
      const inEn = en !== null && Object.prototype.hasOwnProperty.call(en, value) && String(en[value]).trim() !== '';
      const inVi = vi !== null && Object.prototype.hasOwnProperty.call(vi, value) && String(vi[value]).trim() !== '';
      info.translation_keys[field] = { key: value, en: inEn, vi: inVi };
      if (!inEn || !inVi) {
        keysOk = false;
        defects.push(`walkthrough step ${number}: translation key for ${field} missing in ${!inEn ? 'en' : 'vi'}`);
      }
    }
    for (const requiredField of ['titleKey', 'bodyKey', 'takeawayKey', 'metricKey']) {
      if (step[requiredField] === undefined || step[requiredField] === null) {
        keysOk = false;
        defects.push(`walkthrough step ${number}: required field ${requiredField} absent`);
      }
    }

    let bindingOk = expected !== null;
    if (expected && number >= 1 && number <= 3) {
      if (bundleId !== expected.bundleId) {
        bindingOk = false;
        defects.push(`walkthrough step ${number}: bundleId ${String(bundleId)} != ${expected.bundleId}`);
      }
      if (leftArm !== expected.leftArm || rightArm !== expected.rightArm) {
        bindingOk = false;
        defects.push(
          `walkthrough step ${number}: arms ${String(leftArm)}/${String(rightArm)} != ${expected.leftArm}/${expected.rightArm}`,
        );
      }
      if (keyMomentTick !== expected.keyMomentTick || keyMomentFrameIndex !== expected.keyMomentFrameIndex) {
        bindingOk = false;
        defects.push(
          `walkthrough step ${number}: key moment tick/index ${String(keyMomentTick)}/${String(keyMomentFrameIndex)} != ${expected.keyMomentTick}/${expected.keyMomentFrameIndex}`,
        );
      }
      const entry = manifestById.get(bundleId);
      const file = entry && entry.file ? entry.file : `${bundleId}.json`;
      const bundlePath = path.join(TRACES_DIR, file);
      if (!fs.existsSync(bundlePath)) {
        bindingOk = false;
        defects.push(`walkthrough step ${number}: bundle file missing on disk (${file})`);
      } else {
        try {
          const bundle = JSON.parse(fs.readFileSync(bundlePath, 'utf8'));
          const frames = Array.isArray(bundle.frames) ? bundle.frames : [];
          info.frames = frames.length;
          if (frames.length !== expected.frames) {
            bindingOk = false;
            defects.push(`walkthrough step ${number}: bundle frames ${frames.length} != ${expected.frames}`);
          }
          const idx = keyMomentFrameIndex;
          if (typeof idx !== 'number' || idx < 0 || idx >= frames.length) {
            bindingOk = false;
            defects.push(`walkthrough step ${number}: keyMomentFrameIndex ${String(idx)} out of bounds`);
          } else {
            info.frame_tick_at_key_index = frames[idx].tick;
            if (frames[idx].tick !== keyMomentTick) {
              bindingOk = false;
              defects.push(
                `walkthrough step ${number}: frames[${idx}].tick ${frames[idx].tick} != keyMomentTick ${keyMomentTick}`,
              );
            }
          }
          const arms = bundle.meta && Array.isArray(bundle.meta.arms) ? bundle.meta.arms : [];
          if (!arms.includes(leftArm) || !arms.includes(rightArm)) {
            bindingOk = false;
            defects.push(`walkthrough step ${number}: arms not present in bundle meta.arms [${arms.join(', ')}]`);
          }
        } catch (err) {
          bindingOk = false;
          defects.push(`walkthrough step ${number}: bundle load failed: ${err.message}`);
        }
      }
    } else if (expected && number === 4) {
      if (presetId !== expected.presetId) {
        bindingOk = false;
        defects.push(`walkthrough step 4: presetId ${String(presetId)} != ${expected.presetId}`);
      }
      const presets = Array.isArray(mod.SANDBOX_PRESETS) ? mod.SANDBOX_PRESETS : [];
      const preset = presets.find((p) => p.id === expected.presetId);
      if (!preset) {
        bindingOk = false;
        defects.push('walkthrough step 4: sandbox preset not found in controller presets');
      } else if (preset.N !== 64 || preset.cond !== 'B') {
        bindingOk = false;
        defects.push(`walkthrough step 4: preset must be the large-scale Cond B preset (N=64)`);
      }
    }
    info.bindings_match_expected = bindingOk;
    info.pass = keysOk && bindingOk;
    result.steps.push(info);
  });

  if (steps.length !== 4) {
    defects.push(`walkthrough: expected 4 steps, found ${steps.length}`);
  }

  const navChecks = [];
  const navDetail = {};
  const expectNav = (label, actual, expectedValue) => {
    const got = normalizeStepNumber(actual);
    navDetail[label] = got;
    navChecks.push(got === expectedValue);
    if (got !== expectedValue) {
      defects.push(`walkthrough navigation: ${label} returned ${JSON.stringify(got)}, expected ${expectedValue}`);
    }
  };
  if (typeof walk.nextWalkthroughStep !== 'function') {
    defects.push('walkthrough navigation: nextWalkthroughStep helper missing');
    navChecks.push(false);
  } else {
    expectNav('next(1)', walk.nextWalkthroughStep(1), 2);
    expectNav('next(2)', walk.nextWalkthroughStep(2), 3);
    expectNav('next(3)', walk.nextWalkthroughStep(3), 4);
    expectNav('next(4)', walk.nextWalkthroughStep(4), null);
    expectNav('next(0)', walk.nextWalkthroughStep(0), null);
  }
  if (typeof walk.prevWalkthroughStep !== 'function') {
    defects.push('walkthrough navigation: prevWalkthroughStep helper missing');
    navChecks.push(false);
  } else {
    expectNav('prev(1)', walk.prevWalkthroughStep(1), null);
    expectNav('prev(2)', walk.prevWalkthroughStep(2), 1);
    expectNav('prev(3)', walk.prevWalkthroughStep(3), 2);
    expectNav('prev(4)', walk.prevWalkthroughStep(4), 3);
  }
  if (typeof walk.getWalkthroughStepByNumber !== 'function') {
    defects.push('walkthrough navigation: getWalkthroughStepByNumber helper missing');
    navChecks.push(false);
  } else {
    for (let n = 1; n <= 4; n += 1) {
      const got = normalizeStepNumber(walk.getWalkthroughStepByNumber(n));
      navDetail[`getByNumber(${n})`] = got;
      navChecks.push(got === n);
      if (got !== n) defects.push(`walkthrough navigation: getByNumber(${n}) returned ${JSON.stringify(got)}`);
    }
    const missing = walk.getWalkthroughStepByNumber(99);
    navDetail['getByNumber(99)'] = normalizeStepNumber(missing);
    navChecks.push(missing === null || missing === undefined);
    if (missing !== null && missing !== undefined) {
      defects.push('walkthrough navigation: getByNumber(99) must return null');
    }
  }
  result.navigation.details = navDetail;
  result.navigation.pass = navChecks.length > 0 && navChecks.every(Boolean);

  const presets = Array.isArray(mod.SANDBOX_PRESETS) ? mod.SANDBOX_PRESETS : [];
  const preset3 = presets.find((p) => p.id === 'cadence_m64_vs_m1');
  result.preset3_unchanged = Boolean(
    preset3 &&
      preset3.N === 32 &&
      preset3.cond === 'B' &&
      preset3.baseRho === 0.84 &&
      preset3.telemetryNoiseG14 === 0.07 &&
      preset3.seed === 42 &&
      preset3.left &&
      preset3.left.policy === 'v22c_m1' &&
      preset3.right &&
      preset3.right.policy === 'v22c_cm64',
  );
  if (!result.preset3_unchanged) {
    defects.push('walkthrough: sandbox preset #3 (cadence) constants changed vs the frozen Phase-3 definition');
  }

  result.pass =
    steps.length === 4 &&
    result.steps.every((s) => s.pass) &&
    result.navigation.pass &&
    result.preset3_unchanged;
  return result;
}

function runStaticChecks(defects) {
  const drawerText = readText('src/components/PaperInfoDrawer.tsx');
  const stageText = readText('src/components/ArbitrationStage.tsx');
  const cssText = readText('src/index.css');
  const appText = readText('src/App.tsx');
  const topBarText = readText('src/components/TopBar.tsx');
  const playbackText = readText('src/components/PlaybackBar.tsx');
  const indexHtml = readText('index.html');
  const cdnRe = /<(?:script|link)\b[^>]*(?:src|href)\s*=\s*["']https?:\/\//i;

  const drawer = {
    exists: drawerText.length > 0,
    role_dialog: drawerText.includes('role="dialog"'),
    aria_modal: drawerText.includes('aria-modal'),
    escape_close: drawerText.includes('Escape'),
    backdrop_close: /(bg-black|backdrop)/i.test(drawerText) && drawerText.includes('onClick={onClose}'),
    focus_handling: /focus/i.test(drawerText),
  };
  const stage = {
    prefers_reduced_motion: stageText.includes('prefers-reduced-motion'),
    match_media: stageText.includes('matchMedia'),
    uses_locale: stageText.includes('useLocale'),
    localized_canvas: (stageText.match(/\.t\(/g) || []).length > 5 && stageText.includes('.td('),
    keyboard_outage_alternative:
      stageText.includes('focus-within:not-sr-only') || stageText.includes('sr-only'),
    // D-03 geometry: gate column, 45% ceiling and RPQ anchor diamond must all
    // use the same absolute share scale (0..1), never the old rbBase/0.45.
    gate_geometry_absolute_scale:
      stageText.includes('const backH = layout.colH * clamp(smoothRb, 0, 1);') &&
      stageText.includes('const ceilY = layout.colY + layout.colH * (1 - 0.45);') &&
      stageText.includes('const rpqY = layout.colY + layout.colH * (1 - clamp(snap.right.rbBase, 0, 1));') &&
      !stageText.includes('rbBase / 0.45'),
  };
  const css = {
    prefers_reduced_motion: cssText.includes('prefers-reduced-motion'),
    focus_visible: cssText.includes(':focus-visible'),
  };
  const appKeyboard = {
    space: appText.includes('Space'),
    arrow_right: appText.includes('ArrowRight'),
    digits_1_to_4: appText.includes('Digit([1-4])') || appText.includes('Numpad([1-4])'),
    key_g: appText.includes('KeyG'),
    key_l: appText.includes('KeyL'),
    key_t: appText.includes('KeyT'),
    key_i: appText.includes('KeyI'),
    escape: appText.includes('Escape'),
  };
  const appRender = {
    walkthrough_banner: appText.includes('WalkthroughBanner'),
    paper_drawer: appText.includes('PaperInfoDrawer'),
  };
  const topBar = {
    language_toggle:
      topBarText.includes('EN') &&
      topBarText.includes('VI') &&
      (topBarText.includes('setLocale') || topBarText.includes('toggleLocale')),
    guided_tour: topBarText.includes('Guided Tour'),
    paper_and_parity: topBarText.includes('Paper & Parity'),
  };
  const playbackNoDuplicate = !playbackText.includes('keydown');
  const noExternalCdnSource = !cdnRe.test(indexHtml);

  const groups = [
    ['PaperInfoDrawer', drawer],
    ['ArbitrationStage', stage],
    ['index.css', css],
    ['App keyboard shortcuts', appKeyboard],
    ['App render wiring', appRender],
    ['TopBar controls', topBar],
  ];
  for (const [name, group] of groups) {
    for (const [flag, ok] of Object.entries(group)) {
      if (!ok) defects.push(`a11y/static ${name}: ${flag} check failed`);
    }
  }
  if (!playbackNoDuplicate) {
    defects.push('a11y/static PlaybackBar: duplicate global keyboard listener still present');
  }
  if (!noExternalCdnSource) {
    defects.push('a11y/static index.html: external CDN script/link reference present');
  }

  const scan = scanLockedTokens();
  for (const hit of scan.hits) {
    defects.push(`locked-token scan: ${hit.file} contains ${hit.token}${hit.context ? ` (${hit.context})` : ''}`);
  }

  const pass =
    Object.values(drawer).every(Boolean) &&
    Object.values(stage).every(Boolean) &&
    Object.values(css).every(Boolean) &&
    Object.values(appKeyboard).every(Boolean) &&
    Object.values(appRender).every(Boolean) &&
    Object.values(topBar).every(Boolean) &&
    playbackNoDuplicate &&
    noExternalCdnSource &&
    scan.pass;

  return {
    paper_drawer: drawer,
    arbitration_stage: stage,
    index_css: css,
    app_keyboard: appKeyboard,
    app_render: appRender,
    topbar: topBar,
    playback_no_duplicate_listener: playbackNoDuplicate,
    no_external_cdn_source: noExternalCdnSource,
    locked_token_scan: {
      files_scanned: scan.filesScanned,
      hits: scan.hits,
      excluded_word_test: scan.excluded,
      pass: scan.pass,
    },
    pass,
  };
}

function runPaperFactsChecks(defects) {
  const files = walkFiles(SRC_DIR);
  const parts = [];
  for (const full of files) {
    try {
      parts.push(fs.readFileSync(full, 'utf8'));
    } catch {
      // unreadable file already surfaces through other checks
    }
  }
  const all = parts.join('\n');
  const groups = [
    ['cm64_36.3388', /36\.3388/],
    ['rpq_36.4398', /36\.4398/],
    ['fixed_37.8201', /37\.8201/],
    ['parity_py_ts_3.33e-16', /3\.33[0-9]*e-16/],
    ['live_parity_1.11e-16', /1\.11[0-9]*e-16/],
    ['params_6023', /6,023/],
    // D-19 provenance tags (strict): every headline number must carry its
    // source tag in src/** copy, in EN and in the VI dictionary values.
    ['latency_0.117_tagged_phase2', /0\.117\s*ms\s*\(Phase-2 benchmark\)/],
    ['paper_java_0.665_tagged', /0\.665\s*[µμ]s\/tick\s*\(Paper Java benchmark\)/],
    ['slots_440_tagged_locked_test', /440-slot\s*\(Paper locked-test aggregate\)/],
    ['ghent_tagged_unseen_split', /Ghent 4G unseen\s*\(Paper unseen-split aggregate\)/],
    ['sandbox_label_v202', /V1-Aligned 60-FPS Fluid Sandbox \(Live 6,023-param ShadowNet-V2\.2c\)/],
    ['sandbox_vs_replay_note', /Paper claims are proven in Exact Paper Replay mode and frozen paper receipts — not in this fluid sandbox/],
    // Hotfix D-11: the old amortized-microseconds claim was false (the actor
    // forwards every macro; only the executed offset/deltas are held).
    // Require the honest forward-every-macro wording in src instead.
    ['forward_every_macro_honesty', /forward(ed)? every macro/],
    ['static_frontier_-12.42', /[−-]12\.42/],
    ['ghent_delta_2.9916', /2\.9916/],
    ['replay04_cm64_58.27', /58\.27/],
    ['replay04_rpq_58.13', /58\.13/],
    ['replay04_fixed_55.72', /55\.72/],
    ['crossnode_delta_0.2897', /0\.2897/],
    ['large_scale_delta_0.1663', /0\.1663/],
    ['holm_8.08e-7', /8\.08\s*e\s*[−-]?\s*7/],
    ['sha_prefix_55c14de8', /55c14de8/],
  ];
  const found = {};
  for (const [name, re] of groups) {
    found[name] = re.test(all);
    if (!found[name]) defects.push(`paper facts: required number missing from src/** (${name})`);
  }
  let ghentNearDelta = false;
  const ghentRe = /Ghent/g;
  let m = null;
  while ((m = ghentRe.exec(all)) !== null) {
    const windowText = all.slice(Math.max(0, m.index - 200), m.index + 600);
    if (windowText.includes('2.9916')) {
      ghentNearDelta = true;
      break;
    }
  }
  if (!ghentNearDelta) {
    defects.push('paper facts: Ghent delta (+2.9916) not phrased near the word Ghent in src/**');
  }
  const noLockedGhentToken = !all.toLowerCase().includes('ghent_unseen');
  if (!noLockedGhentToken) {
    defects.push('paper facts: locked Ghent split token must not appear literally in src/**');
  }
  // Explicit negative scans for the false cadence/latency claims. The bare
  // zero-microseconds pattern excludes a leading digit/dot so the honest
  // tagged "0.665 µs/tick (Paper Java benchmark)" provenance is not a hit;
  // every 0.665 occurrence must carry exactly that tag within its phrase.
  const consultedOnceAbsent = !/consulted once/i.test(all);
  if (!consultedOnceAbsent) {
    defects.push('paper facts: false consulted-once cadence claim present in src/**');
  }
  const bareZeroMicroAbsent = !/(?<![0-9.])0\s*[µμ]s\b/.test(all);
  if (!bareZeroMicroAbsent) {
    defects.push('paper facts: false bare 0 µs latency claim present in src/**');
  }
  const untagged0665Contexts = [];
  {
    const re0665 = /0\.665/g;
    let mm = null;
    while ((mm = re0665.exec(all)) !== null) {
      const phrase = all.slice(mm.index, mm.index + 60);
      if (!/^0\.665\s*[µμ]s\/tick\s*\(Paper Java benchmark\)/.test(phrase)) {
        untagged0665Contexts.push(all.slice(Math.max(0, mm.index - 24), mm.index + 36).replace(/\s+/g, ' ').trim());
      }
    }
  }
  const untagged0665Absent = untagged0665Contexts.length === 0;
  if (!untagged0665Absent) {
    defects.push(`paper facts: untagged 0.665 claim(s) present in src/**: ${untagged0665Contexts.join(' | ')}`);
  }
  // D-19 tags must survive translation: the VI dictionary section itself
  // (not just the EN keys / call sites elsewhere in src/**) must carry them.
  const viTags = {
    latency_0117_tagged_phase2: false,
    paper_java_0665_tagged: false,
    slots_440_tagged_locked_test: false,
    ghent_tagged_unseen_split: false,
    sandbox_label_v202: false,
    sandbox_vs_replay_note: false,
  };
  try {
    const transText = fs.readFileSync(path.join(SRC_DIR, 'i18n', 'translations.ts'), 'utf8');
    const viStart = transText.indexOf('const vi');
    const viText = viStart >= 0 ? transText.slice(viStart) : '';
    viTags.latency_0117_tagged_phase2 = /0\.117\s*ms\s*\(Phase-2 benchmark\)/.test(viText);
    viTags.paper_java_0665_tagged = /0\.665\s*[µμ]s\/tick\s*\(Paper Java benchmark\)/.test(viText);
    viTags.slots_440_tagged_locked_test = /440-slot\s*\(Paper locked-test aggregate\)/.test(viText);
    viTags.ghent_tagged_unseen_split = /Ghent 4G unseen\s*\(Paper unseen-split aggregate\)/.test(viText);
    viTags.sandbox_label_v202 = /V1-Aligned 60-FPS Fluid Sandbox/.test(viText)
      && /6,023/.test(viText) && /ShadowNet-V2\.2c/.test(viText);
    viTags.sandbox_vs_replay_note = /Exact Paper Replay/.test(viText) && /frozen paper receipts/.test(viText);
    for (const [name, ok] of Object.entries(viTags)) {
      if (!ok) defects.push(`paper facts VI: required D-19 tag missing from VI dictionary (${name})`);
    }
  } catch (err) {
    defects.push(`paper facts VI: cannot read translations.ts: ${err.message}`);
  }
  const viTagsPass = Object.values(viTags).every(Boolean);
  return {
    found,
    ghent_word_near_delta: ghentNearDelta,
    no_locked_ghent_token: noLockedGhentToken,
    false_claims_absent: {
      consulted_once: consultedOnceAbsent,
      bare_zero_microseconds: bareZeroMicroAbsent,
      untagged_0_665: untagged0665Absent,
      untagged_0_665_contexts: untagged0665Contexts,
    },
    vi_tags: viTags,
    pass: Object.values(found).every(Boolean) && ghentNearDelta && noLockedGhentToken
      && consultedOnceAbsent && bareZeroMicroAbsent && untagged0665Absent && viTagsPass,
  };
}

function runFrozenChecks(defects) {
  const result = {
    checked: 0,
    mismatches: [],
    pass: false,
    snapshot_entries_including_sandbox: 0,
    authorized_sandbox_v202: null,
  };
  let audit = null;
  try {
    audit = JSON.parse(fs.readFileSync(AUDIT_PATH, 'utf8'));
  } catch (err) {
    defects.push(`frozen files: cannot read Phase-4 audit snapshot: ${err.message}`);
    return result;
  }
  // The restored abbd1dc snapshot lists 13 historical entries. sandboxEnv.ts
  // is the authorized V2.0.2 fluid engine: filter it OUT of the frozen
  // comparison and track it separately (never compare to its old hash).
  const snapshot =
    audit && audit.freeze_snapshot && Array.isArray(audit.freeze_snapshot.frozen_13_files)
      ? audit.freeze_snapshot.frozen_13_files
      : [];
  result.snapshot_entries_including_sandbox = snapshot.length;
  const normalizeRepoRel = (p) => {
    const s = String(p || '');
    return s.startsWith('web_demo/') ? s : `web_demo/${s}`;
  };
  const sandboxEntry = snapshot.find((e) => normalizeRepoRel(e.path) === SANDBOX_ENGINE_REL) || null;
  const frozen = snapshot.filter((e) => normalizeRepoRel(e.path) !== SANDBOX_ENGINE_REL);
  if (!sandboxEntry) {
    defects.push(`frozen files: audit snapshot has no separate ${SANDBOX_ENGINE_REL} entry to track`);
  } else {
    const info = fileInfo(SANDBOX_ENGINE_REL.slice('web_demo/'.length));
    if (info.missing) {
      defects.push(`frozen files: authorized sandbox engine missing on disk: ${SANDBOX_ENGINE_REL}`);
    }
    result.authorized_sandbox_v202 = {
      path: SANDBOX_ENGINE_REL,
      historical_snapshot_sha256: sandboxEntry.sha256,
      historical_snapshot_bytes: sandboxEntry.bytes,
      disk_sha256: info.sha256,
      disk_bytes: info.bytes,
      matches_historical_snapshot: !info.missing && info.sha256 === sandboxEntry.sha256 && info.bytes === sandboxEntry.bytes,
      classification: 'authorized_sandbox_v202',
    };
  }
  const frozenSetOk =
    frozen.length === 12 &&
    EXPECTED_FROZEN12.every((p) => frozen.some((e) => normalizeRepoRel(e.path) === p)) &&
    frozen.every((e) => EXPECTED_FROZEN12.includes(normalizeRepoRel(e.path)));
  if (!frozenSetOk) {
    defects.push(
      `frozen files: audit snapshot minus sandboxEnv.ts must list exactly the frozen 12 `
      + `(listed ${frozen.length}: ${frozen.map((e) => normalizeRepoRel(e.path)).join(', ') || 'none'})`,
    );
  }
  for (const entry of frozen) {
    result.checked += 1;
    const rel = entry.path.startsWith('web_demo/')
      ? entry.path.slice('web_demo/'.length)
      : entry.path;
    const info = fileInfo(rel);
    if (info.missing || info.sha256 !== entry.sha256 || info.bytes !== entry.bytes) {
      result.mismatches.push({
        path: entry.path,
        expected_sha256: entry.sha256,
        expected_bytes: entry.bytes,
        actual_sha256: info.sha256,
        actual_bytes: info.bytes,
      });
      defects.push(`frozen file changed: ${entry.path}`);
    }
  }
  result.pass = Boolean(
    frozenSetOk &&
    sandboxEntry &&
    result.authorized_sandbox_v202 &&
    !fileInfo(SANDBOX_ENGINE_REL.slice('web_demo/'.length)).missing &&
    result.checked === 12 &&
    result.mismatches.length === 0,
  );
  return result;
}

function runDistChecks(defects) {
  const result = {
    index_exists: false,
    assets: [],
    js_raw_bytes: 0,
    js_gzip_bytes: 0,
    css_raw_bytes: 0,
    css_gzip_bytes: 0,
    js_budget_pass: false,
    css_budget_pass: false,
    model_sha_matches: false,
    traces_match: [],
    relative_asset_paths: true,
    no_external_cdn: false,
    package_dependencies: null,
    package_new_dependencies: [],
    pass: false,
  };

  const pkg = (() => {
    try {
      return JSON.parse(readText('package.json'));
    } catch {
      return null;
    }
  })();
  if (!pkg) {
    defects.push('dist/package: package.json unreadable');
  } else {
    const deps = Object.keys(pkg.dependencies || {}).sort();
    result.package_dependencies = deps;
    if (deps.length !== 2 || deps[0] !== 'react' || deps[1] !== 'react-dom') {
      defects.push(`dist/package: dependencies must be exactly react + react-dom, found [${deps.join(', ')}]`);
    }
    const allowedDev = new Set([
      '@tailwindcss/vite',
      '@types/react',
      '@types/react-dom',
      '@vitejs/plugin-react',
      'esbuild',
      'tailwindcss',
      'typescript',
      'vite',
    ]);
    for (const name of Object.keys(pkg.devDependencies || {})) {
      if (!allowedDev.has(name)) {
        result.package_new_dependencies.push(name);
        defects.push(`dist/package: unexpected new devDependency ${name}`);
      }
    }
  }

  const indexPath = path.join(DIST_DIR, 'index.html');
  if (!fs.existsSync(indexPath)) {
    defects.push('dist: web_demo/dist/index.html missing (run the Vite build first)');
    return result;
  }
  result.index_exists = true;
  const indexText = fs.readFileSync(indexPath, 'utf8');
  const cdnRe = /<(?:script|link)\b[^>]*(?:src|href)\s*=\s*["']https?:\/\//i;
  result.no_external_cdn = !cdnRe.test(indexText);
  if (!result.no_external_cdn) {
    defects.push('dist: external CDN reference in dist/index.html');
  }

  const refRe = /["']([^"']+\.(?:js|css))["']/g;
  const refs = new Set();
  let match = null;
  while ((match = refRe.exec(indexText)) !== null) {
    refs.add(match[1]);
  }
  for (const ref of refs) {
    if (ref.startsWith('http://') || ref.startsWith('https://') || ref.startsWith('/')) {
      result.relative_asset_paths = false;
      defects.push(`dist: asset reference is not relative: ${ref}`);
    }
    const clean = ref.replace(/^\.\//, '');
    const full = path.join(DIST_DIR, clean);
    const exists = fs.existsSync(full);
    const buf = exists ? fs.readFileSync(full) : Buffer.alloc(0);
    result.assets.push({
      ref,
      path: toPosix(path.relative(webDemoRoot, full)),
      exists,
      bytes: buf.length,
      sha256: exists ? sha256Hex(buf) : null,
    });
    if (!exists) {
      defects.push(`dist: referenced asset missing on disk (${ref})`);
      continue;
    }
    const gz = zlib.gzipSync(buf, { level: 9 }).length;
    if (clean.endsWith('.js')) {
      result.js_raw_bytes += buf.length;
      result.js_gzip_bytes += gz;
    } else if (clean.endsWith('.css')) {
      result.css_raw_bytes += buf.length;
      result.css_gzip_bytes += gz;
    }
  }
  result.js_budget_pass =
    result.js_raw_bytes > 0 &&
    result.js_raw_bytes < JS_RAW_BUDGET &&
    result.js_gzip_bytes < JS_GZIP_BUDGET;
  result.css_budget_pass =
    result.css_raw_bytes < CSS_RAW_BUDGET && result.css_gzip_bytes < CSS_GZIP_BUDGET;
  if (!result.js_budget_pass) {
    defects.push(
      `dist: JS budget exceeded (raw ${result.js_raw_bytes} < ${JS_RAW_BUDGET}, gzip ${result.js_gzip_bytes} < ${JS_GZIP_BUDGET})`,
    );
  }
  if (!result.css_budget_pass) {
    defects.push(
      `dist: CSS budget exceeded (raw ${result.css_raw_bytes} < ${CSS_RAW_BUDGET}, gzip ${result.css_gzip_bytes} < ${CSS_GZIP_BUDGET})`,
    );
  }

  const distModel = path.join(DIST_DIR, 'models', 'v22c_pilot_best.json');
  if (fs.existsSync(distModel)) {
    result.model_sha256 = sha256Hex(fs.readFileSync(distModel));
    result.model_sha_matches = result.model_sha256 === EXPECTED_MODEL_SHA256;
  }
  if (!result.model_sha_matches) {
    defects.push('dist: model JSON hash differs from the expected checkpoint sha256');
  }

  for (const file of TRACE_FILES) {
    const pub = path.join(TRACES_DIR, file);
    const dst = path.join(DIST_DIR, 'traces', file);
    const entry = { file, exists: fs.existsSync(dst), sha_matches_public: false };
    if (entry.exists) {
      entry.sha256 = sha256Hex(fs.readFileSync(dst));
      if (fs.existsSync(pub)) {
        entry.public_sha256 = sha256Hex(fs.readFileSync(pub));
        entry.sha_matches_public = entry.sha256 === entry.public_sha256;
      }
    }
    result.traces_match.push(entry);
    if (!entry.exists || !entry.sha_matches_public) {
      defects.push(`dist: trace ${file} missing in dist or hash differs from public/`);
    }
  }

  if (!fs.existsSync(MODEL_PUBLIC)) {
    defects.push('dist: public model file missing');
  }

  result.pass =
    result.index_exists &&
    result.assets.length > 0 &&
    result.assets.every((a) => a.exists) &&
    result.js_budget_pass &&
    result.css_budget_pass &&
    result.model_sha_matches &&
    result.traces_match.every((t) => t.exists && t.sha_matches_public) &&
    result.relative_asset_paths &&
    result.no_external_cdn &&
    result.package_new_dependencies.length === 0 &&
    Array.isArray(result.package_dependencies) &&
    result.package_dependencies.length === 2;
  return result;
}

async function main() {
  const defects = [];
  let mod = null;
  let manifest = null;
  try {
    manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
  } catch (err) {
    defects.push(`manifest: cannot load replay manifest: ${err.message}`);
  }

  let tempCleanupOk = false;
  try {
    fs.rmSync(BUILD_DIR, { recursive: true, force: true });
    fs.mkdirSync(BUILD_DIR, { recursive: true });
    const entryText = [
      "import * as i18n from '../src/i18n/translations';",
      "import * as walk from '../src/walkthrough/walkthroughSteps';",
      "import * as engine from '../src/engine/index';",
      "import { SANDBOX_PRESETS, REPLAY_SCENARIO_META, replayArmLabel } from '../src/hooks/useSimulationController';",
      'export { i18n, walk, engine, SANDBOX_PRESETS, REPLAY_SCENARIO_META, replayArmLabel };',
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
  } catch (err) {
    defects.push(`fatal compile/import: ${err && err.stack ? err.stack : String(err)}`);
  } finally {
    try {
      fs.rmSync(BUILD_DIR, { recursive: true, force: true });
    } catch {
      // recorded via the existence check below
    }
    tempCleanupOk = !fs.existsSync(BUILD_DIR);
    if (!tempCleanupOk) defects.push('temp build directory .parity_build not removed');
  }

  let i18nChecks = {
    key_count_en: 0,
    key_count_vi: 0,
    missing_in_vi: [],
    extra_in_vi: [],
    empty_en: [],
    empty_vi: [],
    keys_equal: false,
    diacritics_vi_count: 0,
    domain_coverage_checked: 0,
    domain_coverage_missing: [],
    pass: false,
  };
  let walkthroughChecks = {
    step_count: 0,
    steps: [],
    navigation: { pass: false, details: {} },
    preset3_unchanged: false,
    pass: false,
  };
  if (mod !== null) {
    i18nChecks = runI18nChecks(mod, manifest, defects);
    walkthroughChecks = runWalkthroughChecks(mod, manifest, defects);
  } else {
    defects.push('compiled module unavailable: i18n and walkthrough checks could not run');
  }

  const a11yChecks = runStaticChecks(defects);
  const paperFacts = runPaperFactsChecks(defects);
  const frozen = runFrozenChecks(defects);
  const distChecks = runDistChecks(defects);

  const inputRels = [
    ...IMPL_A_FILES,
    ...MODIFIED_UI_FILES,
    'package.json',
    'public/traces/manifest.json',
    'public/models/v22c_pilot_best.json',
    ...TRACE_FILES.filter((f) => f !== 'manifest.json').map((f) => `public/traces/${f}`),
    ...ENGINE_FILES.map((f) => `src/engine/${f}`),
    'reports/phase4_w1_ux_audit.json',
    'tests/verify_phase4_walkthrough_i18n.mjs',
  ];
  const inputFiles = inputRels.map((rel) => fileInfo(rel));
  for (const info of inputFiles) {
    if (info.missing) defects.push(`receipt input missing on disk: ${info.path}`);
  }

  const wallS = (performance.now() - T0) / 1000;
  const checks = {
    i18n: i18nChecks,
    walkthrough: walkthroughChecks,
    a11y_polish: a11yChecks,
    paper_facts: paperFacts,
    frozen_files: frozen,
    dist_bundle: distChecks,
    temp_cleanup_ok: tempCleanupOk,
  };
  const overallPass = defects.length === 0;

  let auditHead = null;
  try {
    const audit = JSON.parse(fs.readFileSync(AUDIT_PATH, 'utf8'));
    auditHead = audit.head ?? null;
  } catch {
    auditHead = null;
  }

  const receipt = {
    schema: 'v2_web_demo_phase4_verification_receipt',
    version: '1.0',
    task: 'WebDemo-P4-WalkthroughPolish',
    agent: 'bf-work-impl-b',
    model: 'opencode-go/muse-ember-1.1#max',
    date: new Date().toISOString(),
    wall_s: wallS,
    provenance: {
      branch: 'v2-adapter-ai',
      head_from_audit: auditHead,
      audit: 'web_demo/reports/phase4_w1_ux_audit.json',
      verifier: 'web_demo/tests/verify_phase4_walkthrough_i18n.mjs',
      build_dir_cleaned: tempCleanupOk,
    },
    inputs: { files: inputFiles },
    i18n: i18nChecks,
    walkthrough: walkthroughChecks,
    a11y_polish: a11yChecks,
    dist_bundle: distChecks,
    checks,
    defects,
    overall_pass: overallPass,
  };

  fs.mkdirSync(path.dirname(RECEIPT_PATH), { recursive: true });
  fs.writeFileSync(RECEIPT_PATH, JSON.stringify(receipt, null, 2) + '\n', 'utf8');

  const summary = {
    overall_pass: overallPass,
    defects_count: defects.length,
    defects,
    wall_s: wallS,
    receipt: 'web_demo/reports/phase4_verification_receipt.json',
    checks: {
      i18n: i18nChecks.pass,
      walkthrough: walkthroughChecks.pass,
      a11y_polish: a11yChecks.pass,
      paper_facts: paperFacts.pass,
      frozen_files: frozen.pass,
      dist_bundle: distChecks.pass,
      temp_cleanup_ok: tempCleanupOk,
    },
  };
  console.log(JSON.stringify(summary, null, 2));
  process.exit(overallPass ? 0 : 1);
}

await main();
