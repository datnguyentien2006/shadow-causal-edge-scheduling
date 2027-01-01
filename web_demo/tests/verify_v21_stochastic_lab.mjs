#!/usr/bin/env node
// verify_v21_stochastic_lab.mjs — V2.1 150-seed empirical generalization audit
// + real Microsoft Edge headless CDP UI/minimalism audit on the built dist/.
//
// Test A (Node, unfiltered 3 tiers x 50 unseen seeds = 150 worlds, 192 macros):
//   S1 generator ranges/determinism/uniqueness/avg-load guard
//   S2 scrambled weights (6,023 params via frozen ShadowNetV2Engine)
//   S3 150 seeds x 4 comparators uncensored Win/Tie/Loss + Mean/Median/p95 dSLA
//   S4 CRN exogenous 0.0 + invariants (non-finite, negative queue, trust bounds,
//      pillar sum drift <= 1e-6, scheduled out-age/derate application)
//   S5 real Edge headless CDP: 2-part flow, Part-1 4 scenarios + Step-3 frame 4 /
//      tick 192, Part-2 auto seed, New Seed, custom seed 20270101, 3 tiers,
//      Scrambled Weights, Run 10 Unseen Seeds rows + aggregate, row #3 load,
//      EN/VI, True/Believed, canvas outage click, palette + Advanced collapse.
//
// Writes:
//   web_demo/reports/v21_stochastic_150seed_receipt.json
//   web_demo/reports/v21_stochastic_and_cdp_receipt.json
// Exit 0 iff all executed suites pass (V21_QUICK=1 -> 5 seeds/tier;
// V21_SKIP_CDP=1 -> CDP recorded skipped honestly, never faked).

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import os from 'node:os';
import http from 'node:http';
import net from 'node:net';
import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';

const T0 = performance.now();
const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const webDemoRoot = path.resolve(scriptDir, '..');
const repoRoot = path.resolve(webDemoRoot, '..');
const SCRIPT_PATH = fileURLToPath(import.meta.url);
const DIST_DIR = path.join(webDemoRoot, 'dist');
const DIST_INDEX = path.join(DIST_DIR, 'index.html');
const WEIGHTS_PATH = path.join(webDemoRoot, 'public', 'models', 'v22c_pilot_best.json');
const MANIFEST_PATH = path.join(webDemoRoot, 'public', 'traces', 'manifest.json');
const BUILD_DIR = path.join(webDemoRoot, '.parity_build_v21');
const RECEIPT_150 = path.join(webDemoRoot, 'reports', 'v21_stochastic_150seed_receipt.json');
const RECEIPT_CDP = path.join(webDemoRoot, 'reports', 'v21_stochastic_and_cdp_receipt.json');
const EXPECTED_MODEL_SHA256 = '55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a';
const PREFIX = '/shadow-causal-edge-scheduling/';
const EDGE_PATH = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const CHROME_PATH = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const QUICK = process.env.V21_QUICK === '1';
const SKIP_CDP = process.env.V21_SKIP_CDP === '1';
const COUNT = QUICK ? 5 : 50;
const TIERS = ['calm', 'dynamic', 'storm'];
const TIER_START = { calm: 1001, dynamic: 2001, storm: 3001 };
const MAIN_COMPARATORS = ['fixed_c2', 'rpq', 'v22c_trust_off', 'scrambled_v22c'];
const ALL_COMPARATORS = [...MAIN_COMPARATORS, 'v22c_m1'];

const TIER_RANGES = {
  calm: { N: [8, 20], bCap: [2000, 3500], rho: [0.48, 0.66], pLoss: [0.0, 0.04], outageCount: [0, 1], burstCount: [0, 1], derateCount: [0, 0], derateFactor: [0.78, 0.92] },
  dynamic: { N: [12, 36], bCap: [1600, 2600], rho: [0.7, 0.84], pLoss: [0.05, 0.14], outageCount: [2, 4], burstCount: [2, 3], derateCount: [2, 3], derateFactor: [0.78, 0.92] },
  storm: { N: [24, 64], bCap: [1200, 2200], rho: [0.72, 0.86], pLoss: [0.15, 0.28], outageCount: [10, 100], burstCount: [8, 60], derateCount: [5, 30], derateFactor: [0.58, 0.78] },
};

const GRADER_DEFECTS = [];
const GRADER_WARNINGS = [];
function defect(msg) { GRADER_DEFECTS.push(String(msg)); }
function warn(msg) { GRADER_WARNINGS.push(String(msg)); }

function sha256Hex(buf) { return crypto.createHash('sha256').update(buf).digest('hex'); }
function fileInfo(abs) {
  if (!fs.existsSync(abs)) return { path: abs, missing: true, bytes: 0, sha256: null };
  const b = fs.readFileSync(abs);
  return { path: abs, bytes: b.length, sha256: sha256Hex(b) };
}
function relPosix(abs) { return path.relative(repoRoot, abs).split(path.sep).join('/'); }
function delay(ms) { return new Promise((r) => setTimeout(r, ms)); }
function fin(v) { return typeof v === 'number' && Number.isFinite(v); }
function medianOf(values) {
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return 0;
  return n % 2 === 1 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}
function p95Of(values) {
  const s = [...values].sort((a, b) => a - b);
  if (s.length === 0) return 0;
  const idx = Math.min(s.length - 1, Math.max(0, Math.ceil(0.95 * s.length) - 1));
  return s[idx];
}
function inRange(v, [lo, hi]) { return typeof v === 'number' && Number.isFinite(v) && v >= lo - 1e-9 && v <= hi + 1e-9; }
function isInt(v) { return typeof v === 'number' && Number.isInteger(v); }

// ------------------------------------------------------------------ esbuild
function buildLabBundle() {
  fs.rmSync(BUILD_DIR, { recursive: true, force: true });
  fs.mkdirSync(BUILD_DIR, { recursive: true });
  const entry = path.join(BUILD_DIR, 'entry_v21.ts');
  const outfile = path.join(BUILD_DIR, 'bundle_v21.mjs');
  fs.writeFileSync(
    entry,
    "import * as lab from '../src/engine/stochasticLab';\n" +
      "import { SandboxEnv } from '../src/engine/sandboxEnv';\n" +
      "import { ShadowNetV2Engine } from '../src/engine/shadowNetV2';\n" +
      'export { lab, SandboxEnv, ShadowNetV2Engine };\n',
  );
  const esbuild = path.join(webDemoRoot, 'node_modules', '.bin', process.platform === 'win32' ? 'esbuild.cmd' : 'esbuild');
  const res = spawnSync(esbuild, [entry, '--bundle', '--format=esm', '--platform=node', `--outfile=${outfile}`, '--log-level=error'], {
    cwd: webDemoRoot,
    encoding: 'utf8',
    shell: process.platform === 'win32',
  });
  if (res.status !== 0) {
    throw new Error(`esbuild failed (status ${res.status}): ${String(res.stderr || res.stdout).slice(0, 1500)}`);
  }
  return outfile;
}

// --------------------------------------------------------- S1 generator audit
function validateScenario(sc, tier, expectedSeed, rangesAgg, defectList) {
  const R = TIER_RANGES[tier];
  const before = defectList.length;
  const fail = (m) => defectList.push(`${tier} seed ${expectedSeed}: ${m}`);
  if (!sc || typeof sc !== 'object') { fail('scenario is not an object'); return; }
  if (sc.tier !== tier) fail(`tier ${sc.tier}`);
  if (sc.seed !== (expectedSeed >>> 0)) fail(`seed ${sc.seed} != ${expectedSeed >>> 0}`);
  if (sc.version !== 1) fail(`version ${sc.version}`);
  if (sc.horizonMacroTicks !== 192) fail(`horizon ${sc.horizonMacroTicks}`);
  if (!isInt(sc.N) || sc.N < R.N[0] || sc.N > R.N[1]) fail(`N ${sc.N} outside [${R.N}]`);
  if (!['A', 'B'].includes(sc.cond)) fail(`cond ${sc.cond}`);
  if (tier === 'storm' && sc.cond !== 'B') fail(`storm cond must be B, got ${sc.cond}`);
  if (!isInt(sc.bCap) || sc.bCap < R.bCap[0] || sc.bCap > R.bCap[1]) fail(`bCap ${sc.bCap} outside [${R.bCap}]`);
  if (!inRange(sc.baseRho, R.rho)) fail(`baseRho ${sc.baseRho} outside [${R.rho}]`);
  if (!inRange(sc.pLoss, R.pLoss)) fail(`pLoss ${sc.pLoss} outside [${R.pLoss}]`);
  if (typeof sc.fingerprint !== 'string' || sc.fingerprint.length < 12) fail('fingerprint missing');
  const sch = sc.schedule;
  if (!sch || !Array.isArray(sch.outageWaves) || !Array.isArray(sch.backlogBurstWaves) || !Array.isArray(sch.deratingWaves)) {
    fail('schedule arrays missing');
    return;
  }
  const H = sc.horizonMacroTicks;
  const checkWindow = (w, label) => {
    if (!isInt(w.startMacro) || !isInt(w.endMacro)) fail(`${label} non-integer bounds`);
    else if (!(w.startMacro >= 0 && w.startMacro < w.endMacro && w.endMacro <= H)) fail(`${label} bounds [${w.startMacro},${w.endMacro}) outside 0..${H}`);
    else if (w.endMacro - w.startMacro < 2) fail(`${label} duration ${w.endMacro - w.startMacro} < 2`);
  };
  if (!inRange(sch.outageWaves.length, R.outageCount)) fail(`outageWaves ${sch.outageWaves.length} outside [${R.outageCount}]`);
  if (!inRange(sch.backlogBurstWaves.length, R.burstCount)) fail(`burstWaves ${sch.backlogBurstWaves.length} outside [${R.burstCount}]`);
  if (!inRange(sch.deratingWaves.length, R.derateCount)) fail(`deratingWaves ${sch.deratingWaves.length} outside [${R.derateCount}]`);
  for (let i = 0; i < sch.outageWaves.length; i += 1) {
    const w = sch.outageWaves[i];
    checkWindow(w, `outage[${i}]`);
    if (!Array.isArray(w.nodes) || w.nodes.length < 1) { fail(`outage[${i}] nodes empty`); continue; }
    if (new Set(w.nodes).size !== w.nodes.length) fail(`outage[${i}] duplicate nodes`);
    if (!w.nodes.every((n) => isInt(n) && n >= 0 && n < sc.N)) fail(`outage[${i}] node out of range`);
    if (tier === 'storm') {
      const frac = w.nodes.length / sc.N;
      if (frac < 0.15 - 1e-9 || frac > 0.28 + 1e-9) fail(`storm outage[${i}] fraction ${frac.toFixed(4)} outside [0.15,0.28]`);
    }
    if (tier === 'calm' && w.nodes.length !== 1) fail(`calm outage[${i}] must be single-node, got ${w.nodes.length}`);
  }
  if (tier === 'storm') {
    const sorted = [...sch.outageWaves].sort((a, b) => a.startMacro - b.startMacro);
    for (let i = 1; i < sorted.length; i += 1) {
      if (sorted[i].startMacro < sorted[i - 1].endMacro) fail(`storm outage waves overlap at index ${i}`);
    }
    const subsets = new Set(sch.outageWaves.map((w) => [...w.nodes].sort((a, b) => a - b).join(',')));
    if (sch.outageWaves.length >= 2 && subsets.size < 2) fail('storm outage wave node subsets never rotate');
  }
  for (let i = 0; i < sch.backlogBurstWaves.length; i += 1) checkWindow(sch.backlogBurstWaves[i], `burst[${i}]`);
  for (let i = 0; i < sch.deratingWaves.length; i += 1) {
    const w = sch.deratingWaves[i];
    checkWindow(w, `derating[${i}]`);
    if (!inRange(w.factor, R.derateFactor)) fail(`derating[${i}] factor ${w.factor} outside [${R.derateFactor}]`);
  }
  // Episode average-load guard: < 0.98 * average capacity (rho_effective < 1).
  let sumLoad = 0;
  let sumCap = 0;
  for (let m = 0; m < H; m += 1) {
    const burst = sch.backlogBurstWaves.some((w) => w.startMacro <= m && m < w.endMacro);
    let capFactor = 1;
    for (const w of sch.deratingWaves) {
      if (w.startMacro <= m && m < w.endMacro) capFactor = Math.min(capFactor, w.factor);
    }
    sumLoad += sc.baseRho * 120 + (burst ? 30 : 0);
    sumCap += 120 * capFactor;
  }
  const avgLoad = sumLoad / H;
  const avgCap = sumCap / H;
  if (!(avgLoad < 0.98 * avgCap + 1e-9)) fail(`avg-load guard failed: load ${avgLoad.toFixed(3)} cap ${avgCap.toFixed(3)} ratio ${(avgLoad / avgCap).toFixed(4)}`);
  // Range aggregation.
  const agg = rangesAgg[tier];
  for (const key of ['N', 'bCap', 'baseRho', 'pLoss']) {
    const v = key === 'baseRho' ? sc.baseRho : sc[key];
    if (fin(v)) {
      agg[key].min = Math.min(agg[key].min, v);
      agg[key].max = Math.max(agg[key].max, v);
    }
  }
  for (const [key, arr] of [['outageWaves', sch.outageWaves.length], ['burstWaves', sch.backlogBurstWaves.length], ['deratingWaves', sch.deratingWaves.length]]) {
    agg[key].min = Math.min(agg[key].min, arr);
    agg[key].max = Math.max(agg[key].max, arr);
  }
  agg.avg_load_ratio_max = Math.max(agg.avg_load_ratio_max, avgLoad / avgCap);
  if (tier === 'storm') {
    for (const w of sch.outageWaves) {
      const frac = w.nodes.length / sc.N;
      agg.storm_outage_fraction.min = Math.min(agg.storm_outage_fraction.min, frac);
      agg.storm_outage_fraction.max = Math.max(agg.storm_outage_fraction.max, frac);
    }
  }
  return defectList.length === before;
}

// ------------------------------------------------------- S2 scramble checks
function flatNumericTensors(w) {
  const out = [];
  const pushTensor = (name, val) => {
    const flat = [];
    const walk = (v) => {
      if (typeof v === 'number') flat.push(v);
      else if (Array.isArray(v)) v.forEach(walk);
    };
    walk(val);
    out.push({ name, flat });
  };
  for (const k of ['W_ir', 'b_ir', 'W_hr', 'b_hr', 'W_iz', 'b_iz', 'W_hz', 'b_hz', 'W_in', 'b_in', 'W_hn', 'b_hn']) pushTensor(`gru.${k}`, w.gru[k]);
  pushTensor('head_rb.W', w.head_rb.W);
  pushTensor('head_rb.b', w.head_rb.b);
  pushTensor('head_ctx.W', w.head_ctx.W);
  pushTensor('head_ctx.b', w.head_ctx.b);
  for (const k of ['W1', 'b1', 'W2', 'b2']) pushTensor(`node_mlp.${k}`, w.node_mlp[k]);
  return out;
}

function testScramble(mod, weights, defects) {
  const rec = { pass: false };
  const origSnap = JSON.stringify(weights);
  const sw = mod.lab.createScrambledWeights(weights, 12345);
  rec.original_in_memory_unchanged = JSON.stringify(weights) === origSnap;
  rec.original_disk_sha256_ok = sha256Hex(fs.readFileSync(WEIGHTS_PATH)) === EXPECTED_MODEL_SHA256;
  rec.distinct_object = sw !== weights && sw.gru !== weights.gru && sw.node_mlp !== weights.node_mlp;
  const origT = flatNumericTensors(weights);
  const scrT = flatNumericTensors(sw);
  const origTotal = origT.reduce((a, t) => a + t.flat.length, 0);
  const scrTotal = scrT.reduce((a, t) => a + t.flat.length, 0);
  let nonFinite = 0;
  let changedPositions = 0;
  let multisetMismatches = 0;
  for (let i = 0; i < origT.length; i += 1) {
    const a = origT[i].flat;
    const b = scrT[i].flat;
    if (a.length !== b.length) { multisetMismatches += 1; continue; }
    for (let j = 0; j < a.length; j += 1) {
      if (!Number.isFinite(b[j])) nonFinite += 1;
      if (!Object.is(a[j], b[j])) changedPositions += 1;
    }
    const sa = a.map((v) => Math.abs(v)).sort((x, y) => x - y);
    const sb = b.map((v) => Math.abs(v)).sort((x, y) => x - y);
    for (let j = 0; j < sa.length; j += 1) {
      if (!Object.is(sa[j], sb[j])) { multisetMismatches += 1; break; }
    }
  }
  rec.params_original = origTotal;
  rec.params_scrambled = scrTotal;
  rec.non_finite = nonFinite;
  rec.changed_positions = changedPositions;
  rec.changed_fraction = origTotal > 0 ? changedPositions / origTotal : 0;
  rec.per_tensor_abs_multiset_mismatches = multisetMismatches;
  let engine = null;
  try {
    engine = new mod.ShadowNetV2Engine(sw);
    rec.engine_param_count = engine.actorParamCount;
    rec.engine_breakdown = engine.paramBreakdown;
  } catch (err) {
    rec.engine_error = String(err && err.message ? err.message : err);
  }
  rec.schema_version_preserved = sw.schema_version === weights.schema_version;
  rec.base_policy_preserved = JSON.stringify(sw.base_policy) === JSON.stringify(weights.base_policy);
  rec.dims_preserved = JSON.stringify(sw.dims) === JSON.stringify(weights.dims);
  rec.sha256_self_tagged = typeof sw.sha256_self === 'string'
    && sw.sha256_self.startsWith(`${weights.sha256_self.slice(0, 16)}:scrambled:`);
  rec.metadata_base_sha = Boolean(sw.metadata && sw.metadata.scrambled && sw.metadata.scrambled.baseSha256 === weights.sha256_self);
  const sw2 = mod.lab.createScrambledWeights(weights, 12345);
  rec.same_seed_deterministic = JSON.stringify(sw) === JSON.stringify(sw2);
  const sw3 = mod.lab.createScrambledWeights(weights, 54321);
  rec.different_seed_differs = JSON.stringify(sw) !== JSON.stringify(sw3);
  // 192-tick run of the scrambled arm through the frozen engine in SandboxEnv.
  let runFinite = true;
  let runTicks = 0;
  let sawStepOutput = false;
  try {
    const sc = mod.lab.generateStochasticScenario('storm', 3001);
    const race = mod.lab.createStochasticRace(sc, 'scrambled_v22c', weights);
    rec.race_left_policy = race.left.config.policy;
    rec.race_scenario_tier = race.scenario.tier;
    for (let t = 0; t < 192; t += 1) {
      const snap = race.stepOneTick();
      runTicks += 1;
      for (const side of [snap.left, snap.right]) {
        if (!Number.isFinite(side.cumSla) || !Number.isFinite(side.rbEff)) runFinite = false;
        for (const v of side.qFresh) if (!Number.isFinite(v) || v < -1e-9) runFinite = false;
        for (const v of side.qBack) if (!Number.isFinite(v) || v < -1e-9) runFinite = false;
      }
      if (snap.left.lastStepOutput !== null && snap.left.lastStepOutput !== undefined) sawStepOutput = true;
    }
  } catch (err) {
    rec.race_error = String(err && err.message ? err.message : err);
    runFinite = false;
  }
  rec.race_ticks = runTicks;
  rec.race_all_finite_nonneg = runFinite;
  rec.race_saw_engine_step_output = sawStepOutput;
  rec.pass = rec.original_in_memory_unchanged && rec.original_disk_sha256_ok && rec.distinct_object
    && rec.params_original === 6023 && rec.params_scrambled === 6023 && rec.non_finite === 0
    && rec.changed_fraction > 0.9 && rec.per_tensor_abs_multiset_mismatches === 0
    && rec.engine_param_count === 6023 && rec.schema_version_preserved && rec.base_policy_preserved
    && rec.dims_preserved && rec.sha256_self_tagged && rec.metadata_base_sha
    && rec.same_seed_deterministic && rec.different_seed_differs
    && rec.race_left_policy === 'v22c_cm64' && rec.race_scenario_tier === 'storm'
    && runTicks === 192 && runFinite && sawStepOutput;
  if (!rec.pass) defects.push(`S2 scramble checks failed: ${JSON.stringify(rec).slice(0, 1200)}`);
  return rec;
}

// ------------------------------------------------------------- S3/S4 trials
function streamsEqual(left, right) {
  if (!Object.is(left.freshArrival, right.freshArrival)) return false;
  if (!Object.is(left.backfillArrival, right.backfillArrival)) return false;
  if (!Object.is(left.g14Rate, right.g14Rate)) return false;
  for (const key of ['trueOutageMask', 'believedOutageMask', 'trueCapRatio']) {
    const a = left[key];
    const b = right[key];
    if (!a || !b || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i += 1) if (!Object.is(a[i], b[i])) return false;
  }
  return true;
}

function pillarSum(p) { return p.fresh + p.back + p.plrOff + p.plrOn + p.undel; }

function finishTrialCell(mod, tier, comparator, res, seedStart, count, weights, defects) {
  const label = `${tier}/${comparator}`;
  const cellDefects = [];
  const f = (m) => cellDefects.push(`${label}: ${m}`);
  if (res.tier !== tier) f(`result tier ${res.tier}`);
  if (res.comparator !== comparator) f(`result comparator ${res.comparator}`);
  if (res.ticks !== 192) f(`result ticks ${res.ticks}`);
  const rows = Array.isArray(res.rows) ? res.rows : [];
  if (rows.length !== count) f(`rows.length ${rows.length} != ${count}`);
  const deltas = [];
  let wins = 0; let ties = 0; let losses = 0; let totalViolations = 0;
  for (let i = 0; i < rows.length; i += 1) {
    const r = rows[i];
    const expSeed = (seedStart + i) >>> 0;
    if (r.seed !== expSeed) f(`row[${i}].seed ${r.seed} != ${expSeed}`);
    if (r.tier !== tier) f(`row[${i}].tier ${r.tier}`);
    const sc = mod.lab.generateStochasticScenario(tier, r.seed);
    if (r.N !== sc.N || r.cond !== sc.cond || r.bCap !== sc.bCap || r.pLoss !== sc.pLoss) f(`row[${i}] scenario fields mismatch`);
    if (![r.leftSla, r.rightSla, r.deltaSla].every(fin)) f(`row[${i}] non-finite SLA`);
    if (Math.abs(r.deltaSla - (r.rightSla - r.leftSla)) > 1e-9) f(`row[${i}] deltaSla identity`);
    const expWinner = r.deltaSla < -1e-12 ? 'right' : r.deltaSla > 1e-12 ? 'left' : 'tie';
    if (r.winner !== expWinner) f(`row[${i}].winner ${r.winner} != ${expWinner}`);
    if (!isInt(r.invariantViolations) || r.invariantViolations < 0) f(`row[${i}] bad invariantViolations`);
    if (r.winner === 'right') wins += 1; else if (r.winner === 'tie') ties += 1; else losses += 1;
    totalViolations += r.invariantViolations;
    deltas.push(r.deltaSla);
  }
  const mean = deltas.length ? deltas.reduce((a, b) => a + b, 0) / deltas.length : 0;
  const med = medianOf(deltas);
  const p95 = p95Of(deltas);
  let bestRow = rows[0]; let worstRow = rows[0];
  for (const r of rows.slice(1)) {
    if (r.deltaSla < bestRow.deltaSla) bestRow = r;
    if (r.deltaSla > worstRow.deltaSla) worstRow = r;
  }
  const agg = res.aggregate || {};
  if (agg.count !== count) f(`agg.count ${agg.count}`);
  if (agg.wins !== wins || agg.ties !== ties || agg.losses !== losses) f(`agg W/T/L ${agg.wins}/${agg.ties}/${agg.losses} != ${wins}/${ties}/${losses}`);
  if (!(Math.abs(agg.winRate - wins / count) <= 1e-12)) f(`agg.winRate ${agg.winRate}`);
  if (Math.abs(agg.meanDeltaSla - mean) > 1e-9) f('agg.meanDeltaSla mismatch');
  if (Math.abs(agg.medianDeltaSla - med) > 1e-9) f('agg.medianDeltaSla mismatch');
  if (bestRow && agg.bestSeed !== bestRow.seed) f(`agg.bestSeed ${agg.bestSeed} != ${bestRow.seed}`);
  if (worstRow && agg.worstSeed !== worstRow.seed) f(`agg.worstSeed ${agg.worstSeed} != ${worstRow.seed}`);
  if (agg.totalViolations !== totalViolations) f(`agg.totalViolations ${agg.totalViolations} != ${totalViolations}`);
  if (!fin(agg.elapsedMs) || agg.elapsedMs < 0) f('agg.elapsedMs invalid');
  if (totalViolations !== 0) f(`totalViolations=${totalViolations}`);
  const violationsByRow = rows.filter((r) => r.invariantViolations !== 0).map((r) => ({ seed: r.seed, v: r.invariantViolations }));
  if (violationsByRow.length) f(`violating rows ${JSON.stringify(violationsByRow.slice(0, 5))}`);
  for (const m of cellDefects) defects.push(m);
  return {
    tier, comparator, count,
    walls_s: null,
    wins, ties, losses, winRate: wins / count,
    mean_delta_sla: mean, median_delta_sla: med, p95_delta_sla: p95,
    best_seed: bestRow ? bestRow.seed : null, worst_seed: worstRow ? worstRow.seed : null,
    min_delta_sla: deltas.length ? Math.min(...deltas) : 0,
    max_delta_sla: deltas.length ? Math.max(...deltas) : 0,
    total_violations: totalViolations,
    aggregate_reported: agg,
    rows,
    defects: cellDefects,
    pass: cellDefects.length === 0,
  };
}

async function testTrialMatrix(mod, weights, defects) {
  const matrix = {};
  for (const tier of TIERS) {
    matrix[tier] = {};
    for (const comparator of MAIN_COMPARATORS) {
      const tCell = performance.now();
      const res = mod.lab.runMultiSeedTrialSync({
        tier, seedStart: TIER_START[tier], count: COUNT, ticks: 192, comparator, weights,
      });
      const cell = finishTrialCell(mod, tier, comparator, res, TIER_START[tier], COUNT, weights, defects);
      cell.walls_s = (performance.now() - tCell) / 1000;
      matrix[tier][comparator] = cell;
      process.stdout.write(`[v21] trial ${tier}/${comparator}: ${cell.wins}W/${cell.ties}T/${cell.losses}L mean=${cell.mean_delta_sla.toFixed(4)} median=${cell.median_delta_sla.toFixed(4)} p95=${cell.p95_delta_sla.toFixed(4)} viol=${cell.total_violations} wall=${cell.walls_s.toFixed(2)}s\n`);
    }
  }
  // Spot v22c_m1 comparator (M=1 left vs M=64 right).
  const spotM1 = {};
  for (const tier of TIERS) {
    const res = mod.lab.runMultiSeedTrialSync({
      tier, seedStart: TIER_START[tier], count: 5, ticks: 192, comparator: 'v22c_m1', weights,
    });
    const cell = finishTrialCell(mod, tier, 'v22c_m1', res, TIER_START[tier], 5, weights, defects);
    spotM1[tier] = cell;
    process.stdout.write(`[v21] spot v22c_m1 ${tier}: ${cell.wins}W/${cell.ties}T/${cell.losses}L mean=${cell.mean_delta_sla.toFixed(4)} viol=${cell.total_violations}\n`);
  }
  // Determinism of the trial runner (same seed twice, strict equality).
  const d1 = mod.lab.runMultiSeedTrialSync({ tier: 'calm', seedStart: 1001, count: 1, ticks: 192, comparator: 'fixed_c2', weights });
  const d2 = mod.lab.runMultiSeedTrialSync({ tier: 'calm', seedStart: 1001, count: 1, ticks: 192, comparator: 'fixed_c2', weights });
  const determinism = {
    leftSla_equal: d1.rows[0].leftSla === d2.rows[0].leftSla,
    rightSla_equal: d1.rows[0].rightSla === d2.rows[0].rightSla,
    deltaSla_equal: d1.rows[0].deltaSla === d2.rows[0].deltaSla,
    pass: d1.rows[0].leftSla === d2.rows[0].leftSla && d1.rows[0].rightSla === d2.rows[0].rightSla && d1.rows[0].deltaSla === d2.rows[0].deltaSla,
  };
  if (!determinism.pass) defects.push('trial determinism failed');
  // Async runner + onProgress.
  const progressCalls = [];
  let asyncDone = false;
  const asyncArgs = { tier: 'dynamic', seedStart: 2001, count: 2, ticks: 192, comparator: 'fixed_c2', weights, onProgress: (done, total) => progressCalls.push([done, total]) };
  const asyncResult = await mod.lab.runMultiSeedTrialAsync(asyncArgs);
  asyncDone = asyncResult && asyncResult.rows && asyncResult.rows.length === 2;
  const asyncCheck = {
    rows: asyncResult && asyncResult.rows ? asyncResult.rows.length : -1,
    progress_calls: progressCalls,
    progress_monotonic: progressCalls.length >= 2 && progressCalls[progressCalls.length - 1][0] === 2 && progressCalls[progressCalls.length - 1][1] === 2,
    pass: Boolean(asyncDone) && progressCalls.length >= 2 && progressCalls[progressCalls.length - 1][0] === 2,
  };
  if (!asyncCheck.pass) defects.push(`async trial runner failed: ${JSON.stringify(asyncCheck)}`);
  return { matrix, spotM1, determinism, asyncCheck };
}

function testCrnAndInvariants(mod, weights, defects) {
  const cases = [
    { tier: 'calm', seed: 1001 },
    { tier: 'dynamic', seed: 2001 },
    { tier: 'storm', seed: 3001 },
    { tier: 'storm', seed: 20270101 },
  ];
  const records = [];
  for (const c of cases) {
    const sc = mod.lab.generateStochasticScenario(c.tier, c.seed);
    const race = mod.lab.createStochasticRace(sc, 'fixed_c2', weights);
    const rec = {
      tier: c.tier, seed: c.seed, N: sc.N,
      exog_mismatch_ticks: 0, exog_max_abs_diff: 0.0,
      nonfinite: 0, negative_queue_ticks: 0,
      trust_violation_ticks: 0,
      max_pillar_drift: 0.0, max_inst_pillar_drift: 0.0,
      max_queue_total: 0.0, final_queue_total: 0.0,
      wave_mask_checks: 0, wave_mask_failures: 0,
      derate_checks: 0, derate_failures: 0,
      schedule_outage_nodes_seen: new Set(),
      pass: false,
    };
    for (let t = 0; t < 192; t += 1) {
      const snap = race.stepOneTick();
      if (!streamsEqual(snap.left, snap.right)) rec.exog_mismatch_ticks += 1;
      for (const key of ['freshArrival', 'backfillArrival', 'g14Rate']) {
        const d = Math.abs(snap.left[key] - snap.right[key]);
        if (Number.isFinite(d)) rec.exog_max_abs_diff = Math.max(rec.exog_max_abs_diff, d);
      }
      for (const key of ['trueCapRatio']) {
        for (let i = 0; i < snap.left[key].length; i += 1) {
          const d = Math.abs(snap.left[key][i] - snap.right[key][i]);
          if (Number.isFinite(d)) rec.exog_max_abs_diff = Math.max(rec.exog_max_abs_diff, d);
        }
      }
      for (const side of [snap.left, snap.right]) {
        for (const v of [side.cumSla, side.rbEff, side.instSla]) if (!Number.isFinite(v)) rec.nonfinite += 1;
        for (const p of [side.cumPillars, side.instPillars]) for (const v of Object.values(p)) if (!Number.isFinite(v)) rec.nonfinite += 1;
        for (const v of side.qFresh) { if (!Number.isFinite(v)) rec.nonfinite += 1; if (v < -1e-9) rec.negative_queue_ticks += 1; }
        for (const v of side.qBack) { if (!Number.isFinite(v)) rec.nonfinite += 1; if (v < -1e-9) rec.negative_queue_ticks += 1; }
        if (side.rbEff < side.trustLow - 1e-9 || side.rbEff > side.trustHigh + 1e-9) rec.trust_violation_ticks += 1;
        const drift = Math.abs(pillarSum(side.cumPillars) - side.cumSla);
        if (drift > rec.max_pillar_drift) rec.max_pillar_drift = drift;
        const idrift = Math.abs(pillarSum(side.instPillars) - side.instSla);
        if (idrift > rec.max_inst_pillar_drift) rec.max_inst_pillar_drift = idrift;
        const tq = side.qFresh.reduce((a, b) => a + b, 0) + side.qBack.reduce((a, b) => a + b, 0);
        if (tq > rec.max_queue_total) rec.max_queue_total = tq;
        if (t === 191) rec.final_queue_total = Math.max(rec.final_queue_total, tq);
      }
      // Scheduled outage wave application on trueOutageMask at wave start macro.
      for (const w of sc.schedule.outageWaves) {
        if (t === w.startMacro) {
          for (const node of w.nodes) {
            rec.wave_mask_checks += 1;
            rec.schedule_outage_nodes_seen.add(node);
            if (snap.right.trueOutageMask[node] !== 1) rec.wave_mask_failures += 1;
          }
        }
      }
      // Scheduled derating application: trueCapRatio == effective wave factor on up nodes.
      if (sc.schedule.deratingWaves.length > 0) {
        let expected = 1;
        for (const w of sc.schedule.deratingWaves) if (w.startMacro <= t && t < w.endMacro) expected = Math.min(expected, w.factor);
        let anyUp = false;
        for (let i = 0; i < sc.N; i += 1) {
          if (snap.right.trueOutageMask[i] === 0) {
            anyUp = true;
            rec.derate_checks += 1;
            if (Math.abs(snap.right.trueCapRatio[i] - expected) > 1e-12) rec.derate_failures += 1;
          }
        }
        void anyUp;
      }
    }
    rec.schedule_outage_nodes_count = rec.schedule_outage_nodes_seen.size;
    const expectedWaveChecks = sc.schedule.outageWaves.filter((w) => w.startMacro < 192).reduce((a, w) => a + w.nodes.length, 0);
    rec.expected_wave_mask_checks = expectedWaveChecks;
    rec.pass = rec.exog_mismatch_ticks === 0 && rec.exog_max_abs_diff === 0
      && rec.nonfinite === 0 && rec.negative_queue_ticks === 0 && rec.trust_violation_ticks === 0
      && rec.max_pillar_drift <= 1e-6 && rec.max_inst_pillar_drift <= 1e-6
      && rec.wave_mask_failures === 0 && rec.derate_failures === 0
      && rec.wave_mask_checks === expectedWaveChecks
      && (sc.schedule.deratingWaves.length === 0 || rec.derate_checks > 0);
    if (!rec.pass) defects.push(`CRN/invariant spot failed for ${c.tier}/${c.seed}: ${JSON.stringify(rec).slice(0, 1000)}`);
    records.push(rec);
  }
  return records;
}

// ---------------------------------------------------------------- CDP server
function contentTypeFor(filePath) {
  const ext = path.extname(filePath).toLowerCase();
  switch (ext) {
    case '.html': return 'text/html; charset=utf-8';
    case '.js': return 'text/javascript; charset=utf-8';
    case '.css': return 'text/css; charset=utf-8';
    case '.json': return 'application/json; charset=utf-8';
    default: return 'application/octet-stream';
  }
}
function startSubpathServer() {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      try {
        const method = req.method || 'GET';
        if (method !== 'GET' && method !== 'HEAD') { res.writeHead(405); res.end('method not allowed\n'); return; }
        const rawPath = (req.url || '/').split('?')[0].split('#')[0];
        let decoded;
        try { decoded = decodeURIComponent(rawPath); } catch { res.writeHead(400); res.end('bad request\n'); return; }
        if (decoded.includes('\\') || decoded.includes('\0') || !decoded.startsWith(PREFIX)) { res.writeHead(404); res.end('not found\n'); return; }
        let rel = decoded.slice(PREFIX.length);
        if (rel === '') rel = 'index.html';
        const segments = rel.split('/');
        if (segments.some((s) => s === '..' || s === '')) { res.writeHead(404); res.end('not found\n'); return; }
        const resolved = path.resolve(DIST_DIR, rel);
        if (!(resolved === DIST_DIR || resolved.startsWith(DIST_DIR + path.sep))) { res.writeHead(404); res.end('not found\n'); return; }
        let stat;
        try { stat = fs.statSync(resolved); } catch { res.writeHead(404); res.end('not found\n'); return; }
        if (!stat.isFile()) { res.writeHead(404); res.end('not found\n'); return; }
        const body = fs.readFileSync(resolved);
        res.writeHead(200, { 'Content-Type': contentTypeFor(resolved), 'Content-Length': body.length });
        if (method === 'HEAD') res.end(); else res.end(body);
      } catch {
        try { res.writeHead(500); res.end('internal error\n'); } catch { /* gone */ }
      }
    });
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => { server.removeListener('error', reject); resolve(server); });
  });
}
function findFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.once('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const port = srv.address().port;
      srv.close(() => resolve(port));
    });
  });
}

const pageFns = {
  bodyText: () => (document.body ? document.body.innerText : ''),
  clickByAriaLabel: (label) => {
    const el = [...document.querySelectorAll('button')].find((b) => b.getAttribute('aria-label') === label);
    if (!el) return false;
    el.click();
    return true;
  },
  clickButtonByExactText: (text) => {
    const el = [...document.querySelectorAll('button')].find((b) => (b.textContent || '').trim() === text);
    if (!el) return false;
    el.click();
    return true;
  },
  clickButtonContainsText: (text) => {
    const el = [...document.querySelectorAll('button')].find((b) => (b.textContent || '').includes(text));
    if (!el) return false;
    el.click();
    return true;
  },
  existsButtonExactText: (text) => [...document.querySelectorAll('button')].some((b) => (b.textContent || '').trim() === text),
  existsButtonAriaPrefix: (prefix) => [...document.querySelectorAll('button')].some((b) => (b.getAttribute('aria-label') || '').startsWith(prefix)),
  ariaLabelForButtonExactText: (text) => {
    const el = [...document.querySelectorAll('button')].find((b) => (b.textContent || '').trim() === text);
    return el ? el.getAttribute('aria-label') : null;
  },
  scenarioPillTitles: (titles) => {
    const found = {};
    for (const title of titles) {
      const b = [...document.querySelectorAll('button')].find((x) => x.getAttribute('aria-label') === title || (x.textContent || '').includes(title));
      found[title] = Boolean(b);
    }
    return found;
  },
  clickScenarioPill: (title) => {
    const b = [...document.querySelectorAll('button')].find((x) => x.getAttribute('aria-label') === title || (x.textContent || '').includes(title));
    if (!b) return false;
    b.click();
    return true;
  },
  playbackText: () => {
    const m = (document.body.innerText || '').match(/frame\s+\d+\s*\/\s*\d+\s*·\s*tick\s+\d+[^\n]*/);
    return m ? m[0] : null;
  },
  bannerState: () => {
    const aside = document.querySelector('aside[aria-label="Guided walkthrough"]');
    if (!aside) return null;
    const h = aside.querySelector('h2');
    return { heading: h ? h.textContent : null, text: (aside.textContent || '').slice(0, 1500) };
  },
  svgOverlap: () => {
    const svgs = [...document.querySelectorAll('svg')];
    const svg = svgs.find((s) => (s.getAttribute('aria-label') || '').startsWith('Trust region valve'));
    if (!svg) return { error: 'brain svg not found' };
    const texts = [...svg.querySelectorAll('text')];
    const rbEl = texts.find((t) => (t.textContent || '').trim().startsWith('rb_eff'));
    const muEl = texts.find((t) => (t.textContent || '').trim().startsWith('mu '));
    if (!rbEl || !muEl) return { error: 'rb_eff/mu text not found' };
    const r1 = rbEl.getBoundingClientRect();
    const r2 = muEl.getBoundingClientRect();
    const ox = Math.max(0, Math.min(r1.right, r2.right) - Math.max(r1.left, r2.left));
    const oy = Math.max(0, Math.min(r1.bottom, r2.bottom) - Math.max(r1.top, r2.top));
    return { rb: rbEl.textContent.trim(), mu: muEl.textContent.trim(), overlap_area: ox * oy };
  },
  labReadState: () => {
    const q = (sel) => document.querySelector(sel);
    const input = q('[data-testid="lab-seed-input"]') || [...document.querySelectorAll('input')].find((i) => ['Seed', 'Hạt ngẫu nhiên'].includes(i.getAttribute('aria-label')));
    const fpEl = q('[data-testid="lab-fingerprint"]') || [...document.querySelectorAll('*')].find((e) => e.children.length === 0 && /fp:[0-9a-f]{8}/.test(e.textContent || ''));
    const fp = fpEl ? (fpEl.textContent || '').trim() : null;
    const tierPressed = [...document.querySelectorAll('button[aria-pressed="true"]')].map((b) => (b.textContent || '').trim()).filter((t) => /Calm|Dynamic|Storm|Yên bình|Linh hoạt|Bão/.test(t));
    const select = q('[data-testid="lab-comparator"]') || [...document.querySelectorAll('select')].find((s) => ['Comparator', 'Đối thủ so sánh'].includes(s.getAttribute('aria-label')));
    const rows = [...document.querySelectorAll('button')].filter((b) => (b.getAttribute('aria-label') || '').startsWith('Load seed ') || (b.getAttribute('aria-label') || '').startsWith('Tải hạt '));
    const body = document.body ? document.body.innerText : '';
    const derateSlider = q('input[aria-label="Capacity Derating"]') || [...document.querySelectorAll('input')].find((i) => i.getAttribute('aria-label') === 'Capacity Derating');
    return {
      inputValue: input ? input.value : null,
      fingerprint: fp,
      tierPressed,
      comparatorValue: select ? select.value : null,
      comparatorOptions: select ? [...select.options].map((o) => ({ value: o.value, text: o.textContent })) : [],
      rowCount: rows.length,
      rowLabels: rows.map((b) => b.getAttribute('aria-label')),
      hasProgressDone: /10\s*\/\s*10\s*(seeds|hạt)/i.test(body),
      hasWinRate: /win rate|tỉ lệ thắng/i.test(body),
      hasAggregateLine: /Mean\s*ΔSLA/i.test(body) && /Median\s*ΔSLA/i.test(body) && /Best seed|Worst seed/i.test(body),
      hasZeroViolations: /Invariant Violations\s*[:：]?\s*0|0\s+Invariant Violations|Vi phạm bất biến\s*[:：]?\s*0/i.test(body),
      advancedToggle: (() => {
        const t = q('[data-testid="lab-advanced-toggle"]') || [...document.querySelectorAll('button')].find((b) => (b.textContent || '').includes('Advanced Controls') || (b.textContent || '').includes('Điều khiển nâng cao'));
        return t ? { exists: true, expanded: t.getAttribute('aria-expanded'), text: (t.textContent || '').trim() } : { exists: false, expanded: null, text: null };
      })(),
      derateSliderPresent: Boolean(derateSlider),
      visibleButtons: [...document.querySelectorAll('button')].filter((b) => { const r = b.getBoundingClientRect(); return r.width > 0 && r.height > 0; }).length,
      visibleRangeInputs: [...document.querySelectorAll('input[type="range"]')].filter((i) => { const r = i.getBoundingClientRect(); return r.width > 0 && r.height > 0; }).length,
      bodySnippet: body.slice(0, 1200),
    };
  },
  setSeedInputValue: (value) => {
    const input = document.querySelector('[data-testid="lab-seed-input"]') || [...document.querySelectorAll('input')].find((i) => ['Seed', 'Hạt ngẫu nhiên'].includes(i.getAttribute('aria-label')));
    if (!input) return false;
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
    setter.call(input, value);
    input.dispatchEvent(new Event('input', { bubbles: true }));
    return true;
  },
  clickApplySeed: () => {
    const applyBtn = document.querySelector('[data-testid="lab-apply-seed"]') || [...document.querySelectorAll('button')].find((b) => b.getAttribute('aria-label') === 'Apply seed' || (b.textContent || '').trim() === 'Apply');
    if (!applyBtn) return false;
    applyBtn.click();
    return true;
  },
  clickNewSeed: () => {
    const b = document.querySelector('[data-testid="lab-new-seed"]') || [...document.querySelectorAll('button')].find((x) => (x.textContent || '').includes('New Seed') || (x.textContent || '').includes('Hạt mới'));
    if (!b) return false;
    b.click();
    return true;
  },
  clickTier: (tier) => {
    const map = { calm: ['Best (Calm)', 'Tốt (Yên bình)'], dynamic: ['Average (Dynamic)', 'Trung bình (Linh hoạt)'], storm: ['Worst (Storm)', 'Xấu (Bão)'] };
    const labels = map[tier] || [];
    const b = [...document.querySelectorAll('button')].find((x) => x.getAttribute('data-tier') === tier || labels.includes((x.textContent || '').trim()));
    if (!b) return false;
    b.click();
    return true;
  },
  setComparator: (value) => {
    const sel = document.querySelector('[data-testid="lab-comparator"]') || [...document.querySelectorAll('select')].find((s) => ['Comparator', 'Đối thủ so sánh'].includes(s.getAttribute('aria-label')));
    if (!sel) return false;
    const setter = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set;
    setter.call(sel, value);
    sel.dispatchEvent(new Event('change', { bubbles: true }));
    return sel.value === value;
  },
  clickRunTrial: () => {
    const b = document.querySelector('[data-testid="lab-run-btn"]') || [...document.querySelectorAll('button')].find((x) => /Run \d+ Unseen Seeds|Chạy \d+ hạt chưa thấy/.test((x.textContent || '').trim()));
    if (!b) return false;
    b.click();
    return true;
  },
  clickRowByIndex: (idx) => {
    const rows = [...document.querySelectorAll('button')].filter((b) => (b.getAttribute('aria-label') || '').startsWith('Load seed ') || (b.getAttribute('aria-label') || '').startsWith('Tải hạt '));
    if (!rows[idx]) return null;
    const label = rows[idx].getAttribute('aria-label');
    rows[idx].click();
    return label;
  },
  clickToggleAdvanced: () => {
    const t = document.querySelector('[data-testid="lab-advanced-toggle"]') || [...document.querySelectorAll('button')].find((b) => (b.textContent || '').includes('Advanced Controls') || (b.textContent || '').includes('Điều khiển nâng cao'));
    if (!t) return false;
    t.click();
    return true;
  },
  believedPressed: () => {
    const el = [...document.querySelectorAll('button')].find((b) => (b.textContent || '').trim() === 'AI Believed State (g14)');
    return el ? el.getAttribute('aria-pressed') : null;
  },
  truePressed: () => {
    const el = [...document.querySelectorAll('button')].find((b) => (b.textContent || '').trim() === 'True Environment');
    return el ? el.getAttribute('aria-pressed') : null;
  },
  outagePressedCount: () => {
    const btns = [...document.querySelectorAll('button')].filter((b) => (b.getAttribute('aria-label') || '').startsWith('Toggle outage for node'));
    return {
      total_toggle_buttons: btns.length,
      pressed_true_count: btns.filter((b) => b.getAttribute('aria-pressed') === 'true').length,
      pressed_indices: btns.filter((b) => b.getAttribute('aria-pressed') === 'true').map((b) => b.getAttribute('aria-label')),
    };
  },
  clickToggleNodeButton: (idx) => {
    const el = [...document.querySelectorAll('button')].find((b) => b.getAttribute('aria-label') === `Toggle outage for node ${idx}`);
    if (!el) return false;
    el.focus();
    el.click();
    return true;
  },
  canvasRect: () => {
    const c = document.querySelector('canvas');
    if (!c) return null;
    const r = c.getBoundingClientRect();
    return { x: r.x, y: r.y, width: r.width, height: r.height };
  },
  scrollCanvasIntoView: () => {
    const c = document.querySelector('canvas');
    if (!c) return null;
    c.scrollIntoView({ block: 'center', inline: 'center' });
    const r = c.getBoundingClientRect();
    return { x: r.x, y: r.y, width: r.width, height: r.height, innerWidth: window.innerWidth, innerHeight: window.innerHeight };
  },
  canvasHoverState: () => {
    const c = document.querySelector('canvas');
    if (!c) return null;
    return { className: c.className || '', cursorPointer: (c.className || '').includes('cursor-pointer') };
  },
  elementAtPoint: (pt) => {
    const el = document.elementFromPoint(pt.x, pt.y);
    if (!el) return { x: pt.x, y: pt.y, element: null };
    return { x: pt.x, y: pt.y, element: { tag: el.tagName, isCanvas: el === document.querySelector('canvas') } };
  },
  paletteAudit: () => {
    const badRe = /(818cf8|6366f1|8b5cf6|indigo|violet|38bdf8|0ea5e9)/i;
    const svgs = [...document.querySelectorAll('svg')];
    const brainSvg = svgs.find((s) => (s.getAttribute('aria-label') || '').startsWith('Trust region valve'));
    const hits = [];
    const scanEl = (el, scope) => {
      for (const attr of ['fill', 'stroke', 'style', 'color']) {
        const v = el.getAttribute && el.getAttribute(attr);
        if (v && badRe.test(v)) hits.push({ scope, attr, value: v.slice(0, 100) });
      }
    };
    if (brainSvg) { scanEl(brainSvg, 'brain'); for (const el of brainSvg.querySelectorAll('*')) scanEl(el, 'brain'); }
    let dropShadowInline = 0;
    let bannedStyleHits = 0;
    for (const el of document.querySelectorAll('*')) {
      const st = el.getAttribute && el.getAttribute('style');
      if (st) {
        if (/drop-shadow/i.test(st)) dropShadowInline += 1;
        if (badRe.test(st)) bannedStyleHits += 1;
      }
    }
    const allSvgColors = new Set();
    for (const svg of svgs) {
      for (const el of [svg, ...svg.querySelectorAll('*')]) {
        for (const attr of ['fill', 'stroke']) {
          const v = el.getAttribute && el.getAttribute(attr);
          if (v && v !== 'none' && v !== 'currentColor' && v.startsWith('#')) allSvgColors.add(v.toUpperCase());
        }
      }
    }
    return {
      brain_svg_found: Boolean(brainSvg),
      banned_hits: hits.slice(0, 20),
      banned_hit_count: hits.length,
      drop_shadow_inline_count: dropShadowInline,
      banned_style_hit_count: bannedStyleHits,
      distinct_svg_hex_colors: [...allSvgColors].sort(),
    };
  },
};

class CdpClient {
  constructor(ws) {
    this.ws = ws;
    this.nextId = 1;
    this.pending = new Map();
    this.eventHandlers = [];
    ws.onmessage = (ev) => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(`CDP error: ${JSON.stringify(msg.error)}`));
        else resolve(msg.result || {});
      } else if (msg.method) {
        for (const h of this.eventHandlers) { try { h(msg.method, msg.params || {}); } catch { /* ignore */ } }
      }
    };
  }
  send(method, params = {}, timeoutMs = 20000) {
    const id = this.nextId;
    this.nextId += 1;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => { this.pending.delete(id); reject(new Error(`CDP timeout: ${method}`)); }, timeoutMs);
      this.pending.set(id, {
        resolve: (v) => { clearTimeout(timer); resolve(v); },
        reject: (e) => { clearTimeout(timer); reject(e); },
      });
      try { this.ws.send(JSON.stringify({ id, method, params })); } catch (err) { clearTimeout(timer); this.pending.delete(id); reject(err); }
    });
  }
  async evaluate(fn, arg) {
    const expr = arg === undefined ? `(${fn.toString()})()` : `(${fn.toString()})(${JSON.stringify(arg)})`;
    const res = await this.send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true }, 30000);
    if (res.exceptionDetails) throw new Error(`page evaluate failed: ${JSON.stringify(res.exceptionDetails).slice(0, 800)}`);
    return res.result ? res.result.value : undefined;
  }
  close() { try { this.ws.close(); } catch { /* ignore */ } }
}
async function pollUntil(fn, timeoutMs, intervalMs = 300) {
  const t0 = Date.now();
  let lastErr = null;
  while (Date.now() - t0 < timeoutMs) {
    try {
      const v = await fn();
      if (v) return v;
    } catch (err) { lastErr = err; }
    await delay(intervalMs);
  }
  if (lastErr) throw lastErr;
  return null;
}

async function testBrowserCdp(mod, weights, manifest, defects) {
  const result = {
    skipped: false, browser_cdp_status: 'not_attempted', browser_exe: null,
    console_error_count: null, pageerror_count: null, failed_app_request_count: null, favicon_404_count: null,
    pass: false,
  };
  if (SKIP_CDP) { result.skipped = true; result.note = 'V21_SKIP_CDP=1 — browser audit skipped honestly (NOT a pass)'; return result; }
  if (!fs.existsSync(DIST_INDEX)) throw new Error('web_demo/dist/index.html missing (run npm run build first)');
  const exeCandidates = [{ exe: EDGE_PATH, name: 'edge' }, { exe: CHROME_PATH, name: 'chrome' }].filter((c) => fs.existsSync(c.exe));
  if (exeCandidates.length === 0) throw new Error('no Edge/Chrome binary found');
  const chosen = exeCandidates[0];
  result.browser_exe = chosen.exe;

  let server = null;
  let browserProc = null;
  let profileDir = null;
  let cdp = null;
  try {
    server = await startSubpathServer();
    const port = server.address().port;
    const cdpPort = await findFreePort();
    profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'v21_profile_'));
    browserProc = spawn(chosen.exe, [
      '--headless=new', '--window-size=1400,1000', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
      '--disable-extensions', '--mute-audio', `--remote-debugging-port=${cdpPort}`, '--remote-debugging-address=127.0.0.1',
      `--user-data-dir=${profileDir}`, 'about:blank',
    ], { stdio: 'ignore', windowsHide: true });
    const pageTarget = await pollUntil(async () => {
      const res = await fetch(`http://127.0.0.1:${cdpPort}/json/list`);
      if (!res.ok) return null;
      const list = await res.json();
      const pages = (Array.isArray(list) ? list : []).filter((t) => t.type === 'page' && t.webSocketDebuggerUrl);
      return pages.length > 0 ? pages[0] : null;
    }, 25000, 500);
    if (!pageTarget) throw new Error('CDP /json/list never returned a page target');
    const ws = new WebSocket(pageTarget.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      const to = setTimeout(() => reject(new Error('WebSocket connect timeout')), 15000);
      ws.onopen = () => { clearTimeout(to); resolve(); };
      ws.onerror = (e) => { clearTimeout(to); reject(new Error(`WebSocket error: ${String(e && e.message ? e.message : 'unknown')}`)); };
    });
    cdp = new CdpClient(ws);
    const counters = { consoleErrors: [], pageErrors: [], failedApp: [], favicon404: [] };
    const reqUrlById = new Map();
    cdp.eventHandlers.push((method, params) => {
      if (method === 'Runtime.consoleAPICalled' && params.type === 'error') counters.consoleErrors.push(JSON.stringify(params.args || []).slice(0, 400));
      else if (method === 'Runtime.exceptionThrown') counters.pageErrors.push(JSON.stringify(params.exceptionDetails || {}).slice(0, 600));
      else if (method === 'Network.requestWillBeSent') reqUrlById.set(params.requestId, params.request && params.request.url ? params.request.url : '');
      else if (method === 'Network.loadingFailed') {
        const url = reqUrlById.get(params.requestId) || '';
        if (url.endsWith('/favicon.ico')) counters.favicon404.push(url);
        else counters.failedApp.push({ url, errorText: params.errorText || '' });
      } else if (method === 'Network.responseReceived' && params.response && params.response.status >= 400) {
        const url = params.response.url || '';
        if (url.endsWith('/favicon.ico')) counters.favicon404.push(url);
        else counters.failedApp.push({ url, status: params.response.status });
      }
    });
    await cdp.send('Runtime.enable');
    await cdp.send('Page.enable');
    await cdp.send('Network.enable');
    const viewportOverride = { width: 1400, height: 1000, deviceScaleFactor: 1, mobile: false };
    await cdp.send('Emulation.setDeviceMetricsOverride', viewportOverride);
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}${PREFIX}` });
    await cdp.send('Emulation.setDeviceMetricsOverride', viewportOverride);
    const ready = await pollUntil(async () => {
      const txt = await cdp.evaluate(pageFns.bodyText);
      return txt && txt.includes('55c14de8') ? txt : null;
    }, 45000, 500);
    if (!ready) throw new Error('app never showed 55c14de8 badge within 45s');
    result.weights_badge_55c14de8_seen = true;
    result.weights_params_6023_seen = ready.includes('6,023');
    // ---- TopBar 2 tabs
    result.tabs = {
      part1_exists: await cdp.evaluate(pageFns.existsButtonExactText, '1 · Paper Replay'),
      part2_exists: await cdp.evaluate(pageFns.existsButtonExactText, '2 · Unseen Random Lab'),
      guided_tour_exists: await cdp.evaluate(pageFns.existsButtonAriaPrefix, 'Open Guided Tour'),
    };
    // ---- Part 1: navigate all 4 scenarios
    const titles = manifest.bundles.map((b) => b.title);
    result.part1 = { scenarios: [], pills: null, step3: null, svg_overlap_max_area: 0, svg_overlap_samples: [] };
    result.part1.pills = await cdp.evaluate(pageFns.scenarioPillTitles, titles);
    for (let i = 0; i < titles.length; i += 1) {
      const clicked = await cdp.evaluate(pageFns.clickScenarioPill, titles[i]);
      await delay(700);
      const playback = await cdp.evaluate(pageFns.playbackText);
      const overlap = await cdp.evaluate(pageFns.svgOverlap);
      if (overlap && typeof overlap.overlap_area === 'number') result.part1.svg_overlap_max_area = Math.max(result.part1.svg_overlap_max_area, overlap.overlap_area);
      result.part1.svg_overlap_samples.push(overlap);
      result.part1.scenarios.push({ index: i + 1, title: titles[i], clicked, playback_text: playback });
    }
    // Step 3 via guided tour: frame 4 / tick 192.
    const openTour = await cdp.evaluate(pageFns.clickByAriaLabel, 'Open Guided Tour');
    await delay(900);
    const goStep3 = await cdp.evaluate(pageFns.clickByAriaLabel, 'Go to step 3');
    await delay(1400);
    const banner3 = await cdp.evaluate(pageFns.bannerState);
    const playback3 = await cdp.evaluate(pageFns.playbackText);
    result.part1.step3 = {
      open_tour: openTour === true, clicked_step3: goStep3 === true,
      banner_heading: banner3 ? banner3.heading : null,
      banner_has_tick192_copy: Boolean(banner3 && /tick\s*192|Frame 4/i.test(banner3.text)),
      playback_text: playback3,
      // Walkthrough step 3 binds keyMomentFrameIndex 4 (0-based index 4 => tick 192);
      // PlaybackBar displays the 1-based current frame number (5/24).
      frame4_tick192: Boolean(playback3 && /frame\s+(4|5)\s*\/\s*24/i.test(playback3) && /tick\s+192/.test(playback3)),
    };
    const closeTour = await cdp.evaluate(pageFns.clickByAriaLabel, 'Close Guided Tour');
    await delay(500);
    result.part1.tour_closed = closeTour === true && (await cdp.evaluate(pageFns.bannerState)) === null;
    // ---- Part 2
    const part2 = { initial: null, after_new_seed: null, custom_seed: null, tiers: {}, trial: null, row3: null, i18n: null, believed: null, canvas_click: null, advanced: null, palette: null };
    const clickedPart2 = await cdp.evaluate(pageFns.clickButtonByExactText, '2 · Unseen Random Lab');
    await delay(900);
    const initial = await cdp.evaluate(pageFns.labReadState);
    part2.initial = initial;
    part2.tab2_clicked = clickedPart2 === true;
    part2.auto_initial_seed_present = Boolean(initial && initial.inputValue && /^\d+$/.test(initial.inputValue) && initial.fingerprint && initial.fingerprint.includes(initial.inputValue));
    part2.advanced_collapsed_by_default = Boolean(initial && initial.advancedToggle && initial.advancedToggle.exists && initial.advancedToggle.expanded === 'false' && !initial.derateSliderPresent);
    // Click New Seed.
    const newSeedClicked = await cdp.evaluate(pageFns.clickNewSeed);
    const changed = await pollUntil(async () => {
      const st = await cdp.evaluate(pageFns.labReadState);
      return st && initial && (st.inputValue !== initial.inputValue || st.fingerprint !== initial.fingerprint) ? st : null;
    }, 5000, 250);
    part2.after_new_seed = { clicked: newSeedClicked === true, changed: Boolean(changed), input_value: changed ? changed.inputValue : null, fingerprint: changed ? changed.fingerprint : null };
    // Custom seed 20270101 with the Dynamic tier explicitly selected (deterministic Node hash compare).
    await cdp.evaluate(pageFns.clickTier, 'dynamic');
    await delay(500);
    const setSeedOk = await cdp.evaluate(pageFns.setSeedInputValue, '20270101');
    await delay(300);
    const applyClicked = await cdp.evaluate(pageFns.clickApplySeed);
    const applied = { ok: setSeedOk === true && applyClicked === true, setSeedOk, applyClicked };
    await delay(900);
    const afterCustom = await cdp.evaluate(pageFns.labReadState);
    const expectCustom = mod.lab.generateStochasticScenario('dynamic', 20270101);
    const expectCustomHash = expectCustom.fingerprint.slice(-8);
    part2.custom_seed = {
      applied,
      input_value: afterCustom ? afterCustom.inputValue : null,
      fingerprint: afterCustom ? afterCustom.fingerprint : null,
      contains_seed: Boolean(afterCustom && afterCustom.fingerprint && afterCustom.fingerprint.includes('20270101')),
      tier_pressed: afterCustom ? afterCustom.tierPressed : null,
      node_dynamic_hash_tail: expectCustomHash,
      hash_matches_node: Boolean(afterCustom && afterCustom.fingerprint && afterCustom.fingerprint.toLowerCase().includes(expectCustomHash)),
    };
    // Switch all 3 tiers calm -> dynamic -> storm.
    for (const tier of TIERS) {
      const clickedTier = await cdp.evaluate(pageFns.clickTier, tier);
      await delay(800);
      const st = await cdp.evaluate(pageFns.labReadState);
      part2.tiers[tier] = { clicked: clickedTier === true, fingerprint: st ? st.fingerprint : null, input_value: st ? st.inputValue : null, tier_pressed: st ? st.tierPressed : null, contains_seed: Boolean(st && st.fingerprint && st.fingerprint.includes('20270101')) };
    }
    // Storm + 20270101 hash vs Node for row #3 later.
    const storm20270101 = mod.lab.generateStochasticScenario('storm', 20270101);
    part2.tiers.storm.hash_matches_node = Boolean(part2.tiers.storm.fingerprint && part2.tiers.storm.fingerprint.toLowerCase().includes(storm20270101.fingerprint.slice(-8)));
    // Comparator scrambled_v22c.
    const setComp = await cdp.evaluate(pageFns.setComparator, 'scrambled_v22c');
    await delay(400);
    const stComp = await cdp.evaluate(pageFns.labReadState);
    part2.comparator = { set: setComp === true, value: stComp ? stComp.comparatorValue : null, options: stComp ? stComp.comparatorOptions : [] };
    // Run 10 Unseen Seeds.
    const runClicked = await cdp.evaluate(pageFns.clickRunTrial);
    const trialDone = await pollUntil(async () => {
      const st = await cdp.evaluate(pageFns.labReadState);
      return st && st.rowCount === 10 && st.hasWinRate && st.hasAggregateLine ? st : null;
    }, 120000, 600);
    part2.trial = {
      clicked: runClicked === true,
      completed: Boolean(trialDone),
      row_count: trialDone ? trialDone.rowCount : 0,
      row_labels_sample: trialDone ? trialDone.rowLabels.slice(0, 3) : [],
      has_win_rate: trialDone ? trialDone.hasWinRate : false,
      has_aggregate_line: trialDone ? trialDone.hasAggregateLine : false,
      has_zero_violations: trialDone ? trialDone.hasZeroViolations : false,
      visible_buttons_after_run: trialDone ? trialDone.visibleButtons : null,
      visible_range_inputs_after_run: trialDone ? trialDone.visibleRangeInputs : null,
    };
    // Click row #3 (index 2) -> exact seed 20270103 loads.
    const rowLabel = await cdp.evaluate(pageFns.clickRowByIndex, 2);
    await delay(900);
    const afterRow = await cdp.evaluate(pageFns.labReadState);
    const expectRow = mod.lab.generateStochasticScenario('storm', 20270103);
    part2.row3 = {
      clicked_label: rowLabel,
      expected_seed: 20270103,
      input_value: afterRow ? afterRow.inputValue : null,
      fingerprint: afterRow ? afterRow.fingerprint : null,
      seed_loaded: Boolean(afterRow && afterRow.inputValue === '20270103' && afterRow.fingerprint && afterRow.fingerprint.includes('20270103')),
      hash_matches_node: Boolean(afterRow && afterRow.fingerprint && afterRow.fingerprint.toLowerCase().includes(expectRow.fingerprint.slice(-8))),
      rows_still_visible: afterRow ? afterRow.rowCount : 0,
    };
    // EN <-> VI toggle & minimalism UI labels.
    const clickVI = await cdp.evaluate(pageFns.clickButtonByExactText, 'VI');
    await delay(700);
    const viText = await cdp.evaluate(pageFns.bodyText);
    const viSeen = typeof viText === 'string' && viText.includes('Đấu trường Ngẫu nhiên') && (viText.includes('Trọng số xáo trộn') || viText.includes('Hạt ngẫu nhiên'));
    const clickEN = await cdp.evaluate(pageFns.clickButtonByExactText, 'EN');
    await delay(700);
    const enText = await cdp.evaluate(pageFns.bodyText);
    const enSeen = typeof enText === 'string' && enText.includes('Unseen Random Lab') && enText.includes('Paper Replay');
    part2.i18n = { clicked_vi: clickVI === true, vi_seen: viSeen, clicked_en: clickEN === true, en_seen: enSeen };
    // True <-> Believed toggle.
    const believedClick = await cdp.evaluate(pageFns.clickButtonByExactText, 'AI Believed State (g14)');
    await delay(500);
    const believedAfter = await cdp.evaluate(pageFns.believedPressed);
    const trueClick = await cdp.evaluate(pageFns.clickButtonByExactText, 'True Environment');
    await delay(400);
    const trueAfter = await cdp.evaluate(pageFns.truePressed);
    part2.believed = { believed_clicked: believedClick === true, believed_pressed_after: believedAfter, true_clicked: trueClick === true, true_pressed_after: trueAfter };
    // Advanced collapsed check was done before; now expand and verify sliders appear, then collapse again.
    const advBefore = await cdp.evaluate(pageFns.labReadState);
    const advClick = await cdp.evaluate(pageFns.clickToggleAdvanced);
    await delay(500);
    const advOpen = await cdp.evaluate(pageFns.labReadState);
    const advClick2 = await cdp.evaluate(pageFns.clickToggleAdvanced);
    await delay(400);
    const advClosed = await cdp.evaluate(pageFns.labReadState);
    part2.advanced = {
      collapsed_initially: Boolean(advBefore && !advBefore.derateSliderPresent),
      expand_clicked: advClick === true,
      expanded_slider_present: Boolean(advOpen && advOpen.derateSliderPresent),
      expanded_flag: advOpen ? advOpen.advancedToggle.expanded : null,
      collapse_clicked: advClick2 === true,
      re_collapsed: Boolean(advClosed && !advClosed.derateSliderPresent),
    };
    // Canvas outage click (live) in lab mode. Playback stays RUNNING so the
    // stage snapshot refreshes after the click; the clicked node must be an
    // UP node before the click and its manual outage must persist after the
    // next scheduled rotation interval.
    const wasPlaying = await cdp.evaluate(pageFns.existsButtonExactText, 'Pause');
    if (!wasPlaying) { await cdp.evaluate(pageFns.clickByAriaLabel, 'Play'); await delay(450); }
    const isPlayingNow = await cdp.evaluate(pageFns.existsButtonExactText, 'Pause');
    const scrollInfo = await cdp.evaluate(pageFns.scrollCanvasIntoView);
    await delay(450);
    let rect = await cdp.evaluate(pageFns.canvasRect);
    let canvasSuccess = false;
    let attempts = 0;
    let clickedNodeId = null;
    let beforeClick = null;
    let afterClick = null;
    let settledCount = null;
    const triedPoints = [];
    const attemptDiags = [];
    if (rect && rect.width > 0) {
      // Geometry-derived tile centers for this lab world's N (ArbitrationStage N>8 grid).
      const row3Scenario = mod.lab.generateStochasticScenario('storm', 20270103);
      const nTiles = row3Scenario.N;
      const cols = nTiles <= 16 ? 4 : 8;
      const rowsN = Math.ceil(nTiles / cols);
      const tileGap = nTiles > 32 ? 2 : 3;
      const tileCenterFor = (r, col, row) => {
        const gap = 14; const pad = 14; const zoneY0 = 38; const zoneY1 = Math.max(zoneY0 + 90, r.height - 38);
        const totalW = Math.max(220, r.width - pad * 2);
        const leftW = totalW * 0.26; const gateW = totalW * 0.17;
        const rightW = Math.max(130, totalW - leftW - gateW - gap * 2);
        const rightX = pad + leftW + gap + gateW + gap;
        const gridX0 = rightX + 10; const gridY0 = zoneY0 + 30;
        const gridX1 = rightX + rightW - 10; const gridY1 = zoneY1 - 10;
        const gridW = gridX1 - gridX0; const gridH = gridY1 - gridY0;
        const cellW = (gridW - (cols - 1) * tileGap) / cols;
        const cellH = (gridH - (rowsN - 1) * tileGap) / rowsN;
        const tile = Math.max(6, Math.min(cellW, cellH));
        const totalTW = cols * tile + (cols - 1) * tileGap;
        const totalTH = rowsN * tile + (rowsN - 1) * tileGap;
        const originX = gridX0 + (gridW - totalTW) / 2;
        const originY = gridY0 + (gridH - totalTH) / 2;
        return { x: r.x + originX + col * (tile + tileGap) + tile / 2, y: r.y + originY + row * (tile + tileGap) + tile / 2 };
      };
      const candidates = [];
      for (let id = 0; id < nTiles; id += 1) {
        const row = Math.floor(id / cols);
        const col = id % cols;
        candidates.push({ id, row, col });
      }
      candidates.sort((a, b) => (Math.abs(a.row - rowsN / 2) + Math.abs(a.col - cols / 2)) - (Math.abs(b.row - rowsN / 2) + Math.abs(b.col - cols / 2)));
      for (const cnd of candidates) {
        if (attempts >= 20 || canvasSuccess) break;
        rect = await cdp.evaluate(pageFns.canvasRect);
        if (!rect) break;
        const before = await cdp.evaluate(pageFns.outagePressedCount);
        const label = `Toggle outage for node ${cnd.id}`;
        if (before.pressed_indices.includes(label)) continue; // currently scheduled-down: pick an up node
        const pt = tileCenterFor(rect, cnd.col, cnd.row);
        const at = await cdp.evaluate(pageFns.elementAtPoint, { x: pt.x, y: pt.y });
        await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: pt.x, y: pt.y, buttons: 0 });
        await delay(60);
        const hover = await cdp.evaluate(pageFns.canvasHoverState);
        await cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: pt.x, y: pt.y, button: 'left', buttons: 1, clickCount: 1 });
        await cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: pt.x, y: pt.y, button: 'left', buttons: 1, clickCount: 1 });
        attempts += 1;
        await delay(420);
        const after = await cdp.evaluate(pageFns.outagePressedCount);
        const nowPressed = after.pressed_indices.includes(label);
        triedPoints.push({ label, nodeId: cnd.id, row: cnd.row, col: cnd.col, x: Math.round(pt.x), y: Math.round(pt.y) });
        attemptDiags.push({
          label, nodeId: cnd.id, elementAtPoint: at && at.element ? at.element.tag : null,
          hoverCursorPointer: hover ? hover.cursorPointer : null,
          before_pressed: before.pressed_true_count, after_pressed: after.pressed_true_count,
          node_pressed_after: nowPressed,
        });
        if (nowPressed) {
          // Persistence across a scheduled rotation interval (>= 1.2s) proves the
          // manual outage was attached to the node (rotation alone would clear it).
          await delay(1200);
          const settled = await cdp.evaluate(pageFns.outagePressedCount);
          if (settled.pressed_indices.includes(label)) {
            canvasSuccess = true;
            clickedNodeId = cnd.id;
            beforeClick = before;
            afterClick = after;
            settledCount = settled;
            break;
          }
        }
      }
    }
    let method = canvasSuccess ? 'canvas_mouse_click' : null;
    if (!canvasSuccess) {
      // Honest DOM fallback on the accessible node button (same toggle path).
      const before = await cdp.evaluate(pageFns.outagePressedCount);
      const candidates = [];
      for (let id = 0; id < (before ? before.total_toggle_buttons : 0); id += 1) {
        if (!before.pressed_indices.includes(`Toggle outage for node ${id}`)) candidates.push(id);
      }
      for (const id of candidates.slice(0, 3)) {
        const clickedDom = await cdp.evaluate(pageFns.clickToggleNodeButton, id);
        await delay(500);
        const after = await cdp.evaluate(pageFns.outagePressedCount);
        if (clickedDom === true && after.pressed_indices.includes(`Toggle outage for node ${id}`)) {
          await delay(1200);
          const settled = await cdp.evaluate(pageFns.outagePressedCount);
          if (settled.pressed_indices.includes(`Toggle outage for node ${id}`)) {
            method = 'dom_accessible_toggle_button_fallback_after_canvas_misses';
            clickedNodeId = id; beforeClick = before; afterClick = after; settledCount = settled;
            break;
          }
        }
      }
      if (!method) method = 'failed';
    }
    part2.canvas_click = {
      method,
      playing_before_click: isPlayingNow === true,
      scroll_info: scrollInfo,
      node_id: clickedNodeId,
      initial: beforeClick,
      after_click: afterClick,
      settled_after_1_2s: settledCount,
      attempts,
      tried_points_sample: triedPoints.slice(0, 5),
      attempt_diags_sample: attemptDiags.slice(0, 5),
      toggled_live: Boolean(canvasSuccess || method?.startsWith('dom_accessible')),
      pass: Boolean(canvasSuccess),
    };
    // Palette audit (live DOM/SVG + static source text).
    const palette = await cdp.evaluate(pageFns.paletteAudit);
    const staticFiles = [
      'src/components/BrainInspector.tsx', 'src/components/ArbitrationStage.tsx', 'src/components/TelemetryStrip.tsx',
      'src/components/PolicyRacePanel.tsx', 'src/components/TopBar.tsx', 'src/components/WalkthroughBanner.tsx',
      'src/components/StochasticLabPanel.tsx', 'src/index.css',
    ];
    const bannedRe = /#818cf8|#6366f1|#8b5cf6|168,\s*85,\s*247|drop-shadow|#38bdf8|#0ea5e9|bg-sky-|text-sky-|border-sky-|ring-sky-/i;
    const staticHits = [];
    for (const rel of staticFiles) {
      const abs = path.join(webDemoRoot, rel);
      if (!fs.existsSync(abs)) { staticHits.push({ file: rel, hit: 'missing' }); continue; }
      const txt = fs.readFileSync(abs, 'utf8');
      const m = txt.match(bannedRe);
      if (m) staticHits.push({ file: rel, hit: m[0] });
    }
    part2.palette = {
      live: palette,
      static_banned_hits: staticHits,
      pass: palette && palette.brain_svg_found && palette.banned_hit_count === 0 && palette.drop_shadow_inline_count === 0 && palette.banned_style_hit_count === 0 && staticHits.length === 0,
    };
    await delay(300);
    result.console_error_count = counters.consoleErrors.length;
    result.pageerror_count = counters.pageErrors.length;
    result.failed_app_request_count = counters.failedApp.length;
    result.favicon_404_count = counters.favicon404.length;
    result.console_error_samples = counters.consoleErrors.slice(0, 5);
    result.pageerror_samples = counters.pageErrors.slice(0, 5);
    result.failed_app_request_samples = counters.failedApp.slice(0, 8);
    result.browser_cdp_status = 'connected';
    result.part1_pass = Object.values(result.part1.pills).every(Boolean)
      && result.part1.scenarios.every((s) => s.clicked && s.playback_text)
      && result.part1.svg_overlap_max_area === 0
      && result.part1.step3.clicked_step3 && result.part1.step3.frame4_tick192;
    result.part2_pass = part2.tab2_clicked && part2.auto_initial_seed_present && part2.advanced_collapsed_by_default
      && part2.after_new_seed.changed && part2.custom_seed.contains_seed && part2.custom_seed.hash_matches_node
      && TIERS.every((t) => part2.tiers[t].clicked && part2.tiers[t].contains_seed)
      && part2.tiers.storm.hash_matches_node
      && part2.comparator.set && part2.comparator.value === 'scrambled_v22c'
      && part2.trial.clicked && part2.trial.completed && part2.trial.row_count === 10 && part2.trial.has_win_rate && part2.trial.has_aggregate_line && part2.trial.has_zero_violations
      && part2.row3.seed_loaded && part2.row3.hash_matches_node && part2.row3.rows_still_visible === 10
      && part2.i18n.clicked_vi && part2.i18n.vi_seen && part2.i18n.clicked_en && part2.i18n.en_seen
      && part2.believed.believed_pressed_after === 'true' && part2.believed.true_pressed_after === 'true'
      && part2.advanced.collapsed_initially && part2.advanced.expand_clicked && part2.advanced.expanded_slider_present && part2.advanced.re_collapsed
      && part2.canvas_click.pass && part2.palette.pass;
    result.part2 = part2;
    result.pass = result.console_error_count === 0 && result.pageerror_count === 0 && result.failed_app_request_count === 0
      && result.weights_badge_55c14de8_seen && result.weights_params_6023_seen
      && result.tabs.part1_exists && result.tabs.part2_exists
      && result.part1_pass && result.part2_pass;
    if (!result.pass) {
      const parts = [];
      if (!result.part1_pass) parts.push('part1 checks failed');
      if (!result.part2_pass) parts.push('part2 checks failed');
      if (result.console_error_count !== 0) parts.push(`console.error=${result.console_error_count}`);
      if (result.pageerror_count !== 0) parts.push(`pageerror=${result.pageerror_count}`);
      if (result.failed_app_request_count !== 0) parts.push(`failedApp=${result.failed_app_request_count}`);
      defects.push(`CDP audit failed: ${parts.join('; ')}`);
    }
  } catch (err) {
    result.browser_cdp_status = `failed: ${err && err.message ? err.message : String(err)}`;
    result.error = String(err && err.stack ? err.stack : err).slice(0, 2500);
    result.pass = false;
    defects.push(`CDP audit error: ${result.browser_cdp_status}`);
  } finally {
    if (cdp) { try { await cdp.send('Browser.close', {}, 3000); } catch { /* ignore */ } cdp.close(); }
    if (browserProc) {
      try { browserProc.kill(); } catch { /* ignore */ }
      await delay(500);
      try { if (!browserProc.killed) browserProc.kill('SIGKILL'); } catch { /* ignore */ }
    }
    if (profileDir) { try { fs.rmSync(profileDir, { recursive: true, force: true }); } catch { /* ignore */ } result.profile_removed = !fs.existsSync(profileDir); }
    if (server) {
      await new Promise((resolve) => {
        let done = false;
        const finish = () => { if (!done) { done = true; resolve(); } };
        try {
          if (!server.listening) { finish(); return; }
          server.close(finish);
          if (typeof server.closeAllConnections === 'function') { try { server.closeAllConnections(); } catch { /* ignore */ } }
          setTimeout(finish, 3000).unref();
        } catch { finish(); }
      });
    }
  }
  return result;
}

// ---------------------------------------------------------------- main
async function main() {
  const inputs = {
    script: { path: relPosix(SCRIPT_PATH), ...fileInfo(SCRIPT_PATH) },
    weights: { path: 'web_demo/public/models/v22c_pilot_best.json', ...fileInfo(WEIGHTS_PATH), expected_sha256: EXPECTED_MODEL_SHA256 },
    manifest: { path: 'web_demo/public/traces/manifest.json', ...fileInfo(MANIFEST_PATH) },
    stochasticLab: { path: 'web_demo/src/engine/stochasticLab.ts', ...fileInfo(path.join(webDemoRoot, 'src', 'engine', 'stochasticLab.ts')) },
    sandboxEnv: { path: 'web_demo/src/engine/sandboxEnv.ts', ...fileInfo(path.join(webDemoRoot, 'src', 'engine', 'sandboxEnv.ts')) },
    stochasticPanel: { path: 'web_demo/src/components/StochasticLabPanel.tsx', ...fileInfo(path.join(webDemoRoot, 'src', 'components', 'StochasticLabPanel.tsx')) },
  };
  const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
  const weights = JSON.parse(fs.readFileSync(WEIGHTS_PATH, 'utf8'));
  const rangesAgg = {};
  for (const tier of TIERS) {
    rangesAgg[tier] = {
      N: { min: Infinity, max: -Infinity }, bCap: { min: Infinity, max: -Infinity },
      baseRho: { min: Infinity, max: -Infinity }, pLoss: { min: Infinity, max: -Infinity },
      outageWaves: { min: Infinity, max: -Infinity }, burstWaves: { min: Infinity, max: -Infinity },
      deratingWaves: { min: Infinity, max: -Infinity }, avg_load_ratio_max: 0,
      storm_outage_fraction: { min: Infinity, max: -Infinity },
    };
  }
  const report = {
    schema: 'v21_stochastic_150seed_receipt_v1',
    generated_utc: new Date().toISOString(),
    wall_s: null,
    quick_mode: QUICK,
    count_per_tier: COUNT,
    inputs,
    generator: { ranges_observed: rangesAgg, uniqueness: {}, determinism: {}, seed_norm: {}, defects: [] },
    scramble: null,
    empirical_150seed: { matrix: {}, spot_m1: null, determinism: null, async_check: null },
    crn_and_invariants: [],
    browser_cdp: null,
    defects: GRADER_DEFECTS,
    warnings: GRADER_WARNINGS,
    pass: false,
  };
  let cdpResult = null;
  let bundlePath = null;
  let basePass = false;
  try {
    bundlePath = buildLabBundle();
    const mod = await import(`${pathToFileURL(bundlePath).href}?t=${Date.now()}`);
    // S1 generator audit (also verify determinism + uniqueness).
    const genDefects = [];
    const genPerTier = {};
    for (const tier of TIERS) {
      const start = TIER_START[tier];
      const fps = new Set();
      const paramSigs = new Set();
      let determinismOk = true;
      for (let i = 0; i < COUNT; i += 1) {
        const seed = start + i;
        const sc = mod.lab.generateStochasticScenario(tier, seed);
        validateScenario(sc, tier, seed, rangesAgg, genDefects);
        const sc2 = mod.lab.generateStochasticScenario(tier, seed);
        if (JSON.stringify(sc) !== JSON.stringify(sc2)) determinismOk = false;
        fps.add(sc.fingerprint);
        paramSigs.add(JSON.stringify({ N: sc.N, cond: sc.cond, bCap: sc.bCap, baseRho: sc.baseRho, pLoss: sc.pLoss, schedule: sc.schedule }));
      }
      const negNorm = mod.lab.generateStochasticScenario(tier, -1);
      const maxNorm = mod.lab.generateStochasticScenario(tier, 4294967295);
      const seedNormOk = JSON.stringify(negNorm) === JSON.stringify(maxNorm);
      if (!seedNormOk) genDefects.push(`${tier}: seed normalization -1 != 4294967295`);
      if (!determinismOk) genDefects.push(`${tier}: scenario determinism failed`);
      if (fps.size !== COUNT) genDefects.push(`${tier}: unique fingerprints ${fps.size} != ${COUNT}`);
      const paramUnique = paramSigs.size;
      if (paramUnique < Math.max(1, COUNT - 2)) genDefects.push(`${tier}: distinct parameter tuples ${paramUnique} too low`);
      genPerTier[tier] = { seeds: `${start}..${start + COUNT - 1}`, unique_fingerprints: fps.size, distinct_parameter_tuples: paramUnique, determinism_ok: determinismOk, seed_norm_ok: seedNormOk };
    }
    for (const m of genDefects) defect(m);
    report.generator = { ranges_observed: rangesAgg, uniqueness: genPerTier, determinism: genPerTier, seed_norm: { pass: genDefects.every((m) => !String(m).includes('seed normalization')) }, defects: genDefects };
    process.stdout.write(`[v21] S1 generator: ${genDefects.length} defects (${COUNT} seeds/tier)\n`);
    // S2 scramble.
    report.scramble = testScramble(mod, weights, GRADER_DEFECTS);
    process.stdout.write(`[v21] S2 scramble: pass=${report.scramble.pass} changed=${(report.scramble.changed_fraction * 100).toFixed(2)}% params=${report.scramble.params_scrambled}\n`);
    // S3 trial matrix.
    const tm = await testTrialMatrix(mod, weights, GRADER_DEFECTS);
    report.empirical_150seed.matrix = tm.matrix;
    report.empirical_150seed.spot_m1 = tm.spotM1;
    report.empirical_150seed.determinism = tm.determinism;
    report.empirical_150seed.async_check = tm.asyncCheck;
    // S4 CRN + invariants spot.
    report.crn_and_invariants = testCrnAndInvariants(mod, weights, GRADER_DEFECTS);
    process.stdout.write(`[v21] S4 CRN/invariants: ${report.crn_and_invariants.filter((r) => r.pass).length}/${report.crn_and_invariants.length} pass\n`);
    // Empirical gate summary (computed from uncensored cells; no censoring).
    const cellOf = (tier, comparator) => tm.matrix[tier] && tm.matrix[tier][comparator];
    const empiricalGates = {
      calm_zero_harm_no_invariant_or_runaway: TIERS && MAIN_COMPARATORS.every((c) => cellOf('calm', c) && cellOf('calm', c).total_violations === 0 && cellOf('calm', c).pass),
      dynamic_beats_fixed_c2: Boolean(cellOf('dynamic', 'fixed_c2') && cellOf('dynamic', 'fixed_c2').mean_delta_sla < 0 && cellOf('dynamic', 'fixed_c2').wins > cellOf('dynamic', 'fixed_c2').losses),
      dynamic_beats_scrambled: Boolean(cellOf('dynamic', 'scrambled_v22c') && cellOf('dynamic', 'scrambled_v22c').mean_delta_sla < 0 && cellOf('dynamic', 'scrambled_v22c').wins > cellOf('dynamic', 'scrambled_v22c').losses),
      storm_beats_fixed_c2: Boolean(cellOf('storm', 'fixed_c2') && cellOf('storm', 'fixed_c2').mean_delta_sla < 0 && cellOf('storm', 'fixed_c2').wins > cellOf('storm', 'fixed_c2').losses),
      storm_beats_scrambled: Boolean(cellOf('storm', 'scrambled_v22c') && cellOf('storm', 'scrambled_v22c').mean_delta_sla < 0 && cellOf('storm', 'scrambled_v22c').wins > cellOf('storm', 'scrambled_v22c').losses),
      storm_trust_on_beats_trust_off: Boolean(cellOf('storm', 'v22c_trust_off') && cellOf('storm', 'v22c_trust_off').mean_delta_sla < 0 && cellOf('storm', 'v22c_trust_off').wins > cellOf('storm', 'v22c_trust_off').losses),
    };
    report.empirical_150seed.gates = empiricalGates;
    for (const [k, v] of Object.entries(empiricalGates)) if (!v) warn(`empirical gate ${k} not satisfied on this run (recorded honestly)`);
    basePass = GRADER_DEFECTS.length === 0 && report.scramble.pass
      && report.crn_and_invariants.every((r) => r.pass)
      && Object.values(tm.matrix).every((row) => Object.values(row).every((c) => c.pass))
      && Object.values(tm.spotM1).every((c) => c.pass)
      && tm.determinism.pass && tm.asyncCheck.pass
      && genDefects.length === 0;
    // S5 browser CDP.
    cdpResult = await testBrowserCdp(mod, weights, manifest, GRADER_DEFECTS);
    report.browser_cdp = cdpResult;
    report.wall_s = (performance.now() - T0) / 1000;
    report.pass = basePass && (SKIP_CDP ? false : cdpResult.pass === true);
  } catch (err) {
    defect(`verifier error: ${err && err.stack ? err.stack : err}`);
    report.wall_s = (performance.now() - T0) / 1000;
    report.error = String(err && err.stack ? err.stack : err).slice(0, 3000);
    report.pass = false;
  } finally {
    try { fs.rmSync(BUILD_DIR, { recursive: true, force: true }); } catch { /* ignore */ }
  }
  report.wall_s = report.wall_s === null ? (performance.now() - T0) / 1000 : report.wall_s;
  report.generated_utc = new Date().toISOString();
  report.defects = GRADER_DEFECTS;
  report.warnings = GRADER_WARNINGS;
  report.pass = report.pass === true && GRADER_DEFECTS.length === 0;
  report.temp_build_removed = !fs.existsSync(BUILD_DIR);
  if (report.error) basePass = false;

  // Write 150-seed receipt (S1-S4) and combined 150-seed + CDP receipt.
  const receipt150 = {
    schema: 'v21_stochastic_150seed_receipt_v1',
    generated_utc: report.generated_utc,
    wall_s: report.wall_s,
    quick_mode: QUICK,
    count_per_tier: COUNT,
    inputs,
    generator: report.generator,
    scramble: report.scramble,
    empirical_150seed: report.empirical_150seed,
    crn_and_invariants: report.crn_and_invariants,
    defects: report.defects.filter((d) => !String(d).startsWith('CDP audit')),
    warnings: GRADER_WARNINGS,
    pass: basePass === true,
  };
  const receipt150Sha = sha256Hex(Buffer.from(JSON.stringify(receipt150)));
  const receiptCdp = {
    schema: 'v21_stochastic_and_cdp_receipt_v1',
    generated_utc: report.generated_utc,
    wall_s: report.wall_s,
    quick_mode: QUICK,
    count_per_tier: COUNT,
    inputs,
    empirical_150seed_summary: {
      receipt_path: 'web_demo/reports/v21_stochastic_150seed_receipt.json',
      receipt_self_sha256: receipt150Sha,
      gates: report.empirical_150seed.gates,
      matrix: Object.fromEntries(TIERS.map((tier) => [tier, Object.fromEntries(MAIN_COMPARATORS.map((c) => {
        const cell = report.empirical_150seed.matrix[tier] ? report.empirical_150seed.matrix[tier][c] : null;
        return [c, cell ? { wins: cell.wins, ties: cell.ties, losses: cell.losses, winRate: cell.winRate, mean_delta_sla: cell.mean_delta_sla, median_delta_sla: cell.median_delta_sla, p95_delta_sla: cell.p95_delta_sla, total_violations: cell.total_violations, walls_s: cell.walls_s, pass: cell.pass } : null];
      }))])),
      scramble_pass: report.scramble ? report.scramble.pass : false,
      crn_and_invariants_pass: report.crn_and_invariants.every((r) => r.pass),
    },
    browser_cdp: report.browser_cdp,
    browser_cdp_pass: Boolean(report.browser_cdp && report.browser_cdp.pass === true),
    ui_minimalism_verified: Boolean(report.browser_cdp && report.browser_cdp.part2 && report.browser_cdp.part2.palette && report.browser_cdp.part2.palette.pass && report.browser_cdp.part2.advanced && report.browser_cdp.part2.advanced.collapsed_initially),
    defects: report.defects,
    warnings: report.warnings,
    pass: report.pass,
  };
  fs.writeFileSync(RECEIPT_150, JSON.stringify(receipt150, null, 2) + '\n', 'utf8');
  fs.writeFileSync(RECEIPT_CDP, JSON.stringify(receiptCdp, null, 2) + '\n', 'utf8');
  const final150 = fileInfo(RECEIPT_150);
  const finalCdp = fileInfo(RECEIPT_CDP);
  console.log(JSON.stringify({
    ok: report.pass,
    wall_s: Number(report.wall_s.toFixed(3)),
    quick: QUICK,
    cdp_skipped: SKIP_CDP,
    receipt_150: { path: relPosix(RECEIPT_150), bytes: final150.bytes, sha256: final150.sha256 },
    receipt_cdp: { path: relPosix(RECEIPT_CDP), bytes: finalCdp.bytes, sha256: finalCdp.sha256 },
    empirical_gates: report.empirical_150seed.gates,
    table: Object.fromEntries(TIERS.map((tier) => [tier, Object.fromEntries(MAIN_COMPARATORS.map((c) => {
      const cell = report.empirical_150seed.matrix[tier] ? report.empirical_150seed.matrix[tier][c] : null;
      return [c, cell ? `${cell.wins}W/${cell.ties}T/${cell.losses}L mean=${cell.mean_delta_sla.toFixed(4)} med=${cell.median_delta_sla.toFixed(4)} p95=${cell.p95_delta_sla.toFixed(4)} viol=${cell.total_violations}` : 'missing'];
    }))])),
    defects_count: report.defects.length,
    defects: report.defects.slice(0, 10),
    warnings_count: report.warnings.length,
    warnings: report.warnings.slice(0, 10),
  }, null, 2));
  process.exit(report.pass ? 0 : 1);
}

main();
