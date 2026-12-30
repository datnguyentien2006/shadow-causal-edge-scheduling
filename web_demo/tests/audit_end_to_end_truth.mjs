#!/usr/bin/env node
// audit_end_to_end_truth.mjs — Adversarial end-to-end truth audit (Wave 3).
//
// Compiles the ACTUAL TypeScript modules (engine + simulation controller +
// walkthrough steps + translations) with Vite's bundled esbuild into a
// temporary web_demo/.parity_build/ directory (unique entry/bundle names,
// always removed in `finally`), imports the bundle, and executes five
// suites against the REAL SandboxEnv / ShadowNetV2Engine / replay bundles:
//
//   Suite 1 — Counterfactual AI causality (zero-head ablation bit-exactness
//             vs RPQ, sign-flip perturbation, 3x amplification vs the Safe
//             Trust-Region) + a cadence-unit probe (sandbox tick vs Python
//             macro semantics).
//   Suite 2 — Backlog-vs-fresh physical polarity and the fault-response
//             matrix (burst isolation, single-node outage, derating 0.55,
//             Cond-B finite buffer, shadow-observer causal non-cheating).
//   Suite 3 — Long-horizon stress: all 4 SANDBOX_PRESETS at 192 and 1024
//             macros, plus the full N x cond x 7-arm sweep at 512 macros.
//   Suite 4 — Replay bundle + interpolation truth audit (live TS parity on
//             all decision frames, dense 20x interpolation, key moments,
//             walkthrough story facts, replay_04 honesty).
//   Suite 5 — Local subpath preview-server smoke test over web_demo/dist.
//
// Weights mutations (zero / sign-flip / amplify) are deep-cloned in memory
// via JSON parse/stringify only; mutated weights are NEVER written to disk.
// Only published web_demo bundles/receipts/manifest/model are read; held-out
// split data is never touched. The script always finishes, writes
// web_demo/reports/audit_e2e_truth_receipt.json, and exits 0 when the audit
// completed (even with findings) and nonzero only on crash/setup failure.

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import http from 'node:http';
import { execFileSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';

const T0 = performance.now();
const START_ISO = new Date().toISOString();
const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const webDemoRoot = path.resolve(scriptDir, '..');
const repoRoot = path.resolve(webDemoRoot, '..');

const BUILD_DIR = path.join(webDemoRoot, '.parity_build');
const BUILD_STAMP = `${process.pid}_${Date.now()}`;
const ENTRY_PATH = path.join(BUILD_DIR, `entry_e2e_${BUILD_STAMP}.ts`);
const BUNDLE_PATH = path.join(BUILD_DIR, `bundle_e2e_${BUILD_STAMP}.mjs`);
const RECEIPT_PATH = path.join(webDemoRoot, 'reports', 'audit_e2e_truth_receipt.json');
const WEIGHTS_PATH = path.join(webDemoRoot, 'public', 'models', 'v22c_pilot_best.json');
const MANIFEST_PATH = path.join(webDemoRoot, 'public', 'traces', 'manifest.json');
const TRACES_DIR = path.join(webDemoRoot, 'public', 'traces');
const DIST_DIR = path.join(webDemoRoot, 'dist');
const DIST_INDEX = path.join(DIST_DIR, 'index.html');
const W1_MATRIX_PATH = path.join(webDemoRoot, 'reports', 'audit_w1_semantic_contract_matrix.json');
const PREFIX = '/shadow-causal-edge-scheduling/';

const ENGINE_SRC_FILES = [
  'web_demo/src/engine/index.ts', 'web_demo/src/engine/types.ts', 'web_demo/src/engine/rpq.ts',
  'web_demo/src/engine/shadowNetV2.ts', 'web_demo/src/engine/replayTypes.ts',
  'web_demo/src/engine/sandboxEnv.ts', 'web_demo/src/engine/shadowRace.ts',
];
const CONTROLLER_REL = 'web_demo/src/hooks/useSimulationController.ts';
const WALK_REL = 'web_demo/src/walkthrough/walkthroughSteps.ts';
const TRANS_REL = 'web_demo/src/i18n/translations.ts';
const SANDBOX_REL = 'web_demo/src/engine/sandboxEnv.ts';
const SHADOWNET_REL = 'web_demo/src/engine/shadowNetV2.ts';

// ------------------------------------------------------------------ helpers
function sha256Hex(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}
function fin(x, fallback = 0) {
  const v = typeof x === 'number' ? x : Number(x);
  return Number.isFinite(v) ? v : fallback;
}
function relPosix(abs) {
  return path.relative(repoRoot, abs).split(path.sep).join('/');
}
function fileInfo(abs) {
  const rel = relPosix(abs);
  if (!fs.existsSync(abs) || !fs.statSync(abs).isFile()) {
    return { path: rel, missing: true, sha256: null, bytes: null };
  }
  const buf = fs.readFileSync(abs);
  return { path: rel, missing: false, sha256: sha256Hex(buf), bytes: buf.length };
}
function readTextRel(rel) {
  const abs = path.join(repoRoot, rel);
  return fs.existsSync(abs) ? fs.readFileSync(abs, 'utf8') : '';
}
function lineOf(text, needle) {
  const idx = text.indexOf(needle);
  if (idx < 0) return null;
  const line = text.slice(0, idx).split('\n').length;
  const snippet = (text.split('\n')[line - 1] || '').trim().slice(0, 240);
  return { line, snippet };
}
function countNonFinite(value) {
  if (typeof value === 'number') return Number.isFinite(value) ? 0 : 1;
  if (Array.isArray(value)) {
    let n = 0;
    for (const v of value) n += countNonFinite(v);
    return n;
  }
  if (value !== null && typeof value === 'object') {
    let n = 0;
    for (const v of Object.values(value)) n += countNonFinite(v);
    return n;
  }
  return 0;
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
function sanitize(value) {
  if (typeof value === 'number') return Number.isFinite(value) ? value : 1e308;
  if (Array.isArray(value)) return value.map((v) => sanitize(v));
  if (value !== null && typeof value === 'object') {
    const out = {};
    for (const [k, v] of Object.entries(value)) out[k] = sanitize(v);
    return out;
  }
  return value;
}
function pillarErrOf(snap) {
  const p = snap.cumPillars;
  return Math.abs(p.fresh + p.back + p.plrOff + p.plrOn + p.undel - snap.cumSla);
}
function outageArray(n, indices) {
  const a = new Array(n).fill(false);
  for (const i of indices || []) if (i >= 0 && i < n) a[i] = true;
  return a;
}
function faultsFor(kind, n) {
  const base = M.makeDefaultFaults(n);
  if (kind === 'outage_burst') {
    return { ...base, outageNodes: outageArray(n, [0]), backlogBurstActive: true };
  }
  if (kind === 'outage_burst_derated') {
    // Backlog-active STRESS variant: outage + burst + 0.55 derating. At
    // nominal capacity fresh demand fully drains every macro, so even a
    // genuine sign flip cannot move qFresh (no queue divergence to
    // measure). Derating makes fresh queues build, so all four channels
    // (rbEff, qFresh, qBack, slaTotal) genuinely respond to the flip.
    return { ...base, outageNodes: outageArray(n, [0]), backlogBurstActive: true, deratingFactor: 0.55 };
  }
  if (kind === 'outage') {
    return { ...base, outageNodes: outageArray(n, [n === 32 ? 17 : 0]) };
  }
  if (kind === 'burst') return { ...base, backlogBurstActive: true };
  return base;
}

// ------------------------------------------------------------ global state
const findings = [];
const defects = [];
let findingSeq = 0;
function addFinding(severity, title, evidence, files, w1Ref, suite) {
  findingSeq += 1;
  findings.push({
    id: `E2E-${String(findingSeq).padStart(2, '0')}`,
    severity,
    title,
    evidence: String(evidence).slice(0, 4000),
    files: files || [],
    w1_ref: w1Ref || null,
    suite: suite || null,
  });
}
function defect(msg) {
  defects.push(String(msg));
}

let M = null; // compiled TS module namespace
let BASE_WEIGHTS = null;
let cadenceProbeResult = null;
let srcEv = null;

function validateHeadShapes(w) {
  const hr = w && w.head_rb && Array.isArray(w.head_rb.W) && Array.isArray(w.head_rb.W[0])
    ? { W_rows: w.head_rb.W.length, W_cols: w.head_rb.W[0].length, b_len: w.head_rb.b.length }
    : { W_rows: null, W_cols: null, b_len: null };
  const nm = w && w.node_mlp && Array.isArray(w.node_mlp.W2)
    ? { W2_rows: w.node_mlp.W2.length, W2_cols: w.node_mlp.W2[0] ? w.node_mlp.W2[0].length : null, b2_len: w.node_mlp.b2.length }
    : { W2_rows: null, W2_cols: null, b2_len: null };
  const ok = hr.W_rows === 1 && hr.W_cols === 32 && hr.b_len === 1
    && nm.W2_rows === 2 && nm.W2_cols === 24 && nm.b2_len === 2;
  return { ok, head_rb: hr, node_mlp_W2_b2: nm };
}

function mutateWeights(kind) {
  // Deep clone via JSON parse/stringify; NEVER written to disk.
  const w = JSON.parse(JSON.stringify(BASE_WEIGHTS));
  const shapes = validateHeadShapes(w);
  if (!shapes.ok) throw new Error(`unexpected head shapes: ${JSON.stringify(shapes)}`);
  const apply = (fn) => {
    for (let k = 0; k < w.head_rb.W[0].length; k += 1) w.head_rb.W[0][k] = fn(w.head_rb.W[0][k]);
    for (let k = 0; k < w.head_rb.b.length; k += 1) w.head_rb.b[k] = fn(w.head_rb.b[k]);
    for (let r = 0; r < w.node_mlp.W2.length; r += 1) {
      for (let k = 0; k < w.node_mlp.W2[r].length; k += 1) w.node_mlp.W2[r][k] = fn(w.node_mlp.W2[r][k]);
    }
    for (let k = 0; k < w.node_mlp.b2.length; k += 1) w.node_mlp.b2[k] = fn(w.node_mlp.b2[k]);
  };
  if (kind === 'zero') apply(() => 0);
  else if (kind === 'flip') apply((x) => -1 * x);
  else if (kind === 'amp3') apply((x) => 3 * x);
  else if (kind !== 'full') throw new Error(`unknown weight mutation: ${kind}`);
  return w;
}

const ARM_DEFS = [
  { id: 'fixed_c2', policy: 'fixed_c2', trustRegionOn: true, knockoutMode: 'full' },
  { id: 'rpq', policy: 'rpq', trustRegionOn: true, knockoutMode: 'full' },
  { id: 'v22c_cm64', policy: 'v22c_cm64', trustRegionOn: true, knockoutMode: 'full' },
  { id: 'v22c_m1', policy: 'v22c_m1', trustRegionOn: true, knockoutMode: 'full' },
  { id: 'v22c_trust_off', policy: 'v22c_cm64', trustRegionOn: false, knockoutMode: 'full' },
  { id: 'v22c_rb_only', policy: 'v22c_cm64', trustRegionOn: true, knockoutMode: 'rb_only' },
  { id: 'v22c_node_only', policy: 'v22c_cm64', trustRegionOn: true, knockoutMode: 'node_only' },
];
function armDef(id) {
  return ARM_DEFS.find((a) => a.id === id);
}

function makeEnv(spec, opts = {}) {
  const cfg = {
    N: spec.N,
    cond: spec.cond,
    bCap: opts.bCap,
    baseRho: opts.baseRho !== undefined ? opts.baseRho : 0.84,
    telemetryNoiseG14: opts.telemetryNoiseG14 !== undefined ? opts.telemetryNoiseG14 : 0.07,
    seed: opts.seed !== undefined ? opts.seed : 42,
    policy: spec.policy,
    trustRegionOn: spec.trustRegionOn !== undefined ? spec.trustRegionOn : true,
    knockoutMode: spec.knockoutMode || 'full',
    weights: opts.weights !== undefined ? opts.weights : BASE_WEIGHTS,
  };
  const env = new M.SandboxEnv(cfg);
  if (opts.faults) {
    const f = opts.faults;
    const resized = new Array(spec.N).fill(false);
    if (Array.isArray(f.outageNodes)) {
      for (let i = 0; i < Math.min(spec.N, f.outageNodes.length); i += 1) resized[i] = f.outageNodes[i] === true;
    }
    env.setFaults({
      outageNodes: resized,
      outageStormActive: f.outageStormActive === true,
      deratingFactor: typeof f.deratingFactor === 'number' ? f.deratingFactor : 1.0,
      backlogBurstActive: f.backlogBurstActive === true,
    });
  }
  return env;
}

function newAgg() {
  return {
    ticks: 0, nan_inf_ticks: 0, nan_inf_elements: 0, neg_queue_ticks: 0,
    rb_range_ticks: 0, trust_ticks: 0, pillar_ticks: 0, rb_only_ticks: 0, node_only_ticks: 0,
    max_pillar_err: 0, min_queue: 1e308, rb_min: 1e308, rb_max: -1e308, rb_sum: 0,
    worst_age_max: 0, max_trust_violation: 0, max_rb_only_delta: 0, max_node_only_rb_diff: 0,
    samples: { nan_inf: [], neg_queue: [], rb_range: [], trust: [], pillar: [], rb_only: [], node_only: [] },
  };
}
function pushSample(agg, key, sample) {
  if (agg.samples[key].length < 3) agg.samples[key].push(sample);
}
function checkSnap(snap, armSpec, agg) {
  agg.ticks += 1;
  const nf = countNonFinite([
    snap.freshArrival, snap.backfillArrival, snap.g14Rate, snap.rbBase, snap.rbEff,
    snap.trustLow, snap.trustHigh, snap.deltaRb, snap.cumSla, snap.worstAge, snap.meanAge,
    snap.genNew, snap.genBack, snap.delivNew, snap.delivBack, snap.dropsOffline, snap.dropsOnline,
    snap.qFresh, snap.qBack, snap.ageFresh, snap.ageBack, snap.deltaN, snap.deltaB,
    snap.trueOutageMask, snap.believedOutageMask, snap.trueCapRatio,
    snap.cumPillars, snap.instPillars,
  ]);
  agg.nan_inf_elements += nf;
  if (nf > 0) { agg.nan_inf_ticks += 1; pushSample(agg, 'nan_inf', { tick: snap.tick, count: nf }); }
  let minQ = Infinity;
  for (const v of snap.qFresh) minQ = Math.min(minQ, v);
  for (const v of snap.qBack) minQ = Math.min(minQ, v);
  agg.min_queue = Math.min(agg.min_queue, minQ);
  if (minQ < -1e-12) { agg.neg_queue_ticks += 1; pushSample(agg, 'neg_queue', { tick: snap.tick, min_q: fin(minQ) }); }
  agg.rb_min = Math.min(agg.rb_min, snap.rbEff);
  agg.rb_max = Math.max(agg.rb_max, snap.rbEff);
  agg.rb_sum += snap.rbEff;
  if (snap.rbEff < -1e-12 || snap.rbEff > 0.45 + 1e-12) {
    agg.rb_range_ticks += 1;
    pushSample(agg, 'rb_range', { tick: snap.tick, rbEff: fin(snap.rbEff) });
  }
  agg.worst_age_max = Math.max(agg.worst_age_max, snap.worstAge);
  if (armSpec && String(armSpec.policy).startsWith('v22c') && armSpec.trustRegionOn) {
    const viol = Math.max(snap.trustLow - snap.rbEff, snap.rbEff - snap.trustHigh, 0);
    agg.max_trust_violation = Math.max(agg.max_trust_violation, viol);
    if (viol > 1e-12) {
      agg.trust_ticks += 1;
      pushSample(agg, 'trust', { tick: snap.tick, rbEff: fin(snap.rbEff), trustLow: fin(snap.trustLow), trustHigh: fin(snap.trustHigh), violation: fin(viol) });
    }
  }
  const perr = pillarErrOf(snap);
  agg.max_pillar_err = Math.max(agg.max_pillar_err, perr);
  if (!(perr < 1e-10)) {
    agg.pillar_ticks += 1;
    pushSample(agg, 'pillar', { tick: snap.tick, err: fin(perr), cumSla: fin(snap.cumSla) });
  }
  if (armSpec && armSpec.knockoutMode === 'rb_only') {
    let md = 0;
    for (const v of snap.deltaN) md = Math.max(md, Math.abs(v));
    for (const v of snap.deltaB) md = Math.max(md, Math.abs(v));
    agg.max_rb_only_delta = Math.max(agg.max_rb_only_delta, md);
    if (md > 0) { agg.rb_only_ticks += 1; pushSample(agg, 'rb_only', { tick: snap.tick, max_abs_delta: fin(md) }); }
  }
  if (armSpec && armSpec.knockoutMode === 'node_only') {
    const d = Math.abs(snap.rbEff - snap.rbBase);
    agg.max_node_only_rb_diff = Math.max(agg.max_node_only_rb_diff, d);
    if (d > 1e-12) { agg.node_only_ticks += 1; pushSample(agg, 'node_only', { tick: snap.tick, diff: fin(d), rbEff: fin(snap.rbEff), rbBase: fin(snap.rbBase) }); }
  }
}
function aggViolations(agg) {
  return {
    nan_inf_ticks: agg.nan_inf_ticks, nan_inf_elements: agg.nan_inf_elements,
    neg_queue_ticks: agg.neg_queue_ticks, rb_range_ticks: agg.rb_range_ticks,
    trust_ticks: agg.trust_ticks, pillar_ticks: agg.pillar_ticks,
    rb_only_ticks: agg.rb_only_ticks, node_only_ticks: agg.node_only_ticks,
  };
}
function aggPassed(agg) {
  const v = aggViolations(agg);
  return agg.ticks > 0 && Object.values(v).every((x) => x === 0);
}
function runChecked(env, ticks, armSpec) {
  const agg = newAgg();
  let final = null;
  for (let i = 0; i < ticks; i += 1) {
    final = env.stepTick();
    checkSnap(final, armSpec, agg);
  }
  return { agg, final };
}
function runCollect(env, ticks) {
  const snaps = [];
  for (let i = 0; i < ticks; i += 1) snaps.push(env.stepTick());
  return snaps;
}
function compareTraces(a, b) {
  const out = { max_abs_diff_rbEff: 0, max_abs_diff_qFresh: 0, max_abs_diff_qBack: 0, max_abs_diff_slaTotal: 0, ticks_compared: 0 };
  const n = Math.min(a.length, b.length);
  out.ticks_compared = n;
  for (let t = 0; t < n; t += 1) {
    out.max_abs_diff_rbEff = Math.max(out.max_abs_diff_rbEff, Math.abs(a[t].rbEff - b[t].rbEff));
    out.max_abs_diff_slaTotal = Math.max(out.max_abs_diff_slaTotal, Math.abs(a[t].cumSla - b[t].cumSla));
    const qn = Math.min(a[t].qFresh.length, b[t].qFresh.length);
    for (let i = 0; i < qn; i += 1) {
      out.max_abs_diff_qFresh = Math.max(out.max_abs_diff_qFresh, Math.abs(a[t].qFresh[i] - b[t].qFresh[i]));
      out.max_abs_diff_qBack = Math.max(out.max_abs_diff_qBack, Math.abs(a[t].qBack[i] - b[t].qBack[i]));
    }
  }
  return out;
}
function wrapEngineCapture(env) {
  const eng = env.engine || env['engine'];
  if (!eng || typeof eng.step !== 'function') throw new Error('SandboxEnv internal engine not accessible for fed-obs capture');
  const caps = [];
  const orig = eng.step.bind(eng);
  eng.step = (opts) => {
    const cap = {
      tick: opts.tick,
      gObs: Array.from(opts.gObs),
      nodeObs: Array.from(opts.nodeObs).map((r) => Array.from(r)),
      rbBase: opts.rbBase,
      bCap: opts.bCap,
      mRb: opts.mRb,
      trustRegionOn: opts.trustRegionOn,
    };
    const out = orig(opts);
    caps.push(cap);
    return out;
  };
  return caps;
}
function fedObsMaxDiff(capA, capB) {
  let maxd = 0;
  const gDiffs = [];
  for (let i = 0; i < 18; i += 1) {
    const d = Math.abs((capA.gObs[i] || 0) - (capB.gObs[i] || 0));
    gDiffs.push(fin(d));
    maxd = Math.max(maxd, d);
  }
  let nodeMax = 0;
  const rows = Math.min(capA.nodeObs.length, capB.nodeObs.length);
  for (let i = 0; i < rows; i += 1) {
    for (let j = 0; j < Math.min(capA.nodeObs[i].length, capB.nodeObs[i].length); j += 1) {
      nodeMax = Math.max(nodeMax, Math.abs(capA.nodeObs[i][j] - capB.nodeObs[i][j]));
    }
  }
  return { max_abs_diff_all: fin(Math.max(maxd, nodeMax)), g_diff_by_index: gDiffs, node_max_abs_diff: fin(nodeMax), g12_diff: fin(gDiffs[12]), g13_diff: fin(gDiffs[13]) };
}

// ------------------------------------------------------------- static scan
function lineOfAny(text, needles) {
  for (const needle of needles) {
    const hit = lineOf(text, needle);
    if (hit) return hit;
  }
  return null;
}
function buildStaticEvidence() {
  const sandboxText = readTextRel(SANDBOX_REL);
  const netText = readTextRel(SHADOWNET_REL);
  const walkText = readTextRel(WALK_REL);
  const buildStart = sandboxText.indexOf('buildObsIntoScratch');
  const buildSlice = buildStart >= 0 ? sandboxText.slice(buildStart, buildStart + 8000) : '';
  const forbidden = {};
  for (const needle of ['this.qF[', 'this.qB[', 'this.ageF[', 'this.ageB[', 'this.upScratch', 'this.trueCapRatio']) {
    forbidden[needle] = buildSlice.includes(needle);
  }
  const believedUsed = {};
  for (const needle of ['this.bqF[', 'this.bqB[', 'frozenAge', 'lastRecv', 'this.prevBqF[', 'this.prevBqB[', 'silentTicks']) {
    believedUsed[needle] = buildSlice.includes(needle);
  }
  return {
    buildObs_start: lineOfAny(sandboxText, ['buildObsIntoScratch(envNow', 'buildObsIntoScratch(']),
    buildObs_true_state_fields_present: forbidden,
    buildObs_believed_fields_present: believedUsed,
    macro_k_constant: lineOfAny(sandboxText, ['SANDBOX_K_MACRO']),
    macro_step_semantics: lineOfAny(sandboxText, ['envTick', 'lastStepOutput', 'believedQFresh']),
    telemetry_miss_test: lineOfAny(sandboxText, ['pLossEff', 'telemetryLossProb', 'const missed =']),
    telemetry_hold_silent_only: lineOfAny(sandboxText, ['lastRecvEnvTick', 'lastRecv', 'silentTicks']),
    telemetry_report_copies_true_age: lineOfAny(sandboxText, ['frozenAgeF[i] =', 'frozenAge']),
    g14_ema_update: lineOfAny(sandboxText, ['g14Ema += 0.05', 'g14Ema = this.g14Ema + 0.05', '0.05 * (missingFrac -', '0.05 * (staleFrac -']),
    g14_stale_frac: lineOfAny(sandboxText, ['missingFrac', 'staleFrac', 'silentTicks_i > 10', '> 10']),
    true_delay_record_fresh: lineOf(sandboxText, 'const delayD = this.startAgeF[i] + 0.5 * DT;'),
    true_delay_record_back: lineOf(sandboxText, 'const delayD = this.startAgeB[i] + 0.5 * DT;'),
    delay_ema_update: lineOf(sandboxText, 'tickMeanDelay = delaySumTick / delivTickTotal;'),
    sink_ema_update: lineOfAny(sandboxText, ['tokensCumNominal', 'sinkEma += 0.05', 'g15Ema += 0.05']),
    admission_fresh_first: lineOf(sandboxText, 'admitFresh = Math.min(freshComp, room);'),
    admission_prorata: lineOfAny(sandboxText, ['fracF', 'pro-rata', 'proRata']),
    sandbox_rb_clip: lineOfAny(sandboxText, ['rbEff = clip(out.rbEff, 0.0, 0.45);', 'clip(out.rbEff']),
    quota_split: lineOfAny(sandboxText, ['const quotaBack = rbEff * tokens', 'rbEff * tokensSub', 'quotaB = rbEff']),
    ttl_documented_scope: lineOfAny(sandboxText, ['SANDBOX_TTL_SECONDS', 'ttlS']),
    engine_forward_every_step: lineOf(netText, 'const raw = this.forwardInternal(gObs, nodeObs, maskArg, n, knockoutMode);'),
    engine_rb_cadence: lineOf(netText, 'const rbDecision = tick % mRb === 0;'),
    walk_consulted_once_claim: lineOf(walkText, 'consulted once every 64 ticks'),
  };
}

// ------------------------------------------------------------------ SUITE 1
function suite1() {
  const TICKS = 256;
  const configs = [
    { label: 'N6_CondA_default_seed42', N: 6, cond: 'A', seed: 42, faultsKind: 'default' },
    { label: 'N32_CondB_default_seed42', N: 32, cond: 'B', seed: 42, faultsKind: 'default' },
    { label: 'N6_CondA_outage_burst_derated_seed42', N: 6, cond: 'A', seed: 42, faultsKind: 'outage_burst_derated' },
    { label: 'N32_CondB_outage_seed7', N: 32, cond: 'B', seed: 7, faultsKind: 'outage' },
  ];
  const weightsZero = mutateWeights('zero');
  const weightsFlip = mutateWeights('flip');
  const weightsAmp3 = mutateWeights('amp3');
  const headShapes = validateHeadShapes(BASE_WEIGHTS);

  // (1a) Zero-head ablation vs pure RPQ — must be bit-exact.
  const zeroResults = [];
  let zeroPass = true;
  for (const c of configs) {
    const faults = faultsFor(c.faultsKind, c.N);
    const envZero = makeEnv({ N: c.N, cond: c.cond, policy: 'v22c_cm64', trustRegionOn: true, knockoutMode: 'full' },
      { seed: c.seed, weights: weightsZero, faults });
    const envRpq = makeEnv({ N: c.N, cond: c.cond, policy: 'rpq', trustRegionOn: true, knockoutMode: 'full' },
      { seed: c.seed, weights: BASE_WEIGHTS, faults: faultsFor(c.faultsKind, c.N) });
    const tz = runCollect(envZero, TICKS);
    const tr = runCollect(envRpq, TICKS);
    const cmp = compareTraces(tz, tr);
    const pass = cmp.max_abs_diff_rbEff === 0 && cmp.max_abs_diff_qFresh === 0
      && cmp.max_abs_diff_qBack === 0 && cmp.max_abs_diff_slaTotal === 0;
    if (!pass) zeroPass = false;
    zeroResults.push({
      config: c.label, N: c.N, cond: c.cond, seed: c.seed, faults: c.faultsKind, ticks: TICKS,
      max_abs_diff_rbEff: fin(cmp.max_abs_diff_rbEff), max_abs_diff_qFresh: fin(cmp.max_abs_diff_qFresh),
      max_abs_diff_qBack: fin(cmp.max_abs_diff_qBack), max_abs_diff_slaTotal: fin(cmp.max_abs_diff_slaTotal),
      bit_exact: pass, pass,
      final_cumSla_zero_head: fin(tz[TICKS - 1].cumSla), final_cumSla_rpq: fin(tr[TICKS - 1].cumSla),
    });
  }
  if (!zeroPass) {
    addFinding('CRITICAL', 'Zero-head ablation is NOT bit-identical to pure RPQ (AI causality proof fails)',
      `zero-head vs rpq diffs: ${JSON.stringify(zeroResults.map((r) => ({ config: r.config, rbEff: r.max_abs_diff_rbEff, qFresh: r.max_abs_diff_qFresh, qBack: r.max_abs_diff_qBack, slaTotal: r.max_abs_diff_slaTotal })))}`,
      [SANDBOX_REL, SHADOWNET_REL], null, 'suite1_1a');
    defect('Suite1a: zero-head ablation not bit-exact vs RPQ');
  }

  // (1b) Sign flip vs full baseline.
  const flipResults = [];
  let flipPass = true;
  for (const c of configs.slice(0, 3)) {
    const baseEnv = makeEnv({ N: c.N, cond: c.cond, policy: 'v22c_cm64', trustRegionOn: true, knockoutMode: 'full' },
      { seed: c.seed, weights: BASE_WEIGHTS, faults: faultsFor(c.faultsKind, c.N) });
    const flipEnv = makeEnv({ N: c.N, cond: c.cond, policy: 'v22c_cm64', trustRegionOn: true, knockoutMode: 'full' },
      { seed: c.seed, weights: weightsFlip, faults: faultsFor(c.faultsKind, c.N) });
    const tb = runCollect(baseEnv, TICKS);
    const tf = runCollect(flipEnv, TICKS);
    const cmp = compareTraces(tb, tf);
    const measurable = {
      rbEff: cmp.max_abs_diff_rbEff > 0, qFresh: cmp.max_abs_diff_qFresh > 0,
      qBack: cmp.max_abs_diff_qBack > 0, slaTotal: cmp.max_abs_diff_slaTotal > 0,
    };
    // Backlog-active configs (outage_burst_derated stress config) must move
    // ALL FOUR channels. Structurally zero-backlog configs cannot move
    // qBack (nothing queued), so only the 3 genuinely active channels
    // (rbEff, qFresh, slaTotal) are required there — requiring qBack there
    // is a false positive. The derated stress config exists because at
    // nominal capacity fresh fully drains (qFresh identical under flip).
    const backlogActive = c.faultsKind.includes('outage_burst');
    const requiredChannels = backlogActive ? ['rbEff', 'qFresh', 'qBack', 'slaTotal'] : ['rbEff', 'qFresh', 'slaTotal'];
    const pass = requiredChannels.every((ch) => measurable[ch] === true);
    if (!pass) flipPass = false;
    flipResults.push({
      config: c.label, ticks: TICKS, trustRegionOn: true,
      backlog_active: backlogActive, required_channels: requiredChannels,
      max_abs_diff_rbEff: fin(cmp.max_abs_diff_rbEff), max_abs_diff_qFresh: fin(cmp.max_abs_diff_qFresh),
      max_abs_diff_qBack: fin(cmp.max_abs_diff_qBack), max_abs_diff_slaTotal: fin(cmp.max_abs_diff_slaTotal),
      measurable, pass,
      final_cumSla_baseline: fin(tb[TICKS - 1].cumSla), final_cumSla_flip: fin(tf[TICKS - 1].cumSla),
    });
  }
  // Trust-OFF flip variant on N32 CondB (recorded; helps isolate clamping).
  {
    const c = configs[1];
    const baseEnv = makeEnv({ N: c.N, cond: c.cond, policy: 'v22c_cm64', trustRegionOn: false, knockoutMode: 'full' },
      { seed: c.seed, weights: BASE_WEIGHTS, faults: faultsFor(c.faultsKind, c.N) });
    const flipEnv = makeEnv({ N: c.N, cond: c.cond, policy: 'v22c_cm64', trustRegionOn: false, knockoutMode: 'full' },
      { seed: c.seed, weights: weightsFlip, faults: faultsFor(c.faultsKind, c.N) });
    const cmp = compareTraces(runCollect(baseEnv, TICKS), runCollect(flipEnv, TICKS));
    flipResults.push({
      config: `${c.label}_trustOFF_extra`, ticks: TICKS, trustRegionOn: false, extra: true,
      backlog_active: false, required_channels: ['rbEff', 'qFresh', 'slaTotal'],
      max_abs_diff_rbEff: fin(cmp.max_abs_diff_rbEff), max_abs_diff_qFresh: fin(cmp.max_abs_diff_qFresh),
      max_abs_diff_qBack: fin(cmp.max_abs_diff_qBack), max_abs_diff_slaTotal: fin(cmp.max_abs_diff_slaTotal),
      measurable: {
        rbEff: cmp.max_abs_diff_rbEff > 0, qFresh: cmp.max_abs_diff_qFresh > 0,
        qBack: cmp.max_abs_diff_qBack > 0, slaTotal: cmp.max_abs_diff_slaTotal > 0,
      },
      pass: cmp.max_abs_diff_rbEff > 0 && cmp.max_abs_diff_qFresh > 0 && cmp.max_abs_diff_slaTotal > 0,
    });
  }
  if (!flipPass) {
    addFinding('MAJOR', 'Sign-flip perturbation produced a zero measurable effect on at least one output (trust-ON primary configs)',
      `sign-flip results: ${JSON.stringify(flipResults.filter((r) => !r.extra).map((r) => ({ config: r.config, measurable: r.measurable, diffs: [r.max_abs_diff_rbEff, r.max_abs_diff_qFresh, r.max_abs_diff_qBack, r.max_abs_diff_slaTotal] })))}`,
      [SANDBOX_REL, SHADOWNET_REL], null, 'suite1_1b');
    defect('Suite1b: sign-flip measurable-effect assertion failed');
  }

  // (1c) 3x amplification: trust-ON must clamp 100%; trust-OFF must break safe bounds (CondB).
  const ampConfigs = [
    { label: 'N6_CondA_default', N: 6, cond: 'A', seed: 42, faultsKind: 'default' },
    { label: 'N32_CondB_default', N: 32, cond: 'B', seed: 42, faultsKind: 'default' },
    { label: 'N32_CondB_outage_burst', N: 32, cond: 'B', seed: 42, faultsKind: 'outage_burst' },
  ];
  const ampResults = [];
  let ampTrustOnViolations = 0;
  let ampTrustOffSafeViolations = 0;
  let ampTrustOff045Violations = 0;
  for (const c of ampConfigs) {
    const runArm = (trustOn) => {
      const env = makeEnv({ N: c.N, cond: c.cond, policy: 'v22c_cm64', trustRegionOn: trustOn, knockoutMode: 'full' },
        { seed: c.seed, weights: weightsAmp3, faults: faultsFor(c.faultsKind, c.N) });
      const bCap = env.config.bCap;
      const snaps = runCollect(env, TICKS);
      let snapViol = 0; let maxSnapViol = 0;
      let safeViol = 0; let maxSafeViol = 0;
      let v045 = 0;
      for (const s of snaps) {
        const viol = Math.max(s.trustLow - s.rbEff, s.rbEff - s.trustHigh, 0);
        if (viol > 1e-12) { snapViol += 1; maxSnapViol = Math.max(maxSnapViol, viol); }
        let safeLow = 0; let safeHigh = 0.45;
        if (typeof M.computeSafeTrustRegionBounds === 'function') {
          const b = M.computeSafeTrustRegionBounds(s.rbBase, bCap);
          safeLow = b.low; safeHigh = b.high;
        } else if (bCap > 0) { safeLow = 0.65 * s.rbBase; safeHigh = Math.min(0.45, s.rbBase + 0.1); }
        const sviol = Math.max(safeLow - s.rbEff, s.rbEff - safeHigh, 0);
        if (sviol > 1e-12) { safeViol += 1; maxSafeViol = Math.max(maxSafeViol, sviol); }
        if (s.rbEff < -1e-12 || s.rbEff > 0.45 + 1e-12) v045 += 1;
      }
      return {
        bCap, ticks: snaps.length,
        snapshot_bound_violations: snapViol, snapshot_bound_max_violation: fin(maxSnapViol),
        safe_trust_bound_violations: safeViol, safe_trust_bound_max_violation: fin(maxSafeViol),
        violations_outside_0_045: v045,
        first_snapshot_trust_bounds: snaps.length ? { trustLow: fin(snaps[0].trustLow), trustHigh: fin(snaps[0].trustHigh) } : null,
        final_cumSla: snaps.length ? fin(snaps[snaps.length - 1].cumSla) : 0,
      };
    };
    const on = runArm(true);
    const off = runArm(false);
    ampTrustOnViolations += on.snapshot_bound_violations;
    ampTrustOffSafeViolations += off.safe_trust_bound_violations;
    ampTrustOff045Violations += off.violations_outside_0_045;
    ampResults.push({ config: c.label, N: c.N, cond: c.cond, trust_on: on, trust_off: off });
  }
  const ampPassTrustOn = ampTrustOnViolations === 0;
  const ampPassTrustOffBreaks = ampTrustOffSafeViolations > 0;
  if (!ampPassTrustOn) {
    addFinding('CRITICAL', '3x-amplified heads violate the Safe Trust-Region with trustRegionOn=true',
      `trust-ON snapshot-bound violations total=${ampTrustOnViolations} across ${JSON.stringify(ampResults.map((r) => ({ config: r.config, viol: r.trust_on.snapshot_bound_violations, max: r.trust_on.snapshot_bound_max_violation })))}`,
      [SANDBOX_REL, SHADOWNET_REL], null, 'suite1_1c');
    defect('Suite1c: trust-ON clamp violated under 3x amplification');
  }
  if (!ampPassTrustOffBreaks) {
    addFinding('MINOR', '3x-amplified trust-OFF run did NOT break the safe trust bounds in any tested config (recorded honestly)',
      `trust-OFF safe-bound violations total=${ampTrustOffSafeViolations}, outside[0,0.45]=${ampTrustOff045Violations}; per-config ${JSON.stringify(ampResults.map((r) => ({ config: r.config, safeViol: r.trust_off.safe_trust_bound_violations, max: r.trust_off.safe_trust_bound_max_violation })))}`,
      [SANDBOX_REL, SHADOWNET_REL], null, 'suite1_1c');
    defect('Suite1c: trust-OFF 3x run did not break safe bounds');
  }
  const ampPass = ampPassTrustOn && ampPassTrustOffBreaks;

  // (1d) Cadence-unit probe: one sandbox stepTick() = one Python macro =
  // 5 env ticks. The engine forwards once per macro (GRU updates every
  // macro); M=64 RB decisions land every 64 macros = 320 env ticks.
  let cadence = { pass: false, error: null };
  try {
    const env = makeEnv({ N: 6, cond: 'A', policy: 'v22c_cm64', trustRegionOn: true, knockoutMode: 'full' },
      { seed: 42, weights: BASE_WEIGHTS, faults: faultsFor('default', 6) });
    const caps = wrapEngineCapture(env);
    const snaps = runCollect(env, 130);
    // Count GRU-hidden changes via a second direct engine probe (same weights):
    const probe = new M.ShadowNetV2Engine(BASE_WEIGHTS);
    probe.reset();
    let hChangeCount = 0; let prev = null;
    const g0 = new Array(18).fill(0);
    const x0 = Array.from({ length: 6 }, () => new Array(10).fill(0));
    for (let t = 0; t < 130; t += 1) {
      const out = probe.step({ tick: t, gObs: g0, nodeObs: x0, rbBase: 0, bCap: 0, mRb: 64, mNode: 64, trustRegionOn: true, knockoutMode: 'full' });
      if (prev) {
        let md = 0;
        for (let i = 0; i < 32; i += 1) md = Math.max(md, Math.abs(out.hNext[i] - prev[i]));
        if (md > 0) hChangeCount += 1;
      }
      prev = Array.from(out.hNext);
    }
    let metaEnvTicksPerMacro = null;
    try {
      const b1 = JSON.parse(fs.readFileSync(path.join(TRACES_DIR, 'replay_01_condA_outage_rescue.json'), 'utf8'));
      metaEnvTicksPerMacro = b1 && b1.meta ? b1.meta.envTicksPerMacro : null;
    } catch { metaEnvTicksPerMacro = null; }
    const decisionCalls = caps.filter((c) => c.tick % (c.mRb || 64) === 0).length;
    const lastSnap = snaps.length ? snaps[snaps.length - 1] : null;
    const sandboxEnvTicksPerMacro =
      lastSnap && typeof lastSnap.envTick === 'number' && snaps.length > 0
        ? lastSnap.envTick / snaps.length
        : null;
    const sandboxDecisionIntervalEnvTicks =
      metaEnvTicksPerMacro && sandboxEnvTicksPerMacro !== null
        ? 64 * sandboxEnvTicksPerMacro
        : null;
    const unitMatch = Boolean(
      metaEnvTicksPerMacro === 5
      && sandboxEnvTicksPerMacro === 5
      && caps.length === snaps.length
      && sandboxDecisionIntervalEnvTicks === 320
      && decisionCalls === 3,
    );
    cadence = {
      pass: unitMatch,
      sandbox_macros_run: snaps.length,
      sandbox_ticks_run: snaps.length,
      engine_step_calls_observed: caps.length,
      rb_decision_calls: decisionCalls,
      mRb_observed: caps.length ? caps[0].mRb : null,
      gru_h_changed_calls_of_129: hChangeCount,
      python_env_ticks_per_macro_from_bundle_meta: metaEnvTicksPerMacro,
      python_decision_interval_env_ticks: metaEnvTicksPerMacro ? 64 * metaEnvTicksPerMacro : null,
      sandbox_env_ticks_per_macro_observed: sandboxEnvTicksPerMacro,
      sandbox_decision_interval_env_ticks: sandboxDecisionIntervalEnvTicks,
      expected_decision_interval_env_ticks: 320,
      unit_match: unitMatch,
      reference: {
        engine_forward_every_step: srcEv ? srcEv.engine_forward_every_step : null,
        engine_rb_cadence: srcEv ? srcEv.engine_rb_cadence : null,
        macro_k_constant: srcEv ? srcEv.macro_k_constant : null,
      },
    };
    cadenceProbeResult = cadence;
    if (!cadence.unit_match) {
      addFinding('CRITICAL', 'Sandbox stepTick unit does not match the Python macro unit (expected 1 stepTick = 1 macro = 5 env ticks; M=64 decisions every 320 env ticks; engine forwarded once per macro)',
        `cadence probe: engine_step_calls=${cadence.engine_step_calls_observed} over ${cadence.sandbox_macros_run} macros, rb_decision_calls=${decisionCalls} (expected 3 at macros 0/64/128), gru_h_changed=${hChangeCount}/129, bundle envTicksPerMacro=${metaEnvTicksPerMacro}, sandbox envTicksPerMacro=${sandboxEnvTicksPerMacro}, sandbox decision interval env ticks=${sandboxDecisionIntervalEnvTicks} (expected 320); engine forward line ${JSON.stringify(srcEv && srcEv.engine_forward_every_step)} cadence line ${JSON.stringify(srcEv && srcEv.engine_rb_cadence)}`,
        [SANDBOX_REL, SHADOWNET_REL, 'web_demo/public/traces/replay_01_condA_outage_rescue.json'], 'W1-01', 'suite1_1d');
      defect('Suite1d: sandbox cadence unit does not match Python macro unit (W1-01)');
    }
  } catch (err) {
    cadence = { pass: false, error: String(err && err.message ? err.message : err) };
    defect(`Suite1d cadence probe failed: ${cadence.error}`);
  }

  const passAll = zeroPass && flipPass && ampPass && cadence.unit_match === true;
  return {
    pass: passAll,
    ticks_per_run: TICKS,
    head_shapes: headShapes,
    mutation_note: 'Output heads only: head_rb.W[0][32]/b[1] and node_mlp.W2[2][24]/b2[2] deep-cloned in memory via JSON; head_ctx untouched; nothing written to disk.',
    subparts: {
      zero_head_ablation_1a: { pass: zeroPass, configs: zeroResults },
      sign_flip_1b: { pass: flipPass, configs: flipResults },
      amplification3_1c: {
        pass: ampPass, trust_on_pass: ampPassTrustOn, trust_off_breaks_safe_bounds: ampPassTrustOffBreaks,
        trust_on_total_violations: ampTrustOnViolations,
        trust_off_total_safe_bound_violations: ampTrustOffSafeViolations,
        trust_off_total_outside_0_045: ampTrustOff045Violations,
        sandbox_clip_evidence: srcEv ? srcEv.sandbox_rb_clip : null,
        configs: ampResults,
      },
      cadence_unit_probe_1d: cadence,
    },
  };
}

// ------------------------------------------------------------------ SUITE 2
function suite2() {
  const sub = {};

  // (2a) Direct valve polarity with controlled private-state injection.
  // One stepTick() is now ONE macro = 5 env substeps = 600 tokens. The
  // injection seeds qFresh=qBack=400/node; two warmup macros let believed
  // telemetry synchronise with the injected queues, then one measurement
  // macro's credited deliv deltas are compared as shares of the 600-token
  // macro budget (Cond-B northbound credit lags grants by one substep, so
  // the steady-state credited window is compared, not a single substep).
  {
    const setupDesc = 'Controlled injection: qFresh=qBack=400/node, ages=5s via runtime fields qF/qB/ageF/ageB (believed mirrors bqF/bqB seeded when present); 2 warmup macros to synchronise believed telemetry, then credited deliv deltas over 1 measurement macro (600 tokens = 5 env substeps x 120). Low=RPQ CondA (rb~0), Mid=Fixed-C2 (rb=0.20), High=RPQ CondB bCap=2000 (rbBase from believed backlog ratio). Assertions: rbEff order, served-back monotonicity, served-fresh monotonicity, and backlog share within 0.1 of rbEff.';
    try {
      const runPolar = (policy, cond, bCap) => {
        const env = makeEnv({ N: 6, cond, policy, trustRegionOn: true, knockoutMode: 'full' },
          { seed: 42, weights: BASE_WEIGHTS, telemetryNoiseG14: 0, bCap, faults: faultsFor('default', 6) });
        const qF = env.qF || env['qF']; const qB = env.qB || env['qB'];
        const ageF = env.ageF || env['ageF']; const ageB = env.ageB || env['ageB'];
        if (!qF || !qB || qF.length !== 6 || qB.length !== 6) throw new Error('private queue fields qF/qB not accessible at runtime');
        qF.fill(400); qB.fill(400);
        if (ageF) ageF.fill(5);
        if (ageB) ageB.fill(5);
        const bqF = env.bqF || env['bqF']; const bqB = env.bqB || env['bqB'];
        if (bqF && bqF.length === 6) bqF.fill(400);
        if (bqB && bqB.length === 6) bqB.fill(400);
        env.stepTick();
        env.stepTick();
        const before = env.stepTick();
        const snap = env.stepTick();
        const servedFresh = fin(snap.delivNew - before.delivNew);
        const servedBack = fin(snap.delivBack - before.delivBack);
        const total = servedFresh + servedBack;
        return {
          policy, cond, bCap: env.config.bCap, rbBase: fin(snap.rbBase), rbEff: fin(snap.rbEff),
          servedFresh_tick: servedFresh, servedBack_tick: servedBack,
          served_total_macro: fin(total),
          back_share: total > 0 ? fin(servedBack / total) : 0,
          fresh_share: total > 0 ? fin(servedFresh / total) : 0,
          back_share_minus_rbEff: total > 0 ? fin(servedBack / total - snap.rbEff) : 0,
          envTick: typeof snap.envTick === 'number' ? snap.envTick : null,
          qFresh_after_sum: fin(snap.qFresh.reduce((a, b) => a + b, 0)),
          qBack_after_sum: fin(snap.qBack.reduce((a, b) => a + b, 0)),
          freshArrival: fin(snap.freshArrival), backfillArrival: fin(snap.backfillArrival),
        };
      };
      const low = runPolar('rpq', 'A', undefined);
      const mid = runPolar('fixed_c2', 'A', undefined);
      const high = runPolar('rpq', 'B', 2000);
      const shareOk = (r) => Math.abs(r.back_share_minus_rbEff) <= 0.1;
      const pass = low.rbEff < mid.rbEff && mid.rbEff < high.rbEff
        && low.servedBack_tick < mid.servedBack_tick && mid.servedBack_tick < high.servedBack_tick
        && low.servedFresh_tick > mid.servedFresh_tick && mid.servedFresh_tick > high.servedFresh_tick
        && low.back_share < mid.back_share && mid.back_share < high.back_share
        && shareOk(low) && shareOk(mid) && shareOk(high);
      sub.direct_valve_polarity_2a = { pass, setup: setupDesc, low, mid, high };
      if (!pass) {
        addFinding('CRITICAL', 'Direct valve polarity violated: higher rb_eff did not strictly increase backlog service and decrease fresh service',
          `polarity measurements: ${JSON.stringify({ low, mid, high })}`, [SANDBOX_REL], null, 'suite2_2a');
        defect('Suite2a: valve polarity monotonicity failed');
      }
    } catch (err) {
      sub.direct_valve_polarity_2a = { pass: false, setup: setupDesc, error: String(err && err.message ? err.message : err) };
      addFinding('MAJOR', 'Direct valve polarity controlled injection could not be executed (private runtime state inaccessible)',
        sub.direct_valve_polarity_2a.error, [SANDBOX_REL], null, 'suite2_2a');
      defect(`Suite2a failed: ${sub.direct_valve_polarity_2a.error}`);
    }
  }

  // (2b) Backlog burst isolation.
  {
    const mk = (burst) => {
      const f = faultsFor('default', 6);
      f.backlogBurstActive = burst;
      return makeEnv({ N: 6, cond: 'A', policy: 'fixed_c2', trustRegionOn: true, knockoutMode: 'full' },
        { seed: 42, weights: BASE_WEIGHTS, faults: f });
    };
    const a = runCollect(mk(false), 256);
    const b = runCollect(mk(true), 256);
    let maxAbsFresh = 0; let sumAbsFresh = 0; let maxDeltaQBack = -Infinity; let sumDeltaQBack = 0;
    for (let t = 0; t < 256; t += 1) {
      const fd = Math.abs(b[t].freshArrival - a[t].freshArrival);
      maxAbsFresh = Math.max(maxAbsFresh, fd); sumAbsFresh += fd;
      const qa = a[t].qBack.reduce((x, y) => x + y, 0);
      const qb = b[t].qBack.reduce((x, y) => x + y, 0);
      maxDeltaQBack = Math.max(maxDeltaQBack, qb - qa);
      sumDeltaQBack += qb - qa;
    }
    const finalA = a[255].qBack.reduce((x, y) => x + y, 0);
    const finalB = b[255].qBack.reduce((x, y) => x + y, 0);
    const pass = maxAbsFresh === 0 && maxDeltaQBack > 0 && finalB > finalA;
    sub.backlog_burst_isolation_2b = {
      pass, ticks: 256, policy: 'fixed_c2', N: 6, cond: 'A', seed: 42,
      max_abs_freshArrival_delta: fin(maxAbsFresh), total_abs_freshArrival_delta: fin(sumAbsFresh),
      max_delta_sum_qBack_burst_minus_base: fin(maxDeltaQBack),
      mean_delta_sum_qBack: fin(sumDeltaQBack / 256),
      final_sum_qBack_base: fin(finalA), final_sum_qBack_burst: fin(finalB),
      final_delta_sum_qBack: fin(finalB - finalA),
    };
    if (!pass) {
      addFinding('CRITICAL', 'Backlog burst is not isolated: fresh arrivals diverged or backlog did not rise under burst',
        JSON.stringify(sub.backlog_burst_isolation_2b), [SANDBOX_REL], null, 'suite2_2b');
      defect('Suite2b: burst isolation failed');
    }
  }

  // (2c) Single-node click outage.
  {
    const cases = [];
    let allPass = true;
    const runCase = (N, cond, k) => {
      const f = faultsFor('default', N);
      f.outageNodes = outageArray(N, [k]);
      const env = makeEnv({ N, cond, policy: 'rpq', trustRegionOn: true, knockoutMode: 'full' },
        { seed: 42, weights: BASE_WEIGHTS, faults: f });
      const snaps = runCollect(env, 32);
      let capViol = 0; let maskViol = 0; let countViol = 0; let believedMismatchTicks = 0; let firstBelievedDownTick = null;
      for (const s of snaps) {
        let okCap = s.trueCapRatio[k] === 0;
        let okMask = s.trueOutageMask[k] === 1;
        let cnt = 0;
        for (let i = 0; i < N; i += 1) {
          if (s.trueOutageMask[i] === 1) cnt += 1;
          if (i !== k) { if (s.trueCapRatio[i] !== 1.0) okCap = false; if (s.trueOutageMask[i] !== 0) okMask = false; }
        }
        if (!okCap) capViol += 1;
        if (!okMask) maskViol += 1;
        if (cnt !== 1) countViol += 1;
        if (s.believedOutageMask[k] !== 1) believedMismatchTicks += 1;
        else if (firstBelievedDownTick === null) firstBelievedDownTick = s.tick;
      }
      const pass = capViol === 0 && maskViol === 0 && countViol === 0;
      return {
        N, cond, outage_node: k, ticks: snaps.length, pass,
        cap_violations: capViol, mask_violations: maskViol, outage_count_violations: countViol,
        believed_mismatch_ticks_node_k: believedMismatchTicks, first_tick_believed_down: firstBelievedDownTick,
        telemetry_noise: 0.07,
      };
    };
    for (const c of [{ N: 6, cond: 'A', k: 2 }, { N: 32, cond: 'B', k: 17 }]) {
      const r = runCase(c.N, c.cond, c.k);
      cases.push(r);
      if (!r.pass) allPass = false;
    }
    sub.single_node_outage_2c = { pass: allPass, cases };
    if (!allPass) {
      addFinding('MAJOR', 'Single-node outage masks/capacity ratios do not match the injected outage',
        JSON.stringify(cases), [SANDBOX_REL], null, 'suite2_2c');
      defect('Suite2c: outage mask/capacity check failed');
    }
  }

  // (2d) Derating 0.55.
  {
    const mkEnv = (derating) => {
      const f = faultsFor('default', 6);
      f.backlogBurstActive = true;
      f.deratingFactor = derating;
      return makeEnv({ N: 6, cond: 'A', policy: 'fixed_c2', trustRegionOn: true, knockoutMode: 'full' },
        { seed: 42, weights: BASE_WEIGHTS, baseRho: 1.15, faults: f });
    };
    const nomSnaps = runCollect(mkEnv(1.0), 256);
    const derSnaps = runCollect(mkEnv(0.55), 256);
    let capViol = 0;
    for (const s of derSnaps) for (const v of s.trueCapRatio) if (v !== 0.55) capViol += 1;
    const nomDeliv = nomSnaps[255].delivNew + nomSnaps[255].delivBack;
    const derDeliv = derSnaps[255].delivNew + derSnaps[255].delivBack;
    const ratio = nomDeliv > 0 ? derDeliv / nomDeliv : 0;
    const pass = capViol === 0 && ratio >= 0.48 && ratio <= 0.65
      && derSnaps[255].totalQueue > nomSnaps[255].totalQueue
      && derSnaps[255].cumSla > nomSnaps[255].cumSla;
    sub.derating_055_2d = {
      pass, ticks: 256, policy: 'fixed_c2', N: 6, cond: 'A', baseRho: 1.15, backlogBurstActive: true,
      trueCapRatio_violations_at_0_55: capViol,
      delivered_cumulative_nominal: fin(nomDeliv), delivered_cumulative_derated_0_55: fin(derDeliv),
      delivered_ratio_derated_over_nominal: fin(ratio), expected_saturated_ratio: 0.55,
      final_totalQueue_nominal: fin(nomSnaps[255].totalQueue), final_totalQueue_derated: fin(derSnaps[255].totalQueue),
      final_cumSla_nominal: fin(nomSnaps[255].cumSla), final_cumSla_derated: fin(derSnaps[255].cumSla),
    };
    if (!pass) {
      addFinding('MAJOR', 'Derating 0.55 response failed: capacity ratio, delivered-throughput ratio, queues or SLA did not respond as required',
        JSON.stringify(sub.derating_055_2d), [SANDBOX_REL], null, 'suite2_2d');
      defect('Suite2d: derating response failed');
    }
  }

  // (2e) Cond-B finite buffer b_cap.
  {
    const fA = faultsFor('default', 6); fA.backlogBurstActive = true; fA.outageNodes = outageArray(6, [1]);
    const envA = makeEnv({ N: 6, cond: 'A', policy: 'fixed_c2', trustRegionOn: true, knockoutMode: 'full' },
      { seed: 42, weights: BASE_WEIGHTS, baseRho: 1.15, faults: fA });
    const snapsA = runCollect(envA, 256);
    let maxPlrA = 0;
    for (const s of snapsA) maxPlrA = Math.max(maxPlrA, Math.abs(s.cumPillars.plrOff), Math.abs(s.cumPillars.plrOn));
    const condAPass = maxPlrA === 0 && snapsA[255].dropsOffline === 0 && snapsA[255].dropsOnline === 0;

    const fB = faultsFor('default', 32); fB.backlogBurstActive = true; fB.outageNodes = outageArray(32, [0, 5, 17]);
    const envB = makeEnv({ N: 32, cond: 'B', policy: 'rpq', trustRegionOn: true, knockoutMode: 'full' },
      { seed: 42, weights: BASE_WEIGHTS, baseRho: 1.15, bCap: 2000, faults: fB });
    const snapsB = runCollect(envB, 512);
    let maxNodeTotal = 0; let capTicks = 0;
    for (const s of snapsB) {
      let tickMax = 0;
      for (let i = 0; i < 32; i += 1) tickMax = Math.max(tickMax, s.qFresh[i] + s.qBack[i]);
      maxNodeTotal = Math.max(maxNodeTotal, tickMax);
      if (tickMax > 2000 + 1e-9) capTicks += 1;
    }
    const dropsTotal = snapsB[511].dropsOffline + snapsB[511].dropsOnline;
    const condBPass = capTicks === 0 && dropsTotal > 0;
    const pass = condAPass && condBPass;
    sub.finite_buffer_bcap_2e = {
      pass,
      condA: {
        pass: condAPass, N: 6, bCap: envA.config.bCap, ticks: 256,
        max_abs_plrOff_plrOn: fin(maxPlrA), dropsOffline_final: fin(snapsA[255].dropsOffline), dropsOnline_final: fin(snapsA[255].dropsOnline),
        assertion: 'plrOff+plrOn === 0.0 every tick under Cond A (b_cap=0)',
      },
      condB: {
        pass: condBPass, N: 32, bCap: 2000, ticks: 512, baseRho: 1.15, backlogBurstActive: true, outageNodes: [0, 5, 17],
        max_per_node_queue_total: fin(maxNodeTotal), max_queue_over_cap_ratio: fin(maxNodeTotal / 2000),
        cap_violation_ticks: capTicks, dropsOffline_final: fin(snapsB[511].dropsOffline), dropsOnline_final: fin(snapsB[511].dropsOnline),
        drops_total_final: fin(dropsTotal), plrOff_final: fin(snapsB[511].cumPillars.plrOff), plrOn_final: fin(snapsB[511].cumPillars.plrOn),
      },
      admission_note: 'TS admission is pro-rata room sharing per node per env substep (fluid has no intra-tick emission order); see static evidence.',
      admission_fresh_first_evidence: srcEv ? srcEv.admission_fresh_first : null,
      admission_prorata_evidence: srcEv ? srcEv.admission_prorata : null,
    };
    if (!pass) {
      addFinding('CRITICAL', 'Finite-buffer b_cap semantics failed (Cond-A drops nonzero, Cond-B cap exceeded, or Cond-B overflow drops never triggered)',
        JSON.stringify(sub.finite_buffer_bcap_2e), [SANDBOX_REL], 'W1-03', 'suite2_2e');
      defect('Suite2e: finite-buffer check failed');
    }
  }

  // (2f) Shadow observer causal non-cheating + g14/g12/g13 semantics.
  {
    let initialSearch = { found: false, seed: null, tick: null, noise: 0.25, seeds_tried: [] };
    try {
      for (const seed of [42, 43, 44, 45, 46, 47, 48, 49]) {
        initialSearch.seeds_tried.push(seed);
        const f = faultsFor('default', 6); f.outageNodes = outageArray(6, [0]);
        const env = makeEnv({ N: 6, cond: 'B', policy: 'rpq', trustRegionOn: true, knockoutMode: 'full' },
          { seed, weights: BASE_WEIGHTS, telemetryNoiseG14: 0.25, faults: f });
        const snaps = runCollect(env, 16);
        const hit = snaps.find((s) => s.believedOutageMask[0] === 0 && s.trueOutageMask[0] === 1);
        if (hit) { initialSearch = { found: true, seed, tick: hit.tick, noise: 0.25, seeds_tried: initialSearch.seeds_tried }; break; }
      }
    } catch (err) {
      initialSearch.error = String(err && err.message ? err.message : err);
    }

    let injection = { pass: false, error: null };
    try {
      const cfgSpec = { N: 6, cond: 'B', policy: 'v22c_cm64', trustRegionOn: true, knockoutMode: 'full' };
      const envA = makeEnv(cfgSpec, { seed: 42, weights: BASE_WEIGHTS, telemetryNoiseG14: 0.25, faults: faultsFor('default', 6) });
      const envB = makeEnv(cfgSpec, { seed: 42, weights: BASE_WEIGHTS, telemetryNoiseG14: 0.25, faults: faultsFor('default', 6) });
      const capsA = wrapEngineCapture(envA);
      const capsB = wrapEngineCapture(envB);
      const snapsA = []; const snapsB = [];
      for (let t = 0; t < 20; t += 1) { snapsA.push(envA.stepTick()); snapsB.push(envB.stepTick()); }
      const fOut = faultsFor('default', 6); fOut.outageNodes = outageArray(6, [0]);
      envA.setFaults(fOut);
      const injTick = 20;
      snapsA.push(envA.stepTick()); snapsB.push(envB.stepTick());
      const capA20 = capsA[capsA.length - 1]; const capB20 = capsB[capsB.length - 1];
      const diff20 = fedObsMaxDiff(capA20, capB20);
      let firstG12Diff = null; let firstG13Diff = null;
      let frozenAgeExample = null;
      let firstFedObsDivergence = null;
      let maxG12DiffPost = 0; let maxG13DiffPost = 0;
      let prevCapsA = capsA.slice();
      for (let t = 0; t < 40; t += 1) {
        const prevSnapA = snapsA[snapsA.length - 1];
        snapsA.push(envA.stepTick()); snapsB.push(envB.stepTick());
        const ca = capsA[capsA.length - 1]; const cb = capsB[capsB.length - 1];
        const d = fedObsMaxDiff(ca, cb);
        maxG12DiffPost = Math.max(maxG12DiffPost, d.g12_diff);
        maxG13DiffPost = Math.max(maxG13DiffPost, d.g13_diff);
        if (firstFedObsDivergence === null && d.max_abs_diff_all > 0) {
          firstFedObsDivergence = {
            tick: ca.tick, max_abs_diff: d.max_abs_diff_all,
            g12_diff: d.g12_diff, g13_diff: d.g13_diff,
            believedOutage0_A_prev_macro: prevSnapA ? prevSnapA.believedOutageMask[0] : null,
            believedOutage0_A_now: snapsA[snapsA.length - 1].believedOutageMask[0],
            trueOutage0_A_now: snapsA[snapsA.length - 1].trueOutageMask[0],
          };
        }
        if (firstG12Diff === null && d.g12_diff > 0) {
          firstG12Diff = { tick: ca.tick, g12_A: fin(ca.gObs[12]), g12_B: fin(cb.gObs[12]), g12_diff: d.g12_diff, g13_diff: d.g13_diff, believedOutage0_A: snapsA[snapsA.length - 1].believedOutageMask[0], trueOutage0_A: snapsA[snapsA.length - 1].trueOutageMask[0] };
        }
        if (firstG13Diff === null && d.g13_diff > 0) firstG13Diff = { tick: ca.tick, g13_diff: d.g13_diff };
        if (frozenAgeExample === null && prevCapsA.length >= 2) {
          const prev = prevCapsA[prevCapsA.length - 1];
          for (let ni = 0; ni < 6 && frozenAgeExample === null; ni += 1) {
            const silentNow = ca.nodeObs[ni][7]; const silentPrev = prev.nodeObs[ni][7];
            // New semantics: believed head ages ADVANCE with silent time
            // (frozenAge + silentTicks*DT), so x5/x6 must move when x7 grows.
            if (silentNow > silentPrev && silentNow > 0
              && (ca.nodeObs[ni][5] !== prev.nodeObs[ni][5] || ca.nodeObs[ni][6] !== prev.nodeObs[ni][6])) {
              frozenAgeExample = {
                tick: ca.tick, node: ni, silent_norm_prev: fin(silentPrev), silent_norm_now: fin(silentNow),
                x5_ageFreshLog_prev: fin(prev.nodeObs[ni][5]), x5_ageFreshLog_now: fin(ca.nodeObs[ni][5]),
                x6_ageBackLog_prev: fin(prev.nodeObs[ni][6]), x6_ageBackLog_now: fin(ca.nodeObs[ni][6]),
                true_ageBack_A_snapshot: fin(snapsA[snapsA.length - 1].ageBack[ni]),
                semantics: 'believed age advancing with silent ticks (effAge = frozen + silent*DT)',
              };
            }
          }
        }
        prevCapsA = capsA.slice();
      }
      const staticTrueDelay = Boolean(srcEv && (srcEv.delay_ema_update || srcEv.true_delay_record_fresh || srcEv.true_delay_record_back));
      // Causal non-leakage proof: fed obs identical (diff exactly 0.0,
      // incl. g12/g13) at the injection macro, and any later divergence
      // only after a delivered report has flipped believed state (the
      // previous macro-end believedOutageMask[0] must already be down).
      const causalDivergenceOk = firstFedObsDivergence === null
        || firstFedObsDivergence.believedOutage0_A_prev_macro === 1;
      const g12g13ZeroPost = maxG12DiffPost === 0 && maxG13DiffPost === 0;
      injection = {
        pass: diff20.max_abs_diff_all === 0 && !staticTrueDelay && firstG12Diff === null && g12g13ZeroPost && causalDivergenceOk,
        identical_history_ticks: 20,
        injection_tick: injTick,
        noise: 0.25,
        fed_obs_diff_at_injection_tick: diff20,
        fed_obs_identical_at_injection: diff20.max_abs_diff_all === 0,
        max_g12_diff_after_injection: fin(maxG12DiffPost),
        max_g13_diff_after_injection: fin(maxG13DiffPost),
        g12_g13_identical_after_injection: g12g13ZeroPost,
        first_fed_obs_divergence_after_injection: firstFedObsDivergence,
        causal_divergence_only_after_report: causalDivergenceOk,
        initial_mismatch_search_informational: initialSearch,
        first_g12_divergence_after_injection: firstG12Diff,
        first_g13_divergence_after_injection: firstG13Diff,
        frozen_believed_age_example: frozenAgeExample,
        advancing_believed_age_example: frozenAgeExample,
        static_true_delay_ema_evidence: srcEv ? { delay_ema_update: srcEv.delay_ema_update, true_delay_record_fresh: srcEv.true_delay_record_fresh, true_delay_record_back: srcEv.true_delay_record_back } : null,
        static_buildObs_forbidden_true_fields: srcEv ? srcEv.buildObs_true_state_fields_present : null,
        static_buildObs_believed_fields: srcEv ? srcEv.buildObs_believed_fields_present : null,
      };
      if (staticTrueDelay || !g12g13ZeroPost) {
        addFinding('MAJOR', 'Observer g12/g13 derive from TRUE fluid delivery delays (true-state dependence), not shadow heartbeat lag; believed ages freeze on telemetry miss',
          `static: delay EMA update at ${JSON.stringify(srcEv && srcEv.delay_ema_update)} fed by true delivery delay records ${JSON.stringify(srcEv && srcEv.true_delay_record_fresh)} / ${JSON.stringify(srcEv && srcEv.true_delay_record_back)}; runtime max g12 diff after injection=${fin(maxG12DiffPost)} g13=${fin(maxG13DiffPost)}; advancing-age example: ${JSON.stringify(frozenAgeExample)}; fed obs at injection tick identical=${diff20.max_abs_diff_all === 0} (no direct trueOutage field in buildObs slice: ${JSON.stringify(srcEv ? srcEv.buildObs_true_state_fields_present : null)})`,
          [SANDBOX_REL], 'W1-03', 'suite2_2f');
      }
      if (diff20.max_abs_diff_all !== 0) {
        addFinding('CRITICAL', 'Fed observations differ at the identical-history outage-injection tick (direct true-state leak into buildObs)',
          `injection tick ${injTick} fed-obs diff: ${JSON.stringify(diff20)}`, [SANDBOX_REL], 'W1-03', 'suite2_2f');
      }
    } catch (err) {
      injection = { pass: false, error: String(err && err.message ? err.message : err) };
    }
    if (!injection.pass) defect('Suite2f: shadow-observer causal non-cheating proof failed (see findings)');

    // g14 stale>10-tick proxy probe (Python shadow_observer semantics):
    // g14Rate is the EMA of the fraction of nodes silent for >10 env ticks,
    // NOT the instantaneous missed-report rate. At loss p=0.20 the stale
    // fraction is ~0 (P(>10 consecutive misses) ~ 2e-8/node-tick), whereas
    // an instantaneous-miss EMA would converge to ~0.20. Cond B is required
    // (Cond A ideal telemetry forces loss 0). pass=true means the stale
    // proxy semantics were confirmed at runtime.
    let g14Probe = { pass: false };
    try {
      const env = makeEnv({ N: 6, cond: 'B', policy: 'rpq', trustRegionOn: true, knockoutMode: 'full' },
        { seed: 42, weights: BASE_WEIGHTS, telemetryNoiseG14: 0.20, faults: faultsFor('default', 6) });
      const snaps = runCollect(env, 256);
      const tail = snaps.slice(100).map((s) => s.g14Rate);
      const mean = tail.reduce((a, b) => a + b, 0) / tail.length;
      const mn = Math.min(...tail); const mx = Math.max(...tail);
      const staticStale = Boolean(srcEv && srcEv.g14_stale_frac && srcEv.g14_ema_update);
      const confirmedStale = Boolean(staticStale && mean < 0.02 && mx < 0.05);
      const confirmedInstantaneous = Boolean(Math.abs(mean - 0.20) < 0.05);
      g14Probe = {
        pass: confirmedStale && !confirmedInstantaneous,
        semantics_stale_proxy: true,
        semantics_instantaneous_miss_ema: false,
        noise: 0.20, cond: 'B', ticks: 256, tail_ticks: '100..255',
        g14Rate_mean_tail: fin(mean), g14Rate_min_tail: fin(mn), g14Rate_max_tail: fin(mx),
        g14Rate_max_all: fin(Math.max(...snaps.map((s) => s.g14Rate))),
        static_evidence: srcEv ? { miss_test: srcEv.telemetry_miss_test, stale_frac: srcEv.g14_stale_frac, ema_update: srcEv.g14_ema_update } : null,
        note: 'pass=true confirms Python stale>10-tick proxy semantics (tail mean near 0 at p=0.20, not ~0.20).',
        confirmed_stale_semantics: confirmedStale,
        confirmed_instantaneous_semantics: confirmedInstantaneous,
      };
      if (confirmedInstantaneous || !confirmedStale) {
        addFinding('CRITICAL', 'Sandbox g14 does not implement the Python stale>10-tick shadow-loss proxy (instantaneous miss-rate EMA or stale evidence missing)',
          `runtime tail mean g14Rate=${fin(mean)} (noise=0.20 CondB, macros100..255, min=${fin(mn)} max=${fin(mx)}); static stale evidence present=${staticStale} miss test ${JSON.stringify(srcEv && srcEv.telemetry_miss_test)} staleFrac ${JSON.stringify(srcEv && srcEv.g14_stale_frac)} EMA ${JSON.stringify(srcEv && srcEv.g14_ema_update)}`,
          [SANDBOX_REL], 'W1-02', 'suite2_2f_g14');
      }
    } catch (err) {
      g14Probe = { pass: false, error: String(err && err.message ? err.message : err) };
      defect(`Suite2f g14 probe failed: ${g14Probe.error}`);
    }

    sub.shadow_observer_causal_2f = {
      pass: injection.pass && g14Probe.pass === true,
      initial_outage_mismatch_search: initialSearch,
      identical_history_injection: injection,
      g14_semantics_probe: g14Probe,
    };
  }

  const passAll = Object.values(sub).every((s) => s && s.pass === true);
  return { pass: passAll, subparts: sub };
}

// ------------------------------------------------------------------ SUITE 3
function suite3() {
  const orderNote = 'Actual SANDBOX_PRESETS ids in useSimulationController.ts: outage_rescue, condb_buffer_stress, cadence_m64_vs_m1, large_n_extrapolation.';
  // Preset matrix at 192 and 1024 ticks (both arms as separate SandboxEnvs).
  const presetResults = [];
  let presetPass = true;
  const presets = Array.isArray(M.SANDBOX_PRESETS) ? M.SANDBOX_PRESETS : [];
  for (const preset of presets) {
    for (const ticks of [192, 1024]) {
      const runSide = (spec, label) => {
        const armSpec = {
          policy: spec.policy,
          trustRegionOn: spec.trustRegionOn !== undefined ? spec.trustRegionOn : true,
          knockoutMode: spec.knockoutMode || 'full',
        };
        const env = makeEnv({ N: preset.N, cond: preset.cond, policy: spec.policy, trustRegionOn: armSpec.trustRegionOn, knockoutMode: armSpec.knockoutMode },
          { seed: preset.seed, weights: BASE_WEIGHTS, baseRho: preset.baseRho, telemetryNoiseG14: preset.telemetryNoiseG14, faults: preset.faults });
        const { agg, final } = runChecked(env, ticks, armSpec);
        return {
          label: label || spec.label || spec.policy, policy: spec.policy,
          trustRegionOn: armSpec.trustRegionOn, knockoutMode: armSpec.knockoutMode,
          bCap: env.config.bCap,
          final_cumSla: fin(final.cumSla), final_pillars: final.cumPillars,
          rb_mean: fin(agg.rb_sum / Math.max(1, agg.ticks)), rb_min: fin(agg.rb_min), rb_max: fin(agg.rb_max),
          worst_age_max: fin(agg.worst_age_max), worst_age_final: fin(final.worstAge),
          max_pillar_err: fin(agg.max_pillar_err), violations: aggViolations(agg),
          violation_samples: agg.samples, pass: aggPassed(agg),
        };
      };
      const left = runSide(preset.left, 'left');
      const right = runSide(preset.right, 'right');
      // Exogenous fairness: same seed/faults -> freshArrival streams identical.
      let exoMaxFreshDiff = 0;
      {
        const mkSide = (spec) => makeEnv({ N: preset.N, cond: preset.cond, policy: spec.policy, trustRegionOn: spec.trustRegionOn !== undefined ? spec.trustRegionOn : true, knockoutMode: spec.knockoutMode || 'full' },
          { seed: preset.seed, weights: BASE_WEIGHTS, baseRho: preset.baseRho, telemetryNoiseG14: preset.telemetryNoiseG14, faults: preset.faults });
        const eL = mkSide(preset.left); const eR = mkSide(preset.right);
        const probeTicks = Math.min(ticks, 192);
        for (let t = 0; t < probeTicks; t += 1) {
          const sL = eL.stepTick(); const sR = eR.stepTick();
          exoMaxFreshDiff = Math.max(exoMaxFreshDiff, Math.abs(sL.freshArrival - sR.freshArrival), Math.abs(sL.backfillArrival - sR.backfillArrival), Math.abs(sL.g14Rate - sR.g14Rate));
        }
      }
      const rowPass = left.pass && right.pass && exoMaxFreshDiff === 0;
      if (!rowPass) presetPass = false;
      presetResults.push({
        preset_id: preset.id, N: preset.N, cond: preset.cond, seed: preset.seed,
        baseRho: preset.baseRho, telemetryNoiseG14: preset.telemetryNoiseG14, ticks,
        left, right, deltaSla_right_minus_left: fin(right.final_cumSla - left.final_cumSla),
        exogenous_max_stream_diff_probe: fin(exoMaxFreshDiff), pass: rowPass,
      });
      if (!left.pass || !right.pass) {
        addFinding('CRITICAL', `Preset ${preset.id} at ${ticks} ticks violated sandbox invariants`,
          `left violations=${JSON.stringify(left.violations)} right violations=${JSON.stringify(right.violations)} samples=${JSON.stringify({ left: left.violation_samples, right: right.violation_samples }).slice(0, 2000)}`,
          [SANDBOX_REL], null, 'suite3_presets');
        defect(`Suite3 preset ${preset.id}@${ticks}: invariant violations`);
      }
    }
  }

  // Full sweep N x cond x 7 arms, 512 ticks, seed 42, rho .84, noise .07, default faults.
  const sweepRows = [];
  let sweepPass = true;
  for (const N of [6, 16, 32, 64]) {
    for (const cond of ['A', 'B']) {
      for (const arm of ARM_DEFS) {
        const env = makeEnv({ N, cond, policy: arm.policy, trustRegionOn: arm.trustRegionOn, knockoutMode: arm.knockoutMode },
          { seed: 42, weights: BASE_WEIGHTS, baseRho: 0.84, telemetryNoiseG14: 0.07, faults: faultsFor('default', N) });
        const { agg, final } = runChecked(env, 512, arm);
        const pass = aggPassed(agg);
        if (!pass) sweepPass = false;
        sweepRows.push({
          N, cond, arm: arm.id, policy: arm.policy, trustRegionOn: arm.trustRegionOn, knockoutMode: arm.knockoutMode,
          bCap: env.config.bCap, ticks: 512,
          final_cumSla: fin(final.cumSla),
          final_fresh: fin(final.cumPillars.fresh), final_back: fin(final.cumPillars.back),
          final_plrOff: fin(final.cumPillars.plrOff), final_plrOn: fin(final.cumPillars.plrOn), final_undel: fin(final.cumPillars.undel),
          rb_mean: fin(agg.rb_sum / Math.max(1, agg.ticks)), rb_min: fin(agg.rb_min), rb_max: fin(agg.rb_max),
          worst_age_max: fin(agg.worst_age_max), worst_age_final: fin(final.worstAge),
          max_pillar_err: fin(agg.max_pillar_err),
          max_rb_only_delta: arm.knockoutMode === 'rb_only' ? fin(agg.max_rb_only_delta) : null,
          max_node_only_rb_diff: arm.knockoutMode === 'node_only' ? fin(agg.max_node_only_rb_diff) : null,
          violations: aggViolations(agg), pass,
        });
      }
    }
  }
  if (!sweepPass) {
    const bad = sweepRows.filter((r) => !r.pass);
    addFinding('CRITICAL', `Full sweep invariant violations in ${bad.length} row(s)`,
      JSON.stringify(bad.slice(0, 8)), [SANDBOX_REL], null, 'suite3_sweep');
    defect('Suite3 sweep: invariant violations present');
  }
  // V2.2c(M=64) deltas vs others per (N,cond): negative delta = cm64 lower SLA (better).
  const cm64Deltas = [];
  for (const N of [6, 16, 32, 64]) {
    for (const cond of ['A', 'B']) {
      const get = (armId) => sweepRows.find((r) => r.N === N && r.cond === cond && r.arm === armId);
      const cm = get('v22c_cm64');
      const row = { N, cond, v22c_cm64_final_cumSla: cm ? cm.final_cumSla : null, vs: {} };
      for (const other of ['rpq', 'fixed_c2', 'v22c_trust_off', 'v22c_m1', 'v22c_rb_only', 'v22c_node_only']) {
        const o = get(other);
        const delta = cm && o ? fin(cm.final_cumSla - o.final_cumSla) : null;
        row.vs[other] = { other_final_cumSla: o ? o.final_cumSla : null, delta_cm64_minus_other: delta, cm64_better_lower_sla: delta !== null ? delta < 0 : null, tie: delta === 0 };
      }
      cm64Deltas.push(row);
    }
  }
  // Optional heavy-load CondB stress extra (recorded separately; sweep above uses defaults).
  let heavyExtra = null;
  try {
    const rows = [];
    for (const armId of ['rpq', 'v22c_cm64', 'v22c_trust_off']) {
      const arm = armDef(armId);
      const f = faultsFor('default', 32); f.backlogBurstActive = true; f.outageNodes = outageArray(32, [3]);
      const env = makeEnv({ N: 32, cond: 'B', policy: arm.policy, trustRegionOn: arm.trustRegionOn, knockoutMode: arm.knockoutMode },
        { seed: 42, weights: BASE_WEIGHTS, baseRho: 1.15, telemetryNoiseG14: 0.07, bCap: 2000, faults: f });
      const { agg, final } = runChecked(env, 256, arm);
      rows.push({ arm: armId, final_cumSla: fin(final.cumSla), rb_mean: fin(agg.rb_sum / Math.max(1, agg.ticks)), violations: aggViolations(agg), pass: aggPassed(agg) });
    }
    heavyExtra = { pass: rows.every((r) => r.pass), setup: 'N=32 CondB bCap=2000 baseRho=1.15 burst+outage[3] 256 ticks', rows };
  } catch (err) {
    heavyExtra = { pass: false, error: String(err && err.message ? err.message : err) };
  }

  return {
    pass: presetPass && sweepPass && heavyExtra.pass,
    preset_ids_note: orderNote,
    preset_matrix: { pass: presetPass, ticks_list: [192, 1024], results: presetResults },
    full_sweep: {
      pass: sweepPass, N_list: [6, 16, 32, 64], cond_list: ['A', 'B'], arms: ARM_DEFS.map((a) => a.id),
      arm_mapping: 'fixed_c2; rpq; v22c_cm64 trust=true/full; v22c_m1 trust=true/full; v22c_trust_off = v22c_cm64+trustRegionOn:false; v22c_rb_only = v22c_cm64+knockoutMode:rb_only; v22c_node_only = v22c_cm64+knockoutMode:node_only',
      ticks_per_row: 512, seed: 42, baseRho: 0.84, telemetryNoiseG14: 0.07, faults: 'default (makeDefaultFaults(N))',
      rows: sweepRows,
    },
    v22c_cm64_deltas: cm64Deltas,
    heavy_stress_extra: heavyExtra,
  };
}

// ------------------------------------------------------------------ SUITE 4
function loadBundleFile(file) {
  return JSON.parse(fs.readFileSync(path.join(TRACES_DIR, file), 'utf8'));
}
function suite4() {
  const result = {
    pass: false, manifest_valid: false, bundles: [], total_arms: 0,
    live_parity: null, interpolation: null, key_moments: null, walkthrough: null,
    replay04_honesty: null, observations: {},
  };
  let manifest = null;
  const bundlesById = new Map();
  try {
    manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
    if (typeof M.validateReplayManifest === 'function') M.validateReplayManifest(manifest);
    result.manifest_valid = true;
  } catch (err) {
    addFinding('CRITICAL', 'Replay manifest load/validation failed', String(err && err.message ? err.message : err),
      ['web_demo/public/traces/manifest.json'], null, 'suite4_manifest');
    defect(`Suite4 manifest invalid: ${err && err.message}`);
    result.interpolation = { pass: false, error: 'manifest invalid' };
    return result;
  }
  const entries = Array.isArray(manifest.bundles) ? manifest.bundles : [];
  let hashesOk = entries.length === 4;
  let armsTotal = 0;
  for (const entry of entries) {
    const abs = path.join(TRACES_DIR, entry.file);
    const info = fileInfo(abs);
    let bundle = null; let valid = false; let errMsg = null;
    try {
      bundle = JSON.parse(fs.readFileSync(abs, 'utf8'));
      if (typeof M.validateReplayBundle === 'function') M.validateReplayBundle(bundle);
      valid = true;
    } catch (err) { errMsg = String(err && err.message ? err.message : err); }
    const hashMatch = !info.missing && info.sha256 === entry.sha256 && info.bytes === entry.bytes;
    if (!hashMatch || !valid) hashesOk = false;
    if (bundle) {
      bundlesById.set(entry.id, bundle);
      armsTotal += Array.isArray(bundle.meta.arms) ? bundle.meta.arms.length : 0;
    }
    result.bundles.push({
      id: entry.id, file: entry.file, N: entry.N, cond: entry.cond, bCap: entry.bCap,
      manifest_sha256: entry.sha256, manifest_bytes: entry.bytes,
      disk_sha256: info.sha256, disk_bytes: info.bytes, hash_matches_manifest: hashMatch,
      valid, validation_error: errMsg,
      arms: bundle && bundle.meta ? bundle.meta.arms : null,
      frames: bundle ? bundle.frames.length : 0,
      live_frames: bundle ? bundle.frames.filter((f) => f.liveModelInput !== null).length : 0,
      summaries: bundle ? Object.fromEntries(Object.entries(bundle.policies).map(([k, v]) => [k, fin(v.slaTotal)])) : null,
    });
  }
  result.total_arms = armsTotal;
  if (armsTotal !== 14) {
    addFinding('MAJOR', `Total replay arms across bundles is ${armsTotal}, expected 14 (3+4+4+3)`,
      JSON.stringify(result.bundles.map((b) => ({ id: b.id, arms: b.arms }))),
      ['web_demo/public/traces/manifest.json'], null, 'suite4_arms');
    defect(`Suite4: total arms ${armsTotal} != 14`);
  }

  // Live TS parity via evaluateLiveReplayBundle.
  const liveMaps = new Map();
  const parityPerBundle = [];
  let parityOverallMax = 0; let parityFrames = 0; let parityScalars = 0; let parityPass = true;
  for (const entry of entries) {
    const bundle = bundlesById.get(entry.id);
    if (!bundle) { parityPass = false; continue; }
    try {
      const liveMap = M.evaluateLiveReplayBundle(BASE_WEIGHTS, bundle);
      liveMaps.set(entry.id, liveMap);
      let mx = 0;
      for (const r of liveMap.values()) mx = Math.max(mx, r.maxAbsDiff);
      const scalars = liveMap.size * (3 + 2 * bundle.meta.N);
      parityFrames += liveMap.size; parityScalars += scalars;
      parityOverallMax = Math.max(parityOverallMax, mx);
      const expectedLive = bundle.frames.filter((f) => f.liveModelInput !== null).length;
      const pass = liveMap.size === expectedLive && mx < 1e-10;
      if (!pass) parityPass = false;
      parityPerBundle.push({ id: entry.id, live_frames: liveMap.size, expected_live_frames: expectedLive, scalar_comparisons: scalars, max_abs_diff: fin(mx), pass });
    } catch (err) {
      parityPass = false;
      parityPerBundle.push({ id: entry.id, live_frames: 0, error: String(err && err.message ? err.message : err), pass: false });
      addFinding('CRITICAL', `Live replay parity evaluation threw for ${entry.id}`, String(err && err.message ? err.message : err),
        ['web_demo/public/traces/' + entry.file], null, 'suite4_live_parity');
    }
  }
  if (parityFrames !== 71) parityPass = false;
  result.live_parity = {
    pass: parityPass, live_decision_frames_checked: parityFrames, expected_total: 71,
    scalar_comparisons: parityScalars, max_abs_diff_overall: fin(parityOverallMax),
    gate: 1e-10, per_bundle: parityPerBundle,
  };
  if (!parityPass) {
    addFinding('CRITICAL', 'Live TS ShadowNetV2Engine replay parity failed (frame count or max-abs-diff gate)',
      JSON.stringify(result.live_parity), [SHADOWNET_REL], null, 'suite4_live_parity');
    defect('Suite4: live parity gate failed');
  }

  // Dense interpolation: every bundle x every arm as right (left = scenario default).
  const trustOnArms = new Set(['v22c_cm64', 'v22c_m1']);
  const interpCombos = [];
  let interpPass = true;
  let totalSamples = 0;
  let globalMaxAgeAbs = 0;
  let mRbWhenRightM1 = null; let mNodeWhenRightM1 = null;
  const fractionalExamples = [];
  for (const entry of entries) {
    const bundle = bundlesById.get(entry.id);
    if (!bundle) continue;
    const liveMap = liveMaps.get(entry.id) || new Map();
    const scenMeta = (M.REPLAY_SCENARIO_META && M.REPLAY_SCENARIO_META[entry.id]) || null;
    const defaultLeft = scenMeta && scenMeta.defaultLeftArm ? scenMeta.defaultLeftArm : bundle.meta.arms[0];
    const comboDefs = bundle.meta.arms.map((rightArm) => ({ leftArm: defaultLeft, rightArm, combo: `left=${defaultLeft},right=${rightArm}` }));
    // Extra left-default check: left = first arm, right = last arm.
    comboDefs.push({ leftArm: bundle.meta.arms[0], rightArm: bundle.meta.arms[bundle.meta.arms.length - 1], combo: `left_default_extra_left=${bundle.meta.arms[0]},right=${bundle.meta.arms[bundle.meta.arms.length - 1]}` });
    for (const combo of comboDefs) {
      const rec = {
        bundle_id: entry.id, combo: combo.combo, leftArm: combo.leftArm, rightArm: combo.rightArm,
        samples: 0, nan_inf_samples: 0, neg_queue_samples: 0, monotonic_violations: 0,
        fractional_tick_samples: 0, null_age_samples: 0, numeric_age_samples: 0,
        rb_range_samples: 0, trust_interp_violations: 0, pillar_violations: 0,
        max_pillar_err: 0, max_age_abs_interpolated: 0, examples: [],
      };
      let prevCumL = -Infinity; let prevCumR = -Infinity;
      const pushEx = (ex) => { if (rec.examples.length < 3) rec.examples.push(ex); };
      for (let idx = 0; idx < bundle.frames.length - 1; idx += 1) {
        for (let k = 0; k <= 20; k += 1) {
          const cursor = idx + k / 20;
          let snap = null;
          try {
            snap = M.interpolateReplaySnapshot(bundle, cursor, liveMap, combo.leftArm, combo.rightArm);
          } catch (err) {
            rec.nan_inf_samples += 1; interpPass = false;
            pushEx({ cursor, error: String(err && err.message ? err.message : err) });
            continue;
          }
          rec.samples += 1; totalSamples += 1;
          if (!Number.isInteger(snap.tick) || !Number.isInteger(snap.envTick)) {
            rec.fractional_tick_samples += 1;
            if (fractionalExamples.length < 3) {
              fractionalExamples.push({ bundle_id: entry.id, cursor: fin(cursor), interpolated_tick: fin(snap.tick), interpolated_envTick: fin(snap.envTick) });
            }
          }
          if (combo.rightArm === 'v22c_m1' && mRbWhenRightM1 === null && snap.brain) {
            mRbWhenRightM1 = snap.brain.mRb; mNodeWhenRightM1 = snap.brain.mNode;
          }
          if (countNonFinite(snap) > 0) { rec.nan_inf_samples += 1; pushEx({ cursor, kind: 'nonfinite' }); }
          const sides = [
            { view: snap.left, arm: combo.leftArm, prev: prevCumL, key: 'left' },
            { view: snap.right, arm: combo.rightArm, prev: prevCumR, key: 'right' },
          ];
          for (const side of sides) {
            const v = side.view;
            for (const nd of v.nodes) {
              if (nd.qFresh < -1e-12 || nd.qBack < -1e-12) { rec.neg_queue_samples += 1; pushEx({ cursor, kind: 'neg_queue', side: side.key, qFresh: fin(nd.qFresh), qBack: fin(nd.qBack) }); break; }
              // Replay ages are null (not recorded in bundles) — null is the
              // honest value; only NUMERIC ages count toward fabrication.
              if (typeof nd.ageFresh === 'number') globalMaxAgeAbs = Math.max(globalMaxAgeAbs, Math.abs(nd.ageFresh));
              if (typeof nd.ageBack === 'number') globalMaxAgeAbs = Math.max(globalMaxAgeAbs, Math.abs(nd.ageBack));
              if (typeof nd.ageFresh === 'number') rec.max_age_abs_interpolated = Math.max(rec.max_age_abs_interpolated, Math.abs(nd.ageFresh));
              if (typeof nd.ageBack === 'number') rec.max_age_abs_interpolated = Math.max(rec.max_age_abs_interpolated, Math.abs(nd.ageBack));
              if (nd.ageFresh === null || nd.ageBack === null) rec.null_age_samples = (rec.null_age_samples || 0) + 1;
              else rec.numeric_age_samples = (rec.numeric_age_samples || 0) + 1;
            }
            if (v.rbEff < -1e-12 || v.rbEff > 0.45 + 1e-12) { rec.rb_range_samples += 1; pushEx({ cursor, kind: 'rb_range', side: side.key, rbEff: fin(v.rbEff) }); }
            if (v.cumSla < side.prev - 1e-6) { rec.monotonic_violations += 1; pushEx({ cursor, kind: 'cumSla_nonmonotonic', side: side.key, prev: fin(side.prev), now: fin(v.cumSla) }); }
            if (trustOnArms.has(side.arm)) {
              if (v.rbEff < v.trustLow - 1e-9 || v.rbEff > v.trustHigh + 1e-9) {
                rec.trust_interp_violations += 1;
                pushEx({ cursor, kind: 'trust_interp', side: side.key, arm: side.arm, rbEff: fin(v.rbEff), trustLow: fin(v.trustLow), trustHigh: fin(v.trustHigh) });
              }
            }
            const perr = Math.abs(v.cumPillars.fresh + v.cumPillars.back + v.cumPillars.plrOff + v.cumPillars.plrOn + v.cumPillars.undel - v.cumSla);
            rec.max_pillar_err = Math.max(rec.max_pillar_err, perr);
            if (!(perr < 1e-5)) { rec.pillar_violations += 1; pushEx({ cursor, kind: 'pillar', side: side.key, err: fin(perr) }); }
          }
          prevCumL = snap.left.cumSla; prevCumR = snap.right.cumSla;
        }
      }
      // Snapshot SLA_v3 is a ratio snapshot, legitimately non-monotonic
      // (D-16; the frozen bundles themselves drop between frames and the
      // interpolation is faithful). Non-monotonicity is recorded as
      // informational only. Real violations still fail the combo:
      // NaN/non-finite, negative queues, rb range, trust-band, pillar
      // conservation, fractional tick/envTick.
      rec.snapshot_nonmonotonic_informational = rec.monotonic_violations > 0;
      const comboPass = rec.nan_inf_samples === 0 && rec.neg_queue_samples === 0
        && rec.fractional_tick_samples === 0
        && rec.rb_range_samples === 0 && rec.trust_interp_violations === 0 && rec.pillar_violations === 0;
      rec.pass = comboPass;
      if (!comboPass) interpPass = false;
      interpCombos.push(rec);
    }
  }
  const agesFabricatedZero = totalSamples > 0
    && interpCombos.some((c) => (c.numeric_age_samples || 0) > 0)
    && globalMaxAgeAbs === 0;
  const mRbHardcodedWrong = mRbWhenRightM1 !== null && mRbWhenRightM1 !== 1;
  result.interpolation = {
    pass: interpPass, total_samples: totalSamples, combos: interpCombos,
    interpolated_node_ages_all_zero: agesFabricatedZero, max_abs_interpolated_age: fin(globalMaxAgeAbs),
    replay_node_ages_null_samples: interpCombos.reduce((a, c) => a + (c.null_age_samples || 0), 0),
    replay_node_ages_numeric_samples: interpCombos.reduce((a, c) => a + (c.numeric_age_samples || 0), 0),
    replay_node_ages_are_null: interpCombos.reduce((a, c) => a + (c.numeric_age_samples || 0), 0) === 0
      && interpCombos.reduce((a, c) => a + (c.null_age_samples || 0), 0) > 0,
    snapshot_nonmonotonic_total: interpCombos.reduce((a, c) => a + (c.monotonic_violations || 0), 0),
    snapshot_nonmonotonic_informational: interpCombos.reduce((a, c) => a + (c.monotonic_violations || 0), 0) > 0,
    brain_mRb_when_right_is_v22c_m1: mRbWhenRightM1, brain_mNode_when_right_is_v22c_m1: mNodeWhenRightM1,
    fractional_tick_examples: fractionalExamples,
    note: 'cursor = frame_idx + k/20 for k=0..20 over every interval; trust check compares interpolated rbEff to interpolated [trustLow,trustHigh] for v22c_cm64/v22c_m1 sides.',
  };
  if (!interpPass) {
    const bad = interpCombos.filter((c) => !c.pass);
    addFinding('MAJOR', 'Dense replay interpolation produced physical invariant violations',
      JSON.stringify(bad.slice(0, 4)), ['web_demo/src/hooks/useSimulationController.ts'], 'W1-13', 'suite4_interpolation');
    defect('Suite4: interpolation violations present');
  }
  if (agesFabricatedZero) {
    addFinding('MAJOR', 'Interpolated replay node ages are fabricated as 0.0/0.0s at every dense sample',
      `total_samples=${totalSamples} max_abs_interpolated_age=${globalMaxAgeAbs}; stage nodes ageFresh/ageBack hardcoded 0 in buildReplayPolicyView (useSimulationController.ts:443-444 per W1 evidence lines; runtime samples all zero)`,
      ['web_demo/src/hooks/useSimulationController.ts'], 'W1-09', 'suite4_interpolation');
    defect('Suite4: replay interpolated ages all zero (W1-09)');
  }
  if (mRbHardcodedWrong) {
    addFinding('MAJOR', 'Replay Brain mRb remains hardcoded 64 even when the right arm is v22c_m1',
      `brain.mRb observed at first v22c_m1-right interpolation sample = ${mRbWhenRightM1} (expected 1), mNode=${mNodeWhenRightM1}`,
      ['web_demo/src/hooks/useSimulationController.ts'], 'W1-11', 'suite4_interpolation');
    defect('Suite4: brain mRb hardcoded for M=1 right arm (W1-11)');
  }
  if (fractionalExamples.length > 0) {
    addFinding('MINOR', 'Replay interpolation exposes fractional tick/envTick phantom times between sparse keyframes',
      JSON.stringify(fractionalExamples), ['web_demo/src/hooks/useSimulationController.ts'], 'W1-13', 'suite4_interpolation');
  }

  // Key moments exact-frame mapping.
  const kmResults = [];
  let kmPass = true;
  for (const entry of entries) {
    const bundle = bundlesById.get(entry.id);
    if (!bundle) { kmPass = false; continue; }
    const ticks = new Set(bundle.frames.map((f) => f.tick));
    for (const km of bundle.keyMoments) {
      const exact = ticks.has(km.tick);
      if (!exact) kmPass = false;
      kmResults.push({ bundle_id: entry.id, tick: km.tick, label: km.label, exact_frame_exists: exact });
    }
  }
  result.key_moments = { pass: kmPass, moments: kmResults };
  if (!kmPass) {
    addFinding('MAJOR', 'A bundle keyMoment tick does not map to an exact recorded frame',
      JSON.stringify(kmResults.filter((r) => !r.exact_frame_exists)), ['web_demo/public/traces/manifest.json'], null, 'suite4_key_moments');
    defect('Suite4: key moment without exact frame');
  }

  // Walkthrough steps 1..4 story facts.
  const steps = Array.isArray(M.WALKTHROUGH_STEPS) ? M.WALKTHROUGH_STEPS : [];
  const stepResults = [];
  let stepsCorePass = true;
  const presetsById = new Map((Array.isArray(M.SANDBOX_PRESETS) ? M.SANDBOX_PRESETS : []).map((p) => [p.id, p]));
  const slaOf = (bundle, arm) => (bundle && bundle.policies[arm] ? fin(bundle.policies[arm].slaTotal) : null);
  for (const step of steps) {
    const rec = { number: step.number, id: step.id, mode: step.mode, pass: false, measured: {} };
    stepResults.push(rec);
    if (step.mode === 'replay') {
      const bundle = bundlesById.get(step.bundleId);
      rec.measured.bundle_found = Boolean(bundle);
      if (!bundle) { stepsCorePass = false; continue; }
      const frameOk = Number.isInteger(step.keyMomentFrameIndex) && step.keyMomentFrameIndex >= 0 && step.keyMomentFrameIndex < bundle.frames.length;
      const frame = frameOk ? bundle.frames[step.keyMomentFrameIndex] : null;
      rec.measured.frame_index_valid = frameOk;
      rec.measured.frame_tick_matches = frame ? frame.tick === step.keyMomentTick : false;
      rec.measured.arms_present = bundle.meta.arms.includes(step.leftArm) && bundle.meta.arms.includes(step.rightArm);
      rec.measured.frame_tick = frame ? frame.tick : null;
      rec.measured.frame_true_outage_count = frame ? frame.trueOutageMask.filter((v) => v === 1).length : null;
      const fp = (arm) => (frame && frame.policies[arm] ? frame.policies[arm] : null);
      if (step.number === 1) {
        const fL = fp('fixed_c2'); const fR = fp('v22c_cm64'); const fP = fp('rpq');
        rec.measured.at_frame = fL && fR ? {
          fixed_rbEff: fin(fL.rbEff), cm64_rbEff: fin(fR.rbEff), rpq_rbEff: fP ? fin(fP.rbEff) : null,
          fixed_cumSla: fin(fL.cumSla), cm64_cumSla: fin(fR.cumSla),
        } : null;
        rec.measured.final_sla = { fixed_c2: slaOf(bundle, 'fixed_c2'), v22c_cm64: slaOf(bundle, 'v22c_cm64'), rpq: slaOf(bundle, 'rpq') };
        const finalsOk = Math.abs(rec.measured.final_sla.fixed_c2 - 34.31) < 0.05
          && Math.abs(rec.measured.final_sla.v22c_cm64 - 16.70) < 0.05
          && Math.abs(rec.measured.final_sla.rpq - 16.79) < 0.05;
        rec.measured.final_claims_match_rounded = finalsOk;
        rec.pass = Boolean(rec.measured.frame_index_valid && rec.measured.frame_tick_matches && rec.measured.arms_present
          && rec.measured.frame_true_outage_count > 0 && finalsOk);
      } else if (step.number === 2) {
        const fOff = fp('v22c_trust_off'); const fOn = fp('v22c_cm64');
        rec.measured.at_frame = fOff && fOn ? {
          trust_off_rbEff: fin(fOff.rbEff), cm64_rbEff: fin(fOn.rbEff),
          cm64_trustLow: fin(fOn.trustLow), cm64_trustHigh: fin(fOn.trustHigh),
          cm64_cumSla: fin(fOn.cumSla), trust_off_cumSla: fin(fOff.cumSla),
          rb_divergence_cm64_minus_off: fin(fOn.rbEff - fOff.rbEff),
        } : null;
        rec.measured.final_sla = { v22c_trust_off: slaOf(bundle, 'v22c_trust_off'), v22c_cm64: slaOf(bundle, 'v22c_cm64'), rpq: slaOf(bundle, 'rpq'), fixed_c2: slaOf(bundle, 'fixed_c2') };
        const finalsOk = Math.abs(rec.measured.final_sla.v22c_trust_off - 73.72) < 0.05
          && Math.abs(rec.measured.final_sla.v22c_cm64 - 40.15) < 0.05
          && Math.abs(rec.measured.final_sla.rpq - 41.35) < 0.05
          && Math.abs(rec.measured.final_sla.fixed_c2 - 41.34) < 0.05;
        const within = fOn ? (fOn.rbEff >= fOn.trustLow - 1e-12 && fOn.rbEff <= fOn.trustHigh + 1e-12) : false;
        rec.measured.cm64_within_trust_at_frame = within;
        rec.measured.final_claims_match_rounded = finalsOk;
        rec.pass = Boolean(rec.measured.frame_index_valid && rec.measured.frame_tick_matches && rec.measured.arms_present && within
          && rec.measured.at_frame && rec.measured.at_frame.rb_divergence_cm64_minus_off > 0.05 && finalsOk);
      } else if (step.number === 3) {
        const fM1 = fp('v22c_m1'); const fM64 = fp('v22c_cm64');
        rec.measured.at_frame = fM1 && fM64 ? {
          m1_rbEff: fin(fM1.rbEff), cm64_rbEff: fin(fM64.rbEff),
          rbEff_abs_diff: fin(Math.abs(fM1.rbEff - fM64.rbEff)),
          m1_cumSla: fin(fM1.cumSla), cm64_cumSla: fin(fM64.cumSla),
          cumSla_abs_diff: fin(Math.abs(fM1.cumSla - fM64.cumSla)),
        } : null;
        rec.measured.final_sla = { v22c_cm64: slaOf(bundle, 'v22c_cm64'), v22c_m1: slaOf(bundle, 'v22c_m1') };
        const finalsOk = Math.abs(rec.measured.final_sla.v22c_cm64 - 109.11) < 0.05
          && Math.abs(rec.measured.final_sla.v22c_m1 - 109.31) < 0.05;
        const visible = rec.measured.at_frame ? (rec.measured.at_frame.rbEff_abs_diff > 1e-9 || rec.measured.at_frame.cumSla_abs_diff > 1e-9) : false;
        rec.measured.divergence_visible_at_frame64 = visible;
        rec.measured.divergence_visible_at_key_frame = visible;
        rec.measured.key_frame_tick = step.keyMomentTick;
        rec.measured.key_frame_index = step.keyMomentFrameIndex;
        rec.measured.final_claims_match_rounded = finalsOk;
        const consultedOnceText = Boolean(srcEv && srcEv.walk_consulted_once_claim);
        rec.measured.consulted_once_claim_in_step_text = consultedOnceText;
        rec.measured.consulted_once_evidence = srcEv ? { walk_line: srcEv.walk_consulted_once_claim, engine_forward_line: srcEv.engine_forward_every_step, cadence_probe_calls: cadenceProbeResult ? cadenceProbeResult.engine_step_calls_observed : null } : null;
        rec.pass = Boolean(rec.measured.frame_index_valid && rec.measured.frame_tick_matches && rec.measured.arms_present && finalsOk && visible);
        if (consultedOnceText) {
          addFinding('MAJOR', 'Walkthrough Step 3 claims the actor is consulted once every 64 ticks — false: the engine forwards (GRU update) on every call/tick',
            `step text evidence ${JSON.stringify(srcEv.walk_consulted_once_claim)}; engine forward line ${JSON.stringify(srcEv.engine_forward_every_step)}; cadence probe step calls=${cadenceProbeResult ? cadenceProbeResult.engine_step_calls_observed : 'n/a'} over 130 ticks; frame64 measured ${JSON.stringify(rec.measured.at_frame)} divergence_visible=${visible}`,
            [WALK_REL, SHADOWNET_REL], 'W1-10', 'suite4_walkthrough_step3');
        }
        if (!visible) {
          addFinding('MAJOR', `Step 3 key frame (tick ${step.keyMomentTick}) shows zero visible M=64 vs M=1 divergence in rbEff/cumSla`,
            `measured at frame: ${JSON.stringify(rec.measured.at_frame)}`, [WALK_REL], 'W1-10', 'suite4_walkthrough_step3');
        }
      }
      if (!rec.pass && step.number !== 3) stepsCorePass = false;
      if (step.number === 3 && !(rec.measured.frame_index_valid && rec.measured.frame_tick_matches && rec.measured.arms_present && rec.measured.final_claims_match_rounded)) stepsCorePass = false;
    } else if (step.mode === 'sandbox') {
      const preset = presetsById.get(step.presetId);
      rec.measured.preset_found = Boolean(preset);
      if (preset) {
        rec.measured.preset = { id: preset.id, N: preset.N, cond: preset.cond, left: preset.left.policy, right: preset.right.policy };
      }
      const b4 = bundlesById.get('replay_04_moduleD_4phase_shift');
      const sFixed = slaOf(b4, 'fixed_c2'); const sRpq = slaOf(b4, 'rpq'); const sCm = slaOf(b4, 'v22c_cm64');
      rec.measured.replay04_final_sla = { fixed_c2: sFixed, rpq: sRpq, v22c_cm64: sCm };
      rec.measured.replay04_cm64_minus_rpq = sCm !== null && sRpq !== null ? fin(sCm - sRpq) : null;
      rec.measured.replay04_fixed_is_lowest = sFixed !== null && sRpq !== null && sCm !== null && sFixed < sRpq && sFixed < sCm;
      const arithOk = rec.measured.replay04_cm64_minus_rpq !== null && Math.abs(rec.measured.replay04_cm64_minus_rpq - 0.14) < 0.02;
      rec.measured.replay04_arithmetic_matches_step4_text = arithOk;
      const stepText = String(step.honestNoteKey || '') + String(step.takeawayKey || '');
      rec.measured.ghent_claim_present_in_step_text = stepText.includes('Ghent') && stepText.includes('+2.9916');
      rec.measured.ghent_claim_verifiable_from_bundles = false;
      rec.measured.paper_aggregate_tag_present = String(step.takeawayKey || '').includes('[Paper aggregate');
      rec.pass = Boolean(preset && preset.N === 64 && preset.cond === 'B' && rec.measured.replay04_fixed_is_lowest && arithOk);
      if (!rec.pass) stepsCorePass = false;
      if (rec.measured.ghent_claim_present_in_step_text && !rec.measured.paper_aggregate_tag_present) {
        addFinding('MINOR', 'Step 4 Ghent unseen-data claim (+2.9916) is present in walkthrough text but not verifiable from the published replay bundles (held-out data not accessed by design)',
          `replay_04 arithmetic measured: fixed=${sFixed} rpq=${sRpq} cm64=${sCm} cm64-rpq=${rec.measured.replay04_cm64_minus_rpq}; Ghent figure appears only as prose in walkthroughSteps.ts step 4 honestNote.`,
          [WALK_REL, 'web_demo/public/traces/replay_04_moduleD_4phase_shift.json'], null, 'suite4_walkthrough_step4');
      }
    }
    if (!rec.pass && step.number !== 3) {
      addFinding('MAJOR', `Walkthrough step ${step.number} story/binding check failed`,
        JSON.stringify(rec.measured).slice(0, 2000), [WALK_REL], null, 'suite4_walkthrough');
      defect(`Suite4 walkthrough step ${step.number} failed`);
    }
  }
  const step3Rec = stepResults.find((r) => r.number === 3);
  result.walkthrough = {
    pass: stepsCorePass && stepResults.length === 4,
    steps: stepResults,
    step3_pass_including_visible_divergence: step3Rec ? step3Rec.pass : false,
  };

  // replay_04 framing honesty.
  {
    const b4 = bundlesById.get('replay_04_moduleD_4phase_shift');
    const sFixed = slaOf(b4, 'fixed_c2'); const sRpq = slaOf(b4, 'rpq'); const sCm = slaOf(b4, 'v22c_cm64');
    const meta4 = (M.REPLAY_SCENARIO_META && M.REPLAY_SCENARIO_META['replay_04_moduleD_4phase_shift']) || null;
    const note = meta4 ? String(meta4.honestNote || '') : '';
    result.replay04_honesty = {
      final_sla: { fixed_c2: sFixed, rpq: sRpq, v22c_cm64: sCm },
      fixed_c2_is_lowest: sFixed !== null && sRpq !== null && sCm !== null && sFixed < sRpq && sFixed < sCm,
      v22c_cm64_slightly_worse_than_rpq: sCm !== null && sRpq !== null && sCm > sRpq,
      cm64_minus_rpq: sCm !== null && sRpq !== null ? fin(sCm - sRpq) : null,
      honest_note_mentions_worse_and_lowest: note.includes('WORSE') && note.includes('LOWEST'),
      no_false_win_claim: sCm !== null && sRpq !== null && sCm > sRpq && note.includes('WORSE'),
    };
    if (!result.replay04_honesty.no_false_win_claim) {
      addFinding('MAJOR', 'replay_04 framing does not honestly present V2.2c as slightly worse than RPQ with Fixed-C2 lowest',
        JSON.stringify(result.replay04_honesty), [WALK_REL], null, 'suite4_replay04');
      defect('Suite4: replay_04 honesty framing failed');
    }
  }

  result.pass = Boolean(result.manifest_valid && hashesOk && armsTotal === 14 && parityPass && interpPass && kmPass
    && stepsCorePass && stepResults.length === 4 && step3Rec && step3Rec.pass
    && !agesFabricatedZero && !mRbHardcodedWrong && result.replay04_honesty && result.replay04_honesty.no_false_win_claim);
  return result;
}

// ------------------------------------------------------------------ SUITE 5
function contentTypeFor(p) {
  const ext = path.extname(p).toLowerCase();
  if (ext === '.html') return 'text/html; charset=utf-8';
  if (ext === '.js' || ext === '.mjs') return 'text/javascript; charset=utf-8';
  if (ext === '.css') return 'text/css; charset=utf-8';
  if (ext === '.json') return 'application/json; charset=utf-8';
  return 'application/octet-stream';
}
function httpRequestRaw(port, rawPath) {
  return new Promise((resolve, reject) => {
    const req = http.request(
      { hostname: '127.0.0.1', port, path: rawPath, method: 'GET', agent: false, headers: { connection: 'close' } },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => resolve({ status: res.statusCode || 0, headers: res.headers || {}, body: Buffer.concat(chunks) }));
      },
    );
    req.on('error', reject);
    req.setTimeout(15000, () => req.destroy(new Error(`timeout fetching ${rawPath}`)));
    req.end();
  });
}
async function suite5() {
  const out = {
    pass: false, dist_exists: false, prefix: PREFIX, host: '127.0.0.1', port: null,
    server_started: false, server_closed: false, requests: [], refs: [],
    js_scan: null, dist_hashes: null, notes: [],
  };
  if (!fs.existsSync(DIST_INDEX)) {
    addFinding('MAJOR', 'Built dist/index.html is missing — preview-server smoke test cannot pass (no build performed by this audit)',
      `missing: ${relPosix(DIST_INDEX)}`, ['web_demo/dist/index.html'], null, 'suite5_http');
    defect('Suite5: dist/index.html missing');
    out.notes.push('dist missing; recorded failure without crashing');
    return out;
  }
  out.dist_exists = true;
  const indexText = fs.readFileSync(DIST_INDEX, 'utf8');
  const refRe = /(?:src|href)\s*=\s*"([^"]+)"/g;
  let m;
  while ((m = refRe.exec(indexText)) !== null) {
    const ref = m[1];
    let classification = 'other';
    if (ref.startsWith('./')) classification = 'relative_dot_slash';
    else if (ref.startsWith('/')) classification = 'root_absolute';
    else if (/^https?:\/\//i.test(ref)) classification = 'external';
    out.refs.push({ ref, classification, clean_ref: ref.startsWith('./') ? ref.slice(2) : ref });
  }
  // JS scan over built assets.
  const assetFiles = walkFiles(path.join(DIST_DIR, 'assets')).filter((f) => f.toLowerCase().endsWith('.js'));
  let rootAbsFetch = 0; let quotedRoot = 0; let cdnSuspects = 0; let relModelRefs = 0; let relManifestRefs = 0;
  const cdnNeedles = ['cdn.jsdelivr', 'unpkg.com', 'cdnjs.cloudflare', 'fonts.googleapis', 'cdn.tailwindcss'];
  const jsTexts = [];
  for (const f of assetFiles) {
    const t = fs.readFileSync(f, 'utf8');
    jsTexts.push(t);
    rootAbsFetch += [...t.matchAll(/fetch\s*\(\s*(['"`])\//g)].length;
    quotedRoot += [...t.matchAll(/(['"`])\/(models|traces|assets)\//g)].length;
    const low = t.toLowerCase();
    for (const ndl of cdnNeedles) cdnSuspects += low.split(ndl).length - 1;
    relModelRefs += low.split('models/v22c_pilot_best.json').length - 1;
    relManifestRefs += low.split('traces/manifest.json').length - 1;
  }
  out.js_scan = {
    js_files_scanned: assetFiles.map((f) => relPosix(f)),
    root_absolute_fetch_url_count: rootAbsFetch,
    quoted_root_models_traces_assets_count: quotedRoot,
    external_cdn_host_occurrences: cdnSuspects,
    relative_model_ref_occurrences: relModelRefs,
    relative_manifest_ref_occurrences: relManifestRefs,
    pass: rootAbsFetch === 0 && quotedRoot === 0 && cdnSuspects === 0,
  };
  out.dist_hashes = {
    index: fileInfo(DIST_INDEX),
    assets: walkFiles(path.join(DIST_DIR, 'assets')).map((f) => fileInfo(f)),
  };

  let server = null;
  const sendText = (res, status, text) => {
    const body = Buffer.from(text, 'utf8');
    res.writeHead(status, { 'Content-Type': 'text/plain; charset=utf-8', 'Content-Length': body.length });
    res.end(body);
  };
  const handler = (req, res) => {
    try {
      const rawUrl = req.url || '/';
      const rawPath = rawUrl.split('?')[0].split('#')[0];
      let decoded;
      try { decoded = decodeURIComponent(rawPath); } catch { sendText(res, 400, 'bad request\n'); return; }
      if (decoded.includes('\\') || decoded.includes('\0')) { sendText(res, 404, 'not found\n'); return; }
      if (!decoded.startsWith(PREFIX)) { sendText(res, 404, 'not found\n'); return; }
      let rel = decoded.slice(PREFIX.length);
      if (rel === '') rel = 'index.html';
      const segments = rel.split('/');
      if (segments.some((s) => s === '..' || s === '')) { sendText(res, 404, 'not found\n'); return; }
      const resolved = path.resolve(DIST_DIR, rel);
      if (!(resolved === DIST_DIR || resolved.startsWith(DIST_DIR + path.sep))) { sendText(res, 404, 'not found\n'); return; }
      let stat;
      try { stat = fs.statSync(resolved); } catch { sendText(res, 404, 'not found\n'); return; }
      if (!stat.isFile()) { sendText(res, 404, 'not found\n'); return; }
      const body = fs.readFileSync(resolved);
      res.writeHead(200, { 'Content-Type': contentTypeFor(resolved), 'Content-Length': body.length });
      res.end(body);
    } catch {
      try { sendText(res, 500, 'internal error\n'); } catch { /* response gone */ }
    }
  };

  async function record(rawPath, expectedStatus, diskPath) {
    const outcome = await httpRequestRaw(out.port, rawPath);
    const sha = sha256Hex(outcome.body);
    let shaMatch = null;
    if (diskPath && fs.existsSync(diskPath)) shaMatch = sha === sha256Hex(fs.readFileSync(diskPath));
    const pass = outcome.status === expectedStatus && shaMatch !== false;
    const rec = { path: rawPath, status: outcome.status, expected_status: expectedStatus, bytes: outcome.body.length, sha256: sha, sha_matches_disk: shaMatch, pass };
    out.requests.push(rec);
    return { ...rec, body: outcome.body };
  }

  try {
    server = http.createServer(handler);
    await new Promise((resolve, reject) => {
      server.once('error', reject);
      server.listen(0, '127.0.0.1', () => { server.removeListener('error', reject); resolve(); });
    });
    out.server_started = true;
    const addr = server.address();
    out.port = addr && typeof addr === 'object' ? addr.port : null;
    if (!out.port) throw new Error('server did not report an ephemeral port');

    const idx = await record(PREFIX, 200, DIST_INDEX);
    if (!idx.pass) defect(`Suite5: GET ${PREFIX} failed status=${idx.status}`);
    for (const r of out.refs) {
      if (r.classification !== 'relative_dot_slash') {
        defect(`Suite5: index ref not ./-relative (${r.ref}, ${r.classification})`);
        continue;
      }
      const rec = await record(PREFIX + r.clean_ref, 200, path.join(DIST_DIR, ...r.clean_ref.split('/')));
      if (!rec.pass) defect(`Suite5: asset ${rec.path} failed status=${rec.status}`);
    }
    if (out.refs.length === 0) defect('Suite5: no asset refs parsed from dist/index.html');
    const modelRec = await record(`${PREFIX}models/v22c_pilot_best.json`, 200, path.join(DIST_DIR, 'models', 'v22c_pilot_best.json'));
    const pubModel = fs.existsSync(WEIGHTS_PATH) ? fs.readFileSync(WEIGHTS_PATH) : null;
    const modelEqualsPublic = pubModel ? modelRec.body.equals(pubModel) : false;
    out.model = {
      status: modelRec.status, bytes: modelRec.bytes, sha256: modelRec.sha256,
      equals_public: modelEqualsPublic, pass: modelRec.pass && modelEqualsPublic,
    };
    if (!out.model.pass) defect('Suite5: model fetch/sha/equality failed');
    const manRec = await record(`${PREFIX}traces/manifest.json`, 200, path.join(DIST_DIR, 'traces', 'manifest.json'));
    let manifest = null;
    try { manifest = JSON.parse(manRec.body.toString('utf8')); } catch { defect('Suite5: served manifest is not valid JSON'); }
    const bundleEntries = manifest && Array.isArray(manifest.bundles) ? manifest.bundles : [];
    out.bundles_served = [];
    for (const entry of bundleEntries) {
      const rec = await record(`${PREFIX}traces/${entry.file}`, 200, path.join(DIST_DIR, 'traces', entry.file));
      const pubInfo = fileInfo(path.join(TRACES_DIR, entry.file));
      const equalsPublic = fs.existsSync(path.join(TRACES_DIR, entry.file)) ? rec.body.equals(fs.readFileSync(path.join(TRACES_DIR, entry.file))) : false;
      const pass = rec.pass && rec.sha256 === entry.sha256 && rec.bytes === entry.bytes && equalsPublic && pubInfo.sha256 === entry.sha256;
      out.bundles_served.push({ file: entry.file, status: rec.status, sha256: rec.sha256, manifest_sha256: entry.sha256, equals_public: equalsPublic, pass });
      if (!pass) defect(`Suite5: served trace ${entry.file} failed manifest/public equality`);
    }
    const negatives = ['/', '/index.html', '/models/v22c_pilot_best.json', '/traces/manifest.json', '/other/',
      '/shadow-causal-edge-scheduling', '/shadow-causal-edge-scheduling/../package.json',
      '/shadow-causal-edge-scheduling/%2e%2e/package.json', '/shadow-causal-edge-scheduling/%5c..%5cpackage.json'];
    out.negative_requests = [];
    for (const np of negatives) {
      const rec = await record(np, 404, null);
      out.negative_requests.push({ path: np, status: rec.status, pass: rec.pass });
      if (!rec.pass) defect(`Suite5: outside-prefix/traversal ${np} returned ${rec.status}, expected 404`);
    }
  } catch (err) {
    defect(`Suite5 fatal: ${err && err.message ? err.message : String(err)}`);
  } finally {
    if (server) {
      await new Promise((resolve) => {
        let settled = false;
        const done = () => { if (!settled) { settled = true; resolve(); } };
        try {
          if (!server.listening) { done(); return; }
          server.close(() => done());
          if (typeof server.closeAllConnections === 'function') { try { server.closeAllConnections(); } catch { /* close callback decides */ } }
          const timer = setTimeout(() => { if (!server.listening) done(); }, 5000);
          if (timer && typeof timer.unref === 'function') timer.unref();
        } catch { done(); }
      });
      out.server_closed = !server.listening;
    } else {
      out.server_closed = true;
    }
  }
  const rootAbsRefs = out.refs.filter((r) => r.classification === 'root_absolute').length;
  const extRefs = out.refs.filter((r) => r.classification === 'external').length;
  out.pass = Boolean(out.server_started && out.server_closed && out.requests.length > 0
    && out.requests.every((r) => r.pass) && out.model && out.model.pass
    && Array.isArray(out.bundles_served) && out.bundles_served.length === 4 && out.bundles_served.every((b) => b.pass)
    && rootAbsRefs === 0 && extRefs === 0 && out.js_scan && out.js_scan.pass);
  if (!out.pass && out.dist_exists) {
    addFinding('MAJOR', 'Subpath preview-server smoke test failed (request status/hash, outside-prefix guard, or built-JS URL scan)',
      `requests_pass=${out.requests.filter((r) => r.pass).length}/${out.requests.length} model=${JSON.stringify(out.model)} js_scan=${JSON.stringify(out.js_scan)} negatives=${JSON.stringify(out.negative_requests || [])}`,
      ['web_demo/dist/index.html'], null, 'suite5_http');
  }
  return out;
}

// --------------------------------------------------------------------- main
function gitProvenance() {
  const prov = { branch: null, head: null };
  try { prov.head = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: repoRoot, encoding: 'utf8', timeout: 10000 }).trim(); } catch { prov.head = null; }
  try { prov.branch = execFileSync('git', ['rev-parse', '--abbrev-ref', 'HEAD'], { cwd: repoRoot, encoding: 'utf8', timeout: 10000 }).trim(); } catch { prov.branch = null; }
  return prov;
}

async function main() {
  let setupFailed = false;
  let auditCompleted = false;
  let tempCleanupOk = false;
  let suite1Res = { pass: false, error: 'not run (setup)' };
  let suite2Res = { pass: false, error: 'not run (setup)' };
  let suite3Res = { pass: false, error: 'not run (setup)' };
  let suite4Res = { pass: false, error: 'not run (setup)' };
  let suite5Res = { pass: false, error: 'not run' };

  const inputs = {
    weights: fileInfo(WEIGHTS_PATH),
    manifest: fileInfo(MANIFEST_PATH),
    w1_matrix: fileInfo(W1_MATRIX_PATH),
    engine_sources: ENGINE_SRC_FILES.map((rel) => fileInfo(path.join(repoRoot, rel))),
    controller: fileInfo(path.join(repoRoot, CONTROLLER_REL)),
    walkthrough: fileInfo(path.join(repoRoot, WALK_REL)),
    translations: fileInfo(path.join(repoRoot, TRANS_REL)),
    bundles: [],
  };
  try {
    const man = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
    for (const e of man.bundles || []) {
      const info = fileInfo(path.join(TRACES_DIR, e.file));
      inputs.bundles.push({ id: e.id, ...info, manifest_sha256: e.sha256, manifest_bytes: e.bytes, matches_manifest: info.sha256 === e.sha256 && info.bytes === e.bytes });
    }
  } catch (err) {
    inputs.manifest_parse_error = String(err && err.message ? err.message : err);
  }

  try {
    srcEv = buildStaticEvidence();
  } catch (err) {
    srcEv = null;
    defect(`static evidence scan failed: ${err && err.message}`);
  }

  try {
    // Load weights (published model only).
    if (!fs.existsSync(WEIGHTS_PATH)) throw new Error(`weights file missing: ${relPosix(WEIGHTS_PATH)}`);
    BASE_WEIGHTS = JSON.parse(fs.readFileSync(WEIGHTS_PATH, 'utf8'));
    const shapes = validateHeadShapes(BASE_WEIGHTS);
    if (!shapes.ok) throw new Error(`published weights head shapes unexpected: ${JSON.stringify(shapes)}`);

    // Compile ACTUAL TS via bundled esbuild into .parity_build (unique names).
    fs.mkdirSync(BUILD_DIR, { recursive: true });
    const entryText = [
      "export * from '../src/engine/index';",
      "export * from '../src/hooks/useSimulationController';",
      "export * from '../src/walkthrough/walkthroughSteps';",
      "export * from '../src/i18n/translations';",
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
    if (!esbuild || typeof esbuild.build !== 'function') throw new Error('esbuild build API unavailable');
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
    if (!fs.existsSync(BUNDLE_PATH)) throw new Error('esbuild did not produce the bundle');
    M = await import(pathToFileURL(BUNDLE_PATH).href + '?v=' + Date.now());
    const required = [
      'SandboxEnv', 'ShadowNetV2Engine', 'makeDefaultFaults', 'validateReplayManifest',
      'validateReplayBundle', 'evaluateLiveReplayBundle', 'interpolateReplaySnapshot',
      'SANDBOX_PRESETS', 'WALKTHROUGH_STEPS',
    ];
    const missingExports = required.filter((n) => M[n] === undefined);
    if (missingExports.length > 0) throw new Error(`compiled bundle missing required exports: ${missingExports.join(', ')}`);

    const safeSuite = (name, fn) => {
      try { return fn(); } catch (err) {
        defect(`${name} threw: ${err && err.stack ? err.stack : String(err)}`);
        return { pass: false, error: String(err && err.message ? err.message : err) };
      }
    };
    suite1Res = safeSuite('Suite1', suite1);
    suite2Res = safeSuite('Suite2', suite2);
    suite3Res = safeSuite('Suite3', suite3);
    suite4Res = safeSuite('Suite4', suite4);
    auditCompleted = true;
  } catch (err) {
    setupFailed = true;
    defect(`setup/compilation failure: ${err && err.stack ? err.stack : String(err)}`);
  } finally {
    try { fs.rmSync(BUILD_DIR, { recursive: true, force: true }); } catch { /* recorded below */ }
    tempCleanupOk = !fs.existsSync(BUILD_DIR);
    if (!tempCleanupOk) defect('temporary build directory web_demo/.parity_build was not removed');
  }

  try {
    suite5Res = await suite5();
  } catch (err) {
    suite5Res = { pass: false, error: String(err && err.message ? err.message : err) };
    defect(`Suite5 threw: ${err && err.message ? err.message : String(err)}`);
  }
  if (M) auditCompleted = auditCompleted && suite5Res !== null;
  else auditCompleted = false;
  if (setupFailed) auditCompleted = false;

  // W1 dispositions: only mark confirmed where this audit executed evidence.
  const s2f = suite2Res && suite2Res.subparts ? suite2Res.subparts.shadow_observer_causal_2f : null;
  const g14conf = Boolean(s2f && s2f.g14_semantics_probe && s2f.g14_semantics_probe.confirmed_instantaneous_semantics);
  const g12ev = s2f && s2f.identical_history_injection ? s2f.identical_history_injection.static_true_delay_ema_evidence : null;
  const g12conf = Boolean(g12ev && (g12ev.delay_ema_update || g12ev.true_delay_record_fresh || g12ev.true_delay_record_back));
  const interpAgeZero = Boolean(suite4Res && suite4Res.interpolation && suite4Res.interpolation.interpolated_node_ages_all_zero);
  const mRbWrong = Boolean(suite4Res && suite4Res.interpolation && suite4Res.interpolation.brain_mRb_when_right_is_v22c_m1 !== null && suite4Res.interpolation.brain_mRb_when_right_is_v22c_m1 !== undefined && suite4Res.interpolation.brain_mRb_when_right_is_v22c_m1 !== 1);
  const fracTicks = Boolean(suite4Res && suite4Res.interpolation && Array.isArray(suite4Res.interpolation.fractional_tick_examples) && suite4Res.interpolation.fractional_tick_examples.length > 0);
  const w1Disposition = [
    { id: 'W1-01', status: cadenceProbeResult && cadenceProbeResult.unit_match === false ? 'confirmed_by_execution' : 'not_confirmed_by_this_audit', evidence_suite: 'suite1_1d_cadence_unit_probe' },
    { id: 'W1-02', status: g14conf ? 'confirmed_by_execution_and_static_scan' : 'not_confirmed_by_this_audit', evidence_suite: 'suite2_2f_g14_semantics_probe' },
    { id: 'W1-03', status: g12conf ? 'confirmed_by_static_scan_and_runtime_injection' : 'not_confirmed_by_this_audit', evidence_suite: 'suite2_2f_shadow_observer' },
    { id: 'W1-04', status: 'not_tested_by_this_audit', evidence_suite: null, note: 'BrainInspector UI rendering not exercised by engine-level suites.' },
    { id: 'W1-05', status: 'not_tested_by_this_audit', evidence_suite: null, note: 'Canvas gate-column scaling is UI-only; not exercised here.' },
    { id: 'W1-06', status: 'not_tested_by_this_audit', evidence_suite: null, note: 'Canvas b_cap tank is UI-only; engine per-node cap tested in suite2_2e instead.' },
    { id: 'W1-07', status: 'not_tested_by_this_audit', evidence_suite: null, note: 'Cross-engine (Python) service-model divergence not re-derived; sandbox-internal physics tested in suite2.' },
    { id: 'W1-08', status: 'not_tested_by_this_audit', evidence_suite: null, note: 'Observer-view UI toggle not exercised; believed-state masking tested at engine level in suite2_2f.' },
    { id: 'W1-09', status: interpAgeZero ? 'partially_confirmed_by_execution_replay_ages' : 'not_confirmed_by_this_audit', evidence_suite: 'suite4_interpolation', note: 'Replay age fabrication tested; duplicate-probe divergence not exercised.' },
    { id: 'W1-10', status: findings.some((f) => f.w1_ref === 'W1-10') ? 'confirmed_by_execution_and_static_scan' : 'not_confirmed_by_this_audit', evidence_suite: 'suite4_walkthrough_step3 + suite1_1d' },
    { id: 'W1-11', status: mRbWrong ? 'confirmed_by_execution' : 'not_confirmed_by_this_audit', evidence_suite: 'suite4_interpolation' },
    { id: 'W1-12', status: 'not_tested_by_this_audit', evidence_suite: null, note: 'Scaling/label cluster mostly UI/static; suite2_2f covers g12/g14/g15-adjacent semantics only.' },
    { id: 'W1-13', status: fracTicks ? 'partially_confirmed_by_execution_fractional_ticks' : 'not_confirmed_by_this_audit', evidence_suite: 'suite4_interpolation', note: 'Fractional tick/envTick observed; mask-jump/telemetry-lag UI aspects not exercised.' },
  ];

  const wallS = (performance.now() - T0) / 1000;
  const receipt = {
    schema: 'v2_web_demo_adversarial_e2e_truth_audit_receipt',
    version: '1.0',
    task: 'WebDemo-Adversarial-EndToEnd-Audit Wave3 end-to-end truth audit',
    agent: 'bf-work-impl-a',
    model: 'opencode-go/muse-ember-1.1#max',
    date_utc: new Date().toISOString(),
    start_utc: START_ISO,
    wall_s: fin(wallS, 0),
    overall_audit_completed: auditCompleted === true && !setupFailed,
    setup_failed: setupFailed,
    provenance: {
      node_version: process.version,
      v8_version: process.versions.v8 || null,
      platform: process.platform,
      git: gitProvenance(),
      locked_split_data_accessed: false,
      locked_split_note: 'Only published web_demo bundles/receipts/manifest/model and TS sources were read; no test/crossnode/ghent_unseen/iot_sensor_test/test_N32/N64/N100 split data files were accessed.',
      compilation: 'Actual TS modules compiled with bundled esbuild into web_demo/.parity_build with unique entry/bundle names; external [react]; define import.meta.env.BASE_URL="./"; build dir always removed in finally.',
    },
    inputs,
    dist_inputs: suite5Res && suite5Res.dist_hashes ? suite5Res.dist_hashes : null,
    suites: {
      suite1_counterfactual_ai_causality: suite1Res,
      suite2_physics_fault_matrix: suite2Res,
      suite3_long_horizon_stress: suite3Res,
      suite4_replay_interpolation_truth: suite4Res,
      suite5_subpath_preview_server: suite5Res,
    },
    suite_pass: {
      suite1: Boolean(suite1Res && suite1Res.pass),
      suite2: Boolean(suite2Res && suite2Res.pass),
      suite3: Boolean(suite3Res && suite3Res.pass),
      suite4: Boolean(suite4Res && suite4Res.pass),
      suite5: Boolean(suite5Res && suite5Res.pass),
    },
    findings,
    defects,
    w1_disposition: w1Disposition,
    temp_cleanup: { parity_build_removed: tempCleanupOk, build_dir_rel: 'web_demo/.parity_build' },
    notes: [
      'Exit semantics: exit 0 iff the audit completed (findings/defects may be present); nonzero only on crash/setup failure.',
      'Thresholds were not loosened to turn red checks green; failing invariants are recorded as findings/defects with measured values.',
      'Sandbox arms map: fixed_c2, rpq, v22c_cm64 (trust on/full), v22c_m1 (trust on/full), v22c_trust_off (cm64+trustRegionOn=false), v22c_rb_only (cm64+knockoutMode=rb_only), v22c_node_only (cm64+knockoutMode=node_only).',
      'Actual SANDBOX_PRESETS ids: outage_rescue, condb_buffer_stress, cadence_m64_vs_m1, large_n_extrapolation.',
    ],
  };

  let receiptSha = null;
  try {
    fs.mkdirSync(path.dirname(RECEIPT_PATH), { recursive: true });
    const payload = JSON.stringify(sanitize(receipt), null, 2) + '\n';
    fs.writeFileSync(RECEIPT_PATH, payload, 'utf8');
    receiptSha = sha256Hex(Buffer.from(payload, 'utf8'));
  } catch (err) {
    console.error(JSON.stringify({ ok: false, error: String(err && err.message ? err.message : err) }));
    process.exitCode = 1;
    return;
  }

  const bySeverity = { CRITICAL: 0, MAJOR: 0, MINOR: 0, VERIFIED_TRUE: 0 };
  for (const f of findings) if (Object.prototype.hasOwnProperty.call(bySeverity, f.severity)) bySeverity[f.severity] += 1;
  console.log(JSON.stringify({
    audit_completed: receipt.overall_audit_completed,
    setup_failed: setupFailed,
    wall_s: fin(wallS, 0),
    suite_pass: receipt.suite_pass,
    findings_by_severity: bySeverity,
    defects_count: defects.length,
    receipt_path: relPosix(RECEIPT_PATH),
    receipt_sha256: receiptSha,
    parity_build_removed: tempCleanupOk,
  }));
  process.exitCode = setupFailed ? 1 : 0;
}

try {
  await main();
} catch (err) {
  // Last-resort crash path: try to leave .parity_build cleaned; exit nonzero.
  try { fs.rmSync(BUILD_DIR, { recursive: true, force: true }); } catch { /* ignore */ }
  console.error(err && err.stack ? err.stack : String(err));
  process.exitCode = 1;
}
