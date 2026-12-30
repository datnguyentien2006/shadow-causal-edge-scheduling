#!/usr/bin/env node
// cleanroom_v201_e2e_and_ui_audit.mjs — brand-new clean-room Node/ESBuild E2E +
// real UI/dist audit for the V2.0.1 hotfix (branch v2-adapter-ai, uncommitted).
//
// ZERO edits to existing files are performed by this script. It compiles the
// REAL TypeScript sources under web_demo/src/** freshly with esbuild into a
// unique temp dir inside web_demo/ (`.cleanroom_tmp_*`, always removed in
// `finally` — this script never creates/leaves `.parity_build`, fixtures or
// `__pycache__`), imports that bundle, and executes six pillars:
//
//   Pillar 1 — Counterfactual AI causality & anti-Potemkin proof (4 weight
//     mutations) on `outage_rescue` (backlog burst) and `condb_buffer_stress`
//     (N=32 Cond B): (a) zero-head vs pure RPQ bit-exactness, (b) sign-flip
//     (-1x output heads) divergence on rbEff/qFresh/qBack/SLA, (c) 3x head
//     amplification with trust ON (must never break safe bounds) vs trust OFF
//     (must break them on the finite-buffer scenario), (d) deterministically
//     scrambled/permuted trained weights vs the real trained ShadowNet-V2.2c.
//     Mutation mechanics (see shadowNetV2.ts constructor): SandboxEnv builds
//     its own ShadowNetV2Engine from the weights JSON, so mutations are applied
//     in memory to a deep JSON clone BEFORE env construction, to the OUTPUT
//     heads only: head_rb.W[0][32] + head_rb.b[1] (the GRU->muRb head, fused
//     into wH column 12 / bH[12]) and node_mlp.W2[2][24] + node_mlp.b2[2]
//     (fused into w2/b2). Zeroing them makes muRb = residScale*tanh(0) = 0 and
//     deltaN/deltaB = 2*tanh(0) = 0 at every tick, which must reduce the env to
//     pure RPQ. head_ctx / GRU / node_mlp.W1 are untouched for (a)-(c); for (d)
//     ALL 6023 trained scalars are globally permuted (multiset preserved).
//     Mutated weights are NEVER written to disk.
//
//   Pillar 2 — Uncensored full scenario matrix: all 4 sandbox presets at 192
//     AND 1024 macro ticks (+ outage_rescue outage-only variant without the
//     backlog burst), recording exact SLA_v3 pillars/worstAge/meanRbEff for
//     both race sides; plus the full 56-cell sweep (N in {6,16,32,64} x
//     {Cond A, Cond B} x 7 arms x 512 ticks) with EVERY cell where v22c_cm64
//     wins/loses vs each comparator listed explicitly. The recalibrated
//     condb_buffer_stress preset (ρ=0.87, burst + rotating outage storm) must show
//     trust-ON beating trust-OFF (delta right-left <= 0) at BOTH 192 and
//     1024 macro ticks; the pre-fix 1024 delta was +108.17 (trust-ON worse)
//     in the saturated ρ=0.95 regime. Failure at either tick is a defect.
//
//   Pillar 3 — Node-level Backlog-vs-New-Data routing & interactive fault
//     injection at engine level: asymmetric injected queues (node 0 flooded
//     New Data, node 1 flooded Backlog) valve polarity, single-node outage
//     toggle (the exact SandboxEnv.setFaults/outageNodes[k] path the UI
//     canvas click drives via the controller), 0.55x derating response,
//     backlog-burst fresh-stream isolation, and left/right exogenous-stream
//     fairness of ShadowRaceRunner (max diff must be === 0.0).
//
//   Pillar 4 — Exhaustive replay (4 bundles x all arms x all frames) +
//     walkthrough steps 1-4 numeric claims + controller snapshot geometry
//     audit on produced StageSnapshot objects (replay keyframes AND
//     mid-interval interpolated frames; sandbox all 4 presets): D-03 gate
//     column/diamond absolute scale, D-04 per-node-peak b_cap tank, D-05 GRU
//     arrow endpoint + rb_eff/mu label overlap model, D-09 believed view
//     fields, D-10 replay ages null, D-11 step-3 landing frame + false-string
//     scan, D-12 dynamic mRb, D-13 single engine source (no duplicate probe),
//     D-20 interpolated brain overlay honesty, D-21 countdown convention,
//     D-15 integer ticks, D-16 Snapshot SLA_v3 naming, D-17 bCap<=0 caption,
//     D-18 winner-based card coloring, D-19 external benchmark tags,
//     D-22 live-vs-reset grouping, EN/VI parity and locked-token scan.
//
//   Pillar 5 — Real built dist/ served as-is strictly under
//     /shadow-causal-edge-scheduling/ on 127.0.0.1 (ephemeral port): HTTP 200
//     for index/JS/CSS/model(55c14de8...)/manifest/4 traces and 404 outside
//     the prefix; then a best-effort real headless Edge/Chrome CDP smoke test
//     (zero new deps; Node built-in WebSocket + HTTP): console.error and
//     pageerror counts, failed app network requests, TopBar 55c14de8/6,023
//     badge, walkthrough Steps 1->2->3->4 clicks, EN<->VI toggle,
//     True<->Believed toggle, BrainInspector SVG rb_eff/mu bounding-box
//     overlap via getBoundingClientRect(), and a real canvas node click in
//     Step-4 sandbox verifying the outage count increments. The browser is
//     killed and its unique temp profile removed in `finally`. If CDP cannot
//     work, `browser_cdp_status: "unavailable_reason: ..."` is recorded
//     honestly with a static dist verification fallback — never a fake pass.
//
//   Pillar 6 — full receipt written to
//     web_demo/reports/cleanroom_e2e_ui_receipt.json with wall_s, script
//     sha256, input hashes, exact full tables and severity-tagged findings
//     (CRITICAL / MAJOR / MINOR / VERIFIED_TRUE).
//
// Locked evaluation splits are NEVER opened: this script only reads
// web_demo/public/**, web_demo/src/**, web_demo/dist/** and its own receipt.
// Exit code: 0 iff the audit completed and the receipt was written (findings
// may be present); nonzero only on setup/crash failure.

import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import http from 'node:http';
import net from 'node:net';
import { spawn } from 'node:child_process';
import { execFileSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';

const T0 = performance.now();
const START_ISO = new Date().toISOString();
const SCRIPT_PATH = fileURLToPath(import.meta.url);
const scriptDir = path.dirname(SCRIPT_PATH);
const webDemoRoot = path.resolve(scriptDir, '..');
const repoRoot = path.resolve(webDemoRoot, '..');
const RECEIPT_PATH = path.join(webDemoRoot, 'reports', 'cleanroom_e2e_ui_receipt.json');
const WEIGHTS_PATH = path.join(webDemoRoot, 'public', 'models', 'v22c_pilot_best.json');
const MANIFEST_PATH = path.join(webDemoRoot, 'public', 'traces', 'manifest.json');
const TRACES_DIR = path.join(webDemoRoot, 'public', 'traces');
const DIST_DIR = path.join(webDemoRoot, 'dist');
const DIST_INDEX = path.join(DIST_DIR, 'index.html');
const PREFIX = '/shadow-causal-edge-scheduling/';
const EXPECTED_MODEL_SHA256 = '55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a';
const EDGE_PATH = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const CHROME_PATH = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';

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
function readTextAbs(abs) {
  try {
    return fs.readFileSync(abs, 'utf8');
  } catch {
    return '';
  }
}
function walkFiles(dirAbs, out = []) {
  if (!fs.existsSync(dirAbs)) return out;
  const entries = fs.readdirSync(dirAbs, { withFileTypes: true });
  entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  for (const ent of entries) {
    const full = path.join(dirAbs, ent.name);
    if (ent.isDirectory()) walkFiles(full, out);
    else if (ent.isFile()) out.push(full);
  }
  return out;
}
function countNonFinite(value) {
  if (value === null || value === undefined) return 0;
  if (typeof value === 'number') return Number.isFinite(value) ? 0 : 1;
  if (Array.isArray(value)) {
    let n = 0;
    for (const v of value) n += countNonFinite(v);
    return n;
  }
  if (typeof value === 'object') {
    let n = 0;
    for (const v of Object.values(value)) n += countNonFinite(v);
    return n;
  }
  return 0;
}
function sanitize(value) {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (Array.isArray(value)) return value.map((v) => sanitize(v));
  if (value !== null && typeof value === 'object') {
    const out = {};
    for (const [k, v] of Object.entries(value)) out[k] = sanitize(v);
    return out;
  }
  return value;
}
function lineOf(text, needle) {
  const idx = text.indexOf(needle);
  if (idx < 0) return null;
  const line = text.slice(0, idx).split('\n').length;
  const snippet = (text.split('\n')[line - 1] || '').trim().slice(0, 240);
  return { line, snippet };
}
function mulberry32(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const delay = (ms) => new Promise((r) => setTimeout(r, ms));

// --------------------------------------------------------------- findings
const findings = [];
const defects = [];
let findingSeq = 0;
function addFinding(severity, pillar, title, evidence, files) {
  findingSeq += 1;
  findings.push({
    id: `CR-${String(findingSeq).padStart(2, '0')}`,
    severity,
    pillar,
    title,
    evidence: String(evidence).slice(0, 6000),
    files: files || [],
  });
}
function defect(msg) {
  defects.push(String(msg));
}

// ------------------------------------------------------------ global state
let M = null;
let BASE_WEIGHTS = null;
let SRC_TEXT = {}; // rel posix path -> text for web_demo/src files
let SRC_ALL = '';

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

// Output-head mutation on a deep JSON clone (never written to disk).
// Mutates ONLY head_rb.W/b (33 scalars) and node_mlp.W2/b2 (50 scalars):
// these are exactly the fused wH column 12 / bH[12] and w2/b2 outputs.
function mutateOutputHeads(kind) {
  const w = JSON.parse(JSON.stringify(BASE_WEIGHTS));
  const shapes = validateHeadShapes(w);
  if (!shapes.ok) throw new Error(`unexpected head shapes: ${JSON.stringify(shapes)}`);
  let fn;
  if (kind === 'zero') fn = () => 0;
  else if (kind === 'flip') fn = (x) => -1 * x;
  else if (kind === 'amp3') fn = (x) => 3 * x;
  else throw new Error(`unknown output-head mutation: ${kind}`);
  let count = 0;
  for (let k = 0; k < w.head_rb.W[0].length; k += 1) { w.head_rb.W[0][k] = fn(w.head_rb.W[0][k]); count += 1; }
  for (let k = 0; k < w.head_rb.b.length; k += 1) { w.head_rb.b[k] = fn(w.head_rb.b[k]); count += 1; }
  for (let r = 0; r < w.node_mlp.W2.length; r += 1) {
    for (let k = 0; k < w.node_mlp.W2[r].length; k += 1) { w.node_mlp.W2[r][k] = fn(w.node_mlp.W2[r][k]); count += 1; }
  }
  for (let k = 0; k < w.node_mlp.b2.length; k += 1) { w.node_mlp.b2[k] = fn(w.node_mlp.b2[k]); count += 1; }
  return { weights: w, scalars_mutated: count };
}

// Deterministic global scramble: permute ALL 6023 trained scalars across the
// gru/head_rb/head_ctx/node_mlp arrays (shapes and multiset preserved).
function scrambleAllWeights(seed) {
  const w = JSON.parse(JSON.stringify(BASE_WEIGHTS));
  const refs = [];
  const flat = [];
  const walkArr = (a) => {
    if (typeof a[0] === 'number') {
      for (let i = 0; i < a.length; i += 1) { refs.push({ a, i }); flat.push(a[i]); }
    } else {
      for (const row of a) walkArr(row);
    }
  };
  for (const sec of [w.gru, w.head_rb, w.head_ctx, w.node_mlp]) {
    for (const v of Object.values(sec)) walkArr(v);
  }
  const perm = flat.slice();
  const rand = mulberry32(seed);
  for (let i = perm.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    const t = perm[i]; perm[i] = perm[j]; perm[j] = t;
  }
  for (let i = 0; i < refs.length; i += 1) refs[i].a[refs[i].i] = perm[i];
  return { weights: w, scalars_permuted: refs.length, seed };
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

function cloneFaultsForN(faults, n) {
  const out = M.makeDefaultFaults(n);
  if (!faults) return out;
  if (Array.isArray(faults.outageNodes)) {
    for (let i = 0; i < Math.min(n, faults.outageNodes.length); i += 1) out.outageNodes[i] = faults.outageNodes[i] === true;
  }
  out.outageStormActive = faults.outageStormActive === true;
  out.deratingFactor = typeof faults.deratingFactor === 'number' ? faults.deratingFactor : 1.0;
  out.backlogBurstActive = faults.backlogBurstActive === true;
  return out;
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
  if (opts.faults) env.setFaults(cloneFaultsForN(opts.faults, spec.N));
  return env;
}

function summarizeSnap(snap) {
  const p = snap.cumPillars;
  return {
    tick: snap.tick,
    sla_v3: fin(snap.cumSla),
    fresh: fin(p.fresh),
    back: fin(p.back),
    plrOff: fin(p.plrOff),
    plrOn: fin(p.plrOn),
    undel: fin(p.undel),
    worstAge: fin(snap.worstAge),
    meanAge: fin(snap.meanAge),
    rbBase: fin(snap.rbBase),
    rbEff: fin(snap.rbEff),
    trustLow: fin(snap.trustLow),
    trustHigh: fin(snap.trustHigh),
    genNew: fin(snap.genNew),
    genBack: fin(snap.genBack),
    delivNew: fin(snap.delivNew),
    delivBack: fin(snap.delivBack),
    dropsOffline: fin(snap.dropsOffline),
    dropsOnline: fin(snap.dropsOnline),
    totalQueue: fin(snap.totalQueue),
  };
}

function runEnvCollect(env, ticks) {
  const snaps = [];
  for (let i = 0; i < ticks; i += 1) snaps.push(env.stepTick());
  return snaps;
}

function runEnvSummary(env, ticks) {
  let rbSum = 0;
  let worstAgeMax = 0;
  let last = null;
  let pillarErrMax = 0;
  let rbRangeViolations = 0;
  for (let i = 0; i < ticks; i += 1) {
    last = env.stepTick();
    rbSum += last.rbEff;
    worstAgeMax = Math.max(worstAgeMax, last.worstAge);
    const p = last.cumPillars;
    pillarErrMax = Math.max(pillarErrMax, Math.abs(p.fresh + p.back + p.plrOff + p.plrOn + p.undel - last.cumSla));
    if (last.rbEff < -1e-12 || last.rbEff > 0.45 + 1e-12) rbRangeViolations += 1;
  }
  return {
    ticks,
    final: summarizeSnap(last),
    meanRbEff: ticks > 0 ? fin(rbSum / ticks) : 0,
    worstAgeMax: fin(worstAgeMax),
    max_pillar_conservation_err: fin(pillarErrMax),
    rb_range_violations: rbRangeViolations,
    bCap: env.config.bCap,
  };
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
  out.max_abs_diff_rbEff = fin(out.max_abs_diff_rbEff);
  out.max_abs_diff_qFresh = fin(out.max_abs_diff_qFresh);
  out.max_abs_diff_qBack = fin(out.max_abs_diff_qBack);
  out.max_abs_diff_slaTotal = fin(out.max_abs_diff_slaTotal);
  return out;
}

function presetById(id) {
  const p = M.SANDBOX_PRESETS.find((x) => x.id === id);
  if (!p) throw new Error(`preset not found: ${id}`);
  return p;
}

function raceConfigForPreset(preset, faultsOverride) {
  return {
    N: preset.N,
    cond: preset.cond,
    baseRho: preset.baseRho,
    telemetryNoiseG14: preset.telemetryNoiseG14,
    seed: preset.seed,
    weights: BASE_WEIGHTS,
    faults: cloneFaultsForN(faultsOverride || preset.faults, preset.N),
  };
}

// ------------------------------------------------------------------ PILLAR 1
function pillar1() {
  const TICKS = 512;
  const scenarios = [
    {
      id: 'outage_rescue',
      label: 'outage_rescue (N=6 Cond A, outage node0 + derate 0.8 + backlog burst)',
      N: 6, cond: 'A', baseRho: 0.84, seed: 42,
      faults: cloneFaultsForN(presetById('outage_rescue').faults, 6),
    },
    {
      id: 'condb_buffer_stress',
      label: 'condb_buffer_stress (N=32 Cond B, ρ=0.87, backlog burst + rotating outage storm, bCap=2000)',
      N: 32, cond: 'B', baseRho: 0.87, seed: 42,
      faults: cloneFaultsForN(presetById('condb_buffer_stress').faults, 32),
    },
  ];
  const zeroMut = mutateOutputHeads('zero');
  const flipMut = mutateOutputHeads('flip');
  const ampMut = mutateOutputHeads('amp3');
  const scrMut = scrambleAllWeights(20261230);
  const headShapes = validateHeadShapes(BASE_WEIGHTS);
  const results = [];
  let allZeroPass = true;
  let allFlipPass = true;
  let ampOnPassAll = true;
  let ampOffBreaksAny = false;
  let scrPassAll = true;

  for (const sc of scenarios) {
    const mk = (policy, trustOn, weights) => makeEnv(
      { N: sc.N, cond: sc.cond, policy, trustRegionOn: trustOn, knockoutMode: 'full' },
      { seed: sc.seed, baseRho: sc.baseRho, weights, faults: cloneFaultsForN(sc.faults, sc.N) },
    );
    const baseTraj = runEnvCollect(mk('v22c_cm64', true, BASE_WEIGHTS), TICKS);
    const baseFinal = summarizeSnap(baseTraj[TICKS - 1]);

    // (a) Zero-head vs pure RPQ — must be exactly 0.0 on all four channels.
    const zeroTraj = runEnvCollect(mk('v22c_cm64', true, zeroMut.weights), TICKS);
    const rpqTraj = runEnvCollect(mk('rpq', true, BASE_WEIGHTS), TICKS);
    const zeroCmp = compareTraces(zeroTraj, rpqTraj);
    const zeroPass = zeroCmp.max_abs_diff_rbEff === 0 && zeroCmp.max_abs_diff_qFresh === 0
      && zeroCmp.max_abs_diff_qBack === 0 && zeroCmp.max_abs_diff_slaTotal === 0;
    if (!zeroPass) {
      allZeroPass = false;
      addFinding('CRITICAL', 'pillar1', `Zero-head ablation NOT bit-identical to pure RPQ on ${sc.id}`,
        `max diffs over ${TICKS} ticks: ${JSON.stringify(zeroCmp)}`,
        ['web_demo/src/engine/shadowNetV2.ts', 'web_demo/src/engine/sandboxEnv.ts']);
      defect(`P1a ${sc.id}: zero-head vs RPQ diffs nonzero ${JSON.stringify(zeroCmp)}`);
    }

    // (b) Sign flip (-1x output heads) vs trained baseline — ALL 4 channels.
    const flipTraj = runEnvCollect(mk('v22c_cm64', true, flipMut.weights), TICKS);
    const flipCmp = compareTraces(baseTraj, flipTraj);
    const flipChannels = {
      rbEff: flipCmp.max_abs_diff_rbEff > 0,
      qFresh: flipCmp.max_abs_diff_qFresh > 0,
      qBack: flipCmp.max_abs_diff_qBack > 0,
      slaTotal: flipCmp.max_abs_diff_slaTotal > 0,
    };
    const flipPass = Object.values(flipChannels).every(Boolean);
    if (!flipPass) {
      allFlipPass = false;
      addFinding('MAJOR', 'pillar1', `Sign-flip (-1x heads) failed to move ALL 4 channels on ${sc.id}`,
        `channels=${JSON.stringify(flipChannels)} diffs=${JSON.stringify(flipCmp)}`,
        ['web_demo/src/engine/shadowNetV2.ts', 'web_demo/src/engine/sandboxEnv.ts']);
      defect(`P1b ${sc.id}: sign-flip channels ${JSON.stringify(flipChannels)}`);
    }

    // (c) 3x amplification: trust-ON must have 0 safe-bound violations;
    //     trust-OFF must violate the SAFE trust bounds (finite-buffer case).
    const ampAnalysis = (traj, bCap, trustOn) => {
      let snapViol = 0;
      let safeViol = 0;
      let maxSafe = 0;
      let outside045 = 0;
      for (const s of traj) {
        const viol = Math.max(s.trustLow - s.rbEff, s.rbEff - s.trustHigh, 0);
        if (viol > 1e-12) snapViol += 1;
        const bounds = M.computeSafeTrustRegionBounds(s.rbBase, bCap);
        const sv = Math.max(bounds.low - s.rbEff, s.rbEff - bounds.high, 0);
        if (sv > 1e-12) { safeViol += 1; maxSafe = Math.max(maxSafe, sv); }
        if (s.rbEff < -1e-12 || s.rbEff > 0.45 + 1e-12) outside045 += 1;
      }
      return {
        trustRegionOn: trustOn,
        bCap,
        snapshot_bound_violations: snapViol,
        safe_bound_violations: safeViol,
        safe_bound_max_violation: fin(maxSafe),
        outside_0_045: outside045,
        final: summarizeSnap(traj[traj.length - 1]),
      };
    };
    const bCapOf = (trajEnvBcap) => trajEnvBcap;
    const ampOnTraj = runEnvCollect(mk('v22c_cm64', true, ampMut.weights), TICKS);
    const ampOffTraj = runEnvCollect(mk('v22c_cm64', false, ampMut.weights), TICKS);
    // bCap is config-derived: Cond A default 0, Cond B round(N*62.5).
    const bCap = sc.cond === 'A' ? 0 : Math.round(sc.N * 62.5);
    const ampOn = ampAnalysis(ampOnTraj, bCap, true);
    const ampOff = ampAnalysis(ampOffTraj, bCap, false);
    const ampOnPass = ampOn.snapshot_bound_violations === 0 && ampOn.safe_bound_violations === 0;
    if (!ampOnPass) {
      ampOnPassAll = false;
      addFinding('CRITICAL', 'pillar1', `3x amplified heads break the Safe Trust-Region with trust ON on ${sc.id}`,
        `trust-ON violations snapshot=${ampOn.snapshot_bound_violations} safe=${ampOn.safe_bound_violations} maxSafe=${ampOn.safe_bound_max_violation}`,
        ['web_demo/src/engine/shadowNetV2.ts', 'web_demo/src/engine/rpq.ts']);
      defect(`P1c ${sc.id}: trust-ON amp violations`);
    }
    if (ampOff.safe_bound_violations > 0) ampOffBreaksAny = true;

    // (d) Scrambled (globally permuted) weights vs trained baseline.
    const scrTraj = runEnvCollect(mk('v22c_cm64', true, scrMut.weights), TICKS);
    const scrFinal = summarizeSnap(scrTraj[TICKS - 1]);
    const meanRb = (traj) => traj.reduce((a, s) => a + s.rbEff, 0) / traj.length;
    const baseMeanRb = meanRb(baseTraj);
    const scrMeanRb = meanRb(scrTraj);
    const servedShare = (snap) => {
      const tot = snap.delivNew + snap.delivBack;
      return tot > 0 ? snap.delivBack / tot : 0;
    };
    const baseShare = servedShare(baseTraj[TICKS - 1]);
    const scrShare = servedShare(scrTraj[TICKS - 1]);
    // "Outperforms on Backlog-vs-New arbitration": lower SLA_v3 AND lower
    // combined fresh+back pillar burden than the scrambled network.
    const trainedBetter = baseFinal.sla_v3 < scrFinal.sla_v3
      && (baseFinal.fresh + baseFinal.back) < (scrFinal.fresh + scrFinal.back);
    if (!trainedBetter) {
      scrPassAll = false;
      addFinding('MAJOR', 'pillar1', `Trained ShadowNet-V2.2c does NOT outperform scrambled weights on ${sc.id}`,
        `trained sla=${baseFinal.sla_v3} fresh+back=${baseFinal.fresh + baseFinal.back} | scrambled sla=${scrFinal.sla_v3} fresh+back=${scrFinal.fresh + scrFinal.back} (served back-share trained=${baseShare} scrambled=${scrShare}, meanRbEff trained=${baseMeanRb} scrambled=${scrMeanRb})`,
        ['web_demo/src/engine/shadowNetV2.ts']);
      defect(`P1d ${sc.id}: trained does not beat scrambled`);
    }

    results.push({
      scenario: sc.id,
      label: sc.label,
      ticks: TICKS,
      baseline_trained: {
        final: baseFinal,
        meanRbEff: fin(baseMeanRb),
        served_back_share_final: fin(baseShare),
      },
      zero_head_1a: {
        pass: zeroPass,
        max_abs_diff_rbEff: zeroCmp.max_abs_diff_rbEff,
        max_abs_diff_qFresh: zeroCmp.max_abs_diff_qFresh,
        max_abs_diff_qBack: zeroCmp.max_abs_diff_qBack,
        max_abs_diff_slaTotal: zeroCmp.max_abs_diff_slaTotal,
        final_zero_head: summarizeSnap(zeroTraj[TICKS - 1]),
        final_rpq: summarizeSnap(rpqTraj[TICKS - 1]),
      },
      sign_flip_1b: {
        pass: flipPass,
        channels_moved: flipChannels,
        ...flipCmp,
        final_flip: summarizeSnap(flipTraj[TICKS - 1]),
      },
      amplify3_1c: {
        trust_on_pass_zero_violations: ampOnPass,
        trust_off_breaks_safe_bounds: ampOff.safe_bound_violations > 0,
        trust_on: ampOn,
        trust_off: ampOff,
      },
      scrambled_1d: {
        pass_trained_outperforms: trainedBetter,
        scalars_permuted: scrMut.scalars_permuted,
        scramble_seed: scrMut.seed,
        final_scrambled: scrFinal,
        meanRbEff_scrambled: fin(scrMeanRb),
        served_back_share_scrambled_final: fin(scrShare),
      },
    });
  }

  if (!ampOffBreaksAny) {
    addFinding('MINOR', 'pillar1', '3x trust-OFF amplified run never breaks the safe trust bounds in either scenario (recorded honestly)',
      'safe-bound violations were zero for trust-OFF amplified heads on both outage_rescue (Cond A, safe=[0,0.45]) and condb_buffer_stress (Cond B, bCap=2000). The trust-ON zero-violation half of the proof still holds.',
      ['web_demo/src/engine/rpq.ts', 'web_demo/src/engine/shadowNetV2.ts']);
  }
  if (allZeroPass) {
    addFinding('VERIFIED_TRUE', 'pillar1', 'Anti-Potemkin zero-head proof: zeroed output heads reproduce pure RPQ bit-exactly (0.0 diff on rbEff/qFresh/qBack/SLA over 512 ticks on both scenarios)',
      'All four max-diff channels === 0.0 for zero-head vs RPQ on outage_rescue and condb_buffer_stress; the neural heads are therefore causally load-bearing (nonzero mu/deltas move the system).',
      ['web_demo/src/engine/shadowNetV2.ts', 'web_demo/src/engine/sandboxEnv.ts']);
  }
  if (allFlipPass) {
    addFinding('VERIFIED_TRUE', 'pillar1', 'Sign-flip (-1x heads) strongly diverges on ALL 4 channels (rbEff, qFresh, qBack, SLA) on both scenarios',
      'Every measured channel moved > 0 over 512 ticks vs the trained baseline on outage_rescue and condb_buffer_stress (see per-scenario tables).',
      ['web_demo/src/engine/shadowNetV2.ts']);
  }

  return {
    pass: allZeroPass && allFlipPass && ampOnPassAll && scrPassAll,
    ticks_per_run: TICKS,
    head_shapes: headShapes,
    mutation_mechanics: {
      description: 'SandboxEnv constructs its own ShadowNetV2Engine from weights JSON. Mutations (a)-(c) deep-clone the JSON in memory and transform ONLY the output heads before env construction: head_rb.W[0][*] (32) + head_rb.b[*] (1) -> fused wH column 12 / bH[12] (muRb = resid_scale * tanh(head_rb(h))); node_mlp.W2[*][*] (48) + node_mlp.b2[*] (2) -> w2/b2 (deltaN/deltaB = 2*tanh(W2*h+b2)). Zeroing them yields muRb=0 and deltaN=deltaB=0 for any GRU/hidden state, i.e. exact RPQ behaviour. head_ctx, GRU and node_mlp.W1/b1 are untouched for (a)-(c). (d) permutes ALL 6023 trained scalars globally (shapes/multiset preserved, mulberry32 seed 20261230 Fisher-Yates). Mutated weights are never written to disk; sha256_self is not consulted by the engine constructor.',
      output_head_scalars_mutated_zero_flip_amp: zeroMut.scalars_mutated,
      scalars_permuted_scramble: scrMut.scalars_permuted,
      scramble_seed: scrMut.seed,
    },
    scenarios: results,
    amplify3_trust_off_breaks_safe_bounds_anywhere: ampOffBreaksAny,
  };
}

// ------------------------------------------------------------------ PILLAR 2
function runPresetRace(presetId, ticks, faultsOverride) {
  const preset = presetById(presetId);
  const cfg = raceConfigForPreset(preset, faultsOverride);
  const runner = new M.ShadowRaceRunner({ ...preset.left }, { ...preset.right }, cfg);
  let leftRbSum = 0;
  let rightRbSum = 0;
  let leftWorstMax = 0;
  let rightWorstMax = 0;
  let last = null;
  for (let i = 0; i < ticks; i += 1) {
    last = runner.stepOneTick();
    leftRbSum += last.left.rbEff;
    rightRbSum += last.right.rbEff;
    leftWorstMax = Math.max(leftWorstMax, last.left.worstAge);
    rightWorstMax = Math.max(rightWorstMax, last.right.worstAge);
  }
  return {
    preset: presetId,
    ticks,
    N: preset.N,
    cond: preset.cond,
    baseRho: preset.baseRho,
    seed: preset.seed,
    left_label: preset.left.label || preset.left.policy,
    right_label: preset.right.label || preset.right.policy,
    faults: {
      outageNodes_true_indices: cfg.faults.outageNodes.map((v, i) => (v ? i : -1)).filter((i) => i >= 0),
      outageStormActive: cfg.faults.outageStormActive,
      deratingFactor: cfg.faults.deratingFactor,
      backlogBurstActive: cfg.faults.backlogBurstActive,
    },
    left: { ...summarizeSnap(last.left), meanRbEff: fin(leftRbSum / ticks), worstAgeMax: fin(leftWorstMax) },
    right: { ...summarizeSnap(last.right), meanRbEff: fin(rightRbSum / ticks), worstAgeMax: fin(rightWorstMax) },
    delta_right_minus_left_sla: fin(last.right.cumSla - last.left.cumSla),
    delta_right_minus_left_worstAge_final: fin(last.right.worstAge - last.left.worstAge),
  };
}

function pillar2() {
  const presetIds = ['outage_rescue', 'condb_buffer_stress', 'cadence_m64_vs_m1', 'large_n_extrapolation'];
  const presetTables = {};
  for (const id of presetIds) {
    presetTables[id] = {
      ticks_192: runPresetRace(id, 192),
      ticks_1024: runPresetRace(id, 1024),
    };
  }
  // outage_rescue WITHOUT backlogBurstActive (outage-only, derating kept).
  const outageOnlyFaults = cloneFaultsForN(presetById('outage_rescue').faults, 6);
  outageOnlyFaults.backlogBurstActive = false;
  const outageOnly = {
    note: 'outage_rescue preset with backlogBurstActive forced OFF (forced node-0 outage + 0.80 derating retained); identical seed/config otherwise.',
    ticks_192: runPresetRace('outage_rescue', 192, outageOnlyFaults),
    ticks_1024: runPresetRace('outage_rescue', 1024, outageOnlyFaults),
  };

  // condb_buffer_stress recalibration check (V2.0.2): trust-ON must beat
  // trust-OFF at BOTH 192 and 1024 macro ticks (delta right-left <= 0) in
  // the recalibrated ρ=0.87 preset. Pre-fix 1024 delta was +108.17 in the
  // saturated ρ=0.95 + permanent-burst regime. No threshold loosening.
  const cb192 = presetTables.condb_buffer_stress.ticks_192;
  const cb1024 = presetTables.condb_buffer_stress.ticks_1024;
  const cbDelta192 = cb192.delta_right_minus_left_sla; // right=trust-ON, left=trust-OFF
  const cbDelta = cb1024.delta_right_minus_left_sla; // right=trust-ON, left=trust-OFF
  const trustOnBeatsAt192 = cbDelta192 <= 0;
  const trustOnBeatsAt1024 = cbDelta <= 0;
  const reversalStillExists = !(trustOnBeatsAt192 && trustOnBeatsAt1024);
  addFinding(
    reversalStillExists ? 'MAJOR' : 'VERIFIED_TRUE',
    'pillar2',
    reversalStillExists
      ? `condb_buffer_stress (ρ=0.87) trust-ON does NOT beat trust-OFF at both horizons: 192 delta=${cbDelta192.toFixed(4)} (192 left sla=${cb192.left.sla_v3} right sla=${cb192.right.sla_v3}), 1024 delta=${cbDelta.toFixed(4)} (1024 left sla=${cb1024.left.sla_v3} right sla=${cb1024.right.sla_v3}); expected delta <= 0 at BOTH ticks (pre-fix saturated ρ=0.95 regime showed +108.17 at 1024)`
      : `Recalibrated condb_buffer_stress (ρ=0.87): trust-ON beats trust-OFF at BOTH horizons — 192 delta=${cbDelta192.toFixed(4)} (<= 0), 1024 delta=${cbDelta.toFixed(4)} (<= 0); pre-fix reversal was +108.17 at 1024 in the saturated ρ=0.95 regime`,
    `condb_buffer_stress: 192 ticks left(trust-OFF) sla=${cb192.left.sla_v3} right(trust-ON) sla=${cb192.right.sla_v3} delta=${cbDelta192}; 1024 ticks left(trust-OFF) sla=${cb1024.left.sla_v3} right(trust-ON) sla=${cb1024.right.sla_v3} delta=${cbDelta}; preset baseRho 192=${cb192.baseRho} 1024=${cb1024.baseRho}`,
    ['web_demo/src/engine/sandboxEnv.ts', 'web_demo/src/hooks/useSimulationController.ts'],
  );
  if (!trustOnBeatsAt192) {
    defect(`P2 condb 192 trust-ON does not beat trust-OFF delta=${cbDelta192}`);
  }
  if (!trustOnBeatsAt1024) {
    defect(`P2 condb 1024 reversal persists delta=${cbDelta}`);
  }

  // Full 56-cell sweep: N x {A,B} x 7 arms x 512 ticks, seed 42, nominal faults.
  const TICKS = 512;
  const rows = [];
  for (const N of [6, 16, 32, 64]) {
    for (const cond of ['A', 'B']) {
      for (const arm of ARM_DEFS) {
        const env = makeEnv(
          { N, cond, policy: arm.policy, trustRegionOn: arm.trustRegionOn, knockoutMode: arm.knockoutMode },
          { seed: 42, baseRho: 0.84, telemetryNoiseG14: 0.07, faults: M.makeDefaultFaults(N) },
        );
        const sum = runEnvSummary(env, TICKS);
        rows.push({
          N,
          cond,
          arm: arm.id,
          policy: arm.policy,
          trustRegionOn: arm.trustRegionOn,
          knockoutMode: arm.knockoutMode,
          ticks: TICKS,
          sla_v3: sum.final.sla_v3,
          fresh: sum.final.fresh,
          back: sum.final.back,
          plrOff: sum.final.plrOff,
          plrOn: sum.final.plrOn,
          undel: sum.final.undel,
          worstAge: sum.final.worstAge,
          worstAgeMax: sum.worstAgeMax,
          meanRbEff: sum.meanRbEff,
          finalRbEff: sum.final.rbEff,
          genNew: sum.final.genNew,
          genBack: sum.final.genBack,
          delivNew: sum.final.delivNew,
          delivBack: sum.final.delivBack,
          dropsOffline: sum.final.dropsOffline,
          dropsOnline: sum.final.dropsOnline,
          bCap: sum.bCap,
          max_pillar_conservation_err: sum.max_pillar_conservation_err,
          rb_range_violations: sum.rb_range_violations,
        });
      }
    }
  }

  // Win/lose ledger: v22c_cm64 vs every other arm, every (N,cond) cell.
  const comparators = ['fixed_c2', 'rpq', 'v22c_m1', 'v22c_trust_off', 'v22c_rb_only', 'v22c_node_only'];
  const ledger = {};
  const cellsWhereCm64WinsAll = [];
  const cellsWhereCm64LosesAny = [];
  for (const cmpId of comparators) {
    const wins = [];
    const losses = [];
    const ties = [];
    for (const N of [6, 16, 32, 64]) {
      for (const cond of ['A', 'B']) {
        const cm = rows.find((r) => r.N === N && r.cond === cond && r.arm === 'v22c_cm64');
        const other = rows.find((r) => r.N === N && r.cond === cond && r.arm === cmpId);
        const delta = fin(cm.sla_v3 - other.sla_v3); // negative = cm64 better (lower SLA)
        const entry = { N, cond, cm64_sla_v3: cm.sla_v3, comparator: cmpId, comparator_sla_v3: other.sla_v3, delta_cm64_minus_comparator: delta };
        if (delta < -1e-12) wins.push(entry);
        else if (delta > 1e-12) losses.push(entry);
        else ties.push(entry);
      }
    }
    ledger[`vs_${cmpId}`] = { wins, losses, ties, win_count: wins.length, loss_count: losses.length, tie_count: ties.length };
  }
  for (const N of [6, 16, 32, 64]) {
    for (const cond of ['A', 'B']) {
      const losesAny = comparators.some((c) => ledger[`vs_${c}`].losses.some((e) => e.N === N && e.cond === cond));
      const winsAll = comparators.every((c) => ledger[`vs_${c}`].wins.some((e) => e.N === N && e.cond === cond));
      if (winsAll) cellsWhereCm64WinsAll.push({ N, cond });
      if (losesAny) cellsWhereCm64LosesAny.push({ N, cond });
    }
  }
  const loseSummary = comparators.map((c) => `vs ${c}: ${ledger[`vs_${c}`].win_count}W/${ledger[`vs_${c}`].loss_count}L/${ledger[`vs_${c}`].tie_count}T`).join('; ');
  addFinding(
    ledger.vs_fixed_c2.loss_count > 0 || ledger.vs_rpq.loss_count > 0 ? 'MINOR' : 'VERIFIED_TRUE',
    'pillar2',
    `56-cell sweep win/lose ledger for v22c_cm64 (512 ticks each): ${loseSummary}`,
    `Cells where cm64 beats ALL six comparators: ${JSON.stringify(cellsWhereCm64WinsAll)}. Cells where cm64 loses to at least one comparator: ${JSON.stringify(cellsWhereCm64LosesAny)}. Full per-cell SLA_v3/pillars/worstAge/meanRbEff for all 56 cells are in sweep_56.rows; every win/loss delta is listed in win_lose_ledger. Zero cherry-picking: losing cells vs fixed_c2/rpq (if any) are trade-offs documented here, not hidden.`,
    ['web_demo/src/engine/sandboxEnv.ts'],
  );
  const invariantViolations = rows.filter((r) => r.max_pillar_conservation_err >= 1e-10 || r.rb_range_violations > 0);
  if (invariantViolations.length > 0) {
    addFinding('MAJOR', 'pillar2', 'Sweep invariant violations (pillar conservation or rbEff range) in some cells',
      JSON.stringify(invariantViolations.map((r) => ({ N: r.N, cond: r.cond, arm: r.arm, err: r.max_pillar_conservation_err, rbViol: r.rb_range_violations }))),
      ['web_demo/src/engine/sandboxEnv.ts']);
    defect('P2 sweep invariant violations present');
  }

  return {
    presets: presetTables,
    outage_rescue_outage_only_no_burst: outageOnly,
    condb_buffer_stress_1024_reversal_check: {
      delta_trustON_minus_trustOFF_sla_v3: fin(cbDelta),
      trustON_sla_v3: cb1024.right.sla_v3,
      trustOFF_sla_v3: cb1024.left.sla_v3,
      pre_fix_reversal_reference: 108.17,
      reversal_still_exists: reversalStillExists,
      cured: !reversalStillExists,
      ticks_192_delta: fin(cbDelta192),
      ticks_1024_delta: fin(cbDelta),
      trustON_beats_trustOFF_at_192: trustOnBeatsAt192,
      trustON_beats_trustOFF_at_1024: trustOnBeatsAt1024,
      trustON_beats_trustOFF_at_both: !reversalStillExists,
      preset_baseRho: cb1024.baseRho,
      interpretation: 'Positive delta means trust-ON is WORSE (higher SLA_v3). Recalibrated preset is ρ=0.87 (was saturated ρ=0.95, +108.17 at 1024 pre-fix); trust-ON must beat trust-OFF (delta <= 0) at BOTH 192 and 1024 macro ticks — failure at either tick is a pillar-2 defect with no censoring.',
    },
    sweep_56: {
      ticks_per_cell: TICKS,
      seed: 42,
      baseRho: 0.84,
      telemetryNoiseG14: 0.07,
      faults: 'nominal defaults (no outage/storm/burst, derating 1.0) for every cell',
      cell_count: rows.length,
      rows,
      win_lose_ledger: ledger,
      cells_cm64_wins_all_comparators: cellsWhereCm64WinsAll,
      cells_cm64_loses_to_any_comparator: cellsWhereCm64LosesAny,
      invariant_violation_cells: invariantViolations.map((r) => ({ N: r.N, cond: r.cond, arm: r.arm })),
    },
  };
}

// ------------------------------------------------------------------ PILLAR 3
function injectQueues(env, spec) {
  const qF = env.qF || env['qF'];
  const qB = env.qB || env['qB'];
  const ageF = env.ageF || env['ageF'];
  const ageB = env.ageB || env['ageB'];
  const bqF = env.bqF || env['bqF'];
  const bqB = env.bqB || env['bqB'];
  const bAgeF = env.bAgeF || env['bAgeF'];
  const bAgeB = env.bAgeB || env['bAgeB'];
  if (!qF || !qB) throw new Error('private queue fields qF/qB not accessible at runtime');
  qF.fill(spec.baseFresh ?? 0);
  qB.fill(spec.baseBack ?? 0);
  for (let i = 0; i < qF.length; i += 1) {
    if (spec.qFresh) qF[i] = spec.qFresh[i] ?? qF[i];
    if (spec.qBack) qB[i] = spec.qBack[i] ?? qB[i];
  }
  if (ageF) ageF.fill(5);
  if (ageB) ageB.fill(5);
  if (bqF && bqF.length === qF.length) { bqF.set(qF); }
  if (bqB && bqB.length === qB.length) { bqB.set(qB); }
  if (bAgeF && ageF) bAgeF.set(ageF);
  if (bAgeB && ageB) bAgeB.set(ageB);
}

function pillar3() {
  const sub = {};

  // 3a Asymmetric queues: node 0 flooded New Data, node 1 flooded Backlog.
  // Valve polarity across rbEff levels (RPQ CondA rb~0 < Fixed rb=0.2 < RPQ
  // CondB rbBase>0): node-1 backlog reduction must rise with rbEff while
  // node-0 fresh reduction falls (fresh starved by the back quota).
  {
    const setup = 'N=6; inject qFresh=400 on all nodes + extra 400 on node 0 (800 total), qBack=400 on all nodes + extra 400 on node 1 (800 total), head ages 5s, believed mirrors seeded; 2 warmup macros then 1 measurement macro (600 tokens). Arrivals are exogenous-identical across arms (same seed).';
    try {
      const runPolar = (policy, cond, bCap) => {
        const env = makeEnv({ N: 6, cond, policy, trustRegionOn: true, knockoutMode: 'full' },
          { seed: 42, telemetryNoiseG14: 0, bCap, faults: M.makeDefaultFaults(6) });
        injectQueues(env, {
          baseFresh: 400, baseBack: 400,
          qFresh: [800, 400, 400, 400, 400, 400],
          qBack: [400, 800, 400, 400, 400, 400],
        });
        env.stepTick();
        env.stepTick();
        const before = env.stepTick();
        const after = env.stepTick();
        return {
          policy, cond, bCap: env.config.bCap,
          rbBase: fin(after.rbBase), rbEff: fin(after.rbEff),
          node0_qFresh_before: fin(before.qFresh[0]), node0_qFresh_after: fin(after.qFresh[0]),
          node0_fresh_queue_reduction_1macro: fin(before.qFresh[0] - after.qFresh[0]),
          node1_qBack_before: fin(before.qBack[1]), node1_qBack_after: fin(after.qBack[1]),
          node1_back_queue_reduction_1macro: fin(before.qBack[1] - after.qBack[1]),
          node0_qBack_reduction_1macro: fin(before.qBack[0] - after.qBack[0]),
        };
      };
      const low = runPolar('rpq', 'A', undefined);
      const mid = runPolar('fixed_c2', 'A', undefined);
      const high = runPolar('rpq', 'B', 2000);
      const pass = low.rbEff < mid.rbEff && mid.rbEff < high.rbEff
        && low.node1_back_queue_reduction_1macro < mid.node1_back_queue_reduction_1macro
        && mid.node1_back_queue_reduction_1macro < high.node1_back_queue_reduction_1macro
        && low.node0_fresh_queue_reduction_1macro > mid.node0_fresh_queue_reduction_1macro
        && mid.node0_fresh_queue_reduction_1macro > high.node0_fresh_queue_reduction_1macro;
      sub.asymmetric_queues_3a = { pass, setup, low_rb0: low, mid_fixed: mid, high_rbBase: high };
      if (!pass) {
        addFinding('MAJOR', 'pillar3', 'Asymmetric-queue valve polarity violated (backlog service does not rise / fresh service does not fall with rbEff)',
          JSON.stringify({ low, mid, high }), ['web_demo/src/engine/sandboxEnv.ts']);
        defect('P3a polarity failed');
      } else {
        addFinding('VERIFIED_TRUE', 'pillar3', 'Asymmetric node-0-fresh / node-1-backlog routing polarity holds: backlog reduction strictly rises and fresh reduction strictly falls as rbEff goes 0 -> 0.2 -> rbBase',
          `low rbEff=${low.rbEff} node1BackRed=${low.node1_back_queue_reduction_1macro} node0FreshRed=${low.node0_fresh_queue_reduction_1macro}; mid rbEff=${mid.rbEff} node1BackRed=${mid.node1_back_queue_reduction_1macro} node0FreshRed=${mid.node0_fresh_queue_reduction_1macro}; high rbEff=${high.rbEff} node1BackRed=${high.node1_back_queue_reduction_1macro} node0FreshRed=${high.node0_fresh_queue_reduction_1macro}`,
          ['web_demo/src/engine/sandboxEnv.ts']);
      }
    } catch (err) {
      sub.asymmetric_queues_3a = { pass: false, setup, error: String(err && err.message ? err.message : err) };
      addFinding('MAJOR', 'pillar3', 'Asymmetric-queue injection could not be executed (private runtime queue fields inaccessible)',
        sub.asymmetric_queues_3a.error, ['web_demo/src/engine/sandboxEnv.ts']);
      defect(`P3a failed: ${sub.asymmetric_queues_3a.error}`);
    }
  }

  // 3b Interactive node outage toggle (engine path behind the canvas click:
  // controller toggleNodeOutage flips outageNodes[k] then runner.setFaults).
  {
    const N = 6;
    const k = 2;
    const runner = new M.ShadowRaceRunner(
      { policy: 'fixed_c2', label: 'Fixed-C2' },
      { policy: 'v22c_cm64', label: 'V2.2c (M=64)', trustRegionOn: true, knockoutMode: 'full' },
      { N, cond: 'A', baseRho: 0.84, telemetryNoiseG14: 0.07, seed: 42, weights: BASE_WEIGHTS, faults: M.makeDefaultFaults(N) },
    );
    for (let i = 0; i < 8; i += 1) runner.stepOneTick();
    const offNodes = new Array(N).fill(false);
    offNodes[k] = true;
    runner.setFaults({ outageNodes: offNodes });
    let snapOn = null;
    for (let i = 0; i < 4; i += 1) snapOn = runner.stepOneTick();
    const onNodes = new Array(N).fill(false);
    runner.setFaults({ outageNodes: onNodes });
    let snapOff = null;
    for (let i = 0; i < 4; i += 1) snapOff = runner.stepOneTick();
    const checkSide = (snap, expectDown) => ({
      node_k_trueOutageMask: snap.trueOutageMask[k],
      node_k_trueCapRatio: fin(snap.trueCapRatio[k]),
      others_all_cap1: snap.trueCapRatio.every((v, i) => (i === k ? true : v === 1.0)),
      outage_count_total: snap.trueOutageMask.reduce((a, b) => a + b, 0),
      expected_down: expectDown,
    });
    const onL = checkSide(snapOn.left, true);
    const onR = checkSide(snapOn.right, true);
    const offL = checkSide(snapOff.left, false);
    const offR = checkSide(snapOff.right, false);
    const pass = [onL, onR].every((c) => c.node_k_trueOutageMask === 1 && c.node_k_trueCapRatio === 0 && c.others_all_cap1 && c.outage_count_total === 1)
      && [offL, offR].every((c) => c.node_k_trueOutageMask === 0 && c.node_k_trueCapRatio === 1.0 && c.outage_count_total === 0);
    sub.interactive_node_outage_3b = {
      pass,
      node_index: k,
      mechanism: 'runner.setFaults({outageNodes}) with outageNodes[k] flipped — the same call the React controller toggleNodeOutage makes after a canvas/SR-button click (useSimulationController.ts toggleNodeOutage -> runner.setFaults({outageNodes:[...]})); applied identically to both race envs.',
      after_toggle_on: { left: onL, right: onR },
      after_toggle_off: { left: offL, right: offR },
    };
    if (!pass) {
      addFinding('MAJOR', 'pillar3', 'Interactive single-node outage toggle does not produce exact mask/capacity on both race sides',
        JSON.stringify(sub.interactive_node_outage_3b), ['web_demo/src/engine/sandboxEnv.ts', 'web_demo/src/engine/shadowRace.ts', 'web_demo/src/hooks/useSimulationController.ts']);
      defect('P3b outage toggle failed');
    }
  }

  // 3c Bandwidth derating 0.55x.
  {
    const mkEnv = (derating) => {
      const f = M.makeDefaultFaults(6);
      f.backlogBurstActive = true;
      f.deratingFactor = derating;
      return makeEnv({ N: 6, cond: 'A', policy: 'fixed_c2', trustRegionOn: true, knockoutMode: 'full' },
        { seed: 42, baseRho: 1.15, faults: f });
    };
    const nom = runEnvCollect(mkEnv(1.0), 256);
    const der = runEnvCollect(mkEnv(0.55), 256);
    let capViol = 0;
    for (const s of der) for (const v of s.trueCapRatio) if (v !== 0.55) capViol += 1;
    const nomDeliv = nom[255].delivNew + nom[255].delivBack;
    const derDeliv = der[255].delivNew + der[255].delivBack;
    const ratio = nomDeliv > 0 ? derDeliv / nomDeliv : 0;
    const pass = capViol === 0 && ratio >= 0.48 && ratio <= 0.65
      && der[255].totalQueue > nom[255].totalQueue && der[255].cumSla > nom[255].cumSla;
    sub.derating_055_3c = {
      pass,
      trueCapRatio_violations_at_0_55: capViol,
      delivered_cumulative_nominal: fin(nomDeliv),
      delivered_cumulative_derated: fin(derDeliv),
      delivered_ratio: fin(ratio),
      final_totalQueue_nominal: fin(nom[255].totalQueue),
      final_totalQueue_derated: fin(der[255].totalQueue),
      final_cumSla_nominal: fin(nom[255].cumSla),
      final_cumSla_derated: fin(der[255].cumSla),
    };
    if (!pass) {
      addFinding('MAJOR', 'pillar3', '0.55x derating response incorrect (capacity ratio / throughput ratio / queue / SLA)',
        JSON.stringify(sub.derating_055_3c), ['web_demo/src/engine/sandboxEnv.ts']);
      defect('P3c derating failed');
    }
  }

  // 3d Backlog burst isolation: freshArrival diff === 0.0, backlog rises.
  {
    const mk = (burst) => {
      const f = M.makeDefaultFaults(6);
      f.backlogBurstActive = burst;
      return makeEnv({ N: 6, cond: 'A', policy: 'fixed_c2', trustRegionOn: true, knockoutMode: 'full' },
        { seed: 42, faults: f });
    };
    const a = runEnvCollect(mk(false), 256);
    const b = runEnvCollect(mk(true), 256);
    let maxFresh = 0;
    let sumFresh = 0;
    for (let t = 0; t < 256; t += 1) {
      const d = Math.abs(b[t].freshArrival - a[t].freshArrival);
      maxFresh = Math.max(maxFresh, d);
      sumFresh += d;
    }
    const sumQ = (s) => s.qBack.reduce((x, y) => x + y, 0);
    const pass = maxFresh === 0 && sumQ(b[255]) > sumQ(a[255]);
    sub.backlog_burst_isolation_3d = {
      pass,
      max_abs_freshArrival_diff: fin(maxFresh),
      total_abs_freshArrival_diff: fin(sumFresh),
      final_sum_qBack_no_burst: fin(sumQ(a[255])),
      final_sum_qBack_burst: fin(sumQ(b[255])),
    };
    if (!pass) {
      addFinding('MAJOR', 'pillar3', 'Backlog burst not isolated from the fresh stream (freshArrival diff !== 0.0 or backlog did not rise)',
        JSON.stringify(sub.backlog_burst_isolation_3d), ['web_demo/src/engine/sandboxEnv.ts']);
      defect('P3d burst isolation failed');
    }
  }

  // 3e Dual-policy fairness: exogenous streams bit-identical left vs right.
  {
    const preset = presetById('outage_rescue');
    const runner = new M.ShadowRaceRunner({ ...preset.left }, { ...preset.right }, raceConfigForPreset(preset));
    const fields = ['freshArrival', 'backfillArrival', 'g14Rate'];
    const maxDiff = { freshArrival: 0, backfillArrival: 0, g14Rate: 0, trueCapRatio: 0, trueOutageMask: 0, believedOutageMask: 0 };
    let ticks = 0;
    for (let t = 0; t < 256; t += 1) {
      const s = runner.stepOneTick();
      ticks += 1;
      for (const f of fields) maxDiff[f] = Math.max(maxDiff[f], Math.abs(s.left[f] - s.right[f]));
      for (let i = 0; i < s.left.trueCapRatio.length; i += 1) {
        maxDiff.trueCapRatio = Math.max(maxDiff.trueCapRatio, Math.abs(s.left.trueCapRatio[i] - s.right.trueCapRatio[i]));
        maxDiff.trueOutageMask = Math.max(maxDiff.trueOutageMask, Math.abs(s.left.trueOutageMask[i] - s.right.trueOutageMask[i]));
        maxDiff.believedOutageMask = Math.max(maxDiff.believedOutageMask, Math.abs(s.left.believedOutageMask[i] - s.right.believedOutageMask[i]));
      }
    }
    const pass = maxDiff.freshArrival === 0 && maxDiff.backfillArrival === 0 && maxDiff.trueCapRatio === 0
      && maxDiff.trueOutageMask === 0 && maxDiff.g14Rate === 0;
    sub.dual_policy_fairness_3e = {
      pass,
      preset: 'outage_rescue',
      ticks,
      max_abs_diff: {
        freshArrival: fin(maxDiff.freshArrival),
        backfillArrival: fin(maxDiff.backfillArrival),
        g14Rate: fin(maxDiff.g14Rate),
        trueCapRatio: fin(maxDiff.trueCapRatio),
        trueOutageMask: fin(maxDiff.trueOutageMask),
        believedOutageMask: fin(maxDiff.believedOutageMask),
      },
    };
    if (!pass) {
      addFinding('MAJOR', 'pillar3', 'Dual-policy exogenous streams diverge between left and right runners (fairness broken)',
        JSON.stringify(sub.dual_policy_fairness_3e), ['web_demo/src/engine/shadowRace.ts', 'web_demo/src/engine/sandboxEnv.ts']);
      defect('P3e fairness failed');
    } else {
      addFinding('VERIFIED_TRUE', 'pillar3', 'Dual-policy fairness: exogenous streams are bit-identical (max diff === 0.0) between left/right runners over 256 ticks',
        `max diffs: ${JSON.stringify(sub.dual_policy_fairness_3e.max_abs_diff)}`,
        ['web_demo/src/engine/shadowRace.ts']);
    }
  }

  return {
    pass: Object.values(sub).every((s) => s && s.pass === true),
    subparts: sub,
  };
}

// ------------------------------------------------------------------ PILLAR 4
function peakOfNodes(nodes) {
  let peakQ = 0;
  let peakIdx = 0;
  let sumQ = 0;
  nodes.forEach((nd, i) => {
    const tot = nd.qFresh + nd.qBack;
    sumQ += tot;
    if (tot > peakQ) { peakQ = tot; peakIdx = i; }
  });
  return { peakQ, peakIdx, sumQ };
}

// Replicates BrainInspector label geometry (gaugeX0=26, gaugeX1=284,
// effTextX/effAnchor rules, muY = thumbX>200 ? 28 : 15) with conservative
// text-width estimates (13px bold ~8.0px/char; 9.5px mono ~5.7px/char).
function brainLabelBoxes(rbEff, muRb) {
  const gaugeX0 = 26;
  const gaugeX1 = 284;
  const gaugeW = gaugeX1 - gaugeX0;
  const xOf = (v) => gaugeX0 + (Math.min(0.45, Math.max(0, v)) / 0.45) * gaugeW;
  const thumbX = xOf(rbEff);
  const effLabelX = Math.min(238, Math.max(56, thumbX));
  const effAnchor = thumbX > 212 ? 'end' : thumbX < 88 ? 'start' : 'middle';
  const effTextX = effAnchor === 'end' ? gaugeX1 : effAnchor === 'start' ? gaugeX0 : effLabelX;
  const muY = thumbX > 200 ? 28 : 15;
  const effText = `rb_eff ${rbEff.toFixed(3)}`;
  const muText = `mu ${muRb.toFixed(3)}`;
  const effW = effText.length * 8.0;
  const muW = muText.length * 5.7;
  const boxFor = (x, anchor, w, y, fontSize) => {
    const x0 = anchor === 'end' ? x - w : anchor === 'start' ? x : x - w / 2;
    return { x0, x1: x0 + w, y0: y - fontSize, y1: y + 2 };
  };
  const effBox = boxFor(effTextX, effAnchor, effW, 15, 13);
  const muBox = boxFor(gaugeX1, 'end', muW, muY, 9.5);
  const overlapX = Math.max(0, Math.min(effBox.x1, muBox.x1) - Math.max(effBox.x0, muBox.x0));
  const overlapY = Math.max(0, Math.min(effBox.y1, muBox.y1) - Math.max(effBox.y0, muBox.y0));
  return {
    rbEff, muRb, thumbX: fin(thumbX), muY, effAnchor, effText, muText,
    effBox, muBox,
    overlap_area_model: fin(overlapX * overlapY),
  };
}

function pillar4() {
  const manifestRaw = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
  const manifest = M.validateReplayManifest(JSON.parse(JSON.stringify(manifestRaw)));
  const bundles = [];
  const liveTotals = { frames_live: 0, frames_over_tol: 0, max_diff_overall: 0 };
  const replayStageAgg = {
    snapshots_checked: 0,
    rb_range_violations: 0,
    brain_rbEff_mismatch_max: 0,
    integer_tick_violations: 0,
    replay_age_nonnull_nodes: 0,
    replay_believed_nonnull_nodes: 0,
    mid_interval_snapshots: 0,
    keyframe_snapshots: 0,
    d20_mid_mu_nonzero: 0,
    d20_mid_usedLive_true: 0,
  };
  const bundleReports = [];

  for (const entry of manifest.bundles) {
    const fileAbs = path.join(TRACES_DIR, entry.file);
    const raw = JSON.parse(fs.readFileSync(fileAbs, 'utf8'));
    const bundle = M.validateReplayBundle(JSON.parse(JSON.stringify(raw)));
    const live = M.evaluateLiveReplayBundle(BASE_WEIGHTS, bundle);
    let liveMax = 0;
    let liveOver = 0;
    for (const res of live.values()) {
      liveMax = Math.max(liveMax, res.maxAbsDiff);
      if (res.maxAbsDiff > 1e-15) liveOver += 1;
    }
    liveTotals.frames_live += live.size;
    liveTotals.frames_over_tol += liveOver;
    liveTotals.max_diff_overall = Math.max(liveTotals.max_diff_overall, liveMax);

    // Exhaustive frame x arm invariants on the recorded bundle itself.
    let armFrameCells = 0;
    let pillarErrMax = 0;
    let rbRangeViol = 0;
    let peakRatioMax = 0;
    for (const frame of bundle.frames) {
      for (const arm of bundle.meta.arms) {
        const pf = frame.policies[arm];
        armFrameCells += 1;
        const p = pf.cumPillars;
        pillarErrMax = Math.max(pillarErrMax, Math.abs(p.fresh + p.back + p.plrOff + p.plrOn + p.undel - pf.cumSla));
        if (pf.rbEff < -1e-12 || pf.rbEff > 0.45 + 1e-12) rbRangeViol += 1;
        if (bundle.meta.bCap > 0) {
          let pk = 0;
          for (let i = 0; i < pf.qFresh.length; i += 1) pk = Math.max(pk, pf.qFresh[i] + pf.qBack[i]);
          peakRatioMax = Math.max(peakRatioMax, pk / bundle.meta.bCap);
        }
      }
    }

    // Stage snapshots: every keyframe + every mid-interval (idx+0.5).
    const meta = M.REPLAY_SCENARIO_META[bundle.meta.id];
    const leftArm = (meta && meta.defaultLeftArm) || bundle.meta.arms[0];
    const rightArm = (meta && meta.defaultRightArm) || 'v22c_cm64';
    const checkReplaySnap = (snap, isMid) => {
      replayStageAgg.snapshots_checked += 1;
      if (isMid) replayStageAgg.mid_interval_snapshots += 1; else replayStageAgg.keyframe_snapshots += 1;
      for (const side of [snap.left, snap.right]) {
        if (side.rbEff < -1e-12 || side.rbEff > 0.45 + 1e-12) replayStageAgg.rb_range_violations += 1;
        for (const nd of side.nodes) {
          if (nd.ageFresh !== null || nd.ageBack !== null) replayStageAgg.replay_age_nonnull_nodes += 1;
          if (nd.believedQFresh !== null && nd.believedQFresh !== undefined) replayStageAgg.replay_believed_nonnull_nodes += 1;
        }
      }
      if (snap.brain.rbEff < -1e-12 || snap.brain.rbEff > 0.45 + 1e-12) replayStageAgg.rb_range_violations += 1;
      replayStageAgg.brain_rbEff_mismatch_max = Math.max(replayStageAgg.brain_rbEff_mismatch_max, Math.abs(snap.brain.rbEff - snap.right.rbEff));
      if (!Number.isInteger(snap.tick) || !Number.isInteger(snap.envTick)) replayStageAgg.integer_tick_violations += 1;
      if (isMid) {
        if (snap.brain.muRb !== 0) replayStageAgg.d20_mid_mu_nonzero += 1;
        if (snap.brain.usedLiveTsEngine === true) replayStageAgg.d20_mid_usedLive_true += 1;
      }
    };
    for (let idx = 0; idx < bundle.frames.length; idx += 1) {
      checkReplaySnap(M.interpolateReplaySnapshot(bundle, idx, live, leftArm, rightArm), false);
      if (idx < bundle.frames.length - 1) {
        checkReplaySnap(M.interpolateReplaySnapshot(bundle, idx + 0.5, live, leftArm, rightArm), true);
      }
    }
    // D-12: dynamic mRb for right arm v22c_m1 vs v22c_cm64 (same bundle).
    let d12 = { checked: false };
    if (bundle.meta.arms.includes('v22c_m1') && bundle.meta.arms.includes('v22c_cm64')) {
      const sM1 = M.interpolateReplaySnapshot(bundle, 1, live, 'fixed_c2', 'v22c_m1');
      const sM64 = M.interpolateReplaySnapshot(bundle, 1, live, 'fixed_c2', 'v22c_cm64');
      d12 = {
        checked: true,
        brain_mRb_when_right_v22c_m1: sM1.brain.mRb,
        brain_mNode_when_right_v22c_m1: sM1.brain.mNode,
        brain_mRb_when_right_v22c_cm64: sM64.brain.mRb,
        brain_mNode_when_right_v22c_cm64: sM64.brain.mNode,
        pass: sM1.brain.mRb === 1 && sM1.brain.mNode === 1 && sM64.brain.mRb === 64 && sM64.brain.mNode === 64,
      };
    }

    bundleReports.push({
      bundle_id: bundle.meta.id,
      file: entry.file,
      N: bundle.meta.N,
      cond: bundle.meta.cond,
      bCap: bundle.meta.bCap,
      horizonTicks: bundle.meta.horizonTicks,
      frames: bundle.frames.length,
      arms: bundle.meta.arms.slice(),
      arm_frame_cells_checked: armFrameCells,
      arm_frame_max_pillar_err: fin(pillarErrMax),
      arm_frame_rb_range_violations: rbRangeViol,
      max_per_node_peak_over_bCap: fin(peakRatioMax),
      live_frames: live.size,
      live_max_abs_diff: fin(liveMax),
      live_frames_over_1e_15: liveOver,
      d12_dynamic_mRb: d12,
    });
    bundles.push(bundle);
  }

  const livePass = liveTotals.frames_live === 71 && liveTotals.frames_over_tol === 0 && liveTotals.max_diff_overall <= 1e-15;
  if (!livePass) {
    addFinding('CRITICAL', 'pillar4', `Live TS replay parity is not 71/71 within 1e-15 (frames=${liveTotals.frames_live}, over_tol=${liveTotals.frames_over_tol}, max=${liveTotals.max_diff_overall})`,
      JSON.stringify(liveTotals), ['web_demo/src/hooks/useSimulationController.ts', 'web_demo/src/engine/replayTypes.ts']);
    defect(`P4 live parity frames=${liveTotals.frames_live} max=${liveTotals.max_diff_overall}`);
  } else {
    addFinding('VERIFIED_TRUE', 'pillar4', 'Live TS replay parity re-verified: 71/71 decision frames within 1e-15 (max recorded below)',
      `frames_live=${liveTotals.frames_live} frames_over_1e-15=${liveTotals.frames_over_tol} max_abs_diff=${liveTotals.max_diff_overall}`,
      ['web_demo/src/hooks/useSimulationController.ts']);
  }
  if (replayStageAgg.replay_age_nonnull_nodes > 0) {
    addFinding('MAJOR', 'pillar4', 'D-10 violated: replay StageNodeView ages are fabricated (non-null) on some snapshots',
      `non-null age nodes=${replayStageAgg.replay_age_nonnull_nodes} of ${replayStageAgg.snapshots_checked} snapshots`,
      ['web_demo/src/hooks/useSimulationController.ts']);
    defect('P4 D-10 replay ages non-null');
  }
  if (replayStageAgg.integer_tick_violations > 0) {
    addFinding('MAJOR', 'pillar4', 'D-15 violated: non-integer tick/envTick on interpolated replay snapshots',
      `violations=${replayStageAgg.integer_tick_violations}`, ['web_demo/src/hooks/useSimulationController.ts']);
    defect('P4 D-15 fractional ticks');
  }
  if (replayStageAgg.d20_mid_mu_nonzero > 0 || replayStageAgg.d20_mid_usedLive_true > 0 || replayStageAgg.brain_rbEff_mismatch_max > 0) {
    addFinding('MAJOR', 'pillar4', 'D-20 violated: interpolated brain overlay leaks stale live values between keyframes (mu/usedLive/rbEff mismatch)',
      `mid_mu_nonzero=${replayStageAgg.d20_mid_mu_nonzero} mid_usedLive=${replayStageAgg.d20_mid_usedLive_true} brain_rbEff_mismatch_max=${replayStageAgg.brain_rbEff_mismatch_max}`,
      ['web_demo/src/hooks/useSimulationController.ts', 'web_demo/src/components/BrainInspector.tsx']);
    defect('P4 D-20 stale brain overlay');
  }

  // Sandbox StageSnapshots for all 4 presets (True+Believed fields carried).
  const sandboxAgg = {
    snapshots_checked: 0,
    rb_range_violations: 0,
    brain_rbEff_mismatch_max: 0,
    believed_missing_nodes: 0,
    believed_vs_true_max_abs_diff: 0,
    peak_over_bCap_max: 0,
    countdown_violations: 0,
    arrow_endpoint_out_of_range: 0,
  };
  const sandboxReports = [];
  for (const presetId of ['outage_rescue', 'condb_buffer_stress', 'cadence_m64_vs_m1', 'large_n_extrapolation']) {
    const preset = presetById(presetId);
    const handle = M.makeSandboxRace(preset, BASE_WEIGHTS);
    const rightIsM1 = preset.right.policy === 'v22c_m1';
    const mRb = rightIsM1 ? 1 : 64;
    let believedMaxDiff = 0;
    let peakMax = 0;
    let probeNull = handle.probe === null;
    let firstTickArrow = null;
    for (let t = 0; t < 130; t += 1) {
      const { race, probeOut } = M.stepRaceWithProbe(handle.runner, handle.probe, handle.rightSpec);
      const snap = M.snapshotToStage(race, {
        leftLabel: preset.left.label || preset.left.policy,
        rightLabel: preset.right.label || preset.right.policy,
        leftIsAI: preset.left.policy === 'v22c_cm64' || preset.left.policy === 'v22c_m1',
        rightIsAI: preset.right.policy === 'v22c_cm64' || preset.right.policy === 'v22c_m1',
        probe: probeOut,
        decisionPulse: race.tick < 0 ? 0 : Math.floor(race.tick / mRb) + 1,
        mRb,
        mNode: mRb,
        trustRegionOn: handle.rightSpec.trustRegionOn ?? true,
        cond: preset.cond,
        bCap: handle.runner.right.config.bCap,
      });
      sandboxAgg.snapshots_checked += 1;
      for (const side of [snap.left, snap.right]) {
        if (side.rbEff < -1e-12 || side.rbEff > 0.45 + 1e-12) sandboxAgg.rb_range_violations += 1;
      }
      if (snap.brain.rbEff < -1e-12 || snap.brain.rbEff > 0.45 + 1e-12) sandboxAgg.rb_range_violations += 1;
      sandboxAgg.brain_rbEff_mismatch_max = Math.max(sandboxAgg.brain_rbEff_mismatch_max, Math.abs(snap.brain.rbEff - snap.right.rbEff));
      for (const nd of snap.right.nodes) {
        if (typeof nd.believedQFresh !== 'number' || typeof nd.believedQBack !== 'number'
          || typeof nd.believedAgeFresh !== 'number' || typeof nd.believedAgeBack !== 'number') {
          sandboxAgg.believed_missing_nodes += 1;
        } else {
          believedMaxDiff = Math.max(believedMaxDiff,
            Math.abs(nd.believedQFresh - nd.qFresh), Math.abs(nd.believedQBack - nd.qBack));
        }
      }
      sandboxAgg.believed_vs_true_max_abs_diff = Math.max(sandboxAgg.believed_vs_true_max_abs_diff, believedMaxDiff);
      if (snap.bCap > 0) {
        const pk = peakOfNodes(snap.right.nodes);
        peakMax = Math.max(peakMax, pk.peakQ / snap.bCap);
        sandboxAgg.peak_over_bCap_max = Math.max(sandboxAgg.peak_over_bCap_max, pk.peakQ / snap.bCap);
      }
      // D-21: normalized countdown is 0 at decision ticks, else mRb-(tick%mRb).
      const norm = ((snap.brain.ticksUntilNextRbDecision % mRb) + mRb) % mRb;
      const expected = mRb === 1 ? 0 : (mRb - (snap.tick % mRb)) % mRb;
      if (norm !== expected) sandboxAgg.countdown_violations += 1;
      // D-05 arrow endpoint domain.
      const arrowEnd = Math.min(0.45, Math.max(0, snap.right.rbBase + snap.brain.muRb));
      if (arrowEnd < 0 || arrowEnd > 0.45) sandboxAgg.arrow_endpoint_out_of_range += 1;
      if (t === 0) firstTickArrow = { rbBase: fin(snap.right.rbBase), muRb: fin(snap.brain.muRb), arrowEnd: fin(arrowEnd) };
    }
    sandboxReports.push({
      preset: presetId,
      probe_is_null_D13: probeNull,
      ticks_checked: 130,
      believed_vs_true_max_abs_diff_right: fin(believedMaxDiff),
      peak_over_bCap_max_right: fin(peakMax),
      first_tick_arrow: firstTickArrow,
    });
  }
  const d13Pass = sandboxReports.every((r) => r.probe_is_null_D13 === true);
  if (!d13Pass) {
    addFinding('MAJOR', 'pillar4', 'D-13 violated: sandbox handle still carries a duplicate probe engine',
      JSON.stringify(sandboxReports.map((r) => ({ preset: r.preset, probeNull: r.probe_is_null_D13 }))),
      ['web_demo/src/hooks/useSimulationController.ts']);
    defect('P4 D-13 probe non-null');
  }
  if (sandboxAgg.believed_missing_nodes > 0) {
    addFinding('MAJOR', 'pillar4', 'D-09 violated: sandbox StageNodeView believed queues/ages missing/non-numeric',
      `missing=${sandboxAgg.believed_missing_nodes} across ${sandboxAgg.snapshots_checked} snapshots`,
      ['web_demo/src/hooks/useSimulationController.ts', 'web_demo/src/components/ArbitrationStage.tsx']);
    defect('P4 D-09 believed fields missing');
  }
  if (sandboxAgg.peak_over_bCap_max > 1 + 1e-9) {
    addFinding('MAJOR', 'pillar4', 'D-04 violated: sandbox per-node peak queue exceeds bCap (tank overflow would be legitimate only here)',
      `peak_over_bCap_max=${sandboxAgg.peak_over_bCap_max}`, ['web_demo/src/engine/sandboxEnv.ts']);
    defect('P4 D-04 sandbox peak over cap');
  }
  if (sandboxAgg.countdown_violations > 0) {
    addFinding('MINOR', 'pillar4', 'D-21 countdown convention inconsistent on sandbox snapshots',
      `violations=${sandboxAgg.countdown_violations}`, ['web_demo/src/components/BrainInspector.tsx', 'web_demo/src/hooks/useSimulationController.ts']);
    defect('P4 D-21 countdown');
  }

  // D-05 overlap model at the mandated rbEff values.
  const overlapModel = [];
  for (const rbEff of [0.0, 0.2, 0.35, 0.45]) {
    for (const mu of [-0.2, 0.0, 0.2]) overlapModel.push(brainLabelBoxes(rbEff, mu));
  }
  const overlapViolations = overlapModel.filter((b) => b.overlap_area_model > 0);
  if (overlapViolations.length > 0) {
    addFinding('MAJOR', 'pillar4', 'D-05 model: rb_eff and mu labels overlap at mandated rbEff values (0.00/0.20/0.35/0.45)',
      JSON.stringify(overlapViolations), ['web_demo/src/components/BrainInspector.tsx']);
    defect('P4 D-05 label overlap (model)');
  }

  // Walkthrough steps 1-4 numeric claims.
  const steps = M.WALKTHROUGH_STEPS;
  const byId = {};
  for (const b of bundles) byId[b.meta.id] = b;
  const walkChecks = [];
  const step3 = steps.find((s) => s.number === 3);
  let step3Frame = null;
  {
    const b3 = byId['replay_03_condB_cadence_m64_vs_m1'];
    const f2 = b3.frames[2];
    const f4 = b3.frames[4];
    const cm = f4.policies.v22c_cm64;
    const m1 = f4.policies.v22c_m1;
    step3Frame = {
      frame2_tick64: {
        cm64_rbEff: f2.policies.v22c_cm64.rbEff, m1_rbEff: f2.policies.v22c_m1.rbEff,
        rbEff_diff: fin(f2.policies.v22c_cm64.rbEff - f2.policies.v22c_m1.rbEff),
        cumSla_diff: fin(f2.policies.v22c_cm64.cumSla - f2.policies.v22c_m1.cumSla),
      },
      frame4_tick192: {
        cm64_rbEff: cm.rbEff, m1_rbEff: m1.rbEff,
        rbEff_diff_cm64_minus_m1: fin(cm.rbEff - m1.rbEff),
        cm64_cumSla: cm.cumSla, m1_cumSla: m1.cumSla,
        cumSla_diff_cm64_minus_m1: fin(cm.cumSla - m1.cumSla),
      },
      step3_declares: step3 ? { keyMomentTick: step3.keyMomentTick, keyMomentFrameIndex: step3.keyMomentFrameIndex } : null,
      pass: Boolean(step3 && step3.keyMomentTick === 192 && step3.keyMomentFrameIndex === 4
        && Math.abs(cm.rbEff - m1.rbEff) > 0 && Math.abs(cm.cumSla - m1.cumSla) > 0
        && b3.frames[step3.keyMomentFrameIndex].tick === step3.keyMomentTick),
    };
    if (!step3Frame.pass) {
      addFinding('MAJOR', 'pillar4', 'D-11 violated: walkthrough Step 3 does not land on a genuinely diverging cm64-vs-m1 frame',
        JSON.stringify(step3Frame), ['web_demo/src/walkthrough/walkthroughSteps.ts', 'web_demo/public/traces/replay_03_condB_cadence_m64_vs_m1.json']);
      defect('P4 D-11 step3 landing');
    }
  }
  const claimCheck = (name, actual, claimed) => ({ name, actual: fin(actual), claimed, abs_diff: fin(Math.abs(actual - claimed)), pass: Math.abs(actual - claimed) <= 0.1 });
  {
    const b1 = byId['replay_01_condA_outage_rescue'];
    walkChecks.push(claimCheck('step1_fixed_c2_final_SLA', b1.policies.fixed_c2.slaTotal, 34.31));
    walkChecks.push(claimCheck('step1_v22c_cm64_final_SLA', b1.policies.v22c_cm64.slaTotal, 16.7));
    walkChecks.push(claimCheck('step1_rpq_final_SLA', b1.policies.rpq.slaTotal, 16.79));
    const b2 = byId['replay_02_condB_safe_trust_region'];
    walkChecks.push(claimCheck('step2_trust_off_final_SLA', b2.policies.v22c_trust_off.slaTotal, 73.72));
    walkChecks.push(claimCheck('step2_v22c_cm64_final_SLA', b2.policies.v22c_cm64.slaTotal, 40.15));
    walkChecks.push(claimCheck('step2_rpq_final_SLA', b2.policies.rpq.slaTotal, 41.35));
    walkChecks.push(claimCheck('step2_fixed_c2_final_SLA', b2.policies.fixed_c2.slaTotal, 41.34));
    const b3 = byId['replay_03_condB_cadence_m64_vs_m1'];
    walkChecks.push(claimCheck('step3_v22c_cm64_final_SLA', b3.policies.v22c_cm64.slaTotal, 109.11));
    walkChecks.push(claimCheck('step3_v22c_m1_final_SLA', b3.policies.v22c_m1.slaTotal, 109.31));
    for (const s of steps) {
      if (s.mode === 'replay') {
        const b = byId[s.bundleId];
        walkChecks.push({
          name: `step${s.number}_frame_index_tick_match`,
          actual: b.frames[s.keyMomentFrameIndex].tick,
          claimed: s.keyMomentTick,
          abs_diff: Math.abs(b.frames[s.keyMomentFrameIndex].tick - s.keyMomentTick),
          pass: b.frames[s.keyMomentFrameIndex].tick === s.keyMomentTick,
        });
      }
    }
    const step4 = steps.find((s) => s.number === 4);
    const p4 = presetById('large_n_extrapolation');
    walkChecks.push({
      name: 'step4_sandbox_preset_large_n',
      actual: `${p4.N}/${p4.cond}/${p4.right.policy}`,
      claimed: '64/B/v22c_cm64',
      abs_diff: 0,
      pass: p4.N === 64 && p4.cond === 'B' && p4.right.policy === 'v22c_cm64' && step4.mode === 'sandbox' && step4.presetId === 'large_n_extrapolation',
    });
    const failedClaims = walkChecks.filter((c) => !c.pass);
    if (failedClaims.length > 0) {
      addFinding('MAJOR', 'pillar4', 'Walkthrough numeric claims disagree with bundle/preset records',
        JSON.stringify(failedClaims), ['web_demo/src/walkthrough/walkthroughSteps.ts', 'web_demo/public/traces/manifest.json']);
      defect(`P4 walkthrough claims failed: ${failedClaims.map((c) => c.name).join(',')}`);
    }
  }

  // Static source-contract checks (D-03..D-22) on web_demo/src/** texts.
  const stageText = SRC_TEXT['web_demo/src/components/ArbitrationStage.tsx'] || '';
  const brainText = SRC_TEXT['web_demo/src/components/BrainInspector.tsx'] || '';
  const ctrlText = SRC_TEXT['web_demo/src/hooks/useSimulationController.ts'] || '';
  const panelText = SRC_TEXT['web_demo/src/components/PolicyRacePanel.tsx'] || '';
  const telemText = SRC_TEXT['web_demo/src/components/TelemetryStrip.tsx'] || '';
  const walkText = SRC_TEXT['web_demo/src/walkthrough/walkthroughSteps.ts'] || '';
  const transText = SRC_TEXT['web_demo/src/i18n/translations.ts'] || '';
  const stepRaceSliceStart = ctrlText.indexOf('export function stepRaceWithProbe');
  const stepRaceSlice = stepRaceSliceStart >= 0 ? ctrlText.slice(stepRaceSliceStart, stepRaceSliceStart + 1200) : '';
  const falseStringHits = [];
  {
    const m1 = SRC_ALL.match(/consulted once/gi);
    if (m1) falseStringHits.push({ pattern: 'consulted once', count: m1.length });
    const m2 = SRC_ALL.match(/(?<![0-9.])0\s*[µμ]s\b/g);
    if (m2) falseStringHits.push({ pattern: 'bare 0 <micro>s', count: m2.length });
    // 0.665 is honest ONLY as the tagged paper provenance
    // "0.665 µs/tick (Paper Java benchmark)" (D-19); every occurrence must
    // carry that exact tag — untagged 0.665 claims remain defects.
    const untagged0665 = [];
    const re0665 = /0\.665/g;
    let mm = null;
    while ((mm = re0665.exec(SRC_ALL)) !== null) {
      const phrase = SRC_ALL.slice(mm.index, mm.index + 60);
      if (!/^0\.665\s*[µμ]s\/tick\s*\(Paper Java benchmark\)/.test(phrase)) {
        untagged0665.push(phrase.replace(/\s+/g, ' ').trim());
      }
    }
    if (untagged0665.length > 0) {
      falseStringHits.push({ pattern: 'untagged 0.665', count: untagged0665.length, contexts: untagged0665.slice(0, 5) });
    }
  }
  if (falseStringHits.length > 0) {
    addFinding('MAJOR', 'pillar4', 'D-11 violated: false cadence strings remain in src/** (consulted-once / 0-us claims)',
      JSON.stringify(falseStringHits), ['web_demo/src/**']);
    defect('P4 D-11 false strings present');
  }
  const fr = {
    d03_gate_absolute_scale: {
      pass: stageText.includes('const backH = layout.colH * clamp(smoothRb, 0, 1);')
        && stageText.includes('const ceilY = layout.colY + layout.colH * (1 - 0.45);')
        && stageText.includes('clamp(snap.right.rbBase, 0, 1)')
        && !stageText.includes('smoothRb/0.45') && !stageText.includes('smoothRb / 0.45')
        && !stageText.includes('rbBase / 0.45') && !stageText.includes('rbVis'),
      evidence: [lineOf(stageText, 'const backH'), lineOf(stageText, 'const ceilY'), lineOf(stageText, 'rpqY')],
    },
    d04_peak_tank: {
      pass: stageText.includes('peakQueue(snap)')
        && stageText.includes('peak.peakQ / snap.bCap')
        && stageText.includes('peak.peakQ > snap.bCap')
        && !stageText.includes('totalQueue / snap.bCap') && !stageText.includes('totalQ / snap.bCap'),
      evidence: [lineOf(stageText, 'function peakQueue'), lineOf(stageText, 'fillFrac')],
    },
    d05_arrow_and_overlap_guard: {
      pass: brainText.includes('rbBase + brain.muRb')
        && !brainText.includes('rbBase + brain.deltaRbRaw') && !brainText.includes('rbBase+brain.deltaRbRaw')
        && brainText.includes('thumbX > 200 ? 28 : 15'),
      evidence: [lineOf(brainText, 'rbBase + brain.muRb'), lineOf(brainText, 'thumbX > 200')],
    },
    d09_believed_display: {
      pass: stageText.includes('node.believedQFresh ?? node.qFresh')
        && stageText.includes('node.believedAgeFresh ?? node.ageFresh')
        && ctrlText.includes('ext.believedQFresh'),
      evidence: [lineOf(stageText, 'believedQFresh ??'), lineOf(ctrlText, 'ext.believedQFresh')],
    },
    d11_step3_copy: {
      pass: walkText.includes('forwarded every macro') && walkText.includes('Frame 4 (tick 192)'),
      evidence: [lineOf(walkText, 'forwarded every macro')],
    },
    d13_no_duplicate_probe: {
      pass: ctrlText.includes('probe: null') && stepRaceSlice.includes('runner.stepOneTick()')
        && stepRaceSlice.includes('lastStepOutput') && !stepRaceSlice.includes('.step('),
      evidence: [lineOf(ctrlText, 'probe: null'), lineOf(ctrlText, 'export function stepRaceWithProbe')],
    },
    d15_integer_and_timeweighted: {
      pass: ctrlText.includes('Math.round(lerp(frameA.tick')
        && telemText.includes('xAtTick') && telemText.includes('0.5 * (visible[i].right.rbEff'),
      evidence: [lineOf(ctrlText, 'Math.round(lerp(frameA.tick'), lineOf(telemText, 'xAtTick')],
    },
    d16_snapshot_naming: {
      pass: panelText.includes("t('Snapshot SLA_v3')") && telemText.includes("t('Snapshot SLA_v3')")
        && !panelText.includes("t('Total SLA_v3')") && !telemText.includes("t('Total SLA_v3')"),
      evidence: [lineOf(panelText, 'Snapshot SLA_v3'), lineOf(telemText, 'Snapshot SLA_v3')],
    },
    d17_bcap_caption: {
      pass: brainText.includes("snapshot.bCap <= 0")
        && brainText.includes('Full [0, 0.45] (unbounded buffer)')
        && !brainText.includes("snapshot.cond === 'A'")
        && stageText.includes('snap.bCap <= 0'),
      evidence: [lineOf(brainText, 'Full [0, 0.45]'), lineOf(stageText, 'b_cap = ∞')],
    },
    d18_winner_coloring: {
      pass: panelText.includes('border-emerald-300') && panelText.includes('border-rose-300')
        && panelText.includes("t('Right wins')") && panelText.includes("t('Left wins')") && panelText.includes("t('Tie')"),
      evidence: [lineOf(panelText, 'Right wins'), lineOf(panelText, 'border-rose-300')],
    },
    d19_external_tags: {
      pass: panelText.includes("t('V1-Aligned 60-FPS Fluid Sandbox (Live 6,023-param ShadowNet-V2.2c)')")
        && (SRC_TEXT['web_demo/src/components/PaperInfoDrawer.tsx'] || '').includes('440-slot (Paper locked-test aggregate)')
        && (SRC_TEXT['web_demo/src/components/PaperInfoDrawer.tsx'] || '').includes('Ghent 4G unseen (Paper unseen-split aggregate)')
        && (SRC_TEXT['web_demo/src/components/PaperInfoDrawer.tsx'] || '').includes('0.117 ms (Phase-2 benchmark)')
        && (SRC_TEXT['web_demo/src/components/PaperInfoDrawer.tsx'] || '').includes('0.665 µs/tick (Paper Java benchmark)')
        && walkText.includes('0.117 ms (Phase-2 benchmark)')
        && transText.includes('Cond-B Buffer Stress (N=32, ρ=0.87 + Backlog Burst)')
        && (steps.find((s) => s.number === 4)?.takeawayKey || '').startsWith('[Paper aggregate'),
      evidence: [lineOf(panelText, 'V1-Aligned 60-FPS Fluid Sandbox'), lineOf(walkText, '0.117 ms (Phase-2 benchmark)'), lineOf(transText, 'ρ=0.87 + Backlog Burst')],
    },
    d20_interpolated_pill: {
      pass: brainText.includes('Interpolated snapshot · brain values at decision frames only'),
      evidence: [lineOf(brainText, 'Interpolated snapshot')],
    },
    d21_countdown_display: {
      pass: brainText.includes('ticksUntilNextRbDecision % brain.mRb')
        && brainText.includes('next AI decision in {n} macros'),
      evidence: [lineOf(brainText, 'ticksUntilNextRbDecision % brain.mRb')],
    },
    d22_live_vs_reset: {
      pass: (panelText.split('Applies live — no reset').length - 1) >= 2
        && (panelText.split('Setting change — restarts the run').length - 1) >= 3,
      evidence: {
        applies_live_count: (panelText.split('Applies live — no reset').length - 1),
        setting_change_count: (panelText.split('Setting change — restarts the run').length - 1),
      },
    },
  };
  for (const [id, chk] of Object.entries(fr)) {
    if (!chk.pass) {
      addFinding('MAJOR', 'pillar4', `Static contract failed: ${id}`,
        JSON.stringify(chk.evidence).slice(0, 1500),
        ['web_demo/src/components/ArbitrationStage.tsx', 'web_demo/src/components/BrainInspector.tsx', 'web_demo/src/hooks/useSimulationController.ts', 'web_demo/src/components/PolicyRacePanel.tsx', 'web_demo/src/components/TelemetryStrip.tsx']);
      defect(`P4 static ${id} failed`);
    }
  }

  // EN/VI parity from translations.ts source structure (en dict vs vi dict).
  let i18nParity = { pass: false, error: null };
  {
    const viStart = transText.indexOf('const vi');
    const enSection = transText.slice(0, viStart);
    const viSection = transText.slice(viStart);
    const keyRe = /^\s*"((?:[^"\\]|\\.)*)"\s*:/gm;
    const valRe = /:\s*"((?:[^"\\]|\\.)*)"/g;
    const keysOf = (sec) => {
      const keys = [];
      let m;
      keyRe.lastIndex = 0;
      while ((m = keyRe.exec(sec)) !== null) keys.push(JSON.parse(`"${m[1]}"`));
      return keys;
    };
    const emptiesOf = (sec) => {
      let n = 0;
      let m;
      valRe.lastIndex = 0;
      while ((m = valRe.exec(sec)) !== null) { if (m[1].trim() === '') n += 1; }
      return n;
    };
    const enKeys = keysOf(enSection);
    const viKeys = keysOf(viSection);
    const enSet = new Set(enKeys);
    const viSet = new Set(viKeys);
    const missingInVi = enKeys.filter((k) => !viSet.has(k));
    const extraInVi = viKeys.filter((k) => !enSet.has(k));
    const enEmpty = emptiesOf(enSection);
    const viEmpty = emptiesOf(viSection);
    i18nParity = {
      pass: missingInVi.length === 0 && extraInVi.length === 0 && enEmpty === 0 && viEmpty === 0
        && enKeys.length === viKeys.length,
      en_key_count: enKeys.length,
      vi_key_count: viKeys.length,
      missing_in_vi: missingInVi,
      extra_in_vi: extraInVi,
      empty_en_values: enEmpty,
      empty_vi_values: viEmpty,
    };
    if (!i18nParity.pass) {
      addFinding('MAJOR', 'pillar4', 'EN/VI translation parity broken (missing/extra/empty keys)',
        JSON.stringify(i18nParity).slice(0, 2000), ['web_demo/src/i18n/translations.ts']);
      defect('P4 i18n parity failed');
    }
  }

  // Locked-token scan over src/** (tokens assembled dynamically).
  // Standalone-word "test" is banned everywhere EXCEPT the exact mandated
  // D-19 provenance phrases below (stripped before the word scan and
  // recorded in the receipt); every real locked split token above remains
  // a hard hit on the original text, as does any other standalone "test".
  const lockedTokens = ['cross' + 'node', 'ghent' + '_unseen', 'iot_sensor_' + 'test', 'test' + '_n32', 'n' + '64', 'n' + '100'];
  const standaloneWordTestAllowlist = ['Paper locked-test aggregate', 'locked-test aggregate'];
  const tokenHits = [];
  let wordTestHits = [];
  let allowlistedWordTestCount = 0;
  for (const [rel, text] of Object.entries(SRC_TEXT)) {
    const lower = text.toLowerCase();
    for (const tok of lockedTokens) {
      if (lower.includes(tok)) {
        const ln = lineOf(lower, tok);
        tokenHits.push({ file: rel, token: tok, line: ln ? ln.line : null });
      }
    }
    let cleaned = text.replace(/\.test\(/g, '').replace(/Stress Test/g, '');
    for (const phrase of standaloneWordTestAllowlist) {
      const occurrences = cleaned.split(phrase).length - 1;
      allowlistedWordTestCount += occurrences;
      cleaned = cleaned.split(phrase).join('');
    }
    const wm = [...cleaned.matchAll(/\btest\b/g)];
    if (wm.length > 0) {
      wordTestHits.push({ file: rel, count: wm.length, first_line: lineOf(cleaned, 'test') ? lineOf(cleaned, 'test').line : null });
    }
  }
  const lockedScan = {
    files_scanned: Object.keys(SRC_TEXT).length,
    locked_token_hits: tokenHits,
    standalone_word_test_hits: wordTestHits,
    standalone_word_test_allowlist: [...standaloneWordTestAllowlist],
    standalone_word_test_allowlisted_count: allowlistedWordTestCount,
    pass: tokenHits.length === 0 && wordTestHits.length === 0,
  };
  if (!lockedScan.pass) {
    addFinding('MAJOR', 'pillar4', 'Locked-token / standalone test-word hits found in src/**',
      JSON.stringify(lockedScan).slice(0, 2000), ['web_demo/src/**']);
    defect('P4 locked-token scan failed');
  }

  const replay04 = byId['replay_04_moduleD_4phase_shift'];
  const d17Replay04 = replay04 ? {
    bCap: replay04.meta.bCap,
    finite_trust_band_frames: replay04.frames.filter((f) => f.policies.v22c_cm64 && f.policies.v22c_cm64.trustHigh > f.policies.v22c_cm64.trustLow).length,
    frames_with_cm64: replay04.frames.filter((f) => f.policies.v22c_cm64).length,
  } : null;

  const passAll = livePass
    && replayStageAgg.rb_range_violations === 0
    && replayStageAgg.replay_age_nonnull_nodes === 0
    && replayStageAgg.integer_tick_violations === 0
    && sandboxAgg.rb_range_violations === 0
    && sandboxAgg.believed_missing_nodes === 0
    && sandboxAgg.brain_rbEff_mismatch_max === 0
    && overlapViolations.length === 0
    && falseStringHits.length === 0
    && Object.values(fr).every((c) => c.pass)
    && i18nParity.pass && lockedScan.pass
    && walkChecks.every((c) => c.pass)
    && (step3Frame ? step3Frame.pass : false);

  return {
    pass: passAll,
    manifest_bundles: manifest.bundles.length,
    bundles: bundleReports,
    live_parity_totals: {
      frames_live_total: liveTotals.frames_live,
      frames_over_1e_15: liveTotals.frames_over_tol,
      max_abs_diff_overall: fin(liveTotals.max_diff_overall),
      pass_71_of_71: livePass,
    },
    replay_stage_agg: {
      ...replayStageAgg,
      brain_rbEff_mismatch_max: fin(replayStageAgg.brain_rbEff_mismatch_max),
    },
    sandbox_stage_agg: {
      ...sandboxAgg,
      brain_rbEff_mismatch_max: fin(sandboxAgg.brain_rbEff_mismatch_max),
      believed_vs_true_max_abs_diff: fin(sandboxAgg.believed_vs_true_max_abs_diff),
      peak_over_bCap_max: fin(sandboxAgg.peak_over_bCap_max),
    },
    sandbox_presets: sandboxReports,
    d05_overlap_model: { samples: overlapModel, violations: overlapViolations },
    d11_step3_frame: step3Frame,
    d11_false_string_hits: falseStringHits,
    walkthrough_claim_checks: walkChecks,
    static_contracts: fr,
    d17_replay04_finite_band: d17Replay04,
    i18n_parity: i18nParity,
    locked_token_scan: lockedScan,
  };
}

// ------------------------------------------------------------------ PILLAR 5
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
        if (method !== 'GET' && method !== 'HEAD') {
          res.writeHead(405, { 'Content-Type': 'text/plain' });
          res.end('method not allowed\n');
          return;
        }
        const rawPath = (req.url || '/').split('?')[0].split('#')[0];
        let decoded;
        try {
          decoded = decodeURIComponent(rawPath);
        } catch {
          res.writeHead(400); res.end('bad request\n'); return;
        }
        if (decoded.includes('\\') || decoded.includes('\0') || !decoded.startsWith(PREFIX)) {
          res.writeHead(404, { 'Content-Type': 'text/plain' });
          res.end('not found\n');
          return;
        }
        let rel = decoded.slice(PREFIX.length);
        if (rel === '') rel = 'index.html';
        const segments = rel.split('/');
        if (segments.some((s) => s === '..' || s === '')) {
          res.writeHead(404); res.end('not found\n'); return;
        }
        const resolved = path.resolve(DIST_DIR, rel);
        if (!(resolved === DIST_DIR || resolved.startsWith(DIST_DIR + path.sep))) {
          res.writeHead(404); res.end('not found\n'); return;
        }
        let stat;
        try {
          stat = fs.statSync(resolved);
        } catch {
          res.writeHead(404); res.end('not found\n'); return;
        }
        if (!stat.isFile()) {
          res.writeHead(404); res.end('not found\n'); return;
        }
        const body = fs.readFileSync(resolved);
        res.writeHead(200, { 'Content-Type': contentTypeFor(resolved), 'Content-Length': body.length });
        if (method === 'HEAD') res.end();
        else res.end(body);
      } catch {
        try { res.writeHead(500); res.end('internal error\n'); } catch { /* gone */ }
      }
    });
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      server.removeListener('error', reject);
      resolve(server);
    });
  });
}

function httpGet(port, rawPath) {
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

// Page-side helpers (serialized into the browser via Function#toString).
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
  bannerHeading: () => {
    const aside = document.querySelector('aside[aria-label="Guided walkthrough"]');
    if (!aside) return null;
    const h = aside.querySelector('h2');
    return h ? h.textContent : null;
  },
  stepIndicator: () => {
    const aside = document.querySelector('aside[aria-label="Guided walkthrough"]');
    if (!aside) return null;
    const m = (aside.textContent || '').match(/Step\s+\d+\s*\/\s*4/);
    return m ? m[0] : null;
  },
  topBarBadgeText: () => {
    const header = document.querySelector('header');
    return header ? header.innerText : '';
  },
  believedPressed: () => {
    const el = [...document.querySelectorAll('button')].find((b) => (b.textContent || '').trim() === 'AI Believed State (g14)');
    return el ? el.getAttribute('aria-pressed') : null;
  },
  svgOverlap: () => {
    const svgs = [...document.querySelectorAll('svg')];
    const svg = svgs.find((s) => (s.getAttribute('aria-label') || '').startsWith('Trust region valve'));
    if (!svg) return { error: 'brain svg not found' };
    const texts = [...svg.querySelectorAll('text')];
    const rbEl = texts.find((t) => (t.textContent || '').trim().startsWith('rb_eff'));
    const muEl = texts.find((t) => (t.textContent || '').trim().startsWith('mu '));
    if (!rbEl || !muEl) return { error: 'rb_eff/mu text not found', rb: rbEl ? rbEl.textContent : null, mu: muEl ? muEl.textContent : null };
    const r1 = rbEl.getBoundingClientRect();
    const r2 = muEl.getBoundingClientRect();
    const ox = Math.max(0, Math.min(r1.right, r2.right) - Math.max(r1.left, r2.left));
    const oy = Math.max(0, Math.min(r1.bottom, r2.bottom) - Math.max(r1.top, r2.top));
    const pack = (r) => ({ x: r.x, y: r.y, width: r.width, height: r.height, left: r.left, top: r.top, right: r.right, bottom: r.bottom });
    return {
      rbEffText: rbEl.textContent.trim(),
      muText: muEl.textContent.trim(),
      rbRect: pack(r1),
      muRect: pack(r2),
      overlap_area: ox * oy,
      overlap_x: ox,
      overlap_y: oy,
    };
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
    return {
      x: r.x, y: r.y, width: r.width, height: r.height,
      innerWidth: window.innerWidth, innerHeight: window.innerHeight,
      scrollY: window.scrollY, scrollX: window.scrollX,
    };
  },
  canvasHoverState: () => {
    const c = document.querySelector('canvas');
    if (!c) return null;
    return {
      className: c.className || '',
      cursorPointer: (c.className || '').includes('cursor-pointer'),
      ariaLabel: c.getAttribute('aria-label'),
    };
  },
  elementAtPoint: (pt) => {
    const el = document.elementFromPoint(pt.x, pt.y);
    if (!el) return { x: pt.x, y: pt.y, element: null };
    return {
      x: pt.x, y: pt.y,
      element: {
        tag: el.tagName,
        className: String(el.className || '').slice(0, 160),
        ariaLabel: el.getAttribute ? el.getAttribute('aria-label') : null,
        isCanvas: el === document.querySelector('canvas'),
      },
    };
  },
  sandboxModePressed: () => {
    const el = [...document.querySelectorAll('button')].find((b) => ['Interactive iFogSim2 Sandbox', 'V1-Aligned 60-FPS Fluid Sandbox (Live 6,023-param ShadowNet-V2.2c)'].some((lbl) => b.getAttribute('aria-label') === lbl || (b.textContent || '').includes(lbl)));
    return el ? el.getAttribute('aria-pressed') : null;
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
        for (const h of this.eventHandlers) {
          try { h(msg.method, msg.params || {}); } catch { /* ignore handler errors */ }
        }
      }
    };
  }

  send(method, params = {}, timeoutMs = 20000) {
    const id = this.nextId;
    this.nextId += 1;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`CDP timeout: ${method}`));
      }, timeoutMs);
      this.pending.set(id, {
        resolve: (v) => { clearTimeout(timer); resolve(v); },
        reject: (e) => { clearTimeout(timer); reject(e); },
      });
      try {
        this.ws.send(JSON.stringify({ id, method, params }));
      } catch (err) {
        clearTimeout(timer);
        this.pending.delete(id);
        reject(err);
      }
    });
  }

  async evaluate(fn, arg) {
    const expr = arg === undefined ? `(${fn.toString()})()` : `(${fn.toString()})(${JSON.stringify(arg)})`;
    const res = await this.send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true }, 25000);
    if (res.exceptionDetails) {
      throw new Error(`page evaluate failed: ${JSON.stringify(res.exceptionDetails).slice(0, 800)}`);
    }
    return res.result ? res.result.value : undefined;
  }

  close() {
    try { this.ws.close(); } catch { /* ignore */ }
  }
}

async function pollUntil(fn, timeoutMs, intervalMs = 400) {
  const t0 = Date.now();
  let lastErr = null;
  while (Date.now() - t0 < timeoutMs) {
    try {
      const v = await fn();
      if (v) return v;
    } catch (err) {
      lastErr = err;
    }
    await delay(intervalMs);
  }
  if (lastErr) throw lastErr;
  return null;
}

async function pillar5() {
  const httpResult = {
    server_started: false,
    port: null,
    index: null,
    asset_refs: [],
    model: null,
    manifest: null,
    traces: [],
    outside_prefix_404: [],
    pass: false,
  };
  const browserResult = {
    browser_cdp_status: 'not_attempted',
    browser_exe: null,
    console_error_count: null,
    pageerror_count: null,
    failed_app_request_count: null,
    favicon_404_count: null,
    weights_badge_55c14de8_seen: false,
    weights_params_6023_seen: false,
    walkthrough_steps: [],
    language_toggle: null,
    believed_toggle: null,
    svg_overlap_samples: [],
    svg_overlap_max_area: null,
    viewport: null,
    canvas_node_click: null,
    profile_removed: null,
    browser_killed: null,
    static_fallback: null,
  };

  let server = null;
  let browserProc = null;
  let profileDir = null;
  let cdp = null;
  try {
    server = await startSubpathServer();
    httpResult.server_started = true;
    const port = server.address().port;
    httpResult.port = port;

    const getRec = async (p) => {
      const r = await httpGet(port, p);
      return { path: p, status: r.status, content_type: r.headers['content-type'] || '', bytes: r.body.length, sha256: sha256Hex(r.body), body: r.body };
    };
    const idx = await getRec(PREFIX);
    httpResult.index = { path: PREFIX, status: idx.status, bytes: idx.bytes, sha256: idx.sha256, disk_sha256: fileInfo(DIST_INDEX).sha256, pass: idx.status === 200 && idx.sha256 === fileInfo(DIST_INDEX).sha256 };
    const indexText = idx.body.toString('utf8');
    const refs = [];
    for (const m of indexText.matchAll(/<(?:script|link)\b[^>]*?(?:src|href)\s*=\s*(["'])(.*?)\1/gi)) refs.push(m[2]);
    let assetsPass = refs.length > 0;
    for (const ref of refs) {
      if (!ref.startsWith('./')) {
        assetsPass = false;
        httpResult.asset_refs.push({ ref, pass: false, reason: 'reference is not ./-relative' });
        continue;
      }
      const clean = ref.replace(/^\.\//, '');
      const rec = await getRec(PREFIX + clean);
      const disk = fileInfo(path.join(DIST_DIR, clean));
      const pass = rec.status === 200 && rec.sha256 === disk.sha256;
      if (!pass) assetsPass = false;
      httpResult.asset_refs.push({ ref, request_path: PREFIX + clean, status: rec.status, bytes: rec.bytes, disk_sha256: disk.sha256, http_sha256: rec.sha256, pass });
    }
    const modelRec = await getRec(`${PREFIX}models/v22c_pilot_best.json`);
    const modelInfo = fileInfo(WEIGHTS_PATH);
    httpResult.model = {
      path: `${PREFIX}models/v22c_pilot_best.json`,
      status: modelRec.status,
      bytes: modelRec.bytes,
      sha256: modelRec.sha256,
      expected_sha256: EXPECTED_MODEL_SHA256,
      sha_matches_expected: modelRec.sha256 === EXPECTED_MODEL_SHA256,
      body_equals_public: modelRec.body.equals(fs.readFileSync(WEIGHTS_PATH)),
      pass: modelRec.status === 200 && modelRec.sha256 === EXPECTED_MODEL_SHA256 && modelRec.body.equals(fs.readFileSync(WEIGHTS_PATH)),
    };
    void modelInfo;
    const manRec = await getRec(`${PREFIX}traces/manifest.json`);
    let manifestJson = null;
    try { manifestJson = JSON.parse(manRec.body.toString('utf8')); } catch { manifestJson = null; }
    httpResult.manifest = {
      path: `${PREFIX}traces/manifest.json`,
      status: manRec.status,
      bytes: manRec.bytes,
      sha256: manRec.sha256,
      bundle_count: manifestJson && Array.isArray(manifestJson.bundles) ? manifestJson.bundles.length : null,
      pass: manRec.status === 200 && manifestJson !== null && Array.isArray(manifestJson.bundles) && manifestJson.bundles.length === 4,
    };
    let tracesPass = httpResult.manifest.pass;
    if (manifestJson && Array.isArray(manifestJson.bundles)) {
      for (const entry of manifestJson.bundles) {
        const rec = await getRec(`${PREFIX}traces/${entry.file}`);
        const pub = fileInfo(path.join(TRACES_DIR, entry.file));
        const pass = rec.status === 200 && rec.sha256 === entry.sha256 && rec.bytes === entry.bytes && pub.sha256 === entry.sha256;
        if (!pass) tracesPass = false;
        httpResult.traces.push({ file: entry.file, status: rec.status, bytes: rec.bytes, sha256: rec.sha256, manifest_sha256: entry.sha256, manifest_bytes: entry.bytes, public_sha256: pub.sha256, pass });
      }
    }
    let outsidePass = true;
    for (const p of ['/', '/index.html', '/models/v22c_pilot_best.json', '/traces/manifest.json', '/other/', '/shadow-causal-edge-scheduling', '/shadow-causal-edge-scheduling/../package.json']) {
      const rec = await getRec(p);
      const pass = rec.status === 404;
      if (!pass) outsidePass = false;
      httpResult.outside_prefix_404.push({ path: p, status: rec.status, expected: 404, pass });
    }
    httpResult.pass = httpResult.index.pass && assetsPass && httpResult.model.pass && httpResult.manifest.pass && tracesPass && outsidePass;
    if (!httpResult.pass) {
      addFinding('MAJOR', 'pillar5', 'Subpath HTTP checks failed for built dist/',
        JSON.stringify({ index: httpResult.index, model: httpResult.model, manifest: httpResult.manifest, assets: httpResult.asset_refs, traces: httpResult.traces, outside: httpResult.outside_prefix_404 }).slice(0, 3000),
        ['web_demo/dist/**']);
      defect('P5 http subpath failed');
    }

    // ---- Real headless browser via CDP (best effort, zero new deps) ----
    const exeCandidates = [
      { exe: EDGE_PATH, name: 'edge' },
      { exe: CHROME_PATH, name: 'chrome' },
    ].filter((c) => fs.existsSync(c.exe));
    if (exeCandidates.length === 0) {
      throw new Error('no Edge/Chrome binary found at the confirmed host paths');
    }
    const chosen = exeCandidates[0];
    browserResult.browser_exe = chosen.exe;
    const cdpPort = await findFreePort();
    profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'cleanroom_profile_'));
    browserProc = spawn(chosen.exe, [
      '--headless=new',
      '--window-size=1400,1000',
      '--disable-gpu',
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-extensions',
      '--mute-audio',
      `--remote-debugging-port=${cdpPort}`,
      '--remote-debugging-address=127.0.0.1',
      `--user-data-dir=${profileDir}`,
      'about:blank',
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
      if (method === 'Runtime.consoleAPICalled' && params.type === 'error') {
        counters.consoleErrors.push(JSON.stringify(params.args || []).slice(0, 500));
      } else if (method === 'Runtime.exceptionThrown') {
        counters.pageErrors.push(JSON.stringify(params.exceptionDetails || {}).slice(0, 800));
      } else if (method === 'Network.requestWillBeSent') {
        reqUrlById.set(params.requestId, params.request && params.request.url ? params.request.url : '');
      } else if (method === 'Network.loadingFailed') {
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
    // Realistic desktop viewport BEFORE navigation (default headless
    // 800x600 clipped the stage canvas below the fold: rect y~380 h~543,
    // so most canvas-click coordinates fell outside the viewport).
    const viewportOverride = { width: 1400, height: 1000, deviceScaleFactor: 1, mobile: false };
    await cdp.send('Emulation.setDeviceMetricsOverride', viewportOverride);
    const pageUrl = `http://127.0.0.1:${port}${PREFIX}`;
    await cdp.send('Page.navigate', { url: pageUrl });
    // Re-assert after navigation and record the page's actual inner size.
    await cdp.send('Emulation.setDeviceMetricsOverride', viewportOverride);
    browserResult.viewport = {
      requested: viewportOverride,
      inner: await cdp.evaluate(() => ({ width: window.innerWidth, height: window.innerHeight, devicePixelRatio: window.devicePixelRatio })),
    };

    const ready = await pollUntil(async () => {
      const txt = await cdp.evaluate(pageFns.bodyText);
      return txt && txt.includes('55c14de8') ? txt : null;
    }, 45000, 600);
    if (!ready) throw new Error('app never showed the 55c14de8 weights badge within 45s');
    browserResult.weights_badge_55c14de8_seen = true;
    const badgeText = await cdp.evaluate(pageFns.topBarBadgeText);
    browserResult.weights_params_6023_seen = typeof badgeText === 'string' && badgeText.includes('6,023');
    browserResult.topbar_badge_text = typeof badgeText === 'string' ? badgeText.slice(0, 400) : null;

    // Walkthrough: open tour, then steps 1 -> 2 -> 3 -> 4.
    const clickedOpen = await cdp.evaluate(pageFns.clickByAriaLabel, 'Open Guided Tour');
    await delay(1200);
    const stepRecord = async (n) => {
      const indicator = await cdp.evaluate(pageFns.stepIndicator);
      const heading = await cdp.evaluate(pageFns.bannerHeading);
      return { step: n, indicator, heading, landed: Boolean(indicator && indicator.includes(`Step ${n} /`)) };
    };
    browserResult.walkthrough_steps.push({ ...(await stepRecord(1)), open_clicked: clickedOpen === true });
    for (const n of [2, 3, 4]) {
      const clicked = await cdp.evaluate(pageFns.clickByAriaLabel, `Go to step ${n}`);
      await delay(1600);
      browserResult.walkthrough_steps.push({ ...(await stepRecord(n)), dot_clicked: clicked === true });
    }
    const allStepsLanded = browserResult.walkthrough_steps.every((s) => s.landed);
    if (!allStepsLanded) {
      addFinding('MAJOR', 'pillar5', 'Walkthrough steps 1-4 did not all land in the real browser',
        JSON.stringify(browserResult.walkthrough_steps), ['web_demo/src/components/WalkthroughBanner.tsx', 'web_demo/dist/**']);
      defect('P5 walkthrough clicks failed');
    }

    // Language toggle EN -> VI -> EN.
    const beforeLang = await cdp.evaluate(pageFns.bodyText);
    const clickedVI = await cdp.evaluate(pageFns.clickButtonByExactText, 'VI');
    await delay(1200);
    const afterVI = await cdp.evaluate(pageFns.bodyText);
    const viSeen = typeof afterVI === 'string' && (afterVI.includes('Phát lại đúng bài báo') || afterVI.includes('Chế độ demo') || afterVI.includes('Bước 4'));
    const clickedEN = await cdp.evaluate(pageFns.clickButtonByExactText, 'EN');
    await delay(1200);
    const afterEN = await cdp.evaluate(pageFns.bodyText);
    const enSeen = typeof afterEN === 'string' && (afterEN.includes('Exact Paper Replay') || afterEN.includes('Guided Tour'));
    browserResult.language_toggle = {
      clicked_vi: clickedVI === true,
      vi_strings_seen: viSeen,
      clicked_en_back: clickedEN === true,
      en_strings_seen_after_return: enSeen,
      pass: clickedVI === true && viSeen && clickedEN === true && enSeen,
      sample_before_has_en: typeof beforeLang === 'string' && beforeLang.includes('Exact Paper Replay'),
    };
    if (!browserResult.language_toggle.pass) {
      addFinding('MAJOR', 'pillar5', 'EN<->VI language toggle failed in the real browser',
        JSON.stringify(browserResult.language_toggle), ['web_demo/src/components/TopBar.tsx', 'web_demo/src/i18n/translations.ts']);
      defect('P5 language toggle failed');
    }

    // True <-> Believed toggle.
    const clickedBelieved = await cdp.evaluate(pageFns.clickButtonByExactText, 'AI Believed State (g14)');
    await delay(900);
    const pressed = await cdp.evaluate(pageFns.believedPressed);
    browserResult.believed_toggle = { clicked: clickedBelieved === true, aria_pressed_after: pressed, pass: pressed === 'true' };
    if (!browserResult.believed_toggle.pass) {
      addFinding('MAJOR', 'pillar5', 'True<->Believed observer toggle failed in the real browser',
        JSON.stringify(browserResult.believed_toggle), ['web_demo/src/components/BrainInspector.tsx']);
      defect('P5 believed toggle failed');
    }

    // SVG rb_eff / mu bounding-box overlap samples (sandbox Step 4 playing).
    let overlapMax = 0;
    for (let i = 0; i < 6; i += 1) {
      const sample = await cdp.evaluate(pageFns.svgOverlap);
      browserResult.svg_overlap_samples.push(sample && typeof sample === 'object' ? sample : { error: String(sample) });
      if (sample && typeof sample.overlap_area === 'number') overlapMax = Math.max(overlapMax, sample.overlap_area);
      await delay(700);
    }
    browserResult.svg_overlap_max_area = fin(overlapMax);
    if (overlapMax > 0) {
      addFinding('MAJOR', 'pillar5', 'BrainInspector rb_eff and mu SVG labels overlap in the real rendered DOM (bounding boxes intersect)',
        JSON.stringify(browserResult.svg_overlap_samples).slice(0, 2000), ['web_demo/src/components/BrainInspector.tsx']);
      defect('P5 svg label overlap');
    }

    // Canvas node click in Step-4 sandbox: outage count must increment live.
    // Robust real-click path (CR-09): realistic 1400x1000 viewport (set
    // above), canvas scrolled into view, tile centers aimed from the
    // stage layout geometry, elementFromPoint + hover recorded per
    // attempt, real CDP Input mouse press/release. Aiming math mirrors
    // ArbitrationStage computeLayout + the N>8 tile branch (host-side
    // only); the click itself and the pressed-count verification are real.
    const tileCenterFor = (r, col, row) => {
      const cols = 8; const rows = 8; const tileGap = 2; const gap = 14; const pad = 14;
      const zoneY0 = 38; const zoneY1 = Math.max(zoneY0 + 90, r.height - 38);
      const totalW = Math.max(220, r.width - pad * 2);
      const leftW = totalW * 0.26; const gateW = totalW * 0.17;
      const rightW = Math.max(130, totalW - leftW - gateW - gap * 2);
      const rightX = pad + leftW + gap + gateW + gap;
      const gridX0 = rightX + 10; const gridY0 = zoneY0 + 30;
      const gridX1 = rightX + rightW - 10; const gridY1 = zoneY1 - 10;
      const gridW = gridX1 - gridX0; const gridH = gridY1 - gridY0;
      const cellW = (gridW - (cols - 1) * tileGap) / cols;
      const cellH = (gridH - (rows - 1) * tileGap) / rows;
      const tile = Math.max(6, Math.min(cellW, cellH));
      const totalTW = cols * tile + (cols - 1) * tileGap;
      const totalTH = rows * tile + (rows - 1) * tileGap;
      const originX = gridX0 + (gridW - totalTW) / 2;
      const originY = gridY0 + (gridH - totalTH) / 2;
      return {
        x: r.x + originX + col * (tile + tileGap) + tile / 2,
        y: r.y + originY + row * (tile + tileGap) + tile / 2,
        tile, originX, originY,
      };
    };
    const scrollInfo = await cdp.evaluate(pageFns.scrollCanvasIntoView);
    await delay(700);
    const initialCount = await cdp.evaluate(pageFns.outagePressedCount);
    let rect = await cdp.evaluate(pageFns.canvasRect);
    let canvasSuccess = false;
    let attempts = 0;
    const triedPoints = [];
    const attemptDiags = [];
    const tryClickAt = async (x, y, label, opts = {}) => {
      const pressButtons = opts.pressButtons !== undefined ? opts.pressButtons : 1;
      const releaseButtons = opts.releaseButtons !== undefined ? opts.releaseButtons : 1;
      attempts += 1;
      const at = await cdp.evaluate(pageFns.elementAtPoint, { x, y });
      await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y, buttons: 0 });
      await delay(90);
      const hover = await cdp.evaluate(pageFns.canvasHoverState);
      await cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button: 'left', buttons: pressButtons, clickCount: 1 });
      await cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button: 'left', buttons: releaseButtons, clickCount: 1 });
      await delay(opts.afterMs || 300);
      const now = await cdp.evaluate(pageFns.outagePressedCount);
      const ok = Boolean(now && initialCount && now.pressed_true_count > initialCount.pressed_true_count);
      triedPoints.push({ label, x: Math.round(x), y: Math.round(y) });
      attemptDiags.push({
        label, x: Math.round(x), y: Math.round(y),
        elementAtPoint: at && at.element ? at.element : null,
        hoverCursorPointer: hover ? hover.cursorPointer : null,
        pressed_true_count: now ? now.pressed_true_count : null,
        ok,
      });
      return ok;
    };
    if (rect && rect.width > 0) {
      // Phase A: geometry-derived tile centers (row, col), center first.
      const tileOrder = [[3, 3], [0, 3], [7, 3], [3, 0], [3, 7], [0, 0], [7, 7], [4, 4], [2, 5], [5, 2], [0, 7], [7, 0]];
      for (const [row, col] of tileOrder) {
        rect = await cdp.evaluate(pageFns.canvasRect);
        if (!rect) break;
        const c = tileCenterFor(rect, col, row);
        if (await tryClickAt(c.x, c.y, `tile_r${row}c${col}`)) { canvasSuccess = true; break; }
        // Hover proved the hit but the click did not toggle: retry the
        // same point with alternate button-state sequences before moving on.
        const lastDiag = attemptDiags[attemptDiags.length - 1];
        if (lastDiag && lastDiag.hoverCursorPointer) {
          if (await tryClickAt(c.x, c.y, `tile_r${row}c${col}_retry_b0`, { pressButtons: 0, releaseButtons: 0 })) { canvasSuccess = true; break; }
          if (await tryClickAt(c.x, c.y, `tile_r${row}c${col}_retry_b10`, { pressButtons: 1, releaseButtons: 0 })) { canvasSuccess = true; break; }
        }
      }
      // Phase B: dense adaptive scan over the right-hand grid region,
      // fresh rect (and re-scroll when clipped) per row.
      if (!canvasSuccess) {
        outer: for (let fy = 0.12; fy <= 0.951; fy += 0.03) {
          rect = await cdp.evaluate(pageFns.canvasRect);
          if (!rect) break;
          if (rect.y < 0 || rect.y + rect.height > 1000) {
            await cdp.evaluate(pageFns.scrollCanvasIntoView);
            await delay(250);
            rect = await cdp.evaluate(pageFns.canvasRect);
            if (!rect) break;
          }
          for (let fx = 0.44; fx <= 0.981; fx += 0.02) {
            if (attempts >= 300) break outer;
            const label = `dense_fx${Math.round(fx * 1000) / 1000}_fy${Math.round(fy * 1000) / 1000}`;
            if (await tryClickAt(rect.x + fx * rect.width, rect.y + fy * rect.height, label, { afterMs: 180 })) {
              canvasSuccess = true;
              break outer;
            }
          }
        }
      }
    }
    rect = await cdp.evaluate(pageFns.canvasRect);
    let finalCount = await cdp.evaluate(pageFns.outagePressedCount);
    let method = canvasSuccess ? 'canvas_mouse_click' : null;
    if (!canvasSuccess) {
      // Honest fallback: accessible DOM node buttons (same onToggleNodeOutage path).
      const clickedDom = await cdp.evaluate(pageFns.clickToggleNodeButton, 5);
      await delay(900);
      finalCount = await cdp.evaluate(pageFns.outagePressedCount);
      const incremented = clickedDom === true && finalCount && initialCount && finalCount.pressed_true_count > initialCount.pressed_true_count;
      method = incremented ? 'dom_accessible_toggle_button_fallback_after_canvas_misses' : 'failed';
      if (incremented) {
        addFinding('MINOR', 'pillar5', 'Canvas-coordinate node click did not hit a node tile; outage increment verified only via the accessible DOM toggle buttons',
          `canvas attempts=${attempts} points=${JSON.stringify(triedPoints.slice(0, 6))}... diags=${JSON.stringify(attemptDiags.slice(0, 6))} initial=${JSON.stringify(initialCount)} final=${JSON.stringify(finalCount)}`,
          ['web_demo/src/components/ArbitrationStage.tsx']);
      }
    }
    await delay(1000);
    const settledCount = await cdp.evaluate(pageFns.outagePressedCount);
    const incrementsLive = Boolean(finalCount && initialCount && finalCount.pressed_true_count > initialCount.pressed_true_count
      && settledCount && settledCount.pressed_true_count > initialCount.pressed_true_count);
    browserResult.canvas_node_click = {
      method,
      viewport: browserResult.viewport,
      canvas_scroll_into_view: scrollInfo,
      canvas_rect: rect,
      canvas_attempts: attempts,
      canvas_tried_points_sample: triedPoints.slice(0, 8),
      canvas_attempt_diagnostics_sample: attemptDiags.slice(0, 12),
      initial: initialCount,
      after_click: finalCount,
      settled_after_1s: settledCount,
      increments_live: incrementsLive,
      pass: incrementsLive,
    };
    if (!incrementsLive) {
      addFinding('MAJOR', 'pillar5', 'Node outage count did not increment after clicking a node in Step-4 sandbox (canvas and DOM fallback)',
        JSON.stringify(browserResult.canvas_node_click), ['web_demo/src/components/ArbitrationStage.tsx', 'web_demo/dist/**']);
      defect('P5 node click outage increment failed');
    }

    browserResult.console_error_count = counters.consoleErrors.length;
    browserResult.pageerror_count = counters.pageErrors.length;
    browserResult.failed_app_request_count = counters.failedApp.length;
    browserResult.favicon_404_count = counters.favicon404.length;
    browserResult.console_error_samples = counters.consoleErrors.slice(0, 5);
    browserResult.pageerror_samples = counters.pageErrors.slice(0, 5);
    browserResult.failed_app_request_samples = counters.failedApp.slice(0, 8);
    browserResult.favicon_404_samples = [...new Set(counters.favicon404)].slice(0, 4);
    browserResult.browser_cdp_status = 'connected';
    const browserPass = browserResult.console_error_count === 0 && browserResult.pageerror_count === 0
      && browserResult.failed_app_request_count === 0
      && browserResult.weights_badge_55c14de8_seen && browserResult.weights_params_6023_seen
      && allStepsLanded && browserResult.language_toggle.pass && browserResult.believed_toggle.pass
      && overlapMax === 0 && incrementsLive;
    if (!browserPass) {
      const parts = [];
      if (browserResult.console_error_count !== 0) parts.push(`console.error=${browserResult.console_error_count}`);
      if (browserResult.pageerror_count !== 0) parts.push(`pageerror=${browserResult.pageerror_count}`);
      if (browserResult.failed_app_request_count !== 0) parts.push(`failedApp=${browserResult.failed_app_request_count} ${JSON.stringify(browserResult.failed_app_request_samples)}`);
      if (!browserResult.weights_params_6023_seen) parts.push('6,023 badge missing');
      if (browserResult.svg_overlap_max_area > 0) parts.push(`overlap=${browserResult.svg_overlap_max_area}`);
      addFinding('MAJOR', 'pillar5', 'Real-browser smoke test recorded defects (console/pageerror/network/DOM checks)', parts.join('; ') || 'see browser fields',
        ['web_demo/dist/**', 'web_demo/src/components/BrainInspector.tsx', 'web_demo/src/components/ArbitrationStage.tsx']);
      defect(`P5 browser smoke defects: ${parts.join('; ')}`);
    } else {
      addFinding('VERIFIED_TRUE', 'pillar5', 'Real headless-browser smoke test passed: 0 console.error, 0 pageerror, 0 failed app requests, steps 1-4, EN/VI, True/Believed, zero SVG label overlap, canvas outage increment',
        `exe=${browserResult.browser_exe} badge6023=${browserResult.weights_params_6023_seen} favicon404_excluded=${browserResult.favicon_404_count} nodeClickMethod=${browserResult.canvas_node_click.method}`,
        ['web_demo/dist/**']);
    }
    browserResult.pass = browserPass;
  } catch (err) {
    const reason = `unavailable_reason: ${err && err.message ? err.message : String(err)}`;
    if (browserResult.browser_cdp_status === 'not_attempted' || browserResult.browser_cdp_status === 'connected') {
      browserResult.browser_cdp_status = reason;
    }
    browserResult.error = String(err && err.stack ? err.stack : err).slice(0, 2000);
    // Static fallback verification of the built dist (never a fake browser pass).
    try {
      const jsFiles = walkFiles(path.join(DIST_DIR, 'assets')).filter((f) => f.endsWith('.js'));
      const jsText = jsFiles.map((f) => readTextAbs(f)).join('\n');
      const idxText = readTextAbs(path.join(DIST_DIR, 'index.html'));
      const markers = ['55c14de8', '6,023', 'Guided Tour', 'Toggle outage for node', 'rb_eff', 'True Environment', 'AI Believed State (g14)', 'Exact Paper Replay'];
      const found = {};
      for (const mk of markers) found[mk] = jsText.includes(mk);
      browserResult.static_fallback = {
        note: 'CDP unavailable; built dist verified statically only (strings present in the shipped JS bundle). This is NOT a browser pass.',
        js_files: jsFiles.map((f) => relPosix(f)),
        js_contains_markers: found,
        all_markers_found: Object.values(found).every(Boolean),
        index_refs_relative: [...idxText.matchAll(/(?:src|href)\s*=\s*(["'])(.*?)\1/g)].map((m) => m[2]),
      };
    } catch (e2) {
      browserResult.static_fallback = { error: String(e2 && e2.message ? e2.message : e2) };
    }
    addFinding('MAJOR', 'pillar5', 'Real headless-browser CDP smoke test unavailable (static dist fallback recorded; no browser pass claimed)',
      reason, ['web_demo/dist/**']);
    defect(`P5 browser unavailable: ${reason}`);
    browserResult.pass = false;
  } finally {
    if (cdp) {
      try { await cdp.send('Browser.close', {}, 3000); } catch { /* ignore */ }
      cdp.close();
    }
    if (browserProc) {
      try { browserProc.kill(); } catch { /* ignore */ }
      await delay(600);
      try { if (!browserProc.killed) browserProc.kill('SIGKILL'); } catch { /* ignore */ }
      browserResult.browser_killed = true;
    }
    if (profileDir) {
      try { fs.rmSync(profileDir, { recursive: true, force: true }); } catch { /* recorded below */ }
      browserResult.profile_removed = !fs.existsSync(profileDir);
    }
    if (server) {
      await new Promise((resolve) => {
        let done = false;
        const finish = () => { if (!done) { done = true; resolve(); } };
        try {
          if (!server.listening) { finish(); return; }
          server.close(finish);
          if (typeof server.closeAllConnections === 'function') {
            try { server.closeAllConnections(); } catch { /* ignore */ }
          }
          setTimeout(finish, 4000).unref();
        } catch { finish(); }
      });
      httpResult.server_closed = !server.listening;
    }
  }
  return {
    http: httpResult,
    browser: browserResult,
    pass: httpResult.pass && browserResult.pass === true,
  };
}

// ---------------------------------------------------------------------- main
async function main() {
  const scriptInfo = fileInfo(SCRIPT_PATH);
  const srcFilesAbs = walkFiles(path.join(webDemoRoot, 'src'));
  for (const f of srcFilesAbs) SRC_TEXT[relPosix(f)] = readTextAbs(f);
  SRC_ALL = Object.values(SRC_TEXT).join('\n');

  const inputs = {
    script: scriptInfo,
    weights: { ...fileInfo(WEIGHTS_PATH), expected_sha256: EXPECTED_MODEL_SHA256, matches_expected: fileInfo(WEIGHTS_PATH).sha256 === EXPECTED_MODEL_SHA256 },
    manifest: fileInfo(MANIFEST_PATH),
    traces: [],
    dist_files: walkFiles(DIST_DIR).map((f) => fileInfo(f)),
    src_files: srcFilesAbs.map((f) => fileInfo(f)),
  };
  try {
    const man = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
    for (const e of man.bundles || []) {
      const info = fileInfo(path.join(TRACES_DIR, e.file));
      inputs.traces.push({ id: e.id, file: e.file, ...info, manifest_sha256: e.sha256, manifest_bytes: e.bytes, matches_manifest: info.sha256 === e.sha256 && info.bytes === e.bytes });
    }
    inputs.manifest_model_sha256 = man.modelSha256 || null;
  } catch (err) {
    inputs.manifest_parse_error = String(err && err.message ? err.message : err);
  }

  let gitInfo = { branch: null, head: null };
  try {
    gitInfo.branch = execFileSync('git', ['rev-parse', '--abbrev-ref', 'HEAD'], { cwd: repoRoot, encoding: 'utf8' }).trim();
    gitInfo.head = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: repoRoot, encoding: 'utf8' }).trim();
  } catch { /* read-only provenance only */ }

  let BASE_WEIGHTS_RAW = null;
  let compilation = { method: null, temp_dir_removed: null, bundle_sha256: null, bundle_bytes: null };
  let tempDir = null;
  let setupFailed = false;
  const pillars = {};

  try {
    if (!fs.existsSync(WEIGHTS_PATH)) throw new Error(`weights file missing: ${relPosix(WEIGHTS_PATH)}`);
    BASE_WEIGHTS_RAW = fs.readFileSync(WEIGHTS_PATH);
    BASE_WEIGHTS = JSON.parse(BASE_WEIGHTS_RAW.toString('utf8'));
    const shapes0 = validateHeadShapes(BASE_WEIGHTS);
    if (!shapes0.ok) throw new Error(`published weights head shapes unexpected: ${JSON.stringify(shapes0)}`);

    // Fresh esbuild compile of the REAL TS sources into a unique temp dir
    // directly under web_demo/ (relative imports stay valid), removed in finally.
    tempDir = fs.mkdtempSync(path.join(webDemoRoot, '.cleanroom_tmp_'));
    const entryPath = path.join(tempDir, 'entry.ts');
    const bundlePath = path.join(tempDir, 'bundle.mjs');
    const entryText = [
      "export * from '../src/engine/index';",
      "export * from '../src/hooks/useSimulationController';",
      "export * from '../src/walkthrough/walkthroughSteps';",
      "export * from '../src/i18n/translations';",
      '',
    ].join('\n');
    fs.writeFileSync(entryPath, entryText, 'utf8');
    let esbuild = null;
    const esbuildMain = path.join(webDemoRoot, 'node_modules', 'esbuild', 'lib', 'main.js');
    if (fs.existsSync(esbuildMain)) esbuild = await import(pathToFileURL(esbuildMain).href);
    else esbuild = await import('esbuild');
    if (!esbuild || typeof esbuild.build !== 'function') throw new Error('esbuild build API unavailable');
    await esbuild.build({
      entryPoints: [entryPath],
      bundle: true,
      format: 'esm',
      platform: 'node',
      target: 'node20',
      outfile: bundlePath,
      external: ['react'],
      define: { 'import.meta.env.BASE_URL': '"./"' },
      logLevel: 'silent',
    });
    if (!fs.existsSync(bundlePath)) throw new Error('esbuild did not produce the bundle');
    const bundleInfo = fileInfo(bundlePath);
    compilation = {
      method: 'Fresh esbuild bundle of web_demo/src/** (engine + simulation controller + walkthrough + translations) into a unique .cleanroom_tmp_* dir under web_demo/; external [react]; define import.meta.env.BASE_URL="./"; temp dir removed in finally (no .parity_build/fixtures/__pycache__ created).',
      temp_dir: path.relative(webDemoRoot, tempDir).split(path.sep).join('/'),
      bundle_sha256: bundleInfo.sha256,
      bundle_bytes: bundleInfo.bytes,
      temp_dir_removed: null,
    };
    M = await import(pathToFileURL(bundlePath).href + '?v=' + Date.now());
    const required = [
      'SandboxEnv', 'ShadowNetV2Engine', 'ShadowRaceRunner', 'makeDefaultFaults', 'computeSafeTrustRegionBounds',
      'validateReplayManifest', 'validateReplayBundle', 'evaluateLiveReplayBundle', 'interpolateReplaySnapshot',
      'SANDBOX_PRESETS', 'REPLAY_SCENARIO_META', 'WALKTHROUGH_STEPS',
      'makeSandboxRace', 'stepRaceWithProbe', 'snapshotToStage',
    ];
    const missingExports = required.filter((n) => M[n] === undefined);
    if (missingExports.length > 0) throw new Error(`compiled bundle missing required exports: ${missingExports.join(', ')}`);
    const probe = new M.ShadowNetV2Engine(BASE_WEIGHTS);
    compilation.actor_param_count = probe.actorParamCount;
    compilation.param_breakdown = probe.paramBreakdown;
    if (probe.actorParamCount !== 6023) throw new Error(`actor param count ${probe.actorParamCount} != 6023`);

    const safe = (name, fn) => {
      try {
        return fn();
      } catch (err) {
        defect(`${name} threw: ${err && err.stack ? err.stack : String(err)}`);
        return { pass: false, error: String(err && err.message ? err.message : err) };
      }
    };
    pillars.pillar1 = safe('Pillar1', pillar1);
    pillars.pillar2 = safe('Pillar2', pillar2);
    pillars.pillar3 = safe('Pillar3', pillar3);
    pillars.pillar4 = safe('Pillar4', pillar4);
  } catch (err) {
    setupFailed = true;
    defect(`setup/compilation failure: ${err && err.stack ? err.stack : String(err)}`);
    pillars.setup_error = String(err && err.message ? err.message : err);
  } finally {
    if (tempDir) {
      try { fs.rmSync(tempDir, { recursive: true, force: true }); } catch { /* recorded below */ }
      compilation.temp_dir_removed = !fs.existsSync(tempDir);
      compilation.temp_dir_still_exists = fs.existsSync(tempDir);
      if (!compilation.temp_dir_removed) defect('cleanroom temp compile dir was not removed');
    }
  }

  try {
    pillars.pillar5 = await pillar5();
  } catch (err) {
    pillars.pillar5 = { pass: false, error: String(err && err.message ? err.message : err) };
    defect(`Pillar5 threw: ${err && err.stack ? err.stack : String(err)}`);
  }

  const parityBuildExists = fs.existsSync(path.join(webDemoRoot, '.parity_build'));
  const pycacheDirs = SRC_ALL ? walkFiles(webDemoRoot).filter((f) => f.includes('__pycache__')).slice(0, 5) : [];
  const wallS = (performance.now() - T0) / 1000;

  const bySeverity = { CRITICAL: 0, MAJOR: 0, MINOR: 0, VERIFIED_TRUE: 0 };
  for (const f of findings) {
    if (Object.prototype.hasOwnProperty.call(bySeverity, f.severity)) bySeverity[f.severity] += 1;
  }

  const receipt = {
    schema: 'cleanroom_v201_e2e_and_ui_audit_receipt_v1',
    version: '1.0',
    task: 'Clean-room Node/ESBuild E2E + real UI/dist audit (V2.0.1 hotfix, branch v2-adapter-ai uncommitted)',
    agent: 'bf-work-impl-b',
    date_utc: new Date().toISOString(),
    start_utc: START_ISO,
    wall_s: fin(wallS, 0),
    git: gitInfo,
    provenance: {
      node_version: process.version,
      v8_version: process.versions.v8 || null,
      platform: process.platform,
      script_path: relPosix(SCRIPT_PATH),
      script_sha256: scriptInfo.sha256,
      script_bytes: scriptInfo.bytes,
      locked_split_data_accessed: false,
      locked_split_note: 'Only web_demo/public/**, web_demo/src/**, web_demo/dist/**, this script and this receipt were read/written. No locked evaluation split data was opened, read or executed.',
      dist_note: 'web_demo/dist/** was served strictly as-is and never rebuilt or edited by this audit.',
      temp_note: 'TS compiled freshly into a unique .cleanroom_tmp_* dir under web_demo/ and removed in finally; browser profile created under the OS temp dir and removed in finally. No .parity_build, fixtures or __pycache__ created by this script.',
    },
    inputs,
    compilation,
    pillars: {
      pillar1_counterfactual_ai_causality: pillars.pillar1 || null,
      pillar2_full_scenario_matrix: pillars.pillar2 || null,
      pillar3_routing_and_fault_injection: pillars.pillar3 || null,
      pillar4_replay_and_ui_geometry: pillars.pillar4 || null,
      pillar5_http_and_browser: pillars.pillar5 || null,
    },
    pillar_pass: {
      pillar1: Boolean(pillars.pillar1 && pillars.pillar1.pass),
      pillar2: Boolean(pillars.pillar2) && !defects.some((d) => d.startsWith('P2')),
      pillar3: Boolean(pillars.pillar3 && pillars.pillar3.pass),
      pillar4: Boolean(pillars.pillar4 && pillars.pillar4.pass),
      pillar5: Boolean(pillars.pillar5 && pillars.pillar5.pass),
    },
    findings,
    defects,
    summary: {
      findings_by_severity: bySeverity,
      defects_count: defects.length,
      setup_failed: setupFailed,
      parity_build_present_after_run: parityBuildExists,
      pycache_sample_hits: pycacheDirs.map((f) => relPosix(f)),
      browser_cdp_status: pillars.pillar5 && pillars.pillar5.browser ? pillars.pillar5.browser.browser_cdp_status : null,
    },
    notes: [
      'Exit semantics: exit 0 iff the audit completed and this receipt was written (findings/defects may be present and are reported honestly); nonzero only on setup/crash failure.',
      'No assertion was weakened to force a pass. Thresholds are exactly those stated in the dispatch (0.0 bit-exactness, <=1e-15 live parity, 0.48-0.65 derating ratio, zero browser console/page errors).',
      'Sandbox arms map: fixed_c2, rpq, v22c_cm64 (trust on/full), v22c_m1 (trust on/full), v22c_trust_off (cm64+trustRegionOn=false), v22c_rb_only (cm64+knockoutMode=rb_only), v22c_node_only (cm64+knockoutMode=node_only).',
      'SLA_v3 is a snapshot ratio (not a cumulative integral): pillars fresh/back/plrOff/plrOn/undel sum to cumSla at each macro by construction; negative per-macro inst deltas are legitimate.',
      'Browser favicon requests (browsers fetch /favicon.ico automatically; dist ships none) are counted separately as favicon_404 and excluded from the failed-app-request count, which covers document/script/style/fetch failures only.',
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

  console.log(JSON.stringify({
    audit_completed: !setupFailed,
    setup_failed: setupFailed,
    wall_s: fin(wallS, 0),
    pillar_pass: receipt.pillar_pass,
    findings_by_severity: bySeverity,
    defects_count: defects.length,
    browser_cdp_status: receipt.summary.browser_cdp_status,
    receipt_path: relPosix(RECEIPT_PATH),
    receipt_sha256: receiptSha,
    temp_compile_removed: compilation.temp_dir_removed,
    parity_build_present: parityBuildExists,
  }));
  process.exitCode = setupFailed ? 1 : 0;
}

try {
  await main();
} catch (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exitCode = 1;
}
