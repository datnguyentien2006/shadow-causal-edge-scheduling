#!/usr/bin/env node
// verify_phase5_deploy_readiness.mjs — Phase-5 WebDemo GitHub Pages deploy
// readiness verifier (zero external dependencies; Node built-ins only).
//
// Checks:
//   workflow: structural audit of .github/workflows/deploy-web-demo.yml
//     (triggers, least-privilege permissions, concurrency, Node 22 / npm ci /
//     typecheck / build, model+trace integrity gate, Pages deploy jobs).
//   http_subpath: real loopback HTTP server mounted only under
//     /shadow-causal-edge-scheduling/ serving web_demo/dist; index, every
//     relative asset ref, the model, the manifest and all 4 trace bundles
//     must return byte-identical bodies; outside-prefix and traversal
//     requests must return 404. The server is always closed in `finally`.
//   dist_audit: asset sizes/hashes, Phase-4 JS/CSS budgets (gzip level 9),
//     relative refs, built-JS root-absolute URL scan, CDN host scan.
//   readme: root README live URL + surgical additions-only diff, and
//     web_demo/README.md (live URL, all 5 verifier scripts, npm ci/build).
//   git_hygiene: tracked diff only under web_demo/ (no README exception),
//     zero staged changes in pre-commit mode, check-ignore rules, no tracked
//     dist/node_modules, outside-web_demo untracked baseline (154 excluding
//     the new workflow), inside-web_demo untracked restricted to allowed
//     clean-room/audit artifacts, tag peels, V1 freeze guard 11/11, frozen-12
//     hashes (sandboxEnv.ts tracked separately as authorized_sandbox_v202),
//     temp-artifact absence (.parity_build, fixtures, __pycache__), and the
//     cross-platform git-blob gate (web_demo/.gitattributes -text rules,
//     check-attr unset, disk/index/HEAD model+manifest+trace blob integrity
//     with mode-aware pre-stage handling).
//
// Writes web_demo/reports/phase5_verification_receipt.json and prints a
// concise JSON summary to stdout. Exit 0 iff overall_pass (zero defects).
// Creates no temp files; the only output written is the receipt itself.

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import http from 'node:http';
import zlib from 'node:zlib';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const T0 = performance.now();
const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const webDemoRoot = path.resolve(scriptDir, '..');
const repoRoot = path.resolve(webDemoRoot, '..');

const RECEIPT_PATH = path.join(webDemoRoot, 'reports', 'phase5_verification_receipt.json');
const WORKFLOW_PATH = path.join(repoRoot, '.github', 'workflows', 'deploy-web-demo.yml');
const DIST_DIR = path.join(webDemoRoot, 'dist');
const DIST_INDEX = path.join(DIST_DIR, 'index.html');
const DIST_ASSETS_DIR = path.join(DIST_DIR, 'assets');
const DIST_MODEL = path.join(DIST_DIR, 'models', 'v22c_pilot_best.json');
const PUBLIC_MODEL = path.join(webDemoRoot, 'public', 'models', 'v22c_pilot_best.json');
const PUBLIC_TRACES_DIR = path.join(webDemoRoot, 'public', 'traces');
const DIST_TRACES_DIR = path.join(DIST_DIR, 'traces');
const PHASE5_AUDIT_PATH = path.join(webDemoRoot, 'reports', 'phase5_w1_deploy_audit.json');
const PHASE4_AUDIT_PATH = path.join(webDemoRoot, 'reports', 'phase4_w1_ux_audit.json');
const V1_GUARD_PATH = path.join(repoRoot, 'v2', 'v1_freeze_guard.json');

const LIVE_URL = 'https://datnguyentien2006.github.io/shadow-causal-edge-scheduling/';
const PREFIX = '/shadow-causal-edge-scheduling/';
const EXPECTED_MODEL_SHA256 =
  '55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a';
const EXPECTED_MODEL_BYTES = 164059;
const EXPECTED_MANIFEST_SHA256 =
  'c58764bb669e4f166f12ec8739a4a4bfee3799098bb674a87b1cab794fe3f9a3';
const TRACE_BUNDLES = [
  'replay_01_condA_outage_rescue.json',
  'replay_02_condB_safe_trust_region.json',
  'replay_03_condB_cadence_m64_vs_m1.json',
  'replay_04_moduleD_4phase_shift.json',
];
const TRACE_FILES_WITH_MANIFEST = ['manifest.json', ...TRACE_BUNDLES];
const VERIFIER_SCRIPTS = [
  'verify_ts_parity.py',
  'verify_phase2_replay_and_sandbox.mjs',
  'verify_phase3_ui_controller.mjs',
  'verify_phase4_walkthrough_i18n.mjs',
  'verify_phase5_deploy_readiness.mjs',
];
const CDN_HOSTS = [
  'unpkg.com',
  'cdn.jsdelivr.net',
  'cdnjs.cloudflare.com',
  'fonts.googleapis.com',
  'fonts.gstatic.com',
  'esm.sh',
  'skypack.dev',
];
const JS_RAW_BUDGET = 512000;
const JS_GZIP_BUDGET = 163840;
const CSS_RAW_BUDGET = 61440;
const CSS_GZIP_BUDGET = 15360;
const EXPECTED_TAG_LOCK_COMMIT = '71f848495b888662249ee1f68dda9c9e132b46a2';
const EXPECTED_TAG_RELEASE_COMMIT = '83c42534e7eb3c2ecabb29e167bed02bc1dca683';
const OUTSIDE_BASELINE_COUNT = 154;
const WORKFLOW_REPO_REL = '.github/workflows/deploy-web-demo.yml';
// Truly-frozen 12 (abbd1dc snapshot, repo-relative). sandboxEnv.ts is the
// 13th historical entry: the authorized V2.0.2 fluid engine, tracked
// separately as authorized_sandbox_v202 and never gated on its old hash.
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
const WEB_DEMO_GITATTRIBUTES_REL = 'web_demo/.gitattributes';
const GITATTRIBUTES_MODEL_RULE = 'public/models/*.json -text';
const GITATTRIBUTES_TRACES_RULE = 'public/traces/*.json -text';
// Inside-web_demo untracked accounting: only these clean-room/audit artifact
// families (plus the new .gitattributes, the two V2.1 new source files, and
// their V2.1/V2.2 dedicated verifier/receipt families) may be untracked under web_demo/.
// Anything else is a leak; forbidden build/temp paths are defects regardless.
function isAllowedInsideUntracked(p) {
  return (
    p === WEB_DEMO_GITATTRIBUTES_REL ||
    p === 'web_demo/src/engine/stochasticLab.ts' ||
    p === 'web_demo/src/components/StochasticLabPanel.tsx' ||
    p.startsWith('web_demo/reports/audit_') ||
    p.startsWith('web_demo/reports/cleanroom_') ||
    p.startsWith('web_demo/reports/hotfix_') ||
    p.startsWith('web_demo/reports/v202_') ||
    p.startsWith('web_demo/reports/v21_') ||
    p.startsWith('web_demo/reports/v22_') ||
    p.startsWith('web_demo/tests/audit_') ||
    p.startsWith('web_demo/tests/cleanroom_') ||
    p.startsWith('web_demo/tests/verify_v21_') ||
    p.startsWith('web_demo/tests/verify_v22_')
  );
}

// ---------------------------------------------------------------- helpers

function sha256Hex(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function toRepoPosix(fullPath) {
  return path.relative(repoRoot, fullPath).split(path.sep).join('/');
}

function isFile(fullPath) {
  try {
    return fs.statSync(fullPath).isFile();
  } catch {
    return false;
  }
}

function readTextAbs(fullPath) {
  try {
    return fs.readFileSync(fullPath, 'utf8');
  } catch {
    return '';
  }
}

function fileInfoRepo(relPosix) {
  const full = path.join(repoRoot, ...relPosix.split('/'));
  if (!isFile(full)) {
    return { path: relPosix, sha256: null, bytes: null, missing: true };
  }
  try {
    const buf = fs.readFileSync(full);
    return { path: relPosix, sha256: sha256Hex(buf), bytes: buf.length, missing: false };
  } catch {
    return { path: relPosix, sha256: null, bytes: null, missing: true };
  }
}

function walkFiles(dirAbs, out = []) {
  let entries;
  try {
    entries = fs.readdirSync(dirAbs, { withFileTypes: true });
  } catch {
    return out;
  }
  for (const ent of entries) {
    const full = path.join(dirAbs, ent.name);
    if (ent.isDirectory()) walkFiles(full, out);
    else if (ent.isFile()) out.push(full);
  }
  return out;
}

function splitLines(text) {
  if (!text) return [];
  return text.split(/\r?\n/).filter((line) => line.length > 0);
}

function countOccurrences(text, needle) {
  if (!text || !needle) return 0;
  return text.split(needle).length - 1;
}

function gitRun(args) {
  const res = spawnSync('git', args, {
    cwd: repoRoot,
    encoding: 'utf8',
    shell: false,
    maxBuffer: 16 * 1024 * 1024,
  });
  return {
    status: typeof res.status === 'number' ? res.status : -1,
    stdout: res.stdout ? String(res.stdout) : '',
    stderr: res.stderr ? String(res.stderr) : '',
    error: res.error ? String(res.error.message || res.error) : null,
  };
}

// Binary-safe git invocation for blob bytes (CRLF/LF must not be mangled
// by text decoding): returns the raw stdout Buffer for sha256/byte checks.
function gitRunBuffer(args) {
  const res = spawnSync('git', args, {
    cwd: repoRoot,
    shell: false,
    maxBuffer: 16 * 1024 * 1024,
  });
  return {
    status: typeof res.status === 'number' ? res.status : -1,
    stdout: res.stdout ? Buffer.from(res.stdout) : Buffer.alloc(0),
    stderr: res.stderr ? String(res.stderr) : '',
    error: res.error ? String(res.error.message || res.error) : null,
  };
}

function blobInfo(spec) {
  const res = gitRunBuffer(['cat-file', '-p', spec]);
  if (res.status !== 0) {
    return { spec, present: false, status: res.status, sha256: null, bytes: null };
  }
  return {
    spec,
    present: true,
    status: res.status,
    sha256: sha256Hex(res.stdout),
    bytes: res.stdout.length,
  };
}

function checkIgnore(relPosix) {
  const res = gitRun(['check-ignore', '-v', '--', relPosix]);
  return {
    path: relPosix,
    ignored: res.status === 0,
    status: res.status,
    rule: res.stdout.trim() || null,
  };
}

function parseAssetRefs(indexText) {
  const refs = [];
  const scriptRe = /<script\b[^>]*?\bsrc\s*=\s*(["'])(.*?)\1[^>]*>/gi;
  const linkRe = /<link\b[^>]*?\bhref\s*=\s*(["'])(.*?)\1[^>]*>/gi;
  let m = null;
  while ((m = scriptRe.exec(indexText)) !== null) {
    refs.push({ ref: m[2], kind: 'script' });
  }
  while ((m = linkRe.exec(indexText)) !== null) {
    refs.push({ ref: m[2], kind: 'link' });
  }
  for (const entry of refs) {
    const ref = entry.ref;
    if (ref.startsWith('./')) entry.classification = 'relative_dot_slash';
    else if (ref.startsWith('/')) entry.classification = 'root_absolute';
    else if (/^https?:\/\//i.test(ref)) entry.classification = 'external';
    else if (ref.startsWith('../')) entry.classification = 'parent_relative';
    else entry.classification = 'other_relative';
    entry.clean_ref = ref.split(/[?#]/)[0].replace(/^\.\//, '');
  }
  return refs;
}

function contentTypeFor(filePath) {
  const ext = path.extname(filePath).toLowerCase();
  switch (ext) {
    case '.html':
      return 'text/html; charset=utf-8';
    case '.js':
      return 'text/javascript; charset=utf-8';
    case '.css':
      return 'text/css; charset=utf-8';
    case '.json':
      return 'application/json; charset=utf-8';
    default:
      return 'application/octet-stream';
  }
}

function extractIndentedBlock(text, key) {
  const lines = text.split(/\r?\n/);
  for (let i = 0; i < lines.length; i += 1) {
    const trimmed = lines[i].trimStart();
    if (trimmed.startsWith(`${key}:`)) {
      const indent = lines[i].length - trimmed.length;
      const block = [lines[i]];
      for (let j = i + 1; j < lines.length; j += 1) {
        const line = lines[j];
        if (line.trim() === '') {
          block.push(line);
          continue;
        }
        const lineIndent = line.length - line.trimStart().length;
        if (lineIndent <= indent) break;
        block.push(line);
      }
      return block.join('\n');
    }
  }
  return '';
}

// ------------------------------------------------------------- workflow

function auditWorkflow(defects) {
  const result = {
    path: WORKFLOW_REPO_REL,
    exists: false,
    non_empty: false,
    bytes: null,
    sha256: null,
    has_tab_characters: false,
    no_tabs: false,
    name_line: null,
    name_exact_phrase_present: false,
    name_required_tokens_present: false,
    name_pass: false,
    push_present: false,
    branches_present: false,
    branch_target_present: false,
    paths_contains_web_demo: false,
    paths_contains_workflow: false,
    workflow_dispatch_present: false,
    contents_read: false,
    pages_write: false,
    id_token_write: false,
    concurrency_group_pages: false,
    cancel_in_progress_false: false,
    checkout_v4: false,
    setup_node_v4: false,
    node_version_22: false,
    cache_npm: false,
    cache_dependency_path_package_lock: false,
    working_directory_web_demo: false,
    npm_ci: false,
    npm_run_typecheck: false,
    npm_run_build: false,
    integrity_model_sha_present: false,
    integrity_exact_dist_model_path_present: false,
    integrity_dist_model_mention: false,
    integrity_trace_files_present: {},
    integrity_manifest_present: false,
    integrity_gate_pass: false,
    configure_pages_v5: false,
    upload_pages_artifact_v3: false,
    upload_path_web_demo_dist: false,
    deploy_needs_build: false,
    environment_github_pages: false,
    page_url_deployment_output: false,
    deploy_pages_v4: false,
    deployment_step_id: false,
    write_scopes: [],
    unknown_write_scopes: [],
    has_write_all: false,
    contents_write: false,
    hardcoded_secret_kinds: [],
    least_privilege_pass: false,
    missing_tokens: [],
    pass: false,
  };

  if (!isFile(WORKFLOW_PATH)) {
    defects.push(`workflow: ${WORKFLOW_REPO_REL} missing`);
    result.missing_tokens.push('workflow file exists');
    return result;
  }

  let buf;
  try {
    buf = fs.readFileSync(WORKFLOW_PATH);
  } catch (err) {
    defects.push(`workflow: cannot read workflow file: ${err.message}`);
    result.missing_tokens.push('workflow file readable');
    return result;
  }
  result.exists = true;
  result.bytes = buf.length;
  result.sha256 = sha256Hex(buf);
  result.non_empty = buf.length > 0;

  const rawText = buf.toString('utf8');
  result.has_tab_characters = rawText.includes('\t');
  result.no_tabs = !result.has_tab_characters;
  // Strip whole-line comments so commented examples cannot satisfy tokens.
  const text = rawText
    .split(/\r?\n/)
    .filter((line) => !line.trimStart().startsWith('#'))
    .join('\n');

  const missing = [];
  const need = (ok, label) => {
    if (!ok) {
      missing.push(label);
      defects.push(`workflow: ${label} missing/failed`);
    }
    return Boolean(ok);
  };

  need(result.non_empty, 'workflow non-empty');
  need(result.no_tabs, 'no tab characters');

  const nameMatch = text.match(/^name:\s*(.+?)\s*$/m);
  result.name_line = nameMatch ? nameMatch[1].replace(/^['"]|['"]$/g, '') : null;
  const nameLower = (result.name_line || '').toLowerCase();
  result.name_exact_phrase_present = (result.name_line || '').includes(
    'Deploy Shadow-Causal V2 Interactive Web Demo',
  );
  result.name_required_tokens_present =
    nameLower.includes('deploy') &&
    nameLower.includes('shadow-causal') &&
    nameLower.includes('v2') &&
    nameLower.includes('web demo');
  result.name_pass = result.name_exact_phrase_present || result.name_required_tokens_present;
  need(result.name_pass, 'name: Deploy Shadow-Causal V2 Interactive Web Demo');

  const pushBlock = extractIndentedBlock(text, 'push');
  result.push_present = pushBlock.length > 0 && /(^|\s)push\s*:/.test(pushBlock);
  result.branches_present = /branches\s*:/.test(pushBlock);
  result.branch_target_present = pushBlock.includes('v2-adapter-ai');
  need(result.push_present, 'push trigger');
  need(result.branches_present, 'push branches');
  need(result.branch_target_present, 'push branch v2-adapter-ai');
  result.paths_contains_web_demo = pushBlock.includes('web_demo/**');
  result.paths_contains_workflow = pushBlock.includes(WORKFLOW_REPO_REL);
  need(result.paths_contains_web_demo, 'push paths web_demo/**');
  need(result.paths_contains_workflow, `push paths ${WORKFLOW_REPO_REL}`);
  result.workflow_dispatch_present = /(^|\s)workflow_dispatch\s*:/.test(text);
  need(result.workflow_dispatch_present, 'workflow_dispatch');

  result.contents_read = /contents\s*:\s*read\b/.test(text);
  result.pages_write = /pages\s*:\s*write\b/.test(text);
  result.id_token_write = /id-token\s*:\s*write\b/.test(text);
  need(result.contents_read, 'permissions contents: read');
  need(result.pages_write, 'permissions pages: write');
  need(result.id_token_write, 'permissions id-token: write');

  const concurrencyBlock = extractIndentedBlock(text, 'concurrency');
  const concurrencyText = concurrencyBlock.length > 0 ? concurrencyBlock : text;
  result.concurrency_group_pages = /group\s*:\s*['"]?pages['"]?/.test(concurrencyText);
  result.cancel_in_progress_false = /cancel-in-progress\s*:\s*false\b/.test(concurrencyText);
  need(result.concurrency_group_pages, 'concurrency group: pages');
  need(result.cancel_in_progress_false, 'concurrency cancel-in-progress: false');

  result.checkout_v4 = text.includes('actions/checkout@v4');
  result.setup_node_v4 = text.includes('actions/setup-node@v4');
  result.node_version_22 = /node-version\s*:\s*['"]?22(?:\.\d+)*['"]?(?=[\s\r\n]|$)/.test(text);
  result.cache_npm = /cache\s*:\s*['"]?npm['"]?(?=[\s\r\n]|$)/.test(text);
  result.cache_dependency_path_package_lock =
    /cache-dependency-path\s*:/.test(text) && text.includes('web_demo/package-lock.json');
  need(result.checkout_v4, 'actions/checkout@v4');
  need(result.setup_node_v4, 'actions/setup-node@v4');
  need(result.node_version_22, "setup-node node-version: '22'");
  need(result.cache_npm, "setup-node cache: 'npm'");
  need(
    result.cache_dependency_path_package_lock,
    'setup-node cache-dependency-path web_demo/package-lock.json',
  );

  result.working_directory_web_demo =
    /working-directory\s*:\s*['"]?(?:\.\/)?web_demo['"]?/.test(text);
  result.npm_ci = /\bnpm\s+ci\b/.test(text);
  result.npm_run_typecheck = /\bnpm\s+run\s+typecheck\b/.test(text);
  result.npm_run_build = /\bnpm\s+run\s+build\b/.test(text);
  need(result.working_directory_web_demo, 'working-directory: web_demo');
  need(result.npm_ci, 'npm ci');
  need(result.npm_run_typecheck, 'npm run typecheck');
  need(result.npm_run_build, 'npm run build');

  result.integrity_model_sha_present = text.includes(EXPECTED_MODEL_SHA256);
  result.integrity_exact_dist_model_path_present = text.includes(
    'dist/models/v22c_pilot_best.json',
  );
  result.integrity_dist_model_mention =
    result.integrity_exact_dist_model_path_present ||
    (/dist\//.test(text) && text.includes('v22c_pilot_best'));
  for (const file of TRACE_BUNDLES) {
    // Accept explicit basenames, and loop constructions that list the trace
    // stem (id) together with a dist/traces path or a .json suffix.
    const stem = file.replace(/\.json$/, '');
    result.integrity_trace_files_present[file] =
      text.includes(file) ||
      (text.includes(stem) &&
        (text.includes('dist/traces') || text.includes('traces/') || text.includes('.json')));
  }
  result.integrity_manifest_present =
    text.includes('manifest.json') ||
    (text.includes('manifest') && (text.includes('dist/traces') || text.includes('traces/')));
  const allTracesPresent = TRACE_BUNDLES.every((f) => result.integrity_trace_files_present[f]);
  need(result.integrity_model_sha_present, 'integrity gate exact model SHA256');
  need(result.integrity_dist_model_mention, 'integrity gate dist model file mention');
  need(allTracesPresent, 'integrity gate all 4 trace files');
  need(result.integrity_manifest_present, 'integrity gate manifest.json');
  result.integrity_gate_pass =
    result.integrity_model_sha_present &&
    result.integrity_dist_model_mention &&
    allTracesPresent &&
    result.integrity_manifest_present;

  result.configure_pages_v5 = text.includes('actions/configure-pages@v5');
  result.upload_pages_artifact_v3 = text.includes('actions/upload-pages-artifact@v3');
  result.upload_path_web_demo_dist =
    /path\s*:\s*['"]?(?:\.\/)?web_demo\/dist\/?['"]?(?:\s|$)/m.test(text);
  result.deploy_needs_build = /needs\s*:\s*(?:\[|-)?\s*build\b/.test(text);
  result.environment_github_pages =
    /environment\s*:\s*['"]?github-pages/.test(text) ||
    /environment\s*:\s*\r?\n\s+name\s*:\s*['"]?github-pages/.test(text);
  result.page_url_deployment_output = text.includes('steps.deployment.outputs.page_url');
  result.deploy_pages_v4 = text.includes('actions/deploy-pages@v4');
  result.deployment_step_id = /id\s*:\s*deployment\b/.test(text);
  need(result.configure_pages_v5, 'actions/configure-pages@v5');
  need(result.upload_pages_artifact_v3, 'actions/upload-pages-artifact@v3');
  need(result.upload_path_web_demo_dist, 'upload-pages-artifact path web_demo/dist');
  need(result.deploy_needs_build, 'deploy job needs: build');
  need(result.environment_github_pages, 'environment name github-pages');
  need(result.page_url_deployment_output, 'url steps.deployment.outputs.page_url');
  need(result.deploy_pages_v4, 'actions/deploy-pages@v4');
  need(result.deployment_step_id, 'deploy step id: deployment');

  const scopeRe = /^\s*([a-z][a-z-]*)\s*:\s*write\b/gm;
  const scopes = new Set();
  let sm = null;
  while ((sm = scopeRe.exec(text)) !== null) scopes.add(sm[1].toLowerCase());
  result.write_scopes = [...scopes].sort();
  const allowedWriteScopes = new Set(['pages', 'id-token']);
  result.unknown_write_scopes = result.write_scopes.filter((s) => !allowedWriteScopes.has(s));
  result.has_write_all = text.includes('write-all');
  result.contents_write = /contents\s*:\s*write\b/.test(text);

  const secretPatterns = [
    ['github_token_literal', /ghp_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}/],
    ['private_key_header', /BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY/],
    ['password_literal', /\bpassword\s*:\s*['"][^'"]+['"]/i],
    ['token_literal', /(?:^|\s)token\s*:\s*['"][A-Za-z0-9_\-]{8,}['"]/m],
    ['secret_literal', /\bsecret(?:_key)?\s*:\s*['"][^'"]+['"]/i],
  ];
  for (const [kind, re] of secretPatterns) {
    if (re.test(text)) result.hardcoded_secret_kinds.push(kind);
  }

  result.least_privilege_pass =
    result.contents_read &&
    result.pages_write &&
    result.id_token_write &&
    !result.has_write_all &&
    !result.contents_write &&
    result.unknown_write_scopes.length === 0 &&
    result.hardcoded_secret_kinds.length === 0;
  need(
    result.least_privilege_pass,
    'least-privilege permissions (no write-all, no contents: write, no unknown write scopes, no hardcoded secrets/tokens)',
  );

  result.missing_tokens = missing;
  result.pass = missing.length === 0;
  return result;
}

// ------------------------------------------------------------ dist audit

function auditDist(defects) {
  const result = {
    index_exists: false,
    index: { path: 'web_demo/dist/index.html', sha256: null, bytes: null },
    assets: [],
    referenced_assets: [],
    relative_refs: 0,
    root_absolute_refs: 0,
    external_refs: 0,
    other_refs: 0,
    root_absolute_js_css_refs: 0,
    js_files: 0,
    css_files: 0,
    js_raw_bytes: 0,
    js_gzip_bytes: 0,
    css_raw_bytes: 0,
    css_gzip_bytes: 0,
    js_budget_pass: false,
    css_budget_pass: false,
    budgets: {
      js_raw_limit: JS_RAW_BUDGET,
      js_gzip_limit: JS_GZIP_BUDGET,
      css_raw_limit: CSS_RAW_BUDGET,
      css_gzip_limit: CSS_GZIP_BUDGET,
    },
    js_root_absolute_fetch_url_count: 0,
    js_quoted_root_models_traces_count: 0,
    js_contains_relative_model: false,
    js_contains_relative_manifest: false,
    external_cdn_counts: {},
    external_cdn_total: 0,
    source_index_external_cdn_counts: {},
    source_index_external_cdn_total: 0,
    model: { bytes: null, sha256: null, matches_expected: false, matches_public: false },
    traces: [],
    pass: false,
  };
  for (const host of CDN_HOSTS) result.external_cdn_counts[host] = 0;
  for (const host of CDN_HOSTS) result.source_index_external_cdn_counts[host] = 0;

  if (!isFile(DIST_INDEX)) {
    defects.push('dist_audit: web_demo/dist/index.html missing (build first)');
    return { audit: result, refs: [] };
  }
  result.index_exists = true;
  const indexBuf = fs.readFileSync(DIST_INDEX);
  result.index = {
    path: 'web_demo/dist/index.html',
    sha256: sha256Hex(indexBuf),
    bytes: indexBuf.length,
  };
  const indexText = indexBuf.toString('utf8');

  const refs = parseAssetRefs(indexText);
  result.referenced_assets = refs.map((r) => ({ ...r }));
  result.relative_refs = refs.filter((r) => r.classification === 'relative_dot_slash').length;
  result.root_absolute_refs = refs.filter((r) => r.classification === 'root_absolute').length;
  result.external_refs = refs.filter((r) => r.classification === 'external').length;
  result.other_refs = refs.filter(
    (r) => r.classification === 'parent_relative' || r.classification === 'other_relative',
  ).length;
  result.root_absolute_js_css_refs = (
    indexText.match(
      /<(?:script|link)\b[^>]*(?:src|href)\s*=\s*["']\/[^"']*\.(?:js|css)(?:[?#][^"']*)?["']/gi,
    ) || []
  ).length;

  if (refs.length === 0) {
    defects.push('dist_audit: no script/link asset refs parsed from dist/index.html');
  }
  for (const r of refs) {
    if (r.classification !== 'relative_dot_slash') {
      defects.push(`dist_audit: asset ref is not strictly ./ relative (${r.ref})`);
    }
  }
  if (result.root_absolute_js_css_refs !== 0) {
    defects.push(
      `dist_audit: ${result.root_absolute_js_css_refs} root-absolute .js/.css refs in dist/index.html`,
    );
  }

  const assetFiles = walkFiles(DIST_ASSETS_DIR).sort();
  const jsTexts = [];
  for (const full of assetFiles) {
    const rel = toRepoPosix(full);
    const buf = fs.readFileSync(full);
    const ext = path.extname(full).toLowerCase();
    const kind = ext === '.js' ? 'js' : ext === '.css' ? 'css' : 'other';
    const gzipBytes = kind === 'js' || kind === 'css'
      ? zlib.gzipSync(buf, { level: 9 }).length
      : null;
    result.assets.push({
      path: rel,
      kind,
      bytes: buf.length,
      sha256: sha256Hex(buf),
      gzip9_bytes: gzipBytes,
    });
    if (kind === 'js') {
      result.js_files += 1;
      result.js_raw_bytes += buf.length;
      result.js_gzip_bytes += gzipBytes;
      jsTexts.push(buf.toString('utf8'));
    } else if (kind === 'css') {
      result.css_files += 1;
      result.css_raw_bytes += buf.length;
      result.css_gzip_bytes += gzipBytes;
    }
  }

  for (const r of refs) {
    if (r.classification !== 'relative_dot_slash') continue;
    const full = path.join(DIST_DIR, ...r.clean_ref.split('/'));
    if (!isFile(full)) {
      defects.push(`dist_audit: referenced asset missing on disk (${r.ref})`);
    }
  }

  result.js_budget_pass =
    result.js_raw_bytes > 0 &&
    result.js_raw_bytes < JS_RAW_BUDGET &&
    result.js_gzip_bytes < JS_GZIP_BUDGET;
  result.css_budget_pass =
    result.css_raw_bytes > 0 &&
    result.css_raw_bytes < CSS_RAW_BUDGET &&
    result.css_gzip_bytes < CSS_GZIP_BUDGET;
  if (!result.js_budget_pass) {
    defects.push(
      `dist_audit: JS budget unsafe (raw ${result.js_raw_bytes} < ${JS_RAW_BUDGET}, gzip9 ${result.js_gzip_bytes} < ${JS_GZIP_BUDGET})`,
    );
  }
  if (!result.css_budget_pass) {
    defects.push(
      `dist_audit: CSS budget unsafe (raw ${result.css_raw_bytes} < ${CSS_RAW_BUDGET}, gzip9 ${result.css_gzip_bytes} < ${CSS_GZIP_BUDGET})`,
    );
  }

  const jsTextAll = jsTexts.join('\n');
  result.js_root_absolute_fetch_url_count = (
    jsTextAll.match(/fetch\(\s*["'`]\/(?:models|traces|assets)\//g) || []
  ).length;
  result.js_quoted_root_models_traces_count = (
    jsTextAll.match(/["'`]\/(?:models|traces)\//g) || []
  ).length;
  result.js_contains_relative_model = jsTextAll.includes('./models/v22c_pilot_best.json');
  result.js_contains_relative_manifest = jsTextAll.includes('./traces/manifest.json');
  if (result.js_root_absolute_fetch_url_count !== 0) {
    defects.push(
      `dist_audit: ${result.js_root_absolute_fetch_url_count} root-absolute fetch() model/trace/asset URLs in built JS`,
    );
  }
  if (result.js_quoted_root_models_traces_count !== 0) {
    defects.push(
      `dist_audit: ${result.js_quoted_root_models_traces_count} quoted root-absolute /models|/traces literals in built JS`,
    );
  }
  if (!result.js_contains_relative_model) {
    defects.push('dist_audit: built JS missing ./models/v22c_pilot_best.json relative literal');
  }
  if (!result.js_contains_relative_manifest) {
    defects.push('dist_audit: built JS missing ./traces/manifest.json relative literal');
  }

  const cdnScanText = `${indexText}\n${jsTextAll}`;
  for (const host of CDN_HOSTS) {
    result.external_cdn_counts[host] = countOccurrences(cdnScanText, host);
  }
  result.external_cdn_total = Object.values(result.external_cdn_counts).reduce(
    (sum, n) => sum + n,
    0,
  );
  if (result.external_cdn_total !== 0) {
    defects.push(
      `dist_audit: ${result.external_cdn_total} external CDN host references in dist/index.html + JS`,
    );
  }

  const srcIndexText = readTextAbs(path.join(webDemoRoot, 'index.html'));
  for (const host of CDN_HOSTS) {
    result.source_index_external_cdn_counts[host] = countOccurrences(srcIndexText, host);
  }
  result.source_index_external_cdn_total = Object.values(
    result.source_index_external_cdn_counts,
  ).reduce((sum, n) => sum + n, 0);
  if (result.source_index_external_cdn_total !== 0) {
    defects.push(
      `dist_audit: ${result.source_index_external_cdn_total} external CDN host references in source index.html`,
    );
  }

  if (isFile(DIST_MODEL)) {
    const modelBuf = fs.readFileSync(DIST_MODEL);
    result.model.bytes = modelBuf.length;
    result.model.sha256 = sha256Hex(modelBuf);
    result.model.matches_expected =
      result.model.sha256 === EXPECTED_MODEL_SHA256 &&
      result.model.bytes === EXPECTED_MODEL_BYTES;
    if (isFile(PUBLIC_MODEL)) {
      result.model.matches_public =
        sha256Hex(fs.readFileSync(PUBLIC_MODEL)) === result.model.sha256;
    }
  }
  if (!result.model.matches_expected) {
    defects.push('dist_audit: dist model bytes/sha256 differ from expected checkpoint');
  }
  if (!result.model.matches_public) {
    defects.push('dist_audit: dist model differs from public model');
  }

  for (const file of TRACE_FILES_WITH_MANIFEST) {
    const distFile = path.join(DIST_TRACES_DIR, file);
    const pubFile = path.join(PUBLIC_TRACES_DIR, file);
    const entry = {
      file,
      exists: isFile(distFile),
      bytes: null,
      sha256: null,
      public_sha256: null,
      sha_matches_public: false,
    };
    if (entry.exists) {
      const buf = fs.readFileSync(distFile);
      entry.bytes = buf.length;
      entry.sha256 = sha256Hex(buf);
      if (isFile(pubFile)) {
        entry.public_sha256 = sha256Hex(fs.readFileSync(pubFile));
        entry.sha_matches_public = entry.sha256 === entry.public_sha256;
      }
    }
    result.traces.push(entry);
    if (!entry.exists || !entry.sha_matches_public) {
      defects.push(`dist_audit: trace ${file} missing in dist or sha differs from public/`);
    }
  }

  result.pass =
    result.index_exists &&
    refs.length > 0 &&
    refs.every((r) => r.classification === 'relative_dot_slash') &&
    result.root_absolute_refs === 0 &&
    result.external_refs === 0 &&
    result.other_refs === 0 &&
    result.root_absolute_js_css_refs === 0 &&
    result.js_budget_pass &&
    result.css_budget_pass &&
    result.js_root_absolute_fetch_url_count === 0 &&
    result.js_quoted_root_models_traces_count === 0 &&
    result.js_contains_relative_model &&
    result.js_contains_relative_manifest &&
    result.external_cdn_total === 0 &&
    result.source_index_external_cdn_total === 0 &&
    result.model.matches_expected &&
    result.model.matches_public &&
    result.traces.every((t) => t.exists && t.sha_matches_public);
  return { audit: result, refs };
}

// ---------------------------------------------------------- HTTP subpath

async function auditHttpSubpath(defects, refs) {
  const result = {
    prefix: PREFIX,
    host: '127.0.0.1',
    port: null,
    server_started: false,
    server_closed: false,
    requests: [],
    relative_refs: 0,
    root_absolute_refs: 0,
    external_refs: 0,
    refs: refs.map((r) => ({ ...r })),
    asset_ref_tests: [],
    index_pass: false,
    model_expected_sha256: EXPECTED_MODEL_SHA256,
    model_expected_bytes: EXPECTED_MODEL_BYTES,
    model_pass: false,
    model_body_equals_public: false,
    manifest_expected_sha256: EXPECTED_MANIFEST_SHA256,
    manifest_pass: false,
    bundle_count: 0,
    bundles: [],
    bundles_pass: false,
    outside_prefix_404_pass: false,
    negative_requests: [],
    pass: false,
  };

  result.relative_refs = refs.filter((r) => r.classification === 'relative_dot_slash').length;
  result.root_absolute_refs = refs.filter((r) => r.classification === 'root_absolute').length;
  result.external_refs = refs.filter((r) => r.classification === 'external').length;

  const indexTextNow = isFile(DIST_INDEX) ? readTextAbs(DIST_INDEX) : '';
  void indexTextNow;

  let server = null;
  let listening = false;
  let closed = false;

  function sendText(res, status, text, isHead) {
    const body = Buffer.from(text, 'utf8');
    res.writeHead(status, {
      'Content-Type': 'text/plain; charset=utf-8',
      'Content-Length': body.length,
    });
    if (isHead) res.end();
    else res.end(body);
  }

  function handler(req, res) {
    try {
      const method = req.method || 'GET';
      const isHead = method === 'HEAD';
      if (method !== 'GET' && method !== 'HEAD') {
        sendText(res, 405, 'method not allowed\n', false);
        return;
      }
      const rawUrl = req.url || '/';
      const rawPath = rawUrl.split('?')[0].split('#')[0];
      let decoded;
      try {
        decoded = decodeURIComponent(rawPath);
      } catch {
        sendText(res, 400, 'bad request\n', isHead);
        return;
      }
      if (decoded.includes('\\') || decoded.includes('\0')) {
        sendText(res, 404, 'not found\n', isHead);
        return;
      }
      if (!decoded.startsWith(PREFIX)) {
        sendText(res, 404, 'not found\n', isHead);
        return;
      }
      let rel = decoded.slice(PREFIX.length);
      if (rel === '') rel = 'index.html';
      const segments = rel.split('/');
      if (segments.some((seg) => seg === '..' || seg === '')) {
        sendText(res, 404, 'not found\n', isHead);
        return;
      }
      const resolved = path.resolve(DIST_DIR, rel);
      const inside =
        resolved === DIST_DIR || resolved.startsWith(DIST_DIR + path.sep);
      if (!inside) {
        sendText(res, 404, 'not found\n', isHead);
        return;
      }
      let stat;
      try {
        stat = fs.statSync(resolved);
      } catch {
        sendText(res, 404, 'not found\n', isHead);
        return;
      }
      if (!stat.isFile()) {
        sendText(res, 404, 'not found\n', isHead);
        return;
      }
      const body = fs.readFileSync(resolved);
      res.writeHead(200, {
        'Content-Type': contentTypeFor(resolved),
        'Content-Length': body.length,
      });
      if (isHead) res.end();
      else res.end(body);
    } catch {
      try {
        sendText(res, 500, 'internal error\n', false);
      } catch {
        // response already gone; nothing safe left to do
      }
    }
  }

  function httpRequestRaw(port, rawPath, method = 'GET') {
    return new Promise((resolve, reject) => {
      const req = http.request(
        {
          hostname: '127.0.0.1',
          port,
          path: rawPath,
          method,
          agent: false,
          headers: { connection: 'close' },
        },
        (res) => {
          const chunks = [];
          res.on('data', (chunk) => chunks.push(chunk));
          res.on('end', () => {
            resolve({
              status: res.statusCode || 0,
              headers: res.headers || {},
              body: Buffer.concat(chunks),
            });
          });
        },
      );
      req.on('error', reject);
      req.setTimeout(15000, () => {
        req.destroy(new Error(`timeout fetching ${rawPath}`));
      });
      req.end();
    });
  }

  async function recordRequest(rawPath, expectedStatus, opts = {}) {
    const method = opts.method || 'GET';
    const outcome = await httpRequestRaw(result.port, rawPath, method);
    const body = outcome.body;
    const contentType = outcome.headers['content-type'] || '';
    const sha = sha256Hex(body);
    let shaMatch = null;
    let shaChecked = false;
    if (opts.expectedSha256 != null) {
      shaChecked = true;
      shaMatch = sha === String(opts.expectedSha256).toLowerCase();
    } else if (opts.diskPath && isFile(opts.diskPath)) {
      shaChecked = true;
      shaMatch = sha === sha256Hex(fs.readFileSync(opts.diskPath));
    }
    let bytesMatch = null;
    if (opts.expectedBytes != null) bytesMatch = body.length === opts.expectedBytes;
    else if (opts.diskPath && isFile(opts.diskPath)) {
      bytesMatch = body.length === fs.statSync(opts.diskPath).size;
    }
    let contentTypePass = null;
    if (opts.expectedContentTypePrefix != null) {
      contentTypePass = contentType.startsWith(opts.expectedContentTypePrefix);
    }
    const pass =
      outcome.status === expectedStatus &&
      shaMatch !== false &&
      bytesMatch !== false &&
      contentTypePass !== false;
    const rec = {
      path: rawPath,
      status: outcome.status,
      expected_status: expectedStatus,
      ok: pass,
      content_type: contentType,
      mime: contentType,
      bytes: body.length,
      sha256: sha,
      sha256_match: shaMatch,
      sha256_checked: shaChecked,
      expected_sha256: opts.expectedSha256 != null ? String(opts.expectedSha256).toLowerCase() : null,
      expected_bytes: opts.expectedBytes != null ? opts.expectedBytes : null,
      pass,
    };
    result.requests.push(rec);
    return { ...rec, body };
  }

  try {
    server = http.createServer(handler);
    await new Promise((resolve, reject) => {
      server.once('error', reject);
      server.listen(0, '127.0.0.1', () => {
        server.removeListener('error', reject);
        resolve();
      });
    });
    listening = true;
    result.server_started = true;
    const address = server.address();
    result.port = address && typeof address === 'object' ? address.port : null;
    if (!result.port) throw new Error('server did not report an ephemeral port');

    // a) index at the subpath root
    const indexRec = await recordRequest(PREFIX, 200, {
      diskPath: DIST_INDEX,
      expectedContentTypePrefix: 'text/html',
    });
    result.index_pass = indexRec.pass;
    if (!indexRec.pass) {
      defects.push(
        `http_subpath: GET ${PREFIX} failed (status ${indexRec.status}, expected 200 text/html byte-identical to dist/index.html)`,
      );
    }

    // b) every parsed relative asset ref under the prefix
    let assetTestsPass = refs.length > 0;
    for (const r of refs) {
      if (r.classification !== 'relative_dot_slash') {
        assetTestsPass = false;
        defects.push(`http_subpath: asset ref not strictly ./ relative (${r.ref})`);
        result.asset_ref_tests.push({
          ref: r.ref,
          kind: r.kind,
          classification: r.classification,
          request_path: null,
          status: null,
          expected_status: 200,
          content_type: null,
          bytes: null,
          sha256_match: false,
          pass: false,
        });
        continue;
      }
      const requestPath = PREFIX + r.clean_ref;
      const diskPath = path.join(DIST_DIR, ...r.clean_ref.split('/'));
      const ext = path.extname(r.clean_ref).toLowerCase();
      const expectedCt = ext === '.js' ? 'text/javascript' : ext === '.css' ? 'text/css' : null;
      const rec = await recordRequest(requestPath, 200, {
        diskPath,
        expectedContentTypePrefix: expectedCt,
      });
      const testPass = rec.pass;
      if (!testPass) {
        assetTestsPass = false;
        defects.push(
          `http_subpath: asset ${requestPath} failed (status ${rec.status}, expected 200 byte-identical to dist)`,
        );
      }
      result.asset_ref_tests.push({
        ref: r.ref,
        kind: r.kind,
        classification: r.classification,
        request_path: requestPath,
        status: rec.status,
        expected_status: 200,
        content_type: rec.content_type,
        bytes: rec.bytes,
        disk_bytes: isFile(diskPath) ? fs.statSync(diskPath).size : null,
        sha256_match: rec.sha256_match,
        pass: testPass,
      });
    }
    if (refs.length === 0) {
      defects.push('http_subpath: no asset refs parsed from dist/index.html');
    }

    // c) model bundle at the exact pinned hash/size
    const modelRec = await recordRequest(`${PREFIX}models/v22c_pilot_best.json`, 200, {
      diskPath: DIST_MODEL,
      expectedSha256: EXPECTED_MODEL_SHA256,
      expectedBytes: EXPECTED_MODEL_BYTES,
      expectedContentTypePrefix: 'application/json',
    });
    result.model_pass = modelRec.pass;
    if (isFile(PUBLIC_MODEL)) {
      result.model_body_equals_public = modelRec.body.equals(fs.readFileSync(PUBLIC_MODEL));
    }
    result.model_pass = modelRec.pass && result.model_body_equals_public;
    if (!modelRec.pass) {
      defects.push(
        `http_subpath: model request failed (status ${modelRec.status}, bytes ${modelRec.bytes} != ${EXPECTED_MODEL_BYTES} or sha mismatch)`,
      );
    }
    if (!result.model_body_equals_public) {
      defects.push('http_subpath: model body differs from web_demo/public model');
    }

    // d) manifest + every bundle file, vs manifest entries and public/
    const manifestRec = await recordRequest(`${PREFIX}traces/manifest.json`, 200, {
      diskPath: path.join(DIST_TRACES_DIR, 'manifest.json'),
      expectedSha256: EXPECTED_MANIFEST_SHA256,
      expectedContentTypePrefix: 'application/json',
    });
    let manifest = null;
    try {
      manifest = JSON.parse(manifestRec.body.toString('utf8'));
    } catch (err) {
      defects.push(`http_subpath: manifest body is not valid JSON: ${err.message}`);
    }
    const bundles = manifest && Array.isArray(manifest.bundles) ? manifest.bundles : [];
    result.bundle_count = bundles.length;
    result.manifest_pass =
      manifestRec.pass && bundles.length === 4;
    if (!manifestRec.pass) {
      defects.push(
        `http_subpath: manifest request failed (status ${manifestRec.status} or sha mismatch)`,
      );
    }
    const bundleFiles = bundles.map((b) => b.file).sort();
    const expectedSorted = [...TRACE_BUNDLES].sort();
    const bundleSetPass =
      bundles.length === 4 &&
      bundleFiles.every((file, idx) => file === expectedSorted[idx]);
    if (!bundleSetPass) {
      defects.push(
        `http_subpath: manifest bundles must be exactly the 4 expected files, found ${JSON.stringify(bundleFiles)}`,
      );
    }

    let bundlesPass = bundleSetPass;
    for (const entry of bundles) {
      const file = entry.file;
      const requestPath = `${PREFIX}traces/${file}`;
      const distFile = path.join(DIST_TRACES_DIR, file);
      const pubFile = path.join(PUBLIC_TRACES_DIR, file);
      const rec = await recordRequest(requestPath, 200, {
        diskPath: distFile,
        expectedSha256: typeof entry.sha256 === 'string' ? entry.sha256 : null,
        expectedBytes: typeof entry.bytes === 'number' ? entry.bytes : null,
        expectedContentTypePrefix: 'application/json',
      });
      const pubInfo = fileInfoRepo(`web_demo/public/traces/${file}`);
      const bodyEqualsPublic =
        isFile(pubFile) && rec.body.equals(fs.readFileSync(pubFile));
      const publicMatchesManifest =
        pubInfo.missing === false &&
        pubInfo.bytes === entry.bytes &&
        pubInfo.sha256 === entry.sha256;
      const bundlePass = rec.pass && bodyEqualsPublic && publicMatchesManifest;
      if (!rec.pass) {
        bundlesPass = false;
        defects.push(
          `http_subpath: trace ${requestPath} failed (status ${rec.status} or manifest bytes/sha mismatch)`,
        );
      } else if (!bodyEqualsPublic || !publicMatchesManifest) {
        bundlesPass = false;
        defects.push(
          `http_subpath: trace ${file} body/public file differs from manifest entry`,
        );
      }
      if (!bundlePass) bundlesPass = false;
      result.bundles.push({
        file,
        request_path: requestPath,
        status: rec.status,
        expected_status: 200,
        content_type: rec.content_type,
        http_bytes: rec.bytes,
        http_sha256: rec.sha256,
        manifest_bytes: typeof entry.bytes === 'number' ? entry.bytes : null,
        manifest_sha256: typeof entry.sha256 === 'string' ? entry.sha256 : null,
        public_bytes: pubInfo.bytes,
        public_sha256: pubInfo.sha256,
        body_equals_public: bodyEqualsPublic,
        public_matches_manifest: publicMatchesManifest,
        sha256_match: rec.sha256_match,
        pass: bundlePass,
      });
    }
    if (bundles.length !== 4) bundlesPass = false;
    result.bundles_pass = bundlesPass && bundleSetPass;
    result.manifest_pass = manifestRec.pass && result.bundles_pass;

    // e) negative guards: outside prefix + traversal must be 404
    const firstAsset = refs.find((r) => r.classification === 'relative_dot_slash');
    const negativePaths = [
      '/',
      '/index.html',
      '/models/v22c_pilot_best.json',
      '/traces/manifest.json',
      '/other/',
      '/shadow-causal-edge-scheduling',
      '/shadow-causal-edge-scheduling/../package.json',
      '/shadow-causal-edge-scheduling/%2e%2e/package.json',
      '/shadow-causal-edge-scheduling/%5c..%5cpackage.json',
    ];
    if (firstAsset) negativePaths.push(`/${firstAsset.clean_ref}`);
    else negativePaths.push('/assets/index.js');

    let negativesPass = true;
    for (const negPath of negativePaths) {
      const rec = await recordRequest(negPath, 404, {});
      result.negative_requests.push({
        path: rec.path,
        status: rec.status,
        expected_status: 404,
        pass: rec.pass,
      });
      if (!rec.pass) {
        negativesPass = false;
        defects.push(
          `http_subpath: outside-prefix/traversal ${negPath} returned ${rec.status}, expected 404`,
        );
      }
    }
    result.outside_prefix_404_pass = negativesPass;

    result._asset_tests_pass = assetTestsPass;
  } catch (err) {
    defects.push(`http_subpath: fatal server/request error: ${err && err.message ? err.message : String(err)}`);
  } finally {
    if (server) {
      closed = await new Promise((resolve) => {
        let settled = false;
        const done = () => {
          if (!settled) {
            settled = true;
            resolve(true);
          }
        };
        try {
          if (!server.listening) {
            done();
            return;
          }
          server.close(() => done());
          if (typeof server.closeAllConnections === 'function') {
            try {
              server.closeAllConnections();
            } catch {
              // close callback still decides the final state
            }
          }
          setTimeout(() => {
            if (!server.listening) done();
          }, 5000).unref();
        } catch {
          done();
        }
      });
      closed = !server.listening;
    } else {
      closed = true;
    }
    result.server_started = listening;
    result.server_closed = closed;
    if (server && !closed) {
      defects.push('http_subpath: HTTP server did not close cleanly');
    }
  }

  const allRequestsPass =
    result.requests.length > 0 && result.requests.every((r) => r.pass);
  result.pass =
    result.server_started &&
    result.server_closed &&
    allRequestsPass &&
    result.index_pass &&
    result._asset_tests_pass === true &&
    result.model_pass &&
    result.manifest_pass &&
    result.bundles_pass &&
    result.outside_prefix_404_pass &&
    result.root_absolute_refs === 0 &&
    result.external_refs === 0;
  delete result._asset_tests_pass;
  return result;
}

// ------------------------------------------------------------ readmes

function auditReadmes(defects) {
  const rootRel = 'README.md';
  const demoRel = 'web_demo/README.md';
  const rootFull = path.join(repoRoot, 'README.md');
  const demoFull = path.join(webDemoRoot, 'README.md');

  const root = {
    path: rootRel,
    exists: isFile(rootFull),
    bytes: null,
    sha256: null,
    line_count: 0,
    contains_live_url: false,
    contains_web_demo_readme_link: false,
    live_demo_heading_present: false,
    badge_url_present: false,
    badge_line_numbers: [],
    diff_bytes: 0,
    diff_added_line_count: 0,
    diff_removed_line_count: 0,
    diff_empty_after_commit: false,
    readme_diff_additions_only: false,
    pass: false,
  };

  let rootText = '';
  if (root.exists) {
    const buf = fs.readFileSync(rootFull);
    root.bytes = buf.length;
    root.sha256 = sha256Hex(buf);
    rootText = buf.toString('utf8');
    root.line_count = rootText.length > 0 ? rootText.split('\n').length : 0;
    root.contains_live_url = rootText.includes(LIVE_URL);
    root.contains_web_demo_readme_link = rootText.includes('web_demo/README.md');
    root.live_demo_heading_present = /^## Live Interactive Demo\s*$/m.test(rootText);
    const lines = rootText.split(/\r?\n/);
    lines.forEach((line, idx) => {
      if (
        line.includes(LIVE_URL) &&
        (line.includes('![') || line.includes('img.shields.io') || /badge/i.test(line))
      ) {
        root.badge_line_numbers.push(idx + 1);
      }
    });
    root.badge_url_present = root.badge_line_numbers.length > 0;
    if (!root.contains_live_url) {
      defects.push(`readme: root README.md missing exact live URL ${LIVE_URL}`);
    }
    if (!root.contains_web_demo_readme_link) {
      defects.push('readme: root README.md missing web_demo/README.md reference');
    }
  } else {
    defects.push('readme: root README.md missing');
  }

  const diffRes = gitRun(['diff', '--unified=0', '--', 'README.md']);
  if (diffRes.status !== 0) {
    defects.push(
      `readme: git diff -- README.md failed (status ${diffRes.status}${diffRes.error ? `: ${diffRes.error}` : ''})`,
    );
  }
  const diffText = diffRes.stdout || '';
  root.diff_bytes = Buffer.byteLength(diffText, 'utf8');
  root.diff_empty_after_commit = diffText.trim() === '';
  const diffLines = diffText.split(/\r?\n/);
  const removed = diffLines.filter(
    (line) => line.startsWith('-') && !line.startsWith('---'),
  );
  const added = diffLines.filter(
    (line) => line.startsWith('+') && !line.startsWith('+++'),
  );
  root.diff_removed_line_count = removed.length;
  root.diff_added_line_count = added.length;
  root.readme_diff_additions_only = removed.length === 0;
  if (!root.readme_diff_additions_only) {
    defects.push(
      `readme: root README.md surgical diff must be additions-only, found ${removed.length} removed lines`,
    );
  }

  root.pass =
    root.exists &&
    root.contains_live_url &&
    root.contains_web_demo_readme_link &&
    root.readme_diff_additions_only;

  const demo = {
    path: demoRel,
    exists: isFile(demoFull),
    non_empty: false,
    bytes: null,
    sha256: null,
    line_count: 0,
    contains_live_url: false,
    verifier_scripts_present: {},
    all_verifier_scripts_present: false,
    contains_npm_ci: false,
    contains_npm_run_build: false,
    base_dot_slash_exact_present: false,
    relative_base_mention_present: false,
    pass: false,
  };
  for (const name of VERIFIER_SCRIPTS) demo.verifier_scripts_present[name] = false;

  if (demo.exists) {
    const buf = fs.readFileSync(demoFull);
    demo.bytes = buf.length;
    demo.sha256 = sha256Hex(buf);
    demo.non_empty = buf.length > 0;
    const text = buf.toString('utf8');
    demo.line_count = text.length > 0 ? text.split('\n').length : 0;
    demo.contains_live_url = text.includes(LIVE_URL);
    for (const name of VERIFIER_SCRIPTS) {
      demo.verifier_scripts_present[name] = text.includes(name);
    }
    demo.all_verifier_scripts_present = VERIFIER_SCRIPTS.every(
      (name) => demo.verifier_scripts_present[name],
    );
    demo.contains_npm_ci = /\bnpm\s+ci\b/.test(text);
    demo.contains_npm_run_build = text.includes('npm run build');
    demo.base_dot_slash_exact_present = /base\s*:\s*['"]\.\/['"]/.test(text);
    demo.relative_base_mention_present =
      demo.base_dot_slash_exact_present ||
      /relative\s+(base|asset|path)/i.test(text) ||
      text.includes("base: './'");
    if (!demo.non_empty) defects.push('readme: web_demo/README.md is empty');
    if (!demo.contains_live_url) {
      defects.push(`readme: web_demo/README.md missing exact live URL ${LIVE_URL}`);
    }
    if (!demo.all_verifier_scripts_present) {
      const missingScripts = VERIFIER_SCRIPTS.filter(
        (name) => !demo.verifier_scripts_present[name],
      );
      defects.push(
        `readme: web_demo/README.md missing verifier script names: ${missingScripts.join(', ')}`,
      );
    }
    if (!demo.contains_npm_ci) defects.push('readme: web_demo/README.md missing npm ci');
    if (!demo.contains_npm_run_build) {
      defects.push('readme: web_demo/README.md missing npm run build');
    }
  } else {
    defects.push('readme: web_demo/README.md missing');
  }

  demo.pass =
    demo.exists &&
    demo.non_empty &&
    demo.contains_live_url &&
    demo.all_verifier_scripts_present &&
    demo.contains_npm_ci &&
    demo.contains_npm_run_build;

  return {
    root_readme: root,
    web_demo_readme: demo,
    pass: root.pass && demo.pass,
  };
}

// ---------------------------------------------------------- git hygiene

function collectPycache(dirAbs, out = []) {
  let entries;
  try {
    entries = fs.readdirSync(dirAbs, { withFileTypes: true });
  } catch {
    return out;
  }
  for (const ent of entries) {
    if (dirAbs === webDemoRoot && ent.name === 'node_modules') continue;
    const full = path.join(dirAbs, ent.name);
    if (ent.isDirectory()) {
      if (ent.name === '__pycache__') out.push(toRepoPosix(full));
      else collectPycache(full, out);
    }
  }
  return out;
}

function auditGitHygiene(defects) {
  const result = {
    branch: null,
    head: null,
    diff_name_only: [],
    diff_cached_name_only: [],
    staged_paths: [],
    staged_count: 0,
    modified_tracked: [],
    // Strict gate (V2.0.2): zero modified tracked outside web_demo/, with
    // NO root-README exception. outside_readme_* below is legacy
    // informational accounting only and is NOT used by the pass gate.
    outside_web_demo_diff_count: 0,
    outside_web_demo_diff_paths: [],
    outside_readme_diff_count: 0,
    outside_readme_diff_paths: [],
    outside_allowed_diff_count: 0,
    outside_allowed_diff_paths: [],
    check_ignore: {},
    package_lock_not_ignored: false,
    workflow_not_ignored: false,
    web_demo_readme_not_ignored: false,
    ignored_paths_ok: false,
    tracked_node_modules_or_dist: [],
    web_demo_untracked_count: 0,
    web_demo_untracked_paths: [],
    web_demo_untracked_allowed_paths: [],
    web_demo_untracked_unexpected_paths: [],
    web_demo_untracked_forbidden_paths: [],
    inside_untracked_accounting_pass: false,
    outside_web_demo_untracked_count: 0,
    outside_web_demo_untracked_excluding_workflow_count: null,
    outside_web_demo_untracked_paths: [],
    outside_untracked_baseline_pass: false,
    tags: {
      'v2-paper-lock-2026': { peeled_commit: null, expected: EXPECTED_TAG_LOCK_COMMIT, pass: false },
      'v2-paper-release-2026': {
        peeled_commit: null,
        expected: EXPECTED_TAG_RELEASE_COMMIT,
        pass: false,
      },
    },
    v1_freeze_guard: { checked: 0, matched: 0, mismatches: [], pass: false },
    frozen12: {
      checked: 0,
      matched: 0,
      mismatches: [],
      expected_checked_from_phase5_audit: null,
      authorized_sandbox_v202: null,
      pass: false,
    },
    git_blob_integrity: {
      gitattributes_path: WEB_DEMO_GITATTRIBUTES_REL,
      gitattributes_exists: false,
      gitattributes_lines: [],
      gitattributes_rules_ok: false,
      check_attr_text_model: null,
      check_attr_text_model_unset: false,
      model_disk: { sha256: null, bytes: null },
      expected_model_sha256: EXPECTED_MODEL_SHA256,
      expected_model_bytes: EXPECTED_MODEL_BYTES,
      model_disk_ok: false,
      manifest_disk: { sha256: null, bytes: null },
      expected_manifest_sha256: EXPECTED_MANIFEST_SHA256,
      manifest_disk_ok: false,
      manifest_index: { sha256: null, bytes: null, present: false },
      manifest_index_ok: false,
      model_index: { sha256: null, bytes: null, present: false },
      model_index_ok: false,
      model_head: { sha256: null, bytes: null, present: false },
      model_head_ok: false,
      manifest_head: { sha256: null, bytes: null, present: false },
      manifest_head_ok: false,
      trace_index_checks: [],
      trace_index_ok: false,
      head_has_gitattributes: false,
      mode: null,
      legacy_index_blob_informational: false,
      pass: false,
    },
    temp_artifacts: {
      parity_build_exists: false,
      fixtures_exists: false,
      pycache_paths: [],
      pass: false,
    },
    pass: false,
  };

  const branchRes = gitRun(['branch', '--show-current']);
  result.branch = branchRes.stdout.trim() || null;
  const headRes = gitRun(['rev-parse', 'HEAD']);
  result.head = headRes.stdout.trim() || null;

  const diffRes = gitRun(['diff', '--name-only']);
  const diffCachedRes = gitRun(['diff', '--cached', '--name-only']);
  if (diffRes.status !== 0) defects.push(`git_hygiene: git diff --name-only failed (status ${diffRes.status})`);
  if (diffCachedRes.status !== 0) {
    defects.push(`git_hygiene: git diff --cached --name-only failed (status ${diffCachedRes.status})`);
  }
  result.diff_name_only = splitLines(diffRes.stdout);
  result.diff_cached_name_only = splitLines(diffCachedRes.stdout);
  result.staged_paths = [...result.diff_cached_name_only];
  result.staged_count = result.staged_paths.length;
  result.modified_tracked = [...new Set([...result.diff_name_only, ...result.diff_cached_name_only])];
  // Legacy informational accounting (pre-V2.0.2 README-exception semantics);
  // the strict pass gate below uses outside_web_demo_diff_* only.
  result.outside_readme_diff_paths = result.modified_tracked.filter((p) => p !== 'README.md');
  result.outside_readme_diff_count = result.outside_readme_diff_paths.length;
  // Strict hygiene restored: tracked edits are allowed ONLY inside web_demo/
  // (no README exception); anything elsewhere (README.md, v2/, sim/, data/,
  // ...) is an unexpected dirty tracked file and fails the gate.
  const allowedTrackedDiff = (p) => p.startsWith('web_demo/');
  result.outside_web_demo_diff_paths = result.modified_tracked.filter((p) => !allowedTrackedDiff(p));
  result.outside_web_demo_diff_count = result.outside_web_demo_diff_paths.length;
  result.outside_allowed_diff_paths = [...result.outside_web_demo_diff_paths];
  result.outside_allowed_diff_count = result.outside_web_demo_diff_count;
  if (result.outside_web_demo_diff_count !== 0) {
    defects.push(
      `git_hygiene: tracked diff outside web_demo/ (no README exception): ${result.outside_web_demo_diff_paths.join(', ')}`,
    );
  }
  // Zero staged leaks: in pre-commit mode the index must be empty. (The
  // blob gate below additionally switches to strict index checks whenever
  // anything IS staged, but staged presence itself remains a defect here.)
  if (result.staged_count !== 0) {
    defects.push(
      `git_hygiene: staged changes present (staged must be empty in pre-commit mode): ${result.staged_paths.join(', ')}`,
    );
  }

  const mustBeIgnored = [
    'web_demo/node_modules/x',
    'web_demo/dist/index.html',
    'web_demo/.parity_build/x.js',
    'web_demo/reports/phase1_ts_parity_fixtures.json',
  ];
  const mustNotBeIgnored = [
    'web_demo/package-lock.json',
    WORKFLOW_REPO_REL,
    'web_demo/README.md',
  ];
  for (const p of [...mustBeIgnored, ...mustNotBeIgnored]) {
    result.check_ignore[p] = checkIgnore(p);
  }
  result.package_lock_not_ignored = !result.check_ignore['web_demo/package-lock.json'].ignored;
  result.workflow_not_ignored = !result.check_ignore[WORKFLOW_REPO_REL].ignored;
  result.web_demo_readme_not_ignored = !result.check_ignore['web_demo/README.md'].ignored;
  const ignoredRulesOk = mustBeIgnored.every((p) => result.check_ignore[p].ignored);
  const notIgnoredOk = mustNotBeIgnored.every((p) => !result.check_ignore[p].ignored);
  result.ignored_paths_ok = ignoredRulesOk && notIgnoredOk;
  if (!result.package_lock_not_ignored) {
    defects.push('git_hygiene: web_demo/package-lock.json must NOT be git-ignored');
  }
  for (const p of mustBeIgnored) {
    if (!result.check_ignore[p].ignored) {
      defects.push(`git_hygiene: ${p} must be git-ignored (check-ignore exit 0)`);
    }
  }
  if (!result.workflow_not_ignored) {
    defects.push(`git_hygiene: ${WORKFLOW_REPO_REL} must NOT be git-ignored`);
  }
  if (!result.web_demo_readme_not_ignored) {
    defects.push('git_hygiene: web_demo/README.md must NOT be git-ignored');
  }

  const trackedRes = gitRun(['ls-files', '--', 'web_demo/node_modules', 'web_demo/dist']);
  if (trackedRes.status !== 0) {
    defects.push(`git_hygiene: git ls-files node_modules/dist failed (status ${trackedRes.status})`);
  }
  result.tracked_node_modules_or_dist = splitLines(trackedRes.stdout);
  if (result.tracked_node_modules_or_dist.length !== 0) {
    defects.push(
      `git_hygiene: node_modules/dist must not be tracked: ${result.tracked_node_modules_or_dist.join(', ')}`,
    );
  }

  const webUntrackedRes = gitRun([
    'ls-files',
    '--others',
    '--exclude-standard',
    '--',
    'web_demo',
  ]);
  if (webUntrackedRes.status !== 0) {
    defects.push(`git_hygiene: git ls-files --others web_demo failed (status ${webUntrackedRes.status})`);
  }
  const webUntracked = splitLines(webUntrackedRes.stdout);
  result.web_demo_untracked_count = webUntracked.length;
  result.web_demo_untracked_paths = [...webUntracked];
  result.web_demo_untracked_forbidden_paths = webUntracked.filter(
    (p) =>
      p.includes('node_modules/') ||
      p.includes('/dist/') ||
      p.startsWith('web_demo/dist/') ||
      p.includes('.parity_build/') ||
      p.includes('_fixtures.json') ||
      p.includes('__pycache__/'),
  );
  if (result.web_demo_untracked_forbidden_paths.length !== 0) {
    defects.push(
      `git_hygiene: forbidden untracked paths under web_demo: ${result.web_demo_untracked_forbidden_paths.join(', ')}`,
    );
  }
  // Inside-web_demo untracked accounting: every untracked path must be an
  // allowed clean-room/audit artifact (or the new .gitattributes). New
  // allowed reports/tests in those families do not fail; anything else is
  // an untracked leak.
  result.web_demo_untracked_allowed_paths = webUntracked.filter(isAllowedInsideUntracked);
  result.web_demo_untracked_unexpected_paths = webUntracked.filter(
    (p) => !isAllowedInsideUntracked(p),
  );
  result.inside_untracked_accounting_pass =
    result.web_demo_untracked_unexpected_paths.length === 0 &&
    result.web_demo_untracked_forbidden_paths.length === 0;
  if (result.web_demo_untracked_unexpected_paths.length !== 0) {
    defects.push(
      `git_hygiene: unexpected untracked paths under web_demo (allowed: clean-room/audit artifacts and web_demo/.gitattributes): ${result.web_demo_untracked_unexpected_paths.join(', ')}`,
    );
  }

  const allUntrackedRes = gitRun(['ls-files', '--others', '--exclude-standard']);
  if (allUntrackedRes.status !== 0) {
    defects.push(`git_hygiene: git ls-files --others failed (status ${allUntrackedRes.status})`);
  }
  const outsideUntracked = splitLines(allUntrackedRes.stdout).filter(
    (p) => !p.startsWith('web_demo/'),
  );
  result.outside_web_demo_untracked_paths = outsideUntracked;
  result.outside_web_demo_untracked_count = outsideUntracked.length;
  const outsideExcludingWorkflow = outsideUntracked.filter((p) => p !== WORKFLOW_REPO_REL);
  result.outside_web_demo_untracked_excluding_workflow_count =
    outsideExcludingWorkflow.length;
  const baselineGroupsPass = outsideExcludingWorkflow.every(
    (p) =>
      p.startsWith('v2/checkpoints/') ||
      p.startsWith('v2/reports/') ||
      p === 'shadownet-v2-canary.ipynb',
  );
  result.outside_untracked_baseline_pass =
    outsideExcludingWorkflow.length === OUTSIDE_BASELINE_COUNT && baselineGroupsPass;
  if (!result.outside_untracked_baseline_pass) {
    defects.push(
      `git_hygiene: outside-web_demo untracked baseline failed (excluding workflow = ${outsideExcludingWorkflow.length}, expected ${OUTSIDE_BASELINE_COUNT} baseline-only paths)`,
    );
  }

  for (const [tag, expected] of [
    ['v2-paper-lock-2026', EXPECTED_TAG_LOCK_COMMIT],
    ['v2-paper-release-2026', EXPECTED_TAG_RELEASE_COMMIT],
  ]) {
    const res = gitRun(['rev-parse', `${tag}^{commit}`]);
    const peeled = res.stdout.trim() || null;
    result.tags[tag].peeled_commit = peeled;
    result.tags[tag].pass = peeled === expected;
    if (!result.tags[tag].pass) {
      defects.push(
        `git_hygiene: tag ${tag} peeled to ${peeled || '(unreadable)'}, expected ${expected}`,
      );
    }
  }

  // V1 freeze guard: utf-8-sig tolerant parse, 11 model hashes under models/.
  try {
    const guardText = readTextAbs(V1_GUARD_PATH).replace(/^\uFEFF/, '');
    if (!guardText) throw new Error('v2/v1_freeze_guard.json unreadable');
    const guard = JSON.parse(guardText);
    const models = guard && guard.models && typeof guard.models === 'object' ? guard.models : {};
    const names = Object.keys(models);
    result.v1_freeze_guard.checked = names.length;
    for (const name of names) {
      const full = path.join(repoRoot, 'models', name);
      if (!isFile(full)) {
        result.v1_freeze_guard.mismatches.push(name);
        continue;
      }
      const actual = sha256Hex(fs.readFileSync(full)).toUpperCase();
      if (actual === String(models[name]).toUpperCase()) {
        result.v1_freeze_guard.matched += 1;
      } else {
        result.v1_freeze_guard.mismatches.push(name);
      }
    }
    result.v1_freeze_guard.pass =
      names.length === 11 &&
      result.v1_freeze_guard.matched === 11 &&
      result.v1_freeze_guard.mismatches.length === 0;
  } catch (err) {
    defects.push(`git_hygiene: V1 freeze guard verification failed: ${err.message}`);
  }
  if (!result.v1_freeze_guard.pass && result.v1_freeze_guard.checked > 0) {
    defects.push(
      `git_hygiene: V1 freeze guard must be 11/11 (matched ${result.v1_freeze_guard.matched}, mismatches ${result.v1_freeze_guard.mismatches.join(', ') || 'count'})`,
    );
  }

  // Frozen-12 hashes: the restored Phase-4 audit snapshot lists 13
  // historical entries; sandboxEnv.ts is filtered out as the authorized
  // V2.0.2 fluid engine (tracked separately, never gated on its old hash)
  // and the remaining 12 must match bit-identically. Expected historical
  // count cross-read from the Phase-5 W1 audit baseline (informational).
  try {
    const phase5Audit = JSON.parse(readTextAbs(PHASE5_AUDIT_PATH));
    const historical =
      phase5Audit?.baseline_snapshot?.frozen13?.checked ??
      phase5Audit?.baseline_snapshot?.frozen_13_files?.length ??
      null;
    result.frozen12.expected_checked_from_phase5_audit =
      typeof historical === 'number' ? historical : null;
  } catch {
    result.frozen12.expected_checked_from_phase5_audit = null;
  }
  try {
    const phase4Audit = JSON.parse(readTextAbs(PHASE4_AUDIT_PATH));
    const snapshot =
      phase4Audit?.freeze_snapshot?.frozen_13_files ?? [];
    const normalizeRepoRel = (p) => {
      const s = String(p || '');
      if (s.startsWith('web_demo/') || s.startsWith('v2/') || s.startsWith('models/')) return s;
      return `web_demo/${s}`;
    };
    if (!Array.isArray(snapshot)) {
      result.frozen12.mismatches.push('phase4 audit freeze_snapshot.frozen_13_files is not a list');
    }
    const entries = Array.isArray(snapshot) ? snapshot : [];
    const sandboxEntry =
      entries.find((e) => normalizeRepoRel(e.path) === SANDBOX_ENGINE_REL) || null;
    const frozen = entries.filter((e) => normalizeRepoRel(e.path) !== SANDBOX_ENGINE_REL);
    const frozenSetOk =
      frozen.length === 12 &&
      EXPECTED_FROZEN12.every((p) => frozen.some((e) => normalizeRepoRel(e.path) === p)) &&
      frozen.every((e) => EXPECTED_FROZEN12.includes(normalizeRepoRel(e.path)));
    if (!frozenSetOk) {
      result.frozen12.mismatches.push(
        `phase4 audit minus sandboxEnv.ts must list exactly the frozen 12 (listed ${frozen.length})`,
      );
    }
    if (!sandboxEntry) {
      result.frozen12.mismatches.push(`phase4 audit has no separate ${SANDBOX_ENGINE_REL} entry`);
    } else {
      const info = fileInfoRepo(SANDBOX_ENGINE_REL);
      result.frozen12.authorized_sandbox_v202 = {
        path: SANDBOX_ENGINE_REL,
        historical_snapshot_sha256: sandboxEntry.sha256 ?? null,
        historical_snapshot_bytes: sandboxEntry.bytes ?? null,
        disk_sha256: info.sha256,
        disk_bytes: info.bytes,
        matches_historical_snapshot:
          !info.missing && info.sha256 === sandboxEntry.sha256 && info.bytes === sandboxEntry.bytes,
        classification: 'authorized_sandbox_v202',
      };
      if (info.missing) {
        result.frozen12.mismatches.push({ path: SANDBOX_ENGINE_REL, missing: true });
      }
    }
    for (const entry of frozen) {
      result.frozen12.checked += 1;
      const repoRel = normalizeRepoRel(entry.path);
      const info = fileInfoRepo(repoRel);
      if (
        info.missing ||
        info.sha256 !== entry.sha256 ||
        info.bytes !== entry.bytes
      ) {
        result.frozen12.mismatches.push({
          path: entry.path,
          expected_sha256: entry.sha256 ?? null,
          expected_bytes: entry.bytes ?? null,
          actual_sha256: info.sha256,
          actual_bytes: info.bytes,
        });
      } else {
        result.frozen12.matched += 1;
      }
    }
    result.frozen12.pass = Boolean(
      frozenSetOk &&
      sandboxEntry &&
      result.frozen12.authorized_sandbox_v202 &&
      result.frozen12.authorized_sandbox_v202.disk_sha256 &&
      result.frozen12.checked === 12 &&
      result.frozen12.matched === 12 &&
      result.frozen12.mismatches.length === 0,
    );
  } catch (err) {
    defects.push(`git_hygiene: frozen-12 verification failed: ${err.message}`);
  }
  if (!result.frozen12.pass && result.frozen12.checked > 0) {
    defects.push(
      `git_hygiene: frozen-12 must be 12/12 (matched ${result.frozen12.matched}, mismatches ${result.frozen12.mismatches.length})`,
    );
  }

  // Cross-platform git-blob integrity gate. Windows disk holds the CRLF
  // model (164059 B); without -text attributes the committed blob is the
  // LF-normalized 157464 B form and a Linux checkout would fail the
  // workflow sha256 gate. Mode-aware: pre-commit (nothing staged and HEAD
  // has no web_demo/.gitattributes) the legacy LF index blob is recorded
  // as informational pre-stage state; once anything is staged or HEAD
  // contains the .gitattributes, index/HEAD blobs must equal disk exactly.
  try {
    const blob = result.git_blob_integrity;
    const gaFull = path.join(repoRoot, ...WEB_DEMO_GITATTRIBUTES_REL.split('/'));
    blob.gitattributes_exists = isFile(gaFull);
    const gaText = blob.gitattributes_exists ? readTextAbs(gaFull) : '';
    blob.gitattributes_lines = gaText.split(/\r?\n/).map((l) => l.trim()).filter((l) => l.length > 0);
    const gaRules = blob.gitattributes_lines.filter((l) => !l.startsWith('#'));
    blob.gitattributes_rules_ok = Boolean(
      blob.gitattributes_exists &&
      gaRules.includes(GITATTRIBUTES_MODEL_RULE) &&
      gaRules.includes(GITATTRIBUTES_TRACES_RULE) &&
      gaRules.every((l) => l === GITATTRIBUTES_MODEL_RULE || l === GITATTRIBUTES_TRACES_RULE),
    );
    if (!blob.gitattributes_rules_ok) {
      defects.push(
        `git_hygiene: ${WEB_DEMO_GITATTRIBUTES_REL} must exist with exactly the two -text rules `
        + `('${GITATTRIBUTES_MODEL_RULE}', '${GITATTRIBUTES_TRACES_RULE}'); found lines [${blob.gitattributes_lines.join(' | ') || 'none'}]`,
      );
    }
    const attrRes = gitRun(['check-attr', 'text', '--', 'web_demo/public/models/v22c_pilot_best.json']);
    blob.check_attr_text_model = attrRes.stdout.trim() || null;
    blob.check_attr_text_model_unset = /(?:^|:)\s*text:\s*unset\s*$/.test(attrRes.stdout.trim());
    if (!blob.check_attr_text_model_unset) {
      defects.push(
        `git_hygiene: git check-attr text on web_demo/public/models/v22c_pilot_best.json must be unset (got '${blob.check_attr_text_model || attrRes.stderr.trim() || 'empty'}')`,
      );
    }
    const modelRel = 'web_demo/public/models/v22c_pilot_best.json';
    const manifestRel = 'web_demo/public/traces/manifest.json';
    const modelDisk = fileInfoRepo(modelRel);
    blob.model_disk = { sha256: modelDisk.sha256, bytes: modelDisk.bytes };
    blob.model_disk_ok = modelDisk.sha256 === EXPECTED_MODEL_SHA256 && modelDisk.bytes === EXPECTED_MODEL_BYTES;
    if (!blob.model_disk_ok) {
      defects.push(
        `git_hygiene: model disk sha/bytes must be ${EXPECTED_MODEL_SHA256}/${EXPECTED_MODEL_BYTES} (got ${modelDisk.sha256}/${modelDisk.bytes})`,
      );
    }
    const manifestDisk = fileInfoRepo(manifestRel);
    blob.manifest_disk = { sha256: manifestDisk.sha256, bytes: manifestDisk.bytes };
    blob.manifest_disk_ok =
      manifestDisk.sha256 === EXPECTED_MANIFEST_SHA256 && manifestDisk.bytes === 4168;
    if (!blob.manifest_disk_ok) {
      defects.push(
        `git_hygiene: manifest disk sha/bytes must be ${EXPECTED_MANIFEST_SHA256}/4168 (got ${manifestDisk.sha256}/${manifestDisk.bytes})`,
      );
    }
    const modelIndex = blobInfo(`:${modelRel}`);
    blob.model_index = { sha256: modelIndex.sha256, bytes: modelIndex.bytes, present: modelIndex.present };
    const modelHead = blobInfo(`HEAD:${modelRel}`);
    blob.model_head = { sha256: modelHead.sha256, bytes: modelHead.bytes, present: modelHead.present };
    const manifestIndex = blobInfo(`:${manifestRel}`);
    blob.manifest_index = { sha256: manifestIndex.sha256, bytes: manifestIndex.bytes, present: manifestIndex.present };
    blob.manifest_index_ok =
      manifestIndex.present &&
      manifestIndex.sha256 === EXPECTED_MANIFEST_SHA256 &&
      manifestIndex.bytes === 4168;
    if (!blob.manifest_index_ok) {
      defects.push(
        `git_hygiene: manifest index blob sha/bytes must be ${EXPECTED_MANIFEST_SHA256}/4168 (got ${manifestIndex.sha256}/${manifestIndex.bytes})`,
      );
    }
    const manifestHead = blobInfo(`HEAD:${manifestRel}`);
    blob.manifest_head = { sha256: manifestHead.sha256, bytes: manifestHead.bytes, present: manifestHead.present };
    blob.manifest_head_ok =
      manifestHead.present &&
      manifestHead.sha256 === EXPECTED_MANIFEST_SHA256 &&
      manifestHead.bytes === 4168;
    const gaHeadRes = gitRun(['cat-file', '-e', `HEAD:${WEB_DEMO_GITATTRIBUTES_REL}`]);
    blob.head_has_gitattributes = gaHeadRes.status === 0;
    const stagedAny = result.staged_count > 0;
    const strictIndex = stagedAny || blob.head_has_gitattributes;
    blob.mode = blob.head_has_gitattributes
      ? 'post_commit'
      : stagedAny
        ? 'staged_pre_commit'
        : 'pre_commit';
    blob.legacy_index_blob_informational = !strictIndex;
    blob.model_index_ok =
      modelIndex.present &&
      modelIndex.sha256 === EXPECTED_MODEL_SHA256 &&
      modelIndex.bytes === EXPECTED_MODEL_BYTES;
    blob.model_head_ok =
      modelHead.present &&
      modelHead.sha256 === EXPECTED_MODEL_SHA256 &&
      modelHead.bytes === EXPECTED_MODEL_BYTES;
    if (strictIndex && !blob.model_index_ok) {
      defects.push(
        `git_hygiene: model index blob must equal disk ${EXPECTED_MODEL_SHA256}/${EXPECTED_MODEL_BYTES} once staged/post-commit (got ${modelIndex.sha256}/${modelIndex.bytes})`,
      );
    }
    if (blob.head_has_gitattributes && !blob.model_head_ok) {
      defects.push(
        `git_hygiene: model HEAD blob must equal disk ${EXPECTED_MODEL_SHA256}/${EXPECTED_MODEL_BYTES} post-commit (got ${modelHead.sha256}/${modelHead.bytes})`,
      );
    }
    if (blob.head_has_gitattributes && !blob.manifest_head_ok) {
      defects.push(
        `git_hygiene: manifest HEAD blob must equal ${EXPECTED_MANIFEST_SHA256}/4168 post-commit (got ${manifestHead.sha256}/${manifestHead.bytes})`,
      );
    }
    blob.trace_index_checks = TRACE_BUNDLES.map((name) => {
      const rel = `web_demo/public/traces/${name}`;
      const disk = fileInfoRepo(rel);
      const idx = blobInfo(`:${rel}`);
      return {
        path: rel,
        disk_sha256: disk.sha256,
        disk_bytes: disk.bytes,
        index_sha256: idx.sha256,
        index_bytes: idx.bytes,
        index_matches_disk: idx.present && idx.sha256 === disk.sha256 && idx.bytes === disk.bytes,
      };
    });
    blob.trace_index_ok = blob.trace_index_checks.every((c) => c.index_matches_disk);
    if (strictIndex && !blob.trace_index_ok) {
      const bad = blob.trace_index_checks.filter((c) => !c.index_matches_disk).map((c) => c.path);
      defects.push(
        `git_hygiene: trace index blobs must match disk once staged/post-commit: ${bad.join(', ')}`,
      );
    }
    blob.pass = Boolean(
      blob.gitattributes_rules_ok &&
      blob.check_attr_text_model_unset &&
      blob.model_disk_ok &&
      blob.manifest_disk_ok &&
      blob.manifest_index_ok &&
      (!strictIndex || blob.model_index_ok) &&
      (!blob.head_has_gitattributes || blob.model_head_ok) &&
      (!blob.head_has_gitattributes || blob.manifest_head_ok) &&
      (!strictIndex || blob.trace_index_ok),
    );
  } catch (err) {
    defects.push(`git_hygiene: git blob integrity gate failed: ${err.message}`);
  }

  result.temp_artifacts.parity_build_exists = fs.existsSync(
    path.join(webDemoRoot, '.parity_build'),
  );
  result.temp_artifacts.fixtures_exists = fs.existsSync(
    path.join(webDemoRoot, 'reports', 'phase1_ts_parity_fixtures.json'),
  );
  result.temp_artifacts.pycache_paths = collectPycache(webDemoRoot);
  result.temp_artifacts.pass =
    !result.temp_artifacts.parity_build_exists &&
    !result.temp_artifacts.fixtures_exists &&
    result.temp_artifacts.pycache_paths.length === 0;
  if (!result.temp_artifacts.pass) {
    defects.push(
      `git_hygiene: temp artifacts present (.parity_build=${result.temp_artifacts.parity_build_exists}, fixtures=${result.temp_artifacts.fixtures_exists}, __pycache__=${result.temp_artifacts.pycache_paths.length})`,
    );
  }

  result.pass =
    result.outside_web_demo_diff_count === 0 &&
    result.outside_allowed_diff_count === 0 &&
    result.staged_count === 0 &&
    result.ignored_paths_ok &&
    result.tracked_node_modules_or_dist.length === 0 &&
    result.web_demo_untracked_forbidden_paths.length === 0 &&
    result.inside_untracked_accounting_pass &&
    result.outside_untracked_baseline_pass &&
    result.tags['v2-paper-lock-2026'].pass &&
    result.tags['v2-paper-release-2026'].pass &&
    result.v1_freeze_guard.pass &&
    result.frozen12.pass &&
    result.git_blob_integrity.pass;
  return result;
}

// ------------------------------------------------------------------ main

async function main() {
  const defects = [];

  let workflowAudit = { pass: false };
  try {
    workflowAudit = auditWorkflow(defects);
  } catch (err) {
    defects.push(`workflow: fatal audit error: ${err.message}`);
  }

  let distAudit = { pass: false };
  let refs = [];
  try {
    const distOut = auditDist(defects);
    distAudit = distOut.audit;
    refs = distOut.refs;
  } catch (err) {
    defects.push(`dist_audit: fatal audit error: ${err.message}`);
  }

  let httpAudit = { pass: false, requests: [], server_closed: false };
  try {
    httpAudit = await auditHttpSubpath(defects, refs);
  } catch (err) {
    defects.push(`http_subpath: fatal audit error: ${err.message}`);
  }

  let readmeAudit = { pass: false };
  try {
    readmeAudit = auditReadmes(defects);
  } catch (err) {
    defects.push(`readme: fatal audit error: ${err.message}`);
  }

  let gitHygiene = { pass: false, temp_artifacts: { pass: false } };
  try {
    gitHygiene = auditGitHygiene(defects);
  } catch (err) {
    defects.push(`git_hygiene: fatal audit error: ${err.message}`);
  }

  const tempCleanupPass = Boolean(gitHygiene?.temp_artifacts?.pass);

  // Receipt inputs: every key source/artifact file, hashed from disk now.
  const distAssetRels =
    distAudit && Array.isArray(distAudit.assets)
      ? distAudit.assets.map((a) => a.path)
      : [];
  const inputRels = [
    WORKFLOW_REPO_REL,
    'README.md',
    'web_demo/README.md',
    'web_demo/tests/verify_phase5_deploy_readiness.mjs',
    'web_demo/package.json',
    'web_demo/package-lock.json',
    'web_demo/index.html',
    'web_demo/vite.config.ts',
    'web_demo/.gitignore',
    'web_demo/reports/phase5_w1_deploy_audit.json',
    'web_demo/reports/phase4_w1_ux_audit.json',
    'v2/v1_freeze_guard.json',
    'web_demo/dist/index.html',
    ...distAssetRels,
    'web_demo/dist/models/v22c_pilot_best.json',
    'web_demo/dist/traces/manifest.json',
    ...TRACE_BUNDLES.map((f) => `web_demo/dist/traces/${f}`),
    'web_demo/public/models/v22c_pilot_best.json',
    'web_demo/public/traces/manifest.json',
    ...TRACE_BUNDLES.map((f) => `web_demo/public/traces/${f}`),
  ];
  const uniqueInputRels = [...new Set(inputRels)];
  const inputFiles = uniqueInputRels.map((rel) => fileInfoRepo(rel));
  for (const info of inputFiles) {
    if (info.missing) defects.push(`inputs: required file missing on disk: ${info.path}`);
  }
  const distInputFiles = inputFiles.filter((info) => info.path.startsWith('web_demo/dist/'));

  const checks = {
    workflow: Boolean(workflowAudit.pass),
    http_subpath: Boolean(httpAudit.pass),
    dist_audit: Boolean(distAudit.pass),
    readme: Boolean(readmeAudit.pass),
    git_hygiene: Boolean(gitHygiene.pass),
    temp_cleanup: tempCleanupPass,
  };
  const overallPass =
    defects.length === 0 && Object.values(checks).every(Boolean);

  const wallS = (performance.now() - T0) / 1000;
  const receipt = {
    schema: 'v2_web_demo_phase5_verification_receipt',
    version: '1.0',
    task: 'WebDemo-P5-DeployPagesAndLink',
    agent: 'bf-work-impl-b',
    date: new Date().toISOString(),
    wall_s: wallS,
    provenance: {
      branch: gitHygiene.branch ?? 'v2-adapter-ai',
      head: gitHygiene.head ?? null,
      verifier: 'web_demo/tests/verify_phase5_deploy_readiness.mjs',
      phase5_w1_audit: 'web_demo/reports/phase5_w1_deploy_audit.json',
      workflow: WORKFLOW_REPO_REL,
      http_server: { host: '127.0.0.1', port: 'ephemeral (0)', prefix: PREFIX },
      server_closed: Boolean(httpAudit.server_closed),
      node: process.version,
      platform: process.platform,
      external_dependencies: 'none (Node built-ins only)',
    },
    inputs: { files: inputFiles },
    outputs: {
      dist_files: distInputFiles,
      receipt: 'web_demo/reports/phase5_verification_receipt.json',
    },
    workflow_audit: workflowAudit,
    http_subpath_test: httpAudit,
    dist_audit: distAudit,
    readme_audit: readmeAudit,
    git_hygiene: gitHygiene,
    checks,
    defects,
    overall_pass: overallPass,
  };

  fs.mkdirSync(path.dirname(RECEIPT_PATH), { recursive: true });
  fs.writeFileSync(RECEIPT_PATH, `${JSON.stringify(receipt, null, 2)}\n`, 'utf8');

  const summary = {
    overall_pass: overallPass,
    defects_count: defects.length,
    defects,
    wall_s: wallS,
    receipt: 'web_demo/reports/phase5_verification_receipt.json',
    checks,
  };
  console.log(JSON.stringify(summary, null, 2));
  process.exitCode = overallPass ? 0 : 1;
}

await main();
