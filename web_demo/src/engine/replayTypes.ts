import type { ShadowNetV2Engine } from './shadowNetV2';
import type { StepOutput } from './types';

export type ReplayPolicyArm = 'fixed_c2' | 'rpq' | 'v22c_cm64' | 'v22c_trust_off' | 'v22c_m1';

export interface ReplayKeyMoment {
  tick: number;
  envTick?: number;
  label: string;
  note: string;
}

export interface ReplayManifestEntry {
  id: string;
  title: string;
  subtitle: string;
  sourceSplit: 'Val-160' | 'Fixed Module D';
  sourceSplitDetail: string;
  N: number;
  cond: 'A' | 'B';
  bCap: number;
  horizonTicks: number;
  frameCount: number;
  file: string;
  bytes: number;
  sha256: string;
  highlights: ReplayKeyMoment[];
}

export interface ReplayManifest {
  schema: 'v2_web_demo_replay_manifest_v1';
  generatedBy: string;
  modelSha256: string;
  bundles: ReplayManifestEntry[];
}

export interface ReplayMeta {
  id: string;
  title: string;
  subtitle: string;
  sourceSplit: 'Val-160' | 'Fixed Module D';
  sourceSplitDetail: string;
  episodeKey: string;
  sourceDataPath: string;
  sourceDataSha256: string | null;
  N: number;
  cond: 'A' | 'B';
  bCap: number;
  horizonTicks: number;
  envTicksPerMacro: 5;
  decisionCadence: 64;
  gruUpdatesEveryTick: true;
  modelSha256: string;
  arms: ReplayPolicyArm[];
  buildUtc: string;
}

export interface ReplayCumPillars {
  fresh: number;
  back: number;
  plrOff: number;
  plrOn: number;
  undel: number;
}

export interface ReplayPolicySummary {
  slaTotal: number;
  fresh: number;
  back: number;
  plrOff: number;
  plrOn: number;
  undel: number;
  worstAgeMax: number;
  worstAgeFinal: number;
  meanAge: number;
  meanRb: number;
  p0Frac: number;
  decisionRbSteps?: number;
  decisionNodeSteps?: number;
  meanMuRb?: number;
  meanHeldRbOffset?: number;
}

export interface ReplayPolicyFrame {
  rbBase: number;
  rbEff: number;
  trustLow: number;
  trustHigh: number;
  deltaRb: number;
  qFresh: number[];
  qBack: number[];
  deltaN: number[];
  deltaB: number[];
  cumSla: number;
  cumPillars: ReplayCumPillars;
  worstAge: number;
  meanAge: number;
}

export interface ReplayLiveModelInput {
  tick: number;
  rbBase: number;
  bCap: number;
  mRb: 64;
  mNode: 64;
  trustRegionOn: true;
  knockoutMode: 'full';
  // length 18 (full float64 precision)
  gObs: number[];
  // N x 10 (full float64 precision)
  nodeObs: number[][];
  // length 32 (full float64 precision), GRU hidden state BEFORE this tick's policy call
  hPrev: number[];
}

export interface ReplayFrame {
  // macro tick index (0 .. horizonTicks-1)
  tick: number;
  // min((tick+1)*5, horizonTicks*5)
  envTick: number;
  phaseLabel: string;
  // length N, 0 if truly down else effective tokens / 120
  trueCapRatio: number[];
  // length N, 1 = truly DOWN, 0 = up
  trueOutageMask: number[];
  // length N, 1 = believed DOWN, 0 = up
  believedOutageMask: number[];
  // mean generated fresh packets per active node per macro since previous frame
  freshArrival: number;
  // mean generated backfill packets per active node per macro since previous frame
  backfillArrival: number;
  // observer g[14] at this frame tick
  g14Rate: number;
  policies: Partial<Record<ReplayPolicyArm, ReplayPolicyFrame>>;
  // non-null iff tick%64===0 (decision frame) and v22c_cm64 arm present
  liveModelInput: ReplayLiveModelInput | null;
  isDecisionTick: boolean;
}

export interface ReplayBundle {
  schema: 'v2_web_demo_replay_bundle_v1';
  meta: ReplayMeta;
  // keys == meta.arms
  policies: Partial<Record<ReplayPolicyArm, ReplayPolicySummary>>;
  frames: ReplayFrame[];
  keyMoments: ReplayKeyMoment[];
}

const VALID_ARMS: ReadonlySet<string> = new Set<string>([
  'fixed_c2',
  'rpq',
  'v22c_cm64',
  'v22c_trust_off',
  'v22c_m1',
]);

const SHA256_RE = /^[0-9a-f]{64}$/;
const PILLAR_TOLERANCE = 1e-5;

function fail(message: string): never {
  throw new Error(`replayTypes: ${message}`);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function reqRecord(value: unknown, name: string): Record<string, unknown> {
  if (!isRecord(value)) {
    fail(`${name} must be an object`);
  }
  return value;
}

function reqString(value: unknown, name: string, nonEmpty = true): string {
  if (typeof value !== 'string' || (nonEmpty && value.length === 0)) {
    fail(`${name} must be a ${nonEmpty ? 'non-empty ' : ''}string`);
  }
  return value;
}

function reqFinite(value: unknown, name: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    fail(`${name} must be a finite number but was ${String(value)}`);
  }
  return value;
}

function reqNonNegative(value: unknown, name: string): number {
  const v = reqFinite(value, name);
  if (v < 0) {
    fail(`${name} must be >= 0 but was ${v}`);
  }
  return v;
}

function reqPositiveInt(value: unknown, name: string): number {
  const v = reqFinite(value, name);
  if (!Number.isInteger(v) || v < 1) {
    fail(`${name} must be an integer >= 1 but was ${v}`);
  }
  return v;
}

function reqNonNegativeInt(value: unknown, name: string): number {
  const v = reqFinite(value, name);
  if (!Number.isInteger(v) || v < 0) {
    fail(`${name} must be an integer >= 0 but was ${v}`);
  }
  return v;
}

function reqSha256(value: unknown, name: string): string {
  if (typeof value !== 'string' || !SHA256_RE.test(value)) {
    fail(`${name} must be a lowercase 64-hex sha256 string`);
  }
  return value;
}

function reqArray(value: unknown, name: string): unknown[] {
  if (!Array.isArray(value)) {
    fail(`${name} must be an array`);
  }
  return value;
}

function validateFiniteArray(
  value: unknown,
  expectedLength: number,
  name: string,
  options?: { nonNegative?: boolean; mask?: boolean },
): void {
  const arr = reqArray(value, name);
  if (arr.length !== expectedLength) {
    fail(`${name} must have length ${expectedLength} but got ${arr.length}`);
  }
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (typeof v !== 'number' || !Number.isFinite(v)) {
      fail(`${name}[${i}] must be a finite number but was ${String(v)}`);
    }
    if (options?.nonNegative && v < 0) {
      fail(`${name}[${i}] must be >= 0 but was ${v}`);
    }
    if (options?.mask && v !== 0 && v !== 1) {
      fail(`${name}[${i}] must be 0 or 1 but was ${v}`);
    }
  }
}

function validateCumPillars(value: unknown, name: string): ReplayCumPillars {
  const rec = reqRecord(value, name);
  const fresh = reqNonNegative(rec['fresh'], `${name}.fresh`);
  const back = reqNonNegative(rec['back'], `${name}.back`);
  const plrOff = reqNonNegative(rec['plrOff'], `${name}.plrOff`);
  const plrOn = reqNonNegative(rec['plrOn'], `${name}.plrOn`);
  const undel = reqNonNegative(rec['undel'], `${name}.undel`);
  return { fresh, back, plrOff, plrOn, undel };
}

function validateKeyMoment(value: unknown, name: string, horizonTicks: number): void {
  const rec = reqRecord(value, name);
  const tick = reqFinite(rec['tick'], `${name}.tick`);
  if (!Number.isInteger(tick) || tick < 0 || tick >= horizonTicks) {
    fail(`${name}.tick must be an integer in [0, ${horizonTicks - 1}] but was ${tick}`);
  }
  if (rec['envTick'] !== undefined && rec['envTick'] !== null) {
    const envTick = reqFinite(rec['envTick'], `${name}.envTick`);
    if (!Number.isInteger(envTick) || envTick < 0 || envTick > horizonTicks * 5) {
      fail(`${name}.envTick must be an integer in [0, ${horizonTicks * 5}] but was ${envTick}`);
    }
  }
  reqString(rec['label'], `${name}.label`);
  reqString(rec['note'], `${name}.note`, false);
}

function validateArms(value: unknown, name: string): ReplayPolicyArm[] {
  const arr = reqArray(value, name);
  if (arr.length < 1) {
    fail(`${name} must be a non-empty array`);
  }
  const seen = new Set<string>();
  const arms: ReplayPolicyArm[] = [];
  for (let i = 0; i < arr.length; i++) {
    const arm = arr[i];
    if (typeof arm !== 'string' || !VALID_ARMS.has(arm)) {
      fail(`${name}[${i}] must be a valid policy arm but was ${String(arm)}`);
    }
    if (seen.has(arm)) {
      fail(`${name} contains duplicate arm '${arm}'`);
    }
    seen.add(arm);
    arms.push(arm as ReplayPolicyArm);
  }
  return arms;
}

function requireExactArmKeys(
  rec: Record<string, unknown>,
  arms: readonly ReplayPolicyArm[],
  name: string,
): void {
  const keys = Object.keys(rec);
  if (keys.length !== arms.length) {
    fail(
      `${name} must have exactly the arms [${arms.join(', ')}] as keys but got [${keys.join(', ')}]`,
    );
  }
  for (let i = 0; i < arms.length; i++) {
    if (!(arms[i] in rec)) {
      fail(`${name} is missing arm '${arms[i]}'`);
    }
  }
  for (let i = 0; i < keys.length; i++) {
    if (!VALID_ARMS.has(keys[i])) {
      fail(`${name} contains unknown arm '${keys[i]}'`);
    }
  }
}

function validatePolicySummary(value: unknown, name: string): void {
  const rec = reqRecord(value, name);
  const slaTotal = reqNonNegative(rec['slaTotal'], `${name}.slaTotal`);
  const fresh = reqNonNegative(rec['fresh'], `${name}.fresh`);
  const back = reqNonNegative(rec['back'], `${name}.back`);
  const plrOff = reqNonNegative(rec['plrOff'], `${name}.plrOff`);
  const plrOn = reqNonNegative(rec['plrOn'], `${name}.plrOn`);
  const undel = reqNonNegative(rec['undel'], `${name}.undel`);
  reqNonNegative(rec['worstAgeMax'], `${name}.worstAgeMax`);
  reqNonNegative(rec['worstAgeFinal'], `${name}.worstAgeFinal`);
  reqNonNegative(rec['meanAge'], `${name}.meanAge`);
  reqNonNegative(rec['meanRb'], `${name}.meanRb`);
  const p0Frac = reqNonNegative(rec['p0Frac'], `${name}.p0Frac`);
  if (p0Frac > 1) {
    fail(`${name}.p0Frac must be <= 1 but was ${p0Frac}`);
  }
  const sum = fresh + back + plrOff + plrOn + undel;
  if (Math.abs(sum - slaTotal) > PILLAR_TOLERANCE) {
    fail(
      `${name} five-pillar conservation failed: |fresh+back+plrOff+plrOn+undel (${sum}) - slaTotal (${slaTotal})| > ${PILLAR_TOLERANCE}`,
    );
  }
  // Optional v22c-only diagnostics. Null is tolerated as "absent" (Python exporters
  // sometimes emit None) and the key is removed so the returned bundle conforms to the TS type.
  const optionalNonNegative = ['decisionRbSteps', 'decisionNodeSteps'];
  for (let i = 0; i < optionalNonNegative.length; i++) {
    const key = optionalNonNegative[i];
    const v = rec[key];
    if (v === null) {
      delete rec[key];
    } else if (v !== undefined) {
      reqNonNegative(v, `${name}.${key}`);
    }
  }
  const optionalFinite = ['meanMuRb', 'meanHeldRbOffset'];
  for (let i = 0; i < optionalFinite.length; i++) {
    const key = optionalFinite[i];
    const v = rec[key];
    if (v === null) {
      delete rec[key];
    } else if (v !== undefined) {
      reqFinite(v, `${name}.${key}`);
    }
  }
}

function validatePolicyFrame(value: unknown, name: string, n: number): void {
  const rec = reqRecord(value, name);
  reqNonNegative(rec['rbBase'], `${name}.rbBase`);
  reqNonNegative(rec['rbEff'], `${name}.rbEff`);
  const trustLow = reqNonNegative(rec['trustLow'], `${name}.trustLow`);
  const trustHigh = reqNonNegative(rec['trustHigh'], `${name}.trustHigh`);
  if (trustHigh < trustLow) {
    fail(`${name}.trustHigh (${trustHigh}) must be >= trustLow (${trustLow})`);
  }
  reqFinite(rec['deltaRb'], `${name}.deltaRb`);
  validateFiniteArray(rec['qFresh'], n, `${name}.qFresh`, { nonNegative: true });
  validateFiniteArray(rec['qBack'], n, `${name}.qBack`, { nonNegative: true });
  validateFiniteArray(rec['deltaN'], n, `${name}.deltaN`);
  validateFiniteArray(rec['deltaB'], n, `${name}.deltaB`);
  const cumSla = reqNonNegative(rec['cumSla'], `${name}.cumSla`);
  const pillars = validateCumPillars(rec['cumPillars'], `${name}.cumPillars`);
  const sum = pillars.fresh + pillars.back + pillars.plrOff + pillars.plrOn + pillars.undel;
  if (Math.abs(sum - cumSla) > PILLAR_TOLERANCE) {
    fail(
      `${name} five-pillar conservation failed: |fresh+back+plrOff+plrOn+undel (${sum}) - cumSla (${cumSla})| > ${PILLAR_TOLERANCE}`,
    );
  }
  reqNonNegative(rec['worstAge'], `${name}.worstAge`);
  reqNonNegative(rec['meanAge'], `${name}.meanAge`);
}

function validateLiveModelInput(
  value: unknown,
  name: string,
  frameTick: number,
  n: number,
  bCap: number,
): void {
  const rec = reqRecord(value, name);
  if (rec['tick'] !== frameTick) {
    fail(`${name}.tick must equal frame tick ${frameTick} but was ${String(rec['tick'])}`);
  }
  reqNonNegative(rec['rbBase'], `${name}.rbBase`);
  if (rec['bCap'] !== bCap) {
    fail(`${name}.bCap must equal meta.bCap ${bCap} but was ${String(rec['bCap'])}`);
  }
  if (rec['mRb'] !== 64) {
    fail(`${name}.mRb must be 64 but was ${String(rec['mRb'])}`);
  }
  if (rec['mNode'] !== 64) {
    fail(`${name}.mNode must be 64 but was ${String(rec['mNode'])}`);
  }
  if (rec['trustRegionOn'] !== true) {
    fail(`${name}.trustRegionOn must be true`);
  }
  if (rec['knockoutMode'] !== 'full') {
    fail(`${name}.knockoutMode must be 'full' but was ${String(rec['knockoutMode'])}`);
  }
  validateFiniteArray(rec['gObs'], 18, `${name}.gObs`);
  const nodeObs = reqArray(rec['nodeObs'], `${name}.nodeObs`);
  if (nodeObs.length !== n) {
    fail(`${name}.nodeObs must have ${n} rows but got ${nodeObs.length}`);
  }
  for (let i = 0; i < nodeObs.length; i++) {
    validateFiniteArray(nodeObs[i], 10, `${name}.nodeObs[${i}]`);
  }
  validateFiniteArray(rec['hPrev'], 32, `${name}.hPrev`);
}

export function validateReplayManifest(data: unknown): ReplayManifest {
  const root = reqRecord(data, 'manifest');
  if (root['schema'] !== 'v2_web_demo_replay_manifest_v1') {
    fail(
      `manifest.schema must be 'v2_web_demo_replay_manifest_v1' but was ${String(root['schema'])}`,
    );
  }
  reqString(root['generatedBy'], 'manifest.generatedBy');
  reqSha256(root['modelSha256'], 'manifest.modelSha256');
  const bundles = reqArray(root['bundles'], 'manifest.bundles');
  if (bundles.length !== 4) {
    fail(`manifest.bundles must contain exactly 4 entries but got ${bundles.length}`);
  }
  const ids = new Set<string>();
  const files = new Set<string>();
  for (let i = 0; i < bundles.length; i++) {
    const name = `manifest.bundles[${i}]`;
    const entry = reqRecord(bundles[i], name);
    const id = reqString(entry['id'], `${name}.id`);
    reqString(entry['title'], `${name}.title`);
    reqString(entry['subtitle'], `${name}.subtitle`, false);
    const sourceSplit = entry['sourceSplit'];
    if (sourceSplit !== 'Val-160' && sourceSplit !== 'Fixed Module D') {
      fail(`${name}.sourceSplit must be 'Val-160' or 'Fixed Module D' but was ${String(sourceSplit)}`);
    }
    reqString(entry['sourceSplitDetail'], `${name}.sourceSplitDetail`, false);
    reqPositiveInt(entry['N'], `${name}.N`);
    const cond = entry['cond'];
    if (cond !== 'A' && cond !== 'B') {
      fail(`${name}.cond must be 'A' or 'B' but was ${String(cond)}`);
    }
    reqNonNegative(entry['bCap'], `${name}.bCap`);
    const horizonTicks = reqPositiveInt(entry['horizonTicks'], `${name}.horizonTicks`);
    reqPositiveInt(entry['frameCount'], `${name}.frameCount`);
    const file = reqString(entry['file'], `${name}.file`);
    reqNonNegativeInt(entry['bytes'], `${name}.bytes`);
    reqSha256(entry['sha256'], `${name}.sha256`);
    const highlights = reqArray(entry['highlights'], `${name}.highlights`);
    if (highlights.length < 1) {
      fail(`${name}.highlights must be a non-empty array`);
    }
    for (let j = 0; j < highlights.length; j++) {
      validateKeyMoment(highlights[j], `${name}.highlights[${j}]`, horizonTicks);
    }
    if (ids.has(id)) {
      fail(`manifest.bundles contains duplicate id '${id}'`);
    }
    ids.add(id);
    if (files.has(file)) {
      fail(`manifest.bundles contains duplicate file '${file}'`);
    }
    files.add(file);
  }
  return data as ReplayManifest;
}

export function validateReplayBundle(data: unknown): ReplayBundle {
  const root = reqRecord(data, 'bundle');
  if (root['schema'] !== 'v2_web_demo_replay_bundle_v1') {
    fail(`bundle.schema must be 'v2_web_demo_replay_bundle_v1' but was ${String(root['schema'])}`);
  }
  const meta = reqRecord(root['meta'], 'bundle.meta');
  reqString(meta['id'], 'bundle.meta.id');
  reqString(meta['title'], 'bundle.meta.title');
  reqString(meta['subtitle'], 'bundle.meta.subtitle', false);
  const sourceSplit = meta['sourceSplit'];
  if (sourceSplit !== 'Val-160' && sourceSplit !== 'Fixed Module D') {
    fail(`bundle.meta.sourceSplit must be 'Val-160' or 'Fixed Module D' but was ${String(sourceSplit)}`);
  }
  reqString(meta['sourceSplitDetail'], 'bundle.meta.sourceSplitDetail', false);
  reqString(meta['episodeKey'], 'bundle.meta.episodeKey');
  reqString(meta['sourceDataPath'], 'bundle.meta.sourceDataPath', false);
  if (meta['sourceDataSha256'] !== null) {
    reqSha256(meta['sourceDataSha256'], 'bundle.meta.sourceDataSha256');
  }
  const n = reqPositiveInt(meta['N'], 'bundle.meta.N');
  const cond = meta['cond'];
  if (cond !== 'A' && cond !== 'B') {
    fail(`bundle.meta.cond must be 'A' or 'B' but was ${String(cond)}`);
  }
  const bCap = reqNonNegative(meta['bCap'], 'bundle.meta.bCap');
  const horizonTicks = reqPositiveInt(meta['horizonTicks'], 'bundle.meta.horizonTicks');
  if (meta['envTicksPerMacro'] !== 5) {
    fail(`bundle.meta.envTicksPerMacro must be 5 but was ${String(meta['envTicksPerMacro'])}`);
  }
  if (meta['decisionCadence'] !== 64) {
    fail(`bundle.meta.decisionCadence must be 64 but was ${String(meta['decisionCadence'])}`);
  }
  if (meta['gruUpdatesEveryTick'] !== true) {
    fail('bundle.meta.gruUpdatesEveryTick must be true');
  }
  reqSha256(meta['modelSha256'], 'bundle.meta.modelSha256');
  const arms = validateArms(meta['arms'], 'bundle.meta.arms');
  reqString(meta['buildUtc'], 'bundle.meta.buildUtc');

  const policies = reqRecord(root['policies'], 'bundle.policies');
  requireExactArmKeys(policies, arms, 'bundle.policies');
  for (let i = 0; i < arms.length; i++) {
    validatePolicySummary(policies[arms[i]], `bundle.policies.${arms[i]}`);
  }

  const frames = reqArray(root['frames'], 'bundle.frames');
  if (frames.length < 1) {
    fail('bundle.frames must be a non-empty array');
  }
  // Sparse contract: frames are strictly ascending ticks in
  // [0, horizonTicks - 1] (decision ticks, phase boundaries, key moments, final
  // tick) — NOT one frame per macro tick. First tick 0, last tick horizonTicks-1.
  const hasCm64 = arms.indexOf('v22c_cm64') >= 0;
  let prevTick = -1;
  for (let i = 0; i < frames.length; i++) {
    const name = `bundle.frames[${i}]`;
    const frame = reqRecord(frames[i], name);
    const tick = reqFinite(frame['tick'], `${name}.tick`);
    if (!Number.isInteger(tick) || tick < 0 || tick > horizonTicks - 1) {
      fail(`${name}.tick must be an integer in [0, ${horizonTicks - 1}] but was ${tick}`);
    }
    if (tick <= prevTick) {
      fail(`${name}.tick ${tick} must be strictly greater than previous tick ${prevTick}`);
    }
    if (i === 0 && tick !== 0) {
      fail(`${name}.tick must be 0 for the first frame but was ${tick}`);
    }
    prevTick = tick;
    const expectedEnvTick = Math.min((tick + 1) * 5, horizonTicks * 5);
    if (frame['envTick'] !== expectedEnvTick) {
      fail(
        `${name}.envTick must be ${expectedEnvTick} (min((tick+1)*5, horizonTicks*5)) but was ${String(frame['envTick'])}`,
      );
    }
    reqString(frame['phaseLabel'], `${name}.phaseLabel`, false);
    validateFiniteArray(frame['trueCapRatio'], n, `${name}.trueCapRatio`, { nonNegative: true });
    validateFiniteArray(frame['trueOutageMask'], n, `${name}.trueOutageMask`, { mask: true });
    validateFiniteArray(frame['believedOutageMask'], n, `${name}.believedOutageMask`, { mask: true });
    reqNonNegative(frame['freshArrival'], `${name}.freshArrival`);
    reqNonNegative(frame['backfillArrival'], `${name}.backfillArrival`);
    const g14Rate = reqNonNegative(frame['g14Rate'], `${name}.g14Rate`);
    if (g14Rate > 1) {
      fail(`${name}.g14Rate must be <= 1 (EMA of a stale fraction) but was ${g14Rate}`);
    }
    const framePolicies = reqRecord(frame['policies'], `${name}.policies`);
    requireExactArmKeys(framePolicies, arms, `${name}.policies`);
    for (let a = 0; a < arms.length; a++) {
      validatePolicyFrame(framePolicies[arms[a]], `${name}.policies.${arms[a]}`, n);
    }
    const isDecisionTick = frame['isDecisionTick'];
    if (typeof isDecisionTick !== 'boolean') {
      fail(`${name}.isDecisionTick must be a boolean`);
    }
    const expectedDecision = tick % 64 === 0;
    if (isDecisionTick !== expectedDecision) {
      fail(
        `${name}.isDecisionTick must be ${expectedDecision} (tick % 64 === 0) but was ${String(isDecisionTick)}`,
      );
    }
    const live = frame['liveModelInput'];
    const expectLive = expectedDecision && hasCm64;
    if (expectLive) {
      if (live === null || live === undefined) {
        fail(`${name}.liveModelInput must be non-null on decision ticks when arm 'v22c_cm64' is present`);
      }
      validateLiveModelInput(live, `${name}.liveModelInput`, tick, n, bCap);
    } else if (live !== null) {
      fail(
        `${name}.liveModelInput must be null on non-decision ticks / when arm 'v22c_cm64' is absent`,
      );
    }
  }
  const lastTick = reqFinite(reqRecord(frames[frames.length - 1], 'bundle.frames[last]')['tick'], 'bundle.frames[last].tick');
  if (lastTick !== horizonTicks - 1) {
    fail(`bundle.frames last tick must be horizonTicks-1 (${horizonTicks - 1}) but was ${lastTick}`);
  }

  const keyMoments = reqArray(root['keyMoments'], 'bundle.keyMoments');
  if (keyMoments.length < 1) {
    fail('bundle.keyMoments must be a non-empty array');
  }
  for (let i = 0; i < keyMoments.length; i++) {
    validateKeyMoment(keyMoments[i], `bundle.keyMoments[${i}]`, horizonTicks);
  }
  return data as ReplayBundle;
}

async function fetchJson(url: string): Promise<unknown> {
  let response: Response;
  try {
    response = await fetch(url);
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw new Error(`replayTypes: failed to fetch '${url}': ${detail}`);
  }
  if (!response.ok) {
    throw new Error(`replayTypes: failed to load '${url}': HTTP ${response.status} ${response.statusText}`);
  }
  if (typeof response.text === 'function') {
    const text = await response.text();
    try {
      return JSON.parse(text) as unknown;
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      throw new Error(`replayTypes: failed to parse JSON from '${url}': ${detail}`);
    }
  }
  if (typeof response.json === 'function') {
    return (await response.json()) as unknown;
  }
  throw new Error(`replayTypes: response for '${url}' provides neither text() nor json()`);
}

export async function loadReplayManifest(
  url: string = './traces/manifest.json',
): Promise<ReplayManifest> {
  const data = await fetchJson(url);
  return validateReplayManifest(data);
}

export async function loadReplayBundle(url: string): Promise<ReplayBundle> {
  const data = await fetchJson(url);
  return validateReplayBundle(data);
}

/**
 * Restore the GRU hidden state held privately by a ShadowNetV2Engine.
 *
 * ShadowNetV2Engine.step() updates its private GRU `h` on EVERY macro tick;
 * M_rb = M_node = 64 only gates the held offset/deltas. A decision-aligned
 * replay therefore records `hPrev[32]` (the hidden state BEFORE that macro's
 * policy call) in each decision frame's liveModelInput. TypeScript `private`
 * is compile-time only: the runtime property is named `h` (the default
 * esbuild bundle keeps the property name), so we restore it directly here.
 * shadowNetV2.ts itself is never edited.
 */
export function restoreHiddenStateForReplay(
  engine: ShadowNetV2Engine,
  hPrev: ArrayLike<number>,
): void {
  if (!engine || typeof engine !== 'object') {
    throw new Error('restoreHiddenStateForReplay: engine must be a ShadowNetV2Engine instance');
  }
  if (!hPrev || hPrev.length !== 32) {
    throw new Error(
      `restoreHiddenStateForReplay: hPrev must have length 32 but was ${hPrev ? hPrev.length : 'null/undefined'}`,
    );
  }
  const internal = engine as unknown as { h?: unknown };
  if (!(internal.h instanceof Float64Array) || internal.h.length !== 32) {
    throw new Error(
      'restoreHiddenStateForReplay: engine internal hidden state `h` is not a Float64Array of length 32 (unexpected engine build; property may have been minified)',
    );
  }
  for (let i = 0; i < 32; i++) {
    const v = hPrev[i];
    if (typeof v !== 'number' || !Number.isFinite(v)) {
      throw new Error(
        `restoreHiddenStateForReplay: hPrev[${i}] must be a finite number but was ${String(v)}`,
      );
    }
    internal.h[i] = v;
  }
}

/**
 * Run one live replay decision: restore hPrev, then take a real engine step.
 * The step advances the GRU from hPrev exactly as the original policy call did,
 * and (because a decision tick has tick % 64 === 0) refreshes the held
 * rb offset and node deltas.
 */
export function runLiveReplayDecision(
  engine: ShadowNetV2Engine,
  input: ReplayLiveModelInput,
): StepOutput {
  restoreHiddenStateForReplay(engine, input.hPrev);
  return engine.step({
    tick: input.tick,
    gObs: input.gObs,
    nodeObs: input.nodeObs,
    rbBase: input.rbBase,
    bCap: input.bCap,
    mRb: input.mRb,
    mNode: input.mNode,
    trustRegionOn: input.trustRegionOn,
    knockoutMode: input.knockoutMode,
  });
}
