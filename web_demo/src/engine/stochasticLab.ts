import { SandboxEnv } from './sandboxEnv';
import type {
  BurstWave,
  DeratingWave,
  FaultInjectionState,
  OutageWave,
  SandboxPolicy,
  SandboxTickSnapshot,
  StochasticSchedule,
} from './sandboxEnv';
import type { ShadowRaceSnapshot } from './shadowRace';
import type { KnockoutMode, ShadowNetWeightsJSON } from './types';

export type { BurstWave, DeratingWave, OutageWave, StochasticSchedule };

export type StochasticTier = 'calm' | 'dynamic' | 'storm';

export interface StochasticScenario {
  version: 1;
  tier: StochasticTier;
  seed: number;
  horizonMacroTicks: number;
  N: number;
  cond: 'A' | 'B';
  bCap: number;
  baseRho: number;
  pLoss: number;
  schedule: StochasticSchedule;
  fingerprint: string;
}

export function hashSeedInput(input: string | number): number {
  if (typeof input === 'number') {
    if (Number.isFinite(input) && Number.isInteger(input)) {
      return input >>> 0;
    }
    return hashStringToUint32(String(input));
  }
  const text = String(input).trim();
  if (isDecimalIntegerText(text)) {
    try {
      const value = BigInt(text);
      const masked = value & 0xffffffffn;
      return Number(masked < 0n ? masked + 0x100000000n : masked) >>> 0;
    } catch {
      return Number(text) >>> 0;
    }
  }
  return hashStringToUint32(text);
}

function isDecimalIntegerText(text: string): boolean {
  if (text.length === 0) {
    return false;
  }
  let start = 0;
  if (text[0] === '+' || text[0] === '-') {
    start = 1;
  }
  if (start >= text.length) {
    return false;
  }
  for (let i = start; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code < 48 || code > 57) {
      return false;
    }
  }
  return true;
}

function hashStringToUint32(text: string): number {
  let hash = 2166136261 >>> 0;
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 16777619) >>> 0;
  }
  return hash >>> 0;
}

export function rollFreshSeed(): number {
  let value = 0;
  const cryptoObject = (globalThis as unknown as { crypto?: Crypto }).crypto;
  while (value === 0) {
    if (cryptoObject && typeof cryptoObject.getRandomValues === 'function') {
      value = cryptoObject.getRandomValues(new Uint32Array(1))[0] >>> 0;
    } else {
      value = Math.floor(Math.random() * 4294967296) >>> 0;
    }
  }
  return value >>> 0;
}

interface Rng {
  nextU32: () => number;
  u01: () => number;
  randintIncl: (lo: number, hi: number) => number;
  uniform: (lo: number, hi: number) => number;
}

function createRng(seed: number): Rng {
  let state = seed >>> 0;
  const nextU32 = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (t ^ (t >>> 14)) >>> 0;
  };
  const u01 = (): number => nextU32() / 4294967296;
  const randintIncl = (lo: number, hi: number): number => {
    const low = Math.ceil(lo);
    const high = Math.floor(hi);
    if (high < low) {
      throw new Error(`randintIncl: empty range [${lo}, ${hi}]`);
    }
    return low + Math.floor(u01() * (high - low + 1));
  };
  const uniform = (lo: number, hi: number): number => lo + u01() * (hi - lo);
  return { nextU32, u01, randintIncl, uniform };
}

function round6(value: number): number {
  return Math.round(value * 1000000) / 1000000;
}

function pickKDistinct(rng: Rng, n: number, k: number): number[] {
  if (k < 0 || k > n) {
    throw new Error(`pickKDistinct: k=${k} outside [0, ${n}]`);
  }
  const pool: number[] = [];
  for (let i = 0; i < n; i++) {
    pool.push(i);
  }
  for (let idx = 0; idx < k; idx++) {
    const j = idx + Math.floor(rng.u01() * (n - idx));
    const tmp = pool[idx];
    pool[idx] = pool[j];
    pool[j] = tmp;
  }
  const picked = pool.slice(0, k);
  picked.sort((a, b) => a - b);
  return picked;
}

function pickStart(rng: Rng, horizon: number, length: number, startLo: number): number {
  const startHi = horizon - length;
  if (startHi < 0) {
    throw new Error(`pickStart: length ${length} exceeds horizon ${horizon}`);
  }
  const low = Math.min(startLo, startHi);
  return rng.randintIncl(low, startHi);
}

function drawWindow(
  rng: Rng,
  horizon: number,
  lenLo: number,
  lenHi: number,
  startLo: number,
): { startMacro: number; endMacro: number } {
  const effLenLo = Math.min(lenLo, horizon);
  const effLenHi = Math.min(lenHi, horizon);
  const length = rng.randintIncl(effLenLo, effLenHi);
  const startMacro = pickStart(rng, horizon, length, startLo);
  return { startMacro, endMacro: startMacro + length };
}

function arraysEqual(a: number[], b: number[]): boolean {
  if (a.length !== b.length) {
    return false;
  }
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) {
      return false;
    }
  }
  return true;
}

function differFromPrevious(nodes: number[], previous: number[] | undefined, n: number): number[] {
  if (previous === undefined || !arraysEqual(nodes, previous)) {
    return nodes;
  }
  const copy = [...nodes];
  let replacement = 0;
  while (replacement < n && copy.indexOf(replacement) >= 0) {
    replacement++;
  }
  if (replacement >= n) {
    return nodes;
  }
  copy[copy.length - 1] = replacement;
  copy.sort((a, b) => a - b);
  return copy;
}

function burstActiveAt(schedule: StochasticSchedule, macro: number): boolean {
  for (let w = 0; w < schedule.backlogBurstWaves.length; w++) {
    const wave = schedule.backlogBurstWaves[w];
    if (macro >= wave.startMacro && macro < wave.endMacro) {
      return true;
    }
  }
  return false;
}

function minDeratingAt(schedule: StochasticSchedule, macro: number): number {
  let factor = 1;
  for (let w = 0; w < schedule.deratingWaves.length; w++) {
    const wave = schedule.deratingWaves[w];
    if (macro >= wave.startMacro && macro < wave.endMacro && wave.factor < factor) {
      factor = wave.factor;
    }
  }
  return factor;
}

function guardHolds(baseRho: number, schedule: StochasticSchedule, horizon: number): boolean {
  let loadSum = 0;
  let capSum = 0;
  for (let m = 0; m < horizon; m++) {
    loadSum += baseRho * 120 + (burstActiveAt(schedule, m) ? 30 : 0);
    capSum += 120 * minDeratingAt(schedule, m);
  }
  const meanLoad = loadSum / horizon;
  const meanCap = capSum / horizon;
  return meanLoad < 0.98 * meanCap;
}

interface TierBounds {
  rhoMin: number;
  factorMax: number;
}

function trimLongestBurst(schedule: StochasticSchedule): boolean {
  let bestIndex = -1;
  let bestLength = 4;
  let bestStart = -1;
  for (let w = 0; w < schedule.backlogBurstWaves.length; w++) {
    const wave = schedule.backlogBurstWaves[w];
    const length = wave.endMacro - wave.startMacro;
    if (
      length > 4 &&
      (length > bestLength || (length === bestLength && wave.startMacro > bestStart))
    ) {
      bestIndex = w;
      bestLength = length;
      bestStart = wave.startMacro;
    }
  }
  if (bestIndex < 0) {
    return false;
  }
  const wave = schedule.backlogBurstWaves[bestIndex];
  wave.endMacro -= Math.min(4, wave.endMacro - wave.startMacro - 4);
  return true;
}

function trimLongestDerating(schedule: StochasticSchedule): boolean {
  let bestIndex = -1;
  let bestLength = 4;
  let bestStart = -1;
  for (let w = 0; w < schedule.deratingWaves.length; w++) {
    const wave = schedule.deratingWaves[w];
    const length = wave.endMacro - wave.startMacro;
    if (
      length > 4 &&
      (length > bestLength || (length === bestLength && wave.startMacro > bestStart))
    ) {
      bestIndex = w;
      bestLength = length;
      bestStart = wave.startMacro;
    }
  }
  if (bestIndex < 0) {
    return false;
  }
  const wave = schedule.deratingWaves[bestIndex];
  wave.endMacro -= Math.min(4, wave.endMacro - wave.startMacro - 4);
  return true;
}

function raiseLowDeratingFactor(schedule: StochasticSchedule, factorMax: number): boolean {
  let bestIndex = -1;
  let bestFactor = factorMax;
  for (let w = 0; w < schedule.deratingWaves.length; w++) {
    const wave = schedule.deratingWaves[w];
    if (wave.factor < bestFactor) {
      bestFactor = wave.factor;
      bestIndex = w;
    }
  }
  if (bestIndex < 0) {
    return false;
  }
  const wave = schedule.deratingWaves[bestIndex];
  wave.factor = round6(Math.min(factorMax, wave.factor + 0.02));
  return true;
}

function repairToGuard(
  initialRho: number,
  bounds: TierBounds,
  schedule: StochasticSchedule,
  horizon: number,
): number {
  let baseRho = initialRho;
  while (!guardHolds(baseRho, schedule, horizon) && trimLongestBurst(schedule)) {
    // trim burst duration, preserving every wave
  }
  while (!guardHolds(baseRho, schedule, horizon) && trimLongestDerating(schedule)) {
    // trim derating duration, preserving every wave
  }
  while (!guardHolds(baseRho, schedule, horizon) && raiseLowDeratingFactor(schedule, bounds.factorMax)) {
    // raise the lowest derating factor toward the tier ceiling
  }
  while (!guardHolds(baseRho, schedule, horizon) && baseRho > bounds.rhoMin) {
    baseRho = round6(Math.max(bounds.rhoMin, baseRho - 0.02));
  }
  if (!guardHolds(baseRho, schedule, horizon)) {
    for (let w = 0; w < schedule.backlogBurstWaves.length; w++) {
      const wave = schedule.backlogBurstWaves[w];
      const length = wave.endMacro - wave.startMacro;
      wave.startMacro = 0;
      wave.endMacro = length;
    }
    for (let w = 0; w < schedule.deratingWaves.length; w++) {
      const wave = schedule.deratingWaves[w];
      const length = wave.endMacro - wave.startMacro;
      wave.startMacro = 0;
      wave.endMacro = length;
    }
    while (!guardHolds(baseRho, schedule, horizon) && trimLongestBurst(schedule)) {
      // overlapping burst windows share macros after the shift above
    }
    while (!guardHolds(baseRho, schedule, horizon) && trimLongestDerating(schedule)) {
      // overlapping derating windows share macros after the shift above
    }
    while (!guardHolds(baseRho, schedule, horizon) && raiseLowDeratingFactor(schedule, bounds.factorMax)) {
      // continue raising factors after the shift
    }
    while (!guardHolds(baseRho, schedule, horizon) && baseRho > bounds.rhoMin) {
      baseRho = round6(Math.max(bounds.rhoMin, baseRho - 0.02));
    }
  }
  if (!guardHolds(baseRho, schedule, horizon)) {
    throw new Error(
      `generateStochasticScenario: avg-load guard cannot hold for horizon ${horizon} within tier bounds`,
    );
  }
  return baseRho;
}

function fingerprintFor(
  tier: StochasticTier,
  seed: number,
  horizon: number,
  n: number,
  cond: 'A' | 'B',
  bCap: number,
  baseRho: number,
  pLoss: number,
  schedule: StochasticSchedule,
): string {
  const outageText = schedule.outageWaves
    .map((wave) => `${wave.startMacro}-${wave.endMacro}:${wave.nodes.join(',')}`)
    .join(';');
  const burstText = schedule.backlogBurstWaves
    .map((wave) => `${wave.startMacro}-${wave.endMacro}`)
    .join(';');
  const deratingText = schedule.deratingWaves
    .map((wave) => `${wave.startMacro}-${wave.endMacro}@${wave.factor.toFixed(4)}`)
    .join(';');
  const canonical = [
    'v21s1',
    tier,
    String(seed),
    String(n),
    cond,
    String(bCap),
    baseRho.toFixed(6),
    pLoss.toFixed(6),
    String(horizon),
    outageText,
    burstText,
    deratingText,
  ].join('|');
  let hash = 2166136261 >>> 0;
  for (let i = 0; i < canonical.length; i++) {
    hash ^= canonical.charCodeAt(i);
    hash = Math.imul(hash, 16777619) >>> 0;
  }
  const hex = (hash >>> 0).toString(16).padStart(8, '0');
  return `${canonical}|fp=${hex}`;
}

export function generateStochasticScenario(
  tier: StochasticTier,
  seed: number | string,
  horizonMacroTicks?: number,
): StochasticScenario {
  if (tier !== 'calm' && tier !== 'dynamic' && tier !== 'storm') {
    throw new Error(`generateStochasticScenario: unknown tier '${String(tier)}'`);
  }
  if (
    horizonMacroTicks !== undefined &&
    (!Number.isInteger(horizonMacroTicks) || horizonMacroTicks < 1)
  ) {
    throw new Error(
      `generateStochasticScenario: horizonMacroTicks must be an integer >= 1 but was ${String(horizonMacroTicks)}`,
    );
  }
  const horizon = horizonMacroTicks === undefined ? 192 : horizonMacroTicks;
  const seedNorm = hashSeedInput(seed);
  const rng = createRng((seedNorm ^ 0xa53a9d01) >>> 0);

  let n = 0;
  let cond: 'A' | 'B' = 'B';
  let bCap = 0;
  let baseRho = 0;
  let pLoss = 0;
  let bounds: TierBounds = { rhoMin: 0.48, factorMax: 1 };

  if (tier === 'calm') {
    n = rng.randintIncl(8, 20);
    cond = rng.u01() < 0.5 ? 'A' : 'B';
    bCap = rng.randintIncl(2000, 3500);
    baseRho = round6(rng.uniform(0.48, 0.66));
    pLoss = round6(rng.uniform(0.0, 0.04));
    bounds = { rhoMin: 0.48, factorMax: 1 };
  } else if (tier === 'dynamic') {
    n = rng.randintIncl(12, 36);
    cond = rng.u01() < 0.5 ? 'A' : 'B';
    bCap = rng.randintIncl(1600, 2600);
    baseRho = round6(rng.uniform(0.7, 0.84));
    pLoss = round6(rng.uniform(0.05, 0.14));
    bounds = { rhoMin: 0.7, factorMax: 0.92 };
  } else {
    n = rng.randintIncl(24, 64);
    cond = 'B';
    bCap = rng.randintIncl(1200, 2200);
    baseRho = round6(rng.uniform(0.72, 0.86));
    pLoss = round6(rng.uniform(0.15, 0.28));
    bounds = { rhoMin: 0.72, factorMax: 0.78 };
  }

  const outageWaves: OutageWave[] = [];
  if (tier === 'calm') {
    const count = rng.u01() < 0.5 ? 0 : 1;
    if (count === 1) {
      const node = rng.randintIncl(0, n - 1);
      const win = drawWindow(rng, horizon, 4, 12, 16);
      outageWaves.push({ startMacro: win.startMacro, endMacro: win.endMacro, nodes: [node] });
    }
  } else if (tier === 'dynamic') {
    const count = rng.randintIncl(2, 4);
    let previous: number[] | undefined;
    const maxSize = Math.max(1, Math.round(n * 0.12));
    for (let w = 0; w < count; w++) {
      const size = rng.randintIncl(1, maxSize);
      let nodes = pickKDistinct(rng, n, size);
      nodes = differFromPrevious(nodes, previous, n);
      previous = nodes;
      const win = drawWindow(rng, horizon, 6, 20, 16);
      outageWaves.push({ startMacro: win.startMacro, endMacro: win.endMacro, nodes });
    }
  } else {
    // Storm tier: bounded periodic rotating outage storm. Short waves (3-5
    // macro ticks) keep 15-28% of nodes down as a contiguous block that
    // rotates by its own width every wave, so every node cycles through
    // outage and recovery; the outage set is always bounded and the storm
    // stays periodic across the whole horizon.
    const subLen = rng.randintIncl(3, 5);
    const startOffset = rng.randintIncl(0, subLen - 1);
    const sizeLo = Math.ceil(0.15 * n);
    const sizeHi = Math.floor(0.28 * n);
    let phase = rng.randintIncl(0, n - 1);
    for (let s = startOffset; s + subLen <= horizon; s += subLen) {
      const size = rng.randintIncl(sizeLo, sizeHi);
      const nodes: number[] = [];
      for (let j = 0; j < size; j++) {
        nodes.push((phase + j) % n);
      }
      nodes.sort((a, b) => a - b);
      phase = (phase + size) % n;
      outageWaves.push({ startMacro: s, endMacro: s + subLen, nodes });
    }
  }

  const backlogBurstWaves: BurstWave[] = [];
  if (tier === 'calm') {
    const count = rng.u01() < 0.7 ? 0 : 1;
    for (let w = 0; w < count; w++) {
      const win = drawWindow(rng, horizon, 8, 24, 16);
      backlogBurstWaves.push({ startMacro: win.startMacro, endMacro: win.endMacro });
    }
  } else if (tier === 'dynamic') {
    const count = rng.randintIncl(2, 3);
    for (let w = 0; w < count; w++) {
      const win = drawWindow(rng, horizon, 12, 32, 16);
      backlogBurstWaves.push({ startMacro: win.startMacro, endMacro: win.endMacro });
    }
  } else {
    // Storm tier: heavy bounded periodic backlog-burst pulses with recovery
    // gaps (3-4 macro ticks ON, 5-7 macro ticks OFF, randomized phase).
    const onLen = rng.randintIncl(3, 4);
    const offLen = rng.randintIncl(5, 7);
    const offset = rng.randintIncl(0, onLen + offLen - 1);
    for (let s = offset; s + onLen <= horizon; s += onLen + offLen) {
      backlogBurstWaves.push({ startMacro: s, endMacro: s + onLen });
    }
  }

  const deratingWaves: DeratingWave[] = [];
  if (tier === 'dynamic') {
    const count = rng.randintIncl(2, 3);
    for (let w = 0; w < count; w++) {
      const win = drawWindow(rng, horizon, 16, 40, 16);
      const factor = round6(rng.uniform(0.78, 0.92));
      deratingWaves.push({ startMacro: win.startMacro, endMacro: win.endMacro, factor });
    }
  } else if (tier === 'storm') {
    // Storm tier: bounded bandwidth-derating pulses with long recovery gaps
    // (2-3 macro ticks ON, 12-16 macro ticks OFF, factor in [0.58, 0.78]).
    const onLen = rng.randintIncl(2, 3);
    const offLen = rng.randintIncl(12, 16);
    const offset = rng.randintIncl(0, 5);
    for (let s = offset; s + onLen <= horizon; s += onLen + offLen) {
      const factor = round6(rng.uniform(0.58, 0.78));
      deratingWaves.push({ startMacro: s, endMacro: s + onLen, factor });
    }
  }

  outageWaves.sort((a, b) => a.startMacro - b.startMacro || a.endMacro - b.endMacro);
  backlogBurstWaves.sort((a, b) => a.startMacro - b.startMacro || a.endMacro - b.endMacro);
  deratingWaves.sort((a, b) => a.startMacro - b.startMacro || a.endMacro - b.endMacro);

  const schedule: StochasticSchedule = { outageWaves, backlogBurstWaves, deratingWaves };
  baseRho = repairToGuard(baseRho, bounds, schedule, horizon);

  const fingerprint = fingerprintFor(tier, seedNorm, horizon, n, cond, bCap, baseRho, pLoss, schedule);

  return {
    version: 1,
    tier,
    seed: seedNorm,
    horizonMacroTicks: horizon,
    N: n,
    cond,
    bCap,
    baseRho,
    pLoss,
    schedule,
    fingerprint,
  };
}

function scrambleFlatInPlace(flat: number[], rng: Rng): void {
  for (let i = flat.length - 1; i > 0; i--) {
    const j = Math.floor(rng.u01() * (i + 1));
    const tmp = flat[i];
    flat[i] = flat[j];
    flat[j] = tmp;
  }
  for (let i = 0; i < flat.length; i++) {
    const flip = rng.u01() < 0.5;
    if (flip && flat[i] !== 0) {
      flat[i] = -flat[i];
    }
  }
}

function scrambleArrayInPlace(arr: number[] | number[][], rng: Rng): void {
  const first: unknown = arr.length > 0 ? arr[0] : undefined;
  if (Array.isArray(first)) {
    const matrix = arr as number[][];
    const flat: number[] = [];
    for (let r = 0; r < matrix.length; r++) {
      for (let c = 0; c < matrix[r].length; c++) {
        flat.push(matrix[r][c]);
      }
    }
    scrambleFlatInPlace(flat, rng);
    let pos = 0;
    for (let r = 0; r < matrix.length; r++) {
      for (let c = 0; c < matrix[r].length; c++) {
        matrix[r][c] = flat[pos];
        pos++;
      }
    }
  } else {
    const vector = arr as number[];
    const flat = [...vector];
    scrambleFlatInPlace(flat, rng);
    for (let i = 0; i < vector.length; i++) {
      vector[i] = flat[i];
    }
  }
}

export function createScrambledWeights(weights: ShadowNetWeightsJSON, seed: number): ShadowNetWeightsJSON {
  if (!weights || typeof weights !== 'object') {
    throw new Error('createScrambledWeights: weights must be an object');
  }
  const originalSha = weights.sha256_self;
  const cloned = JSON.parse(JSON.stringify(weights)) as ShadowNetWeightsJSON;
  const seedNorm = seed >>> 0;
  const rng = createRng((seedNorm ^ 0x5c7a9b3d) >>> 0);
  const arrays: Array<number[] | number[][]> = [
    cloned.gru.W_ir,
    cloned.gru.b_ir,
    cloned.gru.W_hr,
    cloned.gru.b_hr,
    cloned.gru.W_iz,
    cloned.gru.b_iz,
    cloned.gru.W_hz,
    cloned.gru.b_hz,
    cloned.gru.W_in,
    cloned.gru.b_in,
    cloned.gru.W_hn,
    cloned.gru.b_hn,
    cloned.head_rb.W,
    cloned.head_rb.b,
    cloned.head_ctx.W,
    cloned.head_ctx.b,
    cloned.node_mlp.W1,
    cloned.node_mlp.b1,
    cloned.node_mlp.W2,
    cloned.node_mlp.b2,
  ];
  for (let a = 0; a < arrays.length; a++) {
    scrambleArrayInPlace(arrays[a], rng);
  }
  cloned.sha256_self = `${String(originalSha).slice(0, 16)}:scrambled:${seedNorm.toString(16)}`;
  cloned.metadata = {
    ...(weights.metadata ?? {}),
    scrambled: {
      seed: seedNorm,
      algorithm: 'per-array-fisher-yates+sign-flip-v1',
      baseSha256: originalSha,
    },
  };
  return cloned;
}

export type TrialComparator = 'fixed_c2' | 'rpq' | 'v22c_trust_off' | 'scrambled_v22c' | 'v22c_m1';

export interface LabPolicySpec {
  policy: SandboxPolicy;
  label?: string;
  trustRegionOn?: boolean;
  knockoutMode?: KnockoutMode;
  weights?: ShadowNetWeightsJSON;
}

const TRIAL_COMPARATORS: ReadonlyArray<TrialComparator> = [
  'fixed_c2',
  'rpq',
  'v22c_trust_off',
  'scrambled_v22c',
  'v22c_m1',
];

function isTrialComparator(value: string): value is TrialComparator {
  return TRIAL_COMPARATORS.indexOf(value as TrialComparator) >= 0;
}

export function comparatorPolicySpecs(
  comparator: TrialComparator,
  weights: ShadowNetWeightsJSON,
  seed: number,
): { left: LabPolicySpec; right: LabPolicySpec } {
  if (!isTrialComparator(comparator)) {
    throw new Error(`comparatorPolicySpecs: unknown comparator '${String(comparator)}'`);
  }
  if (!weights || typeof weights !== 'object') {
    throw new Error('comparatorPolicySpecs: weights must be an object');
  }
  const right: LabPolicySpec = {
    policy: 'v22c_cm64',
    label: 'V2.2c (M=64)',
    trustRegionOn: true,
    knockoutMode: 'full',
    weights,
  };
  let left: LabPolicySpec;
  if (comparator === 'fixed_c2') {
    left = { policy: 'fixed_c2', label: 'Fixed-C2' };
  } else if (comparator === 'rpq') {
    left = { policy: 'rpq', label: 'RPQ' };
  } else if (comparator === 'v22c_trust_off') {
    left = { policy: 'v22c_cm64', label: 'V2.2c Trust-OFF', trustRegionOn: false, weights };
  } else if (comparator === 'scrambled_v22c') {
    left = {
      policy: 'v22c_cm64',
      label: 'Scrambled Weights (6,023)',
      trustRegionOn: true,
      weights: createScrambledWeights(weights, (seed ^ 0x9e3779b9) >>> 0),
    };
  } else {
    left = { policy: 'v22c_m1', label: 'V2.2c (M=1)', trustRegionOn: true, weights };
  }
  return { left, right };
}

function cloneFaults(faults: Partial<FaultInjectionState>): Partial<FaultInjectionState> {
  const copy: Partial<FaultInjectionState> = { ...faults };
  if (faults.outageNodes !== undefined) {
    copy.outageNodes = [...faults.outageNodes];
  }
  return copy;
}

function inferComparator(
  leftSpec: LabPolicySpec,
  leftWeights: ShadowNetWeightsJSON | undefined,
): TrialComparator {
  if (leftSpec.policy === 'fixed_c2') {
    return 'fixed_c2';
  }
  if (leftSpec.policy === 'rpq') {
    return 'rpq';
  }
  if (leftSpec.policy === 'v22c_m1') {
    return 'v22c_m1';
  }
  if (leftSpec.trustRegionOn === false) {
    return 'v22c_trust_off';
  }
  const meta = leftWeights?.metadata?.['scrambled'];
  const sha = leftWeights?.sha256_self ?? '';
  if (meta !== undefined || sha.indexOf(':scrambled:') >= 0) {
    return 'scrambled_v22c';
  }
  return 'scrambled_v22c';
}

export class StochasticRaceRunner {
  readonly left: SandboxEnv;
  readonly right: SandboxEnv;
  readonly scenario: StochasticScenario;
  readonly comparator: TrialComparator;

  private readonly leftSpec: LabPolicySpec;
  private readonly rightSpec: LabPolicySpec;
  private readonly leftWeights: ShadowNetWeightsJSON | undefined;
  private readonly rightWeights: ShadowNetWeightsJSON | undefined;
  private readonly initialFaults: Partial<FaultInjectionState> | undefined;

  constructor(
    leftSpec: LabPolicySpec,
    rightSpec: LabPolicySpec,
    scenario: StochasticScenario,
    leftWeights?: ShadowNetWeightsJSON,
    rightWeights?: ShadowNetWeightsJSON,
    manualFaults?: Partial<FaultInjectionState>,
    comparator?: TrialComparator,
  ) {
    if (!leftSpec || typeof leftSpec !== 'object') {
      throw new Error('StochasticRaceRunner: left policy spec must be an object');
    }
    if (!rightSpec || typeof rightSpec !== 'object') {
      throw new Error('StochasticRaceRunner: right policy spec must be an object');
    }
    if (!scenario || typeof scenario !== 'object') {
      throw new Error('StochasticRaceRunner: scenario must be an object');
    }
    this.scenario = scenario;
    this.leftSpec = { ...leftSpec };
    this.rightSpec = { ...rightSpec };
    this.leftWeights = leftWeights !== undefined ? leftWeights : leftSpec.weights;
    this.rightWeights = rightWeights !== undefined ? rightWeights : rightSpec.weights;
    this.initialFaults = manualFaults === undefined ? undefined : cloneFaults(manualFaults);
    this.comparator = comparator !== undefined ? comparator : inferComparator(this.leftSpec, this.leftWeights);
    const pair = this.buildPair();
    this.left = pair.left;
    this.right = pair.right;
    this.applyInitialFaults();
  }

  private buildPair(): { left: SandboxEnv; right: SandboxEnv } {
    const scenario = this.scenario;
    const makeEnv = (spec: LabPolicySpec, weights: ShadowNetWeightsJSON | undefined): SandboxEnv => {
      const config: ConstructorParameters<typeof SandboxEnv>[0] = {
        N: scenario.N,
        cond: scenario.cond,
        bCap: scenario.bCap,
        baseRho: scenario.baseRho,
        telemetryNoiseG14: scenario.pLoss,
        seed: scenario.seed,
        stochasticSchedule: scenario.schedule,
        policy: spec.policy,
        trustRegionOn: spec.trustRegionOn,
        knockoutMode: spec.knockoutMode,
      };
      if (weights !== undefined) {
        config.weights = weights;
      }
      return new SandboxEnv(config);
    };
    return {
      left: makeEnv(this.leftSpec, this.leftWeights),
      right: makeEnv(this.rightSpec, this.rightWeights),
    };
  }

  private applyInitialFaults(): void {
    if (this.initialFaults !== undefined) {
      this.left.setFaults(cloneFaults(this.initialFaults));
      this.right.setFaults(cloneFaults(this.initialFaults));
    }
  }

  get tick(): number {
    return this.left.tick;
  }

  stepOneTick(): ShadowRaceSnapshot {
    const leftSnap = this.left.stepTick();
    const rightSnap = this.right.stepTick();
    if (leftSnap.tick !== rightSnap.tick) {
      throw new Error(
        `StochasticRaceRunner: env ticks diverged (left ${leftSnap.tick} vs right ${rightSnap.tick})`,
      );
    }
    return {
      tick: leftSnap.tick,
      left: leftSnap,
      right: rightSnap,
      deltaSlaRightMinusLeft: rightSnap.cumSla - leftSnap.cumSla,
      deltaWorstAge: rightSnap.worstAge - leftSnap.worstAge,
    };
  }

  stepTicks(k: number): ShadowRaceSnapshot {
    if (!Number.isInteger(k) || k < 1) {
      throw new Error(`StochasticRaceRunner.stepTicks: k must be an integer >= 1 but was ${String(k)}`);
    }
    let snap: ShadowRaceSnapshot | null = null;
    for (let i = 0; i < k; i++) {
      snap = this.stepOneTick();
    }
    return snap as ShadowRaceSnapshot;
  }

  setFaults(faults: Partial<FaultInjectionState>): void {
    this.left.setFaults(faults);
    this.right.setFaults(faults);
  }

  getFaults(): FaultInjectionState {
    return this.left.getFaults();
  }

  reset(): void {
    const pair = this.buildPair();
    const mutable = this as unknown as { left: SandboxEnv; right: SandboxEnv };
    mutable.left = pair.left;
    mutable.right = pair.right;
    this.applyInitialFaults();
  }
}

export function createStochasticRace(
  scenario: StochasticScenario,
  comparator: TrialComparator,
  weights: ShadowNetWeightsJSON,
  faults?: Partial<FaultInjectionState>,
): StochasticRaceRunner {
  if (!scenario || typeof scenario !== 'object') {
    throw new Error('createStochasticRace: scenario must be an object');
  }
  const specs = comparatorPolicySpecs(comparator, weights, scenario.seed);
  return new StochasticRaceRunner(
    specs.left,
    specs.right,
    scenario,
    specs.left.weights,
    specs.right.weights,
    faults,
    comparator,
  );
}

export interface SingleSeedRow {
  seed: number;
  tier: StochasticTier;
  N: number;
  cond: 'A' | 'B';
  bCap: number;
  pLoss: number;
  leftSla: number;
  rightSla: number;
  deltaSla: number;
  winner: 'right' | 'left' | 'tie';
  invariantViolations: number;
}

export interface MultiSeedAggregate {
  count: number;
  wins: number;
  ties: number;
  losses: number;
  winRate: number;
  meanDeltaSla: number;
  medianDeltaSla: number;
  bestSeed: number;
  worstSeed: number;
  elapsedMs: number;
  totalViolations: number;
}

export interface MultiSeedTrialResult {
  tier: StochasticTier;
  comparator: TrialComparator;
  ticks: number;
  rows: SingleSeedRow[];
  aggregate: MultiSeedAggregate;
}

export interface MultiSeedTrialArgs {
  tier: StochasticTier;
  seedStart: number;
  count?: number;
  ticks?: number;
  comparator?: TrialComparator;
  weights: ShadowNetWeightsJSON;
  onProgress?: (done: number, total: number) => void;
  signal?: AbortSignal;
}

function isFiniteSnapshot(snap: SandboxTickSnapshot): boolean {
  if (!Number.isFinite(snap.cumSla) || !Number.isFinite(snap.rbEff)) {
    return false;
  }
  const pillars = snap.cumPillars;
  if (
    !Number.isFinite(pillars.fresh) ||
    !Number.isFinite(pillars.back) ||
    !Number.isFinite(pillars.plrOff) ||
    !Number.isFinite(pillars.plrOn) ||
    !Number.isFinite(pillars.undel)
  ) {
    return false;
  }
  for (let i = 0; i < snap.qFresh.length; i++) {
    if (!Number.isFinite(snap.qFresh[i])) {
      return false;
    }
  }
  for (let i = 0; i < snap.qBack.length; i++) {
    if (!Number.isFinite(snap.qBack[i])) {
      return false;
    }
  }
  return true;
}

function hasNegativeQueue(snap: SandboxTickSnapshot): boolean {
  for (let i = 0; i < snap.qFresh.length; i++) {
    if (snap.qFresh[i] < -1e-9) {
      return true;
    }
  }
  for (let i = 0; i < snap.qBack.length; i++) {
    if (snap.qBack[i] < -1e-9) {
      return true;
    }
  }
  return false;
}

function hasPillarDrift(snap: SandboxTickSnapshot): boolean {
  const pillars = snap.cumPillars;
  const sum = pillars.fresh + pillars.back + pillars.plrOff + pillars.plrOn + pillars.undel;
  return Math.abs(sum - snap.cumSla) > 1e-6;
}

function hasTrustViolation(snap: SandboxTickSnapshot): boolean {
  if (snap.policy !== 'v22c_cm64' && snap.policy !== 'v22c_m1') {
    return false;
  }
  return snap.rbEff < snap.trustLow - 1e-9 || snap.rbEff > snap.trustHigh + 1e-9;
}

function arraysDiffer(a: number[], b: number[]): boolean {
  if (a.length !== b.length) {
    return true;
  }
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) {
      return true;
    }
  }
  return false;
}

function countTickViolations(left: SandboxTickSnapshot, right: SandboxTickSnapshot): number {
  let violations = 0;
  if (!isFiniteSnapshot(left) || !isFiniteSnapshot(right)) {
    violations++;
  }
  if (hasNegativeQueue(left) || hasNegativeQueue(right)) {
    violations++;
  }
  if (hasPillarDrift(left) || hasPillarDrift(right)) {
    violations++;
  }
  if (hasTrustViolation(left) || hasTrustViolation(right)) {
    violations++;
  }
  const crnMismatch =
    left.freshArrival !== right.freshArrival ||
    left.backfillArrival !== right.backfillArrival ||
    left.g14Rate !== right.g14Rate ||
    arraysDiffer(left.trueOutageMask, right.trueOutageMask) ||
    arraysDiffer(left.believedOutageMask, right.believedOutageMask) ||
    arraysDiffer(left.trueCapRatio, right.trueCapRatio);
  if (crnMismatch) {
    violations++;
  }
  return violations;
}

export function runSingleSeedTrial(
  scenario: StochasticScenario,
  leftSpec: LabPolicySpec,
  rightSpec: LabPolicySpec,
  ticks: number = scenario.horizonMacroTicks,
): SingleSeedRow {
  if (!scenario || typeof scenario !== 'object') {
    throw new Error('runSingleSeedTrial: scenario must be an object');
  }
  if (!Number.isInteger(ticks) || ticks < 1) {
    throw new Error(`runSingleSeedTrial: ticks must be an integer >= 1 but was ${String(ticks)}`);
  }
  const runner = new StochasticRaceRunner(leftSpec, rightSpec, scenario, leftSpec.weights, rightSpec.weights);
  let violations = 0;
  let finalSnap: ShadowRaceSnapshot | null = null;
  for (let t = 0; t < ticks; t++) {
    const snap = runner.stepOneTick();
    finalSnap = snap;
    violations += countTickViolations(snap.left, snap.right);
  }
  const done = finalSnap as ShadowRaceSnapshot;
  const leftSla = done.left.cumSla;
  const rightSla = done.right.cumSla;
  const deltaSla = rightSla - leftSla;
  const winner: 'right' | 'left' | 'tie' = deltaSla < -1e-12 ? 'right' : deltaSla > 1e-12 ? 'left' : 'tie';
  return {
    seed: scenario.seed,
    tier: scenario.tier,
    N: scenario.N,
    cond: scenario.cond,
    bCap: scenario.bCap,
    pLoss: scenario.pLoss,
    leftSla,
    rightSla,
    deltaSla,
    winner,
    invariantViolations: violations,
  };
}

function runOneTrialSeed(
  tier: StochasticTier,
  seed: number,
  comparator: TrialComparator,
  weights: ShadowNetWeightsJSON,
  ticks: number,
): SingleSeedRow {
  const scenario = generateStochasticScenario(tier, seed);
  const specs = comparatorPolicySpecs(comparator, weights, scenario.seed);
  return runSingleSeedTrial(scenario, specs.left, specs.right, ticks);
}

interface NormalizedTrialArgs {
  tier: StochasticTier;
  seedStartNorm: number;
  count: number;
  ticks: number;
  comparator: TrialComparator;
  weights: ShadowNetWeightsJSON;
  onProgress?: (done: number, total: number) => void;
  signal?: AbortSignal;
}

function normalizeTrialArgs(args: MultiSeedTrialArgs): NormalizedTrialArgs {
  if (!args || typeof args !== 'object') {
    throw new Error('runMultiSeedTrial: args must be an object');
  }
  if (args.tier !== 'calm' && args.tier !== 'dynamic' && args.tier !== 'storm') {
    throw new Error(`runMultiSeedTrial: unknown tier '${String(args.tier)}'`);
  }
  const count = args.count === undefined ? 10 : args.count;
  if (!Number.isInteger(count) || count < 1 || count > 50) {
    throw new Error(`runMultiSeedTrial: count must be an integer in [1, 50] but was ${String(count)}`);
  }
  const ticks = args.ticks === undefined ? 192 : args.ticks;
  if (!Number.isInteger(ticks) || ticks < 1) {
    throw new Error(`runMultiSeedTrial: ticks must be an integer >= 1 but was ${String(ticks)}`);
  }
  const comparator = args.comparator === undefined ? 'fixed_c2' : args.comparator;
  if (!isTrialComparator(comparator)) {
    throw new Error(`runMultiSeedTrial: unknown comparator '${String(comparator)}'`);
  }
  if (!args.weights || typeof args.weights !== 'object') {
    throw new Error('runMultiSeedTrial: weights must be an object');
  }
  const seedStartValue: unknown = args.seedStart;
  if (typeof seedStartValue === 'number' && Number.isFinite(seedStartValue)) {
    // numeric seed start: normalised below via hashSeedInput
  } else if (typeof seedStartValue === 'string' && seedStartValue.trim().length > 0) {
    // string seed start: normalised below via hashSeedInput
  } else {
    throw new Error(`runMultiSeedTrial: seedStart must be a finite number or non-empty string but was ${String(seedStartValue)}`);
  }
  return {
    tier: args.tier,
    seedStartNorm: hashSeedInput(args.seedStart),
    count,
    ticks,
    comparator,
    weights: args.weights,
    onProgress: args.onProgress,
    signal: args.signal,
  };
}

function buildAggregate(rows: SingleSeedRow[], elapsedMs: number): MultiSeedAggregate {
  const count = rows.length;
  let wins = 0;
  let ties = 0;
  let losses = 0;
  let totalViolations = 0;
  let deltaSum = 0;
  let bestSeed = rows[0].seed;
  let bestDelta = rows[0].deltaSla;
  let worstSeed = rows[0].seed;
  let worstDelta = rows[0].deltaSla;
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    if (row.winner === 'right') {
      wins++;
    } else if (row.winner === 'left') {
      losses++;
    } else {
      ties++;
    }
    totalViolations += row.invariantViolations;
    deltaSum += row.deltaSla;
    if (row.deltaSla < bestDelta || (row.deltaSla === bestDelta && row.seed < bestSeed)) {
      bestDelta = row.deltaSla;
      bestSeed = row.seed;
    }
    if (row.deltaSla > worstDelta || (row.deltaSla === worstDelta && row.seed < worstSeed)) {
      worstDelta = row.deltaSla;
      worstSeed = row.seed;
    }
  }
  const sortedDeltas = rows.map((row) => row.deltaSla);
  sortedDeltas.sort((a, b) => a - b);
  let medianDeltaSla = 0;
  if (count % 2 === 1) {
    medianDeltaSla = sortedDeltas[Math.floor(count / 2)];
  } else {
    medianDeltaSla = (sortedDeltas[count / 2 - 1] + sortedDeltas[count / 2]) / 2;
  }
  return {
    count,
    wins,
    ties,
    losses,
    winRate: count > 0 ? wins / count : 0,
    meanDeltaSla: count > 0 ? deltaSum / count : 0,
    medianDeltaSla,
    bestSeed,
    worstSeed,
    elapsedMs,
    totalViolations,
  };
}

export function runMultiSeedTrialSync(args: MultiSeedTrialArgs): MultiSeedTrialResult {
  const norm = normalizeTrialArgs(args);
  const startedAt = performance.now();
  const rows: SingleSeedRow[] = [];
  for (let i = 0; i < norm.count; i++) {
    const seed = (norm.seedStartNorm + i) >>> 0;
    rows.push(runOneTrialSeed(norm.tier, seed, norm.comparator, norm.weights, norm.ticks));
  }
  const elapsedMs = performance.now() - startedAt;
  return {
    tier: norm.tier,
    comparator: norm.comparator,
    ticks: norm.ticks,
    rows,
    aggregate: buildAggregate(rows, elapsedMs),
  };
}

export async function runMultiSeedTrialAsync(args: MultiSeedTrialArgs): Promise<MultiSeedTrialResult> {
  const norm = normalizeTrialArgs(args);
  const startedAt = performance.now();
  const rows: SingleSeedRow[] = [];
  for (let i = 0; i < norm.count; i++) {
    if (norm.signal !== undefined && norm.signal.aborted) {
      throw new Error('runMultiSeedTrialAsync: trial aborted');
    }
    const seed = (norm.seedStartNorm + i) >>> 0;
    rows.push(runOneTrialSeed(norm.tier, seed, norm.comparator, norm.weights, norm.ticks));
    if (norm.onProgress !== undefined) {
      norm.onProgress(i + 1, norm.count);
    }
    if (i < norm.count - 1) {
      await new Promise<void>((resolve) => {
        setTimeout(resolve, 0);
      });
    }
  }
  const elapsedMs = performance.now() - startedAt;
  return {
    tier: norm.tier,
    comparator: norm.comparator,
    ticks: norm.ticks,
    rows,
    aggregate: buildAggregate(rows, elapsedMs),
  };
}

export type StochasticScenarioSpec = StochasticScenario;

export interface ScenarioInputPreview {
  horizonTicks: number;
  bucketCount: number;
  points: number[];
  outageFractions: number[];
  outageCount: number;
  peakSimultaneousDownNodes: number;
  burstCount: number;
  deratingCount: number;
  outageSpans: Array<[number, number, number]>;
  burstSpans: Array<[number, number]>;
  deratingSpans: Array<[number, number, number]>;
  scheduleSummary: string;
  counts: {
    outageWaves: number;
    burstWaves: number;
    deratingWaves: number;
    outageMacros: number;
    burstMacros: number;
    deratingMacros: number;
    outageNodeMacros: number;
    peakSimultaneousDownNodes: number;
  };
  summary: {
    tier: StochasticTier;
    seed: number;
    N: number;
    cond: 'A' | 'B';
    bCap: number;
    baseRho: number;
    pLoss: number;
    meanLoad: number;
    peakLoad: number;
    outageFrac: number;
    burstFrac: number;
    minDeratingFactor: number;
  };
  fingerprintTail: string;
}

export function buildScenarioInputPreview(
  spec: StochasticScenario,
  horizonTicks = 192,
): ScenarioInputPreview {
  if (!Number.isInteger(horizonTicks) || horizonTicks < 1) {
    throw new Error(
      `buildScenarioInputPreview: horizonTicks must be an integer >= 1 but was ${String(horizonTicks)}`,
    );
  }
  if (!spec || typeof spec !== 'object') {
    throw new Error('buildScenarioInputPreview: spec must be an object');
  }
  const horizon = horizonTicks;
  const clamp01 = (value: number): number =>
    Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0;
  const n = spec.N;
  const schedule = spec.schedule;
  const outageSource =
    schedule && Array.isArray(schedule.outageWaves) ? schedule.outageWaves : [];
  const burstSource =
    schedule && Array.isArray(schedule.backlogBurstWaves) ? schedule.backlogBurstWaves : [];
  const deratingSource =
    schedule && Array.isArray(schedule.deratingWaves) ? schedule.deratingWaves : [];

  const outageClamped: Array<{ start: number; end: number; nodes: number[] }> = [];
  for (let w = 0; w < outageSource.length; w++) {
    const wave = outageSource[w];
    if (!wave || typeof wave !== 'object') {
      continue;
    }
    if (!Number.isFinite(wave.startMacro) || !Number.isFinite(wave.endMacro)) {
      continue;
    }
    const start = Math.min(horizon, Math.max(0, wave.startMacro));
    const end = Math.min(horizon, Math.max(0, wave.endMacro));
    if (!(end > start)) {
      continue;
    }
    const nodes: number[] = [];
    if (Array.isArray(wave.nodes)) {
      for (let k = 0; k < wave.nodes.length; k++) {
        const node = wave.nodes[k];
        if (
          Number.isInteger(node) &&
          node >= 0 &&
          node < n &&
          nodes.indexOf(node) < 0
        ) {
          nodes.push(node);
        }
      }
    }
    nodes.sort((a, b) => a - b);
    outageClamped.push({ start, end, nodes });
  }
  outageClamped.sort((a, b) => a.start - b.start || a.end - b.end);

  const burstClamped: Array<{ start: number; end: number }> = [];
  for (let w = 0; w < burstSource.length; w++) {
    const wave = burstSource[w];
    if (!wave || typeof wave !== 'object') {
      continue;
    }
    if (!Number.isFinite(wave.startMacro) || !Number.isFinite(wave.endMacro)) {
      continue;
    }
    const start = Math.min(horizon, Math.max(0, wave.startMacro));
    const end = Math.min(horizon, Math.max(0, wave.endMacro));
    if (!(end > start)) {
      continue;
    }
    burstClamped.push({ start, end });
  }
  burstClamped.sort((a, b) => a.start - b.start || a.end - b.end);

  const deratingClamped: Array<{ start: number; end: number; factor: number }> = [];
  for (let w = 0; w < deratingSource.length; w++) {
    const wave = deratingSource[w];
    if (!wave || typeof wave !== 'object') {
      continue;
    }
    if (!Number.isFinite(wave.startMacro) || !Number.isFinite(wave.endMacro)) {
      continue;
    }
    const start = Math.min(horizon, Math.max(0, wave.startMacro));
    const end = Math.min(horizon, Math.max(0, wave.endMacro));
    if (!(end > start)) {
      continue;
    }
    deratingClamped.push({ start, end, factor: wave.factor });
  }
  deratingClamped.sort((a, b) => a.start - b.start || a.end - b.end);

  const rawValues = new Array<number>(horizon);
  const downFracs = new Array<number>(horizon);
  let outageMacros = 0;
  let burstMacros = 0;
  let deratingMacros = 0;
  let outageNodeMacros = 0;
  let peakSimultaneousDownNodes = 0;
  let sumRaw = 0;
  let peakLoad = 0;
  let hasPeakLoad = false;
  let minDeratingFactor = 1;
  for (let m = 0; m < horizon; m++) {
    let burst = false;
    for (let w = 0; w < burstClamped.length; w++) {
      if (m >= burstClamped[w].start && m < burstClamped[w].end) {
        burst = true;
        break;
      }
    }
    let derate = 1;
    let deratingCovered = false;
    for (let w = 0; w < deratingClamped.length; w++) {
      const wave = deratingClamped[w];
      if (m >= wave.start && m < wave.end) {
        deratingCovered = true;
        if (Number.isFinite(wave.factor) && wave.factor < derate) {
          derate = wave.factor;
        }
      }
    }
    let outageCovered = false;
    const downSet: number[] = [];
    for (let w = 0; w < outageClamped.length; w++) {
      const wave = outageClamped[w];
      if (m >= wave.start && m < wave.end) {
        outageCovered = true;
        for (let k = 0; k < wave.nodes.length; k++) {
          const node = wave.nodes[k];
          if (downSet.indexOf(node) < 0) {
            downSet.push(node);
          }
        }
      }
    }
    const downCount = downSet.length;
    const downFrac = Number.isFinite(n) && n > 0 ? downCount / n : 0;
    if (outageCovered) {
      outageMacros++;
    }
    if (burst) {
      burstMacros++;
    }
    if (deratingCovered) {
      deratingMacros++;
    }
    outageNodeMacros += downCount;
    if (downCount > peakSimultaneousDownNodes) {
      peakSimultaneousDownNodes = downCount;
    }
    let raw =
      ((spec.baseRho * 120 + (burst ? 30 : 0)) / (120 * derate)) /
      Math.max(0.15, 1 - downFrac);
    if (!Number.isFinite(raw)) {
      raw = 0;
    }
    rawValues[m] = raw;
    downFracs[m] = downFrac;
    sumRaw += raw;
    if (!hasPeakLoad || raw > peakLoad) {
      peakLoad = raw;
      hasPeakLoad = true;
    }
    if (derate < minDeratingFactor) {
      minDeratingFactor = derate;
    }
  }

  // Fixed calibration divisor: raw pressure ceilings near 2.56 across seed sweeps, so /3.0 keeps points unsaturated.
  const POINT_DIVISOR = 3.0;
  const points = new Array<number>(48).fill(0);
  const outageFractions = new Array<number>(48).fill(0);
  for (let b = 0; b < 48; b++) {
    const start = Math.floor((b * horizon) / 48);
    const end = Math.min(
      horizon,
      Math.max(Math.floor(((b + 1) * horizon) / 48), start + 1),
    );
    if (!(end > start)) {
      points[b] = b > 0 ? points[b - 1] : clamp01(spec.baseRho / POINT_DIVISOR);
      outageFractions[b] = b > 0 ? outageFractions[b - 1] : 0;
      continue;
    }
    let bucketRawSum = 0;
    let bucketDownSum = 0;
    for (let m = start; m < end; m++) {
      bucketRawSum += rawValues[m];
      bucketDownSum += downFracs[m];
    }
    const span = end - start;
    points[b] = clamp01(bucketRawSum / span / POINT_DIVISOR);
    outageFractions[b] = clamp01(bucketDownSum / span);
  }

  const fracFor = (count: number): number =>
    Number.isFinite(n) && n > 0 ? clamp01(count / n) : 0;
  const outageSpans: Array<[number, number, number]> = outageClamped.map(
    (wave): [number, number, number] => [
      wave.start / horizon,
      wave.end / horizon,
      fracFor(wave.nodes.length),
    ],
  );
  const burstSpans: Array<[number, number]> = burstClamped.map(
    (wave): [number, number] => [wave.start / horizon, wave.end / horizon],
  );
  const deratingSpans: Array<[number, number, number]> = deratingClamped.map(
    (wave): [number, number, number] => [
      wave.start / horizon,
      wave.end / horizon,
      wave.factor,
    ],
  );

  const outageCount = outageClamped.length;
  const burstCount = burstClamped.length;
  const deratingCount = deratingClamped.length;
  const scheduleSummary = `${outageCount} outage wave${outageCount === 1 ? '' : 's'} · ${burstCount} backlog burst${burstCount === 1 ? '' : 's'} · ${deratingCount} derating pulse${deratingCount === 1 ? '' : 's'}`;

  const fpText = typeof spec.fingerprint === 'string' ? spec.fingerprint : '';
  let fingerprintTail = '';
  const fpMatch = /fp=([0-9a-fA-F]{8})/.exec(fpText);
  if (fpMatch) {
    fingerprintTail = fpMatch[1].toLowerCase();
  } else {
    const tailMatch = /([0-9a-fA-F]{8})$/.exec(fpText);
    if (tailMatch) {
      fingerprintTail = tailMatch[1].toLowerCase();
    }
  }

  return {
    horizonTicks: horizon,
    bucketCount: 48,
    points,
    outageFractions,
    outageCount,
    peakSimultaneousDownNodes,
    burstCount,
    deratingCount,
    outageSpans,
    burstSpans,
    deratingSpans,
    scheduleSummary,
    counts: {
      outageWaves: outageCount,
      burstWaves: burstCount,
      deratingWaves: deratingCount,
      outageMacros,
      burstMacros,
      deratingMacros,
      outageNodeMacros,
      peakSimultaneousDownNodes,
    },
    summary: {
      tier: spec.tier,
      seed: spec.seed,
      N: spec.N,
      cond: spec.cond,
      bCap: spec.bCap,
      baseRho: spec.baseRho,
      pLoss: spec.pLoss,
      meanLoad: sumRaw / horizon,
      peakLoad,
      outageFrac: outageMacros / horizon,
      burstFrac: burstMacros / horizon,
      minDeratingFactor,
    },
    fingerprintTail,
  };
}
