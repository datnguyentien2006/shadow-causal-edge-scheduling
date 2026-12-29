import { clip, computeRbBase } from './rpq';
import type { ReplayCumPillars } from './replayTypes';
import { ShadowNetV2Engine } from './shadowNetV2';
import type { KnockoutMode, ShadowNetWeightsJSON } from './types';

export type SandboxPolicy = 'fixed_c2' | 'rpq' | 'v22c_cm64' | 'v22c_m1';

export interface SandboxConfig {
  N: 6 | 16 | 32 | 64;
  cond: 'A' | 'B';
  // default: cond A 0, cond B Math.round(N * 62.5)
  bCap?: number;
  // default 0.84 (clamp 0.55..1.15)
  baseRho?: number;
  // default 0.07 (clamp 0.0..0.25)
  telemetryNoiseG14?: number;
  policy: SandboxPolicy;
  // default true
  trustRegionOn?: boolean;
  // default 'full'
  knockoutMode?: KnockoutMode;
  // uint32
  seed: number;
  // required for v22c_cm64/v22c_m1; throw descriptive Error if missing for those policies
  weights?: ShadowNetWeightsJSON;
}

export interface ResolvedSandboxConfig {
  N: 6 | 16 | 32 | 64;
  cond: 'A' | 'B';
  bCap: number;
  baseRho: number;
  telemetryNoiseG14: number;
  policy: SandboxPolicy;
  trustRegionOn: boolean;
  knockoutMode: KnockoutMode;
  seed: number;
  weights?: ShadowNetWeightsJSON;
}

export interface FaultInjectionState {
  // length N; true = forced down
  outageNodes: boolean[];
  // deterministic moving storm outage subset (~25% nodes; ((i + floor(tick/16)) % 4 === 0))
  outageStormActive: boolean;
  // clamp 0.55..1.0; 1.0 nominal; total capacity = 120 * deratingFactor tokens/tick
  deratingFactor: number;
  // injects extra backfill arrivals into back queues
  backlogBurstActive: boolean;
}

export interface SandboxTickSnapshot {
  // macro tick index just simulated (0-based; first step => 0)
  tick: number;
  policy: SandboxPolicy;
  // exogenous shared stream / true-vs-believed snapshot:
  freshArrival: number;
  backfillArrival: number;
  trueOutageMask: number[];
  believedOutageMask: number[];
  trueCapRatio: number[];
  g14Rate: number;
  // true state:
  qFresh: number[];
  qBack: number[];
  ageFresh: number[];
  ageBack: number[];
  // action / policy output:
  rbBase: number;
  rbEff: number;
  trustLow: number;
  trustHigh: number;
  rbEffDelta?: never;
  deltaRb: number;
  deltaN: number[];
  deltaB: number[];
  // SLA pillars (cumulative, weighted points):
  instSla: number;
  instPillars: ReplayCumPillars;
  cumSla: number;
  cumPillars: ReplayCumPillars;
  // ages/counters (gen*/deliv*/drops* are cumulative kernel-style counters):
  worstAge: number;
  meanAge: number;
  genNew: number;
  genBack: number;
  delivNew: number;
  delivBack: number;
  dropsOffline: number;
  dropsOnline: number;
  totalQueue: number;
  // count nodes where trueOutageMask[i] !== believedOutageMask[i]
  trueBeliefMismatch: number;
}

export interface SandboxCausalObs {
  gObs: number[];
  nodeObs: number[][];
}

/** Duration of one sandbox tick in seconds (one kernel env tick, DT = 0.1s). */
export const SANDBOX_DT_SECONDS = 0.1;

const DT = SANDBOX_DT_SECONDS;
const EPS = 1e-12;
const BURST_LAMBDA_FRACTION = 0.25;
const AGE_CAP_SECONDS = 600;

export function makeDefaultFaults(n: number): FaultInjectionState {
  if (!Number.isInteger(n) || n < 1) {
    throw new Error(`makeDefaultFaults: N must be a positive integer but was ${String(n)}`);
  }
  return {
    outageNodes: new Array<boolean>(n).fill(false),
    outageStormActive: false,
    deratingFactor: 1.0,
    backlogBurstActive: false,
  };
}

/**
 * Template nominal faults. NOTE: `outageNodes` is an empty template here because a
 * single constant cannot be sized for every N; use `makeDefaultFaults(config.N)`
 * (which is exactly what SandboxEnv uses) for a length-N default state.
 */
export const DEFAULT_FAULTS: Readonly<FaultInjectionState> = {
  outageNodes: [],
  outageStormActive: false,
  deratingFactor: 1.0,
  backlogBurstActive: false,
};

function clipObs(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  return clip(value, -10, 10);
}

/**
 * Jain-Chlamtac P² streaming quantile estimator (p = 0.95). O(1) per sample,
 * deterministic, and consumes NO random numbers (in particular it never touches
 * the exogenous arrival/telemetry stream), which keeps left/right race policies
 * on bit-identical exogenous streams. One sample is fed per (node, queue, tick)
 * with a positive fluid delivery, using that delivery's head delay.
 */
class P2Quantile95 {
  private count = 0;
  private buffer: number[] = [];
  private q: Float64Array | null = null;
  private nPos: Float64Array | null = null;
  private npPos: Float64Array | null = null;

  reset(): void {
    this.count = 0;
    this.buffer = [];
    this.q = null;
    this.nPos = null;
    this.npPos = null;
  }

  add(x: number): void {
    if (!Number.isFinite(x)) {
      return;
    }
    this.count += 1;
    if (this.q === null || this.nPos === null || this.npPos === null) {
      this.buffer.push(x);
      if (this.buffer.length === 5) {
        const sorted = [...this.buffer].sort((a, b) => a - b);
        this.buffer = [];
        this.q = Float64Array.from(sorted);
        this.nPos = Float64Array.from([1, 2, 3, 4, 5]);
        // desired positions at N=5 for p=0.95: [1, 1+2p, 1+4p, 3+2p, 5]
        this.npPos = Float64Array.from([1, 1 + 2 * 0.95, 1 + 4 * 0.95, 3 + 2 * 0.95, 5]);
      }
      return;
    }
    const q = this.q;
    const nPos = this.nPos;
    const npPos = this.npPos;
    const p = 0.95;
    let k: number;
    if (x < q[0]) {
      q[0] = x;
      k = 0;
    } else if (x < q[1]) {
      k = 0;
    } else if (x < q[2]) {
      k = 1;
    } else if (x < q[3]) {
      k = 2;
    } else if (x < q[4]) {
      k = 3;
    } else {
      q[4] = x;
      k = 3;
    }
    for (let i = k + 1; i < 5; i++) {
      nPos[i] += 1;
    }
    for (let i = 1; i <= 3; i++) {
      const desired = npPos[i];
      let d = 0;
      if (desired - nPos[i] >= 1 && nPos[i + 1] - nPos[i] > 1) {
        d = 1;
      } else if (desired - nPos[i] <= -1 && nPos[i - 1] - nPos[i] < -1) {
        d = -1;
      }
      if (d !== 0) {
        const parabolic =
          q[i] +
          (d / (nPos[i + 1] - nPos[i - 1])) *
            ((nPos[i] - nPos[i - 1] + d) * ((q[i + 1] - q[i]) / (nPos[i + 1] - nPos[i])) +
              (nPos[i + 1] - nPos[i] - d) * ((q[i] - q[i - 1]) / (nPos[i] - nPos[i - 1])));
        if (parabolic < q[i - 1] || parabolic > q[i + 1]) {
          q[i] = q[i] + (d * (q[i + d] - q[i])) / (nPos[i + d] - nPos[i]);
        } else {
          q[i] = parabolic;
        }
        nPos[i] += d;
      }
    }
    npPos[1] += p / 2;
    npPos[2] += p;
    npPos[3] += (1 + p) / 2;
    npPos[4] += 1;
  }

  quantile(): number {
    if (this.count <= 0) {
      return 0;
    }
    if (this.q === null) {
      const sorted = [...this.buffer].sort((a, b) => a - b);
      const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(0.95 * sorted.length) - 1));
      return sorted[idx];
    }
    return this.q[2];
  }
}

/**
 * Interactive 60-FPS dual-queue sandbox with a causal Shadow Observer.
 *
 * One tick runs, in order:
 *  1. true up/down from faults (storm subset is a pure function of tick index);
 *  2. exogenous draws from the single stream in a fixed per-node order
 *     (Poisson fresh arrivals, Poisson backlog-burst slot, telemetry uniform) —
 *     the burst slot is ALWAYS consumed even when the burst is inactive, so
 *     toggling faults never shifts the stream, and both sides of a
 *     ShadowRaceRunner see bit-identical arrival/telemetry streams;
 *  3. telemetry reports applied to believed state (snapshot of true queues/ages
 *     at tick start on arrival, hold + silentAge += DT on a missed report);
 *  4. causal observation built from BELIEVED state only (see buildObsIntoScratch);
 *  5. policy action (fixed_c2 / rpq / real ShadowNetV2Engine.step);
 *  6. finite-buffer admission of this tick's arrivals (fresh-first within the
 *     per-node cap; drops classified by true link state at arrival);
 *  7. fluid quota service on truly-up nodes only (backlog quota first);
 *  8. head-age update, delivery-delay/P95/drain accounting, EMA updates;
 *  9. cumulative SLA_v3 pillars recomputed from cumulative counters.
 *
 * `reset()` resets BOTH the simulated state AND the faults to nominal defaults
 * (makeDefaultFaults(N)); call `setFaults` afterwards to re-apply injections.
 * Policy-dependent sampling (the P95 estimator) uses a separate deterministic
 * P² estimator and never consumes the exogenous stream.
 */
export class SandboxEnv {
  private readonly configData: ResolvedSandboxConfig;
  private readonly engine: ShadowNetV2Engine | null;
  private readonly n: number;

  private _tick = -1;
  private rngState = 0;
  private faults: FaultInjectionState;

  // true state
  private readonly qF: Float64Array;
  private readonly qB: Float64Array;
  private readonly ageF: Float64Array;
  private readonly ageB: Float64Array;
  // believed (shadow) state
  private readonly bqF: Float64Array;
  private readonly bqB: Float64Array;
  private readonly bAgeF: Float64Array;
  private readonly bAgeB: Float64Array;
  private readonly prevBqF: Float64Array;
  private readonly prevBqB: Float64Array;
  private readonly believedUp: boolean[];
  private readonly silentAge: Float64Array;

  // scratch (preallocated; hot path stays allocation-light)
  private readonly upScratch: boolean[];
  private readonly freshRaw: Float64Array;
  private readonly burstRaw: Float64Array;
  private readonly telemetryU: Float64Array;
  private readonly startAgeF: Float64Array;
  private readonly startAgeB: Float64Array;
  private readonly preSvcF: Float64Array;
  private readonly preSvcB: Float64Array;
  private readonly weightsF: Float64Array;
  private readonly weightsB: Float64Array;
  private readonly allocF: Float64Array;
  private readonly allocB: Float64Array;
  private readonly logFScratch: Float64Array;
  private readonly logBScratch: Float64Array;
  private readonly occScratch: Float64Array;
  private readonly wasEmptyF: boolean[];
  private readonly wasEmptyB: boolean[];
  private readonly gScratch: Float64Array;
  private readonly xScratch: Float64Array[];
  private readonly maskScratch: Float64Array;
  private readonly zeroDelta: Float64Array;

  // cumulative counters / delay sums
  private genNewTotal = 0;
  private genBackTotal = 0;
  private delivNewTotal = 0;
  private delivBackTotal = 0;
  private dropsOfflineTotal = 0;
  private dropsOnlineTotal = 0;
  private freshMissTotal = 0;
  private sumNewDelay = 0;
  private sumBackDelay = 0;
  private drainsTotal = 0;
  private sumDrainTime = 0;

  private readonly p2New = new P2Quantile95();
  private readonly p2Back = new P2Quantile95();

  // observer EMAs (alpha 0.05), all init 0
  private g14Ema = 0;
  private delayEma = 0;
  private jitterEma = 0;
  private sinkEma = 0;
  private prevTickMeanDelay = 0;

  // previous cumulative pillars, for exact per-tick inst deltas
  private prevCumFresh = 0;
  private prevCumBack = 0;
  private prevCumPlrOff = 0;
  private prevCumPlrOn = 0;
  private prevCumUndel = 0;

  constructor(config: SandboxConfig) {
    if (!config || typeof config !== 'object') {
      throw new Error('SandboxEnv: config must be an object');
    }
    const validN = [6, 16, 32, 64];
    if (validN.indexOf(config.N) < 0) {
      throw new Error(`SandboxEnv: N must be one of 6, 16, 32, 64 but was ${String(config.N)}`);
    }
    if (config.cond !== 'A' && config.cond !== 'B') {
      throw new Error(`SandboxEnv: cond must be 'A' or 'B' but was ${String(config.cond)}`);
    }
    const validPolicies = ['fixed_c2', 'rpq', 'v22c_cm64', 'v22c_m1'];
    if (validPolicies.indexOf(config.policy) < 0) {
      throw new Error(
        `SandboxEnv: policy must be one of fixed_c2, rpq, v22c_cm64, v22c_m1 but was ${String(config.policy)}`,
      );
    }
    if (!Number.isInteger(config.seed) || !Number.isFinite(config.seed)) {
      throw new Error(`SandboxEnv: seed must be a finite integer (uint32) but was ${String(config.seed)}`);
    }
    const isV22c = config.policy === 'v22c_cm64' || config.policy === 'v22c_m1';
    if (isV22c && !config.weights) {
      throw new Error(
        `SandboxEnv: weights (ShadowNetWeightsJSON) are required for policy '${config.policy}' but were missing`,
      );
    }
    if (config.knockoutMode !== undefined) {
      const km = config.knockoutMode;
      if (km !== 'full' && km !== 'rb_only' && km !== 'node_only') {
        throw new Error(`SandboxEnv: knockoutMode must be 'full' | 'rb_only' | 'node_only' but was ${String(km)}`);
      }
    }

    const n = config.N;
    const bCap =
      config.bCap === undefined
        ? config.cond === 'A'
          ? 0
          : Math.round(n * 62.5)
        : config.bCap;
    if (!Number.isFinite(bCap) || bCap < 0) {
      throw new Error(`SandboxEnv: bCap must be a finite number >= 0 but was ${String(bCap)}`);
    }
    const baseRhoRaw = config.baseRho === undefined ? 0.84 : config.baseRho;
    if (!Number.isFinite(baseRhoRaw)) {
      throw new Error(`SandboxEnv: baseRho must be finite but was ${String(baseRhoRaw)}`);
    }
    const noiseRaw = config.telemetryNoiseG14 === undefined ? 0.07 : config.telemetryNoiseG14;
    if (!Number.isFinite(noiseRaw)) {
      throw new Error(`SandboxEnv: telemetryNoiseG14 must be finite but was ${String(noiseRaw)}`);
    }

    const resolved: ResolvedSandboxConfig = {
      N: n,
      cond: config.cond,
      bCap,
      baseRho: clip(baseRhoRaw, 0.55, 1.15),
      telemetryNoiseG14: clip(noiseRaw, 0.0, 0.25),
      policy: config.policy,
      trustRegionOn: config.trustRegionOn === undefined ? true : config.trustRegionOn,
      knockoutMode: config.knockoutMode === undefined ? 'full' : config.knockoutMode,
      seed: config.seed >>> 0,
    };
    if (config.weights !== undefined) {
      resolved.weights = config.weights;
    }
    this.configData = resolved;
    this.n = n;
    this.engine = isV22c ? new ShadowNetV2Engine(config.weights as ShadowNetWeightsJSON) : null;

    this.qF = new Float64Array(n);
    this.qB = new Float64Array(n);
    this.ageF = new Float64Array(n);
    this.ageB = new Float64Array(n);
    this.bqF = new Float64Array(n);
    this.bqB = new Float64Array(n);
    this.bAgeF = new Float64Array(n);
    this.bAgeB = new Float64Array(n);
    this.prevBqF = new Float64Array(n);
    this.prevBqB = new Float64Array(n);
    this.believedUp = new Array<boolean>(n).fill(true);
    this.silentAge = new Float64Array(n);

    this.upScratch = new Array<boolean>(n).fill(true);
    this.freshRaw = new Float64Array(n);
    this.burstRaw = new Float64Array(n);
    this.telemetryU = new Float64Array(n);
    this.startAgeF = new Float64Array(n);
    this.startAgeB = new Float64Array(n);
    this.preSvcF = new Float64Array(n);
    this.preSvcB = new Float64Array(n);
    this.weightsF = new Float64Array(n);
    this.weightsB = new Float64Array(n);
    this.allocF = new Float64Array(n);
    this.allocB = new Float64Array(n);
    this.logFScratch = new Float64Array(n);
    this.logBScratch = new Float64Array(n);
    this.occScratch = new Float64Array(n);
    this.wasEmptyF = new Array<boolean>(n).fill(false);
    this.wasEmptyB = new Array<boolean>(n).fill(false);
    this.gScratch = new Float64Array(18);
    this.xScratch = [];
    for (let i = 0; i < n; i++) {
      this.xScratch.push(new Float64Array(10));
    }
    this.maskScratch = new Float64Array(n).fill(1);
    this.zeroDelta = new Float64Array(n);

    this.faults = makeDefaultFaults(n);
    this.rngState = this.configData.seed;
  }

  /** Normalized configuration (treat as read-only). */
  get config(): Readonly<ResolvedSandboxConfig> {
    return this.configData;
  }

  /** Last simulated macro tick index; -1 before the first step. */
  get tick(): number {
    return this._tick;
  }

  getFaults(): FaultInjectionState {
    return {
      outageNodes: [...this.faults.outageNodes],
      outageStormActive: this.faults.outageStormActive,
      deratingFactor: this.faults.deratingFactor,
      backlogBurstActive: this.faults.backlogBurstActive,
    };
  }

  setFaults(partial: Partial<FaultInjectionState>): void {
    if (!partial || typeof partial !== 'object') {
      throw new Error('SandboxEnv.setFaults: partial faults must be an object');
    }
    if (partial.outageNodes !== undefined) {
      const nodes = partial.outageNodes;
      if (!Array.isArray(nodes) || nodes.length !== this.n) {
        throw new Error(
          `SandboxEnv.setFaults: outageNodes must be a boolean array of length N=${this.n} but was ${Array.isArray(nodes) ? `length ${nodes.length}` : String(nodes)}`,
        );
      }
      for (let i = 0; i < nodes.length; i++) {
        if (typeof nodes[i] !== 'boolean') {
          throw new Error(`SandboxEnv.setFaults: outageNodes[${i}] must be a boolean but was ${String(nodes[i])}`);
        }
      }
      this.faults.outageNodes = [...nodes];
    }
    if (partial.outageStormActive !== undefined) {
      if (typeof partial.outageStormActive !== 'boolean') {
        throw new Error('SandboxEnv.setFaults: outageStormActive must be a boolean');
      }
      this.faults.outageStormActive = partial.outageStormActive;
    }
    if (partial.backlogBurstActive !== undefined) {
      if (typeof partial.backlogBurstActive !== 'boolean') {
        throw new Error('SandboxEnv.setFaults: backlogBurstActive must be a boolean');
      }
      this.faults.backlogBurstActive = partial.backlogBurstActive;
    }
    if (partial.deratingFactor !== undefined) {
      if (!Number.isFinite(partial.deratingFactor)) {
        throw new Error(
          `SandboxEnv.setFaults: deratingFactor must be finite but was ${String(partial.deratingFactor)}`,
        );
      }
      this.faults.deratingFactor = clip(partial.deratingFactor, 0.55, 1.0);
    }
  }

  /**
   * Zero queues/counters/RNG/ages, tick = -1, engine GRU/held state, AND reset
   * faults to nominal defaults (see class doc). With no argument the current
   * config seed is reused, so reset() reproduces the identical sequence.
   */
  reset(seed?: number): void {
    if (seed !== undefined) {
      if (!Number.isInteger(seed) || !Number.isFinite(seed)) {
        throw new Error(`SandboxEnv.reset: seed must be a finite integer (uint32) but was ${String(seed)}`);
      }
      this.configData.seed = seed >>> 0;
    }
    this._tick = -1;
    this.rngState = this.configData.seed;
    this.faults = makeDefaultFaults(this.n);

    this.qF.fill(0);
    this.qB.fill(0);
    this.ageF.fill(0);
    this.ageB.fill(0);
    this.bqF.fill(0);
    this.bqB.fill(0);
    this.bAgeF.fill(0);
    this.bAgeB.fill(0);
    this.prevBqF.fill(0);
    this.prevBqB.fill(0);
    this.believedUp.fill(true);
    this.silentAge.fill(0);

    this.genNewTotal = 0;
    this.genBackTotal = 0;
    this.delivNewTotal = 0;
    this.delivBackTotal = 0;
    this.dropsOfflineTotal = 0;
    this.dropsOnlineTotal = 0;
    this.freshMissTotal = 0;
    this.sumNewDelay = 0;
    this.sumBackDelay = 0;
    this.drainsTotal = 0;
    this.sumDrainTime = 0;
    this.p2New.reset();
    this.p2Back.reset();

    this.g14Ema = 0;
    this.delayEma = 0;
    this.jitterEma = 0;
    this.sinkEma = 0;
    this.prevTickMeanDelay = 0;

    this.prevCumFresh = 0;
    this.prevCumBack = 0;
    this.prevCumPlrOff = 0;
    this.prevCumPlrOn = 0;
    this.prevCumUndel = 0;

    if (this.engine !== null) {
      this.engine.reset();
    }
  }

  private nextU32(): number {
    // mulberry32 step on the single exogenous stream
    this.rngState = (this.rngState + 0x6d2b79f5) >>> 0;
    let t = this.rngState;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (t ^ (t >>> 14)) >>> 0;
  }

  private nextUniform(): number {
    return this.nextU32() / 4294967296;
  }

  private poisson(lam: number): number {
    if (!(lam > 0)) {
      return 0;
    }
    // Knuth algorithm; lam here is <= ~21 so this stays cheap.
    const limit = Math.exp(-lam);
    let k = 0;
    let p = 1.0;
    do {
      k += 1;
      p *= this.nextUniform();
    } while (p > limit);
    return k - 1;
  }

  /**
   * Causal observation from BELIEVED state only (never true queues/up/capacity):
   *   g0 mean occ, g1 max occ, g2 std occ            occ_i = bCap>0 ? (bqF+bqB)/bCap : 0
   *   g3 mean log1p(bqF/1200), g4 mean log1p(bqB/1200)
   *   g5 std log1p(bqF/1200),  g6 std log1p(bqB/1200)
   *   g7 mean ΔbqF, g8 mean ΔbqB   (vs believed queues at the previous decision)
   *   g9 fraction silent (silentAge > 5 ticks = 0.5s)
   *   g10 bCap>0 ? clip(log1p(bCap)/log1p(8000),0,1) : 0   (finite-buffer flag)
   *   g11 log(max(1,N))/log(100)
   *   g12 delay EMA, g13 jitter EMA, g14 telemetry-stale EMA, g15 sink-ratio EMA
   *   g16 max silentAge/300, g17 mean log1p(bAgeB)/4
   *   x0 log1p(bqF/1200), x1 log1p(bqB/1200), x2 bCap>0 ? clip(bqB/bCap,0,2) : 0
   *   x3 ΔbqF, x4 ΔbqB, x5 log1p(bAgeF)/4, x6 log1p(bAgeB)/4, x7 silentAge/300
   *   x8 clip(bqF/max(1,tick+1)), x9 bCap>0 ? clip((occ-meanOcc)/(stdOcc+1e-4),-10,10) : 0
   * All entries clipped to [-10,10]; non-finite becomes 0.
   */
  private buildObsIntoScratch(tickNow: number): void {
    const n = this.n;
    const bCap = this.configData.bCap;
    let sumOcc = 0;
    let maxOcc = 0;
    let sumLogF = 0;
    let sumLogB = 0;
    let sumDeltaF = 0;
    let sumDeltaB = 0;
    let silentCount = 0;
    let maxSilent = 0;
    let sumLogAgeB = 0;
    for (let i = 0; i < n; i++) {
      const occ = bCap > 0 ? (this.bqF[i] + this.bqB[i]) / bCap : 0;
      this.occScratch[i] = occ;
      sumOcc += occ;
      if (occ > maxOcc) {
        maxOcc = occ;
      }
      const logF = Math.log1p(this.bqF[i] / 1200);
      const logB = Math.log1p(this.bqB[i] / 1200);
      this.logFScratch[i] = logF;
      this.logBScratch[i] = logB;
      sumLogF += logF;
      sumLogB += logB;
      sumDeltaF += this.bqF[i] - this.prevBqF[i];
      sumDeltaB += this.bqB[i] - this.prevBqB[i];
      const silent = this.silentAge[i];
      if (silent > 0.5) {
        silentCount += 1;
      }
      if (silent > maxSilent) {
        maxSilent = silent;
      }
      sumLogAgeB += Math.log1p(this.bAgeB[i]) / 4;
    }
    const meanOcc = sumOcc / n;
    const meanLogF = sumLogF / n;
    const meanLogB = sumLogB / n;
    let varOcc = 0;
    let varLogF = 0;
    let varLogB = 0;
    for (let i = 0; i < n; i++) {
      const dOcc = this.occScratch[i] - meanOcc;
      varOcc += dOcc * dOcc;
      const dF = this.logFScratch[i] - meanLogF;
      varLogF += dF * dF;
      const dB = this.logBScratch[i] - meanLogB;
      varLogB += dB * dB;
    }
    const stdOcc = Math.sqrt(varOcc / n);
    const stdLogF = Math.sqrt(varLogF / n);
    const stdLogB = Math.sqrt(varLogB / n);

    const g = this.gScratch;
    g[0] = meanOcc;
    g[1] = maxOcc;
    g[2] = stdOcc;
    g[3] = meanLogF;
    g[4] = meanLogB;
    g[5] = stdLogF;
    g[6] = stdLogB;
    g[7] = sumDeltaF / n;
    g[8] = sumDeltaB / n;
    g[9] = silentCount / n;
    g[10] = bCap > 0 ? clip(Math.log1p(bCap) / Math.log1p(8000), 0, 1) : 0;
    g[11] = Math.log(Math.max(1, n)) / Math.log(100);
    g[12] = this.delayEma;
    g[13] = this.jitterEma;
    g[14] = this.g14Ema;
    g[15] = this.sinkEma;
    g[16] = maxSilent / 300;
    g[17] = sumLogAgeB / n;
    for (let i = 0; i < 18; i++) {
      g[i] = clipObs(g[i]);
    }

    const denomTick = Math.max(1, tickNow + 1);
    for (let i = 0; i < n; i++) {
      const x = this.xScratch[i];
      x[0] = this.logFScratch[i];
      x[1] = this.logBScratch[i];
      x[2] = bCap > 0 ? clip(this.bqB[i] / bCap, 0, 2) : 0;
      x[3] = this.bqF[i] - this.prevBqF[i];
      x[4] = this.bqB[i] - this.prevBqB[i];
      x[5] = Math.log1p(this.bAgeF[i]) / 4;
      x[6] = Math.log1p(this.bAgeB[i]) / 4;
      x[7] = this.silentAge[i] / 300;
      x[8] = this.bqF[i] / denomTick;
      x[9] = bCap > 0 ? clip((this.occScratch[i] - meanOcc) / (stdOcc + 1e-4), -10, 10) : 0;
      for (let j = 0; j < 10; j++) {
        x[j] = clipObs(x[j]);
      }
    }
  }

  /**
   * Build the causal observation from the CURRENT believed snapshot (copies are
   * returned). The hot loop uses the scratch version at decision time; this is
   * a diagnostic convenience, not part of stepTick.
   */
  buildCausalObs(): SandboxCausalObs {
    this.buildObsIntoScratch(Math.max(0, this._tick));
    const nodeObs: number[][] = [];
    for (let i = 0; i < this.n; i++) {
      nodeObs.push(Array.from(this.xScratch[i]));
    }
    return { gObs: Array.from(this.gScratch), nodeObs };
  }

  private allocateQuota(
    quota: number,
    queue: Float64Array,
    weights: Float64Array,
    alloc: Float64Array,
  ): number {
    alloc.fill(0);
    if (!(quota > 0)) {
      return 0;
    }
    let consumed = 0;
    // Two passes: pass 2 redistributes quota left over when a queue empties.
    for (let pass = 0; pass < 2; pass++) {
      const remaining = quota - consumed;
      if (remaining <= EPS) {
        break;
      }
      let sumW = 0;
      for (let i = 0; i < this.n; i++) {
        if (weights[i] > 0 && queue[i] - alloc[i] > EPS) {
          sumW += weights[i];
        }
      }
      if (!(sumW > 0)) {
        break;
      }
      for (let i = 0; i < this.n; i++) {
        if (weights[i] <= 0) {
          continue;
        }
        const available = queue[i] - alloc[i];
        if (available <= EPS) {
          continue;
        }
        const served = Math.min((remaining * weights[i]) / sumW, available);
        alloc[i] += served;
        consumed += served;
      }
    }
    return consumed;
  }

  private computeCumPillars(): ReplayCumPillars {
    const totalGen = this.genNewTotal + this.genBackTotal;
    let fresh = 0;
    if (this.delivNewTotal > 0) {
      const newMean = this.sumNewDelay / this.delivNewTotal;
      const newP95 = this.p2New.quantile();
      fresh = newMean / 0.5 + newP95 / 2 + (25 * this.freshMissTotal) / this.delivNewTotal;
    }
    let back = 0;
    if (this.delivBackTotal > 0) {
      const backMean = this.sumBackDelay / this.delivBackTotal;
      const backP95 = this.p2Back.quantile();
      const drainMean = this.drainsTotal > 0 ? this.sumDrainTime / this.drainsTotal : 0;
      back = backMean / 30 + backP95 / 60 + drainMean / 30;
    }
    const plrOff = totalGen > 0 ? (150 * this.dropsOfflineTotal) / totalGen : 0;
    const plrOn = totalGen > 0 ? (150 * this.dropsOnlineTotal) / totalGen : 0;
    let backDelivered = 1;
    if (this.genBackTotal > 0) {
      backDelivered = clip(this.delivBackTotal / this.genBackTotal, 0, 1);
    }
    const undel = 50 * (1 - backDelivered);
    return { fresh, back, plrOff, plrOn, undel };
  }

  stepTick(): SandboxTickSnapshot {
    const n = this.n;
    const cfg = this.configData;
    const tickNow = this._tick + 1;
    const faults = this.faults;
    const derating = faults.deratingFactor;

    // 1. True up/down (storm subset is a pure tick function -> identical both sides).
    const stormPhase = Math.floor(tickNow / 16);
    for (let i = 0; i < n; i++) {
      const stormDown = faults.outageStormActive && (i + stormPhase) % 4 === 0;
      this.upScratch[i] = !faults.outageNodes[i] && !stormDown;
    }

    // 2. Exogenous draws, fixed per-node order: fresh Poisson, burst Poisson, telemetry.
    const lamFresh = cfg.baseRho * (120 / n);
    const lamBurst = BURST_LAMBDA_FRACTION * (120 / n);
    for (let i = 0; i < n; i++) {
      this.freshRaw[i] = this.poisson(lamFresh);
      this.burstRaw[i] = this.poisson(lamBurst);
      this.telemetryU[i] = this.nextUniform();
    }

    // Capture tick-start true ages (delivery delays use the head age at service).
    this.startAgeF.set(this.ageF);
    this.startAgeB.set(this.ageB);

    // 3. Telemetry reports -> believed state. Report probability 1 - pLoss.
    const pLoss = clip(cfg.telemetryNoiseG14, 0, 0.25);
    let staleCount = 0;
    for (let i = 0; i < n; i++) {
      const missed = this.telemetryU[i] < pLoss;
      if (!missed) {
        this.believedUp[i] = this.upScratch[i];
        this.bqF[i] = this.qF[i];
        this.bqB[i] = this.qB[i];
        this.bAgeF[i] = this.ageF[i];
        this.bAgeB[i] = this.ageB[i];
        this.silentAge[i] = 0;
      } else {
        this.silentAge[i] += DT;
        staleCount += 1;
      }
    }
    // g14: EMA (alpha 0.05, init 0) of this tick's missed-report fraction.
    // With noise 0 the stale fraction is always 0, so g14 stays exactly 0.0.
    const staleFrac = staleCount / n;
    this.g14Ema = this.g14Ema + 0.05 * (staleFrac - this.g14Ema);

    // 4. Causal observation (believed state only) + 5. policy.
    this.buildObsIntoScratch(tickNow);
    let rbBase = 0;
    let rbEff = 0.2;
    let trustLow = 0;
    let trustHigh = 0.45;
    let deltaRb = 0;
    let deltaNArr: ArrayLike<number> = this.zeroDelta;
    let deltaBArr: ArrayLike<number> = this.zeroDelta;
    if (cfg.policy === 'fixed_c2') {
      rbBase = computeRbBase(this.gScratch, this.xScratch, this.maskScratch);
      rbEff = 0.2;
      trustLow = 0.0;
      trustHigh = 0.45;
      deltaRb = 0.0;
    } else if (cfg.policy === 'rpq') {
      rbBase = computeRbBase(this.gScratch, this.xScratch, this.maskScratch);
      rbEff = clip(rbBase, 0.0, 0.45);
      trustLow = 0.0;
      trustHigh = 0.45;
      deltaRb = rbEff - 0.2;
    } else {
      rbBase = computeRbBase(this.gScratch, this.xScratch, this.maskScratch);
      if (this.engine === null) {
        throw new Error(
          `SandboxEnv: policy '${cfg.policy}' requires a ShadowNetV2Engine but none was constructed (weights missing)`,
        );
      }
      const isM1 = cfg.policy === 'v22c_m1';
      const out = this.engine.step({
        tick: tickNow,
        gObs: this.gScratch,
        nodeObs: this.xScratch,
        mask: this.maskScratch,
        rbBase,
        bCap: cfg.bCap,
        mRb: isM1 ? 1 : 64,
        mNode: isM1 ? 1 : 64,
        trustRegionOn: cfg.trustRegionOn,
        knockoutMode: cfg.knockoutMode,
      });
      rbBase = out.rbBase;
      rbEff = clip(out.rbEff, 0.0, 0.45);
      trustLow = out.trustLow;
      trustHigh = out.trustHigh;
      deltaRb = out.deltaRbApplied;
      deltaNArr = out.deltaN;
      deltaBArr = out.deltaB;
    }
    // Believed queues at this decision become the previous snapshot for Δq next tick.
    this.prevBqF.set(this.bqF);
    this.prevBqB.set(this.bqB);

    // 6. Arrivals + finite-buffer admission. Arrivals generated while truly DOWN
    // are classified backfill; burst arrivals are always backfill. Generated
    // counters include dropped packets. Within a full buffer, the fresh-classified
    // component is admitted first, then backfill (documented deterministic choice).
    const bCap = cfg.bCap;
    let freshGenTick = 0;
    let backGenTick = 0;
    for (let i = 0; i < n; i++) {
      this.wasEmptyF[i] = this.qF[i] <= EPS;
      this.wasEmptyB[i] = this.qB[i] <= EPS;
      const up = this.upScratch[i];
      const freshComp = up ? this.freshRaw[i] : 0;
      const burstAccepted = faults.backlogBurstActive ? this.burstRaw[i] : 0;
      const backComp = (up ? 0 : this.freshRaw[i]) + burstAccepted;
      freshGenTick += freshComp;
      backGenTick += backComp;
      this.genNewTotal += freshComp;
      this.genBackTotal += backComp;

      let admitFresh = freshComp;
      let admitBack = backComp;
      if (bCap > 0) {
        let room = bCap - (this.qF[i] + this.qB[i]);
        if (room < 0) {
          room = 0;
        }
        admitFresh = Math.min(freshComp, room);
        room -= admitFresh;
        admitBack = Math.min(backComp, room);
        const dropped = freshComp - admitFresh + (backComp - admitBack);
        if (dropped > 0) {
          if (up) {
            this.dropsOnlineTotal += dropped;
          } else {
            this.dropsOfflineTotal += dropped;
          }
        }
      }
      this.qF[i] += admitFresh;
      this.qB[i] += admitBack;
    }
    this.preSvcF.set(this.qF);
    this.preSvcB.set(this.qB);

    // 7. Service weights (truly-up nodes only).
    for (let i = 0; i < n; i++) {
      if (this.upScratch[i] && this.qB[i] > EPS) {
        const ageTerm = (0.75 * Math.log1p(this.ageB[i])) / 4;
        this.weightsB[i] = (1 + ageTerm) * Math.exp(clip(deltaBArr[i], -2, 2));
      } else {
        this.weightsB[i] = 0;
      }
      if (this.upScratch[i] && this.qF[i] > EPS) {
        const cappedAge = Math.min(this.ageF[i], 10);
        this.weightsF[i] = (1 + 4 * cappedAge) * Math.exp(clip(deltaNArr[i], -2, 2));
      } else {
        this.weightsF[i] = 0;
      }
    }
    const tokens = 120 * derating;
    const quotaBack = rbEff * tokens;
    const quotaFresh = (1 - rbEff) * tokens;
    this.allocateQuota(quotaBack, this.qB, this.weightsB, this.allocB);
    this.allocateQuota(quotaFresh, this.qF, this.weightsF, this.allocF);

    // Record deliveries/delays, then subtract served fluid amounts.
    let delivNewTick = 0;
    let delivBackTick = 0;
    let delaySumTick = 0;
    for (let i = 0; i < n; i++) {
      const sF = this.allocF[i];
      if (sF > EPS) {
        const delayD = this.startAgeF[i] + 0.5 * DT;
        this.delivNewTotal += sF;
        delivNewTick += sF;
        this.sumNewDelay += sF * delayD;
        delaySumTick += sF * delayD;
        if (delayD > 1.0) {
          this.freshMissTotal += sF;
        }
        this.p2New.add(delayD);
        this.qF[i] -= sF;
        if (this.qF[i] < EPS && this.qF[i] > -EPS) {
          this.qF[i] = 0;
        }
      }
      const sB = this.allocB[i];
      if (sB > EPS) {
        const delayD = this.startAgeB[i] + 0.5 * DT;
        this.delivBackTotal += sB;
        delivBackTick += sB;
        this.sumBackDelay += sB * delayD;
        delaySumTick += sB * delayD;
        this.p2Back.add(delayD);
        this.qB[i] -= sB;
        if (this.qB[i] < EPS && this.qB[i] > -EPS) {
          this.qB[i] = 0;
        }
        // Drain: back queue was non-empty pre-service and is empty now.
        // Drain-time proxy is the served head delay this tick (age + 0.5*DT).
        if (this.preSvcB[i] > EPS && this.qB[i] <= EPS) {
          this.drainsTotal += 1;
          this.sumDrainTime += delayD;
        }
      }
    }

    // 8. Head-age update. Empty queues reset to 0. A queue that was empty at tick
    // start (head arrived this tick) ages by DT/2; otherwise the existing head
    // ages by DT. Ages are capped at 600s.
    for (let i = 0; i < n; i++) {
      if (this.qF[i] <= EPS) {
        this.qF[i] = 0;
        this.ageF[i] = 0;
      } else if (this.wasEmptyF[i]) {
        this.ageF[i] = Math.min(AGE_CAP_SECONDS, 0.5 * DT);
      } else {
        this.ageF[i] = Math.min(AGE_CAP_SECONDS, this.ageF[i] + DT);
      }
      if (this.qB[i] <= EPS) {
        this.qB[i] = 0;
        this.ageB[i] = 0;
      } else if (this.wasEmptyB[i]) {
        this.ageB[i] = Math.min(AGE_CAP_SECONDS, 0.5 * DT);
      } else {
        this.ageB[i] = Math.min(AGE_CAP_SECONDS, this.ageB[i] + DT);
      }
    }

    // Observer EMAs for the NEXT decision (delay/jitter/sink proxies).
    const delivTickTotal = delivNewTick + delivBackTick;
    let tickMeanDelay = this.prevTickMeanDelay;
    if (delivTickTotal > EPS) {
      tickMeanDelay = delaySumTick / delivTickTotal;
      const jitterSample = Math.abs(tickMeanDelay - this.prevTickMeanDelay) / 30;
      this.jitterEma = this.jitterEma + 0.05 * (jitterSample - this.jitterEma);
      this.prevTickMeanDelay = tickMeanDelay;
    }
    this.delayEma = this.delayEma + 0.05 * (tickMeanDelay / 30 - this.delayEma);
    const sinkSample = tokens > 0 ? delivTickTotal / tokens : 0;
    this.sinkEma = this.sinkEma + 0.05 * (sinkSample - this.sinkEma);

    // 9. Cumulative pillars + exact instantaneous deltas.
    const cumPillars = this.computeCumPillars();
    const cumSla = cumPillars.fresh + cumPillars.back + cumPillars.plrOff + cumPillars.plrOn + cumPillars.undel;
    const instPillars: ReplayCumPillars = {
      fresh: cumPillars.fresh - this.prevCumFresh,
      back: cumPillars.back - this.prevCumBack,
      plrOff: cumPillars.plrOff - this.prevCumPlrOff,
      plrOn: cumPillars.plrOn - this.prevCumPlrOn,
      undel: cumPillars.undel - this.prevCumUndel,
    };
    this.prevCumFresh = cumPillars.fresh;
    this.prevCumBack = cumPillars.back;
    this.prevCumPlrOff = cumPillars.plrOff;
    this.prevCumPlrOn = cumPillars.plrOn;
    this.prevCumUndel = cumPillars.undel;
    const instSla =
      instPillars.fresh + instPillars.back + instPillars.plrOff + instPillars.plrOn + instPillars.undel;

    let worstAge = 0;
    let sumAgeF = 0;
    let totalQueue = 0;
    for (let i = 0; i < n; i++) {
      if (this.ageF[i] > worstAge) {
        worstAge = this.ageF[i];
      }
      sumAgeF += this.ageF[i];
      totalQueue += this.qF[i] + this.qB[i];
    }

    const trueOutageMask: number[] = new Array<number>(n);
    const believedOutageMask: number[] = new Array<number>(n);
    const trueCapRatio: number[] = new Array<number>(n);
    let trueBeliefMismatch = 0;
    for (let i = 0; i < n; i++) {
      trueOutageMask[i] = this.upScratch[i] ? 0 : 1;
      believedOutageMask[i] = this.believedUp[i] ? 0 : 1;
      trueCapRatio[i] = this.upScratch[i] ? derating : 0;
      if (trueOutageMask[i] !== believedOutageMask[i]) {
        trueBeliefMismatch += 1;
      }
    }

    this._tick = tickNow;

    return {
      tick: tickNow,
      policy: cfg.policy,
      freshArrival: freshGenTick / n,
      backfillArrival: backGenTick / n,
      trueOutageMask,
      believedOutageMask,
      trueCapRatio,
      g14Rate: this.g14Ema,
      qFresh: Array.from(this.qF),
      qBack: Array.from(this.qB),
      ageFresh: Array.from(this.ageF),
      ageBack: Array.from(this.ageB),
      rbBase,
      rbEff,
      trustLow,
      trustHigh,
      deltaRb,
      deltaN: Array.from(deltaNArr),
      deltaB: Array.from(deltaBArr),
      instSla,
      instPillars,
      cumSla,
      cumPillars,
      worstAge,
      meanAge: sumAgeF / n,
      genNew: this.genNewTotal,
      genBack: this.genBackTotal,
      delivNew: this.delivNewTotal,
      delivBack: this.delivBackTotal,
      dropsOffline: this.dropsOfflineTotal,
      dropsOnline: this.dropsOnlineTotal,
      totalQueue,
      trueBeliefMismatch,
    };
  }
}
