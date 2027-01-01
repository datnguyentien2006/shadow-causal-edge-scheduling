import { clip, computeRbBase } from './rpq';
import type { ReplayCumPillars } from './replayTypes';
import { ShadowNetV2Engine } from './shadowNetV2';
import type { KnockoutMode, ShadowNetWeightsJSON, StepOutput } from './types';

export type SandboxPolicy = 'fixed_c2' | 'rpq' | 'v22c_cm64' | 'v22c_m1';

export interface OutageWave {
  startMacro: number;
  endMacro: number;
  nodes: number[];
}

export interface BurstWave {
  startMacro: number;
  endMacro: number;
}

export interface DeratingWave {
  startMacro: number;
  endMacro: number;
  factor: number;
}

export interface StochasticSchedule {
  outageWaves: OutageWave[];
  backlogBurstWaves: BurstWave[];
  deratingWaves: DeratingWave[];
}

export interface SandboxConfig {
  // integer in [1, 64]
  N: number;
  cond: 'A' | 'B';
  // default: cond A 0, cond B Math.round(N * 62.5)
  bCap?: number;
  // default 0.84 (clamp 0.40..1.15)
  baseRho?: number;
  // Bernoulli telemetry report-loss probability per env tick (p_loss input).
  // Kept for backward compatibility; default 0.07 (clamp 0.0..0.30).
  // Cond A (ideal) forces the effective loss to 0; Cond B uses the clipped value.
  telemetryNoiseG14?: number;
  // Alias for telemetryNoiseG14 (takes precedence when both are supplied).
  telemetryLossProb?: number;
  // Telemetry report delivery delay in env ticks (default 0, clamp int 0..10).
  telemetryDelayTicks?: number;
  // Frozen spec ttl_s = 0. A positive value throws (no fluid TTL mechanics).
  ttlS?: number;
  policy: SandboxPolicy;
  // default true
  trustRegionOn?: boolean;
  // default 'full'
  knockoutMode?: KnockoutMode;
  // uint32
  seed: number;
  // required for v22c_cm64/v22c_m1; throw descriptive Error if missing for those policies
  weights?: ShadowNetWeightsJSON;
  // Optional macro-tick schedule (deep-cloned on resolve; treat as immutable).
  stochasticSchedule?: StochasticSchedule;
}

export interface ResolvedSandboxConfig {
  // integer in [1, 64]
  N: number;
  cond: 'A' | 'B';
  bCap: number;
  baseRho: number;
  telemetryNoiseG14: number;
  telemetryLossProb: number;
  telemetryDelayTicks: number;
  ttlS: number;
  policy: SandboxPolicy;
  trustRegionOn: boolean;
  knockoutMode: KnockoutMode;
  seed: number;
  weights?: ShadowNetWeightsJSON;
  stochasticSchedule?: StochasticSchedule;
}

function cloneStochasticSchedule(schedule: StochasticSchedule): StochasticSchedule {
  return {
    outageWaves: schedule.outageWaves.map((wave) => ({
      startMacro: wave.startMacro,
      endMacro: wave.endMacro,
      nodes: [...wave.nodes],
    })),
    backlogBurstWaves: schedule.backlogBurstWaves.map((wave) => ({
      startMacro: wave.startMacro,
      endMacro: wave.endMacro,
    })),
    deratingWaves: schedule.deratingWaves.map((wave) => ({
      startMacro: wave.startMacro,
      endMacro: wave.endMacro,
      factor: wave.factor,
    })),
  };
}

function validateStochasticSchedule(schedule: StochasticSchedule, n: number): void {
  if (!schedule || typeof schedule !== 'object') {
    throw new Error('SandboxEnv: stochasticSchedule must be an object');
  }
  if (!Array.isArray(schedule.outageWaves) || !Array.isArray(schedule.backlogBurstWaves) || !Array.isArray(schedule.deratingWaves)) {
    throw new Error('SandboxEnv: stochasticSchedule waves must be arrays');
  }
  for (let w = 0; w < schedule.outageWaves.length; w++) {
    const wave = schedule.outageWaves[w];
    if (!Number.isInteger(wave.startMacro) || !Number.isInteger(wave.endMacro) || wave.startMacro < 0 || wave.endMacro <= wave.startMacro) {
      throw new Error(`SandboxEnv: stochasticSchedule.outageWaves[${w}] window invalid`);
    }
    if (!Array.isArray(wave.nodes)) {
      throw new Error(`SandboxEnv: stochasticSchedule.outageWaves[${w}].nodes must be an array`);
    }
    for (let k = 0; k < wave.nodes.length; k++) {
      const node = wave.nodes[k];
      if (!Number.isInteger(node) || node < 0 || node >= n) {
        throw new Error(`SandboxEnv: stochasticSchedule.outageWaves[${w}].nodes[${k}] out of range`);
      }
    }
  }
  for (let w = 0; w < schedule.backlogBurstWaves.length; w++) {
    const wave = schedule.backlogBurstWaves[w];
    if (!Number.isInteger(wave.startMacro) || !Number.isInteger(wave.endMacro) || wave.startMacro < 0 || wave.endMacro <= wave.startMacro) {
      throw new Error(`SandboxEnv: stochasticSchedule.backlogBurstWaves[${w}] window invalid`);
    }
  }
  for (let w = 0; w < schedule.deratingWaves.length; w++) {
    const wave = schedule.deratingWaves[w];
    if (!Number.isInteger(wave.startMacro) || !Number.isInteger(wave.endMacro) || wave.startMacro < 0 || wave.endMacro <= wave.startMacro) {
      throw new Error(`SandboxEnv: stochasticSchedule.deratingWaves[${w}] window invalid`);
    }
    if (!Number.isFinite(wave.factor)) {
      throw new Error(`SandboxEnv: stochasticSchedule.deratingWaves[${w}].factor must be finite`);
    }
  }
}

export interface FaultInjectionState {
  // length N; true = forced down
  outageNodes: boolean[];
  // deterministic moving storm outage subset (~25% nodes; ((i + floor(envTick/16)) % 4 === 0))
  outageStormActive: boolean;
  // clamp 0.55..1.0; 1.0 nominal; total capacity = 120 * deratingFactor tokens per env tick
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
  // --- V2.0.1 additions (always populated by SandboxEnv) ---
  // completed env ticks after this macro: 5 * (tick + 1)
  envTick?: number;
  // believed (shadow) queues at macro end
  believedQFresh?: number[];
  believedQBack?: number[];
  // effective believed head ages at macro end
  believedAgeFresh?: number[];
  believedAgeBack?: number[];
  // effective telemetry loss probability actually used (0 for Cond A ideal)
  telemetryLossProb?: number;
  telemetryDelayTicks?: number;
  // exact engine.step output of this macro for AI policies; null for fixed/rpq
  lastStepOutput?: StepOutput | null;
  // Cond B northbound pending (inflight) fluid sums
  inflightFresh?: number;
  inflightBack?: number;
}

export interface SandboxCausalObs {
  gObs: number[];
  nodeObs: number[][];
}

/** Duration of one env tick in seconds (DT = 0.1s). */
export const SANDBOX_DT_SECONDS = 0.1;
/** Env ticks per macro (one stepTick call = one macro). */
export const SANDBOX_K_MACRO = 5;
/** Frozen spec ttl_s = 0 (no TTL mechanics in the fluid sandbox). */
export const SANDBOX_TTL_SECONDS = 0;

const DT = SANDBOX_DT_SECONDS;
const K_MACRO = SANDBOX_K_MACRO;
const EPS = 1e-12;
const BURST_LAMBDA_FRACTION = 0.25;
// Cond-B backlog-burst acceptance window (env ticks): ON for the first
// COND_B_BURST_ON_TICKS ticks of each COND_B_BURST_PERIOD_TICKS period.
// At the condb_buffer_stress baseRho 0.87 fresh arrivals are 104.4
// tok/tick; burst adds 30/tick while ON (avg 14.06/tick at 120/256
// duty), so the average total 118.46 stays below the 120 tok/tick
// capacity with periodic calm windows to drain. The preset also enables
// the rotating outage storm (legacy subset in the substep loop):
// fresh arrivals at storm-down nodes are reclassified as backfill and
// become deliverable backlog at recovery, pressuring the back quota.
// Cond A is unaffected (burst flag alone gates acceptance there).
const COND_B_BURST_PERIOD_TICKS = 256;
const COND_B_BURST_ON_TICKS = 120;
const AGE_CAP_SECONDS = 600;
const TOKENS_PER_ENV_TICK = 120;
const NORTH_LAG_COND_A = 0.0102;
const NORTH_LAG_COND_B = 0.1102;
const RING_DEPTH = 16;
const RESERVOIR_CAPACITY = 12000;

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

/** Iterative 3-way quickselect: returns the k-th smallest (0-based) of a[0:n]. */
function selectKth(a: Float64Array, n: number, k: number): number {
  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    const x = a[lo];
    const y = a[mid];
    const z = a[hi];
    let pivot: number;
    if (x < y) {
      pivot = y < z ? y : x < z ? z : x;
    } else {
      pivot = x < z ? x : y < z ? z : y;
    }
    let lt = lo;
    let i = lo;
    let gt = hi;
    while (i <= gt) {
      const v = a[i];
      if (v < pivot) {
        a[i] = a[lt];
        a[lt] = v;
        lt += 1;
        i += 1;
      } else if (v > pivot) {
        a[i] = a[gt];
        a[gt] = v;
        gt -= 1;
      } else {
        i += 1;
      }
    }
    if (k < lt) {
      hi = lt - 1;
    } else if (k > gt) {
      lo = gt + 1;
    } else {
      return pivot;
    }
  }
  return a[lo];
}

/**
 * Exact reservoir-sample minimizer for the p = 0.95 quantile, mirroring the
 * frozen kernel pools (capacity 12000 per class, quantile index
 * floor(0.95*(n-1)+0.5)). Sampling uses a dedicated mulberry32 stream seeded
 * (seed ^ 0x51AB27) that NEVER touches the exogenous arrival/telemetry stream,
 * so left/right race arms keep bit-identical exogenous streams. One sample is
 * added per (node, class, env substep) with credited served fluid > EPS.
 */
class ReservoirQuantile95 {
  private readonly pool = new Float64Array(RESERVOIR_CAPACITY);
  private readonly scratch = new Float64Array(RESERVOIR_CAPACITY);
  private seen = 0;
  private rngState: number;

  constructor(seed: number) {
    this.rngState = seed >>> 0;
  }

  reset(seed?: number): void {
    this.seen = 0;
    if (seed !== undefined) {
      this.rngState = seed >>> 0;
    }
  }

  private nextP95U32(): number {
    this.rngState = (this.rngState + 0x6d2b79f5) >>> 0;
    let t = this.rngState;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (t ^ (t >>> 14)) >>> 0;
  }

  add(x: number): void {
    if (!Number.isFinite(x)) {
      return;
    }
    this.seen += 1;
    if (this.seen <= RESERVOIR_CAPACITY) {
      this.pool[this.seen - 1] = x;
      return;
    }
    const j = Math.floor((this.nextP95U32() / 4294967296) * this.seen);
    if (j < RESERVOIR_CAPACITY) {
      this.pool[j] = x;
    }
  }

  quantile(): number {
    const n = Math.min(this.seen, RESERVOIR_CAPACITY);
    if (n <= 0) {
      return 0;
    }
    this.scratch.set(this.pool.subarray(0, n));
    const k = Math.floor(0.95 * (n - 1) + 0.5);
    return selectKth(this.scratch, n, k);
  }
}

/**
 * Interactive 60-FPS dual-queue fluid sandbox aligned with the frozen V1
 * Python ground truth. One stepTick() call = one macro = K_MACRO (5) internal
 * env ticks (DT = 0.1s each, 120 nominal tokens per env tick). Per macro, in
 * order:
 *  1. credit Cond B northbound pending due at the macro boundary (1-tick lag);
 *  2. update the causal observer EMAs once (g12/g13 heartbeat lag, g14 stale
 *     fraction, g15 sink ratio) at envNow = 5*macro, then build the causal
 *     observation from BELIEVED state only; believed queues at this
 *     observation become prevBq for the next macro's deltas;
 *  3. policy forwarded once per macro (fixed_c2 / rpq / ShadowNetV2Engine.step
 *     with tick = macro, so M=64 decisions land at macros 0, 64, 128 = env
 *     ticks 0, 320, 640); exp(delta) factors precomputed once per macro;
 *  4. five env substeps (eIdx = 5*m .. 5*m+4), each: credit previous-substep
 *     pending, apply due delayed telemetry reports, true up/down (storm subset
 *     is a pure function of eIdx), exogenous draws in fixed per-node order
 *     (Poisson fresh, Poisson burst slot, telemetry uniform — always consumed,
 *     so both race arms see bit-identical exogenous streams), telemetry
 *     delivery from the tick-start true snapshot (Bernoulli p_loss in Cond B;
 *     ideal every-tick delivery in Cond A), believed-up freshness recompute
 *     (delivered within 10 env ticks and last reported link up), pro-rata
 *     fluid buffer admission, three-phase quota service (Back quota, Fresh
 *     budget with oldest-head rollover, Back spillover) over believed-up
 *     candidates with believed (Cond B) or true (Cond A) reference quantities,
 *     served fluid clipped to true-up queues, northbound crediting (same
 *     substep in Cond A, scratch pending credited at the next substep in
 *     Cond B), head-age update, drain-episode accounting;
 *  5. cumulative SLA_v3 pillars recomputed once from cumulative counters.
 *
 * `reset()` resets simulated state AND faults to nominal defaults
 * (makeDefaultFaults(N)); call `setFaults` afterwards to re-apply injections.
 */
export class SandboxEnv {
  private readonly configData: ResolvedSandboxConfig;
  private readonly engine: ShadowNetV2Engine | null;
  private readonly n: number;
  private readonly pLossEff: number;
  private readonly northLagSec: number;

  private _tick = -1;
  private rngState = 0;
  private faults: FaultInjectionState;

  // true state
  private readonly qF: Float64Array;
  private readonly qB: Float64Array;
  private readonly ageF: Float64Array;
  private readonly ageB: Float64Array;
  // believed (shadow) state. bAgeF/bAgeB hold the FROZEN head ages captured
  // in the last delivered telemetry snapshot; effective shadow ages at env
  // tick t are bAge + (t - lastRecvEnvTick) * DT (0 when the believed queue
  // is empty).
  private readonly bqF: Float64Array;
  private readonly bqB: Float64Array;
  private readonly bAgeF: Float64Array;
  private readonly bAgeB: Float64Array;
  private readonly prevBqF: Float64Array;
  private readonly prevBqB: Float64Array;
  private readonly believedUp: boolean[];
  private readonly lastRecvEnvTick: Int32Array;
  private readonly lastReportSentEnvTick: Int32Array;
  // Per-node transit lag of the last RECEIVED heartbeat report
  // (recvEnvTick - sentEnvTick at delivery; frozen while no report arrives).
  private readonly lastTransitLag: Float64Array;
  private readonly hasDelivered: boolean[];
  private readonly lastLinkUp: boolean[];

  // delayed-telemetry rings (flattened per node, depth RING_DEPTH)
  private readonly ringQF: Float64Array;
  private readonly ringQB: Float64Array;
  private readonly ringAgeF: Float64Array;
  private readonly ringAgeB: Float64Array;
  private readonly ringUp: boolean[];
  private readonly ringSent: Int32Array;
  private readonly ringRecv: Int32Array;
  private readonly ringHead: Int32Array;
  private readonly ringTail: Int32Array;
  private readonly ringCount: Int32Array;

  // Cond B northbound pending (credited at the start of the next substep)
  private readonly pendingF: Float64Array;
  private readonly pendingB: Float64Array;
  private readonly pendingDelayF: Float64Array;
  private readonly pendingDelayB: Float64Array;

  // drain episodes (link-restore -> empty accounting)
  private readonly drainActive: boolean[];
  private readonly drainStartEnvTick: Int32Array;
  private readonly prevUpScratch: boolean[];

  // scratch (preallocated; hot path stays allocation-free apart from snapshot)
  private readonly scheduledDownScratch: boolean[];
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
  private readonly effAgeFScratch: Float64Array;
  private readonly effAgeBScratch: Float64Array;
  private readonly expDn: Float64Array;
  private readonly expDb: Float64Array;
  private readonly orderScratch: Int32Array;
  private readonly logFScratch: Float64Array;
  private readonly logBScratch: Float64Array;
  private readonly occScratch: Float64Array;
  private readonly wasEmptyF: boolean[];
  private readonly wasEmptyB: boolean[];
  private readonly gScratch: Float64Array;
  private readonly xScratch: Float64Array[];
  // Exact observation snapshot last built by the hot loop (post-EMA), so the
  // diagnostic buildCausalObs() returns precisely what was stepped.
  private readonly lastObsG: Float64Array;
  private readonly lastObsX: Float64Array[];
  private hasLastObs = false;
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

  private readonly p2New = new ReservoirQuantile95(0);
  private readonly p2Back = new ReservoirQuantile95(0);

  // observer EMAs (alpha 0.05), all init 0.
  // delayEma = g12 heartbeat-lag EMA, jitterEma = g13 lag-jitter EMA,
  // g14Ema = g14 stale EMA, sinkEma = g15 sink-ratio EMA.
  private g14Ema = 0;
  private delayEma = 0;
  private jitterEma = 0;
  private sinkEma = 0;
  private prevTickMeanDelay = 0;
  private tokensPrevObs = 0;
  private delivPrevObs = 0;

  // previous cumulative pillars, for exact per-macro inst deltas
  private prevCumFresh = 0;
  private prevCumBack = 0;
  private prevCumPlrOff = 0;
  private prevCumPlrOn = 0;
  private prevCumUndel = 0;

  constructor(config: SandboxConfig) {
    if (!config || typeof config !== 'object') {
      throw new Error('SandboxEnv: config must be an object');
    }
    if (!Number.isInteger(config.N) || config.N < 1 || config.N > 64) {
      throw new Error(`SandboxEnv: N must be an integer in [1, 64] but was ${String(config.N)}`);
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
    if (config.ttlS !== undefined && !Number.isFinite(config.ttlS)) {
      throw new Error(`SandboxEnv: ttlS must be finite but was ${String(config.ttlS)}`);
    }
    if (config.ttlS !== undefined && config.ttlS > 0) {
      throw new Error('SandboxEnv: ttlS>0 fluid TTL not implemented; frozen spec ttl_s=0');
    }
    if (config.telemetryNoiseG14 !== undefined && !Number.isFinite(config.telemetryNoiseG14)) {
      throw new Error(`SandboxEnv: telemetryNoiseG14 must be finite but was ${String(config.telemetryNoiseG14)}`);
    }
    if (config.telemetryLossProb !== undefined && !Number.isFinite(config.telemetryLossProb)) {
      throw new Error(`SandboxEnv: telemetryLossProb must be finite but was ${String(config.telemetryLossProb)}`);
    }
    if (config.telemetryDelayTicks !== undefined && !Number.isFinite(config.telemetryDelayTicks)) {
      throw new Error(
        `SandboxEnv: telemetryDelayTicks must be finite but was ${String(config.telemetryDelayTicks)}`,
      );
    }
    if (config.stochasticSchedule !== undefined) {
      validateStochasticSchedule(config.stochasticSchedule, config.N);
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
    const noiseRaw =
      config.telemetryLossProb !== undefined
        ? config.telemetryLossProb
        : config.telemetryNoiseG14 !== undefined
          ? config.telemetryNoiseG14
          : 0.07;
    const pLossRaw = clip(noiseRaw, 0.0, 0.30);
    const delayRaw = config.telemetryDelayTicks === undefined ? 0 : config.telemetryDelayTicks;
    const telemetryDelayTicks = Math.min(10, Math.max(0, Math.trunc(delayRaw)));

    const resolved: ResolvedSandboxConfig = {
      N: n,
      cond: config.cond,
      bCap,
      baseRho: clip(baseRhoRaw, 0.40, 1.15),
      telemetryNoiseG14: pLossRaw,
      telemetryLossProb: pLossRaw,
      telemetryDelayTicks,
      ttlS: SANDBOX_TTL_SECONDS,
      policy: config.policy,
      trustRegionOn: config.trustRegionOn === undefined ? true : config.trustRegionOn,
      knockoutMode: config.knockoutMode === undefined ? 'full' : config.knockoutMode,
      seed: config.seed >>> 0,
    };
    if (config.weights !== undefined) {
      resolved.weights = config.weights;
    }
    if (config.stochasticSchedule !== undefined) {
      resolved.stochasticSchedule = cloneStochasticSchedule(config.stochasticSchedule);
    }
    this.configData = resolved;
    this.n = n;
    this.engine = isV22c ? new ShadowNetV2Engine(config.weights as ShadowNetWeightsJSON) : null;
    // Cond A is ideal telemetry: effective loss 0 and no delivery delay.
    this.pLossEff = config.cond === 'A' ? 0 : pLossRaw;
    this.northLagSec = config.cond === 'A' ? NORTH_LAG_COND_A : NORTH_LAG_COND_B;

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
    this.lastRecvEnvTick = new Int32Array(n);
    this.lastReportSentEnvTick = new Int32Array(n);
    this.lastTransitLag = new Float64Array(n);
    this.hasDelivered = new Array<boolean>(n).fill(true);
    this.lastLinkUp = new Array<boolean>(n).fill(true);

    const ringSize = n * RING_DEPTH;
    this.ringQF = new Float64Array(ringSize);
    this.ringQB = new Float64Array(ringSize);
    this.ringAgeF = new Float64Array(ringSize);
    this.ringAgeB = new Float64Array(ringSize);
    this.ringUp = new Array<boolean>(ringSize).fill(false);
    this.ringSent = new Int32Array(ringSize);
    this.ringRecv = new Int32Array(ringSize);
    this.ringHead = new Int32Array(n);
    this.ringTail = new Int32Array(n);
    this.ringCount = new Int32Array(n);

    this.pendingF = new Float64Array(n);
    this.pendingB = new Float64Array(n);
    this.pendingDelayF = new Float64Array(n);
    this.pendingDelayB = new Float64Array(n);

    this.drainActive = new Array<boolean>(n).fill(false);
    this.drainStartEnvTick = new Int32Array(n);
    this.prevUpScratch = new Array<boolean>(n).fill(true);

    this.scheduledDownScratch = new Array<boolean>(n).fill(false);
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
    this.effAgeFScratch = new Float64Array(n);
    this.effAgeBScratch = new Float64Array(n);
    this.expDn = new Float64Array(n);
    this.expDb = new Float64Array(n);
    this.orderScratch = new Int32Array(n);
    this.logFScratch = new Float64Array(n);
    this.logBScratch = new Float64Array(n);
    this.occScratch = new Float64Array(n);
    this.wasEmptyF = new Array<boolean>(n).fill(false);
    this.wasEmptyB = new Array<boolean>(n).fill(false);
    this.gScratch = new Float64Array(18);
    this.xScratch = [];
    this.lastObsX = [];
    for (let i = 0; i < n; i++) {
      this.xScratch.push(new Float64Array(10));
      this.lastObsX.push(new Float64Array(10));
    }
    this.lastObsG = new Float64Array(18);
    this.maskScratch = new Float64Array(n).fill(1);
    this.zeroDelta = new Float64Array(n);

    this.faults = makeDefaultFaults(n);
    this.rngState = this.configData.seed;
    const p95Seed = (this.configData.seed ^ 0x51ab27) >>> 0;
    this.p2New.reset(p95Seed);
    this.p2Back.reset(p95Seed);
  }

  /** Normalized configuration (treat as read-only). */
  get config(): Readonly<ResolvedSandboxConfig> {
    return this.configData;
  }

  /** Last simulated macro tick index; -1 before the first step. */
  get tick(): number {
    return this._tick;
  }

  /** Last simulated macro tick index (same value as `tick`). */
  get macroTick(): number {
    return this._tick;
  }

  /** Completed env ticks: 0 before the first step, 5*(macroTick+1) after. */
  get envTick(): number {
    return this._tick < 0 ? 0 : (this._tick + 1) * K_MACRO;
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
   * Zero queues/counters/RNG/ages, macro tick = -1, believed state to the
   * virtual t0 report (lastRecv = lastSent = 0, hasDelivered, lastLinkUp,
   * believedUp all true), pending/drain/ring/reservoir state, EMAs, engine
   * GRU/held state, AND faults back to nominal defaults
   * (makeDefaultFaults(N)). With no argument the current config seed is
   * reused, so reset() reproduces the identical sequence.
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
    this.lastRecvEnvTick.fill(0);
    this.lastReportSentEnvTick.fill(0);
    this.lastTransitLag.fill(0);
    this.hasLastObs = false;
    this.hasDelivered.fill(true);
    this.lastLinkUp.fill(true);
    this.ringHead.fill(0);
    this.ringTail.fill(0);
    this.ringCount.fill(0);
    this.pendingF.fill(0);
    this.pendingB.fill(0);
    this.pendingDelayF.fill(0);
    this.pendingDelayB.fill(0);
    this.drainActive.fill(false);
    this.drainStartEnvTick.fill(0);
    this.prevUpScratch.fill(true);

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
    const p95Seed = (this.configData.seed ^ 0x51ab27) >>> 0;
    this.p2New.reset(p95Seed);
    this.p2Back.reset(p95Seed);

    this.g14Ema = 0;
    this.delayEma = 0;
    this.jitterEma = 0;
    this.sinkEma = 0;
    this.prevTickMeanDelay = 0;
    this.tokensPrevObs = 0;
    this.delivPrevObs = 0;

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
    // Knuth algorithm; lam here is <= ~23 so this stays cheap.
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
   * Once-per-macro observer EMA updates at envNow (kernel env ticks):
   *  - g14: EMA(0.05) of the fraction of nodes with silentTicks > 10;
   *  - g12/g13: EMA(0.05) of mean heartbeat transit lag / 30 and of
   *    |meanLag - prevMeanLag| / 30, where each delivered node's lag is its
   *    stored recv-sent transit time (shadow_observer core semantics);
   *    held unchanged when no node has a delivered report;
   *  - g15: EMA(0.05) of credited-delivery delta over the NOMINAL token delta
   *    (envNow*120 - tokensPrevObs), held when the token delta is not positive.
   */
  private updateObsEmas(envNow: number): void {
    const n = this.n;
    let missingCount = 0;
    let deliveredCount = 0;
    let lagSum = 0;
    for (let i = 0; i < n; i++) {
      if (envNow - this.lastRecvEnvTick[i] > 10) {
        missingCount += 1;
      }
      if (this.hasDelivered[i]) {
        deliveredCount += 1;
        lagSum += this.lastTransitLag[i];
      }
    }
    const missingFrac = missingCount / n;
    this.g14Ema = this.g14Ema + 0.05 * (missingFrac - this.g14Ema);
    if (deliveredCount > 0) {
      const meanLag = lagSum / deliveredCount;
      this.delayEma = this.delayEma + 0.05 * (meanLag / 30 - this.delayEma);
      this.jitterEma =
        this.jitterEma + 0.05 * (Math.abs(meanLag - this.prevTickMeanDelay) / 30 - this.jitterEma);
      this.prevTickMeanDelay = meanLag;
    }
    const tokensCumNominal = envNow * TOKENS_PER_ENV_TICK;
    const delivCum = this.delivNewTotal + this.delivBackTotal;
    const tokDelta = tokensCumNominal - this.tokensPrevObs;
    const delDelta = delivCum - this.delivPrevObs;
    const sinkRatio = tokDelta > 0 ? delDelta / tokDelta : this.sinkEma;
    this.sinkEma = this.sinkEma + 0.05 * (sinkRatio - this.sinkEma);
    this.tokensPrevObs = tokensCumNominal;
    this.delivPrevObs = delivCum;
  }

  /**
   * Causal observation from BELIEVED state only (never true queues/up/capacity),
   * at kernel env tick envNow. silentTicks_i = envNow - lastRecvEnvTick[i].
   * Effective shadow head ages are bAge + silentTicks*DT (0 for an empty
   * believed queue); g17 adds silentTicks*DT once more, matching the literal
   * frozen composition log1p(sh_head_b_age + silent*dt)/4 where sh_head_b_age
   * already advanced once from the frozen snapshot.
   *   g0 mean occ, g1 max occ, g2 std occ            occ_i = bCap>0 ? (bqF+bqB)/bCap : 0
   *   g3 mean log1p(bqF/1200), g4 mean log1p(bqB/1200)
   *   g5 std log1p(bqF/1200),  g6 std log1p(bqB/1200)
   *   g7 mean ΔbqF, g8 mean ΔbqB   (vs believed queues at the previous macro obs)
   *   g9 fraction silentTicks > 5
   *   g10 bCap>0 ? clip(log1p(bCap)/log1p(8000),0,1) : 0   (finite-buffer flag)
   *   g11 log(max(1,N))/log(100)
   *   g12 heartbeat-lag EMA, g13 heartbeat-jitter EMA, g14 stale (>10 tick) EMA,
   *   g15 sink-ratio EMA
   *   g16 max silentTicks/300, g17 mean log1p(shAgeB + silentTicks*DT)/4
   *   x0 log1p(bqF/1200), x1 log1p(bqB/1200), x2 bCap>0 ? clip(bqB/bCap,0,2) : 0
   *   x3 ΔbqF, x4 ΔbqB, x5 log1p(shAgeF)/4, x6 log1p(shAgeB)/4, x7 silentTicks/300
   *   x8 clip(bqF/max(1,envNow)), x9 bCap>0 ? clip((occ-meanOcc)/(stdOcc+1e-4),-10,10) : 0
   * All entries clipped to [-10,10]; non-finite becomes 0.
   */
  private buildObsIntoScratch(envNow: number): void {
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
      const silentTicks = envNow - this.lastRecvEnvTick[i];
      if (silentTicks > 5) {
        silentCount += 1;
      }
      if (silentTicks > maxSilent) {
        maxSilent = silentTicks;
      }
      const shAgeB =
        this.bqB[i] > EPS ? Math.max(0, this.bAgeB[i] + silentTicks * DT) : 0;
      sumLogAgeB += Math.log1p(shAgeB + Math.max(0, silentTicks) * DT) / 4;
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

    const denomTick = Math.max(1, envNow);
    for (let i = 0; i < n; i++) {
      const silentTicks = envNow - this.lastRecvEnvTick[i];
      const shAgeF =
        this.bqF[i] > EPS ? Math.max(0, this.bAgeF[i] + silentTicks * DT) : 0;
      const shAgeB =
        this.bqB[i] > EPS ? Math.max(0, this.bAgeB[i] + silentTicks * DT) : 0;
      const x = this.xScratch[i];
      x[0] = this.logFScratch[i];
      x[1] = this.logBScratch[i];
      x[2] = bCap > 0 ? clip(this.bqB[i] / bCap, 0, 2) : 0;
      x[3] = this.bqF[i] - this.prevBqF[i];
      x[4] = this.bqB[i] - this.prevBqB[i];
      x[5] = Math.log1p(shAgeF) / 4;
      x[6] = Math.log1p(shAgeB) / 4;
      x[7] = silentTicks / 300;
      x[8] = this.bqF[i] / denomTick;
      x[9] = bCap > 0 ? clip((this.occScratch[i] - meanOcc) / (stdOcc + 1e-4), -10, 10) : 0;
      for (let j = 0; j < 10; j++) {
        x[j] = clipObs(x[j]);
      }
    }
  }

  /**
   * Diagnostic copy of the exact causal observation the hot loop built (and
   * stepped) for the current/last macro: the post-EMA snapshot cached at
   * decision time, never a rebuilt approximation. Before the first step no
   * snapshot exists, so the current believed state is built read-only at
   * envNow = (_tick+1)*K_MACRO (0 when _tick < 0; buildObsIntoScratch never
   * mutates EMA state — this also serves state-injection diagnostics that
   * poke believed state/_tick before any step). EMA state is
   * never advanced here.
   */
  buildCausalObs(): SandboxCausalObs {
    if (!this.hasLastObs) {
      const envNowDiag = this._tick < 0 ? 0 : (this._tick + 1) * K_MACRO;
      this.buildObsIntoScratch(envNowDiag);
      const nodeObs: number[][] = [];
      for (let i = 0; i < this.n; i++) {
        nodeObs.push(Array.from(this.xScratch[i]));
      }
      return { gObs: Array.from(this.gScratch), nodeObs };
    }
    const nodeObs: number[][] = [];
    for (let i = 0; i < this.n; i++) {
      nodeObs.push(Array.from(this.lastObsX[i]));
    }
    return { gObs: Array.from(this.lastObsG), nodeObs };
  }

  /**
   * Proportional capped allocation: splits `quota` over nodes with
   * weights[i] > 0 in proportion to weight, never exceeding queue[i], and
   * iteratively redistributes leftover quota to uncapped nodes until the
   * quota is consumed or every candidate is capped (at most N+2 passes).
   * Returns the consumed (accounted) total.
   */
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
    for (let pass = 0; pass <= this.n + 1; pass++) {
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
      let progressed = 0;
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
        progressed += served;
      }
      if (progressed <= EPS) {
        break;
      }
    }
    return consumed;
  }

  /** Insertion sort of orderScratch[0:count] by ages desc, tie node index asc. */
  private sortOrderDesc(count: number, ages: Float64Array): void {
    const order = this.orderScratch;
    for (let a = 1; a < count; a++) {
      const key = order[a];
      const keyAge = ages[key];
      let j = a - 1;
      while (j >= 0) {
        const other = order[j];
        const otherAge = ages[other];
        if (otherAge > keyAge || (otherAge === keyAge && other < key)) {
          break;
        }
        order[j + 1] = other;
        j -= 1;
      }
      order[j + 1] = key;
    }
  }

  /** Credit Cond B pending fluid (one substep of northbound lag) into totals. */
  private creditPending(): void {
    if (this.configData.cond === 'A') {
      return;
    }
    for (let i = 0; i < this.n; i++) {
      const pf = this.pendingF[i];
      if (pf > EPS) {
        const d = this.pendingDelayF[i];
        this.delivNewTotal += pf;
        this.sumNewDelay += pf * d;
        if (d > 1.0) {
          this.freshMissTotal += pf;
        }
        this.p2New.add(d);
        this.pendingF[i] = 0;
        this.pendingDelayF[i] = 0;
      }
      const pb = this.pendingB[i];
      if (pb > EPS) {
        const d = this.pendingDelayB[i];
        this.delivBackTotal += pb;
        this.sumBackDelay += pb * d;
        this.p2Back.add(d);
        this.pendingB[i] = 0;
        this.pendingDelayB[i] = 0;
      }
    }
  }

  /** Apply delayed telemetry reports whose recv tick has arrived. */
  private deliverRingDue(envNowAfter: number): void {
    if (this.configData.cond === 'A' || this.configData.telemetryDelayTicks <= 0) {
      return;
    }
    for (let i = 0; i < this.n; i++) {
      const base = i * RING_DEPTH;
      while (this.ringCount[i] > 0) {
        const slot = base + this.ringHead[i];
        if (this.ringRecv[slot] > envNowAfter) {
          break;
        }
        this.bqF[i] = this.ringQF[slot];
        this.bqB[i] = this.ringQB[slot];
        this.bAgeF[i] = this.ringAgeF[slot];
        this.bAgeB[i] = this.ringAgeB[slot];
        this.lastLinkUp[i] = this.ringUp[slot];
        this.lastReportSentEnvTick[i] = this.ringSent[slot];
        this.lastRecvEnvTick[i] = this.ringRecv[slot];
        this.lastTransitLag[i] = this.ringRecv[slot] - this.ringSent[slot];
        this.hasDelivered[i] = true;
        this.ringHead[i] = (this.ringHead[i] + 1) % RING_DEPTH;
        this.ringCount[i] -= 1;
      }
    }
  }

  /** Push a tick-start true snapshot into the node's delivery ring. */
  private pushRing(i: number, sentTick: number): void {
    const base = i * RING_DEPTH;
    const slot = base + this.ringTail[i];
    this.ringQF[slot] = this.qF[i];
    this.ringQB[slot] = this.qB[i];
    this.ringAgeF[slot] = this.ageF[i];
    this.ringAgeB[slot] = this.ageB[i];
    this.ringUp[slot] = this.upScratch[i];
    this.ringSent[slot] = sentTick;
    this.ringRecv[slot] = sentTick + this.configData.telemetryDelayTicks;
    this.ringTail[i] = (this.ringTail[i] + 1) % RING_DEPTH;
    if (this.ringCount[i] >= RING_DEPTH) {
      this.ringHead[i] = (this.ringHead[i] + 1) % RING_DEPTH;
    } else {
      this.ringCount[i] += 1;
    }
  }

  /** Recompute effective believed head ages at envNowAfter (Cond B weights). */
  private refreshEffAges(envNowAfter: number): void {
    for (let i = 0; i < this.n; i++) {
      const silentTicks = envNowAfter - this.lastRecvEnvTick[i];
      this.effAgeFScratch[i] =
        this.bqF[i] > EPS ? Math.max(0, this.bAgeF[i] + silentTicks * DT) : 0;
      this.effAgeBScratch[i] =
        this.bqB[i] > EPS ? Math.max(0, this.bAgeB[i] + silentTicks * DT) : 0;
    }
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

  /** Advance one macro (= K_MACRO env substeps). Alias for step(). */
  stepTick(): SandboxTickSnapshot {
    const n = this.n;
    const cfg = this.configData;
    const macro = this._tick + 1;
    const envNow = K_MACRO * macro;
    const faults = this.faults;
    const derating = faults.deratingFactor;
    const isCondA = cfg.cond === 'A';

    // 1. Northbound pending left over from the previous macro credits now,
    //    before this macro's observation (Cond B 1-env-tick lag).
    this.creditPending();

    // 2. Once-per-macro EMA updates, then the causal observation at envNow.
    this.updateObsEmas(envNow);
    this.buildObsIntoScratch(envNow);
    // Cache the exact stepped observation for buildCausalObs() diagnostics.
    this.lastObsG.set(this.gScratch);
    for (let i = 0; i < n; i++) {
      this.lastObsX[i].set(this.xScratch[i]);
    }
    this.hasLastObs = true;

    // 3. Policy forwarded once per macro. M=64 decisions at macros 0,64,128.
    let rbBase = 0;
    let rbEff = 0.2;
    let trustLow = 0;
    let trustHigh = 0.45;
    let deltaRb = 0;
    let deltaNArr: ArrayLike<number> = this.zeroDelta;
    let deltaBArr: ArrayLike<number> = this.zeroDelta;
    let lastStepOutput: StepOutput | null = null;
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
        tick: macro,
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
      lastStepOutput = out;
      rbBase = out.rbBase;
      rbEff = clip(out.rbEff, 0.0, 0.45);
      trustLow = out.trustLow;
      trustHigh = out.trustHigh;
      deltaRb = out.deltaRbApplied;
      deltaNArr = out.deltaN;
      deltaBArr = out.deltaB;
    }
    // Believed queues at this observation become prevBq for the next macro.
    this.prevBqF.set(this.bqF);
    this.prevBqB.set(this.bqB);
    // exp(delta) factors are constant across the 5 substeps of this macro.
    for (let i = 0; i < n; i++) {
      this.expDn[i] = Math.exp(clip(deltaNArr[i], -2, 2));
      this.expDb[i] = Math.exp(clip(deltaBArr[i], -2, 2));
    }

    // Scheduled exogenous state for this macro (pure function of macro; no
    // extra RNG draws). Without a schedule every term reduces to the legacy
    // values, so legacy behaviour is unchanged.
    const scheduledDown = this.scheduledDownScratch;
    scheduledDown.fill(false);
    let scheduledBurst = false;
    let effectiveDerating = derating;
    const schedule = cfg.stochasticSchedule;
    if (schedule !== undefined) {
      for (let w = 0; w < schedule.outageWaves.length; w++) {
        const wave = schedule.outageWaves[w];
        if (macro >= wave.startMacro && macro < wave.endMacro) {
          for (let k = 0; k < wave.nodes.length; k++) {
            const node = wave.nodes[k];
            if (node >= 0 && node < n) {
              scheduledDown[node] = true;
            }
          }
        }
      }
      for (let w = 0; w < schedule.backlogBurstWaves.length; w++) {
        const wave = schedule.backlogBurstWaves[w];
        if (macro >= wave.startMacro && macro < wave.endMacro) {
          scheduledBurst = true;
          break;
        }
      }
      let minWaveFactor = 1;
      for (let w = 0; w < schedule.deratingWaves.length; w++) {
        const wave = schedule.deratingWaves[w];
        if (macro >= wave.startMacro && macro < wave.endMacro && wave.factor < minWaveFactor) {
          minWaveFactor = wave.factor;
        }
      }
      effectiveDerating = clip(derating * minWaveFactor, 0.55, 1.0);
    }

    const lamFresh = cfg.baseRho * (TOKENS_PER_ENV_TICK / n);
    const lamBurst = BURST_LAMBDA_FRACTION * (TOKENS_PER_ENV_TICK / n);
    const tokensSub = TOKENS_PER_ENV_TICK * effectiveDerating;
    const bCap = cfg.bCap;
    let macroGenNew = 0;
    let macroGenBack = 0;

    // 4. Five env substeps.
    for (let sub = 0; sub < K_MACRO; sub++) {
      const eIdx = K_MACRO * macro + sub;
      const envNowAfter = eIdx + 1;

      // Credit pending from the previous substep (no-op at substep 0, where
      // the macro-boundary credit above already applied it).
      this.creditPending();
      // Apply delayed telemetry reports due this substep, before capturing
      // the new tick-start snapshot.
      this.deliverRingDue(envNowAfter);

      // True up/down (storm subset is a pure env-tick function -> identical
      // on both race arms).
      const stormPhase = Math.floor(eIdx / 16);
      for (let i = 0; i < n; i++) {
        const stormDown = faults.outageStormActive && (i + stormPhase) % 4 === 0;
        this.upScratch[i] = !faults.outageNodes[i] && !stormDown && !scheduledDown[i];
      }

      // Tick-start true state capture (pre-arrival): head ages for grant
      // delays, emptiness for the head-age update.
      this.startAgeF.set(this.ageF);
      this.startAgeB.set(this.ageB);
      for (let i = 0; i < n; i++) {
        this.wasEmptyF[i] = this.qF[i] <= EPS;
        this.wasEmptyB[i] = this.qB[i] <= EPS;
      }

      // Exogenous draws, fixed per-node order: fresh Poisson, burst Poisson,
      // telemetry uniform. Always consumed, independent of policy/faults.
      for (let i = 0; i < n; i++) {
        this.freshRaw[i] = this.poisson(lamFresh);
        this.burstRaw[i] = this.poisson(lamBurst);
        this.telemetryU[i] = this.nextUniform();
      }

      // Telemetry delivery from the tick-start snapshot. Cond A ideal
      // delivers every substep; Cond B applies Bernoulli loss and the
      // configured delivery delay (misses hold the believed state).
      for (let i = 0; i < n; i++) {
        if (isCondA) {
          this.bqF[i] = this.qF[i];
          this.bqB[i] = this.qB[i];
          this.bAgeF[i] = this.ageF[i];
          this.bAgeB[i] = this.ageB[i];
          this.lastLinkUp[i] = this.upScratch[i];
          this.lastReportSentEnvTick[i] = envNowAfter;
          this.lastRecvEnvTick[i] = envNowAfter;
          this.lastTransitLag[i] = 0;
          this.hasDelivered[i] = true;
        } else if (!(this.telemetryU[i] < this.pLossEff)) {
          if (cfg.telemetryDelayTicks <= 0) {
            this.bqF[i] = this.qF[i];
            this.bqB[i] = this.qB[i];
            this.bAgeF[i] = this.ageF[i];
            this.bAgeB[i] = this.ageB[i];
            this.lastLinkUp[i] = this.upScratch[i];
            this.lastReportSentEnvTick[i] = envNowAfter;
            this.lastRecvEnvTick[i] = envNowAfter;
            this.hasDelivered[i] = true;
          } else {
            this.pushRing(i, envNowAfter);
          }
        }
      }
      // Believed-up freshness rule (1.0s = 10 env ticks window). Cond A
      // reduces to true-up because delivery happens every substep.
      for (let i = 0; i < n; i++) {
        this.believedUp[i] =
          this.hasDelivered[i] &&
          this.lastLinkUp[i] &&
          envNowAfter - this.lastRecvEnvTick[i] <= 10;
      }
      this.refreshEffAges(envNowAfter);

      // Arrivals + pro-rata fluid buffer admission. Arrivals generated while
      // truly DOWN are classified backfill; burst arrivals are always
      // backfill. Generated counters include dropped fluid. Fresh/backfill
      // share the per-node room proportionally to their generated amounts
      // (residual goes fresh first); drops are classified by true link state.
      for (let i = 0; i < n; i++) {
        const up = this.upScratch[i];
        const freshComp = up ? this.freshRaw[i] : 0;
        // Cond B accepts burst arrivals only inside the bounded periodic
        // burst window (draws above are still always consumed); Cond A
        // keeps the permanent flag behaviour.
        const burstOn =
          (faults.backlogBurstActive &&
            (isCondA || eIdx % COND_B_BURST_PERIOD_TICKS < COND_B_BURST_ON_TICKS)) ||
          scheduledBurst;
        const burstAccepted = burstOn ? this.burstRaw[i] : 0;
        const backComp = (up ? 0 : this.freshRaw[i]) + burstAccepted;
        macroGenNew += freshComp;
        macroGenBack += backComp;
        this.genNewTotal += freshComp;
        this.genBackTotal += backComp;

        let admitFresh = freshComp;
        let admitBack = backComp;
        if (bCap > 0) {
          let room = bCap - (this.qF[i] + this.qB[i]);
          if (room < 0) {
            room = 0;
          }
          const genTot = freshComp + backComp;
          if (room < genTot) {
            const fracFresh = genTot > 0 ? freshComp / genTot : 0;
            admitFresh = Math.min(freshComp, room * fracFresh);
            admitBack = Math.min(backComp, room - admitFresh);
            let residual = room - admitFresh - admitBack;
            if (residual > 0) {
              const addFresh = Math.min(freshComp - admitFresh, residual);
              admitFresh += addFresh;
              residual -= addFresh;
              if (residual > 0) {
                admitBack += Math.min(backComp - admitBack, residual);
              }
            }
            const dropped = freshComp - admitFresh + (backComp - admitBack);
            if (dropped > 0) {
              if (up) {
                this.dropsOnlineTotal += dropped;
              } else {
                this.dropsOfflineTotal += dropped;
              }
            }
          }
        }
        this.qF[i] += admitFresh;
        this.qB[i] += admitBack;

        // Drain episode opens on a false->true link restore with work left.
        if (
          !this.drainActive[i] &&
          !this.prevUpScratch[i] &&
          up &&
          this.qF[i] + this.qB[i] + this.pendingF[i] + this.pendingB[i] > EPS
        ) {
          this.drainActive[i] = true;
          this.drainStartEnvTick[i] = envNowAfter;
        }
      }
      this.preSvcF.set(this.qF);
      this.preSvcB.set(this.qB);

      // Reference quantities for the allocator: Cond B believed queues with
      // effective ages; Cond A true post-admission queues with tick-start
      // ages. Candidates are believed-up nodes only.
      const refQF = isCondA ? this.preSvcF : this.bqF;
      const refQB = isCondA ? this.preSvcB : this.bqB;
      const refAgeF = isCondA ? this.startAgeF : this.effAgeFScratch;
      const refAgeB = isCondA ? this.startAgeB : this.effAgeBScratch;

      // Phase 1: Back quota.
      for (let i = 0; i < n; i++) {
        if (this.believedUp[i] && refQB[i] > EPS) {
          this.weightsB[i] = (1 + (0.75 * Math.log1p(refAgeB[i])) / 4) * this.expDb[i];
        } else {
          this.weightsB[i] = 0;
        }
      }
      const quotaBack = rbEff * tokensSub;
      let accountedB = this.allocateQuota(quotaBack, refQB, this.weightsB, this.allocB);

      // Phase 2: Fresh budget (remaining after accounted Back) with
      // uncapped head-age weights, proportional-capped, then oldest-head
      // rollover of any leftover.
      let budgetF = tokensSub - accountedB;
      if (budgetF < 0) {
        budgetF = 0;
      }
      for (let i = 0; i < n; i++) {
        if (this.believedUp[i] && refQF[i] > EPS) {
          this.weightsF[i] = (1 + 4 * refAgeF[i]) * this.expDn[i];
        } else {
          this.weightsF[i] = 0;
        }
      }
      let accountedF = this.allocateQuota(budgetF, refQF, this.weightsF, this.allocF);
      let leftoverF = budgetF - accountedF;
      if (leftoverF > EPS) {
        let count = 0;
        for (let i = 0; i < n; i++) {
          if (this.believedUp[i] && refQF[i] - this.allocF[i] > EPS) {
            this.orderScratch[count] = i;
            count += 1;
          }
        }
        this.sortOrderDesc(count, refAgeF);
        for (let c = 0; c < count && leftoverF > EPS; c++) {
          const i = this.orderScratch[c];
          const avail = refQF[i] - this.allocF[i];
          if (avail <= EPS) {
            continue;
          }
          const add = Math.min(avail, leftoverF);
          this.allocF[i] += add;
          accountedF += add;
          leftoverF -= add;
        }
      }

      // Phase 3: Back spillover of the remaining tokens, oldest head first.
      let rem2 = tokensSub - accountedB - accountedF;
      if (rem2 > EPS) {
        let count = 0;
        for (let i = 0; i < n; i++) {
          if (this.believedUp[i] && refQB[i] - this.allocB[i] > EPS) {
            this.orderScratch[count] = i;
            count += 1;
          }
        }
        this.sortOrderDesc(count, refAgeB);
        for (let c = 0; c < count && rem2 > EPS; c++) {
          const i = this.orderScratch[c];
          const avail = refQB[i] - this.allocB[i];
          if (avail <= EPS) {
            continue;
          }
          const add = Math.min(avail, rem2);
          this.allocB[i] += add;
          accountedB += add;
          rem2 -= add;
        }
      }

      // Actual served fluid is clipped to truly-up queues; grants against
      // believed-up-but-truly-down nodes bounce and are not recycled within
      // this substep (accounted semantics). Grant delay is the tick-start
      // head age plus the northbound lag. Cond A credits immediately;
      // Cond B parks the fluid in pending for the next substep.
      for (let i = 0; i < n; i++) {
        const up = this.upScratch[i];
        let servedF = up ? Math.min(this.allocF[i], this.qF[i]) : 0;
        if (servedF > EPS) {
          const delayD = this.startAgeF[i] + 0.5 * DT + this.northLagSec;
          this.qF[i] -= servedF;
          if (this.qF[i] < EPS && this.qF[i] > -EPS) {
            this.qF[i] = 0;
          }
          if (isCondA) {
            this.delivNewTotal += servedF;
            this.sumNewDelay += servedF * delayD;
            if (delayD > 1.0) {
              this.freshMissTotal += servedF;
            }
            this.p2New.add(delayD);
          } else {
            this.pendingF[i] += servedF;
            this.pendingDelayF[i] = delayD;
          }
        } else {
          servedF = 0;
        }
        let servedB = up ? Math.min(this.allocB[i], this.qB[i]) : 0;
        if (servedB > EPS) {
          const delayD = this.startAgeB[i] + 0.5 * DT + this.northLagSec;
          this.qB[i] -= servedB;
          if (this.qB[i] < EPS && this.qB[i] > -EPS) {
            this.qB[i] = 0;
          }
          if (isCondA) {
            this.delivBackTotal += servedB;
            this.sumBackDelay += servedB * delayD;
            this.p2Back.add(delayD);
          } else {
            this.pendingB[i] += servedB;
            this.pendingDelayB[i] = delayD;
          }
        } else {
          servedB = 0;
        }
        void servedF;
        void servedB;
      }

      // Head-age update. Empty queues reset to 0. A queue that was empty at
      // substep start (head arrived this substep) ages by DT/2; otherwise
      // the existing head ages by DT. Ages are capped at 600s.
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
        // Drain episode completion: restored node fully emptied, pending too.
        if (
          this.drainActive[i] &&
          this.qF[i] + this.qB[i] <= EPS &&
          this.pendingF[i] + this.pendingB[i] <= EPS
        ) {
          this.drainsTotal += 1;
          this.sumDrainTime += (envNowAfter - this.drainStartEnvTick[i]) * DT;
          this.drainActive[i] = false;
        }
        this.prevUpScratch[i] = this.upScratch[i];
      }
    }

    // 5. Cumulative pillars + exact instantaneous deltas (once per macro).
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

    const envTickDone = K_MACRO * (macro + 1);
    let worstAge = 0;
    let sumAgeF = 0;
    let totalQueue = 0;
    let inflightFresh = 0;
    let inflightBack = 0;
    const believedAgeFresh: number[] = new Array<number>(n);
    const believedAgeBack: number[] = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      if (this.ageF[i] > worstAge) {
        worstAge = this.ageF[i];
      }
      sumAgeF += this.ageF[i];
      totalQueue += this.qF[i] + this.qB[i];
      inflightFresh += this.pendingF[i];
      inflightBack += this.pendingB[i];
      const silentTicks = envTickDone - this.lastRecvEnvTick[i];
      believedAgeFresh[i] =
        this.bqF[i] > EPS ? Math.max(0, this.bAgeF[i] + silentTicks * DT) : 0;
      believedAgeBack[i] =
        this.bqB[i] > EPS ? Math.max(0, this.bAgeB[i] + silentTicks * DT) : 0;
    }

    const trueOutageMask: number[] = new Array<number>(n);
    const believedOutageMask: number[] = new Array<number>(n);
    const trueCapRatio: number[] = new Array<number>(n);
    let trueBeliefMismatch = 0;
    for (let i = 0; i < n; i++) {
      trueOutageMask[i] = this.upScratch[i] ? 0 : 1;
      believedOutageMask[i] = this.believedUp[i] ? 0 : 1;
      trueCapRatio[i] = this.upScratch[i] ? effectiveDerating : 0;
      if (trueOutageMask[i] !== believedOutageMask[i]) {
        trueBeliefMismatch += 1;
      }
    }

    this._tick = macro;

    return {
      tick: macro,
      envTick: envTickDone,
      policy: cfg.policy,
      freshArrival: macroGenNew / (K_MACRO * n),
      backfillArrival: macroGenBack / (K_MACRO * n),
      trueOutageMask,
      believedOutageMask,
      trueCapRatio,
      g14Rate: this.g14Ema,
      qFresh: Array.from(this.qF),
      qBack: Array.from(this.qB),
      ageFresh: Array.from(this.ageF),
      ageBack: Array.from(this.ageB),
      believedQFresh: Array.from(this.bqF),
      believedQBack: Array.from(this.bqB),
      believedAgeFresh,
      believedAgeBack,
      telemetryLossProb: this.pLossEff,
      telemetryDelayTicks: cfg.telemetryDelayTicks,
      lastStepOutput,
      inflightFresh,
      inflightBack,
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

  /** Advance one macro (= K_MACRO env substeps). Alias for stepTick(). */
  step(): SandboxTickSnapshot {
    return this.stepTick();
  }

  /** Advance one macro (= K_MACRO env substeps). Alias for stepTick(). */
  stepMacro(): SandboxTickSnapshot {
    return this.stepTick();
  }
}
