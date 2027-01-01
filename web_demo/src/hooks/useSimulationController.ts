import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  ShadowNetV2Engine,
  ShadowRaceRunner,
  loadReplayBundle,
  loadReplayManifest,
  makeDefaultFaults,
  runLiveReplayDecision,
} from '../engine';
import type {
  FaultInjectionState,
  KnockoutMode,
  RacePolicySpec,
  ReplayBundle,
  ReplayManifestEntry,
  ReplayPolicyArm,
  ReplayPolicyFrame,
  SandboxTickSnapshot,
  ShadowNetWeightsJSON,
  ShadowRaceSnapshot,
  StepOutput,
} from '../engine';
import {
  StochasticRaceRunner,
  comparatorPolicySpecs,
  createStochasticRace,
  generateStochasticScenario,
  hashSeedInput,
  rollFreshSeed,
  runMultiSeedTrialAsync,
} from '../engine/stochasticLab';
import type {
  LabPolicySpec,
  MultiSeedTrialResult,
  StochasticScenario,
  StochasticTier,
  TrialComparator,
} from '../engine/stochasticLab';

export type DemoMode = 'replay' | 'sandbox';
export type ObserverView = 'true' | 'believed';
export type ThemeMode = 'dark' | 'light';
export type PlaybackSpeed = 0.5 | 1 | 4 | 16;

export interface StageNodeView {
  id: number;
  qFresh: number;
  qBack: number;
  capRatio: number;
  deltaN: number;
  deltaB: number;
  trueOutage: boolean;
  believedOutage: boolean;
  /** Sandbox: true head ages. Replay: null (bundles do not record node ages). */
  ageFresh: number | null;
  ageBack: number | null;
  /** Sandbox believed queues/ages when recorded; null/undefined in replay. */
  believedQFresh?: number | null;
  believedQBack?: number | null;
  believedAgeFresh?: number | null;
  believedAgeBack?: number | null;
}

export interface StagePillarView {
  fresh: number;
  back: number;
  plrOff: number;
  plrOn: number;
  undel: number;
}

export interface StagePolicyView {
  armKey: string;
  label: string;
  isAI: boolean;
  rbBase: number;
  rbEff: number;
  trustLow: number;
  trustHigh: number;
  deltaRb: number;
  cumSla: number;
  worstAge: number;
  meanAge: number;
  cumPillars: StagePillarView;
  nodes: StageNodeView[];
}

export interface BrainLiveView {
  muRb: number;
  deltaRbRaw: number;
  deltaRbApplied: number;
  rbEff: number;
  wasClampedLow: boolean;
  wasClampedHigh: boolean;
  hL2Norm: number;
  inferenceMs: number;
  isDecisionTickRb: boolean;
  isDecisionTickNode: boolean;
  ticksUntilNextRbDecision: number;
  trustRegionOn: boolean;
  mRb: number;
  mNode: number;
  heartProgress: number;
  tickInCycle: number;
  active: boolean;
  usedLiveTsEngine: boolean;
  topDeltaNIdx: number;
  topDeltaNVal: number;
  suppressedNodeIdx: number;
  suppressedDeltaNVal: number;
  mismatchCount: number;
  g14Rate: number;
}

export interface StageSnapshot {
  tick: number;
  envTick: number;
  phaseLabel: string;
  N: number;
  cond: 'A' | 'B';
  bCap: number;
  freshArrival: number;
  backfillArrival: number;
  g14Rate: number;
  isDecisionTick: boolean;
  decisionPulse: number;
  left: StagePolicyView;
  right: StagePolicyView;
  brain: BrainLiveView;
}

export interface TelemetrySidePoint {
  cumSla: number;
  cumPillars: StagePillarView;
  worstAge: number;
  meanAge: number;
  rbEff: number;
}

export interface TelemetryPoint {
  tick: number;
  left: TelemetrySidePoint;
  right: TelemetrySidePoint;
}

export interface TelemetryHistory {
  points: TelemetryPoint[];
  cursorIndex: number | null;
}

export interface LiveDecisionResult {
  tick: number;
  output: StepOutput;
  maxAbsDiff: number;
}

export type SandboxPresetId =
  | 'outage_rescue'
  | 'condb_buffer_stress'
  | 'cadence_m64_vs_m1'
  | 'large_n_extrapolation';

export interface SandboxPreset {
  id: SandboxPresetId;
  label: string;
  blurb: string;
  N: 6 | 16 | 32 | 64;
  cond: 'A' | 'B';
  baseRho: number;
  telemetryNoiseG14: number;
  seed: number;
  left: RacePolicySpec;
  right: RacePolicySpec;
  faults: FaultInjectionState;
}

export interface ReplayScenarioMeta {
  badge: string;
  honestNote: string;
  defaultLeftArm: ReplayPolicyArm;
  defaultRightArm: ReplayPolicyArm;
}

export const EXPECTED_MODEL_SHA256 =
  '55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a';

export const DEFAULT_BUNDLE_ID = 'replay_01_condA_outage_rescue';

const ARM_LABELS: Record<ReplayPolicyArm, string> = {
  fixed_c2: 'Fixed-C2',
  rpq: 'RPQ',
  v22c_cm64: 'V2.2c (M=64)',
  v22c_trust_off: 'V2.2c Trust-OFF',
  v22c_m1: 'V2.2c (M=1)',
};

export function replayArmLabel(arm: ReplayPolicyArm): string {
  return ARM_LABELS[arm] ?? arm;
}

function cloneFaults(faults: FaultInjectionState): FaultInjectionState {
  return {
    outageNodes: [...faults.outageNodes],
    outageStormActive: faults.outageStormActive,
    deratingFactor: faults.deratingFactor,
    backlogBurstActive: faults.backlogBurstActive,
  };
}

function resizeOutageNodes(nodes: readonly boolean[], n: number): boolean[] {
  const out = new Array<boolean>(n).fill(false);
  const limit = Math.min(n, nodes.length);
  for (let i = 0; i < limit; i += 1) {
    out[i] = nodes[i] === true;
  }
  return out;
}

function labLeftLabel(comparator: TrialComparator): string {
  switch (comparator) {
    case 'rpq':
      return 'RPQ';
    case 'v22c_trust_off':
      return 'V2.2c Trust-OFF';
    case 'scrambled_v22c':
      return 'V2.2c Scrambled Weights';
    case 'v22c_m1':
      return 'V2.2c (M=1)';
    case 'fixed_c2':
    default:
      return 'Fixed-C2';
  }
}

export const SANDBOX_PRESETS: readonly SandboxPreset[] = [
  {
    id: 'outage_rescue',
    label: 'Outage Rescue (N=6, Cond A)',
    blurb: 'Fixed-C2 vs V2.2c — 1 forced outage + 0.80 capacity derating + backlog burst, Cond A (unbounded)',
    N: 6,
    cond: 'A',
    baseRho: 0.84,
    telemetryNoiseG14: 0.07,
    seed: 42,
    left: { policy: 'fixed_c2', label: 'Fixed-C2' },
    right: {
      policy: 'v22c_cm64',
      label: 'V2.2c (M=64)',
      trustRegionOn: true,
      knockoutMode: 'full',
    },
    faults: {
      outageNodes: [true, false, false, false, false, false],
      outageStormActive: false,
      deratingFactor: 0.8,
      backlogBurstActive: true,
    },
  },
  {
    id: 'condb_buffer_stress',
    label: 'Cond-B Buffer Stress (N=32, ρ=0.87 + Backlog Burst)',
    blurb: 'Trust-OFF vs Trust-ON under finite b_cap=2000 + burst + rotating outage storm',
    N: 32,
    cond: 'B',
    baseRho: 0.87,
    telemetryNoiseG14: 0.07,
    seed: 42,
    left: {
      policy: 'v22c_cm64',
      label: 'V2.2c Trust-OFF',
      trustRegionOn: false,
      knockoutMode: 'full',
    },
    right: {
      policy: 'v22c_cm64',
      label: 'V2.2c Trust-ON',
      trustRegionOn: true,
      knockoutMode: 'full',
    },
    faults: {
      ...makeDefaultFaults(32),
      backlogBurstActive: true,
      outageStormActive: true,
      deratingFactor: 1.0,
    },
  },
  {
    id: 'cadence_m64_vs_m1',
    label: 'Two-Timescale Cadence (N=32, Cond B)',
    blurb: 'V2.2c M=1 (left) vs M=64 (right) on identical streams',
    N: 32,
    cond: 'B',
    baseRho: 0.84,
    telemetryNoiseG14: 0.07,
    seed: 42,
    left: {
      policy: 'v22c_m1',
      label: 'V2.2c (M=1)',
      trustRegionOn: true,
      knockoutMode: 'full',
    },
    right: {
      policy: 'v22c_cm64',
      label: 'V2.2c (M=64)',
      trustRegionOn: true,
      knockoutMode: 'full',
    },
    faults: makeDefaultFaults(32),
  },
  {
    id: 'large_n_extrapolation',
    label: 'Large-N Extrapolation (N=64, Cond B)',
    blurb: 'RPQ vs V2.2c at N=64 under finite buffer',
    N: 64,
    cond: 'B',
    baseRho: 0.84,
    telemetryNoiseG14: 0.07,
    seed: 42,
    left: { policy: 'rpq', label: 'RPQ' },
    right: {
      policy: 'v22c_cm64',
      label: 'V2.2c (M=64)',
      trustRegionOn: true,
      knockoutMode: 'full',
    },
    faults: makeDefaultFaults(64),
  },
];

export function getSandboxPreset(id: SandboxPresetId): SandboxPreset {
  const hit = SANDBOX_PRESETS.find((p) => p.id === id);
  if (!hit) {
    throw new Error(`getSandboxPreset: unknown preset '${String(id)}'`);
  }
  return hit;
}

export const REPLAY_SCENARIO_META: Record<string, ReplayScenarioMeta> = {
  replay_01_condA_outage_rescue: {
    badge: '-51.3% vs Fixed-C2',
    honestNote:
      'Outage rescue: V2.2c keeps rb=0 so fresh traffic is protected while Fixed-C2 wastes tokens on backlog. V2.2c vs RPQ itself is a near tie (about 0.09 pts).',
    defaultLeftArm: 'fixed_c2',
    defaultRightArm: 'v22c_cm64',
  },
  replay_02_condB_safe_trust_region: {
    badge: '+33.57 pts saved vs Trust-OFF',
    honestNote:
      'The trust-region floor prevents rb collapse under finite buffer. Against Fixed-C2 the gain is much smaller (about 1.19 pts); the headline isolates the floor effect.',
    defaultLeftArm: 'v22c_trust_off',
    defaultRightArm: 'v22c_cm64',
  },
  replay_03_condB_cadence_m64_vs_m1: {
    badge: 'M=64 beats M=1 (modest)',
    honestNote:
      'Modest gap only: M=64 is about 0.20 pts better than M=1 and about 1.74 pts better than RPQ on this bundle. Do not oversell the cadence gap.',
    defaultLeftArm: 'v22c_m1',
    defaultRightArm: 'v22c_cm64',
  },
  replay_04_moduleD_4phase_shift: {
    badge: '4-Phase Stress Test · Honest Trade-off',
    honestNote:
      'V2.2c 58.267 vs RPQ 58.131 (+0.14 pts, cm64 slightly WORSE); Fixed-C2 55.716 is LOWEST on this Cond-A probe. Read this bundle as an honest trade-off, not a win.',
    defaultLeftArm: 'fixed_c2',
    defaultRightArm: 'v22c_cm64',
  },
};

function lerp(a: number, b: number, frac: number): number {
  return a + (b - a) * frac;
}

function clampNum(value: number, lo: number, hi: number): number {
  if (value < lo) return lo;
  if (value > hi) return hi;
  return value;
}

function requireFiniteNum(value: number, name: string): void {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new Error(`useSimulationController: ${name} must be finite but was ${String(value)}`);
  }
}

function lerpArray(
  a: readonly number[],
  b: readonly number[],
  frac: number,
  count: number,
): number[] {
  const out = new Array<number>(count).fill(0);
  for (let i = 0; i < count; i += 1) {
    const av = typeof a[i] === 'number' ? a[i] : 0;
    const bv = typeof b[i] === 'number' ? b[i] : av;
    out[i] = lerp(av, bv, frac);
  }
  return out;
}

function topAndSuppressed(values: readonly number[]): {
  topIdx: number;
  topVal: number;
  supIdx: number;
  supVal: number;
} {
  let topIdx = -1;
  let topVal = Number.NEGATIVE_INFINITY;
  let supIdx = -1;
  let supVal = Number.POSITIVE_INFINITY;
  for (let i = 0; i < values.length; i += 1) {
    const v = values[i];
    if (v > topVal) {
      topVal = v;
      topIdx = i;
    }
    if (v < supVal) {
      supVal = v;
      supIdx = i;
    }
  }
  if (topIdx < 0) {
    topVal = 0;
  }
  if (supIdx < 0) {
    supVal = 0;
  }
  return { topIdx, topVal, supIdx, supVal };
}

function fallbackFramePolicy(
  bundle: ReplayBundle,
  frameIdx: number,
  arm: ReplayPolicyArm,
): ReplayPolicyFrame {
  const frame = bundle.frames[frameIdx];
  const direct = frame.policies[arm];
  if (direct) {
    return direct;
  }
  const firstArm = bundle.meta.arms[0];
  const fallback = frame.policies[firstArm];
  if (!fallback) {
    throw new Error(
      `interpolateReplaySnapshot: frame ${frameIdx} has no policy data for arm '${arm}'`,
    );
  }
  return fallback;
}

function buildReplayPolicyView(
  bundle: ReplayBundle,
  idxA: number,
  idxB: number,
  frac: number,
  nearestIdx: number,
  arm: ReplayPolicyArm,
): StagePolicyView {
  const n = bundle.meta.N;
  const pa = fallbackFramePolicy(bundle, idxA, arm);
  const pb = fallbackFramePolicy(bundle, idxB, arm);
  const frameA = bundle.frames[idxA];
  const frameB = bundle.frames[idxB];
  const frameN = bundle.frames[nearestIdx];
  const qFresh = lerpArray(pa.qFresh, pb.qFresh, frac, n);
  const qBack = lerpArray(pa.qBack, pb.qBack, frac, n);
  const deltaN = lerpArray(pa.deltaN, pb.deltaN, frac, n);
  const deltaB = lerpArray(pa.deltaB, pb.deltaB, frac, n);
  const capRatio = lerpArray(frameA.trueCapRatio, frameB.trueCapRatio, frac, n);
  const nodes: StageNodeView[] = [];
  for (let i = 0; i < n; i += 1) {
    nodes.push({
      id: i,
      qFresh: qFresh[i],
      qBack: qBack[i],
      capRatio: capRatio[i],
      deltaN: deltaN[i],
      deltaB: deltaB[i],
      trueOutage: frameN.trueOutageMask[i] === 1,
      believedOutage: frameN.believedOutageMask[i] === 1,
      ageFresh: null,
      ageBack: null,
      believedQFresh: null,
      believedQBack: null,
      believedAgeFresh: null,
      believedAgeBack: null,
    });
  }
  return {
    armKey: arm,
    label: replayArmLabel(arm),
    isAI: arm.startsWith('v22c_'),
    rbBase: lerp(pa.rbBase, pb.rbBase, frac),
    rbEff: lerp(pa.rbEff, pb.rbEff, frac),
    trustLow: lerp(pa.trustLow, pb.trustLow, frac),
    trustHigh: lerp(pa.trustHigh, pb.trustHigh, frac),
    deltaRb: lerp(pa.deltaRb, pb.deltaRb, frac),
    cumSla: lerp(pa.cumSla, pb.cumSla, frac),
    worstAge: lerp(pa.worstAge, pb.worstAge, frac),
    meanAge: lerp(pa.meanAge, pb.meanAge, frac),
    cumPillars: {
      fresh: lerp(pa.cumPillars.fresh, pb.cumPillars.fresh, frac),
      back: lerp(pa.cumPillars.back, pb.cumPillars.back, frac),
      plrOff: lerp(pa.cumPillars.plrOff, pb.cumPillars.plrOff, frac),
      plrOn: lerp(pa.cumPillars.plrOn, pb.cumPillars.plrOn, frac),
      undel: lerp(pa.cumPillars.undel, pb.cumPillars.undel, frac),
    },
    nodes,
  };
}

/**
 * Pure sparse-keyframe interpolation. `liveResults` is keyed by frame tick
 * (see evaluateLiveReplayBundle). Numeric fields are linearly interpolated
 * between adjacent recorded frames; discrete fields (phase label, outage
 * masks, decision flag) come from the nearest frame. This is explicitly
 * interpolation between sparse keyframes, not a per-tick replay.
 */
export function interpolateReplaySnapshot(
  bundle: ReplayBundle,
  cursorFloat: number,
  liveResults: Map<number, LiveDecisionResult> | null,
  leftArm: ReplayPolicyArm,
  rightArm: ReplayPolicyArm,
): StageSnapshot {
  const frames = bundle.frames;
  if (!Array.isArray(frames) || frames.length === 0) {
    throw new Error('interpolateReplaySnapshot: bundle.frames must be non-empty');
  }
  requireFiniteNum(cursorFloat, 'cursorFloat');
  const maxIdx = frames.length - 1;
  const cursor = clampNum(cursorFloat, 0, maxIdx);
  const idxA = Math.min(maxIdx, Math.floor(cursor));
  const idxB = Math.min(maxIdx, idxA + 1);
  const frac = idxB === idxA ? 0 : cursor - idxA;
  const nearestIdx = Math.min(maxIdx, Math.max(0, Math.round(cursor)));
  const frameA = frames[idxA];
  const frameB = frames[idxB];
  const frameN = frames[nearestIdx];

  const tick = Math.round(lerp(frameA.tick, frameB.tick, frac));
  const envTick = Math.round(lerp(frameA.envTick, frameB.envTick, frac));
  const freshArrival = lerp(frameA.freshArrival, frameB.freshArrival, frac);
  const backfillArrival = lerp(frameA.backfillArrival, frameB.backfillArrival, frac);
  const g14Rate = lerp(frameA.g14Rate, frameB.g14Rate, frac);

  const left = buildReplayPolicyView(bundle, idxA, idxB, frac, nearestIdx, leftArm);
  const right = buildReplayPolicyView(bundle, idxA, idxB, frac, nearestIdx, rightArm);

  let decisionPulse = 0;
  for (let i = 0; i <= nearestIdx; i += 1) {
    if (frames[i].liveModelInput !== null && frames[i].liveModelInput !== undefined) {
      decisionPulse += 1;
    }
  }

  const rightIsAI = rightArm.startsWith('v22c_');
  const mRb = rightArm.endsWith('_m1') ? 1 : 64;
  const mNode = rightArm.endsWith('_m1') ? 1 : 64;
  const tickInCycle = mRb > 0 ? (((tick % mRb) + mRb) % mRb) : 0;
  const heartProgress = mRb > 0 ? tickInCycle / mRb : 0;

  let directLive: LiveDecisionResult | null = null;
  if (liveResults) {
    directLive = liveResults.get(frameN.tick) ?? null;
  }
  const atLiveKeyframe =
    frameN.isDecisionTick === true &&
    frameN.liveModelInput !== null &&
    directLive !== null &&
    Math.abs(cursor - nearestIdx) < 0.06;

  // Brain overlay honesty (D-20): rbEff ALWAYS equals the interpolated
  // right-arm rbEff. Between live keyframes the engine-only diagnostics
  // (mu, hidden norm, inference time) are NOT carried over from a prior
  // live frame; they read 0 and clamp flags derive from the interpolated
  // rbEff against the interpolated trust bounds.
  const trustRegionOnReplay = rightArm !== 'v22c_trust_off';
  let muRb = 0;
  let deltaRbRaw = right.deltaRb;
  let deltaRbApplied = right.deltaRb;
  const brainRbEff = right.rbEff;
  let wasClampedLow =
    trustRegionOnReplay &&
    right.rbEff <= right.trustLow + 1e-9 &&
    (right.trustLow > 0 || right.rbBase > 0);
  let wasClampedHigh =
    trustRegionOnReplay && right.rbEff >= right.trustHigh - 1e-9;
  let hL2Norm = 0;
  let inferenceMs = 0;
  let isDecisionTickRb = false;
  let isDecisionTickNode = false;
  let ticksUntilNextRbDecision =
    mRb > 0 ? (mRb - (((Math.floor(tick) % mRb) + mRb) % mRb)) % mRb : 0;
  if (atLiveKeyframe && directLive) {
    const out = directLive.output;
    muRb = out.muRb;
    deltaRbRaw = out.deltaRbRaw;
    deltaRbApplied = out.deltaRbApplied;
    wasClampedLow = out.wasClampedLow;
    wasClampedHigh = out.wasClampedHigh;
    hL2Norm = out.hL2Norm;
    inferenceMs = out.inferenceMs;
    isDecisionTickRb = out.isDecisionTickRb;
    isDecisionTickNode = out.isDecisionTickNode;
    ticksUntilNextRbDecision = out.ticksUntilNextRbDecision;
  }

  let mismatchCount = 0;
  for (let i = 0; i < bundle.meta.N; i += 1) {
    if (frameN.trueOutageMask[i] !== frameN.believedOutageMask[i]) {
      mismatchCount += 1;
    }
  }

  const rightDeltaN = right.nodes.map((node) => node.deltaN);
  const extremes = topAndSuppressed(rightDeltaN);

  const brain: BrainLiveView = {
    muRb,
    deltaRbRaw,
    deltaRbApplied,
    rbEff: brainRbEff,
    wasClampedLow,
    wasClampedHigh,
    hL2Norm,
    inferenceMs,
    isDecisionTickRb,
    isDecisionTickNode,
    ticksUntilNextRbDecision,
    trustRegionOn: rightArm === 'v22c_trust_off' ? false : true,
    mRb,
    mNode,
    heartProgress,
    tickInCycle,
    active: rightIsAI,
    usedLiveTsEngine: atLiveKeyframe,
    topDeltaNIdx: extremes.topIdx,
    topDeltaNVal: extremes.topVal,
    suppressedNodeIdx: extremes.supIdx,
    suppressedDeltaNVal: extremes.supVal,
    mismatchCount,
    g14Rate,
  };

  return {
    tick,
    envTick,
    phaseLabel: frameN.phaseLabel,
    N: bundle.meta.N,
    cond: bundle.meta.cond,
    bCap: bundle.meta.bCap,
    freshArrival,
    backfillArrival,
    g14Rate,
    isDecisionTick: frameN.isDecisionTick,
    decisionPulse,
    left,
    right,
    brain,
  };
}

/**
 * Run the live TypeScript engine on every decision frame of a bundle.
 * A fresh engine is constructed per frame and runLiveReplayDecision restores
 * the recorded hidden state, so held values cannot leak across frames.
 * Returned map is keyed by frame tick.
 */
export function evaluateLiveReplayBundle(
  weights: ShadowNetWeightsJSON,
  bundle: ReplayBundle,
): Map<number, LiveDecisionResult> {
  const results = new Map<number, LiveDecisionResult>();
  for (let f = 0; f < bundle.frames.length; f += 1) {
    const frame = bundle.frames[f];
    const live = frame.liveModelInput;
    if (live === null || live === undefined) {
      continue;
    }
    const recorded = frame.policies.v22c_cm64;
    if (!recorded) {
      continue;
    }
    const engine = new ShadowNetV2Engine(weights);
    const output = runLiveReplayDecision(engine, live);
    let maxAbsDiff = 0;
    const consider = (value: number): void => {
      if (typeof value !== 'number' || !Number.isFinite(value)) {
        throw new Error(
          `evaluateLiveReplayBundle: non-finite diff at tick ${frame.tick}`,
        );
      }
      if (value > maxAbsDiff) {
        maxAbsDiff = value;
      }
    };
    consider(Math.abs(output.rbEff - recorded.rbEff));
    consider(Math.abs(output.deltaRbExec - recorded.deltaRb));
    consider(Math.abs(output.rbBase - recorded.rbBase));
    const dnLen = Math.min(output.deltaN.length, recorded.deltaN.length);
    for (let i = 0; i < dnLen; i += 1) {
      consider(Math.abs(output.deltaN[i] - recorded.deltaN[i]));
    }
    const dbLen = Math.min(output.deltaB.length, recorded.deltaB.length);
    for (let i = 0; i < dbLen; i += 1) {
      consider(Math.abs(output.deltaB[i] - recorded.deltaB[i]));
    }
    if (!Number.isFinite(maxAbsDiff)) {
      throw new Error(`evaluateLiveReplayBundle: non-finite maxAbsDiff at tick ${frame.tick}`);
    }
    results.set(frame.tick, { tick: frame.tick, output, maxAbsDiff });
  }
  return results;
}

export interface SandboxRaceOverrides {
  N?: 6 | 16 | 32 | 64;
  cond?: 'A' | 'B';
  bCap?: number;
  baseRho?: number;
  telemetryNoiseG14?: number;
  seed?: number;
  trustRegionOn?: boolean;
  knockoutMode?: KnockoutMode;
  faults?: Partial<FaultInjectionState>;
}

export interface SandboxRaceHandle {
  runner: ShadowRaceRunner;
  probe: ShadowNetV2Engine | null;
  leftSpec: RacePolicySpec;
  rightSpec: RacePolicySpec;
}

function defaultBCap(n: number, cond: 'A' | 'B'): number {
  return cond === 'A' ? 0 : Math.round(n * 62.5);
}

export function makeSandboxRace(
  preset: SandboxPreset | SandboxPresetId,
  weights: ShadowNetWeightsJSON,
  overrides?: SandboxRaceOverrides,
): SandboxRaceHandle {
  const base = typeof preset === 'string' ? getSandboxPreset(preset) : preset;
  const n = overrides?.N ?? base.N;
  const cond = overrides?.cond ?? base.cond;
  const leftSpec: RacePolicySpec = { ...base.left };
  const rightSpec: RacePolicySpec = { ...base.right };
  if (overrides?.trustRegionOn !== undefined) {
    rightSpec.trustRegionOn = overrides.trustRegionOn;
  }
  if (overrides?.knockoutMode !== undefined) {
    rightSpec.knockoutMode = overrides.knockoutMode;
  }
  const mergedFaults: FaultInjectionState = {
    ...cloneFaults(base.faults),
    ...(overrides?.faults ?? {}),
  };
  mergedFaults.outageNodes = resizeOutageNodes(
    overrides?.faults?.outageNodes ?? base.faults.outageNodes,
    n,
  );
  const runner = new ShadowRaceRunner({ ...leftSpec }, { ...rightSpec }, {
    N: n,
    cond,
    bCap: overrides?.bCap ?? defaultBCap(n, cond),
    baseRho: overrides?.baseRho ?? base.baseRho,
    telemetryNoiseG14: overrides?.telemetryNoiseG14 ?? base.telemetryNoiseG14,
    seed: overrides?.seed ?? base.seed,
    weights,
    faults: {
      outageNodes: [...mergedFaults.outageNodes],
      outageStormActive: mergedFaults.outageStormActive,
      deratingFactor: mergedFaults.deratingFactor,
      backlogBurstActive: mergedFaults.backlogBurstActive,
    },
  });
  // Single engine source (D-13): no duplicate probe engine. Brain fields
  // come from the right env's own per-macro engine output
  // (snapshot.lastStepOutput). `probe` is kept null for handle compat.
  return { runner, probe: null, leftSpec, rightSpec };
}

/**
 * Optional fields added by the V2.0.1 sandbox snapshot contract (null-safe:
 * older/fake snapshots may omit them). `lastStepOutput` is the single live
 * right-arm engine output of the macro that produced the snapshot.
 */
export interface SandboxSnapshotExt extends SandboxTickSnapshot {
  envTick?: number;
  believedQFresh?: number[];
  believedQBack?: number[];
  believedAgeFresh?: number[];
  believedAgeBack?: number[];
  lastStepOutput?: StepOutput | null;
}

/**
 * Advance one lockstep macro. The duplicate mirror probe is gone (D-13):
 * `probeOut` is the right env's own engine output for this macro
 * (race.right.lastStepOutput, null for fixed/rpq arms). The exported
 * signature is kept for existing callers/tests; the probe/spec args are
 * ignored.
 */
export function stepRaceWithProbe(
  runner: { stepOneTick(): ShadowRaceSnapshot },
  _probe: ShadowNetV2Engine | null,
  _rightSpec: RacePolicySpec,
): { race: ShadowRaceSnapshot; probeOut: StepOutput | null } {
  void _probe;
  void _rightSpec;
  const race = runner.stepOneTick();
  const probeOut = (race.right as SandboxSnapshotExt).lastStepOutput ?? null;
  return { race, probeOut };
}

export interface SnapshotToStageOptions {
  leftLabel: string;
  rightLabel: string;
  leftIsAI: boolean;
  rightIsAI: boolean;
  probe: StepOutput | null;
  decisionPulse: number;
  mRb: number;
  mNode: number;
  trustRegionOn: boolean;
  cond: 'A' | 'B';
  bCap: number;
}

function sandboxSideView(
  snap: SandboxTickSnapshot,
  label: string,
  isAI: boolean,
): StagePolicyView {
  const n = snap.qFresh.length;
  const ext = snap as SandboxSnapshotExt;
  const nodes: StageNodeView[] = [];
  for (let i = 0; i < n; i += 1) {
    nodes.push({
      id: i,
      qFresh: snap.qFresh[i] ?? 0,
      qBack: snap.qBack[i] ?? 0,
      capRatio: snap.trueCapRatio[i] ?? 0,
      deltaN: snap.deltaN[i] ?? 0,
      deltaB: snap.deltaB[i] ?? 0,
      trueOutage: snap.trueOutageMask[i] === 1,
      believedOutage: snap.believedOutageMask[i] === 1,
      ageFresh: snap.ageFresh[i] ?? 0,
      ageBack: snap.ageBack[i] ?? 0,
      // Believed view (D-09): from the snapshot when recorded, else fall
      // back to the true queues/ages (honest same-value fallback).
      believedQFresh: ext.believedQFresh?.[i] ?? snap.qFresh[i] ?? 0,
      believedQBack: ext.believedQBack?.[i] ?? snap.qBack[i] ?? 0,
      believedAgeFresh: ext.believedAgeFresh?.[i] ?? snap.ageFresh[i] ?? 0,
      believedAgeBack: ext.believedAgeBack?.[i] ?? snap.ageBack[i] ?? 0,
    });
  }
  return {
    armKey: snap.policy,
    label,
    isAI,
    rbBase: snap.rbBase,
    rbEff: snap.rbEff,
    trustLow: snap.trustLow,
    trustHigh: snap.trustHigh,
    deltaRb: snap.deltaRb,
    cumSla: snap.cumSla,
    worstAge: snap.worstAge,
    meanAge: snap.meanAge,
    cumPillars: {
      fresh: snap.cumPillars.fresh,
      back: snap.cumPillars.back,
      plrOff: snap.cumPillars.plrOff,
      plrOn: snap.cumPillars.plrOn,
      undel: snap.cumPillars.undel,
    },
    nodes,
  };
}

export function snapshotToStage(
  race: ShadowRaceSnapshot,
  opts: SnapshotToStageOptions,
): StageSnapshot {
  const left = sandboxSideView(race.left, opts.leftLabel, opts.leftIsAI);
  const right = sandboxSideView(race.right, opts.rightLabel, opts.rightIsAI);
  const tick = race.tick;
  const mRb = opts.mRb > 0 ? opts.mRb : 64;
  const tickInCycle = tick < 0 ? 0 : ((tick % mRb) + mRb) % mRb;
  const heartProgress = mRb > 0 ? tickInCycle / mRb : 0;

  let mismatchCount = 0;
  const maskLen = Math.min(
    race.right.trueOutageMask.length,
    race.right.believedOutageMask.length,
  );
  for (let i = 0; i < maskLen; i += 1) {
    if (race.right.trueOutageMask[i] !== race.right.believedOutageMask[i]) {
      mismatchCount += 1;
    }
  }

  // Single engine source (D-13): brain diagnostics come from the one live
  // right-arm engine output that drove this macro (snapshot
  // lastStepOutput), falling back to opts.probe for older callers. No
  // duplicate probe forward is ever run.
  const liveOut: StepOutput | null =
    (race.right as SandboxSnapshotExt).lastStepOutput ?? opts.probe ?? null;
  const extremes = topAndSuppressed(race.right.deltaN);

  let muRb = 0;
  let deltaRbRaw = race.right.deltaRb;
  const deltaRbApplied = race.right.deltaRb;
  const brainRbEff = race.right.rbEff;
  let wasClampedLow = false;
  let wasClampedHigh = false;
  let hL2Norm = 0;
  let inferenceMs = 0;
  let isDecisionTickRb = false;
  let isDecisionTickNode = false;
  let ticksUntilNextRbDecision = 0;
  if (liveOut) {
    const out = liveOut;
    muRb = out.muRb;
    deltaRbRaw = out.deltaRbRaw;
    wasClampedLow = out.wasClampedLow === true;
    wasClampedHigh = out.wasClampedHigh === true;
    hL2Norm = out.hL2Norm;
    inferenceMs = out.inferenceMs;
    isDecisionTickRb = out.isDecisionTickRb;
    isDecisionTickNode = out.isDecisionTickNode;
    ticksUntilNextRbDecision = out.ticksUntilNextRbDecision;
  } else {
    ticksUntilNextRbDecision = tick < 0 ? mRb : (mRb - (tick % mRb)) % mRb;
    if (tick >= 0 && mRb > 0 && tick % mRb === 0) {
      isDecisionTickRb = true;
      isDecisionTickNode = true;
    }
  }

  const isDecisionTick = liveOut
    ? liveOut.isDecisionTickRb
    : tick >= 0 && tick % mRb === 0;

  const rightExt = race.right as SandboxSnapshotExt;
  return {
    tick,
    envTick:
      typeof rightExt.envTick === 'number' && Number.isFinite(rightExt.envTick)
        ? rightExt.envTick
        : tick,
    phaseLabel: tick < 0 ? 'Awaiting first tick' : 'Sandbox live',
    N: race.right.qFresh.length,
    cond: opts.cond,
    bCap: opts.bCap,
    freshArrival: race.right.freshArrival,
    backfillArrival: race.right.backfillArrival,
    g14Rate: race.right.g14Rate,
    isDecisionTick,
    decisionPulse: opts.decisionPulse,
    left,
    right,
    brain: {
      muRb,
      deltaRbRaw,
      deltaRbApplied,
      rbEff: brainRbEff,
      wasClampedLow,
      wasClampedHigh,
      hL2Norm,
      inferenceMs,
      isDecisionTickRb,
      isDecisionTickNode,
      ticksUntilNextRbDecision,
      trustRegionOn: opts.trustRegionOn,
      mRb,
      mNode: opts.mNode,
      heartProgress,
      tickInCycle,
      active: opts.rightIsAI,
      usedLiveTsEngine: liveOut !== null,
      topDeltaNIdx: extremes.topIdx,
      topDeltaNVal: extremes.topVal,
      suppressedNodeIdx: extremes.supIdx,
      suppressedDeltaNVal: extremes.supVal,
      mismatchCount,
      g14Rate: race.right.g14Rate,
    },
  };
}

export function buildTelemetryPointFromRace(race: ShadowRaceSnapshot): TelemetryPoint {
  const side = (snap: SandboxTickSnapshot): TelemetrySidePoint => ({
    cumSla: snap.cumSla,
    cumPillars: {
      fresh: snap.cumPillars.fresh,
      back: snap.cumPillars.back,
      plrOff: snap.cumPillars.plrOff,
      plrOn: snap.cumPillars.plrOn,
      undel: snap.cumPillars.undel,
    },
    worstAge: snap.worstAge,
    meanAge: snap.meanAge,
    rbEff: snap.rbEff,
  });
  return { tick: race.tick, left: side(race.left), right: side(race.right) };
}

export function buildReplayTelemetry(
  bundle: ReplayBundle,
  leftArm: ReplayPolicyArm,
  rightArm: ReplayPolicyArm,
  cursorFloat: number,
): TelemetryHistory {
  const side = (frameIdx: number, arm: ReplayPolicyArm): TelemetrySidePoint => {
    const fp = fallbackFramePolicy(bundle, frameIdx, arm);
    return {
      cumSla: fp.cumSla,
      cumPillars: {
        fresh: fp.cumPillars.fresh,
        back: fp.cumPillars.back,
        plrOff: fp.cumPillars.plrOff,
        plrOn: fp.cumPillars.plrOn,
        undel: fp.cumPillars.undel,
      },
      worstAge: fp.worstAge,
      meanAge: fp.meanAge,
      rbEff: fp.rbEff,
    };
  };
  const points: TelemetryPoint[] = bundle.frames.map((frame, idx) => ({
    tick: frame.tick,
    left: side(idx, leftArm),
    right: side(idx, rightArm),
  }));
  const cursorIndex =
    points.length === 0
      ? null
      : Math.min(points.length - 1, Math.max(0, Math.floor(cursorFloat)));
  return { points, cursorIndex };
}

export function buildRaceSnapshot(
  race: ShadowRaceSnapshot,
  opts: SnapshotToStageOptions,
): StageSnapshot {
  return snapshotToStage(race, opts);
}

function toHexDigest(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let hex = '';
  for (let i = 0; i < bytes.length; i += 1) {
    hex += bytes[i].toString(16).padStart(2, '0');
  }
  return hex;
}

function getInitialTheme(): ThemeMode {
  try {
    const stored = window.localStorage.getItem('sce-theme');
    if (stored === 'dark') {
      return 'dark';
    }
    return 'light';
  } catch {
    return 'light';
  }
}

function zeroPillars(): StagePillarView {
  return { fresh: 0, back: 0, plrOff: 0, plrOn: 0, undel: 0 };
}

function zeroNodes(n: number): StageNodeView[] {
  const nodes: StageNodeView[] = [];
  for (let i = 0; i < n; i += 1) {
    nodes.push({
      id: i,
      qFresh: 0,
      qBack: 0,
      capRatio: 1,
      deltaN: 0,
      deltaB: 0,
      trueOutage: false,
      believedOutage: false,
      ageFresh: 0,
      ageBack: 0,
    });
  }
  return nodes;
}

function makeInitialSandboxSnapshot(
  n: number,
  cond: 'A' | 'B',
  bCap: number,
  leftLabel: string,
  rightLabel: string,
  leftIsAI: boolean,
  rightIsAI: boolean,
  mRb: number,
  mNode: number,
  trustRegionOn: boolean,
): StageSnapshot {
  const policyView = (label: string, isAI: boolean): StagePolicyView => ({
    armKey: label,
    label,
    isAI,
    rbBase: 0,
    rbEff: 0,
    trustLow: 0,
    trustHigh: 0.45,
    deltaRb: 0,
    cumSla: 0,
    worstAge: 0,
    meanAge: 0,
    cumPillars: zeroPillars(),
    nodes: zeroNodes(n),
  });
  return {
    tick: 0,
    envTick: 0,
    phaseLabel: 'Awaiting first tick',
    N: n,
    cond,
    bCap,
    freshArrival: 0,
    backfillArrival: 0,
    g14Rate: 0,
    isDecisionTick: true,
    decisionPulse: 0,
    left: policyView(leftLabel, leftIsAI),
    right: policyView(rightLabel, rightIsAI),
    brain: {
      muRb: 0,
      deltaRbRaw: 0,
      deltaRbApplied: 0,
      rbEff: 0,
      wasClampedLow: false,
      wasClampedHigh: false,
      hL2Norm: 0,
      inferenceMs: 0,
      isDecisionTickRb: false,
      isDecisionTickNode: false,
      ticksUntilNextRbDecision: mRb,
      trustRegionOn,
      mRb,
      mNode,
      heartProgress: 0,
      tickInCycle: 0,
      active: rightIsAI,
      usedLiveTsEngine: false,
      topDeltaNIdx: -1,
      topDeltaNVal: 0,
      suppressedNodeIdx: -1,
      suppressedDeltaNVal: 0,
      mismatchCount: 0,
      g14Rate: 0,
    },
  };
}

export interface LabSlice {
  active: boolean;
  setActive: (v: boolean) => void;
  tier: StochasticTier;
  setTier: (tier: StochasticTier) => void;
  seed: number;
  seedInput: string;
  setSeedInput: (v: string) => void;
  applySeedInput: () => void;
  scenario: StochasticScenario;
  comparator: TrialComparator;
  setComparator: (comparator: TrialComparator) => void;
  count: number;
  setCount: (n: number) => void;
  trial: MultiSeedTrialResult | null;
  trialRunning: boolean;
  trialDone: number;
  runTrial: () => Promise<void>;
  loadSeed: (seed: number) => void;
  newRandomSeed: () => void;
  advancedOpen: boolean;
  setAdvancedOpen: (v: boolean) => void;
}

export interface SimulationController {
  status: 'loading' | 'ready' | 'error';
  errorMessage: string | null;
  retry: () => void;
  theme: ThemeMode;
  toggleTheme: () => void;
  mode: DemoMode;
  setMode: (m: DemoMode) => void;
  observerView: ObserverView;
  setObserverView: (v: ObserverView) => void;
  playing: boolean;
  setPlaying: (p: boolean) => void;
  togglePlaying: () => void;
  speed: PlaybackSpeed;
  setSpeed: (s: PlaybackSpeed) => void;
  reset: () => void;
  snapshot: StageSnapshot | null;
  telemetry: TelemetryHistory;
  liveParityMaxDiff: number | null;
  liveInferenceMs: number | null;
  weightsSha256: string | null;
  paramCount: number | null;
  replay: {
    bundleId: string;
    setBundleId: (id: string) => void;
    bundlesMeta: readonly ReplayManifestEntry[];
    bundle: ReplayBundle | null;
    loadingBundle: boolean;
    leftArm: ReplayPolicyArm;
    rightArm: ReplayPolicyArm;
    setLeftArm: (arm: ReplayPolicyArm) => void;
    setRightArm: (arm: ReplayPolicyArm) => void;
    cursorFloat: number;
    setCursorFloat: (v: number) => void;
    stepNextFrame: () => void;
    stepNextDecisionFrame: () => void;
    jumpToKeyMoment: (tick: number) => void;
    scenarioMeta: Record<string, ReplayScenarioMeta>;
  };
  sandbox: {
    presetId: SandboxPresetId;
    selectPreset: (id: SandboxPresetId) => void;
    N: 6 | 16 | 32 | 64;
    setN: (n: 6 | 16 | 32 | 64) => void;
    cond: 'A' | 'B';
    setCond: (c: 'A' | 'B') => void;
    baseRho: number;
    telemetryNoiseG14: number;
    deratingFactor: number;
    outageStormActive: boolean;
    backlogBurstActive: boolean;
    trustRegionOn: boolean;
    knockoutMode: KnockoutMode;
    outageNodes: boolean[];
    seed: number;
    setBaseRho: (v: number) => void;
    setTelemetryNoiseG14: (v: number) => void;
    setDeratingFactor: (v: number) => void;
    setOutageStormActive: (v: boolean) => void;
    setBacklogBurstActive: (v: boolean) => void;
    setTrustRegionOn: (v: boolean) => void;
    setKnockoutMode: (v: KnockoutMode) => void;
    toggleNodeOutage: (nodeIndex: number) => void;
    stepOneTick: () => void;
    jumpToNextDecisionTick: () => void;
    resetSandbox: () => void;
    leftLabel: string;
    rightLabel: string;
    presetList: readonly SandboxPreset[];
    activePreset: SandboxPreset;
  };
  lab: LabSlice;
}

export function useSimulationController(): SimulationController {
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [loadNonce, setLoadNonce] = useState(0);
  const [weights, setWeights] = useState<ShadowNetWeightsJSON | null>(null);
  const [weightsSha256, setWeightsSha256] = useState<string | null>(null);
  const [paramCount, setParamCount] = useState<number | null>(null);
  const [bundlesMeta, setBundlesMeta] = useState<readonly ReplayManifestEntry[]>([]);
  const [bundle, setBundle] = useState<ReplayBundle | null>(null);
  const [bundleId, setBundleIdState] = useState(DEFAULT_BUNDLE_ID);
  const [loadingBundle, setLoadingBundle] = useState(false);
  const [liveMap, setLiveMap] = useState<Map<number, LiveDecisionResult> | null>(null);
  const [liveParityMaxDiff, setLiveParityMaxDiff] = useState<number | null>(null);

  const [mode, setModeState] = useState<DemoMode>('replay');
  const [observerView, setObserverView] = useState<ObserverView>('true');
  const [theme, setTheme] = useState<ThemeMode>(() => getInitialTheme());
  const [playing, setPlayingState] = useState(false);
  const [speed, setSpeedState] = useState<PlaybackSpeed>(1);

  const [leftArm, setLeftArmState] = useState<ReplayPolicyArm>('fixed_c2');
  const [rightArm, setRightArmState] = useState<ReplayPolicyArm>('v22c_cm64');
  const [cursorFloat, setCursorFloatState] = useState(0);

  const [presetId, setPresetId] = useState<SandboxPresetId>('outage_rescue');
  const [sandboxN, setSandboxN] = useState<6 | 16 | 32 | 64>(
    getSandboxPreset('outage_rescue').N,
  );
  const [sandboxCond, setSandboxCond] = useState<'A' | 'B'>(
    getSandboxPreset('outage_rescue').cond,
  );
  const [baseRho, setBaseRho] = useState(getSandboxPreset('outage_rescue').baseRho);
  const [telemetryNoiseG14, setTelemetryNoiseG14] = useState(
    getSandboxPreset('outage_rescue').telemetryNoiseG14,
  );
  const [seed] = useState(getSandboxPreset('outage_rescue').seed);
  const [deratingFactor, setDeratingFactorState] = useState(
    getSandboxPreset('outage_rescue').faults.deratingFactor,
  );
  const [outageStormActive, setOutageStormState] = useState(false);
  const [backlogBurstActive, setBacklogBurstState] = useState(false);
  const [trustRegionOn, setTrustRegionOnState] = useState(true);
  const [knockoutMode, setKnockoutModeState] = useState<KnockoutMode>('full');
  const [outageNodes, setOutageNodesState] = useState<boolean[]>(() =>
    resizeOutageNodes(getSandboxPreset('outage_rescue').faults.outageNodes, 6),
  );
  const [sandboxSnapshot, setSandboxSnapshot] = useState<StageSnapshot | null>(null);
  const [sandboxHistory, setSandboxHistory] = useState<TelemetryPoint[]>([]);

  const [labActive, setLabActiveState] = useState(false);
  const [labTier, setLabTierState] = useState<StochasticTier>('dynamic');
  const [labSeedValue, setLabSeedValueState] = useState<number>(() => rollFreshSeed());
  const [labSeedInput, setLabSeedInputState] = useState('');
  const [labComparator, setLabComparatorState] = useState<TrialComparator>('fixed_c2');
  const [labCount, setLabCountState] = useState(10);
  const [labTrial, setLabTrialState] = useState<MultiSeedTrialResult | null>(null);
  const [labTrialRunning, setLabTrialRunningState] = useState(false);
  const [labTrialDone, setLabTrialDoneState] = useState(0);
  const [labAdvancedOpen, setLabAdvancedOpenState] = useState(false);
  const [legacyRebuildNonce, setLegacyRebuildNonce] = useState(0);

  const labScenario = useMemo<StochasticScenario>(
    () => generateStochasticScenario(labTier, labSeedValue, 192),
    [labTier, labSeedValue],
  );

  const weightsRef = useRef<ShadowNetWeightsJSON | null>(null);
  const bundlesCacheRef = useRef<Map<string, ReplayBundle>>(new Map());
  const liveCacheRef = useRef<Map<string, Map<number, LiveDecisionResult>>>(new Map());
  const bundleRef = useRef<ReplayBundle | null>(null);
  const cursorRef = useRef(0);
  const modeRef = useRef<DemoMode>('replay');
  const speedRef = useRef<PlaybackSpeed>(1);
  const runnerRef = useRef<ShadowRaceRunner | null>(null);
  const rightSpecRef = useRef<RacePolicySpec>(getSandboxPreset('outage_rescue').right);
  const leftSpecRef = useRef<RacePolicySpec>(getSandboxPreset('outage_rescue').left);
  const faultsRef = useRef<FaultInjectionState>(
    cloneFaults(getSandboxPreset('outage_rescue').faults),
  );
  const historyRef = useRef<TelemetryPoint[]>([]);
  const bundleSwitchTokenRef = useRef(0);
  const sandboxAccRef = useRef(0);
  const labActiveRef = useRef(false);
  const labTierRef = useRef<StochasticTier>('dynamic');
  const labSeedRef = useRef<number>(labSeedValue);
  const labComparatorRef = useRef<TrialComparator>('fixed_c2');
  const labCountRef = useRef(10);
  const labExplicitSeedRef = useRef(false);
  const labRunnerRef = useRef<StochasticRaceRunner | null>(null);
  const labLeftSpecRef = useRef<LabPolicySpec>({ policy: 'fixed_c2', label: 'Fixed-C2' });
  const labRightSpecRef = useRef<LabPolicySpec>({
    policy: 'v22c_cm64',
    label: 'V2.2c (M=64)',
    trustRegionOn: true,
    knockoutMode: 'full',
  });
  const labTrustRef = useRef(true);
  const labKnockoutRef = useRef<KnockoutMode>('full');
  const labFaultsRef = useRef<FaultInjectionState>(makeDefaultFaults(16));
  const labTrialRunningRef = useRef(false);
  const trustRegionRef = useRef(true);
  const knockoutRef = useRef<KnockoutMode>('full');

  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);
  useEffect(() => {
    speedRef.current = speed;
  }, [speed]);
  useLayoutEffect(() => {
    try {
      const dark = theme === 'dark';
      const root = document.documentElement;
      root.classList.toggle('dark', dark);
      root.style.colorScheme = dark ? 'dark' : 'light';
      const background = dark ? '#020617' : '#FFFFFF';
      const color = dark ? '#E2E8F0' : '#0F172A';
      root.style.background = background;
      root.style.color = color;
      if (document.body) {
        document.body.style.background = background;
        document.body.style.color = color;
      }
    } catch {
      // Theme class sync is best-effort in restricted frames.
    }
  }, [theme]);

  const themeRef = useRef<ThemeMode>(theme);
  useEffect(() => {
    themeRef.current = theme;
  }, [theme]);

  const toggleTheme = useCallback(() => {
    const next: ThemeMode = themeRef.current === 'dark' ? 'light' : 'dark';
    themeRef.current = next;
    try {
      window.localStorage.setItem('sce-theme', next);
    } catch {
      // Persistence is best-effort; the class effect still applies.
    }
    setTheme(next);
  }, []);

  useEffect(() => {
    let cancelled = false;
    async function loadAll(): Promise<void> {
      setStatus('loading');
      setErrorMessage(null);
      try {
        const base = import.meta.env.BASE_URL;
        const weightsPromise = (async (): Promise<{
          weights: ShadowNetWeightsJSON;
          sha: string;
        }> => {
          const response = await fetch(`${base}models/v22c_pilot_best.json`);
          if (!response.ok) {
            throw new Error(
              `Failed to fetch checkpoint: HTTP ${response.status} ${response.statusText}`,
            );
          }
          const bytes = await response.arrayBuffer();
          const digest = await crypto.subtle.digest('SHA-256', bytes);
          const sha = toHexDigest(digest);
          if (sha !== EXPECTED_MODEL_SHA256) {
            throw new Error(
              `Checkpoint SHA-256 mismatch: got ${sha}, expected ${EXPECTED_MODEL_SHA256}`,
            );
          }
          const text = new TextDecoder().decode(bytes);
          const parsed = JSON.parse(text) as ShadowNetWeightsJSON;
          return { weights: parsed, sha };
        })();
        const manifestPromise = loadReplayManifest(`${base}traces/manifest.json`);
        const [weightsResult, manifest] = await Promise.all([
          weightsPromise,
          manifestPromise,
        ]);
        if (cancelled) return;
        const engineCheck = new ShadowNetV2Engine(weightsResult.weights);
        if (engineCheck.actorParamCount !== 6023) {
          throw new Error(
            `Unexpected actor parameter count: ${engineCheck.actorParamCount} (expected 6023)`,
          );
        }
        weightsRef.current = weightsResult.weights;
        setWeights(weightsResult.weights);
        setWeightsSha256(weightsResult.sha);
        setParamCount(engineCheck.actorParamCount);
        setBundlesMeta(manifest.bundles);

        const defaultEntry = manifest.bundles.find((e) => e.id === DEFAULT_BUNDLE_ID);
        const entryFile = defaultEntry?.file ?? `${DEFAULT_BUNDLE_ID}.json`;
        const loaded = await loadReplayBundle(`${base}traces/${entryFile}`);
        if (cancelled) return;
        bundlesCacheRef.current.set(loaded.meta.id, loaded);
        const live = evaluateLiveReplayBundle(weightsResult.weights, loaded);
        liveCacheRef.current.set(loaded.meta.id, live);
        let parityMax = 0;
        for (const result of live.values()) {
          if (result.maxAbsDiff > parityMax) {
            parityMax = result.maxAbsDiff;
          }
        }
        bundleRef.current = loaded;
        setBundle(loaded);
        setLiveMap(live);
        setLiveParityMaxDiff(live.size > 0 ? parityMax : null);
        const meta = REPLAY_SCENARIO_META[loaded.meta.id];
        if (meta) {
          setLeftArmState(meta.defaultLeftArm);
          setRightArmState(meta.defaultRightArm);
        }
        cursorRef.current = 0;
        setCursorFloatState(0);
        setPlayingState(true);
        setStatus('ready');

        const preload = async (): Promise<void> => {
          for (const entry of manifest.bundles) {
            if (cancelled) return;
            if (bundlesCacheRef.current.has(entry.id)) continue;
            try {
              const other = await loadReplayBundle(`${base}traces/${entry.file}`);
              if (cancelled) return;
              bundlesCacheRef.current.set(other.meta.id, other);
              const w = weightsRef.current;
              if (w && !liveCacheRef.current.has(other.meta.id)) {
                liveCacheRef.current.set(
                  other.meta.id,
                  evaluateLiveReplayBundle(w, other),
                );
              }
            } catch {
              // Lazy load on switch remains available for this bundle.
            }
          }
        };
        void preload();
      } catch (err) {
        if (cancelled) return;
        setErrorMessage(err instanceof Error ? err.message : String(err));
        setStatus('error');
      }
    }
    void loadAll();
    return () => {
      cancelled = true;
    };
  }, [loadNonce]);

  const retry = useCallback(() => {
    setLoadNonce((value) => value + 1);
  }, []);

  const activePreset = useMemo(() => getSandboxPreset(presetId), [presetId]);

  const sandboxLabels = useMemo(() => {
    const leftLabel = activePreset.left.label ?? activePreset.left.policy;
    let rightLabel = activePreset.right.label ?? activePreset.right.policy;
    const presetTrust = activePreset.right.trustRegionOn ?? true;
    if (trustRegionOn !== presetTrust) {
      const baseLabel =
        activePreset.right.policy === 'v22c_m1'
          ? 'V2.2c (M=1)'
          : 'V2.2c (M=64)';
      rightLabel = trustRegionOn ? `${baseLabel} Trust-ON` : `${baseLabel} Trust-OFF`;
      if (activePreset.right.policy === 'v22c_cm64' && presetId === 'condb_buffer_stress') {
        rightLabel = trustRegionOn ? 'V2.2c Trust-ON' : 'V2.2c Trust-OFF';
        if (!trustRegionOn) {
          rightLabel = 'V2.2c Trust-OFF';
        }
      }
    }
    return { leftLabel, rightLabel };
  }, [activePreset, trustRegionOn, presetId]);

  const buildLabRunner = useCallback(
    (
      scenario: StochasticScenario,
      comparator: TrialComparator,
      w: ShadowNetWeightsJSON,
      faults: FaultInjectionState,
    ): void => {
      const specs = comparatorPolicySpecs(comparator, w, scenario.seed);
      const leftSpec: LabPolicySpec = { ...specs.left };
      let rightSpec: LabPolicySpec = { ...specs.right };
      const faultArg: Partial<FaultInjectionState> = {
        outageNodes: [...faults.outageNodes],
        outageStormActive: faults.outageStormActive,
        deratingFactor: faults.deratingFactor,
        backlogBurstActive: faults.backlogBurstActive,
      };
      const wantsOverride =
        labTrustRef.current !== (rightSpec.trustRegionOn ?? true) ||
        labKnockoutRef.current !== (rightSpec.knockoutMode ?? 'full');
      let runner: StochasticRaceRunner;
      if (wantsOverride) {
        rightSpec = {
          ...rightSpec,
          trustRegionOn: labTrustRef.current,
          knockoutMode: labKnockoutRef.current,
        };
        runner = new StochasticRaceRunner(
          leftSpec,
          rightSpec,
          scenario,
          leftSpec.weights ?? w,
          rightSpec.weights ?? w,
          faultArg,
        );
      } else {
        runner = createStochasticRace(scenario, comparator, w, faultArg);
      }
      labRunnerRef.current = runner;
      labLeftSpecRef.current = leftSpec;
      labRightSpecRef.current = rightSpec;
      labFaultsRef.current = cloneFaults({
        outageNodes: resizeOutageNodes(faults.outageNodes, scenario.N),
        outageStormActive: faults.outageStormActive,
        deratingFactor: faults.deratingFactor,
        backlogBurstActive: faults.backlogBurstActive,
      });
      historyRef.current = [];
      setSandboxHistory([]);
      sandboxAccRef.current = 0;
      const leftIsAI = leftSpec.policy === 'v22c_cm64' || leftSpec.policy === 'v22c_m1';
      const rightIsAI = rightSpec.policy === 'v22c_cm64' || rightSpec.policy === 'v22c_m1';
      const isM1 = rightSpec.policy === 'v22c_m1';
      setSandboxSnapshot(
        makeInitialSandboxSnapshot(
          scenario.N,
          scenario.cond,
          scenario.bCap,
          leftSpec.label ?? labLeftLabel(comparator),
          rightSpec.label ?? 'V2.2c (M=64)',
          leftIsAI,
          rightIsAI,
          isM1 ? 1 : 64,
          isM1 ? 1 : 64,
          rightSpec.trustRegionOn ?? true,
        ),
      );
    },
    [],
  );

  useEffect(() => {
    if (!labActive || !weights) {
      return;
    }
    buildLabRunner(labScenario, labComparator, weights, makeDefaultFaults(labScenario.N));
  }, [labActive, labScenario, labComparator, weights, buildLabRunner]);

  useEffect(() => {
    if (!weights) {
      return;
    }
    const preset = getSandboxPreset(presetId);
    const rightSpec: RacePolicySpec = {
      ...preset.right,
      trustRegionOn,
      knockoutMode,
    };
    const leftSpec: RacePolicySpec = { ...preset.left };
    const faults: FaultInjectionState = {
      outageNodes: resizeOutageNodes(faultsRef.current.outageNodes, sandboxN),
      outageStormActive: faultsRef.current.outageStormActive,
      deratingFactor: faultsRef.current.deratingFactor,
      backlogBurstActive: faultsRef.current.backlogBurstActive,
    };
    faultsRef.current = cloneFaults(faults);
    const runner = new ShadowRaceRunner({ ...leftSpec }, { ...rightSpec }, {
      N: sandboxN,
      cond: sandboxCond,
      baseRho,
      telemetryNoiseG14,
      seed,
      weights,
      faults: {
        outageNodes: [...faults.outageNodes],
        outageStormActive: faults.outageStormActive,
        deratingFactor: faults.deratingFactor,
        backlogBurstActive: faults.backlogBurstActive,
      },
    });
    runnerRef.current = runner;
    leftSpecRef.current = leftSpec;
    rightSpecRef.current = rightSpec;
    if (labActiveRef.current) {
      return;
    }
    const rightIsAI =
      rightSpec.policy === 'v22c_cm64' || rightSpec.policy === 'v22c_m1';
    historyRef.current = [];
    setSandboxHistory([]);
    sandboxAccRef.current = 0;
    const isM1 = rightSpec.policy === 'v22c_m1';
    const bCapResolved = runner.right.config.bCap;
    setSandboxSnapshot(
      makeInitialSandboxSnapshot(
        sandboxN,
        sandboxCond,
        bCapResolved,
        leftSpec.label ?? leftSpec.policy,
        rightSpec.label ?? rightSpec.policy,
        leftSpec.policy === 'v22c_cm64' || leftSpec.policy === 'v22c_m1',
        rightIsAI,
        isM1 ? 1 : 64,
        isM1 ? 1 : 64,
        rightSpec.trustRegionOn ?? true,
      ),
    );
  }, [
    weights,
    presetId,
    sandboxN,
    sandboxCond,
    baseRho,
    telemetryNoiseG14,
    trustRegionOn,
    knockoutMode,
    seed,
    legacyRebuildNonce,
  ]);

  const advanceSandboxTicks = useCallback((count: number): void => {
    const labRunner = labActiveRef.current ? labRunnerRef.current : null;
    const runner = labRunner ?? runnerRef.current;
    if (!runner || count < 1) {
      return;
    }
    const rightSpec: RacePolicySpec = labRunner
      ? (labRightSpecRef.current as unknown as RacePolicySpec)
      : rightSpecRef.current;
    const leftSpec: RacePolicySpec = labRunner
      ? (labLeftSpecRef.current as unknown as RacePolicySpec)
      : leftSpecRef.current;
    let lastStage: StageSnapshot | null = null;
    for (let stepIdx = 0; stepIdx < count; stepIdx += 1) {
      const { race, probeOut } = stepRaceWithProbe(runner, null, rightSpec);
      const point = buildTelemetryPointFromRace(race);
      historyRef.current.push(point);
      if (historyRef.current.length > 300) {
        historyRef.current.splice(0, historyRef.current.length - 300);
      }
      const isM1 = rightSpec.policy === 'v22c_m1';
      const mRb = isM1 ? 1 : 64;
      const decisionPulse =
        race.tick < 0 ? 0 : Math.floor(race.tick / mRb) + 1;
      lastStage = snapshotToStage(race, {
        leftLabel: labRunner
          ? (leftSpec.label ?? labLeftLabel(labComparatorRef.current))
          : (leftSpec.label ?? leftSpec.policy),
        rightLabel: rightSpec.label ?? rightSpec.policy,
        leftIsAI:
          leftSpec.policy === 'v22c_cm64' || leftSpec.policy === 'v22c_m1',
        rightIsAI:
          rightSpec.policy === 'v22c_cm64' || rightSpec.policy === 'v22c_m1',
        probe: probeOut,
        decisionPulse,
        mRb,
        mNode: isM1 ? 1 : 64,
        trustRegionOn: rightSpec.trustRegionOn ?? true,
        cond: runner.right.config.cond,
        bCap: runner.right.config.bCap,
      });
    }
    setSandboxHistory([...historyRef.current]);
    if (lastStage) {
      setSandboxSnapshot(lastStage);
    }
  }, []);

  useEffect(() => {
    if (!playing) {
      return;
    }
    let rafId = 0;
    let lastStamp = performance.now();
    const loop = (stamp: number): void => {
      const dtSeconds = Math.min(100, Math.max(0, stamp - lastStamp)) / 1000;
      lastStamp = stamp;
      if (status === 'error') {
        rafId = requestAnimationFrame(loop);
        return;
      }
      if (modeRef.current === 'replay') {
        const current = bundleRef.current;
        if (current && current.frames.length >= 2) {
          const maxIdx = current.frames.length - 1;
          const framesPerSecond = (maxIdx / 16) * speedRef.current;
          let next = cursorRef.current + framesPerSecond * dtSeconds;
          if (next >= maxIdx) {
            next = maxIdx > 0 ? next - maxIdx : 0;
            if (next >= maxIdx) {
              next = 0;
            }
          }
          cursorRef.current = next;
          setCursorFloatState(next);
        }
      } else {
        sandboxAccRef.current += dtSeconds * 10 * speedRef.current;
        let steps = Math.floor(sandboxAccRef.current);
        sandboxAccRef.current -= steps;
        if (steps > 16) {
          steps = 16;
          sandboxAccRef.current = 0;
        }
        if (steps >= 1) {
          advanceSandboxTicks(steps);
        }
      }
      rafId = requestAnimationFrame(loop);
    };
    rafId = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(rafId);
    };
  }, [playing, status, advanceSandboxTicks]);

  const setMode = useCallback((nextMode: DemoMode) => {
    setModeState(nextMode);
    modeRef.current = nextMode;
    setPlayingState(true);
  }, []);

  const setPlaying = useCallback((value: boolean) => {
    setPlayingState(value);
  }, []);

  const togglePlaying = useCallback(() => {
    setPlayingState((prev) => !prev);
  }, []);

  const setSpeed = useCallback((value: PlaybackSpeed) => {
    setSpeedState(value);
    speedRef.current = value;
  }, []);

  const setCursorFloat = useCallback((value: number) => {
    const current = bundleRef.current;
    const maxIdx = current ? current.frames.length - 1 : 0;
    const clamped = clampNum(Number.isFinite(value) ? value : 0, 0, maxIdx);
    cursorRef.current = clamped;
    setCursorFloatState(clamped);
  }, []);

  const setBundleId = useCallback(
    (id: string) => {
      if (id === bundleRef.current?.meta.id) {
        return;
      }
      const token = bundleSwitchTokenRef.current + 1;
      bundleSwitchTokenRef.current = token;
      setBundleIdState(id);
      const meta = REPLAY_SCENARIO_META[id];
      if (meta) {
        setLeftArmState(meta.defaultLeftArm);
        setRightArmState(meta.defaultRightArm);
      }
      cursorRef.current = 0;
      setCursorFloatState(0);
      const cached = bundlesCacheRef.current.get(id);
      const cachedLive = liveCacheRef.current.get(id);
      if (cached) {
        bundleRef.current = cached;
        setBundle(cached);
        if (cachedLive) {
          setLiveMap(cachedLive);
          let parityMax = 0;
          for (const result of cachedLive.values()) {
            if (result.maxAbsDiff > parityMax) {
              parityMax = result.maxAbsDiff;
            }
          }
          setLiveParityMaxDiff(cachedLive.size > 0 ? parityMax : null);
        } else {
          setLiveMap(null);
          setLiveParityMaxDiff(null);
        }
        setLoadingBundle(false);
        return;
      }
      const entry = bundlesMeta.find((candidate) => candidate.id === id);
      const file = entry?.file ?? `${id}.json`;
      setLoadingBundle(true);
      const base = import.meta.env.BASE_URL;
      void loadReplayBundle(`${base}traces/${file}`)
        .then((loaded) => {
          if (bundleSwitchTokenRef.current !== token) {
            return;
          }
          bundlesCacheRef.current.set(loaded.meta.id, loaded);
          const w = weightsRef.current;
          let live: Map<number, LiveDecisionResult> | null = null;
          if (w) {
            live = evaluateLiveReplayBundle(w, loaded);
            liveCacheRef.current.set(loaded.meta.id, live);
          }
          bundleRef.current = loaded;
          setBundle(loaded);
          setLiveMap(live);
          let parityMax = 0;
          if (live) {
            for (const result of live.values()) {
              if (result.maxAbsDiff > parityMax) {
                parityMax = result.maxAbsDiff;
              }
            }
          }
          setLiveParityMaxDiff(live && live.size > 0 ? parityMax : null);
        })
        .catch((err: unknown) => {
          if (bundleSwitchTokenRef.current !== token) {
            return;
          }
          setErrorMessage(err instanceof Error ? err.message : String(err));
          setStatus('error');
        })
        .finally(() => {
          if (bundleSwitchTokenRef.current === token) {
            setLoadingBundle(false);
          }
        });
    },
    [bundlesMeta],
  );

  const setLeftArm = useCallback((arm: ReplayPolicyArm) => {
    setLeftArmState(arm);
  }, []);
  const setRightArm = useCallback((arm: ReplayPolicyArm) => {
    setRightArmState(arm);
  }, []);

  const stepNextFrame = useCallback(() => {
    setPlayingState(false);
    const current = bundleRef.current;
    if (!current || current.frames.length === 0) {
      return;
    }
    const maxIdx = current.frames.length - 1;
    const nextIdx = Math.floor(cursorRef.current) + 1;
    const wrapped = nextIdx > maxIdx ? 0 : nextIdx;
    cursorRef.current = wrapped;
    setCursorFloatState(wrapped);
  }, []);

  const stepNextDecisionFrame = useCallback(() => {
    setPlayingState(false);
    const current = bundleRef.current;
    if (!current || current.frames.length === 0) {
      return;
    }
    const decisionIndices: number[] = [];
    for (let i = 0; i < current.frames.length; i += 1) {
      if (
        current.frames[i].isDecisionTick &&
        current.frames[i].liveModelInput !== null
      ) {
        decisionIndices.push(i);
      }
    }
    if (decisionIndices.length === 0) {
      return;
    }
    const fromIdx = Math.floor(cursorRef.current);
    let target = decisionIndices[0];
    for (const idx of decisionIndices) {
      if (idx > fromIdx) {
        target = idx;
        break;
      }
    }
    cursorRef.current = target;
    setCursorFloatState(target);
  }, []);

  const jumpToKeyMoment = useCallback((tick: number) => {
    const current = bundleRef.current;
    if (!current || current.frames.length === 0) {
      return;
    }
    let bestIdx = 0;
    let bestDist = Number.POSITIVE_INFINITY;
    for (let i = 0; i < current.frames.length; i += 1) {
      const dist = Math.abs(current.frames[i].tick - tick);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
    cursorRef.current = bestIdx;
    setCursorFloatState(bestIdx);
  }, []);

  const applyLiveFaults = useCallback((partial: Partial<FaultInjectionState>) => {
    if (labActiveRef.current && labRunnerRef.current) {
      const labMerged: FaultInjectionState = {
        outageNodes: resizeOutageNodes(
          partial.outageNodes ?? labFaultsRef.current.outageNodes,
          labFaultsRef.current.outageNodes.length,
        ),
        outageStormActive:
          partial.outageStormActive ?? labFaultsRef.current.outageStormActive,
        deratingFactor:
          partial.deratingFactor !== undefined
            ? clampNum(partial.deratingFactor, 0.55, 1.0)
            : labFaultsRef.current.deratingFactor,
        backlogBurstActive:
          partial.backlogBurstActive ?? labFaultsRef.current.backlogBurstActive,
      };
      labFaultsRef.current = cloneFaults(labMerged);
      labRunnerRef.current.setFaults({
        outageNodes: [...labMerged.outageNodes],
        outageStormActive: labMerged.outageStormActive,
        deratingFactor: labMerged.deratingFactor,
        backlogBurstActive: labMerged.backlogBurstActive,
      });
      return;
    }
    const runner = runnerRef.current;
    const merged: FaultInjectionState = {
      outageNodes: resizeOutageNodes(
        partial.outageNodes ?? faultsRef.current.outageNodes,
        faultsRef.current.outageNodes.length,
      ),
      outageStormActive:
        partial.outageStormActive ?? faultsRef.current.outageStormActive,
      deratingFactor:
        partial.deratingFactor !== undefined
          ? clampNum(partial.deratingFactor, 0.55, 1.0)
          : faultsRef.current.deratingFactor,
      backlogBurstActive:
        partial.backlogBurstActive ?? faultsRef.current.backlogBurstActive,
    };
    faultsRef.current = cloneFaults(merged);
    if (runner) {
      runner.setFaults({
        outageNodes: [...merged.outageNodes],
        outageStormActive: merged.outageStormActive,
        deratingFactor: merged.deratingFactor,
        backlogBurstActive: merged.backlogBurstActive,
      });
    }
  }, []);

  const selectPreset = useCallback((id: SandboxPresetId) => {
    const preset = getSandboxPreset(id);
    faultsRef.current = cloneFaults(preset.faults);
    setPresetId(id);
    setSandboxN(preset.N);
    setSandboxCond(preset.cond);
    setBaseRho(preset.baseRho);
    setTelemetryNoiseG14(preset.telemetryNoiseG14);
    setTrustRegionOnState(preset.right.trustRegionOn ?? true);
    setKnockoutModeState(preset.right.knockoutMode ?? 'full');
    trustRegionRef.current = preset.right.trustRegionOn ?? true;
    knockoutRef.current = preset.right.knockoutMode ?? 'full';
    setOutageNodesState(resizeOutageNodes(preset.faults.outageNodes, preset.N));
    setOutageStormState(preset.faults.outageStormActive);
    setBacklogBurstState(preset.faults.backlogBurstActive);
    setDeratingFactorState(preset.faults.deratingFactor);
  }, []);

  const setN = useCallback(
    (value: 6 | 16 | 32 | 64) => {
      const resized = resizeOutageNodes(faultsRef.current.outageNodes, value);
      faultsRef.current = {
        ...cloneFaults(faultsRef.current),
        outageNodes: resized,
      };
      setOutageNodesState(resized);
      setSandboxN(value);
    },
    [],
  );

  const setCond = useCallback((value: 'A' | 'B') => {
    setSandboxCond(value);
  }, []);

  const setBaseRhoValue = useCallback((value: number) => {
    setBaseRho(clampNum(value, 0.55, 1.15));
  }, []);
  const setTelemetryNoiseValue = useCallback((value: number) => {
    setTelemetryNoiseG14(clampNum(value, 0.0, 0.25));
  }, []);
  const setDeratingFactor = useCallback(
    (value: number) => {
      const clamped = clampNum(value, 0.55, 1.0);
      setDeratingFactorState(clamped);
      applyLiveFaults({ deratingFactor: clamped });
    },
    [applyLiveFaults],
  );
  const setOutageStormActive = useCallback(
    (value: boolean) => {
      setOutageStormState(value);
      applyLiveFaults({ outageStormActive: value });
    },
    [applyLiveFaults],
  );
  const setBacklogBurstActive = useCallback(
    (value: boolean) => {
      setBacklogBurstState(value);
      applyLiveFaults({ backlogBurstActive: value });
    },
    [applyLiveFaults],
  );
  const setTrustRegionOn = useCallback(
    (value: boolean) => {
      setTrustRegionOnState(value);
      trustRegionRef.current = value;
      labTrustRef.current = value;
      if (labActiveRef.current && weightsRef.current) {
        const scenarioNow = generateStochasticScenario(labTierRef.current, labSeedRef.current, 192);
        buildLabRunner(
          scenarioNow,
          labComparatorRef.current,
          weightsRef.current,
          cloneFaults(labFaultsRef.current),
        );
      }
    },
    [buildLabRunner],
  );
  const setKnockoutMode = useCallback(
    (value: KnockoutMode) => {
      setKnockoutModeState(value);
      knockoutRef.current = value;
      labKnockoutRef.current = value;
      if (labActiveRef.current && weightsRef.current) {
        const scenarioNow = generateStochasticScenario(labTierRef.current, labSeedRef.current, 192);
        buildLabRunner(
          scenarioNow,
          labComparatorRef.current,
          weightsRef.current,
          cloneFaults(labFaultsRef.current),
        );
      }
    },
    [buildLabRunner],
  );

  const toggleNodeOutage = useCallback(
    (nodeIndex: number) => {
      if (labActiveRef.current && labRunnerRef.current) {
        const labLength = labFaultsRef.current.outageNodes.length;
        if (nodeIndex < 0 || nodeIndex >= labLength) {
          return;
        }
        const nextLabNodes = [...labFaultsRef.current.outageNodes];
        nextLabNodes[nodeIndex] = !nextLabNodes[nodeIndex];
        labFaultsRef.current = {
          ...cloneFaults(labFaultsRef.current),
          outageNodes: nextLabNodes,
        };
        labRunnerRef.current.setFaults({ outageNodes: [...nextLabNodes] });
        return;
      }
      const runner = runnerRef.current;
      const length = faultsRef.current.outageNodes.length;
      if (nodeIndex < 0 || nodeIndex >= length) {
        return;
      }
      const nextNodes = [...faultsRef.current.outageNodes];
      nextNodes[nodeIndex] = !nextNodes[nodeIndex];
      setOutageNodesState(nextNodes);
      faultsRef.current = {
        ...cloneFaults(faultsRef.current),
        outageNodes: nextNodes,
      };
      if (runner) {
        runner.setFaults({ outageNodes: [...nextNodes] });
      }
    },
    [],
  );

  const stepOneTick = useCallback(() => {
    setPlayingState(false);
    advanceSandboxTicks(1);
  }, [advanceSandboxTicks]);

  const jumpToNextDecisionTick = useCallback(() => {
    setPlayingState(false);
    const activeRef = labActiveRef.current ? labRunnerRef : runnerRef;
    const runner = activeRef.current;
    if (!runner) {
      return;
    }
    let guard = 0;
    do {
      advanceSandboxTicks(1);
      guard += 1;
    } while (
      runner.tick % 64 !== 0 &&
      guard < 256 &&
      activeRef.current === runner &&
      labActiveRef.current === (activeRef === labRunnerRef)
    );
  }, [advanceSandboxTicks]);

  const resetSandbox = useCallback(() => {
    setPlayingState(false);
    if (labActiveRef.current) {
      const w = weightsRef.current;
      if (!w) {
        return;
      }
      const scenarioNow = generateStochasticScenario(labTierRef.current, labSeedRef.current, 192);
      buildLabRunner(
        scenarioNow,
        labComparatorRef.current,
        w,
        makeDefaultFaults(scenarioNow.N),
      );
      return;
    }
    const runner = runnerRef.current;
    const w = weightsRef.current;
    if (!runner || !w) {
      setSandboxSnapshot((prev) => prev);
      return;
    }
    const preset = getSandboxPreset(presetId);
    const rightSpec: RacePolicySpec = {
      ...preset.right,
      trustRegionOn,
      knockoutMode,
    };
    const leftSpec: RacePolicySpec = { ...preset.left };
    const faults: FaultInjectionState = {
      outageNodes: resizeOutageNodes(faultsRef.current.outageNodes, sandboxN),
      outageStormActive: faultsRef.current.outageStormActive,
      deratingFactor: faultsRef.current.deratingFactor,
      backlogBurstActive: faultsRef.current.backlogBurstActive,
    };
    const freshRunner = new ShadowRaceRunner(
      { ...leftSpec },
      { ...rightSpec },
      {
        N: sandboxN,
        cond: sandboxCond,
        baseRho,
        telemetryNoiseG14,
        seed,
        weights: w,
        faults: {
          outageNodes: [...faults.outageNodes],
          outageStormActive: faults.outageStormActive,
          deratingFactor: faults.deratingFactor,
          backlogBurstActive: faults.backlogBurstActive,
        },
      },
    );
    runnerRef.current = freshRunner;
    leftSpecRef.current = leftSpec;
    rightSpecRef.current = rightSpec;
    const rightIsAI =
      rightSpec.policy === 'v22c_cm64' || rightSpec.policy === 'v22c_m1';
    faultsRef.current = cloneFaults(faults);
    historyRef.current = [];
    setSandboxHistory([]);
    sandboxAccRef.current = 0;
    const isM1 = rightSpec.policy === 'v22c_m1';
    setSandboxSnapshot(
      makeInitialSandboxSnapshot(
        sandboxN,
        sandboxCond,
        freshRunner.right.config.bCap,
        leftSpec.label ?? leftSpec.policy,
        rightSpec.label ?? rightSpec.policy,
        leftSpec.policy === 'v22c_cm64' || leftSpec.policy === 'v22c_m1',
        rightIsAI,
        isM1 ? 1 : 64,
        isM1 ? 1 : 64,
        rightSpec.trustRegionOn ?? true,
      ),
    );
  }, [
    presetId,
    trustRegionOn,
    knockoutMode,
    sandboxN,
    sandboxCond,
    baseRho,
    telemetryNoiseG14,
    seed,
    buildLabRunner,
  ]);

  const reset = useCallback(() => {
    if (modeRef.current === 'replay') {
      setPlayingState(false);
      cursorRef.current = 0;
      setCursorFloatState(0);
    } else {
      resetSandbox();
    }
  }, [resetSandbox]);

  const setLabActive = useCallback((value: boolean) => {
    if (value) {
      labTrustRef.current = trustRegionRef.current;
      labKnockoutRef.current = knockoutRef.current;
      if (!labActiveRef.current && !labExplicitSeedRef.current) {
        const freshSeed = rollFreshSeed();
        labSeedRef.current = freshSeed;
        setLabSeedValueState(freshSeed);
        setLabSeedInputState(String(freshSeed));
        setLabTrialState(null);
        setLabTrialDoneState(0);
      }
      labActiveRef.current = true;
      setLabActiveState(true);
    } else {
      const wasActive = labActiveRef.current;
      labActiveRef.current = false;
      setLabActiveState(false);
      if (wasActive) {
        setLegacyRebuildNonce((nonce) => nonce + 1);
      }
    }
  }, []);

  const setLabTier = useCallback((tier: StochasticTier) => {
    labTierRef.current = tier;
    setLabTierState(tier);
    setLabTrialState(null);
    setLabTrialDoneState(0);
  }, []);

  const setLabComparator = useCallback((comparator: TrialComparator) => {
    labComparatorRef.current = comparator;
    setLabComparatorState(comparator);
    setLabTrialState(null);
    setLabTrialDoneState(0);
  }, []);

  const setLabCount = useCallback((n: number) => {
    const clamped = Number.isFinite(n) ? Math.min(50, Math.max(1, Math.round(n))) : 10;
    labCountRef.current = clamped;
    setLabCountState(clamped);
  }, []);

  const applySeedInput = useCallback(() => {
    const trimmed = labSeedInput.trim();
    if (trimmed === '') {
      return;
    }
    const numeric = /^-?\d+$/.test(trimmed) ? Number(trimmed) : Number.NaN;
    const resolved = Number.isFinite(numeric) ? numeric >>> 0 : hashSeedInput(trimmed);
    labSeedRef.current = resolved;
    labExplicitSeedRef.current = true;
    setLabSeedValueState(resolved);
    setLabSeedInputState(String(resolved));
    setLabTrialState(null);
    setLabTrialDoneState(0);
  }, [labSeedInput]);

  const loadSeed = useCallback((chosenSeed: number) => {
    const resolved = chosenSeed >>> 0;
    labSeedRef.current = resolved;
    labExplicitSeedRef.current = true;
    setLabSeedValueState(resolved);
    setLabSeedInputState(String(resolved));
  }, []);

  const newRandomSeed = useCallback(() => {
    const freshSeed = rollFreshSeed();
    labSeedRef.current = freshSeed;
    labExplicitSeedRef.current = true;
    setLabSeedValueState(freshSeed);
    setLabSeedInputState(String(freshSeed));
    setLabTrialState(null);
    setLabTrialDoneState(0);
  }, []);

  const runTrial = useCallback(async (): Promise<void> => {
    if (labTrialRunningRef.current) {
      return;
    }
    const w = weightsRef.current;
    if (!w) {
      return;
    }
    labTrialRunningRef.current = true;
    setLabTrialRunningState(true);
    setLabTrialDoneState(0);
    try {
      const result = await runMultiSeedTrialAsync({
        tier: labTierRef.current,
        seedStart: labSeedRef.current,
        count: labCountRef.current,
        ticks: 192,
        comparator: labComparatorRef.current,
        weights: w,
        onProgress: (done: number) => {
          setLabTrialDoneState(done);
        },
      });
      setLabTrialState(result);
    } catch {
      // A failed run leaves the prior panel state untouched.
    } finally {
      labTrialRunningRef.current = false;
      setLabTrialRunningState(false);
    }
  }, []);

  const replaySnapshot = useMemo<StageSnapshot | null>(() => {
    if (!bundle) {
      return null;
    }
    try {
      return interpolateReplaySnapshot(bundle, cursorFloat, liveMap, leftArm, rightArm);
    } catch {
      return null;
    }
  }, [bundle, cursorFloat, liveMap, leftArm, rightArm]);

  const snapshot: StageSnapshot | null =
    mode === 'replay' ? replaySnapshot : sandboxSnapshot;

  const telemetry = useMemo<TelemetryHistory>(() => {
    if (mode === 'replay') {
      if (!bundle) {
        return { points: [], cursorIndex: null };
      }
      return buildReplayTelemetry(bundle, leftArm, rightArm, cursorFloat);
    }
    return { points: sandboxHistory, cursorIndex: null };
  }, [mode, bundle, leftArm, rightArm, cursorFloat, sandboxHistory]);

  const liveInferenceMs = snapshot ? snapshot.brain.inferenceMs : null;

  const controller: SimulationController = {
    status,
    errorMessage,
    retry,
    theme,
    toggleTheme,
    mode,
    setMode,
    observerView,
    setObserverView,
    playing,
    setPlaying,
    togglePlaying,
    speed,
    setSpeed,
    reset,
    snapshot,
    telemetry,
    liveParityMaxDiff,
    liveInferenceMs,
    weightsSha256,
    paramCount,
    replay: {
      bundleId,
      setBundleId,
      bundlesMeta,
      bundle,
      loadingBundle,
      leftArm,
      rightArm,
      setLeftArm,
      setRightArm,
      cursorFloat,
      setCursorFloat,
      stepNextFrame,
      stepNextDecisionFrame,
      jumpToKeyMoment,
      scenarioMeta: REPLAY_SCENARIO_META,
    },
    sandbox: {
      presetId,
      selectPreset,
      N: sandboxN,
      setN,
      cond: sandboxCond,
      setCond,
      baseRho,
      telemetryNoiseG14,
      deratingFactor,
      outageStormActive,
      backlogBurstActive,
      trustRegionOn,
      knockoutMode,
      outageNodes,
      seed,
      setBaseRho: setBaseRhoValue,
      setTelemetryNoiseG14: setTelemetryNoiseValue,
      setDeratingFactor,
      setOutageStormActive,
      setBacklogBurstActive,
      setTrustRegionOn,
      setKnockoutMode,
      toggleNodeOutage,
      stepOneTick,
      jumpToNextDecisionTick,
      resetSandbox,
      leftLabel: sandboxLabels.leftLabel,
      rightLabel: sandboxLabels.rightLabel,
      presetList: SANDBOX_PRESETS,
      activePreset,
    },
    lab: {
      active: labActive,
      setActive: setLabActive,
      tier: labTier,
      setTier: setLabTier,
      seed: labSeedValue,
      seedInput: labSeedInput,
      setSeedInput: setLabSeedInputState,
      applySeedInput,
      scenario: labScenario,
      comparator: labComparator,
      setComparator: setLabComparator,
      count: labCount,
      setCount: setLabCount,
      trial: labTrial,
      trialRunning: labTrialRunning,
      trialDone: labTrialDone,
      runTrial,
      loadSeed,
      newRandomSeed,
      advancedOpen: labAdvancedOpen,
      setAdvancedOpen: setLabAdvancedOpenState,
    },
  };
  return controller;
}
