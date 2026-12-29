import {
  BASE_RB_OFFSET,
  DELTA_OUT,
  DELTA_RB_EXEC_MAX,
  DELTA_RB_EXEC_MIN,
  EXPECTED_ACTOR_PARAM_COUNT,
  G_DIM,
  GRU_HIDDEN,
  LOCAL_DIM,
  NODE_DELTA_MAX,
  NODE_DELTA_MIN,
  NODE_HIDDEN,
  NODE_IN,
  RB_HEAD_OUT,
  Z_CTX_DIM,
} from './types';
import type {
  KnockoutMode,
  PolicyParams,
  RawOutput,
  ShadowNetWeightsJSON,
  StepOptions,
  StepOutput,
  TrustRegionBounds,
} from './types';
import {
  OBS_CLIP_HI,
  OBS_CLIP_LO,
  clip,
  computeRbBase,
  computeSafeTrustRegionBounds,
} from './rpq';

const W_RZ_ROWS = 50;
const W_RZ_COLS = 64;

function fail(message: string): never {
  throw new Error(`ShadowNetV2Engine: ${message}`);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function assertExactKeys(
  value: unknown,
  expected: readonly string[],
  context: string,
): Record<string, unknown> {
  if (!isRecord(value)) {
    fail(`${context} must be an object`);
  }
  const keys = Object.keys(value);
  if (keys.length !== expected.length) {
    fail(
      `${context} must have exactly keys [${expected.join(', ')}] but got [${keys.join(', ')}]`,
    );
  }
  for (let i = 0; i < expected.length; i++) {
    const key = expected[i];
    if (!(key in value)) {
      fail(`${context} missing key '${key}'`);
    }
  }
  return value;
}

function readFiniteNumber(value: unknown, name: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    fail(`${name} must be a finite number but was ${String(value)}`);
  }
  return value;
}

function readVector(value: unknown, len: number, name: string): number[] {
  if (!Array.isArray(value)) {
    fail(`${name} must be an array of length ${len}`);
  }
  if (value.length !== len) {
    fail(`${name} expected length ${len} but got ${value.length}`);
  }
  for (let i = 0; i < value.length; i++) {
    const v = value[i];
    if (typeof v !== 'number' || !Number.isFinite(v)) {
      fail(`${name} contains a non-finite value at index ${i}`);
    }
  }
  return value as number[];
}

function readMatrix(
  value: unknown,
  rows: number,
  cols: number,
  name: string,
): number[][] {
  if (!Array.isArray(value)) {
    fail(`${name} must be an array with ${rows} rows`);
  }
  if (value.length !== rows) {
    fail(`${name} expected ${rows} rows but got ${value.length}`);
  }
  for (let r = 0; r < rows; r++) {
    const row = value[r];
    if (!Array.isArray(row)) {
      fail(`${name}[${r}] must be an array of length ${cols}`);
    }
    if (row.length !== cols) {
      fail(`${name}[${r}] expected ${cols} columns but got ${row.length}`);
    }
    for (let c = 0; c < cols; c++) {
      const v = row[c];
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        fail(`${name}[${r}][${c}] must be finite but was ${String(v)}`);
      }
    }
  }
  return value as number[][];
}

function countVector(v: number[]): number {
  return v.length;
}

function countMatrix(m: number[][]): number {
  let total = 0;
  for (let i = 0; i < m.length; i++) {
    total += m[i].length;
  }
  return total;
}

export class ShadowNetV2Engine {
  public readonly actorParamCount: number;
  public readonly paramBreakdown: {
    gru: number;
    head_rb: number;
    head_ctx: number;
    node_mlp: number;
  };
  public readonly weightsSha256Self: string;
  public readonly policy: PolicyParams;

  private readonly sourceWeights: ShadowNetWeightsJSON;

  private readonly wRz: Float64Array;
  private readonly bRz: Float64Array;
  private readonly wInT: Float64Array;
  private readonly bIn: Float64Array;
  private readonly wHnT: Float64Array;
  private readonly bHn: Float64Array;
  private readonly wH: Float64Array;
  private readonly bH: Float64Array;
  private readonly w1x: Float64Array;
  private readonly w1z: Float64Array;
  private readonly b1: Float64Array;
  private readonly w2: Float64Array;
  private readonly b2: Float64Array;

  private readonly h: Float64Array = new Float64Array(GRU_HIDDEN);
  private heldRbOffset = 0.0;
  private heldN = -1;
  private heldDeltaN: Float64Array = new Float64Array(0);
  private heldDeltaB: Float64Array = new Float64Array(0);
  private _lastRbDecision = false;
  private _lastNodeDecision = false;

  private readonly gClip: Float64Array = new Float64Array(G_DIM);
  private xClip: Float64Array[] = [];
  private readonly gh: Float64Array = new Float64Array(W_RZ_ROWS);
  private readonly o: Float64Array = new Float64Array(W_RZ_COLS);
  private readonly s: Float64Array = new Float64Array(W_RZ_COLS);
  private readonly pin: Float64Array = new Float64Array(GRU_HIDDEN);
  private readonly phn: Float64Array = new Float64Array(GRU_HIDDEN);
  private readonly hNew: Float64Array = new Float64Array(GRU_HIDDEN);
  private readonly oh: Float64Array = new Float64Array(RB_HEAD_OUT);
  private readonly zCtx: Float64Array = new Float64Array(Z_CTX_DIM);
  private readonly nodeHidden: Float64Array = new Float64Array(NODE_HIDDEN);
  private deltaNScratch: Float64Array = new Float64Array(0);
  private deltaBScratch: Float64Array = new Float64Array(0);

  constructor(
    weights: ShadowNetWeightsJSON,
    options?: { zeroOutputHeads?: boolean },
  ) {
    if (!weights || !isRecord(weights)) {
      fail('weights must be an object');
    }
    const root = weights as unknown as Record<string, unknown>;

    if (root['schema_version'] !== 'shadownet_v2.0') {
      fail(
        `unsupported checkpoint schema_version: '${String(root['schema_version'])}'`,
      );
    }

    const dims = root['dims'];
    if (!isRecord(dims)) {
      fail('dims must be an object');
    }
    const expectedDims: Record<string, number> = {
      g_dim: G_DIM,
      local_dim: LOCAL_DIM,
      z_ctx_dim: Z_CTX_DIM,
      node_input_dim: NODE_IN,
      gru_hidden: GRU_HIDDEN,
      node_hidden: NODE_HIDDEN,
      delta_out: DELTA_OUT,
    };
    const dimKeys = Object.keys(expectedDims);
    for (let i = 0; i < dimKeys.length; i++) {
      const key = dimKeys[i];
      const expected = expectedDims[key];
      const actual = dims[key];
      if (actual !== expected) {
        fail(`checkpoint dims.${key} expected ${expected} but got ${String(actual)}`);
      }
    }

    const bpRaw = root['base_policy'];
    if (!isRecord(bpRaw)) {
      fail('base_policy must be an object');
    }
    if (bpRaw['kind'] !== 'rule_proactive_queue_v1') {
      fail(`unsupported base_policy.kind: '${String(bpRaw['kind'])}'`);
    }
    const policy: PolicyParams = {
      ratioThreshold: readFiniteNumber(bpRaw['ratio_threshold'], 'base_policy.ratio_threshold'),
      g14Threshold: readFiniteNumber(bpRaw['g14_threshold'], 'base_policy.g14_threshold'),
      rbLo: readFiniteNumber(bpRaw['rb_lo'], 'base_policy.rb_lo'),
      rbSlope: readFiniteNumber(bpRaw['rb_slope'], 'base_policy.rb_slope'),
      rbMin: readFiniteNumber(bpRaw['rb_min'], 'base_policy.rb_min'),
      rbMax: readFiniteNumber(bpRaw['rb_max'], 'base_policy.rb_max'),
      residScale: readFiniteNumber(bpRaw['resid_scale'], 'base_policy.resid_scale'),
    };
    this.policy = policy;

    if (typeof root['sha256_self'] !== 'string') {
      fail('sha256_self must be a string');
    }
    this.weightsSha256Self = root['sha256_self'] as string;

    const gruObj = assertExactKeys(
      root['gru'],
      ['W_ir', 'b_ir', 'W_hr', 'b_hr', 'W_iz', 'b_iz', 'W_hz', 'b_hz', 'W_in', 'b_in', 'W_hn', 'b_hn'],
      'gru',
    );
    const headRbObj = assertExactKeys(root['head_rb'], ['W', 'b'], 'head_rb');
    const headCtxObj = assertExactKeys(root['head_ctx'], ['W', 'b'], 'head_ctx');
    const nodeMlpObj = assertExactKeys(
      root['node_mlp'],
      ['W1', 'b1', 'W2', 'b2'],
      'node_mlp',
    );

    const wIr = readMatrix(gruObj['W_ir'], GRU_HIDDEN, G_DIM, 'gru.W_ir');
    const bIr = readVector(gruObj['b_ir'], GRU_HIDDEN, 'gru.b_ir');
    const wHr = readMatrix(gruObj['W_hr'], GRU_HIDDEN, GRU_HIDDEN, 'gru.W_hr');
    const bHr = readVector(gruObj['b_hr'], GRU_HIDDEN, 'gru.b_hr');
    const wIz = readMatrix(gruObj['W_iz'], GRU_HIDDEN, G_DIM, 'gru.W_iz');
    const bIz = readVector(gruObj['b_iz'], GRU_HIDDEN, 'gru.b_iz');
    const wHz = readMatrix(gruObj['W_hz'], GRU_HIDDEN, GRU_HIDDEN, 'gru.W_hz');
    const bHz = readVector(gruObj['b_hz'], GRU_HIDDEN, 'gru.b_hz');
    const wIn = readMatrix(gruObj['W_in'], GRU_HIDDEN, G_DIM, 'gru.W_in');
    const bInVec = readVector(gruObj['b_in'], GRU_HIDDEN, 'gru.b_in');
    const wHn = readMatrix(gruObj['W_hn'], GRU_HIDDEN, GRU_HIDDEN, 'gru.W_hn');
    const bHnVec = readVector(gruObj['b_hn'], GRU_HIDDEN, 'gru.b_hn');

    const headRbW = readMatrix(headRbObj['W'], 1, GRU_HIDDEN, 'head_rb.W');
    const headRbB = readVector(headRbObj['b'], 1, 'head_rb.b');
    const headCtxW = readMatrix(headCtxObj['W'], Z_CTX_DIM, GRU_HIDDEN, 'head_ctx.W');
    const headCtxB = readVector(headCtxObj['b'], Z_CTX_DIM, 'head_ctx.b');

    const mlpW1 = readMatrix(nodeMlpObj['W1'], NODE_HIDDEN, NODE_IN, 'node_mlp.W1');
    const mlpB1 = readVector(nodeMlpObj['b1'], NODE_HIDDEN, 'node_mlp.b1');
    const mlpW2 = readMatrix(nodeMlpObj['W2'], DELTA_OUT, NODE_HIDDEN, 'node_mlp.W2');
    const mlpB2 = readVector(nodeMlpObj['b2'], DELTA_OUT, 'node_mlp.b2');

    const gruCount =
      countMatrix(wIr) +
      countVector(bIr) +
      countMatrix(wHr) +
      countVector(bHr) +
      countMatrix(wIz) +
      countVector(bIz) +
      countMatrix(wHz) +
      countVector(bHz) +
      countMatrix(wIn) +
      countVector(bInVec) +
      countMatrix(wHn) +
      countVector(bHnVec);
    const headRbCount = countMatrix(headRbW) + countVector(headRbB);
    const headCtxCount = countMatrix(headCtxW) + countVector(headCtxB);
    const nodeMlpCount =
      countMatrix(mlpW1) + countVector(mlpB1) + countMatrix(mlpW2) + countVector(mlpB2);

    const breakdown = {
      gru: gruCount,
      head_rb: headRbCount,
      head_ctx: headCtxCount,
      node_mlp: nodeMlpCount,
    };
    if (
      breakdown.gru !== 4992 ||
      breakdown.head_rb !== 33 ||
      breakdown.head_ctx !== 396 ||
      breakdown.node_mlp !== 602
    ) {
      fail(
        `parameter breakdown mismatch: expected {gru:4992, head_rb:33, head_ctx:396, node_mlp:602} but got ${JSON.stringify(breakdown)}`,
      );
    }
    const total = gruCount + headRbCount + headCtxCount + nodeMlpCount;
    if (total !== EXPECTED_ACTOR_PARAM_COUNT) {
      fail(
        `actor parameter count mismatch: expected ${EXPECTED_ACTOR_PARAM_COUNT} but checkpoint has ${total}`,
      );
    }
    this.paramBreakdown = breakdown;
    this.actorParamCount = total;
    this.sourceWeights = weights;

    // Fuse GRU weights exactly as Java on load (copies into Float64Array).
    this.wRz = new Float64Array(W_RZ_ROWS * W_RZ_COLS);
    this.bRz = new Float64Array(W_RZ_COLS);
    for (let k = 0; k < GRU_HIDDEN; k++) {
      this.bRz[k] = bIr[k] + bHr[k];
      this.bRz[GRU_HIDDEN + k] = bIz[k] + bHz[k];
    }
    for (let j = 0; j < G_DIM; j++) {
      for (let k = 0; k < GRU_HIDDEN; k++) {
        this.wRz[j * 64 + k] = wIr[k][j];
        this.wRz[j * 64 + 32 + k] = wIz[k][j];
      }
    }
    for (let j = 0; j < GRU_HIDDEN; j++) {
      for (let k = 0; k < GRU_HIDDEN; k++) {
        this.wRz[(18 + j) * 64 + k] = wHr[k][j];
        this.wRz[(18 + j) * 64 + 32 + k] = wHz[k][j];
      }
    }

    this.wInT = new Float64Array(G_DIM * GRU_HIDDEN);
    for (let j = 0; j < G_DIM; j++) {
      for (let k = 0; k < GRU_HIDDEN; k++) {
        this.wInT[j * 32 + k] = wIn[k][j];
      }
    }
    this.bIn = new Float64Array(GRU_HIDDEN);
    for (let k = 0; k < GRU_HIDDEN; k++) {
      this.bIn[k] = bInVec[k];
    }

    this.wHnT = new Float64Array(GRU_HIDDEN * GRU_HIDDEN);
    for (let j = 0; j < GRU_HIDDEN; j++) {
      for (let k = 0; k < GRU_HIDDEN; k++) {
        this.wHnT[j * 32 + k] = wHn[k][j];
      }
    }
    this.bHn = new Float64Array(GRU_HIDDEN);
    for (let k = 0; k < GRU_HIDDEN; k++) {
      this.bHn[k] = bHnVec[k];
    }

    // Head: head_ctx columns 0..11, head_rb column 12.
    this.wH = new Float64Array(GRU_HIDDEN * RB_HEAD_OUT);
    this.bH = new Float64Array(RB_HEAD_OUT);
    for (let j = 0; j < Z_CTX_DIM; j++) {
      this.bH[j] = headCtxB[j];
    }
    this.bH[Z_CTX_DIM] = headRbB[0];
    for (let k = 0; k < GRU_HIDDEN; k++) {
      for (let j = 0; j < Z_CTX_DIM; j++) {
        this.wH[k * 13 + j] = headCtxW[j][k];
      }
      this.wH[k * 13 + Z_CTX_DIM] = headRbW[0][k];
    }

    // Node MLP.
    this.w1x = new Float64Array(LOCAL_DIM * NODE_HIDDEN);
    this.w1z = new Float64Array(Z_CTX_DIM * NODE_HIDDEN);
    for (let j = 0; j < NODE_HIDDEN; j++) {
      for (let i = 0; i < LOCAL_DIM; i++) {
        this.w1x[i * 24 + j] = mlpW1[j][i];
      }
      for (let k = 0; k < Z_CTX_DIM; k++) {
        this.w1z[k * 24 + j] = mlpW1[j][LOCAL_DIM + k];
      }
    }
    this.b1 = new Float64Array(NODE_HIDDEN);
    for (let j = 0; j < NODE_HIDDEN; j++) {
      this.b1[j] = mlpB1[j];
    }
    this.w2 = new Float64Array(DELTA_OUT * NODE_HIDDEN);
    for (let outIdx = 0; outIdx < DELTA_OUT; outIdx++) {
      for (let j = 0; j < NODE_HIDDEN; j++) {
        this.w2[outIdx * 24 + j] = mlpW2[outIdx][j];
      }
    }
    this.b2 = new Float64Array(DELTA_OUT);
    for (let i = 0; i < DELTA_OUT; i++) {
      this.b2[i] = mlpB2[i];
    }

    if (options?.zeroOutputHeads === true) {
      for (let k = 0; k < GRU_HIDDEN; k++) {
        this.wH[k * 13 + 12] = 0.0;
      }
      this.bH[12] = 0.0;
      this.w2.fill(0.0);
      this.b2.fill(0.0);
    }

    this.reset();
  }

  public reset(): void {
    this.h.fill(0.0);
    this.heldRbOffset = 0.0;
    if (this.heldDeltaN.length > 0) {
      this.heldDeltaN.fill(0.0);
    }
    if (this.heldDeltaB.length > 0) {
      this.heldDeltaB.fill(0.0);
    }
    this.heldN = -1;
    this._lastRbDecision = false;
    this._lastNodeDecision = false;
  }

  public lastRbDecision(): boolean {
    return this._lastRbDecision;
  }

  public lastNodeDecision(): boolean {
    return this._lastNodeDecision;
  }

  public cloneWithZeroOutputHeads(): ShadowNetV2Engine {
    return new ShadowNetV2Engine(this.sourceWeights, { zeroOutputHeads: true });
  }

  public forwardRaw(
    gObs: Float64Array | number[],
    nodeObs: ReadonlyArray<Float64Array | number[]>,
    mask?: Float64Array | number[] | null,
  ): RawOutput {
    const n = this.validateInputs(gObs, nodeObs);
    if (mask !== undefined && mask !== null && mask.length !== n) {
      fail(`mask length ${mask.length} does not match N=${n}`);
    }
    this.ensureScratch(n);
    const maskArg: Float64Array | number[] | null =
      mask === undefined || mask === null ? null : mask;
    return this.forwardInternal(gObs, nodeObs, maskArg, n, 'full');
  }

  public step(options: StepOptions): StepOutput {
    const t0 = performance.now();
    if (!options) {
      fail('step options must be an object');
    }
    const tick = options.tick;
    if (!Number.isInteger(tick) || tick < 0) {
      fail(`tick must be an integer >= 0 but was ${String(tick)}`);
    }
    const mRb = options.mRb === undefined ? 64 : options.mRb;
    if (!Number.isInteger(mRb) || mRb < 1) {
      fail(`mRb must be an integer >= 1 but was ${String(mRb)}`);
    }
    const mNode = options.mNode === undefined ? 64 : options.mNode;
    if (!Number.isInteger(mNode) || mNode < 1) {
      fail(`mNode must be an integer >= 1 but was ${String(mNode)}`);
    }
    const trustRegionOn =
      options.trustRegionOn === undefined ? true : options.trustRegionOn;
    const knockoutMode: KnockoutMode =
      options.knockoutMode === undefined ? 'full' : options.knockoutMode;
    if (
      knockoutMode !== 'full' &&
      knockoutMode !== 'rb_only' &&
      knockoutMode !== 'node_only'
    ) {
      fail(`knockoutMode must be 'full' | 'rb_only' | 'node_only' but was ${String(knockoutMode)}`);
    }
    const rbBase = options.rbBase;
    const bCap = options.bCap;
    if (typeof rbBase !== 'number' || !Number.isFinite(rbBase)) {
      fail(`rbBase must be finite but was ${String(rbBase)}`);
    }
    if (typeof bCap !== 'number' || !Number.isFinite(bCap)) {
      fail(`bCap must be finite but was ${String(bCap)}`);
    }
    const gObs = options.gObs;
    const nodeObs = options.nodeObs;
    const n = this.validateInputs(gObs, nodeObs);
    const maskProvided = options.mask;
    if (maskProvided && maskProvided.length !== n) {
      fail(`mask length ${maskProvided.length} does not match N=${n}`);
    }
    const maskArg: Float64Array | number[] | null = maskProvided ? maskProvided : null;

    this.ensureScratch(n);
    const raw = this.forwardInternal(gObs, nodeObs, maskArg, n, knockoutMode);
    const muRbEff = raw.muRb;

    let low: number;
    let high: number;
    if (trustRegionOn) {
      const bounds: TrustRegionBounds = computeSafeTrustRegionBounds(rbBase, bCap);
      low = bounds.low;
      high = bounds.high;
    } else {
      low = 0.0;
      high = 0.45;
    }

    const rbDecision = tick % mRb === 0;
    const heldRbOffsetBefore = this.heldRbOffset;
    const candidate = rbBase + (rbDecision ? muRbEff : heldRbOffsetBefore);
    const wasClampedLow = candidate < low;
    const wasClampedHigh = candidate > high;
    if (rbDecision) {
      this.heldRbOffset = clip(rbBase + muRbEff, low, high) - rbBase;
    }
    const rbEff = clip(rbBase + this.heldRbOffset, low, high);
    const deltaRbExec = clip(rbEff - BASE_RB_OFFSET, DELTA_RB_EXEC_MIN, DELTA_RB_EXEC_MAX);
    const deltaRbModel = clip(rbBase + muRbEff, this.policy.rbMin, this.policy.rbMax) - BASE_RB_OFFSET;

    const nodeDecision = tick % mNode === 0;
    this.ensureHeld(n);
    if (nodeDecision) {
      for (let i = 0; i < n; i++) {
        this.heldDeltaN[i] = clip(raw.deltaN[i], NODE_DELTA_MIN, NODE_DELTA_MAX);
        this.heldDeltaB[i] = clip(raw.deltaB[i], NODE_DELTA_MIN, NODE_DELTA_MAX);
      }
    }
    const deltaN = new Float64Array(n);
    const deltaB = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      deltaN[i] = clip(this.heldDeltaN[i], NODE_DELTA_MIN, NODE_DELTA_MAX);
      deltaB[i] = clip(this.heldDeltaB[i], NODE_DELTA_MIN, NODE_DELTA_MAX);
    }

    let hSqSum = 0.0;
    for (let k = 0; k < GRU_HIDDEN; k++) {
      const hv = raw.hNext[k];
      hSqSum += hv * hv;
    }
    const hL2Norm = Math.sqrt(hSqSum);

    this._lastRbDecision = rbDecision;
    this._lastNodeDecision = nodeDecision;

    const inferenceMs = performance.now() - t0;

    return {
      tick,
      muRb: muRbEff,
      rbBase,
      trustLow: low,
      trustHigh: high,
      deltaRbRaw: deltaRbModel,
      deltaRbApplied: deltaRbExec,
      deltaRbExec,
      rbEff,
      wasClampedLow,
      wasClampedHigh,
      deltaNRaw: raw.deltaN,
      deltaBRaw: raw.deltaB,
      deltaN,
      deltaB,
      hNext: raw.hNext,
      hL2Norm,
      isDecisionTickRb: rbDecision,
      isDecisionTickNode: nodeDecision,
      ticksUntilNextRbDecision: mRb - (tick % mRb),
      inferenceMs,
    };
  }

  private forwardInternal(
    gObs: Float64Array | number[],
    nodeObs: ReadonlyArray<Float64Array | number[]>,
    mask: Float64Array | number[] | null,
    n: number,
    knockoutMode: KnockoutMode,
  ): RawOutput {
    const gClip = this.gClip;
    const xClip = this.xClip;
    const gh = this.gh;
    const o = this.o;
    const s = this.s;
    const pin = this.pin;
    const phn = this.phn;
    const hNew = this.hNew;
    const oh = this.oh;
    const zCtx = this.zCtx;
    const nodeHidden = this.nodeHidden;
    const h = this.h;
    const wRz = this.wRz;
    const bRz = this.bRz;
    const wInT = this.wInT;
    const bIn = this.bIn;
    const wHnT = this.wHnT;
    const bHn = this.bHn;
    const wH = this.wH;
    const bH = this.bH;
    const w1x = this.w1x;
    const w1z = this.w1z;
    const b1 = this.b1;
    const w2 = this.w2;
    const b2 = this.b2;

    for (let i = 0; i < G_DIM; i++) {
      gClip[i] = clip(gObs[i], OBS_CLIP_LO, OBS_CLIP_HI);
    }
    for (let e = 0; e < n; e++) {
      const src = nodeObs[e];
      const dst = xClip[e];
      for (let i = 0; i < LOCAL_DIM; i++) {
        dst[i] = clip(src[i], OBS_CLIP_LO, OBS_CLIP_HI);
      }
    }

    for (let j = 0; j < G_DIM; j++) {
      gh[j] = gClip[j];
    }
    for (let j = 0; j < GRU_HIDDEN; j++) {
      gh[G_DIM + j] = h[j];
    }
    for (let k = 0; k < W_RZ_COLS; k++) {
      let acc = bRz[k];
      for (let j = 0; j < W_RZ_ROWS; j++) {
        acc += gh[j] * wRz[j * 64 + k];
      }
      o[k] = acc;
    }
    for (let k = 0; k < W_RZ_COLS; k++) {
      s[k] = 1.0 / (1.0 + Math.exp(-o[k]));
    }
    for (let k = 0; k < GRU_HIDDEN; k++) {
      let acc = bIn[k];
      for (let j = 0; j < G_DIM; j++) {
        acc += gClip[j] * wInT[j * 32 + k];
      }
      pin[k] = acc;
    }
    for (let k = 0; k < GRU_HIDDEN; k++) {
      let acc = bHn[k];
      for (let j = 0; j < GRU_HIDDEN; j++) {
        acc += h[j] * wHnT[j * 32 + k];
      }
      phn[k] = acc;
    }
    for (let k = 0; k < GRU_HIDDEN; k++) {
      const rGate = s[k];
      const zGate = s[GRU_HIDDEN + k];
      const cand = Math.tanh(pin[k] + rGate * phn[k]);
      hNew[k] = cand + zGate * (h[k] - cand);
    }

    for (let j = 0; j < RB_HEAD_OUT; j++) {
      let acc = bH[j];
      for (let k = 0; k < GRU_HIDDEN; k++) {
        acc += hNew[k] * wH[k * 13 + j];
      }
      oh[j] = acc;
    }
    for (let j = 0; j < Z_CTX_DIM; j++) {
      zCtx[j] = Math.tanh(oh[j]);
    }
    const muRbLocal = this.policy.residScale * Math.tanh(oh[Z_CTX_DIM]);

    const deltaNScratch = this.deltaNScratch;
    const deltaBScratch = this.deltaBScratch;
    for (let e = 0; e < n; e++) {
      const m = mask === null ? 1.0 : mask[e];
      const xRow = xClip[e];
      for (let j = 0; j < NODE_HIDDEN; j++) {
        let acc = b1[j];
        for (let i = 0; i < LOCAL_DIM; i++) {
          acc += xRow[i] * w1x[i * 24 + j];
        }
        for (let k = 0; k < Z_CTX_DIM; k++) {
          acc += zCtx[k] * w1z[k * 24 + j];
        }
        nodeHidden[j] = Math.tanh(acc);
      }
      let raw0 = b2[0];
      let raw1 = b2[1];
      for (let j = 0; j < NODE_HIDDEN; j++) {
        const hj = nodeHidden[j];
        raw0 += hj * w2[0 * 24 + j];
        raw1 += hj * w2[1 * 24 + j];
      }
      deltaNScratch[e] = 2.0 * Math.tanh(raw0) * m;
      deltaBScratch[e] = 2.0 * Math.tanh(raw1) * m;
    }

    h.set(hNew);

    const deltaNOut = new Float64Array(n);
    const deltaBOut = new Float64Array(n);
    if (knockoutMode !== 'rb_only') {
      deltaNOut.set(deltaNScratch);
      deltaBOut.set(deltaBScratch);
    }
    const hNextOut = new Float64Array(h);

    const rbBaseComputed = computeRbBase(gObs, nodeObs, mask, this.policy);
    const muRbEff = knockoutMode === 'node_only' ? 0.0 : muRbLocal;
    const deltaRb =
      clip(rbBaseComputed + muRbEff, this.policy.rbMin, this.policy.rbMax) - BASE_RB_OFFSET;

    return {
      muRb: muRbEff,
      rbBase: rbBaseComputed,
      deltaRb,
      deltaN: deltaNOut,
      deltaB: deltaBOut,
      hNext: hNextOut,
    };
  }

  private validateInputs(
    gObs: Float64Array | number[],
    nodeObs: ReadonlyArray<Float64Array | number[]>,
  ): number {
    if (!gObs || gObs.length !== G_DIM) {
      fail(`gObs must be an array of length ${G_DIM}`);
    }
    if (!nodeObs || nodeObs.length < 1) {
      fail('nodeObs must contain at least one node');
    }
    for (let i = 0; i < nodeObs.length; i++) {
      const row = nodeObs[i];
      if (!row || row.length !== LOCAL_DIM) {
        fail(`nodeObs[${i}] must have length ${LOCAL_DIM}`);
      }
    }
    return nodeObs.length;
  }

  private ensureScratch(n: number): void {
    if (this.xClip.length === n) {
      return;
    }
    const xClip: Float64Array[] = [];
    for (let e = 0; e < n; e++) {
      xClip.push(new Float64Array(LOCAL_DIM));
    }
    this.xClip = xClip;
    this.deltaNScratch = new Float64Array(n);
    this.deltaBScratch = new Float64Array(n);
  }

  private ensureHeld(n: number): void {
    if (this.heldN !== n) {
      this.heldDeltaN = new Float64Array(n);
      this.heldDeltaB = new Float64Array(n);
      this.heldN = n;
    }
  }
}
