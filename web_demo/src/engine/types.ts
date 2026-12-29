export const G_DIM = 18;
export const LOCAL_DIM = 10;
export const Z_CTX_DIM = 12;
export const NODE_IN = 22;
export const GRU_HIDDEN = 32;
export const NODE_HIDDEN = 24;
export const DELTA_OUT = 2;
export const RB_HEAD_OUT = 13;
export const EXPECTED_ACTOR_PARAM_COUNT = 6023;
export const RB_MODEL_MIN = 0.0;
export const RB_MODEL_MAX = 0.45;
export const BASE_RB_OFFSET = 0.2;
export const DELTA_RB_EXEC_MIN = -0.2;
export const DELTA_RB_EXEC_MAX = 0.65;
export const NODE_DELTA_MIN = -2.0;
export const NODE_DELTA_MAX = 2.0;

export interface ShadowNetWeightsJSON {
  schema_version: string;
  dims: {
    g_dim: number;
    local_dim: number;
    z_ctx_dim: number;
    node_input_dim: number;
    gru_hidden: number;
    node_hidden: number;
    delta_out: number;
  };
  obs_clip: number[];
  action_bounds: { rb: number[]; delta_n: number[]; delta_b: number[] };
  base_policy: {
    kind: string;
    ratio_threshold: number;
    g14_threshold: number;
    rb_lo: number;
    rb_slope: number;
    resid_scale: number;
    rb_min: number;
    rb_max: number;
  };
  base_c2?: Record<string, number>;
  weights_layout?: string;
  gru_gate_order?: string[];
  activation?: string;
  gru: {
    W_ir: number[][];
    b_ir: number[];
    W_hr: number[][];
    b_hr: number[];
    W_iz: number[][];
    b_iz: number[];
    W_hz: number[][];
    b_hz: number[];
    W_in: number[][];
    b_in: number[];
    W_hn: number[][];
    b_hn: number[];
  };
  head_rb: { W: number[][]; b: number[] };
  head_ctx: { W: number[][]; b: number[] };
  node_mlp: { W1: number[][]; b1: number[]; W2: number[][]; b2: number[] };
  metadata?: Record<string, unknown>;
  sha256_self: string;
}

export type KnockoutMode = 'full' | 'rb_only' | 'node_only';

export interface PolicyParams {
  ratioThreshold: number;
  g14Threshold: number;
  rbLo: number;
  rbSlope: number;
  rbMin: number;
  rbMax: number;
  residScale: number;
}

export interface TrustRegionBounds {
  low: number;
  high: number;
}

export interface StepOptions {
  tick: number;
  gObs: Float64Array | number[];
  nodeObs: ReadonlyArray<Float64Array | number[]>;
  rbBase: number;
  bCap: number;
  mRb?: number;
  mNode?: number;
  trustRegionOn?: boolean;
  knockoutMode?: KnockoutMode;
  mask?: Float64Array | number[];
}

export interface RawOutput {
  muRb: number;
  rbBase: number;
  deltaRb: number;
  deltaN: Float64Array;
  deltaB: Float64Array;
  hNext: Float64Array;
}

export interface StepOutput {
  tick: number;
  muRb: number;
  rbBase: number;
  trustLow: number;
  trustHigh: number;
  deltaRbRaw: number;
  deltaRbApplied: number;
  deltaRbExec: number;
  rbEff: number;
  wasClampedLow: boolean;
  wasClampedHigh: boolean;
  deltaNRaw: Float64Array;
  deltaBRaw: Float64Array;
  deltaN: Float64Array;
  deltaB: Float64Array;
  hNext: Float64Array;
  hL2Norm: number;
  isDecisionTickRb: boolean;
  isDecisionTickNode: boolean;
  ticksUntilNextRbDecision: number;
  inferenceMs: number;
}
