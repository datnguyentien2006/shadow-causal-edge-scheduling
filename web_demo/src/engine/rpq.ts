import type { PolicyParams, TrustRegionBounds } from './types';

export const C_NOM_RB = 1200.0;
export const LOG1P_8000 = Math.log1p(8000.0);
export const OBS_CLIP_LO = -10;
export const OBS_CLIP_HI = 10;
export const RB_OFFSET = 0.2;
export const RATIO_THRESHOLD = 0.35;
export const G14_THRESHOLD = 0.001;
export const RB_LO = 0.15;
export const RB_SLOPE = 0.2;
export const RB_MIN = 0.0;
export const RB_MAX = 0.45;
export const FINITE_G10_EPS = 1e-6;
export const TRUST_LOW_SLOPE = 0.65;
export const TRUST_HIGH_MARGIN = 0.1;
export const TRUST_HIGH_CAP = 0.45;
export const DELTA_RB_EXEC_MIN = -0.2;
export const DELTA_RB_EXEC_MAX = 0.65;
export const NODE_DELTA_MIN = -2.0;
export const NODE_DELTA_MAX = 2.0;

export const DEFAULT_POLICY: PolicyParams = {
  ratioThreshold: RATIO_THRESHOLD,
  g14Threshold: G14_THRESHOLD,
  rbLo: RB_LO,
  rbSlope: RB_SLOPE,
  rbMin: RB_MIN,
  rbMax: RB_MAX,
  residScale: 1.0,
};

export function clip(value: number, lo: number, hi: number): number {
  return value < lo ? lo : value > hi ? hi : value;
}

export function requireFinite(value: number, name: string): number {
  if (!Number.isFinite(value)) {
    throw new Error(`requireFinite: ${name} must be finite but was ${value}`);
  }
  return value;
}

export function computeRbBase(
  gObs: Float64Array | number[],
  nodeObs: ReadonlyArray<Float64Array | number[]>,
  mask?: Float64Array | number[] | null,
  policy: PolicyParams = DEFAULT_POLICY,
): number {
  if (!policy) {
    throw new Error('computeRbBase: policy is null');
  }
  if (!gObs || gObs.length < 18) {
    throw new Error('computeRbBase: g must be an array of length 18');
  }
  if (!nodeObs || nodeObs.length < 1) {
    throw new Error('computeRbBase: x must contain at least one node');
  }
  if (mask !== undefined && mask !== null && mask.length !== nodeObs.length) {
    throw new Error(
      `computeRbBase: mask length ${mask.length} must equal x length (${nodeObs.length})`,
    );
  }
  const n = nodeObs.length;
  let qb = 0.0;
  for (let i = 0; i < n; i++) {
    const row = nodeObs[i];
    if (!row || row.length < 2) {
      throw new Error(`computeRbBase: x[${i}] must have length >= 2`);
    }
    const m = mask === undefined || mask === null ? 1.0 : mask[i];
    qb += C_NOM_RB * Math.expm1(clip(row[1], OBS_CLIP_LO, OBS_CLIP_HI)) * m;
  }
  const g10raw = clip(gObs[10], OBS_CLIP_LO, OBS_CLIP_HI);
  const g14raw = clip(gObs[14], OBS_CLIP_LO, OBS_CLIP_HI);
  const bcap = Math.expm1(clip(g10raw, 0.0, 1.0) * LOG1P_8000);
  const ratio = g10raw > FINITE_G10_EPS ? qb / Math.max(bcap, 1.0) : 0.0;
  const active = ratio > policy.ratioThreshold || g14raw > policy.g14Threshold;
  return active ? policy.rbLo + policy.rbSlope * Math.min(1.0, ratio) : 0.0;
}

export function computeSafeTrustRegionBounds(
  rbBase: number,
  bCap: number,
): TrustRegionBounds {
  if (bCap > 0) {
    return {
      low: TRUST_LOW_SLOPE * rbBase,
      high: Math.min(TRUST_HIGH_CAP, rbBase + TRUST_HIGH_MARGIN),
    };
  }
  return { low: 0.0, high: TRUST_HIGH_CAP };
}

export function applySafeTrustRegion(
  rbBase: number,
  deltaRb: number,
  bCap: number,
  trustRegionOn: boolean = true,
): number {
  const bounds: TrustRegionBounds = trustRegionOn
    ? computeSafeTrustRegionBounds(rbBase, bCap)
    : { low: 0.0, high: 0.45 };
  return clip(rbBase + deltaRb, bounds.low, bounds.high);
}
