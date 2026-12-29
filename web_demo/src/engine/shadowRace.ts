import { SandboxEnv } from './sandboxEnv';
import type { FaultInjectionState, SandboxPolicy, SandboxTickSnapshot } from './sandboxEnv';
import type { KnockoutMode, ShadowNetWeightsJSON } from './types';

export interface RacePolicySpec {
  policy: SandboxPolicy;
  label?: string;
  trustRegionOn?: boolean;
  knockoutMode?: KnockoutMode;
}

export interface RaceConfig {
  N: 6 | 16 | 32 | 64;
  cond: 'A' | 'B';
  bCap?: number;
  baseRho?: number;
  telemetryNoiseG14?: number;
  seed: number;
  weights?: ShadowNetWeightsJSON;
  faults?: Partial<FaultInjectionState>;
}

export interface ShadowRaceSnapshot {
  tick: number;
  left: SandboxTickSnapshot;
  right: SandboxTickSnapshot;
  deltaSlaRightMinusLeft: number;
  deltaWorstAge: number;
}

export const PRESET_RACES: Readonly<
  Record<
    'fixed_vs_v22c' | 'rpq_vs_v22c' | 'v22c_m64_vs_m1' | 'trust_on_vs_off',
    { label: string; left: RacePolicySpec; right: RacePolicySpec }
  >
> = {
  fixed_vs_v22c: {
    label: 'Fixed-C2 vs V2.2c (M=64, trust ON)',
    left: { policy: 'fixed_c2', label: 'Fixed-C2' },
    right: { policy: 'v22c_cm64', label: 'V2.2c (M=64)', trustRegionOn: true, knockoutMode: 'full' },
  },
  rpq_vs_v22c: {
    label: 'RPQ vs V2.2c (M=64, trust ON)',
    left: { policy: 'rpq', label: 'RPQ' },
    right: { policy: 'v22c_cm64', label: 'V2.2c (M=64)', trustRegionOn: true, knockoutMode: 'full' },
  },
  v22c_m64_vs_m1: {
    label: 'V2.2c M=64 vs V2.2c M=1',
    left: { policy: 'v22c_cm64', label: 'V2.2c (M=64)', trustRegionOn: true, knockoutMode: 'full' },
    right: { policy: 'v22c_m1', label: 'V2.2c (M=1)', trustRegionOn: true, knockoutMode: 'full' },
  },
  trust_on_vs_off: {
    label: 'V2.2c M=64 trust ON vs trust OFF',
    left: { policy: 'v22c_cm64', label: 'V2.2c trust ON', trustRegionOn: true, knockoutMode: 'full' },
    right: { policy: 'v22c_cm64', label: 'V2.2c trust OFF', trustRegionOn: false, knockoutMode: 'full' },
  },
};

function cloneFaults(faults: Partial<FaultInjectionState>): Partial<FaultInjectionState> {
  const copy: Partial<FaultInjectionState> = { ...faults };
  if (faults.outageNodes !== undefined) {
    copy.outageNodes = [...faults.outageNodes];
  }
  return copy;
}

/**
 * Lockstep dual-policy race runner.
 *
 * Both SandboxEnvs are constructed with identical N/cond/bCap/baseRho/
 * telemetryNoiseG14/seed/faults/weights and only differ in policy options, so
 * their exogenous streams (fresh/backfill arrivals, true outage/capacity,
 * believed outage, g14Rate) are bit-identical at every tick. `setFaults`
 * applies the identical partial faults to both envs; the outage-storm subset
 * is a pure function of tick index (not RNG), so streams cannot diverge.
 */
export class ShadowRaceRunner {
  readonly left: SandboxEnv;
  readonly right: SandboxEnv;

  private seed: number;
  private readonly initialFaults: Partial<FaultInjectionState> | undefined;

  constructor(left: RacePolicySpec, right: RacePolicySpec, config: RaceConfig) {
    if (!left || typeof left !== 'object') {
      throw new Error('ShadowRaceRunner: left policy spec must be an object');
    }
    if (!right || typeof right !== 'object') {
      throw new Error('ShadowRaceRunner: right policy spec must be an object');
    }
    if (!config || typeof config !== 'object') {
      throw new Error('ShadowRaceRunner: config must be an object');
    }
    this.seed = config.seed;
    this.initialFaults =
      config.faults === undefined ? undefined : cloneFaults(config.faults);

    const shared = {
      N: config.N,
      cond: config.cond,
      bCap: config.bCap,
      baseRho: config.baseRho,
      telemetryNoiseG14: config.telemetryNoiseG14,
      seed: config.seed,
      weights: config.weights,
    };
    this.left = new SandboxEnv({
      ...shared,
      policy: left.policy,
      trustRegionOn: left.trustRegionOn,
      knockoutMode: left.knockoutMode,
    });
    this.right = new SandboxEnv({
      ...shared,
      policy: right.policy,
      trustRegionOn: right.trustRegionOn,
      knockoutMode: right.knockoutMode,
    });
    if (this.initialFaults !== undefined) {
      const faultsLeft = cloneFaults(this.initialFaults);
      const faultsRight = cloneFaults(this.initialFaults);
      this.left.setFaults(faultsLeft);
      this.right.setFaults(faultsRight);
    }
  }

  /** Last simulated macro tick index; -1 before the first step. */
  get tick(): number {
    return this.left.tick;
  }

  /**
   * Reset both envs to the same seed (the runner seed unless `newSeed` is
   * given, in which case it becomes the runner seed). SandboxEnv.reset clears
   * faults to nominal defaults; faults supplied in the constructor RaceConfig
   * are then re-applied identically to both envs.
   */
  reset(newSeed?: number): void {
    if (newSeed !== undefined) {
      this.seed = newSeed;
    }
    this.left.reset(this.seed);
    this.right.reset(this.seed);
    if (this.initialFaults !== undefined) {
      this.left.setFaults(cloneFaults(this.initialFaults));
      this.right.setFaults(cloneFaults(this.initialFaults));
    }
  }

  setFaults(faults: Partial<FaultInjectionState>): void {
    // SandboxEnv.setFaults copies outageNodes internally, so the same partial
    // object can safely be handed to both envs.
    this.left.setFaults(faults);
    this.right.setFaults(faults);
  }

  getFaults(): FaultInjectionState {
    return this.left.getFaults();
  }

  stepOneTick(): ShadowRaceSnapshot {
    const leftSnap = this.left.stepTick();
    const rightSnap = this.right.stepTick();
    if (leftSnap.tick !== rightSnap.tick) {
      throw new Error(
        `ShadowRaceRunner: env ticks diverged (left ${leftSnap.tick} vs right ${rightSnap.tick})`,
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
      throw new Error(`ShadowRaceRunner.stepTicks: k must be an integer >= 1 but was ${String(k)}`);
    }
    let snap: ShadowRaceSnapshot | null = null;
    for (let i = 0; i < k; i++) {
      snap = this.stepOneTick();
    }
    // snap is non-null because k >= 1.
    return snap as ShadowRaceSnapshot;
  }

  /**
   * Advance at least one tick and stop at the first tick with tick % 64 === 0.
   * From tick -1 this returns tick 0; from tick 0 it returns tick 64. The
   * result tick is always a multiple of 64 strictly greater than the tick
   * before the call.
   */
  jumpToNextDecisionTick(): ShadowRaceSnapshot {
    let snap = this.stepOneTick();
    while (snap.tick % 64 !== 0) {
      snap = this.stepOneTick();
    }
    return snap;
  }
}

export function createRaceForPreset(
  preset: keyof typeof PRESET_RACES,
  config: RaceConfig,
): ShadowRaceRunner {
  const spec = PRESET_RACES[preset];
  if (!spec) {
    throw new Error(`createRaceForPreset: unknown preset '${String(preset)}'`);
  }
  return new ShadowRaceRunner({ ...spec.left }, { ...spec.right }, config);
}
