import type { TranslationKey } from "../i18n/translations";

export type SpotlightZone = "stage" | "brain" | "race" | "telemetry";

export type WalkthroughReplayArm =
  | "fixed_c2"
  | "rpq"
  | "v22c_cm64"
  | "v22c_trust_off"
  | "v22c_m1";

export type WalkthroughSandboxPresetId =
  | "outage_rescue"
  | "condb_buffer_stress"
  | "cadence_m64_vs_m1"
  | "large_n_extrapolation";

interface WalkthroughStepBase {
  id: "outage_rescue" | "safe_trust_region" | "cadence_m64" | "zero_shot_large_n";
  number: 1 | 2 | 3 | 4;
  spotlightZone: SpotlightZone;
  secondaryZones?: readonly SpotlightZone[];
  titleKey: TranslationKey;
  bodyKey: TranslationKey;
  takeawayKey: TranslationKey;
  metricKey: TranslationKey;
  tryItKey?: TranslationKey;
  honestNoteKey?: TranslationKey;
}

export type WalkthroughStep =
  | (WalkthroughStepBase & {
      mode: "replay";
      bundleId: string;
      leftArm: WalkthroughReplayArm;
      rightArm: WalkthroughReplayArm;
      keyMomentTick: number;
      keyMomentFrameIndex: number;
    })
  | (WalkthroughStepBase & {
      mode: "sandbox";
      presetId: WalkthroughSandboxPresetId;
    });

export const WALKTHROUGH_STEPS: readonly WalkthroughStep[] = [
  {
    id: "outage_rescue",
    number: 1,
    mode: "replay",
    bundleId: "replay_01_condA_outage_rescue",
    leftArm: "fixed_c2",
    rightArm: "v22c_cm64",
    keyMomentTick: 2,
    keyMomentFrameIndex: 1,
    spotlightZone: "stage",
    secondaryZones: ["brain"],
    titleKey: "Step 1 · Outage Rescue — rb = 0 protects fresh traffic",
    bodyKey:
      "Cond A, N=6, replay_01. During edge outages Fixed-C2 still reserves rb = 0.20 of capacity for backlog, so fresh queues wait behind a fixed quota. ShadowNet-V2.2c instead drives rb_eff toward 0 and spends the freed capacity on fresh arrivals.",
    takeawayKey:
      "SLA_v3 ends at 16.70 for V2.2c versus 34.31 for Fixed-C2 (−51.3%); versus RPQ (16.79) it is a near tie, about 0.09 pts.",
    metricKey: "34.31 → 16.70 · −51.3% vs Fixed-C2",
    honestNoteKey:
      "Honest note: the headline contrasts V2.2c with Fixed-C2; against RPQ the margin is only about 0.09 pts, so read this as outage protection, not dominance over every baseline.",
  },
  {
    id: "safe_trust_region",
    number: 2,
    mode: "replay",
    bundleId: "replay_02_condB_safe_trust_region",
    leftArm: "v22c_trust_off",
    rightArm: "v22c_cm64",
    keyMomentTick: 64,
    keyMomentFrameIndex: 2,
    spotlightZone: "brain",
    secondaryZones: ["race"],
    titleKey: "Step 2 · Safe Trust-Region Shield — the floor stops collapse",
    bodyKey:
      "Cond B, N=32, replay_02. Without the shield, trust-OFF lets rb collapse to 0 under a finite buffer and backlog explodes. With trust-ON, rb_eff is clamped inside [0.65·rb_base, min(0.45, rb_base+0.10)], so the neural offset can help but never starve the system.",
    takeawayKey:
      "SLA_v3: trust-OFF 73.72 versus trust-ON 40.15 (+33.57 pts saved), also ahead of RPQ 41.35 and Fixed-C2 41.34.",
    metricKey: "73.72 → 40.15 · +33.57 pts saved vs Trust-OFF",
    honestNoteKey:
      "Honest note: against Fixed-C2 the gain shrinks to about 1.19 pts — the large headline isolates the safety floor, not a general margin.",
  },
  {
    id: "cadence_m64",
    number: 3,
    mode: "replay",
    bundleId: "replay_03_condB_cadence_m64_vs_m1",
    leftArm: "v22c_m1",
    rightArm: "v22c_cm64",
    keyMomentTick: 192,
    keyMomentFrameIndex: 4,
    spotlightZone: "telemetry",
    secondaryZones: ["brain"],
    titleKey: "Step 3 · Two-Timescale Cadence — M=64 holds, M=1 chatters",
    bodyKey:
      "Cond B, N=32, replay_03. The 6,023-parameter actor is forwarded every macro; for M=64 the executed rb offset and node deltas are re-read only at decision macros (t%64==0) and held between, while M=1 re-reads every macro. GRU hidden state updates every macro in both arms. Frame 4 (tick 192) is the first frame where rb_eff and SLA_v3 visibly diverge.",
    takeawayKey:
      "On this bundle M=64 ends at 109.11 versus M=1 at 109.31 — a modest 0.20 pts gap. Across 440 one-shot held-out slots the cadence gain is −0.185 pts in favor of M=64.",
    metricKey: "109.11 vs 109.31 · −0.20 pts (modest)",
    honestNoteKey:
      "Honest note: do not oversell cadence — the held-out gap is small; the win is stability and cheaper inference, not a large SLA margin.",
  },
  {
    id: "zero_shot_large_n",
    number: 4,
    mode: "sandbox",
    presetId: "large_n_extrapolation",
    spotlightZone: "stage",
    secondaryZones: ["race"],
    titleKey: "Step 4 · Zero-Shot Scale-Up — trained small, runs at N=64",
    bodyKey:
      "Live sandbox, Cond B, N=64. The permutation-invariant NodeMLP was trained only at N=6 and N=32, yet it runs zero-shot here in your browser (0.117 ms (Phase-2 benchmark), measured mean 0.1173 ms at N=64 on the desktop rig).",
    takeawayKey:
      "[Paper aggregate — not a live sandbox measurement] Zero-shot scaling holds: −0.166 pts versus RPQ on the held-out large-scale evaluation (p_Holm = 8.08e-7), with live dual-race inference at 0.117 ms (Phase-2 benchmark) per tick.",
    metricKey: "−0.166 pts vs RPQ at N=64/100 · p_Holm = 8.08e-7",
    tryItKey: "Try clicking an edge node!",
    honestNoteKey:
      "Honest limits: replay_04 (Module D, four-phase shift) is a trade-off, not a win — V2.2c 58.27 vs RPQ 58.13 (+0.14), Fixed-C2 55.72 lowest. Ghent 4G unseen (Paper unseen-split aggregate): V2.2c is +2.9916 worse than Fixed-C2 on SLA. Full details: Paper & Parity.",
  },
];

export function getWalkthroughStepByNumber(stepNumber: number): WalkthroughStep | null {
  const hit = WALKTHROUGH_STEPS.find((step) => step.number === stepNumber);
  return hit ?? null;
}

export function nextWalkthroughStep(currentNumber: number): number | null {
  if (currentNumber >= 1 && currentNumber <= 3) {
    return currentNumber + 1;
  }
  return null;
}

export function prevWalkthroughStep(currentNumber: number): number | null {
  if (currentNumber >= 2 && currentNumber <= 4) {
    return currentNumber - 1;
  }
  return null;
}
