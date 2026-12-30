# Web Demo Adversarial End-to-End Truth Audit — Final Report

Agent: bf-qa-audit · Model: opencode-go/muse-ember-1.1#max · Branch v2-adapter-ai HEAD abbd1dc · Date (UTC): 2026-12-29T15:01:02Z · Wall: 153.67s · Read-only · Zero locked-test access

Independent red-team code/UI QA integrated: bf-qa-code (wall 5.841s) reproduced both suites, manually verified UI bindings beyond automated tests, identified new findings D-20..D-22, refuted 4 suspected UI bugs, and documented audit-tooling caveats (see §8).

Sources synthesized: audit_w1_semantic_contract_matrix.json (7299ebb0, 41655B), audit_e2e_truth_receipt.json and audit_sandbox_vs_v1_receipt.json (both refreshed mid-audit by the parallel bf-qa-code rerun at 14:58:44Z/14:58:49Z; final hashes 93423af8/4741efc4, all material values unchanged and re-extracted), audit scripts audit_end_to_end_truth.mjs / audit_sandbox_vs_v1_physics.py, and direct source reads of every cited TS/Python line. Dispatch claims were not trusted; disputed items were reconciled below.

## 1) Executive verdict + Overall Project Correctness Scorecard

**Verdict: FAIL.** The demo has an exact core wrapped in a non-equivalent live sandbox and partly self-contradictory UI. The frozen replay data and the TS inference engine are bit-faithful to Python. The interactive sandbox is a look-alike fluid re-implementation whose observations and physics differ materially from V1, and three headline UI gauges contradict the numbers they label. Do not cite sandbox outcomes as V1/paper evidence until D-01..D-08 are fixed.

| Dimension | Verdict | CRITICAL | MAJOR | MINOR | One-line truth |
|---|---|---|---|---|---|
| paper_v1_v2_core | PASS (reference) | 0 | 0 | 0 | Frozen Python used as ground truth; no core defect identified (locked re-validation out of scope) |
| ts_inference_engine_parity | PASS | 0 | 0 | 0 | Phase1 650576 scalars max 3.33e-16; replay live 71/71 frames max 1.11e-16 |
| exact_paper_replay_mode | PARTIAL_PASS | 0 | 3 | 2 | Recorded actions exact; ages fabricated 0, mRb hardcoded, stale Brain overlay (D-20), phantom interpolation |
| interactive_sandbox_vs_v1_physics | FAIL | 2 | 4 | 1 | Timescale + g14 critical; leakage, no spillover/gating on true-up, wrong estimators |
| ui_visual_semantic_binding | FAIL | 3 | 2 | 5 | Gate column, b_cap tank, GRU arrow contradict labels; believed view flags-only; countdown/reset/g14-slider clarity |
| **Total counted** | **FAIL** | **5** | **9** | **8** | 22 defects (register D-01..D-22); 2 headline audit findings rejected/downgraded (see §5) |

Pass-flag warning: E2E script exit 0 means only that the audit completed (suite_pass is 1:F, 2:F, 3:T, 4:F, 5:T). Sandbox check_a/b/c = true mean EXACT-feature parity, bundle self-consistency, and quota-share fidelity respectively — check_c explicitly records exact_single_step_parity_all_cases=false. None is an overall PASS.

## 2) Verdict on Backlog vs New Data AI Correctness

**Replay Mode: PASS on AI actions, FAIL on presentation.** Replay displays recorded Python actions. The live TS engine fed recorded observations reproduces rbEff/deltas/G RU state to 1.11e-16 (71 frames, 3249 scalars, gate 1e-10). Valve polarity, trust floor, deltaN/deltaB routing signs and DeltaSLA sign are correct in the data path. What is wrong is display: node ages invented as 0.0, Brain mRb stuck at 64 for the M=1 arm, gate/tank/arrow gauges lying (counted in UI dimension), interpolated phantom states between keyframes.

**Interactive Sandbox Mode: FAIL as V1-equivalent evidence; internally consistent as a toy.** The AI heads are live and correctly wired, but they observe a different world (g14, g12/g13 leakage, frozen ages, 5x cadence unit) and act through different physics (no spillover, true-up gating, fluid same-tick service). Sandbox wins therefore prove only that the TS pipeline is self-consistent.

Counterfactual evidence (E2E Suite1/2, sandbox check_c):

- **Zero-head ablation: PASS bit-exact in 4/4 configs** (N6A default, N32B default, N6A outage_burst, N32B outage; finals 0.6412/0.6137/31.8053/53.2628 identical to RPQ). By construction zero offsets = RPQ arm in SandboxEnv; this proves wiring, not head quality.
- **Sign-flip: E2E-01 MAJOR REJECTED.** The test required all four channels to move in configs where backlog is structurally zero (default faults: qBack diff exactly 0, measurable.qBack=false) while rbEff/qFresh/SLA move hugely (N6A: 0.4151 / 1231.5 / 47.08). The one all-channel config (N6A outage_burst) passes: rbEff 0.3769, qFresh 569.3, qBack 1130.0, SLA 19.50. Heads are live; the assertion was mis-designed.
- **3x trust clamp: PASS trust-ON** (0 safe-bound violations, 3 configs x 256 ticks). Trust-OFF: 512 safe-bound violations (CondB 256+256) but 0 outside [0, 0.45] — the wide clamp still holds. Trust bounds [0.65*rb_base, min(0.45, rb_base+0.10)] verified in rpq.ts:82-93 and val_selector_v22.py:336-341.
- **Valve polarity: PASS.** Controlled injection (qFresh=qBack=400/node): rb 0 -> served fresh/back 120/0; rb 0.20 -> 96/24; rb 0.35 -> 78/42. Sum always 120. No inversion.
- **Routing signs deltaN/deltaB: PASS.** weightsB uses exp(+deltaB), weightsF exp(+deltaN) (sandboxEnv.ts:947,953), matching Python. Only magnitude caveat: TS fresh age capped at 10s vs Python uncapped (D-14).
- **Cond-B b_cap overflow: engine PASS, UI FAIL.** Sandbox enforces per-node cap exactly (max queue/cap ratio 1.0 over 512 ticks, 0 violations, dropsOffline 2095, plrOn 0; CondA plrOff+plrOn = 0 every tick). The tank UI compares the all-node sum to one node cap and cries OVERFLOW (D-04). Admission priority also differs: TS fresh-first within tick (sandboxEnv.ts:925-927) vs Python per-packet emit-order (v1_unified_njit.py:595-612); part of D-07.
- **Shadow Observer causal non-cheating test: FAIL (leakage confirmed).** buildObsIntoScratch itself reads believed queues/ages only, but g12/g13 EMAs are fed by true delivery delays (sandboxEnv.ts:820-822,971,987,1030-1039). Identical-history injection: fed obs identical at injection tick, g12/g13 diverge next tick. Python derives g12/g13 from received heartbeat lag only (shadow_observer.py:111-125).
- **Exact feature match count: 14/28 EXACT_MATCH** (g0-g6, g9, g10, g11, x0, x1, x2, x9); 8 APPROXIMATE_SCALING; 6 SEMANTIC_MISMATCH; 0 INVERTED_SIGN. The identical-input probe passes 25/28 at 1e-9 only because EMA/prev/tick state was cloned into TS — natural-probe diffs govern (g14 mean 0.0738, g12 mean 0.0488; CondA rb_base active agreement 0.4).

Honest sandbox nuance: in the 512-tick default-fault sweep, cm64 beats fixed_c2 and rpq in all 8 cells, but rb_only is within 0.005 of full cm64 and node_only is within ~0.09 of rpq — gains are rb-valve dominated at default faults. And condb_buffer_stress at 1024 ticks reverses the trust story (trust-ON 161.57 vs trust-OFF 53.41, worst age 98.05s): a sandbox-physics regime with no Python counterpart evidence.

## 3) Feature-by-Feature Fidelity Table (28 features)

Python refs: shadow_observer.py unless eval_val_v2.py (eval-corrected) noted. TS ref: sandboxEnv.ts buildObs. Probe = identical-input exact probe (state cloned) + natural probe where decisive.

| Feat | Python formula (ref) | TS formula (ref) | Class | Runtime evidence | Impact |
|---|---|---|---|---|---|
| g0 mean occ | mean (qn+qb)/cap clip10 (:60-65,141) | mean occ, occ=(bqF+bqB)/bCap (:633,675) | EXACT_MATCH | diff 0.0 | none on same believed queues |
| g1 max occ | max occ (:53,142) | max occ (:624-638,676) | EXACT_MATCH | diff 0.0 | none |
| g2 std occ | pop. std occ (:66,143) | sqrt(sum sq/n) (:659-670,677) | EXACT_MATCH | diff 0.0 | none |
| g3 mean log qn | mean log1p(sh_qn/1200) (:82,144) | mean log1p(bqF/1200) (:639,678) | EXACT_MATCH | diff 0.0 | none |
| g4 mean log qb | mean log1p(sh_qb/1200) (:83,145) | mean log1p(bqB/1200) (:640,679) | EXACT_MATCH | max 1.1e-16 | none |
| g5 std log qn | sqrt(mean sq) despite var name (:101-107,146) | sqrt(varLogF/n) (:660-672,680) | EXACT_MATCH | max 3.5e-18 | none |
| g6 std log qb | as g5 for qb (:102-107,147) | sqrt(varLogB/n) (:661-672,681) | EXACT_MATCH | max 5.6e-17 | none |
| g7 growth n | mean delta sh_qn per macro=5 ticks (:84,148) | mean delta bqF per sandbox tick (:645,682) | APPROXIMATE_SCALING | probe diff 0 (prev cloned); interval 1 vs 5 ticks | growth underestimated ~5x at comparable rates (D-01) |
| g8 growth b | mean delta sh_qb per macro (:85,149) | per sandbox tick (:646,683) | APPROXIMATE_SCALING | as g7 | as g7 |
| g9 frac silent | silent iff tick-last_recv>5 ticks (:86-96,150) | silentAge>0.5s (:647-652,684) | EXACT_MATCH | diff 0.0 | threshold equiv.; generation differs (D-02 context) |
| g10 finite ind. | eval: clip(log1p(bcap)/log1p(8000),0,1) (eval_val:74-80; obs:151) | same (:685) | EXACT_MATCH | diff 0.0 (0.84579 ref case) | none for caps <=4000 |
| g11 log active N | log(max(1,active_n))/log100 (:152) | log(max(1,N))/log100 (:450,686) | EXACT_MATCH | diff 0.0 | no mask concept in TS (benign all-N) |
| g12 delay EMA | EMA0.05(mean heartbeat lag/30) (:111-125,153; eval_val:55-57) | EMA0.05(true fluid delivery delay/30) (:687,1030-1037) | SEMANTIC_MISMATCH | natural mean diff 0.0488 (py 0.0021 vs ts 0.0509) | leakage: sees true delays (D-06) |
| g13 jitter EMA | EMA0.05(abs lag diff/30) (:121-125,154) | EMA of abs true-delay diff/30 (:1033-1034) | SEMANTIC_MISMATCH | natural mean diff 0.00243 | as g12, gating differs |
| g14 telemetry | EMA0.05(missing/expected), missing iff stale>10 ticks (:126-140,155) | EMA0.05(this-tick miss fraction pLoss) (:828,841-844) | SEMANTIC_MISMATCH | natural mean diff 0.0738 max 0.1715 (py 0.0018 vs ts 0.0756) | CRITICAL D-02: rb_base activation diverges |
| g15 sink EMA | EMA(deliv delta / tick*120 nominal) (:137-140,156; eval_val:53) | EMA(deliv/(120*derating)) (:690,1038) | APPROXIMATE_SCALING | natural mean diff 0.4372; derating denom up to 1.82x | sink signal rescaled (D-14) |
| g16 max silent | max_silent_ticks/300 (:86-90,157) | maxSilent_seconds/300 (:630,691) | APPROXIMATE_SCALING | exact diff 0.1410; natural py/ts median 7.14 | 0.1x on same tick counts |
| g17 mean age b | mean log1p(headAge+silent*dt)/4, advancing (:91,158) | mean log1p(bAgeB)/4, frozen on miss (:631,654,692,833) | SEMANTIC_MISMATCH | exact max diff 0.1010; natural mean 0.0142 | stale nodes understated (D-06) |
| x0 log qn | clip10(log1p(sh_qn/1200)) (:164) | log1p(bqF/1200) (:639,700) | EXACT_MATCH | max 2.8e-17 | none |
| x1 log qb | clip10(log1p(sh_qb/1200)) (:165) | log1p(bqB/1200) (:640,701) | EXACT_MATCH | max 2.2e-16 | none; inverted by rpq in both |
| x2 occ qb-only | eval-corrected clip(sh_qb/bcap,0,2), unbounded 0 (eval_val:76-84) | same (:702) | EXACT_MATCH | diff 0.0 | exact vs eval path; raw observer differs |
| x3 delta qn | sh_qn-prev per macro (:167) | bqF-prev per tick (:703) | APPROXIMATE_SCALING | probe diff 0 (prev cloned) | 1-vs-5 tick interval (D-01) |
| x4 delta qb | sh_qb-prev per macro (:168) | per tick (:704) | APPROXIMATE_SCALING | as x3 | as x3 |
| x5 head n age | log1p(sh_head_n_age)/4 advancing (:169) | log1p(bAgeF)/4 frozen (:705,833) | SEMANTIC_MISMATCH | natural mean diff 0.0291 | stale age understated |
| x6 head b age | log1p(sh_head_b_age)/4 advancing (:170) | log1p(bAgeB)/4 frozen (:706,833) | SEMANTIC_MISMATCH | exact diff ~0 (state cloned); natural diverges | as x5; feeds g17 |
| x7 silent norm | (tick-last_recv)/300 ticks (:171) | silentAge_seconds/300 (:707) | APPROXIMATE_SCALING | exact diff 0.1410 | 0.1x on same counts |
| x8 qn per tick | sh_qn/max(1,tick), tick=kernel=5*macro (:172; eval_val:52) | bqF/max(1,tickNow+1) sandbox ticks (:697,708) | APPROXIMATE_SCALING | probe diff 0 at tick 1; ~5x later | runtime-scale feature inflated (D-01) |
| x9 occ zscore | clip10((occ-mean)/(std+1e-4)), unbounded 0 (:166,173; eval_val:77) | same (:709-712) | EXACT_MATCH | diff 0.0 | none |

rpq_base itself: EXACT_MATCH (rb_base.py:39-56 vs rpq.ts:44-80; identical-obs diff 0.0). No feature is INVERTED_SIGN. In-situ divergence comes from state generation (g12-g17, growth/x8 intervals), not slot order: qFresh/qBack order is correct everywhere.

## 4) Full Scenario Truth Table

### 4a) Replays: 4 bundles x 14 arms (final SLA = summary = final frame, drift <=4.8e-07)

| Bundle |/meta | Arms and final SLA |
|---|---|---|
| replay_01 outage_rescue | N6 CondA bCap0, 24 fr (21 live) | fixed 34.3124 · rpq 16.7863 · cm64 16.6969 |
| replay_02 trust_region | N32 CondB bCap2000, 24 fr (21 live) | fixed 41.3351 · rpq 41.3523 · cm64 40.1476 · trust_off 73.7197 |
| replay_03 cadence | N32 CondB bCap2000, 24 fr (21 live) | fixed 110.0647 · rpq 110.8504 · cm64 109.1061 · m1 109.3103 |
| replay_04 moduleD | N6 CondA bCap300, 12 fr (8 live) | fixed 55.7163 (lowest) · rpq 58.1310 · cm64 58.2673 (+0.1363 vs rpq, honest trade-off) |

Live parity: 71/71 decision frames, 3249 scalars, max diff 1.11e-16, pass. Manifest sha/bytes all match; TS validators pass; pillar drift max 1.0e-06. Interpolation (7686 samples, 18 combos): 0 NaN/negative/rb-range/trust/pillar violations, but ages all zero (D-10), fractional tick/envTick (D-15), and cumSla decreases wherever recorded endpoint snapshots decrease (D-16 — bundles drop, e.g. replay_01 fixed 50.214->21.686 frames 3->4; interpolation is faithful, naming is the issue). Key moments: all 12 checked ticks exist as exact frames.

### 4b) Walkthrough steps (measured facts)

| Step | Verdict | Measured facts |
|---|---|---|
| 1 outage_rescue (replay_01 f1 t2) | PASS | outage count 1; fixed rbEff 0.2 vs cm64/rpq 0; cumSla 0 for all at frame; finals 34.312/16.697/16.786; -51.3% claim exact; honest RPQ-tie note present |
| 2 safe_trust_region (replay_02 f2 t64) | PASS | outage count 8; trust_off rbEff 0 vs cm64 0.0975 = trustLow, band [0.0975,0.25]; finals 73.720/40.148/41.352/41.335; +33.57 saved exact |
| 3 cadence_m64 (replay_03 f2 t64) | PARTIAL (D-11) | tick64: m1 rbEff = cm64 rbEff = 0.0975, cumSla 0 both — zero visible divergence at advertised moment; finals 109.106 vs 109.310 correct; consulted-once text false in Python and TS |
| 4 zero_shot_large_n (sandbox large_n) | PARTIAL (D-19) | preset N64 CondB rpq-vs-cm64 correct; replay_04 arithmetic 55.716/58.131/58.267 (+0.136) and fixed-lowest correct with honest note; Ghent +2.9916 / -0.166 p_Holm / 0.117ms claims unverifiable from bundles |

### 4c) Sandbox presets at 192 and 1024 ticks (delta = Right-Left; negative = Right wins)

| Preset | Ticks | Left | Right | Delta | Reading |
|---|---|---|---|---|---|
| outage_rescue (fixed vs cm64, N6A) | 192 | 80.2303 | 50.1871 | -30.0432 | cm64 wins |
| outage_rescue | 1024 | 187.9654 | 50.1731 | -137.7923 | cm64 wins big (undel 50 both; fresh pillar drives gap) |
| condb_buffer_stress (trustOFF vs trustON cm64, N32B) | 192 | 57.3982 | 51.0452 | -6.3531 | trust-ON wins short |
| condb_buffer_stress | 1024 | 53.4066 | 161.5749 | +108.1683 | trust-ON LOSES badly long in sandbox (fresh 151.87, worst age 98.05s) |
| cadence_m64_vs_m1 (N32B) | 192 | m1 0.2103 | cm64 0.2106 | +0.0003 | tie (sandbox cadence unit wrong, D-01) |
| cadence_m64_vs_m1 | 1024 | m1 0.2300 | cm64 0.2343 | +0.0043 | tie |
| large_n_extrapolation (rpq vs cm64, N64B) | 192 | 0.5894 | 0.2591 | -0.3303 | cm64 wins |
| large_n_extrapolation | 1024 | 0.7448 | 0.2617 | -0.4831 | cm64 wins |

All preset runs: internal invariants pass (0 NaN/neg/range/trust/pillar violations, exogenous max stream diff 0). That pass is sandbox-internal only.

### 4d) N sweep 512 ticks: N=6,16,32,64 x Cond A/B x 7 arms (56 rows, all internal-pass, 0 violations)

cm64 - fixed (all cells cm64 wins): N6A -40.35, N6B -38.60, N16A -38.36, N16B -38.27, N32A -35.08, N32B -35.01, N64A -35.99, N64B -35.88.
cm64 - rpq (all cells cm64 wins): N6A -1.59, N6B -1.49, N16A -0.98, N16B -0.90, N32A -0.49, N32B -0.43, N64A -0.64, N64B -0.53.
Losses/nuances inside the sweep: v22c_m1 edges cm64 in every CondA cell (by 0.001-0.025); v22c_trust_off is best in every CondB cell (0.127-0.160 vs cm64 0.226-0.264) under sandbox physics; rb_only within 0.005 of cm64 everywhere; node_only within ~0.09 of rpq. Fixed_c2 is worst in all 8 cells. Read: rb valve carries the sandbox gains; node deltas are near-neutral at default faults.

### 4e) Fault injection and causal leak

Valve polarity PASS (120/0, 96/24, 78/42). Backlog-burst isolation PASS (freshArrival delta 0 max/total; qBack final +1584.79 burst vs base). Single-node outage PASS x2 (0 cap/mask/count/believed-mismatch; believed down tick 0). Derating 0.55 PASS (delivered ratio 0.550003, expected 0.55). Finite buffer: CondA plr 0.0 every tick PASS; CondB max per-node ratio 1.0, dropsOffline 2095, plrOn 0 PASS. Shadow causal: FAIL — identical fed obs at injection, g12 divergence next tick via true-delay EMA (D-06); g14 tail mean 0.2086 at noise 0.2 confirms instantaneous-miss semantics (D-02).

## 5) Complete Defect Register

CRITICAL (5):

- **D-01 Timescale conflation** [W1-01=E2E-02=A-06] sandboxEnv.ts:697,800,876-886 (tickNow per sandbox tick, mRb per tick) vs unified_batch.py:56 k_macro=5 and val_selector_v22.py:350 (64 macros = 320 env ticks). Probe: 130 steps/130 forwards/h changed 129. Impact: cadence, GRU rate, growth/x8 all on wrong clock in sandbox.
- **D-02 g14 semantics** [W1-02=A-03] sandboxEnv.ts:828,841-844 vs shadow_observer.py:133-136. Natural mean diff 0.0738; CondA rb_base active agreement 0.4. Impact: rb activation/clamp behaviour differs.
- **D-03 Gate column scaling** [W1-05] ArbitrationStage.tsx:427-430 rbVis=rbEff/0.45 vs labels :714-727 absolute %. At 0.20: column 55.6/44.4 vs labels 80/20.
- **D-04 b_cap tank** [W1-06] ArbitrationStage.tsx:150-156,547-551 sum-all-nodes vs per-node cap; Python per-edge v1_unified_njit.py:595. False OVERFLOW essentially always at N>1 CondB.
- **D-05 GRU arrow** [W1-04] BrainInspector.tsx:47 rbBase+deltaRbRaw where deltaRbRaw=clip(rbBase+mu)-0.20 (shadowNetV2.ts:528). Double-counts rbBase; can point opposite mu; sandbox source switches (useSimulationController.ts:900-904).

MAJOR (8):

- **D-06 Leakage + frozen ages** [W1-03=A-04=A-05] sandboxEnv.ts:820-822,833-834,971,1030-1039 vs shadow_observer.py:91,111-125,169-170. g12 natural mean diff 0.0488.
- **D-07 Service physics** [W1-07=C-01=C-05] sandboxEnv.ts:958-962 disjoint quotas, :925-927 fresh-first, :999-1002 routine drains, no TTL/northbound (grep ttl = 0 hits); Python spillover v1_unified_njit.py:971,1196, delays unified_batch.py:24-32, TTL :285-309 (ttl_s=0 frozen = latent). Kernel S2: py spill 31 vs TS 78-only; S3: py 120 vs TS 30.
- **D-08 True-up gating** [C-04] sandboxEnv.ts:945,951 vs Python believed-up gating; S6 TS serves believed-down node (6.712) Python excludes (0).
- **D-09 Believed view** [W1-08] ArbitrationStage.tsx:810 only flag switches; bars/ages/deltas true (:885-886,905-906,916-919).
- **D-10 Replay ages 0.0** [W1-09a=E2E-04] useSimulationController.ts:443-444; 7686 samples all zero.
- **D-11 Consulted-once/HOLD claim** [W1-10=E2E-07] walkthroughSteps.ts:99, BrainInspector.tsx:386 vs forward-every-call val_selector_v22.py:328, shadowNetV2.ts:504. Step3 tick64 divergence zero.
- **D-12 Replay mRb hardcode** [W1-11=E2E-05] useSimulationController.ts:516-519; observed mRb=64 for v22c_m1 right arm.
- **D-13 Probe divergence** [W1-09b] useSimulationController.ts:767-790 post-tick probe, :873-904 diagnostic source-switching. Statically confirmed here; not executed by E2E.
- **D-20 Replay Brain overlay stale prior-live** [QA-CODE-UI-8, integrated] useSimulationController.ts:536-579 uses priorLive brainRbEff/wasClamped/mu/deltaRbRaw away from live keyframes while stage/scoreboard use interpolated rbEff and [trustLow,trustHigh]; BrainInspector.tsx:47-56,126-143,212-214 can show stale thumb/CLAMPED/arrow contradictory to the interpolated band at the same cursor (sandbox path guarded at controller:894-904).

MINOR (6):

- **D-14 Scaling cluster** [W1-12=A-07=C-02] sandboxEnv.ts:691,707 (g16/x7 0.1x), :1038 (g15 derated denom), :952 (fresh cap 10s).
- **D-15 Interpolation phantoms** [W1-13=E2E-06] useSimulationController.ts:499-503,578-579,1009-1012; TelemetryStrip.tsx:63-66; frame-weighted meanRb drift up to -0.0236. Disclosed in code doc, still phantom states.
- **D-16 cum naming** [E2E-03 downgraded] replayTypes.ts:94,381-386 (sum-only validation); unified_batch.py:447-449 snapshot semantics; bundle endpoints drop (replay_01 fixed 11/23 intervals). Not an interpolation bug.
- **D-17 CondA caption** [W1-12] BrainInspector.tsx:58-63 vs replay_04 CondA bCap=300 finite trust [0,0.1] at rbBase 0.
- **D-18 UI polish** [W1-12/13] PolicyRacePanel.tsx:94 always-emerald right card; ArbitrationStage.tsx:290,334-335 smoothed-column lag. (W1 stale-trust-label sub-claim rejected: memo at useSimulationController.ts:1425-1441 updates labels.)
- **D-19 External claims** [E2E-08] walkthroughSteps.ts:101,115,117-121: 440-slot, Ghent, timing figures unverifiable from bundles by design.
- **D-21 Decision countdown off-by-one** [QA-CODE-UI-5, integrated] shadowNetV2.ts:577 returns 64 at decision tick while replay prior-live controller:578-579 yields 0; BrainInspector.tsx:405-407 uses one label for both conventions.
- **D-22 Reset/g14-slider clarity** [QA-CODE-UI-14/15, integrated] useSimulationController.ts:1443-1514,1848-1875 rebuilds runner on trust/knockout/rho/g14/N/cond but applies derating/outage/burst live with no UI hint; PolicyRacePanel.tsx:362-377 slider sets miss probability pLoss while Brain g14 bar shows EMA and differs in semantics across replay/sandbox (folds D-02).

Rejected/downgraded audit findings (not counted): E2E-01 sign-flip MAJOR (test-design artifact, §2); E2E-03 monotonicity MAJOR downgraded to D-16 (snapshot semantics, endpoints in bundle data); E2E 2f g14 pass-flag (inverted tooling semantics, data accepted); E2E static-null/input-hash artifacts (repoRoot mis-join at audit script :58-60 joined at :1756-1759/:88-89 — runtime imports via ../src at :1789 unaffected; all lines re-read directly here); sandbox exact-probe 25/28 (state-cloned probe design, natural probe governs).

Verified-true claims (condensed; full list in receipt): TS parity 3.33e-16 (Phase1) and 1.11e-16 (replay live); rb_base identical-obs diff 0.0; trust bounds/reprojection exact; zero sign inversions in routing/valve/DeltaSLA; all bundle hashes/pillar sums/finals re-derive (drift <=1e-6, Val-160 crosscheck 0.0); 14/28 features exact; sandbox internal invariants 0 violations across presets+sweep; fault-injection suite passes except causal-leak semantics; trust clamp causal (3x/zero-head/sign-flip on outage config); Steps 1/2/4 numbers and EN/VI terminology correct; subpath serving correct.

## 6) Overall Project Correctness Assessment

- **Research/Paper V2 Core (Python):** trustworthy as implemented reference. Nothing in three audits indicts the Python formulas; they are the yardstick TS matches exactly where it implements them.
- **Pure-JS/TS Engine Parity:** excellent. shadowNetV2.ts + rpq.ts are bit-faithful (3.33e-16). Anyone claiming engine parity bugs has not looked at Phase1/replay-live receipts.
- **Web Replay Mode:** data-faithful, presentation-flawed. Finals, trust story, cadence finals and honest replay_04 loss are correct; ages/mRb/gauges/interpolation mislead in-between.
- **Interactive Sandbox Mode:** not V1. It is a playable fluid approximation with a live, correctly-signed AI whose inputs and physics differ from the paper system. Its wins (incl. large-N and outage presets) must not be quoted as paper results; its long-horizon CondB trust reversal shows why.

Does the web demo look like the paper? In Replay mode, yes — pixel-for-pixel numbers are the paper runs, wrapped in gauges that sometimes lie. In Sandbox mode, it looks like the paper but simulates a neighbouring system: right shapes, wrong clock, wrong telemetry loss signal, wrong service physics.

Prioritized fixes (only because CRITICAL/MAJOR exist):

1. Fix sandbox clock: step engine/env in 5-tick macros (or expose env-tick cadence honestly); rescale growth/x8/g16/x7 to kernel ticks. (D-01, D-14)
2. Implement Python g14 (stale>10 shadow proxy with delayed/lossy reports) and heartbeat-lag g12/g13; advance believed ages with now-headGen; remove true-delay EMAs from fed obs. (D-02, D-06)
3. Fix three gauges: gate column = absolute rbEff, tank = per-node max ratio, arrow end = rbBase+mu clipped (label mu, not deltaRbRaw). (D-03, D-04, D-05)
4. Bring service physics to parity or rename sandbox claims: quota spillover both directions, believed-up gating, northbound delay/busy, episode drains, exact P95; add TTL or document ttl_s=0 scope. (D-07, D-08)
5. UI honesty: believed view draws believed queues/ages; replay ages omitted (—) instead of 0.0; mRb from right arm; delete consulted-once/0us claims (say offset held, forward every macro); single engine for Brain diagnostics (drop post-tick probe or step it pre-tick on same obs). (D-09..D-13)
6. Label snapshot pillars as instantaneous/windowed SLA (rename cum to sla), fix CondA caption for finite caps, mark external figures as paper aggregates not live measurements; use interpolated rbEff/band or replay-consistent brain overlay; unify decision countdown; document reset vs live controls and g14 slider meaning. (D-15..D-22)

## 7) Independent bf-qa-code Red-Team Verification (integrated)

`bf-qa-code` (opencode-go/muse-ember-1.1#max, wall 5.841s, verdict PASS for QA integrity only) independently re-ran both adversarial suites with identical results: E2E suite_pass {1:F,2:F,3:T,4:F,5:T}, findings count unchanged (1 CRITICAL, 5 MAJOR, 2 MINOR E2E tags), Python summary unchanged (25/28 exact-probe, growth median ratio 1.039, silent ratio 7.143), both exit 0, receipts refreshed only in wall/date/hashes (`93423af8…`, `4741efc4…`). Manual UI inspection independently:

- **Confirmed**: nozzle rb/0.45 vs absolute-% labels (MAJOR); b_cap sum-vs-per-node tank (MAJOR; measured replay_02 total up to 5464 vs per-node max 2050, 17/24 frames false overflow); replay stale Brain overlay vs interpolated band (D-20 MAJOR); believed view flags-only (MAJOR); replay ages 0 vs nonzero aggregate age (MAJOR); mRb hardcoded 64 for v22c_m1 (MAJOR); Step-3 consulted-once claim + zero divergence at tick 64 (MAJOR); g14 slider/EMA conflation (D-02); plus minor ticksUntilNextRbDecision inconsistency (D-21), index-based telemetry spacing, reset-vs-live control clarity (D-22).
- **Refuted**: swapped Fresh/Backlog colors/labels anywhere in stage/legend/bars/pillars/EN-VI; inverted main progress bars/arrows; stale closure during rapid mode switch (modeRef/refs/token guards verified); replay_04 framing inaccuracy (fixed 55.7163 lowest, cm64−rpq +0.1363, honest copy).
- **Audit-tooling caveats confirmed**: E2E-01 sign-flip MAJOR is a test artifact (default configs have structurally zero backlog; outage_burst passes all four channels); E2E-03 monotonicity downgraded (snapshot pillars legitimately drop); E2E static source path mis-join returns missing hashes/null regex evidence (runtime imports unaffected; explains missing E2E g14/g12 findings); E2E 2f g14 pass flag inverted; frozen-age example vacuous; Python audit emits NumPy DeprecationWarning at line 1237.
- **Immutability**: git diff/cached empty, HEAD unchanged abbd1dc, 11/11 V1 SHA match, tags intact, only allowed audit artifacts, no locked-test access, temp cleanup clean.

## 8) Verification / immutability statement

- git diff --name-only == empty (measured at audit start/end on v2-adapter-ai @ abbd1dc); tracked tree untouched by this audit.
- V1 freeze 11/11 recomputed by this agent from v2/v1_freeze_guard.json vs models/*.json: matched 11, mismatches [].
- Only allowed audit artifacts created by upstream agents (web_demo/reports/audit_*.json, web_demo/tests/audit_*.*); this agent created no files (receipt/report returned to primary for persistence).
- No locked-test access: no test/crossnode/ghent_unseen/iot_sensor_test/test_N32/N64/N100 data, no v2/tests paths opened. Python audit guard_path() refuses such tokens (audit_sandbox_vs_v1_physics.py:80-95,107).
- Temp cleanup OK: web_demo/.parity_build absent (Test-Path False); Wave-3 receipts record parity_build_removed/temp_cleanup_ok true.
- Wall time 153.67s (2026-12-29T14:58:28.392Z -> 15:01:02.063Z, first-to-last evidence timestamp).

Honesty lists — Verified: parity numbers, bundle re-derivation, 11/11 freeze, git-diff empty, all D-line references spot-read, counterfactual/sweep/preset values re-extracted from refreshed receipts. Unverified: Ghent/large-N/440-slot aggregates, timing claims, canvas runtime behaviour, Python counterpart of sandbox CondB long-horizon trust reversal. Not-done: fixes, locked evaluation (prohibited), browser visual QA. bf-qa-code verdict was integrated by primary after parallel synthesis (?7).

BF-QA-AUDIT (content verdict): FAIL - final integrated count 5 CRITICAL, 9 MAJOR, 8 MINOR (D-01..D-22); bf-qa-code verdict integrated by primary (see section 7).


---
Primary integration note: bf-qa-audit final receipt/report persisted verbatim from read-only output, with bf-qa-code verdict embedded and D-20..D-22 integrated by primary. Counted defects: 5 CRITICAL, 9 MAJOR, 8 MINOR (D-01..D-22). Product verdict remains FAIL.
