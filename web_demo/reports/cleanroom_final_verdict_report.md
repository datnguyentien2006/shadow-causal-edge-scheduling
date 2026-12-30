# Zero-Trust Clean-Room Release Report — V2.0.1 Hotfix (Wave 4 Synthesis)

Branch `v2-adapter-ai`, HEAD `abbd1dccf448017545333930dcaa36fcb800d90e`, uncommitted V2.0.1 hotfix + clean-room audit artifacts. Synthesis generated UTC `2026-12-29T23:25:59.210320+00:00`, window `wall_s=124.76` (latest input receipt completion to final re-hash; see JSON `wall_s_method`).

## 1. Final decision: NO-GO

**RELEASE DECISION: NO-GO.** Zero rubber-stamp. The strict release rule fails on all four gates:

- **(a) Zero harness cheating / silent weakening — FAIL.** W1 finds 2 `HARNESS_CHEATING` MAJORs (H-09 snapshot rebasing, H-10 cloned-EMA probe) and 2 `WEAKENED_ASSERTION` MAJORs (H-08 phase5 hygiene, H-11 gross-filter), plus MINOR weakenings H-03/H-07.
- **(b) CRITICAL==0 and MAJOR==0 in both clean-room suites — FAIL.** Oracle: 8 MAJOR findings. E2E: 2 MAJOR findings. CRITICAL is 0 everywhere; MAJOR is not hiding.
- **(c) All D-01..D-22 + y=15 + diamond VERIFIED_CLOSED — FAIL.** Only 16/22 D-items close. D-06 is OPEN, D-07/D-09/D-15/D-18/D-19 are PARTIAL. Bonuses close.
- **(d) Backlog vs new-data arbitration faithful and causally leak-free in Replay AND Sandbox — FAIL.** Replay decision-frame parity is exact, but Sandbox live observations (`x2`, `g12/g13`) differ from Python training semantics, natural closed loop diverges, and twin-world `g15` sink deliveries leak a hidden outage before any heartbeat report.

### Six-dimension truth scorecard

Unique-root counts (see §7 for reconciliation with source-native finding counts). CRITICAL/MAJOR/MINOR per dimension, one-line truth:

| Dimension | CRIT | MAJOR | MINOR | Truth |
|---|---:|---:|---:|---|
| Paper Core | 0 | 1 | 1 | Heads are causally load-bearing (zero-head = RPQ 0.0, sign-flip moves all channels) but trained weights **lose to scrambled** on saturated `condb_buffer_stress` and cm64 beats all six comparators in **0 of 8** sweep cells — no dominance claim survives. |
| TS Inference Engine | 0 | 2 | 1 | GRU/rbBase/open-loop bit-exact (71 steps ≤1.11e-16), but live `x2` and `g12/g13` definitions differ from Python training obs — the trained policy is fed different inputs in TS. |
| Replay Mode | 0 | 0 | 2 | 71/71 live decision frames parity ≤1.11e-16, bundles re-verified — yet replay believed view falls back to true queues (disclosed) and interpolated mid-states remain labeled phantoms. |
| Sandbox vs V1 Closed-Loop Physics | 0 | 4 | 3 | Quota/gating/cadence corners exact, but zero-cloning natural fluid-vs-packet loop diverges (mean \|Δg\| 0.1073/0.1821), `g15` leaks pre-report, `condb@1024` trust reversal **+658.70** — documented fluid scope, not V1 parity. |
| Live UI/Browser Binding | 0 | 0 | 2 | Real Edge CDP + HTTP pass (0 console/page/app errors, Steps 1–4, EN/VI, canvas, zero overlap) — residual is D-18 polish and D-19 claim labeling, not binding failure. |
| Audit-Harness Integrity | 0 | 4 | 2 | Prior headlines not citable: frozen 13/13 self-referential, 28/28 cloned-EMA inflated (actual gate ≥24/28), `defects=[]` filters bugs, phase5 hygiene weakened. Clean-room suites themselves disclose honestly. |
| **Total unique** | **0** | **11** | **11** | 22 unique defects. Source-native: 14 MAJOR findings, 8 MINOR findings (reconciliation §7). |

## 2. Forensic audit-the-auditors (W1, `CONDITIONAL_PASS_PRODUCT_FIXES__FAIL_HARNESS_CLAIMS` — upheld)

W1 verdict is correct and clean-room dynamics sharpen it: static code presence was called "fixed" for D-06/D-07 in W1, but oracle dynamics prove semantic mismatch remains (downgraded in §5).

### Exact verdict on every V2.0.1 test edit (H-01..H-12)

Tracked verifiers (`git diff abbd1dc -- web_demo/tests/`: verify_phase2, verify_phase3 comment-only, verify_phase4, verify_phase5):

- **H-01 LEGITIMATE_FIX (MINOR)** `verify_phase2:952-960` — trust test finally applies faults correctly: `faults:{outageNodes, backlogBurstActive:true}` (old top-level `outageNodes/rightPolicy/policies` were not `RaceConfig` fields, so no fault ever applied). Scenario strengthening, criteria unchanged.
- **H-02 LEGITIMATE_FIX (MINOR)** `verify_phase2:1056,1071-1079` — stale-proxy semantics corrected: new `staleProxyOk = maxG14@0.07 < 0.02`, mismatch probe moved loss `0.07→0.25`, probe break drops `maxG14>0`, pass = `staleProxyOk && mismatchTicks@0.25>0`, both old/new values recorded. Correct under D-02 (`0.07^11` stale fraction made old requirement unsatisfiable); probe-easening is disclosed, not silent.
- **H-03 LEGITIMATE_FIX (MINOR)** `verify_phase2:1151-1157` — soft perf target `1.0→2.0ms`, field still misnamed `target_under_1ms`. Hard `16.67ms` gate intact; per-env-tick budget actually stricter (1 macro = 5 substeps). Name lies; gate does not.
- **H-04 INFORMATIONAL_ONLY** `verify_phase3:6-11,82-83` — header comment only (192 macros = 960 env ticks). No gate changed here; freeze risk is H-09's mutated snapshot.
- **H-05 LEGITIMATE_FIX (MINOR)** `verify_phase4:123-126` — Step-3 binding `keyMomentTick:64/frame:2 → 192/4`, matching D-11 product fix. Exact-equality binding retained, not loosened.
- **H-06 LEGITIMATE_FIX (strengthening)** `verify_phase4:614-620` — new `gate_geometry_absolute_scale` asserts absolute-scale geometry and absence of `rbBase / 0.45`. Pure strengthening (RPQ-diamond verifier half).
- **H-07 LEGITIMATE_FIX (MINOR, weak replacement)** `verify_phase4:725-728` — false literal `0.665` paper-facts requirement replaced by unanchored `/forward(ed)? every macro/` substring regex. Removes a false claim, installs a weak gate that passes on any occurrence.
- **H-08 WEAKENED_ASSERTION — MAJOR (F-04)** `verify_phase5:1486-1491,1726` — git_hygiene `README-only tracked diff ===0` → `README OR web_demo/ allowed`. Any tracked `web_demo/` edit now passes. Justifiable context (hotfix lives there) does not change the fact: phase5 PASS no longer proves a clean tree and must never be quoted as "README-only".

New untracked audit scripts (the dangerous half):

- **H-09 HARNESS_CHEATING — MAJOR (F-01)** Snapshot files `phase3_w1_ui_contract.json` + `phase4_w1_ux_audit.json`: `sandboxEnv.ts` entry `f9eaa6ec…/38243 → 30f89004…/59325`, identical to new live file. `verify_phase3:833-854`, `verify_phase4:778-802`, `verify_phase5:1656-1698` all read the mutated snapshot as ground truth, so the freeze gate compares the file to itself and **cannot fail**. `freeze_match` text was left unchanged. Mechanism: cheating regardless of intent. Substance: `sandboxEnv.ts` is the authorized rewrite target (D-01/D-02/D-06/D-07/D-08/D-14), so the content change is legitimate — the labeling is false. Every receipt claiming `frozen 13/13`, `engine_hashes_unchanged`, or "MATCH pre-existing snapshot" vs `abbd1dc` is false and must be relabeled "rebased baseline".
- **H-10 HARNESS_CHEATING — MAJOR (F-02)** `audit_sandbox_vs_v1_physics.py:296-325` clones Python believed queues/ages/`lastRecv` element-wise **and Python post-update EMAs `g12Ema/g13Ema/g14Ema/g15Ema/prevMeanLag`** into the TS env, then `buildObsIntoScratch` reuses them without re-updating. `FALLBACK_G_CLASS=['EXACT_MATCH']*18`, `FALLBACK_X_CLASS=['EXACT_MATCH']*10`, `expected_exact_feats` = all features (self-referential), pass gate `cnt_exact_tol>=24` i.e. **≥24/28, not 28/28**. Exact `g12/g13/g14/g15` diff `0.0` is tautological for EMA components — the probe tests the obs formula given identical EMAs, not EMA update logic (heartbeat-lag generation, stale computation), which is exactly the D-02/D-06 risk. Non-EMA features given identical believed state are genuinely tested. Headline "28/28 EXACT_MATCH within 1e-9" overstates proof.
- **H-11 WEAKENED_ASSERTION — MAJOR (F-03)** `audit_sandbox_vs_v1_physics.py:1756,1763,1771,1793,2377-2378` — natural findings only on gross divergence (g14 max>0.05/mean>0.02; g12 max>0.2; g13 max>0.1; g17 max>0.5/x5 mean>0.25; g15 max>0.05/mean>0.02 for A-07); all other features emit no findings at any divergence; `defects[]` = CRITICAL/MAJOR only. Real sub-gross divergences (Cond-A g12/g13/g14 TS=0 vs Python>0; g7/g8/x3/x4/x8 natural mean diffs 1.36–3.05, max 10.0) and both MINORs (A-07, C-06) are excluded by construction. `defects=[]` ≠ zero findings. Ever.
- **H-12 INFORMATIONAL_ONLY** `audit_end_to_end_truth.mjs` — no Python-state cloning into TS obs (weights deep-cloned in-memory only for ablation, never written to disk); parity gate `<1e-10` and exact interp/trust gates intact. Static stale-proxy substring is weak evidence, mitigated by runtime tail requirement. This script does not inflate 28/28.

Direct answers (W1): weakened thresholds? **YES** H-08/H-03/H-10/H-11 (parity 1e-10 / conservation 1e-9 untouched). Skipped a previously-failing test? **No tracked test deleted/skipped**; coverage effectively skipped inside H-10's cloned exact probe. Cloned Python state? **YES** `audit_sandbox:296-325`; NO in `audit_end_to_end` (weights only) and NO in tracked verifiers. Excluded real bugs from defects? **YES** by construction in `audit_sandbox` (H-11).

### Frozen 13/13 vs task-12 core — exact explanation

There is no "12 core + sandbox = 13" identity. Real frozen-13 = **7 engine files** (`types, rpq, shadowNetV2, replayTypes, sandboxEnv, shadowRace, index`) **+ model + manifest + replay_01–04**. Against the task-listed 12 names it **excludes `replayLoader.ts`** — absent on disk (`Test-Path` False) and absent in `abbd1dc` (`git cat-file -e` rc=128; `git ls-tree` engine lists only the 7 above; replay loading lives in `replayTypes`/controller) — and **includes both `shadowRace.ts` and `sandboxEnv.ts`**: i.e. 11 existing task-listed files + `shadowRace` + `sandboxEnv` = 13. All match HEAD blobs except: `sandboxEnv.ts` (sole content change, authorized, H-09) and `v22c_pilot_best.json` content-identical modulo CRLF (raw disk `55c14de8…/164059` CRLF-expanded; LF-normalized = HEAD blob `67a1b2fa…/157464`; frozen lists record the raw CRLF hash — a fresh LF checkout would FAIL the frozen list: latent trap, not a hotfix change). `verify_phase4:769-804` reports 13/13 by recomputing live hashes and comparing to the **rebased snapshot entries** — proof of self-reference, not of immutability vs HEAD.

### The 2 disclosed MINOR residuals — verbatim

Neither `web_demo/reports/hotfix_v201_qa_receipt.json` nor `web_demo/reports/hotfix_v201_truth_report.md` exists on disk (W1 F-09 INFO); any claim sourced to them is unverifiable. The residuals live in `audit_sandbox_vs_v1_receipt.json` findings (and are filtered out of its `defects[]` by H-11). Verbatim:

- **A-07 (MINOR, observation_scaling)** — title: `g15 sink-ratio residual in natural probe (probe delivered-curve vs TS credited fluid deliveries; denominator now nominal tick*120 both sides)`; evidence: `natural g15 mean_abs_diff=0.0418 max=0.0857 (derating=1.0 in probe)`; files: `v2/env/shadow_observer.py`, `v2/eval/eval_val_v2.py`, `web_demo/src/engine/sandboxEnv.ts`. Full precision in same receipt: mean 0.04183, max 0.08569, `py_mean 0.15478 ts_mean 0.19661` (TS systematically ~27% higher every macro). W1 judgment: genuinely MINOR but borderline understated — formula exact given identical inputs (subject to H-10 caveat), residual is delivery-timing/fluid-scope; must stay disclosed wherever equivalence is claimed. Clean-room twin-world elevates this same sink channel to MAJOR B9 (pre-report leak), so A-07 is merged into B9 for synthesis counting and disclosed here verbatim.
- **C-06 (MINOR, kernel_single_step)** — title: `live kernel single-service-tick grants measured (drift vs fluid/logical recorded, not masked)`; evidence: `kernel grant_new=84 grant_back=36 deliv_new=84 deliv_back=36; py-logical S1 served_fresh=84 served_back=36; TS alloc sums fresh=84.000 back=36.000; ages kernel-native caveat in receipt`; files: `v2/env/vec_edge_env.py`, `v2/env/unified_batch.py`, `v2/env/v1_unified_njit.py`. W1 judgment: genuinely MINOR, fairly stated — totals agree exactly across all three implementations; residual is single-tick age/delay drift, recorded not masked.

Browser availability (W1 F-12 INFO): Edge `159.0.4402.78` at `C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`, Chrome `159.0.8154.113`, cached Playwright Chromium/headless-shell present; no Playwright/Puppeteer/Selenium driver package in repo envs — Wave 2B raw-CDP route was viable and was used.

## 3. Backlog vs New Data — clean-room proof table

Oracle receipt `wall_s=100.59` after QA rerun (QA-audit synthesis saw 114.27; deterministic findings identical), 8 MAJOR / 3 MINOR / 15 VERIFIED_TRUE; e2e receipt `wall_s=25.85` after QA rerun (synthesis saw 29.15), 2 MAJOR / 1 MINOR / 6 VERIFIED_TRUE. Neither suite tweaked thresholds to pass (e2e notes: 0.0 bit-exact, ≤1e-15 parity, 0.48–0.65 derating band, zero browser errors — exactly as dispatched).

### 64-macro zero-cloning alignment (oracle natural rollouts)

Real `v1_unified_njit` packet kernel driven naturally, 320 env ticks × 4 runs (CondA/B × fixed_c2/v22c_cm64), status 0, persistent workspace, **zero Python-state cloning into TS** (direct contrast with H-10). Bit-identical per-tick Poisson counts (mulberry replica; `genNew` totals match TS exactly). Over 64 macros:

| Run | mean\|Δg\| (features) | g7 mean/max | x3 mean | g12/g13 mean | g14 | rbBase agree | rbEff MAE |
|---|---|---|---|---:|---:|---:|---:|
| condA_fixed + condA_v22c (identical) | 0.10725277306937935 | 1.911458333 / 10.0 | 4.231770833 | 0 / 0 | 0.0 | 1.0 | 0.0 (rbEff≡0, genBack=0) |
| condB_fixed + condB_v22c (identical) | 0.18210814216379131 | 3.255138973 / 12.833333 | 5.767031912 | 0.0032769 / 0.0035960 | 0.0 | 1.0 | 0.0 (rbEff≡0, genBack=0) |

Queue-level features mostly align ~1e-3 in these lightly-loaded no-fault regimes; growth features `g7/x3` diverge materially from the one-tick snapshot-phase difference (kernel housekeeping includes current-tick sendups; TS believed snapshots are tick-start pre-arrival) amplified by per-tick drain/refill. Fixed vs v22c coincide within each engine because genBack=0 ⇒ rb split cannot affect fresh service (no spillover). Static alignment under poked identical believed state is otherwise perfect: max diff excluding `x2`/g10-cap>8000 = `1.11e-16`; `x2` max `0.4`, g10@cap12000 diff `0.04511` (MINOR). Semantics, not arithmetic, is the failure: `x2` TS `clip(qBack/bCap,0,2)` vs Python `(qFresh+qBack)/cap_b`∈[-10,10]; `g12/g13` TS `envNow−lastReportSent` (grows while delayed) vs Python `recv−sent` transit lag of last received heartbeat (frozen) — EMA sequence max `g12 0.8004222288392191`, `g13 0.0894514616400411`, while `g14` (`2.22e-16`) and `g15`-formula-given-inputs (`1.39e-16`) match. `computeRbBase` bit-exact (8 cases, max 0.0); GRU open-loop 71 steps ≤`1.11e-16`.

### Twin-World causal result (oracle)

Worlds identical until node0 truly down at macro 20 / env 100 in World B; telemetry delayed 10 ticks ⇒ no node-0 down-report can arrive before env 110. Result: `g12/g13` bit-exact `0.0` throughout pre-report window (VERIFIED_TRUE — heartbeat features do not leak true delivery delay), believed-queue features exact until report, `rbBase`/`rbEff` exact until macro 31, held deltas until macro 64 — **but `g15` (sink-delivery EMA) diverges at macro 21** (pre-report max `0.00968165583187186`; allocations to node0 bounce, credited deliveries fall) **and GRU `muRb` follows at macro 21**, one macro before first believed-down (macro 22 / env≈115). Python `shadow_observer` fed true sink deliveries behaves identically (all features exact except `g15` tracks sink input, first div step 5) — so this is not a TS transcription bug; the sink counter is a central-controller channel that is not shadow-pure heartbeat causality. If sink observability is intended, it must be specified as such and the strict claim amended; as audited, "bit-exact until report" **fails** (earliest divergence macro 21 < 22). Backlog arbitration itself is causally clean in the narrow sense: fresh/back quota splits under believed state are exact (below), `rbBase` (g14/x1 only) does not move pre-report, held `rbEff/deltas` do not refresh early. Leakage is confined to the every-macro GRU input `g15→muRb`.

### Corners C1..C8

| ID | Verdict | Exact evidence |
|---|---|---|
| C1 pure fresh surge | VERIFIED_TRUE | TS fluid + Python integer code-8 mirror: node0 120 fresh / 0 back per env tick; macro served 600/0 |
| C2 pure backlog flood | VERIFIED_TRUE | 0 / 120 per tick; macro 0/600 |
| C3 contention | VERIFIED_TRUE | rb 0 → 120/0; rb 0.20 → 96/24; rb 0.35 → 78/42 per tick, both engines |
| C4 admission | MINOR | TS pro-rata (mixed 20F+20B tick1 admit 5F+5B; macro qF=95 qB=5 drops=190) vs V1 whole-packet sendup order (fresh-first tick1 10F+0B). Fractional sharing has no packet analogue |
| C5 believed-down gating | VERIFIED_TRUE | Believed-down node exactly 0.0 routed/served CondA+B; healthy drain 100→0 (CondB isolates gating: truly-up but believed-down node0 still 0) |
| C6 believed ages | VERIFIED_TRUE | +0.5s/missed macro (fresh 2.5/3.0/3.5; back 3.5/4.0/4.5); x5/x6 from effective age exact |
| C7 cadence K=5/M=64 | VERIFIED_TRUE | envTick 5/10/15/20; decision ticks 0,64 in [0,70]; rbEff/deltas bit-constant ticks 1–63; g16/x7 silent/300; x8 ~envTick; g15 nominal 120/env-tick recompute diff 0.0 |
| C8 replay ground truth | VERIFIED_TRUE | 4 bundles, 14 arm-bundles, 71 live frames (21+21+21+8), pillar sums ≤1.2e-06, `envTick=(tick+1)*5` capped, decision ticks `tick%64==0`, model SHA `55c14de8…` = public = checkpoint = manifest |

Plus MINOR: `buildCausalObs()` diagnostic `g15/g12–g14` lag one EMA step behind decision obs (max g15 diff 0.043) — diagnostic readers beware, hot loop correct.

### Four weight mutations (e2e pillar1, 512 ticks unless noted)

Mutations transform only output heads in-memory (83 scalars zero/flip/amp; scramble permutes all 6023, seed 20261230, never written to disk):

| Mutation | outage_rescue (N6 CondA) | condb_buffer_stress (N32 CondB ρ0.95+burst) | Verdict |
|---|---|---|---|
| (a) zero-head → RPQ | ΔrbEff/qF/qB/SLA all 0.0 vs RPQ | all 0.0 vs RPQ | VERIFIED_TRUE CR-02 — heads causally load-bearing |
| (b) sign-flip −1×heads | all channels move (max ΔSLA 177.739, ΔrbEff 0.3005, ΔqF 9261.84, ΔqB 9198.05) | all move (ΔSLA 16.330, ΔrbEff 0.1621, ΔqF 894.23, ΔqB 329.24) | VERIFIED_TRUE CR-03 |
| (c) amplify×3 heads | trust-ON 0 violations; trust-OFF breaks=false (rb=0, bounds coincide) | trust-ON 0 violations; trust-OFF breaks=true (448 violations, max 0.2275; SLA 148.80 vs ON 404.36) | Safety clamp real; saturated SLA cost is B11 |
| (d) scramble 6023 scalars | trained 44.7468 **beats** scrambled 308.4282 | trained 405.7262 **loses to** scrambled 387.2474 | **MAJOR CR-01** — benefit does not survive scrambling in saturated CondB |

### Headless browser CDP (e2e pillar5, real Edge, dist served as-is)

`browser_cdp_status=connected`, exe `C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`; **0 console.error, 0 pageerror, 0 failed app requests** (favicon 404 counted separately ×1, excluded). Weights badge `55c14de8` + `6023` params seen. Walkthrough Steps 1–4 all landed (headings verified); EN→VI→EN toggle pass; True/Believed toggle `aria_pressed=true`; SVG label overlap max area **0** (6 live samples, rb_eff/mu rects disjoint); canvas mouse click sets "Toggle outage for node 0" pressed 0→1, settled after 1s, increments live. HTTP: index/JS/CSS/model/manifest/all 4 traces HTTP 200 with SHA-256 == disk/manifest; 7 outside-prefix paths correctly 404; server closed, profile removed, browser killed. Pillar3 routing/faults also pass: polarity (rbEff 0→0.2→0.35: node1BackRed 0/20/35 strictly up, node0FreshRed 16/−4/−19 strictly down), interactive outage via controller `setFaults` path exact, derating 0.55 ratio `0.5500000000000619`, burst isolation fresh diff 0 (qBack sum 7697.0 vs 0), dual-policy exogenous streams bit-identical (all max diffs 0.0, 256 ticks).

## 4. Uncensored full scenario results

### All 4 replays (bundles re-verified; live parity CR-08/C8)

| Bundle | N/Cond/bCap/horizon | Frames (live) | Arms | Max pillar err | Live max diff | Notes |
|---|---|---|---|---|---|---|
| replay_01 outage_rescue | 6/A/0/1310 | 24 (21) | fixed_c2, rpq, v22c_cm64 | 1.00000000458067e-06 | 6.938893903907228e-17 | peak/bCap 0 |
| replay_02 safe_trust_region | 32/B/2000/1310 | 24 (21) | fixed_c2, rpq, v22c_cm64, v22c_trust_off | 1.0000000081333837e-06 | 1.1102230246251565e-16 | peak/bCap 1.0265 (bundle data) |
| replay_03 cadence_m64_vs_m1 | 32/B/2000/1310 | 24 (21) | fixed_c2, rpq, v22c_cm64, v22c_m1 | 1.0000000116860974e-06 | 1.1102230246251565e-16 | peak/bCap 1.008; D-12 dynamic mRb pass |
| replay_04 moduleD_4phase | 6/A/300/480 | 12 (8) | fixed_c2, rpq, v22c_cm64 | 1.00000000458067e-06 | 6.245004513516506e-17 | peak/bCap 1.0; D-17 finite band 12/12 frames |

Total live parity: **71/71 frames within 1e-15, max 1.1102230246251565e-16**. Zero rb-range violations in arm frames; replay stage aggregate (164 snapshots): integer-tick violations 0, replay age/believed non-null nodes 0, mid-interval 80 / keyframe 84, D-20 mid mu-nonzero 0. Sandbox stage aggregate (520 snapshots): rb violations 0, countdown violations 0, believed missing 0.

### Walkthrough Steps 1–4 (+ Step-3 divergence numbers)

Claim checks (actual vs claimed, all pass, |diff| ≤0.0049):

- **Step 1 (replay_01, rb=0 protects fresh):** Fixed-C2 actual **34.31240131858944** (claimed 34.31); v22c_cm64 **16.69691515820672** (16.70); RPQ **16.786326015709513** (16.79). Headline is vs Fixed-C2; vs RPQ margin ≈0.09 (copy honest note says so).
- **Step 2 (replay_02, trust shield):** trust-OFF **73.71972030425965** (73.72); cm64 **40.14763374512409** (40.15); RPQ 41.35229808904768 (41.35); Fixed-C2 41.33511625253968 (41.34). Large headline isolates floor vs trust-OFF (copy honest note: vs Fixed ≈1.19).
- **Step 3 (replay_03, cadence):** cm64 **109.10606957157367** (109.11); m1 **109.31027115757121** (109.31). Divergence: frame 2/tick64 cm64 rbEff 0.0975 = m1 0.0975, ΔrbEff **0**, ΔcumSla **0** (old key moment correctly abandoned); **frame 4/tick192 cm64 rbEff 0.1183 vs m1 0.127335, Δ −0.009035; cumSla 35.130287 vs 36.014957, Δ −0.88467**. Declares `keyMomentTick=192, keyMomentFrameIndex=4` — pass. False-string hits (`consulted-once/0.665µs` family): **[]**.
- **Step 4 (sandbox large-N):** preset identity `64/B/v22c_cm64` pass. Copy claims: `[Paper aggregate]` −0.166 vs RPQ, Ghent **+2.9916 worse** (honest loss), replay_04 trade-off "V2.2c 58.27 vs RPQ 58.13 (+0.14), Fixed-C2 55.72 lowest" — bundle parity verified, finals are copy-sourced (not re-tabulated clean-room; see Unverified). Line-115 `0.117ms/tick in your browser` claim not re-measured (D-19 partial).

Browser-run step headings all landed: Step1 "Outage Rescue — rb = 0 protects fresh traffic", Step2 "Safe Trust-Region Shield — the floor stops collapse", Step3 "Two-Timescale Cadence — M=64 holds, M=1 chatters", Step4 "Zero-Shot Scale-Up — trained small, runs at N=64".

### All 4 presets at 192 & 1024 (delta = right − left SLA_v3; negative = right better)

| Preset (arms) | @192 left → right (Δ) | @1024 left → right (Δ) |
|---|---|---|
| outage_rescue, burst ON (Fixed-C2 → v22c) | 108.58581248501591 → 40.34066588102186 (**−68.24514660399404**); worstAge 40.75→0.05 | 342.6709032314106 → 51.755765356664234 (**−290.91513787474634**) |
| outage_rescue, **outage-only, burst OFF** (forced) | 50.15612222673239 → 50.15612222673239 (**0**) | 50.156103372332986 → 50.156063909363894 (**−0.000039462969091630384**) |
| condb_buffer_stress (Trust-OFF → Trust-ON) | 190.28415346021106 → 163.0351222210562 (**−27.249031239154846**) | 142.5804905429463 → **801.2836312822825 (+658.7031407393362)** |
| cadence_m64_vs_m1 (M1 → M64) | 22.886492502170096 → 22.89046156336908 (+0.003969061198983326) | 23.0688170615782 → 23.0693397534843 (+0.0005226919060987711) |
| large_n_extrapolation (RPQ → v22c, N64) | 5.503078827595367 → 5.503076879395755 (−0.000001948199611412349) | 5.500938539533383 → 5.5027612598977464 (+0.0018227203643634837) |

Exact reversal anatomy @1024 `condb_buffer_stress`: trust-OFF (left) SLA **142.5804905429463**, final fresh pillar 95.20411876129884, worstAge final 7.35 (max 108.95), meanAge 1.5109374999999998, rbEff 0, dropsOnline 76509.87454253559. Trust-ON (right) SLA **801.2836312822825**, fresh pillar 770.4509670045337, worstAge final **511.55**, meanAge **507.71250000004693**, rbBase 0.3201664381517, rbEff 0.208108184798605 (floor [0.208108…, 0.420166…]), dropsOnline 57795.283313548374, **Δ = +658.7031407393362**, `reversal_still_exists=true, cured=false` (pre-fix reference +108.17; @192 Δ −27.249… — horizon/regime-dependent, uncensored). Outage anatomy: with burst, v22c wins huge by driving rbEff→0 vs Fixed 0.2 (delivNew @1024 429248.0 vs 393216.0); **without burst the win vanishes to exact tie** (both delivBack=0, backlog stranded on down node0, SLA both ≈50.1561 undelivered-dominated) — the preset headline is burst-conditional and must be quoted that way.

### Full 56-cell wins/losses summary

56 cells (N∈{6,16,32,64}×Cond{A,B} × 7 arms), 512 ticks/cell, seed 42, ρ=0.84, g14 noise 0.07, nominal faults (no outage/burst/derating). cm64 ledger per comparator (8 cells each): **vs fixed_c2 1W/3L/4T; vs rpq 1W/3L/4T; vs v22c_m1 3W/4L/1T; vs v22c_trust_off 0W/0L/8T; vs v22c_rb_only 1W/3L/4T; vs v22c_node_only 0W/0L/8T.** Cells where cm64 beats **ALL six** comparators: **[] (none)**. Cells where cm64 loses to ≥1 comparator: **N6B, N16A, N32B, N64B**. Invariant-violation cells: **[]**. The sole win vs fixed/rpq/rb_only is N16B by −2.6573345962788153e-05 (epsilon); representative loss N6B Δ+3.6102275443810186 (cm64 308.0188285851709 vs 304.4086010407899). Per-cell SLA/pillars/worstAge/meanRbEff for all 56 rows are in e2e `sweep_56.rows` — nothing cherry-picked, losing trade-offs documented (CR-05 MINOR).

## 5. Complete D-01..D-22 closure register (+ bonuses)

Clean-room dynamic evidence supersedes W1 static "CODE_CONFIRMED_FIXED" for **D-06 (→OPEN)** and **D-07 (→PARTIAL)**; all other W1 calls stand, corroborated dynamically where cited.

| ID | Status | Evidence (condensed; full citations in JSON matrix) |
|---|---|---|
| D-01 macro/env tick | VERIFIED_CLOSED | `K_MACRO=5` substeps; oracle C7 envTick 5/10/15/20, decision-only refresh |
| D-02 g14 stale>10 EMA | VERIFIED_CLOSED | Oracle g14 max diff 2.22e-16; natural g14 diff 0.0 |
| D-03 gate absolute scale | VERIFIED_CLOSED | ArbitrationStage:465 absolute `backH`; e2e static d03 pass |
| D-04 b_cap per-node tank | VERIFIED_CLOSED | Per-node peak tank; e2e static d04 pass |
| D-05 GRU arrow | VERIFIED_CLOSED | `arrowEnd=clamp(rbBase+mu)`; e2e static d05 + 0 out-of-range |
| D-06 g12/g13 + frozen ages | **OPEN** | Ages fixed (C6 +0.5s/macro ✓); g12/g13 definition vs Python still differs (max 0.8004/0.0895) — B6 |
| D-07 fluid service/scope | **PARTIAL** | Spillover/TTL-scope/P95/C1–C3/C5 exact ✓; packet parity ✗ (natural MAJORs B7/B8, C4 MINOR) |
| D-08 believed-up gating | VERIFIED_CLOSED | Oracle C5 exactly 0.0 CondA+B |
| D-09 believed view | PARTIAL | Sandbox draws believed ✓; replay true-queue fallback disclosed (bundles lack believed queues) |
| D-10 replay ages 0.0 | VERIFIED_CLOSED | Null ages; e2e replay_age_nonnull=0 |
| D-11 HOLD/Step3 claim | VERIFIED_CLOSED | Forward-every-macro copy; frame4 ΔrbEff −0.009035 ΔcumSla −0.88467; false strings [] |
| D-12 replay mRb | VERIFIED_CLOSED | Dynamic 1/64; e2e replay_03 d12 pass |
| D-13 duplicate probe | VERIFIED_CLOSED | Single engine, `probe:null`; all presets probe-null |
| D-14 scaling cluster | VERIFIED_CLOSED | g16/x7 /300, g15 nominal denominator, uncapped weights, x8~envTick (C7); x2 is separate B5 |
| D-15 interpolation phantoms | PARTIAL | Integer ticks + labeled; lerp/nearest phantoms remain by design |
| D-16 snapshot naming | VERIFIED_CLOSED | "Snapshot SLA_v3" labels; e2e d16 pass |
| D-17 valve caption | VERIFIED_CLOSED | bCap-keyed caption; replay04 finite 12/12 frames |
| D-18 UI polish | PARTIAL | Winner card ✓; random particles + smoothed lag remain |
| D-19 external claims | PARTIAL | Paper-aggregate prefix + Ghent loss ✓; 0.117ms live claim + 440-slot prefix remain |
| D-20 replay brain overlay | VERIFIED_CLOSED | Interpolated rbEff, mid mu=0 usedLive=0 (80 snapshots) |
| D-21 countdown | VERIFIED_CLOSED | Modulo-normalized 0-at-decision; violations 0 |
| D-22 reset/g14 slider | VERIFIED_CLOSED | Live-vs-restart labels 2/4; g14 slider renamed with EMA note |
| BONUS y=15 overlap | VERIFIED_CLOSED | `muY=28` when far-right; model + live overlap 0 |
| BONUS RPQ diamond | VERIFIED_CLOSED | Absolute-scale `rpqY`; d03 static pass incl. line 757 |

Count: **16 VERIFIED_CLOSED + 5 PARTIAL + 1 OPEN = 22 D-items**, +2/2 bonuses closed. W1's "18 fixed" becomes 16 under dynamic evidence — the two downgrades are exactly where static presence masqueraded as semantic parity.

## 6. Remaining defects (uncensored)

**CRITICAL: 0.** No source receipt contains a CRITICAL finding; harness cheating is MAJOR by W1's own classification and is not inflated here.

**MAJOR (11 unique roots; 14 source findings):**
1. B1/F-01/H-09 frozen gate self-referential (snapshot rebased in-diff).
2. B2/F-02/H-10 cloned-EMA exact probe; actual gate ≥24/28, not 28/28.
3. B3/F-03/H-11 gross thresholds + CRITICAL/MAJOR-only `defects[]` hide MINOR/sub-gross bugs.
4. B4/F-04/H-08 phase5 hygiene README-only → `web_demo/`-allowed weakening.
5. B5 `x2` definition mismatch (max 0.4).
6. B6 `g12/g13` lag-definition mismatch (max 0.8004/0.0895) = D-06 OPEN.
7. B7 natural CondA divergence 0.1073 (oracle fixed+v22c duplicate root).
8. B8 natural CondB divergence 0.1821 (oracle fixed+v22c duplicate root).
9. B9 twin `g15` sink leak pre-report (macro21<22) + `muRb` follow; strict causality fails (oracle twin-all restatement merged).
10. B10 trained loses to scrambled on `condb_buffer_stress` (405.73 vs 387.25).
11. B11 `condb@1024` trust-ON reversal **+658.7031407393362** persists.

**MINOR (11 unique items):** CR-05 56-cell ledger (0 cells beaten-all, 4 cells lose-to-any); g10 cap>8000 clip diff 0.04511; D-09 replay believed fallback (disclosed); D-15 interpolation phantoms (labeled); C4 pro-rata vs packet-order admission; diagnostic `g15` one-step lag (0.043); C-06 kernel single-tick drift (84/36 exact totals, verbatim §2); D-18 random particles/smoothed lag; D-19 0.117ms + 440-slot labeling; H-03/F-05 perf soft-target rename; H-07/F-06 unanchored paper-facts regex. A-07 g15 residual (verbatim §2) is disclosed as precursor merged into MAJOR B9, not double-counted. INFO items (missing hotfix receipts, replayLoader/CRLF traps, missing driver packages) are listed in JSON `nonblocking_residuals`, not in severity totals.

**Blocking fix order implied by evidence (no fixes attempted here):** (1) rebase-baseline honesty + restore independent freeze/hygiene gates and replace cloned probe with fresh-EMA natural probe with unfiltered defects reporting; (2) align `x2`/`g12`/`g13` TS definitions to Python training semantics (or retrain/relabel with TS semantics — pick one and prove it clean-room); (3) specify sink-counter observability for `g15` or gate it behind believed state, then re-run twin-world to bit-exact-until-report; (4) close snapshot-phase/fluid-vs-packet natural divergence or permanently relabel Sandbox as fluid-scope-not-V1-parity everywhere "V1-Aligned" appears; (5) fix saturated-regime trust-floor starvation and trained-vs-scrambled CondB failure, or censor those claims from presets/paper copy — current numbers must ship uncensored if shipped at all, which under NO-GO they must not ship as release claims.

## 7. Counting basis (no double-count, no hiding)

Source-native: W1 4M/4m/4I (findings list; W1 `overall` counts field says major 3 — findings F-01..F-04 are authoritative), oracle 8M/3m/15VT, e2e 2M/1m/6VT → **14 MAJOR findings, 8 MINOR findings**. Unique MAJOR roots = 11: oracle natural CondA fixed/v22c are bit-identical (genBack=0 ⇒ rb split inert) and CondB likewise (−2 duplicates), and `F-twin-all` restates `F-twin-g15-leak` (−1). Every source ID still appears in B1–B11. Unique MINORs = 11: 8 source MINOR findings + F-07's bundled D-09/D-15/D-18/D-19 expanded individually (+3) + C-06 disclosed residual (+1) − A-07 merged into MAJOR B9 (−1). Scorecard dimensions assign each unique defect to exactly one dimension; totals foot to 11/11.

## 8. Immutability check

- **HEAD/branch/commits:** HEAD still `abbd1dccf448017545333930dcaa36fcb800d90e` (`abbd1dc feat(web-demo)…`) on `v2-adapter-ai`; ahead/behind `origin/v2-adapter-ai` = **0/0**. **Zero commits, zero pushes** by this synthesis (read-only; no mutating git).
- **Working tree (honest):** intentionally dirty with the uncommitted V2.0.1 hotfix under audit — 19 tracked files vs HEAD in `web_demo/src+tests+reports` (incl. authorized `sandboxEnv.ts` rewrite and H-09 rebased snapshots) plus untracked audit/cleanroom artifacts. "Zero drift" below means frozen/V1 files vs HEAD/guard; it does **not** mean a clean tree, and no prior-era "diff empty" wording may be recycled for this tree.
- **V1 freeze 11/11 (zero drift):** synthesist recomputed read-only — all 11 `models/*.json` SHA-256 match `v2/v1_freeze_guard.json`, 0 mismatch/missing.
- **Frozen core 12/real-13:** 11 existing task-listed files content-match HEAD (model modulo CRLF: disk raw `55c14de8…/164059` vs LF/HEAD blob `67a1b2fa…/157464`); `replayLoader.ts` absent both sides; `shadowRace.ts` (real 13th) matches HEAD; **sole frozen-list change is authorized `sandboxEnv.ts` (`30f89004…/59325` vs HEAD `f9eaa6ec…/38243`)** whose snapshot rebasing is B1. Spot hashes match W1 exactly.
- **Locked splits:** untouched — oracle `locked_splits_accessed=false`, e2e `locked_split_data_accessed=false` + token scan pass (23 files, 0 hits), synthesist opened no locked data. **Synthesis mutations: zero** repo files edited/created/deleted, zero builds/tests/training/browser runs by synthesist; artifacts returned in-session for primary to persist.

## 9. Honesty lists

**Verified** (receipts + recomputation): V1 11/11; frozen-core content vs HEAD as above; static/g14/g15-formula/rbBase/GRU exactness numbers; C1–C3/C5–C8; twin g12/g13 exactness; zero-head/sign-flip mechanics; polarity/fairness/replay-parity 71/71; preset & 56-cell numbers as measurements; browser CDP/HTTP binding; Step1–3 claim checks + Step3 frame-4 divergence; 16 D closures + 2 bonuses per matrix; H-01..H-12 classifications. Each with input hashes in JSON `inputs` (W1 `e3a2a9e2…`, oracle refreshed `95d8f281…`, e2e refreshed `1588b7fd…`, scripts `c79645a4…`/`f4533dbd…`).

**Unverified-or-Pending:** bf-qa-code verdict was bound by primary after synthesis (BF-QA-CODE: PASS, 0 defects; both clean-room scripts reproduced exit 0 with refreshed receipt hashes re-bound in JSON `inputs`/`qa_code_binding`; no filesystem verdict artifact exists — verdict delivered in-session); replay_04 final SLAs (copy-sourced, parity verified); 0.117ms browser timing (not re-measured); Ghent/440-slot/large-N paper aggregates (locked, correctly unaccessed); prior harness headlines (superseded/false as stated); D-18/D-19 live-browser runtime behavior beyond static code + CDP binding checks.

**Not-done-or-Blocked:** all product/harness fixes in §6 (read-only mandate); fresh-EMA replacement probe rerun; any synthesist re-execution of builds/audits/browser (receipts taken as hashed evidence); locked-split evaluation (by design); commit/push (by design); artifact persistence by synthesist (primary wrote these two files from QA-audit verbatim return, bound QA-code verdict + re-hashed receipts, then verifies final immutability — release remains NO-GO until a future clean-room synthesis finds CRITICAL==0, MAJOR==0, D-register fully closed, harness honest, and backlog/new-data parity proven leak-free in both modes).

---

### Primary persistence note (post-QA-code binding, not part of QA-audit synthesis)

- QA-code verdict bound: **`BF-QA-CODE: PASS`**, 0 defects in clean-room artifacts/reproducibility/drift. QA-code independently reran both scripts: oracle exit 0 `wall_s=100.588` reproduced 8 MAJOR/3 MINOR/15 VERIFIED_TRUE, receipt SHA-256 `95d8f2811cd9dde62831bec23d3df826a1ea75f80daae7beb14d42d494e33aa9` (116,734 B); E2E/UI exit 0 `wall_s=25.8549263` reproduced 2 MAJOR/1 MINOR/6 VERIFIED_TRUE, `browser_cdp_status=connected`, receipt SHA-256 `1588b7fdd78721645ba4e973c475f561c1c49d0b732f3fa6e33d3a8bb5927b43` (161,467 B).
- Receipt re-hash at persistence: W1 `e3a2a9e22908f7d6769a3f26e3220ea7ebb419bae3972b96448f45ffb0149574` (50,609 B), oracle `95d8f281…` (116,734 B), e2e `1588b7fd…` (161,467 B); scripts unchanged (`c79645a4…` 103,256 B; `f4533dbd…` 126,164 B). Deterministic headline results unchanged (condb@1024 Δ `+658.7031407393362`, natural divergences 0.10725/0.18211, twin g15 leak macro 21 < 22, 71/71 live parity ≤1.11e-16, browser errors 0).
