# AI Paper — Phase 4 Train-B Report (evidence draft)

Date: 2026-12-15. Written strictly from on-disk receipts; tables recomputed 2026-12-15
(read-only Python via `.venv_rl\Scripts\python.exe`; Tee logs decoded UTF-16LE-aware).
Items marked *(dispatch-stated / code-audit)* cite audits with no numeric log receipt
located on disk during this draft. Host budget per `.opencode/rules/qa-loop.md`:
15.7 GB RAM / 6 GB VRAM.

**Verdict up front: Step-1 gate PASS (zero shadow leakage; RL attribution ≥3% with
significant A gains vs both Fixed-C2 and DPP-C2, B sig vs DPP-C2, B-vs-Fixed-C2 NS
disclosed). Pareto frontier constructed with correct-direction modest separation.
All 11 JSON exports parity-clean.**

## 1. Process + incidents

Sequence: Step-1A shadow-causality audit (code + runtime tests) → Step-1B attribution
(fixed-parameter C2 search + full-suite C2 baselines) → Step-2 Pareto-profile trainings
(fresh/backfill, 3 seeds each) → exports. All Step-2 trainings clean 250k
(`aborted_watchdog=false`, metas §6).

Incidents: (i) **smoke-row contamination** in the first C2-baseline evals —
`--resume` skipped 16 wrong-parameter rows; contaminated CSVs archived in
`results/rl/_archived_p4_train_b_smoke/` (verified: the three baseline CSVs) and
rerun fresh (160 unique keys verified in §3 receipts). (ii) SelfTest F(iv) OOM +
retention fix (Train-A2 §4; clear+gc lines `SelfTest.java` ~940-942/975-977).
(iii) Verify-chain server-restart rerun (Train-A4, *(dispatch-stated)*).

## 2. Step 1A — shadow-causality audit

**Verdict: SHADOW-CAUSAL 100% on all imperfect paths** *(code-audit with line refs;
runtime tests below)*:

- **Python twin**: live views vs shadow views are distinct classes/methods
  (`backfill_twin.py` :295-301 live, :368-379 shadow; selection :4025-4026);
  `ParamEdgePolicy.allocate` (:847-977, grep-clean) reads only view methods, ctx cap,
  and tokens. Sink clipping at :431-438.
- **Kernel code 8**: reads `sh_bel/sh_newc/sh_backc/sh_head*` in imperfect mode
  (:2197-2201, :2302-2305); live queue lengths appear only in sink-side clips
  (:2274, :2393), never in weights/order.
- **Java**: `ParamEdgePolicy` is view-only (:68-73 BACK weights, :151-156 C2 NEW
  weights — `connected/newCount/backCount/headGenTimes/edgeIndex`, `edgeBufferCapacity`,
  tokens, now; no device imports); `SchedulerEntity.buildShadowViews` (:687) serves
  report-snapshot → splitmix64 loss draw → delay delivery → believedUp freshness
  (:332-408); sink blind-clips to live availability (:544-571), counting actual pops.
- **Obs total-occ is shadow-only** (`obs_spec.py` :463-479; kernel :2738-2751).

Accounting caveat (stated): requested-count accounting wastes clipped budget within a
tick in blind mode — grants are clipped to live availability, so no packets are created
or lost, but the clipped remainder is not re-spent that tick.

**Runtime invariance tests PASS:** Python `test_param_shadow_causality_invariance_cond_b`
(tick-700 probe: live mutation inside the lag window ⇒ grants identical, down-edge case,
conservation asserts) — in `gym_p4trainb.log` (**27 passed in 35.71 s** — stated as 27,
not 29); Java SelfTest **F(iv)** param_edge pair bit-identical until reconnect sync
(after the OOM retention fix, §1) — exact PASS line in §8. Gate criterion 1 (zero
leakage) **met**.

## 3. Step 1B — attribution (C2 allocator vs RL)

**Fixed-C2 search** (`results/rl/fixedc2_search.json`, verified): 30 candidates
(stage1 18 + stage2 12) on the 8-episode val subset × A/B, score 0.4·A + 0.6·B;
winner **rb 0.20 / beta_occ 0.0 / beta_age 0.75** (subset A 72.77 / B 61.34,
score 65.914).

Full-suite SLA v3 (recomputed, 160 rows each; fresh C2 baselines from
`v35_c2baselines_{fixed,dpp,tuned}.csv`, smoke-contaminated first runs archived §1):

| Policy | A | B | derated-B | faulty-B | freshB | backB | offB/onB (150·) | undelB | ctrlB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DPP (old) | 45.52 | 79.95 | — | — | 53.47 | 1.22 | plrTot 11.03 | 14.23 | — |
| DPP-buf-fixed | 45.52 | 79.84 | 64.61 | 95.06 | 53.81 | 1.19 | 11.07 tot | 13.77 | — |
| **Fixed-C2** (0.20/0/0.75) | 47.53 | 48.72 | 29.11 | 68.33 | 24.60 | 1.45 | 3.31/3.68 | 15.69 | 45.42 |
| **DPP-C2** | 47.14 | 49.81 | 30.51 | 69.11 | 29.21 | 1.16 | 2.80/3.79 | 12.84 | 47.00 |
| Tuned-C2 | 45.93 | 75.83 | 60.34 | 91.33 | 49.25 | 1.26 | 3.44/6.19 | 15.69 | 72.40 |
| RL best-ens (Train-A4) | 37.99 | 47.67 | 29.18 | 66.17 | 26.00 | 0.87 | 2.99/4.04 | 13.77 | 44.69 |
| RL final-ens | 36.71 | 56.15 | 40.52 | 71.78 | — | — | — | — | — |

Tuned-C2 caveat: TunedHeuristic's BOTH-drain branches preserve legacy behaviour; only
the reserve branches delegate to C2 (partial delegation — hence its weak B).

**Decomposition** (recomputed means; paired stats from `v35_trainb_agg.log`):
C2 allocator alone: DPP-buf → Fixed-C2 in B **−39.0%** (79.84→48.72), → DPP-C2
**−37.6%** (→49.81). RL additional vs Fixed-C2: **A +20.07%** (diff 9.540; t p=2.5e-04,
Wilcoxon p=1.0e-05 — significant), **B +2.15% NS** (diff 1.046; t p=.140, Wilcoxon .611).
Vs DPP-C2: **A +19.41%** (9.149; sig), **B +4.28%** (2.133; sig t p=.0019, Wilcoxon
p=.00043). Vs Tuned-C2: A +17.3%, B +37.1% (both sig). Best-vs-final drift: final B
56.15 vs best 47.67 with higher action variance (e.g. B reconnect rb final .257±.272 vs
best .396±.084 — agg-log values *(dispatch-stated)*); joint checkpoint selection
protects against it.

**Cadence**: DPP 10 Hz vs 2 Hz-hold subset 100.75 vs 100.35 (n=12, Train-A4 §2
recomputed) — identical within noise; gate baseline kept at full-suite 10 Hz
DPP-buf-fixed 79.84.

## 4. Gate verdict (Step 1 → 2)

**PASS**: ≥3% RL gain on A-or-B vs **both** Fixed-C2 and DPP-C2 with significant A gains
against both, plus significant B gain vs DPP-C2 (raw percentages from §3 means);
B-vs-Fixed-C2 (+2.15%) is **NS and disclosed as such** — not claimed. Zero leakage
criterion met (§2). Proceeded to Step 2.

## 5. Spearman profiles (Step 2 gate)

Pooled Spearman (`results/rl/spearman_profile.log` + `results/rl/spearman_profile_{fresh,backfill}_priority.csv`, script `ml/spearman_profile.py`; exact values verified on disk):
fresh_priority pool **0.964782** (A 0.897083, B 0.879522); backfill_priority pool
**0.966414** (A 0.943873, B 0.879911). The pooled >0.94 criterion is met; **per-condition
cells fall below .94 in 3 of 4 cases — disclosed, not claimed as per-condition passes.**
Trainings proceeded on the pooled criterion *(dispatch-stated gate decision)*.

## 6. Pareto trainings + results

All trainings clean 250k (`aborted_watchdog=false` in every meta)
(metas verified 2026-12-15): fresh walls 625/745/1082 s, bests -86.60/-85.76/-85.91;
backfill walls 669/749/1018 s, bests -36.49/-36.92/-37.70.

Best-checkpoint SLA v3 (recomputed; profile metric = the profile-weighted SLA):

| Profile | A (slaV3) | B (slaV3) | slaProf A/B |
|---|---|---|---|
| fresh (3 seeds) | 38.03 ± 1.15 | 46.72 ± 2.09 | 70.79 / 70.41 |
| backfill (3 seeds) | 37.77 ± 1.46 | 47.76 ± 1.49 | 21.56 / 35.31 |
| balanced (5 seeds, Train-A4) | 37.99 ± 0.48 | 47.67 ± 0.99 | 37.99 / 47.67 |

**Separation (B pillars, recomputed from pareto CSVs; agg-log cross-check):**
fresh profile: freshPillar **24.186 < balanced 26.000 (−7.0%)**, freshMiss .484 < .527,
newP95 5.199 < 5.435; cost backMean 10.44 > 9.03, undel 14.50 > 13.77.
backfill profile: back+undel pillars **14.096 < balanced 14.645 (−3.7%)**, backMean
8.319 < 9.032, backP95 6.796 < 7.729, backDelivered .736 > .725; cost freshPillar
26.665 > 26.000. Actions directionally correct: B rb normal fresh .257 / backfill
.476 vs balanced .315; reconnect .289/.535 vs .396.

All profiles dominate Fixed-C2 (48.72), DPP-C2 (49.81) and Tuned-C2 (75.83) on balanced
B (46.7–47.8) — verified from the tables above.

## 7. Exports

11 JSONs in `models/` (verified sizes): balanced 168.6–168.9 KB (×5), fresh
168.8/168.9/168.9 KB, backfill 168.7/168.9/168.8 KB. Repo parity: **11 passed in
29.63 s** (`export_parity_trainb.log`). Supplemental (`export_supp_trainb.log`):
all N6/N32 max_abs_diff ≤ 2.98e-07, latencies 186.0-212.8 us per seed (table in log:
fresh 196.7/190.7/188.6 us; backfill 198.7/212.8/195.8 us; balanced rows in log).

## 8. Tests + Honesty lists

Tests: parity **20 passed in 1029.86 s** (`parity_p4traina4.log` — allocator unchanged
since; SelfTest.java test-only edits after); gym **27 passed in 35.71 s**
(`gym_p4trainb.log` — stated as 27); SelfTest exact line verified in
`ml/selftest_p4trainb.log`: **ALL CHECKS PASSED (2184280 hard checks, 0 warning(s))**
(count grew vs Train-A4's 2,183,563 by the F(iv) checks); export parity **11 passed in
29.63 s**. plrOffline unit coverage via gym suite *(dispatch-stated)*.

**Verified** (recomputed): Fixed-C2 search winner + stage counts; all §3/§6 tables;
decomposition percentages; paired agg-log diffs/p-values; Pareto metas (walls/bests);
Spearman profile values from `results/rl/spearman_profile.log` (+ per-profile CSVs, `ml/spearman_profile.py`); export sizes/logs; archive listing; test-log
summaries incl. exact SelfTest line.

**Unverified or pending:** shadow-causality line refs are code-audit (twin/kernel/Java
sites cited, not runtime-proven beyond the two invariance tests); per-condition Spearman
cells below .94 (disclosed, §5); final-checkpoint B drift variance (agg-log
dispatch-stated std values); idle-host timing.

**Not done or blocked:** nothing in scope — Step 1 gate passed and Step 2 executed fully.
Residual risks: B-vs-Fixed-C2 NS gap (RL's B edge over the best fixed C2 point is not
established at n=5 seeds); crisis-regime action/delay evidence remains thin
(compound n small, delay fields zero-filled outside normal).
