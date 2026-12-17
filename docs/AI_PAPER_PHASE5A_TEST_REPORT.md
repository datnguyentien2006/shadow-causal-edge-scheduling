# AI Paper — Phase 5A Held-Out Test Report (single-shot, validation-declared)

Date: 2026-12-16. **Validation-only throughout: held-out test splits remained locked
until this single-shot evaluation; no test-split tuning or selection was performed.**
Every number below was recomputed 2026-12-16 from the cited CSV/log receipts
(read-only Python via `.venv_rl\Scripts\python.exe`) unless labelled
*(agg-log)* (primary aggregation receipt `results/p5a/v35_p5a_agg.log`, spot-checked
against the CSVs) or *(dispatch-stated)*.

## 1. Freeze + methodology + engine purity

- **Frozen models**: 11 exported JSONs hashed before/after (`frozen_models_sha256_before.json`
  vs `..._after.json` — verified **equal, 11/11 entries**). No retraining or export
  refresh during the test phase.
- **Primary evidence = uniform twin matrix** (`test_results_twin.csv`, 4840 rows):
  engine `numba_verified_twin`, frozen JSONs executed via NumPy forward + verified
  kernel code 8 (sizing guard raised 3M→16M rows — memory plumbing only, code comments in `ml/env/backfill_twin.py:4198/4369` ("Turbo 5A memory-plumbing only: guard 3M -> 16M"; thresholds at lines 4203/4374); no semantics change).
- **Pure-Java preserved rows** (`test_results_java_preserved.csv`, 2242 rows) are
  **cross-audit evidence only — never mixed into twin statistics** (zero engine mixing
  in every paired test below). Twin primary matrix scope: ONLY core-6 baselines
  {dpp_c2, fixed_c2, dpp_buf_fixed, tuned_v3, fifo, rl_25} + param_edge_mlp 5 seeds;
  it EXCLUDES lyapunov_dpp (dpp), newfirst, drr, rl_50, rl_75 — preserved Java rows for
  those five (dpp 69, newfirst 70, rl_75 66, rl_50 68, drr 82) are partial audit-only
  provenance from the pre-turbo Java queue, not part of twin statistics.
- RL numbers are the **5-seed ensemble mean per (episode, condition)** unless stated
  per-seed (agg log §5-seed table).

## 2. Cross-engine audit (Java preserved vs twin)

Full cross-audit (`java_vs_twin_audit.csv`, 1950 matched core rows; recomputed):

- mean signed diff (java−twin) **−0.2248**; mean abs % diff **0.7584%** (twin-denominator,
  finite rows n=1906; 44 rows have twin slaV3 = 0 and are excluded from the % mean) —
  **PASS ≤1%**.
- Pearson **r = 0.999196** — PASS >0.995 and also >0.999.
- Spearman **rho = 0.997874** — PASS >0.995, but **below the 0.999 turbo target**
  (both thresholds stated; the turbo target is not met).
- Argmin agreement **99.33% over 298 groups — FAIL vs strict 100%**. The 2 differing
  groups (recomputed): `(iot_sensor_test, B, ep012)` — Java argmin `dpp_c2` vs twin
  `param_edge_mlp`; `(v35_test_N6_derated, B, ep008)` — Java `param_edge_mlp` vs twin
  `fixed_c2`.
- Max divergence: script-column (twin-denominator) max **72.59%** at
  `v35_test_N6_derated/ep017, B, param_edge_mlp seed=505` (java 4.476 vs twin 16.330);
  in java-denominator units the same row is **264.83%**. Top-5 divergences by twin-denominator pct are all N6-derated-B param_edge_mlp:
  ep017 seeds 505/404/303/202 (java 4.476/5.390/5.147/5.208 vs twin 16.330/15.399/
  14.293/14.268; pct 72.59/65.00/63.99/63.50) plus ep014 seed505 (java 13.644 vs
  twin 36.724; pct 62.85) —
  chaotic-episode divergences exist and are disclosed, not hidden.
- Conservation errors: **0 on both sides** (audit CSV; agg log lines confirm across files).
- Spot-check audits (both PASS all gates): condA n=16 meanabs 0.0566%, r 0.999990,
  rho 1.0, argmin n/a (single-controller subset); condB n=79 meanabs 0.0542%,
  r 0.999998, rho 0.999927, argmin 100% over 16 groups.

**Wording (exact): PASS on mean/r/rho gates, FAIL on strict argmin/max-outlier gates —
overall equivalence is "strong but not perfect; chaotic-episode divergences exist".**
No blanket PASS is claimed.

## 3. Master 6-split table (twin; RL = 5-seed ensemble)

From `v35_p5a_agg.log` MASTER TABLE + POOLED sections (spot-verified against CSVs;
% = RL-vs-baseline relative difference as printed in the agg log, negative = RL worse;
  twin matrix scope = core-6 baselines + MLP 5 seeds only (Section 1)):

**Condition A — RL loses to most baselines on most splits:**

| Split | RL | fifo | dpp_buf | fixed_c2 | dpp_c2 | tuned_v3 | rl_25 | Holm sig vs RL |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| test_N6 | 29.59 | 27.16 | 27.28 | 29.21 | 29.07 | 27.62 | 27.87 | buf/fifo/tuned/rl25 + dpp_c2 (HolmT 3.0e-02) sig; fixed NS (5.6e-01) |
| crossnode | 81.37 | 76.65 | 76.32 | 76.22 | 81.59 | 75.80 | 75.32 | NS all |
| ghent | 25.47 | 24.16 | 24.01 | 25.29 | 25.42 | 23.96 | 23.91 | NS |
| iot | 0.18 | 0.18 | 0.18 | 0.18 | 0.18 | 0.18 | 0.18 | tie |
| test_N64 | 32.08 | 28.04 | 28.05 | 31.61 | 31.87 | 28.67 | 28.61 | buf/fifo/tuned/rl25 sig |
| test_N100 | 30.87 | 26.69 | 27.00 | 29.69 | 29.91 | 27.19 | 27.48 | NS (Holm) |
| **Pooled A** | **36.27** | 33.24 | 33.23 | 34.93 | 35.99 | 33.33 | 33.32 | sig vs all (RL **−9.1% vs fifo**) |

**Condition B — RL beats non-C2 baselines hugely, loses to C2 baselines:**

| Split | RL | fifo | dpp_buf | fixed_c2 | dpp_c2 | tuned_v3 | rl_25 |
|---|---:|---:|---:|---:|---:|---:|---:|
| test_N6 | 32.43 | 51.29 | 47.47 | 31.01 | 31.60 | 49.08 | 49.10 |
| crossnode | 57.49 | 74.58 | 69.96 | 53.66 | 56.49 | 70.75 | 70.52 |
| ghent | 19.92 | 38.48 | 37.56 | 19.05 | 19.31 | 37.72 | 37.74 |
| iot | 0.45 | 14.79 | 14.79 | 0.45 | 0.45 | 14.79 | 14.79 |
| test_N64 | 57.24 | 155.00 | 141.86 | 56.08 | 56.55 | 146.46 | 143.57 |
| test_N100 | 64.41 | 200.06 | 180.53 | 63.88 | 64.51 | 193.83 | 183.26 |
| **Pooled B** | **42.13** | 95.78 | 88.14 | 40.71 | 41.58 | 91.86 | 89.38 |

Every B cell vs non-C2 baselines is a significant RL win (+18%…+68%); every B cell vs
Fixed-C2/DPP-C2 is a loss or tie (worst: crossnode vs fixed −7.1% Holm-sig; N100 vs
dpp_c2 +0.2% RL-better, HolmT .57 NS). Pooled B: RL **−3.5% vs Fixed-C2 (Holm sig)**,
**−1.3% vs DPP-C2 (sig)**.

5-seed RL per split-cond (agg log): A means 29.59±1.03 (N6), 81.37±4.40 (crossnode),
25.47±0.23 (ghent), 0.18±0.00 (iot), 32.08±0.29 (N64), 30.87±0.27 (N100);
B means 32.43±1.08, 57.49±2.27, 19.92±0.60, 0.45±0.00, 57.24±1.78, 64.41±2.17
(seed lists in agg log).

## 4. Pillars / regimes / actions (twin B, pooled; recomputed)

| Controller (B pooled) | sla | ctrl | fresh | back | off | on | undel |
|---|---:|---:|---:|---:|---:|---:|---:|
| RL ensemble | 42.13 | 39.07 | 23.71 | 0.81 | 3.06 | 4.74 | 9.82 |
| Fixed-C2 | 40.71 | 37.55 | 21.46 | 0.98 | 3.16 | 4.86 | 10.25 |
| DPP-C2 | 41.58 | 38.60 | 23.20 | 0.75 | 2.98 | 5.08 | 9.56 |

RL's B deficit vs Fixed-C2 is freshness (23.71 vs 21.46); undelivered is RL-better.

Regimes (twin RL B, agg log): backlog normal/reconnect per split — test_N6 1638/2313,
crossnode 2585/2819, ghent 1275/1704, iot ~1/n-a, N64 4062/4855, N100 4811/5751.
**Brownout/compound are essentially absent on held-out windows** (tokens<60 rarely
fires; compound only in crossnode at negligible tick counts) — regime-delay claims for
crisis regimes are **n/a** here. Twin CSVs carry `ticks_*`/`backlog_mean_*` per regime;
stratified delay means beyond backlog/ticks are not in the twin receipts.

Actions: RL regime action means by split are in the agg log tables (balanced profile
carried from Train-A4: B rb rises normal→reconnect→crisis on validation; held-out
windows simply rarely enter crisis regimes).

## 5. Pareto OOD (twin, pareto split subset)

fresh A **24.93** / B **35.13**; backfill A **24.77** / B **36.10**; balanced A
**24.70** / B **35.96** (agg log ±values ±0.2–1.5). Balanced slaV3 essentially tied
across profiles. Separation direction holds OOD: freshPillar fresh **19.97** vs balanced
**21.03** (fresh better, −5%: recomputed B freshPillar means fresh 24.19 vs balanced
26.00 on the full suites, −7.0%), backfill backPillar better (0.65 vs 0.70 B). Magnitudes
are small; no profile dominates on balanced slaV3.

## 6. Sweeps 2A / 2B / 2C (twin, agg log)

- **2A control-plane**: delay monotonic for MLP (base 32.43: delay0 **28.07**, delay100
  29.80, delay300=base 32.43, delay500 **35.56**); loss ~flat (32.41/32.43/32.46);
  **lag30/lag50 IDENTICAL to base** — no policy switches occur in single-policy runs, so
  lag binds only on switch: disclosed as a no-op finding, not a robustness claim.
  Fixed-C2 beats MLP at every delay point by 0.19-2.26 pts (delay0 28.07 vs 27.88; delay100 29.80 vs 28.89; base 32.43 vs 31.01; delay500 35.56 vs 33.30); DPP-C2 tracks MLP closely.
- **2B buffer**: MLP 46.59@500 (worst), 37.09@1000, **32.43@2000**, 32.64@4000,
  44.27@inf — infinite buffer is *worse* than 2000 (backlog/delay accumulation vs drop
  tradeoff); Fixed-C2 best at most buffers (37.20@inf vs MLP 44.27).
- **2C timescale (IoT)**: C2/RL controllers equal within each timescale to 2dp -
  1x/10x: 0.22 A / 0.55-0.56 B; 60x: 0.18 A / 0.45 B (not identical across
  timescales); non-C2 baselines B ~14-16 (stall/drop effect absent under C2 NEW
  allocation). Timescale itself is neutral (same 6550 ticks; sample scaling only).

## 7. Integrity

- Frozen hashes before == after (**11/11 equal**, verified by direct JSON comparison).
- Conservation: **0 errors** across twin 4840 + pareto 1200 + cp 3200 + buf 2000 +
  ts 1200 + java-preserved 2242 rows (agg log lines, recomputed spot checks agree).
- Counts: twin 4840, pareto 1200, sweeps 3200+2000+1200, Java preserved 2242,
  spotcheck twin 80 + Java spot summaries 64 (crash rows absent from statistics by
  design — engine purity, §1).

## 8. Honest limitations + honesty lists

**Verified** (recomputed): cross-audit stats + top divergences + 2 argmin groups;
master table cells vs agg log; B pillars pooled; hash equality; row counts;
conservation zero across all files; Pareto/sweep headline numbers vs agg log lines.

**Unverified or pending:** chaotic-episode Java↔twin divergence mechanism (ep017-class
rows: java ≈5 vs twin ≈15 — observed, cause not isolated; *(dispatch-stated)* sizing
guard raise is documented memory plumbing, not re-audited here); crisis-regime claims
(brownout/compound essentially absent OOD, §4); per-regime delay means beyond
backlog/ticks (not in twin receipts).

**Not done or blocked:** Phase 5B (not started — this is the single-shot test verdict);
any test-split-informed selection (none performed; splits stayed locked until this
evaluation); B-superiority claims over Fixed-C2/DPP-C2 (contradicted, §3).

**Interpretation (labelled):** the validation A-advantage of RL (+20% vs Fixed-C2 on val)
does **not** generalize to held-out windows; the C2 allocator + simple statics generalize
better on A, and on B the C2 allocator — not RL — is the dominant factor vs classical
baselines, with RL adding no significant B gain over Fixed-C2/DPP-C2 on test (contrast
the validation attribution). NoC2 context (A3 s101 36.62/79.95) confirms the allocator,
not the learner, carries the B gap.

**Verdict:** Held-out test does **not** support RL superiority over C2 baselines
(A: RL loses broadly; B: RL ≈ Fixed/DPP-C2 within ±0.2–7% split-dependent, loses pooled;
vs classical non-C2 baselines RL+C2 wins B decisively +18–68%). Phase 5B not started.
