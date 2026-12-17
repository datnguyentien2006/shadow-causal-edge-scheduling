# AI Paper — Phase 4 Train-A Report (evidence draft)

Date: 2026-12-13. Written strictly from on-disk receipts; tables recomputed 2026-12-13
(read-only Python via `.venv_rl\Scripts\python.exe`; Tee logs decoded UTF-16LE-aware).
Items marked *(dispatch-stated)* have no log receipt located on disk during this draft.
Host budget per `.opencode/rules/qa-loop.md`: 15.7 GB RAM / 6 GB VRAM.

## 1. Process / execution

Five sequential ParamEdge-PPO trainings (SubprocVecEnv 4, balanced profile, target 350k
steps, 35-min watchdog) followed by per-seed SLA-v3 evaluations (160 rows each:
80 episodes × conditions A/B). **All five trainings were watchdog-aborted; the 350k
target was NOT reached on any seed** (host load) — effective last-eval steps and walls
from `param_edge_balanced_s*/train_meta.json` (verified):

| Seed | Wall (s) | Best val | Last curve eval | Curve (50k..) |
|---|---:|---:|---|---|
| s101 | 2100 | -60.54 | 300k | -62.57, -60.69, -60.54, -60.88, -60.83, -60.73 |
| s202 | 2102 | -60.81 | 250k | -62.37, -61.94, -60.99, -60.82, -60.81 |
| s303 | 2161 | -61.10 (@50k) | 200k | -61.10, -64.00, -63.72, -64.20 (deteriorated) |
| s404 | 2100 | -60.66 | 150k | -63.04, -60.79, -60.66 |
| s505 | 2103 | -61.02 | 250k | -62.40, -62.72, -62.73, -62.08, -61.02 |

s505 eval incident *(dispatch-stated)*: first eval attempt host-terminated at 148/160
rows, rerun interrupted by a server restart at 64/160, completed via `--resume`
(deterministic seed-0 rollouts, incremental writer) — final CSV 160 rows (verified).
Load caveat: wall clocks are load-contaminated (host contention during the sweep window);
treat as ranges, not idle benchmarks.

## 2. Step 1 — anatomy, selection, occ^4

**PLR split by link state** (new diagnostic counters): twin Python registry counters +
kernel ki[41]/[42], Java `UnitRegistry` counters `droppedOffline*/droppedOnline*`, terminal
zeroing at run end; invariant `plrOffline + plrOnline == plr` holds by construction, and
the pillar identity `slaV3 = fresh + back + 150*plrOffline + 150*plrOnline +
50*(1-backDelivered)` holds on sweep rows to **max |sum − slaV3| = 5.68e-14** (recomputed;
agg log line 12 agrees).

**Faulty-B anatomy** (`results/rl/v35_condb_anatomy.csv`, 40 eps/model, recomputed;
ctrl = slaV3 − 150·plrOffline, i.e. offline-unavoidable removed):

| Model | sla | ctrl | fresh | back | 150·off | 150·on | undel | plrOff | plrOn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lyapunov_dpp | 94.91 | 91.16 | 62.04 | 1.28 | 3.75 | 11.32 | 16.53 | .0250 | .0755 |
| lyapunov_dpp_buf (twin) | 95.06 | 91.36 | 62.49 | 1.28 | 3.71 | 11.43 | 16.16 | .0247 | .0762 |
| param_edge_s101 (duel ckpt) | 93.96 | 89.86 | 59.16 | 0.81 | 4.10 | 12.90 | 16.99 | .0273 | .0860 |
| rl_25 | 97.23 | 93.25 | 62.64 | 1.47 | 3.98 | 11.59 | 17.55 | .0265 | .0773 |

Interpretation: offline-unavoidable cost is ~3.7–4.1 pts and similar across policies
(exogenous); param's **online** pillar is worse than DPP in this anatomy subset
(12.90 vs 11.32) while its freshness pillar is better (59.16 vs 62.04).

**Checkpoint selection:** `train_duel.py` callback now scores
`-(0.4·derated + 0.6·faulty mean SLA_v3)` on an 8-episode val subset. **Honest limit:**
the subset envs are Condition A only (no COND_B kwargs in `_eval_once`), so selection does
not directly score condition B.

**occ^4 diagnostic** *(worker-run, dispatch-stated single-episode run; no script/log retained on disk)*:
single episode `v35_val_N32_faulty/ep000` CondB on the twin — occ^2 kernel sla 69.526
(plr .022036; on .015685 / off .006351) vs occ^4 local Python subclass sla 68.711
(plr .020986; on .014763 / off .006224). **Not adopted** — the occ^2 contract is unchanged
in Java/Python/kernel.

Learning-curve plateaus are in §1's table (recomputed from curve CSVs): four seeds flat
near -60.7…-61.0 after ~150k; s303 deteriorated after its 50k best (-61.10 → -64.20).

## 3. Sweep results (Step 2)

Per-seed SLA v3 (recomputed; ctrlB = B slaV3 − 150·plrOffline):

| Seed | A | B | ctrlB | plrOff B | plrOn B |
|---|---:|---:|---:|---:|---:|
| s101 | 36.16 | 82.74 | 78.60 | .0276 | .0621 |
| s202 | 36.61 | 81.07 | 77.68 | .0226 | .0647 |
| s303 | 35.75 | 106.80 | 99.39 | .0494 | .1263 |
| s404 | 36.46 | 79.71 | 76.35 | .0224 | .0618 |
| s505 | 37.07 | 80.49 | 77.10 | .0226 | .0626 |

5-seed (seed-level, recomputed): **A mean 36.41 ± 0.61 (95% CI), median 36.46, IQR 0.45**;
**B mean 86.16 ± 14.39, median 81.07, IQR 2.24** (IQR method: inclusive quartiles; the
B mean is dragged by s303).

Baselines SLA v3 A/B (recomputed from `v35_gonogo_v3.csv` + `v35_dppbuf_fixed.csv`):
DPP 45.52/79.95, DPP-buf-fixed 45.52/79.84, tuned_heuristic_v3 45.96/83.04, fifo
45.15/87.72, drr 52.44/118.28, rl_25 46.76/82.06, rl_50 46.01/83.65, rl_75 45.35/87.71,
newfirst 63.57/98.75, adaptive 44.54/81.57, bufaware 46.02/82.71, oracle_dynamic 48.92/82.50.
Oracle references: per-episode best-static **S6 (6 statics, no bufaware) 40.97/80.38**;
**S7+adaptive 40.63/78.37** (recomputed; dispatch-stated B figure 78.45 not reproduced —
method variant, immaterial to the verdict). Operative oracle_best_static for Phase4-Diag
comparisons remains the statics-7 set {newfirst, rl_25, rl_50, rl_75, fifo, drr, bufaware}
= 40.97/80.23 (Diags §3 definition).

## 4. Pillars / controllable / PLR split

Condition-B pillars, 5-seed pooled (mean ± 95% CI over seed means; recomputed, matches
`v35_sweep_agg.log` lines 14–18): fresh **50.24 ± 5.33**, back **1.48 ± 1.88**,
150·plrOffline **4.34 ± 2.17**, 150·plrOnline **11.32 ± 5.29**, undelivered **18.78 ± 10.39**;
controllable (sla − offline pillar) **81.83 ± 12.24**. Per-seed lists are in the agg log.
Faulty-B subset per seed (agg2 log, n=40: N6+N32 faulty B): s404 best (sla 93.64, ctrl
89.64), s303 worst (114.01); pooled-seed faulty-B sla 98.64 / ctrl 93.84 (agg2 line 36).

Reading: in B the controllable mass is dominated by freshness (~50) and undelivered
backlog (~19), with online drops (~11) the largest *policy-controllable* loss term after
freshness; offline drops (~4.3) are near-exogenous across policies (§2 anatomy).

## 5. Paired statistics

Ensemble = per-(episode, condition) mean over the 5 sweep seeds; paired one-sample t and
Wilcoxon signed-rank on (baseline − ensemble) diffs, Holm correction m=4 (recomputed with
scipy; matches `v35_sweep_agg2.log`):

Pooled (n=160): DPP diff **+1.450** (t p=.300, Holm .599; Wilcoxon p=.367, Holm 1.0);
tuned_v3 **+3.213** (raw t p=.0225, Holm .090; Wilcoxon .535/1.0); rl_25 **+3.124**
(.0270/.090; .431/1.0); DPP-buf-fixed **+1.392** (.321/.599; .315/1.0). No pooled
comparison survives Holm — the pooled null is driven by the A/B sign flip below.

Per-condition A (n=80): diffs DPP +9.109, tuned +9.548, rl_25 +10.346, DPP-buf +9.109 —
**all significant** (t p ≤ 1.2e-4, Wilcoxon p ≤ 6.3e-13 pre-Holm). Per-condition B (n=80):
diffs **−6.209 (DPP), −3.121 (tuned), −4.098 (rl_25), −6.325 (DPP-buf)** — **all
significant losses** (t p 3.7e-07…1.2e-02). The ensemble wins A decisively and loses B
decisively; pooling cancels them.

## 6. Regime / action diagnostics

Actions by regime, swept pooled (recomputed from sweep `act_by_regime`, A+B pooled simple
means; n = episode-regime rows across 5 seeds × 2 conditions): normal (n=800)
rb .255 / beta_occ .191 / beta_age .116; reconnect_storm (n=280) .472/.160/.074;
dc_brownout (n=40) .270/.139/.130; compound (n=10) .586/.094/.059. Crisis-regime counts
are small — brownout rb **collapses** relative to the duel checkpoint's 0.638 pooled
(§4 of Duel report), i.e. the sweep policy does not reliably raise rb in brownout.

Regime stratification honesty: sweep `regimes` JSON is non-empty on **280/800 rows**
(seed-pooled: normal/reconnect 140 rows/condition, brownout/compound **5 rows/condition**
= 1 episode × 5 seeds); delay fields are zero-filled outside normal regime — outside
normal, only `mean_backlog`/`ticks` are usable, and crisis-regime delay claims are **not**
receipt-backed in the sweep CSVs (values in agg2 log).

## 7. Export parity (Step 3)

Exported policies `models/param_edge_balanced_s{101,202,303,404,505}.json` (sizes
171.3/171.3/171.5/171.4/171.3 KB, verified on disk). Repo parity: **5 passed in 71.48 s**
(`ml/tests/export_parity_sweep.log`). Supplemental single-obs NumPy forward
(`ml/tests/export_supp_sweep.log`, latency as measured on this host): max_abs_diff
N6/N32 — s101 1.788e-07/2.384e-07 (981.2 us), s202 2.384e-07/4.172e-07 (1027.8 us),
s303 2.980e-08/5.960e-08 (1030.8 us), s404 2.384e-07/1.788e-07 (997.5 us),
s505 4.172e-07/3.576e-07 (985.7 us). All diffs < 5e-7 (float32 export tolerance).

## 8. Verdict (split A/B, no cherry-picking)

- **Condition A: robust win.** All 5 seeds (35.75–37.07) beat every baseline **and** both
  oracle references (40.97 statics-7; 40.63 S7+adaptive); paired diffs vs DPP/tuned/rl_25/
  DPP-buf all significant (Holm ≤ 2.6e-4).
- **Condition B: ensemble does NOT beat DPP-buf-fixed** (mean 86.16 / median 81.07 vs
  79.84; only s404 at 79.71 marginally beats it). Sensitivity (labelled, not headline):
  excluding s303, B mean 81.00 / median 80.78 — still loses to 79.84. Per-seed B losses to
  DPP/DPP-buf are significant (§5); s303 is a collapse outlier (plrOn .1263, undel pillar
  33.55) but even without it the B claim fails.
- **Train-B fixes required before any B-superiority claim:** (i) B-inclusive checkpoint
  scoring (selection currently A-only subset, §2); (ii) clean-load full 350k runs (no
  watchdog aborts); (iii) an s303-type collapse guard (early-stop / best-checkpoint
  fallback already partially present — s303's best was its 50k eval).

## 9. Tests + Honesty lists

Tests: `ml/tests/parity_p4traina.log` **20 passed in 2952.32 s** (incl. param_edge);
`ml/selftest_p4traina.log` exact line verified: **ALL CHECKS PASSED (2183563 hard checks,
0 warning(s))** — provenance verified 2026-12-13: drop-split sources `UnitRegistry.java`/`EdgeServerDevice.java` timestamped 12/12 16:53:48/51, built classes 17:02:52/53, and this log completed 12/12 17:38:47 with distinct sha256/temp suffix vs the Duel log — a genuine separate run AFTER the post-split build (Part F(iii) conservation ok-line present, log line 638). Narrower limitation: `SelfTest.java` itself is unchanged since 12/11 08:18 with zero `plrOffline` references and an identical hard-check count (2,183,563) to Duel, so no split-specific SelfTest assertions exist yet (the finite-buffer parity case covers the new columns);
export parity **5 passed in 71.48 s** (§7); plr unit test *(worker-run, dispatch-stated)*.

**Verified** (recomputed): all §3–§6 numbers; pillar identity 5.68e-14; anatomy table;
paired stats incl. Holm; training walls/best/curve values from metas+curves; export sizes
and both export logs; parity 20/20 summary; SelfTest PASS line.

**Unverified or pending:** Spearman-style reward alignment for Train-A (no new receipt);
occ^4 diagnostic (dispatch-stated single-episode worker run, not adopted);
s505 eval-resume determinism (dispatch-stated procedure; final CSV rows verified);
split-specific SelfTest assertions for the new offline/online columns (`SelfTest.java` unchanged since 12/11 with zero `plrOffline` references; finite-buffer parity covers the columns); idle-host training walls.

**Not done or blocked:** full 350k-step completions (watchdog-aborted, §1); B-superiority
(no-go until Train-B fixes, §8); crisis-regime evidence at scale (compound n=10 pooled
rows); Diag-phase oracle schedule contents for the 61 salvaged rows (97/158 receipt-backed).
