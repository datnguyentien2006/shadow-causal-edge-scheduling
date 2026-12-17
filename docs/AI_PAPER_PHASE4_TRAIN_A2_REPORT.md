# AI Paper — Phase 4 Train-A2 Report (evidence draft, GATE-FAIL path)

Date: 2026-12-13. Written strictly from on-disk receipts; tables recomputed 2026-12-13
(read-only Python via `.venv_rl\Scripts\python.exe`; Tee logs decoded UTF-16LE-aware).
Items marked *(dispatch-stated)* have no log receipt located on disk during this draft.
Host budget per `.opencode/rules/qa-loop.md`: 15.7 GB RAM / 6 GB VRAM.

**Outcome up front: the seed-101 B gate FAILED, so per spec the phase STOPPED — seeds
202-505 were NOT trained and Step 3 (5-seed eval/stats/exports) was NOT executed.**

## 1. Process

Single sequential training run (seed 101): ParamEdge-PPO, SubprocVecEnv 4, balanced
profile, new 250k-step target with 2700 s watchdog (`results/rl/param_edge_balanced_s101/`
— the NEW A2 run in the active results tree, not the archive). It **completed all 250k
steps** (wall 595.0 s, `aborted_watchdog=false`, `train_meta.json` verified) with best
joint val **-71.15**; the learning curve (`val_score_sla3w` at 50k intervals) reads
-71.82, -73.00, -72.74, -71.74, **-71.15** — flat, no collapse. Checkpoints on disk:
`best_model.zip` and `final_model.zip` (223,872 B each).

Gate evaluation *(dispatch-stated incident; verdict lines receipt-backed in
`v35_sweep2_gate_s101.log`)*: the best-model gate eval was interrupted by a server
restart at 88/160 rows and completed via `--resume` (incremental writer, deterministic
seed-0 rollouts); the final-model eval ran uninterrupted. Both eval CSVs are complete
(160 rows each: `results/rl/v35_sweep2_s101_{best_model,final_model}.csv`).

Archive move: the truncated Train-A run dirs (s101–s505) and their exported JSONs were
moved to `results/rl/_archived_p4_train_a_truncated/` (verified listing: five run dirs +
`models/`); the old sweep CSV receipts were left in place in `results/rl/`.

## 2. Fixes #1–3 + Spearman alignment

- **#1 Joint checkpoint scoring** (`train_duel.py`): selection score
  `-(0.4*SLA_A + 0.6*SLA_B)`, 16 rollouts per eval (same 8 val episodes × conditions A/B),
  evaluated every 50k steps — replaces the Train-A A-only subset selection.
- **#2 Observation + urgency term**: obs base 15→18 features (+max/mean/frac UP-buffer
  occupancy), W=3 stacking ⇒ discrete 58 / continuous 55 dims. ParamEdge urgency term
  upgraded in lockstep Python + kernel code 8 + Java
  (`ParamEdgePolicy.java` lines 15/46/68): `betaOcc * 20.0 * occ^4` replacing occ².
- **#3 Horizon + archiving**: target 250k steps, watchdog 2700 s; Train-A truncated
  artifacts archived (§1).
- **Reward v2.4** = v2.3 ΔΦ telescoping **+ 100·d(plrOnlineCum) + 10·mean_up(max(0, occ−0.85))**
  (queue shaping coefficient 0.002 unchanged) *(dispatch-stated formula; Spearman receipt
  below)*.
- **Spearman alignment** (receipt-backed: `spearman_a2.py/.log/.csv` exist in Temp;
  values quoted exactly from the log): **rho_A = 0.992887 (n=60)**, **rho_B = 0.979272
  (n=60)**, **rho_pooled = 0.983221 (n=120)** at those coefficients. (Train-A's pooled
  0.9903 was dispatch-stated; A2 values are on disk.)

## 3. Verification chain

Build OK *(dispatch-stated)*; SelfTest **exit 0** — exact log line verified in
`ml/selftest_p4traina2.log`: `ALL CHECKS PASSED (2183563 hard checks, 0 warning(s))`
(same count as Train-A: `SelfTest.java` unchanged, no split-specific assertions yet —
Train-A report §9). Gym tests: **29 passed in 31.78 s** (`ml/tests/gym_p4traina2.log`).
Parity: **20 passed in 609.64 s** (`ml/tests/parity_p4traina2.log`, incl. param_edge
Java-hook combo) on top of the Phase4-Prep 18/18 chain.

## 4. Seed-101 training + gate evals

Training: full 250k completed (§1); joint curve flat near -71…-73, best -71.15 at 250k.

Gate evals (full val suite, 160 rollouts each; recomputed from the sweep2 CSVs;
ctrl = slaV3 − 150·plrOffline):

| Checkpoint | A | B | ctrlB | B pillars (fresh/back/off/on/undel) | plrOff/plrOn (B) |
|---|---:|---:|---:|---|---|
| best_model | 36.66 | 79.97 | 76.66 | 52.27 / 0.72 / 3.31 / 9.38 / 14.30 | .0221 / .0625 |
| final_model | 36.66 | 79.90 | 76.60 | 52.19 / 0.75 / 3.30 / 9.36 / 14.29 | .0220 / .0624 |

best ≈ final (selection stable this time; final is even 0.07 better in B).

**Gate (on best_model): A ≤ 38.0 PASS (36.66); B ≤ 78.5 FAIL (79.97)** — verbatim from
`v35_sweep2_gate_s101.log` lines 7–8 (`GATE VERDICT (best_model): FAIL`). B is also worse
than DPP-buf-fixed (79.84) by **+0.13**.

## 5. Condition-B diagnosis

B pooled pillars, s101-best vs DPP-buf-fixed (recomputed; DPP-buf pillars from
`v35_dppbuf_fixed.csv` statics — that receipt predates the offline/online split, so its
PLR pillar is the combined 150·plr):

| Pillar (B) | s101 best | DPP-buf-fixed | Δ |
|---|---:|---:|---:|
| fresh | 52.27 | 53.81 | **−1.54 (better)** |
| back | 0.72 | 1.19 | **−0.47 (better)** |
| 150·PLR total | 12.69 (off 3.31 + on 9.38) | 11.07 | **+1.62 (worse)** |
| undelivered | 14.30 | 13.77 | +0.53 (worse) |
| **slaV3** | **79.97** | **79.84** | **+0.13** |

Other B baselines (recomputed): DPP 79.95 (fresh 53.47, back 1.22, 150·plr 11.03,
undel 14.23); tuned_v3 83.04; rl_25 82.06; fifo 87.72.

Subsets (s101-best): **B-faulty sla 94.21 / ctrl 90.23** (fresh 59.92, back 0.69, off 3.98,
on 12.99, undel 16.62) — slightly *better* than anatomy DPP-buf 95.06 / DPP 94.91.
**B-derated sla 65.74 / ctrl 63.09** (fresh 44.61, off 2.64, on 5.76, undel 11.98) vs
derated baselines DPP-buf 64.61 / DPP 65.00 — the B deficit is concentrated in derated,
where s101 freshness is comparable (44.61 vs 45.13) but online drops+undelivered cost more.

**beta_occ collapse (primary diagnosis, receipt-backed):** learned beta_occ in B is
**0.000 in every regime** (normal/reconnect/brownout/compound means all 0.000, recomputed
from `act_by_regime`); in A it is small-nonzero only outside crisis (normal 0.060,
reconnect 0.030; brownout/compound 0.000). Pooled: normal bo 0.030, reconnect 0.015,
crisis 0.000. The 20·occ⁴ rescue term therefore **never engaged** where it was designed
to matter (B, crisis), and the new occupancy observation features are likewise effectively
unused. B action means (rb/beta_age): normal .122/.676, reconnect .566/.391, brownout
(n=4) .150/.467, compound (n=1) .754/.146 — the policy substitutes beta_age for beta_occ.
Causes are **hypotheses, not established** *(labelled as such)*: exploration/credit
assignment never rewarding beta_occ exploration, vs the occ-shaping incentive (+10·occ>0.85
term) being too weak or too sparse to overcome it. Do not overclaim either cause.

## 6. Gate verdict + stopped scope

**GATE FAIL (B 79.97 > 78.5 threshold) → STOPPED per spec.** Consequently:

- Seeds 202–505: **not trained** (no `param_edge_balanced_s{202..505}` A2 runs exist).
- Step 3 (5-seed eval / paired statistics / exports): **not executed**.
  `models/param_edge_balanced_s*.json` are **absent by design** (verified: no param_edge
  JSONs in `models/`); the only such JSONs on disk are the archived Train-A copies under
  `results/rl/_archived_p4_train_a_truncated/models/`.

Recommendations for the operator decision *(recommendations, not claims)*: beta_occ
exploration floor or entropy-bonus targeting, or strengthen the occ-shaping term;
B-derated-focused selection weighting (the deficit is derated-concentrated, §5);
longer/cleaner training on an idle host before any re-gate.

## 7. Tests + Honesty lists

Tests: parity **20 passed in 609.64 s**; gym **29 passed in 31.78 s**; SelfTest exit-0
PASS line with 2,183,563 checks (§3). Spearman files exist with exact quoted values (§2).

**Verified** (recomputed): gate evals A/B + pillars + subsets; baseline B pillars and
derated/faulty subsets; beta_occ≈0 action collapse (B all-zero; A small in
normal/reconnect only); training meta/curve (250k complete, wall 595.0 s, best -71.15);
gate log verdict lines; archive listing; absence of new exports; Spearman log values.

**Unverified or pending:** occ-shaping incentive strength vs exploration failure as the
cause of the beta_occ collapse (hypotheses only, §5); gate-eval restart/resume incident
procedure *(dispatch-stated; final CSVs complete and used above)*; idle-host timing
(walls load-contaminated); split-specific SelfTest assertions for offline/online columns.

**Not done or blocked:** seeds 202–505 training (gate fail); Step 3 exports/statistics;
any B-superiority claim (B misses DPP-buf-fixed by +0.13 at n=1 seed); crisis-regime
evidence at scale (compound n=1–2 rows).
