# AI Paper — Phase 4 Train-A3 Report (evidence draft, GATE-FAIL path)

Date: 2026-12-13. Written strictly from on-disk receipts; tables recomputed 2026-12-13
(read-only Python via `.venv_rl\Scripts\python.exe`; Tee logs decoded UTF-16LE-aware).
Items marked *(dispatch-stated / code-audit)* cite file/line audits with no numeric log
receipt located on disk during this draft. Host budget per `.opencode/rules/qa-loop.md`:
15.7 GB RAM / 6 GB VRAM.

**Outcome up front: seed-101 B gate FAILED again (79.95 > 78.5) → per spec STOPPED:
seeds 202-505 not trained, Step 3 (5-seed eval/stats/exports) not executed.**

## 1. Process + incidents

Step 1 forensic first run crashed (`results/rl/forensic_a3.log`, superseded) and was
rerun to completion (`forensic_a3_rerun.log` + `v35_a3_forensic.csv`, 360 rows);
the Qn/Qb probe (`v35_a3_qnqb.csv`, 20 derated-B rows) completed alongside. The A2
s101 run dir was archived to `results/rl/_archived_p4_train_a2/` (verified: contains
`param_edge_balanced_s101/`). A3 seed-101 training then ran FULL 250k steps
(wall 548.8 s, `aborted_watchdog=false`, new run in `results/rl/param_edge_balanced_s101/`
— details §5). The verification chain was rerun after a server restart interrupted it
*(dispatch-stated)*; all receipts below are from the completed reruns. Load caveat:
host contention during the window — treat walls as ranges, not idle benchmarks.

## 2. Step-1 forensic

### Counterfactuals (frozen A2 s101 checkpoint, Condition B, 40 eps; recomputed)

| Variant | slaV3 | derated | faulty | fresh | onP (150·plrOn) | undel |
|---|---:|---:|---:|---:|---:|---:|
| base | 79.26 | 64.92 | 93.60 | 50.94 | 9.38 | 14.81 |
| bo0.25 | 78.88 | — | — | — | 9.37 | — |
| bo0.50 | 79.09 | — | — | — | 9.41 | — |
| bo0.75 | 78.94 | — | — | — | 9.43 | — |
| bo1.00 | 78.42 | 64.04 | 92.80 | 50.72 | 9.38 | 14.30 |
| bo0.8 + rb+0.05 | 79.16 | — | — | — | 9.46 | — |
| bo0.8 + rb+0.10 | 79.06 | — | — | — | 9.43 | — |
| bo0.8 + rb+0.15 | 79.14 | — | — | — | 9.48 | — |
| urgency_first | 88.09 | 71.70 | 104.48 | 59.54 | 10.03 | 14.27 |

Conclusions (receipt-backed): **(a)** forcing beta_occ up to 1.00 moves B by only −0.84
and the online-PLR pillar is flat (9.37–9.43 across bo) — the beta_occ collapse is **not**
the cause of the PLR_online gap. **(b)** urgency-first proportional allocation is far
worse (88.09) — proportional dilution is **not** the cause either. **(c)** rb bumps are
flat (79.06–79.16) — rb conservatism is **not** the cause.

### Qn/Qb anatomy (derated-B, 20 eps; recomputed)

Online send-up drops total **390,418**, at which the mean queue lengths are
**new_q = 1,968.8 vs back_q = 31.6** (buffer cap 2000): online drops are NEW-class
send-up rejections against a shared buffer almost full of Qn. Offline send-up drops
185,739; TTL drops 0/0 (packet_ttl_s=0 in these runs). Back-occupancy features/shaping
are blind to this (frac of macros with back-occ > 0.85 ≈ 0.0016 mean in the probe rows):
the binding occupancy is total (Qn+Qb), not back-only.

### beta_occ collapse audit *(code-audit, dispatch-stated with file/line refs)*

SB3 DiagGaussian policy is unsquashed (pre-clip Gaussian actions), init mean ~0
(orthogonal gain .01, bias 0), sigma=1; the env clips to [0,1] but PPO trains on the
unclipped distribution, so the beta_occ mean can drift to the 0 boundary without
gradient penalty. `ent_coef` was 0 for the param profile pre-fix (`train_duel.py`), so
nothing prices exploration of that channel. Common-mode cancellation: in the pre-A3
formula the base term `(1-betaOcc-betaAge)` makes beta_occ partly a common-mode shift
that normalized shares cancel. The bo channel is near-null in ≥75% of sampler episodes
(50% cap=inf + 25% cap=10000; only 25% cap=2000 exercises occ variation). No
index-swap/quota bug — ruled out by audit.

### DPP / DPP-buf fairness audit *(code-audit, dispatch-stated)*

Telemetry is **exactly the same** shadow views for DPP and DPP-buf (300 ms delay, 2%
loss, blind-when-down; `eval_p4prep`/`eval_p4diag` allocate on shadow views via the twin
`_do_tick`); DPP-buf's capacity read is static config mirrored in context, not live
queues; no forbidden-field reads found. The **only** asymmetry is cadence: DPP
recomputes its parameters per tick (10 Hz) vs RL macro params refreshed every 5 ticks
(2 Hz), allocation per-tick in both. The gate threshold therefore stays 78.5 vs per-tick
DPP-buf-fixed 79.84, with cadence disclosed as the remaining structural difference
(hypothesis for the residual gap, labelled as such in §6).

## 3. Step-2 fixes + Spearman

Applied in lockstep Python + kernel + Java *(code-audit; Java sites verified on disk
2026-12-12: `ParamEdgePolicy.java` lines 15/46/68)*:

- **Additive decoupling**: `w = 1.0 + betaOcc·20·occ^4 + betaAge·log1p(age)/4` (the
  `max(0,1-bo-ba)` base term removed; allocation occupancy stays **back-occ**).
  bo=ba=0 ⇒ uniform weights (backward compatible).
- **Total-occupancy vision**: obs[15..17] and the reward `occ_excess` term redefined to
  TOTAL shadow occupancy (Qn+Qb)/cap (Step-1 §2 finding).
- **occ_coef tuned 10 → 5** by Spearman (Temp logs verified on disk): at 10,
  rho_A 0.992887 / rho_B 0.926646 (**FAIL**) / pooled 0.981249 (`spearman_a3.log`);
  at 5, rho_A 0.992887 / rho_B **0.957155** / pooled **0.982992** (`spearman_a3_occ5.log`;
  `spearman_a3.py/.csv` also present).
- **Exploration**: `ent_coef=0.01` for param profile, Gaussian action bias centered at
  0.5 with log_std=-0.5 (`train_duel.py`), `imperfect_prob=0.80` *(code-audit)*.

## 4. Verification chain

Build OK *(dispatch-stated)*; SelfTest **exit 0** — exact line verified in
`ml/selftest_p4traina3.log`: `ALL CHECKS PASSED (2183563 hard checks, 0 warning(s))`
(count unchanged: `SelfTest.java` unchanged since Train-A, no split-specific assertions).
Gym: **29 passed in 42.11 s** (`ml/tests/gym_p4traina3.log`). Parity: **20 passed in
708.32 s** (`ml/tests/parity_p4traina3.log`, incl. param_edge Java-hook combo; the
(0.5, 0.8, 0.2) combo is unaffected by the decoupling — positive weights, non-binding
caps there, Train-A2 report §3).

## 5. Gate training + evals + beta_occ

Training (recomputed from meta/curve): FULL 250k, wall 548.8 s, `aborted_watchdog=false`,
best joint **-70.83** at 150k (curve `val_score_sla3w`: -71.09, -71.26, **-70.83**,
-71.32, -71.57 — flat, stable selection).

Gate evals (160 rollouts each; recomputed; ctrl = slaV3 − 150·plrOffline):

| Checkpoint | A | B | ctrlB | B pillars fresh/back/off/on/undel | plrOff/plrOn (B) |
|---|---:|---:|---:|---|---|
| best_model | 36.62 | **79.95** | 76.67 | 52.39 / 0.74 / 3.29 / 9.34 / 14.19 | .0219 / .0623 |
| final_model | 36.64 | 80.93 | 77.54 | 53.15 / 0.70 / 3.38 / 9.53 / 14.16 | .0226 / .0636 |

Subsets (best): B-derated 65.92 (ctrl 63.30), B-faulty 93.99 (ctrl 90.04).

**beta_occ NOW engages** (recomputed from `act_by_regime`, best_model): B normal
bo **.102** (rb .496, ba .828), B reconnect bo **.137** (rb .733, ba .796), B brownout
bo .038 (n=4), B compound bo .121 (n=1); A normal bo .457, A reconnect bo .474.
The ≥0.05 reconnect gate criterion passes in both conditions — engagement is real but
small in B, and B remains essentially unchanged vs A2 (79.97).

## 6. Diagnosis vs DPP-buf-fixed

B pillars, A3-best vs DPP-buf-fixed (recomputed; DPP-buf receipt predates the PLR split,
so its PLR pillar is combined 150·plr = 11.07):

| Pillar (B) | A3 s101 best | DPP-buf-fixed | Δ |
|---|---:|---:|---:|
| fresh | 52.39 | 53.81 | **−1.42 (better)** |
| back | 0.74 | 1.19 | **−0.45 (better)** |
| 150·PLR total | 12.63 (off 3.29 + on 9.34) | 11.07 | **+1.56 (worse)** |
| undelivered | 14.19 | 13.77 | +0.42 (worse) |
| **slaV3** | **79.95** | **79.84** | **+0.11** |

B is essentially unchanged vs A2 (79.97) despite beta_occ engagement and total-occ
vision ⇒ allocation/observation channels are **not causal at this token scarcity** (the
Step-1 counterfactuals already showed bo/rb/urgency perturbations move B by <1 pt).
Remaining hypotheses, labelled *(not established)*: per-tick DPP cadence vs 2 Hz RL
macro refresh (§2 fairness audit); Qn-drain allocation via Phase-2 NEW FIFO-global vs
edge-aware new grants; a token-scarcity floor that both controllers hit in faulty B.

## 7. Gate verdict + stopped scope

Gate (best_model): full-250k **PASS**, A ≤38.0 **PASS** (36.62), beta_occ ≥0.05 reconnect
**PASS** (.137 B / .474 A), **B ≤78.5 FAIL (79.95)** — and +0.11 vs DPP-buf-fixed 79.84.
**VERDICT: FAIL → STOPPED per spec.**

- Seeds 202–505: **not trained**.
- Step 3 (5-seed eval / paired stats / JSON exports): **not executed**;
  `models/param_edge*.json` absent by design (verified: none in `models/`).

Recommendations for the operator decision *(recommendations only, no new claims)*:
per-tick or 2-tick macro cadence for the param policy; edge-aware NEW-drain allocation in
Phase 2; or accept the B≈DPP plateau and re-scope the claim to Condition A + freshness.

## 8. Tests + Honesty lists

Tests: parity **20 passed in 708.32 s**; gym **29 passed in 42.11 s**; SelfTest exact
PASS line with 2,183,563 checks (§4). Spearman occ5 log receipt-backed (§3).

**Verified** (recomputed): forensic counterfactual table + Qn/Qb lens (390,418 online
drops; new_q 1968.8 vs back_q 31.6; TTL 0); gate evals/pillars/subsets; beta_occ regime
table incl. B all-regime engagement; training meta/curve (250k complete, 548.8 s,
best -70.83); Spearman occ10-fail/occ5-pass values from Temp logs; archive listing;
absence of exports; test-log summaries.

**Unverified or pending:** collapse-audit mechanisms (SB3 boundary drift, common-mode
cancellation, sampler cap mix — code-audit/dispatch-stated, §2); DPP cadence hypothesis
for the residual B gap (labelled hypothesis, §6); occ-shaping incentive strength at
coef 5 beyond the Spearman receipt; idle-host timing.

**Not done or blocked:** seeds 202–505 and Step 3 (gate fail); B-superiority claim
(B misses both the 78.5 gate and DPP-buf-fixed at n=1 seed); crisis-regime evidence at
scale (compound n=1–2 rows); split-specific SelfTest assertions for offline/online drops.
