# AI Paper — Phase 4 Duel Report (evidence draft)

Date: 2026-12-12. Written strictly from on-disk receipts; SLA-v3 tables recomputed 2026-12-12
(read-only Python via `.venv_rl\Scripts\python.exe`; parity/selftest logs decoded UTF-16LE
aware). Items marked *(dispatch-stated)* have no log receipt located on disk during this
draft. Host budget per `.opencode/rules/qa-loop.md`: 15.7 GB RAM / 6 GB VRAM.

## 1. Process / execution

Two sequential PPO trainings (SubprocVecEnv 4 envs, sampler 75% imperfect — balanced
profile, seed 101, 250k-step budget; `train_meta.json` in each run dir, verified):

| Run | Outcome | Wall | Best val (subset) |
|---|---|---:|---:|
| `duel_meta6_k5_s101` (discrete meta-policy) | **watchdog-aborted** at ~200k/250k steps (`aborted_watchdog=true`; learning curve ends at 200,000 steps, elapsed 1443.3 s; log: "watchdog 1500s exceeded") | 1705.9 s | -103.48 (at 100k) |
| `duel_paramedge_k5_s101` (ParamEdge-PPO) | completed 250k steps | 1490.4 s | -98.84 |

Eval receipts (160 rows each, n=80/condition, recomputed): `results/rl/v35_duel_{meta6,param}_{best,final}.csv`;
train logs `results/rl/duel_{meta6,param}.log` agree with the metas. Load caveat: a VALORANT
process was present during much of the run window *(dispatch-stated)* — wall clocks are
load-contaminated and must not be read as idle benchmarks (§5).

## 2. DPP-buf bug fix

Disclosure carried from Phase4-Diag: gonogo-v3 `lyapunov_dpp_buf` rows were **inert** —
verified bit-identical to `lyapunov_dpp` on 160/160 rows because a buffer-capacity
attribute was unwired. Fixed receipt `results/rl/v35_dppbuf_fixed.csv` (160 rows,
recomputed): SLA v3 **A 45.52 / B 79.84** vs DPP 45.52 / 79.95. In condition A the buffer
is infinite, so the fixed policy is identical to DPP by construction (differs on 80/160
rows = the B rows); in B the correctly-wired buffer awareness buys 0.11 points.

## 3. ParamEdge design

Policy `param_edge` (kernel code 8 in the twin; Java hook in
`sim/src/backfill/policy/ParamEdgePolicy.java`): quota = min(tok, floor(rb·tok+0.5)) of the
tick budget is split across connected backlog edges proportionally to
`w_i = max(0,1-betaOcc-betaAge) + betaOcc·occ_i^2 + betaAge·log1p(age_b_i)/4`
(occ from buffer occupancy, age from head generation time), largest-remainder allocation
capped per edge at its backlog; remainder flows to new data (oldest-first), then backfill
spillover. Java system props: `-Dbackfill.paramEdgeRb/-Dbackfill.paramEdgeBetaOcc/
-Dbackfill.paramEdgeBetaAge` (defaults 0.5/0/0), set statically by RunMain.

Equivalence receipts: `ml/tests/parity_p4duel.log` — **20 passed in 2800.65 s** (15 ideal
combos + imperfect[fifo/ratelimit] + finite_buffer_ttl + **param_edge** + bufaware),
including the Java hook parity combo for param_edge (1 combo) on top of the Phase4-Prep
18/18 chain. Twin label: Verified High-Fidelity Surrogate.

Alignment fix (bf-qa-code findings: sumW=0 fallback; capped-excess remainder
pre-cap vs post-cap): Python `ParamEdgePolicy` (`ml/env/backfill_twin.py` line 784,
POST-CAP remainder at line 871) and kernel code 8 (lines 2061/2072/2145) are now aligned
to Java `ParamEdgePolicy.java` lines 76-105 **exactly** on both edge semantics:
`alloc_i = min(floor(raw_i), backCount_i)`, `rem = quota - used`, one +1 pass by
fractional part desc / edgeIndex asc, and equal weights when totalW <= 0. Hand-computed
capped-excess and fallback cases pass in the `test_gym_env` param tests (9 passed)
*(dispatch-stated test run; alignment sites verified on disk 2026-12-12)*. The parity
combo (rb=0.5, betaOcc=0.8, betaAge=0.2) is unaffected by the fix — there weights are
positive and caps non-binding, so the pre-fix divergence existed only in degenerate
capped/zero-weight corners and could not change that combo's outcome.

## 4. Reward v2.3 alignment

Training reward is the ΔΦ telescoping of SLA v3 pillars (fresh / backfill / loss terms of
Phase4-Diag §2; drop counters from simulator truth, reward-side only — observations stay
blind/causal). Alignment evidence: Spearman correlation between reward-sum and SLA v3
**rho = 0.9903, n = 120** *(dispatch-stated: primary session output, script at
`C:\Users\USER\AppData\Local\Temp\opencode\spearman.py`; no log file on disk — labelled
dispatch-stated, not receipt-backed here)*. History in brief *(dispatch-stated)*: v2.1
failed by volume-weighting (large-backlog episodes dominated the gradient); v2.2 failed by
per-regime normalization artifacts; v2.3's telescoped ΔΦ fixed both.

## 5. Speed

Env stepping (Diag bench, warm K=5 rollouts, *(dispatch-stated primary receipts, load
caveat as §1)*): N32 A 2.04 s/ep, N32 B 1.72 s, N6 A 1.20 s, N6 B 1.49 s (~640–1089
macro-steps/s). The hard gate <1.5 s/ep passes at N6 and fails at N32 — the Duel trainings
nevertheless ran (4× SubprocVecEnv ≈ 1490–1706 s walls, §1 receipts); treat N32 wall
clocks as load-contaminated ranges, not idle benchmarks.

## 6. Duel results

### Overall SLA v3 (recomputed from duel + baseline CSVs; n=80/condition, lower better)

| Policy | A | B |
|---|---:|---:|
| **param_best** | **35.74** | **79.60** |
| param_final | 36.67 | 81.13 |
| meta6_best | 38.21 | 90.70 (PLR 12.94%) |
| meta6_final | 39.43 | 101.35 (PLR 17.16%) |
| oracle_best_static (statics-7) | 40.97 | 80.23 |
| oracle_dynamic (Diag greedy) | 48.92 | 82.50 |
| fifo | 45.15 | 87.72 |
| DPP | 45.52 | 79.95 |
| DPP-buf-fixed | 45.52 | 79.84 |
| tuned_v3 | 45.96 | 83.04 |
| rl_75 | 45.35 | 87.71 |

### Behavior diagnostics (recomputed)

- **Meta6 usage (best)**: macro-action counts per episode (mean totals ≈1310). A:
  drr **73.1%**, rl_75 **25.2%**, rl_50 **1.6%**, fifo/newfirst ≈0.1%. B: drr 72.5%,
  rl_75 24.8%, rl_50 2.8%. Switches/min: A **2.90**, B **8.18** — the meta-policy mostly
  park on DRR in A and chatters in B, where its PLR (12.94%) sinks it below DPP.
- **Param actions by regime (param_best; A+B-pooled simple means of `act_by_regime`
  [rb, beta_occ, beta_age]; n: normal 160 episode-regime rows, reconnect 56, brownout 8,
  compound 2 — crisis counts are SMALL)**:

| Regime (pooled n) | rb | beta_occ | beta_age |
|---|---:|---:|---:|
| normal (160) | 0.212 | 0.160 | 0.085 |
| reconnect_storm (56) | 0.459 | 0.221 | 0.059 |
| dc_brownout (8) | 0.638 | 0.136 | 0.006 |
| compound (2) | 0.876 | 0.129 | 0.000 |

  param_final for contrast: rb 0.505/0.742/0.750/0.958, beta_occ 0.086/0.186/0.379/0.501
  (same regime order). The learned controller ramps rb with crisis severity and leans on
  occupancy weighting in reconnects; beta_age stays near zero except in normal regime.
- **Regime backlog (unweighted episode-regime means from duel `regimes` JSON; n=28
  normal/reconnect, n=1 brownout, n=1 compound per condition — crisis means are
  single-episode values, treat as anecdotal)**: param_best A normal backlog 7,417 /
  reconnect 7,986 / brownout 45,470 / compound 39,613; B 11,436 / 11,950 / 25,230 / 23,657.
  meta6_best is within noise of these (A 7,654/8,289/45,470/39,613; B 10,841/11,196/
  24,746/23,102). Note: duel `regimes` delay fields are zero-filled outside normal regime
  (emit limitation) — per-regime delay comparisons for reconnect/crisis are not
  receipt-backed in the duel CSVs; Phase4-Diag gonogo receipts carry those delays.

## 7. Verdict: GO — ParamEdge-PPO as the 5-seed winner architecture

**GO**: param_best beats oracle_best_static (statics-7) in A by ~13% (35.74 vs 40.97) and
edges out DPP-buf-fixed/DPP in B (79.60 vs 79.84/79.95), while meta6 fails in B vs DPP
with high PLR (90.70 at 12.94% PLR; final checkpoint worse at 101.35/17.16%). ParamEdge
is the architecture to take into the 5-seed sweep.

Caveats, explicitly: **1 seed** (101) only; meta6 comparison is against a
watchdog-aborted 200k run (its best checkpoint may understate a completed run); B margins
over DPP are small (0.24 points over DPP-buf-fixed, 0.35 over plain DPP); crisis-regime behavior rests on
n=2 pooled compound rows (and n=8 brownout) — do not over-claim brownout competence.

## 8. Tests + Honesty lists

Tests (receipts on disk): `ml/tests/parity_p4duel.log` **20 passed in 2800.65 s**
(incl. param_edge Java-hook parity, bufaware, imperfect, finite_buffer_ttl);
`ml/selftest_p4duel.log`: **ALL CHECKS PASSED (2183563 hard checks, 0 warning(s))** —
count verified from the log line itself this draft; heap override per run.ps1 convention
(-Xmx6g) applies as in prior phases.

**Verified** (recomputed): all §6 tables and diagnostics; training walls/best values from
`train_meta.json` + logs (meta6 aborted 1705.9 s / -103.48; param completed 1490.4 s /
-98.84); DPP-buf inert 160/160 + fixed means; parity 20/20 log summary; SelfTest
2,183,563-check PASS line.

**Unverified or pending:** Spearman rho=0.9903 (dispatch-stated, no log file); idle-host
speed (all walls load-contaminated, VALORANT present); N32 <1.5 s/ep gate still failed in
Diag bench (dispatch-stated); per-regime duel delays outside normal regime (zero-filled).

**Not done or blocked:** 5-seed sweep (this report is its GO gate, not its execution);
meta6 completion to 250k; crisis-regime evidence at scale (n=2 compound rows pooled).
