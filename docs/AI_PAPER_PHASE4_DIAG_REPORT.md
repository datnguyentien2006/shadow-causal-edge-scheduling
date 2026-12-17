# AI Paper — Phase 4 Diagnostics Report (evidence draft)

Date: 2026-12-12. Written strictly from on-disk receipts; SLA-v3 tables recomputed 2026-12-12
(read-only Python via `.venv_rl\Scripts\python.exe`; parity logs UTF-16LE decoded explicitly).
Items marked *(dispatch-stated)* come from primary/impl-a run summaries with no log receipt
located on disk during this draft. Host budget per `.opencode/rules/qa-loop.md`:
15.7 GB RAM / 6 GB VRAM.

## 1. Recovery / process

The v35 gonogo-v3 evaluation suffered a ~6 h crawl *(dispatch-stated)*. Root causes as
diagnosed by the primary *(dispatch-stated)*: (i) linear volume × Python-path oracle/DPP/
tuned runs (each Python-path episode is tens of seconds, §5); (ii) orphan-process CSV
truncation by an emit bug plus concurrent writers; (iii) restart cancellations. Salvage +
resume produced the final receipt **`results/rl/v35_gonogo_v3.csv` — 1918 data rows**
(verified 2026-12-12).

On-disk evidence of the restart sequence: six v3 run logs (original + five restarts) coexist in `results/rl/`
(`v35_gonogo_v3.log`, `v3b`, `v3c`, `v3d`, `v3e`, `v3f`; the earlier `v35_gonogo.log`
belongs to the Phase4-Prep run and ends with its own DONE line). Residual defects in the
final CSV, all verified:

- **2 oracle rows missing** (1920 expected − 1918): `oracle_dynamic_switch` has n=79 per
  condition — missing `(A, v35_val_N32_faulty/ep004)` and `(B, v35_val_N6_faulty/ep010)`.
  *(Dispatch attributed one missing row, ep010-N6faulty-B, to a `seg_by_pol` resume
  limitation; the receipt shows the ep004-N32faulty-A row is likewise absent.)*
- The **`schedule` column is present in the header; schedules are receipt-backed for
  **97 oracle rows** (non-empty schedule JSON: 48/79 in A, 49/79 in B - recount verified
  2026-12-12) and missing for 61 oracle rows (pre-fix salvaged rows from the old emit);
  statics rows have empty schedule by design (Section 3).
- Archived aborts remain quarantined per `results/rl/_aborted_p35_stage2/README.txt`
  (verified): Phase-3.5 Stage-2 gate runs aborted 2026-12-10; `meta35` complete (350k
  steps), `cont35` incomplete; "must not be used as Phase 4-Prep results".

## 2. SLA v3 design + calibration

Exact formula (`ml/env/backfill_twin.py` lines 4307–4309; mirrored by
`_sla_v3_from_metrics` in `ml/tests/test_gym_env.py` lines 458–462):

```
SLA_v3 = newMean/0.5 + newP95/2.0 + 25*freshSloMissRate
       + backMean/30 + backP95/60 + drainMean/30
       + 150*PLR + 50*(1 - backDelivered)
```
(backlogPeak is diagnostic-only in v3 — line 4304 comment.)

Why v2 failed *(dispatch-stated diagnosis, arithmetic verified against receipts)*:
v2's `0.01*peak` term contributes ≈620 points (0.01 × ~62k brownout backlog peak, §6) on
~300-point scores — an uncontrollable dilution: no policy can move the exogenous peak, yet
it dominates between-model differences. The fresh-data pillar was <3% of v2 (fresh delays
enter v2 only through the raw means, with no SLO-miss term at all).

Per-packet drop math *(dispatch-stated calibration)*: v2 `1000*PLR` prices one dropped
packet at 1000/500k ≈ the cost of delivering it at ~500 s delay — too cheap relative to
the observed 40–170 s brownout delays, so B (dropping) scored better than A. v3 prices a
drop at 150/500k per packet against a delivering packet's delay-D contribution of roughly
D/500k × (pillar coefficients 1/30+1/60+… for backfill, 1/0.5+1/2 for fresh) — drops are
now priced above typical delivered delays.

Empirical ordering check (recomputed from `v35_gonogo_v3.csv`): **every model's B mean
exceeds its A mean under v3, with no exception** — including newfirst (**A 63.57 → B 98.75**,
the v2 exception is gone). Paired per-episode B>A fraction: **838/958 = 87.5%** (statics +
oracle rows paired by model+episode).

Dimensionless pillars:

| Pillar | Terms | Scale |
|---|---|---|
| Fresh | newMean/0.5 + newP95/2.0 + 25·freshSloMissRate | fresh delay in units of 0.5 s; SLO-miss rate ×25 |
| Backfill | backMean/30 + backP95/60 + drainMean/30 | delays in units of 30–60 s |
| Loss | 150·PLR + 50·(1−backDelivered) | per-packet drop + undelivered-backlog prices |
| Diagnostic (excluded) | backlogPeak | printed, not scored |

## 3. True dynamic oracle

Method *(dispatch-stated; code in `ml/eval_p4diag.py` oracle sections, twin
`segment_stats` at `backfill_twin.py` line 4337)*: 30 s segments; greedy schedule built
from static segment costs (including segment P95 / fresh-miss / drops); the chosen
segment-policy schedule is then executed as a realizable kernel switch plan. Metric
identity to the Python `RouterPolicy` was verified on 1 episode (34/34 keys identical)
*(dispatch-stated - no receipt log located)*. The CSV `schedule` column is receipt-backed for 97/158 oracle rows (48/79 A,
49/79 B; Section 1), missing for the 61 salvaged pre-fix rows.

**Honest result: the dynamic oracle UNDERPERFORMS best-static under SLA v3** (recomputed
means; operative definition - oracle_best_static = per-episode minimum SLA_v3 over exactly these 7 statics {newfirst, rl_25, rl_50, rl_75, fifo, drr, bufaware} (`ml/eval_p4diag.py` line 211 statics list), averaged over 80 episodes/condition; adaptive / lyapunov_dpp / lyapunov_dpp_buf / tuned_heuristic_v3 are NOT in the min-set):

| Condition | dynamic oracle | oracle_best_static (statics-7) | best fixed policy overall (heuristic, not in min-set) / best in-set static |
|---|---:|---:|---|
| A | 48.92 | 40.97 | adaptive 44.54 (best fixed policy overall; heuristic, excluded from min-set) / fifo 45.15 (best in-set static) |
| B | 82.50 | 80.23 | DPP 79.95 (best fixed policy overall; heuristic, excluded from min-set) / rl_25 82.06 (best in-set static) |

Greedy segment-cost scheduling is therefore **not a true upper bound**: segment costs
measured under static runs do not compose under switching, because queue state, drain
timers, reservoir/RNG state, and RR/DRR cursor/deficit state carry across segment
boundaries — switching discards e.g. DRR deficit and RR cursor progress. Regime evidence
(recomputed, normal regime, unweighted episode-regime means): the oracle's normal-regime
back_mean in A is **60.45** vs fifo **11.99** (n=79/80) — the greedy schedule picks
fresh-heavy policies in normal segments (cheap fresh segment costs), starving backfill
whose cost lands in later segments. (Dispatch-stated values 73.6/46.9 could not be
reproduced under this aggregation; direction and mechanism are the same.)

## 4. Buffer-aware policy

`bufaware` overall (§6): **A 46.02, B 82.71** vs rl_50 **46.01 / 83.65** — statistically
neutral vs the plain 50% proportional policy on this val set (occupancy ordering helps B
by ~0.9, costs ~0.0 in A).

**DPP-buf inert-bug disclosure + fix:** the `lyapunov_dpp_buf` rows inside
`v35_gonogo_v3.csv` are **inert/buggy** — verified bit-identical to `lyapunov_dpp` on
**160/160 rows** (a buffer-capacity attribute was not wired). Superseded by
`results/rl/v35_dppbuf_fixed.csv` (160 rows, verified): recomputed SLA-v3 means
**A 45.52, B 79.84** vs DPP 45.52 / 79.95 (fixed rows differ from DPP on 80/160 rows —
the B rows). Buffer-awareness on top of DPP is thus ~neutral in A, +0.11 in B.

## 5. Speed

Env warm K=5 rollouts *(dispatch-stated primary receipts)*: N32 A **2.04 s/ep**, N32 B
**1.72 s**, N6 A **1.20 s**, N6 B **1.49 s** (~640–1089 macro-steps/s). Against the locked
hard gate **<1.5 s/ep**: N6 passes, **N32 fails → the training precondition STILL FAILS at
N32** (improved from 3.05–3.30 s/ep in Phase4-Unlock, still above gate).
Kernel-vs-python equivalence: 32-key spot check *(dispatch-stated, §3)*; Java↔twin parity
receipts below use twin walls 19.72–41.60 s/ep in `parity_p4diag.log` (load-dependent) —
no idle-host kernel benchmark receipt exists on disk.

## 6. Go/No-Go v3 tables

Overall SLA v3 by model × condition (recomputed from `v35_gonogo_v3.csv` `slaV3` column;
n=80/cell except oracle n=79; lower better):

| Model | A | B |
|---|---:|---:|
| adaptive | **44.54** | 81.57 |
| fifo | 45.15 | 87.72 |
| rl_75 | 45.35 | 87.71 |
| lyapunov_dpp | 45.52 | **79.95** |
| tuned_heuristic_v3 | 45.96 | 83.04 |
| rl_50 | 46.01 | 83.65 |
| bufaware | 46.02 | 82.71 |
| rl_25 | 46.76 | 82.06 |
| oracle_dynamic_switch | 48.92 | 82.50 |
| drr | 52.44 | 118.28 |
| newfirst | 63.57 | 98.75 |
| oracle_best_static (derived, statics-7) | 40.97 | 80.23 |

Note: oracle_best_static uses exactly the 7 statics {newfirst, rl_25, rl_50, rl_75, fifo, drr, bufaware} (Section 3 definition); adaptive (A 44.54) is the best fixed policy overall in A but a heuristic excluded from the min-set by definition.

Tuned retune under v3 (`v35_tune_v3.csv`, 160 rows; `tuned_best_config_v3.txt` =
`tuned:0.5:0.9:30.0`): best tune-subset mean slaV3 **13.93** (n=20; 0.7:0.9:30.0 tied at
13.93, 1.05 variants 14.34) — recomputed.

PLR / goodput / backDelivered / freshSloMissRate (recomputed means; A PLR = 0 for all):

| Model | B PLR | B goodput | B backDeliv | A freshMiss | B freshMiss |
|---|---:|---:|---:|---:|---:|
| lyapunov_dpp | 7.35% | 0.9079 | 0.7153 | 0.3816 | 0.9033 |
| adaptive | 7.60% | 0.9063 | 0.6509 | 0.3600 | 0.8756 |
| rl_25 | 7.66% | 0.9048 | 0.6887 | 0.3312 | 0.8955 |
| bufaware | 7.87% | 0.9018 | 0.7206 | 0.3750 | 0.9039 |
| tuned_heuristic_v3 | 7.83% | 0.9020 | 0.7015 | 0.3546 | 0.9053 |
| rl_50 | 8.10% | 0.8993 | 0.7174 | 0.3750 | 0.9051 |
| fifo | 8.64% | 0.8921 | 0.6874 | 0.3855 | 0.9164 |
| rl_75 | 8.88% | 0.8896 | 0.7229 | 0.3830 | 0.9121 |
| newfirst | 9.97% | 0.8783 | 0.4090 | 0.1933 | 0.8576 |
| drr | 18.55% | 0.7960 | 0.3733 | 0.1874 | 0.4601 |
| oracle_dynamic_switch | 8.02% | 0.9008 | 0.6348 | 0.2499 | 0.8304 |

Regime-stratified highlights (unweighted means over episode-regime rows; recomputed):
brownout/compound catastrophic for ALL models — mean backlog A compound **62,991** /
dc_brownout **63,286** (n=48 rows each), B compound **15,947** / dc_brownout **19,623**
(n=64/52); DPP degrades in brownout backfill (Phase4-Prep receipts, carried); oracle
normal-regime backfill starvation (§3).

## 7. Verdict: NO-GO for 5-seed RL as-is

**NO-GO.** Two independent blockers, both receipt-backed: (1) the <1.5 s/ep hard gate
still fails at N32 (1.72–2.04 s/ep, §5); (2) under SLA v3 the action space barely
discriminates — DPP / rl_75 / fifo / adaptive cluster within ~1–3% in A (44.54–45.52)
and the greedy dynamic oracle underperforms best-static, so the prestigious "beat the
oracle" framing is illusory with greedy switching (§3).

Concrete unlock criteria for the next phase:

- Kernel <1.5 s/ep at N32 via a heap-dispatch profile round — or an explicit decision to
  accept ~2 s/ep with reduced step budgets.
- Oracle headroom, if it must be proven: beam search with snapshot/restore over segments
  (segment-cost greedy is not an upper bound, §3).
- Reward already aligned to SLA v3 pillars in `gym_env.py` (drop_coef path, §2) — keep
  byte-identical between training reward and eval SLA v3.
- Fix the emit path (schedule column dropped for the 61 salvaged pre-fix oracle rows, §1) and make resume
  row-complete (seg_by_pol limitation dropped 2 oracle rows).

## 8. Tests summary + Honesty lists

Tests (receipts on disk unless marked):

- Java↔twin parity: **18/18 combos** across `parity_p35.log` + `parity_p4prep_fix.log` +
  `parity_p4prep_missing.log` + `parity_p4prep_ideal9.log` (Phase4-Prep chain), plus the
  new **`parity_p4diag.log`: 19 passed in 654.25 s** (adds `parity_bufaware`,
  imperfect[fifo/ratelimit], finite_buffer_ttl; walls 19.72–41.60 s/ep). Gate ≤1% means /
  ≤2% p95/p99; logs print no p95 diffs.
- Java SelfTest: `ml/selftest_p4prep5.log` receipt (**1,855,288 checks PASS, 0 warnings**,
  prep-phase run at `-Xmx6g` override) — **predates `bufaware` registration**; a Diag-phase
  SelfTest rerun is pending primary sequential verification (no build run in this phase).
- Kernel-vs-python 32-key equivalence and env speed numbers: dispatch-stated (§3, §5).

**Verified** (recomputed from receipts): all §6 tables; paired B>A 87.5% + newfirst
63.57→98.75; DPP-buf inert 160/160 and fixed means 45.52/79.84; tune_v3 best
0.5:0.9:30.0 (13.93); 1918-row receipt with 2 missing oracle rows and schedule JSON present on 97/158 oracle rows (61 salvaged rows missing it)
six v3 restart logs; formula at `backfill_twin.py:4307`.

**Unverified or pending:** speed-gate benchmark log (dispatch-stated numbers only);
idle-host kernel timing; Diag-phase SelfTest rerun; oracle schedule contents for the 61 salvaged rows (column absent on those rows; present on 97 receipt-backed rows); RouterPolicy 34/34-key identity (dispatch-stated, 1 episode).

**Not done or blocked:** RL training (NO-GO, §7); beam-search oracle; emit-path fix;
N32 <1.5 s/ep kernel round. Risks: greedy-oracle illusions if segment-cost switching is
reused as an upper bound; test-pool DC still realizes no brownout spikes (median u=0,
Phase4-Prep receipts) so brownout claims rest on val.

