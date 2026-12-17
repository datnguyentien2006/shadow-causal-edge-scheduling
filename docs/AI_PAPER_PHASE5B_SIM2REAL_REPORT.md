# AI Paper — Phase 5B Sim-to-Real Report (evidence draft)

Date: 2026-12-16. Written strictly from on-disk receipts; tables recomputed 2026-12-16
(read-only Python via `.venv_rl\Scripts\python.exe`; Tee logs decoded UTF-16LE-aware).
Items marked *(dispatch-stated / code-audit)* cite audits or run summaries with no
numeric log receipt located on disk during this draft. **Validation-only: held-out test
splits remained locked until the Phase-5A single-shot evaluation; this report adds
mechanistic forensics + a WSL2 testbed campaign on synthetic 30 s schedules.**

**Wall-clock accounting (no invented total):** campaign v2 background wall **1454 s**
including its archive step *(dispatch-stated)*; spot-check and twin-mirror runs are
separate components with per-row walls in their CSVs (twin mirror wall_s range 0.071-0.76 s/row over 45 rows,
`results/p5b/twin_mirror_results.csv`). Phase 5B total = sum of those components as
logged, not a single measured number.

## 1. Phase-5A mechanistic forensics addendum

### Q1 — RL validation-A win → test-A loss (recomputed from CSVs)

Validation CondA pillars (recomputed; RL = 5-seed ensemble pooled rows):

| Policy | sla | fresh | back | undel |
|---|---:|---:|---:|---:|
| RL ensemble | 37.99 | 32.73 | 0.64 | 4.62 |
| fifo | 45.15 | 38.73 | 1.29 | 5.13 |
| DPP-buf-fixed | 45.52 | 39.29 | 1.18 | 5.05 |
| Fixed-C2 | 47.53 | 38.77 | 1.43 | 7.32 |
| DPP-C2 | 47.14 | 40.76 | 1.21 | 5.17 |

Held-out test CondA (twin, recomputed): RL 36.27 [fresh 34.38 / back 0.78 / undel 1.11]
vs fifo 33.24 [30.93/1.04/1.26], Fixed-C2 34.93 [31.89/1.35/1.69],
DPP-C2 35.99 [34.04/0.90/1.05], DPP-buf 33.23 [31.26/—/1.04].

**Decomposition (RL − Fixed-C2): val −9.54 (fresh −6.05, undel −2.70) → test +1.34
(fresh +2.49, undel −0.58).** The freshness advantage reverses sign OOD and the
undelivered advantage collapses. Actions show no gross collapse (val-normal
rb/bo/ba .334/.532/.545 pooled vs test-normal .372/.495/.548 recomputed) — the policy
behaves similarly; the *environment* (fresh windows) differs. Reconnect actions on test
are **unmeasured**: twin `act_*_reconnect_storm` columns are all-NaN because the twin
replay's regime_at never labels reconnect at macro steps (recomputed: n=1100 NaN rows
per condition) — stated precisely, not imputed.

Per-split (test A, RL vs fifo): RL worse on **9/11** splits (largest: N100-faulty
49.63 vs 41.41, crossnode-faulty 96.80 vs 92.10, N64/N6-faulty), tie on iot (0.18),
dead-even ghent-derated (8.20 vs 8.21). The validation win was concentrated in the
val-faulty groups (recomputed: val N6-faulty A RL−Fixed = **−22.47**).

### Q2 — lag no-op mechanism + empirical join

Mechanism *(code-audit)*: switch lag binds only on discrete policy-switch events —
`gym_env.py` switch_policy/LaggyRouter is created only in the discrete branch when
a≠prev_chosen (lines 714-724); the param_edge branch (lines 691-704) updates params in
place, sets `_router=None`, and never calls `switch_policy`; `TwinSim.switch_policy`
(`backfill_twin.py:3962`) likewise only fires for router/dict policies. MLP per-macro
param refresh is **not** a switch. Empirical join (recomputed from
`sweep_cp_twin.csv`, seed-aware on (controller, seed, episode, condition)): lag30
**400/400 exact** (max diff 0.0) and lag50 **400/400 exact** for **every** controller
including param_edge_mlp (200/200 each) — lag is an exact no-op for all controllers in
these single-policy runs (800/800 rows). Delay/loss controls differ on 400/400 rows
(max diffs up to 25.9) — the join itself is sound.

## 2. WSL2 preflight + mode selection

Host audit *(dispatch-stated with log receipts in campaign logs)*: Ubuntu-24.04,
kernel **6.18.58.1-microsoft-standard-WSL2**, Python 3.12.3, numpy **missing** in the
WSL2 environment (testbed is pure-stdlib by design). `sudo -n` **fails** (password
required) ⇒ kernel `tc netem` is not available unattended, so the zero-hang rule selects
**`real_tcp_impairment_proxy`** mode. Semantics note: netem would impair *all* loopback
traffic (grants + data alike), unlike the twin's telemetry-only delay — the proxy
mode is both the available and the closer-semantics choice. Kernel-netem validation is
deferred (§8).

## 3. Testbed design (cadence v1 flaw + v2 fix evidence)

Architecture (`testbed/wsl2/{edge_node,center_sink,schedules,run_p5b_testbed}.py`):
8 edge processes + 1 center/sink process, 100 ms ticks, shadow telemetry delay 0.3 s /
loss 2% with deterministic paired draws, B_cap 2000, sink brownout windows per schedule;
schedules deterministic (sha256-regen identical *(dispatch-stated)*; totals verified
from files: S1 ≈14.2–14.5k arrivals, S2 ≈14.3–14.4k, S3 ≈18.1–18.3k; 300 ticks, 8 edges).

**v1 cadence flaw** (archived `testbed_results_v1_500msdispatch.csv`, 45 rows, preserved
as ablation evidence, never mixed into v2 stats): 500 ms dispatch quantization inflated
S1 real sla to **1.208** (newP95 mean **0.700**) vs twin 0.182 (newP95 0.106).
**v2 fix**: 100 ms dispatch — smoke S2 fixed_c2 real **5.689** vs twin rep0 5.619
(`smoke_v2.csv`); S1 real now **0.317** vs twin 0.182 (abs +0.135, §6).

## 4. Campaign integrity (v2)

**45/45 completed, 0 failed** in the final CSV (one initial failure —
S3 r2 param_edge_ppo — fixed by a single rerun *(dispatch-stated)*; the final receipt
set is complete). Per-run log lines show `orphans=0`, `conservation_err=0`,
`dropped=0` (recomputed: dropped column all-zero across 45 rows, conservation_err
max 0.0); wall ~31 s/run (mean 31.1, max 33.2). Twin mirror: 45 rows, conservation
errors 0 (recomputed).

## 5. Twin mirror replay method

`ml/run_p5b_sim2real_compare.py --replay`: per schedule, a temp canonical episode dir
(traffic/outages/capacity/meta from the schedule JSON; `load_episode` needs only
`num_edges`) replayed on `TwinSim` (seed 0, COND_B kwargs when condB) for
[fixed_c2, dpp_c2, param_edge_ppo, dpp_buf, fifo]. The MLP runs TwinSim-direct through
an adapter mirroring the env continuous obs path (env TOTAL_TICKS=6550 cannot represent
300-tick schedules — Train-B/C evidence); pillars asserted to sum to slaV3 per row;
append-only resume on PK (scenario,rep,controller). Smoke receipt:
`results/p5b/twin_mirror_results.csv` (45 rows).

## 6. Gap analysis (recomputed from gap summary + CSVs)

Per scenario×controller (real vs twin slaV3 means, n=3 reps each):

| Scenario | Controller | Real | Twin | abs diff | % diff |
|---|---|---:|---:|---:|---:|
| S1 | all five | 0.317–0.318 | 0.182 | +0.135 | +74% |
| S2 | fixed_c2 | 5.717 | 6.056 | −0.340 | −5.6% |
| S2 | dpp_c2 | 8.961 | 8.990 | −0.028 | −0.3% |
| S2 | param_edge_ppo | 8.183 | 7.935 | +0.249 | +3.1% |
| S2 | dpp_buf | 14.311 | 24.187 | −9.876 | −40.8% |
| S2 | fifo | 58.081 | 25.498 | +32.583 | +127.8% |
| S3 | fixed_c2 | 25.459 | 25.343 | +0.116 | +0.5% |
| S3 | dpp_c2 | 28.691 | 28.907 | −0.216 | −0.7% |
| S3 | param_edge_ppo | 29.999 | 29.428 | +0.572 | +1.9% |
| S3 | dpp_buf | 29.368 | 37.154 | −7.785 | −21.0% |
| S3 | fifo | 72.199 | 37.258 | +34.941 | +93.8% |

Pooled (n=45 pairs, recomputed): mean signed diff **+3.393**, mean abs diff **5.827 pts**,
mean_abs_pct **44.5%** (dominated by S1 tiny denominators; **median abs pct 40.6%** —
report both), Pearson **0.838**, Spearman **0.917**, Kendall **0.780**.
Ranking: argmin agreement **7/9 groups (77.8%)** — flips only in S1 near-ties
(S1 r0: real fifo vs twin fixed_c2; S1 r2: real param_edge_ppo vs twin fixed_c2),
mean pairwise Spearman fits the hierarchy transfer below. **Hierarchy transfers on
S2/S3**: C2-family controllers cluster at real ≈5.7–9.0 (S2) / 25–30 (S3) vs
dpp_buf 14.3/29.4 and fifo 58.1/72.2 — the C2 ≫ non-C2 ordering and rough magnitudes
transfer; S1 is an all-tie (0.317–0.318 real across controllers). The legacy-allocator
sign pattern (fifo real ≫ twin, dpp_buf real < twin) is consistent with testbed bulk
oldest-global allocation on shadow heads vs twin per-tick live-head drain
*(interpretation, labelled)*.

## 7. Latency table (v2, per-controller means of per-run values; recomputed)

| Controller | parse med | policy med/p95/p99 | alloc med | obs p95 |
|---|---:|---:|---:|---:|
| fifo | 164.2 | 0.4 / 0.6 / 0.7 | 100.3 | 2.1 |
| fixed_c2 | 169.6 | 0.6 / 0.9 / 1.1 | 120.0 | 2.1 |
| dpp_buf | 173.0 | 14.5 / 23.6 / 37.0 | 114.0 | 2.0 |
| dpp_c2 | 182.3 | 14.9 / 28.1 / 44.5 | 135.1 | 2.2 |
| param_edge_ppo | 184.8 | 406.0 / 647.9 / 730.0 | 137.3 | 608.8 |

(µs; full p95/p99 alloc columns in the CSV.) Total control-loop latency per 100 ms tick
is ≪ the 500 ms refresh budget (MLP decision latency dominated by parse+alloc, ~0.3 ms
median plus the 406 µs policy forward); no latency risk at testbed scale.

## 8. Limitations + honesty lists

**Verified** (recomputed): all §1 decomposition numbers; seed-aware lag join (lag30+lag50 800/800 exact, max diff 0.0); campaign completeness/conservation/dropped=0;
gap table + pooled stats + argmin flips (7/9); latency aggregation; hash equality
11/11; schedule arrival totals from files.

**Unverified or pending:** cadence-flip mechanism for S1 argmin (near-tie cluster,
0.317–0.318 — could be tick-alignment noise); legacy-allocator semantics explanation
for fifo/dpp_buf sign pattern (interpretation, §6); sha256-regen identity of schedules
*(dispatch-stated)*; freeze-hash file equality re-verified this draft ✓.

**Not done or blocked:** kernel-netem validation (sudo password required — deferred,
§2); Phase 5B proper (this report is its Step-1/2 evidence pack, not a superiority
claim); crisis-regime evidence at testbed scale (S3 sink windows exercise brownout,
but 30 s compressed timescale is not the 655 s validation horizon).

**Limitations:** 30 s compressed timescale (300 ticks) vs 655 s validation episodes —
absolute sla levels are not comparable across the two, only rankings/gaps within the
testbed; impairment is a TCP proxy (application-level delay/loss on telemetry paths),
not kernel netem (which would also hit grants/data, unlike the twin); testbed legacy
allocators (fifo/dpp_buf) approximate twin semantics with bulk oldest-global grants on
shadow heads; regime definitions in testbed/WL2 differ from validation macro regimes.
