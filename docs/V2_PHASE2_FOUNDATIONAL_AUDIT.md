# V2-Phase 2 Foundational Audit (read-only)

Receipt: `v2/reports/foundational_audit_receipt.json` · stdout: `v2/reports/foundational_audit_stdout.txt`
Scope: all 160 Val slots (N=6/N=32, Cond A/B). Zero locked-Test access. Zero edits to existing code.

## Module A - 160-slot Full Validation × 8 schedulers (total SLA_v3, lower is better)

| scheduler | Cond A | Cond B | N=32 | A fresh | A back | A PLR-off | A PLR-on | A undel | A worst/mean node age |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FIFO | 45.150 | 87.721 | 77.947 | 38.7 | 1.3 | 0.0 | 0.0 | 5.1 | 31.50 / 18.11 |
| Fixed-C2 | 47.528 | 48.720 | 48.482 | 38.8 | 1.4 | 0.0 | 0.0 | 7.3 | 37.37 / 14.13 |
| DPP-C2 | 47.085 | 49.645 | 49.050 | 40.9 | 1.2 | 0.0 | 0.0 | 5.1 | 42.02 / 14.24 |
| **Rule-2Line-Reactive (0 params)** | **40.711** | 48.744 | 45.095 | 22.1 | 3.0 | 0.0 | 0.0 | 15.6 | 25.86 / 8.04 |
| **Rule-Proactive-Queue (0 params)** | **40.711** | 48.077 | 44.731 | 22.1 | 3.0 | 0.0 | 0.0 | 15.6 | 25.86 / 8.04 |
| ShadowNet-V2 v7-524k | 45.564 | 48.605 | 47.971 | 33.3 | 2.5 | 0.0 | 0.0 | 9.8 | 34.24 / 10.86 |
| ShadowNet-V2 v10-131k | 46.322 | 48.146 | 48.014 | 35.4 | 2.2 | 0.0 | 0.0 | 8.8 | 37.07 / 12.07 |
| ShadowNet-V2 5M-v7 | 41.577 | 70.112 | 60.869 | 23.5 | 2.9 | 0.0 | 0.0 | 15.1 | 35.25 / 7.20 |

**Verdict on 5M-v7's 41.58:** not clean. It ties the 2-line rule on Cond A (41.58 vs 40.71, i.e. it is
*worse*), while its worst/mean node-age ratio is the worst of all schedulers (4.9 vs 2.6 Fixed,
3.2 Rule) and its undelivered pillar doubles Fixed-C2 (15.1 vs 7.3). It wins A by prioritizing
fresh traffic (fresh 23.5 vs 38.8) but starves the slowest node and inflates undelivered packets.
No learned policy beats the zero-parameter rule on Cond A or N=32; on Cond B all learned policies
beat the rules by < 1 pt (48.1-48.6 vs 48.1-48.7), except 5M (70.1).

## Module B - observability
- Dead/saturated dims across Real Cond A/B (N=6, N=32): **none** in the pooled set
  (`dead g=[] sat g=[] dead x=[] sat x=[]`).
- g[14] (stale-heartbeat EMA): Real Cond A mean/max **0.0 / 0.0** (N6 and N32); Real Cond B
  **0.033 / 0.266** (N6) and **0.067 / 0.206** (N32) - clean regime separation.
- g[10] v6→v7: `obs_from_env` cap_b changed from `np.maximum(env.b_cap, 1)` to
  `np.where(env.b_cap > 0, b_cap, 1200)`; g[10] = log1p(cap_b)/log1p(8000), so 0.0771 =
  log1p(1)/log1p(8000) became 0.789 = log1p(1200)/log1p(8000). The change did **not** erase
  buffer-fill observability - it removed a meaningless cap=1 for unbounded buffers.
- Q_b/B_cap **is** observable: x_local[2] = (qn+qb)/cap_b and g[0..2] are exactly the per-node and
  aggregate buffer-fill ratios (before any drop). Java `EdgeQueueView`/`CausalTelemetry`:
  one matching declaration found in the frozen Java sources (see receipt) - local queue lengths
  and B_cap are legal on-device causal telemetry; no oracle field is used.

## Module C - data/traces inventory and the 11x capacity gap
- Train: `v1_v2_train_nominal` (68 dirs, 67 usable), N=6, 6,550 ticks, dt 0.1 s, meta capacity_C
  **1200**, **no capacity.csv**.
- Val: `v35_val_N6_derated/faulty`, `v35_val_N32_derated/faulty` (20 eps each), N=6/32, 6,550 ticks,
  meta capacity_C 1200 but **capacity.csv present** (V1 loader mean **108.0** derated ep000,
  96.0 ep001; faulty 67.8 / 65.3).
- Locked-test (never evaluated): test/crossnode/ghent_unseen N6/N64/N100, iot_sensor_test*.
- Arrivals are statistically alike (mean 83.3 vs 81.3 pkts/tick, cv 0.307 vs 0.295,
  p95/mean 1.27 vs 1.18, max/mean 1.51 vs 1.38) and N/dt/ticks are identical.
- **Root cause**: the 11x gap is a *dataset-preparation difference*, not physics - val ships an
  explicit per-tick capacity.csv (~96-108) while train ships none, so the loader falls back to
  meta capacity_C=1200. Dimensionless load rho = arrivals/capacity is therefore 0.069 (train)
  vs 0.75-1.2 (val), and buffer horizon beta = B_cap/capacity is 18.5 for Cond B on val.
  (The receipt's raw `capacity_per_tick` for val mixes the tick column of the CSV; the
  authoritative V1-loader means are 96-108 as listed above.)

## Module D - 4-phase unseen probes (N=6 / N=24, 600-tick phases)
| policy | phase | rb | std_dn | mean dn overloaded | mean dn healthy | newP95 | PLR |
|---|---|---:|---:|---:|---:|---:|---:|
| v7-524k (N=6) | P2 burst | 0.257 | 0.205 | **0.427** | **0.527** | 0.11 | 0.0 |
| v7-524k (N=6) | P3 buffer crisis | 0.211 | 0.212 | 0.672 | 0.663 | 0.40 | 0.0 |
| v10-131k (N=6) | P2 burst | 0.260 | 0.048 | **0.141** | **0.214** | 0.11 | 0.0 |
| v10-131k (N=6) | P3 buffer crisis | 0.249 | 0.037 | 0.217 | 0.217 | 0.40 | 0.0 |
| 5M-v7 (N=6) | P2 burst | **-0.401** | 0.084 | 1.811 | 1.945 | 0.11 | 0.0 |
| 5M-v7 (N=6) | P3 buffer crisis | -0.353 | 0.152 | 1.787 | 1.772 | 0.41 | 0.0 |
| v7-524k (N=24) | P2 burst | 0.290 | 0.109 | 0.231 | 0.424 | 0.11 | 0.0 |
| v10-131k (N=24) | P2 burst | 0.267 | 0.016 | 0.118 | 0.225 | 0.11 | 0.0 |
| 5M-v7 (N=24) | P2 burst | -0.416 | 0.019 | 1.948 | 1.981 | 0.11 | 0.0 |

(`rb` = realized r_b; `dn` = per-node action magnitude.) Findings: rb barely moves between calm,
burst, buffer-crisis and recovery phases for any learned policy (v7: 0.21-0.29; v10: 0.25-0.27;
5M: -0.35..-0.42 = clipped floor), and every learned policy applies *smaller or equal* dn to
overloaded nodes than to healthy ones - the opposite of intelligent steering. They behave like
open-loop/static policies with weak state dependence, not causal adaptive controllers.

## Brutal reviewer diagnosis - the top 3 structural flaws for a first-principles redesign
1. **The reward/credit design does not teach feedback control.** All learned policies lose to a
   2-line causal rule on Cond A (40.71 vs 41.58-46.32) and show no node-level steering
   (dn_overloaded <= dn_healthy). Terminal-SLA MC returns with one scalar action credit per
   macro cannot assign credit to individual node actions (1/N in the log-prob, 13 noisy dims).
   Fix: per-node credit (counterfactual baselines / per-edge reward decomposition) and an
   explicit control objective (queue-service tracking), not just episode return.
2. **Model selection and the train domain are misaligned with the reported metric.** The guarded
   selector runs on an 8-12 slot fast subset whose ranking contradicts the 160-slot suite
   (5M: fast joint -0.24 vs full -17.9; Cond B 70.1), and the procedural train domain still has
   an inverted rb ordering while train capacity (1200) differs 11x from val (96-108).
   Fix: select on a stratified subset that spans every split x regime, and calibrate the
   training distribution against the real val operating point (rho ~0.75-1.2, beta ~15-20).
3. **No exploration/regularization control on the residual policy.** log_std drifts to its
   ceiling while the residual heads decay (5M final: head_rb.W l2 0.64 but a deterministic
   probe of the *loaded* policy differs from the exported one; v8/v9 ended at rb=0.20, dn=0),
   i.e. the policy slides between "do nothing" and "max noise" attractors.
   Fix: anchor the residual (KL to the Fixed-C2 policy), bound std, and add a per-regime
   action-diversity objective so the policy cannot collapse to a constant.

## Integrity
- 11/11 V1 SHA-256 unchanged (Gate 1 PASS in the same session), 0 locked-Test evaluations,
  no existing file modified (only the 3 allowed new artifacts were created).
