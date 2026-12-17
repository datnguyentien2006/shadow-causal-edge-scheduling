# Phase 2 Engineering Report — Trace Pipeline, Java Hooks, Gymnasium Twin

> **Scope completed:** Environment (Python 3.12 + CUDA venv), real-trace acquisition/preprocessing (V1×V2, V1×V3, cross-node), Java trace/telemetry/adaptive hooks, Python Gymnasium twin + env, Java↔Python parity gate, baseline snapshot. **No RL training was started.** No git commit/branch. Pre-existing dirty files (`.project`, `KET QUA DAMMT/`, `report.pdf`) untouched.
> **Date:** 2026-12-10. All numbers below are from commands actually run in Phase 2.

## 1. Environment & CUDA verification (Task 1)

- Python 3.12 was absent (only 3.14 registered); installed user-level via `uv python install 3.12` → **CPython 3.12.14** (no UAC needed). Created `.venv_rl` (`uv venv --python 3.12`).
- Installed `torch==2.6.0+cu126` from the PyTorch CUDA index, then gymnasium/stable-baselines3/numpy/scipy/pandas/matplotlib/scikit-learn/pytest from PyPI. ⚠️ Pitfall found & fixed: the PyPI install initially replaced CUDA torch with `torch 2.15.0+cpu` (SB3 dependency); re-pinned `torch==2.6.0+cu126` last. Pinned versions saved to `ml/requirements_rl.txt` (36 packages; key: torch 2.6.0+cu126, gymnasium 1.4.0, stable-baselines3 2.9.2, numpy 2.2.6, scipy 1.18.1, pandas 3.1.2, matplotlib 3.11.2, scikit-learn 1.10.0, pytest 9.2.0).
- **Verified:** `torch.__version__=2.6.0+cu126`, `torch.version.cuda=12.6`, `torch.cuda.is_available()=True`, device `NVIDIA GeForce RTX 4050 Laptop GPU`, tiny CUDA matmul (`512×512 @` on cuda + synchronise) **OK**.

## 2. Real-world datasets & canonical traces (Task 2)

Downloads (HEAD sizes from Phase 1 matched byte-exact; SHA-256 observed):

| Archive | Bytes | SHA-256 (prefix) |
|---|---:|---|
| V1 Azure Functions 2019 tar.xz | 142,968,140 | `aff8b3ca7240a41a…` |
| V2 Irish 5G zip | 2,177,094 | `abc729d696b5e0ba…` |
| V3 Ghent logs_all.zip (curl) | 392,823 | `1e5a6d0d2720341b…` |

Schemas inspected before coding: V1 wide `HashOwner,HashApp,HashFunction,Trigger,1..1440` per-minute counts ×14 day-files (~2 GB streamed, never fully in RAM; full prep run 110–123 s); V2 83 one-second sessions (`Timestamp,…,DL_bitrate,UL_bitrate,State,…`); V3 40 logs (`epoch_ms elapsed_ms lat lon bytes interval_ms`).

**Canonicalisation (`ml/data/prepare_traces.py`, deterministic/streaming, zero synthetic values):** D1 60× compression (1 real minute = 1 sim second) with sum-preserving deterministic spread over 10 ticks; Application-level (HashApp) LPT grouping into N=6 edges using Train-segment totals (22,035 apps; 4,468 holdout apps by `sha256(app)%5==0`); D7 single frozen scale from Train only: raw train mean 525,067.96/min → **scale = 0.0016569283707615601** → ρ̄_train = 0.7250 exactly (C=1200 unchanged); D3 V2 outages = active (`State=D`) `UL<50 kbps` sustained ≥2 s (duplicate-second = min UL), V3 = zero-byte sustained ≥2 samples (DL→UL proxy documented in every `meta.json`); D8 chronological segments on the Azure minute axis — train [0,11310), purge 655, val [11965,15735), purge 655, test [16390,20160) — Irish sessions split chronologically by duration into disjoint pools (train 47 sess/98,099 s, val 9/36,841 s, test 11/25,714 s) + reserved cross-node pool (16 sess/39,976 s); Ghent 40 logs test-regime-only. Each episode = 6550 ticks (50 s warmup zero-traffic + 600 s + 5 s tail), `traffic.csv`+`outages.csv`+`meta.json`, readable identically by Java and Python; audit in `data/traces/manifest.json`.

**Episode counts (exact):** v1_v2 train **17**, val **5**, test **5**; v1_v2_crossnode_test **5**; v1_v3_unseen_outage_test **5** (total 37). ⚠️ The "≥20 test episodes if span permits" target is **not attainable** non-overlapping: 14 days = 20,160 compressed seconds ≈ 30 episode-lengths total before purge gaps; 5 test episodes is the exact maximum under the locked protocol. Reported honestly rather than overlapping windows.

**Realised ρ(t) per second (aggregate over edges, measurement seconds 50–654, all episodes in split):**

| Split | mean | min | p50 | p95 | max |
|---|---:|---:|---:|---:|---:|
| v1_v2_train | 0.7250 | 0.534 | 0.732 | 0.828 | 1.037 |
| v1_v2_val | 0.7117 | 0.561 | 0.709 | 0.793 | 0.953 |
| v1_v2_test | 0.7546 | 0.642 | 0.752 | 0.833 | 0.944 |
| crossnode_test | 0.1374 | 0.076 | 0.123 | 0.235 | 0.436 |

⚠️ **Deviation from D7 aspiration, stated plainly:** the frozen scale hits ρ̄_train=0.725 exactly, but aggregate troughs <0.4 / bursts >1.1 do **not** materialise at 1 s aggregation — summing ~22k smoothed Azure applications (then LPT-balancing into 6 edges) averages extremes away (train max only 1.037). Non-stationarity in these traces lives mainly in outage/backlog dynamics and per-edge variation, not aggregate ρ swings. Phase 3 should treat this as a finding (consider per-edge-weighted rewards; do not re-scale per split — that would leak).

**Outage characteristics (per pairing, manifest audit):**

| Pairing | Episodes | Outages total | Down mean (avg/ep) | Down p95 (avg/ep) | Down max | Simultaneous ≥2-edge fraction (avg/ep) | Edge-load Gini (avg/ep) |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1_v2_train | 17 | 6,005 | 3.80 s | 7.71 s | 26 s | 0.614 | 0.045 |
| v1_v2_val | 5 | 1,299 | 3.24 s | 7.60 s | 15 s | 0.400 | 0.045 |
| v1_v2_test | 5 | 1,030 | 2.91 s | 6.00 s | 17 s | 0.265 | 0.127 |
| crossnode | 5 | 1,663 | 3.41 s | 7.20 s | 15 s | 0.553 | 0.173 |
| v1_v3 (Ghent) | 5 | 36 | 3.75 s | 4.80 s | 10 s | 0.001 | 0.127 |

Irish UL<50 kbps dips are very frequent (353/episode train) — the D3 proxy is aggressive (uplink-idle during download looks like "down"); dynamics are consequently backlog-rich. Ghent (unseen regime) is outage-sparse by contrast (7/episode) — a genuinely different regime for generalisation testing.

## 3. Java hooks, telemetry & baselines (Task 3)

Opt-in, defaults leave all 13 synthetic scenarios bit-identical (verified below):
- `util/TraceLoader` (canonical CSV→timestamps/outages, deterministic in-tick spread) + `util/TraceArrivalDistribution extends Distribution` (no RNG); `BackfillTopology.addSensor` TRACE branch sets `sensor.setTransmissionStartDelay(0)` so EMIT times = canonical sim times.
- `SimParams.TrafficMode {POISSON,TRACE}` + `traceDir` (+`shallow()` copies) + `OutageMode.TRACE` in `OutageController` replaying interval boundaries reusing the existing transition/epoch machinery (no spell draws in TRACE).
- `RunMain`: scenario `trace` + arg6/`-Dbackfill.traceDir`, N from `meta.json`; `-Dbackfill.rateLimitFactor` sweeps R∈{0.1..0.9}·C via `run.ps1 -TraceDir/-RateLimitFactor` (PowerShell drops empty-string args, hence system-property transport — documented in script).
- **D5 telemetry:** `EdgeQueueView` default methods (`inFlightCount`, `timeSinceLinkChange`, `lastDownDuration`, `timeSinceReconnect`, `lastUpTime`, `hasLinkHistory`, `recentArrivalsNew/Back(windowTicks)`, `recentGrantedNew/Back`, `totalGeneratedNew/Back`) backed by `EdgeServerDevice` counters/link history and `SchedulerEntity` ring buffers (128-tick snapshots; 1 s/5 s windows) — never policy-instance state. `policy/CausalTelemetry.extract(...)` builds the sanitised 21-features/edge + 4 globals vector from views + (tokens, C, dt) only; it never receives `SimParams`.
- `policy/AdaptiveHeuristicPolicy` (`adaptive`): causal ρ̂ from 1 s windowed arrivals; rules → FIFO (no connected backlog / backlog-urgent age>60 s or >20·tokens), newfirst-style 5% reservation (ρ̂≥1), ratelimit-50% (ρ̂≥0.85 or low load), RR delegate (0.60≤ρ̂<0.85). Registered in `standardPolicies()`; `byKey` valid-list now built dynamically.
- `SelfTest` Part D: trace B-analogues (equal inputs/conservation/capacity/per-tick budget/closure/spacing) on `v1_v2_train/ep000` and `v1_v3_unseen_outage_test/ep000` across all 5 policies + **counterfactual invariance**: mutating `seed/loadFactor/dropRatePerEdge/downMean` yields bit-identical adaptive grants/backlogs and run counts.

**Results (observed):** `.\sim\run.ps1 test` → **ALL CHECKS PASSED (1,167,935 hard checks, 0 warnings), 106.8 s**. Parts A–C ok-lines unchanged from Phase 1 (125,685 checks with 4 policies; count grows with the 5th policy + Part D per-tick loops, hence the larger total — the original A1–A4/B1–B6/C checks all pass). **Synthetic bit-identity vs committed results verified:** re-ran `fifo/base/seed0`; run-CSV and tick-CSV SHA-256 both equal committed `results/runs/base/run_base_s0_fifo_*.csv`.

## 4. Python twin & Gym env (Task 4)

`ml/env/backfill_twin.py`: discrete-event twin (sensor latency 5 ms + ingest 1.5 ms to `t_gen` stamping — validated by exact `dataStart=50.0065`, stale-link +1 ms device application, live-view pops, grant scheduling in ascending edge order matching Java HashMap iteration, per-edge 0.2 ms serialisation + 10.2 ms delivery, ghost arrivals, silent in-flight return, post-grant snapshots excluding in-flight, drain overwrite, warmup/tail window, scheduler-owned telemetry snapshots) with all 5 policies + continuous-R, and a Java-`Random`-compatible 12k-reservoir replica (`seed*7919+13`, port verified byte-equal against real Java).
`ml/env/gym_env.py`: `BackfillSchedulingEnv` with `discrete_meta` (Discrete(4) over macro K=5/10 ticks) and `continuous_rate` (Box[0,1] R(t)); normalised causal obs (21·N+4=130 dims at N=6) mirroring `CausalTelemetry`; D9 reward (balanced/fresh_priority/backfill_priority × delivered-delay means, switch penalty, SLA starvation penalties on oldest Qn/Qb ages). `check_env` passes both modes.

## 5. Java↔Python parity gate (mandatory)

`ml/tests/test_java_parity.py` — 3 episodes (`v1_v2_train/ep000`, `v1_v2_val/ep000`, `v1_v3_unseen_outage_test/ep000`) × 5 policies, Java (repo JDK 21, run.ps1 classpath) vs twin, seed 0 both sides. **Result: 15/15 PASS** (362 s under pytest). Exact (0-diff) on `genNew/genBack/delivNew/delivBack/leftNew/leftBack/outages` in all 15; ≤1% on means/peak/drainMean/backDelivered/Jain in all 15; p95/p99 after the delivery-order fix: **0.00% relative difference** in the previously-failing combos (twin-only recheck vs saved Java CSVs); full gate re-run then passed 15/15 without tolerance relaxation. (First gate run: 7/15 — all failures p95-only reservoir-order effects; root-caused to grant-scheduling order and fixed, see git-visible twin change. No tolerance was widened.)

Java values (twin identical within tolerances above; counts exact):

| Episode | Policy | genNew+genBack | delivNew+delivBack | newMean | backMean | peak | newP95 | backP95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v1_v2_train_ep000 | fifo | 389328+126115 | 388847+123343 | 0.3987 | 3.2354 | 4533 | 1.6724 | 7.5379 |
| v1_v2_train_ep000 | rr | 389328+126115 | 388637+120519 | 0.2883 | 3.5365 | 7063 | 1.6079 | 7.6151 |
| v1_v2_train_ep000 | ratelimit | 389328+126115 | 389110+120812 | 0.2185 | 3.9374 | 6297 | 0.7844 | 8.0155 |
| v1_v2_train_ep000 | newfirst | 389328+126115 | 389243+35640 | 0.0920 | 238.7401 | 90473 | 0.1057 | 426.8228 |
| v1_v2_train_ep000 | adaptive | 389328+126115 | 388769+122223 | 0.3079 | 3.7380 | 6130 | 1.4926 | 7.8035 |
| v1_v2_val_ep000 | fifo | 451024+63490 | 450649+60766 | 0.1894 | 2.9778 | 3255 | 0.6657 | 10.1729 |
| v1_v2_val_ep000 | rr | 451024+63490 | 450348+56846 | 0.2519 | 5.5512 | 7269 | 0.1059 | 24.5918 |
| v1_v2_val_ep000 | ratelimit | 451024+63490 | 450879+58681 | 0.1363 | 4.1995 | 4903 | 0.3461 | 13.0121 |
| v1_v2_val_ep000 | newfirst | 451024+63490 | 450939+35997 | 0.0742 | 34.7009 | 27493 | 0.1057 | 92.4365 |
| v1_v2_val_ep000 | adaptive | 451024+63490 | 450498+58854 | 0.2595 | 5.6595 | 5562 | 0.3252 | 24.0481 |
| v1_v3_test_ep000 | fifo | 539383+2091 | 539296+2091 | 0.0715 | 4.7152 | 1610 | 0.1057 | 9.4095 |
| v1_v3_test_ep000 | rr | 539383+2091 | 539296+2091 | 0.0668 | 5.9154 | 1610 | 0.1057 | 9.5686 |
| v1_v3_test_ep000 | ratelimit | 539383+2091 | 539296+2091 | 0.0694 | 5.2590 | 1610 | 0.1057 | 9.4582 |
| v1_v3_test_ep000 | newfirst | 539383+2091 | 539296+2091 | 0.0617 | 15.3888 | 1610 | 0.1057 | 25.7243 |
| v1_v3_test_ep000 | adaptive | 539383+2091 | 539296+2091 | 0.0676 | 5.7172 | 1610 | 0.1057 | 9.5686 |

**Twin speed/RAM (parity harness, venv + tracemalloc on):** 13.7–17.6 s/episode (6550 ticks) ⇒ **371–479 ticks/s, 0.06–0.07 episodes/s**; Python traced peak allocation **103–109 MB**. Without tracemalloc (system CPython smoke, fifo/train ep000): 4.03 s/episode (~1,625 ticks/s). Java trace episode ≈11 s on this host. Twin optimisation (profiling/vectorisation) is a Phase 3 prerequisite decision (§7).

## 6. Baseline snapshot on real traces (Java, `ml/baseline_snapshot.py` → `results/trace_baseline/baseline_summary.csv`)

| Episode | Policy | newMean | newP95 | backMean | backDelivered | peak | drainMean | Jain |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v1_v2_val | fifo | 0.189 | 0.666 | 2.978 | 0.957 | 3255 | 1.056 | 0.998 |
| v1_v2_val | rr | 0.252 | 0.106 | 5.551 | 0.895 | 7269 | 1.006 | 0.987 |
| v1_v2_val | ratelimit | 0.136 | 0.346 | 4.200 | 0.924 | 4903 | 1.140 | 0.993 |
| v1_v2_val | newfirst | 0.074 | 0.106 | 34.701 | 0.567 | 27493 | 22.547 | 0.922 |
| v1_v2_val | adaptive | 0.260 | 0.325 | 5.660 | 0.927 | 5562 | 1.045 | 0.994 |
| v1_v2_test | fifo | 0.135 | 0.527 | 1.460 | 1.000 | 2097 | 1.894 | 1.000 |
| v1_v2_test | rr | 0.115 | 0.411 | 1.671 | 1.000 | 2097 | 1.494 | 1.000 |
| v1_v2_test | ratelimit | 0.113 | 0.368 | 1.705 | 1.000 | 2097 | 1.945 | 1.000 |
| v1_v2_test | newfirst | 0.071 | 0.106 | 83.263 | 0.765 | 12233 | 24.508 | 0.951 |
| v1_v2_test | adaptive | 0.115 | 0.443 | 1.673 | 1.000 | 2097 | 1.685 | 1.000 |
| crossnode | fifo | 0.105 | 0.106 | 2.254 | 1.000 | 1053 | 0.113 | 1.000 |
| crossnode | rr | 0.102 | 0.106 | 2.263 | 1.000 | 1053 | 0.104 | 1.000 |
| crossnode | ratelimit | 0.101 | 0.106 | 2.339 | 1.000 | 1053 | 0.207 | 1.000 |
| crossnode | newfirst | 0.101 | 0.106 | 9.031 | 0.984 | 1559 | 4.500 | 1.000 |
| crossnode | adaptive | 0.101 | 0.106 | 2.339 | 1.000 | 1053 | 0.207 | 1.000 |
| v1_v3_ghent | fifo | 0.071 | 0.106 | 4.715 | 1.000 | 1610 | 4.500 | 1.000 |
| v1_v3_ghent | rr | 0.067 | 0.106 | 5.915 | 1.000 | 1610 | 4.500 | 1.000 |
| v1_v3_ghent | ratelimit | 0.069 | 0.106 | 5.259 | 1.000 | 1610 | 4.500 | 1.000 |
| v1_v3_ghent | newfirst | 0.062 | 0.106 | 15.389 | 1.000 | 1610 | 17.350 | 1.000 |
| v1_v3_ghent | adaptive | 0.068 | 0.106 | 5.717 | 1.000 | 1610 | 4.500 | 1.000 |

Non-trivial trade-offs confirmed on real traces: fifo minimises backfill delay everywhere but maximises fresh delay on val (0.189 vs newfirst 0.074); newfirst minimises fresh delay but starves backlog (val backDelivered 0.567, peak 27,493, Jain 0.922; test backMean 83.3 s); ratelimit is the most balanced static policy; adaptive currently tracks RR-like behaviour (val newMean 0.260 — its ρ̂ mostly lands in the RR band) and does **not** dominate — a useful, honest baseline for RL to beat. Identical peaks (2097/1610/1053) across non-starving policies on test/ghent/crossnode indicate peaks set at outage-reconnect instants before grants bind.

## 7. Tests summary & open decisions for Phase 3

- `pytest ml/tests/test_traces.py ml/tests/test_gym_env.py`: **8 passed** (sum-preservation/spread, split disjointness+purge, frozen scale, outage validity, ρ̄ target; `check_env` both modes, profiles × K∈{5,10}).
- `pytest ml/tests/test_java_parity.py`: **15 passed** (§5).
- `.\sim\run.ps1 test`: **ALL CHECKS PASSED (1,167,935 hard checks, 0 warnings)** incl. Part D + counterfactual; synthetic bit-identity vs committed CSVs verified.

**Open decisions before Phase 3 (RL training):**
1. **Algorithm/architecture:** SB3 PPO (discrete macro-switch first?) vs continuous-R SAC/TD3; MLP vs GRU over history-stacked obs (env currently emits per-tick features; stacking is caller-side). Recommend discrete PPO/Maskable-PPO-style first (small action space, safe fallbacks), continuous as ablation.
2. **Macro-tick K:** 5 (0.5 s, finer control, 1310 steps/ep) vs 10 (1.0 s, 655 steps/ep) — affects switching-cost scale and credit assignment.
3. **Reward tuning:** SLA bounds (new 10 s / back 60 s currently), starvation weight, profile weights per experiment column; idle-step handling (warmup 500 ticks/episode are reward-free — optionally fast-forward warmup in env reset to save ~8% steps).
4. **Training budget & twin speed:** at ~430 ticks/s measured (tracemalloc on; ~1,600/s bare smoke), single-env macro-step rate K=10 ≈ 43–160/s. 17 train episodes × 655 macro-steps ≈ 11k steps/pass. A 1M-step run needs vectorised envs (SB3 SubprocVecEnv, 8–16 workers within RAM) and/or twin profiling (heap/event churn dominates) — decide budget (e.g. 200k–1M steps) and whether to optimise the twin first. GPU (RTX 4050) is verified available for the actor/critic; env stepping is CPU-bound.
5. **Evaluation protocol:** frozen scale/splits as-is; test = 5 episodes/pairing (small-n — report per-episode values + paired comparisons vs baselines, mirroring `analysis/stats.py` methodology); cross-node ρ≈0.14 low-load regime may warrant a footnoted secondary analysis (not re-scaling).
6. **Ablations:** telemetry ablation (queue-only obs), history-window ablation, discrete vs continuous-R, adaptive-heuristic comparison, swept-R (0.1..0.9) Java baselines via `-RateLimitFactor`.

## 8. Files changed/added in Phase 2 (no commit made)

Modified: `sim/src/backfill/{SimParams,BackfillTopology}.java`, `controllers/{OutageController,SchedulerEntity}.java`, `devices/EdgeServerDevice.java`, `policy/{EdgeQueueView,SchedulingPolicy}.java`, `run/{RunMain,SelfTest}.java`, `sim/run.ps1`, `.gitignore` (venv/raw/caches). Added: `policy/{CausalTelemetry,AdaptiveHeuristicPolicy}.java`, `util/{TraceLoader,TraceArrivalDistribution}.java`, `ml/data/prepare_traces.py`, `ml/env/{backfill_twin,gym_env}.py`, `ml/tests/{test_traces,test_java_parity,test_gym_env}.py`, `ml/baseline_snapshot.py`, `ml/requirements_rl.txt`, `data/traces/**` (37 episodes + manifest; `data/raw/` gitignored), `results/trace_baseline/`. Vendor tree pristine; no ONNX-Java jars.

**STOP — awaiting review before Phase 3 (RL).**