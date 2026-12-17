# Phase 3 Report — Trace Expansion (n=20, Dual Provisioning), RL Training, JSON Export

> **Scope:** Real-trace upgrade (4 clusters, dual nominal/stress regimes, audited Irish outage rule), parity/SelfTest re-verification, Meta-PPO + Continuous-R ablation training, validation-only baselines/swept/oracle, pure-Java JSON export. **Test/crossnode/ghent splits were never evaluated with any model in Phase 3** (manifest dataset aggregates only). No commit/branch. Java integration (Phase 4) not started.
> **Date:** 2026-12-10. All numbers from commands run in Phase 3 unless labelled manifest aggregates.

## 1. Real-trace upgrade (P3-1)

**Irish outage audit** (`ml/data/audit_outages.py` → `ml/data/outage_audit.json`, 83 sessions / 200,630 s): `UL==0` rules collapse (≥3 s: 227 outages total, 0.7/episode-edge); `UL<50 kbps ≥2 s` gives 15,390 outages (mean 3.75 s — the Phase-2 blip regime). **Chosen pre-registered rule: active (`State=D`) `UL<50 kbps` sustained ≥5 s** — 4,288 outages aggregate, mean down **6.66 s**, p50 6 s, p95 11 s, max 26 s, ~14 outages/edge/655 s episode (~84/episode), down-time fraction 14.2%. Recorded in every episode `meta.json` (`v2_outage_rule`).

**Clusters/regimes:** apps sorted by Train total; clusters formed by greedy least-loaded assignment (disjoint, ~4,390 apps/cluster, comparable load; mega-apps spread), edges within a cluster by contiguous load-sixth blocks (natural skew, no balancing; typical shares e.g. c0_ep000 nominal [0.664, 0.039, 0.015, 0.012, 0.128, 0.142], Gini 0.38–0.47). Two Train-only frozen scales (per-episode/cluster mean basis): **nominal 0.0068562553 → ρ̄_train 0.75**, **stress 0.0086845901 → ρ̄_train 0.95** (C=1200). Episodes/regime: **train 68, val 20, test 20, crossnode 20, ghent-unseen 20** (all targets hit exactly; 296 episode dirs total). Chronology/purge/session-pool disjointness as Phase 2 (655-min purges; cross pool disjoint).

**Realised ρ(t) per second (train/val, measurement seconds):**

| Split | mean | min | p50 | p95 | max |
|---|---:|---:|---:|---:|---:|
| train nominal | 0.750 | 0.350 | 0.743 | 0.934 | 1.897 |
| train stress | 0.950 | 0.444 | 0.941 | 1.183 | 2.402 |
| val nominal | 0.736 | 0.268 | 0.730 | 0.891 | 1.368 |
| val stress | 0.933 | 0.338 | 0.925 | 1.129 | 1.732 |

Single-cluster episodes restore the trough/burst structure Phase 2 aggregation had smoothed away (stress bursts ρ>1.2…2.4, troughs <0.5). Manifest episode-mean ρ (all splits incl. test-family, dataset aggregates only): train 0.750/0.950, val 0.736/0.933, test 0.781/0.989, crossnode 0.142/0.180, ghent-test 0.781/0.989 (nominal/stress).

**Outage stats (manifest aggregates):** Irish (≥5 s rule): train 7,538 outages/68 eps (mean down 6.56 s, p95-of-episode-means 9.71 s, simultaneous ≥2-edge fraction 0.324); val 968/20 (7.23 s, 0.102); test 729/20 (6.56 s, 0.067); crossnode 1,538/20 (6.09 s, 0.192). Ghent: 165/20 (mean 3.39 s, p95 5.55 s, simultaneous 0.002) — sparse, different regime. Inter-edge Gini: train 0.375, val 0.378, test/ghent 0.452, crossnode 0.473.

**Re-verification before training (all on regenerated traces):** `test_traces.py` 4 passed; Java SelfTest **ALL CHECKS PASSED (1,167,935 hard checks, 0 warnings)** — note: default `-Xmx2g` OOMs on the new backlog-heavy episodes inside the multi-run JVM, so `run.ps1` default heap was raised to `-Xmx3g` (documented in script; parity harness likewise 3g); Java↔Python parity **15/15 PASS** (exact counts, ≤1% means, 0.00% p95 delta after grant-order fix carried over). Twin optimised (heap-merge drain, heapified seeding): 3.1 s/episode bare, exactness re-verified vs Phase-2 Java CSVs.

## 2. Observation hygiene (P3-2)

No `VecNormalize`. Fixed physical scaling in both `CausalTelemetry` (Java) and `gym_env.extract_obs` (Python): queues/rates ÷C (rates per-second over 1 s/5 s windows), ages/spells ÷60 s (clipped 600 s), all clipped [-10,10]; **frame stack W=5** macro-ticks (initial frame repeated, oldest-first) inside the env → obs dim (21·6+4)·5 = **650**. Env `check_env` passes both modes; `test_gym_env` 3 passed.

## 3. Compute & training summary (P3-3)

**Device micro-benchmark** (`ml/bench_ppo.py`, 30 s each, PPO MlpPolicy [64,64], batch 256, n_steps 1024, dummy env): **CPU 1,403 steps/s vs CUDA 526 steps/s** (CUDA verified working, 21 MB VRAM peak; small-MLP transfer overhead dominates). All training on **CPU**, `SubprocVecEnv(n_envs=4)`, torch threads capped at 4.

**Stage 3B-1 sanity gate (balanced K=10 seed101, 175k steps, 498 s):** agent switched adaptively (no global collapse) but was **worse than the best static on all 4 val probe episodes** (stress c1: new 18.7/back 61.0 vs ratelimit 11.8/16.4) → gate FAILED honestly. One allowed calibration iteration applied before the sweep: **dense backlog-area reward term** (`-0.05·min(10,totalQueued/120)` per macro-step; sparse-delivery steps previously looked free), plus two bug fixes found by the gate (EvalCallback trigger now timestep-based — the sanity run saved no best checkpoint; val subset widened to all 4 clusters × both regimes).

**Stage 3B-2 sweep (200k macro-steps/run):** 9 discrete K=10 (3 profiles × seeds 101/202/303) + 3 continuous K=10 + 3 discrete K=5, all balanced-profile unless noted. Wall per run: K10 discrete 680–768 s (261–294 steps/s), continuous 647–667 s, K5 459–468 s (427–435 steps/s). Best-val (8-episode subset) rewards improved through training in most discrete runs (e.g. balanced s303: −1270 → −613). **Continuous PPO collapsed** in all 3 seeds (R→≈0: newMean frozen 0.201 in subset evals; full-val backDelivered 0.0003–0.13 — see §4). K=5 runs peaked early then degraded (best-checkpoint selection retained the early peak). Learning curves: `results/rl/learning_curves/<run>.csv` (+ per-run copies); models in `results/rl/<run>/{best,final}_model.zip` + `train_meta.json`.

## 4. Validation results (val_nominal + val_stress only; 20 episodes each)

Composite = `newDelayMean + backDelayMean + 0.01·backlogPeak` (lower better), means over 20 episodes/regime. Source: `results/rl/val_summary.csv` (baselines via parity-verified twin; RL best checkpoints, deterministic argmax / continuous mean).

| Model | nominal: comp (new/back/peak) | stress: comp (new/back/peak) |
|---|---|---|
| fifo | 112.77 (1.670 / 9.456 / 10164) | 280.24 (8.235 / 17.765 / 25424) |
| rr | 197.03 (3.793 / 16.569 / 17667) | 547.33 (11.173 / 40.348 / 49581) |
| ratelimit (R=0.5C) | 126.79 (1.681 / 12.183 / 11293) | 285.51 (8.536 / 16.378 / 26059) |
| newfirst | 540.50 (0.085 / 124.306 / 41611) | 730.83 (2.355 / 139.620 / 58885) |
| adaptive | 124.00 (1.865 / 11.410 / 11073) | 326.89 (6.656 / 31.129 / 28911) |
| best swept-RL (R=0.9C both regimes) | 112.07 (2.114 / 7.567 / 10238) | 271.87 (9.887 / 8.700 / 25328) |
| oracle_best_static (non-causal) | 112.77 (= fifo) | 276.43 (8.596 / 14.381 / 25345) |
| oracle_segment_mixed60s (non-causal, non-realizable mix) | **97.71** (1.669 / 9.465 / 8658) | 273.14 (8.601 / 13.985 / 25056) |
| Meta-PPO balanced K10 (s101) | 124.82 (1.698 / 11.763 / 11136) | 291.58 (8.258 / 18.815 / 26451) |
| Meta-PPO fresh K10 (s101) | 132.67 (1.783 / 12.020 / 11887) | 300.90 (8.549 / 20.313 / 27204) |
| Meta-PPO backfill K10 (s101) | 118.59 (1.714 / 10.526 / 10635) | 288.21 (8.368 / 19.003 / 26084) |
| Meta-PPO balanced K5 (s101) | 115.27 (1.646 / 10.009 / 10362) | 281.33 (8.239 / 18.078 / 25502) |
| Continuous-PPO (s101) | 593.05 (0.091 / 8.90 / 58407) † | 789.70 (1.379 / 18.56 / 76976) † |

† Continuous collapsed to R≈0 (backDelivered nominal/stress: s101 0.130/0.055, s202 0.002/0.002, s303 0.001/0.0003; its low delay means are survivorship artefacts over the few delivered backfill units).

**Honest headline:** at 200k steps, no RL model beats the best static/swept baseline on validation composite. Closest: K5-balanced (115.27/281.33 vs fifo 112.77/280.24, swept-R0.9 112.07/271.87). The segment-mixed oracle (nominal 97.71, −13% vs fifo, driven by peak reduction 8658 vs 10164 at equal delays) shows switching headroom exists but current agents capture little of it — they approximate fifo/rr mixes with timing losses. Seed variance is large (e.g. fresh s202 composite 324/475; balanced K10 range 124.8–164.8 nominal). All 15 runs' full metrics are in `val_summary.csv`.

## 5. Policy-switching interpretability (validation, family-best discrete models)

Phase labels are causal (low / high backlog / reconnect-with-backlog <10 s), from `results/rl/val_<run>.csv` usage fields:

| Model | Phase | fifo | rr | ratelimit | newfirst |
|---|---|---:|---:|---:|---:|
| balanced K10 s101 | overall | 11.3% | 36.1% | 52.6% | 0.0% |
| | low | 0.0% | 36.7% | 63.3% | 0.0% |
| | high | 16.7% | 25.8% | 57.5% | 0.0% |
| | reconnect | 24.9% | 41.5% | 33.6% | 0.0% |
| fresh K10 s101 | overall | 21.7% | 71.8% | 3.6% | 2.8% |
| | low | 0.4% | 98.0% | 0.0% | 1.5% |
| | high | 41.4% | 43.3% | 14.0% | 1.3% |
| | reconnect | 39.2% | 52.8% | 2.7% | 5.3% |
| backfill K10 s101 | overall | 29.2% | 70.8% | 0.0% | 0.0% |
| | low | 0.3% | 99.7% | 0.0% | 0.0% |
| | high | 60.5% | 39.5% | 0.0% | 0.0% |
| | reconnect | 52.5% | 47.5% | 0.0% | 0.0% |
| balanced K5 s101 | overall | 60.6% | 2.8% | 36.5% | 0.0% |
| | low | 41.2% | 4.1% | 54.7% | 0.0% |
| | high | 83.9% | 1.9% | 14.2% | 0.0% |
| | reconnect | 77.8% | 1.4% | 20.8% | 0.0% |

Switching rates: balanced 1.71/min (mean; max ep 5.50), fresh 0.97/min, backfill 1.04/min, K5 3.18/min (max 18.24 — chattering on some episodes despite penalty). Interpretation: balanced agent is ratelimit-leaning with fifo share rising at reconnect (24.9%) — qualitatively Table-5-like; fresh/backfill profiles differentiate mainly via fifo share in high phase (41%/61%) rather than newfirst usage (fresh agent paradoxically lives in RR at low load, 98%). No agent uses newfirst materially — consistent with its catastrophic val composites (540/731).

## 6. JSON export parity

Exported to `models/` (selection: best seed per family by full-validation composite; all families picked s101): `meta_ppo_balanced.json`, `meta_ppo_fresh.json`, `meta_ppo_backfill.json`, `cont_ppo_balanced.json`, `meta_ppo_k5_balanced.json` (~1.02 MB each; metadata + W0/b0/W1/b1/W_out/b_out, obs names/scales, stack layout). `test_export_parity.py` (pure-NumPy float32 forward vs SB3 PyTorch, 1000 real val observations/model): **5/5 PASS**, max_abs_diff: balanced 5.960e-07, k5_balanced 4.768e-07, fresh/backfill/cont 3.576e-07 (all < 1e-6), action agreement 100% (discrete), continuous clipped-mean diff < 1e-6.

## 7. Test summary (Phase 3 final artifacts)

- `test_traces.py`: 4 passed. `test_gym_env.py`: 3 passed (incl. check_env ×2 modes, stack shape).
- `test_java_parity.py`: 15 passed (regenerated traces; exact counts, ≤1% means, 0.00% p95).
- `test_export_parity.py`: 5 passed (§6). Java `.\sim\run.ps1 test`: **ALL CHECKS PASSED (1,167,935 hard checks, 0 warnings)** at default -Xmx3g.
- Artefacts: `results/rl/val_baselines.csv` (600 rows), `val_<run>.csv` ×15 (40 rows each), `val_summary.csv`, `family_best.json`, `learning_curves/` (16 CSVs incl. sanity), per-run `best_model.zip`/`final_model.zip`/`train_meta.json`; `models/*.json` ×5.

## 8. Open decisions / risks before Phase 4

1. **RL underperformance vs statics is the central risk.** At 200k steps agents ≈ fifo-with-timing-losses. Before/alongside Java integration, consider: longer training (the val curves were still improving at 200k for balanced/backfill), reward aligned to the composite (current reward ≠ composite; backlog shaping may over-penalise), larger n_steps/epochs, curriculum nominal→stress, or imitation warm-start from fifo/swept-R0.9. Oracle analysis suggests switching gains concentrate in peak avoidance at reconnects — a shaped reconnect bonus/penalty may target that.
2. **Continuous-R collapse** (R→0 trap: undelivered backfill has no delay cost, backlog term too weak vs fresh-delay gains). Needs reward redesign (delivered-backfill-rate term / α-fairness) before any continuous claim; exported cont model is parity-exact but behaviourally degenerate — do not deploy as-is in Phase 4 benchmarks without labelling.
3. **K=5 instability/chattering** (best-checkpoint-dependent; 18 switches/min worst episode). K=10 is the safer primary.
4. **Phase 4 protocol:** Java `AiMetaPolicy` loads these JSONs (pure-Java forward, frame-stack mirror, argmax deterministic), then **first** held-out evaluation: test (nominal/stress), crossnode (unseen apps+sessions — note low ρ≈0.14–0.18 regime), ghent-unseen (zero-shot outage regime), plus synthetic regression grid. Test set remains locked until that single pre-registered evaluation.
5. **Compute:** full sweep wall ≈ 2.7 h (15 runs) + ~41 min baselines (concurrent) + evals; twin at ~3.1 s/episode (bare) is the bottleneck for any longer training — profiling-guided optimisation (event handling) or GPU-batched twin variants are worth one iteration before committing to longer runs.