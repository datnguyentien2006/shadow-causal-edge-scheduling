# V2-Phase 2-Local report

## 1. Hardware shootout (RTX 4050 laptop, 16 logical CPU, 16.9 GB RAM)
Production geometry E=32, T=128, seq 32, num_minibatches=4 (32 chunks/mb), 2000-tick
episodes, 12,288 steps post-JIT (`v2/reports/local_hardware_shootout.json`):

| config | steady_state_total_sps | projected 5M |
|---|---:|---:|
| cpu_4t | ~1,300 | 64.0 min |
| **cpu_8t (winner)** | **~1,315** | **63.4 min** |
| cuda_rtx4050 | ~1,007 | 82.8 min |

Root cause of the 2G local regressions: `UnifiedBatch.step_code` rebuilt the plan with
per-env x per-tick x per-edge Python scalar writes (~7.7k numpy ops per macro). It is now
fully vectorized over (E, K, N); env_step dropped from ~175 ms to ~6 ms per macro call.
Validation "regression" (26.9 s) was the un-cached baseline episodes plus 2x slots, not
code: warm-cache fast-subset evals are ~7 s.

## 2. Reward-to-SLA alignment (`v2/reports/reward_alignment_receipt.json`) - PASS
128 Stage-2 episodes, random bounded + Fixed-C2 policies:
Clean-A Spearman rho **0.9496** (Pearson 0.986), Imperfect-B Spearman rho **0.9677**
(Pearson 0.966) vs -SLA_v3; reward is exactly the dense -SLA signal, no sign flips.
Identity test PASS (0.0 KL/clipfrac); Phase-1 gates 1/2/3/5/7 PASS (7.1e-15); 11/11 V1 intact.

## 3. 262,144-step local mini-pilot (`v2/runs/local_minipilot_262k`)
- 262,144 steps in **618 s**, final steady **1,034 sps**, projected 5M **80.6 min**,
  0 NaN/Inf, clipfrac 0.0, KL ~1e-5..3e-4, positive finite GRU/NodeMLP grads.
- Validation progression (fast subset, 2 episodes/split):
  A_v2 75.5 -> 76.0 (FIFO 72.37, Fixed-C2 75.54), B_v2 61.04 -> 60.59
  (Fixed-C2 61.04, DPP-C2 59.11), joint gain -2.19 -> -2.15, collapse_flag 0.
  Verdict at 262k: **NO-GO** (policy has not yet beaten the best baselines).
  NOTE: absolute values are not comparable to the 2F smoke numbers (those averaged
  1 episode/split; this averages 2).
- `--resume-auto`: PASS (262,144 -> 270,336 in 16.8 s, 795 sps).
- `best_joint_model.json` exported with parity receipt; `live_curves.png` generated.

# V2-Phase 2-DomainAlign (2026-12-22) - receipts

## D1. Domain audit (`v2/tests/audit_domain_alignment.py` -> stdout in v2/reports/)
- Real Val A: b_cap=0 (UNBOUNDED), condB=0, 6550 ticks; rb sweep mean 61.70/73.08/75.54/76.71/75.83
  (rb=0 best). Per episode the direction is MIXED: derated/ep000 25.08 -> 17.01 (rb=0.45 best),
  faulty/ep001 188.79 -> 255.44 (rb=0 best).
- Real Val B: b_cap=2000, delay 3, loss 2; sweep 64.28/63.78/61.04/60.39/59.96 (rb-up slightly better).
- OOD smoking gun: `obs_from_env` passed `max(b_cap, 1)` -> with b_cap=0, g[0..2]=(qn+qb)/1
  clipped at 10 and g[10]=log1p(1)/log1p(8000)=0.0771 (train was 0.69-1.0).
- Real train-split inventory: 67 episodes under data/traces/v1_v2_train_nominal,
  hard denylist assert (val/test/crossnode/ghent_unseen/test_n32) -> 0 hits PASS.

## D2. Fixes
- `eval_val_v2.obs_from_env`: cap_b = b_cap if b_cap>0 else 1200 (C_NOM) - unbounded buffers are
  no longer treated as capacity 1. After: Val A g[10]=0.789 (inside train range), g[0..2] 0-10.
- `procedural_gen`: Clean-A b_cap=0 (matches real Cond A semantics); hybrid sampler
  `generate(..., real_frac=0.5)` mixing REAL V1 train windows (2000 ticks from offset >= 500,
  post-warmup) with aligned procedural episodes; batch regime balance forced to ~45/55;
  real A uses b_cap=0, real B b_cap=2000/delay 3/loss 2; dirty regimes + 67 Azure traces stay
  active on the procedural side.
- `train_recurrent_ppo` / `run_local_pilot`: `--real-frac 0.5`, `--min-lr-ratio 0.35`
  (LR floor was 0.1x -> second-half KL decay).

## D3. Post-alignment verification (`v2/tests/verify_domain_alignment.py`)
- 40-episode Clean-A sweep (b_cap=0): 61.22/54.44/54.53/54.54/54.60 -> the mandated assertion
  `mean_SLA(rb0) < mean_SLA(rb0.2)` **FAILED** (b_cap=0 alone does NOT flip the direction;
  real val direction is mixed per episode). Conservation error 0.0, 0 NaNs.
- 40-episode Imperfect-B sweep: 31.88/26.20/26.23/26.27/26.38; conservation 0.0, 0 NaNs.
- g overlap after cap fix (min/mean/max): PROC A 2.61 mean (max 10) vs REAL A 1.71 mean (max 10);
  PROC B g[0..2] ~0.005-0.022 vs REAL B 0.25-0.38 (queue scale still smaller on B).
- Hybrid sanity (16 envs, real_frac=0.5): 8 real windows, condA/condB = 7/9, Azure nodes 67,
  archetypes include correlated_tsunami, bursty_dirty_cp, backlog_shock, regime_shift,
  forbidden real paths: [] PASS.

## D4. Gate A after domain alignment - PASS
| regime | Fixed-C2 | ShadowNet-V2 | drop | median KL | clipfrac | EV |
|---|---:|---:|---:|---:|---:|---:|
| Clean-A | 246.817 | 216.864 | **29.95 (12.1%)** | 0.00467 | 0.043 | 0.9981 |
| Imperfect-B | 149.804 | 141.845 | **7.96 (5.3%)** | 0.00609 | 0.063 | 0.9983 |
Identity PASS (0.0/0.0/0.0, value 1.04e-07); Gates 1/2/3/5/7 PASS (7.105e-15, 1.519e-07,
V1 11/11 unchanged, 0 leakage).

## D5. Gate B v7 (`v2/runs/local_calib_524k_v7`) - 5 of 6 criteria pass
| receipt | observed | target | verdict |
|---|---|---|---|
| val_eval_s (4 evals) | 6.15 / 6.07 / 5.99 / 5.94 (cache HIT) | <= 12 s | PASS |
| steady_state_total_sps | 927.9 (5M ETA 89.8 min) | >= 800 / <= 1.8 h | PASS |
| median approx_kl 1st/2nd half | 0.00671 / 0.00570 | [0.003, 0.025] both | PASS |
| mean clipfrac | 0.0810 | [0.02, 0.22] | PASS |
| NaNs | 0 | 0 | PASS |
| mean_rb_A | 0.2091 | < 0.20 | **FAIL (by 0.0091)** |
| val_A_v2 | 66.790 | < 75.54 | PASS (beats FIFO 72.37) |
| std_dn_B | 0.2827 | >= 0.08 | PASS |
| val_B_v2 | 59.598 | < 61.04 | PASS (not below DPP-C2 59.108) |
| best joint / parity / collapse | +5.0362 / 8.27e-08 / False | > -2.1686 | PASS |

Val progression (A_v2/B_v2/joint): 0: 75.51/61.04/-2.169; 131k: 72.73/59.98/+0.616;
262k: 78.15/59.23/-2.514; 393k: 66.36/60.01/+4.996; 524k: 66.79/59.60/+5.036.
Adaptivity at 524k: mean_rb_A 0.209, mean_rb_B 0.231, std_dn_B 0.283, collapse_flag False.
Pilot go_verdict: NO-GO (Cond B 59.598 not below DPP-C2 59.108).
Verdict: **NOT READY (strict)** - one sub-criterion (mean_rb_A < 0.20) misses by 0.009.

## D6. Full Validation snapshot of v7 (524k) - `--include-n32` (`v2/reports/v7_524k_full_val_snapshot.json`)
160 slots, baselines 720.0 s (full-suite cache fill) + policy 271.8 s.
| group | ShadowNet-V2 | Fixed-C2 | DPP-C2 | FIFO | RL-25 |
|---|---:|---:|---:|---:|---:|
| Cond A (all val) | **45.564** | 47.528 | 47.085 | **45.150** | 46.756 |
| Cond B (all val) | **48.632** | 48.720 | 49.645 | 87.721 | 82.065 |
| N=32 (A/B same slots) | **47.996** | 48.482 | 49.050 | 77.947 | - |
joint_gain_score -0.368, go_verdict false (Cond A FIFO 45.150 still 0.41 pts ahead).
Per-episode Cond A mean_rb: derated ep000 **0.267**, derated ep001 **0.253**, faulty ep001 **0.048**
(the policy separates rb per regime: low rb exactly where the rb=0 sweep wins).

## D7. Status
The operator (user) has reviewed the v7 curve and **APPROVED the 5M local pilot**:
at 10.5% of the budget the policy already beats FIFO on Cond A (66.79 vs 72.37 on the fast
subset), Fixed-C2 on Cond B, and holds KL 0.0067/0.0057 across halves with 0 NaNs.
The full-suite snapshot above is recorded verbatim; note it is a single 524k checkpoint,
not the 5M endpoint.
Launch (user's own terminal, ~90 min):
`python v2/train/run_local_pilot.py --run-dir v2/runs/local_5m_v7 --total-steps 5000000 --eval-every 250000 --checkpoint-every 250000 --seed 101 --val-fast-subset`
Resume after Ctrl+C: add `--resume-auto`.

## 4. Full 5M launch (not run)
`python v2/train/run_local_pilot.py --run-dir v2/runs/local_5m --total-steps 5000000 --eval-every 250000 --val-fast-subset --resume-auto`

---

# V2-Phase 2 GateB-Breakthrough (2026-12-22) - receipts

## O1. Subagent orchestration
All 5 `bf-*` dispatches were attempted; every one returned
`Free usage limit reached. Connect a provider or subscribe to OpenCode Go to keep going, or switch models.`
(`bf-work-research` #1/#2/#3 errored; the impl/QA slices were then taken over by the Primary Agent
per the rate-limit fallback policy - no silent model switch). No `BF-QA-CODE`/`BF-QA-AUDIT`
verdict exists for this round; the Primary Agent ran their narrow checks instead.

## O2. Forensic findings (primary-agent fallback receipts: v2/reports/research*_stdout.txt)
- **Clean-A rb direction**: 40 scaled Stage-2 Clean-A episodes at rb {0.0,0.1,0.2,0.3,0.45}:
  mean SLA 61.53 / 56.65 / 56.34 / 56.28 / 56.07 (rb=0 WORST). Real Val Cond A mean:
  61.70 / 73.08 / 75.54 / 76.71 / 75.83 (rb=0 BEST). The inversion persists after
  matching real offered load (81.3 pkts/tick at capacity 96-108) and after reducing the
  procedural backfill stream; real val is itself mixed per episode (derated ep000 prefers
  rb=0.45). No generator change was kept beyond the congestion scaling (median SLA band).
- **Train<->Val OOD** (g/x stats, `shadow_observer.observe`): val g[0..2] reach the 10.0 clip vs
  train max ~1.0; g[10] train 0.69-1.0 vs val 0.077 (val Cond A uses edge_buffer_capacity=0);
  x[2] train <=1.0 vs val 10.0; x[3]/x[8] saturate 10.0. Honest OOD gap remains.
- **524k v5 KL collapse**: NOT std shrinkage - checkpoint log_std_rb -1.20 -> -1.10,
  log_std_node -1.10 -> [-0.86, -1.10] (std ROSE). 16/40 updates had kl<1e-3, all after
  update 23. Root cause: critic value-loss dominated the shared trunk (critic_head raw
  grad 167.8 vs head_rb 0.46, gru 5.66, head_ctx 5.30) and joint grad clipping starved the
  policy gradient.
- **dn/db attenuation**: node logp is a masked mean over N (~1/N per-node sensitivity vs
  the scalar rb action); x[3] has 38.7% of active values in the tanh saturation zone;
  entropy ignores std_node[1]; log_std_node had no floor.

## O3. Fixes applied (primary agent, fallback for `bf-work-impl-a`)
`v2/models/shadownet_v2.py`: critic pooling detached from the actor trunk.
`v2/train/train_recurrent_ppo.py`: runtime `--gamma/--gae-lambda` (default MC 1.0/1.0 for
Gate A), `--ent-start/--ent-end`, log_std bounds [-1.45,-0.35] rb and [-1.15,-0.20] node,
ev_A/ev_B/log_std columns persisted in metrics.csv.
`v2/train/run_local_pilot.py`: defaults T=128 (4096 steps/update -> 128 updates/524k),
GAE(0.998, 0.95), entropy 0.004 -> 0.002.
`v2/gen/procedural_gen.py`: Clean-A congestion scaling kept (target 105-165/tick; the
105-165 band keeps median Fixed-C2 SLA ~56 in the useful 15-70 band).

## O4. Gate A re-check (`v2/reports/ppo_overfit_gate_receipt.json`) - PASS
| regime | Fixed-C2 | ShadowNet-V2 | drop | median KL | clipfrac | EV |
|---|---:|---:|---:|---:|---:|---:|
| Clean-A | 246.817 | 230.701 | **16.12 (6.5%)** | 0.00473 | 0.039 | 0.9986 |
| Imperfect-B | 149.804 | 141.845 | **7.96 (5.3%)** | 0.00609 | 0.063 | 0.9983 |
Integrity: `test_ppo_identity.py` PASS (max_logp_diff 0.0, kl 0.0, clipfrac 0.0, max_value_diff
1.19e-07); Phase-1 gates 1/2/3/5/7 PASS (V1 parity 7.105e-15, JSON parity 1.519e-07, V1 freeze
11/11, 0 test leakage).

## O5. Gate B v6 (`v2/runs/local_calib_524k_v6`) - NOT READY
| receipt | observed | target | verdict |
|---|---|---|---|
| val_eval_s (4 evals) | 7.8 / 7.0 / 6.6 / 8.4 (cache HIT) | <= 12 s | PASS |
| steady_state_total_sps | 907.9 (5M ETA 91.8 min = 1.53 h) | >= 900 / <= 1.6 h | PASS |
| median approx_kl 1st / 2nd half | 0.00706 / 0.00168 | [0.003, 0.025] both | 1st PASS, 2nd FAIL |
| mean clipfrac | 0.0626 | [0.02, 0.22] | PASS |
| NaNs | 0 | 0 | PASS |
| mean_rb_A / val_A_v2 | 0.348 / 76.345 | < 0.20 / < 75.54 | FAIL |
| std_dn_B / val_B_v2 | 0.149 / 63.874 | >= 0.08 / < 61.04 | std PASS, SLA FAIL |
| joint (best) | -2.3039 at step 0 | better than step 0 | FAIL |
| export parity | 4.286e-08 | < 1e-6 | PASS |

Val progression (A_v2 / B_v2 / joint): 0: 75.707/61.037/-2.304; 131k: 75.326/61.774/-2.644;
262k: 75.555/64.150/-4.749; 393k: 76.860/63.426/-5.057; 524k: 76.345/63.874/-5.068
(Fixed-C2 A 75.542, FIFO A 72.372; Fixed-C2 B 61.037, DPP-C2 B 59.108). Adaptivity at 524k:
mean_rb_A 0.348, mean_rb_B 0.127, std_dn_B 0.149, collapse_flag False.
Progress vs v5: std_dn_B 0.035 -> 0.149 (fixed), first-half KL healthy (0.0071), speed 1246 ->
908 sps. Remaining blocker: the learned direction is still wrong on BOTH regimes
(mean_rb_A drifted to 0.348; val_B worsened to 63.87). Verdict: **NOT READY FOR 5M** -
no 5M launch command is issued.

---

# V2-Phase 2-RootCauseFix (2026-12-22) - receipts

## R1. Forensic audit (`v2/tests/audit_v2_blockers.py` -> `v2/reports/audit_v2_blockers_receipt.json`)
- **2.32 vs clipfrac=0/KL=5e-6**: no contradiction. The trainer's `kl` is the mean of
  per-minibatch PRE-step k3 (epoch-0 ratios are ~1 by construction) -> it under-reports
  the final policy movement ~4x (audit: logged 0.0204 vs post-update replay k3 0.0797,
  max |log ratio| 2.323). The overfit run's 5e-6 was a policy that had already stopped
  moving (std decay), and its 174.90 episode had essentially no rb headroom
  (drb=+0.3 -> 174.87, max constant-action headroom 9.1 only via node actions).
- **Reward was a clock, not action credit**: level reward -SLA_t is 0 for the first ~32
  macros and ramps 0 -> -74 inside one rollout; cross-env std at the last step 0.59 vs
  GAE bucket means -2 -> -299. Fixed: incremental reward -(SLA_t - SLA_{t-1}) in
  `VecEdgeEnv._macro_outputs` (telescopes exactly to -SLA_T).
- **Chunk truncation taught the wrong direction**: constant rb=+0.8 beats rb=0 by 32 pts
  at macro 256 but loses by 68 pts terminally; with boot=0 at every 128-macro chunk
  boundary the short-horizon objective prefers rb-up (`diag_gateA_lag`). Fixed: full-
  episode rollouts (T=416 for 2000-tick training episodes) + chunk-boundary bootstrap
  `ro.NEXT_VAL` (prev/EMA snapshot-restore) + MC advantages (lambda=1.0, gamma=1.0).
- **Clean-A congestion**: 100+ Stage-2 Clean-A episodes under Fixed-C2 had
  min/p25/median/p75/max SLA 0.18/0.20/0.22/1.74/239.4, only 16.7% >= 10 (median offered
  load 31 pkts/tick). Fixed: `ProceduralEnvGen` scales only condB==0 arrivals toward
  105-165 pkts/tick (never down). Imperfect-B median 3.17 (39.8% >= 10) unchanged.
- **Reward-return sign**: Spearman(discounted return, -SLA) on Imperfect-B 0.905
  (gamma 0.995) vs 0.942 (gamma 0.999); gamma=1 is exact for terminal SLA.
- **val_eval 689 s**: not a cache key bug - baselines were cached (`baselines_s=0.0`);
  `do_eval = step - start_step >= eval_every` stayed true after the first threshold,
  so 97 evals x ~7 s ran. Fixed to gate on since-last-eval; fast-subset baselines
  prebaked (8 slots x 4 baselines) into `v2/eval/val_baselines_v1_exact.json` with a
  hard `baseline_cache=HIT` assert.

## R2. Gate A - overfit on proven-headroom real episodes (PASS)
`v35_val_N6_faulty/ep001` (audit headroom: Cond A 58.0 pts, Cond B 25.0 pts), full-episode
rollouts, 35 updates:
| regime | Fixed-C2 | ShadowNet-V2 | drop | median KL | clipfrac | EV |
|---|---:|---:|---:|---:|---:|---:|
| Clean-A | 246.817 | 218.328 | **28.49 (11.5%)** | 0.00518 | 0.051 | 0.9975 |
| Imperfect-B | 149.804 | 145.438 | **4.37 (2.9%)** | 0.00561 | 0.063 | 0.9981 |

Integrity: `test_ppo_identity.py` PASS (max_logp_diff 0.0, kl 0.0, clipfrac 0.0, value 8.9e-08);
Phase-1 gates 1/2/3/5/7 PASS (V1 parity 7.105e-15, JSON parity 1.5e-07, V1 freeze 11/11,
0 test leakage).

## R3. Gate B - 524,288-step pilot v5 (`v2/runs/local_calib_524k_v5`) - NOT READY
Command: `python v2/train/run_local_pilot.py --run-dir v2/runs/local_calib_524k_v5 \
  --total-steps 524288 --eval-every 131072 --checkpoint-every 262144 --seed 101 --val-fast-subset`

| receipt | observed | target | verdict |
|---|---|---|---|
| val_eval_s (4 evals) | 8.893 / 7.295 / 9.070 / 7.476 (baseline_cache=HIT 0.00 s) | <= 10 s | PASS |
| steady_state_total_sps | 1246.2 (5M ETA 66.9 min) | >= 800 | PASS |
| median approx_kl | 0.00164 | [0.003, 0.025] | FAIL |
| mean clipfrac | 0.0451 | [0.02, 0.22] | PASS |
| NaNs / header | 0 / 18 clean columns | 0 | PASS |
| export parity | 4.286e-08 | < 1e-6 | PASS |
| learning direction A/B | best joint at step 0 (-2.3039); later -3.29..-2.50 | clearly better than step 0 | FAIL |

Val progression (A_v2 / B_v2 / joint): step 0 75.71/61.04/-2.304; 133k 76.70/61.40/-3.293;
266k 76.50/61.51/-3.241; 399k 76.03/61.59/-2.978; 532k 75.78/61.21/-2.498
(Fixed-C2 A 75.54, FIFO A 72.37; Fixed-C2 B 61.04, DPP-C2 B 59.11). Final adaptivity:
mean_rb_A 0.305, mean_rb_B 0.215, std_dn_B 0.035, collapse_flag False.
No eval ever beat the step-0 policy; approx_kl decayed to ~1e-5 in the second half
(std shrinkage under decaying entropy). Verdict: **NOT READY FOR 5M** - no launch command.
