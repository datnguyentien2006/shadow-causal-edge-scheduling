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

# V2-Phase 2-Full5M-Execution (2026-12-22) - receipts

## F1. Execution & stability (`v2/runs/local_5m_v7`, frozen commit cbf426a)
Detached launch PID 14568; **0 auto-resumes** (no crash); watchdog guard never tripped.
- Train wall **13,646 s = 227.4 min** (host shared with llama-server/ollama -> sustained
  **379.4 sps**, not the 90-min estimate); final 160-slot val baselines 1,012 s + policy 278 s
  (~21.5 min). Peak sampled process-tree RSS ~1,224 MB (guard 6,000 MB).
- **0 NaNs/Infs**; quarterly median approx_kl 0.00673 / 0.00613 / 0.00530 / 0.00326;
  mean clipfrac 0.0615; final ev_A 0.981, ev_B 0.912; live_curves.png 163,847 B.
- 1,221 PPO updates; log_std at end rb -0.495, node -0.196 (std pinned near the upper clamp).
- `best_joint_model.json` produced at **step 4,571,136** (fast-subset joint -0.2441).

## F2. Full 160-slot Validation (`final_full_val_report.json`, best model 4.57M)
| group | 5M best | v7 524k | Fixed-C2 | DPP-C2 | FIFO | RL-25 |
|---|---:|---:|---:|---:|---:|---:|
| Cond A (all val) | **41.577** | 45.564 | 47.528 | 47.085 | 45.150 | 46.756 |
| Cond B (all val) | 70.041 | **48.632** | 48.720 | 49.645 | 87.721 | 82.065 |
| N=32 (derated A / faulty A) | 9.105 / **62.739** | - | 10.674 / 82.940 | 10.247 / 83.117 | 9.671 / 77.302 | - |
joint_gain_score **-17.924**, go_verdict **False**, collapse_flag False, std_dn_B 0.135.
Per-split (v2 vs Fixed): N32-derated B 76.01 vs 30.33; N32-faulty B 95.46 vs 69.99;
N6-derated B 36.52 vs 27.89; N6-faulty B 72.17 vs 66.68; N6-faulty A 80.58 vs 81.84.

## F3. Final-step checkpoint vs best
`final_step5m_model.json` (step 5,001,216, export parity **6.381e-08**): fast subset
A 75.542 / B 61.037 = **exactly Fixed-C2** -> the policy collapsed to ~zero residual at the
end of training, so the 4.57M best checkpoint stays #1 and no full val was run on the final
model (per the decision rule). Per-episode mean_rb Cond A (best model): derated ep000
0.0048, derated ep001 0.0051, faulty ep001 0.0314; mean_rb_A 0.0067, mean_rb_B 0.0166
(the policy drives r_b to the floor - great for Cond A, harmful for Cond B).

## F4. Export & latency
best_joint_model.json 162,925 B, 6,023 params, schema missing = []; export-time parity
**3.597e-07** (metrics.csv step 4,571,136). Pure-NumPy latency (2,000 steps): N=6 mean
0.124 / p95 0.209 / p99 0.274 ms; N=32 mean 0.154 / p95 0.298 / p99 0.329 ms - all
**< 0.5 ms**. V1 freeze re-verified: **11/11 unchanged**.

## F5. Verdict
**NO-GO** for Phase 3 as-is: the 5M best checkpoint is the strongest Cond-A policy ever
measured (41.58, beats FIFO 45.15) but regressed Cond B to 70.04 (v7 was 48.63), so the
joint score (-17.92) is far worse than v7's (-0.37). Machine-readable receipt:
`v2/reports/pilot_5m_v7_final_receipt.json`.

# V2-Phase 2-DualRegimeFix (2026-12-22) - receipts

## G1. Forensics (`v2/tests/audit_5m_condb_collapse.py` -> `v2/reports/audit_5m_condb_collapse.json`)
- 5M val trajectory: best B at 761,856 (58.82), best A at 4,571,136 (65.97), best joint at
  4,571,136 (-0.244 fast). Per-eval mean_rb was not persisted (noted honestly).
- final_step5m_model.json: head_rb.W and node_mlp.W2 are exactly 0.0 (best_joint: 0.70/0.96) and
  deterministic delta_rb = [0,0] -> the policy collapsed to Fixed-C2 DURING training (not an
  export bug; export parity 6.38e-08).
- Causal g separation (Real A vs B): top dims g[8] (growth_b A +0.04 vs B -2.13), g[1], g[2],
  g[0], g[12], g[9]; g[14] was identically 0 because `missing` was never incremented (dead loss
  feature) -> Cond-B drop pressure was invisible.
- Procedural Imperfect-B before fix: rb0 - rb[0.2..0.45] = 3.85 pts (< 5.0 target), backlog
  area ~12, drops ~3.4k/env; after scaling arrivals to 160-220/tick: **7.73 pts**, drops ~79k/env.

## G2. Fixes
- `procedural_gen`: Imperfect-B arrivals scaled (160-220 pkts/tick) for real B_cap pressure.
- `shadow_observer`: g[14] now an EMA of stale-heartbeat fraction (strictly causal counter).
- `eval_val_v2`: fast subset adds 2 N32 episodes (12 slots; baselines pre-baked - cache HIT).
- `train_recurrent_ppo`: regret-guarded best-model selector (2.5x hinge penalty if either
  regime is worse than Fixed-C2) + milestone checkpoints ckpt_1m..4m.

## G3. Gate A after the fixes - PASS
Clean-A 246.817 -> 216.864 (-29.95, 12.1%), KL 0.0047, EV 0.9981;
Imperfect-B 149.804 -> 141.166 (-8.64, 5.8%), KL 0.0052, EV 0.9981.
Identity PASS (0.0/0.0/0.0); Gates 1/2/3/5/7 PASS (7.105e-15, 1.519e-07, 11/11 V1, 0 leakage).

## G4. Gate B v8 (`v2/runs/local_calib_524k_v8`) - NOT READY
| receipt | observed | target | verdict |
|---|---|---|---|
| val_eval_s (4 evals) | 26.6 / 22.3 / 24.4 / 23.5 (cache HIT) | <= 15 s | FAIL (12-slot subset + host load) |
| steady_state_total_sps | 328.1 (5M ETA 254 min) | >= 750 | FAIL |
| median approx_kl 1st/2nd half | 0.00909 / 0.00321 | [0.003, 0.025] | PASS |
| mean clipfrac / NaNs | 0.0839 / 0 | [0.02, 0.22] | PASS |
| mean_rb_A vs mean_rb_B | 0.2018 vs 0.2029 (gap 0.001) | B-A >= 0.08 | FAIL |
| std_dn_B / collapse_flag | 0.0045 / **True** | >= 0.10 / False | FAIL |
| fast subset A / B | 52.95 / 48.84 vs Fixed 51.72 / 44.94 | beat Fixed | FAIL |
| full A / B / joint | 47.460 / 48.699 / -2.537 | A < 45.56, B < 48.72 | A FAIL, B marginal PASS |
| N32 A/B (derated, faulty) | 10.68/30.32, 82.90/69.99 | beat Fixed both | ~tie |

The guarded selector kept the step-0 model: fast joint never beat -2.601, and the final policy
collapsed to rb ~0.2018, dn ~0.005 (Fixed-C2 equivalent, collapse_flag True). Snapshot:
`v2/reports/v8_524k_full_val_snapshot.json`.

# V2-Phase 2-V9-Goldilocks (2026-12-22) - receipts

## H1. Step-1 audit (read-only, exact lines)
- (a) Exact-zero head decay: there is **no** weight_decay / AdamW / L2 / rollback - the
  optimizer is plain Adam(eps=1e-5) (`train_recurrent_ppo.py:565`). The bound-able mechanism is
  the log_std ceiling (`:62-63`) which the entropy bonus keeps pushing up (`:116`); with
  exploration noise at max and unit-normalized advantages, the mean-path heads random-walk
  and can decay to ~0 while the stochastic policy stays noisy.
- (b) Guarded selector (`:671-675`): `pen = 2.5*(max(0,B-fixedB)+max(0,A-fixedA))`,
  `guarded = joint - pen`. Step-0 set `best=-2.60` and no later eval beat it (fast-subset
  noise of ~0.2 was enough because all later joints were worse), freezing the export.
- (c) mean_rb/std_dn missing from metrics rows: they are computed in `eval_val_v2.py:244-256`
  but the row dict (`:656-662`) and `KEYS` (`:634`) never carried them.

## H2. Fixes
- Imperfect-B target load 160-220 -> **95-125** pkts/tick (Goldilocks).
- log_std ceilings **-0.50 (rb) / -0.40 (node)** (`:62-63`).
- Guarded selector: **0.5-pt tolerance + 2.0x hinge** (`:671-675`).
- metrics.csv now persists `mean_rb_A, mean_rb_B, std_dn_A, std_dn_B` (+ `guarded_score`);
  header/KEYS width assertion: 27 columns.

## H3. Goldilocks verification (40 Procedural Imperfect-B episodes)
median Fixed-C2 SLA **31.48** (target 35-65, slightly low), drops/env **14,090**
(target 10-22k PASS), rb sweep 57.29/44.55/43.55/43.08/43.24 -> rb>=0.2 beats rb=0 by
**14.0 pts** (target 4.0-6.5: stronger than requested, reported honestly).

## H4. Gate A - PASS
Clean-A 246.817 -> 216.864 (-29.95, 12.1%), KL 0.0047, EV 0.9981; Imperfect-B 149.804 ->
141.166 (-8.64, 5.8%), KL 0.0052, EV 0.9981. Identity PASS (0.0/0.0/0.0).
Gates 1/2/3/5/7 PASS (7.105e-15, 1.519e-07, 11/11 V1, 0 leakage).

## H5. Gate B v9 (`v2/runs/local_calib_524k_v9`) - NOT READY
| receipt | observed | target | verdict |
|---|---|---|---|
| val_eval_s | 27.5 / 33.7 / 30.4 / 38.7 (cache HIT) | <= 15 s | FAIL (host load + 12 slots) |
| steady sps / 5M ETA | 236.7 / 352 min | >= 750 | FAIL |
| median approx_kl 1st/2nd half | 0.00853 / 0.00340 | [0.003, 0.025] | PASS |
| mean clipfrac / NaNs | 0.0814 / 0 | [0.02, 0.22] | PASS |
| mean_rb_A / mean_rb_B (final) | 0.2018 / 0.2029 (gap 0.001) | B-A >= 0.08 | FAIL |
| std_dn_B (final) / collapse | 0.0045 / **True** | >= 0.10 / False | FAIL |
| best_joint at step 0? | yes (no eval beat -2.6007) | not step 0 | FAIL |
| full A / B / joint | 47.460 / 48.699 / -2.537 | A < 47.528 -> 45.56; B < 48.72 | A marginal PASS, well short of v7 |
| N32 means v2 vs Fixed | 10.68/30.32/82.90/69.99 vs 10.67/30.33/82.94/69.99 | beat both | ~tie |

Fast progression (A/B/joint/guarded): 0: 51.70/44.86/-2.60/-2.60; 131k: 52.36/45.58/-4.06/-4.62;
262k: 52.64/49.00/-8.16/-16.12; 393k: 52.06/47.40/-5.78/-9.71; 524k: 49.69/47.93/-3.97/-8.97.
Mid-run the policy DID move node actions (std_dn_B 0.335 at 262k, rb_B 0.258 at 393k) but it
converged back to Fixed-C2-equivalent by 524k (per-episode rb ~0.200 everywhere).
v7-524k remains the best Phase-2 candidate (A 45.564 / B 48.632 / N32 47.996).

# V2-Phase 2-V10-CleanRestore (2026-12-22) - receipts

## J1. Step-1 audit (`v2/tests/audit_v9_vs_v7.py` -> `v2/reports/audit_v9_vs_v7.json`)
- (a) CLUE A CONFIRMED: the v9 524k policy had rb_A 0.147 / rb_B 0.166 / std_dn_B 0.246 /
  collapse 0, while `best_joint_model.json` metadata = step 0 (the earlier summary conflated them).
- (b) CLUE B **RESOLVED - the weights are NOT zero**: strict PPONet load of
  `local_5m_v7/latest_checkpoint.pt`: head_rb.W max 0.261 / l2 0.635, node_mlp.W2 max 0.414 /
  l2 1.006, gru.weight_hh l2 10.08, log_std_rb -0.4946. Deterministic probe: delta_rb
  [-0.314, +0.167], mean|delta_n| 1.74 -> the 5M policy is ACTIVE. The earlier "exact 0.0"
  and "final == Fixed-C2" readings were artifacts of loading the checkpoint into a bare
  actor (all `actor.`-prefixed keys silently dropped -> zero-init model).
- (c) g[14] is bounded [0,1] and scale-invariant: proc Clean-A 0.0000 everywhere,
  proc Imperfect-B mean 0.0199 / p95 0.0957 / max 0.5624; real Cond A 0.0 (both N6/N32);
  real Cond B N6 0.0616/0.1995/0.2705 and N32 0.0756/0.1767/0.2209 (min/p95/max).
  Train and Val ranges overlap; no 2,000-vs-6,550-tick OOD drift -> KEPT AS-IS.
- (d) v7-524k on the 12-slot fast subset (true 1:1 baseline): A 45.811 (Fixed 51.72,
  FIFO 49.07), B 43.843 (Fixed 44.94), joint +4.537, std_dn_B 0.276, collapse False.

## J2. Restores + upgrades
- Imperfect-B load inflation REMOVED (back to the v7 cbf426a distribution).
- log_std bounds restored to [-1.45, -0.35] (rb) / [-1.15, -0.20] (node).
- Kept: 12-slot fast subset incl. N32 Cond B, 27-column metrics with per-eval adaptivity,
  regret-guarded selector (0.5-pt tolerance, 2.0x hinge).
- Added: milestone JSON exports per eval in `<run_dir>/milestones/eval_step_<step>.json`.

## J3. Gate A - PASS
Clean-A 246.817 -> 216.864 (-29.95, 12.1%), KL 0.0047, EV 0.9981; Imperfect-B 149.804 ->
141.166 (-8.64, 5.8%), KL 0.0052, EV 0.9981. Identity PASS (0.0/0.0/0.0).
Gates 1/2/3/5/7 PASS (7.105e-15, 1.519e-07, 11/11 V1, 0 leakage).

## J4. Gate B v10 (`v2/runs/local_calib_524k_v10`) - best non-v7 calibration
| receipt | observed | target | verdict |
|---|---|---|---|
| val_eval_s | 43.1 / 42.9 / 40.1 / 47.0 (cache HIT) | <= 15 s | FAIL (host load) |
| steady sps / 5M ETA | 200.3 / 416 min | >= 750 | FAIL (host load) |
| median approx_kl 1st/2nd half | 0.00638 / 0.00537 | [0.003, 0.025] | PASS |
| mean clipfrac / NaNs | 0.0781 / 0 | [0.02, 0.22] | PASS |
| evidente EV (last update) | ev_A 0.986 / ev_B 0.853 | strongly positive | PASS |
| best_joint vs step 0 | step 131,072 guarded +0.797 vs -2.601 | beats step 0 | PASS |
| adaptivity best (131k) | rb_A 0.231, rb_B 0.254, std_dn_B 0.052, collapse False | B-A >= 0.08, std >= 0.10 | partially FAIL |
| adaptivity final (524k) | rb_A 0.322, rb_B 0.157, std_dn_B 0.247, collapse False | rb_B > rb_A | FAIL (inverted) |
| full A / B / N32 / joint | **46.322 / 48.146 / 48.02 / -0.709** | beat Fixed on all 3 | PASS (all 3 below Fixed) |
| vs v7-524k (45.564 / 48.632 / 47.996) | -0.76 / +0.49 / -0.02 | match or beat | mixed |

Per-episode Cond A mean_rb on the best model: derated ep000 0.2547, derated ep001 0.2488,
faulty ep001 0.1037. N32 means v2 vs Fixed: derated A 10.64/10.67, derated B 31.22/30.33,
faulty A 81.66/82.94, faulty B 68.54/69.99. Snapshot: `v2/reports/v10_524k_full_val_snapshot.json`.

# V2-Phase 2-V11-TrueSignal (2026-12-22) - receipts (STOPPED AT THE HARD PRE-TRAIN GATE)

## K1. Step-1 pillar audit (`v2/tests/audit_clean_a_inversion.py`, before receipts in v2/reports/)
5-pillar SLA_v3 at rb 0.0 / 0.20 / 0.35:
- PROC Clean-A (20 eps): fresh 53.05/53.33/53.54 (FLAT), back 0.06/0.20/0.17,
  undel **6.44/1.17/0.18**, SLA 59.54/54.70/53.89.
- REAL Val A faulty ep001: fresh **138.79/241.69/253.75**, undel 50.0/1.84/0.0,
  SLA 188.79/246.82/254.67. REAL Val A derated ep000: SLA 25.08/22.89/17.85.
- REAL TRAIN (20 eps) Cond A: SLA 4.09/5.45/12.44 (rb=0 best); Cond B: 27.87/27.95/30.23.
- Real train* inventory: `data/traces/v1_v2_train_nominal` = 67 episodes; hard denylist
  (val/test/crossnode/ghent_unseen/test_n32) -> 0 forbidden.
- Mechanism: procedural rb ordering is set by the UNDELIVERED pillar (backfill left in the
  queues) with a saturated fresh pillar, whereas real Val A is set by the FRESH pillar
  (prioritizing fresh, low rb, wins). Different physics-like causes for the same knob.

## K2. Pre-train sweep gate - **FAILED** (hard gate, so Gate B v11 was NOT run)
| setting | Clean-A rb0 / rb0.2 / rb0.35 | Clean-A gate | Imperfect-B median | B gap | B gate |
|---|---|---|---|---|---|
| before | 60.27 / 51.60 / 51.69 | FAIL | 1.95 | 1.48 | FAIL |
| after (faults 0.6, B 65-85) | **7.73 / 8.05 / 8.04** | FAIL (sign OK, margin 0.31 < 3.0) | 7.27 | 4.90 | FAIL |
| after (faults 0.9, B 80-95) | 20.14 / 16.50 / 17.09 | FAIL | **26.67** | 11.46 | FAIL |

Retained configuration: Clean-A faults 0.6/10-200 (sign-correct) and Imperfect-B target
80-95 pkts/tick (median 26.67 in [18,45]). Each regime's sweep is independent of the other
regime's setting, so the final receipts are: Clean-A 7.73 vs 8.05 vs 8.04 (margin 0.31 < 3.0)
and Imperfect-B median 26.67 with an rb0 penalty of 11.46 (target 5.0-8.5). Conservation
error 0.0 and 0 NaNs in every sweep. The Clean-A direction is not robust: it flipped sign
between two nearby settings (7.73 vs 20.14), so the procedural generator cannot faithfully
reproduce real Cond A's rb ordering.

## K3. Stabilization knobs applied
min_lr_ratio 0.35 -> **0.12**; TARGET_KL 0.03 -> **0.015**; ent_end 0.002 -> **0.0015**;
log_std bounds unchanged [-1.45,-0.35]/[-1.15,-0.20]; g[14], 12-slot fast subset,
27-column metrics, guarded selector and milestones/ kept.

## K4. Integrity re-check - PASS
`test_ppo_identity.py` PASS (0.0/0.0/0.0). Gate A PASS both: Clean-A 246.817 -> **209.270**
(-37.55, 15.2%), Imperfect-B 149.804 -> **141.547** (-8.26, 5.5%), KL 0.005/0.006, EV 0.997.
Gates 1/2/3/5/7 PASS (7.105e-15, 1.519e-07, 11/11 V1 unchanged, 0 leakage).

## K5. Verdict
**NOT-READY** - the mandated hard pre-train gate did not pass, so Gate B v11 was not launched
(no `v11_524k_full_val_snapshot.json`). v7-524k remains the best Phase-2 candidate.

# V2-Phase 2-V12-RealAugHybrid (2026-12-22) - receipts (STOPPED AT THE HYBRID SWEEP GATE)

## L1. Real-trace domain randomization (in `procedural_gen.generate(real_frac>0)`)
All from the 67 TRAIN episodes only (`_real_train_episode` keeps the hard denylist
val/test/crossnode/ghent_unseen/test_n32; 0 hits in every batch):
- Multi-scale tiling: k = 1/2/4/6 distinct train traces (p 0.55/0.20/0.125/0.125) -> N = 6/12/24/32.
- Capacity/fault condition: 30% nominal, 35% derated (20-45% of nodes to 45-75% capacity),
  35% faulty (intermittent outages on 15-35% of nodes + brownout dips), plus a log-uniform
  capacity scale 0.08x-1x (capacity is only known train-side: meta capacity_C=1200 while the
  val capacity.csv is ~96-108 - an 11x domain gap; val is never read).
- Window: 2,000 ticks from offset >= 500 (post-warmup).
- Regime-specific mix: Cond A = 85% real-aug + 15% procedural Clean-A; Cond B = 60% real-aug +
  40% procedural Imperfect-B (80-95); overall 45% A / 55% B.

## L2. Actual hybrid-batch sweep gate (`v2/tests/verify_hybrid_batch_signal.py`)
| iteration | Hybrid Cond A | Hybrid Cond B | A gate | B gate (median / gap) |
|---|---|---|---|---|
| 1 (no capacity scale) | 4.28/3.49/3.52/3.67/4.00 | 19.94/18.72/18.42/18.88/19.31 | FAIL (rb0 worse 0.77) | FAIL (12.98 / 1.11) |
| 2 (capacity 0.08-1x, N<=32) | **30.49/32.62/33.83/33.87/34.56** | 52.94/52.96/54.72/57.00/59.13 | **PASS** (fresh-driven 23.85 < 28.31) | median **PASS** (27.63) / gap -3.02 **FAIL** |

Iteration 2 details: N-scale mix of real-aug envs {6: 25, 12: 12, 24: 6, 32: 4}; 0 forbidden paths;
conservation error 0.0; 0 NaNs; g[14] Cond A mean/max 0.0/0.0, Cond B mean 0.122 / max 0.536 (PASS).
The 2-iteration cap is reached with the Cond-B gap inverted (rb=0 better by 3.0), so per the hard gate
**Gate B v12 was NOT launched** (no `v12_524k_full_val_snapshot.json`).
`test_ppo_identity.py` PASS (0.0/0.0/0.0) after the generator changes. Gate A is unaffected by
generator-only edits (it runs real V1 episodes); its last receipt is PASS
(209.270 / 141.547). No trainer/model change was made in v12.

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
