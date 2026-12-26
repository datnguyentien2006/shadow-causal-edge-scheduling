# V2.2c — Wave-5 Safer Residual Pilot: Merged Audit Report and Binary Ruling

Date: 2026-12-26  
Auditor: `bf-qa-audit` (read-only, `edit:deny`; model `opencode-go/deepseek-v4.1-flash#high`). Auditor wrote nothing; primary fallback writes this file and `v2/reports/v22c_pilot_receipt.json`. All numbers were read directly from on-disk receipts/logs with `.venv_rl\Scripts\python.exe` / `Get-FileHash`; zero dispatch-supplied observed values were trusted. Locked splits (`test`, `crossnode`, `ghent_unseen`, `test_N32`, `iot_sensor`) were not evaluated or opened.

## (a) Five-wave execution table

| Wave | Agents | Status / evidence | wall_s (on disk) | Key on-disk receipts |
|---|---|---|---|---|
| W1 blueprint (+ pre-audit inputs) | `bf-work-research`; M1 `bf-work-research`; M2 `bf-work-impl-a`; M3 `bf-work-impl-b` | COMPLETE | blueprint **147.0**; M1 841; M2 634.1119; M3 129.18 (sum 1604.29; synthesis wall not recorded) | `v2/reports/v22c_w1_blueprint.json`, `v2c_audit_m1_obs_and_gen.json`, `v22c_audit_m2_physics.json`, `v22c_audit_m3_identifiability.json`, `v22c_physics_identifiability_receipt.json` |
| W2 impl-a / impl-b | `bf-work-impl-a`, `bf-work-impl-b` | COMPLETE (no measured wall receipt on disk) | **not recorded** (mtime artifact window 10:50:15→11:59:37 = 4162 s; derived, not measured) | source edits; `v2/reports/ppo_identity_receipt.json` (12:00:50) |
| W3A qa-code preflight | `bf-qa-code` (per dispatch) | Evidence on disk; no dedicated v22c receipt/wall | **not recorded**; fresh pool build log 482.531 s; smoke 193.009 s; `phase1_gate_receipts.json` mtime 08:03:22 (predates wave) | `v22c_pool_build_stdout.log`, `v22c_smoke_receipt.json`, `ppo_identity_receipt.json`, `phase1_gate_receipts.json` |
| W3B train | primary / impl-a runner | COMPLETE, 48 updates | **1439.1429958343506** (29.982 s/update) | `v2/reports/v22c_train_receipt.json`, `v22c_train_stdout.log` |
| W4 evals | primary (4 parallel PIDs in `v22c_eval_pids.txt`: 27064/27312/1960/24316) | 4 COMPLETE runs; best_trained aliases not separate runs | A-best **908.4334**; A-final **912.2826**; B-best **943.4564**; B-final **938.5151** (sum 3702.688) | `v2/reports/v22c_eval_track{A,B}_{best,final}.json` + logs |

- **0 SIGTERM:** 7/7 stderr logs are 0 B (`v22c_pool_build_stderr.log`, `v22c_smoke_stderr.log`, `v22c_train_stderr.log`, 4 eval stderr logs); all receipts `status=COMPLETE`; pool `failed_assertions=[]`.
- **0 provenance/synthetic-substitution defects:** real-trace frac 1.0 (all strata), all 67 allowlisted train paths only, zero Val/locked references; caveats below (manifest sha chain variants, W2/W3A wall receipts absent).
- **11/11 V1 SHA unchanged — verified independently by this audit** against `v2/v1_freeze_guard.json`: all 11 `param_edge_*` model files in `models\` match the guard hashes; `paper/verified_metrics_manifest.json` matches 99D2C634…. (Physics synthesis receipt R4 had noted the literal “11/11” was not on disk.)

## (b) Wave-1 x8 triage, blueprint, Wave-3A preflight gates

**x8 triage (`v22c_w1_blueprint.json`):** current `x[e,i,8]=_clip10(sh_qn/max(1,tick))` (`v2/env/shadow_observer.py:172`) is not the CONTRACT arrival-rate delta; `sh_believed_up` is dead in `observe()`. **Ruling `x8_fix=false`, `is_safe_fix=false`, exact edits `[]`** — Path 1 is a pure Train-B domain fix; obs untouched (Path-1 trigger table: AUC A-vs-B 1.0, rb*>RPQ/<=RPQ AUCs 0.9517–0.9627, causal oracle +0.6407 overall / +2.0240 A / −0.7426 B; best-of-24 +0.8845).

**Blueprint pool laws:** 192 eps = 8 strata × 24, T=6550, seeds 22400000+100·s_idx+j; rho target [0.70,0.96]; outage target [0.04,0.13]; b_cap u∈[35,100] → int(max(8,round(ncls·u))); delay 2–5 ticks, loss 1–5%; capacity plateaus derated [0.78,0.92] (1–2 plateaus, ≥1500 ticks), faulty quiet [0.80,0.82]/medium [0.60,0.62]/deep [0.57,0.58] (deep/medium dwell 1500–1600, random permutation, ≤2 changes); no 0.65 floor; no synthetic traffic/outage.

**Wave-3A preflight gates (all from on-disk receipts):**

| Gate | On-disk result | Verdict |
|---|---|---|
| Train-22c physics 4/4 sign-flip cured | `train_b_all_rb0_minus_rpq_gt_2=true`: N6_derated_B **2.9074**, N6_faulty_B **7.2616**, N32_derated_B **5.5155**, N32_faulty_B **2.6129** (all > +2; RB0 worse than RPQ, matching Val-B sign) | PASS |
| continuous b_cap / rho | realized rho all in [0.70,0.97]: per-stratum means 0.8451/0.8145/0.8098/0.8263/0.8348/0.8342/0.8293/0.8462. N32-B b_cap std >200: 626.84 (min 1164, max 3066, 24 unique, mean 2086.375) and 585.54 (min 1151, max 3107, 24 unique, mean 2221.958) | PASS |
| zero Val hardcoding | `val_constants_used=0`, val paths referenced 0, locked split paths 0, forbidden paths []; episodes 192 use 67 distinct trace paths all under `data/traces/v1_v2_train_nominal`; seed namespace v22c [22400000,22400723] disjoint | PASS |
| Tobit trust-region identity | `ppo_identity_receipt.json` PASS: bounds_match_formula true, stored_LOW_T_shape [128,4], bounds_low/high_max_diff 0.0, bcap0_envs_full_range_0_045 true, rb_exec_within_bounds true, max_logp_diff_rb 0.0, max_logp_diff_node 1.192e-7, zero_step_kl_rb 0.0, zero_step_kl_node 4.675e-17, identity_zero_step_ok true, defaults_backward_compatible true, update bias before −0.018585/after −0.022996 (max abs 0.022996) | PASS |
| 4-update smoke | `v22c_smoke_receipt.json` pass true: wall 193.00895 s, 4 updates, 0 NaN, kl_rb [0.005473,0.007175,0.001936,0.003613] all >1e-4, kl_node [0.002742,0.002910,0.001855,0.002113], dec 168/168 rows every update, step0 diffs 0.0 both modes, all 8 strata visited exactly once, selector evals 2, ev_sane true (thr 1000; max_abs_ev_A 602.350), best fallback u00 flagged (guard_violation_flagged=true) | PASS (best is flagged u00 fallback) |
| gates 1/2/5/7 | `phase1_gate_receipts.json`: Gate1 PASS 11 models 0 mismatches; Gate2 PASS 7.105427357601002e-15; Gate5 PASS 1.5893328164651166e-07; Gate7 PASS allowlist 67 leaks []; receipt mtime 08:03:22 predates v22c wave | PASS on latest receipt (date caveat) |

## (c) 48-update training summary

- Config: seed 101, E 8, K_ep 2, G 4, T 1312 (rollout ticks 6550), M_rb=64, M_node=64, EPOCHS 4, MB 64, gamma 1.0, gae_lambda 1.0, reward_mode terminal_sla, adv_mode grouped_mc_floored, sigma_floor 0.08, deadband 0.08, group_adv_clip 3.0, rb_trust_region true, rb_bias_l2 0.01, rb_bias_clamp 0.05, ent_coef 0.0015→0.0005 linear, lr 0.001→3e-5 cosine.
- Schedule: 48 updates = 12 sweeps × 4 SRR rounds; 96 distinct episodes, each used at most once; strata visits 12 each.
- **Wall 1439.1429958343506 s (29.982 s/update); 0 NaN updates.** Timing: rollout mean 17.515 s/update (min 13.124, max 29.332); update mean 5.587; commit mean 25.513; selector eval walls 24.74/32.35/32.66/29.90/24.09/34.86/20.91 s; pool build 6.226 s.
- u00 guards pass true; selector guard thresholds (panel): sel_rpq_A 38.941445, sel_rpq_B 48.719842; CondA<=39.441445, CondB<=49.219842, age_max floored <=1.15, age_mean floored <=1.05.
- **Selector trajectory (40-slot panel, cadence 64/64; J_sel lower is better):**

| u | J_sel | CondA_sel | CondB_sel | N6_sel | N32_sel | guards | margins (A/B/ageMax/ageMean) | mu_rb_det overall / CondA / CondB | std strata |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 43.8298 | 38.9414 | 48.7181 | 42.3438 | 45.3157 | PASS | +0.5000/+0.5018/+0.1382/+0.0497 | 0 / 0 / 0 | 0 |
| 8 | 46.3790 | 44.2021 | 48.5559 | 46.3590 | 46.3991 | FAIL | −4.7607/+0.6639/−0.7169/+0.0380 | −0.1497 / −0.1052 / −0.1941 | 0.0464 |
| 16 | 46.5318 | 44.4673 | 48.5963 | 46.7117 | 46.3519 | FAIL | −5.0259/+0.6235/−0.8172/+0.0316 | −0.1623 / −0.1043 / −0.2204 | 0.0636 |
| 24 | 46.3706 | 44.2058 | 48.5354 | 46.4859 | 46.2553 | FAIL | −4.7644/+0.6844/−0.8429/+0.0333 | −0.2676 / −0.1823 / −0.3530 | 0.0893 |
| 32 | 43.8446 | 39.1880 | 48.5012 | 42.6912 | 44.9980 | PASS | +0.2534/+0.7186/+0.1492/+0.0655 | −0.3153 / −0.2522 / −0.3785 | 0.0653 |
| 40 | 43.7402 | 38.9593 | 48.5211 | 42.4476 | 45.0328 | PASS | +0.4822/+0.6987/+0.1500/+0.0662 | −0.3052 / −0.2617 / −0.3486 | 0.0445 |
| 48 | 43.7931 | 39.0414 | 48.5447 | 42.4547 | 45.1315 | PASS | +0.4000/+0.6751/+0.1500/+0.0661 | −0.2909 / −0.2585 / −0.3234 | 0.0341 |

- Guard-pass updates: [32, 40, 48]; those beating u00 J_sel (43.8298): [40, 48]. Best selection: **u40** (J_sel 43.7402; CondA 38.9593, CondB 48.5211; trained, fallback false, guard_violation false). Best_trained also **u40**.
- **Why best == best_trained:** both select u40 (argmin J_sel among guard-passing trained updates, and u40 strictly beats u00), and both copies are generated from `v22c_pilot_u40`. `v22c_pilot_best.pt` = `v22c_pilot_best_trained.pt` = `v22c_pilot_u40.pt` (sha256 `b799af3749d994c3664c27a6786f8c3939be211ea98d0474001a6eb680e472ed`); JSONs all `55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a`. Eval `*_best_trained.json` are byte-identical copies of `*_best.json` (Track A `5917fe7c…`, Track B `34529df3…`), not separate runs.
- **Final u48:** `v22c_pilot_final.pt` weights equal `v22c_pilot_u48.pt` (0.0 max abs tensor diff over 28 tensors); file sha differs only in metadata (tag final vs u48, updates/J_sel/guards); JSON `sha256_self` both `6a6f8e96f2ea889b5207f56bfc07a218064899af8a3fd5aa4657a952eb81e87e`. `final.pt` sha `71823f06…`; u48.pt sha `bdd8847f…`.
- **State separation `mu_rb` across strata:** per-stratum determinant means at u40: A strata −0.24699 (N32_derated) / −0.25839 (N32_faulty) / −0.27185 (N6_derated) / −0.26969 (N6_faulty); B strata −0.33911 / −0.35581 / −0.35944 / −0.34022. Range u40 [−0.359438, −0.246994], std 0.044487. At u48: A [−0.274381, −0.240663], B [−0.332301, −0.314060], range [−0.332301, −0.240663], std 0.034088. Selector 8-strata std across 6 evals: min 0.034088, mean 0.057207, max 0.089309. Rollout group std: min 0, mean 0.085584, max 0.213980, last 0.078536. u00 all zero.
- **head_rb_bias:** min −0.046925187 (u48), max +0.008456348 (u5), mean −0.028755; post-update min/max identical, last −0.046355858. Clamp ±0.05 never hit.
- **kl_rb / kl_node:** kl_rb min 3.0081e-06, mean 0.005116, max 0.032859, last 1.9184e-04; kl_node min 3.1765e-05, mean 0.003569, max 0.006681, last 6.3422e-04. kl_rb < 1e-4 at 9/48 updates [31,33,36,38,41,42,44,46,47]; kl_node <1e-4 at [47]; stop_rb triggered at [7,10,12,18,20,23]; no stop_node.
- **ev_A / ev_B (NOT uniformly “clean”; see honesty/corrections):** all finite, 0 NaN. ev_A min **−602.350** (u2), also u10 −5.335, u26 −6.325, u41 −9.519, u45 −23.334; max +0.991157 (u32); mean −13.590; last (u48) +0.863951. ev_B min **−376.413** (u2), also u4 −9.640, u5 −5.097, u10 −5.336, u41 −123.451, u45 −120.404; max +0.998593 (u48); mean −13.079; last +0.998593. ev_global min −979.763, mean −27.669, last +0.862544. ev_node min −17.746, mean −2.133, last −0.118197. Code at `v2/train/train_recurrent_ppo.py:~1036` uses a **pooled denominator** `max(1.0, Σ(y−ȳ_pooled)²)` (not per-regime EV and not the blueprint’s per-regime floor); negative excursions are large-excursion fits during early/mid training, not NaN/divergence.
- `mu_rb_det` per trajectory update exists only at selector evals (7 rows above); non-eval trajectory rows carry rollout group statistics (`mu_rb_A_derated` −0.49833..+0.01985, `mu_rb_A_faulty` −0.47799..−0.00146, `mu_rb_B` −0.55753..0.0).

## (d) Wave-4 master generalization tables

Method: Track A receipt = 80 Cond-A slots; Track B receipt = 80 Cond-B slots. Overall160 = equal mean of A and B; CondA80=A; CondB80=B; N6_80/N32_80 = mean of the four n=20 strata cells of that node count across A+B. Deltas = policy − RPQ (negative better). RPQ/oracle are cadence-independent. **RPQ/oracle node-age columns are not published** in `v212_audit_m2a_m3.json`; fairness is via selector-panel floored ratios and policy age aggregates.

### Master SLA table (all 160 Full-Val slots)

| Policy | Mode | Overall160 | ΔvsRPQ | CondA80 | Δ | CondB80 | Δ | N6_80 | Δ | N32_80 | Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RPQ | any | 44.394277 | 0 | 40.711168 | 0 | 48.077386 | 0 | 44.057050 | 0 | 44.731505 | 0 |
| Static Oracle (`v212_audit_m2a_m3.json`) | any | 42.728954 | −1.665324 | 38.217992 | −2.493177 | 47.239916 | −0.837470 | 41.563196 | −2.493854 | 43.894712 | −0.836793 |
| V2.2b-best (u00 fallback, NOT trained) | 131/64 | 44.394548 | +0.000270 | 40.711168 | 0.000000 | 48.077927 | +0.000541 | 44.057439 | +0.000389 | 44.731657 | +0.000152 |
| V2.2b-u30 | 131/64 | 45.595017 | +1.200740 | 40.733330 | +0.022162 | 50.456704 | +2.379318 | 44.822765 | +0.765715 | 46.367269 | +1.635764 |
| **V2.2c-Best (u40)** | **M=64/64** | **44.465244** | **+0.070967** | **40.712635** | **+0.001467** | **48.217852** | **+0.140466** | 44.306255 | +0.249206 | 44.624232 | −0.107273 |
| **V2.2c-Final (u48)** | **M=64/64** | **44.469816** | **+0.075538** | **40.748047** | **+0.036878** | **48.191585** | **+0.114199** | 44.286003 | +0.228953 | 44.653629 | −0.077876 |
| V2.2b-best (u00 fallback) | M=1 | 44.394548 | +0.000270 | 40.711168 | 0 | 48.077927 | +0.000541 | 44.057439 | +0.000389 | 44.731657 | +0.000152 |
| V2.2b-u30 | M=1 | 46.101670 | +1.707393 | 40.758565 | +0.047397 | 51.444775 | +3.367389 | 45.629799 | +1.572749 | 46.573541 | +1.842036 |
| V2.2c-Best (u40) | M=1 | 44.977550 | +0.583272 | 41.405230 | +0.694062 | 48.549869 | +0.472483 | 45.243191 | +1.186142 | 44.711908 | −0.019597 |
| V2.2c-Final (u48) | M=1 | 44.667464 | +0.273187 | 40.694391 | −0.016778 | 48.640537 | +0.563151 | 44.554106 | +0.497056 | 44.780822 | +0.049317 |

*V2.2b rows are from `v22b_eval_track{A,B}_best_trained.json` (update 30) and `v22b_eval_track{A,B}_best.json` (u00 fallback); their cadence-matched mode is M_rb=131/M_node=64, not 64/64. V2.2b-best cadence/every rows are identical (zero-init u00).*

### 5-pillar table (Overall160, SLA points; lower better)

| Policy (mode) | fresh | back | plr_off | plr_on | plr_total | undel |
|---|---|---|---|---|---|---|
| RPQ | 23.931440 | 2.166341 | 1.509574 | 1.847068 | 3.356642 | 14.939854 |
| Static Oracle | 23.179891 | 2.370625 | 1.741772 | 1.784105 | 3.525876 | 13.652562 |
| V2.2b-u30 (131/64) | 21.768905 | 2.937517 | 2.044009 | 1.686699 | 3.730708 | 17.157887 |
| V2.2c-Best u40 (64/64) | 23.263152 | 2.255788 | 1.623815 | 1.800794 | 3.424609 | 15.521695 |
| V2.2c-Final u48 (64/64) | 23.272797 | 2.251272 | 1.624798 | 1.798683 | 3.423481 | 15.522266 |
| V2.2b-u30 (M=1) | 21.686974 | 3.172707 | 2.084294 | 1.692109 | 3.776403 | 17.465586 |
| V2.2c-Best u40 (M=1) | 23.048779 | 2.645383 | 1.696832 | 1.785477 | 3.482310 | 15.801078 |
| V2.2c-Final u48 (M=1) | 23.086854 | 2.287123 | 1.699828 | 1.785691 | 3.485519 | 15.807968 |

### Age fairness (policy aggregates, Overall160; RPQ/oracle ages not published)

| Policy (mode) | worst_node_age_max | worst_node_age_final | mean_node_age_final |
|---|---|---|---|
| V2.2b-u30 (131/64) | 248.712857 | 25.788125 | 5.963159 |
| V2.2b-u30 (M=1) | 247.839524 | 25.905548 | 5.912682 |
| V2.2c-Best u40 (64/64) | 242.055357 | 25.406864 | 6.292356 |
| V2.2c-Final u48 (64/64) | 242.186607 | 25.475558 | 6.262360 |
| V2.2c-Best u40 (M=1) | 241.439524 | 25.729084 | 6.195996 |
| V2.2c-Final u48 (M=1) | 241.259524 | 25.676267 | 6.234176 |

Selector-panel fairness guards (40 slots vs RPQ, floored): u40 age_max ratio 1.0000 <=1.15 (margin +0.1500), weighted mean 0.983798 <=1.05 (margin +0.066202); u48 1.0000/+0.1500 and 0.983907/+0.066093; u0 1.011801/+0.1382 and 1.000295/+0.0497; u8/u16/u24 fail age_max (1.8669/1.9672/1.9929 >1.15) while age_mean passes (1.0120/1.0184/1.0167 <=1.05).

### 8-stratum breakdown (cadence-matched M=64/64 full; n=20 each; age = [worst_age_max, worst_age_final, mean_age_final])

| Stratum | RPQ | Oracle | Best u40 | Δ | Best age | Final u48 | Δ | Final age |
|---|---|---|---|---|---|---|---|---|
| N32_derated_CondA | 9.098632 | 7.971182 | 9.098603 | −0.000028 | [8.096, 8.091, 0.678] | 9.100325 | +0.001693 | [8.096, 8.091, 0.678] |
| N32_faulty_CondA | 70.573184 | 69.119802 | 70.457943 | −0.115241 | [242.055, 49.377, 10.216] | 70.627853 | +0.054669 | [242.187, 49.743, 10.089] |
| N6_derated_CondA | 13.725131 | 11.030220 | 13.723771 | −0.001360 | [8.162, 5.351, 0.993] | 13.723898 | −0.001233 | [8.146, 5.353, 0.993] |
| N6_faulty_CondA | 69.447727 | 64.750762 | 69.570223 | +0.122496 | [164.566, 38.808, 20.610] | 69.540111 | +0.092384 | [164.172, 38.716, 20.525] |
| N32_derated_CondB | 29.753461 | 30.135738 | 29.624971 | −0.128490 | [53.185, 13.905, 1.577] | 29.604211 | −0.149251 | [53.258, 13.914, 1.571] |
| N32_faulty_CondB | 69.500743 | 68.352124 | 69.315411 | −0.185332 | [150.291, 37.203, 6.721] | 69.282127 | −0.218617 | [151.158, 37.244, 6.688] |
| N6_derated_CondB | 26.845573 | 25.997434 | 27.357248 | +0.511675 | [8.278, 6.063, 1.719] | 27.359803 | +0.514231 | [8.314, 6.074, 1.721] |
| N6_faulty_CondB | 66.209768 | 64.474367 | 66.573779 | +0.364012 | [55.966, 22.079, 7.825] | 66.520198 | +0.310431 | [56.008, 22.133, 7.835] |

Every-step M=1 deltas vs RPQ (Best / Final): N32_derated_CondA +0.000791/+0.000957; N32_faulty_CondA −0.085210/−0.040316; N6_derated_CondA −0.000642/−0.001523; N6_faulty_CondA **+2.861308**/−0.026229; N32_derated_CondB +0.140896/+0.215930; N32_faulty_CondB −0.134865/+0.020697; N6_derated_CondB +1.181023/+1.241155; N6_faulty_CondB +0.702878/+0.774821. (Per-stratum pillars for both modes are in the receipt `strata8_breakdown` and source eval receipts.)

### Knockout attribution (arm semantics: rb_only = only rb residual head active; node_only = only node residual head active; delta = arm − full, negative = arm better; raw field names inverted)

| Policy / mode | Track | full | rb_only | node_only | rb_only − full | node_only − full |
|---|---|---|---|---|---|---|
| Best u40 cm | A | 40.712635 | 40.711168 | 40.712635 | −0.001467 | 0.000000 |
| Best u40 cm | B | 48.217852 | 48.102420 | 48.152657 | −0.115433 | −0.065195 |
| Best u40 cm | 160 | 44.465244 | 44.406794 | 44.432646 | −0.058450 | −0.032598 |
| Best u40 M=1 | A | 41.405230 | 41.435144 | 40.685314 | +0.029914 | −0.719916 |
| Best u40 M=1 | B | 48.549869 | 48.382920 | 48.161251 | −0.166949 | −0.388618 |
| Best u40 M=1 | 160 | 44.977550 | 44.909032 | 44.423282 | −0.068517 | −0.554267 |
| Final u48 cm | A | 40.748047 | 40.711168 | 40.748047 | −0.036878 | 0.000000 |
| Final u48 cm | B | 48.191585 | 48.102420 | 48.152761 | −0.089165 | −0.038824 |
| Final u48 cm | 160 | 44.469816 | 44.406794 | 44.450404 | −0.063022 | −0.019412 |
| Final u48 M=1 | A | 40.694391 | 40.711168 | 40.694391 | +0.016778 | 0.000000 |
| Final u48 M=1 | B | 48.640537 | 48.382920 | 48.209097 | −0.257617 | −0.431440 |
| Final u48 M=1 | 160 | 44.667464 | 44.547044 | 44.451744 | −0.120419 | −0.215720 |

Interpretation: cadence-matched both single-head ablations beat full on Overall160 (Best −0.058 rb-only / −0.033 node-only; Final −0.063 / −0.019) → the learned residual pair is jointly net-harmful vs removing either head. On CondA the rb residual is clipped to 0 (rb_only ≡ RPQ 40.711168 exactly) and the node head carries the CondA delta (full == node_only). Every-step, the rb residual becomes harmful on CondA (Best full 41.4052 vs node_only 40.6853 = −0.0259 vs RPQ).

### Fixed Module D (Track B receipt; RPQ N6 58.130958, N24 63.948673, mean 61.039815; probe seeds 506/524; T_P=2400, 4 phases of 600)

| Policy / mode / arm | N6 | Δ | N24 | Δ | Mean | Δ | phase 3 Δ (N6/N24) | phase 4 Δ (N6/N24) |
|---|---|---|---|---|---|---|---|---|
| Best cm full | 58.267283 | +0.136325 | 64.471230 | **+0.522558** | 61.369257 | **+0.329441** | +0.794654/+0.115935 | −0.660272/+0.271933 |
| Best cm rb_only | 58.305255 | +0.174297 | 63.957178 | +0.008505 | 61.131216 | +0.091401 | +0.8573/+0.0085 | −0.6830/−0.0000 |
| Best cm node_only | 58.093779 | −0.037179 | 64.044808 | +0.096136 | 61.069293 | +0.029478 | −0.0432/−0.0173 | +0.0040/−0.0212 |
| Best M=1 full | 58.344852 | +0.213895 | 64.396327 | +0.447655 | 61.370590 | +0.330775 | +0.9321/+0.1650 | −0.6990/+0.2969 |
| Final cm full | 58.272179 | +0.141222 | 64.409556 | **+0.460883** | 61.340868 | **+0.301053** | +0.790855/+0.128267 | −0.661764/+0.287965 |
| Final cm rb_only | 58.305255 | +0.174297 | 63.957178 | +0.008505 | 61.131216 | +0.091401 | +0.8573/+0.0085 | −0.6830/−0.0000 |
| Final cm node_only | 58.098428 | −0.032530 | 63.983542 | +0.034869 | 61.040985 | +0.001170 | −0.0470/−0.0035 | +0.0023/−0.0063 |
| Final M=1 full | 58.312233 | +0.181275 | 64.385865 | +0.437193 | 61.349049 | +0.309234 | +0.8706/+0.1625 | −0.6885/+0.3040 |

Module D ages unchanged across all arms/modes: worst final 0.09833 (N6), 0.08750 (N24); mean final 0.09417 / 0.08021. RPQ cross-check vs prior rule_proactive: N6 58.130958 vs 58.131 (diff 4.25e-05), N24 63.948673 vs 63.9487 (diff 2.74e-05). **Criterion 4 is NOT MET for full**: N24 and mean exceed +0.25 (both checkpoints, both modes) and N6 shows a phase-shift (phase 3 worsens +0.79, phase 4 improves −0.66), while N24 phase 2/3/4 are all positive.

## (e) Binary decision rule and verdict

Rule (strict, trained checkpoints update>0, Two-Timescale Cadence-Matched M=64/64, 160 Full-Val slots; RPQ constants Overall 44.3943 / CondA 40.7112 / CondB 48.0774 / N32 44.7315):

| # | Criterion | V2.2c-Best u40 | Margin | V2.2c-Final u48 | Margin | Met? |
|---|---|---|---|---|---|---|
| 1 | Overall160 <= 43.894277 (beats RPQ by >=0.50) | 44.465244 | +0.070967 vs RPQ; +0.570967 over cap | 44.469816 | +0.075538 vs RPQ; +0.575538 over cap | **NO (both)** |
| 2a | CondA80 <= 40.711168 | 40.712635 | +0.001467 over | 40.748047 | +0.036878 over | **NO (both)** |
| 2b | CondB80 <= 48.077386 | 48.217852 | +0.140466 over | 48.191585 | +0.114199 over | **NO (both)** |
| 3 | N32_80 <= 44.731505 with age fairness intact | 44.624232 | −0.107273 under (margin met) | 44.653629 | −0.077876 under | **YES (both; fairness via selector guards; full-160 RPQ age not published)** |
| 4 | Fixed Module D <= baseline+0.25 cleanly, no phase-shift | N6 +0.1363 OK; N24 +0.5226 FAIL; mean +0.3294 FAIL; phase-shift present | — | N6 +0.1412 OK; N24 +0.4609 FAIL; mean +0.3011 FAIL; phase-shift present | — | **NO (both)** |

Every-step M=1 (diagnostic): Best Overall 44.977550 (+0.583272), CondA 41.405230 (+0.694062), CondB 48.549869 (+0.472483), N32 44.711908 (−0.019597, passes), Module D N24 +0.447655 / mean +0.330775 fail; Final Overall 44.667464 (+0.273187), CondA 40.694391 (−0.016778, passes), CondB 48.640537 (+0.563151), N32 44.780822 (+0.049317, fails), Module D N24 +0.437193 / mean +0.309234 fail.

**Pivot trigger check:** cured Train-B physics ✅ (4/4 rb0−RPQ deltas > +2: 2.9074/7.2616/5.5155/2.6129); non-supercritical rho ✅ (means 0.8098–0.8462 in [0.70,0.97]); safe Cond-B trust region ✅ (`rb_exec_within_bounds` true, bounds formula true); trained policy still fails to beat RPQ overall by >=0.50 ✅ (actually **+0.07097 / +0.07554 worse** than RPQ; improvement −0.071/−0.076); fails to capture >=0.80 on CondA ✅ (capture −0.00147 / −0.03688; Best CondA is 0.00147 above RPQ).

## **FINAL RULING: PIVOT TO PAPER-LOCK (STOP PPO TUNING)**

The trained V2.2c policy does not satisfy any GO criterion (0/4 both checkpoints; only N32 passes). **PPO generalization plateaued** on real Full-Val despite cured Train-B physics, non-supercritical rho, and a safe Cond-B trust region. **Lock the paper around RPQ + V2.1.4b Two-Timescale Coherent-MC + V2.2c Causal Identifiability Proof.** **No V2.2d is proposed.** Explicitly: **NO 3-seed final (101/202/303); NO locked-test unlock; NO Java iFogSim2 stage** — GO was not earned, and `test`/`crossnode`/`ghent_unseen`/`test_N32` remain locked.

## (f) Honesty lists and defects

### Verified
- All cited paths exist; receipt sha256/bytes computed (`v2/v1_freeze_guard.json` 1622 B sha `1f7d6e73…`); 7/7 stderr logs 0 B; all statuses COMPLETE; 0 SIGTERM.
- Wall receipts: W1 blueprint 147.0 s; M1/M2/M3 841/634.1119/129.18 s with sha256 matching physics synthesis provenance; fresh pool log 482.531 s (g14 173.5 s, fresh sweep 302.1858 s, failed []); smoke 193.00895 s; train 1439.1429958343506 s (29.982 s/update); evals 908.4334/912.2826/943.4564/938.5151 s (sum 3702.6875; best_trained aliases byte-identical, not runs).
- Manifest/pool: 192 eps (8×24), T 6550, real_trace 1.0, allowlist 67, 67 distinct trace paths all under `data/traces/v1_v2_train_nominal`, val/locked refs 0; sweep gate pass true failed []; Train-B deltas 2.9074/7.2616/5.5155/2.6129 > 2; rho means 0.8098–0.8462; N32-B b_cap std 626.84/585.54 (min 1164/1151, max 3066/3107, 24 unique). Manifest sha256 current `7ab72738…`; pool hash/fingerprint match in train receipt.
- x8_fix=false ruling; Path 1 pure Train-B domain fix; smoke gate all values; best fallback u00 flagged and smoke alias hashes (best=u00 `aebc04c4…`, best_trained=u04 `90434961…`).
- `ppo_identity_receipt.json` PASS values (section b); params 6023 actor export (gru 4992+head_rb 33+head_ctx 396+node_mlp 602; ckpt total 21644 incl. critics); parity values.
- Train 48 updates, 0 NaN; 7 selector evals parsed; best_selection u40 trained guard-pass beating u00; best==best_trained byte-identical u40 (`b799af37…`/`55c14de8…`); final weights == u48 (0.0 tensor diff; JSON sha256_self identical `6a6f8e96…`); bias/kl/EV stats including negatives; per-stratum mu_rb separation.
- All 4 eval receipts (+2 aliases) 80/80 slots, COMPLETE, 0 NaN, step0 0.0, arm invariants pass, locked/bad slot tokens 0; aggregates/strata/knockout/Module D recomputed and match.
- Master values recomputed: RPQ 44.394277/40.711168/48.077386/44.057050/44.731505; oracle 42.728954/38.217992/47.239916/41.563196/43.894712; u30 45.595017/40.733330/50.456704/44.822765/46.367269; Best 44.465244/40.712635/48.217852/44.306255/44.624232; Final 44.469816/40.748047/48.191585/44.286003/44.653629.
- Module D exact totals/deltas from Track B receipts (table d); RPQ cross-check diffs 4.25e-05/2.74e-05; ages unchanged.
- 11/11 V1 freeze models match `v2/v1_freeze_guard.json` and `paper/verified_metrics_manifest.json` matches 99D2C634… (independent audit-run hashes). `git status`/`git log` read-only only; HEAD cbf426a unchanged.

### Unverified / pending
- Top-level audit `wall_s` not instrumented (no start timestamp captured; not fabricated).
- W2 impl-a/impl-b and W3A qa-code preflight have no measured wall_s receipt on disk (W2 mtime window 4162 s is derived, not measured).
- `phase1_gate_receipts.json` mtime 08:03:22 predates v22c wave; no fresh v22c gates receipt on disk.
- Full pytest suite PASS has no on-disk log; only `ppo_identity_receipt.json` PASS and `.pytest_cache` nodeids (130 ids, 13:01:56) + stale `lastfailed {}` (12/13).
- RPQ/oracle node-age columns absent from `v212_audit_m2a_m3.json`; full-160-slot RPQ age baseline unavailable; fairness only via 40-slot selector floored ratios and policy age aggregates.
- No v22c u00 full-160 eval receipt (u00 evidence: 40-slot selector u00, calibration step0 0.0, v22b u00 comparison).
- Faulty/derated capacity bands not sensitivity-swept (blueprint design bands anchored to M2 Val ranges).
- Manifest fresh-build (7565e7ba…) vs current (7ab72738…) content not diffed byte-wise; pool_fingerprint_match asserted true in manifest; 3 manifest sha variants documented.
- M3/torch-numpy separate-subprocess parity not rerun by audit.

### Not done or blocked
- `bf-qa-audit` edit:deny → auditor wrote no workspace files; PRIVATE blocker: primary must write `v2/reports/v22c_pilot_receipt.json` and `docs/V2_PHASE2_V22C_SAFERESIDUAL_PILOT.md` verbatim from this reply.
- No training, eval, rollout, build, test, or git mutation by auditor.
- Locked splits (`test`, `crossnode`, `ghent_unseen`, `test_N32`, `iot_sensor`) not opened/evaluated; remain locked.
- No 3-seed final (101/202/303), no locked-test unlock, no Java iFogSim2 stage (PIVOT; GO not earned); no V2.2d proposed.

### Defect list
**No evidence-integrity defect found in on-disk v22c artifacts** (no synthetic substitution, no locked-split access, no fabricated numbers). Eight dispatch-claim corrections are recorded (deliverable 1 `dispatch_claim_corrections`): (D1) copy “ev_A/ev_B clean” — disk shows pooled-denominator EV with large negative excursions (ev_A min −602.350 at u2; ev_B min −376.413 at u2; final u48 0.863951/0.998593; all finite, 0 NaN); (D2) tests PASS — no pytest log on disk (ppo_identity PASS only); (D3) W1..W5 walls — W2/W3A walls not on disk; (D4) manifest wall/sweep provenance — current wall 6.1893 is reused-sweep rebuild; fresh log 482.531 s/sweep 302.1858 s, three sha variants; (D5) 11/11 V1 SHA now independently verified; (D6) V2.2b-u30 “cadence-matched” is M_rb=131/M_node=64, not 64/64; (D7) best/best_trained/final aliases; (D8) KO raw field names inverted. Also disclosed: selector u00 J_sel vs rpq_ref diff −0.0008905 (step0 calibration 0.0), narrow/tuned faulty bands, Module D phase-shift, kl_rb<1e-4 at 9/48 updates, policy negative mu_rb on CondA clipped to rb=0 ≈ RPQ.
