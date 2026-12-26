# V2.2 Phase-2 Wave5 - Multi-Episode Pilot Receipt & Ruling

**Ruling: NO-GO (STRUCTURAL GENERALIZATION BLOCK).** Date: 2026-12-26. Workspace `C:\MMT_261` (branch `cbf426a`; no v22 receipts tracked). Prepared by `bf-qa-audit` (read-only, `edit:deny`). All numbers were read directly from on-disk JSON receipts with `.venv_rl\Scripts\python.exe`; no dispatch-supplied number was asserted without a receipt check. This document and `v2/reports/v22_pilot_receipt.json` are returned verbatim for the primary fallback write (audit cannot write files). No locked split was touched; no training/eval was rerun.

## (a) Five-wave execution table and walls

| Wave | Artifact | Status | Wall (s) | Scope | Integrity | stderr |
|---|---|---|---:|---|---|---|
| W1 blueprint/probe | `v2/reports/v22_w1_blueprint.json` (19,122 B) | blueprint; domain checks A PASS / B FAIL / C PASS; selector calibration pass=true | **not on disk** - primary-reported ~457.5 s (UNVERIFIED-PENDING) | 32-ep probe (16 A/16 B); 40-slot selector calibration | no wall/NaN field | n/a |
| W2 smoke | `v2/reports/v22_smoke_receipt.json` (128,700 B) | COMPLETE; smoke_gate pass=true | 101.080 | 2 updates; selector u0,u2 | n_nan_updates 0; dec 264/264 | no smoke stderr receipt |
| W3 pilot train | `v2/reports/v22_train_receipt.json` (420,617 B) | COMPLETE; 20 updates | 739.979 | 20 updates; 5 selector evals; 255-ep pool | n_nan_updates 0; dec 264/264 all; finite all | `v22_pilot_stderr.log` 0 B (stdout 8,804 B) |
| W4 eval best-u00 (canonical) | `v22_eval_trackA.json` (364,577 B) / `v22_eval_trackB.json` (470,816 B) | COMPLETE | 494.378 / 510.114 | 80 `v35_val` slots each; 6 modexarm evals; ckpt `v22_pilot_best.pt` (u0) | n_nan_fields 0; step0 PASS; arm invariant PASS | 0 B each (stdout 1,742 / 4,532 B) |
| W4-extra eval final-u20 | `v22_eval_trackA_final.json` (400,383 B) / `v22_eval_trackB_final.json` (497,328 B) | COMPLETE | 476.435 / 509.443 | 80 `v35_val` slots each; 6 modexarm evals; ckpt `v22_pilot_final.pt` (u20) | n_nan_fields 0; step0 PASS; arm invariant PASS | 0 B each (stdout 1,749 / 4,539 B) |

All five `v22_*_stderr.log` files are 0 bytes. The canonical Wave4 command wrote `--ckpt v22_pilot_best.pt` to `v22_eval_trackA.json`/`v22_eval_trackB.json`; because all guard checks failed the pilot selector fell back to **update 0 zero-init** as "best". Primary/impl agents additionally evaluated `v22_pilot_final.pt` (u20) into `*_final.json`; both are reported.

## (b) Wave1 alignment / selector / cadence receipt summary

- **Long-horizon domain check** (`32 disjoint procedural train episodes (16 A, 16 B; faulty/derated/nominal x N6/N32 etc) generated seeds 20262200..20262207 stage2 T=6550, evaluated RPQ/rb0/rb0.10/rb0.20 exact kernel E batches 4, conservation_err 0.0, all 1310 macros`): verdict: CHECK A PASS: Train-A rb0.10/0.20 do NOT beat RPQ on average (+8.85/+16.31 points worse, only 4/16 beat); structural 2000t incentive gone. CHECK B FAIL: procedural Train-B static rb=0 beats RPQ by 2.28 pts (6/16 real_train_aug faulty eps; derated/nominal zero-outage synthetic rb irrelevant), opposite to Val-B where RPQ strongly beats rb0 (-20.15). CHECK C PASS: derated/nominal A pockets still expose headroom (A|derated -12.82, A|nominal -2.10). Root cause: natural generator 82.5% faulty, N6/N32 95.7% faulty; N6/N32 derated/nominal almost absent (95% synthetic zero-outage with no backfill queue -> rb irrelevant); B-faulty real_train_aug segment misaligned with Val-B.
- CondA n=16: RPQ 162.9295, rb0.00 162.9295, rb0.10 171.783 (+8.8535; beats 4/16), rb0.20 179.2381 (+16.3086; beats 4/16).
- CondB n=16: RPQ 81.4556, rb0.00 79.1722 (-2.2834), rb0.10 79.7362 (-1.7194), rb0.20 80.96 (-0.4956).
- Strata: CondA|faulty n=8 RPQ 194.3026 rb0.10 218.8645 rb0.20 234.3894; CondA|derated n=4 RPQ 168.3789 rb0.10 155.5598 rb0.20 155.5363; CondA|nominal n=4 RPQ 94.7338 rb0.10 93.843 rb0.20 92.6373; CondB|faulty n=8 RPQ 107.9841 rb0.00 103.4172 rb0.10 104.5453 rb0.20 106.9929; CondB|derated n=4 RPQ 52.7068; CondB|nominal n=4 RPQ 57.1474.
- Disjointness: Train episodes procedurally synthesized in RAM (seeds 2226xxxx namespace; not file reads); only V1 train files via allowlist v1_v2_train_nominal; val/test/crossnode/ghent paths blocked by assert_no_test_paths; Val slots are file-based data/traces/v35_val_* raw traces never used in generation. Selected-32 fingerprint sha256: f293ebdf437216bacc0855e8ebea1995001a6dc8481cb49c6029bf50625090ac.
- Recommended sampler mix: by_cond {'A': 0.5, 'B': 0.5}; by_Nclass {'N6': 0.3, 'N32': 0.3, 'N12_or_N24': 0.25, 'other': 0.15}; by_regime {'faulty_outage': 0.55, 'sparse_outage_or_derated_with_outages': 0.15, 'derated_no_outage': 0.15, 'nominal_no_outage': 0.15}.
- **Val selector**: 40 slots = 8 strata x 5 (weight 0.125 each); Probability-ordered systematic per stratum (8 strata x 5 slots for 40; k=5 stride4 offset3-style via SeedSequence base 2201), attempt=11 for 40-slot; exact slot list in slots list. Max faulty share 40-slot 0.237128 <= 0.45 -> pass=True.
- RPQ calibration selector-40 vs full-160: CondA 38.9414 vs 40.7112 (-4.35%); CondB 48.7198 vs 48.0774 (+1.34%); N32 45.3175 vs 44.7315 (+1.31%); all_within_10pct=True, max_abs_diff_pct=4.35. Alt-32: wA 42.7779 (dA +5.0767), wB 51.5606 (dB +7.2450), wN32 44.1103 (dN -1.3886), max_faulty 0.2844.
- Objective: J_sel(theta)=sum_i w_i SLA_v3_i(theta) (w=0.025), argmin over updates subject to guards: CondA_sel <= 40.711168+0.50=41.211168, CondB_sel <= 48.077386+0.50=48.577386, max_i worst_node_age_i(theta)/worst_node_age_i(RPQ,same cadence) <= 1.05. Guards use published full-160 RPQ constants. No silent fallback: if none pass, report argmin with violated guards flagged.
- **Cadence budget**: Module D T_P=2400, PH=600/phase (120 macros/phase), 4 phases/480 macros; M_rb=40 -> 3 decisions/phase (12/Module D), 33 decisions per env on full Val 1310 macros; recommended M_rb=40, M_node=40; blueprint K_ep=4, G=4, E=16, MB=128, updates=12, sigma_floor=0.5, val_selector_every=4. Caveat: M_rb=40 structural for >=3 decisions/phase; not directly SNR-probed (nearest M=32 Ep1 z=+0.247, M=16 z=+1.859); probe-validated alternative M_rb=131/M_node=64 gives only 1 and 2 decisions/phase on Module D. M=64 failed Ep1 sign in probe.
- **Operational override used**: K_ep=2, G=4, E=8, updates=20, MB=64, EPOCHS=4, val every 5, sigma_floor=0.5, antithetic=False, gamma=1.0, gae_lambda=1.0, reward_mode=terminal_sla, adv_mode=grouped_mc_floored, M_rb=40, M_node=40. Wave1 measured E=32 n_eff=32 OOM and recommends E=8 patches at N32; E=8 proven by V2.1.4b (memory safe, ~92-107s/update incl eval). Choose K_ep=2,G=4,E=8,updates=20 => same 40 episodes x4 rollouts =160 rollouts; MB=64, EPOCHS=4, val every 5 updates (0,5,10,15,20 => 5-6 evals) estimated 30-45 min. Actual pilot wall 739.979 s vs blueprint estimate 2200-2480 s.

## (c) Pilot training summary (W3)

- Config: mode=pilot, updates=20, seed=101, K_ep=2, G=4, E=8, T=1312, seq_len=32, ticks=6550, alive_macro_steps=1310, M_rb=40, M_node=40, EPOCHS=4, MB=64, n_chunks=328, minibatches/epoch=6, nominal_grad_steps/update=24, gamma=1.0, gae_lambda=1.0, reward_mode=terminal_sla, adv_mode=grouped_mc_floored, group_size=4, sigma_floor=0.5, group_adv_clip=3.0, antithetic=False, ent_coef="0.0015 -> 0.0005 linear over updates", lr="LR0=0.001 -> LR_MIN=3e-05 cosine via update(progress)", log_std_rb_init=-1.609438, log_std_node_init=-1.5, sigma_rb_init=0.2, sigma_node_init=0.223130, expected_dec_rb_rows=264, expected_dec_node_rows=264, val_every=5, val_modes=['cadence_matched'], selector_E_batch=8.
- Sampler pool: pool_size=255, base_seed=22261000, batches=88, total_generated=255, excluded_real_train_aug_B=97, guarded_real_trace_paths=193, guard="traces/v1_v2_train_nominal only", by_cond={'A': 140, 'B': 115}, by_regime={'faulty_outage': 207, 'derated_no_outage': 36, 'nominal_no_outage': 12}, n_ge32={'A|faulty_outage': 16, 'A|derated_no_outage': 3, 'A|nominal_no_outage': 1, 'B|faulty_outage': 15, 'B|derated_no_outage': 6, 'B|nominal_no_outage': 3}, targets_ge32={'A|faulty_outage': 4, 'A|derated_no_outage': 3, 'A|nominal_no_outage': 1, 'B|faulty_outage': 4, 'B|derated_no_outage': 3, 'B|nominal_no_outage': 2}, targets_met=True, B_b_cap_ge300_frac=0.408696, B_real_trace_frac=0.0; cycle="4-cycle (A,N6)-(B,N32) / (A,N32)-(B,N6) / (B,N6)-(A,N32) / (B,N32)-(A,N6)", regime_pattern_frac={'faulty_outage': 0.55, 'derated_no_outage': 0.3, 'nominal_no_outage': 0.15}, expected_decisions_per_env={'rb': 33, 'node': 33}, fallbacks=[].
- Trajectory: status COMPLETE, wall 739.978620 s, n_nan_updates=0, 20 updates, n_steps=24 every update, n_valid_steps=10480 every update, dec_rb_rows=264/264 and dec_node_rows=264/264 every update, finite=True every update.
- kl_rb range 0.000669-0.015870 (mean 0.006491); kl_node range 0.001025-0.005608 (mean 0.003154); kl range 0.001694-0.019202. mean_rb_train range 0.039811-0.161240; P0_train range 0.254771-0.729008.
- Group std (sigma_floor=0.5): group_std_mean_A range 0.020915-9.791763 (mean 2.875556); group_std_mean_B range 0.005166-0.348898 (mean 0.168183) - **all 20 updates below 0.5**. frac_group_std_lt_floor=0.5 on 16 updates, 1.0 on u11,u14,u18,u19 (mean 0.60); group_std_min range 0.005166-0.348898; group_std_max range 0.035494-9.791763.
- Timing: commit wall/update 18.060-40.319 s (mean 28.449); rollout 11.561-26.119 s; update 4.520-9.073 s; selector eval wall 26.868-36.208 s; pool build 5.328 s.
- EV outliers: ev_global negative outliers at u [(2, -186.098), (4, -172.525), (7, -244.022), (12, -468.627)]; ev_A extreme negatives at u11 (-149,542.6), u17 (-88,614.9), u18 (-93,181,523.0), u19 (-11,795,020.9); all finite, 0 NaN.

Selector evaluations on 40-slot panel (cadence_matched; J_sel lower is better):

| u | J_sel | CondA_sel | CondB_sel | N6_sel | N32_sel | CondA guard <=41.211168 | CondB guard <=48.577386 | max age ratio <=1.05 | age viol. | guards_pass |
|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|
| 0 | 43.829753 | 38.941445 | 48.718061 | 42.343759 | 45.315747 | ok=True margin +2.269724 | ok=False margin -0.140675 | 1.025776 | 0 (worst ep004|v35_val_N32_faulty|B) | False |
| 5 | 44.475668 | 39.845342 | 49.105993 | 43.315747 | 45.635588 | ok=True margin +1.365826 | ok=False margin -0.528607 | 8.857143 | 10 (worst ep004|v35_val_N6_faulty|A) | False |
| 10 | 44.812749 | 39.910775 | 49.714723 | 43.559652 | 46.065846 | ok=True margin +1.300393 | ok=False margin -1.137337 | 20.642857 | 10 (worst ep004|v35_val_N6_faulty|A) | False |
| 15 | 44.940870 | 39.999081 | 49.882658 | 43.599372 | 46.282367 | ok=True margin +1.212087 | ok=False margin -1.305272 | 22.495536 | 11 (worst ep004|v35_val_N6_faulty|A) | False |
| 20 | 44.906160 | 39.841671 | 49.970649 | 43.580999 | 46.231321 | ok=True margin +1.369498 | ok=False margin -1.393263 | 23.500000 | 12 (worst ep004|v35_val_N6_faulty|A) | False |

- All 5 selector points: status COMPLETE_GUARDS_FAILED, n_nan_fields 0, finite True, guards_pass False. `best` = fallback **update 0** (J_sel 43.829753; guard_violation_flagged=True); `best_trained` = **update 5** (J_sel 44.475668); final checkpoint update 20 export parity 5.479375e-08.

## (d) Wave4 master generalization tables

SLA_v3 lower is better; Delta = policy - RPQ (positive = worse). RPQ/oracle constants: `v2/reports/v212_audit_m2a_m3.json` (`part1_aggregates`); policy values: the four v22 eval receipts. Static oracle = per-slot best static rb on the same slots; headroom = RPQ - oracle (positive = possible gain).

| Subset (slots) | RPQ | Static oracle (headroom) | Best-u00 cad full | Best-u00 every full | Final-u20 cad full | Final-u20 every full |
|---|---:|---:|---:|---:|---:|---:|
| Overall160 | 44.394277 | 42.728954 (+1.665324) | 44.394548 (+0.000270) | 44.394548 (+0.000270) | 45.810783 (+1.416506) | 45.215969 (+0.821692) |
| CondA80 | 40.711168 | 38.217992 (+2.493177) | 40.711168 (+0.000000) | 40.711168 (+0.000000) | 42.333487 (+1.622319) | 41.708744 (+0.997575) |
| CondB80 | 48.077386 | 47.239916 (+0.837470) | 48.077927 (+0.000541) | 48.077927 (+0.000541) | 49.288079 (+1.210693) | 48.723195 (+0.645809) |
| N6 (80; 4 strata means) | 44.057050 | 41.563196 (+2.493854) | 44.057439 (+0.000389) | 44.057439 (+0.000389) | 45.569681 (+1.512632) | 45.024642 (+0.967593) |
| N32 (80; 4 strata means) | 44.731505 | 43.894712 (+0.836793) | 44.731657 (+0.000152) | 44.731657 (+0.000152) | 46.051886 (+1.320381) | 45.407297 (+0.675792) |

Final-u20 arms (overall160): cadence rb_only 45.784344 (+1.390066), node_only 44.417354 (+0.023077); every-step rb_only 45.191526 (+0.797248), node_only 44.441239 (+0.046962). Best-u00 equals RPQ on TrackA exactly and on TrackB is +0.000541 aggregate (4/80 slots float32/64 rb_base drift, max abs 0.047741); all arms/modes identical within each checkpoint.

### 8-stratum table (master)

| Stratum | RPQ | Oracle | Best-u00 cad | Final cad full (Delta) | Final cad rb_only | Final cad node_only | Final every full (Delta) |
|---|---:|---:|---:|---:|---:|---:|---:|
| N6_derated_CondA | 13.725131 | 11.030220 | 13.725131 | 15.636017 (+1.910886) | 15.618969 | 13.722981 | 14.524195 (+0.799064) |
| N6_faulty_CondA | 69.447727 | 64.750762 | 69.447727 | 71.601062 (+2.153335) | 71.450998 | 69.579667 | 71.036399 (+1.588673) |
| N32_derated_CondA | 9.098632 | 7.971182 | 9.098632 | 9.947449 (+0.848818) | 9.948035 | 9.100751 | 9.473986 (+0.375354) |
| N32_faulty_CondA | 70.573184 | 69.119802 | 70.573184 | 72.149422 (+1.576238) | 72.249757 | 70.475226 | 71.800394 (+1.227210) |
| N6_derated_CondB | 26.845573 | 25.997434 | 26.845573 | 27.763293 (+0.917721) | 27.786391 | 26.880238 | 27.793103 (+0.947530) |
| N6_faulty_CondB | 66.209768 | 64.474367 | 66.211324 | 67.278353 (+1.068585) | 67.372886 | 66.192714 | 66.744872 (+0.535105) |
| N32_derated_CondB | 29.753461 | 30.135738 | 29.753461 | 31.324273 (+1.570812) | 31.119916 | 29.921731 | 30.413361 (+0.659900) |
| N32_faulty_CondB | 69.500743 | 68.352124 | 69.501349 | 70.786398 (+1.285655) | 70.727799 | 69.465528 | 69.941445 (+0.440702) |

All 8 strata regress on final cadence full and every-step full; smallest cadence Delta N32_derated_CondA +0.848818, largest N6_faulty_CondA +2.153335. Every-step per-stratum Delta: N6_derated_CondA +0.799064 ; N6_faulty_CondA +1.588673 ; N32_derated_CondA +0.375354 ; N32_faulty_CondA +1.227210 ; N6_derated_CondB +0.947530 ; N6_faulty_CondB +0.535105 ; N32_derated_CondB +0.659900 ; N32_faulty_CondB +0.440702.

### Pillars, mean_rb, P0, ages

| Row | SLA_v3 | fresh | back | plr_off | plr_on | plr_total | undel | mean_rb | mean_mu_rb | P0 | mean_age_final | worst_age_final | worst_age_max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CondA best-u00 (=RPQ) | 40.711168 | 22.093205 | 3.044189 | 0.000000 | 0.000000 | 0.000000 | 15.573775 | 0.000000 | 0.000000 | 1.000000 | 8.043224 | 25.862000 | 243.417857 |
| CondA final cad full | 42.333487 | 24.232119 | 3.083084 | 0.000000 | 0.000000 | 0.000000 | 15.018285 | 0.051026 | -0.025251 | 0.424905 | 8.145501 | 26.066625 | 243.142857 |
| CondA final every full | 41.708744 | 22.928786 | 3.580091 | 0.000000 | 0.000000 | 0.000000 | 15.199866 | 0.050821 | -0.025498 | 0.435229 | 8.190566 | 25.911996 | 238.098739 |
| CondB best-u00 | 48.077927 | 25.771348 | 1.288224 | 3.018966 | 3.694190 | 6.713155 | 14.305199 | 0.171259 | 0.000000 | 0.113626 | 4.717707 | 21.348852 | 156.090909 |
| CondB final cad full | 49.288079 | 27.250108 | 1.286045 | 2.989884 | 3.824773 | 6.814658 | 13.937269 | 0.248821 | 0.066082 | 0.020248 | 5.117871 | 23.934843 | 158.590909 |
| CondB final every full | 48.723195 | 26.369784 | 1.298084 | 3.028394 | 3.733579 | 6.761973 | 14.293354 | 0.233168 | 0.063445 | 0.045162 | 4.912671 | 22.842879 | 157.140909 |

- Final cadence full pillar Delta vs RPQ: CondA fresh +2.138914, back +0.038895, undel -0.555490 (plr 0); CondB fresh +1.480432, back -0.002448, plr_off -0.029264, plr_on +0.130637, plr_total +0.101373, undel -0.368664.
- Final every-step full pillar Delta vs RPQ: CondA fresh +0.835581, back +0.535902, undel -0.373908; CondB fresh +0.600108, back +0.009591, plr_off +0.009246, plr_on +0.039443, plr_total +0.048689, undel -0.012579.
- Ages: CondA mean_age 8.043224->8.145501 (+0.102277); worst_age_max 243.417857->243.142857; worst_age_final 25.862000->26.066625. CondB mean_age 4.717707->5.117871 (+0.400164); worst_age_max 156.090909->158.590909; worst_age_final 21.348852->23.934843.

### Knockout attribution (final-u20; head removed: rb_only / node_only vs full)

| Track / mode | full | rb_only | node_only | rb_head_removed_delta | node_head_removed_delta |
|---|---:|---:|---:|---:|---:|
| TrackA cadence | 42.333487 | 42.316940 | 40.719656 | -0.016548 | -1.613831 |
| TrackA every | 41.708744 | 41.730931 | 40.691831 | +0.022188 | -1.016913 |
| TrackB cadence | 49.288079 | 49.251748 | 48.115053 | -0.036331 | -1.173027 |
| TrackB every | 48.723195 | 48.652120 | 48.190648 | -0.071075 | -0.532548 |

Positive delta = removal worsens; negative = removal improves. On real Full-Val, removing the node head recovers almost all RPQ on both tracks (CondA 40.719656 vs RPQ 40.711168; CondB 48.115053 vs RPQ 48.077386); removing rb head slightly improves cadence (A -0.016548, B -0.036331), slightly worsens A every-step (+0.022188) and improves B every-step (-0.071075).

### Module D (TrackB receipt; synthetic 4-phase probe, N6/N24)

| Node | RPQ | Best cad | Final cad full (Delta) | Final every full (Delta) | Final cad rb_only | Final cad node_only | Final every rb_only | Final every node_only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| N6 | 58.130958 | 58.130958 | 56.289610 (-1.841347) | 55.707846 (-2.423112) | 58.230158 | 58.123843 | 55.723832 | 58.062981 |
| N24 | 63.948673 | 63.948324 | 63.892882 (-0.055791) | 63.856728 (-0.091945) | 63.865004 | 63.976262 | 63.865004 | 63.953112 |

Module D overall mean (N6,N24): RPQ 61.039815; final cad full 60.091246 (Delta -0.948569), rb_only 61.047581 (Delta +0.007766), node_only 61.050053 (Delta +0.010238); every full 59.782287 (Delta -1.257528), rb_only 59.794418 (Delta -1.245397), node_only 61.008047 (Delta -0.031768). Best-u00 = RPQ: N6 58.130958, N24 63.948324 vs 63.948673 (Delta -0.000349; mean Delta -0.000174). Final ages at end equal RPQ (N6 0.098333 worst / 0.094167 mean; N24 0.087500 / 0.080208); P2 worst age raised (N6 0.571278->0.833500; N24 1.039205->1.048295).

Module D phases (final-u20 full; RPQ phase SLA / final phase SLA / phase Delta / cum Delta; worst age RPQ->final):
- N6 cadence full: P1: 0.177323 / 0.177323 / Delta -0.000000 / cum -0.000000; age 0.099206->0.099206 | P2: 53.828000 / 52.917257 / Delta -0.910743 / cum -0.910743; age 0.571278->0.833500 | P3: 5.063206 / 3.928448 / Delta -1.134758 / cum -2.045501; age 0.401833->0.401833 | P4: -0.937573 / -0.733419 / Delta +0.204154 / cum -1.841347; age 0.098333->0.098333
- N24 cadence full: P1: 0.189098 / 0.189098 / Delta +0.000000 / cum +0.000000; age 0.093500->0.093500 | P2: 62.255942 / 62.568219 / Delta +0.312277 / cum +0.312277; age 1.039205->1.048295 | P3: 3.772664 / 3.569983 / Delta -0.202681 / cum +0.109596; age 0.893500->0.893500 | P4: -2.269032 / -2.434419 / Delta -0.165387 / cum -0.055791; age 0.087500->0.087500
- N6 every-step full phase Delta / cum Delta: P1 +0.000000 / +0.000000 | P2 -2.132452 / -2.132452 | P3 -0.515221 / -2.647673 | P4 +0.224561 / -2.423112
- N24 every-step full phase Delta / cum Delta: P1 +0.000000 / +0.000000 | P2 +0.292253 / +0.292253 | P3 -0.221796 / +0.070457 | P4 -0.162402 / -0.091945
## (e) Pilot ruling - exact criteria applied

RPQ constants: Overall 44.394277 (44.394), Cond A 40.711168 (40.711), Cond B 48.077386 (48.077), N=32 (80 slots) 44.731505 (44.731). Ruling evaluated on both best (u00 zero-init fallback) and final (u20); every-step is secondary. Fairness: receipts only provide arm-invariant PASS; no fairness metric is present, and this does not change the verdict.

| Criterion | Threshold | Best-u00 | Final-u20 | Result |
|---|---|---|---|---|
| GO for 3-seed final | overall beats RPQ >=0.50; CondA<=40.711; CondB<=48.077; N32<=44.731; fairness intact; Module D clean | overall 44.394548 (+0.000270 worse); A 40.711168 (0); B 48.077927 (+0.000541); N32 44.731657 (+0.000152) | overall 45.810783 (+1.416506); A 42.333487 (+1.622319); B 49.288079 (+1.210693); N32 46.051886 (+1.320381) | **FAIL**: neither beats RPQ; best is parity; final regresses all |
| ITERATE | overall beats RPQ OR one condition gains >=1.0 cleanly while other minor regression (<1.0) or Module D-specific fixable gap | overall does not beat RPQ; no condition gain; Module D matches RPQ only (mean Delta -0.000174) | overall does not beat RPQ; both conditions regress (A +1.622319, B +1.210693); Module D gain synthetic-only (mean Delta -0.948569) | **FAIL** |
| NO-GO (STRUCTURAL GENERALIZATION BLOCK) | fails to beat RPQ overall OR regresses >1.0 pt CondA or CondB despite clean training | fails to beat RPQ overall (parity, +0.000270) | fails to beat RPQ overall (+1.416506); CondA +1.622319 (>1.0); CondB +1.210693 (>1.0); N32 +1.320381; every-step overall +0.821692, A +0.997575, B +0.645809; clean training (0 NaN, 0 B stderr, 0 fallbacks, no locked splits) | **MET** |

**VERDICT: NO-GO (STRUCTURAL GENERALIZATION BLOCK).** Proof: best-u00 overall160 44.394548 vs RPQ 44.394277 -> +0.000270 worse (not a beat; it is the zero-init RPQ policy; TrackB +0.000541 drift from 4/80 float32-vs-float64 slots). Final-u20 cadence full: overall160 45.810783 vs 44.394277 (+1.416506); CondA 42.333487 vs 40.711168 (+1.622319); CondB 49.288079 vs 48.077386 (+1.210693); N32 46.051886 vs 44.731505 (+1.320381). Final-u20 every-step: overall 45.215969 (+0.821692), CondA 41.708744 (+0.997575), CondB 48.723195 (+0.645809), N32 45.407297 (+0.675792). GO requires overall >=0.50 better than RPQ and both conditions <=RPQ; neither checkpoint comes close. ITERATE requires an overall beat RPQ or a clean >=1.0 condition gain; neither holds. Module D final improves vs RPQ (N6 -1.841347, N24 -0.055791 cadence; overall mean -0.948569; every-step N6 -2.423112, N24 -0.091945, mean -1.257528) but did not transfer to real Full-Val. **Honest statement: no trained checkpoint beat RPQ.**

## (f) Diagnosis of the structural generalization block

1. **All 8 real Full-Val strata regress** on final-u20 cadence full: CondA N6_derated +1.910886 (15.636017 vs 13.725131), N6_faulty +2.153335 (71.601062 vs 69.447727), N32_derated +0.848818 (9.947449 vs 9.098632), N32_faulty +1.576238 (72.149422 vs 70.573184); CondB N6_derated +0.917721 (27.763293 vs 26.845573), N6_faulty +1.068585 (67.278353 vs 66.209768), N32_derated +1.570812 (31.324273 vs 29.753461), N32_faulty +1.285655 (70.786398 vs 69.500743). Every-step also regresses on all 8.
2. **Fresh-delivery delay dominates the harm while undelivered penalties improve:** final cadence full vs RPQ fresh +2.138914 (A) / +1.480432 (B), undel -0.555490 (A) / -0.368664 (B); back +0.038895 (A) / -0.002448 (B); B plr_off -0.029264, plr_on +0.130637, plr_total +0.101373. Net SLA +1.622319 (A) / +1.210693 (B).
3. **Knockout on real Full-Val (final cadence):** removing node head gives -1.613831 (A -> 40.719656 vs RPQ 40.711168) and -1.173027 (B -> 48.115053 vs 48.077386); removing rb head gives -0.016548 (A) and -0.036331 (B) (slightly improves cadence; every-step rb removal A +0.022188, B -0.071075; node removal every-step A -1.016913, B -0.532548). Node head carries nearly all real-Val regression; rb head is mildly harmful in cadence and residual activity is mean_rb 0.051026 A with mu -0.025251, P0 0.424905; 0.248821 B with mu +0.066082, P0 0.020248 - consistent with raising fresh more than lowering undelivered.
4. **Synthetic Module D says the heads are beneficial in-distribution:** final N6 cadence full 56.289610 (-1.841347 vs RPQ) vs rb_only 58.230158 (+0.099200) and node_only 58.123843 (-0.007114): removing rb head loses 1.940548, node head loses 1.834233; N24 full 63.892882 (-0.055791) vs rb_only 63.865004 (-0.083669), node_only 63.976262 (+0.027589). Every-step N6 full 55.707846 (-2.423112) vs rb_only 55.723832 (-2.407126), node_only 58.062981 (-0.067976): node head dominates every-step, rb head only -0.015986 there. This is a **train-procedural vs real-Val domain shift**: behavior beneficial on training/Module-D synthetic distribution harms real Full-Val.
5. **Training pool misaligned with real Val and B variance floored:** 255 generated episodes: by_cond A 140 / B 115; by_regime faulty_outage 207, derated_no_outage 36, nominal_no_outage 12; B_b_cap_ge300_frac 0.408696; **B_real_trace_frac 0.0**; excluded real_train_aug_B 97; schedule 55% faulty / 30% derated / 15% nominal; fallbacks 0. group_std_mean_B is below sigma_floor 0.5 at all 20 updates (0.005166-0.348898, mean 0.168183; mean_A 0.020915-9.791763); frac_group_std_lt_floor 0.5 (16 updates) or 1.0 (u11,u14,u18,u19). CondB advantages are floored/weak throughout; CondA variance also collapses <0.5 at u11,u14,u18,u19.
6. **Selector signal degrades and guards are structurally unpassable:** J_sel u0 43.829753 -> u5 44.475668 -> u10 44.812749 -> u15 44.940870 -> u20 44.906160 (all trained evals worse than zero-init). CondA guard passes every time (margins +1.212 to +2.270) but CondB guard fails every time because selector RPQ CondB 48.719842 > guard threshold 48.577386 (full-160 48.077386 + 0.50) - impossible for an RPQ-level policy on this 40-slot panel. Age guard passes only at u0 (ratio 1.025776) and fails u5 8.857143 (10 violations), u10 20.642857 (10), u15 22.495536 (11), u20 23.500000 (12), driven by near-zero RPQ denominators (e.g. ep004|v35_val_N6_faulty|A RPQ worst age 0.093333 vs policy 0.826667-2.193333; ep007|v35_val_N6_faulty|A 0.092857 vs 0.765079-1.020635). Hence best falls back to u00 zero-init; best_trained u05 J_sel 44.475668. Only 20 updates, single seed, 24 grad steps/update, with EV critic outliers (ev_global -186.10/-172.53/-244.02/-468.63 at u2/u4/u7/u12; ev_A -93.18M at u18, -11.80M at u19); all finite/0 NaN.

## (g) Concrete cleanest next step / recipe (for operator paper)

1. **Fix train-Val domain alignment first.** Training is procedural-only for B (B_real_trace_frac 0.0; 207/255 faulty_outage, 36 derated, 12 nominal; 97 real_train_aug_B excluded) while real CondB spans four strata over derated/faulty and N6/N32. Rebuild the pool so all 8 Full-Val strata have matched representation (real traces where allowed plus procedural pockets), require >=50% accepted into N6/N32, and report a per-stratum pool table. Keep test/crossnode/ghent_unseen/test_N32 untouched.
2. **Fix group-variance floor / advantage temperature.** Use per-condition or per-regime sigma_floor/temperature (or log-variance advantage normalization) because CondB raw group std is <0.5 in all 20 updates and CondA collapses late; the constant floor 0.5 leaves B advantages weak and clips/floors the learning signal. Re-check frac_group_std_lt_floor <= ~0.2 before accepting a run.
3. **Fix selector guards before trusting the selector.** Anchor CondB guard to the 40-slot panel RPQ-relative value (or tolerance from panel calibration: CondB panel RPQ is +0.6425 above full-160), and normalize worst-age ratios with a denominator floor or log-age ratio to avoid near-zero RPQ slots (ep004/ep007 ~0.09) producing 10-12 violations at trained points. Keep the guard-pass requirement; no silent fallback.
4. **Train longer/more seeds and monitor critic scale.** 20 updates/single seed is too short to test generalization and EV outliers show critic instability; add value clipping/normalization or per-update monitoring, then run >=3 seeds only after a single run shows real-Val selector improvement. Report best-u00 and final-u20 each time; keep Module D separate from the real-Val ruling (Module D improved while real Val regressed).
5. **Decision gate for reopening 3-seed final:** repeat Wave4 with the fixed recipe; GO requires cadence-matched full-160 overall at least 0.50 better than RPQ 44.394277, both CondA <= 40.711168 and CondB <= 48.077386, N32 <= 44.731505, fairness intact, Module D matching/beating RPQ cleanly; otherwise remain NO-GO. **Honest paper summary: no trained checkpoint beat RPQ in this pilot; final u20 regressed on all 8 strata; the only improvement was on the synthetic Module D probe.**

## Honesty lists

### Verified (on-disk receipt evidence)
- All 7 v22 receipt JSONs exist and parse; all 5 stderr logs are 0 B; stdout logs exist with recorded sizes; SHA-256 hashes in `v2/reports/v22_pilot_receipt.json` provenance.
- Smoke wall 101.080066 s; COMPLETE; 2 updates; n_nan_updates 0; smoke_gate pass true; dec 264/264; step0 pass; selector u0 J 43.8298 / u2 J 44.7320 guards fail.
- Train wall 739.978620 s; COMPLETE; 20 updates; n_nan_updates 0; steps 24/update; dec_rb/dec_node 264/264 all updates; finite all; selector/trajectory numbers from `v22_train_receipt.json`.
- Eval best-u00 and final-u20 TrackA/TrackB numbers, walls (494.378/510.114/476.435/509.443 s), n_nan_fields 0, step0 pass, arm invariant pass, Module D numbers from the four eval receipts.
- All evaluated slots are v35_val_* only (80 per receipt); no locked split scores in v22 receipts; no git commits/pushes by audit.
- Ruling NO-GO (STRUCTURAL GENERALIZATION BLOCK) follows from the exact criteria on both evaluated checkpoints.

### Unverified-or-Pending
- W1 wall ~457.5 s: no wall_time_s field in v22_w1_blueprint.json or v22 log on disk; primary-reported only - do not cite as verified.
- W1 raw probe artifacts not rerun (blueprint JSON only summarized).
- No standalone fairness metric receipt in v22 outputs; only arm_invariant_checks PASS exists.
- best_trained u05 (J_sel 44.475668) was not evaluated on Wave4; only u00 best and u20 final have eval receipts.

### Not-done-or-Blocked
- Audit is edit:deny (read-only): `v2/reports/v22_pilot_receipt.json` and `docs/V2_PHASE2_V22_MULTIEP_PILOT.md` were NOT written by this agent; full verbatim contents are returned in the reply for the primary fallback write.
- No training, evaluation, build, or trace regeneration performed; no mutating git commands.
- Locked splits (test, crossnode, ghent_unseen, test_N32) were not evaluated (Phase 4 lock intact; correct).
- No 3-seed final authorized (NO-GO); no post-NO-GO recipe executed.

*Every number traces to: `v2/reports/v22_w1_blueprint.json`, `v2/reports/v22_smoke_receipt.json`, `v2/reports/v22_train_receipt.json`, `v2/reports/v22_eval_trackA.json`, `v2/reports/v22_eval_trackA_final.json`, `v2/reports/v22_eval_trackB.json`, `v2/reports/v22_eval_trackB_final.json`, `v2/reports/v212_audit_m2a_m3.json` (RPQ/oracle constants), plus the v22 stdout/stderr logs in (a).*
