# V2.2b Domain-Aligned Real-Trace Pilot — Receipt & Ruling

**Ruling: NO-GO (remaining structural generalization block — behavioral mismatch on real Val-B despite domain-aligned 8-stratum real-trace training).**
Date 2026-12-26 · branch `v2-adapter-ai` · no commit/push · receipt `v2/reports/v22b_pilot_receipt.json`.
Provenance: `bf-qa-audit` (read-only, edit:deny, PASS) returned contents; Primary fallback wrote this report and the receipt. Every number was read directly from on-disk JSON receipts; audit found 0 numeric discrepancies, corrected 3 dispatch wording/timing items + KO naming caveat (below).

## (a) Five-wave execution table

| Wave / agent | Artifact | Status / wall |
|---|---|---|
| W1 `bf-work-research` | `v22b_w1_domain_audit.json` | COMPLETE, wall_s **267.24** (pool build 18.72, cadence probe 243.78, analysis 4.74) |
| W2 `bf-work-impl-a` | `train_recurrent_ppo.py` (deadband, telemetry, Huber/value-clip critic, PopArt σ floor 1.0) | DONE; tests/identity PASS |
| W2 `bf-work-impl-b` | `train_pool_v22b.py`, `val_selector_v22.py` guards, `run_v22_multiep_pilot.py` v22b, `eval_v22_pilot.py` cadence flags, `test_ppo_identity.py` | DONE; smoke PASS |
| W3A `bf-qa-code` | hard preflight (8 gates) | **PASS (0 defects)** |
| W3B `bf-work-impl-a` (detached PID 21976) | `v22b_train_receipt.json` + checkpoints | COMPLETE, **1779.958 s (29.67 min)**, 60 updates, 0 NaN, stderr 0 B |
| W4 `bf-work-impl-a` Track A (3 ckpts) | `v22b_eval_trackA_{best,best_trained,final}.json` | 456.99 / 597.16 / 506.98 s; 80/80 slots; 0 NaN; stderr 0 B |
| W4 `bf-work-impl-b` Track B (3 ckpts + Module D) | `v22b_eval_trackB_{best,best_trained,final}.json` | 490.24 / 627.82 / 538.90 s; 80/80 + Module D; 0 NaN; stderr 0 B |
| W5 `bf-qa-audit` | receipt + report | **PASS** (0 receipt defects; 0 wall fields missing; w22b canonical best=u00 fallback + final=u60; Primary added best_trained=u30 evaluation) |
| W5 `bf-qa-code` | integrity verify | pending at first write (to be appended) |

Corrections applied by audit: (D1) manifest `wall_s` is **6.8601 s** on disk (restored_97 3.7187 + rt8_new 0.342); `11.254` was the smoke-embedded manifest summary (sha `0a6d84dd…` vs current `98048d1f…`, counts identical). (D2) all 7 stderr logs are 0 B; stdout logs are non-zero (train 34,221 B; eval logs ~1.8–4.6 KB). (D3) exact combined values below. (A4) `rb_only` = only rb head active (node zeroed); `node_only` = only node head active (mu_rb=0); raw KO fields `rb_head_removed_delta = rb_only−full`, `node_head_removed_delta = node_only−full`; semantic rb-head contribution = full−node_only, node-head contribution = full−rb_only.

## (b) Wave-1 domain/pool & Wave-3A preflight

**Grid-7 allowlist** (PASS: 67 train dirs, leaked_paths [], forbidden hits []); only `data/traces/v1_v2_train_nominal` (67 with traffic.csv, 68 with outages.csv) referenced; zero Val/locked refs.

**Pool manifest** (`v22b_train_pool_manifest.json`, wall 6.8601 s): 225 episodes = 128 RT-8 new (seeds 22317717+) + **97 restored real_train_aug Cond-B** (2022 seeds 22261000..22261087; 73 distinct); `real_trace_frac=1.0` every stratum/cond; 201 distinct seeds. Strata: N6derA 16, N6fauA 16, N32derA 16, N32fauA 16, N6derB 47, N6fauB 68, N32derB 20, N32fauB 26. Capacity caveat: train traces carry no capacity column; RT-8 capacity profiles structural/synthetic, restored 97 keep V2.2 phase modulation/u-branch capacity; `real_trace_frac=1.0` refers to traffic+outage provenance.

**Cadence probe** (16 eps × G4, σ_rb=0.20, antithetic OFF): Cond-B within-group std: M131 0.141–0.886, M100 0.0745–0.796; pooled std_B < 0.08 = 6.25% (≤25%), <0.5 = 68.8% (V2.2 floor 0.5 fails). **Locked M_rb=131, M_node=64, σ_floor=0.08, deadband=0.08** (w_k=min(1,std/0.08); 15/16 B groups w=1, mean w_B 0.9957). Module-D decisions: M131 [1,1,1,1], M64 [2,2,2,2], M100 [2,1,1,1], M40 [3,3,3,3] — M131 ≤1 decision/phase flagged structural under-power. **SRR schedule**: 60 updates = 15 sweeps × 4; each update 1 CondA + 1 CondB; all 8 strata once per sweep; 120 distinct episodes, 480 rollouts.

**Selector guards fixed**: relative A ≤ sel_RPQ_A+0.50 = **39.4414**, B ≤ sel_RPQ_B+0.50 = **49.2198** (selector's own RPQ 38.9414/48.7198; not full-160 48.577); floored age ratio `(age+10)/(rpq_age+10)` max ≤1.15 & weighted mean ≤1.05. **u00 passes all** (A margin +0.500, B +0.502, floored max 1.0118, mean 1.0003; old guards failed B). Calibration vs full-160: −4.35% A, +1.34% B, +1.31% N32 (all ±10%).

**Wave-3A**: pool manifest PASS; selector u00 PASS at 131/64; censored PASS; identity PASS incl v22b deadband block (0.0/0.0/0.0, flat w=0.0625); detached 4-update smoke PASS (wall 267.73 s, 0 NaN, 8/8 strata once, dec 80/168, KL_rb 0.0044–0.0266/KL_node 0.0022–0.0035, **frac_below_floor_B=0.0**, EV_global −24.45…+0.82); parity 6.694e-08/6023; latency per-call mean 0.047/0.056 ms, batched amortized 0.0175/0.0282 ms/env; Gates 1/2/5/7 PASS (Gate2 7.105427357601002e-15).

## (c) 60-update SRR pilot training

- COMPLETE wall **1779.958 s** (29.67 min), 60 updates, 0 NaN, stderr 0 B, step0 diff 0.0, no fallbacks; config E8 K_ep2 G4 T1312 M_rb131 M_node64 EPOCHS4 MB64 gamma1 lambda1 grouped_mc_floored σ_floor0.08 deadband0.08 seed101.
- SRR: 15 sweeps, 120 distinct episodes (max 1 use each), strata visits 15 each, restored exercised 44 / RT8 76.
- **Selector trajectory (cadence 131/64, 40 slots; guards A ≤39.4414, B ≤49.2198, age floor rules):**

| upd | J_sel | CondA | CondB | N32 | guards | mu_rb_det |
|---:|---:|---:|---:|---:|---|---:|
| 0 | **43.8298** | 38.9414 | 48.7181 | 45.3157 | **PASS** | 0.0000 |
| 10 | 45.1642 | 41.6050 | 48.7235 | 46.0813 | FAIL (A, age) | −0.0780 |
| 20 | 45.4760 | 39.9272 | 51.0248 | 46.7035 | FAIL (A,B) | −0.2180 |
| 30 | 44.7926 | 38.9853 | 50.5999 | 46.4342 | FAIL (B) | −0.2224 |
| 40 | 49.8390 | 39.0593 | 60.6186 | 55.7244 | FAIL (B) | −0.3201 |
| 50 | 50.1552 | 39.0265 | 61.2838 | 56.1423 | FAIL (B) | −0.3602 |
| 60 | 49.9967 | 39.0219 | 60.9716 | 55.9874 | FAIL (B) | −0.3688 |

- Selection: **no trained checkpoint passed guards** → `best` fallback **u00** (zero-init, flagged); `best_trained` = **u30** (J 44.793, flagged); `final` = u60.
- Telemetry: KL_rb 1.59e-6–0.0880 (mean 0.01276; last 6.4e-6), KL_node 0.000599–0.009329 (mean 0.003588), clipfrac mean 0.1156; group_std_A 0.0016–38.80 (mean 6.22), group_std_B 0.0097–2.574 (mean 0.4230); **frac_below_floor_B mean 0.0833 (1.0 at 5 updates: 14,15,28,48,49 — unmuted vs V2.2's 0.60)**, w_mean_B 0.964; mean_rb_A last 0.0052/P0_A 0.95; mean_rb_B last 0.0495/P0_B 0.5374; mu_rb_det overall 0 → −0.078 → −0.218 → −0.222 → −0.320 → −0.360 → −0.369; ev_global −92.57…+0.916 (mean −10.48), ev_node −18.0…+0.58; ev_A/ev_B finite outliers remain (ev_A min −2.20e10 at u23; ev_B −3.77e6 at u14), all finite 0 NaN.

## (d) Wave-4 master generalization tables

RPQ/oracle from `v212_audit_m2a_m3.json`; V2.2-old from `v22_eval_trackA/B_final.json`; V2.2b from six eval receipts (80 slots/track/ckpt; 4 strata ×20; arms/modes; Module D N6/N24).

| Subset | RPQ | Oracle (headroom) | V2.2-old u20 cad (Δ) | V2.2b u00 cad | V2.2b u30 cad (Δ) | V2.2b u30 every (Δ) | V2.2b u60 cad (Δ) | V2.2b u60 every (Δ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall160** | 44.3943 | 42.7290 (+1.665) | 45.8108 (+1.4165) | 44.3945 (+0.0003) | **45.5950 (+1.2007)** | **46.1017 (+1.7074)** | **50.8984 (+6.5041)** | **54.3435 (+9.9493)** |
| CondA80 | 40.7112 | 38.2180 (+2.493) | 42.3335 (+1.622) | 40.7112 (0.0) | 40.7333 (+0.0222) | 40.7586 (+0.0474) | 40.8425 (+0.1314) | 40.7665 (+0.0553) |
| CondB80 | 48.0774 | 47.2399 (+0.837) | 49.2881 (+1.211) | 48.0779 (+0.0005) | **50.4567 (+2.3793)** | 51.4448 (+3.3674) | **60.9543 (+12.8769)** | 67.9206 (+19.8432) |
| N6 80 | 44.0571 | 41.5632 (+2.494) | 45.5697 (+1.513) | 44.0574 | 44.8228 (+0.7657) | 45.6298 (+1.5727) | 45.7081 (+1.6510) | 47.3204 (+3.2633) |
| N32 80 | 44.7315 | 43.8947 (+0.837) | 46.0519 (+1.320) | 44.7317 | 46.3673 (+1.6358) | 46.5735 (+1.8420) | 56.0887 (+11.3572) | 61.3667 (+16.6352) |

**8-stratum final-u60 cadence full Δ vs RPQ**: N6_derated_A −0.0018 (13.7233), N6_faulty_A +0.1909 (69.6386), N32_derated_A +0.0017 (9.1003), N32_faulty_A +0.3347 (70.9079); **CondB**: N6_derated +3.5774 (30.4229), N6_faulty +2.8377 (69.0475), **N32_derated +27.3356 (57.0891)**, **N32_faulty +17.7570 (87.2577)**. u30 CondB: +1.634, +1.296, +3.928, +2.659. All 4 B strata regress at u30/u60; A essentially flat (max +0.335 faulty).

**Arms & knockout (raw fields; rb_only = rb only, node_only = node only):**

| Ckpt | Track/mode | full | rb_only | node_only | raw rb_head_removed (rb_only−full) | raw node_head_removed (node_only−full) | semantic rb contrib (full−node_only) | semantic node contrib (full−rb_only) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| u30 | A cadence | 40.7333 | 40.7112 | 40.7333 | −0.0222 | 0.0 | 0 | +0.0222 |
| u30 | B cadence | 50.4567 | 50.3806 | 48.0859 | −0.0761 | −2.3708 | **+2.3708** | +0.0761 |
| u30 | B every | 51.4448 | 51.2735 | 48.1219 | −0.1713 | −3.3229 | **+3.3229** | +0.1713 |
| u60 | A cadence | 40.8425 | 40.7112 | 40.8425 | −0.1314 | 0.0 | 0 | +0.1314 |
| u60 | B cadence | 60.9543 | 61.1527 | 48.0271 | +0.1984 | −12.9272 | **+12.9272** | −0.1984 |
| u60 | B every | 67.9206 | 67.9933 | 48.0864 | +0.0727 | −19.8342 | **+19.8342** | −0.0727 |

**Pillars / action / ages (cadence full)**: CondA u60: fresh 22.2245 (+0.131), back 3.0447, undel 15.5733, mean_rb 0.0 (P0 1.0), mu_rb −0.367, ages mean 7.962 (RPQ 8.043), worst-max 257.99 (243.42). CondB u30: fresh 21.424, back 2.830, plr_off 4.088, plr_on 3.373, undel 18.742; mean_rb 0.0805, mu_rb −0.2188, P0 0.155; worst-max 152.19 (RPQ 156.09). CondB u60: fresh 15.836, back 6.252, plr_off 5.537, plr_on 3.747, undel 29.583; mean_rb 0.0429, mu_rb −0.3699, P0 0.5388; worst-max 138.59.

**Fixed Module D (N6/N24, 4 phases; RPQ mean 61.0398)**:
- V2.2-old u20: mean **−0.9486 cad / −1.2575 every** (N6 −1.8413, N24 −0.0558) — synthetic-trained improved D while real Val regressed.
- V2.2b u00: N6 Δ0.0, N24 −0.00035 (mean −0.00017).
- **V2.2b u30: mean +0.4005 cad (N6 +0.2971, N24 +0.5039) / +0.3027 every.**
- **V2.2b u60: mean +0.7196 cad (N6 +0.4229, N24 +1.0163) / +0.7321 every.** Phase Δ cadence full N6 P2 −0.014/P3 +1.944/P4 −1.507; N24 P2 +0.037/P3 −0.811/P4 +1.790. Component: u60 cad rb head +0.713, node head +0.0008 → rb head is harmful in-distribution too.

## (e) Ruling — exact criteria: **NO-GO**

GO (trained ckpt update>0): Overall ≤43.894, CondA ≤40.7112, CondB ≤48.0774, N32 ≤44.7315, Module D clean. ITERATE: trained beats RPQ overall OR ≥0.80 gain on one condition, other within +0.50. NO-GO: fails to beat RPQ overall OR regresses >1.0 pt on CondA or CondB despite domain-aligned 8-stratum real-trace training.

- **best u00 (zero-init fallback, NOT trained, flagged)**: Overall 44.3945 (+0.00027); TrackA exact RPQ, TrackB +0.000541 (4/80 float32 slots); Module D −0.00017. Not a beat.
- **best_trained u30 (trained)**: Overall 45.5950 (**+1.2007**); CondA 40.7333 (+0.0222); **CondB 50.4567 (+2.3793)**; N32 46.3673 (+1.6358); Module D +0.4005; every Overall 46.1017 (+1.7074), B +3.3674. **GO fail, ITERATE fail, NO-GO met.**
- **final u60 (trained)**: Overall 50.8984 (**+6.5041**); CondA 40.8425 (+0.1314); **CondB 60.9543 (+12.8769)**; N32 56.0887 (+11.3572); Module D +0.7196; every Overall 54.3435 (+9.9493), B +19.8432. **GO fail, ITERATE fail, NO-GO met.**

**Honest verdict: no trained checkpoint beat RPQ; the learned Cond-B rb policy is actively harmful and drove the regression; the canonical "best" is an honestly flagged zero-init fallback.**

## (f) Diagnosis of the remaining generalization block

1. **RB head drives μ_rb negative on Val-B**: u00 mean_rb 0.1713 / μ_rb 0 / P0 0.1136 → u30 0.0805 / −0.2188 / 0.1554 → u60 0.0429 / −0.3699 / 0.5388 (u60 every mean_rb 0.0126, P0 0.862). `rb_only` reproduces exactly; `node_only` keeps mean_rb 0.171, μ_rb 0 → **RB head is the cause** (semantic rb contribution +2.371 u30 / +12.927 u60 cadence; +3.323 / +19.834 every).
2. **Val-B needs rb>0**: RPQ 48.0774 vs static rb0 68.2279 (+20.15 pts worse for rb=0; audit rb\* mean 0.22, 71% in [0.20,0.45]). Negative μ_rb destroys RPQ's benefit; CondB regression concentrated N32 strata (u60 N32der +27.34, N32fau +17.76).
3. **CondA stuck at RPQ**: RB output clipped to 0 (mean_rb 0, μ_rb −0.225…−0.367), rb_only == RPQ exact; node head tiny harm (+0.022 u30 / +0.131 u60). No headroom harvested.
4. **Module D inverted**: V2.2-old improved D (−0.949) while real Val regressed; V2.2b worsens D (+0.400 u30, +0.720 u60) — same harmful rb direction now also on synthetic probe (u60 cad rb contrib +0.713 vs node +0.0008).
5. **Persistent train-env/Val-B behavioral mismatch**: even with real-trace traffic+outages (225/225 real_trace, 97 restored real_train_aug B), rb head learns negative μ_rb on Train-B too (μ_rb_proxy_B last −0.152; train mean_rb_B max 0.2238 → last 0.0495; P0_B 0.028 → 0.537). Restored episodes keep V2.2 phase modulation/capacity; RT-8-B capacity profiles structural; Val-B capacity/outage/backlog dynamics still differ → in-training B gradient points down while Val-B needs up. **Trace alignment was necessary but not sufficient.**
6. **Selector training degrades J**: 43.830 (u0 pass) → 45.16 → 45.48 → 44.79 (u30 fail B 50.60) → 49.84 → 50.16 → 50.00 (u60 fail B 60.97). CondA passes u30–u60; CondB fails from u20 onward. No trained checkpoint guard-passed → u00 fallback.
7. **Critic EV outliers remain**: global −92.6…+0.92, node −18.0…+0.58 remain sane, but ev_A min −2.196e10 (u23, 13 updates < −1e6) and ev_B min −3.77e6 (u14, 6 updates < −1e5), finite/0 NaN; likely value-target scale/long-tail issues on real B/A, not the primary rb-sign cause.

## (g) Cleanest next step (short, evidence-based)

1. **Read-only rb-head gradient diagnosis**: roll out saved u30/u60 on (a) restored real_train_aug B, (b) RT-8-new B, (c) diagnosis-only Val-B; static rb grid {0…0.45} → which train-B dynamics prefer rb down vs Val-B needing up; no Val data in training.
2. **Fix train-B dynamics (without touching locked data)**: compare restored B materialization (phase modulation, u-branch capacity, crop 12/24→6) and RT-8-B capacity profiles against Val-B capacity/outage/queue statistics; rebuild training B episodes with Val-consistent capacity profile structure (derated band, faulty spike shape, b_cap range; drop phase/crop quirks that flip rb gradient sign).
3. **Constrain RB head if sign flip persists**: one-sided structural bound `rb_eff = rb_base + softplus(Δrb_head)` (never below RPQ base), trust-region/red lower RB LR, or condition-gated advantage; freeze-RB diagnostic node_only gives combined 44.435 (no beat).
4. **Restore B advantage signal & critic**: per-condition variance floor/temperature or CRN G=4 rollouts for B (group_std_B mean 0.42); fix ev_A/ev_B outliers (value target clip/scale); target zero all-floored updates before accepting.
5. **Short ≤30-update pilot with unchanged gate**: reopen 3-seed only if trained checkpoint cadence full Overall ≤43.894, CondA ≤40.7112, CondB ≤48.0774, N32 ≤44.7315, Module D clean. Locked splits remain untouched (Phase 4).

## Honesty lists
**Verified:** all 10 v22b receipt JSONs parse with walls on disk; 7 stderr 0 B; pool 225=128+97, strata 16/16/16/16/47/68/20/26, real_trace_frac 1.0, 67 allowlist only, zero Val/locked refs; selector u00 passes new guards; smoke 4 updates 0 NaN 8/8 strata; train 60 updates 0 NaN 15 sweeps/120 distinct, selector evals 7, best u00 fallback flagged, best_trained u30, final u60; 6 eval receipts 80/80 coverage, 0 NaN fields, step0 pass, arm invariant pass, recomputed aggregates/strata/KO/Module D; NO-GO follows exact criteria.
**Unverified/Pending:** no standalone fairness receipt beyond arm_invariant PASS & conservation 0.0; W1 temp probes not rerun; smoke-time manifest bytes differ (sha 0a6d84dd vs 98048d1f, counts identical, wall 11.254 vs 6.8601); RPQ ages are u00 eval values; Module D M_rb=131 ≤1 decision/phase partial-credit.
**Not done:** no training/eval/build by auditor; no edits during audit; locked splits not evaluated; no 3-seed final (NO-GO); no post-NO-GO fix.
