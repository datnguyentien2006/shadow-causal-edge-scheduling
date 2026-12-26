# V2-Final-PaperLock - One-Shot Locked-Test and Paper Evidence Bundle

**Date:** 2026-12-26 | **Branch:** `v2-adapter-ai` @ `cbf426acf325e97ee2917a4c592d6dfdcf83ded1` | **Auditor:** `bf-qa-audit` (read-only, edit:deny), model `opencode-go/deepseek-v4.1-flash`
**Canonical machine receipt:** `v2/reports/v2_final_locked_test_receipt.json` (audit `wall_s = 976.287` s, measured 2026-12-26T09:07:59Z to receipt build/verification).
**Evidence rule:** every number below was re-read or recomputed from on-disk JSON receipts/logs by this audit (no dispatch-supplied numbers, no locked-test re-run, no file modified by the auditor). The locked test was one-shot: 5 unseen splits, 220 episodes, 440 dual-condition slots, 6 frozen policies per slot, no training/tuning/unlock additions after the pre-unlock manifest.

**What was evaluated.** The frozen V2.2c Safe-Residual checkpoint at update 40 (best == best_trained alias) and update 48 (final), exported to JSON and evaluated on the pure-NumPy backend `json_numpy` (JSON-vs-PyTorch dryrun parity: forward 7.011e-08, rollout SLA 0.0 / all fields 4.597e-09; the `.pt` was not loaded in the locked test). Policies: Fixed-C2 (constant V1 rb=0.20/0/0.75), RPQ (V2.1 rule-proactive-queue), V2.2c-u40-cm64 (full, cadence 64/64), V2.2c-u40-m1 (full, 1/1), V2.2c-u40-rb_only and V2.2c-u40-node_only (64/64 arm ablations). `test_N32` is the documented `test_N32-family` alias for the large-N test suites N=64 (80 slots) + N=100 (80 slots); no literal N=32 locked test directory exists on disk. `iot_sensor_test` is the 60x suite only (20 eps / 40 slots, single regime, empty outages). Legacy `v1_v2_test*` / `crossnode_test*` suites and `iot_sensor_test_1x/10x` (240 slots) are locked but excluded from the primary 5 splits and were not evaluated.

## Abstract

On the one-shot locked test, V2.2c-u40-cm64 is the best of the six frozen policies on the pooled 440 slots (SLA_v3 **36.3388** vs Fixed-C2 37.8201 and RPQ 36.4398; **-1.4813** and **-0.1009**, raw Wilcoxon p = 1.20e-12 and 2.70e-08), but the margin vs RPQ is small (0.10 points) and the split picture is mixed: V2.2c is significantly better than RPQ on crossnode (-0.2897; p = 7.64e-06, Holm 3.06e-05) and test_N32 (-0.1663; p = 1.62e-07, Holm 1e-06), statistically indistinguishable on test (+0.1170 worse; p = 0.375, Holm 1.0) and iot_sensor_test (+5e-06; p = 0.735, Holm 0.735), and on ghent_unseen the simpler Fixed-C2 baseline beats both V2.2c (+2.9916 worse) and RPQ (+3.0415 worse) while V2.2c vs RPQ is a 0.0499 tie (p = 0.966, Holm 1.0). There is **no Cond-B blow-up** of the kind seen in the Val V2.2b physics-flipped run (+12.8769 u60 / +2.3793 u30): locked CondB cm64 vs Fixed-C2 spans -0.8729 (test_N32) to +0.000009 (iot), vs RPQ from -0.3952 (crossnode) to +0.2326 (test). Node-age fairness is essentially preserved: pooled 440 worst-age-max 313.51 vs RPQ 312.60 (+0.29%), worst-final 9.751 vs 9.882 (-1.32%), mean age 2.776 vs 2.793 (-0.61%); on CondB worst-age-max is +4.62% but worst-final/mean age are -2.46%/-2.89%. Val evidence (Table 3): V2.2c Safe-Residual u40 closes **98.91%** of the +6.5041 V2.2b-u60 gap on Full-Val 160 (44.4652, +0.0710 vs RPQ), gains 0.1073 on N32 (44.6242 vs 44.7315) but is slightly worse on N6 (+0.2493) and on the fixed Module D probe (+0.3294 mean, +0.5226 N24). Table 4 records the V2.1.4b two-timescale coherent-MC site breakthrough (Ep4 -12.4195 pts vs RPQ, worst-age -45.54%, mean age -81.54%; Ep4 node_only -1.7645 pts with zero worst-age loss).

## 1. Headline locked-test results (recomputed from the 440 per-slot records)

- **Overall pooled 440:** V2.2c-u40-cm64 **36.3388** (std 46.0990); Fixed-C2 37.8201 (46.0992); RPQ 36.4398 (46.2406); V2.2c-u40-m1 36.5236; rb_only 36.4210; node_only 36.3392. cm64 is 1.4813 below Fixed-C2 (p = 1.20e-12) and 0.1009 below RPQ (p = 2.70e-08; 95% CI [-0.1511, -0.0511]).
- **Per split pooled (cm64 vs Fixed-C2 / vs RPQ):** test 29.2078 vs 30.1103 / 29.0908 -> -0.9025 (p = 2.93e-04, Holm 1.17e-03) / **+0.1170 worse** (p = 0.375, Holm 1.0); crossnode 60.1786 vs 64.9376 / 60.4682 -> -4.7590 (p = 8.88e-04, Holm 2.66e-03) / -0.2897 (p = 7.64e-06, Holm 3.06e-05); ghent_unseen 25.1661 vs 22.1745 / 25.2160 -> **+2.9916 worse than Fixed-C2** (p = 1.42e-03, Holm 2.85e-03) / -0.0499 (p = 0.966, Holm 1.0); iot_sensor_test 0.31575 vs 0.315745 / 0.315745 -> +0.000005 / +0.000005 (p = 0.735, Holm 0.735); test_N32 42.5766 vs 45.3152 / 42.7429 -> -2.7385 (p = 1.18e-12, Holm 5.9e-12) / -0.1663 (p = 1.62e-07, Holm 1e-06).
- **m1 (every-step) is not better:** overall 36.5236 is 1.2966 better than Fixed-C2 (p = 7.88e-05) but 0.0838 worse than RPQ (p = 0.344, not significant; CI on RPQ-m1 [-0.1636, -0.0090]) and 0.1848 worse than cm64. The 64/64 cadence hold is part of the locked-test gain.
- **Knockout (overall):** full 36.3388; rb_only 36.4210 (+0.0821 worse; p = 3.07e-07 favouring full); node_only 36.3392 (+0.0004 worse; p = 0.0054 with 252/440 ties, practically indistinguishable). Attribution is split-dependent (see Table 2B): node head carries the test_N32 gain (removing it via rb_only hurts +0.1717; removing rb head helps -0.0508), both heads contribute on crossnode (+0.0991/+0.1899 when removed), removal helps on test (-0.0216/-0.1041), and removal slightly hurts on ghent (+0.0308/+0.0179).
- **Honest caveat:** the locked-test outcome differs from Val. Val had V2.2c beating RPQ on every aggregate (Table 3); the locked test has one clear loss (ghent_unseen vs Fixed-C2), one non-significant split (test), a near-tie split (iot), and an overall win whose 0.10-point margin vs RPQ is real but small. The locked test is one-shot and single-seed; no re-runs.

## 2. Table 1 - One-Shot Locked Test Generalization (5 unseen splits x CondA / CondB / Pooled + Overall 440 pooled)

Conventions: d = policy - reference (negative = policy better); 95% CI = paired episode-level percentile bootstrap over trace clusters (trace_id = suite/ep; B = 2000, seed = 2026, clusters resampled with replacement preserving all condition slots of a sampled trace in scope); p_raw = two-sided paired Wilcoxon signed-rank (zero_method='wilcox'); p_Holm = Holm-Bonferroni adjusted p within the m=5 split family of the same pair and scope type (pooled / CondA / CondB); `n/a` = overall 440 is not in the 5-split family; W/T/L(policy) = slots where policy better / tie / worse at tie tolerance 1e-6. Values shown to 4 decimals (full values in `v2_final_locked_test_receipt.json`).

### Table 1A - Pooled splits and overall

| Scope (n slots) | Policy | SLA mean +/- std | vs Fixed-C2: d [95% CI]; p_raw/p_Holm; W/T/L | vs RPQ: d [95% CI]; p_raw/p_Holm; W/T/L |
|---|---|---|---|---|
| test/pooled (80) | Fixed-C2 | 30.1103 +/- 36.3105 | (ref) | +1.0196 [-0.4262,2.5826]; p=0.00109/0.00436; 20/8/52 |
| test/pooled (80) | RPQ | 29.0908 +/- 35.7799 | -1.0196 [-2.5826,0.4262]; p=0.00109/0.00436; 52/8/20 | (ref) |
| test/pooled (80) | V2.2c-u40-cm64 | 29.2078 +/- 35.8499 | -0.9025 [-2.5345,0.6110]; p=0.000293/0.00117; 56/2/22 | +0.1170 [0.0072,0.2349]; p=0.375/1; 36/8/36 |
| test/pooled (80) | V2.2c-u40-m1 | 29.3719 +/- 36.3956 | -0.7384 [-2.2867,0.7568]; p=0.0156/0.0469; 48/2/30 | +0.2811 [0.0527,0.5745]; p=0.248/0.991; 35/5/40 |
| crossnode/pooled (80) | Fixed-C2 | 64.9376 +/- 63.1916 | (ref) | +4.4694 [0.2637,9.1042]; p=0.229/0.457; 38/0/42 |
| crossnode/pooled (80) | RPQ | 60.4682 +/- 65.6839 | -4.4694 [-9.1042,-0.2637]; p=0.229/0.457; 42/0/38 | (ref) |
| crossnode/pooled (80) | V2.2c-u40-cm64 | 60.1786 +/- 65.5183 | -4.7590 [-9.4173,-0.5621]; p=0.000888/0.00266; 56/0/24 | -0.2897 [-0.4001,-0.1750]; p=7.64e-06/3.06e-05; 55/0/25 |
| crossnode/pooled (80) | V2.2c-u40-m1 | 60.3035 +/- 65.5766 | -4.6341 [-9.2831,-0.4371]; p=0.0527/0.105; 45/0/35 | -0.1647 [-0.2753,-0.0481]; p=0.000226/0.00113; 53/0/27 |
| ghent_unseen/pooled (80) | Fixed-C2 | 22.1745 +/- 35.6222 | (ref) | -3.0415 [-5.0778,-1.3126]; p=0.0119/0.0358; 45/8/27 |
| ghent_unseen/pooled (80) | RPQ | 25.2160 +/- 40.0074 | +3.0415 [1.3126,5.0778]; p=0.0119/0.0358; 27/8/45 | (ref) |
| ghent_unseen/pooled (80) | V2.2c-u40-cm64 | 25.1661 +/- 39.8316 | +2.9916 [1.3099,4.9946]; p=0.00142/0.00285; 27/1/52 | -0.0499 [-0.1034,-0.0054]; p=0.966/1; 31/11/38 |
| ghent_unseen/pooled (80) | V2.2c-u40-m1 | 25.2890 +/- 39.9774 | +3.1145 [1.3366,5.1694]; p=4.03e-05/0.000161; 20/1/59 | +0.0730 [-0.0632,0.2900]; p=0.283/0.991; 29/11/40 |
| iot_sensor_test/pooled (40) | Fixed-C2 | 0.3157 +/- 0.1883 | (ref) | +0.0000 [0,0]; p=1/1; 0/40/0 |
| iot_sensor_test/pooled (40) | RPQ | 0.3157 +/- 0.1883 | -0.0000 [0,0]; p=1/1; 0/40/0 | (ref) |
| iot_sensor_test/pooled (40) | V2.2c-u40-cm64 | 0.3157 +/- 0.1883 | +0.0000 [-2.95e-07,1.39e-05]; p=0.735/0.735; 3/34/3 | +0.0000 [-2.95e-07,1.39e-05]; p=0.735/1; 3/34/3 |
| iot_sensor_test/pooled (40) | V2.2c-u40-m1 | 0.3157 +/- 0.1883 | -0.0000 [-4.13e-06,1.91e-07]; p=0.401/0.401; 4/33/3 | -0.0000 [-4.13e-06,1.91e-07]; p=0.401/0.991; 4/33/3 |
| test_N32/pooled (160) | Fixed-C2 | 45.3152 +/- 40.3263 | (ref) | +2.5723 [1.4643,3.7833]; p=4.36e-10/2.18e-09; 40/0/120 |
| test_N32/pooled (160) | RPQ | 42.7429 +/- 39.2148 | -2.5723 [-3.7833,-1.4643]; p=4.36e-10/2.18e-09; 120/0/40 | (ref) |
| test_N32/pooled (160) | V2.2c-u40-cm64 | 42.5766 +/- 39.0708 | -2.7385 [-3.9424,-1.6167]; p=1.18e-12/5.9e-12; 128/0/32 | -0.1663 [-0.2578,-0.0639]; p=1.62e-07/8.08e-07; 116/0/44 |
| test_N32/pooled (160) | V2.2c-u40-m1 | 42.8787 +/- 39.2758 | -2.4365 [-3.6213,-1.3296]; p=2.25e-07/1.12e-06; 105/0/55 | +0.1358 [0.0326,0.2515]; p=0.939/0.991; 86/0/74 |
| overall_pooled_440 (440) | Fixed-C2 | 37.8201 +/- 46.0992 | (ref) | +1.3804 [0.3456,2.5177]; p=2.62e-07/n/a; 143/56/241 |
| overall_pooled_440 (440) | RPQ | 36.4398 +/- 46.2406 | -1.3804 [-2.5177,-0.3456]; p=2.62e-07/n/a; 241/56/143 | (ref) |
| overall_pooled_440 (440) | V2.2c-u40-cm64 | 36.3388 +/- 46.0990 | -1.4813 [-2.6185,-0.4483]; p=1.2e-12/n/a; 270/37/133 | -0.1009 [-0.1511,-0.0511]; p=2.7e-08/n/a; 241/53/146 |
| overall_pooled_440 (440) | V2.2c-u40-m1 | 36.5236 +/- 46.2944 | -1.2966 [-2.4426,-0.2328]; p=7.88e-05/n/a; 222/36/182 | +0.0838 [0.0090,0.1636]; p=0.344/n/a; 207/49/184 |

### Table 1B - Condition-stratified (CondA / CondB)

| Scope (n slots) | Policy | SLA mean +/- std | vs Fixed-C2: d [95% CI]; p_raw/p_Holm; W/T/L | vs RPQ: d [95% CI]; p_raw/p_Holm; W/T/L |
|---|---|---|---|---|
| test/CondA (40) | Fixed-C2 | 29.2062 +/- 45.0114 | (ref) | +1.6364 [-1.4204,4.9060]; p=0.0785/0.221; 12/4/24 |
| test/CondA (40) | RPQ | 27.5698 +/- 44.2429 | -1.6364 [-4.9060,1.4204]; p=0.0785/0.221; 24/4/12 | (ref) |
| test/CondA (40) | V2.2c-u40-cm64 | 27.5713 +/- 44.2559 | -1.6349 [-4.8874,1.4035]; p=0.0636/0.191; 26/2/12 | +0.0015 [-0.0339,0.0372]; p=0.677/1; 19/8/13 |
| test/CondA (40) | V2.2c-u40-m1 | 27.7523 +/- 45.0783 | -1.4539 [-4.4734,1.4827]; p=0.0617/0.185; 26/2/12 | +0.1825 [-0.0534,0.6169]; p=0.6/1; 19/5/16 |
| test/CondB (40) | Fixed-C2 | 31.0145 +/- 24.6829 | (ref) | +0.4028 [0.1624,0.6694]; p=0.00314/0.0126; 8/4/28 |
| test/CondB (40) | RPQ | 30.6117 +/- 24.4610 | -0.4028 [-0.6694,-0.1624]; p=0.00314/0.0126; 28/4/8 | (ref) |
| test/CondB (40) | V2.2c-u40-cm64 | 30.8443 +/- 24.6268 | -0.1701 [-0.2491,-0.0956]; p=0.000197/0.00059; 30/0/10 | +0.2326 [0.0147,0.4655]; p=0.211/0.634; 17/0/23 |
| test/CondB (40) | V2.2c-u40-m1 | 30.9915 +/- 24.7383 | -0.0230 [-0.1153,0.0714]; p=0.307/0.921; 22/0/18 | +0.3798 [0.0682,0.7084]; p=0.0853/0.256; 16/0/24 |
| crossnode/CondA (40) | Fixed-C2 | 76.2189 +/- 85.2119 | (ref) | +9.1119 [0.7148,18.4339]; p=0.0738/0.221; 14/0/26 |
| crossnode/CondA (40) | RPQ | 67.1070 +/- 89.8440 | -9.1119 [-18.4339,-0.7148]; p=0.0738/0.221; 26/0/14 | (ref) |
| crossnode/CondA (40) | V2.2c-u40-cm64 | 66.9229 +/- 89.5814 | -9.2960 [-18.6531,-0.8814]; p=0.0655/0.191; 26/0/14 | -0.1841 [-0.3446,-0.0388]; p=0.0155/0.0777; 25/0/15 |
| crossnode/CondA (40) | V2.2c-u40-m1 | 66.9864 +/- 89.6542 | -9.2325 [-18.5584,-0.8600]; p=0.0636/0.185; 26/0/14 | -0.1206 [-0.2076,-0.0480]; p=0.00138/0.00689; 28/0/12 |
| crossnode/CondB (40) | Fixed-C2 | 53.6563 +/- 21.6964 | (ref) | -0.1731 [-0.3679,0.0149]; p=0.0929/0.186; 24/0/16 |
| crossnode/CondB (40) | RPQ | 53.8294 +/- 21.6486 | +0.1731 [-0.0149,0.3679]; p=0.0929/0.186; 16/0/24 | (ref) |
| crossnode/CondB (40) | V2.2c-u40-cm64 | 53.4342 +/- 21.6676 | -0.2221 [-0.3111,-0.1378]; p=4.13e-05/0.000165; 30/0/10 | -0.3952 [-0.5778,-0.2113]; p=0.000102/0.000512; 30/0/10 |
| crossnode/CondB (40) | V2.2c-u40-m1 | 53.6206 +/- 21.7574 | -0.0357 [-0.1419,0.0737]; p=0.798/0.921; 19/0/21 | -0.2088 [-0.4265,0.0272]; p=0.0275/0.124; 25/0/15 |
| ghent_unseen/CondA (40) | Fixed-C2 | 25.2949 +/- 43.9401 | (ref) | -6.1183 [-10.1612,-2.6910]; p=0.000126/0.000631; 31/4/5 |
| ghent_unseen/CondA (40) | RPQ | 31.4132 +/- 50.3696 | +6.1183 [2.6910,10.1612]; p=0.000126/0.000631; 5/4/31 | (ref) |
| ghent_unseen/CondA (40) | V2.2c-u40-cm64 | 31.2945 +/- 50.0909 | +5.9996 [2.6126,9.9773]; p=5.21e-05/0.00026; 6/1/33 | -0.1187 [-0.2318,-0.0333]; p=0.412/1; 15/11/14 |
| ghent_unseen/CondA (40) | V2.2c-u40-m1 | 31.5151 +/- 50.2908 | +6.2202 [2.6610,10.3396]; p=0.000128/0.000638; 7/1/32 | +0.1019 [-0.1734,0.5370]; p=0.39/1; 15/11/14 |
| ghent_unseen/CondB (40) | Fixed-C2 | 19.0542 +/- 24.2421 | (ref) | +0.0353 [0.0030,0.0827]; p=0.0192/0.0577; 14/4/22 |
| ghent_unseen/CondB (40) | RPQ | 19.0189 +/- 24.2339 | -0.0353 [-0.0827,-0.0030]; p=0.0192/0.0577; 22/4/14 | (ref) |
| ghent_unseen/CondB (40) | V2.2c-u40-cm64 | 19.0377 +/- 24.2673 | -0.0165 [-0.0875,0.0476]; p=0.619/1; 21/0/19 | +0.0188 [-0.0378,0.0742]; p=0.39/0.779; 16/0/24 |
| ghent_unseen/CondB (40) | V2.2c-u40-m1 | 19.0630 +/- 24.2834 | +0.0088 [-0.0992,0.0956]; p=0.0675/0.27; 13/0/27 | +0.0441 [-0.0216,0.1075]; p=0.0248/0.124; 14/0/26 |
| iot_sensor_test/CondA (20) | Fixed-C2 | 0.1786 +/- 0.0633 | (ref) | +0.0000 [0,0]; p=1/1; 0/20/0 |
| iot_sensor_test/CondA (20) | RPQ | 0.1786 +/- 0.0633 | -0.0000 [0,0]; p=1/1; 0/20/0 | (ref) |
| iot_sensor_test/CondA (20) | V2.2c-u40-cm64 | 0.1786 +/- 0.0633 | -0.0000 [0,0]; p=1/1; 0/20/0 | -0.0000 [0,0]; p=1/1; 0/20/0 |
| iot_sensor_test/CondA (20) | V2.2c-u40-m1 | 0.1786 +/- 0.0633 | -0.0000 [0,0]; p=1/1; 0/20/0 | -0.0000 [0,0]; p=1/1; 0/20/0 |
| iot_sensor_test/CondB (20) | Fixed-C2 | 0.4529 +/- 0.1711 | (ref) | +0.0000 [0,0]; p=1/1; 0/20/0 |
| iot_sensor_test/CondB (20) | RPQ | 0.4529 +/- 0.1711 | -0.0000 [0,0]; p=1/1; 0/20/0 | (ref) |
| iot_sensor_test/CondB (20) | V2.2c-u40-cm64 | 0.4529 +/- 0.1711 | +0.0000 [-5.89e-07,2.77e-05]; p=0.735/1; 3/14/3 | +0.0000 [-5.89e-07,2.77e-05]; p=0.735/0.779; 3/14/3 |
| iot_sensor_test/CondB (20) | V2.2c-u40-m1 | 0.4529 +/- 0.1711 | -0.0000 [-8.25e-06,3.81e-07]; p=0.401/0.921; 4/13/3 | -0.0000 [-8.25e-06,3.81e-07]; p=0.401/0.468; 4/13/3 |
| test_N32/CondA (80) | Fixed-C2 | 30.6493 +/- 48.4086 | (ref) | +4.5511 [2.3266,6.9516]; p=0.000773/0.00309; 32/0/48 |
| test_N32/CondA (80) | RPQ | 26.0982 +/- 45.1754 | -4.5511 [-6.9516,-2.3266]; p=0.000773/0.00309; 48/0/32 | (ref) |
| test_N32/CondA (80) | V2.2c-u40-cm64 | 26.0451 +/- 45.0552 | -4.6042 [-6.9970,-2.3751]; p=0.000721/0.00288; 48/0/32 | -0.0531 [-0.0988,-0.0163]; p=0.0216/0.0864; 54/0/26 |
| test_N32/CondA (80) | V2.2c-u40-m1 | 26.0921 +/- 45.1434 | -4.5572 [-6.9535,-2.3293]; p=0.000747/0.00299; 48/0/32 | -0.0061 [-0.0435,0.0291]; p=0.475/1; 41/0/39 |
| test_N32/CondB (80) | Fixed-C2 | 59.9810 +/- 21.8828 | (ref) | +0.5934 [0.4467,0.7575]; p=4.56e-13/2.28e-12; 8/0/72 |
| test_N32/CondB (80) | RPQ | 59.3875 +/- 21.9249 | -0.5934 [-0.7575,-0.4467]; p=4.56e-13/2.28e-12; 72/0/8 | (ref) |
| test_N32/CondB (80) | V2.2c-u40-cm64 | 59.1081 +/- 21.8290 | -0.8729 [-0.9554,-0.7930]; p=7.84e-15/3.92e-14; 80/0/0 | -0.2795 [-0.4595,-0.0753]; p=0.00016/0.000641; 62/0/18 |
| test_N32/CondB (80) | V2.2c-u40-m1 | 59.6652 +/- 21.9926 | -0.3158 [-0.4232,-0.2044]; p=1.07e-06/5.36e-06; 57/0/23 | +0.2777 [0.0745,0.5086]; p=0.234/0.468; 45/0/35 |


## 3. Table 2 - Physical Pillars, Node-Age Fairness and Knockout Attribution on the Locked Test

### Table 2A - Pillar means, node-age fairness and rb statistics (overall + split pooled; Fixed-C2 / RPQ / V2.2c-u40-cm64)

| Scope | Policy | SLA | fresh | back | plr_off | plr_on | undel | plr_total | worst_max | worst_final | mean_age | mean_rb | P(rb=0) | mean_mu_rb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall_pooled_440 | Fixed-C2 | 37.8201 | 26.6753 | 1.1650 | 1.5799 | 2.4287 | 5.9712 | 4.0086 | 338.9951 | 13.5435 | 3.8547 | 0.2000 | 0.0000 | +0.0000 |
| overall_pooled_440 | RPQ | 36.4398 | 21.1588 | 2.1669 | 1.5193 | 2.4313 | 9.1634 | 3.9506 | 312.6034 | 9.8823 | 2.7931 | 0.0614 | 0.6614 | +0.0000 |
| overall_pooled_440 | V2.2c-u40-cm64 | 36.3388 | 20.8398 | 2.2440 | 1.5692 | 2.3410 | 9.3448 | 3.9102 | 313.5098 | 9.7514 | 2.7760 | 0.0455 | 0.6612 | -0.2891 |
| test/pooled | Fixed-C2 | 30.1103 | 19.5363 | 1.4801 | 1.4319 | 1.0091 | 6.6529 | 2.4410 | 165.3586 | 8.6684 | 4.2332 | 0.2000 | 0.0000 | +0.0000 |
| test/pooled | RPQ | 29.0908 | 14.5917 | 2.7493 | 1.3030 | 1.0185 | 9.4283 | 2.3214 | 93.3219 | 5.4428 | 2.5976 | 0.0655 | 0.6591 | +0.0000 |
| test/pooled | V2.2c-u40-cm64 | 29.2078 | 14.1162 | 2.8300 | 1.4148 | 0.9894 | 9.8574 | 2.4042 | 92.5719 | 5.4781 | 2.6149 | 0.0494 | 0.6591 | -0.3021 |
| crossnode/pooled | Fixed-C2 | 64.9376 | 46.7412 | 1.2687 | 3.2446 | 4.6543 | 9.0289 | 7.8989 | 338.9951 | 24.7918 | 10.8162 | 0.2000 | 0.0000 | +0.0000 |
| crossnode/pooled | RPQ | 60.4682 | 35.8372 | 2.3906 | 3.1488 | 4.6963 | 14.3954 | 7.8451 | 312.6034 | 18.4070 | 7.5518 | 0.0851 | 0.5519 | +0.0000 |
| crossnode/pooled | V2.2c-u40-cm64 | 60.1786 | 35.3001 | 2.4508 | 3.2296 | 4.6294 | 14.5687 | 7.8589 | 313.5098 | 18.0268 | 7.4485 | 0.0629 | 0.5513 | -0.3217 |
| ghent_unseen/pooled | Fixed-C2 | 22.1745 | 17.4377 | 1.0368 | 0.0726 | 1.0016 | 2.6258 | 1.0742 | 149.1600 | 5.5538 | 3.3837 | 0.2000 | 0.0000 | +0.0000 |
| ghent_unseen/pooled | RPQ | 25.2160 | 16.3437 | 1.9319 | 0.0720 | 1.0001 | 5.8684 | 1.0721 | 127.6475 | 5.0708 | 3.0828 | 0.0218 | 0.8588 | +0.0000 |
| ghent_unseen/pooled | V2.2c-u40-cm64 | 25.1661 | 16.2591 | 1.9611 | 0.0725 | 0.9991 | 5.8744 | 1.0715 | 127.4642 | 5.0234 | 3.0867 | 0.0161 | 0.8581 | -0.2618 |
| iot_sensor_test/pooled | Fixed-C2 | 0.3157 | 0.3157 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3917 | 0.1376 | 0.1323 | 0.2000 | 0.0000 | +0.0000 |
| iot_sensor_test/pooled | RPQ | 0.3157 | 0.3157 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3917 | 0.1376 | 0.1323 | 0.0000 | 1.0000 | +0.0000 |
| iot_sensor_test/pooled | V2.2c-u40-cm64 | 0.3157 | 0.3157 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3917 | 0.1376 | 0.1323 | 0.0000 | 1.0000 | -0.1712 |
| test_N32/pooled | Fixed-C2 | 45.3152 | 31.4205 | 1.3110 | 1.9701 | 3.3465 | 7.2670 | 5.3166 | 250.2534 | 17.7031 | 1.3508 | 0.2000 | 0.0000 | +0.0000 |
| test_N32/pooled | RPQ | 42.7429 | 24.7216 | 2.4231 | 1.9162 | 3.3287 | 10.3533 | 5.2449 | 180.5972 | 12.6815 | 1.0318 | 0.0825 | 0.5341 | +0.0000 |
| test_N32/pooled | V2.2c-u40-cm64 | 42.5766 | 24.3928 | 2.5501 | 1.9568 | 3.1288 | 10.5481 | 5.0857 | 181.2776 | 12.5177 | 1.0259 | 0.0610 | 0.5341 | -0.3093 |

Pillars are the SLA_v3 additive components (fresh + back + plr_off + plr_on + undel = SLA_v3; pillar-sum max abs error 5.68e-14 over 2640 policy-slot records, tolerance 1e-5). worst_max = max over slots of worst_node_age_final; worst_final = mean over slots of worst_node_age_final; mean_age = mean over slots of mean_node_age_final; P(rb=0) = mean p_rb_eq0; lower is better. Source: recomputed from merged 440 per-slot records (`v2_locked_test_trackA.json` + `v2_locked_test_trackB.json`).

### Table 2B - Knockout attribution: full cm64 vs rb_only vs node_only (all 16 scopes)

| Scope | full cm64 | rb_only | node_only | rb_only - full [95% CI]; p_raw/p_Holm; W/T/L(arm) | node_only - full [95% CI]; p_raw/p_Holm; W/T/L(arm) |
|---|---|---|---|---|---|
| test/pooled | 29.2078 | 29.1862 | 29.1037 | -0.0216 [-0.0473,0.0026]; p=0.268/0.804; 38/8/34 | -0.1041 [-0.2183,0.0037]; p=0.254/1; 16/48/16 |
| test/CondA | 27.5713 | 27.5698 | 27.5713 | -0.0015 [-0.0372,0.0339]; p=0.677/1; 13/8/19 | -0.0000 [0,0]; p=1/1; 0/40/0 |
| test/CondB | 30.8443 | 30.8027 | 30.6361 | -0.0417 [-0.0902,0.0038]; p=0.206/0.826; 25/0/15 | -0.2083 [-0.4366,0.0074]; p=0.254/1; 16/8/16 |
| crossnode/pooled | 60.1786 | 60.2777 | 60.3685 | +0.0991 [0.0205,0.1784]; p=0.0736/0.294; 35/0/45 | +0.1899 [0.1041,0.2804]; p=2.58e-05/0.000129; 8/40/32 |
| crossnode/CondA | 66.9229 | 67.1070 | 66.9229 | +0.1841 [0.0388,0.3446]; p=0.0155/0.0777; 15/0/25 | -0.0000 [0,0]; p=1/1; 0/40/0 |
| crossnode/CondB | 53.4342 | 53.4483 | 53.8141 | +0.0141 [-0.0470,0.0753]; p=0.819/1; 20/0/20 | +0.3799 [0.2083,0.5608]; p=2.58e-05/0.000129; 8/0/32 |
| ghent_unseen/pooled | 25.1661 | 25.1969 | 25.1840 | +0.0308 [-0.0147,0.0854]; p=0.893/1; 37/11/32 | +0.0179 [0.0014,0.0386]; p=0.499/1; 16/44/20 |
| ghent_unseen/CondA | 31.2945 | 31.4132 | 31.2945 | +0.1187 [0.0333,0.2318]; p=0.412/1; 14/11/15 | -0.0000 [0,0]; p=1/1; 0/40/0 |
| ghent_unseen/CondB | 19.0377 | 18.9806 | 19.0735 | -0.0570 [-0.1148,-0.0057]; p=0.242/0.826; 23/0/17 | +0.0359 [0.0028,0.0771]; p=0.499/1; 16/4/20 |
| iot_sensor_test/pooled | 0.3157 | 0.3157 | 0.3157 | -0.0000 [-1.39e-05,2.95e-07]; p=0.735/1; 3/34/3 | -0.0000 [0,0]; p=1/1; 0/40/0 |
| iot_sensor_test/CondA | 0.1786 | 0.1786 | 0.1786 | -0.0000 [0,0]; p=1/1; 0/20/0 | -0.0000 [0,0]; p=1/1; 0/20/0 |
| iot_sensor_test/CondB | 0.4529 | 0.4529 | 0.4529 | -0.0000 [-2.77e-05,5.89e-07]; p=0.735/1; 3/14/3 | -0.0000 [0,0]; p=1/1; 0/20/0 |
| test_N32/pooled | 42.5766 | 42.7483 | 42.5258 | +0.1717 [0.1349,0.2094]; p=5.08e-12/2.54e-11; 38/0/122 | -0.0508 [-0.1358,0.0243]; p=0.372/1; 30/80/50 |
| test_N32/CondA | 26.0451 | 26.0982 | 26.0451 | +0.0531 [0.0163,0.0988]; p=0.0216/0.0864; 26/0/54 | -0.0000 [0,0]; p=1/1; 0/80/0 |
| test_N32/CondB | 59.1081 | 59.3984 | 59.0064 | +0.2903 [0.2234,0.3585]; p=2.29e-10/1.14e-09; 12/0/68 | -0.1017 [-0.2716,0.0485]; p=0.372/1; 30/0/50 |
| overall_pooled_440 | 36.3388 | 36.4210 | 36.3392 | +0.0821 [0.0583,0.1058]; p=3.07e-07/n/a; 151/53/236 | +0.0004 [-0.0406,0.0410]; p=0.00537/n/a; 70/252/118 |

d = arm - full (positive = arm worse than full); 95% CI and p from the paired cluster-bootstrap / Wilcoxon comparison (a = arm, b = full; d = a - b = -mean_diff(b-a)); W/T/L(arm) = arm better / tie / arm worse. Source: comparison records "rb_only vs cm64" and "node_only vs cm64", B = 2000, seed = 2026.

**Does the Safe Trust-Region Residual prevent a Cond-B blow-up?** Yes on this locked test, relative to both baselines. CondB (220 slots) cm64 = 40.3198 vs Fixed-C2 40.7115 (-0.3917) and RPQ 40.4476 (-0.1278). Per split CondB cm64 vs Fixed-C2 / vs RPQ: test 30.8443 (-0.1701 / +0.2326); crossnode 53.4342 (-0.2221 / -0.3952); ghent_unseen 19.0377 (-0.0165 / +0.0188); iot_sensor_test 0.452928 (+0.000009 / +0.000009); test_N32 59.1081 (-0.8729 / -0.2795). The worst locked CondB regression vs RPQ is +0.2326 (test); vs Fixed-C2 it is +0.000009 (iot). This contrasts with the Val V2.2b physics-flipped collapse (CondB +2.3793 u30 / +12.8769 u60; Overall +1.2007 / +6.5041). Mechanism: in CondB the policy's negative rb residual is clipped inside the safe trust region [0.65*rb_base, min(0.45, rb_base+0.10)] (CondA b_cap=0 -> rb=0), so the executed rb stays at or above the RPQ rule instead of collapsing to 0. Honest qualification: the locked CondB margin vs RPQ is still small and split-dependent (+0.2326 loss on test); on CondA the gains are larger (overall CondA 32.3579 vs RPQ 32.4320, -0.0741; test_N32 CondA -0.0531; crossnode CondA -0.1841).

**Is node-age fairness preserved under unseen shifts?** Essentially yes, relative to RPQ, and clearly better than Fixed-C2. Overall 440: worst_age_max 313.51 vs RPQ 312.60 (+0.29%), worst_final 9.751 vs 9.882 (-1.32%), mean_age 2.776 vs 2.793 (-0.61%); Fixed-C2 339.00 / 13.543 / 3.855. Overall CondA (220): worst_final 10.9315 vs RPQ 10.9768 (-0.41%), mean_age 3.7302 vs 3.7100 (+0.54%). Overall CondB (220): worst_max 47.578 vs 45.479 (+4.62%), worst_final 8.571 vs 8.788 (-2.46%), mean_age 1.822 vs 1.876 (-2.89%). Per split pooled worst_final cm64 vs RPQ: test 5.4781 vs 5.4428 (+0.64% worse, the only split where mean worst-final is worse); crossnode 18.0268 vs 18.4070 (-2.07%); ghent_unseen 5.0234 vs 5.0708 (-0.93%); iot 0.1376 vs 0.1376 (equal); test_N32 12.5177 vs 12.6815 (-1.29%). worst_age_max cm64 vs RPQ: test 92.57 vs 93.32 (-0.80%); crossnode 313.51 vs 312.60 (+0.29%); ghent 127.46 vs 127.65 (-0.14%); iot 0.3917 vs 0.3917 (equal); test_N32 181.28 vs 180.60 (+0.38%). Mean age cm64 vs RPQ per split pooled: test 2.6149 vs 2.5976 (+0.67% worse); crossnode 7.4485 vs 7.5518 (-1.37%); ghent 3.0867 vs 3.0828 (+0.13%); iot 0.1323 vs 0.1323; test_N32 1.0259 vs 1.0318 (-0.57%). Honest negative: on ghent_unseen, Fixed-C2 has lower SLA (22.1745 vs 25.1661) but worse node age (worst_final 5.5538 / mean age 3.3837 vs V2.2c 5.0234 / 3.0867): Fixed-C2 wins the primary SLA metric at the cost of worse node age, while V2.2c dominates Fixed-C2 on fairness.

**Knockout attribution.** Overall 440 full 36.3388 vs rb_only 36.4210 (+0.0821 worse; p = 3.07e-07 favouring full) vs node_only 36.3392 (+0.0004; 252/440 ties, practically indistinguishable). Per split pooled arm-minus-full (rb_only / node_only): test -0.0216 / -0.1041; crossnode +0.0991 / +0.1899; ghent_unseen +0.0308 / +0.0179; iot -0.000005 / 0.0; test_N32 +0.1717 / -0.0508. The node head is the main contributor on test_N32 (removing it hurts +0.1717) and both heads contribute on crossnode; on test removing either head helps (the learned residual pair is mildly harmful there); on ghent removing either slightly hurts. No single head explains the gain uniformly. This is the reverse of the Val Overall160 result where both single-head ablations beat full (rb_only -0.0584 / node_only -0.0326 for best u40).

## 4. Table 3 - Phase-2 Validation Generalization and Ablation Arc (Full-Val 160 + Fixed Module D)

| Phase-2 policy / step (Full-Val 160) | Overall160 | CondA80 | CondB80 | N6_80 | N32_80 | Module D mean d | Module D N24 d |
|---|---|---|---|---|---|---|---|
| Fixed-C2 (static sweep rb=0.20) | 48.1242 (+3.7299) | 47.5282 (+6.8170) | 48.7202 (+0.6428) | 47.7668 (+3.7097) | 48.4816 (+3.7501) | n/a | n/a |
| RPQ (V2.1 rule-proactive-queue) | 44.3943 (+0.0000) | 40.7112 (+0.0000) | 48.0774 (+0.0000) | 44.0570 (+0.0000) | 44.7315 (+0.0000) | 0 / 0 (ref mean 61.0398) | 0 / 0 |
| V2.2 misaligned (u20 final) | 45.8108 (+1.4165) | 42.3335 (+1.6223) | 49.2881 (+1.2107) | 45.5697 (+1.5126) | 46.0519 (+1.3204) | -0.9486 | -0.0558 |
| V2.2b physics-flipped (u30 best trained) | 45.5950 (+1.2007) | 40.7333 (+0.0222) | 50.4567 (+2.3793) | 44.8228 (+0.7657) | 46.3673 (+1.6358) | +0.4005 | +0.5039 |
| V2.2b physics-flipped (u60 final) | 50.8984 (+6.5041) | 40.8425 (+0.1314) | 60.9543 (+12.8769) | 45.7081 (+1.6510) | 56.0887 (+11.3572) | +0.7196 | +1.0163 |
| V2.2c Safe-Residual (best u40, M64/64) | 44.4652 (+0.0710) | 40.7126 (+0.0015) | 48.2179 (+0.1405) | 44.3063 (+0.2492) | 44.6242 (-0.1073) | +0.3294 | +0.5226 |
| V2.2c Safe-Residual (final u48, M64/64) | 44.4698 (+0.0755) | 40.7480 (+0.0369) | 48.1916 (+0.1142) | 44.2860 (+0.2290) | 44.6536 (-0.0779) | +0.3011 | +0.4609 |
| OOF Causal Oracle (primary pre-specified) | 43.7536 (-0.6407) | 38.6872 (-2.0240) | 48.8200 (+0.7426) | n/a | n/a | n/a | n/a |
| Static Oracle (per-slot best static grid) | 42.7290 (-1.6653) | 38.2180 (-2.4932) | 47.2399 (-0.8375) | 41.5632 (-2.4939) | 43.8947 (-0.8368) | n/a | n/a |

Cells: SLA_v3 mean (delta vs RPQ in parentheses; negative = better than RPQ). Full-Val = 160 slots (80 CondA + 80 CondB), `v35_val_*` only; N6_80 / N32_80 are means of the four n=20 strata. Fixed-C2 = static sweep rb=0.20; RPQ = V2.1 rule-proactive-queue; V2.2 = older misaligned domain (u20 final); V2.2b = physics-flipped domain-aligned (u30 best trained / u60 final, cadence M_rb=131/M_node=64); V2.2c = Safe-Residual + Physics-Aligned (best u40 / final u48, M=64/64); Static Oracle = per-slot best static rb grid; OOF Causal Oracle = pre-specified V3_final logistic classifier on causal telemetry.

Module D (fixed synthetic probe): RPQ N6 58.1310 / N24 63.9487 / mean 61.0398; table gives policy - RPQ (positive = worse than RPQ). V2.2 old: -0.9486 mean, -0.0558 N24. V2.2b u30: +0.4005 / +0.5039 N24; u60: +0.7196 / +1.0163 N24. V2.2c best u40: +0.3294 mean / +0.5226 N24 (N6 +0.1363); final u48: +0.3011 / +0.4609 (N6 +0.1412). V2.2c is better than RPQ on real Full-Val overall (+0.0710) but worse on the fixed Module D probe (+0.3294) - an honest cost.

OOF Causal Oracle (primary): overall 43.7536 (captured +0.6407 vs RPQ, 38.47% of the 1.6653 static headroom), CondA 38.6872 (captured +2.0240, 81.18%), CondB 48.8200 (captured **-0.7426**, -88.68%: negative, the oracle selects worse than RPQ on CondB); 51/160 slots changed rb. Best-of-24 probe: overall gain 0.8845 (derived SLA ~43.5098), CondA 2.1941, CondB -0.4251; best-of-24 is optimistic and not the primary. Static Oracle: 42.7290 (-1.6653 vs RPQ; A 38.2180; B 47.2399; N6 41.5632; N32 43.8947). V2.2b u00 fallback (zero-init, not trained) = 44.3945 (+0.00027).

**Key quantities:** gap reduction from V2.2b-u60 to V2.2c-u40 = (6.504145293695 - 0.070966504) / 6.504145293695 = **98.9089%** (vs V2.2b u30 = 94.0898%); N32 gain = 44.6242 - 44.7315 = **-0.1073** (V2.2c final u48: -0.0779); N6 delta = **+0.2492** (final +0.2290); Overall delta +0.0710 (final +0.0755); CondA +0.0015 / CondB +0.1405. Every-step V2.2c: best u40 44.9775 (+0.5833), final u48 44.6675 (+0.2732). V2.2c u40 pillars overall160 (fresh/back/plr_off/plr_on/plr_total/undel) = 23.2632 / 2.2558 / 1.6238 / 1.8008 / 3.4246 / 15.5217; age (worst_max/worst_final/mean) = 242.0554 / 25.4069 / 6.2924; mean_rb 0.0646, P(rb=0) 0.5568, mean_mu_rb -0.3038 (RPQ pillars 23.9314 / 2.1663 / 1.5096 / 1.8471 / 3.3566 / 14.9399).
Sources: `v22c_audit_m2_physics.json` (Fixed-C2 exact strata: 48.1241702324 / 47.5281775107 / 48.7201629542 / 47.7667737450 / 48.4815667199; RPQ 44.3942772801 / 40.7111683606 / 48.0773861996 / 44.0570495290 / 44.7315050312), `v212_audit_m2a_m3.json` (Static Oracle), `v22c_pilot_receipt.json`, `v22b_pilot_receipt.json` (N6/N32 6 dp), `v22_pilot_receipt.json`, `v22c_physics_identifiability_receipt.json`. Reconciliation: prompt shorthand Fixed-C2 N6 47.7667 / N32 48.4815 vs exact 47.7667737450 / 48.4815667199 (<=1e-4, rounded strata); exact reported.

## 5. Table 4 - Site-Specific Two-Timescale Coherent-MC Breakthrough (V2.1.4b; 12-update Track A/B, seed 101)

| Row (cond; suite/ep) | RPQ SLA | Best static grid (rb) | Best cadence (upd) | Final cadence | d final vs RPQ | Final every-step | d every vs RPQ | Worst age final (RPQ; d) | Mean age final (RPQ; d) | Pillars final f/b/off/on/tot/und | mean_rb | P(rb=0) | median KL rb/node |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ep1 (A; v35_val_N6_derated/ep000) | 25.0755 | 17.0138 (rb0.45) | 16.7758 (5) | 16.7920 | -8.2835 | 20.0740 | -5.0015 | 8.4816 (8.0933; +0.3882 / +4.80%) | 1.4914 (1.4267; +0.0647 / +4.54%) | 0.8973/1.1293/0.0000/0.0000/0.0000/14.7654 | 0.0632 | 0.1000 | 0.0100/0.0064 |
| Ep2 (A; v35_val_N6_faulty/ep001) | 188.7926 | 188.7926 (rb0.0) | 188.9270 (7) | 189.5419 | +0.7493 | 189.3033 | +0.5107 | 84.0429 (82.6297; +1.4132 / +1.71%) | 68.6691 (68.5899; +0.0792 / +0.12%) | 139.5419/0.0000/0.0000/0.0000/0.0000/50.0000 | 0.0000 | 1.0000 | 0.0050/0.0044 |
| Ep2_nodeonly (A; v35_val_N6_faulty/ep001) | 188.7926 | 188.7926 (rb0.0) | 189.0343 (2) | 189.1794 | +0.3867 | 189.2267 | +0.4341 | 84.1706 (82.6297; +1.5409 / +1.86%) | 68.6193 (68.5899; +0.0295 / +0.04%) | 139.1794/0.0000/0.0000/0.0000/0.0000/50.0000 | 0.0000 | 1.0000 | 0.0000/0.0051 |
| Ep3 (B; v35_val_N6_derated/ep000) | 31.7449 | 29.9498 (rb0.45) | 29.9216 (11) | 29.9217 | -1.8231 | 30.1410 | -1.6039 | 8.3051 (8.2698; +0.0353 / +0.43%) | 1.7142 (1.7083; +0.0059 / +0.34%) | 2.0506/1.1898/2.7173/0.1370/2.8543/23.8270 | 0.3350 | 0.0000 | 0.0082/0.0056 |
| Ep4 (B; v35_val_N32_faulty/ep001) | 180.0041 | 173.4994 (rb0.0) | 166.3478 (9) | 167.5846 | -12.4195 | 173.1486 | -6.8555 | 71.2854 (130.8909; -59.6056 / -45.54%) | 4.3859 (23.7639; -19.3780 / -81.54%) | 76.6766/11.4798/13.9735/18.1669/32.1405/47.2878 | 0.0264 | 0.7168 | 0.0182/0.0026 |
| Ep4_nodeonly (B; v35_val_N32_faulty/ep001) | 180.0041 | 173.4994 (rb0.0) | 178.2396 (12) | 178.2396 | -1.7645 | 178.2429 | -1.7612 | 130.8909 (130.8909; +0.0000 / +0.00%) | 22.6611 (23.7639; -1.1027 / -4.64%) | 110.8807/1.4891/12.7937/21.2266/34.0203/31.8495 | 0.1806 | 0.0038 | 0.0000/0.0028 |

Rows are single-slot probes: Ep1..Ep4 joint (full two-timescale learning); Ep2_nodeonly / Ep4_nodeonly freeze the rb head. RPQ SLA and RPQ node ages are per-slot values from `v212_audit_m2a_m3.json` part1_per_slot for the same slot; `Best static grid` = minimum over the 8-point rb grid (rb0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.45) in the same source. Pillars = fresh/back/plr_off/plr_on/plr_total/undel of the final cadence-matched policy (M_rb=131/M_node=64); Ep2_nodeonly pillars from `v214_pol_trackA.json` runs[2].final.

Highlights: **Ep1** final 16.7920 beats its best static grid (rb0.45, 17.0138) by 0.2218 and RPQ by 8.2835; **Ep3** 29.9217 vs RPQ 31.7449 (-1.8231; best static 29.9498); **Ep4** final 167.5846 vs RPQ 180.0041 = **-12.4195 pts**, beating the best static grid (rb0.0, 173.4994) by 5.9148 pts, with worst-node-age **71.2854 vs 130.8909 (-45.54%)** and mean node age **4.3859 vs 23.7639 (-81.54%)**; **Ep4_nodeonly** -1.7645 pts (178.2396), worst age exactly equal to RPQ (130.8909, 0.0 loss) and mean age 22.6611 vs 23.7639 (-4.64%). Regressions: Ep2 final +0.7493 (189.5419 vs 188.7926; best static = RPQ at rb0.0) and Ep2_nodeonly +0.3867; Ep1/Ep3 worst-age slightly above RPQ (+4.80% / +0.43%). Caveat: single seed 101, 12 updates, one slot per row; the site breakthrough is not averaged over seeds.

## 6. Table 5 - Inference Contract, Footprint, Amortization, JVM Deployment and Reproducibility Seal

| Item | Value / evidence | Source |
|---|---|---|
| Actor parameters (exported JSON weight count) | 6023 (gru 4992 + head_rb 33 + head_ctx 396 + node_mlp 602); checkpoint state dict total with critics 21644 | v22c_pilot_receipt.json gates_summary.params; re-derived from JSON |
| PT-vs-JSON forward parity (dryrun) | max abs diff 7.011217717511897e-08 (delta_rb 2.980e-09, delta_n 7.955e-09, delta_b 1.216e-08, h 7.011e-08; tol 1e-6) | locked receipts json_vs_pt_forward_parity (dryrun_verified_evidence) |
| PT-vs-JSON rollout parity (dryrun, 2 Val slots) | SLA 0.0; all fields max 4.597215219614981e-09; by variant all 0.0 for cm64, m1, rb_only, node_only | locked receipts json_vs_pt_rollout_parity |
| V2.2c vs receipts (dryrun) | pt_torch max abs diff 1.6465e-09; json_numpy 6.2516e-09; SLA/pillars/ages 0.0 both | preunlock QA dryrun |
| Pure-NumPy per-call latency N=6 (ms, B=1, 100 warmup + 2000 iters) | mean 0.049409; p50 0.041700; p99 0.100005; max 0.239300; std 0.016913; amortized /64 = 0.000772 ms | fresh audit run; torch absent; time.perf_counter_ns |
| Pure-NumPy per-call latency N=32 (ms, B=1) | mean 0.044864; p50 0.044400; p99 0.065312; max 0.766900; std 0.017609; amortized /64 = 0.000701 ms | fresh audit run; torch absent |
| V1 Gate2 physics parity | max abs diff 7.105427357601002e-15 over 18 episodes (target <1e-6) | phase1_gate_receipts.json GATE2 |
| V1 freeze guard / Gate1 | 11/11 model SHA-256 match; GATE1 n_models 11 mismatches [] | v1_freeze_guard.json; phase1_gate_receipts.json |
| GATE5 JSON parity / GATE7 zero test leakage | 1.5893328164651166e-07; leaked_paths [] (allowlist 67) | phase1_gate_receipts.json |
| Checkpoint hashes | pt b799af3749d994c3664c27a6786f8c3939be211ea98d0474001a6eb680e472ed (100866 B); json 55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a (164059 B); json sha256_self 9103db2695c3e6d75bd262f9123f8648e7d687befd2cabc83623b2689668a567 | sha256 re-computed |
| Evaluator / manifest / track receipts | evaluator 1f0d4a2f57964c0fdd9fdcb03aa51477c4231caaaad1d403e4d54a615f2a46f7 (90907 B); manifest efdb5b3bcc1c97f6733e09c07658f40ad8ceee475122bc996c49b47262a6c975 (63187 B); trackA da64893fe50f824be27b8e7b39a75aa928f66b1b3b59243e4ac08b26d7751da4 (1912403 B); trackB 30e9de9e0baa86a98aae0b4bb1000467a5fd3e00a1773b88eddd0c61508fcfc5 (1902064 B) | sha256 re-computed |
| Pre/post-unlock git diff | raw diff 914053 B sha256 ae7a1482b3d4add42d2097a3f7ac5db95aaa7954db6912cee6d0d77dbb76a4e2 (identical) | subprocess git diff raw bytes |
| Locked-test walls / load | trackA 1000.3623802661896 s, trackB 965.8465042114258 s, parallel overall 1000.3623802661896 s; 6 passes/slot; 440 slots; 0 NaN; stderr 0 B both; exit codes not captured (disclosed); peak RSS 617.914 / 616.195 MB > 600 MB soft target | locked receipts + stdout/stderr logs |
| Locked-test backend | json_numpy; pt_loaded_in_locked_test false; torch_imported false; forward/rollout parity = embedded dryrun evidence (not freshly run in locked test) | locked receipts |
| Gap reduction / key gains | (6.504145293695-0.070966504)/6.504145293695 = 98.9089% (vs u30 best 94.0898%); V2.2c u40 N32 44.6242 is 0.1073 below RPQ 44.7315; Val CondB oracle negative (-0.74264) | phase2 derived |
| Pure-Java bridge toolchain / build (`v2/java_bridge/`) | repo-local JDK 21.0.12.1 (`tools/jdk-21.0.12.1+1`: `javac 21.0.12.1`; OpenJDK 21.0.12.1 2026-08-18 LTS, Temurin-21.0.12.1+1-LTS); zero-dependency 5 Java sources (MiniJsonParser, RuleProactiveQueue, ShadowNetV2Inference, VerifyJavaParity + IFogSim2ShadowNetAdapter), 0 external JARs; `javac -Xlint:all` rc 0, stdout 0 B, stderr 0 B, warnings 0 (compile wall 1.785 s); `java VerifyJavaParity` rc 0 (wall 7.392 s); Python wrapper wall_s 14.224 s | v2_java_bridge_parity_receipt.json toolchain/provenance; v2/java_bridge/README.md; hashes re-computed |
| Pure-Java actor / checkpoint verification | 6023 actor params in both Python and Java (gru 4992 + head_rb 33 + head_ctx 396 + node_mlp 602); checkpoint JSON 164059 B sha256 55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a, sha256_self 9103db2695c3e6d75bd262f9123f8648e7d687befd2cabc83623b2689668a567; Java verify output sha256 b9c945daac6d4df8fb9326b5813367e08ffcb7c06a6ff4c0136c4aa596458de5 (10372753 B, overall_pass true) | v2_java_bridge_parity_receipt.json checkpoint/java_verify_receipt; hashes re-computed |
| Cross-language parity (pure-Java vs pure-NumPy JSON actor) | 16 scenarios (N in {6,32,64,100} x Cond A/B x cadence M64/M1) x 130 stateful ticks; all 10 output fields max abs diff 3.3306690738754696e-16 (< 1e-6); Python independent recheck 497120 scalar values, all pass, max 3.3306690738754696e-16 | v2_java_bridge_parity_receipt.json parity; independently recomputed from persisted Java output vs fixture expected_steps |
| Parity by N (max abs diff: delta_rb / rb_eff / delta_n / delta_b / h_next) | N=6: 2.220446049250313e-16 / 5.551115123125783e-17 / 4.163336342344337e-17 / 8.326672684688674e-17 / 3.3306690738754696e-16; N=32: 1.1102230246251565e-16 / 8.326672684688674e-17 / 6.938893903907228e-17 / 9.71445146547012e-17 / 2.220446049250313e-16; N=64: 1.6653345369377348e-16 / 0.0 / 5.551115123125783e-17 / 1.1102230246251565e-16 / 2.220446049250313e-16; N=100: 1.6653345369377348e-16 / 0.0 / 6.938893903907228e-17 / 1.1102230246251565e-16 / 2.220446049250313e-16 (all < 1e-6) | v2_java_bridge_parity_receipt.json parity.by_N |
| Step-0 zero-head RPQ actions | 8 cases; max abs diff actions 0.0 (exact); h_next max 1.6653345369377348e-16 (< 1e-6); 1096 scalar values checked | v2_java_bridge_parity_receipt.json parity.step0_zero_head_rpq |
| Warmed-JVM per-call latency N=6 (ms; 5000 warmup + 20000 timed) | mean 0.011327; p50 0.009; p95 0.018; p99 0.0327; amortized /64 = 0.000177 ms | v2_java_bridge_parity_receipt.json latency.benchmark["6"]; single-host System.nanoTime |
| Warmed-JVM per-call latency N=32 (ms) | mean 0.038462; p50 0.0312; p95 0.0613; p99 0.0945; amortized /64 = 0.000601 ms | v2_java_bridge_parity_receipt.json latency.benchmark["32"] |
| Warmed-JVM per-call latency N=64 (ms) | mean 0.072420; p50 0.0583; p95 0.1207; p99 0.1765; amortized /64 = 0.001132 ms | v2_java_bridge_parity_receipt.json latency.benchmark["64"] |
| Warmed-JVM per-call latency N=100 (ms) | mean 0.109502; p50 0.0892; p95 0.1872; p99 0.2666; amortized /64 = 0.001711 ms | v2_java_bridge_parity_receipt.json latency.benchmark["100"] |
| Pure-Java bridge reproducibility / scope | `v2/tests/verify_java_bridge_parity.py` (65919 B, sha256 84cf1421d101986d089dd25228796b0c0dc956ce76d50044e13549b096f1d8ce) builds synthetic fixtures (seed 2026, 21376286 B, sha256 4229d5518ee0b76ca7980f10b71eb60e4d988668b7f2724ca50e336881dd8bd5, external_dataset_access false; scratch file EXCLUDED from commit), compiles/runs VerifyJavaParity, and writes the receipt; `IFogSim2ShadowNetAdapter.java` is a standalone reference seam for `BackfillSim.run(SimParams, SchedulingPolicy, outDir, runName)` with no `sim/` edits; real BackfillSim Java evaluation not run; no locked-test split access | v2_java_bridge_parity_receipt.json; v2/tests/verify_java_bridge_parity.py; v2/java_bridge/README.md |
| Limitations | single seed 101; JSON backend dryrun-verified parity (PT not loaded); x8 non-CONTRACT; Train-A derated positive headroom +11.6183/+1.5214; CondB oracle negative; test_N32 alias N64+N100 (no literal N=32); iot 60x only; legacy/aux excluded; pure-Java bridge parity verified on synthetic fixtures only (real BackfillSim.run Java evaluation not run; sim/ untouched); no commit/push | honesty |

Footnotes: fresh pure-NumPy latency was measured by this audit in a fresh torch-free process (locked-test torch-free loader -> NumpyActorPolicy(ShadowNetV2Numpy)), B=1, inputs fixed (seeds 2026+N), h carried, 100 warmup + 2000 timed iterations, time.perf_counter_ns; the old `numpy_latency_quiet_stdout.txt` numbers (N=6 mean 0.0873 ms, N=32 mean 0.1445 ms) are superseded. Peak RSS 615.7-617.9 MB (trackA 617.914 / trackB 616.195; preunlock dryrun 637.012 MB) is above a 600 MB soft target and is disclosed (receipt RUSAGE sampling). Detached process exit codes were not captured; completion evidence is stdout status=COMPLETE, 0-byte stderr, and strict-parse receipts (COMPLETE, n_nan_fields 0). Locked-test scope/tracks/walls: trackA 1000.362 s (start 08:48:52.105Z, end 09:05:32.468Z, peak 617.914 MB), trackB 965.847 s (start 08:48:52.109Z, end 09:04:57.955Z, peak 616.195 MB), parallel overall 1000.362 s.

Pure-Java JVM latency was measured by `VerifyJavaParity` in a single-threaded warmed JVM (5000 warmup + 20000 timed `System.nanoTime()` calls to `ShadowNetV2Inference.step(tick%64, g, x, rbBase, 2000.0, 64, 64, true)` on deterministic analytic non-zero probe vectors; p50/p95/p99 nearest-rank; `amortized_per64_ms = mean_ms / 64`; single-host 20000-iteration benchmark). It is an actor-step microbenchmark, not an end-to-end simulator rollout, and is reported alongside (not substituted for) the pure-NumPy B=1 rows (~0.049 ms N=6 / ~0.045 ms N=32). Java-vs-Python parity uses synthetic fixtures only (seed 2026, no external dataset paths); the 21,376,286 B fixture JSON is regenerated by `v2/tests/verify_java_bridge_parity.py` and is EXCLUDED from the commit. `IFogSim2ShadowNetAdapter.java` is a standalone reference seam compiled without `sim/` on the classpath; no `sim/` files were edited and the real `BackfillSim.run` Java evaluation was not executed in this wave. No locked-test split was accessed by the bridge build, parity verifier, or receipt writer.


## 7. Reproducibility commands and source receipt hashes

All commands run from `C:\MMT_261` with `.venv_rl\Scripts\python.exe` (CPython 3.12.14, numpy 2.2.6, scipy 1.18.1) and `PYTHONDONTWRITEBYTECODE=1`. Frozen evaluator: `v2/eval/eval_v2_final_locked_test.py` (90907 B, sha256 `1f0d4a2f57964c0fdd9fdcb03aa51477c4231caaaad1d403e4d54a615f2a46f7`).

~~~powershell
# 1) Pre-unlock zero-locked-test dryrun (2 Val slots only; writes temp receipt)
$env:PYTHONDONTWRITEBYTECODE='1'; .venv_rl\Scripts\python.exe v2\eval\eval_v2_final_locked_test.py --mode dryrun --out C:\Users\USER\AppData\Local\Temp\opencode\v2_paperlock_preunlock_qa_dryrun.json
# 2) Pre-unlock QA gate receipt (read-only audit; no locked-test access; PASS, hard_gate_open=true, wall_s=48.645)
#    -> v2\reports\v2_paperlock_preunlock_qa.json
# 3) One-shot locked test, Track A and Track B (detached in parallel; default out paths)
.venv_rl\Scripts\python.exe v2\eval\eval_v2_final_locked_test.py --mode locked_test --track A
.venv_rl\Scripts\python.exe v2\eval\eval_v2_final_locked_test.py --mode locked_test --track B
# 4) Audit verification (read-only; no locked-test evaluation re-run)
git rev-parse --abbrev-ref HEAD; git rev-parse HEAD; git status --porcelain
.venv_rl\Scripts\python.exe -c "import subprocess,hashlib; b=subprocess.run(['git','diff'],capture_output=True).stdout; print(len(b), hashlib.sha256(b).hexdigest())"
.venv_rl\Scripts\python.exe -c "import json,hashlib,os; g=json.load(open('v2/v1_freeze_guard.json',encoding='utf-8-sig')); r=[hashlib.sha256(open(os.path.join('models',fn),'rb').read()).hexdigest().upper()==h.upper() for fn,h in g['models'].items()]; print(len(r), sum(r))"
# expected raw diff: 914053 ae7a1482b3d4add42d2097a3f7ac5db95aaa7954db6912cee6d0d77dbb76a4e2; expected guard: 11 11
# Independent merge/statistics recomputation: from v2_locked_test_trackA.json + trackB.json per_slot -> 16 scopes, 112 comparisons,
#   numpy.random.default_rng(2026).integers(0,n_cl,size=(2000,n_cl)); scipy.stats.wilcoxon(diffs,zero_method='wilcox',alternative='two-sided'); Holm m=5 families.
# Fresh pure-NumPy latency: locked-test torch-free loader on v2/checkpoints/v22c_pilot_best.json; NumpyActorPolicy; B=1; 100 warmup + 2000 iters.
~~~

Note: the detached launcher command line itself was not captured on disk; the evaluator invocations above are fixed by the CLI (`--mode locked_test --track A|B`, default output `v2/reports/v2_locked_test_trackA.json` / `...trackB.json`). Timestamps on disk: pre-unlock QA 08:48:41Z; trackB receipt 09:04:58Z; trackA receipt 09:05:32Z (2026-12-26). No git commit/push was made.

### Key on-disk sources (bytes, SHA-256; full 31-file list in the canonical receipt)

| Source path | Bytes | SHA-256 |
|---|---|---|
| v2/reports/v2_paperlock_w1_manifest.json | 63187 | efdb5b3bcc1c97f6733e09c07658f40ad8ceee475122bc996c49b47262a6c975 |
| v2/reports/v2_paperlock_preunlock_qa.json | 23778 | aaabf96a95e417426bc1b8582cfb385870f46ae746f2b886ef5023605f56df5a |
| v2/eval/eval_v2_final_locked_test.py | 90907 | 1f0d4a2f57964c0fdd9fdcb03aa51477c4231caaaad1d403e4d54a615f2a46f7 |
| v2/reports/v2_locked_test_trackA.json | 1912403 | da64893fe50f824be27b8e7b39a75aa928f66b1b3b59243e4ac08b26d7751da4 |
| v2/reports/v2_locked_test_trackB.json | 1902064 | 30e9de9e0baa86a98aae0b4bb1000467a5fd3e00a1773b88eddd0c61508fcfc5 |
| v2/reports/v2_locked_test_trackA_stdout.log | 6810 | e2297e5a140732fcee651058035cd99b930e0a8babf84dbbf721e8f1b94cdc7f |
| v2/reports/v2_locked_test_trackB_stdout.log | 6781 | 982fb0561b22370b882f9b0fb2b9d1365f5ec0db8a8f21c60a8c30aa0344d0a4 |
| v2/checkpoints/v22c_pilot_best.pt | 100866 | b799af3749d994c3664c27a6786f8c3939be211ea98d0474001a6eb680e472ed |
| v2/checkpoints/v22c_pilot_best.json | 164059 | 55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a |
| v2/env/v1_unified_njit.py | 108713 | 1a64014f34286dc4654947dad41c1e34a5689253ecdf82465280e9cbc1fc3ee3 |
| v2/v1_freeze_guard.json | 1622 | 1f7d6e73253c750254416c400029458502e9c4ddc9d414622a3c514cea3897ac |
| v2/reports/phase1_gate_receipts.json | 7806 | 6d47a5c1aaa9d602de4a52800d0e71e470d0f5427539ac17719a72273d454e34 |
| v2/reports/v22c_pilot_receipt.json | 56945 | b81cdf34c13b40053cccf7cb5c2f49f75eb330a494ea0dbfa01d1f3fd1aad229 |
| v2/reports/v22c_physics_identifiability_receipt.json | 28561 | 697d2f23f6c3f899cfa099b0fe34abe5c52c85b8b0c17eb6df983174060e21a1 |
| v2/reports/v22c_audit_m2_physics.json | 101813 | c27262185dfe5242434856fddc0ae0de24ab3712a5ad8a0847181e847aa2e091 |
| v2/reports/v212_audit_m2a_m3.json | 719857 | c620833a776c70fb701a3b4e219e35a2a290d1fccaf40efeb9b86526ae7b497a |
| v2/reports/v22b_pilot_receipt.json | 24192 | 3fba2d76db283ec4827064d47bd9deb2d58f4d2470eccc188bdded8c37318992 |
| v2/reports/v22_pilot_receipt.json | 55793 | 81bed8bdc4fb40d413d2141a654e29d7bd26a9329a22e9920c9c949855805f80 |
| v2/reports/v214_proof_of_life_receipt.json | 17864 | 263eef4d04b7460f0f266c30fe1a7f25fa3d2d70f89aa9849900d84e832cbf52 |
| v2/reports/v214_pol_trackA.json | 351403 | 6179ce5ad2e137dc7cf0cdeecbfab6ea248955857a4346f2323d3e0ebdc59134 |
| v2/reports/v214_pol_trackB.json | 376613 | 9dcd837f4565e505f1cbd15c1843e065a1cd8b10fa7f2ef88d5ce9c357d67275 |
| v2/reports/v2_java_bridge_parity_receipt.json | 18827 | fe0295a961ae1c8865ef1c627777659a2eb9c31d727a86906300375a6c5efac5 |
| v2/reports/v2_repo_seal_manifest.json | 47803 | 56406f40925a34433638be126e3861f96162d9811b7c8264e84119a5e96734a0 |

## 8. What remains before submission

1. **Step 2 clean `v2/java_bridge/`** has been created. A standalone zero-dependency pure-Java inference engine and drop-in iFogSim2 adapter (v2/java_bridge/, JDK 21) is implemented and verified to 3.33e-16 cross-language parity and 0.011–0.110 ms warmed-JVM latency across N=6..100; end-to-end execution inside V1's frozen BackfillSim.java is intentionally deferred to preserve V1's 11/11 SHA-256 freeze seal. All locked-test results are from the Python unified kernel/twin; V1 Gate2 parity (7.105427357601002e-15) is against the frozen V1 physics reference, not the Java simulator.
2. **Single final commit on `v2-adapter-ai`** has not been performed (no `git commit`/`push` per standing instruction / awaiting operator approval). Working tree remains at HEAD `cbf426acf325e97ee2917a4c592d6dfdcf83ded1` with the pre-existing 22 modified tracked files (raw git diff unchanged, sha256 `ae7a1482...`) plus untracked Wave receipts/logs. The primary will add `v2/reports/v2_final_locked_test_receipt.json` and `docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md` verbatim.
3. With the caveats in Table 5 and the receipt honesty lists (single seed 101; JSON backend with dryrun-verified PT parity; x8 non-CONTRACT; Train-A derated positive headroom; negative CondB causal-oracle ceiling; `test_N32` = N64+N100 alias; iot 60x only; legacy/aux excluded; peak RSS > 600 MB soft target; one-shot no re-runs), the evidence bundle is **paper-ready**: all five tables trace to on-disk receipts, locked-test statistics were independently recomputed from the 440 per-slot records, and the immutability / test-set locks are verified.
