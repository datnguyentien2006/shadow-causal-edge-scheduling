# V2.1.2b Wave-2 — Reward Replay, Tobit Entropy Gradient, and Sigma Landscape

**Audit-merged report — bf-qa-audit (read-only), 2026-12-25, workspace `C:\MMT_261`**
Provenance: written by PRIMARY fallback from `bf-qa-audit` verbatim reply (edit:deny, session `ses_d52d9b063ffeefD7plQZz6YPVJ`; verdict PASS on receipt numbers). Primary may write this file from the verbatim reply. All numbers below were read directly from the on-disk Wave-1 JSON receipts.
Post-QA fix note: Wave-2 `bf-qa-code` flagged 1 LOW defect (M2 receipt `trainer_horizon_view.runner_constants_ast.ENT_START/ENT_END = null` because tuple-unpack AST assignments were skipped). Primary patched only the new audit script `v2/tests/audit_v212b_reward_replay.py` (ast.Tuple target support) and re-ran it (exit 0, 184.08 s under host load; first run 27.36 s): all numeric results bit-identical, only the four previously-null ASN constants (ENT_START/ENT_END, LOG_STD_RB/LOG_STD_NODE MIN/MAX) plus wall/RSS timings changed. Updated m2 JSON sha256 `31b51bc8…4daee37` (1,312,241 B), script sha256 `ff285613…931a7b62` (59,056 B).

## 0. Provenance, scope, and lock status

- **Sources (on-disk JSON receipts, SHA-256 verified):**
  - `v2/reports/v212b_m1_math.json` — 10,817 B — `c7545b06...55e6b03721` (M1 primary fallback write from `bf-work-research` reply, session `ses_d52f63697ffezboltvF1lZRynU`, edit:deny; recorded in the JSON `provenance` field).
  - `v2/reports/v212b_m2_replay.json` — 1,312,241 B — `31b51bc8b1082c9cf0cf55a267f5aa6a617d8d85ad0880263c8dac9854daee37` (worker `bf-work-impl-a`; post-QA-fix rerun values identical to first run).
  - `v2/reports/v212b_m3_sigma.json` — 104,308 B — `0af6b3f39ee85c42877f834291d026c85ed3b443e2382548aebd721cd8ef52b0` (worker `bf-work-impl-b`, `status: COMPLETE`, `exit_code: 0`).
  - Context only: `v2/reports/v212_proof_of_life_receipt.json` — 7,133 B — `742350bd...0a9408a0`.
- **Scripts present on disk:** `v2/tests/audit_v212b_reward_replay.py` (59,056 B, sha256 `ff2856135d313e0bc99341f5df85498cc68d1cd7ba9e41114f37475a931a7b62`) and `v2/tests/audit_v212b_sigma_landscape.py` (67,860 B, sha256 `94de80f116683fdfecde77732ca4ba981e00e57b405715e77c594771b0a662dd`).
- **Rule:** every number below was read directly from the JSON receipts (json paths in parentheses); dispatch prose was not trusted. Arithmetic labelled "derived" is simple arithmetic on receipt values.
- **Test-set lock:** only `val_N6` used — Ep1 `data/traces/v35_val_N6_derated/ep000` (meta `split=val_N6`, `locked=false`), Ep2 `data/traces/v35_val_N6_faulty/ep001`. M3 `forbidden_guard_passed=true`, `val_only_paths` lists these two; forbidden token list covers `test_n6/test_n32/test_n64/test_n100/crossnode/ghent/v35_test/v35_crossnode/v35_ghent`. **No `test`, `crossnode`, `ghent_unseen`, or `test_N32` touched.**
- **Real traces only:** M2 `method.no_synthetic`: real CSV traces, `procedural_gen` never imported, no fallback.
- **Premise numbers for V2.1.2 (not in M1/M2/M3):** `v212_proof_of_life_receipt.json` `master_table[1]` ("Ep2 joint A faulty"): RPQ 188.7926 → final 244.3802 at update 60, `d_final` **55.5876**, `mu_final` **0.1112**, `train_rb` 0.1904; KO full 244.3802 / rb_only 244.1498 / node_only 189.1608.

## 1. Executive summary

1. **The reward is mathematically exact; there is no reward shaping to revert.** `r_global_t = -(SLA_v3_t - SLA_v3_{t-1})` telescopes to `-SLA_v3_final` (M1; M2 sum-check abs diff ≤ 7.1e-15; M3 `part2.checks.telescoping_err_max = 2.84e-14`). `REW_SCALE = 1.0`, `GAMMA = 1.0`, `LAMBDA = 0.99`.
2. **The objective the policy actually sees is not the episode return.** Rollouts are `T=128` macros = 640 ticks = **9.77 %** of the 1310-macro episode (12.8 of 131 bins), with a critic bootstrap at step 128, 4×32-step BPTT chunks, 4 epochs, minibatch 4, per-minibatch standardized advantages and PPO clipping. The first 128 macros of both episodes produce a reward sum **bitwise identical across rb policies** (Ep1 `-0.17488763013250513`; Ep2 `-70.11493506903163`).
3. **True REINFORCE at μ=0 says Ep2 must move μ DOWN.** Episode-return estimator: −76.555 ± 28.147 (z −2.72) at σ=0.301; −99.941 ± 33.506 (z −2.98) at σ=0.10. Stepwise estimator: −95.788 ± 37.751 (z −2.54) at σ=0.301; −116.392 ± 55.633 (z −2.09) at σ=0.10. All centered estimators negative on all slices.
4. **Ep1's gradient is not established.** Only the episode-return estimator at σ=0.301 is positive: +11.757 ± 7.574 (z = 1.552, two-sided p ≈ 0.12); the stepwise estimator is −3.909 ± 13.242 (z = −0.30); at σ=0.10 both are negative (−3.344, z −1.74; −6.430, z −1.23).
5. **Tobit entropy is connected and its μ-gradient is positive only at high σ.** dH/dμ = +0.407018 at σ=0.301194 → ascent gradient +6.105e-4/step at ent_coef 0.0015 (+2.035e-4 at 0.0005); at σ=0.10/0.12/0.20/0.35 it is −4.295/−2.966/−0.517/+0.507. It also pushes σ **up** (dH/dσ = +1.993 at actual σ).
6. **σ=0.301 censor-inflates executed rb to +0.112 at μ=0.** Ep2 SLA at μ=0: 210.375 (σ=0.03) → 233.798 (actual σ), +23.423 points purely from clipping at zero; stochastic 8-seed Ep2 = 232.477 ± 2.184 (+43.685 over RPQ). The named "240–255 plateau" is **not** reached (max 235.068 at σ=0.35).
7. **Root-cause ranking for the V2.1.2 Ep2 μ drift: A (truncation/bootstrapped credit, unmeasured at trainer level) > B (entropy +6.105e-4, proven sign but 119.8× smaller than Ep2's stepwise REINFORCE) > C (high-σ plateau — rejected as stated; large level effect, no sign effect).**
8. **Minimal fix (three surgical changes):** (F1) zero the rb-head entropy bonus; (F2) σ_rb init 0.12 (`log_std_rb=-2.1203`) with clamp min −2.5 / max −1.89712; (F3) full-episode MC rollout `T=1312`, `gamma=1.0`, `lambda=1.0`. Ep2's direction is proven to become more negative/down; **Ep1's positive-gradient flip is NOT proven** and is declared an open item.

## 2. M1 — mechanics and the entropy gradient

### 2.1 Reward telescoping
- `r_global_t = -(SLA_v3_t - SLA_v3_{t-1})`, computed in `v2/env/vec_edge_env.py:315-316`; no terminal true-up; a full episode has **1310 macro steps** (6550 ticks / `K_MACRO=5`). The "131" is 131 bins of 10 macros each (`method.slice_unit_note`), not 131 macros.
- Pillars are cumulative running metrics re-evaluated every macro step (`fresh = new_mean/0.5 + p95_new/2 + 25*fresh_rate`, `back = back_mean/30 + p95_back/60 + drain_mean/30`, `plr=150*ratio`, `undel=50*(1-back_deliv)`); each `r_t` can be dominated by denominator growth of cumulative ratios. `r_global` telescopes exactly.

### 2.2 Rollout/horizon geometry (M1 + M2 `trainer_horizon_view`)

| Quantity | Value |
|---|---|
| ticks / episode | 6550 |
| K_MACRO | 5 |
| macro steps / episode | 1310 |
| T_rollout | 128 |
| seq_len (BPTT chunk) | 32 |
| E copies | 4 |
| n_chunks = (T//seq)*E | 16 |
| epochs / minibatch / steps per update | 4 / 4 / 16 |
| gamma / lambda | 1.0 / 0.99 |
| bootstrap | `ro.NEXT_VAL = V(obs_T)` (PopArt-denormed) |
| T=128 coverage | 640 ticks = 9.77 % = 12.8 of 131 bins |
| full-episode rollout used elsewhere | `TT=1312` in `test_ppo_overfit_sanity.py:38` |

`(γλ)^k` decay at k = 20/40/80/120 = 0.8179 / 0.6690 / 0.4475 / 0.2994.

### 2.3 Tobit entropy gradient (M1 + M3 `entropy_term`)

Loss term: `_coef_rb * (pg_rb - ent_coef * ent_rb_mb)` (`line 689`); gradient connected to `m = rb_base + mu_rb` (`rb_base` detached); `ent_coef` 0.0015 → 0.0005 linear.

| σ | dH/dμ at m=0 | ascent μ = ent_coef·dH/dμ (coef 0.0015) | direction |
|---|---|---|---|
| 0.03 | −30.3298 | −4.549e-2 | down |
| 0.07 | −8.1696 | −1.225e-2 | down |
| 0.10 | −4.2953 | −6.443e-3 | down |
| 0.12 | −2.9663 | −4.450e-3 | down |
| 0.20 | −0.5171 | −7.757e-4 | down |
| **0.301194 (actual init)** | **+0.40702** | **+6.105e-4** | **up** |
| 0.35 | +0.50693 | +7.604e-4 | up |

- `dH/dσ = +1.99275` at actual init → +2.989e-3/step pushing **σ up**.
- At coef_end 0.0005: +2.035e-4/step (actual σ) vs −2.148e-3 (σ=0.10).
- M3 `score_formula_verification`: closed-form score vs torch autograd max abs err 1.56e-13; entropy autograd vs finite diff 9.58e-9.
- **Clamp subtlety:** `LOG_STD_RB_MIN, LOG_STD_RB_MAX = -1.80, -0.55` → σ reachable ∈ [0.16530, 0.57695]. Lowering init σ below 0.1653 requires changing the min clamp too.

## 3. M2 — Reward replay per slice

All numbers are `r_global` bin sums (10 macros/bin) or slice-mean `G_t` differences, gamma=1.

### Ep1 (`v35_val_N6_derated/ep000`)

| policy | Q1 | Q2 | Q3 | Q4pre | Terminal | sum = G0 | SLA |
|---|---|---|---|---|---|---|---|
| RPQ (rb=0) | −0.6381 | +0.00548 | +0.00126 | −23.4183 | −1.0258 | −25.0755 | 25.0755 |
| static rb 0.20 | −0.6256 | +0.02428 | +0.00492 | −21.1726 | −1.1165 | −22.8855 | 22.8855 |
| static rb 0.35 | −0.6855 | +0.1110 | +0.00829 | −15.9624 | −1.3255 | −17.8541 | 17.8541 |
| deterministic μ=0.111 | −0.6377 | +0.00798 | +0.00192 | −23.2893 | −1.0305 | −24.9476 | 24.9476 |

**rb0.35 − rb0** ΔG_t: Q1 **+7.210**, Q2 **+7.190**, Q3 **+7.159**, Q4pre **+3.564**, Terminal **−0.300** (flip), **G0 +7.2214**. Δr_sum: Q1 −0.0474, Q2 +0.1055, Q3 +0.0070, Q4pre **+7.4559**, Terminal −0.2997. Benefit concentrated in **Q4pre (bins 100–130)**; early-slice local reward slightly favors rb=0.

### Ep2 (`v35_val_N6_faulty/ep001`)

| policy | Q1 | Q2 | Q3 | Q4pre | Terminal | sum = G0 | SLA |
|---|---|---|---|---|---|---|---|
| RPQ (rb=0) | −98.2064 | −23.4737 | −27.6467 | −38.7347 | −0.7311 | −188.7926 | 188.7926 |
| static rb 0.10 | −87.2669 | −45.5068 | −39.4779 | −59.1804 | −1.3289 | −232.7608 | 232.7608 |
| static rb 0.20 | −79.6134 | −52.0868 | −48.5098 | −65.3090 | −1.2978 | −246.8168 | 246.8168 |
| deterministic μ=0.111 | −87.2669 | −45.5068 | −39.4779 | −58.8103 | −1.5770 | −232.6389 | 232.6389 |

**rb0.20 − rb0** ΔG_t: Q1 **−73.013**, Q2 **−65.516**, Q3 **−36.482**, Q4pre **−16.111**, Terminal **−0.567**, **G0 −58.0242**; no flip (5/5 negative). Δr_sum: Q1 **+18.593** (rb0.20 *better* in Q1), Q2 −28.613, Q3 −20.863, Q4pre −26.574, Terminal −0.567. rb0.20 vs rb0.10: G0 −14.056, 4/5 negative, Terminal tiny flip +0.031 (0.22 %). rb0.10 vs rb0: G0 −43.968, no flip.

### Stochastic step-0 (σ = 0.301194, 8 seeds) and counterfactual

| | Ep1 | Ep2 |
|---|---|---|
| SLA mean ± sd [min, max] | 24.5985 ± 0.4164 [24.0706, 25.1807] | 232.4772 ± 2.1841 [228.3150, 235.3694] |
| fresh / undel mean | 0.2202 / 22.9556 | **205.1788** / 17.8492 |
| vs RPQ | −0.4770 | **+43.6846** |

Terminal-only counterfactual (`r'_131 = -SLA_v3`, other r = 0, γ=1): `G'_t = -SLA_v3` for **all** t, 24/24 trajectories, max abs dev 0.0.

### T=128 window geometry

| trajectory | first-T128 macro sum | share of total r | continuation omitted at 128 |
|---|---|---|---|
| Ep1 rpq | −0.17488763013250513 | 0.70 % | −24.9006 |
| Ep1 static rb 0.20 / 0.35 | −0.17488763013250513 | 0.76 / 0.98 % | −22.7106 / −17.6793 |
| Ep2 rpq | −70.11493506903163 | 37.14 % | −118.6777 |
| Ep2 static rb 0.10 / 0.20 | −70.11493506903163 | 30.12 / 28.41 % | −162.6459 / −176.7019 |

**The first 128 macros are bitwise identical across rb policies.** Ep1 continuation omitted (−17.68 to −24.90) is 100× larger than the first-window sum.

## 4. M3 — Sigma landscape and measured gradients

### 4.1 Sigma sweep (16 seeds × 1310 macros; μ=0; rb = clip(N(0,σ), 0, 0.45))

| σ | Ep1 SLA ± sd | Ep1 rb | Ep2 SLA ± sd | Ep2 rb |
|---|---|---|---|---|
| 0.03 | 25.0791 ± 0.0062 | 0.01197 | 210.3751 ± 0.3186 | 0.01190 |
| 0.07 | 25.0786 ± 0.0225 | 0.02791 | 213.7678 ± 0.3910 | 0.02756 |
| 0.12 | 25.0471 ± 0.0559 | 0.04775 | 218.8944 ± 0.8353 | 0.04814 |
| 0.20 | 24.9464 ± 0.1368 | 0.07855 | 226.0726 ± 1.2909 | 0.07788 |
| 0.35 | 23.8496 ± 0.5338 | 0.12455 | 235.0683 ± 1.5491 | 0.12225 |
| actual 0.301194 | 24.5674 ± 0.5325 | 0.11203 | 233.7984 ± 1.0961 | 0.11242 |

- `ep2_high_sigma_plateau_240_255_reached = false`, `ep2_plateau_verdict = "NO"`: max mean SLA 235.068; actual 233.798.
- **Censor inflation:** at μ=0, σ=0.301, expected executed rb ≈ +0.112 (analytic mean 0.111212).
- 32-seed gradient cells: Ep1 24.5708 (actual) / 25.0757 (0.10); Ep2 233.5661 (actual) / 216.7840 (0.10); mean rb 0.1115/0.0401 (Ep1), 0.1114/0.0398 (Ep2).

### 4.2 REINFORCE gradients at μ=0 (32 seeds, 1310 macros; J=E[−SLA]; positive = ascent pushes μ up)

| Ep | σ | estimator | total dJ/dμ ± SE | z | per-step |
|---|---|---|---|---|---|
| Ep1 | 0.301194 | a: episode-return centered | **+11.757 ± 7.574** | +1.552 | +0.008975 |
| Ep1 | 0.301194 | b: stepwise γ=1 centered | −3.909 ± 13.242 | −0.295 | −0.002984 |
| Ep1 | 0.10 | a | −3.344 ± 1.919 | −1.743 | −0.002553 |
| Ep1 | 0.10 | b | −6.430 ± 5.210 | −1.234 | −0.004908 |
| Ep2 | 0.301194 | a | **−76.555 ± 28.147** | −2.720 | −0.058439 |
| Ep2 | 0.301194 | b | **−95.788 ± 37.751** | −2.537 | −0.073121 |
| Ep2 | 0.10 | a | −99.941 ± 33.506 | −2.983 | −0.076291 |
| Ep2 | 0.10 | b | −116.392 ± 55.633 | −2.092 | −0.088849 |

- Uncentered estimators are noise-dominated and sign-flip (e.g. Ep2 σ=0.10 a +7684 ± 11730, z 0.66). Centered estimators agree on Ep2 negative.
- `sign_hypothesis_check`: Ep2 confirmed all estimators/sigma; Ep1 NOT confirmed (`a` only at actual sigma, z 1.55).
- Invariants: reset parity identical; all 1310 macros; `rb_base_abs_max=0.0`; telescoping ≤ 2.84e-14; `G0_vs_return_err_max=4.26e-13`.
- Runtime/RSS (M3): wall 699.96 s; main RSS 274.6 MB; isolated torch helper RSS 474.9 MB; part1 362.5 s, part2 320.4 s. No "119.5 s" value in the JSON.

## 5. Root-cause ranking

### Axis 1 — Positive μ drift on Ep2 in V2.1.2?

**#1 — A: truncated-rollout / bootstrapped credit-assignment distortion.**
- T=128 = 9.77 % of episode; first-T128 macro sum bitwise identical across rb policies; continuation omitted at 128 up to −176.70 (Ep2 rb0.20) and −24.90 (Ep1 rpq).
- On Ep2, rb0.20 **improves** Q1 local reward mass by **+18.593** while full-episode ΔG0 is **−58.024** — early-slice mass favors the wrong direction.
- Estimator disagreement on Ep1: stepwise −3.909 vs episode-return +11.757 (Q4pre benefit +7.456 outside early windows).
- **Unverified:** actual PPO/GAE/critic/clipping gradient sign during V2.1.2 was not measured.

**#2 — B: Tobit entropy gradient.** Proven positive at σ=0.301: +6.105e-4/step (init), +2.035e-4 (end), and pushes σ up (+2.989e-3/step). But **119.8× smaller** than Ep2 stepwise REINFORCE (−0.0731/step) and 14.7× smaller than Ep1's weak episode-return (+0.0090/step); sign reverses for σ ≤ 0.20. Adam scale-normalization caveat unmeasured.

**#3 — C: high init sigma plateau.** Rejected as stated: 240–255 never reached (max 235.068 at σ=0.35; actual 233.798). Real effect is level, not gradient sign.

### Axis 2 — Realized SLA inflation on Ep2
**#1 — C censor inflation at zero.** At μ=0, σ=0.301 executed mean rb = +0.11242; Ep2 SLA rises 210.375 (σ=0.03) → 233.798 (actual) = **+23.423 points**; stochastic 8-seed = +43.685 over RPQ. So a μ=0 policy already scores 232–234, roughly two-thirds of the "+55.59" gap without any μ learning.
**#2 — A truncation/credit assignment. #3 — B entropy** (indirect via σ up).

## 6. The Ep2 paradox
- True gradient at μ=0 on Ep2 is **negative** under both centered estimators at both σ: −76.55 (z −2.72) / −95.79 (z −2.54) at σ=0.301; −99.94 (z −2.98) / −116.39 (z −2.09) at σ=0.10.
- Yet V2.1.2 Ep2 final: `mu_final=0.1112`, `train_rb=0.1904`, SLA 244.3802 (+55.5876 over RPQ).
- At σ=0.301, μ=0 executed mean rb = +0.112; M2 deterministic μ=0.111 replay gives Ep2 232.639 (+43.846 over RPQ), not 244.380 — the trained run's extra level includes trained σ/exploration (train rb 0.1904) and node head (KO rb-only 244.150, node-only 189.161).

Ranked explanations:
1. **Truncated bootstrapped credit (A), amplified by PPO machinery — leading hypothesis, trainer sign unverified.** Ep2 Q1 favors higher rb (+18.593) while episode is −58.024; T=128 windows with imperfect critic bootstrap; per-minibatch advantage standardization, PPO clipping (4 epochs), shared A_global, grad clipping do not preserve raw-gradient sign algebra. Actual per-update pg_rb sign/critic error not logged → hypothesis, not demonstrated fact.
2. **Entropy μ-bias (B)** — proven sign, small magnitude (119.8× smaller than Ep2 REINFORCE), Adam caveat; also pushes σ up (positive feedback loop; σ trajectory unmeasured).
3. **High-σ censor inflation (C)** — explains level (most of +55.59), not sign.
4. **Ep1 stall** — at σ=0.301 episode-return +11.76 (z 1.55, n.s.) vs stepwise −3.91 (z −0.30); direction unresolvable at μ=0, so μ stays near 0 while deterministic rb=0.35 optimum is 17.854.

Explicitly cannot be proven from receipts: trainer PPO/GAE gradient sign during V2.1.2; σ trajectory; Adam amplification of entropy term; critic error at step 128; relative contributions of minibatch norm/clipping/shared A_global; whether Ep1 has positive gradient at σ>0.301.

## 7. Minimal V2.1.3 fix — exact recipe (3 surgical changes)

**Do NOT alter the reward.** `r_global` is exact, `REW_SCALE=1.0`, `γ=1.0`.

### F1 — Zero the rb-head entropy bonus
`v2/train/train_recurrent_ppo.py` line 689 use `0.0 * ent_rb_mb` in the rb term (or CLI `--ent-rb 0.0`); keep node entropy unchanged. Backed by: +6.105e-4/step positive drift at actual init σ; dH/dσ=+1.993 pushing σ up.

### F2 — Lower σ_rb init to 0.12 and align clamp bounds
`PPONet` default `log_std_rb=-2.1203` (σ=0.12) and CLI `--log-std-rb -2.1203`; change `LOG_STD_RB_MIN, LOG_STD_RB_MAX` (line 69) from `-1.80, -0.55` to **`-2.5, -1.89712`** → σ ∈ [0.082085, 0.150000].
Evidence (M3 sweep): Ep2 SLA 233.798→218.894 (−14.904); Ep2 mean rb 0.11242→0.04814; Ep1 SLA 24.567→25.047 (+0.480, closer to RPQ); dH/dμ at 0.12 = −2.96633; 32-seed σ=0.10: Ep2 SLA 216.784, gradients a −99.941 (z −2.98), b −116.392 (z −2.09); Ep1 a −3.344 (z −1.74), b −6.430 (z −1.23).
Trade-off stated: lowering σ reduces Ep1 exploration breadth (σ=0.35 Ep1 SLA 23.850); Ep1 gradient n.s. at both σ; F2 buys Ep2 and Ep1 level (+0.48 toward RPQ) at cost of unproven exploration route to μ≈0.35.

### F3 — Full-episode Monte-Carlo rollout
`--T 1312` (matches `TT=1312`), `--gae-lambda 1.0`, `--gamma 1.0`, `--seq-len 32`, `E=4`, n_chunks=164, `MB=4`, `EPOCHS=4` (164 optimizer steps/update).
Evidence: T=128 covers 9.77%; first-T128 macro sum identical across rb policies; continuation omitted at 128 Ep1 −24.90/−17.68, Ep2 −118.68/−176.70; Ep1 benefit in Q4pre (+7.456 of +7.221); Ep2 Q1 local sign (+18.593) opposes episode (−58.024). With γ=1, λ=1, GAE telescopes to G_t = −SLA for every t (24/24 exact, dev 0.0) so advantage = true return-to-go − V.
Cost unverified: 10.25× rollout length and chunks/steps per update.

### What this does and does not achieve

| | Ep2 | Ep1 |
|---|---|---|
| Proven gradient direction at μ=0 | **negative (down)** all centered estimators; F2 strengthens (z −2.98 at σ=0.10); F1 removes only positive term | **not established**: a +11.757 (z 1.55) only at σ=0.301; stepwise −3.909; both negative at σ=0.10 |
| Level counterfactual at μ=0 | 233.8 → **218.9** (F2, 16 seeds); 216.8 at σ=0.10 (32 seeds) | 24.57 → **25.05** (F2); deterministic rb=0.35 optimum 17.854 unreachable by measured gradient |
| Expected V2.1.3 update | μ ↓, executed rb ↓ | unknown / near zero; F3 aligns estimator with the only weakly positive estimate |

**Ep1 positive-gradient flip is NOT proven.** Open item: ≥64-seed gradient probes at new σ and with F3 estimator. If Ep1 stays near μ≈0 (SLA ≈25.05, RPQ-level), not a regression vs RPQ but leaves 17.854 headroom unrealized.

Diagnostic checklist after V2.1.3: log per update mean μ_rb, σ_rb and clamp state, executed mean rb, frac rb=0, pg_rb scalar and rb grad norm before clipping, clipfrac_rb, KL_rb, entropy term, critic EV, terminal-vs-bootstrap value ratio.

## 8. Files
- `v2/reports/v212b_m1_math.json`, `v2/reports/v212b_m2_replay.json`, `v2/reports/v212b_m3_sigma.json`
- `v2/tests/audit_v212b_reward_replay.py`, `v2/tests/audit_v212b_sigma_landscape.py`
- `v2/reports/v212b_reward_replay_receipt.json` (merged receipt)
- `v2/reports/v212_proof_of_life_receipt.json` (V2.1.2 premise)

## 9. Honesty lists

**Verified (receipt-backed):** r_global telescopes exactly; 1310 macros; T=128 config + real NEXT_VAL bootstrap; Tobit entropy dH/dμ values (+0.407 at actual, −4.295 at 0.10, −2.966 at 0.12, −0.517 at 0.20, +0.507 at 0.35) and dH/dσ=+1.993; M2 per-slice r sums/ΔG_t/ΔG0/stochastic 8-seed/terminal counterfactual/T128 window sums; M3 sigma sweep and plateau verdict NO; 32-seed centered gradients and SE/z; score vs autograd 1.56e-13; val-only lock; source lines spot-checked.

**Unverified / pending:** actual PPO/GAE/critic/clipped-surrogate gradient sign during V2.1.2; σ trajectory during training; Adam amplification; gradients at σ=0.20/0.35; runtime/RSS cost of T=1312; "119.5 s / contended" (absent from JSON; first run 27.36 s uncontended, post-QA rerun 184.08 s contended).

**Not done / blocked:** no training/build/test run by auditor; V2.1.3 not implemented. Primary fallback wrote this report + receipt (bf-qa-audit edit:deny).

## 10. Dispatch-prose corrections (auditor)
1. "119.5 s / contended" absent from JSON (JSON has 699.96 s; helper 9.92/11.75 s; parts 362.5/320.4 s).
2. "+0.111 (+55.59)": from `v212_proof_of_life_receipt.json master_table[1]` (mu_final 0.1112, d_final 55.5876); deterministic M2 replay at μ=0.111 gives Ep2 232.639 (+43.846), not +55.59.
3. "σ 0.10 → Ep2 216.8 vs 233.8": 216.784 is 32-seed at 0.10; like-for-like 32-seed actual = 233.566 (Δ −16.782); 16-seed sweep has no 0.10 row.
4. "Ep1 positive +0.009/step (z 1.55)": only estimator (a) at actual σ; stepwise is −0.002984 (z −0.295); Ep1 positive gradient not established.
5. "Counterfactual flips Ep1 and Ep2 to right sign": only Ep2 proven; Ep1 not proven.
