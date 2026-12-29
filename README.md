# Shadow-Causal Edge Scheduling V2

**Safe Two-Timescale Residual Reinforcement Learning, Causal Identifiability Limits, and Sub-Microsecond Pure-Java Deployment**

**Author:** datnguyentien2006 · Independent Researcher, Ho Chi Minh City, Vietnam
**Sealed artifact:** branch `v2-adapter-ai` · commit `71f8484` (`71f848495b888662249ee1f68dda9c9e132b46a2`) · annotated tag `v2-paper-lock-2026`

![release v2-paper-lock-2026](https://img.shields.io/badge/release-v2--paper--lock--2026-0072B2)
![commit 71f8484](https://img.shields.io/badge/commit-71f8484-informational)
![actor 6,023 params](https://img.shields.io/badge/actor-6%2C023%20params-009E73)
![JSON export 164 KB](https://img.shields.io/badge/export-164%20KB%20JSON-E69F00)
![Java parity 3.33e-16](https://img.shields.io/badge/Java%20parity-3.33e--16-CC79A7)
![amortized JVM 0.18–1.71 µs](https://img.shields.io/badge/amortized%20JVM-0.18--1.71%20%C2%B5s-56B4E9)
![440-slot one-shot locked test](https://img.shields.io/badge/locked%20test-440--slot%20one--shot-D55E00)
[![Live Interactive Demo](https://img.shields.io/badge/Live%20Interactive%20Demo-009E73?logo=githubpages&logoColor=white)](https://datnguyentien2006.github.io/shadow-causal-edge-scheduling/)

`6,023 params` · `164 KB JSON` · `3.33e-16 Java Parity` · `0.18–1.71 µs Amortized JVM` · `440-Slot One-Shot Locked Test` · `tag v2-paper-lock-2026` · `commit 71f8484`

**One-paragraph result.** ShadowNet-V2.2c layers a 6,023-parameter permutation-invariant recurrent residual actor over a zero-parameter analytic Rule-Proactive-Queue (RPQ) base and holds its reservations for 64 ticks at a time. On a **one-shot 440-slot locked test** (220 episodes × 2 conditions, 5 unseen splits, 6 frozen policies), `V2.2c-u40-cm64` attains **SLA_v3 36.3388** vs RPQ **36.4398** (`Δ = -0.1009`, `p = 2.70e-08`) and Fixed-C2 **37.8201** (`Δ = -1.4813`, `p = 1.20e-12`), with clear wins on crossnode (`-0.2897`) and Large-N `N = 64/100` (`-0.1663`), zero Cond-B blow-up, and an **honest loss** on `ghent_unseen` versus Fixed-C2 (`+2.9916`) that is reported in full. Validation closes **98.91%** of the prior generalization gap; the frozen 164 KB JSON actor is reproduced by a zero-dependency pure-Java port to **3.33e-16** parity at **0.0113–0.1095 ms** per call (`N = 6–100`) and **0.177–1.711 µs** amortized per 64-tick hold.

## Live Interactive Demo
Live demo: [https://datnguyentien2006.github.io/shadow-causal-edge-scheduling/](https://datnguyentien2006.github.io/shadow-causal-edge-scheduling/) — runs the real frozen **6,023-param `ShadowNet-V2.2c`** weights (`v22c_pilot_best.json`, `164 KB`, IEEE-754 `float64`) in your browser with **`3.33e-16`** TypeScript↔NumPy parity (`650,576` scalars) and **`1.11e-16`** live replay parity (`71` decision frames) — zero backend, zero fake rules.
- **Exact Paper Replay:** 4 Val-160 / Fixed Module D bundles, 0 locked-test access.
- **60-FPS Interactive iFogSim2 Sandbox + Dual-Policy Shadow Race** (`0.117 ms/tick` at `N=64`).
- **60-Second 4-Step Guided Tour** to the paper, replay, and sandbox.
- **EN/VI bilingual toggle.** Developer & reproducibility guide: [`web_demo/README.md`](web_demo/README.md).

## Release & Paper Links

| Artifact | Link | Integrity |
|---|---|---|
| Compiled manuscript (PDF) | [`paper_v2/shadow_causal_edge_scheduling_v2.pdf`](paper_v2/shadow_causal_edge_scheduling_v2.pdf) | IEEEtran, Tectonic 0.17.0 |
| Full Markdown manuscript | [`paper_v2/PAPER_V2_FULL.md`](paper_v2/PAPER_V2_FULL.md) | 91,010 B |
| Paper directory guide | [`paper_v2/README.md`](paper_v2/README.md) | compile + figure map |
| Vector figures gallery | [`paper_v2/figures/`](paper_v2/figures/) | 5 figures × SVG + PDF + manifest |
| Frozen evidence bundle | [`docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md`](docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md) | SHA-256 `51c75982a96c50eddad5923aa34227671c6783148754b4fc47a5bf00a2a57d3b` |
| Figure manifest | [`paper_v2/figures/figures_manifest.json`](paper_v2/figures/figures_manifest.json) | 10 figure files, 12 pinned source receipts, `defects: []` |
| Locked-test receipt | [`v2/reports/v2_final_locked_test_receipt.json`](v2/reports/v2_final_locked_test_receipt.json) | SHA-256 `9d45c75c59d550c0eb031a3644a103d3d2b1682d456df4a45434754f24460bdd` |
| Pure-Java parity receipt | [`v2/reports/v2_java_bridge_parity_receipt.json`](v2/reports/v2_java_bridge_parity_receipt.json) | SHA-256 `fe0295a961ae1c8865ef1c627777659a2eb9c31d727a86906300375a6c5efac5` |

## Visual Architecture Overview

![Shadow-Causal V2 Architecture](paper_v2/figures/fig1_architecture_two_timescale.svg)

*Figure 1 — ShadowNet-V2 two-timescale safe-residual architecture (`G_DIM = 18`, local `10`, `z_ctx = 12`, `GRU(32)`, `NodeMLP(24)`, `6,023` parameters, `M_rb = M_node = 64`) and zero-dependency pure-Java deployment (`3.33e-16` max abs parity; `0.177–1.711 µs` amortized per 64-tick hold). Vector PDF/SVG: [`fig1_architecture_two_timescale.pdf`](paper_v2/figures/fig1_architecture_two_timescale.pdf) · [`fig1_architecture_two_timescale.svg`](paper_v2/figures/fig1_architecture_two_timescale.svg).*

## What Makes ShadowNet-V2.2c Distinctive — 6 Crisp Technical Highlights

### 1. Ultra-compact permutation-invariant actor (`6,023` params, `164 KB` JSON)

- **6,023 actor parameters total** = GRU `4,992` + reservation head `head_rb` `33` + context head `head_ctx` `396` + shared permutation-invariant `node_mlp` `602`; exported as a **164,059-byte (164 KB) JSON** checkpoint (`v2/checkpoints/v22c_pilot_best.json`, SHA-256 `55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a`) with identical Python and Java parameter counts.
- Architecture: strictly causal observer (`18` global features + `10` per-node local features, `12`-dim context) → `GRU(32)` + shared `NodeMLP(24)` → residual heads (`mu_rb`, `delta_n`, `delta_b`) → two-timescale sample-and-hold (`M_rb = 64`, `M_node = 64`) → safe trust-region projection.
- Trained only on `N = 6`/`32` strata; **zero-shot extrapolation** to Large-N locked splits (`N = 64` and `N = 100`, grouped as the `test_N32` alias, 160 slots): `Δ SLA_v3 = -0.1663` vs RPQ (`p_Holm = 8.08e-07`; raw `1.62e-07`) and `-2.7385` vs Fixed-C2 (`p_Holm = 5.90e-12`; raw `1.18e-12`), with `W/T/L = 116/0/44` vs RPQ.

### 2. Safe Trust-Region Residual projection: `98.91%` validation gap closure, zero Cond-B blow-up

- Executed reservation bounds from the receipt policy contract: for **`b_cap = 0`**: `rb_eff ∈ [0, 0.45]`; for **`b_cap > 0`**: `rb_eff ∈ [0.65·rb_base, min(0.45, rb_base + 0.10)]`. The learned residual is clipped inside the safe region instead of collapsing the reservation to zero on finite buffers, so `rb_eff` always lies in `[0, 0.45]` and on finite-buffer nodes satisfies `rb_eff ≥ 0.65·rb_base`.
- **Validation generalization-gap closure: `98.91%`** on Full-Val 160 when moving from the physics-flipped V2.2b-u60 collapse (`+6.5041` pts vs RPQ) to V2.2c Safe-Residual u40 (`+0.0710` pts; overall SLA_v3 `44.4652` vs RPQ `44.3943`), computed as `(6.504145293695 - 0.070966504) / 6.504145293695`.
- **Zero Condition-B blow-up on the locked test** across all `220` Cond-B slots: V2.2c cm64 `40.3198` vs Fixed-C2 `40.7115` (`Δ = -0.3917`) and RPQ `40.4476` (`Δ = -0.1278`, weighted mean over the five Cond-B splits). Worst split regression vs RPQ is only `+0.2326` pts (`test`) and vs Fixed-C2 `+0.000009` pts (`iot`), versus the Val V2.2b-u60 Cond-B collapse of `+12.88` pts.
- **Node-age fairness preserved on Cond-B**: weighted-overall Cond-B `worst_final` `-2.46%`, `mean_age` `-2.89%` vs RPQ; no split shows an age blow-up.

### 3. Two-Timescale Coherent-MC GRPO + Tobit censored-Gaussian policy

- Training uses `192` episodes × **`6,550`-tick credit-assignment horizon** (real-trace fraction `1.0`, `67` allowlisted nominal traces, seed namespace `22400000–22400723`), grouped Monte-Carlo GRPO-style relative advantages with a PPO-clipped surrogate, a **Tobit censored-Gaussian policy** at the `rb = 0` boundary, and cadence-matched trust-region training.
- **PPO identity checks exact at zero step**: reservation head max log-probability discrepancy `0.0`, zero-step KL `0.0`, zero-step clip fraction `0.0`; factored reconstruction `max_lp_rb_diff = 0.0`, `max_lp_node_diff = 0.0`; trust-region bounds match the formula to `0.0`, executed reservation always within bounds, `b_cap = 0` environments span the full `[0, 0.45]` range; max value discrepancy `8.94e-08`.
- **The `64/64` hold is part of the gain**: on the locked test, `M = 64/64` beats every-step `M = 1` by **`0.184741` pts overall** (`36.338826` vs `36.523567`; `0.1848` from 4-decimal table values) and by **`0.302049` pts on Large-N `N = 64/100`** (`42.576610` vs `42.878659`); every-step `m1` is `+0.0838` pts worse than RPQ overall (`p = 0.344`, not significant).
- **V2.1.4b site-specific Coherent-MC breakthrough** (12 updates, seed 101): `Ep1` final `16.7920` beats its best static grid `rb0.45` oracle `17.0138` by `-0.2218` pts (and RPQ `25.0755` by `-8.2835`); `Ep4` final `167.5846` vs RPQ `180.0041` = **`-12.4195` pts**, with worst-node-age **`-45.54%`** (`71.2854` vs `130.8909`) and mean node age `-81.54%` (`4.3859` vs `23.7639`); frozen-rb-head `Ep4_nodeonly` still gains **`-1.7645` pts** (`178.2396`) with **exactly `0.0` worst-age loss**.

### 4. First-principles physics scaling and causal identifiability audit

- **RPQ is a zero-parameter analytic rule baseline** (`RuleProactiveQueue`: occupancy-triggered reservation with `delta_n = delta_b = 0`, cadence-independent). It is the reference against which every learned residual is measured; Fixed-C2 is the constant V1 policy (`rb = 0.20`, `beta_occ = 0`, `beta_age = 0.75`).
- **Out-of-fold causal oracle asymmetry** on Full-Val 160: the pre-specified causal classifier captures **`+2.0240` pts on Cond A** but **`-0.7426` pts on Cond B** (negative = selects worse than RPQ; `-88.68%` of Cond-B headroom), bounding what causal telemetry can identify; overall capture is `+0.6407` pts (`38.47%` of static headroom).
- **Identifiability probes**: condition identification reaches **AUC `1.000`** with top feature **`g10`** (`V1_single_tick` logistic), and reservation-direction tasks (`y_need_higher_rb`, `y_need_lower_rb`) span **AUC `0.9062–0.9627`** across probe variants.
- **Honest scope of AI value**: the learned residual adds significant value on `crossnode` (`-0.2897` vs RPQ) and Large-N (`-0.1663`), is statistically indistinguishable on `test` (`+0.1170` worse, `p_raw = 0.375`, `p_Holm = 1.0`) and `iot_sensor_test` (`+5e-06`, `p_raw = 0.735`, `p_Holm = 1.0`), and loses on `ghent_unseen` vs Fixed-C2 (`+2.9916`). The pre-registered decision rule therefore records a **PIVOT to paper lock** (`0 of 4` GO criteria met overall; only the N32 criterion met), and **no V2.2d is proposed**.

### 5. Zero-dependency Pure-Java deployment (`v2/java_bridge/`)

- **JDK `21.0.12.1`** (Temurin `21.0.12.1+1-LTS`), **0 external JARs**, 5 zero-dependency Java sources (`ShadowNetV2Inference`, `RuleProactiveQueue`, `MiniJsonParser`, `VerifyJavaParity`, `IFogSim2ShadowNetAdapter`); loads the frozen **164 KB JSON** checkpoint directly and validates every tensor shape and the `6,023` parameter count.
- **Cross-language parity**: max abs diff **`3.33e-16`** (`3.3306690738754696e-16`) over **`497,120` scalar values**, across **16 scenarios × 130 ticks** (`N ∈ {6, 32, 64, 100}` × `Cond A/B` × cadences `M64`/`M1`; 8 trajectories, seed 2026); all 10 output fields `< 1e-6` (max `3.33e-16`).
- **Step-0 zero-head RPQ actions exact `0.0`** across 8 cases (`1,096` scalar values checked; `h_next` max `1.67e-16`).
- **Warmed-JVM per-call latency** (single-threaded `System.nanoTime()`, 5,000 warmup + 20,000 timed calls): mean **`0.0113–0.1095 ms`** for `N = 6–100`; `p99 = 0.2666 ms` at `N = 100`; amortized per 64-tick hold **`0.177–1.711 µs`** (`0.18–1.71 µs` rounded to 2 decimals). Purely host-side pure-NumPy reference mean is `0.0494 ms` (`N = 6`) / `0.0449 ms` (`N = 32`).
- `IFogSim2ShadowNetAdapter.java` is a standalone iFogSim2 integration seam that maps causal edge telemetry to observations and `(rb_eff, delta_n, delta_b)` to per-edge grants; it makes **no edits to `sim/`**, preserving the V1 freeze seal. End-to-end execution inside the frozen V1 `BackfillSim` is intentionally deferred.

### 6. Audit-grade reproducibility and one-shot sealing

- **V1 freeze intact**: `11/11` V1 model SHA-256 hashes match `v2/v1_freeze_guard.json` (Gate 1 `PASS`, `n_models = 11`, `mismatches = []`).
- **V1 physics parity**: Gate 2 max abs diff **`7.105427357601002e-15`** over `18` episodes (target `< 1e-6`; PASS). Gate 5 model/JSON parity `1.5893328164651166e-07` over 100 sequences (PASS). Gate 7 zero test leakage: `67` train allowlist episodes, `leaked_paths = []`, `forbidden_string_hits = []` (PASS).
- **Pre/post-unlock immutability**: raw `git diff` is **`914,053` bytes**, SHA-256 `ae7a1482b3d4add42d2097a3f7ac5db95aaa7954db6912cee6d0d77dbb76a4e2`, byte-identical before unlock and at audit end; 19/19 manifest-pinned files match.
- **Checkpoint hashes**: `.pt` `b799af3749d994c3664c27a6786f8c3939be211ea98d0474001a6eb680e472ed` (`100,866` B); `.json` `55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a` (`164,059` B).
- **One-shot locked-test statistics**: `440` dual-condition slots (`220` episodes × 2 conditions) over 5 primary splits and 6 frozen policies (`2,640` policy-slot records, 0 NaN); pillar-sum identity max abs error `5.684341886080802e-14`; 95% paired episode-cluster bootstrap CIs (`B = 2000`, seed `2026`), two-sided paired Wilcoxon tests, and Holm–Bonferroni correction within `m = 5` split families (`21` families = 7 pairs × 3 scope types). The locked test was not unlocked early and was not re-run.

## Locked-Test Headline Results (One-Shot, 440 Slots)

**Metric:** `SLA_v3 = fresh + back + plr_off + plr_on + undel` (lower is better). **Convention:** `Δ = policy - reference`; negative means the policy is better. `V2.2c M=64/64` is `V2.2c-u40-cm64` (best checkpoint, `best == best_trained` at update 40); `V2.2c M=1` is the every-step `V2.2c-u40-m1` cadence ablation. `W/T/L` counts slots where the cm64 policy is better / tied / worse than RPQ (tie tolerance `1e-6`). `p_raw` is the two-sided paired Wilcoxon p-value; `p_Holm` is Holm-adjusted within the 5-split family (overall 440 is outside the family: `p_Holm = n/a`, raw p reported). CIs are 95% paired episode-cluster bootstrap intervals for `cm64 - RPQ`.

| Split (slots) | Fixed-C2 | RPQ | V2.2c M=64/64 | V2.2c M=1 | Δ cm64 vs Fixed | Δ cm64 vs RPQ [95% CI] | p_raw / p_Holm (vs RPQ) | W/T/L vs RPQ |
|---|---:|---:|---:|---:|---:|---|---|---|
| test (80) | 30.1103 | 29.0908 | 29.2078 | 29.3719 | -0.9025 | +0.1170 [+0.0072, +0.2349] | 0.3749 / 1.0 | 36/8/36 |
| crossnode (80) | 64.9376 | 60.4682 | 60.1786 | 60.3035 | -4.7590 | -0.2897 [-0.4001, -0.1750] | 7.64e-06 / 3.06e-05 | 55/0/25 |
| ghent_unseen (80) | 22.1745 | 25.2160 | 25.1661 | 25.2890 | +2.9916 | -0.0499 [-0.1034, -0.0054] | 0.9656 / 1.0 | 31/11/38 |
| iot_sensor_test (40) | 0.3157 | 0.3157 | 0.3157 | 0.3157 | +5e-06 | +5e-06 [-2.95e-07, +1.39e-05]‡ | 0.7353 / 1.0 | 3/34/3 |
| Large-N N=64/100 (`test_N32`, 160) | 45.3152 | 42.7429 | 42.5766 | 42.8787 | -2.7385 | -0.1663 [-0.2578, -0.0639] | 1.62e-07 / 8.08e-07 | 116/0/44 |
| **Overall 440** | **37.8201** | **36.4398** | **36.3388** | **36.5236** | **-1.4813** | **-0.1009 [-0.1511, -0.0511]** | **2.70e-08 / n/a** | **241/53/146** |

**Table notes (all values from [`v2/reports/v2_final_locked_test_receipt.json`](v2/reports/v2_final_locked_test_receipt.json)):**

- **Overall 440 vs Fixed-C2:** `Δ = -1.4813`, 95% CI `[-2.6185, -0.4483]`, `p_raw = 1.20e-12` (`p_Holm = n/a`). Overall vs RPQ: `Δ = -0.1009`, 95% CI `[-0.1511, -0.0511]`, `p_raw = 2.70e-08`.
- **Δ vs Fixed-C2 by split** (pair 1): test `-0.9025` (`p_raw = 2.93e-04`, `p_Holm = 1.17e-03`); crossnode `-4.7590` (`p_raw = 8.88e-04`, `p_Holm = 2.66e-03`); ghent_unseen `+2.9916` (`p_raw = 1.42e-03`, `p_Holm = 2.85e-03`, a significant loss); iot_sensor_test `+5e-06` (`p_raw = 0.7353`, `p_Holm = 0.7353`; 6-dp scope means 0.315750 vs 0.315745; evidence table displays `+0.0000`); Large-N `-2.7385` (`p_raw = 1.18e-12`, `p_Holm = 5.90e-12`).
- **Every-step `m1` is not better:** overall `36.5236` is `-1.2966` better than Fixed-C2 (`p_raw = 7.88e-05`) but **`+0.0838` worse than RPQ** (`p_raw = 0.344`, `p_Holm = n/a`; overall 95% CI on `m1 - RPQ` `[+0.0090, +0.1636]`), and `+0.184741` worse than cm64.
- **‡ iot CI rounding:** Frozen evidence bundle Table 1A reports `[-2.95e-07, +1.39e-05]`; the locked receipt's 6-decimal comparison record stores `b - a` CI `[-1.4e-05, 0.0]` for `cm64 vs Fixed-C2` / `cm64 vs RPQ`, i.e. policy-minus-reference `[0.0, +1.4e-05]`, with scope means `0.315750` vs `0.315745` (`+5e-06`). Both are shown rather than silently mixing precisions.
- **Ties and bootstrap:** paired episode-cluster bootstrap resamples `trace_id = suite/ep` clusters (`B = 2000`, seed `2026`, 2.5/97.5 percentiles); `p_raw` from `scipy.stats.wilcoxon(diffs, zero_method='wilcox', alternative='two-sided')`.

![Locked Test Forest Plot](paper_v2/figures/fig3_locked_test_forest_plot.svg)

*Figure 3 — One-shot locked-test forest plot: (a) `V2.2c-u40-cm64` vs V1 Fixed-C2; (b) `V2.2c-u40-cm64` vs RPQ and every-step `m1` vs RPQ, with 95% paired cluster-bootstrap CIs and Holm significance markers (`*** p_Holm < 0.001`, `** < 0.01`, `* < 0.05`, `ns`). Vector: [`fig3_locked_test_forest_plot.pdf`](paper_v2/figures/fig3_locked_test_forest_plot.pdf) · [`fig3_locked_test_forest_plot.svg`](paper_v2/figures/fig3_locked_test_forest_plot.svg).*

## Generalization, Identifiability, Knockout & Cond-B Safety

![Generalization Arc and Causal Identifiability](paper_v2/figures/fig2_generalization_arc_and_identifiability.svg)

*Figure 2 — (a) Full-Val 160 generalization arc across policies, showing `98.91%` gap closure from V2.2b-u60 to V2.2c-u40 and `-0.1073` Large-N gain vs RPQ; (b) causal identifiability asymmetry (`Cond A +2.0240` vs `Cond B -0.7426` captured pts; condition AUC `1.000`, direction AUC `0.9062–0.9627`) and V2.1.4b site-specific breakthrough (`Ep1` final `16.792` vs static grid `17.014`; `Ep4` `-12.42` pts, worst-age `-45.54%`). Vector: [`fig2_generalization_arc_and_identifiability.pdf`](paper_v2/figures/fig2_generalization_arc_and_identifiability.pdf) · [`fig2_generalization_arc_and_identifiability.svg`](paper_v2/figures/fig2_generalization_arc_and_identifiability.svg).*

- **Validation arc (Full-Val 160):** Fixed-C2 `48.1242` (+3.7299 vs RPQ), RPQ `44.3943`, V2.2 misaligned u20 `45.8108` (+1.4165), V2.2b physics-flipped u30 `45.5950` (+1.2007), V2.2b u60 `50.8984` (+6.5041), V2.2c Safe-Residual u40 `44.4652` (+0.0710; `98.91%` gap closure), OOF Causal Oracle `43.7536` (-0.6407), Static Oracle `42.7290` (-1.6653). V2.2c u40 Large-N gain `-0.1073` pts (`44.6242` vs RPQ `44.7315`), N6 delta `+0.2492` pts; fixed Module D probe mean delta `+0.3294` (`N24 +0.5226`), an honest cost.
- **Conditional identifiability:** OOF causal oracle captures `+2.0240` pts on Cond A (`81.18%` of Cond-A static headroom) but `-0.7426` pts on Cond B (`-88.68%`), overall `+0.6407` pts (`38.47%`); `g10` (log buffer-cap indicator) is the top condition feature with AUC `1.000`; best-of-24 probe is optimistic and reported only as diagnostic.
- **Knockout attribution:** overall `full 36.3388` vs `rb_only 36.4210` (`+0.0821` worse, `p_raw = 3.07e-07`) vs `node_only 36.3392` (`+0.0004`, `p_raw = 0.00537`, 252/440 ties — practically indistinguishable); attribution is split-dependent: `crossnode` both heads contribute (`rb_only +0.0991`, `node_only +0.1899` when removed; additive synergy `-0.1906 + (-0.0997) = -0.2903 ≈ full -0.2897` vs RPQ), while on Large-N the node head carries the gain (`node_only -0.2171` pts vs RPQ, `full -0.1663`, `rb_only +0.0054` vs RPQ; removing node head via `rb_only` hurts `+0.1717`).
- **Cond-B safety and node-age fairness:** Cond-B 220-slot weighted overall cm64 `40.3198` vs Fixed-C2 `40.7115` (`-0.3917`) and RPQ `40.4476` (`-0.1278`); per-split Cond-B Δ vs RPQ: test `+0.2326`, crossnode `-0.3952`, ghent_unseen `+0.0188`, iot_sensor_test `+9e-06`, Large-N `-0.2795`; no blow-up. Pooled-440 fairness vs RPQ: worst-age-max `313.51` vs `312.60` (`+0.29%`), worst-final mean `9.7514` vs `9.8823` (`-1.32%`), mean age `2.7760` vs `2.7931` (`-0.61%`); Cond-B worst-final `-2.46%`, mean age `-2.89%`.

![Knockout Attribution and Cond-B Safety](paper_v2/figures/fig4_knockout_and_condB_safety.svg)

*Figure 4 — (a) Component knockout attribution on crossnode, Large-N `test_N32`, and Overall 440; (b) unseen Cond-B SLA safety and Cond-B node-age fairness vs RPQ across all five splits and weighted overall (`n = 220`). Vector: [`fig4_knockout_and_condB_safety.pdf`](paper_v2/figures/fig4_knockout_and_condB_safety.pdf) · [`fig4_knockout_and_condB_safety.svg`](paper_v2/figures/fig4_knockout_and_condB_safety.svg).*

## Pure-Java Deployment & JVM Latency

![JVM Latency Scaling and Parity](paper_v2/figures/fig5_jvm_latency_scaling_and_parity.svg)

*Figure 5 — (a) Warmed-JVM per-call latency scaling across `N ∈ {6, 32, 64, 100}` (mean, p50, p95, p99; plus pure-NumPy `B = 1` mean reference points at `N = 6` `0.0494 ms` and `N = 32` `0.0449 ms`), with the `0.50 ms` real-time budget reference and `p99 = 0.2666 ms at N = 100`; (b) amortized 64-tick overhead `0.177–1.711 µs` and cross-language parity badge (`max |diff| = 3.33e-16` over `497,120` scalars; step-0 actions exact `0.0`). Vector: [`fig5_jvm_latency_scaling_and_parity.pdf`](paper_v2/figures/fig5_jvm_latency_scaling_and_parity.pdf) · [`fig5_jvm_latency_scaling_and_parity.svg`](paper_v2/figures/fig5_jvm_latency_scaling_and_parity.svg).*

- **Bridge sources:** `v2/java_bridge/ShadowNetV2Inference.java`, `RuleProactiveQueue.java`, `MiniJsonParser.java`, `VerifyJavaParity.java`, `IFogSim2ShadowNetAdapter.java`; toolchain `tools/jdk-21.0.12.1+1` (`javac 21.0.12.1`, Temurin `21.0.12.1+1-LTS`); compile `rc = 0`, `0` warnings under `-Xlint:all`; 0 external JARs.
- **Benchmark scope:** single-threaded warmed-JVM actor-step microbenchmark (`System.nanoTime()` around `ShadowNetV2Inference.step`; deterministic analytic probe vectors; 5,000 warmup + 20,000 timed calls per N). It is an actor-step measure, **not** an end-to-end simulator rollout, and is reported alongside the pure-NumPy `B = 1` reference (`0.0494 ms` at `N = 6`, `0.0449 ms` at `N = 32`; fresh torch-free load path).

## Quick-Start Verification Commands (PowerShell)

Run from the repository root `C:\MMT_261` with `PYTHONDONTWRITEBYTECODE=1`.

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'

# 1) Python parity driver: rebuilds deterministic synthetic fixtures (seed 2026, 16 scenarios x 130 ticks),
#    compiles/runs the pure-Java verifier, and refreshes the parity receipt.
#    Caveat: the fixture JSON is 21,376,286 B synthetic scratch (scratch_exclude_from_commit=true);
#    it is regenerated by this command and excluded from the commit.
.venv_rl\Scripts\python.exe v2\tests\verify_java_bridge_parity.py

# 2) Manual pure-Java compile (JDK 21.0.12.1, zero warnings) + parity verifier.
#    If your shell does not expand *.java, list the five sources explicitly:
#    v2\java_bridge\IFogSim2ShadowNetAdapter.java v2\java_bridge\MiniJsonParser.java
#    v2\java_bridge\RuleProactiveQueue.java v2\java_bridge\ShadowNetV2Inference.java
#    v2\java_bridge\VerifyJavaParity.java
& .\tools\jdk-21.0.12.1+1\bin\javac.exe -Xlint:all -d v2\java_bridge\build v2\java_bridge\*.java
& .\tools\jdk-21.0.12.1+1\bin\java.exe -cp v2\java_bridge\build VerifyJavaParity `
  --weights v2\checkpoints\v22c_pilot_best.json `
  --fixtures v2\reports\v2_java_parity_fixtures.json `
  --out $env:TEMP\java_parity.json
# Equivalent when the repo-local JDK 21 is first on PATH:
# java -cp v2\java_bridge\build VerifyJavaParity --weights v2\checkpoints\v22c_pilot_best.json --fixtures v2\reports\v2_java_parity_fixtures.json --out $env:TEMP\java_parity.json

# 3) Regenerate the 5 publication vector figures (PDF + SVG) and figures_manifest.json
#    from pinned receipts; aborts on SHA-256 drift; selectable vector text (fonttype 42 / svg none).
.venv_rl\Scripts\python.exe paper_v2\scripts\generate_v2_figures.py

# 4) Optional V1 seal checks: Gate 2 physics parity (expect 7.105427357601002e-15)
#    and 11/11 V1 freeze-guard SHA-256 matches (expect "11 11").
.venv_rl\Scripts\python.exe -c "import json; d=json.load(open('v2/reports/phase1_gate_receipts.json',encoding='utf-8-sig')); print(d['GATE2_v1_physics_parity']['max_abs_diff'])"
.venv_rl\Scripts\python.exe -c "import json,hashlib,os; g=json.load(open('v2/v1_freeze_guard.json',encoding='utf-8-sig')); r=[hashlib.sha256(open(os.path.join('models',fn),'rb').read()).hexdigest().upper()==h.upper() for fn,h in g['models'].items()]; print(len(r), sum(r))"
```

Expected seals: Java parity receipt `all_below_1e6 = true`, `max_abs_diff = 3.3306690738754696e-16`, `step0_zero_head_rpq.max_abs_diff_actions = 0.0`; figures manifest `counts = {figures: 5, files: 10, pdf_files: 5, svg_files: 5, source_receipts_verified: 12}`, `defects: []`; Gate 2 `7.105427357601002e-15`; V1 freeze `11 11`.

## Repository Map

| Path | What it contains |
|---|---|
| `v2/env/` | Causal environment and verified twin: `v1_unified_njit.py` (V1-compatible physics kernel, SHA-256 `1a64014f...fc3ee3`), `vec_edge_env.py`, `shadow_observer.py`, `unified_batch.py`, `rng.py` |
| `v2/models/` | `shadownet_v2.py` (GRU + permutation-invariant NodeMLP actor), `json_codec.py` (pure-JSON export/load), `rb_base.py` (RPQ rule base), `popart.py` |
| `v2/eval/` | `eval_v2_final_locked_test.py` (frozen one-shot locked-test evaluator, `90,907` B, SHA-256 `1f0d4a2f...f2a46f7`), `val_selector_v22.py`, `eval_v22_pilot.py`, `eval_val_v2.py` |
| `v2/train/` | `train_recurrent_ppo.py`, `train_pool_v22c.py`, `train_pool_v22b.py`, `run_v22_multiep_pilot.py`, `run_local_pilot.py` |
| `v2/java_bridge/` | Zero-dependency pure-Java engine (`ShadowNetV2Inference.java`, `RuleProactiveQueue.java`, `MiniJsonParser.java`), `VerifyJavaParity.java`, standalone iFogSim2 seam `IFogSim2ShadowNetAdapter.java`, and [`README.md`](v2/java_bridge/README.md) |
| `v2/checkpoints/` | Frozen policy checkpoints + JSON exports, including `v22c_pilot_best.json` (`164,059` B) and `v22c_pilot_best.pt` (`100,866` B) |
| `v2/reports/` | Frozen receipts: locked-test receipt, Java bridge parity receipt, V2.2b/V2.2c/V2.1.4 pilot receipts, physics/identifiability audit, V2.1.4b proof-of-life, V2.1.2 audit, `phase1_gate_receipts.json`, `v1_freeze_guard.json` companion seals |
| `v2/tests/` | Verification/audit drivers, including [`verify_java_bridge_parity.py`](v2/tests/verify_java_bridge_parity.py) and the V2.1.2/V2.1.4 audit suite |
| `paper_v2/` | Manuscript [`shadow_causal_edge_scheduling_v2.tex`](paper_v2/shadow_causal_edge_scheduling_v2.tex) / [`.pdf`](paper_v2/shadow_causal_edge_scheduling_v2.pdf), [`references.bib`](paper_v2/references.bib), [`PAPER_V2_FULL.md`](paper_v2/PAPER_V2_FULL.md), [`figures/`](paper_v2/figures/) (SVG + PDF + [`figures_manifest.json`](paper_v2/figures/figures_manifest.json)), [`scripts/generate_v2_figures.py`](paper_v2/scripts/generate_v2_figures.py), [`build_spec.json`](paper_v2/build_spec.json), and [`paper_v2/README.md`](paper_v2/README.md) |
| `docs/` | Frozen evidence bundle [`docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md`](docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md) plus V2 audit/phase reports |
| `v2/v1_freeze_guard.json` · `models/` · `paper/` · `sim/` · `iFogSim2-vendor/` | V1 frozen seal and retained V1 baseline artifacts: 11/11 model hashes match, V1 `paper/` untouched, V2 makes no edits to `sim/` or `iFogSim2-vendor/` |
| `data/` · `results/` · `testbed/` · `ml/` · `analysis/` | Retained datasets, trace/result caches, WSL2 TCP testbed, and shared tooling; real-trace pipelines never substitute synthetic data |

## Honest Limitations & Threats to Validity

- **Single seed, single shot.** V2.2c and V2.2b were trained with seed `101` only; the pre-registered 3-seed final (101/202/303) was stopped by the PIVOT ruling and not run. The locked test is a single one-shot pass; no re-runs, tuning, or unlock additions occurred after the pre-unlock manifest.
- **JSON backend with embedded dryrun parity.** The locked test used the pure-NumPy `json_numpy` backend; the `.pt` was not loaded and torch was not imported. PT-vs-JSON forward parity `7.011217717511897e-08` and rollout parity `SLA 0.0` / all fields `4.597215219614981e-09` are embedded dryrun-verified evidence from 2 Val slots, not freshly executed inside the locked test.
- **Mixed locked-test outcome.** Overall gain vs RPQ is real but modest (`-0.1009` pts); `test` is statistically indistinguishable (`+0.1170` worse), `iot_sensor_test` is a near-tie (`+5e-06`), and `ghent_unseen` is a significant loss to Fixed-C2 (`+2.9916`: Fixed-C2 `22.1745` vs cm64 `25.1661`). On `ghent_unseen`, Fixed-C2 wins SLA_v3 at the cost of worse node age (`worst_final 5.5538`, `mean_age 3.3837` vs cm64 `5.0234`, `3.0867`); V2.2c dominates Fixed-C2 on fairness.
- **Non-CONTRACT feature `x8`.** Node feature `x8` is implemented as a queue/tick ratio rather than a true arrival-rate delta (`x8_fix = false`); it was left untouched to preserve bit-identical baselines. It is absent from the top-5 of the best condition (`V1_single_tick` logistic), regime and need-higher probes, but enters the top-5 in some variants (rank 3 `max__x_max_8` for the best `y_need_lower_rb` probe and rank 3 `last__x_max_8` for the `V3_final_episode` `y_cond` MLP variant); this remains a disclosed observation-contract limitation.
- **Train-A derated headroom.** Under Train-A derated strata, static `rb = 0.20` still beats RPQ by `+11.6183` (`N = 6`) / `+1.5214` (`N = 32`) points, so Train-A is not by itself a generalization test.
- **Identifiability ceiling on Cond B.** The pre-specified causal oracle captures `-0.7426` points on Cond B (negative — worse than RPQ), and best-of-24 probe is `-0.4251`; finite-buffer headroom is bounded by what causal telemetry can identify, not by actor capacity alone.
- **Split aliases and exclusions.** `test_N32` is the documented `test_N32-family` alias grouping `N = 64` (80 slots) and `N = 100` (80 slots); **no literal `N = 32` locked test directory exists on disk** (`N = 32` exists only in Val). `iot_sensor_test` is the `60x` suite only (20 episodes / 40 slots, single regime, empty `outages.csv`); legacy `v1_v2_test*`/`crossnode_test*` and `iot_sensor_test_1x/10x` (`240` slots) are locked but excluded from the primary 5 splits and were not evaluated.
- **Peak memory and process telemetry.** Locked-test peak RSS was `617.9 MB` (track A `617.914 MB`) and `616.2 MB` (track B `616.195 MB`), above the `600 MB` soft target (disclosed; not a correctness gate). Detached process exit codes were not captured; completion rests on stdout `COMPLETE`, `0`-byte stderr, and strict-parse receipts.
- **Pure-Java scope.** Cross-language parity is verified on deterministic synthetic fixtures only (`seed 2026`, 16 scenarios × 130 ticks, `21,376,286`-byte fixture scratch excluded from the commit); real execution inside the frozen V1 `BackfillSim.run` Java path was not run (`IFogSim2ShadowNetAdapter` is a standalone seam; `sim/` untouched). JVM latency is a single-host, single-threaded actor-step microbenchmark (`System.nanoTime()`), not an end-to-end simulator rollout; no multi-host/JIT-warmup sweep is claimed.
- **No fabricated DOI.** This artifact is released via repository commit `71f8484` and tag `v2-paper-lock-2026`; no DOI is assigned or claimed. V2 paper/README files delivered in waves are pending the repository owner's final Git commit.

## Citation (BibTeX)

```bibtex
@misc{datnguyentien2006_2026_shadownet_v2,
  title        = {Shadow-Causal Edge Scheduling V2: Safe Two-Timescale Residual Reinforcement Learning, Causal Identifiability Limits, and Sub-Microsecond Pure-Java Deployment},
  author       = {datnguyentien2006},
  year         = {2026},
  howpublished = {Artifact release, branch v2-adapter-ai, commit 71f8484, tag v2-paper-lock-2026},
  note         = {Independent Researcher, Ho Chi Minh City, Vietnam; frozen evidence bundle SHA-256 51c75982a96c50eddad5923aa34227671c6783148754b4fc47a5bf00a2a57d3b}
}
```
