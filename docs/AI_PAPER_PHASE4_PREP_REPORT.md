# AI Paper — Phase 4 Prep Report (evidence draft)

Date: 2026-12-11. Written strictly from receipts on disk; every number below was recomputed
2026-12-11 from the cited file (read-only Python via `.venv_rl\Scripts\python.exe`) unless
marked *(dispatch-stated)*. Host: 15.7 GB RAM / 6 GB VRAM (RTX 4050) per
`.opencode/rules/qa-loop.md`.

## 1. Cleanup & Stage-1 reuse

- Leftover processes from the aborted Phase-3.5 Stage-2 runs were killed: **0 repo Python
  processes remain; 4.95 GB free RAM at cleanup** *(dispatch-stated at cleanup time)*.
- Aborted Stage-2 artifacts archived in `results/rl/_aborted_p35_stage2/` (verified on disk):
  `meta35_ppo_balanced_k5_s101/` is **complete** (best_model.zip, final_model.zip,
  learning_curve.csv 641 B, train_meta.json), `cont35_ppo_balanced_k5_s101/` is
  **incomplete** (best_model.zip + learning_curve.csv 204 B only, no final model/meta),
  plus README.txt (434 B).
- Stage-1 assets reused unchanged: DC (PlanetLab) calibration traces, the Java
  capacity-trace hooks (`CapacityMode.TRACE`, `CapacityLoader`), and the v35 trace pools.
- Phase-3 val/ghent trace dirs are **missing after the Phase-3.5 regeneration** (verified:
  `data/traces/` now contains only v35_* pools, v1_v2 pools, and iot_* pools — no Phase-3
  `v1_v3_ghent_test_nominal`); Phase-3 receipts are preserved in
  `results/rl/val_baselines.csv` (601 lines, verified on disk).

## 2. Step-1 audit

### (a) p95-vs-mean parity root cause

- The residual mean gap is explained by **4-decimal log rounding** (max 0.075% mean diff
  across the audited combos, *(dispatch-stated)*). On percentiles: the parity gate asserts
  p95/p99 relative error **≤2%** (`ml/tests/test_java_parity.py` lines 9, 111–113, 123–125)
  and every combo below passes that gate; the 12k reservoir sampler is replicated with the
  same seed/sequence/index math (twin `ml/env/backfill_twin.py` lines 908–913, 1589 ↔ Java
  `sim/src/backfill/metrics/UnitRegistry.java` lines 55, 81, 117), so percentile atoms are
  identical **by construction** — but the logs print no p95 diffs (0 `p95` mentions in the
  parity logs), so **no receipt directly measures a 0.00% p95 difference**.
- Consequence adopted in docs: the Python twin is renamed a **Verified High-Fidelity
  Surrogate, NOT Bit-Exact**; docstring drift calling it bit-exact was fixed.

### (b) IoT dataset (chosen, locked test split)

Source: CityPulse Aarhus traffic, Oct–Nov 2014. Receipts in `data/traces/manifest_iot.json`
plus on-disk file sizes (verified 2026-12-11):

| Item | Value | Receipt |
|---|---|---|
| Raw zip | 38,520,470 B, sha256 `c70415c0…e6a191` | `data/raw/iot_traces/citypulse_traffic_raw_data_aarhus_oct_nov_2014.zip` (38,520,470 B on disk); manifest `zip_sha256` |
| Metadata | sha256 `f0a900e63c39aab3bab6a382f9f50b42579899c2e1acaf30360a5386857f9abf` | manifest `metadata_sha256` |
| Streams / points | 449 streams / 136 points | manifest `num_streams` / `num_points` |
| Span / grid | 43 d at 5-min samples (12,494 grid samples) | manifest `grid_samples_5min` = 12494 |
| Missingness | ~25% missing *(dispatch-stated)* | — |
| Count column | `vehCount` = zero-based col 6, validated by elimination (col1=avgTime s, col2=avgSpeed km/h via travel-time identity; col4 duplicates col1; col3 constant per file) | manifest `validation` |
| Test split | **iot_sensor_test LOCKED**: 20 episodes (manifest `episode_stats` len 20, `degenerate_low_information=false`), at 60x / 10x / 1x (1x degenerate) scales — dirs `iot_sensor_test{,_10x,_1x}` on disk | manifest + `data/traces/` listing |
| Mapping | 136 points → 6 edges by descending total vehCount blocks; per-edge loads ≈ 2.21M vehCount each, 69–79 streams/edge | manifest `point_to_edge`, `edge_loads_total_vehcount`, `edge_stream_counts` |

**Licence flag:** no licence text found on host for the CityPulse zip *(dispatch-stated)* —
must be resolved before any external release of the derived IoT split.

### (c) Network-emulation substrate (WSL2 audit)

- WSL2 Ubuntu-24.04 present (**VERSION2**), `tc` present; `stress-ng` absent; Docker client
  29.8.2 present but **daemon down**; `sudo` requires a password *(dispatch-stated audit)*.
- **Target = native WSL2** (no Docker daemon dependency). Prerequisites for Phase 4:
  install `stress-ng` (or equivalent load generator), passwordless scoped sudo for `tc`
  netem configuration or a root-owned helper, and kernel netem/sch available in the WSL2
  kernel. **No system changes were made** in this step.

## 3. Realism upgrades (summary; semantics locations)

All Stage-1 realism semantics were carried into the prep twin rather than re-invented:

| Upgrade | Semantics location |
|---|---|
| Blind masking (stale centre shadow; policy sees frozen heads/counts) | `ml/env/backfill_twin.py` imperfect view (lines ~346, 427–481: "Blind center… heads/counts are FROZEN") |
| Ceff unobservability (policy-facing views never expose capacity.csv) | twin imperfect-mode view, same location; Java mirror `sim/src/backfill/controllers/SchedulerEntity.java` (views expose only causal telemetry) |
| Imperfect control plane (grant clipping to live availability at the blind sink) | `ml/env/backfill_twin.py` lines ~427–481 |
| Finite buffer + TTL expiry + PLR accounting (generated == delivered + left + dropped) | `ml/env/backfill_twin.py` docstring lines 15–27 (`packet_ttl_s`, `metrics()` reports droppedNew/Back, droppedTTL*, plr, goodput) |
| Coupled DC stall (endogenous write-rate knee + GC-pause token model) | `ml/env/backfill_twin.py` `coupled_stall` (docstring line 25) |
| O(N) observation, 19/16 features, W=3 frame stack + prev-action = 49/46 dims | `ml/env/obs_spec.py` + `ml/env/gym_env.py` *(dispatch-stated dims)* |
| 3 proportional policies (rl_25/rl_50/rl_75) + newfirst + fifo + DRR = 6-policy action set | `ml/env/backfill_twin.py` `ProportionalRatePolicy` (line 659), `DrrPolicy` (line 681); Java `sim/src/backfill/policy/ProportionalRatePolicy.java`, `DrrPolicy.java` |
| Lyapunov (DPP) reward/policy | `lyapunov_dpp` in gonogo receipts (`results/rl/v35_gonogo.csv`); reward in `ml/env/gym_env.py` *(dispatch-stated)* |

## 4. Parity & speed

- **18/18 Java↔Python twin combos pass**, evidenced by the full citation chain:
  `ml/tests/parity_p35.log` (**15/15 passed**, ideal combos on the pre-Phase-4 twin,
  summary "15 passed in 3188.90s") + `ml/tests/parity_p4prep_fix.log` (**7 passed**,
  11 deselected: 6 ideal reruns — ratelimit/newfirst × 3 episodes — plus
  `imperfect[ratelimit]`; summary "7 passed, 11 deselected in 147.88s") +
  `ml/tests/parity_p4prep_missing.log` (**3 passed**, 15 deselected: `imperfect[fifo]`,
  `imperfect[ratelimit]`, `finite_buffer_ttl`; summary "3 passed, 15 deselected in
  34.18s") + `ml/tests/parity_p4prep_ideal9.log` (**10 passed**, 8 deselected: the 9 ideal
  fifo/rr/adaptive × 3-episode combos re-run on post-fix code plus `imperfect[fifo]`;
  summary "10 passed, 8 deselected in 255.44s"). Distinct combos evidenced = **18/18**;
  post-fix receipts exist for every policy (fifo: ideal9 + imperfect; rr: ideal9;
  adaptive: ideal9; ratelimit: fix-log reruns + imperfect; newfirst: fix-log reruns;
  finite_buffer_ttl: missing log). (An earlier uncited `parity_p4prep.log` is NOT
  relied upon.) Pass criteria (gate asserts, `ml/tests/test_java_parity.py` lines 8–9,
  104–113): exact generation/conservation counts, ≤1% rel. error on means/peak/drain/
  backDelivered/jain, **≤2% rel. error on p95/p99** — the logs print no p95 diffs, so
  percentiles are gate-passed at ≤2%, with reservoir atoms identical by construction
  (§2a), not receipt-measured at 0.00%.
- **Twin speed (honest, load-contaminated):** initial parity walls **94.37–267.49 s/ep**
  (15 `twin_wall` lines in `parity_p35.log`, recomputed) were
  inflated by tracemalloc + host load (a VALORANT process was present during much of the
  run) — *not* idle benchmarks. Post-fix rerun walls: **14.07–15.31 s/ep** (6 `twin_wall`
  lines in the fix log; the 7th test, `imperfect[ratelimit]`, logs no wall). Kernel (Java) fifo warm ≈ **9–10 s/ep** (N6/N32) vs Python path ≈ **18–25 s/ep**
  under load *(dispatch-stated ranges)*; for reference the gonogo kernel runs themselves
  logged `wall_s` median **3.26 s** (n=1520, recomputed — shorter val windows, unloaded
  moments). Env stepping uses the **Python path**, so a 350k-step run projects to
  **~25–60 min** depending on host load *(dispatch-stated projection)*. The
  **<0.5 s/ep target is NOT met** on either path.

## 5. Go/No-Go evidence (v35 val, 80 episodes × 2 conditions)

Receipt: `results/rl/v35_gonogo.csv` — **1520 rows verified** (80 val episodes × 2 conditions
× 9 models + 80 oracle; condition A has the extra oracle rows). Recomputed composite means
(lower better) — they match the dispatch table exactly:

| Model | A (no-drop) | B (finite-buffer) |
|---|---:|---:|
| oracle_segment_mixed60s | **216.89** | — (oracle A-only) |
| rl_75 | 219.54 | 166.96 |
| rl_50 | 224.78 | 157.34 |
| lyapunov_dpp (DPP) | 225.43 | **151.13** |
| fifo | 225.69 | 173.70 |
| tuned_heuristic | 228.17 | 158.88 |
| rl_25 | 241.73 | 152.04 |
| adaptive | 246.42 | 153.54 |
| drr | 277.28 | 154.49 |
| newfirst | 509.08 | 223.51 |

Tuned config: `results/rl/tuned_best_config.txt` = `tuned:0.7:1.05:30.0`; recomputed tune
means tie at 69.58 for `0.7:1.05:30.0` and `0.5:1.05:30.0` (n=20 each, `v35_tune.csv` 160 rows).

Regime-stratified highlights (recomputed from the per-row `regimes` JSON). Aggregation:
regime numbers are **unweighted means over episode-regime rows** (n=36 compound/brownout
rows in A; n=52 compound / n=40 brownout in B; DPP-vs-rl_75 cells n=4). Tick- or
(back_n-)weighted alternatives differ in level but not in direction — e.g. B compound
mean backlog tick-weighted = **20,102.7** vs unweighted 14,975; A dc_brownout back_mean
back_n-weighted: DPP **53.81** vs rl_75 **11.93** (unweighted 48.35 vs 4.64 below) —
qualitative claims are robust under both weightings:

- **Brownout/compound ticks are catastrophic for ALL models**: mean backlog ≈ **63k in A**
  (compound 62,988; dc_brownout 63,283 over 36 episode-regime rows each) and **≈15–19k in B**
  (compound 14,975; dc_brownout 19,317); pooled A brownout/compound delays are 60–65 s
  (back) and 73–75 s (new).
- **DPP degrades specifically in brownout/compound** on backfill delay (A, recomputed,
  n=4 episodes/cell): back_mean 48.35 (brownout) / 46.01 (compound) vs rl_75 4.64 / 6.69,
  while DPP is competitive in normal/reconnect (12.18/12.01 vs rl_75 2.33/6.40).
- **Oracle headroom is small**: 3.90% vs fifo in A (216.89 vs 225.69), only **1.21% vs the
  best baseline rl_75** (219.54); headroom is concentrated in peak avoidance.
- **Condition B composites are flattered by drop-based load shedding**: B packet-loss rates
  are **7.35–18.55%** across models (DPP lowest 7.35%, DRR worst 18.55% with goodput 0.796 vs
  per-model mean goodput **0.878–0.908** for the non-DRR models, newfirst floor 0.878)
  while the composite does not penalize drops — DRR ranks 4th in B
  despite shedding the most load. **Phase-5 reward needs an explicit goodput/drop term.**

## 6. Recommendation: NO-GO for an immediate 5-seed RL sweep as-is

Evidence-based **NO-GO** for launching the 5-seed sweep unchanged:

1. **Env stepping too slow** — Python-path stepping ≈18–25 s/episode-equivalent under load;
   a 350k-step run projects to ~25–60 min per seed before failures/retries, and the
   <0.5 s/ep target is unmet (§4).
2. **Reward misprices drops** — condition-B composites reward load shedding (PLR up to
   18.55%); training against this composite teaches drop-exploiting policies (§5).
3. **Strong classical baseline** — Lyapunov DPP (and rl_75) already match/beat the current
   RL points on val composites; a sweep must first beat DPP, not fifo.

**GO criteria for the next turn:** (i) reward v2 with explicit goodput/PLR penalty;
(ii) twin stepping sped up (kernel-backed stepping or batched env) to a measured
≤2 s/episode-equivalent on an idle host, benchmarked without tracemalloc/other tenants;
(iii) DPP + tuned heuristic registered as must-beat baselines in the sweep harness;
(iv) IoT licence resolved or IoT split excluded from release artifacts; (v) WSL2
prerequisites (stress-ng, scoped sudo/tc) installed and smoke-tested.

## 7. Tests summary & open risks

Tests (all receipts on disk):

- `ml/tests/parity_p35.log`: **15/15 passed** (ideal, pre-Phase-4 twin);
  `ml/tests/parity_p4prep_fix.log`: **7 passed** (6 ideal reruns + imperfect[ratelimit]);
  `ml/tests/parity_p4prep_missing.log`: **3 passed** (imperfect[fifo],
  imperfect[ratelimit], finite_buffer_ttl); `ml/tests/parity_p4prep_ideal9.log`:
  **10 passed** (9 ideal fifo/rr/adaptive post-fix reruns + imperfect[fifo]) — distinct
  combos evidenced **18/18**, post-fix receipts for every policy (§4).
- `ml/selftest_p4prep5.log`: **ALL CHECKS PASSED — 1,855,288 hard checks, 0 warnings**
  (line 541, verified). Notes: heap override **`-Xmx6g`** was required (see risks);
  **Part E now executes** (line 495, TRACE-capacity episode, ok at line 512);
  Part D used `v35_val_N32_faulty` because the Phase-3 ghent dir is missing after regen
  *(dispatch-stated)*.

Open risks:

- **SelfTest in-JVM OOM at ≤3g** → 6g override currently required; the default-heap path
  must be fixed or the override documented as mandatory before Phase-4 runs.
- **CityPulse licence unstated on host** (§2b) — release blocker for IoT-derived artifacts.
- **WSL2 prerequisites open** — stress-ng absent, Docker daemon down, sudo password
  required (§2c); network-emulation experiments cannot start until resolved.
- **Test-pool DC has no brownout spikes realized**: `data/raw_train_cache/dc_meta.json`
  (verified) — β=47.775, p99(u_train)=0.0136054; realized pooled faulty Ceff/C median 0.9,
  p01 0.45, min 0.375, spike-band fraction 0.0131 over 917,000 ticks/140 episodes; test-pool
  median overloaded fraction u = **0.0** (p90 0.00498). Faulty-mode test episodes are
  therefore mostly steady — Phase-4 test conclusions about brownout behaviour will rest
  largely on val-pool evidence, not test-pool brownouts.
- DC calibration receipt: `data/traces/manifest_v35.json` + `dc_meta.json` agree on
  β = (0.90−0.25)/p99(u_train) = **47.775** (train pool only).
- Outage-rule receipt: `ml/data/outage_audit.json` (verified on disk) — lt50≥5 s rule:
  mean down 6.66 s, p50 6 s, p95 11 s, ~14.0 outages/edge per 655 s projection (chosen rule);
  eq0 rules rejected on audit counts.

## 8. Honesty lists

**Verified** (receipt on disk, recomputed where numeric):

- Cleanup state at cleanup time: 0 repo Python processes, 4.95 GB free (§1, dispatch-stated).
- Aborted Stage-2 archive contents: complete discrete meta run, incomplete continuous run
  (§1, directory listing).
- Phase-3 trace dirs absent post-regen; receipts preserved in
  `results/rl/val_baselines.csv` (601 lines) (§1).
- Parity: 18/18 combos across `parity_p35.log` (15 ideal, pre-Phase-4 twin) +
  `parity_p4prep_fix.log` (6 ideal reruns + imperfect[ratelimit]) +
  `parity_p4prep_missing.log` (imperfect[fifo], imperfect[ratelimit],
  finite_buffer_ttl) + `parity_p4prep_ideal9.log` (9 ideal fifo/rr/adaptive post-fix
  reruns + imperfect[fifo]); p95/p99 gate ≤2% passed, atoms identical by construction,
  no 0.00% p95 receipt (§2a, §4, §7).
- SelfTest: ALL CHECKS PASSED, 1,855,288 hard checks, 0 warnings; Part E executes (§7).
- Go/No-Go composites, PLR/goodput ranges, regime backlog/delays, tune tie (69.58),
  DC β=47.775 + realized quantiles, IoT manifest hashes/counts — all recomputed from CSV/JSON
  receipts cited inline (§2, §5, §7).

**Unverified or pending:**

- Idle-host twin timing: all wall ranges are load-contaminated (tracemalloc + tenant
  process); no idle benchmark exists yet (§4).
- Twin speed target <0.5 s/episode: **missed** on both paths (§4) — surrogate label is
  "Verified High-Fidelity Surrogate, NOT Bit-Exact" (§2a).
- SelfTest heap: passed only with the **-Xmx6g override**; ≤3g in-JVM OOM is open (§7).
- CityPulse licence unresolved on host — IoT split not cleared for release (§2b).
- WSL2 prerequisites open: stress-ng absent, Docker daemon down, sudo password required
  (§2c); no system changes made.

**Not done or blocked:**

- 5-seed RL sweep **not launched** — NO-GO pending reward v2 (goodput/drop term), stepping
  speedup, and DPP must-beat baselining (§6).
- Phase-3 val/ghent trace dirs: wiped by regeneration, not restored; only CSV receipts
  survive (§1).
- Test-pool brownout behaviour: test-pool DC realized median overloaded fraction u=0.0, so
  faulty-mode test episodes are mostly steady (§7) — brownout conclusions rest on val pool.
