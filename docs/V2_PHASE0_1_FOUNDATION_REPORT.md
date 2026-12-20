# V2 Phase 0+1 Foundation Report

Date: 2026-12-19. Branch: `v2-adapter-ai` (repo-local `user.name = datnguyentien2006`).
V1 fully frozen: all new V2 content lives under `v2/` (plus this report); no V1 file
was modified. No commit and no push were run.

## 1. V1 freeze guard

`v2/v1_freeze_guard.json` records SHA-256 for all 11 `models/param_edge_*.json`
plus `paper/verified_metrics_manifest.json`. GATE 1 re-hashes them at run time:
**PASS, 11/11 models, 0 mismatches** (+ manifest hash match).

## 2. V2 tree created

```
v2/
  v1_freeze_guard.json
  contracts/CONTRACT.md            locked ShadowNet-V2 contract (shadownet_v2.0)
  contracts/shadownet_v2_schema.json
  env/rng.py                       deterministic @njit xorshift64*/splitmix64 (per-env state)
  env/shadow_observer.py           shadow-causal g_t(18) + x_local(10) builder
  env/vec_edge_env.py              @njit(parallel=True) VecEdgeEnv (prange(E), padded (E,N_MAX,...))
  gen/procedural_gen.py            7-axis ProceduralEnvGen + HardRegretSampler + leakage allowlist
  models/shadownet_v2.py           PyTorch ShadowNetV2ActorCritic (GRU32 + NodeMLP 22-24-2)
  models/json_codec.py             JSON export/import + zero-dependency NumPy forward
  models/popart.py                 regime-conditioned PopArt (clean_A / imperfect_B)
  kaggle/prepare_trainval_dataset.py, README_KAGGLE.md, kaggle_preflight_smoke.py
  tests/run_v2_phase1_gates.py      7-gate suite
  reports/phase1_gate_receipts.json (receipts)
```

## 3. V1 physics alignment (audit summary)

Source references (read-only): `ml/env/backfill_twin.py`, `ml/env/gym_env.py`, `ml/env/obs_spec.py`.

- DT = 0.1 s data tick, macro K = 5 (500 ms control), 6550 ticks/episode (`gym_env.py:152` TOTAL_TICKS).
- Shared finite per-edge buffer `B_cap` (admission drop at sendup when `qn_len+qb_len >= cap`,
  classified offline/online by link state), shadow telemetry with `telemetry_delay_ticks`
  buffer, loss draw, blind-when-down believed-up (fresh <= 1.0 s).
- C2 lower-tier weights (twin `ParamEdgePolicy.allocate` :847-977; kernel code 8):
  BACK `w = 1 + bo*20*occ_b^4 + ba*log1p(age_b)/4`; NEW `w = (1+4*age_n) + bo*40*occ_tot^4`;
  quota `floor(rb*tok+0.5)`; floor + cap + post-cap remainder; snapshot-fill rollover;
  BACK spillover. Fixed-C2 canonical `(0.20, 0.00, 0.75)`.
- 5-pillar SLA_v3 with `backDelivered = 1.0` when `genBack == 0`; C = 1200 (`backfill_twin.py:84`).
- Locked V1 TRAIN = `data/traces/v1_v2_train_nominal`; VALIDATION = `v35_val_N6/N32_{derated,faulty}`.
  FORBIDDEN held-out Test splits: `v35_test_N6`, `v35_crossnode_N6`, `v35_ghent_unseen_N6`,
  `iot_sensor_test`, `v35_test_N64`, `v35_test_N100` (all `_derated`/`_faulty` variants).

## 4. Locked ShadowNet-V2 contract

`v2/contracts/CONTRACT.md` + `v2/contracts/shadownet_v2_schema.json` (schema_version
`shadownet_v2.0`): `g_t` 18 (incl. 5 control-plane observer features from received
heartbeats/deliveries only), `x_local` 10 + `z_ctx` 12 = 22, Tiny-GRU 18->32 (PyTorch
gate order r,z,n), `delta_rb = 0.65*tanh`, `rb = clip(0.20+delta, 0, 0.85)`,
NodeMLP 22->24->2, `w = w_C2_base * exp(delta)` with Fixed-C2 base, obs clip [-10, 10],
zero-init identity with Fixed-C2.

## 5. Seven-gate verification (V2-Phase 1F final, unified kernel; receipts `v2/reports/phase1_gate_receipts.json`)

| Gate | Status | Key measured numbers |
|---|---|---|
| GATE 1 - V1 freeze | **PASS** | 11 models, 0 mismatches |
| GATE 2 - unified V1 physics parity | **PASS** | 18 slots (6 val episodes x {Cond A, Cond B loss=0, Cond B loss=2%}), engine `unified_njit_prange`: max_abs_diff **7.1e-15** on SLA_v3, all 5 pillars, newP95, backP95, goodput, backDelivered, deliv counts, conservation (incl. `val_N6_derated/ep000`, `val_N6_faulty/ep001`, `val_N32_derated/*`) |
| GATE 3 - unified shadow causality | **PASS** | AST/signature shadow-only; adversarial live mutation on 12 blackout runs with random-weight ShadowNet-V2 actions: pre_recovery_max_abs_diff **0.0**, post_recovery_diff **463.0**, pre grant-pop diff 0.0 |
| GATE 4 - procedural conservation | **PASS** | 1,024 eps: 0 conservation errors, 0 NaNs, clean fraction 0.365 |
| GATE 5 - model JSON parity + identity | **PASS** | 100 seqs: torch vs NumPy max `1.46e-07` < 1e-6; zero-init deltas exactly 0.0 |
| GATE 6 - unified throughput | **PASS** | `unified_njit_prange`: env-macro-steps/s E16 **4,617** / E32 **4,912** / E64 **5,033** (>= 4,000 pass, >= 5,000 target; E64 measured on a 2000-tick episode for host memory). 15M-step projection 3.6-13.2 h at 4-vCPU scale-out |
| GATE 7 - zero test leakage | **PASS** | negative assertion raised; 68-episode train allowlist clean; 0 forbidden string hits |

**7/7 PASS** (`run_v2_phase1_gates.py` exit 0, 264 s wall, engine `unified_njit_prange`).

## 6. Honest scoping of the result (V2-Phase 1F)

- There is now exactly ONE engine: `VecEdgeEnv` -> `unified_njit_prange`
  (`v1_unified_njit.step_batch_unified_njit`, a prange(E) wrapper over V1's
  event-driven kernel transplanted verbatim from `ml/env/backfill_twin.py`).
  The former `v1_exact_delegation` path is removed from `VecEdgeEnv` and from
  every gate test.
- `v1_exact_kernel.py` was deleted in Phase 2B after the trainer stopped importing
  it: zero references remain across `v2/` (verified), so no delegation code exists.
- The only V2 extension inside the kernel is the residual hook in the code-8
  allocator (`rb = clip(0.20 + d_rb, 0, 0.85)`, `w *= exp(d_n)/exp(d_b)`);
  zero deltas are exactly `exp(0) = 1`, so Fixed-C2 parity is bit-identical.
- Subagent quota: delegated worker/QA models returned
  `Free usage limit reached...` repeatedly; all V2 content was authored and verified
  by the primary agent, and `bf-qa-code`/`bf-qa-audit` could not be completed.

## 7. Kaggle Phase-2 readiness checklist

- [x] `v2/kaggle/prepare_trainval_dataset.py` - train/val-only manifest (523 files, 198 MB),
      zero test-split leakage asserted.
- [x] `v2/kaggle/README_KAGGLE.md` upload instructions.
- [x] `v2/kaggle/kaggle_preflight_smoke.py` (toolchain/GPU/Numba check + VecEdgeEnv rate when present).
- [x] Frozen JSON export/import contract with torch<->NumPy parity `1.5e-07`.
- [x] VecEdgeEnv throughput target (GATE 6) and exact-V1 parity (GATE 2) - both closed on the unified kernel in 1F.

## 7b. V2-Phase 1F receipt (unified kernel, split-brain eliminated)

`v2/env/v1_unified_njit.py` is a direct transplant of V1's module-level njit
kernel (2,149 lines, heap helpers + `_kernel_step_impl`), extended only at the
code-8 allocator boundary with the V2 residual hook, plus
`step_batch_unified_njit` driving E independent workspaces under `prange(E)`.
`v2/env/unified_batch.py` owns the (E, ...) workspace and `UnifiedBatch.step`.
`VecEdgeEnv` (`engine_mode == "unified_njit_prange"`) is now a thin driver over it.

Tick-by-tick convergence (`v2/tests/debug_tick_parity.py`, V1 drained to the same
macro boundary and `end_s` guard as the kernel): `FIRST_DIVERGENCE NONE` over
1,311 macros / 6,555 ticks on `val_N6_derated/ep000` (Cond A, B loss=0, B loss=2%),
`val_N6_faulty/ep001` (B loss=2%) and `val_N32_derated/ep000` (B loss=2%);
final SLA_v3 diff 0.0 (1.8e-15 on N32, float associativity only).


## 8. Reproduction commands

```
.venv_rl\Scripts\python.exe v2\gen\procedural_gen.py
.venv_rl\Scripts\python.exe v2\env\vec_edge_env.py
.venv_rl\Scripts\python.exe v2\models\shadownet_v2.py
.venv_rl\Scripts\python.exe v2\models\json_codec.py
.venv_rl\Scripts\python.exe v2\models\popart.py
.venv_rl\Scripts\python.exe v2\kaggle\prepare_trainval_dataset.py --dry-run
.venv_rl\Scripts\python.exe v2\tests\run_v2_phase1_gates.py
```
