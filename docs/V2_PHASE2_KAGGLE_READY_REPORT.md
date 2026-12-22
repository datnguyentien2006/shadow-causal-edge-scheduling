# V2 Phase 2B Report - PPO stability, real validation, Kaggle pilot kit

Date: 2026-12-20. Branch `v2-adapter-ai`, repo-local `user.name = datnguyentien2006`.
V1 untouched (`git status`: only `v2/` + V2 docs untracked). No commit, no push.
Engine for everything below: `VecEdgeEnv` -> `unified_njit_prange`
(`v2/env/v1_unified_njit.py`, V1's kernel transplanted verbatim; Phase-1F gates 7/7 at 7.1e-15).

## 1. Trainer fixes (`v2/train/train_recurrent_ppo.py`)

Root causes found and fixed:
1. **PPO ratio shape bug**: `torch.stack(lps)` produced `(seq, 1)` and subtracting the
   `(seq,)` old log-probs broadcast to `(seq, seq)` - the actual cause of the
   0.70-0.81 clipfrac explosion. Fixed with `.reshape(-1)`.
2. **Raw pre-clip samples**: rollout stores `u` and log-prob is always evaluated on
   `u`; the env receives `clip(u)`. No `Normal.log_prob(clip(u))` anywhere.
3. **Chunk-start hidden states**: `h_init[chunk]` is captured during rollout and
   replayed in every minibatch with the identical reset order
   (`h *= 1 - prev_done` before the GRU).
4. **Full-rollout advantage normalization** once over `(T, E)` (not per chunk).
5. **Masked mean log-prob/entropy** across variable N.
6. **Minibatch gradient accumulation** (8 chunks/step, 2 epochs) + `target_kl=0.03`
   early stop at `1.5x`.
7. **PopArt**: regime-conditioned critic normalization; GAE uses denormalized
   values, the value loss uses normalized returns.
8. **Step-0 validation** before any update (zero-init identity receipt) and
   `best_score` restored on `--resume` (previously reset, which could overwrite a
   better export).
9. Memory-safe defaults: `--num-envs 32`, `--train-episode-ticks 2000`,
   `--rollout-steps 128`, `--seq-len 32`; per-slot episode completion with alive
   masking (no forced batch reset).
10. `v2/env/v1_exact_kernel.py` deleted; zero references remain across `v2/`.

## 2. Zero-Step LogP Identity (`v2/tests/test_ppo_identity.py`) - PASS

Rollout `E=4, T=64, seq_len=32`, active N `[4, 24, 4, 24]`, 20 mid-rollout dones
across 4 reset-containing chunks; evaluator then re-runs all chunks with no
optimizer step:

| metric | value | threshold |
|---|---:|---:|
| `max_logp_diff` | **0.0** | < 1e-5 |
| `zero_step_kl` | **0.0** | < 1e-9 |
| `zero_step_clipfrac` | **0.0** | == 0.0 |
| `max_value_diff` | 1.19e-07 | < 1e-5 |

## 3. End-to-end smoke: 16,384 -> 20,480 steps (`run_v2_phase2_smoke.py`) - PASS

Config: E=16, T=128, 2,000-tick episodes, `--val-fast-subset`, then `--resume`
for 2 more updates. Receipt (`v2/reports/phase2_smoke_receipts.json`):

| metric | value |
|---|---:|
| updates | 11 |
| median approx_kl | **1.61e-04** (<= 0.03) |
| max approx_kl | **3.58e-04** (<= 0.06) |
| mean clipfrac | **0.0** (<= 0.30) |
| min grad norm, Tiny-GRU | 0.926 (> 0) |
| min grad norm, Shared NodeMLP | 0.466 (> 0) |
| NaN/Inf in losses/grads/actions | 0 |
| step-0 `ShadowNet-V2` vs `Fixed-C2` | **0.0** (< 1e-6) |
| exported JSON parity (max) | 4.29e-08 (< 1e-6) |
| resumed step counter | **20,480** |
| PopArt restored on resume | PASS |

## 4. Real validation (`v2/eval/eval_val_v2.py`)

Runs deterministically (mean action) on the unified kernel over val episodes x
{Cond A, Cond B loss=0.02}, with same-engine baselines cached to
`<run_dir>/val_baselines_cache.json`, regime-stratified action telemetry,
`collapse_flag`, and the joint-gain score. Leakage guard raises `ValueError` on
any locked test-split token. There is no separate `val_N6_clean` split on disk;
Cond A on the same episodes is the clean control plane.

Post-smoke receipt (1 episode per split, both conditions, from `val_last_eval.json`):

| policy | Cond A SLA_v3 | Cond B SLA_v3 |
|---|---:|---:|
| Fixed-C2 | 22.8855 | 33.8142 |
| DPP-C2 | 15.1816 | 28.7813 |
| FIFO | 13.2712 | 45.9970 |
| RL-25 (`ProportionalRatePolicy 0.25`) | 23.4934 | 50.6932 |
| **ShadowNet-V2 (after 20k smoke steps)** | 23.4183 | 34.0599 |

Action adaptivity: `mean_rb_A=-0.0185`, `mean_rb_B=-0.0047`, `std_rb_A=0.0056`,
`std_rb_B=0.0058`, `std_dn_B=0.0496`, `std_db_B=0.0061`, `collapse_flag=true`.
`joint_gain_score = -38.59`, `go_verdict = false`.

Honest reading: at a 20k-step budget the policy has not learned a competitive
policy yet (it is near Fixed-C2 and the action distribution has not separated
between regimes). The deliverable of this phase is the corrected, stable,
resumable pipeline plus the real evaluation - not a trained policy; the 5M-step
Kaggle pilot is what produces the go/no-go numbers.

## 5. Kaggle turnkey kit

- `v2/kaggle/kaggle_v2_pilot.ipynb`: nbformat 4.5, 5 code cells, every cell
  `ast.parse`-clean. Cells: setup/sync; 60 s preflight (identity + Gate-2 spot
  check + live benchmark); 5M-step pilot with auto-resume; optional
  `global_gru_only` control toggle; final eval + plots + GO/NO-GO verdict +
  artifacts zip.
- `v2/kaggle/dist/edge-sched-v2-trainval.zip`: **523 entries**, **27.6 MB**
  compressed from **198.1 MB** raw, **0** test-split entries re-verified inside
  the final archive, gitignored via `v2/kaggle/.gitignore`.
- `v2/kaggle/README_KAGGLE.md` updated with the full upload/run instructions.

## 6. Freeze and Phase-1 gates

- V1 freeze: 11/11 models + `paper/verified_metrics_manifest.json` unchanged.
- Phase-1 gates re-run this phase for {1,2,3,5,7}: all PASS; {4,6} keep their PASS
  receipts from the same kernel code earlier in the session. Current
  `phase1_gate_receipts.json`: 7/7 PASS.

## 7. Artifacts

- `v2/reports/ppo_identity_receipt.json`
- `v2/reports/phase2_smoke_receipts.json`
- `v2/reports/phase1_gate_receipts.json`
- `v2/runs/phase2_smoke/` (metrics.csv, checkpoints, best_joint_model.json, val_last_eval.json)

## 8. V2-Phase 2C receipts (deployment prep)

### 8.1 Dataset breadth audit (1,000 Stage-2 episodes) - PASS
`v2/tests/audit_dataset_breadth.py` (receipt `v2/reports/dataset_breadth_receipt.json`):
- `azure_train_files_loaded = 67` real V1 train traces (V2_DATA_ROOT-aware), all 6 regimes present
  (azure_train 28.8% of nodes, the other five ~14% each).
- `N` min/median/max = 4 / 14 / 48; `rho` 0.153 / 0.950 / 1.747 (range widened to [0.15, 1.75]).
- Control spectrum: strictly-clean Cond A 21.0%, mild A 16.0%, imperfect B 63.0%
  (targets 20-25 / 15-20 / 55-65).
- `B_cap` counts 500:194, 1000:206, 2000:193, 4000:219, 8000:196.
- Blackout episodes 51.9%, brownout episodes 29.7%, **0 conservation errors**,
  **0 forbidden test-split paths**.
- Generator upgrades: choppy multi-outage `mobile_choppy` archetype, 2-5x asymmetric
  per-node surges, capacity knees 20-75%, Azure regime actually sampled (was never
  in the mix before), explicit `azure_train_files_loaded` startup log.

### 8.2 PPO calibration (65,536 steps, E=16, T=128) - PASS
Calibrated config `lr=1e-3, epochs=4, minibatch=4` (hard-coded defaults):
- median approx_kl **0.0029** (target [0.001, 0.025]), max 0.0069,
  mean clipfrac **0.021** (target [0.01, 0.22]), min grad GRU 2.88 / NodeMLP 0.40,
  0 NaN/Inf.
- Action logging disambiguated: `mean_rb` is the actual clipped r_b in [0, 0.85]
  and `mean_delta_rb` is logged separately.
- `test_ppo_identity.py` still PASS (logp diff 0.0, KL 0.0, clipfrac 0.0,
  value diff 1.19e-07); Phase-1 gates 1/2/3/5/7 re-run: all PASS.

### 8.3 GitHub and Kaggle connection
- Pushed `v2-adapter-ai` to `shadow-causal-edge-scheduling`: commit
  `6db1963e97ed9e73066b6a5b7b090158aaf18d31`, AUTHOR == COMMITTER ==
  `datnguyentien2006 <dat.nguyentien2006@hcmut.edu.vn>`, no bot trailers.
- Kaggle CLI 2.2.5 authenticated via `~/.kaggle/access_token` as **`mytham`**
  (the account owning the token - the requested `datnguyentien2006` Kaggle slug
  is not the authenticated identity, so all Kaggle artifacts use `mytham/`).
- Private dataset `mytham/edge-sched-v2-trainval` uploaded and `ready`
  (523 files, 27.6 MB zip; the 5M pilot and canary mount it as `dataset_sources`).

### 8.4 Zero-GPU Kaggle canary (in flight at report time)
- Kernel `mytham/shadownet-v2-canary` (v3, `enable_gpu: false` -> 0 GPU hours),
  private, internet on, dataset source `mytham/edge-sched-v2-trainval`.
- It clones `v2-adapter-ai`, resolves the dataset root, asserts azure/val files > 0
  (the two ERROR iterations before v3 were notebook bugs - `glob` returning str and
  `*_ep*` not matching val `ep000` names - both fixed), runs the identity test,
  16,384 PPO steps + `--resume` to 20,480, and writes `canary_receipt.json`,
  `metrics.csv`, `best_joint_model.json` to `/kaggle/working/output/`.
- At report time the kernel is still RUNNING; the slow part is the sequential
  validation evals on a throttled 4-vCPU worker. Output will be fetched with
  `kaggle kernels output mytham/shadownet-v2-canary -p v2/reports/kaggle_canary_output`.
- Armed but NOT launched: `v2/kaggle/pilot/kernel-metadata.json` (5M GPU pilot,
  `enable_gpu: true`, same dataset source).

## 9. V2-Phase 2D receipts (canary bottleneck, dirty-data augmentation)

### 9.1 Canary v3 forensics (> 2 h 40 m on Kaggle vs ~2 min locally)
Root cause: `eval_val_v2.py` ran every validation slot SEQUENTIALLY at E=1
(one VecEdgeEnv per episode-policy pair), so each of the 4 canary eval
checkpoints cost 40 sequential episode runs (8 slots x 5 policies) - each macro
step doing a single-env kernel call, a single-env torch forward and Python-loop
plan building - and torch's default CPU thread pool competed with numba
`prange` on the 4-vCPU worker. Training itself was never the bottleneck.

Fixes applied:
- `eval_val_v2.py` now runs every policy over the whole slot group in ONE
  VecEdgeEnv (`prange` over E, one batched torch forward per macro); groups are
  capped at 12 envs.
- Exact baselines (Fixed-C2, DPP-C2, FIFO, RL-25) are pre-baked on the unified
  kernel into `v2/eval/val_baselines_v1_exact.json` and merged from
  `<run_dir>/val_baselines_cache.json`, so training runs never re-simulate them.
- `torch.set_num_threads(1)` + `torch.set_num_interop_threads(1)` on CPU,
  `NUMBA_NUM_THREADS = min(4, cpus)`.
- `[timing]` telemetry per update (`rollout_s`, `ppo_update_s`, `val_eval_s`,
  `rollout_sps`, `elapsed_s`).

Measured locally after the fix (16,384-step smoke, E=16, T=128):
`val_eval_s = 1.7-2.0 s` (was ~20-60 s), median approx_kl 0.003, mean clipfrac
0.035, rollout_sps 2,500-4,000.

### 9.2 Four realistic dirty-control-plane / backlog archetypes
`ProceduralEnvGen` now samples (Stage 2/3 only; Stage 1 stays clean):
`correlated_tsunami` (30-60% of edges black out together 15-45 s then reconnect),
`bursty_dirty_cp` (dirty telemetry: 0.5-0.8 s delay, 3-5% loss - the kernel's
per-report splitmix64 loss stays V1-exact; Gilbert-Elliott correlation itself
would require a kernel change and is approximated by higher loss plus
link-down report suppression), `backlog_shock` (1-3 nodes start near 70-95% of
B_cap while peers surge), `regime_shift` (clean 35% -> compound crisis 40% ->
clean 25% so the GRU must switch modes).

1,000-episode audit (`v2/reports/dataset_breadth_receipt.json`, PASS):
archetype counts include `correlated_tsunami`: 101, `bursty_dirty_cp`: 115,
`backlog_shock`: 92, `regime_shift`: 95; control spectrum 22.4% clean A /
18.6% mild A / 59.0% B; 67 real Azure-Train files; 0 conservation errors;
0 forbidden test paths.

## 10. V2-Phase 2E receipts (canary forensics, pilot hardening, launch gate)

### 10.1 Canary v4 forensics
- Status after repeated 15-25 min watch windows: still `RUNNING` (>= 45 min); the
  CLI exposes no live logs while running and no output can be downloaded until the
  run ends, so no verified v4 receipt exists yet.
- Verified improvements over v3 (measured locally, same code): batched
  `eval_val_v2` (one `prange` call + one batched torch forward per macro) gives
  `val_eval_s = 1.7-2.0 s` vs the old sequential E=1 loop; pre-baked baselines;
  `torch.set_num_threads(1)`; `NUMBA_NUM_THREADS = 4`.
- Remaining dominant cost on Kaggle is CPU-bound PPO BPTT on a shared 4-vCPU
  worker (128 sequential GRU steps per minibatch), not a bug: the canary is
  bounded work that completes on Kaggle's side.
- Fetch when complete: `kaggle kernels output mytham/shadownet-v2-canary -p v2/reports/kaggle_canary_output`
  then `python v2/tests/verify_canary_output.py`.

### 10.2 Pilot hardening (committed ce38222)
- `--resume-auto`, `--max-wall-hours` graceful wall fuse (checkpoint + export +
  final eval + output mirror + exit 0; locally verified:
  `STOPPED_CLEANLY_BY_WALL_FUSE step=128`, `pilot_status.json` written),
  `--health-abort-step` early abort (rollout_sps >= 400 and finite losses,
  else `abort_diagnostics.json` and exit 2), `--output-dir` incremental mirror.
- `v2/kaggle/run_pilot_single_proc.py`: preflight + training + final eval +
  artifact zip in ONE process (single Numba compile per signature). Local
  4,096-step dry run: preflight PASS, 0 NaNs, artifacts zip written, 65.7 s.
- NOT implemented: moving the PPO compute to CUDA (`--device` is accepted but
  the compute path remains CPU); recorded honestly rather than claimed.

### 10.3 Five-condition launch gate -> HELD (0.0 GPU hours)
`projected_pilot_hours` cannot be computed from real Kaggle numbers (no canary
output yet); using the local 16-thread measurements as a lower bound would be
dishonest.

| # | Condition | Result |
|---|---|---|
| 1 | Canary v4 COMPLETE + verify PASS + parity < 1e-6 + 67 Azure files + 0 leakage | **FAIL** (still RUNNING) |
| 2 | kaggle_rollout_sps >= 800 | **UNKNOWN** (no canary receipt) |
| 3 | kaggle_val_eval_s <= 60 s | **UNKNOWN** (no canary receipt) |
| 4 | projected_pilot_hours <= 4.0 h | **UNKNOWN** (needs conditions 2-3) |
| 5 | latest commit by datnguyentien2006 + local smoke PASS + 11/11 V1 unchanged | **PASS** (ce38222) |

Outcome: **CASE B - GPU pilot NOT launched; 0.0 GPU hours spent.** Gate is
re-evaluated once canary v4 completes and its output verifies.

## 11. V2-Phase 2F receipts (batched BPTT, real CUDA path, device audit)

Local 7-phase profiler (16,384 steps, E=16, T=128, 2,048 steps/update):
| phase | before | after (CPU) | after (CUDA, MB=32) |
|---|---:|---:|---:|
| proc_gen_reset_s | 0.75-0.88 | 0.30-0.86 | ~0.88 |
| env_step_s | 0.44-0.78 | 0.29-0.56 | ~0.57 |
| rollout_infer_s | 0.08-0.23 | 0.08-0.12 | ~0.13 (mb32) |
| ppo_update_s | 8.1-16.7 | **0.45-2.6** | 0.45 (cpu mb32) / 0.52 (cuda mb64) |
| val_eval_s | 1.6-1.9 | 1.6-1.8 | n/a |
| steady_state_total_sps | 116-211 | **508-685** (mb4) / 1,007 (cpu mb32) | 689 (cuda mb32) |

- `update()` now runs BPTT batched over all chunks of a minibatch (`chunk_eval`, 32 GRU
  iterations per minibatch instead of 8,192 per update; NodeMLP + value head batched
  over (B, N)). The identity test now verifies this exact production path:
  max_logp_diff 0.0, zero_step_kl 0.0, zero_step_clipfrac 0.0, max_value_diff 5.96e-08.
- Azure-Train traces: all 67 arrays preloaded into RAM at `ProceduralEnvGen.__init__`
  (`azure_train_traces_preloaded_in_ram=67`) - zero CSV reads during training.
- Real CUDA path: `--device auto|cpu|cuda` (auto uses cuda when available), model
  and all PPO tensors moved to the device, `[device]` startup line, and
  `v2/tests/test_device_safety.py` PASS (static: PopArt carries no torch state, no
  unmoved torch allocations; runtime: chunk_eval forward+backward on cuda with all
  gradients on cuda:0 and finite). Honest note: for this tiny model the GPU is
  launch-overhead-bound (8-9 s/update at MB=4 vs 2.5 s CPU); at MB=32 CUDA is 0.69-0.93k
  sps vs 1.01k CPU. CUDA is real and audited, not a no-op.
- Phase-1 gates 1/2/3/5/7 re-run: all PASS (7.1e-15 V1 parity), 11/11 V1 SHA-256 unchanged.
- Canary v5 was NOT pushed: canary v4 is still running and the runner's canary
  argument surface (--total-steps/--resume-smoke-steps) is not implemented yet.
- 5-condition launch gate: condition 1 FAIL (no completed canary receipt),
  condition 2 PASS (CUDA path + device audit + identity), conditions 3-4 UNKNOWN,
  condition 5 PASS. GPU pilot HELD, 0.0 GPU hours spent.

## 12. V2-Phase 2G receipts (runner CLI, mb=32 geometry, canary-fast)

- `run_pilot_single_proc.py` now exposes the full surface: `--total-steps`,
  `--resume-smoke-steps` (same-process resume, no second JIT), `--num-envs`,
  `--rollout-steps`, `--seq-len`, `--num-minibatches` (mapped to
  `chunks_per_minibatch = (T/seq)*E/num_minibatches` = 32 here), `--train-episode-ticks`,
  `--eval-every`, `--val-fast-subset`, `--max-wall-hours`, `--health-abort-step`,
  `--device`, `--output-dir`; writes `canary_receipt.json` with the 7-phase timing dict.
- Local E=32 / mb=32 verification (`v2/runs/g2g_local/canary_receipt.json`):
  8,192 -> 12,288 resume PASS, median approx_kl 0.0007-0.0033, clipfrac <= 0.031,
  0 NaNs, best-export parity ~5e-8, steady_state_total_sps 122-197 at E=32.
- `proc_gen_reset_s` hotspot fixed: MMPP/IoT regimes vectorized (geometric run
  fills / burst slicing); generator 32x2000 went from ~13-14 s to **0.92 s**.
- Fast single-process canary pushed to `mytham/shadownet-v2-canary-fast`
  (`enable_gpu: false`, 0 GPU hours) calling the runner with
  `--total-steps 16384 --resume-smoke-steps 4096 --num-envs 32 --rollout-steps 128
  --seq-len 32 --num-minibatches 4 --train-episode-ticks 2000 --eval-every 8192
  --val-fast-subset --device cpu`. Status at report time: RUNNING (no receipt yet).
- 5-condition gate: 1 FAIL (no completed canary receipt), 2 PASS (CUDA path +
  device-safety audit + identity), 3-4 UNKNOWN, 5 PASS (commit 83d838a by
  datnguyentien2006, 11/11 V1 unchanged). Pilot HELD, 0.0 GPU hours spent.
