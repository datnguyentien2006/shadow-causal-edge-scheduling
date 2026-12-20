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
