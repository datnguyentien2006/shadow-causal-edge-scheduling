# V2.2c Physics Identifiability Audit — Wave-2 Synthesis and 3-Path Ruling

**Agent:** `bf-qa-audit` (read-only, `edit:deny`) · **Date:** 2026-12-26
**Status:** synthesis of on-disk Wave-1 receipts only; 0 files written, 0 edits, no re-runs, no locked-split access.
**Blocker:** `edit:deny` -> both deliverables (this document and `v2/reports/v22c_physics_identifiability_receipt.json`) were returned verbatim in the reply for the primary agent to write. No temp copy saved.

**Sources (read directly with `.venv_rl\Scripts\python.exe`, `json.load`; sha256 recomputed):**

| receipt | bytes | sha256 |
|---|---|---|
| `v2/reports/v22c_audit_m1_obs_and_gen.json` | 53035 | `3e0c7baa00f08b9a6292334ed6543a40eb279f63680ac5690243bc1674b5a728` |
| `v2/reports/v22c_audit_m2_physics.json` | 101813 | `c27262185dfe5242434856fddc0ae0de24ab3712a5ad8a0847181e847aa2e091` |
| `v2/reports/v22c_audit_m3_identifiability.json` | 127100 | `3071910833c2630e90cb26580f9ed660aa876de45bc69a483ae49b2fb4430c15` |

All numbers below were recomputed from those receipts; episode-weighted stratum aggregates were recomputed from `datasets[*].strata[*].physical` weighted by `n`. Rounded to 3–4 decimals for display; exact floats remain in the receipts.

---

## (a) Two-wave execution record, deviations, edits, hashes

| artifact | wall_s | RSS peak (MB) | work | edits | notes |
|---|---|---|---|---|---|
| M1 Track1 obs+gen (`bf-work-research`) | **841** (incl. reading) | not recorded | 80 Val dirs structural read; 16 Train-B eps x 3 arms | 0 | `wall_s` includes interleaved file-reading/tool time; timed sub-steps sum to 169.88 s (18.84 + 37.98 + 110.06 + 3.0). Wrote only `%TEMP%\opencode\...` |
| M2 Track2 physics (`bf-work-research`) | **634.11** (exec 631.09; 4 workers; shards 629.6/561.4/575.5/569.8) | **701.53 per worker** (701.5/585.2/675.3/653.9) | 334 episodes, 1526 rollouts | 0 | **Deviation: RSS > 450 MB target** (receipt `provenance.memory.note`: 6.8e6-arrival restored N32 episode needs up to ~1.15 GB in isolation; bounded, `EmptyWorkingSet` trimmed, no leak); wall > 10 min |
| M3 Track3 identifiability (`bf-work-impl-b`) | **129.18** (labels 0.37, rpq_obs 97.14, forensics 20.62, probes 10.99) | **379.4** | 48 probe results, 24 causal-oracle variants, 16-slot forensics | 0 | `torch_imported:false`; guards `locked_splits_accessed:false`, `edits_to_existing_files:0`, `training_updates:0` |
| **Wave total** | **1604.29** | — | — | **0 tracked edits** | 5 new artifacts (3 receipts + 2 test scripts) |

**Validation (M2):** full-160 RPQ SLA `CondA 40.71116836056769 / CondB 48.07738619960912 / N32 44.73150503117681 / overall 44.39427728008841` vs `v212_audit_m2a_m3` reference — diffs `7.11e-15 / -7.11e-15 / -7.11e-15 / 0.0`, `tolerance 0.001`, `pass:true`; per-slot max abs diff `0.0` for RPQ and all 4 static arms; `condA_rpq_equals_rb0_max_abs_sla_diff 0.0`; `conservation_err_max_all 0.0`; extra probes `expand_ts_parity` max diff 0.0, `rt8_condA_rpq_eq_rb0` abs diff 0.0.

**Edit isolation:** `git status --porcelain` lists 133 pre-existing dirty/untracked paths (working tree dirty from earlier phases, e.g. `v2/env/shadow_observer.py`, `v2/gen/procedural_gen.py`, `v2/train/*`). Checking `LastWriteTime` inside the Wave-1 window 09:31–10:20 shows only the 5 new Wave-1 artifacts: `v22c_audit_m1_obs_and_gen.json` 09:46:12, `audit_v22c_m3_identifiability.py` 09:48:45, `v22c_audit_m3_identifiability.json` 09:52:01->09:51:01, `audit_v22c_m2_physics_8strata.py` 10:13:07, `v22c_audit_m2_physics.json` 10:15:00. **0 tracked files modified in the window.**

**Hash verification:** M3 `provenance.inputs` lists 13 artifacts (5 report JSONs, 2 checkpoints, 6 source files); recomputed sha256 + byte size matched **13/13**. M3 script `75023` bytes, sha256 `53edf752...a08430` matched. The dispatch's "11/11 SHA" string does not exist in any on-disk receipt; 13/13 is the verifiable count (see R4).

**Test-set lock:** M2 `data_sources.locked_splits_opened: []`; M3 `guards.locked_splits_accessed:false` with `forbidden_tokens` list; M1 read `val_*` dirs only with `FORBIDDEN_TOKENS` in `eval_val_v2.py:34`. Receipts inspected, not re-run.

---

## (b) Track 1 — observation inventory, answers, and generation divergence

### b.1 Schema (verified in receipt M1 `obs_inventory.schema_verified`)
`G_DIM = 18` (g0..g17), `x_local = 10` (x0..x9), `z_ctx = 12`, `node_mlp_in = 22`, `GRU h = 32`, `node h = 24`, `RESID_SCALE = 1.0`, `rb ∈ [0, 0.45]`. **The task text assumed 16 globals (g0..g15); the code and receipt have 18** (g16, g17 are real GRU inputs).

### b.2 Global features g0..g17
| idx | name | formula / norm | meaning |
|---|---|---|---|
| 0 | mean_occ | mean((sh_qn+sh_qb)/b_cap), `_clip10` | mean edge-buffer occupancy; 0 when unbounded |
| 1 | max_occ | max occ | worst-edge occupancy |
| 2 | std_occ | std occ | occupancy spread |
| 3 | mean_qn_norm | mean log1p(qn/1200) | fresh-queue magnitude |
| 4 | mean_qb_norm | mean log1p(qb/1200) | backfill magnitude |
| 5 | std_qn_norm | std log1p(qn) | fresh heterogeneity |
| 6 | std_qb_norm | std log1p(qb) | backfill heterogeneity |
| 7 | growth_n | mean Δsh_qn per macro | snapshot dQn |
| 8 | growth_b | mean Δsh_qb per macro | snapshot dQb |
| 9 | frac_silent | share of edges last report >5 ticks | report staleness share |
| 10 | log_B_cap_norm | clip(log1p(b_cap)/log1p(8000),0,1) | **only finite-vs-unbounded indicator; 0.84566 for b_cap=2000** |
| 11 | log_N_norm | log(max(1,N))/log(100) | active-edge count (N6 0.389, N32 0.753) |
| 12 | hat_delay_norm | EMA(0.05) mean_lag/30 | control-plane staleness; 0 in Cond A |
| 13 | hat_delay_jitter | EMA(0.05) |jitter|/30 | staleness jitter |
| 14 | hat_loss_rate | EMA(0.05) missing/expected (>10 ticks) | stale-heartbeat loss proxy; **also rb_base OR-trigger (g14>0.001)** |
| 15 | hat_sink_ratio | EMA(0.05) deliveries / (tick*120) | env-wide coarse delivery ratio (not per-edge; tokens_cum synthetic) |
| 16 | silent_duration_max_norm | max(tick−last_recv)/300 | longest edge silence |
| 17 | mean_age_b_norm | mean log1p(age_b + silent·DT)/4 | staleness-corrected backfill head age |

### b.3 Node features x0..x9 (per edge)
`x0` log1p(Qn/1200); `x1` log1p(Qb/1200); `x2` occ (eval override `clip(sh_qb/b_cap,0,2)`, 0 unbounded); `x3` ΔQn; `x4` ΔQb; `x5` log1p(head fresh age)/4; `x6` log1p(head back age)/4; `x7` (tick−last_recv)/300; `x8` **MISMATCH** — implemented `sh_qn_i/max(1,tick)` instead of CONTRACT's per-report arrival-rate delta (`CONTRACT.md:46` vs `shadow_observer.py:172`), so effectively no arrival-rate feature; `x9` rel occupancy z-score (0 when b_cap==0).

### b.4 Answers
**(a) Finite buffer:** `g10` is the only exact indicator (`g10==0.0 <-> b_cap==0`); indirect: g0,g1,g2,x2,x9 and `rb_base`'s `finite = g10>1e-6` branch. No other feature depends on b_cap.
**(b) Derated vs faulty:** **no feature separates the capacity mode or encodes capacity at all** — no C_t, no capacity fraction, no rho, no outage flag. Only indirect queue-level families (occupancy, magnitudes, spread, growth, ages, per-edge queues) and telemetry-staleness families (silence, delay/jitter, stale-loss EMA). The label exists only in env arrays/metadata (`vec_edge_env.py:311` emits only a Cond B `regime_label`).
**(c) Omitted causal signals (12 items):** raw integer B_cap (only log g10); C_t service capacity; per-edge arrival rates; live dQ/dt; true/believed link-state and down duration (`sh_believed_up` never read); mean per-edge queue delay; packets in flight; grant rate / token utilisation; per-edge cumulative fresh-undelivered pressure; admission/TTL drop counts; episode time / phase index; explicit condB label (only via g10).

### b.5 Train-B vs Val-B generation divergences (M1 `train_vs_val_b_diff`)
| axis | Val-B (80 slots) | Train RT-8-B | Train Restored-97-B | divergence? |
|---|---|---|---|---|
| realized rho | target 0.75; measured 0.814 (derated) / 0.918 (faulty) [0.752–1.245] | rho ~ U[0.55,1.35] drawn independent of arrivals + derate; probe mean 1.239 (0.753–1.734), 58% ticks rho>1 | same U[0.55,1.35] + phases; probe rho 0.753–1.575 | **YES (rank 1)** |
| capacity trajectory | ≤2 changes/ep, 3000-tick plateaus | 8 blocks of 819 ticks + 2–6 spikes of 20–180 ticks to 0.10–0.45 (15% 0.03–0.10) | 2–4 random phases, global floor mult ≥ 0.65 | **YES** |
| capacity range | faulty worst cap_frac 0.375, q05 0.691, frac ticks <0.80 = 0.59; never 0 | faulty C_min/mean 0.119 (N32) / 0.170 (N6); deep short dips | faulty band min/max in [0.65,0.75); C_min/mean 0.756 (N32) / 0.749 (N6); floor 0.65 | **YES** |
| b_cap | 2000 constant (beta 111 N6 / 593 N32) | 69..891 (median 284, mean 329) | 38..1814 (median 238, mean 259) | **YES (g10 0.846 vs 0.573–0.818)** |
| faulty label | data-driven object | assigned by mode | derived `min/max < 0.75` on floored trajectory | **YES** |
| outage duty | 8.87% N6 / 9.04% N32 (Irish 5G val pool) | 15.6–23.4% (61 strata means 15.6–20.5%), 67 train traces rolled | 17.8–23.4% | **YES** |
| telemetry knobs | delay 3, loss 2, grant 1, coupled_stall True | identical | identical | **NO (excluded)** |
| arrivals_back | absent (single stream) | zeros | zeros | **NO (excluded)** |

**7 ranked hypotheses (M1):** 1 rho (high); 2 outage duty (strongest single correlate on its 16-ep sample, corr(d,down_frac) −0.529); 3 b_cap/beta (medium); 4 faulty-band geometry/timescale (medium); 5 trajectory granularity (low-medium); 6 telemetry (excluded, same code path); 7 arrivals_back (excluded, zeros both).

**M1 probe (n=16):** d = SLA(rb0) − SLA(RPQ) = −0.951 (sd 5.66, median −1.453, frac rb0 better 0.688; RT-8 8 eps +0.305, restored 8 eps −2.208); state means rho 1.239, frac_overload 0.58, down_frac 0.186, cap_min_frac 0.632, b_cap mean 323.

---

## (c) Track 2 — master physics and SLA sweep (334 episodes, 1526 rollouts)

Arms: `rb0.0`, `rb0.10`, `rpq` (= `rb_base_np(obs_from_env)`), `rb0.20`, `rb0.35`. Cond A: `b_cap=0`, `g10=g14=0` => `rb_base==0` identically (RPQ==rb0, verified 0.0 diff).

### c.1 Physical columns per stratum (episode means)

**Val160** (n=160; 8 strata x 20)
| stratum | n | b_cap | peak_qb/bcap | rho | C_min/mean | outage | g14 | rpq_mean_rb | rpq_P0 |
|---|---|---|---|---|---|---|---|---|---|
| N6_derated_A | 20 | 0.0 | n/a | 0.814 | 0.969 | 0.089 | 0.0000 | 0.000 | 1.0000 |
| N6_derated_B | 20 | 2000.0 | 1.758 | 0.814 | 0.969 | 0.089 | 0.0745 | 0.157 | 0.2234 |
| N6_faulty_A | 20 | 0.0 | n/a | 0.918 | 0.905 | 0.089 | 0.0000 | 0.000 | 1.0000 |
| N6_faulty_B | 20 | 2000.0 | 1.333 | 0.918 | 0.905 | 0.089 | 0.0745 | 0.147 | 0.2234 |
| N32_derated_A | 20 | 0.0 | n/a | 0.815 | 0.969 | 0.090 | 0.0000 | 0.000 | 1.0000 |
| N32_derated_B | 20 | 2000.0 | 1.815 | 0.815 | 0.969 | 0.090 | 0.0759 | 0.192 | 0.0038 |
| N32_faulty_A | 20 | 0.0 | n/a | 0.918 | 0.905 | 0.090 | 0.0000 | 0.000 | 1.0000 |
| N32_faulty_B | 20 | 2000.0 | 1.639 | 0.918 | 0.905 | 0.090 | 0.0759 | 0.188 | 0.0038 |

**Train_RT8** (n=128; 8 strata x 16; full RT-8 B half from 67 allowlisted train traces)
| stratum | n | b_cap | peak_qb/bcap | rho | C_min/mean | outage | g14 | rpq_mean_rb | rpq_P0 |
|---|---|---|---|---|---|---|---|---|---|
| N6_derated_A | 16 | 0.0 | n/a | 1.100 | 0.953 | 0.157 | 0.0000 | 0.000 | 1.0000 |
| N6_derated_B | 16 | 329.2 | 1.771 | 1.205 | 0.953 | 0.161 | 0.1347 | 0.175 | 0.0109 |
| N6_faulty_A | 16 | 0.0 | n/a | 1.193 | 0.128 | 0.206 | 0.0000 | 0.000 | 1.0000 |
| N6_faulty_B | 16 | 305.4 | 1.945 | 1.147 | 0.170 | 0.170 | 0.1418 | 0.168 | 0.0107 |
| N32_derated_A | 16 | 0.0 | n/a | 1.035 | 0.956 | 0.189 | 0.0000 | 0.000 | 1.0000 |
| N32_derated_B | 16 | 358.2 | 3.084 | 1.137 | 0.955 | 0.195 | 0.1628 | 0.205 | 0.0023 |
| N32_faulty_A | 16 | 0.0 | n/a | 1.266 | 0.159 | 0.171 | 0.0000 | 0.000 | 1.0000 |
| N32_faulty_B | 16 | 323.2 | 3.795 | 1.146 | 0.119 | 0.181 | 0.1517 | 0.202 | 0.0022 |

**Train_Restored97B** (n=46; 16+16+4+10 manifest-order first ≤16 per stratum; Cond B only)
| stratum | n | b_cap | peak_qb/bcap | rho | C_min/mean | outage | g14 | rpq_mean_rb | rpq_P0 |
|---|---|---|---|---|---|---|---|---|---|
| N6_derated_B | 16 | 271.8 | 2.045 | 1.039 | 0.954 | 0.210 | 0.2021 | 0.183 | 0.0099 |
| N6_faulty_B | 16 | 256.6 | 1.984 | 1.147 | 0.749 | 0.234 | 0.1972 | 0.180 | 0.0096 |
| N32_derated_B | 4 | 507.2 | 3.401 | 1.102 | 0.840 | 0.189 | 0.1619 | 0.201 | 0.0021 |
| N32_faulty_B | 10 | 144.7 | 3.175 | 1.071 | 0.756 | 0.178 | 0.1500 | 0.193 | 0.0021 |

### c.2 SLA sweep (5 arms) and deltas per stratum

**Val160**
| stratum | rb0.0 | rpq | rb0.10 | rb0.20 | rb0.35 | Δ rb0−RPQ | frac rb0 beats | Δ rb0.20−RPQ |
|---|---|---|---|---|---|---|---|---|
| N6_derated_A | 13.725 | 13.725 | 14.032 | 14.658 | 14.564 | +0.000 | 0.000 | +0.933 |
| N6_derated_B | 35.538 | 26.846 | 30.179 | 27.893 | 27.884 | **+8.692** | 0.000 | +1.047 |
| N6_faulty_A | 69.448 | 69.448 | 77.685 | 81.841 | 82.555 | +0.000 | 0.000 | +12.393 |
| N6_faulty_B | 70.701 | 66.210 | 68.014 | 66.675 | 67.272 | **+4.492** | 0.200 | +0.465 |
| N32_derated_A | 9.099 | 9.099 | 10.042 | 10.674 | 10.985 | +0.000 | 0.000 | +1.575 |
| N32_derated_B | 72.853 | 29.753 | 32.871 | 30.327 | 31.509 | **+43.100** | 0.000 | +0.574 |
| N32_faulty_A | 70.573 | 70.573 | 80.539 | 82.940 | 83.451 | +0.000 | 0.000 | +12.367 |
| N32_faulty_B | 93.819 | 69.501 | 71.416 | 69.985 | 71.648 | **+24.319** | 0.200 | +0.484 |
| **pooled B** | **68.228** | **48.077** | 50.620 | 48.720 | 49.578 | **+20.150** | **0.100** | +0.643 |
| pooled A | 40.711 | 40.711 | 45.575 | 47.528 | 47.889 | 0.000 | 0.000 | +6.817 |
| overall | 54.470 | 44.394 | 48.097 | 48.124 | 48.734 | +10.075 | — | — |

**Train_RT8**
| stratum | rb0.0 | rpq | rb0.10 | rb0.20 | rb0.35 | Δ rb0−RPQ | frac rb0 beats | Δ rb0.20−RPQ |
|---|---|---|---|---|---|---|---|---|
| N6_derated_A | 137.298 | 137.298 | 157.936 | 172.410 | 187.221 | +0.000 | 0.000 | +35.112 |
| N6_derated_B | 104.273 | 104.188 | 103.743 | 104.282 | 111.319 | +0.085 | 0.500 | +0.095 |
| N6_faulty_A | 166.982 | 166.982 | 202.626 | 223.065 | 253.213 | +0.000 | 0.000 | +56.083 |
| N6_faulty_B | 111.892 | 98.331 | 104.430 | 104.596 | 104.921 | +13.560 | 0.250 | +6.265 |
| N32_derated_A | 53.586 | 53.586 | 73.798 | 96.934 | 116.727 | +0.000 | 0.000 | +43.348 |
| N32_derated_B | 95.778 | 97.151 | 93.191 | 95.145 | 97.860 | **−1.373** | **0.688** | **−2.006** |
| N32_faulty_A | 175.477 | 175.477 | 225.987 | 260.772 | 276.582 | +0.000 | 0.000 | +85.295 |
| N32_faulty_B | 95.513 | 95.744 | 93.316 | 94.610 | 96.517 | **−0.231** | 0.500 | **−1.135** |
| **pooled B** | **101.864** | **98.854** | 98.670 | 99.658 | 102.654 | **+3.010** | **0.484** | +0.805 |
| pooled A | 133.336 | 133.336 | 165.087 | 188.295 | 208.436 | 0.000 | 0.000 | **+54.959** |
| overall | 117.600 | 116.095 | 131.878 | 143.977 | 155.545 | +1.505 | — | — |

**Train_Restored97B** (all Cond B)
| stratum | rb0.0 | rpq | rb0.10 | rb0.20 | rb0.35 | Δ rb0−RPQ | frac rb0 beats | Δ rb0.20−RPQ |
|---|---|---|---|---|---|---|---|---|
| N6_derated_B | 115.336 | 102.257 | 115.248 | 115.512 | 119.224 | +13.079 | 0.3125 | +13.255 |
| N6_faulty_B | 113.031 | 109.343 | 113.536 | 113.530 | 113.761 | +3.688 | 0.3125 | +4.187 |
| N32_derated_B | 89.424 | 93.335 | 89.721 | 91.505 | 94.061 | **−3.911** | **1.000** | −1.830 |
| N32_faulty_B | 98.153 | 98.779 | 97.527 | 98.236 | 99.139 | **−0.626** | **0.600** | −0.543 |
| **pooled B** | **108.546** | **103.190** | 108.580 | 108.979 | 110.770 | **+5.356** | **0.435** | +5.790 |

### c.3 Sign-flip localisation (M2 `conclusion.sign_flip_localization`)
- Rule: stratum Cond-B flip iff `delta_rb0_vs_RPQ < 0` OR `frac_rb0_beats_rpq > 0.5`.
- Val160 flips: **none**. Train_RT8 flips: **N32_derated_B, N32_faulty_B**. Train_Restored97B flips: **N32_derated_B, N32_faulty_B**. `flip_is_N32_only: true`.
- Pooled Cond-B means stay RPQ-positive in both train sources (+3.010 / +5.356) only because N6-B strata remain positive; the **N32-B strata flip in both sources**.

### c.4 N32-B episode-weighted physical mismatch (episode-weighted, 40 / 32 / 14 slots)
| column | Val160 | Train_RT8 | Train_Restored97B |
|---|---|---|---|
| b_cap_mean | 2000.0 | 340.72 | 248.29 |
| peak_qb_over_bcap_mean | 1.7268 | 3.4396 | 3.2394 |
| realized_rho_mean | 0.8663 | 1.1418 | 1.0801 |
| C_t_min_over_mean | 0.9369 | 0.5372 | 0.7802 |
| — faulty strata | 0.9045 | 0.1191 | 0.7561 |
| — derated strata | 0.9693 | 0.9554 | 0.8404 |
| outage_frac | 0.0904 | 0.1880 | 0.1807 |
| g14_mean | 0.0759 | 0.1572 | 0.1534 |
| rpq_mean_rb | 0.1903 | 0.2033 | 0.1956 |
| rpq_P0_frac | 0.0038 | 0.0022 | 0.0021 |

N6-B contrast (no flip): b_cap 2000 vs 317.28 / 264.19; rho 0.8660 vs 1.1758 / 1.0929; peak_qb/bcap 1.5456 vs 1.8576 / 2.0145; g14 0.0745 vs 0.1382 / 0.1997.

**Cond-A comparison:** b_cap 0 both; g14 0; rpq==rb0; `b_cap=0 both; delta_rb0_vs_RPQ 0.0 both`. But realized rho Val-A 0.8661 vs RT8-A **1.1484**, C_min/mean 0.9369 vs 0.5490, outage 0.0895 vs 0.1806, and **delta_rb020 Val-A +6.817 vs RT8-A +54.959 (frac rb0.20 beats 0.3375 vs 0.0469)** — a second, larger domain error: Train-A is overloaded (rho 1.035–1.266) so any positive rb costs 35–85 pts there, vs 0.9–12.4 on Val-A.

### c.5 Pillar mechanisms (fresh/back/plr_total/undel)
- Val-B: rb0 has fresh 0.87–21.94, back 3.37–21.36, plr 6.05–14.62, undel 25.25–41.02; RPQ trades to fresh 8.89–44.89, back 1.00–1.15, plr 1.93–10.93, undel 8.25–12.52.
- Train-B N32: rb0 has fresh **1.48–2.23**, back 4.48–4.86, plr **45.0–45.7**, undel 43.8; RPQ has fresh 10.84–11.68, back 0.46–0.47, plr **43.7–44.8**, undel 40.2–40.7. Under train-B the undel pillar barely moves (43.8 → 40.2) because the pool is overloaded and the back queue never drains; RPQ's fresh-pillar increase in a near-saturated system is not repaid.

### c.6 Driver identification
Rank-1 reported driver is realized utilization rho (Val target 0.75 -> realized 0.81/0.92 with slack; Train rho ~U[0.55,1.35] independent of arrivals times derate multipliers -> realized >1 at 58% of ticks). It acts together with: b_cap 2000 vs 329/259 (6x tighter admission on train, peak_qb/bcap 1.73 vs 3.44/3.24), outage duty ~9% vs ~18–21%, and the capacity trajectory family (Val 3000-tick plateaus with sustained faulty depth 0.375–0.9; train short 20–180-tick spikes to 0.03–0.45 or a 0.65 floor). The same rho error on Cond-A produces the +55 vs +7 rb0.20 penalty. Telemetry and backfill-arrival stream are excluded (identical). M1's 16-episode correlates (down_frac −0.529) are consistent but the full-strata evidence is M2's.

### c.7 Discrepancy R1 (resolved)
M1 receipt states "*the SIGN FLIPS in every stratum relative to Val-B*" and reports 16-episode by-stratum `mean_d` of −0.061 / −1.709 / −1.322 / −0.711. M2 full strata: RT8-B N6_derated_B **+0.085** (frac .500), N6_faulty_B **+13.560** (frac .250); Restored-B N6_derated_B **+13.079** (frac .3125), N6_faulty_B **+3.688** (frac .3125) — N6-B strata do **not** flip. M1's 16-episode subset (RT-8 j00/j01 + first-two restored per stratum, `frac_episodes_rb0_better 0.688`) is not representative; M2 (334 episodes, 1526 rollouts) supersedes it. Both agree on Val-B +20.150, N32-B flipping in both sources, pooled train-B near zero, and the physical mismatches. The Wave-2 report does not repeat the M1 over-generalisation.

---

## (d) Track 3 — identifiability probes, causal oracle, collapse forensics

Method: 160 Val slots, 80 episode groups, 5-fold GroupKFold OOF; views V1 single tick (48-d, 1600 rows), V2 early summary (144-d, 160 rows), V3 running decisions (144-d, 160 rows), V3 final episode (144-d, 160 rows); models logistic / ridge / MLP(32). Labels are evaluation-only oracle metadata, never probe inputs. RPQ rerun cross-check: SLA max abs diff vs v212 `0.0`; mean rb vs v211 POC `2.97e-15`.

### d.1 Full probe table (48 results, OOF, slot-averaged)
| task | view | model | AUC | F1 | within-A | within-B | top-5 features |
|---|---|---|---|---|---|---|---|
| y_cond | V1_single_tick | logistic | 1.0000 | 1.0000 | n/a | n/a | g10, x_std_9, x_max_9, g15, x_max_4 |
| y_cond | V1_single_tick | mlp32 | 1.0000 | 1.0000 | n/a | n/a | g10, x_std_9, x_std_1, g15, x_max_9 |
| y_cond | V2_early_summary | logistic | 1.0000 | 1.0000 | n/a | n/a | max__x_max_4, mean__g10, max__g10, std__x_max_4, mean__x_std_9 |
| y_cond | V2_early_summary | mlp32 | 1.0000 | 1.0000 | n/a | n/a | mean__g16, std__x_max_6, max__g6, mean__x_std_3, mean__x_std_1 |
| y_cond | V3_running_decisions | logistic | 1.0000 | 1.0000 | n/a | n/a | mean__g10, max__g10, max__x_max_4, std__x_max_4, std__x_std_9 |
| y_cond | V3_running_decisions | mlp32 | 1.0000 | 1.0000 | n/a | n/a | max__g10, mean__g10, mean__g16, std__x_max_6, mean__g8 |
| y_cond | V3_final_episode | logistic | 1.0000 | 1.0000 | n/a | n/a | max__x_max_4, max__g10, last__g10, mean__g10, max__x_std_9 |
| y_cond | V3_final_episode | mlp32 | 1.0000 | 1.0000 | n/a | n/a | mean__g16, last__x_max_6, last__x_max_8, max__g6, mean__x_std_3 |
| y_regime | V1_single_tick | logistic | 0.7498 | 0.6721 | 0.7625 | 0.7488 | x_mean_5, g2, x_mean_0, g3, g1 |
| y_regime | V1_single_tick | mlp32 | 0.8503 | 0.6984 | 0.8338 | 0.8625 | g15, x_mean_5, x_std_3, g5, x_mean_9 |
| y_regime | V2_early_summary | logistic | 0.7778 | 0.6763 | 0.7856 | 0.7719 | mean__g8, mean__g15, max__g15, max__g7, max__x_mean_5 |
| y_regime | V2_early_summary | mlp32 | 0.7898 | 0.6901 | 0.7844 | 0.7900 | mean__g15, mean__g8, max__g7, max__x_std_3, std__x_max_3 |
| y_regime | V3_running_decisions | logistic | 0.7983 | 0.6950 | 0.7744 | 0.8188 | max__x_mean_5, max__g1, std__x_mean_5, mean__x_std_4, max__g7 |
| y_regime | V3_running_decisions | mlp32 | 0.8367 | 0.7273 | 0.8156 | 0.8525 | mean__x_mean_9, std__x_mean_5, max__g15, max__x_mean_5, std__g15 |
| y_regime | V3_final_episode | logistic | 0.7689 | 0.7092 | 0.7631 | 0.7769 | max__x_mean_5, max__x_std_4, max__x_max_5, max__g17, max__x_mean_6 |
| y_regime | V3_final_episode | mlp32 | 0.8063 | 0.7222 | 0.7875 | 0.8163 | max__x_std_5, mean__x_mean_9, max__x_std_4, mean__g7, max__x_mean_5 |
| y_need_higher_rb | V1_single_tick | logistic | 0.9599 | 0.7143 | 0.8983 | 0.9855 | x_mean_2, x_max_9, x_max_1, g17, x_mean_8 |
| y_need_higher_rb | V1_single_tick | mlp32 | 0.9569 | 0.8205 | 0.8904 | 0.9855 | x_std_4, x_max_1, g11, x_std_5, g8 |
| y_need_higher_rb | V2_early_summary | logistic | 0.9619 | 0.8372 | 0.9312 | 0.9783 | max__x_max_1, std__x_max_1, mean__x_max_1, max__g8, max__g11 |
| y_need_higher_rb | V2_early_summary | mlp32 | 0.9570 | 0.8315 | 0.9141 | 0.9835 | std__x_max_6, mean__x_max_1, max__x_std_6, max__x_mean_1, mean__x_std_1 |
| y_need_higher_rb | V3_running_decisions | logistic | 0.9612 | 0.8354 | 0.9371 | 0.9789 | std__x_max_1, mean__x_max_1, std__x_std_5, max__x_max_6, mean__x_mean_3 |
| y_need_higher_rb | V3_running_decisions | mlp32 | 0.9517 | 0.8101 | 0.9213 | 0.9802 | mean__x_mean_3, max__x_max_3, mean__x_mean_9, std__x_max_3, mean__g15 |
| y_need_higher_rb | V3_final_episode | logistic | 0.9620 | 0.8462 | 0.9273 | 0.9829 | last__x_max_6, mean__x_max_1, last__x_std_4, last__g15, mean__x_std_1 |
| y_need_higher_rb | V3_final_episode | mlp32 | 0.9626 | 0.8354 | 0.9371 | 0.9776 | last__x_max_6, last__x_std_6, mean__x_max_1, mean__x_mean_3, last__x_mean_4 |
| y_need_lower_rb | V1_single_tick | logistic | 0.9223 | 0.1111 | n/a | 0.8389 | g10, x_mean_6, x_std_2, x_max_2, g8 |
| y_need_lower_rb | V1_single_tick | mlp32 | 0.9440 | 0.2727 | n/a | 0.8740 | g15, g10, x_mean_9, g11, g14 |
| y_need_lower_rb | V2_early_summary | logistic | 0.9323 | 0.4375 | n/a | 0.8477 | std__x_std_4, std__x_max_9, std__x_mean_3, max__g9, max__x_std_4 |
| y_need_lower_rb | V2_early_summary | mlp32 | 0.9353 | 0.4000 | n/a | 0.8545 | mean__x_max_9, max__x_mean_3, max__g9, mean__x_mean_9, max__x_std_6 |
| y_need_lower_rb | V3_running_decisions | logistic | 0.9536 | 0.6452 | n/a | 0.8955 | max__g15, mean__g15, mean__x_mean_8, max__x_max_8, mean__x_max_2 |
| y_need_lower_rb | V3_running_decisions | mlp32 | 0.9627 | 0.5806 | n/a | 0.9160 | mean__x_mean_9, std__x_mean_9, max__x_max_8, mean__x_std_3, max__x_mean_9 |
| y_need_lower_rb | V3_final_episode | logistic | 0.9062 | 0.5161 | n/a | 0.8213 | last__g2, max__x_mean_3, mean__g7, last__x_std_2, last__x_mean_9 |
| y_need_lower_rb | V3_final_episode | mlp32 | 0.9293 | 0.5000 | n/a | 0.8467 | mean__g7, mean__g16, mean__x_mean_9, max__x_mean_3, last__x_max_6 |
| y_delta | V1_single_tick | mlp32 | 0.8462 | 0.6433 | 0.7881 | 0.8423 | x_std_5, g15, x_std_1, g11, x_mean_5 |
| y_delta | V1_single_tick | ridge | 0.8021 | 0.6424 | 0.7831 | 0.8145 | x_std_9, x_std_2, x_mean_5, x_mean_2, x_std_4 |
| y_delta | V2_early_summary | mlp32 | 0.8360 | 0.6452 | 0.8309 | 0.7702 | std__x_max_6, max__g15, std__x_mean_5, max__g7, max__x_std_6 |
| y_delta | V2_early_summary | ridge | 0.7803 | 0.6026 | 0.8134 | 0.6187 | mean__x_std_4, max__g8, max__x_std_3, max__x_mean_4, std__g8 |
| y_delta | V3_running_decisions | mlp32 | 0.8693 | 0.6839 | 0.8631 | 0.8584 | std__x_max_6, max__g7, max__g15, std__x_std_5, mean__x_mean_3 |
| y_delta | V3_running_decisions | ridge | 0.7943 | 0.6341 | 0.8213 | 0.7177 | std__x_std_5, mean__x_max_1, mean__x_max_6, std__g0, std__g17 |
| y_delta | V3_final_episode | mlp32 | 0.8420 | 0.6415 | 0.8881 | 0.7213 | last__x_max_6, last__x_max_8, max__x_std_3, last__x_std_6, last__x_mean_9 |
| y_delta | V3_final_episode | ridge | 0.8152 | 0.6497 | 0.8425 | 0.7249 | mean__x_max_1, last__x_max_6, mean__x_mean_4, last__x_mean_8, mean__x_max_6 |
| y_rb_delta | V1_single_tick | mlp32 | 0.6813 | 0.6957 | 0.7488 | 0.7590 | x_std_1, g15, x_std_3, g16, x_max_7 |
| y_rb_delta | V1_single_tick | ridge | 0.7153 | 0.7297 | 0.8375 | 0.7762 | x_std_2, g17, x_mean_6, g13, x_mean_2 |
| y_rb_delta | V2_early_summary | mlp32 | 0.7214 | 0.7053 | 0.8647 | 0.6013 | std__x_max_6, std__x_max_8, mean__g16, mean__x_std_3, mean__x_std_1 |
| y_rb_delta | V2_early_summary | ridge | 0.7316 | 0.6837 | 0.8172 | 0.7139 | mean__x_std_4, max__x_max_1, std__x_std_5, max__g15, mean__g8 |
| y_rb_delta | V3_running_decisions | mlp32 | 0.7588 | 0.7292 | 0.8406 | 0.7992 | std__x_max_8, std__x_max_6, mean__x_std_3, mean__g16, max__g5 |
| y_rb_delta | V3_running_decisions | ridge | 0.7296 | 0.7122 | 0.8213 | 0.7276 | max__x_max_6, std__x_max_6, std__x_std_5, std__x_max_1, mean__g14 |
| y_rb_delta | V3_final_episode | mlp32 | 0.7431 | 0.7216 | 0.8406 | 0.6848 | last__x_max_8, last__x_max_6, mean__g15, mean__x_std_1, mean__x_std_3 |
| y_rb_delta | V3_final_episode | ridge | 0.8358 | 0.7938 | 0.8938 | 0.8619 | max__g8, mean__x_max_1, last__x_std_6, max__x_max_2, mean__g8 |

Labels: y_cond 80/80; y_regime 80/80; y_need_higher_rb 42/118 (A 31, B 11); y_need_lower_rb 16/144 (A 0, B 16); y_delta mean 0.526 / std 1.663; best_rb quantiles median 0.20, mean 0.199; static oracle SLA mean overall 42.7290 (A 38.2180, B 47.2399) vs RPQ 44.3943 (A 40.7112, B 48.0774); static headroom overall +1.6653, A +2.4932, B +0.8375.

### d.2 Summary (max / min over 8 probes per task)
| task | min AUC | max AUC | best view/model | best A | best B | best F1 | reading |
|---|---|---|---|---|---|---|---|
| y_cond | 1.0000 | 1.0000 | V1/logistic | n/a | n/a | 1.0000 | perfect; g10 dominant |
| y_regime | 0.7498 | 0.8503 | V1/mlp32 | 0.8338 | 0.8625 | 0.6984 | derated-vs-faulty only moderately separable (proxies) |
| y_need_higher_rb | 0.9517 | 0.9626 | V3_final/mlp32 | 0.9371 | 0.9776 | 0.8354 | strong; x_max_1/x_mean_1/x_max_6 (backlog age/queue) |
| y_need_lower_rb | 0.9062 | 0.9627 | V3_running/mlp32 | n/a | 0.9160 | 0.5806 | strong AUC, 16 positives, weak F1 |
| y_delta | 0.7803 | 0.8693 | V3_running/mlp32 | 0.8631 | 0.8584 | 0.6839 | good |
| y_rb_delta | 0.6813 | 0.8358 | V3_final/ridge | 0.8938 | 0.8619 | 0.7938 | weakest task |

### d.3 Causal oracle upper bound (OOF probes mapped to the static rb grid, per-slot cached static SLA)
- Pre-specified primary `V3_final_episode/logistic`: overall **+0.6407 pts** (A **+2.0240**, B **−0.7426**); 51 slots rb changed; selected SLA mean 43.7536 vs RPQ 44.3943; `meets_ge_0.50: true`; captured fraction of static oracle 38.47% overall / 81.18% A / **−88.68% B**.
- Best-of-24: `V1_single_tick/mlp32` **+0.8845** (A +2.1941, B −0.4251), 42 slots changed. 6/24 variants positive (all classifier `need_higher/lower_decision`); all regression variants negative.
- Static oracle reference: overall +1.6653 (A +2.4932, B +0.8375).
- Caveats on disk: cached static-grid lookup approximation (slot-constant vs dynamic RPQ); labels never probe inputs; best-of-24 selection optimism; Val-only.

### d.4 Collapse forensics (deterministic inference, 16 Val slots, 1310 macros each)
| quantity | final_u60 (`v22b_pilot_final.pt`) | u30 (`v22b_pilot_best_trained.pt`) |
|---|---|---|
| head_rb bias | −0.102354 | −0.081622 |
| ‖W‖₂ | 0.172249 | 0.132812 |
| mean μ_rb | −0.377726 | −0.227590 |
| mean W@h | −0.297187 | −0.150423 |
| mean preact z | −0.399541 | −0.232044 |
| within-episode std(W@h) | 0.064404 | 0.035923 |
| \|bias\| / std(W@h) | 1.589 | 2.272 |
| between-stratum std(mean μ_rb) | 0.034576 | 0.021634 |
| within-stratum std μ_rb (slot means) | 0.011813 | 0.009259 |
| hidden norm mean ± within-ep std | 2.446 ± 0.515 | 2.175 ± 0.636 |
| μ_rb slot-mean range | −0.442 … −0.306 | −0.265 … −0.178 |
| verdict | bias 25.6% of preact; mean W@h 74.4%; `bias_magnitude_gt_2x...=false`; hidden active | bias-dominated (`bias_magnitude_gt_2x...=true`); hidden norm active |

Interpretation: μ_rb is negative in every evaluated slot/stratum; with `rb_mean = clamp(rb_base + tanh(μ_rb), 0, 0.45)` and `rb_base` averaging 0.17–0.19 in Cond B, the executed rb collapses to ~0 (matching the per-slot `rb_det_mean` 0.025–0.099 at u30); between-stratum std (0.0346) is smaller than within-episode std of W@h (0.0644) and slot-mean dispersion is tiny (std 0.007–0.025) — **the scalar head is effectively state-blind**. Per-slot final SLA values range 4.9–200.5 (u60), showing the policy inherits the episode physics but does not act on it. This is a training/optimisation collapse, **not** an observability limit.

---

## (e) Definitive 3-path verdict — **PATH 1 — PURE TRAIN-B DOMAIN FIX**

| path | trigger | threshold | observed on disk | met? |
|---|---|---|---|---|
| **P1 (i)** | obs identifiability Cond A vs B | AUC ≥ 0.80 | y_cond = 1.000 (all 8 probes) | **YES** |
| **P1 (ii)** | rb*>RPQ / rb*≤RPQ direction | AUC ≥ 0.75 | higher 0.9517–0.9626; lower 0.9062–0.9627 | **YES** |
| **P1 (iii)** | OOF causal oracle gain above RPQ | ≥ +0.50 | primary +0.6407 (A +2.0240, B −0.7426); best-of-24 +0.8845 | **YES (primary pre-specified)** |
| **P1 (iv)** | Train-B mismatch flipping SLA(rb0)−SLA(RPQ) negative | negative strata + physical mismatch | RT8 N32_derated_B −1.373, N32_faulty_B −0.231; Restored N32_derated_B −3.911, N32_faulty_B −0.626; Val none; b_cap 2000 vs 340.7/248.3; rho .866 vs 1.142/1.080; peak 1.727 vs 3.440/3.239; C_min/mean .937 vs .537/.780; outage .090 vs .188/.181; g14 .0759 vs .1572/.1534 | **YES** |
| P2 | obs AUC < 0.70 OR oracle < +0.30 | — | min y_regime 0.7498; min direction 0.9062; oracle +0.6407 | **NO (not triggered)** |
| P3 | obs well-observable AND oracle < +0.50 | — | oracle +0.6407 ≥ 0.50 | **NO (not triggered)** |

**Verdict: PATH 1 — PURE TRAIN-B DOMAIN FIX.** obs_t is identifiable; the sign flip originates in the Train-B generator physics. Caveats carried forward: (1) the causal oracle's Cond-B gain is negative (−0.7426 primary; best −0.4251) — it does not capture the +0.8375 static Cond-B headroom; the overall +0.6407 is driven by Cond A (+2.0240 of +2.4932); (2) best-of-24 optimism; (3) static-grid approximation; (4) AUCs are conditional on 160 Val slots (lower_rb 16 positives, F1 0.11–0.80); (5) the v22b policy was state-blind (bias/W@h), so identifiability does not mean the training used it — the recipe below addresses both; (6) R1 (M1 stratum claim) superseded by M2.

---

## (f) Minimal surgical recipe (Path 1)

All Train-B changes must be produced **strictly from the 67 Gate-7 allowlisted train traces** (`train_pool_v22b.train_allowlist` / `v22_pilot_receipt`), no locked split, no synthetic Poisson/Lognormal fallback, telemetry untouched. Targets are the measured Val-B physics (not Val labels).

**1. Align Train-B N32 physics**
1. **b_cap ≈ 2000:** replace `beta ~ logU(6,50)` / `b_cap = max(8, round(cap_node*beta))` (`train_pool_v22b.py:215-217`, `procedural_gen.py:468-470`) for N32 Cond-B with the fixed protocol buffer `b_cap = 2000` per edge (same constant as `eval_val_v2._cond_kw edge_buffer_capacity=2000`) or calibrate beta to reproduce `b_cap/cap_node` equivalent to the Val-B regime. This is an eval-protocol constant; it uses no Val SLA/best_rb label. Effect: peak_qb/bcap from 3.4–3.8 toward Val 1.73; admission plr pillar ceases to dominate.
2. **Realized rho ≈ 0.86:** replace `rho = rng.uniform(0.55, 1.35)` drawn independently of arrivals (`train_pool_v22b.py:212`, `procedural_gen.py:464`) with canonical traffic scaling: choose `rho_target ≈ 0.86` (canonical_rho_target 0.75 basis) and set `cap_node = lam/rho` so train strata sit at realized rho 0.81–0.92 like Val; remove the extra derate multiplier so rho never exceeds ~1.0. Measured: Val 0.814/0.918; Train 1.04–1.27 (Cond A) and 1.07–1.20 (Cond B).
3. **Capacity trajectory 3000-tick plateaus:** replace RT-8's 8 blocks of 819 ticks + 2–6 spikes (20–180 ticks to 0.10–0.45, 15% to 0.03–0.10) (`train_pool_v22b.py:194-209`) and restored stage-2's 2–4 random phases + global floor 0.65 (`procedural_gen.py:392-443,636`) with plateau-structured generation from allowlisted train traffic/outages: one DC-workload sample held 3000 ticks, ≤2 changes per episode, derated band Ceff/C ∈ [0.80,0.90] (target C_min/mean ≈ 0.95–0.97), faulty sustained plateaus to ~0.375–0.45 of nominal (target C_min/mean ≈ 0.90). Do **not** keep a 0.65 floor (blocks the Val faulty object) and do **not** use 20–180-tick deep spikes (not Val's object).
4. **Outage duty ≈ 9%:** from the 67 allowlisted train traces' `outages.csv`, window/select segments (or sub-sample episodes) so episode `down_frac` averages ≈ 0.088–0.090 (Val 8.87% / 9.04%) instead of the measured 15.6–23.4%; keep the same outage rule semantics.
5. **Keep identical:** telemetry (`delay 3, loss 2, grant 1, coupled_stall True, mode_imp 1`), `arrivals_back = zeros`, single-stream V1 traffic, `is_new = link_up` classification.
6. **Cond-A strata:** apply the same rho/outage alignment to Cond-A strata (Val-A rho 0.81–0.92, rb0.20 cost +0.9…+12.4; Train-A rho 1.035–1.266, rb0.20 cost +35…+85). Without this, the Cond-A gradient keeps pushing the residual to rb≈0.

**2. Prevent the head_rb collapse**
7. **Bias regularisation:** small L2 prior toward 0 on `head_rb.bias` (or asymmetric penalty on bias < 0, or zero-init plus weight decay) so `mu_rb` cannot settle at −0.23…−0.38; log `mean mu_rb`, `between-stratum std`, `within-episode std W@h` each eval; require between-stratum std > within-episode W@h std (currently 0.0346 vs 0.0644 at u60).
8. **Decouple Cond-A vs Cond-B gradient updates:** per-condition advantage/head (gated on g10) or separate `head_rb` bias/scale per condition/masking until both conditions are identifiable; this stops the overloaded Train-A gradient from leaking into the Cond-B head.
9. **Anti-leakage:** obs_t already has g10, occupancy/queue/age/growth/stale families; never use `SimParams.loadFactor`, `rateOfEdge`, `dropRateOfEdge`, `downMeanOfEdge`, `seed`, or future-trace data; no locked splits.

**3. Verify identifiability feature use**
10. Probe the retrained `head_rb` (μ_rb) sensitivity to g10, g1/g2/x2 (occupancy), x5/x6/g17 (ages), g7/g8/x3/x4 (growth), g14: confirm μ_rb varies across strata and tracks rb_base/queue features. **No new obs features are required for Path 1** — obs_t is already identifiable (AUC 1.000 / 0.906–0.963); the 12 omitted signals in (b.4c) are a later option only if the probe shows residual gap.

**4. Gates after the fix**
11. Run V2.2c pilot + eval with the unchanged `eval_val_v2` / `val_selector_v22` gate. Re-run the Track2 physics audit on the new pool and require: (i) N32_derated_B and N32_faulty_B `delta_rb0_vs_RPQ > 0` and `frac_rb0_beats_rpq < 0.5`; (ii) Train-A `delta_rb020_vs_RPQ` comparable to Val-A (~+7, not +55); (iii) per-stratum physical columns within Val-B reference (b_cap 2000; N32-B rho ~0.86; peak_qb/bcap ≤ ~1.9; C_min/mean ~0.9 faulty / 0.8–0.9 derated; outage ~0.09; g14 ~0.075–0.15); (iv) collapse monitor passes (between-stratum std of μ_rb > within-episode W@h std; no universal negative bias).

---

## Honesty lists

**Verified (with receipt path)**
1. Receipts on disk: M1 53035 B, M2 101813 B, M3 127100 B; sha256 recorded in §header.
2. Track2 numbers (§c) re-derived from `M2.datasets[*].strata[*].physical`, `.sweep`, `.delta_rb0_vs_RPQ`, `.frac_rb0_beats_rpq`, `M2.conclusion.*`: all dispatch figures confirmed.
3. M2 validation: `validation.diffs` ≤7.11e-15; `per_slot_vs_v212.*_max_abs_diff 0.0`; `conservation_err_max_all 0.0`; `pass true`.
4. N32-B mismatch and Cond-A rho finding recomputed (episode-weighted) from `M2.datasets[*].strata[*]`.
5. Track3: `M3.identifiability.results` (48), `M3.causal_oracle_upper_bound`, `M3.collapse_forensics`; max/min AUCs and oracle numbers recomputed (see §d).
6. Hashes: 13/13 M3 `provenance.inputs` sha256+bytes match; M3 script 75023 B sha256 match.
7. Wave edit window: 0 tracked files modified 09:31–10:20; 5 new artifacts.
8. Locked splits not accessed per M2 `locked_splits_opened: []`, M3 `guards`, M1 val_* only.
9. Zero-synthetic: train pool built from 67 allowlisted train traces / procedural stage-2 real_trace; `arrivals_back` zeros; no Poisson/Lognormal fallback in receipts.

**Unverified-or-pending**
1. M1 RSS (not recorded); M1 wall 841 s is not compute (timed sub-steps 169.88 s).
2. M1 16-episode probe subset is not a population estimate (superseded by M2, see R1).
3. M2 Train_Restored97B is 46/97 (manifest-order first ≤16 per stratum; N32 strata complete, N6 partial).
4. M1 Val-B g14/g12/occupancy quoted from prior receipts (not re-measured).
5. "11/11 SHA" not on disk — replaced by 13/13.
6. M3 actor torch-vs-numpy parity from a separate one-off subprocess, not re-verified.
7. Static-grid oracle approximation; Cond-B oracle negative — dynamic realisability of the +0.8375 Cond-B headroom unproven.
8. Class imbalance limits for `y_need_lower_rb` (16 positives) and weak `y_rb_delta` (AUC 0.6813–0.8358).
9. The recipe is untested until the V2.2c pilot runs.

**Not-done-or-blocked**
1. **BLOCKED (`edit:deny`):** this document and the receipt were not written to disk; primary must write both verbatim from the reply. No temp copy saved.
2. No re-execution of M1/M2/M3, no training, no sim build, no test run, no git mutation.
3. No raw-trace CSV re-derivation of physical features (all from M2 aggregates, which themselves matched v212 to 0.0).
4. No V2.2c pilot / generator edits (outside read-only audit scope).

---

## Defect list
- **Wave-2 synthesis defects: none found.**
- Resolved Wave-1 discrepancies: **R1** M1 per-stratum "sign flips in every stratum" over-generalised from a 16-episode convenience subset, superseded by M2 (flip is N32-B only; N6-B stays RPQ-positive); **R3** dispatch AUC 0.963 is a rounding of 0.9612–0.9626 (exact values reported); **R4** "11/11 SHA" has no on-disk source, replaced by verified 13/13. **R2** confirmed exactly.

**Ruling: PATH 1 — PURE TRAIN-B DOMAIN FIX.**
