# V2 Final Commit Checklist — `v2-adapter-ai` (Wave 4 Repo Seal)

> **Status: READY FOR OPERATOR APPROVAL — NOT EXECUTED.** No `git add`, `git commit`, or `git push` was executed by `bf-qa-audit` (read-only, `edit:deny`). The single final commit on `v2-adapter-ai` requires explicit user approval before the primary agent runs the commands below. Do not push.

| Field | Value |
|---|---|
| Date (2026-12-26, UTC) | audit start `10:17:09.874Z`, manifest end `10:27:26.680Z`, numeric `wall_s = 616.806` |
| Branch / HEAD | `v2-adapter-ai` / `cbf426acf325e97ee2917a4c592d6dfdcf83ded1` |
| Auditor / model | `bf-qa-audit` (read-only, edit:deny) / `opencode-go/deepseek-v4.1-flash` |
| Canonical manifest (to write verbatim) | `v2/reports/v2_repo_seal_manifest.json` (own file hash omitted — self-reference) |
| Evidence bundle | pre-Table-5 `docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md` 45,014 B sha256 `26a8d7d0446fd369f756c7f5d0a121d226c1bce3faa8c9e49cf36837b4b034a3`; expected post-Section-6 file 50,123 B sha256 `deb108210140e7bdcd96fd017235723649cb0057970a378baca32c75f81d01e5` |
| Scratch fixture (EXCLUDE) | `v2/reports/v2_java_parity_fixtures.json` 21,376,286 B sha256 `4229d5518ee0b76ca7980f10b71eb60e4d988668b7f2724ca50e336881dd8bd5` |

## 1. Summary counts

`git status --porcelain=v1 -uall` observed at audit time: **278 lines = 22 modified tracked + 256 untracked**.

| Measure | On-disk at audit | Projected with 2 planned outputs |
|---|---:|---:|
| Total porcelain-class entries | 278 | 280 |
| STAGE (final commit) | 124 | **126** |
| EXCLUDE (leave untracked, not committed) | 154 | 154 |
| Modified tracked files (all STAGE) | 22 | 22 |
| Untracked files (256 = 102 STAGE + 154 EXCLUDE) | 256 | 258 |

Planned outputs (not on disk at audit time; `Test-Path` false; both **STAGE**): `docs/V2_FINAL_COMMIT_CHECKLIST.md`, `v2/reports/v2_repo_seal_manifest.json`. Coverage validation: every one of the 278 porcelain entries appears exactly once in §4 or §5; STAGE + EXCLUDE = 278; projected STAGE (126) + EXCLUDE (154) = 280; disjoint.

## 2. Freeze snapshot and immutability

| Item | Verified value |
|---|---|
| Raw `git diff --no-color` (cmd byte redirect outside repo) | 914,053 B, sha256 `ae7a1482b3d4add42d2097a3f7ac5db95aaa7954db6912cee6d0d77dbb76a4e2` (identical to Wave-1 expectation); diffstat `22 files changed, 16452 insertions(+), 13418 deletions(-)` |
| `git diff --cached` | 0 B, sha256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| V1 freeze guard | `v2/v1_freeze_guard.json` 1,622 B sha256 `1f7d6e73253c750254416c400029458502e9c4ddc9d414622a3c514cea3897ac`; **11/11** model hashes match; `paper_manifest_sha256` field `99D2C634...` matches `paper/verified_metrics_manifest.json` (182,161 B) |
| Frozen checkpoint PT | `v2/checkpoints/v22c_pilot_best.pt` 100,866 B sha256 `b799af3749d994c3664c27a6786f8c3939be211ea98d0474001a6eb680e472ed` |
| Frozen checkpoint JSON | `v2/checkpoints/v22c_pilot_best.json` 164,059 B sha256 `55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a`; `sha256_self` `9103db2695c3e6d75bd262f9123f8648e7d687befd2cabc83623b2689668a567`; actor params 6023 (gru 4992 + head_rb 33 + head_ctx 396 + node_mlp 602); metadata update 40 / tag `u40` / J_sel 43.7402048611396 |
| V1 unified kernel | `v2/env/v1_unified_njit.py` 108,713 B sha256 `1a64014f34286dc4654947dad41c1e34a5689253ecdf82465280e9cbc1fc3ee3` |
| Frozen evaluator | `v2/eval/eval_v2_final_locked_test.py` 90,907 B sha256 `1f0d4a2f57964c0fdd9fdcb03aa51477c4231caaaad1d403e4d54a615f2a46f7` |
| Final locked receipt | `v2/reports/v2_final_locked_test_receipt.json` 74,955 B sha256 `9d45c75c59d550c0eb031a3644a103d3d2b1682d456df4a45434754f24460bdd` |
| Paper-lock manifest / pre-unlock QA | `v2_paperlock_w1_manifest.json` 63,187 B `efdb5b3b...`; `v2_paperlock_preunlock_qa.json` 23,778 B `aaabf96a...` |
| Track receipts | trackA 1,912,403 B `da64893f...`; trackB 1,902,064 B `30e9de9e...`; stdout logs 6,810 B `e2297e5a...` / 6,781 B `982fb056...`; stderr logs 0 B `e3b0c442...` (logs are gitignored, not staged) |
| Protected paths | `sim/` clean (0 diff, 0 porcelain); `iFogSim2-vendor/` 523 tracked files pristine; `.project`, `KET QUA DAMMT/`, `report.pdf` exist and are gitignored; `.gitignore` unmodified |

**Table 5 edit anchors (Section 6 only):** replace old bytes `[33942, 38466)` (old Section 6, 4,524 B, heading `## 6. Table 5 - Inference Contract, Footprint, Amortization and Reproducibility Seal`) with the **9,633 B** replacement returned by the auditor (new heading `## 6. Table 5 - Inference Contract, Footprint, Amortization, JVM Deployment and Reproducibility Seal`), ending with `\n\n\n` immediately before `## 7. Reproducibility commands and source receipt hashes`. Prefix bytes `0..33942` sha256 `e996227c33de92decac5d5a88c1714c3706e4d52ce6a248dbee372790fd27f16` and suffix bytes `38466..end` sha256 `20e3f926f4574726d391814346200f04052b97587000f1b24600e832cd7b13d4` must remain byte-identical; Tables 1–4 char-identical. Write UTF-8 no BOM, LF. Expected resulting file: 50,123 B, sha256 `deb108210140e7bdcd96fd017235723649cb0057970a378baca32c75f81d01e5` (conditional on exact replacement + line endings).

**Disclosed out-of-scope follow-up (not edited):** `docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md` Section 8 item 1 still states that `v2/java_bridge/` was not created / no Java bridge exists on disk, and Section 7's key-source table does not list `v2_java_bridge_parity_receipt.json`. Only Section 6 was authorized for update; flag for operator follow-up if a Section 7/8 refresh is desired.

## 3. Java bridge, parity and JVM deployment headline (from `v2/reports/v2_java_bridge_parity_receipt.json`, 18,827 B sha256 `fe0295a961ae1c8865ef1c627777659a2eb9c31d727a86906300375a6c5efac5`)

| Item | Verified value |
|---|---|
| Toolchain | repo-local `tools/jdk-21.0.12.1+1`: `javac 21.0.12.1`; `openjdk 21.0.12.1 2026-08-18 LTS` (Temurin-21.0.12.1+1-LTS) |
| Build / run | `v2/java_bridge/`: 5 zero-dependency `.java` sources (MiniJsonParser, RuleProactiveQueue, ShadowNetV2Inference, VerifyJavaParity + IFogSim2ShadowNetAdapter) + `README.md`; 0 external JARs; `javac -Xlint:all` rc 0, stdout/stderr 0 B, warnings 0, compile wall **1.785 s**; `java VerifyJavaParity` rc 0, wall **7.392 s**; Python wrapper `wall_s = 14.224 s` |
| Actor / checkpoint | 6023 params both Python and Java (gru 4992, head_rb 33, head_ctx 396, node_mlp 602); checkpoint sha `55c14de8...`, `sha256_self` `9103db26...`; Java verify output temp receipt 10,372,753 B sha256 `b9c945daac6d4df8fb9326b5813367e08ffcb7c06a6ff4c0136c4aa596458de5` (`overall_pass=true`) |
| Cross-language parity | 16 scenarios (N ∈ {6,32,64,100} × Cond A/B × cadence M64/M1) × 130 stateful ticks; all 10 output fields max abs diff **3.3306690738754696e-16** (< 1e-6); Python recheck 497,120 scalar values, all pass, max 3.3306690738754696e-16; auditor independently recomputed from persisted Java output vs fixture `expected_steps` and matched |
| Step-0 zero-head RPQ | 8 cases; max abs diff actions **0.0** exact; `h_next` max **1.6653345369377348e-16** (< 1e-6); 1,096 scalar values checked |
| Fixtures / scope | `v2/reports/v2_java_parity_fixtures.json` 21,376,286 B sha256 `4229d551...`, seed 2026, 8 trajectories, 16 scenarios, 8 step-0 cases, synthetic only, `external_dataset_access=false`, `scratch_exclude_from_commit=true`; no locked-test split accessed; `sim/` untouched; real `BackfillSim.run` Java evaluation not run |
| Verifier script | `v2/tests/verify_java_bridge_parity.py` 65,919 B sha256 `84cf1421d101986d089dd25228796b0c0dc956ce76d50044e13549b096f1d8ce` |

**Parity per N (max abs diff; all `< 1e-6`, `pass=true`):**

| N | delta_rb | rb_eff | delta_n | delta_b | h_next |
|---:|---|---|---|---|---|
| 6 | 2.220446049250313e-16 | 5.551115123125783e-17 | 4.163336342344337e-17 | 8.326672684688674e-17 | 3.3306690738754696e-16 |
| 32 | 1.1102230246251565e-16 | 8.326672684688674e-17 | 6.938893903907228e-17 | 9.71445146547012e-17 | 2.220446049250313e-16 |
| 64 | 1.6653345369377348e-16 | 0.0 | 5.551115123125783e-17 | 1.1102230246251565e-16 | 2.220446049250313e-16 |
| 100 | 1.6653345369377348e-16 | 0.0 | 6.938893903907228e-17 | 1.1102230246251565e-16 | 2.220446049250313e-16 |

**Warmed-JVM latency (single host; 5,000 warmup + 20,000 timed `System.nanoTime()` calls; amortized = mean/64):**

| N | mean ms | p50 ms | p95 ms | p99 ms | amortized /64 ms |
|---:|---:|---:|---:|---:|---:|
| 6 | 0.011327 | 0.009 | 0.018 | 0.0327 | 0.000177 |
| 32 | 0.038462 | 0.0312 | 0.0613 | 0.0945 | 0.000601 |
| 64 | 0.072420 | 0.0583 | 0.1207 | 0.1765 | 0.001132 |
| 100 | 0.109502 | 0.0892 | 0.1872 | 0.2666 | 0.001711 |

Reference: pure-NumPy B=1 rows in the existing Table 5 — N=6 mean 0.049409 ms, N=32 mean 0.044864 ms. JVM numbers are a warmed actor-step microbenchmark, not an end-to-end simulator rollout.

## 4. STAGE — `stage_for_final_commit` (126 incl. 2 planned; 124 on disk now)

| # | Group | Count | Paths |
|---:|---|---:|---|
| 1 | Modified tracked V2 files (pre-existing) | 22 | `docs/V2_PHASE2_LOCAL_READY_REPORT.md`, `v2/contracts/CONTRACT.md`, `v2/contracts/shadownet_v2_schema.json`, `v2/env/shadow_observer.py`, `v2/env/unified_batch.py`, `v2/env/vec_edge_env.py`, `v2/eval/eval_val_v2.py`, `v2/eval/val_baselines_v1_exact.json`, `v2/gen/procedural_gen.py`, `v2/kaggle/canary/kaggle_v2_canary.ipynb`, `v2/kaggle/canary/kernel-metadata.json`, `v2/models/_gate5_shadownet.json`, `v2/models/_smoke_shadownet.json`, `v2/models/json_codec.py`, `v2/models/shadownet_v2.py`, `v2/reports/phase1_gate_receipts.json`, `v2/reports/ppo_identity_receipt.json`, `v2/reports/ppo_overfit_gate_receipt.json`, `v2/tests/test_ppo_identity.py`, `v2/tests/test_ppo_overfit_sanity.py`, `v2/train/run_local_pilot.py`, `v2/train/train_recurrent_ppo.py` |
| 2 | Publication docs `docs/V2_*.md` (untracked) | 13 | `docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md`, `docs/V2_PHASE2_FOUNDATIONAL_AUDIT.md`, `docs/V2_PHASE2_V211_POC_REPORT.md`, `docs/V2_PHASE2_V212B_REWARD_REPLAY.md`, `docs/V2_PHASE2_V212_PROOF_OF_LIFE.md`, `docs/V2_PHASE2_V212_TRUTH_AUDIT.md`, `docs/V2_PHASE2_V214_PROOF_OF_LIFE.md`, `docs/V2_PHASE2_V21_POC_REPORT.md`, `docs/V2_PHASE2_V21_STEP1_REPORT.md`, `docs/V2_PHASE2_V22B_DOMAIN_ALIGNED_PILOT.md`, `docs/V2_PHASE2_V22C_PHYSICS_IDENTIFIABILITY_AUDIT.md`, `docs/V2_PHASE2_V22C_SAFERESIDUAL_PILOT.md`, `docs/V2_PHASE2_V22_MULTIEP_PILOT.md` |
| 3 | Canonical frozen checkpoint | 2 | `v2/checkpoints/v22c_pilot_best.json`, `v2/checkpoints/v22c_pilot_best.pt` |
| 4 | `v2/eval/` canonical source | 3 | `v2/eval/eval_v22_pilot.py`, `v2/eval/eval_v2_final_locked_test.py`, `v2/eval/val_selector_v22.py` |
| 5 | `v2/java_bridge/` pure-Java sources + README | 6 | `v2/java_bridge/IFogSim2ShadowNetAdapter.java`, `v2/java_bridge/MiniJsonParser.java`, `v2/java_bridge/README.md`, `v2/java_bridge/RuleProactiveQueue.java`, `v2/java_bridge/ShadowNetV2Inference.java`, `v2/java_bridge/VerifyJavaParity.java` |
| 6 | `v2/models/` canonical source | 1 | `v2/models/rb_base.py` |
| 7 | Canonical reports: `v2_*`, `v214_*`, `v22_*`, `v22b_*`, `v22c_*`, plus cited `v212_audit_m2a_m3.json` | 48 | `v2/reports/v212_audit_m2a_m3.json`, `v2/reports/v214_pol_trackA.json`, `v2/reports/v214_pol_trackB.json`, `v2/reports/v214_proof_of_life_receipt.json`, `v2/reports/v214_smoke_receipt.json`, `v2/reports/v214_w1_snr_probe.json`, `v2/reports/v214_w3a_gate.json`, `v2/reports/v22_eval_trackA.json`, `v2/reports/v22_eval_trackA_final.json`, `v2/reports/v22_eval_trackB.json`, `v2/reports/v22_eval_trackB_final.json`, `v2/reports/v22_pilot_receipt.json`, `v2/reports/v22_smoke_receipt.json`, `v2/reports/v22_train_receipt.json`, `v2/reports/v22_w1_blueprint.json`, `v2/reports/v22b_eval_trackA_best.json`, `v2/reports/v22b_eval_trackA_best_trained.json`, `v2/reports/v22b_eval_trackA_final.json`, `v2/reports/v22b_eval_trackB_best.json`, `v2/reports/v22b_eval_trackB_best_trained.json`, `v2/reports/v22b_eval_trackB_final.json`, `v2/reports/v22b_pilot_receipt.json`, `v2/reports/v22b_smoke_receipt.json`, `v2/reports/v22b_train_pool_manifest.json`, `v2/reports/v22b_train_receipt.json`, `v2/reports/v22b_w1_domain_audit.json`, `v2/reports/v22c_audit_m1_obs_and_gen.json`, `v2/reports/v22c_audit_m2_physics.json`, `v2/reports/v22c_audit_m3_identifiability.json`, `v2/reports/v22c_eval_trackA_best.json`, `v2/reports/v22c_eval_trackA_best_trained.json`, `v2/reports/v22c_eval_trackA_final.json`, `v2/reports/v22c_eval_trackB_best.json`, `v2/reports/v22c_eval_trackB_best_trained.json`, `v2/reports/v22c_eval_trackB_final.json`, `v2/reports/v22c_physics_identifiability_receipt.json`, `v2/reports/v22c_pilot_receipt.json`, `v2/reports/v22c_smoke_receipt.json`, `v2/reports/v22c_train_pool_manifest.json`, `v2/reports/v22c_train_receipt.json`, `v2/reports/v22c_w1_blueprint.json`, `v2/reports/v2_final_locked_test_receipt.json`, `v2/reports/v2_java_bridge_parity_receipt.json`, `v2/reports/v2_java_bridge_w1_spec.json`, `v2/reports/v2_locked_test_trackA.json`, `v2/reports/v2_locked_test_trackB.json`, `v2/reports/v2_paperlock_preunlock_qa.json`, `v2/reports/v2_paperlock_w1_manifest.json` |
| 8 | `v2/tests/` canonical tests/verifiers/audits | 26 | `v2/tests/audit_5m_condb_collapse.py`, `v2/tests/audit_clean_a_inversion.py`, `v2/tests/audit_foundations_phase2.py`, `v2/tests/audit_v212_m2a_m3_headroom_domain.py`, `v2/tests/audit_v212_m2b_rpq_overfit.py`, `v2/tests/audit_v212b_reward_replay.py`, `v2/tests/audit_v212b_sigma_landscape.py`, `v2/tests/audit_v22c_m2_physics_8strata.py`, `v2/tests/audit_v22c_m3_identifiability.py`, `v2/tests/audit_v9_vs_v7.py`, `v2/tests/forensics_v21_degradation.py`, `v2/tests/module_d_probe.py`, `v2/tests/post_5m_audit.py`, `v2/tests/prebake_fast_subset_baselines.py`, `v2/tests/run_module_d_v21.py`, `v2/tests/run_v212_proof_of_life.py`, `v2/tests/run_v213_proof_of_life.py`, `v2/tests/run_v214_proof_of_life.py`, `v2/tests/test_censored_gaussian_rb.py`, `v2/tests/test_per_node_credit_sanity.py`, `v2/tests/test_v211_reward_alignment.py`, `v2/tests/test_v21_node_critic_detach.py`, `v2/tests/test_v21_obs_unmask.py`, `v2/tests/test_v21_rb_base_parity.py`, `v2/tests/verify_hybrid_batch_signal.py`, `v2/tests/verify_java_bridge_parity.py` |
| 9 | `v2/train/` canonical scripts | 3 | `v2/train/run_v22_multiep_pilot.py`, `v2/train/train_pool_v22b.py`, `v2/train/train_pool_v22c.py` |
| 10 | Planned outputs written after audit (not on disk at audit time) | 2 | `docs/V2_FINAL_COMMIT_CHECKLIST.md`, `v2/reports/v2_repo_seal_manifest.json` |

Total STAGE: 22 + 13 + 2 + 3 + 6 + 1 + 48 + 26 + 3 + 2 = **126** (124 on disk + 2 planned). Rationale notes: `v212_audit_m2a_m3.json` is the only pre-v214 receipt cited in the evidence bundle (Table 3/Table 5 sources and Section 7 key-source table), so it is staged; `v2_java_bridge/README.md` is canonical bridge documentation; all other group-1 modified tracked files were already modified at HEAD and are canonical V2 code/contracts/docs/receipts/Kaggle canary.

## 5. EXCLUDE — `exclude_from_commit` (154; all untracked `??`, NOT gitignored; do not stage)

### 5a. Intermediate checkpoints (`v2/checkpoints/`, 85)

| Subgroup | Count | Paths |
|---|---:|---|
| RPQ reference input | 1 | `v2/checkpoints/v22_rpq_ref.json` |
| Alias duplicates of frozen best (u40) | 2 | `v2/checkpoints/v22c_pilot_u40.json`, `v2/checkpoints/v22c_pilot_u40.pt` |
| Auxiliary trained/final variants (v22b/v22c) | 8 | `v2/checkpoints/v22b_pilot_best_trained.json`, `v2/checkpoints/v22b_pilot_best_trained.pt`, `v2/checkpoints/v22b_pilot_final.json`, `v2/checkpoints/v22b_pilot_final.pt`, `v2/checkpoints/v22c_pilot_best_trained.json`, `v2/checkpoints/v22c_pilot_best_trained.pt`, `v2/checkpoints/v22c_pilot_final.json`, `v2/checkpoints/v22c_pilot_final.pt` |
| Intermediate pilot/smoke/trajectory checkpoints | 74 | `v2/checkpoints/v22_pilot_best.json`, `v2/checkpoints/v22_pilot_best.pt`, `v2/checkpoints/v22_pilot_best_trained.json`, `v2/checkpoints/v22_pilot_best_trained.pt`, `v2/checkpoints/v22_pilot_final.json`, `v2/checkpoints/v22_pilot_final.pt`, `v2/checkpoints/v22_pilot_u00.json`, `v2/checkpoints/v22_pilot_u00.pt`, `v2/checkpoints/v22_pilot_u05.json`, `v2/checkpoints/v22_pilot_u05.pt`, `v2/checkpoints/v22_pilot_u10.json`, `v2/checkpoints/v22_pilot_u10.pt`, `v2/checkpoints/v22_pilot_u15.json`, `v2/checkpoints/v22_pilot_u15.pt`, `v2/checkpoints/v22_pilot_u20.json`, `v2/checkpoints/v22_pilot_u20.pt`, `v2/checkpoints/v22_smoke_best.json`, `v2/checkpoints/v22_smoke_best.pt`, `v2/checkpoints/v22_smoke_best_trained.json`, `v2/checkpoints/v22_smoke_best_trained.pt`, `v2/checkpoints/v22_smoke_final.json`, `v2/checkpoints/v22_smoke_final.pt`, `v2/checkpoints/v22_smoke_u00.json`, `v2/checkpoints/v22_smoke_u00.pt`, `v2/checkpoints/v22_smoke_u02.json`, `v2/checkpoints/v22_smoke_u02.pt`, `v2/checkpoints/v22b_pilot_best.json`, `v2/checkpoints/v22b_pilot_best.pt`, `v2/checkpoints/v22b_pilot_u00.json`, `v2/checkpoints/v22b_pilot_u00.pt`, `v2/checkpoints/v22b_pilot_u10.json`, `v2/checkpoints/v22b_pilot_u10.pt`, `v2/checkpoints/v22b_pilot_u20.json`, `v2/checkpoints/v22b_pilot_u20.pt`, `v2/checkpoints/v22b_pilot_u30.json`, `v2/checkpoints/v22b_pilot_u30.pt`, `v2/checkpoints/v22b_pilot_u40.json`, `v2/checkpoints/v22b_pilot_u40.pt`, `v2/checkpoints/v22b_pilot_u50.json`, `v2/checkpoints/v22b_pilot_u50.pt`, `v2/checkpoints/v22b_pilot_u60.json`, `v2/checkpoints/v22b_pilot_u60.pt`, `v2/checkpoints/v22b_smoke_best.json`, `v2/checkpoints/v22b_smoke_best.pt`, `v2/checkpoints/v22b_smoke_best_trained.json`, `v2/checkpoints/v22b_smoke_best_trained.pt`, `v2/checkpoints/v22b_smoke_final.json`, `v2/checkpoints/v22b_smoke_final.pt`, `v2/checkpoints/v22b_smoke_u00.json`, `v2/checkpoints/v22b_smoke_u00.pt`, `v2/checkpoints/v22b_smoke_u04.json`, `v2/checkpoints/v22b_smoke_u04.pt`, `v2/checkpoints/v22c_pilot_u00.json`, `v2/checkpoints/v22c_pilot_u00.pt`, `v2/checkpoints/v22c_pilot_u08.json`, `v2/checkpoints/v22c_pilot_u08.pt`, `v2/checkpoints/v22c_pilot_u16.json`, `v2/checkpoints/v22c_pilot_u16.pt`, `v2/checkpoints/v22c_pilot_u24.json`, `v2/checkpoints/v22c_pilot_u24.pt`, `v2/checkpoints/v22c_pilot_u32.json`, `v2/checkpoints/v22c_pilot_u32.pt`, `v2/checkpoints/v22c_pilot_u48.json`, `v2/checkpoints/v22c_pilot_u48.pt`, `v2/checkpoints/v22c_smoke_best.json`, `v2/checkpoints/v22c_smoke_best.pt`, `v2/checkpoints/v22c_smoke_best_trained.json`, `v2/checkpoints/v22c_smoke_best_trained.pt`, `v2/checkpoints/v22c_smoke_final.json`, `v2/checkpoints/v22c_smoke_final.pt`, `v2/checkpoints/v22c_smoke_u00.json`, `v2/checkpoints/v22c_smoke_u00.pt`, `v2/checkpoints/v22c_smoke_u04.json`, `v2/checkpoints/v22c_smoke_u04.pt` |

Rationale: none of these 85 is the frozen `v22c_pilot_best.pt/.json` paper-lock checkpoint; they are intermediate trajectory/smoke/trained/final/alias artifacts and are regenerable from `v2/train/` scripts; not cited by the locked-test receipt or final evidence bundle.

### 5b. Excluded reports (`v2/reports/`, 68)

| Subgroup | Count | Reason | Paths |
|---|---:|---|---|
| `probe_json` | 5 | Scratch probe/preflight JSON (module-D/selftest); intermediate exploration output not cited by evidence bundle | `v2/reports/_probe_selftest_module_d.json`, `v2/reports/_v211_probe_preflight2_module_d.json`, `v2/reports/_v211_probe_preflight3_module_d.json`, `v2/reports/_v211_probe_preflight4_module_d.json`, `v2/reports/_v211_probe_preflight_module_d.json` |
| `earlier_audit_5m` | 4 | Earlier-generation 5M/audit/foundational receipts from pre-paperlock exploration; not cited by evidence bundle | `v2/reports/audit_5m_condb_collapse.json`, `v2/reports/audit_v9_vs_v7.json`, `v2/reports/foundational_audit_receipt.json`, `v2/reports/pilot_5m_v7_final_receipt.json` |
| `stdout_txt` | 32 | Transient captured stdout from earlier audit/gate/eval runs; superseded by strict JSON receipts | `v2/reports/audit_5m_condb_collapse_after_stdout.txt`, `v2/reports/audit_5m_condb_collapse_stdout.txt`, `v2/reports/audit_5m_condb_v9goldilocks_stdout.txt`, `v2/reports/audit_clean_a_inversion_after2_stdout.txt`, `v2/reports/audit_clean_a_inversion_after_stdout.txt`, `v2/reports/audit_clean_a_inversion_before_stdout.txt`, `v2/reports/audit_v9_vs_v7_stdout.txt`, `v2/reports/foundational_audit_stdout.txt`, `v2/reports/gateA_dualregime_stdout.txt`, `v2/reports/gateA_v10_stdout.txt`, `v2/reports/gateA_v11_stdout.txt`, `v2/reports/gateA_v211_iter2_stdout.txt`, `v2/reports/gateA_v211_iter3_stdout.txt`, `v2/reports/gateA_v211_iter4_stdout.txt`, `v2/reports/gateA_v211_iter5_stdout.txt`, `v2/reports/gateA_v211_iter6_stdout.txt`, `v2/reports/gateA_v211_iter7_stdout.txt`, `v2/reports/gateA_v211_iter8_stdout.txt`, `v2/reports/gateA_v211_stdout.txt`, `v2/reports/gateA_v21_iter2_stdout.txt`, `v2/reports/gateA_v21_iter3_stdout.txt`, `v2/reports/gateA_v21_stdout.txt`, `v2/reports/gateA_v9_stdout.txt`, `v2/reports/gateB_v10_stdout.txt`, `v2/reports/gateB_v8_stdout.txt`, `v2/reports/gateB_v9_stdout.txt`, `v2/reports/post_5m_audit_stdout.txt`, `v2/reports/prebake_fast_subset_stdout.txt`, `v2/reports/v211_credit_sanity_stdout.txt`, `v2/reports/v21_credit_sanity_stdout.txt`, `v2/reports/verify_hybrid_batch_signal_iter2_stdout.txt`, `v2/reports/verify_hybrid_batch_signal_stdout.txt` |
| `kaggle_output` | 1 | Kaggle canary output checkout containing nested `.git` repository | `v2/reports/kaggle_canary_output/repo/` |
| `superseded_latency` | 1 | Superseded pre-audit NumPy latency stdout (Table 5 footnote says superseded) | `v2/reports/numpy_latency_quiet_stdout.txt` |
| `intermediate_v21` | 8 | V2.1/V2.1.1/V2.0-era intermediate PoL/snapshot receipts; not cited by evidence bundle | `v2/reports/v10_524k_full_val_snapshot.json`, `v2/reports/v211_poc_524k_full_val.json`, `v2/reports/v211_poc_524k_module_d.json`, `v2/reports/v21_forensics_receipt.json`, `v2/reports/v21_poc_524k_full_val.json`, `v2/reports/v21_poc_524k_module_d.json`, `v2/reports/v8_524k_full_val_snapshot.json`, `v2/reports/v9_524k_full_val_snapshot.json` |
| `intermediate_v212` | 6 | V2.1.2-era intermediate receipts (only `v212_audit_m2a_m3.json` is cited and staged) | `v2/reports/v212_audit_m1_code.json`, `v2/reports/v212_audit_m2b_rpq_overfit.json`, `v2/reports/v212_pol_trackA.json`, `v2/reports/v212_pol_trackB.json`, `v2/reports/v212_proof_of_life_receipt.json`, `v2/reports/v212_truth_audit_receipt.json` |
| `intermediate_v212b` | 4 | V2.1.2b reward-replay/sigma intermediate receipts | `v2/reports/v212b_m1_math.json`, `v2/reports/v212b_m2_replay.json`, `v2/reports/v212b_m3_sigma.json`, `v2/reports/v212b_reward_replay_receipt.json` |
| `intermediate_v213` | 4 | V2.1.3 intermediate smoke/blueprint/gate receipts | `v2/reports/v213_diag_ep2_1upd.json`, `v2/reports/v213_smoke_receipt.json`, `v2/reports/v213_w1_blueprint.json`, `v2/reports/v213_w3a_gate.json` |
| `pids` | 2 | Transient PID files from pilot eval/train launchers | `v2/reports/v22c_eval_pids.txt`, `v2/reports/v22c_train_pid.txt` |
| `scratch_fixture` | 1 | Generated 21,376,286 B synthetic parity fixture; `scratch_exclude_from_commit=true`; regenerated by verifier script; NOT gitignored | `v2/reports/v2_java_parity_fixtures.json` |

### 5c. Root scratch (1)

| Subgroup | Count | Reason | Paths |
|---|---:|---|---|
| `root_scratch_notebook` | 1 | Root-level Kaggle canary notebook scratch (6,112 B; 2026-12-20; not referenced by canonical receipts; canonical notebook is tracked `v2/kaggle/canary/kaggle_v2_canary.ipynb`, staged) | `shadownet-v2-canary.ipynb` |

**Exclude total:** 85 + 68 + 1 = **154**.

## 6. Gitignored artifacts not in porcelain (not staged; leave untouched)

| Path/pattern | Count / detail |
|---|---|
| `v2/java_bridge/build/` | 13 `.class` files (incl. inner classes); ignored via `.gitignore:47 *.class` |
| `v2/reports/*.log` | 53 `.log` files (incl. the 4 locked-test track logs + others); ignored via `.gitignore:24 *.log`; evidence bundle records locked-test log bytes/sha |
| `v2/checkpoints/v22_smoke_run.log` | ignored via `*.log` |
| `__pycache__/` | 15 dirs outside `.venv_rl`/`iFogSim2-vendor`; ignored via `.gitignore:27` |
| `.project`, `KET QUA DAMMT/`, `report.pdf` | pre-existing protected local paths; ignored via `.gitignore:43/41/42`; untouched |
| `tools/`, `.venv_rl/`, `.opencode/`, `data/`, `.pytest_cache/`, `.idea/` | ignored local toolchain/env/workflow data; untouched |

`iFogSim2-vendor/` is tracked (523 files) and pristine; not ignored. `sim/` is untouched.

## 7. `.gitignore` recommendations (do NOT edit in this wave)

Suggested additions (apply in a separate follow-up, not part of this commit):

```gitignore
# generated Java parity fixture (regenerated by v2/tests/verify_java_bridge_parity.py; never commit)
v2/reports/v2_java_parity_fixtures.json
# Kaggle canary output checkout (contains nested .git)
v2/reports/kaggle_canary_output/
# optional: pre-paperlock intermediate receipts/logs/pid scratch
v2/reports/*_stdout.txt
v2/reports/v22c_eval_pids.txt
v2/reports/v22c_train_pid.txt
v2/reports/_probe_*_module_d.json
v2/reports/_v211_probe_*_module_d.json
v2/reports/v21*
v2/reports/v212*
!v2/reports/v212_audit_m2a_m3.json
!v2/reports/v214_*
v2/reports/v213_*
# optional: intermediate checkpoints, retaining only frozen paper-lock checkpoint
v2/checkpoints/*
!v2/checkpoints/v22c_pilot_best.pt
!v2/checkpoints/v22c_pilot_best.json
```

Caveat: `.gitignore` negations must follow broad patterns; already-staged/committed files stay tracked. `v2/reports/v2_java_parity_fixtures.json` is currently **not** ignored (`??`) and must remain excluded from `git add` manually.

## 8. Exact `git add` command (run ONLY after both planned files are written, with operator approval)

```powershell
git add -- "docs/V2_FINAL_COMMIT_CHECKLIST.md" "docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md" "docs/V2_PHASE2_FOUNDATIONAL_AUDIT.md" "docs/V2_PHASE2_LOCAL_READY_REPORT.md" "docs/V2_PHASE2_V211_POC_REPORT.md" "docs/V2_PHASE2_V212B_REWARD_REPLAY.md" "docs/V2_PHASE2_V212_PROOF_OF_LIFE.md" "docs/V2_PHASE2_V212_TRUTH_AUDIT.md" "docs/V2_PHASE2_V214_PROOF_OF_LIFE.md" "docs/V2_PHASE2_V21_POC_REPORT.md" "docs/V2_PHASE2_V21_STEP1_REPORT.md" "docs/V2_PHASE2_V22B_DOMAIN_ALIGNED_PILOT.md" "docs/V2_PHASE2_V22C_PHYSICS_IDENTIFIABILITY_AUDIT.md" "docs/V2_PHASE2_V22C_SAFERESIDUAL_PILOT.md" "docs/V2_PHASE2_V22_MULTIEP_PILOT.md" "v2/checkpoints/v22c_pilot_best.json" "v2/checkpoints/v22c_pilot_best.pt" "v2/contracts/CONTRACT.md" "v2/contracts/shadownet_v2_schema.json" "v2/env/shadow_observer.py" "v2/env/unified_batch.py" "v2/env/vec_edge_env.py" "v2/eval/eval_v22_pilot.py" "v2/eval/eval_v2_final_locked_test.py" "v2/eval/eval_val_v2.py" "v2/eval/val_baselines_v1_exact.json" "v2/eval/val_selector_v22.py" "v2/gen/procedural_gen.py" "v2/java_bridge/IFogSim2ShadowNetAdapter.java" "v2/java_bridge/MiniJsonParser.java" "v2/java_bridge/README.md" "v2/java_bridge/RuleProactiveQueue.java" "v2/java_bridge/ShadowNetV2Inference.java" "v2/java_bridge/VerifyJavaParity.java" "v2/kaggle/canary/kaggle_v2_canary.ipynb" "v2/kaggle/canary/kernel-metadata.json" "v2/models/_gate5_shadownet.json" "v2/models/_smoke_shadownet.json" "v2/models/json_codec.py" "v2/models/rb_base.py" "v2/models/shadownet_v2.py" "v2/reports/phase1_gate_receipts.json" "v2/reports/ppo_identity_receipt.json" "v2/reports/ppo_overfit_gate_receipt.json" "v2/reports/v212_audit_m2a_m3.json" "v2/reports/v214_pol_trackA.json" "v2/reports/v214_pol_trackB.json" "v2/reports/v214_proof_of_life_receipt.json" "v2/reports/v214_smoke_receipt.json" "v2/reports/v214_w1_snr_probe.json" "v2/reports/v214_w3a_gate.json" "v2/reports/v22_eval_trackA.json" "v2/reports/v22_eval_trackA_final.json" "v2/reports/v22_eval_trackB.json" "v2/reports/v22_eval_trackB_final.json" "v2/reports/v22_pilot_receipt.json" "v2/reports/v22_smoke_receipt.json" "v2/reports/v22_train_receipt.json" "v2/reports/v22_w1_blueprint.json" "v2/reports/v22b_eval_trackA_best.json" "v2/reports/v22b_eval_trackA_best_trained.json" "v2/reports/v22b_eval_trackA_final.json" "v2/reports/v22b_eval_trackB_best.json" "v2/reports/v22b_eval_trackB_best_trained.json" "v2/reports/v22b_eval_trackB_final.json" "v2/reports/v22b_pilot_receipt.json" "v2/reports/v22b_smoke_receipt.json" "v2/reports/v22b_train_pool_manifest.json" "v2/reports/v22b_train_receipt.json" "v2/reports/v22b_w1_domain_audit.json" "v2/reports/v22c_audit_m1_obs_and_gen.json" "v2/reports/v22c_audit_m2_physics.json" "v2/reports/v22c_audit_m3_identifiability.json" "v2/reports/v22c_eval_trackA_best.json" "v2/reports/v22c_eval_trackA_best_trained.json" "v2/reports/v22c_eval_trackA_final.json" "v2/reports/v22c_eval_trackB_best.json" "v2/reports/v22c_eval_trackB_best_trained.json" "v2/reports/v22c_eval_trackB_final.json" "v2/reports/v22c_physics_identifiability_receipt.json" "v2/reports/v22c_pilot_receipt.json" "v2/reports/v22c_smoke_receipt.json" "v2/reports/v22c_train_pool_manifest.json" "v2/reports/v22c_train_receipt.json" "v2/reports/v22c_w1_blueprint.json" "v2/reports/v2_final_locked_test_receipt.json" "v2/reports/v2_java_bridge_parity_receipt.json" "v2/reports/v2_java_bridge_w1_spec.json" "v2/reports/v2_locked_test_trackA.json" "v2/reports/v2_locked_test_trackB.json" "v2/reports/v2_paperlock_preunlock_qa.json" "v2/reports/v2_paperlock_w1_manifest.json" "v2/reports/v2_repo_seal_manifest.json" "v2/tests/audit_5m_condb_collapse.py" "v2/tests/audit_clean_a_inversion.py" "v2/tests/audit_foundations_phase2.py" "v2/tests/audit_v212_m2a_m3_headroom_domain.py" "v2/tests/audit_v212_m2b_rpq_overfit.py" "v2/tests/audit_v212b_reward_replay.py" "v2/tests/audit_v212b_sigma_landscape.py" "v2/tests/audit_v22c_m2_physics_8strata.py" "v2/tests/audit_v22c_m3_identifiability.py" "v2/tests/audit_v9_vs_v7.py" "v2/tests/forensics_v21_degradation.py" "v2/tests/module_d_probe.py" "v2/tests/post_5m_audit.py" "v2/tests/prebake_fast_subset_baselines.py" "v2/tests/run_module_d_v21.py" "v2/tests/run_v212_proof_of_life.py" "v2/tests/run_v213_proof_of_life.py" "v2/tests/run_v214_proof_of_life.py" "v2/tests/test_censored_gaussian_rb.py" "v2/tests/test_per_node_credit_sanity.py" "v2/tests/test_ppo_identity.py" "v2/tests/test_ppo_overfit_sanity.py" "v2/tests/test_v211_reward_alignment.py" "v2/tests/test_v21_node_critic_detach.py" "v2/tests/test_v21_obs_unmask.py" "v2/tests/test_v21_rb_base_parity.py" "v2/tests/verify_hybrid_batch_signal.py" "v2/tests/verify_java_bridge_parity.py" "v2/train/run_local_pilot.py" "v2/train/run_v22_multiep_pilot.py" "v2/train/train_pool_v22b.py" "v2/train/train_pool_v22c.py" "v2/train/train_recurrent_ppo.py"
```

Do **not** use `git add -A`, `git add .`, or `git add -f`; those would either stage the 154 excluded untracked files or force-add ignored artifacts. Never stage `v2/reports/v2_java_parity_fixtures.json`, `*.log`, `*.class`, `v2/java_bridge/build/`, `v2/reports/kaggle_canary_output/`, `shadownet-v2-canary.ipynb`, or intermediate checkpoints.

## 9. Conventional commit message

```text
feat(v2): seal V2 paper-lock evidence and pure-Java bridge parity

Freeze the V2.2c u40 paper-lock checkpoint (JSON+PT) and the one-shot
locked-test receipt, paper-lock manifest/pre-unlock QA receipt, and the
complete v214/v22/v22b/v22c evidence chain.

Add the zero-dependency pure-Java v2/java_bridge (JDK 21.0.12.1) with
javac -Xlint:all rc 0/0 warnings and VerifyJavaParity: 6023 actor params
in Python and Java, 16 scenarios x 130 ticks max abs diff 3.33e-16
(<1e-6), step-0 zero-head actions exact 0.0, and warmed-JVM latency.

Update Table 5 with pure-Java deployment/parity/latency evidence; Tables
1-4 remain char-identical. Scratch fixtures, logs, build outputs and
intermediate checkpoints are excluded from the commit.
```

Reminder: **single commit on `v2-adapter-ai` only after explicit operator approval; no `git push` (separate approval).**

## 10. Post-commit verification checklist

- [ ] Both planned files exist and match: `v2/reports/v2_repo_seal_manifest.json` parses as strict JSON (`json.load`, no NaN/Infinity); `docs/V2_FINAL_COMMIT_CHECKLIST.md` present; `docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md` is 50,123 B sha256 `deb10821...` (or verify prefix sha `e996227c...` / suffix sha `20e3f926...` unchanged and replacement 9,633 B, Tables 1–4 unmodified).
- [ ] `git diff --cached --name-only | Measure-Object -Line` shows **126** staged paths.
- [ ] `git diff --cached --name-only | Select-String -Pattern 'v2_java_parity_fixtures|\.log$|\.class$|v2/java_bridge/build|kaggle_canary_output|shadownet-v2-canary\.ipynb$'` returns no output.
- [ ] `git diff --cached --name-only` contains no path from §5 (154 excluded paths), especially `v2/reports/v22c_eval_pids.txt`, `v2/reports/v22c_train_pid.txt`, `v2/checkpoints/v22c_pilot_u40.pt`.
- [ ] Run the single commit from §9 (only after approval).
- [ ] `git show --stat --oneline HEAD` reports **126 files changed**; `git show --name-only --format= HEAD | Measure-Object -Line` = 126.
- [ ] `git ls-tree -r --name-only HEAD -- v2/java_bridge` shows exactly the 5 `.java` sources + `README.md` (no `build/` `.class`).
- [ ] `git ls-tree -r --name-only HEAD | findstr /C:"v2_java_parity_fixtures.json" /C:".log" /C:".class" /C:"kaggle_canary_output"` returns nothing.
- [ ] `git status --porcelain=v1 -uall` shows only the **154 excluded untracked entries** (no staged/modified files); `git branch --show-current` is `v2-adapter-ai`; `git log -1 --oneline` shows the seal commit; **no push**.

**Forbidden-command reminder:** NO `git add`/`git commit`/`git push` was executed by `bf-qa-audit`; no `git push`, force, or history rewrite; do not edit `.gitignore`, `sim/`, `iFogSim2-vendor/`, `.project`, `KET QUA DAMMT/`, or `report.pdf` in this commit.
