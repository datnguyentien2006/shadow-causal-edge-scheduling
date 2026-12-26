# V2.1.1 524k Proof-of-Concept — reward-hack cure, domain fix, memory fix, honest verdict

Date 2026-12-25 · branch `v2-adapter-ai` · local only · **no commit/push/multi-seed**.
Run: `v2/runs/local_v211_poc_524k/` (detached, `train.pid`, distinct stdout/stderr logs).
Receipts: `v2/reports/v211_poc_524k_full_val.json`, `v2/reports/v211_poc_524k_module_d.json`,
`v2/reports/v21_forensics_receipt.json` (predecessor diagnosis).

## 1. Step-1 micro-inspection (exact facts)

**(a) Train32-A rewarded rb>0 because "Cond A" secretly had finite buffers.**
Regenerating the forensics Train32 batch with the pre-fix generator:
Cond-A episodes had `b_cap ∈ {0 (43.8%), 60, 74, 110, 118, 130, 133, 220, 235, 243}` —
i.e. **56% of training "Cond A" episodes carried tiny finite buffers** (β was an
independent 55% coin flip in `_size_episode`), where raising rb clears backfill before
overflow. Real Val-A is always unbounded (b_cap=0): undel 21.28 there is dominated by
the two capped faulty-ep001 slots (undel 50.0, fresh 139–150), a fresh-saturation
regime where rb>0 is catastrophic. Train32-A realized ρ (pre-fix): p50 1.014, p90 1.473.
**(b) Culprit terms** (`v2/train/train_recurrent_ppo.py`): `_node_cost_from_env`
(lines 257–274 pre-fix) charged `0.30·log1p(qb/1200) + 0.15·fill_unb` **even when
b_cap=0**, so r_local (`−ΔC`, line 379) paid the policy for clearing backfill via rb>0
while the fresh-age term (0.20 weight) under-priced the resulting fresh explosion;
blended at 0.6 (`r_credit = 0.4·rg + 0.6·rln`, old line 510) it hijacked the shared
GRU trunk through the node-policy loss. Measured pre-fix: r_credit rose on Val-A
(SLA +16.4), Val-B (+1.2), Train-B (+1.5).

## 2. Fixes applied (no hard-gating of resid_rb, no Val constants)

1. **Reward cure** (`train_recurrent_ppo.py`): qb/fill terms in `_node_cost_from_env`
   are now exactly 0 when `b_cap==0` (finite-buffer overflow pressure only); blend
   kept at the original 0.4/0.6 after measurement showed the cost cure alone flips
   the local term's sign (Val-A Δr_local_raw: +0.038 → −0.092) and that cutting the
   local weight to 0.15–0.30 starved Gate-A/credit differentiation. Anchor coefficient
   ended at **0** after Gate-A iteration (1.5e-2 and 1e-3 both choked the clipfrac
   lower bound; 2e-3 also failed clean-A cf after the cost change) — the genuine
   protection is the cured reward + domain + guarded selector, reported honestly.
   `r_global` (= −SLA_v3 exactly) untouched; Factored PPO unchanged.
2. **Domain** (`procedural_gen.py`): regime-tied buffers — Cond-A always unbounded,
   Cond-B always finite (β logU[6,50]); no 3 consecutive `node_derating` phases;
   derate factors moderated in phases (0.55–0.80) and archetypes (0.45–0.80) with a
   global capacity floor `mult ≥ 0.65`; synthetic backfill mix 1.4→0.7. Post-fix
   96-episode sample: realized ρ p50 1.031, p95 1.518 (Train32-A p95 1.399, p50 1.123);
   0 episodes with 3× derating. Verification (32 eps): RPQ vs uniform rb=0.20 on
   Train-A: 87.71 vs 87.33 (**not trivially beaten** ✓); RPQ vs rb=0 on Train-B:
   79.65 vs 79.07 (**not strongly beaten** ✗ — reported, see §6).
3. **Memory** (`unified_batch.py` + `vec_edge_env.py`): grow-only workspace reuse —
   buffers whose allocated shape covers the new need are kept (zero-semantics ones
   re-zeroed); all other old arrays are freed (`None` + `gc.collect()`) **before**
   allocating; `VecEdgeEnv` reuses the `UnifiedBatch` object across resets when the
   shape contract matches. `v1_unified_njit.py` untouched (Gate-2 parity intact).
   Stress: 10× E=32 resets, m1 up to 2,157,423, **0 ArrayMemoryError, peak RSS 792 MB**.
4. **Module D + Val dedup**: new `v2/tests/run_module_d_v21.py` (original audit file
   intact) with real backfill via localized outages (kernel classifies down-generated
   packets as backfill), binding finite B_cap (β=15) whole episode, derated P3.
   Stratified-16 selection now skips byte-identical episode dirs across suites
   (N6/N32 ep000 derated≡faulty, ep003 too): faulty picks ep001+ep002; baselines
   rebaked (`baseline_cache=HIT`, baselines_s=0.00 in training evals).

## 3. Pre-train gates (all 7 PASS)

| gate | result |
|---|---|
| 1 Reward alignment (`test_v211_reward_alignment.py`) | **PASS** 0 inversions at trainer weights on RAW episode totals (Val-A Δr_credit_new −9.21, Val-B −0.56, Train-B −0.61; standardized sums are degenerate ≈0 for any policy — documented in script) |
| 2 `test_ppo_identity.py` | **PASS** max_logp_diff 0.0, KL 0.0, clipfrac 0.0 (both heads) |
| 3 Per-node credit sanity | **PASS** SLA 57.26→45.56 (drop 11.69 ≥6), Δ = −0.6606 ≤ −0.08 |
| 4 Gate A | **PASS** clean_A drop 15.2% (KL 0.005065, cf 0.0118, EV 0.9972), imperfect_B drop 2.45% (KL 0.004441, cf 0.0118, EV 0.9958), 0 NaNs (iter8; iters 1–7 receipts in `gateA_v211_iter*_stdout.txt`) |
| 5 Memory stress | **PASS** 10 resets, peak 792 MB |
| 6 Step-0 equiv/parity/latency | **PASS** worst |Δ| = 0.0 on refreshed 16 slots; JSON parity 6.69e-08 / 8.86e-08; latency (same codec) N6 mean 0.270 ms, N32 0.355 ms |
| 7 Gates 1/2/3/5/7 | **PASS** Gate2 parity 7.105e-15, 11/11 V1 SHA, Gate3 pre 0.0/post 463.0, Gate5 1.589e-07, Gate7 67 allowlist 0 leaks |

## 4. Training dynamics (524,288 steps, seed 101)

Wall **4,683.3 s**, steady **121.5 sps**, sampled peak RSS ≈2,110 MB (early polls;
typically 1.2–1.6 GB), **0 ArrayMemoryError / 0 Traceback in stderr.log** (only
matplotlib legend warnings), 0 NaN rows. Stratified-16 (refreshed subset; RPQ =
step-0: A 111.862 / B 97.131):

| step | A | B | joint | guarded | kl_rb | kl_node | ev_g | ev_n | mean_rb_A | mean_rb_B | std_dn_B | collapse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 111.862 | 97.131 | +8.222 | +8.222 | — | — | — | — | 0.000 | 0.168 | 0.000 | 0 |
| 131072 | 133.608 | 99.067 | −0.939 | −47.105 | 0.00319 | 0.00128 | 0.664 | 0.800 | 0.234 | 0.307 | 0.069 | 0 |
| 262144 | 133.095 | 98.328 | −0.368 | −44.029 | 0.00145 | 0.00327 | 0.825 | 0.862 | 0.175 | 0.249 | 0.111 | 0 |
| 393216 | 134.991 | 100.984 | −2.441 | −55.206 | 0.00122 | 0.00267 | 0.865 | 0.879 | 0.228 | 0.201 | 0.203 | 0 |
| 524288 | 134.820 | 100.734 | −2.248 | −54.172 | 0.00006 | 0.00319 | 0.836 | 0.867 | 0.268 | 0.284 | 0.294 | 0 |

**`best_joint_model.json` is again step 0** (metadata step=0, head_rb ≡ 0, maxdiff vs
step-0 milestone = 0.0; guarded score never improved). Final policy drifted 0.319 max
weight diff and raises rb on Cond-A (mean 0.268 vs RPQ 0.0) — the same failure shape
as V2.1, now on the refreshed subset. Training was slower (121 vs 156 sps) due to
host load contention during pre-train gates.

## 5. Full 160-slot validation + fixed Module D

Full val (`v211_poc_524k_full_val.json`, baselines 2010.9 s + policy 483.9 s):
v2 = RPQ exactly (A 40.711 / B 48.077 / N32 44.731, GO verdict certifying the base).
Pillar/fairness table identical to the V2.1 report §3 (audit Module-A aggregates).

Fixed Module D (`v211_poc_524k_module_d.json`): FIFO PLR P3 4.0% (N6) / 8.8% (N24),
totals 55.30 / 64.86; RPQ rb 0→0→**0.188/0.207**→0 (P1→P4), totals 58.13 / 63.95;
best ≡ RPQ bit-for-bit. Final-524k: rb 0.24–0.35 all phases, dn overloaded ≥ healthy
(P2 N6 +0.962 vs +0.802 — wrong side of verified physics), totals 54.78 / 63.82
(slightly better than RPQ *in this synthetic probe only*, driven by rb>0 clearing
undelivered backlog — the regime imbalance that also misleads training).

## 6. Verdict

**NO-GO for V2.1-Step2 multi-seed 3×1.5M + Java integration.**

All four engineering fixes verifiably work (alignment gate clean, domain semantics
corrected, memory leak eliminated with 0 errors in a full 524k run + ~40 min full
val, Module D now discriminates, Val subset de-duplicated), and every pre-train gate
passes — yet PPO **still** never beats step-0 RPQ on real Val: the trained residual
raises rb on clean-A (0.27 mean vs 0) and Val-A degrades +22–23 points by 131k.
Sharpest takeaway: with the reward hack cured at the episode-total level, the
remaining failure is the *standardized advantage pipeline itself* (per-timestep trend
removal + per-regime z-scores make episode reward sums ~0 for every policy) combined
with a training domain whose undelivered-backlog pressure still pays for rb>0 —
the next iteration must fix credit assignment at the advantage level (e.g. unstandardized
or baseline-anchored advantages, or train-time evaluation guarding), not just reward
definition. No commit/push/multi-seed launched.
