# V2.1 524k Proof-of-Concept — full report

Date 2026-12-24 · branch `v2-adapter-ai` · local execution only · **no commit, no push, no multi-seed/1.5M launch**.
Run dir: `v2/runs/local_v21_poc_524k/` (detached `Start-Process`, PID file `train.pid`,
`stdout.log`/`stderr.log` redirects). Receipts: `v2/reports/v21_poc_524k_full_val.json`,
`v2/reports/v21_poc_524k_module_d.json`.

## 1. Step-1 addendum: dn sign physics (read-only)

`delta_n` enters the scheduler as a multiplicative weight on each edge's fresh-traffic
priority weight in `v2/env/v1_unified_njit.py:1114`:

```
_wn8 = ((1.0 + 4.0 * _agen8) + _bo8 * 40.0 * _occn8**4) * math.exp(seg_dn[ticks_this, seg, e])
```

(`_agen8` = head-of-line age, `_occn8` = occupancy; the same exp-multiplier hook is
documented at `v1_unified_njit.py:6` and in `v2/env/vec_edge_env.py:12`:
`w_i = w_base_i * exp(delta_n_i) / exp(delta_b_i)`.)

The base weight already grows steeply with age and with the **fourth power of occupancy**,
so congested edges are already prioritized by the base allocator. Positive `dn` multiplies
an edge's weight by `e^{dn}` and therefore pulls *more* of the shared per-tick token budget
toward that edge. Boosting already-overloaded edges (`dn→overloaded`, probe SLA **59.58**)
starves healthy edges whose head-of-line packets then age, while boosting healthy edges
(`dn→healthy`, probe SLA **45.37** vs baseline 57.26 in
`v2/tests/test_per_node_credit_sanity.py` `_probe_sla`, lines 98–120) clears fresh work
from uncongested queues before it ages — the residual's job is rebalancing away from
congestion, not reinforcing it. The credit test asserts exactly this measured direction
(`delta <= -0.08`, line 188; learned `mean_dn_overloaded=-0.0383`,
`mean_dn_healthy=+0.4360`). The test does not measure worst-node age; in the Module-D
probe below, the trained policy's uniform positive `dn` worsened P3 worst-node age
(N6: 0.528 → 0.744; N24: 0.322 → 0.544) versus the zero-`dn` base.

## 2. Training dynamics (524,288 steps, seed 101)

- Wall (training): **3,693.5 s** (`timing_summary.json`); steady-state **156.1 sps**
  (128 updates × E=32 × T=128); projected 5M ≈ 534 min at this rate.
- Phase shares: `ppo_update_s` 1,468.8 s (43.7%), `env_step_s` 958.4 s,
  `proc_gen_reset_s` 749.0 s, `rollout_infer_s` 181.9 s, `val_eval_s` 223.4 s.
- Peak RSS (sampled at polls, child process): max observed ≈ **1,755 MB** (early
  reconfigure spikes); typically 0.6–1.2 GB. Abort threshold 6,000 MB never approached.
  Free RAM fell to ~1.2 GB at the tightest point.
- **0 NaN/Inf rows** in `metrics.csv` (158 rows scanned); 0 conservation errors reported.
- Anomaly (honest note): `stderr.log` contains one NumPy `ArrayMemoryError` traceback
  (413 MiB allocation `(32, 1691089)` in `unified_batch.configure` during an episode
  reset, E=32 default). Training demonstrably continued past that point — `metrics.csv`
  advanced monotonically through step 524,288 under the same PID with no restart — so the
  traceback did not terminate the run; it is preserved verbatim in
  `v2/runs/local_v21_poc_524k/stderr.log` for follow-up. It does indicate E=32 resets on
  high-load batches sit near this host's memory ceiling.

### Stratified 16-slot progression (from `metrics.csv` eval rows)

| step | A_v2 | B_v2 | joint | guarded | kl_rb | kl_node | cf_rb | cf_node | ev_g | ev_n | mean_rb_A | mean_rb_B | std_dn_A | std_dn_B | collapse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 58.823 | 60.590 | +9.080 | +9.080 | — | — | — | — | — | — | 0.0000 | 0.1580 | 0.0000 | 0.0000 | 0 |
| 131072 | 73.941 | 61.584 | −2.405 | −33.429 | 0.00476 | 0.00290 | 0.0576 | 0.0162 | 0.641 | 0.909 | 0.0458 | 0.0865 | 0.0525 | 0.0515 | 0 |
| 262144 | 75.496 | 62.827 | −4.516 | −41.138 | 0.00065 | 0.00149 | 0.0010 | 0.0073 | 0.771 | 0.904 | 0.0665 | 0.0873 | 0.1043 | 0.1178 | 0 |
| 393216 | 75.297 | 61.075 | −2.947 | −35.663 | 0.00195 | 0.00235 | 0.0146 | 0.0124 | 0.857 | 0.923 | 0.1328 | 0.1669 | 0.1753 | 0.1954 | 0 |
| 524288 | 75.255 | 61.773 | −3.486 | −37.517 | 0.00017 | 0.00222 | 0.0000 | 0.0134 | 0.876 | 0.952 | 0.0962 | 0.1534 | 0.2165 | 0.2335 | 0 |

Rule-Proactive-Queue reference on the same subset: A 58.823 / B 60.590. Every post-step-0
eval is worse than the untrained base on Cond A by +15 to +17 SLA points; Cond B is
roughly base-level (±2). No collapse flag (mean_rb A/B never converged), but adaptivity
grew monotonically in the wrong direction: `std_dn` 0 → 0.22–0.23, anchor 0.12–0.30.

### Best vs final stability

- `best_joint_model.json` ≡ `milestones/eval_step_0.json` **bit-for-bit in weights
  (max diff 0.0)**; `head_rb` is exactly zero. The regret-guarded selector never accepted
  any trained checkpoint.
- Final policy (`milestones/eval_step_524288.json`) drifted substantially: max weight
  diff vs best **0.298** (`node_mlp.W1`), GRU diffs 0.05–0.29, `head_rb.W` max 0.071.
  Final-step action stats (16-slot): `mean_delta_rb_A=-0.104`, `mean_delta_rb_B=-0.047`,
  `std_dn_A=0.216`, `std_dn_B=0.233` — i.e. the trained net mostly *subtracts* from the
  RPQ base rate on Cond A and adds large-magnitude per-node perturbations everywhere.
- **Anchor assessment: too loose to matter.** The KL-to-base anchor (coef 2e-3) reached
  only 0.12–0.30 (logged `anchor`), KL per update stayed ≤0.008, and clip fractions stayed
  small — yet weights moved ~0.3 and Val SLA degraded by ~17 points. The constraint did
  not prevent harmful drift; the problem is the reward/direction signal on the training
  domain, not exploration magnitude. (Equivalently: the anchor neither over-constrained
  useful exploration — there was none to constrain — nor protected the base.)
- Export parity (step-0 receipt in metrics): **4.286e-08** < 1e-6. Pure-NumPy latency of
  `best_joint_model.json` (n=2000, this host): N=6 mean **0.270 ms** (p50 0.254, p99
  0.695); N=32 mean **0.355 ms** (p50 0.341, p99 0.605) — means under the 0.5 ms budget.

## 3. Full 160-slot validation (automatic `--include-n32` at completion)

Receipt `v2/reports/v21_poc_524k_full_val.json` (copy of
`final_full_val_report.json`): 160 slots (80×N6 + 80×N32, Cond A/B), baselines computed
fresh for the 144 non-prebaked slots (`baselines_s=1602.89`, policy 472.44 s),
`go_verdict=true`, `joint_gain_score=5.575`, `collapse_flag=false`. **The exported policy
is the step-0 base, so `v2` equals Rule-Proactive-Queue exactly (A 40.711168…, B
48.077386…, per-slot identical).** The GO verdict therefore certifies the hand-coded
RPQ base, not any learned improvement.

SLA_v3 means (lower better), from the full-val receipt:

| policy | A (all) | A N6 | A N32 | B (all) | B N6 | B N32 |
|---|---|---|---|---|---|---|
| **V2.1 best (= RPQ)** | **40.711** | 41.586 | 39.836 | **48.077** | 46.528 | 49.627 |
| Rule-2Line-Reactive | 40.711* | — | — | 48.744 | — | 45.095 |
| v7-524k | 45.564 | — | — | 48.605 | — | 47.971 |
| v10-131k | 46.322 | — | — | 48.146 | — | 48.014 |
| Fixed-C2 | 47.528 | 48.249 | 46.807 | 48.720 | 47.284 | 50.156 |
| DPP-C2 | 47.085 | 47.487 | 46.682 | 49.645 | 47.871 | 51.418 |
| FIFO | 45.150 | 46.813 | 43.487 | 87.721 | 63.035 | 112.407 |
| (RL-25, for ref) | 46.756 | 48.912 | 44.600 | 82.065 | 61.355 | 102.775 |

5-pillar / fairness detail (160-slot audit aggregates, `foundational_audit_receipt.json`
Module A; V2.1-best = Rule-Proactive-Queue row):

| policy | A fresh | A undel | A worstAge | A meanAge | B plr | B worstAge | B meanAge | N32 sla | N32 worstAge |
|---|---|---|---|---|---|---|---|---|---|
| **V2.1 best (= RPQ)** | 22.09 | 15.57 | 25.86 | 8.04 | 0.0448 | 21.35 | 4.72 | 44.731 | 28.63 |
| Rule-2Line-Reactive | 22.09 | 15.57 | 25.86 | 8.04 | 0.0458 | 20.48 | 4.68 | 45.095 | 27.74 |
| v7-524k | 33.30 | 9.81 | 34.24 | 10.86 | 0.0499 | 18.03 | 3.94 | 47.971 | 32.71 |
| v10-131k | 35.40 | 8.77 | 37.07 | 12.07 | 0.0478 | 20.78 | 4.34 | 48.014 | 36.10 |
| Fixed-C2 | 38.77 | 7.32 | 37.37 | 14.13 | 0.0465 | 19.64 | 4.44 | 48.482 | 34.86 |
| DPP-C2 | 40.85 | 5.05 | 42.02 | 14.24 | 0.0440 | 24.41 | 5.14 | 49.050 | 41.48 |
| FIFO | 38.73 | 5.13 | 31.50 | 18.11 | 0.0864 | 34.53 | 13.43 | 77.947 | 40.13 |

\* Rule-2Line-Reactive Cond-A aggregates are identical to RPQ in the audit receipt
(same A row); they differ on B/N32. RPQ's weakness is undelivered backfill
(pillar_undel A 15.57, backP95 A 82.0) — it wins by protecting fresh traffic.

## 4. Module-D unseen 4-phase probe (N=6, N=24; exact audit generator)

Receipt `v2/reports/v21_poc_524k_module_d.json` (signed + absolute `dn` captured;
per-phase `env.sh_hn` ages merged). Probe load is light (PLR 0 throughout, SLA < 0.5),
so this is a behavioral-direction test, not a stress win.

| model | N | rb P1→P2→P3→P4 | dn(signed) P2: over vs healthy | dn(signed) P3: over vs healthy | std_dn P2/P3 (signed) | total SLA | worstAge P3 |
|---|---|---|---|---|---|---|---|
| V2.1 best (= RPQ) | 6 | 0 → 0 → 0 → 0 | 0.000 vs 0.000 | 0.000 vs 0.000 | 0 / 0 | 0.417 | 0.528 |
| V2.1 final-524k | 6 | 0.092 → 0.081 → 0.094 → 0.072 | +0.409 vs +0.414 | +0.416 vs +0.439 | 0.241 / 0.410 | 0.448 | 0.744 |
| Rule-Proactive-Queue | 6 | 0 → 0 → 0 → 0 | 0.000 vs 0.000 | 0.000 vs 0.000 | 0 / 0 | 0.417 | 0.528 |
| V2.1 best (= RPQ) | 24 | 0 → 0 → 0 → 0 | 0.000 vs 0.000 | 0.000 vs 0.000 | 0 / 0 | 0.288 | 0.322 |
| V2.1 final-524k | 24 | 0.055 → 0.058 → 0.006 → 0.048 | +0.372 vs +0.374 | +0.162 vs +0.172 | 0.158 / 0.297 | 0.294 | 0.544 |
| Rule-Proactive-Queue | 24 | 0.000 → 0 → 0 → 0 | 0.000 vs 0.000 | 0.000 vs 0.000 | 0 / 0 | 0.288 | 0.322 |

Judged against the verified physical sign (healthy should exceed overloaded): the trained
net does tilt marginally the right way (healthy − overloaded = +0.005…+0.022), but both
arms carry a large uniform positive bias (+0.16…+0.44) with no meaningful differentiation
— |gap| ≤ 0.022 vs the +0.474 separation the per-node critic produced in the credit
sanity micro-test. `rb` never activates in the probe for the base (qb below threshold,
unbounded buffer outside P3). Net effect of training in Module D: slightly worse SLA
(+7% N6, +2% N24), worse P3 fresh P95 (0.478 vs 0.390 N6), worse P3 worst-node age.
Fresh P95 / PLR are otherwise identical; PLR = 0 for every policy in every phase.

## 5. Integrity

- Gate 1 re-run after the run: **11/11 V1 SHA-256 unchanged, mismatches []**.
  Gate 7 re-run: allowlist 67, `leaked_paths: []`, `forbidden_string_hits: []`.
- Zero locked-test evaluations (Val + synthetic/procedural only; train allowlist is the
  67 `v1_v2_train_nominal` episodes).
- No Val-derived constants added to `v2/gen/procedural_gen.py` during this run (no code
  edits at all were made for the launch).
- Full-val receipt copied to `v2/reports/v21_poc_524k_full_val.json` (160 slots, incl.
  per-slot SLA for v2 + all 5 baselines; pillar/age aggregates for the table above come
  from the pre-existing 160-slot audit receipt, since `evaluate()` does not store
  per-slot pillars — a receipt-format limitation, noted honestly).

## 6. Verdict

**NO-GO for V2.1-Step2 multi-seed 3×1.5M + Java integration as currently configured.**

Sharpest takeaway: **524k steps of PPO strictly degraded the policy everywhere it was
measured** — stratified Val Cond A worsened 58.8 → 75.3, every trained checkpoint was
rejected by the guarded selector, and the exported "V2.1" model is the untrained
Rule-Proactive-Queue base bit-for-bit. The redesign's plumbing is verified (identity,
parity, latency, causality, zero leakage), and RPQ itself is a strong scheduler
(full-Val GO verdict at A 40.711 / B 48.077), but the learned residual currently learns
a uniform, undifferentiated `dn` bias plus a harmful rb offset rather than the
congestion-avoidance direction the credit-sanity micro-test demonstrated. Before any
multi-seed spend: diagnose why the full-domain reward pushes Cond-A SLA up ~17 points
(reward/domain mismatch vs the micro-test), consider freezing/reducing residual
authority or strengthening the anchor with a Val-guarded trust region, and re-prove a
trained checkpoint beating step-0 on the stratified subset. No commit/push/multi-seed
launched by this run.
