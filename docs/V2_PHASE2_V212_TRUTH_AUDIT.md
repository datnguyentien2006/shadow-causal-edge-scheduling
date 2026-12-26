# V2.1.2 Truth Audit — M1 complete / M2B partial / M2A partial-52 (Wave1 taken as-is)

Date 2026-12-25 · branch `v2-adapter-ai` · read-only audit, **no training, no edits to existing source, no commit/push**.
Receipt: `v2/reports/v212_truth_audit_receipt.json`; inputs `v212_audit_m1_code.json`, `v212_audit_m2b_rpq_overfit.json` (exit=1), `v212_audit_m2a_m3.json` (52/160).
Provenance: subagent model pin updated to `opencode/muse-ember-1.1-free#medium` (all 5 bf agents). `bf-work-research`+`bf-qa-audit` are edit-denied → M1 JSON and this report/receipt written by Primary fallback from their verbatim returns. `bf-qa-code`: FAIL (3 defects = partial coverage, see §6); `bf-qa-audit`: FAIL (3 dispatch-claim defects, corrected herein).

## Verdict up front

1. **Legacy pipeline destroys absolute credit (M1 CONFIRMED).** Per-timestep cross-env detrend forces batch/regime advantage sum ≡0 for *any* policy — node pre-GAE `train_recurrent_ppo.py:514-534` (helper `:284-320`, demean `:303-314`, double-standardize `:531-534`), global post-GAE `:488-500`. Raw telescopes to −SLA_T (`vec_edge_env.py:312-316`) but never reaches the gradient. Raw −188.79/−246.82 both detrend to 0.0.
2. **rb exploration is one-sided and mis-scored (M1 CONFIRMED).** Sample `u~N(mu,sigma)` `:350`, executed `clip(rb_base+u,0,0.45)` `:360-362`, logp on *unclipped* u `:111-127`. At base=0, σ_init=exp(−1.2)=0.301194: **E[rb]=0.111212**, 50% atom at 0, P_upper=0.0676 (Gate-A σ=0.234570: E=0.091108). Trust region constrains latent, not executed, action. dn/db: no init atom (z=8.96).
3. **Legacy Gate-A never measured above-RPQ learning.** Benchmark Fixed-C2 246.8168 (`val_baselines_v1_exact.json`), true RPQ on faulty ep001/A = **188.7926**; start ≈RPQ (init_gain=0.05, test `:85`), no step-0 eval; binding failure every iteration = clipfrac floor 0.01 (iter2 0.0039/0.0079, iter4B 0.0079 despite drop 3.081, iter6A 0.0079 despite drop 37.015); anchor coef ended 0.0 (`:618-620`).
4. **Clean PipeB did NOT beat RPQ (M2B partial).** Ep1: RPQ 25.075521 (step-0 net diff 0.0), PipeA best 25.075322 (0.000199 below = jitter, undel identical), PipeB best 25.081789/final 25.083512 (worse). Attribution B: dn/db-only ≡ RPQ exactly, delta_rb-only +0.007991 worse — rb head slightly harmful, node head zero. Ep2 (log only): PipeA 188.793→250.871 monotonic catastrophe; PipeB upd10 215.896 → upd20 back to exactly 188.793 (mean_rb→0), then stops. PipeB removed the catastrophe, showed **zero positive learning**. EV traces explode on Ep1 (PipeA last −119,791; PipeB −290,396 — critic instability, qa-code defect 3).
5. **Realistic ceiling is small (M2A COMPLETE 160/160, amended).** Leaked per-slot static-rb oracle: overall **+1.665 pts (3.8%)**, CondA +2.493 (6.1%), CondB +0.837 (1.7%), N32 +0.837. RPQ cross-check vs full-val diff **0.0 exactly**. RPQ is already near the static frontier except saturated-faulty-A pockets (CondA rb\*: 40/80 at 0, 29/80 at 0.45). Causal-policy ceiling < leaked oracle.

## Module 2A complete table (160/160, RPQ cross-check diff 0.0)

| Stratum | n | RPQ | oracle | headroom pts (%) | rb*=0 frac | mean rb* |
|---|---|---|---|---|---|---|
| N6_derated_A | 20 | 13.725 | 11.030 | 2.695 (19.6%) | .45 | .173 |
| N6_derated_B | 20 | 26.846 | 25.997 | 0.848 (3.2%) | 0 | .280 |
| N6_faulty_A | 20 | 69.448 | 64.751 | 4.697 (6.8%) | .45 | .175 |
| N6_faulty_B | 20 | 66.210 | 64.474 | 1.735 (2.6%) | .10 | .233 |
| N32_derated_A | 20 | 9.099 | 7.971 | 1.127 (12.4%) | .55 | .185 |
| N32_derated_B | 20 | 29.753 | 30.136 | **−0.382 (−1.3%)** | 0 | .210 |
| N32_faulty_A | 20 | 70.573 | 69.120 | 1.453 (2.1%) | .55 | .180 |
| N32_faulty_B | 20 | 69.501 | 68.352 | 1.149 (1.7%) | .20 | .158 |
| **CondA80** | 80 | 40.711 | 38.218 | **2.493 (6.1%)** | .50 | .178 |
| **CondB80** | 80 | 48.077 | 47.240 | **0.837 (1.7%)** | .075 | .220 |
| **overall160** | 160 | 44.394 | 42.729 | **1.665 (3.8%)** | .288 | .199 |

Pillars RPQ→oracle (overall): fresh 23.93→23.18, back 2.17→2.37, plr_off 1.51→1.74, plr_on 1.85→1.78, undel 14.94→13.65. Top-5: ep012|N6_faulty|A +24.06 (0.45), ep015 +20.76, ep018 +19.30, ep014|B +11.21, ep001|B +11.15. Caveat: static grid excludes adaptive RPQ (N32_derated_B oracle loses); per-slot choice leaked.

## Module 2B table (partial)

| Slot | RPQ step0 | PipeA legacy best/final | PipeB clean best/final |
|---|---|---|---|
| Ep1 ep000\|N6_derated\|A | 25.075521 | 25.075322 / 25.075322 | 25.081789 / 25.083512 |
| Ep2 ep001\|N6_faulty\|A | 188.792621 | 223.394@10 → 250.871@60 | 215.896@10 → 188.793@20, log ends |
| Ep3/Ep4 | — NOT DONE (exit=1) | — | — |

Limitations (JSON): T=128 chunks, epochs=2, MB=16, E=4, equal A/B; no transfer claim to full T=1312 trainer.

## Module 3 — COMPLETE (Parts 2+3, amended)
H1 2000t Train-A (ρ=1.126): rb0 SLA 92.73 (undel 23.78/fresh 66.35), best rb0.10 87.34, RPQ=rb0. H2 +300t calm tail: rb0 92.59, best 0.10 86.15 — tail does **not** remove the rb>0 incentive (undel still 22.71; arrivals continue). H3 6550t A (n=8, ρ=1.260 separate sample): rb0 277.50 wins, fresh 245 dominates — **confounded** by higher-ρ sample, stated honestly. **Drift diagnosis:** at 2000t Train-A is undel-dominated; rb0.10 cuts undel −13.1 for fresh +8.3 (net −5.4), so drift to rb_A≈0.268 is regime-rational at 2000t and harmful in fresh-saturated 6550t val. Train-B (ρ=0.96): RPQ 74.35 **beats** rb0 77.48 on this sample (earlier 79.65-vs-79.07 sample differs — sample variance, not contradiction).
Stratified-16: A 111.862 (2.75× full), B 97.131 (2.02×); 4 faulty ep001/002 slots = 94.2%A/85.7%B of subset sum, top-2 alone ~50%/47%; excl. top-2 still A 73.44 (1.80×). The subset is effectively a faulty-saturation probe that overweights 4 outliers in model selection.

## QA gate (Wave 2, both FAIL-with-defects → defects are coverage, not integrity)

- **bf-qa-code**: 11/11 V1 SHA-256 PASS (manifest PASS too); tracked-source `git diff` hash **identical** to pre-task `F918AD34…` (UTF-8 method; only new untracked audit files); zero locked-test access (val-only, guard asserts in both scripts); numerics cross-check exact (Ep1 RPQ M2B≡M2A≡full-val, diff 0.0; E[rb] recomputed 0.111212/0.091108). Defects: M2B incomplete, M2A incomplete, Ep1 EV explosion.
- **bf-qa-audit**: 3 dispatch defects corrected — (1) 52/160 not 48 (48=chunk start), (2) PipeA Ep1 best 0.000199 *below* RPQ (jitter), (3) no Ep2 PipeB beyond upd20.

## Minimal V2.1.2 recipe (≤3 changes, receipt-backed)

1. **Delete detrend/z-score pre+post GAE** (`:488-500`, `:514-524`, `:531-534`); keep minibatch advantage norm only. Necessary, not sufficient (PipeB still ≤RPQ).
2. **Global-only first run** (pg_node=0, drop 0.4/0.6 blend `:524`) until node credit passes its own overfit (attribution: node ≡ RPQ).
3. **Censored-Gaussian logp for rb head** — score executed `clip(N(mu,sigma),0,0.45)` with atoms at both bounds; preserves `0.45*tanh` mean + exact step-0 resid=0. Do not tanh-squash the sample.

No anchor/blend/entropy/LR retuning is receipt-justified. **Gate for any V2.1.2 run:** true-RPQ overfit (init_gain=0, step-0 asserted) on an Ep2-class faulty slot must beat RPQ before 131k/524k is launched.

## Honesty lists
**Verified:** M1 (3 findings); M2B Ep1 + Ep2-log; M2A COMPLETE 160 aggregates + M3 (bf-work-impl-b DONE); 11/11 SHA + diff-identical + zero locked access; full-val RPQ reference; V2.1.1 NO-GO unchanged.
**Unverified:** Ep2 PipeB upd30-60/attribution/mechanism; full-160/N32 ceiling; recipe efficacy (zero runs); T128 transfer.
**Not-done:** M2B Ep3/Ep4; M2A 108 slots + Parts 2/3; any V2.1.2 training. No commit/push/524k launched.
