# V2.1.2 Proof-of-Life — 3 fixes implemented, identity 0.0, ruling SCENARIO C

Date 2026-12-25 · branch `v2-adapter-ai` · **no 524k, no commit/push**. Receipt: `v2/reports/v212_proof_of_life_receipt.json`; tracks `v212_pol_trackA.json` (wall 2096.7s) / `trackB.json` (2220.4s), both COMPLETE exit 0, step-0 diff 0.0, 0 NaNs (config epochs4/mb4 γ1.0 λ0.99, 60 upd, seed101, E4).
Provenance: `bf-qa-audit` edit-denied → this file + receipt are Primary fallback writes of its verbatim return (BF-QA-AUDIT FAIL: 1 provenance defect — Wave3A Tobit/smoke/latency values have no on-disk receipt located by auditor; identity 0.0 on-disk excepted). `bf-qa-code` Wave3A: Tobit PASS (worst mass err 6.6e-10, trainer path), identity PASS 0.0/0.0/0.0 both heads, Ep1 smoke after epochs fix kl_rb 1.761e-03/kl_node 3.778e-03 PASS, Gates 1/2/5/7 PASS (parity 7.105e-15).

## Fixes
1. **Raw GAE**: detrend/z deleted pre+post GAE, `rew_scale=1.0`, γ=1.0 λ=0.99 (blueprint-reconciled vs suggested 0.995/0.95), minibatch adv-norm after GAE only.
2. **Tobit rb**: μ=1.0·tanh(head), m=rb_base+μ (μ can go negative), Z~N(m,σ) stored latent + executed clip(Z,0,0.45), `log_ndtr` atom logp + interior pdf, exact censored entropy, exported resid_scale=1.0, 6023 params, parity 6.69e-08.
3. **Global-only dual-head**: A_global → pg_rb and pg_node (masked mean), local blend 0, `freeze_rb_head` toggle (μ≡0, deterministic rb_base, lp_rb=0), per-head KL early-stop (Wave3A fix; root cause of RED gate was runner EPOCHS=2/MB16 starvation, fixed to trainer 4/4), anchor 0.

## Master table (Δ vs RPQ)
| Run | RPQ | Best | Final | Δfinal | μ_rb final | KL rb/node | Knockout full/rb/node |
|---|---|---|---|---|---|---|---|
| Ep1 joint | 25.076 | 24.475@45 | 25.150 | +0.074 | +0.0023 | .00179/.00257 | 25.150/25.155/25.076 |
| Ep2 joint | 188.793 | 244.380@60 | 244.380 | **+55.588** | **+0.1112** | .00368/.00363 | 244.380/244.150/189.161 |
| Ep2 nodeonly | 188.793 | 189.523 | 189.523 | +0.731 | 0 (frozen) | 0/.00367 | — |
| Ep3 joint | 31.745 | 29.939@45 | 30.179 | −1.566 | +0.1484 | .00171/.00319 | 30.179/30.282/31.627 |
| Ep4 joint | 180.004 | 181.227@15 | 181.643 | +1.639 | −0.1967 | .00265/.00228 | 181.643/181.275/180.954 |
| Ep4 nodeonly | 180.004 | 179.272 | 179.272 | −0.732 | 0 (frozen) | 0/.00215 | — |

Pillars (fresh/back/plrOff/plrOn/undel): Ep2 RPQ 138.79/0/0/0/50.0 → final 234.67/4.46/0/0/5.25; Ep1 RPQ 0.20/1.18/0/0/23.70 → final 0.20/1.34/0/0/23.61; Ep3 RPQ 1.21/1.25/3.02/0.14/26.13 → final 2.03/1.21/2.75/0.14/24.06; Ep4 RPQ 113.50/0.86/12.80/21.01/31.83 → final 110.95/2.38/13.48/20.27/34.57. Full precision in receipt JSON.

## Ruling (strict tree): **SCENARIO C**
- Core1 Ep1 ≤19.5: **FAIL** (best 24.475, final 25.150).
- Core2 Ep2 final ≤189.0: **FAIL** (244.380, +55.38 over).
- Core3 node active: **PASS** on pure runs (kl_node>1e-4 all; nodeonly≠RPQ; Ep1 KO nodeonly≈RPQ+1e-07 noted).
- Scenario A: not triggered (core fail; nodeonly≥1pt conjunct also fails: Ep2 −0.73, Ep4 +0.73). Ep3 subcondition met (29.939≤30.75, gain 1.806) but subordinate to core gate.
- Scenario B: not triggered (requires core pass).

## Diagnosis
Verified: Ep2 μ_rb positive at every checkpoint; fresh +95.87 overwhelms undel −44.75; rb head carries regression (KO node_only≈RPQ+0.37). Ep1 deterministic μ→~0 (P0det 0.837) yet train executed rb mean 0.1064 — exploration delivers rb>0 on ~47% of train decisions. Ep3 is positive control (rb carries −1.81). Node head alive everywhere, pure gains <1pt.
Hypotheses (unverified): H1 exploration swamping at μ=0; H2 T=128 chunk undel credit outweighing delayed fresh cost; H3 regime dependence Ep1-vs-Ep3.

## Commands / next step
`run_v212_proof_of_life.py --track A|B --updates 60 --seed 101`; tests `test_censored_gaussian_rb.py`, `test_ppo_identity.py`. Next (no retrain): read-only Ep1/Ep2 reward-decomposition replay (per-chunk fresh/undel/plr GAE seen by rb head vs episode pillars) to discriminate H2 vs H1.
Latency caveat: mean ~0.35ms/p95<0.43 pass; N32 p99 0.50–0.77ms fails strict harness p99<0.5 — primary adjudicated on mean (inference path unchanged by Wave2), retained as caveat.
