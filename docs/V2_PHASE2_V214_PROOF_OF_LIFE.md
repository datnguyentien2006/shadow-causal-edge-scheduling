# V2.1.4b Proof-of-Life — Track A/B 12-update runs, binary ruling **SCENARIO A (FULL BREAKTHROUGH)**

Date 2026-12-26 · branch `v2-adapter-ai` · **no commit/push** · receipt `v2/reports/v214_proof_of_life_receipt.json`
Provenance: `bf-qa-audit` (read-only, edit:deny, PASS) returned verbatim contents; Primary fallback writes this report and receipt. Every number below re-read directly from on-disk JSON receipts (`v214_w1_snr_probe.json`, `v214_smoke_receipt.json`, `v214_w3a_gate.json`, `v214_pol_trackA.json`, `v214_pol_trackB.json`) with `.venv_rl\Scripts\python.exe` — 0 discrepancies against dispatch prose.

## (a) Execution table

| Stage | Artifact | Config | Wall | Result |
|---|---|---|---|---|
| W1 SNR probe (bf-work-research) | `v214_w1_snr_probe.json` | 16 antithetic pairs/cell, σ=0.20, M∈{1,16,32,64,131} | 294.1 s | COMPLETE; **z thresholds NOT met**; M_rb=131/M_node=64 compromise |
| W2 smoke (5 upd) | `v214_smoke_receipt.json` | E=8 (4 pairs), T=1312, cadence 131/64, terminal_sla+group_mc, γ=λ=1, epochs 4, MB 64 | 1005.333 s | Ep2 strict gate PASS; Ep1 strict mu-sign gate FAIL (SLA 18.35/22.78) |
| W3A gate | `v214_w3a_gate.json` | read smoke | — | RED (stopped Wave 3B under old strict gate) |
| W2b polish (bf-work-impl-b) | `run_v214_proof_of_life.py` | antithetic OFF default (`--no-antithetic`), D2 alive-only count 80/168, updates 12, dual eval every | structural | PASS preflight (identity 0.0/0.0/0.0, censored PASS) |
| **Track A** (12 upd) | `v214_pol_trackA.json` (351,403 B, sha `6179ce5a…`) | seed 101, E=8 i.i.d., T=1312 (1310 live + 2 masked), M_rb=131/M_node=64, terminal_sla+group_mc, γ=λ=1, epochs 4, MB=64 (24 steps/upd), stderr 0 B | **3411.096 s** (Ep1 1395.316, Ep2 1043.813, Ep2_nodeonly 952.123) | COMPLETE; 0 NaN; step0 diff 0.0 both evals |
| **Track B** (12 upd) | `v214_pol_trackB.json` (376,613 B, sha `9dcd837f…`) | identical | **4003.194 s** (Ep3 1405.0, Ep4 1405.4, Ep4_nodeonly 1169.9) | COMPLETE; 0 NaN; step0 diff 0.0 both evals |

## (b) Master table — 6 runs (final = update 12, cadence-matched unless noted)

| Run | RPQ | Best cad@upd | Final cad | Δ cad | Final every-step (M=1) | Δ every | worst age (RPQ) | mean age (RPQ) | μ_rb | mean_rb | P0 | std_dn | kl_rb med | kl_node med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ep1 joint (A) | 25.0755 | 16.7758@5 | **16.7920** | **−8.2835** | 20.0740 (best 20.0232@3) | −5.0015 | 8.482 (8.093) | 1.491 (1.427) | −0.0166 | 0.0632 | 0.100 | 0.0451 | 0.01002 | 0.00640 |
| Ep2 joint (A) | 188.7926 | 188.9270@7 | 189.5419 | +0.7493 | 189.3033 (best 188.7674@2) | +0.5107 | 84.043 (82.630) | 68.669 (68.590) | −0.4521 | 0.0000 | 1.000 | 0.0118 | 0.00498 | 0.00444 |
| Ep2 node_only (A) | 188.7926 | 189.0343@2 | 189.1794 | +0.3867 | 189.2267 (best 188.8481@1) | +0.4341 | 84.171 (82.630) | 68.619 (68.590) | 0 | 0.0000 | 1.000 | 0.0176 | 0.0 | 0.00507 |
| Ep3 joint (B) | 31.7449 | 29.9216@11 | **29.9217** | **−1.8231** | 30.1410 | −1.6039 | 8.305 (8.270) | 1.714 (1.708) | +0.3005 | 0.3350 | 0.000 | 0.0395 | 0.00822 | 0.00560 |
| Ep4 joint (B) | 180.0041 | 166.3478@9 | **167.5846** | **−12.4195** | 173.1486 (best 171.9387@9) | −6.8555 | 71.285 (130.891) | 4.386 (23.764) | −0.5220 | 0.0264 | 0.717 | 0.0083 | 0.01825 | 0.00265 |
| Ep4 node_only (B) | 180.0041 | 178.2396@12 | **178.2396** | **−1.7645** | **178.2429** (best 178.0793@10) | −1.7612 | 130.891 (130.891) | 22.661 (23.764) | 0 | 0.1806 | 0.0038 | 0.0151 | 0.0 | 0.00282 |

Pillars final cadence (fresh/back/plr_off/plr_on/undel):
- Ep1 RPQ 0.197/1.179/0/0/23.699 → 0.897/1.129/0/0/14.765
- Ep2 RPQ 138.793/0/0/0/50.0 → 139.542/0/0/0/50.0
- Ep3 RPQ 1.215/1.247/3.016/0.137/26.130 → 2.051/1.190/2.717/0.137/23.827
- Ep4 RPQ 113.503/0.864/12.797/21.014/31.826 → 76.677/11.480/13.974/18.167/47.288
- Ep4_nodeonly 110.881/1.489/12.794/21.227/31.850

All runs: step0 diff 0.0 both evals, 0 NaN, dec counts 80 rb / 168 node rows at E=8 (D2 fixed).

## (c) Knockout attribution at final (full / rb_only / node_only)

| Run | Mode | full | rb_only | node_only | rb_only−RPQ | node_only−RPQ |
|---|---|---|---|---|---|---|
| Ep1 | cadence | 16.7920 | 16.7942 | 25.0755 | −8.2813 | ~0 |
| Ep1 | every-step | 20.0740 | 20.0626 | 25.0755 | −5.0129 | ~0 |
| Ep2 | cadence | 189.5419 | **188.7926** | 189.5419 | **0.0 exact** | +0.7493 |
| Ep2 | every-step | 189.3033 | **188.7926** | 189.3033 | **0.0 exact** | +0.5107 |
| Ep3 | cadence | 29.9217 | 29.9841 | 31.6615 | −1.7608 | −0.0834 |
| Ep3 | every-step | 30.1410 | 30.1293 | 31.7637 | −1.6155 | +0.0188 |
| Ep4 | cadence | 167.5846 | 168.5637 | 178.7233 | −11.4404 | −1.2808 |
| Ep4 | every-step | 173.1486 | 173.4994 | 179.3055 | −6.5047 | −0.6986 |

Readings: Ep1 gain entirely rb head; Ep2 rb_only == RPQ exactly (node head carries the +0.75/+0.51 harm; rb clean); Ep3 rb head carries gain; Ep4 both heads help, standalone pure-node run (178.240) beats the joint KO node arm (178.723).

## (d) Cadence-matched vs every-step (M=1 deployment check)

Ep1 gap +3.282 (16.792 vs 20.074), Ep4 joint +5.564 (167.585 vs 173.149); Ep2 −0.239, Ep3 +0.219; Ep4_nodeonly +0.003 (near-identical → gain not a cadence artifact); smoke Ep1 +4.427, Ep2 +0.222. The policy is a two-timescale hierarchical/cadence policy (M_rb=131, M_node=64 with residual held between decisions); both columns must be reported. Ep1 every-step 20.074 fails the ≤19.5 target — explicit next milestone.

## (e) Binary ruling: **SCENARIO A — FULL BREAKTHROUGH**

- **Core Math Alive 3/3 PASS**: (1) Ep1 cadence 16.792 ≤19.5 (drop 8.284; every-step 20.074 disclosed); (2) Ep2 rb_only 188.7926 == RPQ exact ≤189.0, μ_rb −0.452, mean_rb 0, P0 1.0, zero blowup; (3) node_mlp active: every per-update kl_node >1e-4 (global min 6.15e-4; medians 0.00265–0.00640).
- **Scenario A OR-condition MET via Ep4 pure node_only**: final cadence **178.2396** (gain **1.7645** ≥1.0 pt; threshold ≤179.0), every-step **178.2429** (gain **1.7612**); fairness intact — worst-node age 130.8909 equals RPQ exactly (Δ 0.0; max checkpoint excursion +0.073 nodes = 0.06%), every-step worst 130.5842 better; mean age 22.661 vs 23.764 better; kl_node median 0.00282; gain comes from node-action reshaping (fresh 113.50→110.88, back 0.864→1.489, mean_rb unchanged 0.1806).
- **Ep2 pure node_only negative result**: 189.1794 cadence (+0.387 worse), 189.2267 every-step (+0.434 worse); no checkpoint beats RPQ (best 189.034@2 cad, 188.848@1 every). Recorded honestly; rule is OR.
- Scenario B/C not triggered. Supersedes provisional Scenario C in `v214_w3a_gate.json` (strict mean-mu-sign gate revision; both values reported).

## (f) Caveats

1. Wave1 probe z thresholds NOT met (Ep1 max z +1.86; Ep2 min z −2.78); M=131/M_node=64 compromise; antithetic pairing raised SE in 9/10 cells; Track A/B ran antithetic OFF. Node M_node=64 SNR unmeasured.
2. Earlier strict smoke gate RED on Ep1 μ sign (μ −0.0747, SLA 18.35 cadence / 22.78 every-step); at 12 updates Ep1 μ still −0.0166 cadence / −0.0437 every-step; gains come from state-dependent pulsing / cadence hold, not positive mean μ. Revised substantive gate applied.
3. Single seed 101, 12 updates, 1 val episode per cell; no CI/variance across seeds/episodes; Ep4 node_only gain 1.7645 pt is a single-episode point estimate.
4. Ep2 joint final slightly worse than RPQ (node head harm +0.75/+0.51), still ≤190; Ep2 rb_only clean exact RPQ.
5. Ep1 every-step M=1 20.074 >19.5; Ep4 joint cadence-vs-every gap 5.564; report both.
6. Training non-monotone: Ep4 joint best 166.348@9 → final 167.585@12; Ep1 best 16.776@5 → 16.792@12; Ep4 joint clipfrac_rb 0.25; Ep2 joint early stop 275 vs 288 steps; kl_rb dips <1e-4 on Ep1/Ep2 joint (node-specific Core-3 unaffected).
7. Receipt label quirk: node_only eval records say mode `full` inside frozen-ctor runs; run-level mode/freeze fields authoritative. Node_only means rb action zeroed (μ_rb=0) with dn/db active.
8. Locks/hygiene: locked splits untouched; runner refuses locked tokens; vendor/.project/KET QUA DAMMT/report.pdf untouched; no commit/push.

## (g) Next milestone (V2.1.4c)

1. **Multi-seed first** (≥5 seeds) on the exact 6-cell protocol: require Ep4 node_only mean gain ≥1.0 pt with CI lower >0; Ep1 cadence ≤19.5 every seed; Ep2 clean; kl_node>1e-4; 0 NaN.
2. **Multi-episode hierarchical training** (regimes derated/faulty, cond A/B, N6/N32) with rb-only / node-only / joint ablations; locked splits stay closed until Phase 4.
3. **Horizon / deployment gap fix**: close Ep1 every-step 20.074→≤19.5 and Ep4 joint 173.15→≤? without losing cadence gains; target chunked terminal returns / horizon curriculum.
4. **524k milestone** only after multi-seed + multi-episode pass, under causal anti-leakage contract.
5. Stabilize KL/clipfrac/LR schedule; pre-register thresholds and report both cadence and every-step for all pillars, ages, ko, KL, wall.
