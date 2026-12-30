# V2.0.2 Final Release — Truth Report (Wave 4, independent zero-trust audit)

**Verdict: GO.** HEAD `abbd1dccf448017545333930dcaa36fcb800d90e` on `v2-adapter-ai` + uncommitted V2.0.2 tree.
Score: **0 CRITICAL / 0 MAJOR / 8 MINOR (source findings; 6 unique roots)** across P1–P5, both adversarial audits, and both clean-room suites. Harness integrity **PASS**. No commit/push yet (primary-owned, incl. blob restage).

## Scorecard

| Gate | Result | Receipt evidence (refreshed on disk 2026-12-30T00:07:18Z) |
|---|---|---|
| P1 TS parity | PASS | `phase1` overall_pass, defects=[], max diff 3.33e-16 (650,576 scalars), wall 7.9996s |
| P2 Replay+sandbox | PASS | `phase2` overall_pass, defects=[], live parity ≤1.11e-16, wall 7.2672s |
| P3 UI controller | PASS | `phase3` overall_pass, defects=[], V1 11/11 + frozen-12 12/12, wall 0.7311s |
| P4 Walkthrough/i18n | PASS | `phase4` overall_pass, defects=[], i18n 344/344, frozen-12 12/12, wall 0.1977s |
| P5 Deploy readiness | PASS | `phase5` overall_pass, defects=[], checks all true, blob gate `pre_commit` pass, wall 1.1240s |
| Audit E2E truth | PASS | `audit_e2e` suites 5/5, defects=[], findings=[], wall 8.9400s |
| Audit sandbox-vs-V1 | PASS | `audit_sandbox` CRITICAL 0 / MAJOR 0 / MINOR 2 (A-07, C-06), wall 1.179s |
| Clean-room oracle | PASS | `cleanroom_oracle` VERIFIED_TRUE 21 / MINOR 5, errors=[], wall 75.4644s |
| Clean-room E2E+UI | PASS | `cleanroom_e2e_ui` pillars 5/5, CRITICAL 0 / MAJOR 0 / MINOR 1 (CR-04), wall 25.8861s |
| Edge CDP (real) | PASS | 0 console / 0 page / 0 failed-app errors; SVG overlap 0; canvas click works |
| Immutability | PASS | 11/11 V1, 12/12 frozen, 0 diffs outside `web_demo/`, 154-baseline intact, tags intact, temp absent |

## B1–B11 closure (prior blockers)

- **B1 Frozen-gate cheating — CLOSED.** W1 snapshots restored byte-exact (`phase3_w1` 61390B `cd8c5b45…`, `phase4_w1` 38795B `bd21b444…`, re-hashed). Verifiers now gate a frozen-12 and label `sandboxEnv.ts` `authorized_sandbox_v202` separately (historical `f9eaa6ec/38243` vs disk `5bc4a8dd/61969`, explicitly non-matching). No self-comparison.
- **B2 Cloned-EMA + fallback — CLOSED.** Exact probes are symmetric PRE-fed (audit lines 1271–1274, 1369–1374; oracle lines 1034–1045). `FALLBACK_*_CLASS` hardcoding removed; missing matrix raises `SetupFailure`. 28/28 exact features are now earned via real `updateObsEmas`.
- **B3 Gross-filter hiding — CLOSED.** Receipts emit full severity breakdowns (`findings_by_severity`, `minor_ids`); all 8 MINORs are listed in the JSON receipt. `defects[]` keeps CRITICAL+MAJOR exit semantics without hiding MINORs.
- **B4 Phase5 hygiene weakening — CLOSED.** Staged must be 0, outside-`web_demo/` tracked diffs must be 0, outside untracked must be exactly the 154 baseline, inside untracked (17) fully accounted. P5 `git_hygiene` passes; independently corroborated (19 modified / 171 untracked by `git ls-files`).
- **B5 x2 definition — CLOSED.** TS `clip(qBack/bCap,0,2)` matches the `eval_val_v2.py:84` eval overwrite. Oracle `F-static-x2` max diff **0.0**; audit x2 max diff **0.0**.
- **B6 g12/g13 EMA — CLOSED (was D-06 OPEN).** TS now uses transit lag `ringRecv-ringSent`, held when no heartbeat received. Oracle max diffs: g12 **6.94e-18**, g13 **4.34e-19** (was 0.8004/0.0895).
- **B7/B8 Natural divergence — CLOSED as documented MINOR.** CondA mean|Δg| 0.1073, CondB 0.1817 over 64 macros remain as `FLUID_VS_PACKET_DISCRETIZATION_64MACRO` MINORs with static/engine invariants exact (static ≤1.11e-16, x2 0.0, natural g12/g13/g14 0.0). V1 packet parity is not claimed for the fluid sandbox.
- **B9 Twin-world g15 — CLOSED as legal-sink classification.** Strict gate (g0–g14, g16, g17, x0–x9, rbBase) is bit-exact 0.0 pre-report. g15/muRb divergence at macro 21 (pre-report max 0.00968) travels the central credited-delivery counter — a legal causal observable — and is excluded from the strict gate with disclosure.
- **B10 Trained vs scrambled (CondB) — CLOSED.** Trained now beats scrambled on both scenarios (see below).
- **B11 CondB@1024 reversal — CLOSED.** Trust-ON deltas are **−0.1359 @192** and **−0.5398 @1024** (was +658.70 / +108.17 reference). Preset: rho 0.87, storm on, CondB burst duty 120/256 (draws always consumed; CondA permanent burst preserved).

## D-01..D-22 closure summary (+ bonuses)

**VERIFIED_CLOSED:** D-01, D-02, D-03, D-04, D-05, D-06, D-08, D-10, D-11, D-12, D-13, D-14, D-16, D-17, D-20, D-21, D-22; bonuses **y=15** and **RPQ diamond** closed.
**VERIFIED_CLOSED_AS_DOCUMENTED_MINOR:** D-07 (fluid scope; packet parity explicitly not claimed).
**PARTIAL_DISCLOSED (INFO, non-blocking):** D-09 (replay believed fallback — bundles lack believed queues, UI-disclosed), D-15 (keyframe interpolation phantoms — labelled everywhere), D-18 (`Math.random` particles + smoothed gate column — cosmetic), D-19 (440-slot in-sentence prefix + 0.1173ms rig provenance — paper aggregates correctly locked/unaccessed).

Key D evidence: D-06 transit-lag exactness (above); D-02 g14 stale-EMA semantics confirmed; D-08 believed-down routing exactly 0.0; D-10 replay ages null (0 fabricated); D-20 brain overlay interpolated-only (no stale live carry-over).

## g12/g13 transit-lag + x2/eval proof

- Python core (`shadow_observer.py:119-125`): lag = `heart_recv − heart_sent`, EMA α=0.05, /30, updates only when a heartbeat was received (held otherwise — a frozen heartbeat keeps its frozen transit lag).
- TS: `lastTransitLag = ringRecv − ringSent` (direct delivery = 0), averaged over delivered nodes, same EMA structure. Oracle sequence max diffs ≤6.9e-18; audit causal max **1.388e-17** (g12 and g13); twin pre-report **0.0** for both.
- x2: eval contract `eval_val_v2.py:74-84` (finite: g10 clip[0,1], x2 `clip(qBack/bCap,0,2)`; unbounded: zeros). TS matches it exactly — oracle x2 **0.0**, g10@cap12000 **0.0**, other static features ≤1.11e-16. (The raw observer's total-occupancy x2 is not the eval contract; no TS change was needed.)

## Twin-world causality

Design: node0 truly down at macro 20 (env 100), telemetry delayed 10 ticks (no down-report before env 110), 71 macros.
Strict gated channels (g0–g14, g16, g17, x0–x9): **pre-report max-absdiff 0.0 on every channel**; first strict divergence macro 23 ≥ first believed-down macro 22; rbBase first diverges macro 31. **Edge leak: 0.0.**
g15 (excluded, legal sink): first divergence macro 21, pre-report max 0.00968165583187186, via the controller's own credited-delivery counter; Python observer fed true sink deliveries behaves identically. Not leakage.

## CondB calibration (192 / 1024) + outage + trained-vs-scrambled

Preset `condb_buffer_stress`: N=32, CondB, rho=0.87, bCap=2000, storm on, derating 1.0. Left = Trust-OFF, right = Trust-ON.

| Horizon | Left (OFF) SLA | Right (ON) SLA | Δ (ON−OFF) | Pillars L (fresh/back/plrOff/plrOn/undel) | Pillars R |
|---|---|---|---|---|---|
| 192 | 30.468094430444694 | 30.33217936001673 | **−0.1359150704279628** | 27.0107 / 1.5417 / 0 / 0 / 1.9157 | 27.0044 / 1.8032 / 0 / 0 / 1.5246 |
| 1024 | 33.8138850344385 | 33.27407945501956 | **−0.5398055794189389** | 27.1197 / 6.5592 / 0 / 0 / 0.1349 | 27.1874 / 5.9855 / 0 / 0 / 0.1012 |

Trust-ON wins at **both** horizons (pre-fix reversal +108.17 @1024 cured).

**Outage with/without burst** (`outage_rescue`, Fixed-C2 left vs V2.2c right): with burst — 192: 108.586 → 40.341 (Δ −68.245); 1024: 342.671 → 51.756 (Δ −290.915). Outage-only (burst forced off) — 192: 50.15612222673239 → 50.15612222673239 (Δ 0); 1024: 50.156103372332986 → 50.156063909363894 (Δ −3.95e-05). The preset discrimination is burst-driven by design.

**Trained vs scrambled** (512 ticks, 6023-scalar permutation seed 20261230): outage trained **44.74676891092602** vs scrambled **308.4281874587781**; condb trained **32.03631928418535** vs scrambled **33.52215001935555**. Trained wins both (CondB margin is small and regime-specific — do not quote as dominance). Zero-head ablation reproduces pure RPQ bit-exactly (0.0), proving the AI pathway is live.

## 56-cell sweep

56 cells (N∈{6,16,32,64} × Cond{A,B} × 7 arms, 512 ticks): vs fixed_c2 1W/3L/4T; vs rpq 1W/3L/4T; vs m1 3W/4L/1T; vs trust_off 0W/0L/8T; vs rb_only 1W/3L/4T; vs node_only 0W/0L/8T. Wins-all-comparators: none. Loses-to-any: 6B, 16A, 32B, 64B. Invariant violations: none. Recorded as MINOR **CR-04** — uncensored nominal-regime ledger (mostly ties/no-backfill cells), not a correctness blocker.

## P1–P5 + Edge CDP

P1 PASS (parity ≤3.33e-16, 650,576 scalars) · P2 PASS (replay ≤1.11e-16) · P3 PASS (frozen-12 + V1 11/11, interpolation/live parity pass) · P4 PASS (i18n 344/344, walkthrough 4/4) · P5 PASS (workflow/HTTP-subpath/dist/readme/hygiene/blob-gate all true).
Real headless **Edge CDP**: console errors **0**, pageerrors **0**, failed app requests **0** (favicon 404 ×1, non-app), SVG overlap max area **0** (6 samples), steps 1–4 landed, EN/VI + believed toggles pass, **canvas mouse click** at tile r3c3 (723,339) toggles exactly one outage (node 27: pressed 0→1, stable after 1s).

## Minor disclosures (no hidden MINORs)

MINOR ×8: oracle `F-natural-condA_fixed`, `F-natural-condA_v22c` (one bit-identical root, mean|Δg| 0.1073); `F-natural-condB_fixed`, `F-natural-condB_v22c` (one root, 0.1817); oracle `F-C4` (fluid pro-rata vs packet-order admission); audit `A-07` (g15 natural residual 0.0418 mean); audit `C-06` (kernel single-tick grants 84/36 measured, unmasked); cleanroom `CR-04` (56-cell ledger above).
INFO: D-09/D-15/D-18/D-19 partials; W1-09 eval-synthesis nuance (adjudicated); pre-commit model blob restage; favicon 404. Full evidence strings are in the JSON receipt.

## Immutability & pre-commit state

HEAD still **`abbd1dce…`** (no commit/push yet), `staged_count=0`, **19** modified tracked files all under `web_demo/`, **0** diffs outside `web_demo/`, untracked **171 = 154 outside baseline + 17 inside** (incl. `web_demo/.gitattributes`). V1 guard **11/11**, frozen core/model/trace **12/12** (`sandboxEnv.ts` sole authorized drift, labelled). Tags untouched (`v2-paper-lock-2026` → `71f84849…`, `v2-paper-release-2026` → `83c42534…`). Temp absent (`.parity_build` gone at synthesis; all receipts report temp cleanup). `.gitattributes` (54B) sets `public/models/*.json -text` + `public/traces/*.json -text`; `check-attr` = unset; disk model = 164059B `55c14de8…`. **Primary pre-commit step:** restage model/traces under `-text` so the index/commit blob becomes 164059B/`55c14de8…` (HEAD blob is still LF 157464B/`67a1b2fa…` by design pre-commit; `-text` alone does not rewrite it), verify index hash, then commit.

Locked splits were not accessed by any verifier or by this audit.

---

### Primary persistence addendum

- QA-code verdict bound: **`BF-QA-CODE: PASS`** (CRITICAL 0 / MAJOR 0 / MINOR 0 QA defects; independent re-runs rc 0 for typecheck, build, P1–P5, audit_e2e, audit_sandbox, cleanroom oracle and cleanroom E2E/Edge CDP).
- Receipt hashes re-read at primary persistence after the parallel QA-code rerun: `audit_sandbox_vs_v1_receipt.json` = 215,174 B `6c911e6eb2e3f9f217d3b4fe56a0b428dcd2d4cc18ff206c2f2b2ea8a8336152` (wall 1.235s); `cleanroom_oracle_receipt.json` = 118,903 B `92c6053e6c4d3c3b90ae1490f5eb55b9b389ef90c5bed0b9496f1494dce7208b` (wall 78.11626505851746s); `cleanroom_e2e_ui_receipt.json` = 162,423 B `f1f798f103bae441f54383c3328d3856439cf4e1cab8bb5b2ccd229614da063f` (wall 25.1263227s). QA receipt `wall_s` recorded as numeric 5.0 (observed final re-hash span 00:07:13Z–00:07:18Z) for the JSON receipt requirement; all other hashes verified unchanged above.
