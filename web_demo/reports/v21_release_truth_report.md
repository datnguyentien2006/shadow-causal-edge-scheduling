# V2.1 Release Truth Report — Shadow-Causal Edge Scheduling Web Demo

- **Decision: GO** (audit gate). Critical 0, Major 0, Minor 6 formal receipt findings (oracle 5 + E2E CR-04 1), plus non-gate empirical limitations disclosed below.
- Branch `v2-adapter-ai`, HEAD `de3edf11e89e0b10b88105e87a49fb36a32c920f` (V2.1 uncommitted, staged empty at synthesis 2027-01-01T01:14:13Z, after QA-code receipt refresh 01:13:35Z–01:13:58Z).
- Companion receipt: `web_demo/reports/v21_release_qa_receipt.json` (schema `v21_release_qa_receipt_v1`). Its `wall_s` is null pending primary-agent measured persistence timing — no auditor wall time is fabricated.

## Gate rule

GO iff critical==0 && major==0 AND P1–P5 + cleanroom oracle + cleanroom E2E + 150-seed empirical + real Edge CDP all PASS, UI minimalism & 2-part flow verified, immutability seals hold. All conditions hold on disk evidence re-read at synthesis. Any failure/unverifiable gate would have forced NO-GO; none occurred.

## Scorecard (disk receipts re-read/hashed at synthesis)

| Gate | Result | Key numbers |
|---|---|---|
| P1 TS parity | PASS | max diff 3.3306690738754696e-16 (<1e-12), wall 7.8746799s, defects [] |
| P2 replay+sandbox | PASS | max diff 1.1102230246251565e-16, locked tokens zero, wall 8.645172s |
| P3 UI controller | PASS | live parity 1.1102230246251565e-16, freeze 11/11 + 12/12, locked scan pass (25 files), wall 1.0774412s |
| P4 walkthrough/i18n | PASS | EN/VI 382/382 keys, paper facts pass, frozen12 pass, wall 0.2978084s |
| P5 deploy readiness | PASS | workflow/http/dist/readme/git_hygiene/temp_cleanup all true, wall 1.1877354s |
| Cleanroom oracle | PASS (5 MINOR) | 21 VERIFIED_TRUE / 5 MINOR / 0 CRITICAL / 0 MAJOR; g12 6.94e-18, g13 4.34e-19, x2 0.0; twin strict channels bit-exact pre-report (g15 excluded as legal sink); locked_splits_accessed false; wall 92.7542889s |
| Cleanroom E2E UI | PASS (1 MINOR CR-04) | pillars 5/5, 0 CRITICAL/0 MAJOR, defects []; CondB trust-ON wins at 192 (−0.1359) and 1024 (−0.5398); real canvas click; wall 27.299006s |
| 150-seed stochastic | PASS | wall 67.3797068s, defects []; see empirical section |
| Edge CDP (V2.1) | PASS | connected (Edge exe), console/pageerror/failed-app 0, Part1+Part2 pass, ui_minimalism_verified true |

## Empirical 150-seed audit (independently recomputed from per-seed rows)

Design: calm 1001–1050, dynamic 2001–2050, storm 3001–3050 × {fixed_c2, rpq, v22c_trust_off, scrambled_v22c}, 192 ticks; spot v22c_m1 ×5/tier. Auditor recomputed W/T/L, mean, median from all 600 rows — exact match with stored aggregates.

- **Calm:** vs rpq 0W/50T/0L mean 2.22e-18 (≈0.0); vs trust_off 0/50/0 mean 0; vs scrambled 0/48/2 mean 6.7e-08; vs fixed_c2 **3W/46T/1L mean +0.00822318713104756** (worst seed 1015, +0.4159 — disclosed, not catastrophic). Zero-harm gate (0 violations, vs-rpq mean 0.0) holds.
- **Dynamic:** vs fixed_c2 39W/0T/11L mean −0.8792813393545561; vs scrambled 31W/2T/17L mean −0.8817145111441266; vs rpq 31W/2T/17L mean −0.7437326985794926. Beats-gates hold. **vs trust_off 0W/28T/22L mean +2.3202878506683593 — trust-ON does NOT beat trust-OFF on dynamic (non-gate, disclosed).**
- **Storm:** vs fixed_c2 40W/0T/10L mean −0.32853340242061113; vs scrambled 39W/0T/11L mean −0.49335452109029004; vs rpq 35W mean −0.46813856014791994; **vs trust_off (trust-ON wins) 22W/18T/10L mean −0.29428555376589016** — mean<0 and wins>losses across all 50 seeds, no cherry-picking.
- **Spot v22c_m1:** calm 0/5/0 mean 0; dynamic 0/0/5 mean +1.36988; storm 1/0/4 mean +0.11859. M=1 wins the dynamic/storm spots — V2.1 spot does not prove M=64>M=1 (cadence rests on replay/paper modest claim).
- **Invariants/CRN:** total_violations 0 in all 12 cells; 4 CRN spot worlds exog diff 0.0, pillar drift 0, nonfinite/negative-queue/trust violations 0; determinism strict-equal pass. Scramble: 6017/6023 positions changed, per-tensor |value| multisets preserved (0 mismatches), original disk SHA ok.
- **Generator:** RNG from seed hash (no hardcoded seed table, `stochasticLab.ts:415-489`); tier bounds calm N8–20, dynamic N12–36, storm N24–64; avg-load guard `meanLoad < 0.98·meanCap` (observed max calm 0.674, dynamic 0.947, storm 0.980); storm rotating outage fraction 15–28% (observed 0.1522–0.28). Verifier retains all 50 seeds/tier unfiltered and recomputes winner/violations per row.

## Edge CDP (real Edge, canvas_mouse_click)

`browser_cdp_status: connected`, exe `C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`, console/pageerror/failed-app errors 0 (1 favicon 404 excluded, disclosed). Part 1: 4 scenarios + Step-3 tick192 frame 5/24, SVG overlap 0. Part 2: auto seed → New Seed change → custom seed 20270101 Node-hash match → 3 tiers hash match → comparator `scrambled_v22c` → Run 10 seeds = 10 rows + aggregate → row #3 seed 20270103 load + hash match → EN/VI → True/Believed → Advanced collapsed-by-default, expanded slider, re-collapsed → real `Input.dispatchMouseEvent` canvas click on node 20 toggled live and persisted 1.2s → palette pass. UI minimalism verified; 2-part flow verified. Skipped CDP cannot pass in the verifier (`pass = basePass && !SKIP_CDP && cdpResult.pass`).

## Immutability seals

HEAD unchanged `de3edf11…`, staged 0, tracked diffs 21 all inside `web_demo/`, 0 outside. V1 freeze-guard 11/11 SHA-256 unchanged; frozen-12 bit-identical (6 TS re-hashed by auditor: types/rpq/shadowNetV2/replayTypes/shadowRace/index match P3 inputs; model 164,059B `55c14de8…11c7a`; manifest + 4 traces); model HEAD blob 164,059B `55c14de8…`; `.gitattributes`, `package.json`, `package-lock.json` absent from HEAD diff; historical W1 reports unchanged (`phase3_w1_ui_contract.json` 61390B `cd8c5b45…`, `phase4_w1_ux_audit.json` 38795B `bd21b444…`); tags peeled unchanged (`v2-paper-lock-2026`=71f84849…, `v2-paper-release-2026`=83c42534…); 154 pre-existing untracked outside `web_demo/` untouched; inside untracked at P5 run = exactly the 6 V2.1 files (2 sources, 1 test, 3 reports; this release pair adds 2 more `v21_*` paths, already allowlisted). No temp dirs at synthesis (`.parity_build` transiently present during parallel QA-code run, removed before synthesis; P5 temp_cleanup true). `verify_phase5_deploy_readiness.mjs` diff is allowlist-only; phase3/4/cleanroom verifier scripts unchanged vs HEAD. `sandboxEnv.ts` diverges from its historical snapshot under pre-authorized `authorized_sandbox_v202` classification (not in frozen-12) — disclosed in P3/P4/P5.

## Locked splits

No locked split file was opened by this audit. Receipts: P1 `locked_test_access: none`; P2 `locked_test_tokens_zero: true`; P3/P4 locked-token scans pass (25 files, hits [] except classified `word:test` exclusions — required locked-test tag copy, badge copy, regex `.test` calls); oracle `locked_splits_accessed: false`; E2E `locked_split_data_accessed: false`. UI paper aggregates referencing locked-test/Ghent are tagged frozen paper facts (P4 pass), not new evaluation. This GO asserts no Phase-4 locked-split authorization.

## Minor disclosures (transparent, non-blocking)

1. Oracle MINOR ×4 fluid-vs-packet natural divergence + F-C4 pro-rata fluid admission vs V1 packet order (documented solver MINORs).
2. E2E MINOR CR-04 sweep ledger: curated presets win, broad 56-cell sweep vs fixed_c2/rpq is 1W/3L/4T — disclosed in receipt.
3. Calm vs fixed_c2 single loss (3W/46T/1L, mean +0.0082) — GO must not be read as calm dominance over fixed_c2.
4. Dynamic trust-ON vs trust-OFF 0W/28T/22L mean +2.32 — trust benefit is storm/CondB-preset specific, not dynamic-general.
5. Spot v22c_m1 favors M=1 on dynamic (0/0/5) and storm (1/0/4) spots.
6. W1 plan storm structure (generic waves) was superseded by final bounded periodic rotating storm — final design is what was tested; W1 text noted as superseded.
7. Favicon 404 ×1 excluded from app-failure count.
8. Sandbox A-07/C-06 IDs are absent from all refreshed V2.1 receipts (present only in historical 2026-12-29 cleanroom_final_verdict) — no V2.1 claim made for them.

## Honesty lists

**Verified** (disk-receipt backed): items in Scorecard/Empirical/CDP/Immutability above — P1–P5 pass with parity 3.33e-16 / 1.11e-16, oracle 21 TRUE/5 MINOR, E2E pillars 5/5, 150-seed gates recomputed exact, Edge CDP connected with real mouse click, seals 11/11 + 12/12, tags/blobs/historical reports unchanged.

**Unverified-or-Pending:** release-receipt `wall_s` (primary to fill measured persistence time); bf-qa-code parallel verdict (not read by auditor — primary must still obtain it per qa-loop); live GitHub Pages production behavior beyond P5 workflow/local-subpath checks.

**Not-done-or-Blocked:** no commit/push yet (primary + operator approval); no locked-split access/evaluation performed or authorized; no claim beyond V2.1 web_demo scope.

## Limits

Empirical claims bound to tested generator tiers/seeds (192 ticks) and frozen v22c weights. Trust benefit tier-dependent. Cadence not proven by V2.1 spot. TS fluid sandbox diverges from V1 packet kernel naturally (oracle MINORs); parity claims are TS-vs-Python-transcription/replay parity, not Java-kernel bit-parity on natural trajectories.

---

### Primary persistence addendum

- Both Wave-4 gates reached on disk: **`BF-QA-CODE: PASS`** (0 CRITICAL / 0 MAJOR / 0 MINOR QA defects; 10 independent reruns all rc 0) and **`BF-QA-AUDIT: GO`** (`release_decision: GO`, critical 0, major 0, formal minor 6 = oracle 5 + E2E CR-04 1).
- No source/test edits occurred after QA began. `bf-qa-code` re-ran the cleanroom oracle, cleanroom E2E and V2.1 verifier after the audit synthesis; their refreshed final on-disk receipts are: `cleanroom_oracle_receipt.json` = 118,903 B sha256 `3444ad8dd624b2846be8f015d6cc1cd51a1fb45748de42e67d9ed41914cd53e1` (wall 94.083 s), `cleanroom_e2e_ui_receipt.json` = 162,801 B sha256 `29fe6c1a82b734df68756473416e271b5e740c3eb246867a5f52c3e0e8802d93` (wall 27.260 s), `v21_stochastic_150seed_receipt.json` = 270,500 B sha256 `de829fcb24faa3a5674ba7d66786ceaf8474250762306916afc93a4a46b5c436` (wall 64.593 s), `v21_stochastic_and_cdp_receipt.json` = 19,004 B sha256 `6622f9011740b7cc4d74fe47b87f7bae4b7a6b87a89a4871321c9a92800ac45a` (wall 64.593 s). Verdicts/counts and empirical values are identical; the persisted `v21_release_qa_receipt.json` updates only those input hashes/bytes/wall_s plus the QA-code binding and measured persistence `wall_s`.
- Primary persistence `wall_s` = measured double-hash verification span recorded in `v21_release_qa_receipt.json` (`wall_s_method` documents the measurement); no invented audit synthesis time is claimed.

