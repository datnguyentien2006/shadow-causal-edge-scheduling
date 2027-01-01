# V2.2 Release Truth Report — WebDemo-V2.2-WhiteMinimal-RandomLabUX (final reconciled)

- **Decision: GO** — `critical_count=0`, `major_count=0`, `minor_count=6` (oracle 5 MINOR + e2e CR-04 1 MINOR; favicon 404×1 disclosed in both browser receipts, not a formal MINOR).
- Branch `v2-adapter-ai`, HEAD = baseline = `dacf413d16d78379b2d8889add67ad7e2fcd33da` (re-verified at reconciliation; staged 0; diffs outside `web_demo/` 0).
- Original audit wall_s `90.967022` (snapshot 2027-01-01T02:18:34Z); final reconciliation wall `0.267584` at 2027-01-01T02:22:09Z after bf-qa-code refresh. Read-only; no builds/tests/git writes.

## Evidence receipts — FINAL disk (bytes / wall_s / pass; sha256 in JSON block)

| Receipt | Bytes | wall_s | Pass |
|---|---|---|---|
| `v22_w1_ux_audit.json` (schema `v22_w1_ux_audit_v1`, unchanged) | 61201 | 47.749024 | — (audit spec, no pass key) |
| `v22_white_ui_cdp_receipt.json` (refreshed 02:20:42Z) | 22515 | 63.3314547 (CDP-only 23.011) | true, defects [] |
| `v21_stochastic_150seed_receipt.json` (refreshed) | 270953 | 63.3314547 | true, defects/warnings [] |
| `v21_stochastic_and_cdp_receipt.json` (refreshed) | 52751 | 63.3314547 | true, `browser_cdp_pass=true` |
| `v22_baseline_invariance.json` (unchanged) | 1313 | 0.269245 | derived true (see below) |
| `phase1_ts_parity_receipt.json` (unchanged) | 21473 | 7.895540699995763 | overall_pass true, defects 0 |
| `phase2_verification_receipt.json` (unchanged) | 8739 | 7.1100311000000005 | overall_pass true, defects 0 |
| `phase3_verification_receipt.json` (unchanged) | 11962 | 0.6799824 | overall_pass true, defects 0 |
| `phase4_verification_receipt.json` (unchanged) | 38875 | 0.172881 | overall_pass true, defects 0 |
| `phase5_verification_receipt.json` (unchanged) | 52074 | 0.9622915000000001 | overall_pass true, defects 0 |
| `cleanroom_oracle_receipt.json` (refreshed) | 118903 | 75.44695472717285 | derived true (errors [], locked false) |
| `cleanroom_e2e_ui_receipt.json` (refreshed 02:19:34Z) | 162427 | 25.8209966 | derived true (pillars 5/5, defects []) |
| `v21_release_qa_receipt.json` (old V2.1 baseline, unchanged) | 32995 | 0.021 (placeholder per its own `wall_s_note`) | derived true (release_decision GO) |

White/150-seed/CDP share wall_s 63.3314547 (one verifier run writes all three). Stale pre-refresh hashes/walls/seeds from the 02:18:34Z snapshot are superseded by this table and the JSON `evidence` block.

## White default + Tab-2 above fold (1280×800, OS dark emulated) — final receipt

- `white_default_verified=true`: fresh profile empty localStorage, OS dark matched, no dark class, body/canvas white luminance 1.0, storedTheme null. Theme toggle, canvas click, palette all pass.
- All 9 controls: `top>=0`, `bottom<=800`, `width>0`, `height>0`; exact rects identical to prior snapshot (button max bottom `182.125`, sparkline bottom `306.625`, `scrollY=0`, document 1270=1270, no horizontal overflow, failures []). `topbar_no_overlap_at_1280=true` both modes.

## Random mutation, custom seed, trial, i18n — final receipt dynamics

- 3-click proof (NEW seeds): initial 3274663197 (fp:a65d5f55) → clicks at (175.6484375, 164.125) → 1354626264 (fp:968f9108), 794422980 (fp:d440bb50), 4153807014 (fp:cf329778). 4 distinct seeds/fingerprints/path SHA-256 (60cedebb…, cea04d1e…, 3ef599f2…, 94d4ae59…), each click changed all three, all 48-point profiles, single mount, `three_click_random_mutation_verified=true`.
- Custom seed 20270101 dynamic `fp:add9fd5d` Node match true; all 3 tiers match; trial 10 rows + aggregate + zero violations; row #3 = 20270103.
- i18n VI/EN buttons seen (source templates verified in original audit: `Tạo dữ liệu ngẫu nhiên`; `Chạy {count} mẫu ngẫu nhiên` rendering “Chạy 10 mẫu ngẫu nhiên”).
- Errors console/page/failed-app 0/0/0, favicon 404×1 disclosed; `edge_cdp_pass=true`. White `source_files` 14/14 still match disk (mismatches []).

## Non-regression — final disk

- **150-seed**: 50/tier, all 6 gates true, pass true. **Baseline invariance** (unchanged file): all mismatch lists empty, `all_150_seed_outputs_bit_identical=true`; final-disk recomputation: old-vs-current 12-cell matrix diff [], gates equal, `stochasticLab.ts` disk 26196bb9… additions-only 316/0. (Invariance receipt's `current_receipt` hash predates the QA file rewrite; values identical.)
- **P1** max 3.3306690738754696e-16, model 55c14de8…/164059 B. **P2** max 1.1102230246251565e-16. **P3** freeze/lock pass. **P4** EN/VI 394/394. **P5** all checks true.
- **Oracle**: 21 VERIFIED_TRUE / 5 MINOR / 0 CRITICAL / 0 MAJOR; g12 6.94e-18, g13 4.34e-19, x2 0.0, twin pre-report g12 0.0, strict true, locked false.
- **E2E**: pillars 5/5, defects 0, 0/0/1/7 severity counts, CDP connected, console/page/failed 0, SVG 6 samples max overlap 0.
- bf-qa-code independent result PASS (0 defects), consistent with final receipts above.

## Immutability (original audit, re-confirmed HEAD/tags/staged/outside at reconciliation)

- V1 guard 11/11; frozen-12 12/12 (disk + HEAD blob); `sandboxEnv.ts` unchanged from HEAD; index/package/.gitattributes/historical W1 unchanged; tags `v2-paper-lock-2026`=71f84849…, `v2-paper-release-2026`=83c42534… unchanged; 154 outside untracked untouched; locked-token scan 0 hits (25 files, 12 disclosed exclusions); `.parity_build` absent.

## Honesty lists

- **Verified**: all numbers above from final on-disk receipts re-read at reconciliation + original-audit independent git/hash recomputation. Receipts: JSON `evidence.receipts` (final hashes).
- **Unverified-or-Pending**: live browser re-run not performed by this auditor (receipt + source-hash bound); any post-02:22:09Z refresh requires primary hash reconciliation at persistence.
- **Not-done-or-Blocked**: none for the release gate. No commits/pushes (HEAD still dacf413).

## GO rule (final disk)

`critical===0 && major===0` ✓ AND `white_default_verified` ✓ AND Tab-2 above-fold ✓ AND 3-click mutation ✓ AND 150-seed bit-identical ✓ AND P1–P5 + Clean-Room pass ✓ → **release_decision GO**, `blocking_issues=[]`.

BF-QA-AUDIT: PASS
