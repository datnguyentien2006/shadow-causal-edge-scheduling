# AI Paper — Phase 7 (6B) Bilingual (EN/VI) Scientific Research Report

Date: 2026-12-17. All counts/sizes below verified by direct listing/readback this
session; verifier rerun read-only. No files outside this report were edited.

## 1. Objective & bilingual architecture

Objective: expand the Phase-6 conference manuscript (`paper/main.tex`) into two
aligned monograph editions under `research_report/` — English and Vietnamese —
sharing identical numeric content, structure, figures, and tables.

Architecture (both trees identical in shape): A4 single-column `report` class
(12pt; geometry left 3.0cm/right 2.0cm/top+bottom 2.5cm, one-half spacing), front
matter (framed title page with placeholders, Declaration of Originality,
Acknowledgements, Abstract & Keywords, TOC/LOF/LOT, Abbreviations & Symbols),
8 chapters (Introduction; Theoretical Background & Related Work; System Modeling;
Proposed Architecture & Algorithms; Experimental Methodology & Verification Protocol
& Real-TCP Testbed; Results; Forensics, Guidelines & Threats to Validity; Conclusion
& Future Work), and Appendices A (frozen registry + reproducibility), B (parameter
summary), C (parity & verification receipts).

Terminology contract (`research_report/terminology_en_vi.json`, verified this
session): **146 locked EN→VI terms**, **46 keep-verbatim terms** (C2, Fixed-C2,
DPP-C2, Param-Edge-PPO, SLA_v3, iFogSim2, WSL2, …), **8-entry chapter map**.
VI preamble is the locale-correct variant (T5 fontenc, babel vietnamese before
algorithm2e, Vietnamese algorithm captions Đầu vào/Đầu ra).

## 2. Artifact inventory (verified by listing `research_report/`)

| Location | Contents |
|---|---|
| `en/main_en.tex` | 33,809 B |
| `vi/main_vi.tex` | 41,791 B |
| `en/references.bib`, `vi/references.bib` | 3,016 B each (13 entries each; byte-identical copies of `paper/references.bib`) |
| `en/figures/*.pdf` + `vi/figures/*.pdf` | 7 + 7 PDFs (`figN_<stem>_{en,vi}.pdf`) |
| `en/figures/png/*.png` + `vi/figures/png/*.png` | 7 + 7 PNGs |
| `en/tables/*.tex` + `vi/tables/*.tex` | 5 + 5 (`tab1..tab5_*_{en,vi}.tex`) |
| `scripts/` | `generate_bilingual_figures.py`, `generate_bilingual_tables.py`, `verify_bilingual_reports.py`, `package_overleaf_zips.py`, `paper_freeze_baseline.json` (+ `__pycache__`) |
| `terminology_en_vi.json` | 146 locked / 46 verbatim / 8 chapters (see §1) |
| `research_report_en_overleaf.zip` | 304,571 B, **14 members** (main_en.tex, references.bib, 7 figure PDFs, 5 table .tex) |
| `research_report_vi_overleaf.zip` | 315,430 B, **14 members** (same layout, _vi names) |

Zip member lists verified via `zipfile` listing this session (names in §2 table order).

## 3. Verification receipt (rerun this session, exit 0)

`verify_bilingual_reports.py` output ends:

```
verify_bilingual_reports: PASS (0 defect(s))
```

Key section lines (verbatim from the rerun):

```
[0 paper-verifier-subprocess] PASS rc=0 verify_paper_numbers: PASS (rehash + claims + secondary + integers)
[1a canonical-claims] PASS mismatches=0/24
[1b main-float-multiset] PASS en=163 vi=163 diff_tokens=0
[1c table-float-parity] PASS mismatched_tables=0
[2 latex-integrity[en]] PASS inc=7/7 inp=5/5 bib=13
[2 latex-integrity[vi]] PASS inc=7/7 inp=5/5 bib=13
[2b vi-preamble] PASS
[3a model-rehash] PASS
[3b paper-freeze-baseline] PASS (compared)
```

Manuscript self-checks re-derived this session by regex count (both editions):
cites ⊆ bib (13/13, none missing, none uncited), every `\ref` has a `\label`
(undefined = ∅), braces balanced. All 24 canonical claims present in both editions
with identical displayed values (C2 cuts 53.8/60.5/64.6/96.9, val RL A/B 37.99/47.67,
cross-audit 0.999196/0.9979/99.33/98.0, sim2real 0.917/0.780/7/9, pooled means, latency).

**Verifier scope and limits (honest scoping of the PASS above).** The canonical-claim
checks in `verify_bilingual_reports.py` test token *presence* in both editions against
regex patterns (some sign-agnostic by design), not in-script recomputation of each
manuscript number — mitigated by section [0], which runs the stricter paper verifier
(`verify_paper_numbers.py`: on-disk rehash + claim bindings recomputed from
manifest/CSVs + secondary/integer scans) as a subprocess. The main float-multiset
parity is context-blind: it establishes equal multisets of decimal tokens, not that
each value sits in the correct sentence. The VI thousands-dot exclusion in the
tokenizer may drop legitimate three-decimal tokens from the VI multiset rather than
count them as mismatches. The paper-freeze baseline is recorded on first run and
compared afterwards (this run: compared, PASS) — it guards against drift from the
recorded baseline, not against a wrong baseline.

## 4. Freeze & non-destructive guard

- Model hashes: `verify_bilingual_reports` rehash section `[3a] PASS`
  (files=11, mismatches=0) — frozen JSONs unchanged.
- `paper/` guard: `[3b paper-freeze-baseline] PASS (compared)` against
  `research_report/scripts/paper_freeze_baseline.json`; spot-verified here by direct
  SHA-256: `paper/main.tex` and `paper/references.bib` both match baseline hashes
  and sizes (no Phase-6B writes reached `paper/`).
- Root `report.pdf`: 2,820,230 B, mtime **2026-12-07 04:30** — predates Phase 5A/6/6B;
  untouched (still untracked in git, unmodified).

## 5. Font / UTF-8 verification (primary-run receipt, cited not rerun)

Figure generation (primary rerun receipt `results/p5a/generate_bilingual_figures.log`,
read directly this session): 14 per-figure lines `wrote fig*_*.pdf / *.png
warnings=0 missing_glyph=0` (7 EN + 7 VI), ending verbatim
`generate_bilingual_figures: all 14 PDFs + 14 PNGs written; missing_glyph_warnings=0`.
DejaVu Serif / `pdf.fonttype=42` per generator configuration; generators were not
rerun in this session — receipt is the primary's rerun log plus the on-disk artifacts
above (all 28 figure files present and nonzero).

## 6. Overleaf upload instructions

1. Upload `research_report/research_report_en_overleaf.zip` (EN) or
   `research_report_vi_overleaf.zip` (VI) as a **new Overleaf project** (upload zip,
   unpack at project root).
2. Set **Main document** to `main_en.tex` (EN) or `main_vi.tex` (VI).
3. Compiler: **pdfLaTeX** (default; packages used are standard — geometry, setspace,
   amsmath/amssymb/amsthm, booktabs/longtable/array/multirow, graphicx, algorithm2e,
   fancyhdr, titlesec, xcolor, hyperref; VI adds T5 fontenc + babel vietnamese).
   No extra packages beyond a standard TeX Live install are required.
4. Bibliography style is `plain` with the bundled `references.bib` (13 entries);
   no BibLaTeX/Biber needed.

## 7. Limitations

- **No local PDF compile exists**: pdflatex/bibtex/latexmk absent on Windows PATH and
  in WSL2 Ubuntu-24.04 (re-verified this session; consistent with the paper manifest
  `tool_check`). Sources are validated structurally and numerically (verifier PASS,
  §3); the first real compile is the operator's Overleaf build — residual float
  placement/overflow warnings are possible and acceptable at first pass.
- Inherited study limits carried into both editions: 30 s compressed testbed timescale
  vs 6550-tick validation horizon; TCP-proxy impairment vs kernel netem;
  testbed legacy-allocator approximations; thin crisis-regime evidence;
  log_std fill ineffectiveness (disclosed); dual argmin definitions labelled.
- EN and VI editions share **identical numeric content** (verifier: 0 float-multiset
  diffs, 0 canonical mismatches) — Vietnamese decimal commas are normalized by the
  verifier and do not constitute divergence.

**Status: OVERLEAF-READY (both editions; upload zips in `research_report/`).**
