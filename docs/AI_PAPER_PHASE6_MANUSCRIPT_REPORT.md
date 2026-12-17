# AI Paper - Phase 6 Manuscript Report

Date: 2026-12-17 (regenerated). PROVENANCE NOTE: the original Phase-6 report of
this name was accidentally overwritten on 2026-12-17 by a misplaced Phase-7
draft (see docs/AI_PAPER_PHASE7_BILINGUAL_REPORT.md, its correct home). It was
untracked in git, so no byte-exact copy exists. This regeneration restates the
same QA-verified facts, each re-checked on disk this session. No other files
were edited by this regeneration.

## 1. Artifact inventory under paper/ (24 files, verified by recursive listing)

- paper/main.tex (27,401 B), paper/references.bib (3,016 B, 13 entries),
  paper/verified_metrics_manifest.json (182,161 B).
- paper/figures/: 7 vector PDFs + 7 PNG mirrors (png/): fig1_architecture ...
  fig7_sim2real_wsl2.
- paper/tables/: 4 booktabs fragments: tab1_attribution_ablation.tex,
  tab2_master_heldout.tex, tab3_pareto_and_sweeps.tex,
  tab4_sim2real_and_latency.tex.
- paper/scripts/: 3 scripts: generate_figures.py, generate_tables.py,
  verify_paper_numbers.py.
Total 14 figures + 4 tables + 3 scripts + main.tex + references.bib + manifest = 24.

## 2. Compilation status

NO TeX on host: pdflatex/bibtex/latexmk absent from Windows PATH and from WSL2
Ubuntu-24.04 (paper manifest tool_check; re-verified in Phase 6B). Therefore
paper/main.pdf was NOT compiled and does not exist. The sources are
Overleaf-ready, validated structurally and numerically (section 3).

## 3. Numeric provenance (hardened verifier)

.venv_rl\Scripts\python.exe paper\scripts\verify_paper_numbers.py (rerun
2026-12-17):
```
CLAIM argmin_rowwise_frac: NOT-FOUND (optional) expected='296/298' (audit CSV tie-aware argmin counts)
SECONDARY (weaker global-anywhere manifest-rounding scan): PASS unmatched=0
INTEGER scan (|v|>=100): unsupported=0; years reported=0
verify_paper_numbers: PASS (rehash + claims + secondary + integers)
```
Verifier checks: on-disk SHA-256 rehash of models/param_edge_*.json vs manifest
hashes.before; 19 passing CLAIM bindings + 5 optional NOT-FOUND entries (24 claim checks) recomputed from manifest/CSVs; documented
constants; integer scan. Paper manuscript self-checks (independent regex
recompute): 13 \cite keys <-> 13 bib entries (bijection), 20 \label defined,
13 \ref used, 0 undefined, 7/7 \includegraphics and 4/4 \input resolve,
braces balanced 0. references.bib contains no DOI/page/volume fields.

## 4. Freeze integrity

- results/p5a/frozen_models_sha256_before.json == after.json: True (11/11);
  on-disk rehash of all 11 models matches: True.
- Root report.pdf untouched: 2,820,230 B, mtime 2026-12-07 04:30 (predates
  Phase 6).
- Zero new simulations/training in Phase 6 (pure artifact generation).

## 5. Generation receipts

- Figures: paper/scripts/generate_figures.py (reads manifest + raw CSVs for
  fig4b/fig6b/fig7a; no hard-coded plotted data). fig4b x-axis =
  backPillar+undeliveredPillar; fig6b annotations recomputed from audit CSV
  (argmin row-wise 99.33% primary + episode-ensemble 98.0% labelled); fig7a
  rho/tau/argmin recomputed from Phase-5B CSVs.
- Tables: paper/scripts/generate_tables.py from manifest means + Holm p-values.
- Rerun: .venv_rl\Scripts\python.exe paper\scripts\generate_figures.py ;
  .venv_rl\Scripts\python.exe paper\scripts\generate_tables.py

## 6. Honesty / limitations

- TeX absent -> no local PDF build; operator-side Overleaf compile pending.
- Dual argmin definitions labelled in manuscript (row-wise primary 99.33%;
  episode-ensemble 98.0%).
- Cross-audit equivalence is strong but not perfect: Spearman 0.997874 below
  the 0.999 turbo target; max chaotic-episode divergence ep017.
- log_std fill ineffectiveness and other threats disclosed in manuscript.
