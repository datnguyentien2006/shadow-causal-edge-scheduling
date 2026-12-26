# `paper_v2/` — Shadow-Causal Edge Scheduling V2 Paper Directory

**Artifact state:** branch `v2-adapter-ai` · commit `71f8484` (`71f848495b888662249ee1f68dda9c9e132b46a2`) · annotated tag `v2-paper-lock-2026` (tag object `fbb337dbdfe1fe0a7466ad029dcdcee86c0de9a4`, peeled `71f8484`).
**Frozen evidence bundle:** [`../docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md`](../docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md), SHA-256 `51c75982a96c50eddad5923aa34227671c6783148754b4fc47a5bf00a2a57d3b` (`50,654` B).
**Flagship repository overview:** [`../README.md`](../README.md).

## Contents

| File / directory | Purpose |
|---|---|
| [`shadow_causal_edge_scheduling_v2.tex`](shadow_causal_edge_scheduling_v2.tex) | IEEEtran manuscript source (`91,979` B) with `\graphicspath{{figures/}}` |
| [`shadow_causal_edge_scheduling_v2.pdf`](shadow_causal_edge_scheduling_v2.pdf) | Compiled manuscript (`430,832` B, Tectonic 0.17.0) |
| [`references.bib`](references.bib) | Bibliography for the Tectonic/BibTeX build (`8,097` B) |
| [`PAPER_V2_FULL.md`](PAPER_V2_FULL.md) | Full Markdown manuscript mirror (`91,010` B) |
| [`figures/`](figures/) | 5 vector figures, each as `.pdf` + `.svg`, plus [`figures_manifest.json`](figures/figures_manifest.json) |
| [`scripts/generate_v2_figures.py`](scripts/generate_v2_figures.py) | Deterministic figure generator: matplotlib 3.11.2 Agg + numpy 2.2.6; receipt-pinned, selectable vector text, regenerates all 10 files + manifest |
| [`build_spec.json`](build_spec.json) | Wave-1 frozen build spec: toolchain, exact JSON paths/keys, receipt SHA-256 pins, provenance (`33,116` B, SHA-256 `75389616058ffae1ddce6272ecbdeae7116af206d556045179e6f91a5ceabe80`) |
| `qa_publication_receipt.json` | Wave-3 publication QA receipt written by the final QA gate (present once that gate runs) |

## Compile the Manuscript (Tectonic)

Tectonic 0.17.0 is the LaTeX toolchain used for this manuscript; `pdflatex`/`bibtex` are not installed on the host. From this directory, run Tectonic twice to resolve cross-references (Tectonic processes `references.bib` automatically):

```powershell
Set-Location C:\MMT_261\paper_v2
& 'C:\Users\USER\AppData\Local\Programs\Tectonic\tectonic.exe' shadow_causal_edge_scheduling_v2.tex
& 'C:\Users\USER\AppData\Local\Programs\Tectonic\tectonic.exe' shadow_causal_edge_scheduling_v2.tex
```

Output: `shadow_causal_edge_scheduling_v2.pdf` in this directory.

## Regenerate the Figures

From the repository root (`C:\MMT_261`):

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
.venv_rl\Scripts\python.exe paper_v2\scripts\generate_v2_figures.py
```

The script verifies every source receipt against both its script pins and the expected SHA-256 values in `build_spec.json` and aborts on any drift. It writes the 5 PDFs, 5 SVGs, and `figures/figures_manifest.json` (10 files, 12 pinned sources, `defects: []`), asserting receipt invariants (policy/scope ordering, trust-region formula strings, bootstrap/Holm metadata, OOF/static-grid cross-checks, build_spec weighted CondB delta, Gate 2 parity). Vector text uses `pdf.fonttype = 42`, `ps.fonttype = 42`, `svg.fonttype = 'none'`, `text.usetex = False`. Notes: PDF/SVG bytes include generation timestamps, so file SHA-256 values change across reruns and the manifest always records the current run; an optional `V2_FIG_PREVIEW_DIR` environment variable writes PNG layout previews only to that directory.

## Figure Map

| Figure | Files in `figures/` | Content | Primary source receipts |
|---|---|---|---|
| 1 | `fig1_architecture_two_timescale.{pdf,svg}` | Architecture block diagram: causal observer (`G_DIM=18`, local `10`, `z_ctx=12`) → frozen 6,023-param ShadowNet-V2 actor (`GRU(32)` + `NodeMLP(24)`) → two-timescale hold `M_rb=M_node=64` → safe trust-region projection + RPQ base; pure-Java deployment callout (`3.33e-16` parity, `0.177–1.711 µs` amortized) | `v22c_pilot_best.json`, locked-test receipt, `v2_java_bridge_parity_receipt.json`, `v22c_pilot_receipt.json` |
| 2 | `fig2_generalization_arc_and_identifiability.{pdf,svg}` | (a) Full-Val 160 generalization arc (`98.91%` gap closure, `-0.1073` Large-N gain vs RPQ); (b) causal identifiability asymmetry (`Cond A +2.0240` vs `Cond B -0.7426`; AUC `1.000`, direction `0.9062–0.9627`) + V2.1.4b site breakthrough (`Ep1 16.792` vs static `17.014`; `Ep4 -12.42` pts, worst-age `-45.54%`) | locked-test receipt (`phase2_arc_data`, `phase214_site_data`), `v22c_physics_identifiability_receipt.json`, `v214_proof_of_life_receipt.json`, `v212_audit_m2a_m3.json` |
| 3 | `fig3_locked_test_forest_plot.{pdf,svg}` | Locked-test forest plot: (a) cm64 vs Fixed-C2; (b) cm64 vs RPQ and every-step m1 vs RPQ, with 95% paired cluster-bootstrap CIs, raw/Holm p, and significance markers | `v2_final_locked_test_receipt.json` (`comparisons.records`) |
| 4 | `fig4_knockout_and_condB_safety.{pdf,svg}` | (a) component knockout attribution (`crossnode`, Large-N `test_N32`, Overall 440); (b) unseen Cond-B SLA safety (220 slots) and node-age fairness across 5 splits + weighted overall | `v2_final_locked_test_receipt.json` (`merged_locked_test_metrics`, `phase2_arc_data`) |
| 5 | `fig5_jvm_latency_scaling_and_parity.{pdf,svg}` | (a) warmed-JVM latency vs `N ∈ {6,32,64,100}` (mean/p50/p95/p99 + pure-NumPy mean reference `0.0494`/`0.0449 ms`, `0.50 ms` budget line, `p99 = 0.2666 ms at N=100`); (b) amortized `/64` overhead `0.177–1.711 µs` + parity badge (`3.33e-16` over `497,120` scalars) | `v2_java_bridge_parity_receipt.json`, locked-test receipt (`fresh_pure_numpy_latency`) |

Manifest integrity: [`figures/figures_manifest.json`](figures/figures_manifest.json) (`21,688` B, SHA-256 `709c11d0b30c7298b673a977328ce2444fb347aceb5006b70806def49ecb93a8` at generation) records all 12 verified source receipts (bytes, SHA-256, build-spec match), per-file bytes/SHA-256, header checks, selectable-text structure checks, and the generator script hash (`69,746` B, SHA-256 `0b38d5be317793186135bf4c05635abc34c0e61315fcc54f1500cdacf9fdf3a1`).

## Table Map

| Manuscript table | Content | Primary receipt(s) |
|---|---|---|
| Table 1 (1A pooled / 1B condition-stratified) | One-shot locked-test SLA_v3 means ± std, deltas vs Fixed-C2 / RPQ, 95% CIs, raw/Holm p, W/T/L for 6 frozen policies over 5 splits + Overall 440 | `v2/reports/v2_final_locked_test_receipt.json` |
| Table 2 (2A pillars/fairness / 2B knockout) | Five-pillar `SLA_v3` decomposition, node-age fairness, `P(rb=0)`, and component knockout attribution for full cm64 / rb_only / node_only | `v2/reports/v2_final_locked_test_receipt.json` |
| Table 3 | Phase-2 validation generalization arc on Full-Val 160 (Fixed-C2, RPQ, V2.2 u20, V2.2b u30/u60, V2.2c u40/u48, OOF and Static Oracles) + fixed Module D probe | locked-test receipt (`phase2_arc_data`), `v22c_pilot_receipt.json`, `v22c_physics_identifiability_receipt.json`, `v22b_pilot_receipt.json`, `v22_pilot_receipt.json`, `v212_audit_m2a_m3.json` |
| Table 4 | V2.1.4b site-specific two-timescale coherent-MC breakthrough (`Ep1`–`Ep4`, `Ep2/Ep4_nodeonly`; deltas, worst/mean node age, pillars, `mean_rb`, `P(rb=0)`, median KL) | `v2/reports/v214_proof_of_life_receipt.json`, `v2/reports/v212_audit_m2a_m3.json` |
| Table 5 | Inference contract, actor footprint (`6,023` params, `164,059` B JSON), PT-vs-JSON dryrun parity, pure-NumPy reference latency, V1 gates, pure-Java parity/latency, locks-test walls/RSS, reproducibility seal | `v2_final_locked_test_receipt.json`, `v2_java_bridge_parity_receipt.json`, `phase1_gate_receipts.json`, `v22c_pilot_receipt.json` |

## Frozen Integrity Seal

- **Evidence bundle:** `../docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md`, SHA-256 `51c75982a96c50eddad5923aa34227671c6783148754b4fc47a5bf00a2a57d3b` (`50,654` B).
- **Locked-test receipt:** `../v2/reports/v2_final_locked_test_receipt.json`, SHA-256 `9d45c75c59d550c0eb031a3644a103d3d2b1682d456df4a45434754f24460bdd` (`74,955` B); one-shot 440 slots (220 episodes × 2 conditions, 5 unseen splits, 6 frozen policies), 0 NaN.
- **Java parity receipt:** `../v2/reports/v2_java_bridge_parity_receipt.json`, SHA-256 `fe0295a961ae1c8865ef1c627777659a2eb9c31d727a86906300375a6c5efac5` (`18,827` B); max abs diff `3.33e-16` over `497,120` scalars, 16 scenarios × 130 ticks.
- **Checkpoint pins:** `../v2/checkpoints/v22c_pilot_best.json` SHA-256 `55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a` (`164,059` B); `../v2/checkpoints/v22c_pilot_best.pt` SHA-256 `b799af3749d994c3664c27a6786f8c3939be211ea98d0474001a6eb680e472ed` (`100,866` B).
- **V1 seal:** 11/11 model hashes match `v2/v1_freeze_guard.json`; V1 Gate 2 physics parity `7.105427357601002e-15` over 18 episodes; pre/post-unlock raw `git diff` `914,053` B SHA-256 `ae7a1482b3d4add42d2097a3f7ac5db95aaa7954db6912cee6d0d77dbb76a4e2` identical.
- **Figures:** generated from pinned receipts only; see [`figures/figures_manifest.json`](figures/figures_manifest.json). All 10 vector files contain selectable text (`<text>` elements in SVG, embedded TrueType `/FontFile2` in PDF), no usetex.

## Citation

```bibtex
@misc{datnguyentien2006_2026_shadownet_v2,
  title        = {Shadow-Causal Edge Scheduling V2: Safe Two-Timescale Residual Reinforcement Learning, Causal Identifiability Limits, and Sub-Microsecond Pure-Java Deployment},
  author       = {datnguyentien2006},
  year         = {2026},
  howpublished = {Artifact release, branch v2-adapter-ai, commit 71f8484, tag v2-paper-lock-2026},
  note         = {Independent Researcher, Ho Chi Minh City, Vietnam; frozen evidence bundle SHA-256 51c75982a96c50eddad5923aa34227671c6783148754b4fc47a5bf00a2a57d3b}
}
```
