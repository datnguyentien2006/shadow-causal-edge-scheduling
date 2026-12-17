# Shadow-Causal Edge-Cloud Scheduling (C2 & Param-Edge-PPO)

![Java iFogSim2](https://img.shields.io/badge/Java-iFogSim2-informational) ![Python Numba Verified Twin](https://img.shields.io/badge/Python-Numba%20Verified%20Twin-informational) ![WSL2 Real-TCP Testbed](https://img.shields.io/badge/WSL2-Real--TCP%20Testbed-informational) ![IEEEtran Paper + Bilingual EN/VI](https://img.shields.io/badge/Paper-IEEEtran%20%2B%20EN%2FVI%20Reports-informational) ![Zero Conservation Errors](https://img.shields.io/badge/Conservation-Zero%20Errors-brightgreen)

**The deployable breakthrough is the allocator, not the learner.** When edge servers
reconnect in bursts, a central scheduler must drain fresh data and backfill backlog
under a hard per-tick token budget — while seeing the edges only through 300 ms-delayed,
2 %-lossy, blind-when-down telemetry, and through coupled DC brownouts that cut supply
exactly when backlog peaks. Naive RL-vs-baseline comparisons routinely credit the
learner for gains that belong to the execution allocator underneath it. This project
separates the two tiers by construction, freezes the allocator, and then audits the
separation at every level: shadow causality, cross-engine equivalence, a frozen
single-shot held-out test, and a real-TCP WSL2 testbed.

## Two-tier shadow-causal architecture

- **Lower tier — C2 dispatcher** (identical for every controller): occupancy-aware
  proportional allocation of BACK and NEW tokens under per-edge caps, driven only by
  center-observed (shadow) telemetry. $O(N)$ dominant passes per tick up to small
  candidate-sort terms in largest-remainder/snapshot-fill ordering; strictly
  shadow-causal — verified bit-identical under live DOWN-edge mutation until the
  reconnect sync tick (Java SelfTest F(iv), tick 713; Python tick-700 probe).
- **Upper tier** (three numbers $(r_b,\beta_{occ},\beta_{age})$ per macro tick):
  **Fixed-C2** $(0.20,\,0,\,0.75)$ · **Lyapunov DPP-C2** (analytic pressure share) ·
  **Param-Edge-PPO** ($[64,64]$ MLP over the 55-dim W=3 stacked frame, exported to a
  zero-dependency pure-Java JSON forward, parity $<2\times10^{-7}$).

![Two-Tier Shadow-Causal Architecture](paper/figures/png/fig1_architecture.png)

## Standout comparison — held-out test (mean SLA$_v3$, lower better; rounded 2dp)

**Condition B (imperfect control plane)** — the C2 allocator is the breakthrough:

| Split | Fixed-C2 | DPP-C2 | ParamEdge-PPO (5-seed) | DPP-buf | FIFO | RL-25 | Tuned-v3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| test_N6 | 31.01 | 31.60 | 32.43 | 47.47 | 51.29 | 49.10 | 49.08 |
| crossnode | 53.66 | 56.49 | 57.49 | 69.96 | 74.58 | 70.52 | 70.75 |
| ghent | 19.05 | 19.31 | 19.92 | 37.56 | 38.48 | 37.74 | 37.72 |
| iot | 0.45 | 0.45 | 0.45 | 14.79 | 14.79 | 14.79 | 14.79 |
| test_N64 | 56.08 | 56.55 | 57.24 | 141.86 | 155.00 | 143.57 | 146.46 |
| test_N100 | 63.88 | 64.51 | 64.41 | 180.53 | 200.06 | 183.26 | 193.83 |
| **Pooled** | **40.71** | 41.58 | 42.13 | 88.14 | 95.78 | 89.38 | 91.86 |

**Condition A (ideal)** — honest loss: RL does **not** generalize its validation lead:

| Split | Fixed-C2 | DPP-C2 | ParamEdge-PPO (5-seed) | DPP-buf | FIFO | RL-25 | Tuned-v3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| test_N6 | 29.21 | 29.07 | 29.59 | 27.28 | 27.16 | 27.87 | 27.62 |
| crossnode | 76.22 | 81.59 | 81.37 | 76.32 | 76.65 | 75.32 | 75.80 |
| ghent | 25.29 | 25.42 | 25.47 | 24.01 | 24.16 | 23.91 | 23.96 |
| iot | 0.18 | 0.18 | 0.18 | 0.18 | 0.18 | 0.18 | 0.18 |
| test_N64 | 31.61 | 31.87 | 32.08 | 28.05 | 28.04 | 28.61 | 28.67 |
| test_N100 | 29.69 | 29.91 | 30.87 | 27.00 | 26.69 | 27.48 | 27.19 |
| **Pooled** | 34.93 | 35.99 | 36.27 | 33.23 | 33.24 | 33.32 | 33.33 |

Headline C2 cuts vs DPP-buf (Condition B, recomputed): **−53.8 % pooled**
((88.14−40.71)/88.14), **−60.5 % N64**, **−64.6 % N100**, **−96.9 % IoT**
((14.7895−0.4529)/14.7895 = 96.94 % → displayed 96.9).

**Honest attribution.** C2 drives the breakthrough at zero training cost.
Param-Edge-PPO avoids Meta-PPO-6's +63 % B collapse (77.77 vs 47.67) and enables
directional OOD Pareto steering (fresh pillar 19.97 < 21.03; backfill 0.65 < 0.70),
but it does **not** generalize its validation CondA lead to held-out Test~A
(36.27 vs FIFO 33.24) and trails Fixed-C2 by 3.5 % pooled Test~B (42.13 vs 40.71).

![Master 6-Split Held-Out Comparison](paper/figures/png/fig3_master_heldout_6splits.png)

## Key discoveries & verification matrix

| Discovery / check | Evidence |
|---|---|
| Pure-Java $O(N)$ scalability: **48.7 µs median / 149.6 µs p99** total control at $N{=}1000$ (<0.03 % of the 500 ms macro budget); forward flat ≈5–6.5 µs at every $N$ | SelfTest Part G latency lines (`ml/selftest_p4trainc.log`) |
| 11/11 exported JSONs forward-parity $<2\times10^{-7}$ (Java double vs SB3 float32) | SelfTest Part H + Python supplemental |
| 3-seed ablations: history/outage/occupancy channels individually ~neutral (within ±1.3 %); continuous adaptation prevents MetaPPO6's +63 % B collapse | `results/rl/v35_ablations_agg.log` (seed-std ratios observed 0.58×–1.88× vs full — reported as an observation, not an established variance-reduction claim) |
| Non-monotonic finite-buffer bufferbloat: $B_{cap}{=}2000$ (32.43) beats infinite (44.27) | Sweep 2B (`sweep_buf_twin.csv`) |
| Cross-engine audit (n=1950): mean abs diff 0.758 %, Pearson 0.9992, Spearman 0.9979 (>0.995 pass, below 0.999 turbo target), argmin 99.33 % row-wise (98.0 % episode-ensemble), max outlier ep017; **0 conservation errors across 14,682 simulation rows** | `results/p5a/java_vs_twin_audit.csv` |
| WSL2 real-TCP sim-to-real: 45/45 runs, 0 conservation errors, Spearman 0.917, Kendall 0.780, argmin 7/9; Linux decision latency sub-ms (policy medians 0.4–406 µs; alloc 100–137 µs) | `results/p5b/testbed_results.csv`, `sim2real_gap_summary.csv` |

![WSL2 Real Linux TCP Sim-to-Real Validation](paper/figures/png/fig7_sim2real_wsl2.png)

## Papers & repository map

- **Manuscript (IEEEtran)**: [`paper/main.tex`](paper/main.tex) — 7 vector figures + 4 tables + [`paper/verified_metrics_manifest.json`](paper/verified_metrics_manifest.json) (every number traces here).
- **English research report**: [`research_report/en/main_en.tex`](research_report/en/main_en.tex) · Overleaf zip: [`research_report/research_report_en_overleaf.zip`](research_report/research_report_en_overleaf.zip)
- **Vietnamese research report**: [`research_report/vi/main_vi.tex`](research_report/vi/main_vi.tex) · Overleaf zip: [`research_report/research_report_vi_overleaf.zip`](research_report/research_report_vi_overleaf.zip)
- **`models/`** — 11 frozen SHA-256 verified policy JSONs (balanced/fresh/backfill × seeds).
- **`sim/`** — pure-Java iFogSim2 engine (`sim/src/backfill/`, incl. BatchRunMain jobs mode).
- **`ml/`** — Numba twin + eval harness (twin replay, export, audits).
- **`testbed/wsl2/`** — real-TCP WSL2 testbed (edge processes + center sink, proxy impairment).
- **`docs/`** — phase audit reports (Phase 2 → 6B + 5A test/sim2real).

### Quickstart

```powershell
.\sim\build.ps1
$env:BACKFILL_JVM = '-Xmx6g'; .\sim\run.ps1 test
.venv_rl\Scripts\python.exe -m pytest ml/tests/test_java_parity.py
.venv_rl\Scripts\python.exe paper\scripts\verify_paper_numbers.py
.venv_rl\Scripts\python.exe research_report\scripts\verify_bilingual_reports.py
```

**Overleaf:** upload `research_report/research_report_{en,vi}_overleaf.zip`, set
`main_{en,vi}.tex` as the main document, select pdfLaTeX, Recompile.

### Cite

```bibtex
@misc{shadowcausal2026,
  title = {Shadow-Causal Edge-Cloud Scheduling: Allocator Attribution, Held-Out
           Non-Generalization, and Cross-Engine Audits for Edge Backfill},
  author = {datnguyentien2006},
  year = {2026},
  howpublished = {\url{https://github.com/datnguyentien2006/shadow-causal-edge-cloud-scheduling}}
}
```

## Scope & honesty

Validation-only until the single-shot test (splits locked; frozen hashes 11/11 equal
before/after). RL non-generalization on held-out A/B vs C2 baselines is disclosed in
the headline tables. The testbed uses application-level TCP-proxy impairment — not
kernel netem — at a 30 s compressed timescale. No cherry-picking: every split,
seed, and checkpoint is reported, including the chaotic-episode cross-engine
outliers and the strict-argmin FAIL.
