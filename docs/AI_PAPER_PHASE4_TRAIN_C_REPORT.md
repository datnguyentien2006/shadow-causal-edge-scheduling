# AI Paper — Phase 4 Train-C Report (VALIDATION ONLY — test splits remained locked)

Date: 2026-12-15. Written strictly from on-disk receipts; tables recomputed 2026-12-15
(read-only Python via `.venv_rl\Scripts\python.exe`; Tee logs decoded UTF-16LE-aware).
Items marked *(dispatch-stated / code-audit)* cite the parallel research contract or
audits with no numeric log receipt located on disk during this draft. **Validation-only
throughout: held-out test splits (`test`, `crossnode`, `ghent_unseen`, `test_N32`-family)
remained locked for the entire phase; every eval below is on validation pools.**

**Headline: all 11 exported MLPs + Fixed-C2 + DPP-C2 execute closed-loop in Java within
parity tolerances; latency is sub-millisecond to N=1000. Phase 5A-ready (§9).**

## 1. Process + incidents

Step 1: Java runners implemented (ParamEdgeMlpPolicy, DppC2Policy) + registration;
forward-parity fixture generated (1100 rows = 11 models × 100 vecs); closed-loop parity
tests added. Step 2: four ablations × 3 seeds trained + evaluated. Step 3: regression
suite rerun. Incidents:

- **JSON parser whitespace bug** (Train-C Step-1 bring-up): `JsonParser.parseAny`
  dispatched on the raw char without `skipWs()` — pretty-printed exporter JSON failed at
  offset 12 in SelfTest Part A. Fixed by `skipWs()` at `parseAny` entry
  (`ParamEdgeMlpPolicy.java` `JsonParser.parseAny` entry, ~line 150, Train-A3 fix series); verified by passing
  SelfTest rerun (§8). No semantics changed.
- **MetaPPO6 eval IndexError** *(dispatch-stated first-run traceback, since overwritten
  by the clean rerun)*: the first MetaPPO6 evaluation crashed with an IndexError in
  `eval_sweep.py` `act_by_regime` recording (discrete actions length-1 vs `range(3)`
  indexing; traceback was in the first `abl_eval_meta6_s101.log`, overwritten by the
  rerun — current logs show no IndexError and clean 160-row writes). Fix: pad the
  discrete action array to length 3 with zeros at record time (`eval_sweep.py`); 0-byte
  CSVs deleted and all 3 meta6 evals reran clean (`v35_abl_meta6_s*_best_model.csv`,
  160 rows each). Eval-only bug — no trained checkpoints affected.
- **SelfTest F(iv) OOM**: cumulative in-JVM retention across sequential trace runs
  (RecordingPolicy device graphs + frames); fixed by clear+gc release blocks
  (`SelfTest.java` ~940-942/975-977, Train-A4 report §1). Stack was `CloudSim.send` at
  SelfTest.java:943 — harness retention, not a C2 loop bug (inspection-bounded loops).
- **Server-restart verify-chain rerun** (Train-A4, *(dispatch-stated)*) — receipts below
  are from completed reruns.

## 2. Step-1 contract + Java runners

**Export contract** (verified against `models/param_edge_balanced_s101.json` head +
`ml/export/export_policy_json.py`): 19 top-level keys; weights
`{W0 [64×55], b0, W1, b1, W_out, b_out}` (torch Linear [out,in]);
`obs_dim=55`, `stack_size=3`, `macro_k=5`, `clip_range=[0.2]` is the SB3
log-std/action-clip metadata — **not** the observation clip (obs clip is [-10,10] in
`obs_scale_constants`) and not an output clip; `action_labels=["backfill_rate_frac"]`
is stale metadata (true action = (rb, beta_occ, beta_age), 3-dim). Forward:
`tanh(tanh(x@W0.T+b0)@W1.T+b1)@W_out.T+b_out`, then clip(·,0,1) in the runners.

**Python obs** (research contract, `ml/env/obs_spec.py`): base-18 frame = 15 v36 base
features + total-occ triple [maxUpBufOcc, meanUpBufOcc, fracUpBufNearFull(occ≥0.70)];
stacked frame-major W=3 with latest frame at indices 36..53, prev_rb at index 54;
reset repeats the first frame with prev_rb=0; clip [-10,10], NaN→0.

**Java obs builder**: reuses `CausalTelemetry.extract(...)[0..14]` (v36 base — verified
against the Java extractor layout) + computes the total-occ triple from views
(observed-up = `connected()`, which is believed-up in IMPERFECT shadow views;
occ=(Qn+Qb)/cap, zeros when cap≤0/none), own W=3 stack + prevRb, same reset/clip rules
(`ParamEdgeMlpPolicy.buildObs`). Documented mapping in code with obs_spec refs.

**Capability runners:**
- `ParamEdgeMlpPolicy` ("param_edge_mlp"): lazy JSON load once (minimal recursive-descent
  parser in-class), double forward with clip [0,1]^3, recompute every 5th allocate call,
  sets `ParamEdgePolicy` statics and delegates — work conservation inherited from the
  delegate/sink; statics-mutation is a single-threaded-sim assumption (documented).
- `DppC2Policy` ("dpp_c2"): per-call DPP-buf share s(t) (pressures from view
  counts/heads, max back-occ via `params.edgeBufferCapacity`, C=1200, clip [0.05,1])
  → statics (s, bo/be props, defaults bo=0.0/ba=0.75) → C2 delegate. Formula mirrors
  Python `eval_c2baselines.DppC2Policy` verbatim (Train-A4 §3).
- **Fixed-C2 needs no new class**: existing `param_edge` props (rb=0.20, bo=0.0,
  ba=0.75) via `-Dbackfill.paramEdge*` — exercised closed-loop in §3.
- Registration: both keys added in `SchedulingPolicy.standardPolicies()` after
  `param_edge` (existing pattern).

## 3. Forward / closed-loop parity + blindness

**Forward parity**: SelfTest Part H compares Java double forward against
`ml/tests/java_mlp_vectors.csv` (1100 rows = 11 models × 100 vecs, SB3 action_net
float32 clipped outputs) — ok line in `selftest_p4trainc.log`: all 11 models
max_abs_diff < 1e-6. Python supplemental (11 models, `export_supp_trainb.log`):
diffs ≤ 2.98e-07, latencies 186.0–212.8 µs (single-obs NumPy forward as measured).

**Closed-loop parity** (`parity_trainc_new.log`: **3 passed in 59.21 s** —
`test_java_python_parity_{param_edge_mlp, fixed_c2, dpp_c2}`): harness tolerances from
`test_java_parity.py` exactly — exact equality on conservation totals + outage counts;
≤1% rel. error on means/peak/drainMean/backDelivered/jain; ≤2% on p95/p99 (12k reservoir
replication). No measured diffs beyond PASS are claimed (logs print no p95 diffs;
Train-A4 §3 qualification stands).

**Blindness**: Python `test_param_shadow_causality_invariance_cond_b` PASS (tick-700
live-mutation probe, down-edge case) in gym suite; Java **F(iv)** ok line verified in
`selftest_p4trainc.log`: "frames bit-identical under down-edge live mutation until
reconnect+sync (tick 713, removed 26 units from edge 3)". Zero-leakage verdict from
Train-B §2 carries over unchanged (runners read only shadow views; sink clips blind).

## 4. Latency (Part G, exact log lines verified)

`LATENCY` lines from `ml/selftest_p4trainc.log` (µs; a=obs, b=forward, c=C2-alloc,
d=MLP-alloc total; samples adaptive `max(2000, min(20000, 200000/N))`):

| N | a_med | b_med | c_med | d_med | d_p99 |
|---:|---:|---:|---:|---:|---:|
| 6 | 0.7 | 6.5 | 3.9 | 0.7 | 10.6 |
| 16 | 0.8 | 5.3 | 1.0 | 1.2 | 8.4 |
| 32 | 1.3 | 5.2 | 6.8 | 6.6 | 21.9 |
| 64 | 2.7 | 5.6 | 7.5 | 3.5 | 14.0 |
| 100 | 3.9 | 5.0 | 4.1 | 4.6 | 15.3 |
| 500 | 19.5 | 5.0 | 16.5 | 19.6 | 53.9 |
| 1000 | 51.2 | 5.2 | 39.8 | 48.7 | 149.6 |

Full percentiles are in the log lines. Scaling: a (obs) ~linear 0.7→51.2 µs median,
b (forward) flat ~5–6.5 µs, c (alloc) 3.9→39.8 µs. Total p99 < 150 µs at N=1000,
i.e. ≪ the 500 ms macro interval — latency is not a Phase-5A risk. (Microbenchmark on
this host under load conditions of the run; treat as upper-bound indications.)

## 5. Ablation design (masking verification)

Four ablations × 3 seeds (101/202/303), all clean 250k, `aborted_watchdog=false`
(metas verified: nohist walls 574/523/888, nooutage 574/584/924, nooccobs 488/622/1224;
meta6 walls 680.2/615.8/860.0 s (receipt-backed: `results/rl/meta_ppo6_s{101,202,303}/train_meta.json`, all 250k `aborted_watchdog=false`;
DONE.json present in all 12 ablation/meta6 run dirs, verified)*):

- **nohist**: frame stack W=1 (history masking).
- **nooutage**: outage/down features zeroed.
- **nooccobs**: total-occ obs dims zeroed (capacity-matched masking).
- **meta6**: discrete MetaPPO-6 architecture (Train-A4 comparator retrained at 3 seeds).

Masking is applied at the observation layer only (shadow-causal; allocator unchanged) —
verified by construction in the training harness *(code-audit)*; evals are full-suite
160 rows/seed (verified counts).

## 6. Ablation results + paired Holm (honest interpretation)

Means (recomputed from `v35_ablations_agg.log`; full5 = Train-A4 best ensemble):

| Variant | A | B |
|---|---:|---:|
| full5 | 37.99 ± 0.48 | 47.67 ± 0.99 |
| nohist | 37.56 ± 0.56 | 47.49 ± 3.56 |
| nooutage | 37.59 ± 1.67 | 47.05 ± 1.47 |
| nooccobs | 38.00 ± 0.61 | 47.98 ± 2.07 |
| meta6 | 37.64 ± 0.56 | 77.77 ± 3.71 |

B pillars (agg log): full fresh 26.000/back 0.874/off 2.988/on 4.040/undel 13.771/ctrl 44.686;
nohist 26.185/0.848/2.917/4.189/13.348/44.571; nooutage 24.210/1.019/3.200/4.079/14.540/43.847;
nooccobs 26.219/0.870/2.983/4.100/13.805/44.993; meta6 46.812/1.284/3.787/9.118/16.768/73.982.

Paired full-vs-ablation (diff = ablation − full; Holm pooled m=4 from agg log):
nohist A −0.43 / B −0.19 / pool −0.31 (Holm t 2.6e-03, Wilcoxon 1.4e-08 — significant but
|diff| < 0.5 pt < 1.2%: **NEUTRAL/small**, ablation means marginally *better*);
nooutage A −0.40 / B −0.63 / pool −0.51 (Holm t 1.1e-04, Wilcoxon 5.9e-07, <1.3%:
**NEUTRAL/small**); nooccobs A +0.01 / B +0.30 / pool +0.16 (Holm t .093 NS, Wilcoxon
1.3e-08: **NEUTRAL**); meta6 A −0.35 NS (raw t .657, Wilcoxon .142), **B +30.10 (+63%)
significant**, pool +14.87 significant.

**Honest interpretation:** history / outage / occ-obs channels are individually ~neutral
given the shadow state itself plus the C2 allocator's internal occupancy (the allocator
sees the same total-occ quantities the masked obs removes — capacity-matched masking);
any single-channel story would be over-claiming. The discrete MetaPPO-6 matches full on
A but collapses on B (77.77, fresh pillar 46.8, plrOn 9.12): continuous param-edge
adaptation is the decisive architecture factor under the imperfect control plane.
Actions (agg log): ablations' B rb/bo/ba by regime are all in the same ranges as full
(nohist B-normal .367/.448/.462; nooccobs .374/.435/.503; meta6 a0 = mean discrete
index 3.147 normal / 2.721 reconnect, a1=a2=0 padded by construction — label correctly).

## 7. Cited NoC2 / Fixed / DPP-C2 context

Pre-C2 allocator (single-seed receipts, recomputed): A2 s101 best 36.66/79.97,
A3 s101 best 36.62/79.95 vs full-C2 37.99/47.67 — the C2 effect is isolated to B
(−32 pts) at a small A cost. Fixed-C2 (47.53/48.72) and DPP-C2 (47.14/49.81) baselines
are carried from Train-B §3 (recomputed there from `v35_c2baselines_*.csv`).

## 8. Regression suite

- traces: **11 passed in 6.38 s** (`traces_p4trainc.log`).
- gym: **28 passed in 29.84 s** (`gym_p4trainc.log` — stated as 28).
- parity full: **23 passed in 554.20 s** (`parity_p4trainc_full.log` = 20 old + 3 new).
- export full: **11 passed, 5 skipped in 40.44 s** (`export_parity_trainc_full.log`;
  skips are legacy stale entries, not failures).
- SelfTest: exact line verified — **ALL CHECKS PASSED (2512567 hard checks,
  0 warning(s))** (`selftest_p4trainc.log`; count grew from Train-B's 2,184,280 by the
  new G/H + hook checks). Spearman profiles carried from Train-B receipts
  (`results/rl/spearman_profile.log`: pooled .964782/.966414; per-cond disclosed).

## 9. Phase-5A readiness verdict + honesty lists

**READY (validation-only):** Java runners execute all 11 exported JSONs + Fixed-C2
(props) + DPP-C2 closed-loop within harness tolerances; forward parity <1e-6 on all 11
models; latency sub-millisecond to N=1000 (p99 <150 µs). Test splits remained locked
throughout — every number above is validation-pool evidence.

Caveats, stated plainly: (1) Java statics-mutation design for param_edge/dpp_c2 actions
is single-threaded-sim-only (documented in code); (2) a CausalTelemetry [10]
denominator micro-divergence exists vs the twin and parity passes *within tolerances*
*(dispatch-stated)* — watch if tolerances tighten; (3) the log_std=-0.5 fill was
ineffective in all runs (std stayed 1.0; bias centering applied — WARN disclosed);
(4) crisis-regime evidence remains thin (compound n small; delay fields zero-filled
outside normal in regimes JSON).

**Verified** (recomputed): fixture 1100 rows/11 models; latency table lines; NoC2
36.66/79.97 and 36.62/79.95; ablation means/pillars/paired Holm from agg log; meta
walls for nohist/nooutage/nooccobs/meta6 (`meta_ppo6_s*` + DONE.json ×12); test-log summaries incl. exact SelfTest line;
export sizes (168.6–168.9 KB).

**Unverified or pending:** causal-telemetry [10] micro-divergence magnitude (dispatch-stated); log_std fill
ineffectiveness mechanism (dispatch-stated); idle-host latency.

**Not done or blocked:** nothing in Train-C scope. Open for Phase 5A: test-split
evaluation (separate authorization), multi-seed B-superiority claims vs Fixed-C2
(NS in Train-B), crisis-regime evidence at scale.
