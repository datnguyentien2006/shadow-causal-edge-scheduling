# AI Paper — Phase 4 Unlock Report (evidence draft)

Date: 2026-12-11. Written strictly from receipts on disk; numbers recomputed 2026-12-11
(read-only Python via `.venv_rl\Scripts\python.exe`; parity logs are UTF-16LE and were
decoded explicitly) unless marked *(dispatch-stated: primary/impl-a run, no log receipt
located on disk during this draft)*. Host budget per `.opencode/rules/qa-loop.md`:
15.7 GB RAM / 6 GB VRAM.

## 1. Preconditions verdict (front)

**Fix 2 speed gate: FAIL → Fix 4 training NOT launched (locked rule).**

Primary sequential benchmark *(dispatch-stated)*: warm, single-thread, full-episode rollout
at K=5 via `env.step` — N32 derated A **3.30 s/ep**, N32 faulty B **3.20 s/ep**, N6 A
**3.10 s**, N6 B **3.05 s** (~400 macro-steps/s), against the locked hard gate **<1.5 s/ep**.
FAIL on every cell (also misses the <1.0 s/ep kernel target, §3). Per the locked rule,
Fix 4 (training) was therefore **not launched**.

**Oracle-headroom precondition: also weak.** Under SLA v2 (§2, recomputed from
`results/rl/v35_gonogo.csv` statics; best-static oracle = per-episode minimum SLA v2 over
the 9 static policies, averaged over 80 val episodes): A **283.98 vs best static 287.67**
(rl_75; headroom **1.3%**), B **359.66 vs 366.18** (DPP; **1.8%**). A dispatch-stated B
figure of 364.5 (0.5%) could not be reproduced by this method (variants tried: exclude-tuned
359.79, median 348.69) — either value is non-trivially small, so the precondition verdict
(weak headroom) is unchanged. Note the segment-mixed oracle under v2 is NOT recomputed
(its gonogo rows store no P95/PLR; §8 limitation).

## 2. Fix 1 — SLA v2 design

Evaluation metric (recomputed exactly from gonogo statics with
`backDelivered = delivBack/genBack`; spot-checked against the stored `slaV2` column in
`results/rl/v35_tuned_v2.csv`, row 0: col 193.097 vs calc 193.10):

```
SLA_v2 = newMean + newP95 + backMean + backP95 + drainMean
       + 1000*PLR + 300*(1 - backDelivered) + 0.01*peak
```

Calibration evidence (weights scanned 200/500/1000/2000 on gonogo receipts;
w_PLR=1000, w_backDelivered=300 chosen *(dispatch-stated scan)*): recomputed paired
condition-B > condition-A fraction at w=1000 is **557/720 = 77.4%** (same model+episode
pairs, statics only); per-packet drop cost ≈ 500 s-delay equivalent *(dispatch-stated
rationale)*. Documented exception: **newfirst B < A** (SLA v2 means, recomputed: A 978.85
vs B 701.28) because the finite buffer in B rescues its pathological unbounded backlog
despite the PLR penalty — the exception that motivated the drop term.

Reward v2 alignment: `ml/env/gym_env.py` reward carries `drop_coef * dropsThisMacro /
max(1, generatedThisMacro)` with default `drop_coef=1000.0` (lines 26–36, 270–271);
drop counts are simulator-truth counter diffs over the macro (finite-buffer send-up drops
+ TTL expiries). Observation space unchanged and blind/causal (reward-side only use of
truth counters; policy-facing views unchanged, §3).

## 3. Fix 2 — numba kernel

Architecture (code-verified in `ml/env/backfill_twin.py`): lazily built numba kernel
(`_numba_expand`, line 110 ff.) and fifo-kernel build (`_fifo_kernel_build`, compiled
`__pycache__/*.nbc` artifacts present on disk) over flat arrays with ring buffers,
in-kernel reservoir LCG (`JavaRandom` port, lines 908–913 — the %10000 docstring fix
landed in this round, py_compile-verified *(dispatch-stated)*), shadow/imperfect +
coupled-stall + TTL support, Python fallback intact when numba is unavailable, and
`engine_path` logging of which engine ran.

Equivalence / parity state, stated precisely:

- **Receipt-backed:** Java↔twin parity **18/18 combos** across `ml/tests/parity_p35.log`
  (15 ideal, pre-Phase-4 twin) + `parity_p4prep_fix.log` (ratelimit/newfirst reruns +
  imperfect[ratelimit]) + `parity_p4prep_missing.log` (imperfect[fifo/ratelimit],
  finite_buffer_ttl) + `parity_p4prep_ideal9.log` (9 ideal fifo/rr/adaptive post-fix
  reruns + imperfect[fifo]; "10 passed, 8 deselected in 255.44s"). Gate: exact counts,
  ≤1% means, ≤2% p95/p99; logs print no p95 diffs (Phase4-Prep §2a qualification stands).
- **Dispatch-stated, no log receipt located:** kernel-vs-python spot check (32 keys
  identical on N32 faulty B fifo, impl-a). Kernel statics were produced via the terminal
  kernel path; env-step kernel equivalence rests on that spot check only — a full
  kernel-vs-python parity sweep receipt does not yet exist on disk.

Speed (honest): primary benchmark (§1) **3.05–3.30 s/ep** — target <1.0 s/ep **missed**,
hard gate <1.5 s/ep **missed**. Twin label unchanged: **Verified High-Fidelity Surrogate**
(not bit-exact).

## 4. Fix 3 — CityPulse licence

- **CityPulse = CC BY 4.0** per the University of Surrey CityPulse home page (verbatim
  licence statement) *(dispatch-stated external source; no licence file ships inside
  `data/raw/iot_traces/` — verified: only the zip + trafficMetaData.csv are present)*.
- FP7 grant-agreement number corrected to **GA 609035** (not 600838) *(dispatch-stated)*.
- Citation strings carried from the source page *(dispatch-stated)*; the ODAA
  per-dataset licence field returned **403 (unverified)** — recorded as a caveat, not a
  clearance.
- Supplementary redistribution implication: CC BY 4.0 permits redistribution of the
  derived IoT split with attribution, provided upstream verbatim quotes above are
  honoured; the unverified ODAA field is the residual risk.
- DC/IoT/outage audits carried unchanged from Phase4-Prep receipts: DC β=47.775
  (`data/raw_train_cache/dc_meta.json`: p99(u_train)=0.0136054; realized pooled faulty
  Ceff/C median 0.9, p01 0.45, min 0.375, spike-band fraction 0.0131 over 917,000 ticks);
  test-pool median overloaded fraction u=**0.0** (no brownout spikes realized in test);
  outage rule lt50≥5 s (`ml/data/outage_audit.json`: mean down 6.66 s, p95 11 s).

## 5. Go/No-Go v2 tables (SLA v2, recomputed)

From `results/rl/v35_gonogo.csv` statics (1520 rows; formula §2;
`backDelivered = delivBack/genBack`), n=80 episodes per cell:

| Model | A SLA v2 | B SLA v2 |
|---|---:|---:|
| rl_75 | **287.67** | 390.76 |
| rl_50 | 301.24 | 376.18 |
| lyapunov_dpp | 312.64 | **366.18** |
| fifo | 315.22 | 431.80 |
| tuned (gonogo, old config) | 319.83 | 387.51 |
| rl_25 | 343.64 | 383.91 |
| adaptive | 380.42 | 412.84 |
| drr | 443.65 | 657.18 |
| newfirst | 978.85 | 701.28 |
| tuned_v2 `0.5:1.05:30.0` (`v35_tuned_v2.csv`, 160 rows) | 319.83 | 384.12 |
| **best-static oracle** (per-episode min over statics) | **283.98** | **359.66** |

Best-static headroom: A 1.3% over rl_75, B 1.8% over DPP (§1; dispatch-stated B 364.5/0.5%
not reproduced — method-sensitive, conclusion unchanged).

PLR / goodput / backDelivered per model-condition (recomputed means):

| Model | A: PLR / goodput / backDeliv | B: PLR / goodput / backDeliv |
|---|---|---|
| lyapunov_dpp | 0.00% / 0.9663 / 0.8990 | 7.35% / 0.9079 / 0.7153 |
| rl_50 | 0.00% / 0.9656 / 0.9134 | 8.10% / 0.8993 / 0.7174 |
| rl_25 | 0.00% / 0.9632 / 0.8656 | 7.66% / 0.9048 / 0.6887 |
| adaptive | 0.00% / 0.9654 / 0.8433 | 7.60% / 0.9063 / 0.6509 |
| tuned_heuristic | 0.00% / 0.9657 / 0.8871 | 7.99% / 0.9001 / 0.7023 |
| fifo | 0.00% / 0.9667 / 0.8975 | 8.64% / 0.8921 / 0.6874 |
| rl_75 | 0.00% / 0.9664 / 0.9299 | 8.88% / 0.8896 / 0.7229 |
| newfirst | 0.00% / 0.9309 / 0.4588 | 9.97% / 0.8783 / 0.4090 |
| drr | 0.00% / 0.9594 / 0.8330 | 18.55% / 0.7960 / 0.3733 |

Under SLA v2 the drop penalty reorders B correctly: DRR falls from 4th (old composite) to
near-last (657.18) with PLR 18.55% / backDelivered 0.3733, and newfirst remains worst-but-one
despite its B<A rescue effect.

Tuned retune under v2 (`results/rl/v35_tune_v2.csv`, 160 rows; best config now in
`results/rl/tuned_best_config.txt` = `tuned:0.5:1.05:30.0`): best mean composite **136.56**
(n=20 tune subset), statistically tied with `0.7:1.05:30.0` (136.57) — **rho_lo
insensitivity** (0.5 vs 0.7 changes the tune mean by 0.01); `60.0`-horizon variants follow
at 138.23/138.24 (recomputed).

Regime-stratified highlights carried from Phase4-Prep receipts (unweighted means over
episode-regime rows; tick/back_n-weighted alternatives differ in level, not direction —
B compound tick-weighted backlog 20,102.7 vs unweighted 14,975): brownout/compound ticks
catastrophic for ALL models (mean backlog n=36 rows ≈63k in A, ≈15–19k in B; A delays
60–75 s); DPP degrades specifically in brownout/compound backfill (A dc_brownout
back_mean unweighted 48.35 vs rl_75 4.64; n=4/cell).

## 6. Fix 4 outcome: NOT RUN

**No training was launched.** Both preconditions failed (speed gate <1.5 s/ep missed at
3.05–3.30 s/ep; oracle headroom 1.3%/1.8% weak — §1), and the locked rule bars launch.

Explicitly NOT done: no seed-101 gate trainings, no 5-seed sweep, no PPO/PPO-meta runs of
any kind in this phase.

Projected cost *if* the speed gate is later met (estimate from the measured ~400
macro-steps/s, not a run receipt): 350k steps single-env ≈ **15 min** + PPO overhead;
4 workers ≈ **5–10 min optimistic**. Labelled projection only.

## 7. Tests summary

- Gym/env suite: **16 passed** incl. kernel equivalence + blindness + Ceff-invariance
  checks; traces suite: **10 passed** *(dispatch-stated; no log receipts for these two
  suites located on disk during this draft — see §8)*.
- Java↔twin parity: **18/18 combos** across the four parity logs (§3; summaries quoted
  there, UTF-16LE decoded).
- Java SelfTest (`ml/selftest_p4prep5.log`): **ALL CHECKS PASSED, 1,855,288 hard checks,
  0 warnings** — at the disclosed **`-Xmx6g` heap override** (≤3g OOMs in-JVM; Phase4-Prep
  §7). Part E executes (TRACE capacity).
- Export parity: **stale-skips pending re-export in a later phase** (exporter not re-run
  this phase; stated, not silently passed).

## 8. Honesty lists, risks & next steps

**Verified** (receipt on disk; recomputed where numeric):

- SLA v2 tables §5 exactly (formula §2; `slaV2` column spot-checked; gonogo 1520 rows,
  tuned_v2 160 rows, tune_v2 best 136.56 + rho_lo tie).
- Paired B>A fraction 77.4% (557/720) and newfirst B<A exception at w=1000 (§2).
- Best-static oracle A 283.98 (B 359.66 by stated method; dispatch 364.5 not reproduced).
- Parity 18/18 across the four logs; SelfTest 1,855,288 PASS (log line 541); reward v2
  drop term present in `gym_env.py` (lines 26–36); numba kernel present in
  `backfill_twin.py` with compiled artifacts on disk.
- DC β=47.775 + realized quantiles + test-pool median u=0; outage lt50≥5 s rule
  (Phase4-Prep audit receipts carried).

**Unverified or pending:**

- Speed-gate benchmark numbers (3.05–3.30 s/ep) and kernel 32-key spot equivalence:
  dispatch-stated primary/impl-a runs — no log receipts located on disk.
- Gym 16-passed / traces 10-passed suite counts: dispatch-stated, no logs located.
- CityPulse CC BY 4.0 + GA 609035: dispatch-stated external (Surrey page); ODAA field
  403-unverified; no licence file on host.
- Export parity: stale-skip pending re-export (later phase).

**Not done or blocked:**

- Fix 4 training: **NOT RUN** (both preconditions failed; locked rule) — no gate
  trainings, no sweep (§6).
- Kernel <1.5 s/ep hard gate: **missed** (3.05–3.30 s/ep vs <1.0 s target) — needs a
  heap-dispatch redesign + profiling round.
- Oracle segment-mixed under SLA v2: **not recomputed** (segment P95/PLR not stored in
  gonogo rows — verified empty) — limitation of the oracle comparison.

Risks / next steps recorded: (1) reward v2's drop term uses **simulator-truth drops**
(reward-side only; observations stay blind/causal — anti-leakage preserved, but the term
must never enter the observation vector); (2) kernel speed needs the profiling/redesign
round before any training launch; (3) oracle headroom under v2 remains ~1–2%, so Phase-4
claims must rest on the drop-aware ranking (§5), not on large oracle gaps; (4) test-pool
DC still realizes no brownout spikes (median u=0) — brownout conclusions rest on val.
