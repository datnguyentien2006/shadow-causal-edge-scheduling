# AI Meta-Scheduler — Phase 1 Engineering Audit (READ-ONLY)

> **Status:** Phase 1 only. No tracked file was modified, no branch created, no commit made, no dataset >10 MB downloaded. The only file created by Phase 1 is this document: `docs/AI_PAPER_PLAN_PHASE1.md`.
> **Repo:** `C:\MMT_261` (`ifogsim2-backlog-policies`), branch `main`.
> **Date of observed checks:** 2026-12-10 (host clock; `nvidia-smi` timestamp Thu Dec 10 11:01:08 2026).
> **Rule enforced throughout:** every number below is either (a) copied from a command actually run in Phase 1, (b) read from source in this repo, or (c) explicitly labelled DESIGN PROPOSAL / OPEN DECISION. Dataset URLs were verified with HTTP HEAD (or official listing pages) only; no file body >10 MB was downloaded.

---

## 1. Task 1 — Environment, hardware & baseline integrity (observed)

### 1.1 Git state (observed)

```
$ git status --porcelain=v1 -b        (run twice: before and after build/SelfTest — identical)
## main...origin/main
 M .project
?? "KET QUA DAMMT/"
?? report.pdf

$ git branch --show-current
main

$ git log -n 3 --oneline
9acf1f7 docs: restore ADD_POLICY.md (add-a-policy guide), corrected against current code
81bd398 chore(scripts): update demo report pointer to docs/TECHNICAL_SPEC.md
fe7254c docs: consolidate project documentation into single technical spec

$ git rev-parse HEAD
9acf1f766dab5fcc6a9f89b2f3c797a9e1a3f29e
```

Pre-existing dirty state (NOT created by Phase 1): tracked file `.project` modified, untracked `KET QUA DAMMT/` and `report.pdf`. Phase 1 left this untouched. `sim/build/` output from the mandated build is ignored/untracked build output, not a source change (status identical after build).

### 1.2 Hardware & disk (observed, PowerShell `Get-CimInstance` + `nvidia-smi`)

| Item | Observed value | Brief assumption | Verdict |
|---|---|---|---|
| CPU | 13th Gen Intel Core i7-13620H, 10 cores / 16 logical, 2400 MHz max clock | — | Adequate for Java grid (parallel JVMs) + Python twin |
| System RAM (total) | **15.71 GB** (`TotalPhysicalMemory` and `TotalVisibleMemorySize` agree) | "12 GB" | **Discrepancy: actual machine has ~15.7 GB.** Design to the 12 GB budget anyway (safety margin); treat 15.7 GB as headroom, not as licence to blow the budget |
| RAM free at check | 4.27 GB free (`FreePhysicalMemory`) | — | ⚠️ Low headroom at audit time (other processes). Phase 2 must stream traces / sample episode windows, never materialise a 14-day × 0.1 s dense array (see §4.4) |
| OS | Microsoft Windows 11 Home Single Language, version 10.0.26300 | Windows/PowerShell | Matches `build.ps1`/`run.ps1` flow |
| Disk `C:` | **56.05 GB free / 399.77 GB used** | — | ⚠️ 56 GB free is the binding storage constraint. Azure Functions tarball (136 MB) + Irish 5G (2.1 MB) + Ghent (0.4 MB) fit easily; multi-GB VM traces (AzurePublicDataset V1/V2, ~650–860 MB **per file** × 125–195 files) do **not** fit the plan and are excluded |
| GPU | **NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB total** (5920 MiB free, 0 MiB used at check), compute cap 8.9, driver 610.78, `nvidia-smi` CUDA UMD 13.3 | "8 GB VRAM" | **Discrepancy: actual VRAM is 6 GB (6141 MiB), not 8 GB.** Still ample for a tiny MLP meta-scheduler (≪1 GB activations); must not plan on 8 GB |

### 1.3 Toolchains (observed)

**Java — two JDKs coexist; the build scripts use the repo-local JDK 21, not `PATH`:**

```
$ java -version    (PATH / JAVA_HOME default)
JAVA_HOME=C:\Program Files\Eclipse Adoptium\jdk-17.0.20.101-hotspot
openjdk version "17.0.20.1" 2026-08-18   (Temurin 17.0.20.1+1)
$ javac -version
javac 17.0.20.1

$ tools\jdk-21.0.12.1+1\bin\java.exe -version     (repo-local, used by build.ps1/run.ps1)
openjdk version "21.0.12.1" 2026-08-18 LTS  (Temurin 21.0.12.1+1-LTS)
$ tools\jdk-21.0.12.1+1\bin\javac.exe -version
javac 21.0.12.1
```

`sim/build.ps1` resolution order (read from source): `tools\jdk-21.0.12.1+1\bin\javac.exe` if present → else `$JAVA_HOME\bin` → else `javac` on `PATH`. `sim/run.ps1` mirrors this for `java.exe`. This matters: upstream iFogSim2 needs JDK 21+ (`List.getLast()` / `SequencedCollection`, see `README.md`), so a bare `java`/`javac` from `PATH` (17) **will fail** — always go through `build.ps1`/`run.ps1`.

**Python (observed):**

```
$ python --version            → Python 3.14.5
$ py --list                   →  -V:3.14 *  Python 3.14 (64-bit)     (ONLY Python 3.14 registered)
$ python (sys.executable)     → C:\Users\USER\AppData\Local\Programs\Python\Python314\python.exe
$ python -m pip --version     → pip 26.2.1 (python 3.14)
No venv found in repo root (no .venv/venv dir, no pyvenv.cfg within depth 2).
```

| Package | Status (observed import) | Notes |
|---|---|---|
| `torch` | ✅ **2.15.0+cpu** — `torch.cuda.is_available() == False`, `cuda_ver=None`, device count 0 | ⚠️ **CPU-only build installed.** GPU training requires installing a CUDA build in Phase 2 (see §1.5 risk) |
| `numpy` | ✅ 2.5.0 | `analysis/requirements.txt` requires ≥1.24 |
| `scipy` | ✅ 1.18.0 | ≥1.11 required |
| `pandas` | ✅ 3.1.1 | Present (not in `analysis/requirements.txt`, which lists numpy/scipy/matplotlib only) |
| `matplotlib` | ✅ 3.11.2 | ≥3.7 required |
| `gymnasium` | ❌ **MISSING** (`ModuleNotFoundError`) | Must be added in Phase 2 |
| `stable-baselines3` | ❌ **MISSING** | Must be added in Phase 2 |
| `onnx` | ❌ **MISSING** | Only needed if exported-model path chosen |
| `onnxruntime` | ✅ 1.31.0 | Present (likely via `rapidocr-onnxruntime 1.2.3`, also observed in `pip list`) |
| `scikit-learn` | ✅ 1.9.0 | Present |

### 1.4 Build & SelfTest (observed, timed)

```
$ .\sim\build.ps1
[build] OK -> C:\MMT_261\sim\build\classes        BUILD_EXIT=0  BUILD_SEC=3.4

$ .\sim\run.ps1 test        (run.ps1 rebuilds first, then java backfill.run.SelfTest, default mode = A+B+C)
[SelfTest] mode=default
[SelfTest] --- A. policy contract (synthetic queues) ---
[SelfTest] ok: A1 reconnect-burst worked example: exact (back,new) split of fifo/rr/ratelimit/newfirst
[SelfTest] ok: A2 randomized contract (2000 states x 4 policies): never grant to a down edge, never exceed tokens, never over-grant, exact allocation rule + oldest-first order
[SelfTest] ok: A3 tight budgets (500 states, 1-12 tokens, below the quota q = 6 and the rate R = 60): same contract and allocation rules
[SelfTest] ok: A4 input validation: rateLimitFactor / backfillQuotaFactor outside [0, 1] are rejected
[SelfTest] --- B. end-to-end invariants, scenario=base[N=4, rho=0.7, imb=EVEN, outage=SCATTERED, seed=5] window=90.0s ---
[SelfTest] ran fifo / rr / ratelimit / newfirst  (end=145.0)
[SelfTest] ok: B1 equal inputs across the 4 policies (base)
[SelfTest] ok: B2 conservation and B3 capacity bound (base)
[SelfTest] ok: B4 policy separation (base)
[SelfTest] note: ratelimit backfill max 60/tick, cap 60
[SelfTest] note: newfirst backfill max 6/tick, cap 6
[SelfTest] ok: B5 per-tick budget, rate-limit R cap, new-first quota cap (base)
[SelfTest] ok: B6 grant/arrival closure and tick-series sanity (base)
[SelfTest] --- C. determinism replay ---
[SelfTest] ok: C determinism: re-running rr with the same seed gives byte-identical run and tick CSVs
[SelfTest] ALL CHECKS PASSED (125685 hard checks, 0 warning(s), ...)   TEST_EXIT=0  TEST_SEC=9.31
```

**Result: PASS — 125,685 hard checks, 0 warnings.** Wall-clock: standalone `build.ps1` 3.4 s; the timed `run.ps1 test` invocation 9.31 s (includes its internal rebuild). No build warnings observed. (SelfTest `default` mode = Part A + Part B on `base` + Part C, per `SelfTest.java` javadoc; `full` mode would add storm/overload/dominant cases.)

### 1.5 Environment risks carried into Phase 2 (findings, not yet fixed — Phase 1 is read-only)

1. **PyTorch is CPU-only.** Phase 2 must either (a) install a CUDA-enabled torch wheel, or (b) train on CPU. A tiny MLP meta-scheduler trains fine on CPU, so (b) is viable — but the paper should state what was actually used. ⚠️ Only Python 3.14 is registered; CUDA torch wheels for CPython 3.14 may lag. If a CUDA wheel is unavailable for 3.14, Phase 2 needs a separate venv on Python 3.11/3.12 (which must first be installed — not present today). **This is Open Decision D2 (§5).**
2. **`gymnasium` + `stable-baselines3` missing** — one `pip install` in the Phase 2 venv (with compatible torch/numpy pins; numpy 2.5.0 is very new — SB3/gymnasium compatibility must be smoke-tested, not assumed).
3. **RAM free was 4.27 GB at audit time** and `run.ps1` already pins `-Xmx2g` per JVM (comment in `run.ps1`: ρ=1.1/600 s generates ~633k unit objects). Parallel grid jobs (ExperimentRunner `-Jobs`) multiply this. Phase 2 budgets must respect ~12 GB total (per brief) regardless of the 15.7 GB installed.
4. **Disk free 56 GB** — fine for the recommended traces (§4), fatal for Azure VM-public-dataset bulk downloads (excluded in §4.3).

---

## 2. Task 2 — Codebase audit & integration mapping

### 2.0 Repository layout (observed)

```
iFogSim2-vendor/   pristine upstream Cloudslab/iFogSim2 (jars/ + src/) — DO NOT EDIT
sim/               build.ps1/.sh, run.ps1/.sh, demo.ps1/.sh, build/, src/backfill/...
  src/backfill/    SimParams.java, BackfillTopology.java, BackfillSim.java, BackfillEvents.java
    controllers/   SchedulerEntity.java, OutageController.java
    data/          EgressUnit.java, GrantPayload.java
    devices/       EdgeServerDevice.java, CentralReceiverDevice.java
    metrics/       UnitRegistry.java
    policy/        SchedulingPolicy.java, EdgeQueueView.java, AllocationSink.java,
                   FifoPolicy.java, RoundRobinPolicy.java, RateLimitPolicy.java, NewFirstPolicy.java
    run/           ScenarioGrid.java, ExperimentRunner.java, RunMain.java, SelfTest.java
    util/          ExponentialDistribution.java, SpellDistribution.java, Csv.java
web/               browser twin (index.html, engine.js, app.js, tests) — JS mirror, no deps
analysis/          stats.py, crossing.py, analyze.py, requirements.txt (numpy/scipy/matplotlib)
results/           committed runs (runs/, replications/, crossing/, summary_runs.csv)
docs/              TECHNICAL_SPEC.md (429 lines, Vietnamese, full spec+results), ADD_POLICY.md
                   (guide to adding a policy). NOTE: SimParams.java javadoc and SelfTest.java
                   reference a `docs/MODEL.md` and `docs/SELFTEST.md`/`docs/STATISTICS.md`
                   that do NOT exist in the repo (verified: Test-Path = False for both
                   MODEL.md locations) — stale doc references; TECHNICAL_SPEC.md §2/§4 is the
                   surviving equivalent. Phase 2 paper must not cite the missing files.
tools/jdk-21.0.12.1+1/   repo-local JDK 21 (see §1.3)
```

All 25 Java files under `sim/src/backfill/` were read in full for this audit, plus `docs/TECHNICAL_SPEC.md` (§1–2 at minimum, headings of §3–9), `docs/ADD_POLICY.md`, `README.md`, `sim/build.ps1`, `sim/run.ps1`, and the heads of `analysis/stats.py`, `analysis/analyze.py`, `analysis/crossing.py`.

### 2.1 Exact Java API signatures (from source)

**`backfill.policy.SchedulingPolicy`** (`policy/SchedulingPolicy.java`):

```java
public interface SchedulingPolicy {
    String key();            // "fifo" | "rr" | "ratelimit" | "newfirst" (+ future keys)
    String displayName();
    String description();
    void allocate(double now, double tokens, List<EdgeQueueView> edges,
                  AllocationSink sink, SimParams params);

    static List<SchedulingPolicy> standardPolicies() {
        List<SchedulingPolicy> list = new ArrayList<>();
        list.add(new FifoPolicy()); list.add(new RoundRobinPolicy());
        list.add(new RateLimitPolicy()); list.add(new NewFirstPolicy());
        return list;   // <-- registration point for any new policy (e.g. "ai")
    }

    static SchedulingPolicy byKey(String key);  // case-insensitive scan of standardPolicies();
        // throws IllegalArgumentException("Unknown policy key: ... (valid: fifo, rr, ratelimit, newfirst)")
        // NOTE: the valid-keys string is HARD-CODED and will mislead once a 5th policy registers
        // (already flagged in ADD_POLICY.md §4.2). Phase 2 must fix this string when registering "ai".

    enum Queue { NEW, BACK, BOTH }
    static boolean anyData(List<EdgeQueueView> edges);                       // any connected edge with hasAny()
    static int drainOldestGlobal(List<EdgeQueueView> edges, AllocationSink sink, int limit, Queue which);
        // pops 1 unit at a time, rescans all edges for the globally oldest head (gen-time order);
        // returns units actually granted. O(limit x N) rescans — fine at tokens=120, N<=16.
    static int drainEdgeMerged(EdgeQueueView v, int limit, AllocationSink sink);
        // within one edge, merged generation order across Qn/Qb (tie -> new first: tn <= tb)
}
```

**`backfill.policy.EdgeQueueView`** (`policy/EdgeQueueView.java`) — the *entire* per-edge state a policy may see:

```java
public interface EdgeQueueView {
    int     edgeIndex();
    boolean connected();          // link UP at this tick (dev.isLinkUp())
    int     newCount();           // |Qn|  (generated while UP, not yet granted)
    int     backCount();          // |Qb|  (generated while DOWN, not yet granted)
    Double  newHeadGenTime();     // genTime of Qn head, null if empty
    Double  backHeadGenTime();    // genTime of Qb head, null if empty
    default boolean hasAny() { return newCount() + backCount() > 0; }
}
```

**`backfill.policy.AllocationSink`** (`policy/AllocationSink.java`):

```java
public interface AllocationSink {
    void grant(int edgeIndex, boolean isNew, int count);
    // isNew=true -> pop Qn, false -> pop Qb. Throws IllegalStateException if count > current queue size.
    // count<=0 is a no-op in the production sink. The production sink does NOT check connected()
    // and does NOT enforce the total budget itself (see §2.4) — the policy must self-police.
}
```

**`backfill.SimParams`** (`SimParams.java`) — public mutable fields (defaults in §2.5 of TECHNICAL_SPEC; verified in source):

```java
public class SimParams {
    public enum ImbalanceMode { EVEN, ZIPF, DOMINANT }
    public enum OutageMode { SCATTERED, COHORT }        // <-- Phase 2 adds TRACE here (see §2.3)
    public String name = "base";  public int numEdges = 6;
    public double simDuration = 600.0;  public double decisionInterval = 0.1;
    public double centerCapacity = 1200.0;  public double loadFactor = 0.7;   // rho
    public ImbalanceMode imbalance = EVEN;  zipfAlpha = 1.0;  dominantShare = 0.6;
    public OutageMode outageMode = SCATTERED;
    public double dropRatePerEdge = 0.01;  downMean = 20.0;  downCV = 0.8;
    public double outageRateSpread = 0.5;  outageDownSpread = 0.3;
    public double cohortPeriod = 120.0;  cohortFraction = 0.5;  cohortCV = 0.15;
    public SpellDistribution upSpellDist = EXPONENTIAL;  upCV = 1.0;
    public SpellDistribution downSpellDist = LOGNORMAL;
    public boolean cohortStormsOnly = true;  cohortScatterDelay = 90.0;
    public double rateLimitFactor = 0.5;        // R = 0.5*C  -> 60 tok/tick
    public double backfillQuotaFactor = 0.05;   // q = 0.05*C -> 6 tok/tick
    // transport plumbing: tupleNwLength=1000, tupleCpuLength=10, uplink/downlinkBandwidth=5_000_000,
    // edgeUplinkLatency=0.01, sensorLatency=0.005, edgeMips=20_000, centerMips=120_000,
    // edgeRamMb=20_000, centerRamMb=40_000, power fields...
    public long seed = 42;  public boolean writeUnitsCsv = false;

    public double totalNewRate();                 // loadFactor * centerCapacity
    public double rateOfEdge(int i);              // lambda_i per imbalance mode
    public int centerTokensPerTick();             // (int) max(1, round(C * decisionInterval)) = 120
    public double dropRateOfEdge(int i);          // linear spread around fleet mean
    public double downMeanOfEdge(int i);          // opposite-orientation linear spread
    public int rateLimitTokensPerTick();          // round(C*dt*rateLimitFactor) = 60
    public int backfillQuotaTokensPerTick();      // round(C*dt*backfillQuotaFactor) = 6
    public SimParams copy();                      // via private shallow(p): EVERY field must be copied (ADD_POLICY.md §4.3)
    // Anything added to SimParams in Phase 2 MUST be added to shallow() or copy() silently drops it.
}
```

**The four standard policies** (all stateless across ticks except RR's cursor; keys verified in source):

| Key | Class | Semantics (verified) |
|---|---|---|
| `fifo` | `FifoPolicy` | `drainOldestGlobal(edges, sink, tokens, Queue.BOTH)` — strict global generation order, full budget |
| `rr` | `RoundRobinPolicy` | Even split in turn over connected non-empty edges (`share=max(1,remaining/active)`), unused share redistributed in later passes, per-edge `drainEdgeMerged`; rotating `cursor` persists across ticks, resets per run (new instance per `BackfillSim.run` via `byKey`) |
| `ratelimit` | `RateLimitPolicy` | Reserve `min(rateLimitTokensPerTick(), tokens)` for BACK (oldest-first), remainder to NEW. Work-conserving: unused backfill reservation flows to new data |
| `newfirst` | `NewFirstPolicy` | Reserve `min(backfillQuotaTokensPerTick(), tokens)` for BACK, remainder to NEW. ⚠️ Leftover after NEW exhausts is **left idle** — it does NOT spill back to extra backfill beyond quota |

⚠️ Subtlety for the AI/meta-policy design: `ratelimit` and `newfirst` grant their small BACK quota **first** in code (reservation semantics), despite the "new-first" name — the reservation is what keeps the quota guaranteed under fresh-data flood. A meta-scheduler that switches among these four inherits exactly this behaviour.

**Registration mechanics (verified):** `SchedulingPolicy.standardPolicies()` is the single registry. `byKey()` scans it; `SelfTest.POLICIES` is derived from it (`standardPolicies().stream().map(key)`), so a new policy is auto-included in Part A contract fuzzing (with generic checks only — the exact-rule switch in `verifyPolicyOnState` has a `default -> {}` branch for unknown keys, and A1's expected-split map simply skips unknown keys). `ExperimentRunner` derives its policy list from `standardPolicies()` too. `RunMain` resolves via `byKey(arg0)`. Therefore Phase 2 integration = one new class + one `list.add(...)` + fix the hard-coded "valid:" string. `build.ps1` auto-discovers every `.java` under `sim/src` (no file list to edit).

### 2.2 Causality & state-observability audit (CRITICAL — no leakage)

**What a policy can see today (complete list):**

Per edge, via `EdgeQueueView`: `edgeIndex`, `connected`, `newCount` (|Qn|), `backCount` (|Qb|), `newHeadGenTime`, `backHeadGenTime` (both nullable). Tick-level: `now` (double arg), `tokens` (=120 at defaults). Via `SimParams params` (same object handed to every policy): **everything in §2.1**, including `loadFactor` (ρ), `rateOfEdge(i)`, `dropRateOfEdge(i)`, `downMeanOfEdge(i)`, `seed`, `centerCapacity`, `decisionInterval`, knobs.

**Derivable without new telemetry (do not mistake these for missing):**

- Oldest-unit age per queue: `now - newHeadGenTime()` / `now - backHeadGenTime()` — already causal and already available. The brief's "oldest Qn/Qb age" is NOT missing.
- Total backlog per edge / fleet, connected-edge count, empty/full indicators.

**Strictly causal telemetry that is MISSING from `EdgeQueueView` (Phase 2 must add):**

| # | Signal | Why the AI needs it | Currently obtainable? |
|---|---|---|---|
| M1 | **In-flight count** per edge (granted, popped from queues, not yet transmitted — `EdgeServerDevice.inFlight`) | Granted units vanish from `newCount/backCount` instantly but may sit in-flight on a busy north pipe or be **returned** to queues on link-down. An RL agent observing only Qn/Qb cannot distinguish "drained" from "stuck in pipeline". Twin parity also needs it (§2.4) | ❌ No |
| M2 | **Time since last link change** / current spell age (`now - lastUpTime` if up, `now - lastDownTime` if down) | Distinguishes "just reconnected with backlog" (storm burst) from "up for ages"; key regime signal | ❌ No (only instantaneous `connected()`) |
| M3 | **Last completed down-spell duration** and **time since last reconnect** | Predicts near-term re-outage risk from history (causal); core non-stationarity feature | ❌ No |
| M4 | **Recent observed arrivals per edge/queue over last W ticks** (e.g. generatedNew/Back increments in W ∈ {10, 50, 100} ticks = 1 s/5 s/10 s) | Online load estimate λ̂ᵢ(t) — the only legitimate substitute for ground-truth ρ | ❌ No (policy could accumulate its own history across ticks since the same policy instance lives for the whole run — RR's cursor proves instances are stateful — but a *stateless* RL actor called per tick cannot; and SelfTest Part A calls `allocate` on fresh copies, so history-in-policy would silently break Part A semantics. History must live in the view/snapshot layer) |
| M5 | **Recent granted tokens per edge/queue** (own past actions, windowed) | Lets the actor credit-assign ("I already favour edge 3") without hidden state | ❌ No (policy could self-track, same objection as M4) |
| M6 | **Cumulative generated counters** per edge/queue (monotone) | Denominator for windowed rates (M4) and for fairness features; also lets twin cross-check conservation | ❌ No |
| M7 | Mean age / age of k-th unit (only head gen-time is exposed) | Head age alone is a poor congestion signal when queues are deep | ❌ No (would need queue scan; optional/deferrable) |

**Clean exposure design (DESIGN PROPOSAL — Phase 2, backward-compatible):**

1. Add **default methods** to `EdgeQueueView` (Java interface defaults ⇒ existing implementations — `SchedulerEntity`'s anonymous views and `SelfTest.FakeEdge` — compile unchanged; the four baseline policies ignore them entirely, so B1–B6 are untouched):
   ```java
   default int    inFlightCount()        { return 0; }        // M1
   default double linkUpSince()          { return Double.NaN; } // M2 (last transition to UP; NaN if never/unknown — see note)
   default double linkDownSince()        { return Double.NaN; } // M2
   default double lastDownDuration()     { return 0.0; }      // M3 (most recent completed DOWN spell, 0 if none)
   default double recentArrivalsNew(int windowTicks) { return 0; }  // M4
   default double recentArrivalsBack(int windowTicks) { return 0; } // M4
   default double recentGrantedNew(int windowTicks)  { return 0; }  // M5
   default double recentGrantedBack(int windowTicks) { return 0; } // M5
   default long   totalGeneratedNew()    { return newCount(); }    // M6 (degraded default; overridden in prod)
   default long   totalGeneratedBack()   { return backCount(); }   // M6
   ```
   Sentinel choice (NaN vs 0) is an OPEN DECISION (D5): NaN is honest for "never happened" but awkward for NN input normalisation; 0 is NN-friendly. Recommendation: return 0-fill plus a `hasLinkHistory` boolean, OR clamp ages at `simDuration`. Decide once, apply identically in Java and Python twin.
2. **Where the history lives:** `EdgeServerDevice` already observes every generation (`sendUp` → `UnitRegistry.onGenerated`), every link transition (`setLinkState`), and holds `inFlight`. Add cheap counters there (cumulative genNew/genBack, lastUp/lastDown times, lastDownDuration, inFlight size already exists as a field!). `SchedulerEntity.buildViews()` — the single snapshot point — maintains per-edge ring buffers of (generated, granted) increments sampled per tick and fills M4/M5 window sums. This keeps `EdgeQueueView` a pure snapshot interface and keeps policies pure decision-makers (the project's stated architectural principle).
3. **SelfTest impact:** Part A `FakeEdge` inherits the defaults (all-zero telemetry) — the generic contract checks still pass; the AI policy must behave sanely (never over-grant etc.) under zero-telemetry, which is itself a useful robustness test. Phase 2 should extend `FakeEdge` with settable telemetry fields + one A-test where the AI's action provably depends on advanced telemetry (anti-"dead sensor" check). Parts B1–B6: unaffected, because the four baselines do not read the new methods; B1 equal-inputs is preserved as long as telemetry is a deterministic function of the (already identical) event streams.
4. **Determinism:** ring buffers are pure functions of tick history — no RNG. Part C byte-identical replay preserved.

**MUST NOT be exposed to the AI policy (leakage blacklist — enforce in Phase 2 code review + a SelfTest/grep gate):**

- Future arrivals / future inter-arrival draws; the trace file itself or any forward window of it.
- Future outage schedule: next drop/reconnect times, `OutageController` RNG state or pending `OutageMove` queue, spell distributions' future draws.
- Ground-truth hidden load `ρ = loadFactor` **as an observation feature**, and its derivatives `rateOfEdge(i)`, `dropRateOfEdge(i)`, `downMeanOfEdge(i)` — ⚠️ **today all of these ARE reachable via the `params` argument.** The four baselines use only `rateLimitTokensPerTick()`/`backfillQuotaTokensPerTick()`/`centerTokensPerTick()` (capacity-derived, policy-agnostic constants — legitimate). Phase 2 rule: the AI policy receives a **sanitised observation only** (the new telemetry + queue/link state + `tokens`); if `params` is still passed for API compatibility, the AI class must not read `loadFactor/rateOfEdge/dropRateOfEdge/downMeanOfEdge/seed`, and a Phase 2 test should assert the AI's actions are invariant to changing `seed`/`loadFactor` while holding the observed history fixed (counterfactual leakage test). In trace mode `loadFactor` is meaningless anyway (real λ(t) replaces it) — another reason to ban it.
- `params.seed` (encodes the synthetic streams; in trace mode, must not select the window — window selection is an experiment-harness decision, identical for all policies under CRN).
- `UnitRegistry` internals (live-unit map, future delivery times) — policies never touch it today; keep it sealed.
- North-pipe internal release times / in-transit arrival schedule (beyond the aggregate `inFlightCount` M1, which is a *current-state* count, not a future schedule).

### 2.3 Trace-driven injection points in Java (DESIGN PROPOSAL — Phase 2)

**Current arrival path:** `BackfillTopology.addSensor(p, i, dev, userId)` creates one iFogSim2 `Sensor` per edge with `ExponentialDistribution.seeded(1/rateOfEdge(i), p.seed*1_000_003L + i*131L + 17L)` and `sensorLatency = p.sensorLatency (0.005 s)`. Vendor `Sensor` (verified in `iFogSim2-vendor/.../Sensor.java:116`): first emit scheduled at `getNextValue() + transmissionStartDelay (Config.TRANSMISSION_START_DELAY = 50)`, subsequent emits every `getNextValue()`. Emitted tuple → `sensorLatency` → edge `ingest` module execution → `EdgeServerDevice.sendUp()` interception (§2.4).

**(a) `TraceDrivenTraffic` — recommended hook: a trace-backed `Distribution`, not a new controller.**
New class `TraceArrivalDistribution extends org.fog.utils.distribution.Distribution` (same extension point `ExponentialDistribution` already uses — verified: it extends vendor `Distribution`, `getNextValue()` draws `-mean*log(u)`, type id 42). Feed it per-edge **arrival timestamps** derived from canonical `traffic.csv` (§4.4): for each 0.1 s tick with count c, emit c timestamps deterministically spaced inside the tick (`t_tick + k*dt/c`, k=0..c−1 — a disclosed, deterministic de-batching; the alternative "all at tick start" creates same-instant event pile-ups and ordering hazards). `getNextValue()` returns successive gaps; at trace end return a huge gap (sensor goes quiet — `Sensor` has no stop API; the run's `terminateSimulation` ends everything anyway). `BackfillTopology.addSensor` gains a mode branch: `TRACE` → `new Sensor(..., new TraceArrivalDistribution(edgeTimestamps))`, else the existing Poisson path. **Everything downstream (sensor latency, ingest execution, sendUp classification, queues, metrics) is reused byte-for-byte** — this is the cleanest possible hook and preserves twin parity by construction.
CRN/determinism: trace mode consumes **no RNG at all** for arrivals (timestamps are data). The outage RNG (`seed*8191+101`) and sensor seeds are separate streams, so switching arrival mode cannot perturb outage timelines in synthetic mode, and vice versa. Episode/window selection: the harness (not the policy) picks a window offset per (trace, seed) once; all policies of that episode see the identical window — B1-style equal inputs preserved. Backward compatibility: mode is opt-in via new `SimParams` fields (e.g. `trafficMode`, `traceDatasetId`, `traceWindowStartTick` + `shallow()` copies); default `POISSON` reproduces every existing scenario bit-for-bit.

**(b) `TraceDrivenOutage` — recommended hook: a trace branch inside `OutageController`.**
Today `OutageController.startEntity()` schedules either per-edge `OUTAGE_MOVE(toDown)` (SCATTERED) or recurring `STORM_MOVE` (COHORT); `handleMove` flips `down[]`, sends `LINK_DOWN/LINK_UP` to the device with `CloudSim.getMinTimeBetweenEvents()` delay, and schedules the next move. Add `OutageMode.TRACE`: at `startEntity()`, load canonical `outages.csv` intervals per edge and schedule the DOWN/UP `OUTAGE_MOVE`s directly from interval boundaries (absolute sim times, offset by the episode window start). Reuse the existing `handleMove` transition logic and epoch guard (`epoch` never bumped in TRACE mode ⇒ no stale-move surprises; the "already down/up" invariant check remains as an assertion on trace well-formedness). Validation in the constructor must be mode-aware (TRACE skips spell-distribution validation, mirroring how COHORT-only checks are already gated).
Interaction to avoid: `OutageController`'s constructor RNG `new Random(seed*8191+101)` is still constructed but **never drawn from** in TRACE mode — fine, and it keeps synthetic-mode RNG consumption identical to today. `MAX_MOVES` guard stays.
Edge case: an outage interval that covers the episode start (edge starts DOWN) — `EdgeServerDevice.linkUp` defaults to `true`, so TRACE mode must initialise devices DOWN for initially-out edges (or equivalently schedule a LINK_DOWN at t=ε). Phase 2 must handle this explicitly; it has no analogue in synthetic modes (which always start UP). Same for intervals extending past episode end (edge ends DOWN, `leftBack` counted — already supported, cf. TECHNICAL_SPEC §2.4 note 4).
Backward compatibility: `SCATTERED`/`COHORT` code paths untouched; SelfTest Part B/C synthetic cases unaffected; new trace cases get their own B-style checks (equal trace + window across policies ⇒ B1 analogue).

**What NOT to do:** bypassing `Sensor` with a custom injecting controller (would skip sensor latency + ingest execution and break `t_gen` semantics vs. synthetic mode), or generating arrivals inside `EdgeServerDevice.sendUp` (wrong layer; `sendUp` receives tuples, it does not create them).

### 2.4 iFogSim2 physics audit — exact `EgressUnit` lifecycle (for Python Gym twin parity)

Traced through `BackfillTopology`, `EdgeServerDevice`, `SchedulerEntity`, `OutageController`, `CentralReceiverDevice`, `UnitRegistry`, and vendor `FogDevice`/`Sensor`. **Every mechanic below must be replicated (or consciously approximated with a stated tolerance) by the Phase 2 Python twin.**

1. **Generation.** `Sensor` emits `GEN_DATA` tuples; first emit at `delay₁ + 50 s` (vendor `TRANSMISSION_START_DELAY`), then every inter-arrival draw. Tuple transits `sensorLatency = 0.005 s` to the edge, executes the `ingest` module on the edge device (stock iFogSim2 processing), then `EdgeServerDevice.sendUp(tuple)` fires. ⚠️ **`t_gen := CloudSim.clock()` at `sendUp`**, i.e. *after* sensor latency + ingest execution — not at sensor emit time. Twin must model this fixed offset (and its queueing if ingest serialises — verify in Phase 2 parity tests; at these rates ingest is ~1 ms and never backlogged in practice).
2. **Classification.** At `sendUp`: `isNew := linkUp` (device-local bool at that instant), unit appended FIFO to `Qn` (new) or `Qb` (back). `UnitRegistry.onGenerated` records it in the live map keyed by `cloudletId`; `simDataStart :=` first-ever `genTime`. ⚠️ The device's `linkUp` lags `OutageController`'s state by one DES hop (`LINK_DOWN/UP` sent with `getMinTimeBetweenEvents()` delay): a unit generated in that ε-window is classified by the *stale* state. Twin event-ordering must define tie-breaking at equal timestamps (link-change vs generation vs tick vs arrival) — Phase 2 must pin this order explicitly; near-zero-parity claims depend on it.
3. **Scheduling tick.** `SchedulerEntity.startEntity` fires first `TICK` at `getMinTimeBetweenEvents()`, then self-sends every `decisionInterval = 0.1 s`. Per tick (`doTick`): `now = clock`; `tokens = max(1, round(C·dt)) = 120`; build **live** `EdgeQueueView`s (a `grant()` pops immediately, so subsequent reads in the same tick see updated heads/counts — `drainOldestGlobal`/`drainEdgeMerged` depend on this liveness; a Python twin that snapshots-then-allocates must emulate the same sequential-pop semantics); call `policy.allocate(...)`; the production sink pops units into per-edge lists and counts them; **after** allocate returns, a global guard throws if `granted > tokens` (the sink itself does not enforce the total, and does **not** check `connected` — see step 5); schedule one `EGRESS_GRANT` per granted edge at `+getMinTimeBetweenEvents()` carrying `GrantPayload(edgeIndex, units-in-grant-order)`; finally `UnitRegistry.onTick(...)` snapshot (step 6).
4. **Grant execution at the edge.** `applyGrant`: if `!linkUp` (policy shouldn't have granted — SelfTest's Recorder throws, production **silently returns** units to queue heads in reverse order, preserving FIFO order, busy-flag untouched); else append units to `inFlight` FIFO; if north link not busy, immediately `updateNorthTupleQueue()`.
5. **North pipe (per-edge serialisation).** `transmitUnit`: `networkDelay = fileSize/uplinkBandwidth = 1000/5_000_000 = 0.0002 s`; mark busy; `NetworkUsageMonitor.sendingTuple(uplinkLatency=0.01, fileSize)`; self `UPDATE_NORTH_TUPLE_QUEUE` at `+networkDelay`; parent (`center`) `TUPLE_ARRIVAL` at `+networkDelay + uplinkLatency = +0.0102 s`. Each release event pops **one** `inFlight` unit → per-edge ceiling 1/0.0002 = 5000 u/s (≫ C/N shares, never the binding constraint at defaults — but the *serialisation order* and the busy-flag semantics must be mirrored). Vendor stock path (`FogDevice.sendUpFreeLink`, lines 863–874) is the same shape; the edge override reuses it.
   - ⚠️ **Link-down ghost arrivals:** if the link drops while a unit is mid-transmission (arrival event already scheduled), the `TUPLE_ARRIVAL` to the center **still fires** (~10 ms later) — `setLinkState(false)` cancels nothing. Only still-queued `inFlight` units are returned (`returnGrantedUnits`, popLast+addFirst ⇒ order preserved). Twin must replicate both behaviours.
   - ⚠️ On reconnect with pending `inFlight`, the edge schedules `UPDATE_NORTH_TUPLE_QUEUE` at ε to resume the pipeline.
6. **Delivery & delay accounting.** `CentralReceiverDevice.processTupleArrival`: for `PAYLOAD` tuples, `UnitRegistry.onArrived(cloudletId)` runs **before** stock processing ⇒ `t_deliv := clock` at arrival-event time, `delay = max(0, t_deliv − t_gen)`, delivered counters incremented, `arrivalsTick++`. ⚠️ Center CPU execution (`collector` module) happens *after* instrumentation and is **not** in the delay metric. Twin delivery time = transmit-start + 0.0102 s under per-edge serialisation, full stop.
7. **End-of-run accounting (`UnitRegistry.endRun`, clock = `50 + simDuration + 5 = 655 s` for the 600 s grid):**
   - `leftNew/leftBack` = units remaining in the live map (queued **or in-flight** — anything granted-but-not-arrived counts as "left", including ghost-in-transit). Conservation `delivered + left = generated` holds per class (SelfTest B2).
   - `newDelayMean/backDelayMean` = exact means over **delivered** units (`sum/n`). ⚠️ Survivorship: a policy delivering little backlog can show deceptively low `backDelayMean` (SelfTest javadoc warns explicitly; always read with `delivBack`/rates).
   - `newDelayP50/P95/P99`, `backDelay*` = percentiles of a **12,000-entry reservoir sample** (uniform reservoir sampling, RNG `seed*7919+13`, `sorted[(int)round(q*(len-1))]`). ⚠️ Twin parity for percentiles beyond 12k delivered/class requires replicating the reservoir algorithm *and* its RNG stream, or accepting sampling noise (state the tolerance; means must match exactly, percentiles to reservoir noise).
   - `backlogArea += backlogTot * dt` per tick; `backlogPeak = max(backlogTot)` — both from the **post-allocation snapshot** (`onTick` is called after grants pop units; `inFlight` units are excluded from `backlogTot`). True peak exceeds recorded peak by up to `tokens` (120). Documented in TECHNICAL_SPEC §2.4 note 1 — twin must snapshot at the same point in the tick.
   - `arrivalsTick` (arrivals since previous tick) written to tick CSV then reset — arrivals are counted at *delivery* events between ticks, not at grant time.
   - **Drain timing:** `onLinkChange(up=true)` with `backlogAtChange = |Qn|+|Qb|+|inFlight| > 0` ⇒ `restoresWithBacklog++`, `drainPending=true`, `drainStart=now`. A drain completes at the first `onTick` snapshot with `|Qn|+|Qb| == 0` (**in-flight excluded** — an edge can register "drained" with units still in the pipe). If the edge drops and reconnects again before draining, `drainStart` is **overwritten** — only drains completing from the *latest* restore enter `drains/drainMean/drainMax` (TECHNICAL_SPEC §2.4 note 3). Duration is thus quantised to the 0.1 s tick grid, measured from the LINK_UP event time (not the next tick).
   - `outages` counts LINK_DOWN transitions from `t=0` **including warmup** (0–50 s, pre-data; harmless because backlogs are empty then). `restoresWithBacklog=0` during warmup by construction.
   - `jainBackfill`: over edges with `genBack_i > 0`, `r_i = delivBack_i/genBack_i` (delivered-by-end ratios, zero-delivery edges stay in the sample), `J = (Σr_i)² / (m·Σr_i²)`; `m=0` or `Σr=0` ⇒ `1.0`.

   Summary CSV columns (verified in `UnitRegistry.beginRun`): `policy,scenario,seed,N,rho,C,imbalance,outageMode,dataStart,dataEnd,genNew,genBack,delivNew,delivBack,leftNew,leftBack,newDelayMean,newDelayP50,newDelayP95,newDelayP99,backDelayMean,backDelayP50,backDelayP95,backDelayP99,backlogArea,backlogPeak,outages,restoresWithBacklog,drains,drainMean,drainMax,jainBackfill`. Tick CSV: `t,grantedNew,grantedBack,arrivals,arrivalsRate,backlogNewTot,backlogBackTot,backlogTot,` then per-edge `e{i}_new`, `e{i}_back`, `e{i}_up`.
8. **Warmup/cooldown semantics.** Sensors idle 50 s (vendor constant); `stopAt = 50 + simDuration + 5`; `dataEnd` in the summary = final clock (655 s at defaults), `dataStart` = first `genTime` (≈50.005 s + first inter-arrival). ⚠️ The "+5 s tail" is **live measurement time**, not cooldown-excluded: units generated near `simDuration` can still deliver in the tail, and B3's capacity bound uses `C·(dataEnd−dataStart)+tokens`. Twin must use the identical window definitions or B3-style checks will drift.
9. **Determinism (CRN).** Sensor seeds `seed·1_000_003 + i·131 + 17` (per edge), outage RNG `seed·8191 + 101`, reservoir RNG `seed·7919 + 13` — three independent streams; same `(scenario, seed)` ⇒ identical inputs for every policy (B1), byte-identical replay (Part C, verified passing in §1.4). Trace mode (§2.3) replaces the first two streams with data while keeping the third.
10. **Tick CSV `t` grid:** first tick at ε (≈`getMinTimeBetweenEvents()`; CloudSim initialised with 0.001 granularity — `CloudSim.init(1, calendar, false, 0.001)`), then exact 0.1 s spacing (B6 asserts `|step − dt| < 1e-6`).

**Twin-parity checklist (Phase 2 acceptance):** identical `t_gen` offset (§2.4.1), identical stale-link classification window (§2.4.2), live-view sequential pops (§2.4.3), silent-return-on-down-grant (only matters if AI misbehaves — twin should throw instead and count it as policy failure), per-edge 0.2 ms serialisation + 10.2 ms delivery latency + ghost arrivals (§2.4.5), pre-CPU delivery timestamp (§2.4.6), post-grant snapshot (§2.4.7), reservoir percentiles (§2.4.7), drain overwrite rule (§2.4.7), window definitions (§2.4.8). Parity test: fixed synthetic scenario × 4 baselines, Java vs Gym twin, asserting exact equality of generated/granted/delivered/left counts and means within float tolerance, percentiles within reservoir tolerance.

### 2.5 ONNX vs pure-Java inference — recommendation

**Current dependency management (verified):** there is **no Maven/Gradle and no `sim/lib/`**. `sim/build.ps1` compiles vendor + framework with plain `javac`, classpath = `sim/build/vendor` + every jar under `iFogSim2-vendor/jars/` recursively (`commons-io`, `commons-lang3`, `commons-net`, `easymock`, `geoip2`, `guava-18.0`, `json-simple`, `junit-jupiter`, `opencsv`, `uncommons-maths`, `commons-math3-3.5` — 11 jars, sizes observed in Phase 1). `run.ps1` rebuilds the identical classpath string and pins `-Xmx2g`. Any new runtime jar must either join `iFogSim2-vendor/jars/` (pollutes the "pristine vendor" claim) or require editing both scripts' classpath logic (build + run + demo + ExperimentRunner's inherited classpath).

| Criterion | (a) Pure-Java tiny-MLP on exported JSON weights | (b) ONNX Runtime Java jar |
|---|---|---|
| New dependencies | **Zero** (own matrix code + a minimal JSON reader or a trivial custom weight-file parser; `org.json`/json-simple already on classpath if wanted) | `onnxruntime` Java jar + native libs per-OS (~15–30 MB), version-pinned, added to classpath in ≥2 scripts |
| Fits `build.ps1` auto-discovery | ✅ New `.java` picked up automatically | ⚠️ Jar outside `sim/src` breaks the "drop-in" property |
| Inference cost (MLP ≤ 64–128 hidden, N ≤ 16) | µs–sub-ms per tick; 600 s episode = 6000 ticks ⇒ negligible vs DES event processing | Similar, but session/graph overhead per call is higher; still fine |
| Determinism / debuggability | ✅ Bit-exact, weights inspectable in repo, trivially unit-testable in SelfTest Part A | ⚠️ Native-library dependent; version skew risks |
| Model expressiveness ceiling | Fine for meta-switch / small policy net; painful for recurrent/transformer actors | Handles arbitrary exported graphs |
| Python-side truth | Weights exported from trained PyTorch actor; parity-checked vs Python on fixed vectors | Same export, plus `onnx` package (currently missing) |

**Recommendation: (a) pure-Java inference as the deployment path, with ONNX as an interchange/checkpoint format only.** Train in PyTorch (Gym twin), export weights to a versioned JSON (float32 arrays + architecture metadata + normalisation constants), load with a ~150-line `TinyMlp` helper inside the AI policy class, and gate Phase 2 acceptance on a parity test `|java_out − python_out| < 1e-5` over a fixed vector suite. Rationale: zero dependency risk, works with the existing `build.ps1` unchanged, keeps the vendor tree pristine, and the intended model class (small MLP over ≤ ~10·N causal features, discrete switch over {fifo, rr, ratelimit, newfirst} ± continuous R(t) ablation) is far below the expressiveness threshold where ONNX would pay off. Revisit (b) only if the actor grows recurrent/attention structure — flag as Open Decision D4. (Python `onnxruntime 1.31.0` is already installed, so ONNX-side parity checks in Python are available without new installs; `onnx` exporter package is missing — one pip install if needed.)

### 2.6 `analysis/` scripts (heads read; roles verified)

- `analysis/stats.py` — 20-replication statistics: run = one replication (never per-unit pseudo-replication); paired-by-seed comparisons on log-ratios (paired t primary, Wilcoxon robustness, Holm within family, BH second look), Student-t + BCa CIs, Friedman gate, replication-adequacy (Law & Kelton). Hard-coded `POLICIES/NICE/COLOR/SCENARIOS` lists (4 policies × 10 scenarios) — Phase 2 adds `ai` key + colours here too. `METRICS` already includes headline set {newDelayMean, newDelayP95, backDelayMean, backDelayP95, backlogPeak, drainMean, backDelivered, jainBackfill}.
- `analysis/crossing.py` — imports `stats.py` as a module (`import stats as S`, relies on script-dir on `sys.path`); storm×ρ crossing cells; reuses S.METRICS.
- `analysis/analyze.py` — 5-seed mean tables/figures from `results/runs/`; same hard-coded policy lists.
- `analysis/requirements.txt` — `numpy>=1.24, scipy>=1.11, matplotlib>=3.7` only (pandas/sklearn/torch present on this machine but undeclared — Phase 2 should pin a fresh venv requirements file rather than trusting the global environment).

---

## 3. (Reserved — merged into §4 dataset design)

## 4. Task 3 — Real-world datasets: verified options & canonical trace schema

**Verification method (all checks run 2026-12-10 from this host):** HTTP HEAD on the exact file URL (following redirects), plus HEAD/GET on small listing/API JSON pages (≪10 MB) to discover exact asset URLs and sizes. **No dataset file body was downloaded.** Statuses below are observed, not assumed. Where a canonical source failed from this host, that failure is reported as a finding — not papered over.

### 4.1 Verified-downloadable options (HTTP 200 observed)

#### V1 — Azure Functions Dataset 2019 (real traffic dynamics) ✅ HEAD 200

- **Exact URL (verified):** `https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz`
- **HEAD result (observed):** `200`, `Content-Length: 142968140` (≈136 MB, `application/octet-stream`; final host `release-assets.githubusercontent.com`). Asset discovered via `GET https://api.github.com/repos/Azure/AzurePublicDataset/releases/tags/dataset-functions-2019` (small JSON). No login wall.
- **Content (per upstream README/docs):** Azure Functions invocation traces, July 2019 (~2 weeks): per-function invocations **per minute**, function→application→owner grouping, execution-time distributions, per-app memory distributions. Cite: Shahrad et al., "Serverless in the Wild", ATC 2020 (per repo docs; the 2019 trace release accompanies that characterisation work).
- **Mapping to our model:** edge = function (or application, for N=4..16 groupings); arrival count per minute = generated units. Diurnal + weekly non-stationarity, heavy per-function skew, bursts — exactly the regime the meta-scheduler must adapt to. Minute resolution vs 0.1 s tick: see composition rules in §4.4 (this is the main methodological decision, D1).
- **Size/budget:** 136 MB compressed — fits disk (56 GB free) and RAM if streamed; canonicalisation must aggregate to the chosen N edges and episode windows, never expand to 0.1 s dense arrays for 14 days (≈12.1 M ticks × N — at 2 bytes/count × 16 edges ≈ 390 MB just for counts, feasible but pointless; episode windows + sparse/long format preferred, §4.4).
- **Outages:** none (cloud functions) — must be paired with V2/V3 (Option B/C, §4.2). Licence: repo-level terms (verify LICENSE file in Phase 2 before redistribution of derived traces; derived canonical CSVs are our research artefacts, cite upstream).

#### V2 — Irish 5G production dataset (UCC MISL) (real link behaviour) ✅ HEAD 200

- **Exact URL (verified):** `https://raw.githubusercontent.com/uccmisl/5Gdataset/master/5G-production-dataset.zip`
- **HEAD result (observed):** `200`, `Content-Length: 2177094` (≈2.1 MB, `application/zip`). Repo contents verified via GitHub API (`uccmisl/5Gdataset`: `5G-production-dataset.zip` 2,177,094 B, `LICENSE` GPL-3.0 per repo, README). No login wall.
- **Content (per upstream README/paper):** G-NetTrack Pro client KPIs from a major Irish operator: 1 s samples of UL/DL bitrate, RSRP/RSRQ/SNR/CQI/RSSI, GPS, cell id, network mode; static + car mobility × file-download / Netflix / Amazon-Prime patterns; 83 traces, 3142 min total (paper: Raca et al., MMSys 2020, "Beyond Throughput, The Next Generation: a 5G Dataset with Channel and Context Metrics").
- **Mapping:** each trace = one edge's link-quality time series at 1 s resolution (≈10 ticks/s — maps cleanly). **Outage = sustained zero-throughput intervals.** ⚠️ Definition must be pre-registered (D3): recommended primary rule `UL_bitrate == 0 AND DL_bitrate == 0 for ≥1 s while a download/stream was active` (exclude idle `State=I` samples — idle ≠ outage); sensitivity analyses with `< 1% of trace-median` threshold. Composed per-edge independently (assign distinct real traces to distinct edges — no invented values; the *assignment* is the documented composition rule).
- **Pros:** tiny (2.1 MB), realistic correlated degradation (handover/coverage holes), UL included (our direction is edge→center uplink). **Cons:** single device/operator; traces are sessions (minutes–tens of minutes), not months; zero-throughput runs include genuine coverage loss **and** app-limited pauses — threshold rule matters.

#### V3 — Ghent 4G/LTE bandwidth logs (UGent-IDLab, official) (real link behaviour) ✅ HEAD 200

- **Exact URLs (verified):**
  - Landing page: `https://users.ugent.be/~jvdrhoof/dataset-4g/` — HEAD `200` (13780 B, Apache; note: Python `urllib` failed TLS verification from this host, `curl -k` succeeded — server cert chain issue; browsers/curl fine. Recorded so Phase 2 uses `curl`/browser fetch, not naive urllib).
  - File (verified): `https://users.ugent.be/~jvdrhoof/dataset-4g/logs/logs_all.zip` — HEAD `200`, `Content-Length: 392823` (≈384 KB), `Last-Modified: Mon, 20 Nov 2017`. Directory listing `.../logs/` also `200` (per-transport zips: bicycle 28K, bus 106K, car 71K, foot 77K, train 34K, tram 67K; 40 logs total).
- **Content (per landing page/paper):** 4G throughput logs, Ghent, Dec 2015–Feb 2016; per-~1 s: epoch ms, elapsed ms, GPS, **bytes received since last point**, interval ms. 40 logs, ~5 h total, 166–758 s each; measured range 0–111 Mb/s (van der Hooft et al., IEEE Commun. Lett. 2016, "HTTP/2-Based Adaptive Streaming of HEVC Video over 4G/LTE Networks" — page requests this citation).
- **Mapping:** throughput = bytes/ms per interval → outage intervals where bytes == 0 (connection interrupted) sustained ≥1 interval. 1 s scale maps cleanly to ticks. As a *second, independent* outage source it enables the strongest generalisation test: train on V2 outages → test on V3 outages (unseen outage regime).
- **Pros:** official host, tiny, clean zero-throughput signal, per-transport diversity. **Cons:** short traces (minutes); downlink-measured (bytes *received* by phone) — using it as uplink-outage timing is a modelling assumption to state plainly (link availability process, direction-agnostic); 2015–16 LTE.

#### V4 — Intel Berkeley Research Lab sensor data (unified traffic + gaps) ⚠️ mirror verified, canonical unreachable from this host

- **Canonical source attempted:** `https://db.csail.mit.edu/labdata/labdata.html` — HEAD/GET from this host: **connection refused / could not connect** (curl error 7; urllib `WinError 10061`). ❌ Not verifiable from here on 2026-12-10. Do not cite it as verified.
- **Mirror verified:** `https://raw.githubusercontent.com/linsea423/Intel_Lab_Data/master/data.zip` — HEAD `200`, `Content-Length: 33045295` (≈31.5 MB). ⚠️ Unofficial GitHub mirror (`linsea423/Intel_Lab_Data`): provenance risk — file contents should be checksummed against the paper's described schema (54 Mica2Dot motes, ~31 s sampling, Feb 28–Apr 5 2004, ~2.3 M readings) before any research use; licensing unclear. **Not recommended as a primary source**; listed for completeness because it is the only "same-deployment traffic + dropout gaps" option and the brief asked for it.
- If used: edge = mote; traffic = readings per mote (≈31 s cadence ⇒ extreme time-compression or batch semantics needed, §4.4); outage = gaps in a mote's reading series — but gaps conflate link loss, sensor death, and multi-hop routing loss. Weakest outage semantics of the four. **Verdict: backup only.**

#### V5 — Lumos5G (mmWave throughput) ⚠️ official blocked, mirror verified

- **Official attempted:** `https://networking.umn.edu/lumos5g` — HEAD from this host: **403 Forbidden**. ❌
- **Mirror verified:** `https://raw.githubusercontent.com/LaveshM/lumos5g/main/data/Lumos5G-v1.0.csv` — HEAD `200`, `Content-Length: 8480348` (≈8.1 MB, `text/plain`). Unofficial mirror of the IEEE DataPort release (per-mirror README); CC BY 4.0 claimed by DataPort page in search results — **licence/provenance must be re-verified against DataPort before use** (Phase 2 task, not assumed here).
- **Content:** per-second mmWave 5G downlink throughput + GPS/RSRP/RSRQ/handover, walking (331 km) + driving (132 km) campaigns (Xu et al., IMC 2020, doi:10.1145/3419394.3423629).
- **Verdict:** viable *additional* outage-generalisation source (throughput==0 intervals), same caveats as V3 plus mirror risk. Not needed if V2+V3 are adopted; keep as reserve. (A Zenodo record for Irish 5G, `https://zenodo.org/api/records/3751187`, also returned HEAD 200 (5017 B JSON) during checks — a second canonical pointer to V2; the GitHub zip above is the verified file URL.)

### 4.2 Pairing design (Option A vs B/C) — recommendation

- **Option A (unified same-deployment):** V4 only (Intel). Traffic and "outages" (reading gaps) from the same motes. Conceptually cleanest ("no composition"), empirically weakest: 31 s cadence forces brutal time compression, gap≠link-outage semantics, mirror provenance. **Not recommended as primary.**
- **Option B (recommended primary): V1 traffic × V2 outages.** Real Azure invocation dynamics (minute counts, 2 weeks, massive skew/diurnal) composed with real Irish-5G zero-throughput intervals (1 s). Composition rule (to be documented in `meta.json` and the paper): edges sorted by source id; traffic edge *i* ↔ outage trace *i* (cyclic reuse of the 83 traces if N > 83 — not needed at N≤16); episode windows aligned by tick index after the §4.4 time-mapping. No values are invented; only the *pairing* and *time-scale* are modelling choices, both disclosed and sensitivity-tested.
- **Option C (generalisation axis): V1 traffic × V3 outages** (and/or V2→V3 swap) as the **unseen-outage-regime test**: train meta-scheduler on V2 outages, evaluate frozen on V3 (different country, year, technology, measurement app). Plus Lumos5G (V5) as a third held-out outage source if provenance clears. This gives the paper a credible "unseen regime" claim that synthetic ρ-sweeps cannot.
- Honesty requirement for the paper text: state explicitly that traffic and outage traces come from *different* real deployments composed by a stated rule (Option B/C), or use V4 and state its weaknesses (Option A). Never imply a single-deployment capture that did not happen.

### 4.3 Candidates checked and rejected (with observed reasons)

| Candidate | Observed result | Reason to exclude/defer |
|---|---|---|
| Azure Public Dataset V1/V2 VM traces (GitHub releases `dataset-v1`/`dataset-v2`) | Release assets verified via API: 125–195 files × ~675–858 MB each | ≫ disk/RAM budget (56 GB free); VM-placement traces, wrong semantics. The small V2 side files (deployments 2 MB etc.) are not invocation dynamics |
| Azure Pod Trace 2026 / LLM inference / Copilot traces (newer releases seen in API listing) | Assets 124 MB–1.75 GB each | Out of scope/too large; revisit only if V1 proves unusable |
| Lumos5G official (`networking.umn.edu`) | HTTP 403 from this host | Mirror V5 verified instead; official re-check in Phase 2 |
| Intel Lab canonical (`db.csail.mit.edu`) | Connection refused from this host | Mirror V4 verified; provenance caveat |
| RIPE Atlas / PeMS / MetroPT / CityPulse (brief's candidate families) | Not HEAD-verified in Phase 1 (no exact file URL confirmed) | Do not fabricate URLs. V1+V2+V3 already satisfy "≥3 verified"; these remain Phase 2 candidates only if a concrete file URL is verified then |

### 4.4 Unified Canonical Trace Format + leakage-free splits (DESIGN PROPOSAL)

```
data/traces/<dataset_id>/
    traffic.csv     long/tidy, one row per (tick, edge):
                      tick,edge_id,arrivals,src_ts
                      tick      : int, 0.1 s units from episode-window start (canonical time)
                      edge_id   : int 0..N-1 (deterministic order: sorted by source id; mapping in meta.json)
                      arrivals  : int >= 0, generated units in this tick (sum-preserving, see below)
                      src_ts    : original timestamp (ISO-8601 UTC) — provenance, never an observation feature
    outages.csv     one row per outage interval:
                      edge_id,t_start_tick,t_end_tick   # interval [start, end) in canonical ticks
    meta.json       {dataset_id, pairing, source_urls[], retrieved_utc, license, citation,
                     src_span, src_resolution_s, canonical_dt_s=0.1, time_map:{kind, factor, note},
                     count_map:{kind, scale_factor, note}, capacity:{C, rho_targets[]},
                     edge_map:{edge_id: source_id}, outage_rule:{...threshold...}, splits:{...tick ranges...},
                     sha256:{traffic.csv, outages.csv}, notes[]}
    (raw/ stays OUTSIDE canonical tree; canonicalisation script records raw sha256 in meta.json)
```

**Time-mapping rules (sum-preserving; the anti-fabrication core).** Real resolutions (60 s Azure, 31 s Intel, 1 s Irish/Ghent) vs canonical 0.1 s ticks:

- **T1 (recommended for V1): batch-at-minute-boundary with deterministic intra-minute spread.** All systems (Java trace distribution §2.3a and Gym twin) receive only `traffic.csv`; generator places the c arrivals of a tick deterministically (`t + k·dt/c`). Minute counts are preserved exactly (`Σ arrivals` over each real minute = source count); no Poisson resampling, no interpolation. Consequence to disclose: within-minute burst structure is *assumed uniform-deterministic*, a stated limitation; sensitivity variant T2 must be run.
- **T2 (sensitivity): time compression.** Replay the trace at factor f (e.g. 60×: 1 real minute = 1 sim-second) so minute dynamics become tick dynamics; counts preserved, durations scaled. Report meta-scheduler conclusions under both T1 and T2.
- **1 s sources (V2/V3):** direct: 1 s sample → 10 ticks; zero-throughput samples → outage ticks. No mapping ambiguity.
- **Forbidden:** random thinning/duplication of counts to hit a target ρ *silently*. Global count scaling, if used, is a named `count_map` with factor recorded (see capacity mapping below) and swept.

**Capacity mapping (C = 1200 u/s).** Real mean total rate λ̄ (units/s after time-mapping) will not equal ρ·C for the grid's ρ ∈ {0.4, 0.7, 0.9, 1.1}. Two honest options, pick per experiment and record in `meta.json`: (i) **scale counts** by global `s = ρ·C/λ̄` (per-edge shares and burstiness in relative terms preserved; `s` disclosed; queue dynamics at C=1200 preserved by construction); (ii) **scale capacity** `C' = λ̄/ρ` (raw counts untouched; `tokens = round(C'·0.1)`; departs from the paper's C=1200 headline). Recommendation: (i) for headline C=1200 comparability with the existing synthetic grid, (ii) as a robustness check. ⚠️ Integer rounding after scaling must be deterministic (largest-remainder per window) and sum-audited in the canonicaliser (assert `Σ canonical ≈ s·Σ source` within rounding bounds).

**Episode windows.** Canonical episodes = fixed-length windows (default 600 s = 6000 ticks, matching `simDuration`) cut from the long trace; window ids enumerated in `meta.json` splits. Java loads only the episode's rows (memory: 6000 ticks × N int32 ≈ 384 KB at N=16 — trivially within budget, also windowed in Python with memmap/chunked reads). Full-trace dense materialisation at 0.1 s for 14 days is explicitly **not** done (RAM, §1.2).

**Leakage-free split protocol (both Java and Python read the identical `meta.json` splits):**

1. **Chronological primary split:** first 60% of canonical time = train, next 20% = validation, last 20% = test, with a **purge gap** at each boundary of ≥ max(1 episode, longest outage+recovery horizon observed in train) discarded from all sets (prevents queue-state carryover leakage across the boundary — queues at window start are initialised empty in both simulators, but boundary-adjacent regimes are autocorrelated; purge + gap is the defensible choice).
2. **Cross-node generalisation:** hold out a subset of edges entirely (e.g. edges whose source ids hash into the test fold) — train episodes use only train edges' traces (re-indexed), test episodes use held-out edges at the same N. Tests permutation/generalisation to unseen edge identities (policies must be edge-index-equivariant by construction — a design requirement for the actor architecture).
3. **Unseen-regime test:** train outages = V2 (Irish), test outages = V3 (Ghent) (same V1 traffic family, different window), and vice versa if time permits. Frozen actor, zero fine-tuning.
4. **No shuffling** of ticks/minutes anywhere; windows never overlap across splits; normalisation statistics computed on train only; early stopping on validation only; test touched once per pre-registered configuration.
5. **Synthetic regression suite retained:** existing scenarios (`base`, `N4/N10/N16`, `rho0.4/0.9/1.1`, `imbalance_zipf/dominant`, `storm`, `storm_rho*`) remain the sanity/ablation bed — trace results are reported *alongside*, never replacing, the CRN synthetic comparisons (which is what makes B1–B6 meaningful).

### 4.5 Hardware fit of the recommended plan (12 GB RAM / 6 GB VRAM observed)

- Canonicalisation: streaming read of 136 MB tarball → per-minute counts → episode windows; peak RAM ≪ 2 GB with chunked pandas/`csv` (never load 0.1 s-expanded arrays).
- Gym twin training: vectorised envs (e.g. 8–32 parallel), tiny MLP actor/critic; CPU torch (current install) is sufficient for the meta-switch action space; CUDA optional (D2). SB3 PPO steps are dominated by env stepping (Python queues, N≤16, 6000 ticks/episode) — budget episodes accordingly, consider numba-free plain loops first (measure, then optimise only if profiling demands).
- Java evaluation: unchanged `-Xmx2g` per JVM; jobs ≤ 4 parallel within 12 GB.

---

## 5. Open design decisions requiring operator confirmation before Phase 2

| ID | Decision | Options / recommendation |
|---|---|---|
| **D1** | **V1 time-mapping (Azure minutes → 0.1 s ticks)** | T1 batch+deterministic spread (recommended primary) vs T2 60× compression (sensitivity). Affects every headline number — must be chosen deliberately. Also: function-level (thousands of series, group to N) vs application-level edges |
| **D2** | **Training compute** | (a) CPU-only torch 2.15.0+cpu as-is (works for tiny MLP; simplest, reproducible here); (b) install CUDA torch (needs wheel for Python 3.14 — may require adding Python 3.11/3.12 + venv first; only 3.14 registered today); (c) CPU train + no GPU claim in paper. Recommend (a)/(c) unless training speed proves binding in a Phase 2 smoke test |
| **D3** | **Outage definition from throughput traces** | Primary: `UL==0 ∧ DL==0 ≥1 s (download-active)` for V2; `bytes==0 ≥1 interval` for V3; sensitivity: `<1% median` threshold. Also DL→uplink availability assumption for V3 (§4.1) must be accepted or V3 demoted to appendix |
| **D4** | **Inference path** | Pure-Java JSON-weights MLP (recommended, §2.5) vs ONNX Runtime Java jar. Decide now; it shapes the export pipeline |
| **D5** | **Telemetry sentinel + windows** | New `EdgeQueueView` defaults (§2.2): NaN vs 0-fill for "never happened"; window set W for M4/M5 (propose W ∈ {10, 50, 200} ticks); include M7 (mean age) or defer |
| **D6** | **Action space for the AI** | (i) Discrete meta-switch over {fifo, rr, ratelimit, newfirst} per tick; (ii) + continuous backfill-rate R(t) ∈ [0, C] ablation (generalises ratelimit); (iii) full per-edge/queue allocation (largest, riskiest, hardest to make safe). Brief implies (i)+(ii)-ablation. Confirm (i) primary, (ii) ablation, (iii) out of scope |
| **D7** | **Capacity mapping** | Scale counts to keep C=1200 (recommended headline) vs scale C′ (robustness check) — §4.4 |
| **D8** | **Dataset adoption** | Adopt V1×V2 primary + V3 unseen-regime (recommended); Intel V4 only if provenance + gap semantics accepted despite §4.1 caveats; Lumos V5 pending licence re-verification |
| **D9** | **Reward** | Scalarisation of {newDelay, backDelay, backlogPeak/area, backDelivered, drains, jainBackfill}: weights + constraints (e.g. penalise newDelayP95 beyond threshold). Must be fixed before training; suggest lexicographic guardrail evaluation alongside scalar reward. (Not specified in brief — needs operator sign-off) |
| **D10** | **Baselines beyond the four** | Add Oracle-switch (per-episode best-of-four, upper bound) and a **parameter-swept ratelimit** (best fixed R per regime) as strong non-RL baselines? Recommended yes — reviewers will ask |

## 6. Phase 2 outline (for approval — NOT started)

1. **Gym twin first** (`tools/`/new package, Python): discrete-event-equivalent tick simulator replicating §2.4 checklist; parity harness vs Java on synthetic grid (exact counts/means, reservoir-tolerant percentiles); then trace-driven env reading canonical format.
2. **Canonicalisation** scripts for V1/V2/V3 → `data/traces/<id>/` per §4.4 with `meta.json` (hashes, splits, mappings); canonicaliser unit tests (sum preservation, interval well-formedness).
3. **Java hooks** (§2.3): `TraceArrivalDistribution`, `OutageMode.TRACE`, `SimParams` fields (+`shallow()`), telemetry defaults (§2.2); SelfTest extensions (trace B1-analogue, telemetry-dependence test, leakage counterfactual test); `byKey` valid-string fix.
4. **AI policy**: PyTorch actor (PPO via SB3 or hand-rolled — decide by twin speed), export JSON weights, pure-Java `TinyMlp` inference, parity test; ablations: no-telemetry (queue-only obs), no-history (M4/M5 ablated), discrete vs R(t), per D6.
5. **Evaluation**: synthetic grid (CRN, 20 seeds, existing `stats.py` + `ai` entries) + trace benchmarks (chronological + cross-node + unseen-outage splits, D8 datasets); runtime/overhead reporting (inference µs/tick, training wall-clock, peak RAM).
6. **Paper artefacts**: ONNX checkpoint archived (interchange), JSON weights in repo, canonical traces + `meta.json` as supplementary material with upstream citations/licences.

**STOP — Phase 1 ends here.** No code was changed beyond creating this file. Awaiting operator decisions D1–D10 and Phase 2 go-ahead.