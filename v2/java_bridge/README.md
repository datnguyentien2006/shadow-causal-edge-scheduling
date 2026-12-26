# V2 Java Bridge — zero-dependency ShadowNet-V2 inference + adapter

Pure-JDK (Java 21) implementation of the V2 ShadowNet actor forward, Rule-Proactive-Queue base,
safe trust-region / cadence step contract, a standalone iFogSim2 adapter reference, and a
Java-vs-Python parity verifier. No external JARs, no Maven/Gradle, no edits to `sim/`.

## Files

| File | Purpose |
| --- | --- |
| `MiniJsonParser.java` | Self-contained RFC 8259 parser (`Map`, `List`, `String`, `Boolean`, `Double`, `null`) with typed accessors. Rejects non-finite numbers. |
| `RuleProactiveQueue.java` | Pure-double `computeRbBase`, `safeTrustRegionBounds`, `applySafeTrustRegion`, `clip`; `PolicyParams` mirrors checkpoint `base_policy`. |
| `ShadowNetV2Inference.java` | Loads `v2/checkpoints/v22c_pilot_best.json`, validates every tensor shape and the 6023 actor parameter count, runs the fused GRU + context/RB head + shared node MLP in `double`, and applies the evaluation cadence / trust region in `step(...)`. |
| `IFogSim2ShadowNetAdapter.java` | Standalone zero-dependency adapter (does not import `sim/`). Maps causal edge telemetry to V2 observations, evaluates the model at `M_rb=64 / M_node=64` with trust region on macro boundaries, and maps `(rbEff, deltaN, deltaB)` to per-edge multiplicative weights and integer grants. Falls back to pure RPQ when weights are absent. |
| `VerifyJavaParity.java` | CLI parity verifier + latency probe; writes a strict JSON receipt and exits `0` iff `overall_pass`. |
| `README.md` | This guide. |

## Toolchain

Use the repo-local JDK 21 only:

```
C:\MMT_261\tools\jdk-21.0.12.1+1\bin\javac.exe   (javac 21.0.12.1)
C:\MMT_261\tools\jdk-21.0.12.1+1\bin\java.exe    (Temurin-21.0.12.1+1-LTS)
```

Compile all bridge sources (exit 0, zero warnings under `-Xlint:all`):

```powershell
& 'C:\MMT_261\tools\jdk-21.0.12.1+1\bin\javac.exe' -Xlint:all -d v2\java_bridge\build v2\java_bridge\*.java
```

`.class` artifacts are written only under `v2/java_bridge/build/` and are ignored by the repo's
`*.class` ignore rule. Equivalently, on a shell that expands globs itself:
`javac -Xlint:all -d v2/java_bridge/build v2/java_bridge/*.java`.

## Parity verification

Fixtures are produced by `v2/tests/verify_java_bridge_parity.py`
(`fixture_version = "v2_java_parity_fixtures_v1"`). Run:

```powershell
& 'C:\MMT_261\tools\jdk-21.0.12.1+1\bin\java.exe' -cp v2\java_bridge\build VerifyJavaParity `
  --weights v2\checkpoints\v22c_pilot_best.json `
  --fixtures <fixtures_v1.json> `
  --out <receipt.json>
```

The verifier:

1. Checks the checkpoint file SHA-256 against fixture `checkpoint_sha256`
   (`55c14de8…` for `v22c_pilot_best.json`) and confirms `actor_param_count == 6023` in both
   Python fixture and Java loader.
2. Replays every scenario's expected steps in order with a fresh
   `ShadowNetV2Inference.reset()`. Each step computes `rbBaseJava` via
   `RuleProactiveQueue.computeRbBase(g, x, mask)` and calls
   `step(t, g, x, rbBaseJava, b_cap, m_rb, m_node, trust_region)`. It compares all ten fields
   (`mu_rb`, `rb_base`, `delta_rb`, `rb_eff`, `delta_rb_exec`, `delta_n_raw`, `delta_b_raw`,
   `delta_n`, `delta_b`, `h_next`) and gates on
   `max(delta_rb, rb_eff, delta_n, delta_b, h_next) < 1e-6` (all values finite). Every Java step
   output is saved under the receipt `outputs` list for independent re-checking.
3. Runs the step-0 zero-head RPQ cases with `new ShadowNetV2Inference(weightsPath, true)` (output
   heads zeroed after shape/parameter validation). Action outputs must match with
   `max_abs_diff_actions == 0.0`; `h_next` is checked separately at `< 1e-6`.
4. Times a deterministic pure-Java latency probe for `N in {6, 32, 64, 100}`: 5000 warmup calls
   then 20000 `System.nanoTime()`-timed calls to `step(tick % 64, ..., 2000.0, 64, 64, true)`,
   reporting `mean_ms`, `p50_ms`, `p95_ms`, `p99_ms` (nearest-rank on sorted per-call samples)
   and `amortized_per64_ms = mean_ms / 64.0`.
5. Writes strict UTF-8 JSON (no `NaN`/`Infinity` tokens; non-finite values would serialize as
   `null` with `pass=false`) with top-level keys `module`, `java_version`, `weights_path`,
   `weights_sha256`, `fixtures_path`, `fixtures_sha256`,
   `actor_param_count_python_fixture`, `actor_param_count_java`, `wall_s`, `scenarios`,
   `step0_zero_head_rpq`, `latency`, `overall_pass`, `exit_ok`. Exit code `0` iff
   `overall_pass`.

Parity gate: pure-Java vs Python float64 reference `< 1e-6` across `N = 6, 32, 64, 100` and 130
sequential macro ticks covering both `M64` and `M1` cadences, including the zero-head step-0
exact-action check.

## Math / contract summary

- **Rule base (`RuleProactiveQueue.computeRbBase`)**: clip `x[n][1]`, `g[10]`, `g[14]` to
  `[-10, 10]`; `qb = sum_n 1200.0 * expm1(clip(x[n][1])) * mask[n]`;
  `bcap = expm1(clip(g[10], 0, 1) * log1p(8000.0))`;
  `ratio = (g[10] > 1e-6) ? qb / max(bcap, 1.0) : 0.0`;
  `active = (ratio > 0.35) || (g[14] > 0.001)`;
  `rb_base = active ? 0.15 + 0.20 * min(1.0, ratio) : 0.0`. Parameters are also read from
  checkpoint `base_policy` (`resid_scale` = 1.0 for V2.2c).
- **GRU**: gate order `[r, z, n]`, fused `W_RZ [50][64]` over `[g | h_prev]`, candidate
  `n = tanh(g·W_in_T + b_in + r * (h_prev·W_hn_T + b_hn))`,
  `h_next = n + z * (h_prev - n)`.
- **Heads**: `oh = h_next·W_h + b_h` (13); `z_ctx = tanh(oh[0..11])`;
  `mu_rb = resid_scale * tanh(oh[12])`.
- **Node MLP**: `hidden = tanh(W1x·x + W1z·z_ctx + b1)` (24); `raw = W2·hidden + b2` (2);
  `delta_n = 2*tanh(raw[0])*mask[n]`, `delta_b = 2*tanh(raw[1])*mask[n]`.
- **Trust region** (`safeTrustRegionBounds(rbBase, bCap)`):
  if `bCap > 0`: `low = 0.65 * rbBase`, `high = min(0.45, rbBase + 0.10)`;
  otherwise `low = 0.0`, `high = 0.45`.
- **Cadence (`step`)**: one always-alive environment.
  - RB decision when `tick % mRb == 0`:
    `heldRbOffset = clip(rbBase + muRb, low, high) - rbBase`.
    Every tick: `rbEff = clip(rbBase + heldRbOffset, low, high)` (fresh `rbBase` and bounds),
    `deltaRbExec = clip(rbEff - 0.20, -0.20, 0.65)`.
  - Node decision when `tick % mNode == 0`: held `deltaN`/`deltaB` are set to
    `clip(raw, -2, 2)`; otherwise the previous held arrays persist. Executed deltas are the held
    arrays clipped again to `[-2, 2]`.
  - Raw model delta: `deltaRbModel = clip(rbBase + muRb, 0.0, 0.45) - 0.20`.
  - `step` calls `forwardRaw` with an all-ones node mask and updates the internal GRU state to
    `h_next`; `reset()` clears `h`, the held RB offset, held node deltas and cadence flags.
- **Anti-leakage**: observations use only causal telemetry (queues, heads, ages, link history,
  windowed arrivals/grants). No simulator configuration used by the policy may be a feature, and
  held-out evaluation splits are never read by this bridge.

## iFogSim2 drop-in usage (no `sim/` edits)

The adapter compiles without `sim/` on the classpath. A caller-side wrapper (outside this
directory) bridges the scheduler seam to the adapter and passes the instance to
`BackfillSim.run(SimParams, SchedulingPolicy, outDir, runName)`; `SchedulingPolicy.standardPolicies()`
stays untouched:

```java
// Caller-side glue; do not add sim/ imports to v2/java_bridge/.
SchedulingPolicy policy = new SchedulingPolicy() {
    private final IFogSim2ShadowNetAdapter adapter =
            new IFogSim2ShadowNetAdapter("v2/checkpoints/v22c_pilot_best.json");

    @Override public String key() { return "v2_shadownet_adapter"; }
    @Override public String displayName() { return "ShadowNet-V2 Java adapter"; }
    @Override public String description() { return "V2 GRU actor + RPQ + safe trust region"; }

    @Override
    public void allocate(double now, double tokens, List<EdgeQueueView> edges,
                         AllocationSink sink, SimParams params) {
        EdgeTelemetry[] telemetry = new EdgeTelemetry[edges.size()];
        for (int i = 0; i < telemetry.length; i++) {
            EdgeQueueView v = edges.get(i);
            double occupancy = (v.newCount() + v.backCount()) / Math.max(1.0, params.centerCapacity);
            telemetry[i] = new EdgeTelemetry(
                    v.edgeIndex(), v.newCount(), v.backCount(), v.connected(),
                    occupancy, v.meanAgeNew(now), v.meanAgeBack(now));
        }
        double bCap = params.centerCapacity; // explicit causal capacity input
        IFogSim2ShadowNetAdapter.AllocationResult r =
                adapter.allocate(now, tokens, telemetry, bCap);
        for (int i = 0; i < telemetry.length; i++) {
            int grant = r.grants[i];
            if (grant > 0) {
                sink.grant(edges.get(i).edgeIndex(), false, grant);
            }
        }
    }
};

double score = BackfillSim.run(params, policy, outDir, runName);
```

Notes:

- `allocate(...)` gates the model to macro boundaries (`ticksPerMacro = 5` by default, matching
  the V2 macro step) and holds the previous action in between; `allocateMacro(...)` evaluates on
  every call for direct replays.
- Per-edge weights use `newMult = exp(clip(deltaN, -4, 4))`,
  `relative = exp(clip(deltaB - deltaN, -4, 4))` (`= exp(deltaB) / exp(deltaN)`),
  `weight = base * newMult * ((1 - rbEff) + rbEff * relative)` with
  `base = 1 + newCount + backCount`, and `share = weight / sum(active weights)`; grants use
  largest remainder and never exceed `floor(tokens)`. Disconnected edges receive zero grants.
- With `null`/blank or missing weights path the adapter reports `isFallback() == true` and runs
  pure RPQ (`rb_base` per macro, zero node deltas, no trust region) without throwing.
- `EdgeTelemetry` is the complete causal input surface; `mapTelemetryToObs` documents the exact
  feature ranges. Any caller-side glue must source those fields from causal queue views only.
