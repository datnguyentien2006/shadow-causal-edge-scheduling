import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/**
 * Standalone zero-dependency adapter that maps causal iFogSim2-style edge telemetry onto the
 * ShadowNet-V2 pure-Java inference engine and maps the policy output onto multiplicative
 * per-edge scheduling weights and integer token grants.
 *
 * <p><strong>Drop-in contract.</strong> This file deliberately does not import anything from
 * {@code sim/} so it compiles with the stock JDK only. It mirrors the {@code SchedulingPolicy}
 * seam ({@code allocate(now, tokens, edges, sink, params)}) and the
 * {@code BackfillSim.run(SimParams, SchedulingPolicy, outDir, runName)} entry point: a thin
 * wrapper in the caller's code converts each {@code EdgeQueueView} to an {@link EdgeTelemetry}
 * record, calls {@link #allocate(double, double, EdgeTelemetry[], double)}, and forwards the
 * resulting {@link AllocationResult#grants} to the allocation sink. No file under {@code sim/}
 * is edited or required to compile this class.</p>
 *
 * <p><strong>Causality / anti-leakage.</strong> The observation builder
 * {@link #mapTelemetryToObs(EdgeTelemetry[], double, int, double[], double[], double[], double[],
 * double[][])} consumes only causal edge telemetry (queue lengths, occupancy, mean queue ages,
 * connectivity, and explicit {@code bCap} / macro tick) plus adapter-owned causal history. It
 * never reads simulator configuration fields or future trace data.</p>
 *
 * <p><strong>Cadence.</strong> The V2 environment advances one macro step every
 * {@code ticksPerMacro} physical ticks (5 by default) while the scheduler seam allocates every
 * tick. {@link #allocate(double, double, EdgeTelemetry[], double)} therefore evaluates the model
 * only on macro boundaries and holds the previous action in between; {@link #allocateMacro}
 * evaluates on every call (useful in tests and offline replays).</p>
 *
 * <p><strong>Fallback.</strong> If constructed with a {@code null}/blank or missing checkpoint
 * path, the adapter does not throw: it falls back to pure Rule-Proactive-Queue behaviour
 * ({@code rbEff = rb_base} computed by {@link RuleProactiveQueue#computeRbBase}, zero node
 * deltas, no trust region) and reports {@link #isFallback()} {@code == true}.</p>
 *
 * <p><strong>Weight mapping.</strong> Per edge {@code i} with held deltas
 * {@code dn = deltaN[i]}, {@code db = deltaB[i]} clipped to {@code [-2, 2]} and
 * {@code f = clip(rbEff, 0, 1)}:</p>
 * <pre>
 *   newMult       = exp(clip(dn, -4, 4))
 *   relative      = exp(clip(db - dn, -4, 4))    // == exp(db) / exp(dn), backfill-over-new
 *   base          = 1 + max(0, newCount) + max(0, backCount)
 *   weight        = base * newMult * ((1 - f) + f * relative)
 *   share         = weight / sum(active weights)  (disconnected edges get 0)
 *   grants[i]     = floor(budget * share[i]) + largest-remainder seats, budget = floor(tokens)
 * </pre>
 * <p>Every weight is positive and finite on active edges and {@code sum(grants) <= tokens}.
 * Instances are stateful and not thread-safe; call {@link #reset()} between episodes.</p>
 */
public final class IFogSim2ShadowNetAdapter {
    public static final String DEFAULT_WEIGHTS_PATH = "v2/checkpoints/v22c_pilot_best.json";
    public static final int DEFAULT_M_RB = 64;
    public static final int DEFAULT_M_NODE = 64;
    public static final int DEFAULT_TICKS_PER_MACRO = 5;
    public static final int DEFAULT_MAX_EDGES = 128;

    private static final int EMA_LEN = 5;
    private static final double EMA_ALPHA = 0.10;
    private static final double EXP_CLIP = 4.0;
    private static final double AGE_NORM_SEC = 300.0;
    private static final double MAX_EDGE_CAPACITY_NORM = 8000.0;

    /**
     * Lightweight causal telemetry record for one edge (mirrors what a scheduler allocation call
     * can observe on an edge queue view at the current tick).
     */
    public static final class EdgeTelemetry {
        public final int edgeIndex;
        public final int newCount;
        public final int backCount;
        public final boolean connected;
        /** Normalized queue occupancy proxy in {@code [0, +inf)} (for example queue depth / capacity). */
        public final double occupancy;
        /** Mean age in seconds of items waiting in the new-work queue. */
        public final double meanAgeNewSec;
        /** Mean age in seconds of items waiting in the backfill queue. */
        public final double meanAgeBackSec;

        public EdgeTelemetry(int edgeIndex, int newCount, int backCount, boolean connected,
                             double occupancy, double meanAgeNewSec, double meanAgeBackSec) {
            this.edgeIndex = edgeIndex;
            this.newCount = Math.max(0, newCount);
            this.backCount = Math.max(0, backCount);
            this.connected = connected;
            this.occupancy = finiteNonNegative(occupancy);
            this.meanAgeNewSec = finiteNonNegative(meanAgeNewSec);
            this.meanAgeBackSec = finiteNonNegative(meanAgeBackSec);
        }

        private static double finiteNonNegative(double value) {
            return Double.isFinite(value) && value > 0.0 ? value : 0.0;
        }
    }

    /** Adapter configuration (defaults: M_rb = 64, M_node = 64, trust region on). */
    public static final class AdapterConfig {
        public String weightsPath = DEFAULT_WEIGHTS_PATH;
        public int mRb = DEFAULT_M_RB;
        public int mNode = DEFAULT_M_NODE;
        public boolean trustRegion = true;
        public int ticksPerMacro = DEFAULT_TICKS_PER_MACRO;
        public int maxEdges = DEFAULT_MAX_EDGES;

        public AdapterConfig withWeightsPath(String path) {
            this.weightsPath = path;
            return this;
        }

        public AdapterConfig withCadence(int rb, int node) {
            this.mRb = rb;
            this.mNode = node;
            return this;
        }

        public AdapterConfig withTrustRegion(boolean enabled) {
            this.trustRegion = enabled;
            return this;
        }

        public AdapterConfig withTicksPerMacro(int ticks) {
            this.ticksPerMacro = ticks;
            return this;
        }

        public AdapterConfig withMaxEdges(int max) {
            this.maxEdges = max;
            return this;
        }
    }

    /** Result of one allocation call: policy action, per-edge weights and integer grants. */
    public static final class AllocationResult {
        public final double now;
        public final long rawTick;
        public final long macroTick;
        public final double rbBase;
        public final double muRb;
        public final double rbEff;
        public final double deltaRbModel;
        public final double deltaRbExec;
        public final double[] deltaN;
        public final double[] deltaB;
        public final double[] weights;
        public final double[] shares;
        public final int[] grants;
        public final int totalGranted;
        public final boolean rbDecision;
        public final boolean nodeDecision;
        public final boolean fallback;
        /** True when this call reused the previous macro action instead of stepping the model. */
        public final boolean held;

        private AllocationResult(double now, long rawTick, long macroTick,
                                 double rbBase, double muRb, double rbEff, double deltaRbModel,
                                 double deltaRbExec, double[] deltaN, double[] deltaB,
                                 double[] weights, double[] shares, int[] grants, int totalGranted,
                                 boolean rbDecision, boolean nodeDecision, boolean fallback,
                                 boolean held) {
            this.now = now;
            this.rawTick = rawTick;
            this.macroTick = macroTick;
            this.rbBase = rbBase;
            this.muRb = muRb;
            this.rbEff = rbEff;
            this.deltaRbModel = deltaRbModel;
            this.deltaRbExec = deltaRbExec;
            this.deltaN = deltaN;
            this.deltaB = deltaB;
            this.weights = weights;
            this.shares = shares;
            this.grants = grants;
            this.totalGranted = totalGranted;
            this.rbDecision = rbDecision;
            this.nodeDecision = nodeDecision;
            this.fallback = fallback;
            this.held = held;
        }
    }

    private final AdapterConfig config;
    private final ShadowNetV2Inference inference;
    private final boolean fallback;

    private final double[] emaState = new double[EMA_LEN];
    private double[] prevNewCounts = new double[0];
    private double[] prevBackCounts = new double[0];
    private long rawTickCounter;
    private long nextMacroTick;
    private long heldMacroTick;

    private boolean haveHeld;
    private int heldN = -1;
    private double heldRbBase;
    private double heldMuRb;
    private double heldRbEff;
    private double heldDeltaRbModel;
    private double heldDeltaRbExec;
    private double[] heldDeltaN = new double[0];
    private double[] heldDeltaB = new double[0];
    private boolean heldRbDecision;
    private boolean heldNodeDecision;

    /** Uses the default checkpoint path; falls back to pure RPQ if that file is missing. */
    public IFogSim2ShadowNetAdapter() {
        this(new AdapterConfig());
    }

    /**
     * Loads weights from {@code weightsPath}; a {@code null}/blank or missing path selects the
     * pure-RPQ fallback without throwing.
     */
    public IFogSim2ShadowNetAdapter(String weightsPath) {
        this(new AdapterConfig().withWeightsPath(weightsPath));
    }

    /** Constructs an adapter from an explicit configuration; a missing weights file selects fallback. */
    public IFogSim2ShadowNetAdapter(AdapterConfig config) {
        if (config == null) {
            throw new IllegalArgumentException("config is null");
        }
        if (config.mRb < 1) {
            throw new IllegalArgumentException("mRb must be >= 1 but was " + config.mRb);
        }
        if (config.mNode < 1) {
            throw new IllegalArgumentException("mNode must be >= 1 but was " + config.mNode);
        }
        if (config.ticksPerMacro < 1) {
            throw new IllegalArgumentException("ticksPerMacro must be >= 1 but was " + config.ticksPerMacro);
        }
        if (config.maxEdges < 1) {
            throw new IllegalArgumentException("maxEdges must be >= 1 but was " + config.maxEdges);
        }
        this.config = config;

        ShadowNetV2Inference loaded = null;
        String path = config.weightsPath;
        if (path != null && !path.trim().isEmpty() && Files.isRegularFile(Path.of(path))) {
            try {
                loaded = new ShadowNetV2Inference(path);
            } catch (Exception e) {
                throw new IllegalStateException("failed to load ShadowNet-V2 weights from '" + path
                        + "': " + e.getMessage(), e);
            }
        }
        this.inference = loaded;
        this.fallback = loaded == null;
        reset();
    }

    /** Explicit pure-RPQ fallback adapter (no weights loaded, never throws on allocation). */
    public static IFogSim2ShadowNetAdapter pureRpqFallback() {
        return new IFogSim2ShadowNetAdapter(new AdapterConfig().withWeightsPath(null));
    }

    /** True when no weights were loaded and the adapter runs the pure RPQ fallback. */
    public boolean isFallback() {
        return fallback;
    }

    /** Configuration in use (mutable object owned by this adapter). */
    public AdapterConfig getConfig() {
        return config;
    }

    /** Checkpoint path used at construction, or {@code null} in fallback. */
    public String getWeightsPath() {
        return fallback ? null : config.weightsPath;
    }

    /** Loaded checkpoint SHA-256 hex, or {@code null} in fallback. */
    public String getCheckpointSha256() {
        return fallback ? null : inference.getCheckpointSha256();
    }

    /** Clears adapter telemetry history, held macro action and (when loaded) model hidden state. */
    public void reset() {
        if (inference != null) {
            inference.reset();
        }
        Arrays.fill(emaState, 0.0);
        prevNewCounts = new double[0];
        prevBackCounts = new double[0];
        rawTickCounter = 0L;
        nextMacroTick = 0L;
        heldMacroTick = 0L;
        haveHeld = false;
        heldN = -1;
        heldRbBase = 0.0;
        heldMuRb = 0.0;
        heldRbEff = 0.0;
        heldDeltaRbModel = 0.0;
        heldDeltaRbExec = 0.0;
        heldDeltaN = new double[0];
        heldDeltaB = new double[0];
        heldRbDecision = false;
        heldNodeDecision = false;
    }

    /**
     * Physical-tick allocation entry point. Evaluates the policy on macro boundaries
     * ({@code rawTick % ticksPerMacro == 0}, first call, or when N changes) and holds the
     * previous macro action on intermediate ticks.
     *
     * @param now    current simulation time (passed through to the result)
     * @param tokens available grant tokens this tick
     * @param edges  causal edge telemetry, one entry per edge
     * @param bCap   current center buffer capacity (causal simulator state)
     */
    public AllocationResult allocate(double now, double tokens, EdgeTelemetry[] edges, double bCap) {
        return doAllocate(now, tokens, edges, bCap, false);
    }

    /**
     * Macro-step allocation entry point: always evaluates the policy for the next macro tick,
     * ignoring the {@code ticksPerMacro} gate.
     */
    public AllocationResult allocateMacro(double now, double tokens, EdgeTelemetry[] edges, double bCap) {
        return doAllocate(now, tokens, edges, bCap, true);
    }

    private AllocationResult doAllocate(double now, double tokens, EdgeTelemetry[] edges, double bCap,
                                        boolean forceMacro) {
        long rawTick = rawTickCounter++;
        if (edges == null || edges.length == 0) {
            return new AllocationResult(now, rawTick, haveHeld ? heldMacroTick : nextMacroTick,
                    0.0, 0.0, 0.0, 0.0, 0.0,
                    new double[0], new double[0], new double[0], new double[0], new int[0], 0,
                    false, false, fallback, false);
        }
        int n = edges.length;
        if (n > config.maxEdges) {
            throw new IllegalArgumentException("edge count " + n + " exceeds maxEdges " + config.maxEdges);
        }
        for (int i = 0; i < n; i++) {
            if (edges[i] == null) {
                throw new IllegalArgumentException("edges[" + i + "] is null");
            }
        }
        boolean macro = forceMacro || (rawTick % config.ticksPerMacro == 0L)
                || !haveHeld || heldN != n;
        if (macro) {
            evaluateMacro(edges, bCap, n);
        }
        return buildAllocation(now, rawTick, tokens, edges, n, !macro);
    }

    private void evaluateMacro(EdgeTelemetry[] edges, double bCap, int n) {
        if (prevNewCounts.length != n) {
            prevNewCounts = new double[n];
            prevBackCounts = new double[n];
        }
        double[] g = new double[ShadowNetV2Inference.G_DIM];
        double[][] x = new double[n][ShadowNetV2Inference.LOCAL_DIM];
        long macroTick = nextMacroTick++;
        int tickArg = (int) Math.min(Integer.MAX_VALUE, macroTick);
        mapTelemetryToObs(edges, bCap, tickArg, prevNewCounts, prevBackCounts, emaState, g, x);

        double[] onesMask = new double[n];
        Arrays.fill(onesMask, 1.0);
        double rbBase = RuleProactiveQueue.computeRbBase(g, x, onesMask);

        if (fallback) {
            heldRbBase = rbBase;
            heldMuRb = 0.0;
            heldRbEff = rbBase;
            heldDeltaRbModel = RuleProactiveQueue.clip(rbBase, RuleProactiveQueue.RB_MIN,
                    RuleProactiveQueue.RB_MAX) - RuleProactiveQueue.RB_OFFSET;
            heldDeltaRbExec = RuleProactiveQueue.clip(heldRbEff - RuleProactiveQueue.RB_OFFSET,
                    RuleProactiveQueue.DELTA_RB_EXEC_MIN, RuleProactiveQueue.DELTA_RB_EXEC_MAX);
            heldDeltaN = new double[n];
            heldDeltaB = new double[n];
            heldRbDecision = false;
            heldNodeDecision = false;
        } else {
            ShadowNetV2Inference.StepResult r = inference.step(tickArg, g, x, rbBase, bCap,
                    config.mRb, config.mNode, config.trustRegion);
            heldRbBase = r.rbBase;
            heldMuRb = r.muRb;
            heldRbEff = r.rbEff;
            heldDeltaRbModel = r.deltaRbModel;
            heldDeltaRbExec = r.deltaRbExec;
            heldDeltaN = Arrays.copyOf(r.deltaN, n);
            heldDeltaB = Arrays.copyOf(r.deltaB, n);
            heldRbDecision = r.rbDecision;
            heldNodeDecision = r.nodeDecision;
        }
        heldMacroTick = macroTick;
        heldN = n;
        haveHeld = true;
        for (int i = 0; i < n; i++) {
            prevNewCounts[i] = edges[i].newCount;
            prevBackCounts[i] = edges[i].backCount;
        }
    }

    private AllocationResult buildAllocation(double now, long rawTick, double tokens,
                                             EdgeTelemetry[] edges, int n, boolean held) {
        double[] weights = new double[n];
        double[] shares = new double[n];
        int[] grants = new int[n];

        double backfillShare = RuleProactiveQueue.clip(heldRbEff, 0.0, 1.0);
        double sumWeights = 0.0;
        for (int i = 0; i < n; i++) {
            EdgeTelemetry e = edges[i];
            if (!e.connected) {
                continue;
            }
            double dn = RuleProactiveQueue.clip(heldDeltaN[i],
                    RuleProactiveQueue.NODE_DELTA_MIN, RuleProactiveQueue.NODE_DELTA_MAX);
            double db = RuleProactiveQueue.clip(heldDeltaB[i],
                    RuleProactiveQueue.NODE_DELTA_MIN, RuleProactiveQueue.NODE_DELTA_MAX);
            double newMult = Math.exp(RuleProactiveQueue.clip(dn, -EXP_CLIP, EXP_CLIP));
            // backfill/new relative multiplier == exp(db) / exp(dn) == exp(db - dn)
            double relative = Math.exp(RuleProactiveQueue.clip(db - dn, -EXP_CLIP, EXP_CLIP));
            double base = 1.0 + e.newCount + e.backCount;
            double w = base * newMult * ((1.0 - backfillShare) + backfillShare * relative);
            if (!(w > 0.0) || !Double.isFinite(w)) {
                w = base;
            }
            weights[i] = w;
            sumWeights += w;
        }
        if (sumWeights > 0.0 && Double.isFinite(sumWeights)) {
            for (int i = 0; i < n; i++) {
                if (edges[i].connected) {
                    shares[i] = weights[i] / sumWeights;
                }
            }
        } else {
            sumWeights = 0.0;
        }

        double safeTokens = (Double.isFinite(tokens) && tokens > 0.0) ? tokens : 0.0;
        long budgetLong = (long) Math.floor(safeTokens);
        int budget = (int) Math.min(budgetLong, (long) Integer.MAX_VALUE);
        if (budget > 0 && sumWeights > 0.0) {
            double[] remainders = new double[n];
            boolean[] eligible = new boolean[n];
            int assigned = 0;
            for (int i = 0; i < n; i++) {
                if (!edges[i].connected) {
                    continue;
                }
                double exact = budget * (weights[i] / sumWeights);
                int baseGrant = (int) Math.floor(exact);
                grants[i] = baseGrant;
                assigned += baseGrant;
                remainders[i] = exact - baseGrant;
                eligible[i] = true;
            }
            int remaining = budget - assigned;
            while (remaining > 0) {
                int best = -1;
                double bestRem = -1.0;
                for (int i = 0; i < n; i++) {
                    if (eligible[i] && remainders[i] > bestRem) {
                        bestRem = remainders[i];
                        best = i;
                    }
                }
                if (best < 0) {
                    break;
                }
                grants[best]++;
                eligible[best] = false;
                remaining--;
            }
        }

        int totalGranted = 0;
        for (int grant : grants) {
            totalGranted += grant;
        }
        return new AllocationResult(now, rawTick, heldMacroTick, heldRbBase, heldMuRb, heldRbEff,
                heldDeltaRbModel, heldDeltaRbExec, Arrays.copyOf(heldDeltaN, n),
                Arrays.copyOf(heldDeltaB, n), weights, shares, grants, totalGranted,
                heldRbDecision, heldNodeDecision, fallback, held);
    }

    /**
     * Maps causal edge telemetry at the current macro tick to the V2 observation vectors
     * ({@code g[18]}, {@code x[N][10]}).
     *
     * <p>Feature ranges follow the documented V2 observer contract (all global features clipped
     * to {@code [-10, 10]}):</p>
     * <ul>
     *   <li>{@code g[0..2]}: mean occupancy, max occupancy, std of occupancy.</li>
     *   <li>{@code g[3..6]}: mean log1p queue-normalized new/backfill lengths and their variances.</li>
     *   <li>{@code g[7..8]}: mean per-edge count growth normalized by {@code C_NOM_RB}.</li>
     *   <li>{@code g[9]}: fraction of silent (empty) edges.</li>
     *   <li>{@code g[10]}: {@code log1p(bCap) / log1p(8000)} if {@code bCap > 0}, else 0 (unbounded).</li>
     *   <li>{@code g[11]}: {@code log(max(1, N)) / log(100)}.</li>
     *   <li>{@code g[12..15]}: EMA state of congestion, normalized queue length, silent fraction,
     *       disconnected fraction.</li>
     *   <li>{@code g[16]}: max mean backfill age among silent edges divided by 300 s.</li>
     *   <li>{@code g[17]}: mean backfill queue age divided by 300 s.</li>
     *   <li>{@code x[n][0..1]}: {@code log1p(newCount/C_NOM)} and {@code log1p(backCount/C_NOM)}
     *       ({@code x[n][1]} feeds {@code rb_base}).</li>
     *   <li>{@code x[n][2]}: occupancy; {@code x[n][3..4]}: per-edge queue log-growth.</li>
     *   <li>{@code x[n][5..6]}: {@code log1p(meanAgeNewSec)/4} and {@code log1p(meanAgeBackSec)/4}.</li>
     *   <li>{@code x[n][7]}: disconnected indicator; {@code x[n][8]}: queue length over
     *       {@code max(1, tick)}; {@code x[n][9]}: cross-sectional occupancy z-score.</li>
     * </ul>
     *
     * @param edges          causal telemetry for N edges (N &gt;= 1)
     * @param bCap           buffer capacity (causal state; 0 or negative means unbounded)
     * @param tick           macro tick index used for time normalization
     * @param prevNewCounts  previous macro tick new-work counts per edge (nullable/short = zeros)
     * @param prevBackCounts previous macro tick backfill counts per edge (nullable/short = zeros)
     * @param emaState       length-&gt;=5 EMA state updated in place (nullable = local zeros)
     * @param gOut           output array of length &gt;= 18
     * @param xOut           output rows {@code xOut[n]} of length &gt;= 10 for n in 0..N-1
     */
    public static void mapTelemetryToObs(EdgeTelemetry[] edges, double bCap, int tick,
                                         double[] prevNewCounts, double[] prevBackCounts,
                                         double[] emaState, double[] gOut, double[][] xOut) {
        if (edges == null || edges.length < 1) {
            throw new IllegalArgumentException("edges must contain at least one edge");
        }
        int n = edges.length;
        if (gOut == null || gOut.length < ShadowNetV2Inference.G_DIM) {
            throw new IllegalArgumentException("gOut must have length >= " + ShadowNetV2Inference.G_DIM);
        }
        if (xOut == null || xOut.length < n) {
            throw new IllegalArgumentException("xOut must have at least " + n + " rows");
        }
        for (int i = 0; i < n; i++) {
            if (edges[i] == null) {
                throw new IllegalArgumentException("edges[" + i + "] is null");
            }
            if (xOut[i] == null || xOut[i].length < ShadowNetV2Inference.LOCAL_DIM) {
                throw new IllegalArgumentException("xOut[" + i + "] must have length >= "
                        + ShadowNetV2Inference.LOCAL_DIM);
            }
        }

        double[] occ = new double[n];
        double[] qn = new double[n];
        double[] qb = new double[n];
        double meanOcc = 0.0;
        double meanQn = 0.0;
        double meanQb = 0.0;
        double maxOcc = 0.0;
        double maxSilentAge = 0.0;
        double meanAgeBack = 0.0;
        int silent = 0;
        int disconnected = 0;
        for (int i = 0; i < n; i++) {
            EdgeTelemetry e = edges[i];
            double qnNorm = Math.log1p(e.newCount / RuleProactiveQueue.C_NOM_RB);
            double qbNorm = Math.log1p(e.backCount / RuleProactiveQueue.C_NOM_RB);
            qn[i] = qnNorm;
            qb[i] = qbNorm;
            occ[i] = e.occupancy;
            meanOcc += e.occupancy;
            meanQn += qnNorm;
            meanQb += qbNorm;
            if (e.occupancy > maxOcc) {
                maxOcc = e.occupancy;
            }
            meanAgeBack += e.meanAgeBackSec;
            if (e.newCount == 0 && e.backCount == 0) {
                silent++;
                if (e.meanAgeBackSec > maxSilentAge) {
                    maxSilentAge = e.meanAgeBackSec;
                }
            }
            if (!e.connected) {
                disconnected++;
            }
        }
        meanOcc /= n;
        meanQn /= n;
        meanQb /= n;
        meanAgeBack /= n;

        double varOcc = 0.0;
        double varQn = 0.0;
        double varQb = 0.0;
        for (int i = 0; i < n; i++) {
            double dOcc = occ[i] - meanOcc;
            double dQn = qn[i] - meanQn;
            double dQb = qb[i] - meanQb;
            varOcc += dOcc * dOcc;
            varQn += dQn * dQn;
            varQb += dQb * dQb;
        }
        varOcc /= n;
        varQn /= n;
        varQb /= n;
        double stdOcc = Math.sqrt(Math.max(0.0, varOcc));

        double growthN = 0.0;
        double growthB = 0.0;
        for (int i = 0; i < n; i++) {
            double prevN = previousCount(prevNewCounts, i);
            double prevB = previousCount(prevBackCounts, i);
            growthN += (edges[i].newCount - prevN) / RuleProactiveQueue.C_NOM_RB;
            growthB += (edges[i].backCount - prevB) / RuleProactiveQueue.C_NOM_RB;
        }
        growthN /= n;
        growthB /= n;

        double fracSilent = (double) silent / n;
        double fracDisconnected = (double) disconnected / n;

        double[] ema = (emaState != null && emaState.length >= EMA_LEN) ? emaState : new double[EMA_LEN];
        double target0 = RuleProactiveQueue.clip(meanOcc, 0.0, 1.0);
        double target1 = meanQn / (1.0 + meanQn);
        double target2 = fracSilent;
        double target3 = fracDisconnected;
        double target4 = RuleProactiveQueue.clip(growthB, 0.0, 1.0);
        ema[0] += EMA_ALPHA * (target0 - ema[0]);
        ema[1] += EMA_ALPHA * (target1 - ema[1]);
        ema[2] += EMA_ALPHA * (target2 - ema[2]);
        ema[3] += EMA_ALPHA * (target3 - ema[3]);
        ema[4] += EMA_ALPHA * (target4 - ema[4]);

        gOut[0] = clipObs(meanOcc);
        gOut[1] = clipObs(maxOcc);
        gOut[2] = clipObs(stdOcc);
        gOut[3] = clipObs(meanQn);
        gOut[4] = clipObs(meanQb);
        gOut[5] = clipObs(varQn);
        gOut[6] = clipObs(varQb);
        gOut[7] = clipObs(growthN);
        gOut[8] = clipObs(growthB);
        gOut[9] = clipObs(fracSilent);
        if (bCap > 0.0 && Double.isFinite(bCap)) {
            gOut[10] = clipObs(Math.log1p(bCap) / Math.log1p(MAX_EDGE_CAPACITY_NORM));
        } else {
            gOut[10] = 0.0;
        }
        gOut[11] = clipObs(Math.log(Math.max(1, n)) / Math.log(100.0));
        gOut[12] = clipObs(ema[0]);
        gOut[13] = clipObs(ema[1]);
        gOut[14] = clipObs(ema[2]);
        gOut[15] = clipObs(ema[3]);
        gOut[16] = clipObs(maxSilentAge / AGE_NORM_SEC);
        gOut[17] = clipObs(meanAgeBack / AGE_NORM_SEC);

        double tickDenom = Math.max(1.0, (double) tick);
        for (int i = 0; i < n; i++) {
            double prevQnNorm = Math.log1p(previousCount(prevNewCounts, i) / RuleProactiveQueue.C_NOM_RB);
            double prevQbNorm = Math.log1p(previousCount(prevBackCounts, i) / RuleProactiveQueue.C_NOM_RB);
            xOut[i][0] = clipObs(qn[i]);
            xOut[i][1] = clipObs(qb[i]);
            xOut[i][2] = clipObs(occ[i]);
            xOut[i][3] = clipObs(qn[i] - prevQnNorm);
            xOut[i][4] = clipObs(qb[i] - prevQbNorm);
            xOut[i][5] = clipObs(Math.log1p(edges[i].meanAgeNewSec) / 4.0);
            xOut[i][6] = clipObs(Math.log1p(edges[i].meanAgeBackSec) / 4.0);
            xOut[i][7] = clipObs(edges[i].connected ? 0.0 : 1.0);
            xOut[i][8] = clipObs(qn[i] / tickDenom);
            xOut[i][9] = clipObs((occ[i] - meanOcc) / (stdOcc + 1e-4));
        }
    }

    private static double previousCount(double[] counts, int index) {
        if (counts == null || index >= counts.length) {
            return 0.0;
        }
        double value = counts[index];
        return (Double.isFinite(value) && value > 0.0) ? value : 0.0;
    }

    private static double clipObs(double value) {
        return RuleProactiveQueue.clip(value, RuleProactiveQueue.OBS_CLIP_LO,
                RuleProactiveQueue.OBS_CLIP_HI);
    }
}
