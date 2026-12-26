import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.Map;

/**
 * Zero-dependency pure-Java ShadowNet-V2 inference engine (GRU + context head + RB residual head +
 * shared node MLP) plus the evaluation cadence / safe trust-region step contract.
 *
 * <p>All math is IEEE-754 {@code double} in the forward path; there is no {@code float} cast and
 * no external dependency. Checkpoint JSON is loaded through {@link MiniJsonParser} and every
 * tensor shape and the total actor parameter count (6023) is validated on load.</p>
 *
 * <p>Forward contract (matches {@code v2/models/json_codec.py} float64 twin):</p>
 * <ul>
 *   <li>{@code g} clipped to {@code [-10, 10]}; every {@code x[n][i]} clipped to {@code [-10, 10]};
 *       mask used as-is (not clipped).</li>
 *   <li>GRU gate order {@code [r, z, n]}: fused {@code W_RZ [50][64]} over {@code [g (18) | h_prev (32)]};
 *       {@code r = sigmoid(o[0..31])}, {@code z = sigmoid(o[32..63])};
 *       {@code n = tanh(g . W_in_T + b_in + r * (h_prev . W_hn_T + b_hn))};
 *       {@code h_next = n + z * (h_prev - n)}.</li>
 *   <li>Head: {@code oh = h_next . W_h + b_h} (13 outputs); {@code z_ctx = tanh(oh[0..11])};
 *       {@code mu_rb = resid_scale * tanh(oh[12])}.</li>
 *   <li>Node MLP per node: {@code hidden = tanh(W1x*x + W1z*z_ctx + b1)} (24);
 *       {@code raw = W2*hidden + b2} (2); {@code delta_n = 2*tanh(raw[0])*mask};
 *       {@code delta_b = 2*tanh(raw[1])*mask}.</li>
 *   <li>{@code rb_base} comes from {@link RuleProactiveQueue#computeRbBase}; raw model
 *       {@code delta_rb = clip(rb_base + mu_rb, rb_min, rb_max) - 0.20}.</li>
 * </ul>
 *
 * <p>Instances are stateful (GRU hidden state and held cadence outputs) and not thread-safe.
 * Call {@link #reset()} between independent episodes.</p>
 */
public final class ShadowNetV2Inference {
    public static final int G_DIM = 18;
    public static final int LOCAL_DIM = 10;
    public static final int Z_CTX_DIM = 12;
    public static final int NODE_IN = 22;
    public static final int GRU_H = 32;
    public static final int NODE_H = 24;
    public static final int DELTA_OUT = 2;
    public static final int RB_HEAD_OUT = 13;

    public static final int EXPECTED_ACTOR_PARAM_COUNT = 6023;

    public static final double C_NOM_RB = RuleProactiveQueue.C_NOM_RB;
    public static final double LOG1P_8000 = RuleProactiveQueue.LOG1P_8000;
    public static final double OBS_CLIP_LO = RuleProactiveQueue.OBS_CLIP_LO;
    public static final double OBS_CLIP_HI = RuleProactiveQueue.OBS_CLIP_HI;
    public static final double BASE_RB_OFFSET = RuleProactiveQueue.RB_OFFSET;
    public static final double RB_MODEL_MIN = RuleProactiveQueue.RB_MIN;
    public static final double RB_MODEL_MAX = RuleProactiveQueue.RB_MAX;
    public static final double DELTA_RB_EXEC_MIN = RuleProactiveQueue.DELTA_RB_EXEC_MIN;
    public static final double DELTA_RB_EXEC_MAX = RuleProactiveQueue.DELTA_RB_EXEC_MAX;
    public static final double NODE_DELTA_MIN = RuleProactiveQueue.NODE_DELTA_MIN;
    public static final double NODE_DELTA_MAX = RuleProactiveQueue.NODE_DELTA_MAX;

    private static final int W_RZ_ROWS = G_DIM + GRU_H; // 50
    private static final int W_RZ_COLS = 2 * GRU_H;     // 64

    // ------------------------------------------------------------------
    // Loaded weights / policy
    // ------------------------------------------------------------------

    private final String checkpointSha256;
    private final int actorParamCount;
    private final double residScale;
    private final double rbMin;
    private final double rbMax;

    // Fused GRU weights
    private final double[][] wRz;      // [50][64]
    private final double[] bRz;        // [64]
    private final double[][] wInT;     // [18][32]
    private final double[] bIn;        // [32]
    private final double[][] wHnT;     // [32][32]
    private final double[] bHn;        // [32]

    // Head (head_ctx 12 outputs + head_rb 1 output share h_next)
    private final double[][] wH;       // [32][13]
    private final double[] bH;         // [13]

    // Node MLP
    private final double[][] w1x;      // [10][24]
    private final double[][] w1z;      // [12][24]
    private final double[] b1;         // [24]
    private final double[][] w2;       // [2][24]  (w2[out][hidden])
    private final double[] b2;         // [2]

    // ------------------------------------------------------------------
    // Mutable episode state / preallocated scratch
    // ------------------------------------------------------------------

    private final double[] h = new double[GRU_H];
    private double heldRbOffset;
    private int heldN = -1;
    private double[] heldDeltaN = new double[0];
    private double[] heldDeltaB = new double[0];
    private boolean lastRbDecision;
    private boolean lastNodeDecision;

    private int scratchN = -1;
    private double[] gClip = new double[G_DIM];
    private double[][] xClip = new double[0][];
    private double[] gh = new double[W_RZ_ROWS];
    private double[] o = new double[W_RZ_COLS];
    private double[] s = new double[W_RZ_COLS];
    private double[] pin = new double[GRU_H];
    private double[] phn = new double[GRU_H];
    private double[] hNew = new double[GRU_H];
    private double[] oh = new double[RB_HEAD_OUT];
    private double[] zCtx = new double[Z_CTX_DIM];
    private double[] nodeHidden = new double[NODE_H];
    private double[] deltaNScratch = new double[0];
    private double[] deltaBScratch = new double[0];
    private double[] onesMask = new double[0];

    /**
     * Loads and validates a checkpoint JSON file with non-zero output heads.
     *
     * @param jsonPath path to a {@code shadownet_v2.0} checkpoint JSON
     * @throws Exception if the file cannot be read/parsed or fails validation
     */
    public ShadowNetV2Inference(String jsonPath) throws Exception {
        this(jsonPath, false);
    }

    /**
     * Loads and validates a checkpoint JSON file.
     *
     * <p>When {@code zeroOutputHeads} is true, validation (shapes and the 6023 actor parameter
     * count) runs on the file first and afterwards {@code head_rb.W}, {@code head_rb.b},
     * {@code node_mlp.W2} and {@code node_mlp.b2} are zeroed in memory. This mode exists only for
     * the step-0 zero-head RPQ parity check: {@code mu_rb = 0} and node deltas are exactly zero
     * while the GRU hidden state and {@code rb_base} remain live.</p>
     *
     * @param jsonPath        path to a {@code shadownet_v2.0} checkpoint JSON
     * @param zeroOutputHeads zero the RB head and node output layer after validation
     * @throws Exception if the file cannot be read/parsed or fails validation
     */
    public ShadowNetV2Inference(String jsonPath, boolean zeroOutputHeads) throws Exception {
        if (jsonPath == null) {
            throw new IllegalArgumentException("checkpoint JSON path is null");
        }
        Path path = Path.of(jsonPath);
        byte[] bytes = Files.readAllBytes(path);
        this.checkpointSha256 = sha256Hex(bytes);
        String text = new String(bytes, StandardCharsets.UTF_8);
        Map<String, Object> root = MiniJsonParser.asObject(MiniJsonParser.parse(text));

        validateSchemaAndDims(root);
        RuleProactiveQueue.PolicyParams policy = readBasePolicy(root);
        this.residScale = policy.residScale;
        this.rbMin = policy.rbMin;
        this.rbMax = policy.rbMax;

        Map<String, Object> gru = MiniJsonParser.getObject(root, "gru");
        Map<String, Object> headRb = MiniJsonParser.getObject(root, "head_rb");
        Map<String, Object> headCtx = MiniJsonParser.getObject(root, "head_ctx");
        Map<String, Object> nodeMlp = MiniJsonParser.getObject(root, "node_mlp");

        double[][] wIr = readMatrix(gru, "W_ir", GRU_H, G_DIM, "gru.W_ir");
        double[] bIr = readVector(gru, "b_ir", GRU_H, "gru.b_ir");
        double[][] wHr = readMatrix(gru, "W_hr", GRU_H, GRU_H, "gru.W_hr");
        double[] bHr = readVector(gru, "b_hr", GRU_H, "gru.b_hr");
        double[][] wIz = readMatrix(gru, "W_iz", GRU_H, G_DIM, "gru.W_iz");
        double[] bIz = readVector(gru, "b_iz", GRU_H, "gru.b_iz");
        double[][] wHz = readMatrix(gru, "W_hz", GRU_H, GRU_H, "gru.W_hz");
        double[] bHz = readVector(gru, "b_hz", GRU_H, "gru.b_hz");
        double[][] wIn = readMatrix(gru, "W_in", GRU_H, G_DIM, "gru.W_in");
        double[] bInVec = readVector(gru, "b_in", GRU_H, "gru.b_in");
        double[][] wHn = readMatrix(gru, "W_hn", GRU_H, GRU_H, "gru.W_hn");
        double[] bHnVec = readVector(gru, "b_hn", GRU_H, "gru.b_hn");

        double[][] headRbW = readMatrix(headRb, "W", 1, GRU_H, "head_rb.W");
        double[] headRbB = readVector(headRb, "b", 1, "head_rb.b");
        double[][] headCtxW = readMatrix(headCtx, "W", Z_CTX_DIM, GRU_H, "head_ctx.W");
        double[] headCtxB = readVector(headCtx, "b", Z_CTX_DIM, "head_ctx.b");

        double[][] mlpW1 = readMatrix(nodeMlp, "W1", NODE_H, NODE_IN, "node_mlp.W1");
        double[] mlpB1 = readVector(nodeMlp, "b1", NODE_H, "node_mlp.b1");
        double[][] mlpW2 = readMatrix(nodeMlp, "W2", DELTA_OUT, NODE_H, "node_mlp.W2");
        double[] mlpB2 = readVector(nodeMlp, "b2", DELTA_OUT, "node_mlp.b2");

        long total = 0L;
        total += count(wIr) + count(bIr) + count(wHr) + count(bHr);
        total += count(wIz) + count(bIz) + count(wHz) + count(bHz);
        total += count(wIn) + count(bInVec) + count(wHn) + count(bHnVec);
        total += count(headRbW) + count(headRbB);
        total += count(headCtxW) + count(headCtxB);
        total += count(mlpW1) + count(mlpB1) + count(mlpW2) + count(mlpB2);
        if (total != EXPECTED_ACTOR_PARAM_COUNT) {
            throw new IllegalArgumentException("actor parameter count mismatch: expected "
                    + EXPECTED_ACTOR_PARAM_COUNT + " but checkpoint has " + total);
        }
        this.actorParamCount = (int) total;

        if (zeroOutputHeads) {
            for (double[] row : headRbW) {
                Arrays.fill(row, 0.0);
            }
            Arrays.fill(headRbB, 0.0);
            for (double[] row : mlpW2) {
                Arrays.fill(row, 0.0);
            }
            Arrays.fill(mlpB2, 0.0);
        }

        // Fuse GRU weights exactly as json_codec.py does:
        // W_RZ = vstack([hstack([W_ir.T, W_iz.T]), hstack([W_hr.T, W_hz.T])])
        // b_RZ = concat(b_ir + b_hr, b_iz + b_hz)
        this.wRz = new double[W_RZ_ROWS][W_RZ_COLS];
        this.bRz = new double[W_RZ_COLS];
        for (int k = 0; k < GRU_H; k++) {
            bRz[k] = bIr[k] + bHr[k];
            bRz[GRU_H + k] = bIz[k] + bHz[k];
        }
        for (int j = 0; j < G_DIM; j++) {
            for (int k = 0; k < GRU_H; k++) {
                wRz[j][k] = wIr[k][j];
                wRz[j][GRU_H + k] = wIz[k][j];
            }
        }
        for (int j = 0; j < GRU_H; j++) {
            for (int k = 0; k < GRU_H; k++) {
                wRz[G_DIM + j][k] = wHr[k][j];
                wRz[G_DIM + j][GRU_H + k] = wHz[k][j];
            }
        }
        this.wInT = new double[G_DIM][GRU_H];
        for (int j = 0; j < G_DIM; j++) {
            for (int k = 0; k < GRU_H; k++) {
                wInT[j][k] = wIn[k][j];
            }
        }
        this.bIn = bInVec.clone();
        this.wHnT = new double[GRU_H][GRU_H];
        for (int j = 0; j < GRU_H; j++) {
            for (int k = 0; k < GRU_H; k++) {
                wHnT[j][k] = wHn[k][j];
            }
        }
        this.bHn = bHnVec.clone();

        // Head: head_ctx columns 0..11, head_rb column 12.
        this.wH = new double[GRU_H][RB_HEAD_OUT];
        this.bH = new double[RB_HEAD_OUT];
        for (int j = 0; j < Z_CTX_DIM; j++) {
            bH[j] = headCtxB[j];
        }
        bH[Z_CTX_DIM] = headRbB[0];
        for (int k = 0; k < GRU_H; k++) {
            for (int j = 0; j < Z_CTX_DIM; j++) {
                wH[k][j] = headCtxW[j][k];
            }
            wH[k][Z_CTX_DIM] = headRbW[0][k];
        }

        // Node MLP: W1 input is [x_local (10) | z_ctx (12)]; W2 is [2][24].
        this.w1x = new double[LOCAL_DIM][NODE_H];
        this.w1z = new double[Z_CTX_DIM][NODE_H];
        for (int j = 0; j < NODE_H; j++) {
            for (int i = 0; i < LOCAL_DIM; i++) {
                w1x[i][j] = mlpW1[j][i];
            }
            for (int k = 0; k < Z_CTX_DIM; k++) {
                w1z[k][j] = mlpW1[j][LOCAL_DIM + k];
            }
        }
        this.b1 = mlpB1.clone();
        this.w2 = new double[DELTA_OUT][];
        for (int outIdx = 0; outIdx < DELTA_OUT; outIdx++) {
            this.w2[outIdx] = mlpW2[outIdx].clone();
        }
        this.b2 = mlpB2.clone();

        reset();
    }

    /** Total number of actor parameters validated from the checkpoint (6023). */
    public int getActorParamCount() {
        return actorParamCount;
    }

    /** Lowercase hex SHA-256 of the raw checkpoint file bytes. */
    public String getCheckpointSha256() {
        return checkpointSha256;
    }

    /**
     * Clears episode state: GRU hidden state, held RB offset, held node deltas and cadence flags.
     * Scratch buffers are kept for reuse.
     */
    public void reset() {
        Arrays.fill(h, 0.0);
        heldRbOffset = 0.0;
        if (heldDeltaN.length > 0) {
            Arrays.fill(heldDeltaN, 0.0);
        }
        if (heldDeltaB.length > 0) {
            Arrays.fill(heldDeltaB, 0.0);
        }
        heldN = -1;
        lastRbDecision = false;
        lastNodeDecision = false;
    }

    /**
     * Raw forward result for one macro step (no cadence/trust-region applied).
     */
    public static final class RawOutput {
        public final double muRb;
        public final double rbBase;
        public final double deltaRb;
        public final double[] deltaN;
        public final double[] deltaB;
        public final double[] hNext;

        RawOutput(double muRb, double rbBase, double deltaRb,
                  double[] deltaN, double[] deltaB, double[] hNext) {
            this.muRb = muRb;
            this.rbBase = rbBase;
            this.deltaRb = deltaRb;
            this.deltaN = deltaN;
            this.deltaB = deltaB;
            this.hNext = hNext;
        }
    }

    /**
     * Cadence-applied step result (held RB offset and held node deltas, executed clips).
     */
    public static final class StepResult {
        public final double muRb;
        public final double rbBase;
        /** Raw model-level delta_rb = clip(rbBase + muRb, rb_min, rb_max) - 0.20. */
        public final double deltaRbModel;
        /** Executed RB action under the trust region and cadence hold. */
        public final double rbEff;
        /** Executed RB delta consumed by the environment = clip(rbEff - 0.20, -0.20, 0.65). */
        public final double deltaRbExec;
        public final double[] deltaNRaw;
        public final double[] deltaBRaw;
        public final double[] deltaN;
        public final double[] deltaB;
        public final double[] hNext;
        public final boolean rbDecision;
        public final boolean nodeDecision;

        StepResult(double muRb, double rbBase, double deltaRbModel, double rbEff, double deltaRbExec,
                   double[] deltaNRaw, double[] deltaBRaw, double[] deltaN, double[] deltaB,
                   double[] hNext, boolean rbDecision, boolean nodeDecision) {
            this.muRb = muRb;
            this.rbBase = rbBase;
            this.deltaRbModel = deltaRbModel;
            this.rbEff = rbEff;
            this.deltaRbExec = deltaRbExec;
            this.deltaNRaw = deltaNRaw;
            this.deltaBRaw = deltaBRaw;
            this.deltaN = deltaN;
            this.deltaB = deltaB;
            this.hNext = hNext;
            this.rbDecision = rbDecision;
            this.nodeDecision = nodeDecision;
        }
    }

    /**
     * Raw forward with an all-ones mask over the {@code N} nodes. Updates the internal GRU hidden
     * state to {@code h_next}.
     *
     * @param gObs    18-dim global observation
     * @param nodeObs {@code N x 10} node observations, {@code N >= 1}
     */
    public RawOutput forwardRaw(double[] gObs, double[][] nodeObs) {
        int n = validateInputs(gObs, nodeObs);
        ensureScratch(n);
        return forwardInternal(gObs, nodeObs, null, n);
    }

    /**
     * Raw forward with an explicit node mask (mask values are used as-is, not clipped). Updates
     * the internal GRU hidden state to {@code h_next}.
     *
     * @param gObs    18-dim global observation
     * @param nodeObs {@code N x 10} node observations, {@code N >= 1}
     * @param mask    length-{@code N} node mask (for example 0/1)
     */
    public RawOutput forwardRaw(double[] gObs, double[][] nodeObs, double[] mask) {
        int n = validateInputs(gObs, nodeObs);
        if (mask == null) {
            throw new IllegalArgumentException("mask is null");
        }
        if (mask.length != n) {
            throw new IllegalArgumentException("mask length " + mask.length + " does not match N=" + n);
        }
        ensureScratch(n);
        return forwardInternal(gObs, nodeObs, mask, n);
    }

    /**
     * Runs one macro step with cadence and safe trust-region semantics matching the V2
     * evaluation loop for a single always-alive environment.
     *
     * <ul>
     *   <li>Calls {@link #forwardRaw(double[], double[][])} with an all-ones node mask, updating
     *       the internal GRU state to {@code h_next}.</li>
     *   <li>Bounds: if {@code trustRegionOn} and {@code bCap > 0}: {@code low = 0.65*rbBase},
     *       {@code high = min(0.45, rbBase + 0.10)}; if {@code trustRegionOn} and
     *       {@code bCap <= 0}: {@code low = 0.0, high = 0.45}; if off: {@code low = 0.0,
     *       high = 0.45}.</li>
     *   <li>RB cadence: a decision occurs when {@code tick % mRb == 0}; on a decision
     *       {@code heldRbOffset = clip(rbBase + muRb, low, high) - rbBase}. On every tick
     *       {@code rbEff = clip(rbBase + heldRbOffset, low, high)} is recomputed with the fresh
     *       {@code rbBase} and bounds, and
     *       {@code deltaRbExec = clip(rbEff - 0.20, -0.20, 0.65)}.</li>
     *   <li>Node cadence: a decision occurs when {@code tick % mNode == 0}; on a decision the
     *       held deltas become {@code clip(rawDeltaN, -2, 2)} / {@code clip(rawDeltaB, -2, 2)};
     *       otherwise the previously held arrays persist. Executed deltas are the held arrays
     *       clipped again to {@code [-2, 2]}.</li>
     *   <li>{@code deltaRbModel = clip(rbBase + muRb, 0.0, 0.45) - 0.20} (raw model-level).</li>
     * </ul>
     *
     * @param tick          macro-step index, {@code >= 0}
     * @param gObs          18-dim global observation
     * @param nodeObs       {@code N x 10} node observations, {@code N >= 1}
     * @param rbBase        rule base action for this macro step (usually
     *                      {@link RuleProactiveQueue#computeRbBase})
     * @param bCap          buffer capacity for this macro step
     * @param mRb           RB decision cadence in macro steps, {@code >= 1}
     * @param mNode         node decision cadence in macro steps, {@code >= 1}
     * @param trustRegionOn whether to apply the safe trust region
     */
    public StepResult step(int tick, double[] gObs, double[][] nodeObs, double rbBase, double bCap,
                           int mRb, int mNode, boolean trustRegionOn) {
        if (tick < 0) {
            throw new IllegalArgumentException("tick must be >= 0 but was " + tick);
        }
        if (mRb < 1) {
            throw new IllegalArgumentException("mRb must be >= 1 but was " + mRb);
        }
        if (mNode < 1) {
            throw new IllegalArgumentException("mNode must be >= 1 but was " + mNode);
        }
        RawOutput raw = forwardRaw(gObs, nodeObs);
        int n = nodeObs.length;

        double low;
        double high;
        if (trustRegionOn) {
            double[] bounds = RuleProactiveQueue.safeTrustRegionBounds(rbBase, bCap);
            low = bounds[0];
            high = bounds[1];
        } else {
            low = 0.0;
            high = RuleProactiveQueue.RB_MAX;
        }

        boolean rbDecision = (tick % mRb == 0);
        if (rbDecision) {
            heldRbOffset = RuleProactiveQueue.clip(rbBase + raw.muRb, low, high) - rbBase;
        }
        double rbEff = RuleProactiveQueue.clip(rbBase + heldRbOffset, low, high);
        double deltaRbExec = RuleProactiveQueue.clip(rbEff - BASE_RB_OFFSET,
                DELTA_RB_EXEC_MIN, DELTA_RB_EXEC_MAX);
        double deltaRbModel = RuleProactiveQueue.clip(rbBase + raw.muRb, rbMin, rbMax) - BASE_RB_OFFSET;

        boolean nodeDecision = (tick % mNode == 0);
        ensureHeld(n);
        if (nodeDecision) {
            for (int i = 0; i < n; i++) {
                heldDeltaN[i] = RuleProactiveQueue.clip(raw.deltaN[i], NODE_DELTA_MIN, NODE_DELTA_MAX);
                heldDeltaB[i] = RuleProactiveQueue.clip(raw.deltaB[i], NODE_DELTA_MIN, NODE_DELTA_MAX);
            }
        }
        double[] deltaN = new double[n];
        double[] deltaB = new double[n];
        for (int i = 0; i < n; i++) {
            deltaN[i] = RuleProactiveQueue.clip(heldDeltaN[i], NODE_DELTA_MIN, NODE_DELTA_MAX);
            deltaB[i] = RuleProactiveQueue.clip(heldDeltaB[i], NODE_DELTA_MIN, NODE_DELTA_MAX);
        }
        lastRbDecision = rbDecision;
        lastNodeDecision = nodeDecision;

        return new StepResult(raw.muRb, rbBase, deltaRbModel, rbEff, deltaRbExec,
                raw.deltaN, raw.deltaB, deltaN, deltaB, raw.hNext, rbDecision, nodeDecision);
    }

    /** Last computed RB cadence-decision flag (diagnostic; cleared by {@link #reset()}). */
    public boolean lastRbDecision() {
        return lastRbDecision;
    }

    /** Last computed node cadence-decision flag (diagnostic; cleared by {@link #reset()}). */
    public boolean lastNodeDecision() {
        return lastNodeDecision;
    }

    // ------------------------------------------------------------------
    // Internal forward
    // ------------------------------------------------------------------

    private RawOutput forwardInternal(double[] gObs, double[][] nodeObs, double[] mask, int n) {
        for (int i = 0; i < G_DIM; i++) {
            gClip[i] = RuleProactiveQueue.clip(gObs[i], OBS_CLIP_LO, OBS_CLIP_HI);
        }
        for (int e = 0; e < n; e++) {
            double[] src = nodeObs[e];
            double[] dst = xClip[e];
            for (int i = 0; i < LOCAL_DIM; i++) {
                dst[i] = RuleProactiveQueue.clip(src[i], OBS_CLIP_LO, OBS_CLIP_HI);
            }
        }

        // GRU: gh = [g_clipped (18) | h_prev (32)]
        for (int j = 0; j < G_DIM; j++) {
            gh[j] = gClip[j];
        }
        for (int j = 0; j < GRU_H; j++) {
            gh[G_DIM + j] = h[j];
        }
        for (int k = 0; k < W_RZ_COLS; k++) {
            double acc = bRz[k];
            for (int j = 0; j < W_RZ_ROWS; j++) {
                acc += gh[j] * wRz[j][k];
            }
            o[k] = acc;
        }
        for (int k = 0; k < W_RZ_COLS; k++) {
            s[k] = 1.0 / (1.0 + Math.exp(-o[k]));
        }
        for (int k = 0; k < GRU_H; k++) {
            double acc = bIn[k];
            for (int j = 0; j < G_DIM; j++) {
                acc += gClip[j] * wInT[j][k];
            }
            pin[k] = acc;
        }
        for (int k = 0; k < GRU_H; k++) {
            double acc = bHn[k];
            for (int j = 0; j < GRU_H; j++) {
                acc += h[j] * wHnT[j][k];
            }
            phn[k] = acc;
        }
        for (int k = 0; k < GRU_H; k++) {
            double rGate = s[k];
            double zGate = s[GRU_H + k];
            double cand = Math.tanh(pin[k] + rGate * phn[k]);
            hNew[k] = cand + zGate * (h[k] - cand);
        }

        // Shared head: 12 context outputs + 1 RB residual output
        for (int j = 0; j < RB_HEAD_OUT; j++) {
            double acc = bH[j];
            for (int k = 0; k < GRU_H; k++) {
                acc += hNew[k] * wH[k][j];
            }
            oh[j] = acc;
        }
        for (int j = 0; j < Z_CTX_DIM; j++) {
            zCtx[j] = Math.tanh(oh[j]);
        }
        double muRbLocal = residScale * Math.tanh(oh[Z_CTX_DIM]);

        // Node MLP (shared weights across nodes)
        for (int e = 0; e < n; e++) {
            double m = (mask == null) ? 1.0 : mask[e];
            double[] xRow = xClip[e];
            for (int j = 0; j < NODE_H; j++) {
                double acc = b1[j];
                for (int i = 0; i < LOCAL_DIM; i++) {
                    acc += xRow[i] * w1x[i][j];
                }
                for (int k = 0; k < Z_CTX_DIM; k++) {
                    acc += zCtx[k] * w1z[k][j];
                }
                nodeHidden[j] = Math.tanh(acc);
            }
            double raw0 = b2[0];
            double raw1 = b2[1];
            for (int j = 0; j < NODE_H; j++) {
                double hj = nodeHidden[j];
                raw0 += hj * w2[0][j];
                raw1 += hj * w2[1][j];
            }
            deltaNScratch[e] = 2.0 * Math.tanh(raw0) * m;
            deltaBScratch[e] = 2.0 * Math.tanh(raw1) * m;
        }

        // Commit hidden state and produce freshly owned result arrays
        System.arraycopy(hNew, 0, h, 0, GRU_H);
        double[] deltaNOut = Arrays.copyOf(deltaNScratch, n);
        double[] deltaBOut = Arrays.copyOf(deltaBScratch, n);
        double[] hNextOut = Arrays.copyOf(h, GRU_H);

        double rbBase = RuleProactiveQueue.computeRbBase(gObs, nodeObs, mask == null ? onesMask : mask);
        double deltaRb = RuleProactiveQueue.clip(rbBase + muRbLocal, rbMin, rbMax) - BASE_RB_OFFSET;
        return new RawOutput(muRbLocal, rbBase, deltaRb, deltaNOut, deltaBOut, hNextOut);
    }

    private int validateInputs(double[] gObs, double[][] nodeObs) {
        if (gObs == null || gObs.length != G_DIM) {
            throw new IllegalArgumentException("gObs must be an array of length " + G_DIM);
        }
        if (nodeObs == null || nodeObs.length < 1) {
            throw new IllegalArgumentException("nodeObs must contain at least one node");
        }
        for (int i = 0; i < nodeObs.length; i++) {
            if (nodeObs[i] == null || nodeObs[i].length != LOCAL_DIM) {
                throw new IllegalArgumentException("nodeObs[" + i + "] must have length " + LOCAL_DIM);
            }
        }
        return nodeObs.length;
    }

    private void ensureScratch(int n) {
        if (n == scratchN) {
            return;
        }
        xClip = new double[n][LOCAL_DIM];
        deltaNScratch = new double[n];
        deltaBScratch = new double[n];
        onesMask = new double[n];
        Arrays.fill(onesMask, 1.0);
        scratchN = n;
    }

    private void ensureHeld(int n) {
        if (heldN != n) {
            heldDeltaN = new double[n];
            heldDeltaB = new double[n];
            heldN = n;
        }
    }

    // ------------------------------------------------------------------
    // Checkpoint parsing / validation helpers
    // ------------------------------------------------------------------

    private static void validateSchemaAndDims(Map<String, Object> root) {
        if (root.containsKey("schema_version")) {
            String version = MiniJsonParser.getString(root, "schema_version");
            if (!"shadownet_v2.0".equals(version)) {
                throw new IllegalArgumentException("unsupported checkpoint schema_version: '" + version + "'");
            }
        }
        if (root.containsKey("dims")) {
            Map<String, Object> dims = MiniJsonParser.getObject(root, "dims");
            requireDim(dims, "g_dim", G_DIM);
            requireDim(dims, "local_dim", LOCAL_DIM);
            requireDim(dims, "z_ctx_dim", Z_CTX_DIM);
            requireDim(dims, "node_input_dim", NODE_IN);
            requireDim(dims, "gru_hidden", GRU_H);
            requireDim(dims, "node_hidden", NODE_H);
            requireDim(dims, "delta_out", DELTA_OUT);
        }
    }

    private static void requireDim(Map<String, Object> dims, String key, int expected) {
        int actual = MiniJsonParser.getInt(dims, key);
        if (actual != expected) {
            throw new IllegalArgumentException("checkpoint dims." + key + " expected " + expected
                    + " but got " + actual);
        }
    }

    private static RuleProactiveQueue.PolicyParams readBasePolicy(Map<String, Object> root) {
        Map<String, Object> bp = MiniJsonParser.getObject(root, "base_policy");
        String kind = MiniJsonParser.getString(bp, "kind");
        if (!"rule_proactive_queue_v1".equals(kind)) {
            throw new IllegalArgumentException("unsupported base_policy.kind: '" + kind + "'");
        }
        double ratioThreshold = finiteField(bp, "ratio_threshold", "base_policy");
        double g14Threshold = finiteField(bp, "g14_threshold", "base_policy");
        double rbLo = finiteField(bp, "rb_lo", "base_policy");
        double rbSlope = finiteField(bp, "rb_slope", "base_policy");
        double rbMin = finiteField(bp, "rb_min", "base_policy");
        double rbMax = finiteField(bp, "rb_max", "base_policy");
        double residScale = finiteField(bp, "resid_scale", "base_policy");
        return new RuleProactiveQueue.PolicyParams(ratioThreshold, g14Threshold, rbLo, rbSlope,
                rbMin, rbMax, residScale);
    }

    private static double finiteField(Map<String, Object> map, String key, String context) {
        double value = MiniJsonParser.getDouble(map, key);
        if (!Double.isFinite(value)) {
            throw new IllegalArgumentException(context + "." + key + " must be finite but was " + value);
        }
        return value;
    }

    private static double[] readVector(Map<String, Object> parent, String key, int len, String name) {
        double[] v = MiniJsonParser.getDoubleArray(parent, key);
        if (v.length != len) {
            throw new IllegalArgumentException(name + " expected length " + len + " but got " + v.length);
        }
        checkFinite(v, name);
        return v;
    }

    private static double[][] readMatrix(Map<String, Object> parent, String key, int rows, int cols,
                                         String name) {
        double[][] m = MiniJsonParser.getDoubleArray2D(parent, key);
        if (m.length != rows) {
            throw new IllegalArgumentException(name + " expected " + rows + " rows but got " + m.length);
        }
        for (int r = 0; r < rows; r++) {
            if (m[r].length != cols) {
                throw new IllegalArgumentException(name + "[" + r + "] expected " + cols
                        + " columns but got " + m[r].length);
            }
            checkFinite(m[r], name + "[" + r + "]");
        }
        return m;
    }

    private static void checkFinite(double[] values, String name) {
        for (int i = 0; i < values.length; i++) {
            if (!Double.isFinite(values[i])) {
                throw new IllegalArgumentException(name + " contains a non-finite value at index " + i);
            }
        }
    }

    private static long count(double[] v) {
        return v.length;
    }

    private static long count(double[][] m) {
        long total = 0L;
        for (double[] row : m) {
            total += row.length;
        }
        return total;
    }

    private static String sha256Hex(byte[] bytes) throws NoSuchAlgorithmException {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        byte[] digest = md.digest(bytes);
        StringBuilder sb = new StringBuilder(digest.length * 2);
        for (byte b : digest) {
            sb.append(Character.forDigit((b >>> 4) & 0x0F, 16));
            sb.append(Character.forDigit(b & 0x0F, 16));
        }
        return sb.toString();
    }
}
