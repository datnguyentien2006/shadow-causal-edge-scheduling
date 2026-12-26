/**
 * Rule-Proactive-Queue residual base plus the Safe Trust-Region contract for ShadowNet-V2.
 *
 * <p>Pure IEEE-754 double arithmetic with zero dependencies. Java single source of truth for the
 * frozen {@code rule_proactive_queue_v1} base policy and the trust-region bounds used by the
 * evaluation loop. Mirrors {@code v2/models/rb_base.py} / {@code v2/models/json_codec.py}.</p>
 *
 * <p>Frozen formula (V2.1+):</p>
 * <pre>
 *   qb_i    = 1200.0 * expm1(clip(x[n][1], -10, 10)) * mask[n]
 *   qb      = sum_n qb_i                       (left-to-right double accumulation)
 *   g10raw  = clip(g[10], -10, 10)
 *   g14raw  = clip(g[14], -10, 10)
 *   bcap    = expm1(clip(g10raw, 0, 1) * log1p(8000.0))
 *   ratio   = (g10raw &gt; 1e-6) ? qb / max(bcap, 1.0) : 0.0
 *   active  = (ratio &gt; 0.35) || (g14raw &gt; 0.001)
 *   rb_base = active ? 0.15 + 0.20 * min(1.0, ratio) : 0.0
 * </pre>
 *
 * <p>Note on float64 rounding: observations are clipped to {@code [-10, 10]} eagerly here because
 * the JSON twin clips the full {@code g} and {@code x_local} tensors at forward entry. The sum
 * order (multiply by 1200.0 before accumulate) matches the batched twin; the single-step twin
 * order differs only by ~1e-13, far inside the 1e-6 parity gate.</p>
 */
public final class RuleProactiveQueue {
    /** Fixed feature-scale constant (log1p(q / C_NOM) inverse), not a capacity claim. */
    public static final double C_NOM_RB = 1200.0;
    public static final double LOG1P_8000 = Math.log1p(8000.0);

    public static final double RATIO_THRESHOLD = 0.35;
    public static final double G14_THRESHOLD = 0.001;
    public static final double RB_LO = 0.15;
    public static final double RB_SLOPE = 0.20;
    public static final double RB_MIN = 0.0;
    public static final double RB_MAX = 0.45;
    public static final double RB_OFFSET = 0.20;

    public static final double OBS_CLIP_LO = -10.0;
    public static final double OBS_CLIP_HI = 10.0;
    public static final double FINITE_G10_EPS = 1e-6;

    public static final double TRUST_LOW_SLOPE = 0.65;
    public static final double TRUST_HIGH_MARGIN = 0.10;
    public static final double TRUST_HIGH_CAP = 0.45;

    public static final double DELTA_RB_EXEC_MIN = -0.20;
    public static final double DELTA_RB_EXEC_MAX = 0.65;
    public static final double NODE_DELTA_MIN = -2.0;
    public static final double NODE_DELTA_MAX = 2.0;

    /** Default base-policy parameters matching checkpoint {@code base_policy} (resid_scale=1.0). */
    public static final PolicyParams DEFAULT_POLICY =
            new PolicyParams(RATIO_THRESHOLD, G14_THRESHOLD, RB_LO, RB_SLOPE, RB_MIN, RB_MAX, 1.0);

    private RuleProactiveQueue() {
    }

    /**
     * Immutable base-policy parameter set read from checkpoint JSON {@code base_policy}.
     */
    public static final class PolicyParams {
        public final double ratioThreshold;
        public final double g14Threshold;
        public final double rbLo;
        public final double rbSlope;
        public final double rbMin;
        public final double rbMax;
        public final double residScale;

        public PolicyParams(double ratioThreshold, double g14Threshold, double rbLo, double rbSlope,
                            double rbMin, double rbMax, double residScale) {
            this.ratioThreshold = requireFinite(ratioThreshold, "ratioThreshold");
            this.g14Threshold = requireFinite(g14Threshold, "g14Threshold");
            this.rbLo = requireFinite(rbLo, "rbLo");
            this.rbSlope = requireFinite(rbSlope, "rbSlope");
            this.rbMin = requireFinite(rbMin, "rbMin");
            this.rbMax = requireFinite(rbMax, "rbMax");
            this.residScale = requireFinite(residScale, "residScale");
        }

        private static double requireFinite(double value, String name) {
            if (!Double.isFinite(value)) {
                throw new IllegalArgumentException("base policy " + name + " must be finite but was " + value);
            }
            return value;
        }
    }

    /**
     * Computes {@code rb_base} for one environment sample with the frozen default policy.
     *
     * @param g    18-dim global observation; only {@code g[10]} and {@code g[14]} are read
     * @param x    {@code N x 10} node observations; only {@code x[n][1]} is read
     * @param mask length-{@code N} node mask; multiplies each node's queue-backlog term
     */
    public static double computeRbBase(double[] g, double[][] x, double[] mask) {
        return computeRbBase(g, x, mask, DEFAULT_POLICY);
    }

    /**
     * Computes {@code rb_base} with explicit checkpoint base-policy parameters.
     */
    public static double computeRbBase(double[] g, double[][] x, double[] mask, PolicyParams policy) {
        if (policy == null) {
            throw new IllegalArgumentException("policy is null");
        }
        if (g == null || g.length < 18) {
            throw new IllegalArgumentException("g must be an array of length 18");
        }
        if (x == null) {
            throw new IllegalArgumentException("x is null");
        }
        if (mask == null || mask.length != x.length) {
            throw new IllegalArgumentException("mask length must equal x length (" + x.length + ")");
        }
        int n = x.length;
        double qb = 0.0;
        for (int i = 0; i < n; i++) {
            double[] row = x[i];
            if (row == null || row.length < 2) {
                throw new IllegalArgumentException("x[" + i + "] must have length >= 2");
            }
            qb += C_NOM_RB * Math.expm1(clip(row[1], OBS_CLIP_LO, OBS_CLIP_HI)) * mask[i];
        }
        double g10raw = clip(g[10], OBS_CLIP_LO, OBS_CLIP_HI);
        double g14raw = clip(g[14], OBS_CLIP_LO, OBS_CLIP_HI);
        double bcap = Math.expm1(clip(g10raw, 0.0, 1.0) * LOG1P_8000);
        double ratio = (g10raw > FINITE_G10_EPS) ? qb / Math.max(bcap, 1.0) : 0.0;
        boolean active = (ratio > policy.ratioThreshold) || (g14raw > policy.g14Threshold);
        return active ? policy.rbLo + policy.rbSlope * Math.min(1.0, ratio) : 0.0;
    }

    /**
     * Safe trust-region bounds for the rate-backfill action.
     *
     * <p>If the buffer capacity is positive ({@code bCap > 0}): {@code low = 0.65 * rbBase} and
     * {@code high = min(0.45, rbBase + 0.10)}. If the buffer is unbounded ({@code bCap <= 0}):
     * {@code low = 0.0, high = 0.45}.</p>
     *
     * @return a new array {@code {low, high}}
     */
    public static double[] safeTrustRegionBounds(double rbBase, double bCap) {
        double low;
        double high;
        if (bCap > 0.0) {
            low = TRUST_LOW_SLOPE * rbBase;
            high = Math.min(TRUST_HIGH_CAP, rbBase + TRUST_HIGH_MARGIN);
        } else {
            low = 0.0;
            high = TRUST_HIGH_CAP;
        }
        return new double[] {low, high};
    }

    /**
     * Applies the safe trust region to a model residual.
     *
     * @param rbBase  rule base action
     * @param deltaRb residual ({@code mu_rb}); not an absolute action
     * @param bCap    buffer capacity from the environment (must be causal simulator state)
     * @return {@code clip(rbBase + deltaRb, low, high)} using {@link #safeTrustRegionBounds}
     */
    public static double applySafeTrustRegion(double rbBase, double deltaRb, double bCap) {
        double[] bounds = safeTrustRegionBounds(rbBase, bCap);
        return clip(rbBase + deltaRb, bounds[0], bounds[1]);
    }

    /**
     * Clamps {@code value} to {@code [lo, hi]} with NaN propagated (NaN input yields NaN).
     */
    public static double clip(double value, double lo, double hi) {
        return value < lo ? lo : (value > hi ? hi : value);
    }
}
