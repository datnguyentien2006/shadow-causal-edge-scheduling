package backfill.policy;

import java.util.List;

/**
 * Sanitized causal observation extractor (Phase 4-Prep v36, 19-feature single frame).
 * Reads ONLY {@link EdgeQueueView} causal telemetry (in IMPERFECT mode the center-shadow
 * views built by SchedulerEntity; in IDEAL mode the live views) plus public constants
 * (current tick tokens, nominal capacity C, tick dt) and an optional scheduler-built
 * {@link DcContext}. Never receives {@code SimParams} (no loadFactor, rateOfEdge, drop
 * rates, seed, or future trace access by construction). Stateless and deterministic, so
 * the Python twin can mirror it bit-for-bit.
 *
 * <p>Layout (19 features, fixed size for every N; every feature clipped to [-10, 10],
 * NaN mapped to 0). C = nominal center capacity (units/s); dt = decision interval (s);
 * w1 = max(1, round(1/dt)) ticks (the "last 10 ticks" at the canonical dt = 0.1 s).
 * OBSERVED-UP edges are {@code observedUp()} edges (IDEAL: actually connected; IMPERFECT:
 * believed-up from a fresh up-report). Queue/age features aggregate ONLY observed-up
 * edges using the data those views expose (live data in IDEAL, shadow report data in
 * IMPERFECT):</p>
 * <ol>
 *   <li>[0] log1p(sumObsQn/C) — observed new-queue total / C, log1p
 *   <li>[1] log1p(sumObsQb/C) — observed back-queue total / C, log1p
 *   <li>[2] cvObsQn — population std/mean of observed newCount (0 if mean == 0 or &lt; 2 observed edges)
 *   <li>[3] cvObsQb — population std/mean of observed backCount (same guards)
 *   <li>[4] log1p(maxObsAgeQn) — max over observed edges of (now - newHeadGenTime); 0 if none
 *   <li>[5] log1p(meanObsAgeQn) — pooled mean age over observed new units
 *       (sum(meanAgeNew_i * newCount_i)/sum(newCount_i) over observed edges with a valid mean)
 *   <li>[6] log1p(maxObsAgeQb) — as [4] for the back queue
 *   <li>[7] log1p(meanObsAgeQb) — as [5] for the back queue
 *   <li>[8] fracDownDetected — fraction of ALL edges with downDetected()
 *   <li>[9] fracReconnected5s — fraction of ALL edges with timeSinceReconnect(now) in [.., 5 s]
 *   <li>[10] meanDownElapsed/60 — mean downElapsedSeconds(now) over downDetected edges / 60
 *       (0 if none)
 *   <li>[11] realizedThroughput1s/C — center deliveries in the last w1 ticks
 *       (DcContext.delivered1s count) per second, divided by C
 *   <li>[12] servedToDemand1s — grants1s / max(1, observedArrivals1s), both 1 s windows
 *       (observedArrivals1s = center-observed generation delta, IDEAL: live generations)
 *   <li>[13] log1p(centerDelayMs) — age of the oldest outstanding grant-ledger entry (ms)
 *   <li>[14] backfillGrantShare1s — backGrants1s / max(grants1s, 1)
 *   <li>[15..18] prevAction one-hot (macro semantics, fallback outcome codes as before)
 * </ol>
 *
 * <p>No effCapRatio / Ceff feature appears anywhere in this frame, and the extractor
 * ignores the DcContext effCapRatio* fields entirely (they are retained on the record
 * for internal scheduler use / legacy construction only). DcContext precedence:
 * explicit argument &gt; view dcContext() &gt; derived-from-views (derived delivered1s
 * and centerDelayMs are 0, since per-edge views carry no delivery history).</p>
 */
public final class CausalTelemetry {

    /** Fixed Phase 4-Prep v36 observation dimension (independent of N). */
    public static final int FEATURE_DIM = 19;

    /** prevAction codes used in {@link DcContext} and features [15..18]: the last MACRO
     *  policy action (discrete policies). Continuous actions are mapped env-side. */
    public static final int PREV_FIFO = 0;
    public static final int PREV_RR = 1;
    public static final int PREV_RATELIMIT = 2;
    public static final int PREV_NEWFIRST = 3;

    /**
     * Center context for one tick, built by SchedulerEntity at tick start (before
     * allocation). The effCapRatio* fields are retained for internal scheduler use and
     * legacy construction only — the v36 extractor ignores them (a context differing
     * only in effCapRatio* yields an identical frame; see SelfTest Part F).
     * arrivals1s/arrivals5s are CENTER-OBSERVED generation windows (live generations in
     * IDEAL, shadow-report generation deltas in IMPERFECT); observedArrivals1s is the
     * same quantity for w1 (kept explicit for feature [12]). grants1s/backGrants1s are
     * center-known grant windows; delivered1s is the center delivery count over w1;
     * centerDelayMs is the grant-ledger oldest-age in ms. prevAction is the last MACRO
     * policy action (0 fifo, 1 rr, 2 ratelimit, 3 newfirst) — SchedulerEntity's built-in
     * value is the documented outcome-based fallback.
     */
    public record DcContext(double effCapRatioNow, double effCapRatio1s, double effCapRatio5s,
                            long arrivals1s, long arrivals5s,
                            long grants1s, long backGrants1s, int prevAction,
                            long observedArrivals1s, long delivered1s, double centerDelayMs) {

        /** Legacy 8-arg construction: observedArrivals1s defaults to arrivals1s, no deliveries. */
        public DcContext(double effCapRatioNow, double effCapRatio1s, double effCapRatio5s,
                         long arrivals1s, long arrivals5s,
                         long grants1s, long backGrants1s, int prevAction) {
            this(effCapRatioNow, effCapRatio1s, effCapRatio5s, arrivals1s, arrivals5s,
                 grants1s, backGrants1s, prevAction, arrivals1s, 0L, 0.0);
        }

        /** Neutral context: full nominal supply, no recent traffic, prevAction = fifo (0). */
        public static DcContext neutral() {
            return new DcContext(1.0, 1.0, 1.0, 0L, 0L, 0L, 0L, PREV_FIFO, 0L, 0L, 0.0);
        }
    }

    private CausalTelemetry() { }

    private static double clip10(double v) {
        return Double.isNaN(v) ? 0.0 : Math.max(-10.0, Math.min(10.0, v));
    }

    /** Non-negative age in seconds: NaN/negative -> 0. No upper clamp in v36. */
    private static double ageNonNeg(double ageSeconds) {
        if (Double.isNaN(ageSeconds)) return 0.0;
        return Math.max(0.0, ageSeconds);
    }

    /** Population coefficient of variation (std/mean); 0 if &lt; 2 values or mean == 0. */
    private static double cvPopulation(double[] xs, int m) {
        if (m < 2) return 0.0;
        double sum = 0.0;
        for (int i = 0; i < m; i++) sum += xs[i];
        double mean = sum / m;
        if (mean == 0.0) return 0.0;
        double sq = 0.0;
        for (int i = 0; i < m; i++) {
            double d = xs[i] - mean;
            sq += d * d;
        }
        return Math.sqrt(sq / m) / mean;
    }

    /**
     * Fallback prevAction code from one tick's granted counts (outcome-based). Used only as
     * the documented default when no explicit macro action is supplied: 0/0 -> PREV_FIFO,
     * new-only -> PREV_RR, back-only -> PREV_RATELIMIT, mixed -> PREV_NEWFIRST.
     */
    public static int fallbackPrevActionOf(long grantedNew, long grantedBack) {
        if (grantedNew <= 0 && grantedBack <= 0) return PREV_FIFO;
        if (grantedBack <= 0) return PREV_RR;
        if (grantedNew <= 0) return PREV_RATELIMIT;
        return PREV_NEWFIRST;
    }

    public static List<String> featureNames() {
        return List.of(
                "log1pSumObsQn_C", "log1pSumObsQb_C", "cvObsQn", "cvObsQb",
                "log1pMaxObsAgeQn", "log1pMeanObsAgeQn", "log1pMaxObsAgeQb", "log1pMeanObsAgeQb",
                "fracDownDetected", "fracReconnected5s", "meanDownElapsed_60",
                "realizedThroughput1s_C", "servedToDemand1s", "log1pCenterDelayMs",
                "backfillGrantShare1s",
                "prevActionFifo", "prevActionRr", "prevActionRatelimit", "prevActionNewfirst");
    }

    /** Legacy-signature shim: the v36 frame is N-independent; {@code nEdges} is ignored. */
    public static List<String> featureNames(int nEdges) {
        return featureNames();
    }

    /** Fixed v36 dimension (19). The {@code nEdges} argument is ignored (legacy shim). */
    public static int featureDim(int nEdges) {
        return FEATURE_DIM;
    }

    public static int featureDim() {
        return FEATURE_DIM;
    }

    /** Convenience overload: DcContext taken from the views (SchedulerEntity) or derived. */
    public static double[] extract(List<EdgeQueueView> edges, double now, double tokens,
                                   double capacityC, double decisionInterval) {
        return extract(edges, now, tokens, capacityC, decisionInterval, null);
    }

    /**
     * Phase 4-Prep v36 19-feature observation (see class javadoc for every formula).
     *
     * @param dc explicit center context, or null to fall back to the views' dcContext()
     *           and then to values derived from the views at call time
     */
    public static double[] extract(List<EdgeQueueView> edges, double now, double tokens,
                                   double capacityC, double decisionInterval, DcContext dc) {
        int n = edges.size();
        double cap = Math.max(1.0, capacityC);
        double dt = decisionInterval > 0 ? decisionInterval : 0.1;
        int w1 = Math.max(1, (int) Math.round(1.0 / dt));

        DcContext ctx = dc;
        if (ctx == null) {
            for (EdgeQueueView v : edges) {
                ctx = v.dcContext();
                if (ctx != null) break;
            }
        }

        double[] obsNew = new double[n];
        double[] obsBack = new double[n];
        int m = 0;                              // observed-up edge count
        double sumObsNew = 0.0, sumObsBack = 0.0;
        double maxAgeNew = 0.0, maxAgeBack = 0.0;
        double pooledNewNum = 0.0, pooledNewDen = 0.0, pooledBackNum = 0.0, pooledBackDen = 0.0;
        int downDetectedCount = 0, reconnected5s = 0;
        double downElapsedSum = 0.0;
        int downElapsedCount = 0;
        long derivedObservedArrivals1s = 0, derivedGrants1s = 0, derivedBackGrants1s = 0;
        long derivedPrevNew = 0, derivedPrevBack = 0;

        for (int i = 0; i < n; i++) {
            EdgeQueueView v = edges.get(i);

            if (v.downDetected()) {
                downDetectedCount++;
                double elapsed = v.downElapsedSeconds(now);
                if (!Double.isNaN(elapsed)) {
                    downElapsedSum += Math.max(0.0, elapsed);
                    downElapsedCount++;
                }
            }
            double sinceRecon = v.timeSinceReconnect(now);
            if (!Double.isNaN(sinceRecon) && sinceRecon <= 5.0) reconnected5s++;

            if (ctx == null) {
                derivedGrants1s += (long) v.recentGrantedNew(w1) + v.recentGrantedBack(w1);
                derivedBackGrants1s += v.recentGrantedBack(w1);
                derivedPrevNew += v.recentGrantedNew(1);
                derivedPrevBack += v.recentGrantedBack(1);
            }

            if (!v.observedUp()) continue;
            int nc = v.newCount();
            int bc = v.backCount();
            obsNew[m] = nc;
            obsBack[m] = bc;
            m++;
            sumObsNew += nc;
            sumObsBack += bc;

            Double headNew = v.newHeadGenTime();
            if (headNew != null) maxAgeNew = Math.max(maxAgeNew, ageNonNeg(now - headNew));
            Double headBack = v.backHeadGenTime();
            if (headBack != null) maxAgeBack = Math.max(maxAgeBack, ageNonNeg(now - headBack));

            double meanN = v.meanAgeNew(now);
            if (!Double.isNaN(meanN) && nc > 0) { pooledNewNum += ageNonNeg(meanN) * nc; pooledNewDen += nc; }
            double meanB = v.meanAgeBack(now);
            if (!Double.isNaN(meanB) && bc > 0) { pooledBackNum += ageNonNeg(meanB) * bc; pooledBackDen += bc; }

            if (ctx == null) {
                derivedObservedArrivals1s += (long) v.recentArrivalsNew(w1) + v.recentArrivalsBack(w1);
            }
        }

        double pooledMeanNew = pooledNewDen > 0 ? pooledNewNum / pooledNewDen : 0.0;
        double pooledMeanBack = pooledBackDen > 0 ? pooledBackNum / pooledBackDen : 0.0;

        // ---- center windows (DcContext or derived-from-views); effCapRatio* ignored ----
        long grants1s, backGrants1s, observedArrivals1s, delivered1s;
        double centerDelayMs;
        int prevAction;
        if (ctx != null) {
            grants1s = ctx.grants1s();
            backGrants1s = ctx.backGrants1s();
            observedArrivals1s = ctx.observedArrivals1s();
            delivered1s = ctx.delivered1s();
            centerDelayMs = ctx.centerDelayMs();
            prevAction = ctx.prevAction();
        } else {
            grants1s = derivedGrants1s;
            backGrants1s = derivedBackGrants1s;
            observedArrivals1s = derivedObservedArrivals1s;
            delivered1s = 0L;
            centerDelayMs = 0.0;
            prevAction = fallbackPrevActionOf(derivedPrevNew, derivedPrevBack);
        }
        prevAction = Math.max(PREV_FIFO, Math.min(PREV_NEWFIRST, prevAction));

        double windowSeconds = w1 * dt;
        double realizedThroughput1s = delivered1s / Math.max(windowSeconds, 1e-9);

        double[] out = new double[FEATURE_DIM];
        int k = 0;
        out[k++] = Math.log1p(sumObsNew / cap);                                   // [0]
        out[k++] = Math.log1p(sumObsBack / cap);                                  // [1]
        out[k++] = cvPopulation(obsNew, m);                                       // [2]
        out[k++] = cvPopulation(obsBack, m);                                      // [3]
        out[k++] = Math.log1p(maxAgeNew);                                         // [4]
        out[k++] = Math.log1p(pooledMeanNew);                                     // [5]
        out[k++] = Math.log1p(maxAgeBack);                                        // [6]
        out[k++] = Math.log1p(pooledMeanBack);                                    // [7]
        out[k++] = n == 0 ? 0.0 : (double) downDetectedCount / n;                 // [8]
        out[k++] = n == 0 ? 0.0 : (double) reconnected5s / n;                     // [9]
        out[k++] = downElapsedCount == 0 ? 0.0 : (downElapsedSum / downElapsedCount) / 60.0; // [10]
        out[k++] = realizedThroughput1s / cap;                                    // [11]
        out[k++] = (double) grants1s / Math.max(1L, observedArrivals1s);          // [12]
        out[k++] = Math.log1p(Math.max(0.0, centerDelayMs));                      // [13]
        out[k++] = (double) backGrants1s / (double) Math.max(grants1s, 1L);       // [14]
        out[k++] = prevAction == PREV_FIFO ? 1.0 : 0.0;                           // [15]
        out[k++] = prevAction == PREV_RR ? 1.0 : 0.0;                             // [16]
        out[k++] = prevAction == PREV_RATELIMIT ? 1.0 : 0.0;                      // [17]
        out[k++] = prevAction == PREV_NEWFIRST ? 1.0 : 0.0;                       // [18]

        for (int i = 0; i < out.length; i++) out[i] = clip10(out[i]);
        return out;
    }
}