package backfill.metrics;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import org.cloudbus.cloudsim.core.CloudSim;

import backfill.SimParams;
import backfill.data.EgressUnit;
import backfill.util.Csv;

/**
 * Per-run accounting registry for every data unit along its life cycle:
 * generated on an edge -> granted by the scheduler -> transmitted -> arrived at the center.
 *
 * <p>Units are keyed by the iFogSim tuple id ({@code cloudletId}), making the registry the
 * shared-memory channel between the edge devices (generation), the scheduler (SINK accounting)
 * and the receiving-center device (arrival). Policies never touch it; they only make grant
 * decisions, which keeps measured differences attributable to the policies themselves.</p>
 */
public final class UnitRegistry {

    private UnitRegistry() {}

    // ---- run identity ---------------------------------------------------------
    private static SimParams p;
    private static String policyKey;
    private static long seed;

    // ---- live units  ------------------------------------------------------------
    private static final Map<Integer, EgressUnit> live = new HashMap<>();

    // ---- generation / delivery counters -----------------------------------------
    private static long generatedNew, generatedBack;
    private static long deliveredNew, deliveredBack;
    // Phase 4-Prep drop accounting: buffer-admission drops vs TTL-expiry drops, split by kind.
    // Summary droppedNew/droppedBack (conditional columns) sum both causes so that
    // generated == delivered + left + dropped holds exactly.
    private static long droppedBufferNew, droppedBufferBack;
    private static long droppedTtlNew, droppedTtlBack;
    // Phase 4-Train-A diagnostic split of the SAME drops by link state at drop time
    // (passively classified inside onDropped/onTtlDropped via linkUpAtDrop; zero behavior
    // change). offline+online always equals buffer+TTL totals per class, so conservation
    // generated == delivered + left + droppedTotal is unchanged. Twin-mirror keys:
    // droppedOffline/droppedOnline (= per-class sums below) and plrOffline/plrOnline in
    // the summary (same includeDroppedCols condition as droppedNew/Back/plr/goodput).
    private static long droppedOfflineNew, droppedOfflineBack;
    private static long droppedOnlineNew, droppedOnlineBack;
    // Phase 4-Diag fresh-data SLO accounting: exact count of delivered NEW units whose
    // delay exceeded 1.0 s (counted in onArrived alongside the reservoir; no RNG draws).
    // Summary column freshSloMissRate is appended ALWAYS at the END of the header (after
    // the conditional dropped/plr/goodput columns when present): value =
    // freshSloMissNew / deliveredNew (0 if none delivered), formatted %.6f. HEADER CHANGE:
    // synthetic _run.csv headers gain this one trailing column, so synthetic runs are NOT
    // byte-identical to the Phase-2 committed CSVs any more — intended (SelfTest reads
    // columns by name, so its checks are unaffected). Tick CSV schema is unchanged.
    private static long freshSloMissNew = 0;
    private static final double FRESH_SLO_SECONDS = 1.0;
    // Phase 5A per-regime tick aggregates (reporting only; filled per tick by
    // SchedulerEntity via recordRegimeAggregate, emitted in the summary - the Python
    // orchestrator no longer needs to parse multi-MB _tick.csv files for these).
    // Index: 0 normal, 1 reconnect_storm, 2 dc_brownout, 3 compound.
    private static final String[] REGIME_NAMES = {"normal", "reconnect_storm", "dc_brownout", "compound"};
    private static final long[] regimeTicks = new long[4];
    private static final double[] regimeBacklogSum = new double[4];
    private static final double[][] regimeActSum = new double[4][3];
    private static boolean includeDroppedCols = false;
    // Cumulative delivered count at the end of each tick (appended in onTick, before the
    // per-tick arrivals counter resets) — SchedulerEntity's realizedThroughput1s window.
    private static final List<Long> deliveredCumHistory = new ArrayList<>();
    private static long[] genNewEdgeA = new long[1];
    private static long[] genBackEdgeA = new long[1];
    private static long[] deliveredBackA = new long[1];

    // ---- delay statistics (bounded-memory reservoir sampling) --------------------
    private static final int RESERVOIR = 12_000;
    private static final double[] delaysNew = new double[RESERVOIR];
    private static final double[] delaysBack = new double[RESERVOIR];
    private static int nNew = 0, inResNew = 0;      // totals observed vs. currently held
    private static int nBack = 0, inResBack = 0;
    private static double sumDelayNew = 0, sumDelayBack = 0;

    // ---- backlog & throughput time series ---------------------------------------
    private static double backlogArea = 0;      // units * s (integrated per tick)
    private static double backlogPeak = 0;
    private static int arrivalsTick = 0;        // arrivals since previous tick
    private static double simDataStart = -1;    // first generated unit
    private static double simEndTime = -1;

    // ---- outage & drain ----------------------------------------------------------
    private static long outageCount = 0;
    private static long restoresWithBacklog = 0;
    private static double[] drainStartA = new double[1];
    private static boolean[] drainPendingA = new boolean[1];
    private static final List<Double> drainDurations = new ArrayList<>();

    // ---- writers ------------------------------------------------------------------
    private static Csv tickCsv;
    private static Csv unitCsv;
    private static Csv summaryCsv;

    private static final Random reservoirRng = new Random();

    // ================================================================================

    public static void beginRun(SimParams params, String policy, long runSeed, String dir, String runName) throws IOException {
        p = params;
        policyKey = policy;
        seed = runSeed;

        int n = Math.max(1, p.numEdges);
        genNewEdgeA = new long[n];
        genBackEdgeA = new long[n];
        deliveredBackA = new long[n];
        drainStartA = new double[n];
        drainPendingA = new boolean[n];
        Arrays.fill(drainStartA, -1.0);

        live.clear();
        generatedNew = generatedBack = 0;
        deliveredNew = deliveredBack = 0;
        droppedBufferNew = droppedBufferBack = 0;
        droppedTtlNew = droppedTtlBack = 0;
        droppedOfflineNew = droppedOfflineBack = 0;
        droppedOnlineNew = droppedOnlineBack = 0;
        java.util.Arrays.fill(regimeTicks, 0L);
        java.util.Arrays.fill(regimeBacklogSum, 0.0);
        for (int r = 0; r < 4; r++) java.util.Arrays.fill(regimeActSum[r], 0.0);
        freshSloMissNew = 0;
        deliveredCumHistory.clear();
        // Conditional summary schema (Phase 4-Prep): dropped/plr/goodput columns are appended
        // ONLY when a finite buffer or a TTL is active, so default synthetic runs keep the
        // legacy header byte-identical.
        includeDroppedCols = p.edgeBufferCapacity > 0 || p.packetTTLSeconds > 0;
        nNew = inResNew = nBack = inResBack = 0;
        sumDelayNew = sumDelayBack = 0;
        backlogArea = backlogPeak = 0;
        arrivalsTick = 0;
        simDataStart = -1;
        simEndTime = -1;
        outageCount = 0;
        restoresWithBacklog = 0;
        drainDurations.clear();
        reservoirRng.setSeed(seed * 7919L + 13);

        String filePrefix = dir + "/" + runName;
        List<String> header = new ArrayList<>(List.of(
                "t", "grantedNew", "grantedBack", "arrivals", "arrivalsRate",
                "backlogNewTot", "backlogBackTot", "backlogTot"));
        for (int i = 0; i < n; i++) header.add("e" + i + "_new");
        for (int i = 0; i < n; i++) header.add("e" + i + "_back");
        for (int i = 0; i < n; i++) header.add("e" + i + "_up");
        // Phase 4-Train-B reporting-only tick action columns (trailing; 0.0 default).
        header.add("act_rb"); header.add("act_bo"); header.add("act_ba");
        // Phase 5A: -Dbackfill.disableTickCsv=true skips creating/writing the _tick.csv
        // file entirely (regime aggregates accumulate independently of file writing).
        tickCsv = "true".equalsIgnoreCase(System.getProperty("backfill.disableTickCsv"))
                ? null : new Csv(filePrefix + "_tick.csv", String.join(",", header));
        unitCsv = p.writeUnitsCsv
                ? new Csv(filePrefix + "_units.csv", "cloudletId,edge,genT,arriveT,isNew,delay")
                : null;
        String summaryHeader =
                "policy,scenario,seed,N,rho,C,imbalance,outageMode,dataStart,dataEnd,"
                + "genNew,genBack,delivNew,delivBack,leftNew,leftBack,"
                + "newDelayMean,newDelayP50,newDelayP95,newDelayP99,"
                + "backDelayMean,backDelayP50,backDelayP95,backDelayP99,"
                + "backlogArea,backlogPeak,outages,restoresWithBacklog,drains,drainMean,drainMax,jainBackfill";
        if (includeDroppedCols) {
            summaryHeader += ",droppedNew,droppedBack,plr,goodput";
            // Phase 4-Train-A link-state drop split, same conditional gate (default
            // header otherwise byte-identical apart from the Phase 4-Diag trailing
            // freshSloMissRate column).
            summaryHeader += ",droppedOffline,droppedOnline,plrOffline,plrOnline";
        }
        // Always appended last (Phase 4-Diag header change; see freshSloMissNew comment).
        summaryHeader += ",freshSloMissRate";
        // Phase 5A per-regime aggregates: ALWAYS present (incl. condition A), trailing.
        for (String rn : REGIME_NAMES) summaryHeader += ",regime_ticks_" + rn;
        for (String rn : REGIME_NAMES) summaryHeader += ",regime_backlog_mean_" + rn;
        for (String a : new String[] {"rb", "bo", "ba"})
            for (String rn : REGIME_NAMES) summaryHeader += ",regime_act_" + a + "_mean_" + rn;
        summaryCsv = new Csv(filePrefix + "_run.csv", summaryHeader);
    }

    // ================================================================================

    /** Unit generated on an edge; called ONLY by EdgeServerDevice.sendUp. */
    public static void onGenerated(EgressUnit u) {
        live.put(u.cloudletId(), u);
        if (u.isNew) { generatedNew++; genNewEdgeA[u.edgeIndex]++; }
        else         { generatedBack++; genBackEdgeA[u.edgeIndex]++; }
        if (simDataStart < 0) simDataStart = u.genTime;
    }

    /**
     * Unit dropped at finite-buffer admission (Phase 4-Prep); called ONLY by
     * EdgeServerDevice.sendUp when the buffer is full. The unit was already counted as
     * generated (onGenerated); this removes it from the live map (so it is not reported
     * as left-at-end) and increments the buffer-drop counters.
     */
    public static void onDropped(EgressUnit u, boolean linkUpAtDrop) {
        if (live.remove(u.cloudletId()) == null) return;
        if (u.isNew) droppedBufferNew++; else droppedBufferBack++;
        if (linkUpAtDrop) { if (u.isNew) droppedOnlineNew++; else droppedOnlineBack++; }
        else { if (u.isNew) droppedOfflineNew++; else droppedOfflineBack++; }
    }

    /** Unit expired by packet TTL (Phase 4-Prep); called ONLY by EdgeServerDevice.expireTTL. */
    public static void onTtlDropped(EgressUnit u, boolean linkUpAtDrop) {
        if (live.remove(u.cloudletId()) == null) return;
        if (u.isNew) droppedTtlNew++; else droppedTtlBack++;
        if (linkUpAtDrop) { if (u.isNew) droppedOnlineNew++; else droppedOnlineBack++; }
        else { if (u.isNew) droppedOfflineNew++; else droppedOfflineBack++; }
    }

    /** Total dropped new units (buffer + TTL). */
    public static long droppedNewTotal() { return droppedBufferNew + droppedTtlNew; }
    /** Total dropped back units (buffer + TTL). */
    public static long droppedBackTotal() { return droppedBufferBack + droppedTtlBack; }

    /** Total dropped units while the link was DOWN at drop time (buffer + TTL, both classes). */
    public static long droppedOfflineTotal() { return droppedOfflineNew + droppedOfflineBack; }
    /** Total dropped units while the link was UP at drop time (buffer + TTL, both classes). */
    public static long droppedOnlineTotal() { return droppedOnlineNew + droppedOnlineBack; }

    /**
     * Phase 5A: record one tick into its regime aggregate (reporting only; called once
     * per tick by SchedulerEntity with the tick row's backlogTot + act values).
     * regimeIdx: 0 normal, 1 reconnect_storm, 2 dc_brownout, 3 compound.
     */
    public static void recordRegimeAggregate(int regimeIdx, double backlogTot, double actRb, double actBo, double actBa) {
        regimeTicks[regimeIdx]++;
        regimeBacklogSum[regimeIdx] += backlogTot;
        regimeActSum[regimeIdx][0] += actRb;
        regimeActSum[regimeIdx][1] += actBo;
        regimeActSum[regimeIdx][2] += actBa;
    }

    /** Cumulative delivered units (new + back) up to the current sim instant. */
    public static long deliveredTotal() { return deliveredNew + deliveredBack; }

    /**
     * Cumulative delivered count recorded at the end of tick {@code tickIndex}
     * (tick 0 ends at the first onTick call). tickIndex &lt; 0 returns 0 (before any tick);
     * tickIndex past the last completed tick returns the current {@link #deliveredTotal()}.
     */
    public static long deliveredCumAtTick(long tickIndex) {
        if (tickIndex < 0) return 0L;
        if (tickIndex >= deliveredCumHistory.size()) return deliveredTotal();
        return deliveredCumHistory.get((int) tickIndex);
    }

    /** Number of completed ticks with a recorded cumulative-delivered snapshot. */
    public static int deliveredHistorySize() { return deliveredCumHistory.size(); }

    /** Unit physically arrived at the receiving center; called ONLY by CentralReceiverDevice. */
    public static void onArrived(int cloudletId) {
        EgressUnit u = live.remove(cloudletId);
        if (u == null) return;
        double now = CloudSim.clock();
        double latency = Math.max(0, now - u.genTime);
        arrivalsTick++;
        if (u.isNew) {
            deliveredNew++;
            if (latency > FRESH_SLO_SECONDS) freshSloMissNew++;
            onDelaySample(delaysNew, true, latency);
        } else {
            deliveredBack++;
            deliveredBackA[u.edgeIndex]++;
            onDelaySample(delaysBack, false, latency);
        }
        if (unitCsv != null) {
            unitCsv.row(cloudletId, u.edgeIndex, fmt(u.genTime), fmt(now), u.isNew ? 1 : 0, fmt(latency));
        }
    }

    private static void onDelaySample(double[] reservoir, boolean isNew, double latency) {
        if (isNew) {
            nNew++; sumDelayNew += latency;
            if (inResNew < RESERVOIR) { reservoir[inResNew++] = latency; }
            else { int j = reservoirRng.nextInt(nNew); if (j < RESERVOIR) reservoir[j] = latency; }
        } else {
            nBack++; sumDelayBack += latency;
            if (inResBack < RESERVOIR) { reservoir[inResBack++] = latency; }
            else { int j = reservoirRng.nextInt(nBack); if (j < RESERVOIR) reservoir[j] = latency; }
        }
    }

    /**
     * Edge link state change; {@code outageStarted} true = this is a LINK DOWN event worth
     * counting as an outage (not just reconnection). {@code backlogAtChange} = the edge's
     * accumulated backlog size just before the change (drain-timer trigger).
     */
    public static void onLinkChange(int edgeIndex, double now, boolean up, int backlogAtChange, boolean outageStarted) {
        if (up) {
            if (backlogAtChange > 0) {
                restoresWithBacklog++;
                drainPendingA[edgeIndex] = true;
                drainStartA[edgeIndex] = now;
            }
        }
        if (outageStarted) outageCount++;
    }

    /**
     * Per-tick snapshot from SchedulerEntity, called AFTER allocation:
     * writes the tick row (era-listed edge backlog arrays) and advances drain-time detection.
     */
    public static void onTick(double now, int grantedNew, int grantedBack, boolean[] up,
                              int[] backlogNew, int[] backlogBack,
                              double actRb, double actBo, double actBa) {
        int n = p.numEdges;
        int totNew = 0, totBack = 0;
        for (int i = 0; i < n; i++) { totNew += backlogNew[i]; totBack += backlogBack[i]; }
        int tot = totNew + totBack;
        backlogArea += tot * p.decisionInterval;
        if (tot > backlogPeak) backlogPeak = tot;

        StringBuilder cells = new StringBuilder();
        cells.append(fmt(now)).append(',').append(grantedNew).append(',').append(grantedBack).append(',')
             .append(arrivalsTick).append(',').append(fmt(arrivalsTick / p.decisionInterval)).append(',')
             .append(totNew).append(',').append(totBack).append(',').append(tot);
        for (int i = 0; i < n; i++) cells.append(',').append(backlogNew[i]);
        for (int i = 0; i < n; i++) cells.append(',').append(backlogBack[i]);
        for (int i = 0; i < n; i++) cells.append(',').append(up[i] ? 1 : 0);
        cells.append(',').append(fmt(actRb)).append(',').append(fmt(actBo)).append(',').append(fmt(actBa));
        if (tickCsv != null) tickCsv.rawLine(cells.toString()); // null when disabled (Phase 5A)

        // drain detection: a reconnect burst with backlog is "drained" when the edge hits zero backlog
        for (int i = 0; i < n; i++) {
            if (drainPendingA[i]) {
                boolean empty = backlogNew[i] + backlogBack[i] == 0;
                if (empty) {
                    drainPendingA[i] = false;
                    drainDurations.add(Math.max(0, now - drainStartA[i]));
                }
            }
        }
        deliveredCumHistory.add(deliveredNew + deliveredBack);
        arrivalsTick = 0;
    }

    /** Finalize one run: writes its summary row and closes the CSV files. */
    public static void endRun(double dataEnd) {
        simEndTime = dataEnd;
        long leftNew = 0, leftBack = 0;
        for (EgressUnit u : live.values()) { if (u.isNew) leftNew++; else leftBack++; }

        double[] pctNew = percentiles(delaysNew, inResNew);
        double[] pctBack = percentiles(delaysBack, inResBack);
        double meanNew = nNew > 0 ? sumDelayNew / nNew : 0;
        double meanBack = nBack > 0 ? sumDelayBack / nBack : 0;

        double jain = jainDeliveredBack();
        double drainMean = drainDurations.isEmpty() ? 0 : avg(drainDurations);
        double drainMax = drainDurations.isEmpty() ? 0 : maxOf(drainDurations);

        java.util.List<Object> row = new java.util.ArrayList<Object>(java.util.List.<Object>of(
                policyKey, p.name, seed, p.numEdges, fmt(p.loadFactor), fmt(p.centerCapacity),
                p.imbalance, p.outageMode, fmt(simDataStart), fmt(simEndTime),
                generatedNew, generatedBack, deliveredNew, deliveredBack, leftNew, leftBack,
                fmt(meanNew), fmt(pctNew[0]), fmt(pctNew[1]), fmt(pctNew[2]),
                fmt(meanBack), fmt(pctBack[0]), fmt(pctBack[1]), fmt(pctBack[2]),
                fmt(backlogArea), fmt(backlogPeak),
                outageCount, restoresWithBacklog, drainDurations.size(),
                fmt(drainMean), fmt(drainMax), fmt(jain)));
        if (includeDroppedCols) {
            // plr = dropped/generated; goodput = delivered/generated (dimensionless delivery
            // ratio, so plr + goodput + left/generated == 1 when generated > 0). droppedNew/Back
            // sum buffer-admission and TTL-expiry drops.
            long droppedNew = droppedNewTotal();
            long droppedBack = droppedBackTotal();
            long generatedTotal = generatedNew + generatedBack;
            long droppedTotal = droppedNew + droppedBack;
            long deliveredTotalAll = deliveredNew + deliveredBack;
            double plr = generatedTotal > 0 ? (double) droppedTotal / (double) generatedTotal : 0.0;
            double goodput = generatedTotal > 0 ? (double) deliveredTotalAll / (double) generatedTotal : 0.0;
            row.add(droppedNew);
            row.add(droppedBack);
            row.add(fmt(plr));
            row.add(fmt(goodput));
            long droppedOffline = droppedOfflineTotal();
            long droppedOnline = droppedOnlineTotal();
            double plrOffline = generatedTotal > 0 ? (double) droppedOffline / (double) generatedTotal : 0.0;
            double plrOnline = generatedTotal > 0 ? (double) droppedOnline / (double) generatedTotal : 0.0;
            row.add(droppedOffline);
            row.add(droppedOnline);
            row.add(fmt(plrOffline));
            row.add(fmt(plrOnline));
        }
        double freshSloMissRate = deliveredNew > 0 ? (double) freshSloMissNew / (double) deliveredNew : 0.0;
        row.add(fmt(freshSloMissRate));
        for (int r = 0; r < 4; r++) row.add(regimeTicks[r]);
        for (int r = 0; r < 4; r++) row.add(fmt(regimeTicks[r] > 0 ? regimeBacklogSum[r] / regimeTicks[r] : 0.0));
        for (int a = 0; a < 3; a++)
            for (int r = 0; r < 4; r++) row.add(fmt(regimeTicks[r] > 0 ? regimeActSum[r][a] / regimeTicks[r] : 0.0));
        summaryCsv.row(row.toArray());
        closeAll();
    }

    private static void closeAll() {
        if (tickCsv != null) { tickCsv.close(); tickCsv = null; }
        if (unitCsv != null) { unitCsv.close(); unitCsv = null; }
        if (summaryCsv != null) { summaryCsv.close(); summaryCsv = null; }
    }

    // ---- helpers ---------------------------------------------------------------

    private static double[] percentiles(double[] reservoir, int held) {
        double[] out = new double[3];
        if (held == 0) return out;
        double[] copy = Arrays.copyOf(reservoir, held);
        Arrays.sort(copy);
        out[0] = pct(copy, 0.50);
        out[1] = pct(copy, 0.95);
        out[2] = pct(copy, 0.99);
        return out;
    }

    private static double pct(double[] sorted, double q) {
        return sorted[(int) Math.round(q * (sorted.length - 1))];
    }

    private static double avg(List<Double> xs) {
        double s = 0;
        for (double x : xs) s += x;
        return s / xs.size();
    }

    private static double maxOf(List<Double> xs) {
        double m = 0;
        for (double x : xs) if (x > m) m = x;
        return m;
    }

    /** Jain fairness index of the per-edge delivered/generated ratio for accumulated data. */
    private static double jainDeliveredBack() {
        int n = p.numEdges;
        double sum = 0, sumSq = 0;
        int m = 0;
        for (int i = 0; i < n; i++) {
            if (genBackEdgeA[i] == 0) continue;
            double r = (double) deliveredBackA[i] / genBackEdgeA[i];
            sum += r; sumSq += r * r; m++;
        }
        if (m == 0 || sum == 0) return 1.0;   // nothing to differentiate yet (or nothing delivered)
        return (sum * sum) / (m * sumSq);
    }

    private static String fmt(double d) {
        return String.format(java.util.Locale.ROOT, "%.6f", d);
    }
}
