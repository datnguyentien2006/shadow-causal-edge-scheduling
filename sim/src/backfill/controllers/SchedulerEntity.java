package backfill.controllers;

import java.io.IOException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.core.SimEntity;
import org.cloudbus.cloudsim.core.SimEvent;

import backfill.BackfillEvents;
import backfill.SimParams;
import backfill.data.EgressUnit;
import backfill.data.GrantPayload;
import backfill.devices.EdgeServerDevice;
import backfill.metrics.UnitRegistry;
import backfill.policy.AllocationSink;
import backfill.policy.CausalTelemetry;
import backfill.policy.EdgeQueueView;
import backfill.policy.SchedulingPolicy;
import backfill.util.CapacityLoader;

/**
 * The scheduling controller of the backfill framework. Once per decision tick:
 *
 * <ol>
 *   <li>build one read-only {@link EdgeQueueView} per edge (identical input for every policy; the
 *       views are live, so a grant shows up in them at once);</li>
 *   <li>call the active policy's {@code allocate(...)}; the policy decides which unit counts go
 *       out (new vs. accumulated, and across edges);</li>
 *   <li>execute exactly those decisions: pop the units, hand them to the edge devices as
 *       {@link BackfillEvents#EGRESS_GRANT};</li>
 *   <li>record the per-tick measurement snapshot.</li>
 * </ol>
 */
public class SchedulerEntity extends SimEntity {

    private final SimParams p;
    private final List<EdgeServerDevice> edges;
    /** Active policy (Phase 4-Prep switchable via {@link #switchPolicy}; IDEAL runs never switch). */
    private SchedulingPolicy currentPolicy;
    /** Previous policy retained while switch-lagging edges drain old-policy ticks (null when no lag). */
    private SchedulingPolicy lagOldPolicy = null;
    private boolean[] laggingEdge;
    private long lagUntilTick = -1;
    private int policySwitchCount = 0;

    // ---- Phase 4-Prep blind-center shadow (IMPERFECT only; SchedulerEntity-owned) ----
    private final List<CenterEdgeState> centerStates = new ArrayList<>();
    private final List<PendingReport> pendingReports = new ArrayList<>();
    private final long[][] ringObsGenNew;
    private final long[][] ringObsGenBack;

    // ---- Phase 4-Prep center grant ledger (oldest outstanding grant age -> centerDelayMs) ----
    private static final class GrantLedgerEntry {
        final long issueTick;
        long remaining;
        GrantLedgerEntry(long issueTick, long remaining) { this.issueTick = issueTick; this.remaining = remaining; }
    }
    private final Deque<GrantLedgerEntry> grantLedger = new ArrayDeque<>();
    private long lastDeliveredSeen = 0;

    // ---- Phase 4-Prep coupled-stall state ----
    private int stallPauseRemaining = 0;

    // ---- Phase 2 causal-telemetry ring buffers (scheduler-owned; window <= 128 ticks >> 5 s window) ----
    private static final int RING = 128;
    private final long[][] ringGenNew;
    private final long[][] ringGenBack;
    private final long[][] ringGrantNew;
    private final long[][] ringGrantBack;
    private final long[] cumGrantNew;
    private final long[] cumGrantBack;
    private long tickCounter = 0;

    // ---- Phase 3.5 time-varying center supply (TRACE capacity) + DcContext snapshot ----
    // effTokens == null in CONSTANT mode: tokensForTick() then returns centerTokensPerTick()
    // exactly as before, so every synthetic scenario stays bit-identical.
    private final double[] effTokens;
    private final int[] ringTickTokens = new int[RING];
    private CausalTelemetry.DcContext currentDc = CausalTelemetry.DcContext.neutral();
    private int lastTickNew = 0;
    private int lastTickBack = 0;

    // Phase 5A per-regime tick aggregation tracking (reporting only; allocation never
    // reads these): per-edge previous-tick connectivity (from the views passed to
    // allocate) + last up-transition time (s). First tick only initialises prevConn
    // (no transition), mirroring the Python tick-CSV aggregator's prev_up default.
    private final boolean[] prevConn;
    private final double[] lastUpAt;
    private boolean connInit = false;

    public SchedulerEntity(String name, SimParams params, List<EdgeServerDevice> edges, SchedulingPolicy policy) {
        super(validatedName(name, params, edges, policy));
        this.p = params;
        this.edges = edges;
        this.currentPolicy = policy;
        this.laggingEdge = new boolean[edges.size()];
        this.prevConn = new boolean[edges.size()];
        this.lastUpAt = new double[edges.size()];
        java.util.Arrays.fill(this.lastUpAt, Double.NaN);
        int n = edges.size();
        this.ringGenNew = new long[n][RING];
        this.ringGenBack = new long[n][RING];
        this.ringGrantNew = new long[n][RING];
        this.ringGrantBack = new long[n][RING];
        this.cumGrantNew = new long[n];
        this.cumGrantBack = new long[n];
        this.ringObsGenNew = new long[n][RING];
        this.ringObsGenBack = new long[n][RING];
        for (int i = 0; i < n; i++) centerStates.add(new CenterEdgeState());
        if (params.capacityMode == SimParams.CapacityMode.TRACE) {
            try {
                this.effTokens = CapacityLoader.loadEffTokens(params.capacityDir);
            } catch (IOException e) {
                throw new IllegalStateException("CapacityMode.TRACE but capacity.csv unreadable in "
                        + params.capacityDir + ": " + e.getMessage(), e);
            }
        } else {
            this.effTokens = null;
        }
    }

    /** Windowed causal count: cumulative now minus cumulative at tick (now-window). */
    private int windowCount(int edge, int windowTicks, long[][] ring, long cumNow) {
        long target = tickCounter - windowTicks;
        long base = target < 0 ? 0L : ring[edge][(int) (target % RING)];
        long v = cumNow - base;
        return (int) Math.max(0L, Math.min(Integer.MAX_VALUE, v));
    }

    /** Windowed observed (shadow) count: same ring semantics as windowCount, on obs rings. */
    private int windowCountObs(int edge, int windowTicks, long[][] ring, long cumNow) {
        long target = tickCounter - windowTicks;
        long base = target < 0 ? 0L : ring[edge][(int) (target % RING)];
        long v = cumNow - base;
        return (int) Math.max(0L, Math.min(Integer.MAX_VALUE, v));
    }

    /** Reap deliveries recorded since the last tick against the grant ledger (FIFO). */
    private void reapGrantLedger() {
        long deliveredNow = UnitRegistry.deliveredTotal();
        long delta = deliveredNow - lastDeliveredSeen;
        lastDeliveredSeen = deliveredNow;
        while (delta > 0 && !grantLedger.isEmpty()) {
            GrantLedgerEntry head = grantLedger.peekFirst();
            if (delta >= head.remaining) {
                delta -= head.remaining;
                grantLedger.pollFirst();
            } else {
                head.remaining -= delta;
                delta = 0;
            }
        }
    }

    /** Snapshot cumulative counters at this tick's start (before allocate). */
    private void snapshotCounters() {
        int slot = (int) (tickCounter % RING);
        for (int i = 0; i < edges.size(); i++) {
            EdgeServerDevice dev = edges.get(i);
            ringGenNew[i][slot] = dev.totalGeneratedNew();
            ringGenBack[i][slot] = dev.totalGeneratedBack();
            ringGrantNew[i][slot] = cumGrantNew[i];
            ringGrantBack[i][slot] = cumGrantBack[i];
        }
    }

    /** Snapshot center-observed generation cumulatives at this tick (after report deliveries). */
    private void snapshotObservedCounters() {
        int slot = (int) (tickCounter % RING);
        for (int i = 0; i < centerStates.size(); i++) {
            CenterEdgeState st = centerStates.get(i);
            ringObsGenNew[i][slot] = st.lastReport == null ? 0L : st.lastReport.genCumNew;
            ringObsGenBack[i][slot] = st.lastReport == null ? 0L : st.lastReport.genCumBack;
        }
    }

    /** splitmix64 finalizer (shared Phase 4-Prep hash): z = x + golden; two xorshift-multiply rounds. */
    static long splitmix64(long x) {
        long z = x + 0x9E3779B97F4A7C15L;
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }

    /** Per-tick token budget: CONSTANT = centerTokensPerTick() (legacy); TRACE = eff_tokens(tick).
     *  Coupled stall (Phase 4-Prep, only when coupledStallMode): writeRate1s = backfill grants
     *  issued over the last w1 ticks (ring, center-known grants) in units/s; knee =
     *  dcKneeFraction * Cnom; factor = writeRate > knee ? 1/(1+(writeRate-knee)/knee) : 1;
     *  when writeRate > knee and splitmix64(tick ^ 0x51AB) mod 250 == 0 a 3-tick GC pause
     *  starts (the triggering tick is the first paused tick, eff = 0); otherwise
     *  eff = round(base * factor). Strictly causal: only past issued grants are read. */
    private int tokensForTick(long tick) {
        int base = effTokens == null ? p.centerTokensPerTick() : CapacityLoader.tokensAt(effTokens, tick);
        if (!p.coupledStallMode) return base;
        if (stallPauseRemaining > 0) {
            stallPauseRemaining--;
            return 0;
        }
        int w1 = Math.max(1, (int) Math.round(1.0 / p.decisionInterval));
        long backGrantsWindow = 0;
        for (int i = 0; i < edges.size(); i++) {
            backGrantsWindow += windowCount(i, w1, ringGrantBack, cumGrantBack[i]);
        }
        double windowSeconds = w1 * p.decisionInterval;
        double writeRate = backGrantsWindow / Math.max(windowSeconds, 1e-9);
        double knee = p.dcKneeFraction * p.centerCapacity;
        double factor;
        if (writeRate <= knee) {
            factor = 1.0;
        } else if (knee <= 1e-9) {
            factor = 0.0;
        } else {
            factor = 1.0 / (1.0 + (writeRate - knee) / knee);
        }
        if (writeRate > knee && Long.remainderUnsigned(splitmix64(tick ^ 0x51ABL), 250L) == 0L) {
            stallPauseRemaining = 3;
            stallPauseRemaining--;   // triggering tick is pause tick 1 of 3
            return 0;
        }
        return (int) Math.round(base * factor);
    }

    /** Mean tokens over the last {@code windowTicks} ticks including the current one. */
    private double meanTokensLast(int windowTicks) {
        int count = (int) Math.min((long) windowTicks, tickCounter + 1);
        if (count <= 0) return 0.0;
        long sum = 0;
        for (int j = 0; j < count; j++) {
            sum += ringTickTokens[(int) ((tickCounter - j) % RING)];
        }
        return (double) sum / count;
    }

    /**
     * Builds this tick's DcContext (tick-start snapshot, before allocation: arrivals/grants
     * windows exclude the current decision). Ratios are relative to the CONSTANT nominal
     * budget centerTokensPerTick(), so they are exactly 1.0 in CONSTANT mode. prevAction is
     * the outcome-based fallbackPrevActionOf default only — the macro-policy layer
     * (AiMetaPolicy, Phase 4) overrides it with the last macro action via the explicit
     * DcContext argument to CausalTelemetry.extract.
     */
    private CausalTelemetry.DcContext buildDcContext(int tokensNow) {
        int w1 = Math.max(1, (int) Math.round(1.0 / p.decisionInterval));
        int w5 = Math.max(1, (int) Math.round(5.0 / p.decisionInterval));
        double nominal = Math.max(1, p.centerTokensPerTick());
        long arrivals1s = 0, arrivals5s = 0, grants1s = 0, backGrants1s = 0;
        boolean blind = p.controlPlaneMode == SimParams.ControlPlaneMode.IMPERFECT;
        for (int i = 0; i < edges.size(); i++) {
            EdgeServerDevice dev = edges.get(i);
            if (blind) {
                // Center-observed generations only (shadow genCum deltas); live device
                // totals of down edges must never leak into the blind center's context.
                CenterEdgeState st = centerStates.get(i);
                long obsNew = st.lastReport == null ? 0L : st.lastReport.genCumNew;
                long obsBack = st.lastReport == null ? 0L : st.lastReport.genCumBack;
                arrivals1s += windowCountObs(i, w1, ringObsGenNew, obsNew);
                arrivals1s += windowCountObs(i, w1, ringObsGenBack, obsBack);
                arrivals5s += windowCountObs(i, w5, ringObsGenNew, obsNew);
                arrivals5s += windowCountObs(i, w5, ringObsGenBack, obsBack);
            } else {
                arrivals1s += windowCount(i, w1, ringGenNew, dev.totalGeneratedNew());
                arrivals1s += windowCount(i, w1, ringGenBack, dev.totalGeneratedBack());
                arrivals5s += windowCount(i, w5, ringGenNew, dev.totalGeneratedNew());
                arrivals5s += windowCount(i, w5, ringGenBack, dev.totalGeneratedBack());
            }
            grants1s += windowCount(i, w1, ringGrantNew, cumGrantNew[i]);
            grants1s += windowCount(i, w1, ringGrantBack, cumGrantBack[i]);
            backGrants1s += windowCount(i, w1, ringGrantBack, cumGrantBack[i]);
        }
        // Delivered in the last w1 ticks (UnitRegistry cumulative history, spec formula:
        // deliveredCumNow - deliveredCum[tick-w1]) and grant-ledger oldest age in ms.
        long deliveredNow = UnitRegistry.deliveredTotal();
        long deliveredBase = UnitRegistry.deliveredCumAtTick(tickCounter - w1);
        long delivered1s = Math.max(0L, deliveredNow - deliveredBase);
        double centerDelayMs = grantLedger.isEmpty() ? 0.0
                : Math.max(0L, tickCounter - grantLedger.peekFirst().issueTick) * p.decisionInterval * 1000.0;
        return new CausalTelemetry.DcContext(
                tokensNow / nominal,
                meanTokensLast(w1) / nominal,
                meanTokensLast(w5) / nominal,
                arrivals1s, arrivals5s, grants1s, backGrants1s,
                CausalTelemetry.fallbackPrevActionOf(lastTickNew, lastTickBack),
                arrivals1s, delivered1s, centerDelayMs);
    }

    // ---- Phase 4-Prep blind-center shadow state (per edge, SchedulerEntity-owned) ----

    /** Immutable telemetry report snapshot captured from one device at a generation tick. */
    static final class ReportSnapshot {
        final int newCount;
        final int backCount;
        final int inFlight;
        final Double headNewGen;
        final Double headBackGen;
        final double meanGenNew;
        final double meanGenBack;
        final long genCumNew;
        final long genCumBack;
        final boolean linkUp;
        final long reportTick;
        ReportSnapshot(int newCount, int backCount, int inFlight, Double headNewGen, Double headBackGen,
                       double meanGenNew, double meanGenBack, long genCumNew, long genCumBack,
                       boolean linkUp, long reportTick) {
            this.newCount = newCount; this.backCount = backCount; this.inFlight = inFlight;
            this.headNewGen = headNewGen; this.headBackGen = headBackGen;
            this.meanGenNew = meanGenNew; this.meanGenBack = meanGenBack;
            this.genCumNew = genCumNew; this.genCumBack = genCumBack;
            this.linkUp = linkUp; this.reportTick = reportTick;
        }
    }

    /** A generated report awaiting delivery at its delivery tick. */
    static final class PendingReport {
        final int edgePos;
        final long deliveryTick;
        final ReportSnapshot report;
        PendingReport(int edgePos, long deliveryTick, ReportSnapshot report) {
            this.edgePos = edgePos; this.deliveryTick = deliveryTick; this.report = report;
        }
    }

    /** Center-side shadow belief for one edge (IMPERFECT only). */
    static final class CenterEdgeState {
        ReportSnapshot lastReport = null;
        long lastReportArrivalTick = -1;
        boolean believedUp = false;
        boolean downDetected = false;
        long downElapsedStartTick = -1;
        long lastReconnectDetectTick = -1;
        double lastDownDurationDetected = 0.0;   // seconds
        long believedLastChangeTick = -1;
        boolean hasBelievedLinkChange = false;
    }

    /** Telemetry loss draw: loss iff unsigned(splitmix64(golden ^ (tick*31 + edge*7 + 101)) mod 10000) < pct*100
     *  (basis points: pct is an integer percent 0..5, so 2% drops 2% of reports). */
    private boolean telemetryLost(long tick, int edgeIndex) {
        int threshold = p.telemetryLossPct * 100;
        if (threshold <= 0) return false;
        long h = splitmix64(0x9E3779B97F4A7C15L ^ (tick * 31L + edgeIndex * 7L + 101L));
        return Long.remainderUnsigned(h, 10000L) < threshold;
    }

    /**
     * Generates this tick's telemetry report per edge from CURRENT device state (called after
     * snapshotCounters, before allocate). A report is queued for delivery at
     * tick + telemetryDelayTicks only when the link is actually up at generation and the
     * loss draw passes; down-edge and lost reports never reach the center.
     */
    private void generateReports() {
        long deliveryTick = tickCounter + p.telemetryDelayTicks;
        for (int i = 0; i < edges.size(); i++) {
            EdgeServerDevice dev = edges.get(i);
            ReportSnapshot r = new ReportSnapshot(
                    dev.newCount(), dev.backCount(), dev.inFlightCount(),
                    dev.newHeadTime(), dev.backHeadTime(),
                    dev.meanGenTimeNew(), dev.meanGenTimeBack(),
                    dev.totalGeneratedNew(), dev.totalGeneratedBack(),
                    dev.isLinkUp(), tickCounter);
            if (!dev.isLinkUp()) continue;
            if (telemetryLost(tickCounter, dev.edgeIndex)) continue;
            pendingReports.add(new PendingReport(i, deliveryTick, r));
        }
    }

    /** Delivers every pending report whose delivery tick has arrived (updates lastReport). */
    private void deliverDueReports() {
        Iterator<PendingReport> it = pendingReports.iterator();
        while (it.hasNext()) {
            PendingReport pr = it.next();
            if (pr.deliveryTick <= tickCounter) {
                CenterEdgeState st = centerStates.get(pr.edgePos);
                st.lastReport = pr.report;
                st.lastReportArrivalTick = tickCounter;
                it.remove();
            }
        }
    }

    /**
     * Recomputes believed state at this tick (after deliveries, before views):
     * fresh up-report (age &lt;= 1.0 s) -&gt; believed up; otherwise down-detected (start tick
     * recorded on entry; a delivered up=false report therefore triggers detection on its
     * arrival tick). A down-&gt;up transition records the reconnect-detect tick and the
     * detected down duration in seconds.
     */
    private void updateBeliefs() {
        for (CenterEdgeState st : centerStates) {
            boolean freshUp = st.lastReport != null && st.lastReport.linkUp
                    && (tickCounter - st.lastReportArrivalTick) * p.decisionInterval <= 1.0 + 1e-9;
            if (freshUp) {
                if (st.downDetected) {
                    st.lastReconnectDetectTick = tickCounter;
                    st.lastDownDurationDetected = (tickCounter - st.downElapsedStartTick) * p.decisionInterval;
                    st.believedLastChangeTick = tickCounter;
                    st.hasBelievedLinkChange = true;
                }
                st.downDetected = false;
                st.downElapsedStartTick = -1;
                st.believedUp = true;
            } else {
                if (!st.downDetected) {
                    st.downDetected = true;
                    st.downElapsedStartTick = tickCounter;
                    st.believedLastChangeTick = tickCounter;
                    st.hasBelievedLinkChange = true;
                }
                st.believedUp = false;
            }
        }
    }

    // ---- Phase 4-Prep policy switching (non-atomic switch lag) ----

    /** Currently active policy instance. */
    public SchedulingPolicy activePolicy() { return currentPolicy; }

    /** Number of effective policy switches performed via {@link #switchPolicy}. */
    public int policySwitchCount() { return policySwitchCount; }

    /**
     * Switches the active policy (Phase 4 API). Ordering during the lag window
     * (ticks [switchTick, switchTick+switchLagTicks)) is exact: (1) a preliminary allocate()
     * with the PREVIOUS policy instance over the lagging edges' views only, with the full
     * tick budget (its grants are popped/counted first, tokens actually spent are tracked);
     * (2) the NEW policy allocates over the non-lagging edges' views with the REMAINING
     * budget (tokens minus actually granted). Lagging edges are those with
     * unsigned(splitmix64(golden ^ (switchIndex*31 + edge*7 + 777)) mod 100) &lt; switchLagPct
     * (switchIndex starts at 1 for the first switch). With switchLagTicks == 0 or
     * switchLagPct == 0 no edge lags and the switch is atomic (single allocate() call).
     */
    public void switchPolicy(SchedulingPolicy newPolicy) {
        Objects.requireNonNull(newPolicy, "newPolicy");
        if (newPolicy == currentPolicy) return;
        policySwitchCount++;
        lagOldPolicy = currentPolicy;
        currentPolicy = newPolicy;
        laggingEdge = new boolean[edges.size()];
        boolean anyLag = false;
        if (p.switchLagTicks > 0 && p.switchLagPct > 0) {
            for (int i = 0; i < edges.size(); i++) {
                long h = splitmix64(0x9E3779B97F4A7C15L
                        ^ (policySwitchCount * 31L + edges.get(i).edgeIndex * 7L + 777L));
                laggingEdge[i] = Long.remainderUnsigned(h, 100L) < p.switchLagPct;
                anyLag |= laggingEdge[i];
            }
        }
        lagUntilTick = anyLag ? tickCounter + p.switchLagTicks : -1;
        if (!anyLag) lagOldPolicy = null;
    }

    /** Alias for {@link #switchPolicy} (Phase 4 setActivePolicy API name). */
    public void setActivePolicy(SchedulingPolicy newPolicy) {
        switchPolicy(newPolicy);
    }

    /** Validates the arguments before SimEntity registers the entity with CloudSim. */
    private static String validatedName(String name, SimParams params, List<EdgeServerDevice> edges,
                                        SchedulingPolicy policy) {
        Objects.requireNonNull(params, "params");
        Objects.requireNonNull(edges, "edges");
        Objects.requireNonNull(policy, "policy");
        requirePositive(params.centerCapacity, "centerCapacity");
        requirePositive(params.decisionInterval, "decisionInterval");
        // Shares of the center capacity: above 1 the rate R or the quota q would exceed the budget.
        requireUnitRange(params.rateLimitFactor, "rateLimitFactor");
        requireUnitRange(params.backfillQuotaFactor, "backfillQuotaFactor");
        if (params.capacityMode == SimParams.CapacityMode.TRACE
                && (params.capacityDir == null || params.capacityDir.isBlank())) {
            throw new IllegalArgumentException("capacityDir is required when capacityMode == TRACE");
        }
        // Phase 4-Prep knob ranges (defaults are all in-range, legacy runs unaffected).
        if (params.controlPlaneMode == null) {
            throw new IllegalArgumentException("controlPlaneMode must not be null");
        }
        if (params.telemetryDelayTicks < 0) throw new IllegalArgumentException("telemetryDelayTicks must be >= 0, got " + params.telemetryDelayTicks);
        if (params.telemetryLossPct < 0 || params.telemetryLossPct > 5) throw new IllegalArgumentException("telemetryLossPct must be in [0, 5], got " + params.telemetryLossPct);
        if (params.grantDelayTicks < 0) throw new IllegalArgumentException("grantDelayTicks must be >= 0, got " + params.grantDelayTicks);
        if (params.switchLagTicks < 0 || params.switchLagTicks > 2) throw new IllegalArgumentException("switchLagTicks must be in [0, 2], got " + params.switchLagTicks);
        if (params.switchLagPct < 0 || params.switchLagPct > 100) throw new IllegalArgumentException("switchLagPct must be in [0, 100], got " + params.switchLagPct);
        if (params.edgeBufferCapacity < 0) throw new IllegalArgumentException("edgeBufferCapacity must be >= 0, got " + params.edgeBufferCapacity);
        if (!Double.isFinite(params.packetTTLSeconds) || params.packetTTLSeconds < 0) throw new IllegalArgumentException("packetTTLSeconds must be finite and >= 0, got " + params.packetTTLSeconds);
        requireUnitRange(params.dcKneeFraction, "dcKneeFraction");
        return name;
    }

    private static void requirePositive(double value, String name) {
        if (!Double.isFinite(value) || value <= 0)
            throw new IllegalArgumentException(name + " must be finite and > 0, got " + value);
    }

    private static void requireUnitRange(double value, String name) {
        if (!(value >= 0 && value <= 1))
            throw new IllegalArgumentException(name + " must be in [0, 1], got " + value);
    }

    @Override
    public void startEntity() {
        // First tick as soon as the DES allows; afterwards steady DT-spacing.
        send(getId(), CloudSim.getMinTimeBetweenEvents(), BackfillEvents.TICK);
    }

    @Override
    public void processEvent(SimEvent ev) {
        if (ev.getTag() == BackfillEvents.TICK) {
            doTick();
            double delay = p.decisionInterval;
            send(getId(), delay, BackfillEvents.TICK);
            return;
        }
        throw new IllegalStateException("SchedulerEntity: unexpected event " + ev.getTag());
    }

    @Override
    public void shutdownEntity() { }

    // ------------------------------------------------------------------

    private void doTick() {
        double now = CloudSim.clock();

        int tokens = tokensForTick(tickCounter);
        boolean blind = p.controlPlaneMode == SimParams.ControlPlaneMode.IMPERFECT;
        // Phase 4-Prep TTL expiry at tick start (physical device queues; off by default).
        if (p.packetTTLSeconds > 0) {
            for (EdgeServerDevice dev : edges) dev.expireTTL(now);
        }
        if (blind) deliverDueReports();
        snapshotCounters();
        if (blind) {
            // Reports are generated after snapshotCounters, from current device state;
            // delay-0 reports deliver this same tick before allocate.
            generateReports();
            deliverDueReports();
            updateBeliefs();
            snapshotObservedCounters();
        }
        ringTickTokens[(int) (tickCounter % RING)] = tokens;
        reapGrantLedger();
        currentDc = buildDcContext(tokens);
        List<EdgeQueueView> views = buildViews();
        // Phase 5A regime classification (reporting only, computed from the same views
        // passed to allocate): brownout iff tokens < 60; storm iff any edge believed/
        // actually up-transitioned within the last 5.0 s (inclusive) with shadow backCount
        // > 0 at this tick; compound = both; else normal. Mirrors the Python tick-CSV
        // aggregator (ml/run_p5a_java_test.aggregate_ticks) at tick resolution.
        boolean brownout = tokens < 60;
        boolean storm = false;
        for (int i = 0; i < views.size(); i++) {
            EdgeQueueView v = views.get(i);
            boolean conn = v.connected();
            if (connInit && !prevConn[i] && conn) lastUpAt[i] = now;
            prevConn[i] = conn;
            if (!Double.isNaN(lastUpAt[i]) && now - lastUpAt[i] <= 5.0 && v.backCount() > 0) storm = true;
        }
        connInit = true;
        int regimeIdx = (brownout && storm) ? 3 : brownout ? 2 : storm ? 1 : 0;

        // The sink executes policy decisions: pops units from the device queues and bundles
        // them into per-edge grant payloads.
        Map<Integer, List<EgressUnit>> granted = new HashMap<>();
        int[] counts = new int[2]; // [newGranted, backGranted]
        AllocationSink sink = new AllocationSink() {
            @Override
            public void grant(int edgeIndex, boolean isNew, int count) {
                if (count <= 0) return;
                EdgeServerDevice dev = edges.get(edgeIndex);
                int available = isNew ? dev.newCount() : dev.backCount();
                if (count > available) {
                    if (blind) {
                        // Blind center: a stale shadow report may overstate the live queue.
                        // Grant only what the device actually holds and count only actual pops
                        // (IDEAL keeps the strict fail-fast over-grant check exactly as before).
                        count = available;
                        if (count <= 0) return;
                    } else {
                        throw new IllegalStateException("Policy over-granted edge " + edgeIndex
                                + " request=" + count + " available=" + available);
                    }
                }
                for (int k = 0; k < count; k++) {
                    EgressUnit unit = isNew ? dev.popNew() : dev.popBack();
                    granted.computeIfAbsent(edgeIndex, x -> new ArrayList<>()).add(unit);
                    if (isNew) { counts[0]++; cumGrantNew[edgeIndex]++; } else { counts[1]++; cumGrantBack[edgeIndex]++; }
                }
            }
        };

        if (lagOldPolicy != null && tickCounter < lagUntilTick) {
            // Non-atomic switch (see switchPolicy javadoc for the exact ordering):
            // (1) previous policy over lagging edges only, full budget, grants counted
            // first; (2) new policy over the remaining edges with the remaining budget.
            List<EdgeQueueView> lagViews = new ArrayList<>();
            List<EdgeQueueView> freshViews = new ArrayList<>();
            for (int i = 0; i < views.size(); i++) {
                (laggingEdge[i] ? lagViews : freshViews).add(views.get(i));
            }
            if (!lagViews.isEmpty()) {
                lagOldPolicy.allocate(now, tokens, lagViews, sink, p);
            }
            int remainingBudget = tokens - (counts[0] + counts[1]);
            if (remainingBudget > 0 && !freshViews.isEmpty()) {
                currentPolicy.allocate(now, remainingBudget, freshViews, sink, p);
            }
            if (tickCounter + 1 >= lagUntilTick) {
                lagOldPolicy = null;
                lagUntilTick = -1;
            }
        } else {
            currentPolicy.allocate(now, tokens, views, sink, p);
        }

        // Global guard: no policy may hand out more than the per-tick budget in total.
        // (Individual policies enforce this themselves; this fails fast if a future policy
        // violates the contract.)
        if (counts[0] + counts[1] > tokens) {
            throw new IllegalStateException("Policy granted " + (counts[0] + counts[1])
                    + " units but the per-tick budget is only " + tokens);
        }

        lastTickNew = counts[0];
        lastTickBack = counts[1];
        if (counts[0] + counts[1] > 0) {
            grantLedger.addLast(new GrantLedgerEntry(tickCounter, (long) counts[0] + counts[1]));
        }

        // Hand the decisions to the devices. IDEAL: minimal event delay exactly as before.
        // IMPERFECT: +EPS then grantDelayTicks * dt (grant dispatch delay).
        double grantDispatchDelay = CloudSim.getMinTimeBetweenEvents()
                + (blind ? p.grantDelayTicks * p.decisionInterval : 0.0);
        for (Map.Entry<Integer, List<EgressUnit>> e : granted.entrySet()) {
            EdgeServerDevice dev = edges.get(e.getKey());
            schedule(dev.getId(), grantDispatchDelay, BackfillEvents.EGRESS_GRANT,
                    new GrantPayload(dev.edgeIndex, e.getValue()));
        }

        // Measurement snapshot after allocation.
        boolean[] up = new boolean[edges.size()];
        int[] backlogNew = new int[edges.size()];
        int[] backlogBack = new int[edges.size()];
        for (int i = 0; i < edges.size(); i++) {
            EdgeServerDevice dev = edges.get(i);
            up[i] = dev.isLinkUp();
            backlogNew[i] = dev.newCount();
            backlogBack[i] = dev.backCount();
        }
        // Reporting-only tick action snapshot (Train-B): param-family current action,
        // 0.0 for all other policies. During a lag switch this reports currentPolicy.
        double actRb = 0.0, actBo = 0.0, actBa = 0.0;
        if (currentPolicy instanceof backfill.policy.ParamEdgeMlpPolicy mlp) {
            actRb = mlp.currentRb(); actBo = mlp.currentBetaOcc(); actBa = mlp.currentBetaAge();
        } else if (currentPolicy instanceof backfill.policy.DppC2Policy dpp) {
            actRb = dpp.lastShare(); actBo = dpp.betaOccProp(); actBa = dpp.betaAgeProp();
        } else if (currentPolicy instanceof backfill.policy.ParamEdgePolicy) {
            actRb = backfill.policy.ParamEdgePolicy.rb();
            actBo = backfill.policy.ParamEdgePolicy.betaOcc();
            actBa = backfill.policy.ParamEdgePolicy.betaAge();
        }
        UnitRegistry.onTick(now, counts[0], counts[1], up, backlogNew, backlogBack, actRb, actBo, actBa);
        // Phase 5A regime aggregate (reporting only): same backlogTot the tick row writes.
        int backlogTotSnap = 0;
        for (int i = 0; i < backlogNew.length; i++) backlogTotSnap += backlogNew[i] + backlogBack[i];
        UnitRegistry.recordRegimeAggregate(regimeIdx, backlogTotSnap, actRb, actBo, actBa);
        tickCounter++;
    }

    private List<EdgeQueueView> buildViews() {
        if (p.controlPlaneMode == SimParams.ControlPlaneMode.IMPERFECT) {
            return buildShadowViews();
        }
        List<EdgeQueueView> views = new ArrayList<>(edges.size());
        for (EdgeServerDevice dev : edges) {
            views.add(new EdgeQueueView() {
                @Override public int edgeIndex() { return dev.edgeIndex; }
                @Override public boolean connected() { return dev.isLinkUp(); }
                @Override public int newCount() { return dev.newCount(); }
                @Override public int backCount() { return dev.backCount(); }
                @Override public Double newHeadGenTime() { return dev.newHeadTime(); }
                @Override public Double backHeadGenTime() { return dev.backHeadTime(); }
                @Override public int inFlightCount() { return dev.inFlightCount(); }
                @Override public boolean hasLinkHistory() { return dev.hasLinkHistory(); }
                @Override public double lastLinkChangeTime() { return dev.lastLinkChangeTime(); }
                @Override public double timeSinceLinkChange(double now) {
                    return dev.hasLinkHistory() ? now - dev.lastLinkChangeTime() : Double.NaN;
                }
                @Override public double lastDownDuration() { return dev.lastDownDuration(); }
                @Override public double lastUpTime() { return dev.lastUpTime(); }
                @Override public double timeSinceReconnect(double now) {
                    return Double.isNaN(dev.lastUpTime()) ? Double.NaN : now - dev.lastUpTime();
                }
                @Override public int recentArrivalsNew(int w) {
                    return windowCount(dev.edgeIndex, w, ringGenNew, dev.totalGeneratedNew());
                }
                @Override public int recentArrivalsBack(int w) {
                    return windowCount(dev.edgeIndex, w, ringGenBack, dev.totalGeneratedBack());
                }
                @Override public int recentGrantedNew(int w) {
                    return windowCount(dev.edgeIndex, w, ringGrantNew, cumGrantNew[dev.edgeIndex]);
                }
                @Override public int recentGrantedBack(int w) {
                    return windowCount(dev.edgeIndex, w, ringGrantBack, cumGrantBack[dev.edgeIndex]);
                }
                @Override public long totalGeneratedNew() { return dev.totalGeneratedNew(); }
                @Override public long totalGeneratedBack() { return dev.totalGeneratedBack(); }
                @Override public double meanAgeNew(double now) { return dev.meanAgeNew(now); }
                @Override public double meanAgeBack(double now) { return dev.meanAgeBack(now); }
                @Override public double p95AgeNew(double now) { return dev.p95AgeNew(now); }
                @Override public double p95AgeBack(double now) { return dev.p95AgeBack(now); }
                @Override public CausalTelemetry.DcContext dcContext() { return currentDc; }
            });
        }
        return views;
    }

    /**
     * IMPERFECT-mode views over the center shadow: queue/head/age/total signals come from the
     * last delivered report (frozen values; zeros/NaN ages when never reported), connectivity
     * is believedUp, recent arrivals are shadow-generation deltas, and recent grants are the
     * center's own known grants. Live device queues of down edges are never exposed here.
     * p95 ages are not part of the report snapshot (v36 does not use them) and return NaN.
     */
    private List<EdgeQueueView> buildShadowViews() {
        List<EdgeQueueView> views = new ArrayList<>(edges.size());
        for (int i = 0; i < edges.size(); i++) {
            final int pos = i;
            final CenterEdgeState st = centerStates.get(i);
            final EdgeServerDevice dev = edges.get(i);
            views.add(new EdgeQueueView() {
                @Override public int edgeIndex() { return dev.edgeIndex; }
                @Override public boolean connected() { return st.believedUp; }
                @Override public boolean observedUp() { return st.believedUp; }
                @Override public boolean downDetected() { return st.downDetected; }
                @Override public double downElapsedSeconds(double now) {
                    return st.downDetected
                            ? Math.max(0.0, now - st.downElapsedStartTick * p.decisionInterval) : 0.0;
                }
                @Override public int newCount() { return st.lastReport == null ? 0 : st.lastReport.newCount; }
                @Override public int backCount() { return st.lastReport == null ? 0 : st.lastReport.backCount; }
                @Override public Double newHeadGenTime() { return st.lastReport == null ? null : st.lastReport.headNewGen; }
                @Override public Double backHeadGenTime() { return st.lastReport == null ? null : st.lastReport.headBackGen; }
                @Override public int inFlightCount() { return st.lastReport == null ? 0 : st.lastReport.inFlight; }
                @Override public boolean hasLinkHistory() { return st.hasBelievedLinkChange; }
                @Override public double lastLinkChangeTime() {
                    return st.hasBelievedLinkChange ? st.believedLastChangeTick * p.decisionInterval : Double.NaN;
                }
                @Override public double timeSinceLinkChange(double now) {
                    return st.hasBelievedLinkChange ? now - lastLinkChangeTime() : Double.NaN;
                }
                @Override public double lastDownDuration() { return st.lastDownDurationDetected; }
                @Override public double lastUpTime() {
                    return st.lastReconnectDetectTick >= 0 ? st.lastReconnectDetectTick * p.decisionInterval : Double.NaN;
                }
                @Override public double timeSinceReconnect(double now) {
                    return Double.isNaN(lastUpTime()) ? Double.NaN : now - lastUpTime();
                }
                @Override public int recentArrivalsNew(int w) {
                    return windowCountObs(pos, w, ringObsGenNew, st.lastReport == null ? 0L : st.lastReport.genCumNew);
                }
                @Override public int recentArrivalsBack(int w) {
                    return windowCountObs(pos, w, ringObsGenBack, st.lastReport == null ? 0L : st.lastReport.genCumBack);
                }
                @Override public int recentGrantedNew(int w) {
                    return windowCount(pos, w, ringGrantNew, cumGrantNew[pos]);
                }
                @Override public int recentGrantedBack(int w) {
                    return windowCount(pos, w, ringGrantBack, cumGrantBack[pos]);
                }
                @Override public long totalGeneratedNew() { return st.lastReport == null ? 0L : st.lastReport.genCumNew; }
                @Override public long totalGeneratedBack() { return st.lastReport == null ? 0L : st.lastReport.genCumBack; }
                @Override public double meanAgeNew(double now) {
                    return (st.lastReport == null || st.lastReport.newCount == 0 || Double.isNaN(st.lastReport.meanGenNew))
                            ? Double.NaN : now - st.lastReport.meanGenNew;
                }
                @Override public double meanAgeBack(double now) {
                    return (st.lastReport == null || st.lastReport.backCount == 0 || Double.isNaN(st.lastReport.meanGenBack))
                            ? Double.NaN : now - st.lastReport.meanGenBack;
                }
                @Override public double p95AgeNew(double now) { return Double.NaN; }
                @Override public double p95AgeBack(double now) { return Double.NaN; }
                @Override public CausalTelemetry.DcContext dcContext() { return currentDc; }
            });
        }
        return views;
    }
}
