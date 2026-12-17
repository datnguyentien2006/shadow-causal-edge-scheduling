package backfill.devices;

import java.util.ArrayDeque;
import java.util.Iterator;

import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.core.SimEvent;
import org.fog.entities.FogDevice;
import org.fog.entities.Tuple;
import org.fog.utils.FogEvents;
import org.fog.utils.NetworkUsageMonitor;

import backfill.BackfillEvents;
import backfill.data.EgressUnit;
import backfill.data.GrantPayload;
import backfill.metrics.UnitRegistry;

/**
 * An edge server that buffers data locally instead of forwarding when its link to the center is
 * down. All upstream tuple flow is intercepted here and released ONLY when the scheduling
 * controller grants it — this is the single enforcement point of the four policies inside the
 * iFogSim2 event machine.
 *
 * <p>Re-uses iFogSim2's own transmission chain: a granted unit is sent with the same
 * {@code fileSize / uplinkBandwidth} serialization and {@code uplinkLatency} propagation as the
 * stock {@code sendUpFreeLink}, and the link frees itself through the same
 * {@link FogEvents#UPDATE_NORTH_TUPLE_QUEUE} release event, so network timing stays authentic.</p>
 */
public class EdgeServerDevice extends FogDevice {

    public final int edgeIndex;

    /** Connectivity to the receiving center. */
    private boolean linkUp = true;

    /** Units generated while connected, generation-time ordered (FIFO). */
    private final ArrayDeque<EgressUnit> newQ = new ArrayDeque<>();

    /** Units accumulated while the link was down, generation-time ordered (FIFO). */
    private final ArrayDeque<EgressUnit> backQ = new ArrayDeque<>();

    /** Units currently in the transmission pipeline (granted, not yet handed to the wire). */
    private final ArrayDeque<EgressUnit> inFlight = new ArrayDeque<>();

    // ---- Phase 2 causal telemetry counters (device-owned, never policy-owned) ----
    private long genNewTotal = 0;
    private long genBackTotal = 0;
    // Running genTime sums per queue (Phase 3.5): kept in lockstep with every enqueue/dequeue
    // below so the mean-age getters are O(1). Untouched by any timing/RNG path.
    private double genTimeSumNew = 0.0;
    private double genTimeSumBack = 0.0;
    private boolean hasLinkChange = false;
    private double lastLinkChangeTime = Double.NaN;
    private double lastDownStartTime = Double.NaN;
    private double lastDownDuration = 0.0;
    private double lastUpTime = Double.NaN;

    // ---- Phase 4-Prep finite buffer / TTL (set by BackfillTopology from SimParams;
    // defaults 0/off reproduce the legacy infinite buffer exactly) ----
    private int edgeBufferCapacity = 0;
    private double packetTTLSeconds = 0.0;

    public EdgeServerDevice(String name, int edgeIndex,
                            org.fog.entities.FogDeviceCharacteristics characteristics,
                            org.cloudbus.cloudsim.VmAllocationPolicy vmAllocationPolicy,
                            java.util.List<org.cloudbus.cloudsim.Storage> storageList,
                            double schedulingInterval,
                            double uplinkBandwidth, double downlinkBandwidth,
                            double uplinkLatency, double ratePerMips) throws Exception {
        super(name, characteristics, vmAllocationPolicy, storageList, schedulingInterval,
                uplinkBandwidth, downlinkBandwidth, uplinkLatency, ratePerMips);
        this.edgeIndex = edgeIndex;
    }

    // ---------------------------------------------------------------- helpers

    public boolean isLinkUp() { return linkUp; }
    public int newCount() { return newQ.size(); }
    public int backCount() { return backQ.size(); }
    public Double newHeadTime() { return newQ.isEmpty() ? null : newQ.peekFirst().genTime; }
    public Double backHeadTime() { return backQ.isEmpty() ? null : backQ.peekFirst().genTime; }

    // ---- Phase 2 causal telemetry getters ----
    public int inFlightCount() { return inFlight.size(); }
    public long totalGeneratedNew() { return genNewTotal; }
    public long totalGeneratedBack() { return genBackTotal; }

    /** Mean generation time of queued new units (s); NaN when the queue is empty. */
    public double meanGenTimeNew() { return newQ.isEmpty() ? Double.NaN : genTimeSumNew / newQ.size(); }

    /** Mean generation time of queued accumulated units (s); NaN when the queue is empty. */
    public double meanGenTimeBack() { return backQ.isEmpty() ? Double.NaN : genTimeSumBack / backQ.size(); }

    /** Mean age (now - mean genTime) of queued new units; NaN when empty (Python twin: 0 if empty). */
    public double meanAgeNew(double now) { double m = meanGenTimeNew(); return Double.isNaN(m) ? Double.NaN : now - m; }

    /** Mean age of queued accumulated units; NaN when empty. */
    public double meanAgeBack(double now) { double m = meanGenTimeBack(); return Double.isNaN(m) ? Double.NaN : now - m; }

    /**
     * P95-style age of the new queue at {@code now}: the age of the unit at head index
     * {@code floor(0.05 * (n - 1))} (0 = head/oldest). NaN when empty. The Python twin
     * (ml/env/obs_spec.py) defines p95 identically so both sides agree bit-for-bit.
     */
    public double p95AgeNew(double now) { return p95Age(newQ, now); }

    /** P95-style age of the accumulated queue at {@code now}; NaN when empty. */
    public double p95AgeBack(double now) { return p95Age(backQ, now); }

    private static double p95Age(ArrayDeque<EgressUnit> q, double now) {
        if (q.isEmpty()) return Double.NaN;
        int skip = (int) Math.floor(0.05 * (q.size() - 1));
        Iterator<EgressUnit> it = q.iterator();
        for (int i = 0; i < skip; i++) it.next();
        return now - it.next().genTime;
    }
    public boolean hasLinkHistory() { return hasLinkChange; }
    public double lastLinkChangeTime() { return lastLinkChangeTime; }
    public double lastUpTime() { return lastUpTime; }
    public double lastDownDuration() { return lastDownDuration; }

    /** Pop the head new-data unit (SchedulerEntity only). */
    public EgressUnit popNew() {
        EgressUnit u = newQ.pollFirst();
        if (u != null) genTimeSumNew -= u.genTime;
        return u;
    }

    /** Pop the head accumulated-data unit (SchedulerEntity only). */
    public EgressUnit popBack() {
        EgressUnit u = backQ.pollFirst();
        if (u != null) genTimeSumBack -= u.genTime;
        return u;
    }

    /** Phase 4-Prep: configure this device's finite-buffer capacity and packet TTL. */
    public void setBufferLimits(int edgeBufferCapacity, double packetTTLSeconds) {
        this.edgeBufferCapacity = Math.max(0, edgeBufferCapacity);
        this.packetTTLSeconds = Math.max(0.0, packetTTLSeconds);
    }

    public int edgeBufferCapacity() { return edgeBufferCapacity; }
    public double packetTTLSeconds() { return packetTTLSeconds; }

    /**
     * Phase 4-Prep TTL expiry, called by SchedulerEntity at tick start when TTL is on.
     * Queues are generation-time ordered, so expired units (now - genTime > TTL) form a
     * prefix of each queue: pop expired heads repeatedly. Expired units are removed from
     * UnitRegistry's live map via onTtlDropped and never consume a scheduler token.
     *
     * @return total units expired across both queues this call
     */
    public int expireTTL(double now) {
        if (packetTTLSeconds <= 0.0) return 0;
        int dropped = 0;
        EgressUnit head;
        while ((head = newQ.peekFirst()) != null && now - head.genTime > packetTTLSeconds) {
            newQ.pollFirst();
            genTimeSumNew -= head.genTime;
            UnitRegistry.onTtlDropped(head, linkUp);
            dropped++;
        }
        while ((head = backQ.peekFirst()) != null && now - head.genTime > packetTTLSeconds) {
            backQ.pollFirst();
            genTimeSumBack -= head.genTime;
            UnitRegistry.onTtlDropped(head, linkUp);
            dropped++;
        }
        return dropped;
    }

    // ---- SelfTest-only mutation hooks (Phase 4-Prep Part F) ----
    // These bypass UnitRegistry accounting ON PURPOSE: they mutate the device's LIVE queues
    // so Part F can prove the blind center's shadow observations do not change until a fresh
    // report synchronizes. Never call them from production runs or policies.

    /** Test-only: remove and return the head unit of one queue (null when empty), adjusting sums. */
    public EgressUnit debugRemoveHeadForTest(boolean isNew) {
        EgressUnit u = isNew ? newQ.pollFirst() : backQ.pollFirst();
        if (u != null) {
            if (isNew) genTimeSumNew -= u.genTime; else genTimeSumBack -= u.genTime;
        }
        return u;
    }

    /** Test-only: append a unit to its queue (by its isNew flag), adjusting sums; no registry writes. */
    public void debugAddUnitForTest(EgressUnit unit) {
        if (unit == null) return;
        if (unit.isNew) { newQ.addLast(unit); genTimeSumNew += unit.genTime; }
        else { backQ.addLast(unit); genTimeSumBack += unit.genTime; }
    }

    // -------------------------------------------------------- iFogSim2 hooks

    /**
     * EGRESS INTERCEPTION. The stock FogDevice transmits here — instead, every data unit the
     * edge generates is classified (new vs. accumulated by the connectivity at generation time),
     * buffered, and accounted. Nothing is physically sent until the scheduler grants it.
     */
    @Override
    protected void sendUp(Tuple tuple) {
        EgressUnit unit = new EgressUnit(tuple, CloudSim.clock(), linkUp, edgeIndex);
        // Generation accounting always counts (a dropped unit was still generated, so
        // generated == delivered + left + dropped holds in the run summary).
        if (linkUp) genNewTotal++; else genBackTotal++;
        UnitRegistry.onGenerated(unit);
        // Phase 4-Prep finite buffer: admission is governed by queued units only
        // (newQ + backQ, not the in-flight pipeline); a full buffer drops the unit.
        if (edgeBufferCapacity > 0 && newQ.size() + backQ.size() >= edgeBufferCapacity) {
            UnitRegistry.onDropped(unit, linkUp);
            return;
        }
        (linkUp ? newQ : backQ).addLast(unit);
        if (linkUp) genTimeSumNew += unit.genTime; else genTimeSumBack += unit.genTime;
    }

    @Override
    protected void processOtherEvent(SimEvent ev) {
        if (ev.getTag() instanceof BackfillEvents tagE) {
            switch (tagE) {
                case LINK_DOWN -> setLinkState(false);
                case LINK_UP -> setLinkState(true);
                case EGRESS_GRANT -> applyGrant((GrantPayload) ev.getData());
                default -> { }
            }
            return;
        }
        super.processOtherEvent(ev);
    }

    /** Releases the next queued unit, or frees the uplink when the pipeline is empty/down. */
    @Override
    protected void updateNorthTupleQueue() {
        if (!linkUp) {
            returnGrantedUnits();
            setNorthLinkBusy(false);
            return;
        }
        if (inFlight.isEmpty()) {
            setNorthLinkBusy(false);
            return;
        }
        transmitUnit(inFlight.pollFirst());
    }

    // ---------------------------------------------------------------- internals

    private void setLinkState(boolean up) {
        if (linkUp == up) return;
        boolean wasDown = !linkUp;
        linkUp = up;
        hasLinkChange = true;
        lastLinkChangeTime = CloudSim.clock();
        if (up) {
            if (!Double.isNaN(lastDownStartTime)) { lastDownDuration = CloudSim.clock() - lastDownStartTime; }
            lastUpTime = CloudSim.clock();
        } else {
            lastDownStartTime = CloudSim.clock();
        }
        if (wasDown) {
            // reconnecting with pending data starts (or continues) a drain measurement
            UnitRegistry.onLinkChange(edgeIndex, CloudSim.clock(), true, newQ.size() + backQ.size() + inFlight.size(), false);
            if (!inFlight.isEmpty()) {
                schedule(getId(), org.cloudbus.cloudsim.core.CloudSim.getMinTimeBetweenEvents(),
                        FogEvents.UPDATE_NORTH_TUPLE_QUEUE);
            }
        } else {
            UnitRegistry.onLinkChange(edgeIndex, CloudSim.clock(), false, 0, true);
            // pipeline tail event will find the link down and return the units
        }
    }

    /** Scheduler decision executed here: queue the granted units onto the transmission pipeline. */
    private void applyGrant(GrantPayload grant) {
        if (grant.edgeIndex != edgeIndex) return; // defensive: wrong routing
        if (!linkUp) {
            // Should not happen (policies never grant to disconnected edges): restore silently.
            // The busy-flag invariant (busy => pending release event) is left untouched so the
            // pending release event cleans up consistently.
            for (int i = grant.units.size() - 1; i >= 0; i--) {
                EgressUnit unit = grant.units.get(i);
                (unit.isNew ? newQ : backQ).addFirst(unit);
                if (unit.isNew) { genTimeSumNew += unit.genTime; } else { genTimeSumBack += unit.genTime; }
            }
            return;
        }
        for (EgressUnit unit : grant.units) {
            inFlight.addLast(unit);
        }
        if (!isNorthLinkBusy()) {
            updateNorthTupleQueue();
        }
    }

    /** Same wire semantics as the stock sendUpFreeLink, incl. network-usage accounting. */
    private void transmitUnit(EgressUnit unit) {
        double networkDelay = unit.fileSize() / getUplinkBandwidth();
        setNorthLinkBusy(true);
        NetworkUsageMonitor.sendingTuple(getUplinkLatency(), unit.fileSize());
        send(getId(), networkDelay, FogEvents.UPDATE_NORTH_TUPLE_QUEUE);
        send(getParentId(), networkDelay + getUplinkLatency(), FogEvents.TUPLE_ARRIVAL, unit.tuple);
    }

    /** On link loss: hand granted-but-unsent units back to their generation queues, preserving order. */
    private void returnGrantedUnits() {
        while (!inFlight.isEmpty()) {
            EgressUnit unit = inFlight.pollLast();
            (unit.isNew ? newQ : backQ).addFirst(unit);
            if (unit.isNew) { genTimeSumNew += unit.genTime; } else { genTimeSumBack += unit.genTime; }
        }
    }
}
