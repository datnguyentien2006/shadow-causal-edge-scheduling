package backfill.policy;

/**
 * The state snapshot one policy sees per decision tick. For each edge server:
 * connectivity, the size of both queues, and the generation time of the head unit
 * (null when the queue is empty). Policies may only make decisions from this view
 * plus their own configuration; execution goes exclusively through the
 * {@link AllocationSink} handed to {@link SchedulingPolicy#allocate}.
 *
 * <p>Phase 2 causal telemetry (default methods, so existing implementations and the
 * four baseline policies compile and behave identically): every added signal is a
 * strictly causal function of events at or before the current tick (queue counts,
 * in-flight pipeline, link-transition history, windowed arrival/grant counters
 * maintained by the device/scheduler — never inside policy instances). Future
 * arrivals, future outage times and ground-truth parameters (load factor etc.)
 * are deliberately NOT reachable through this interface.</p>
 */
public interface EdgeQueueView {

    int edgeIndex();

    /** true = the edge's link to the center is up at this tick. Disconnected edges must never be granted. */
    boolean connected();

    /** Units stored that were generated while connected ("new data"). */
    int newCount();

    /** Units accumulated while the link was down ("accumulated data" / backfill backlog). */
    int backCount();

    /** Generation time of the head new-data unit, or null if the queue is empty. */
    Double newHeadGenTime();

    /** Generation time of the head accumulated-data unit, or null if the queue is empty. */
    Double backHeadGenTime();

    default boolean hasAny() { return newCount() + backCount() > 0; }

    // ---- Phase 2 causal telemetry (defaults = inert/sentinel) ----

    /** Units granted but not yet handed to the wire (in the north pipeline). 0 if untracked. */
    default int inFlightCount() { return 0; }

    /** true once the link has changed state at least once (sentinel companion for the times below). */
    default boolean hasLinkHistory() { return false; }

    /** Most recent link-transition time (s), or NaN if {@link #hasLinkHistory()} is false. */
    default double lastLinkChangeTime() { return Double.NaN; }

    /** Seconds since the most recent link transition at {@code now}; NaN if no transition yet. */
    default double timeSinceLinkChange(double now) { return Double.NaN; }

    /** Duration (s) of the most recently COMPLETED down-spell; 0 if none completed yet. */
    default double lastDownDuration() { return 0.0; }

    /** Most recent link-UP transition time (s), or NaN if never reconnected. */
    default double lastUpTime() { return Double.NaN; }

    /** Seconds since the most recent reconnect at {@code now}; NaN sentinel if never. */
    default double timeSinceReconnect(double now) { return Double.NaN; }

    /** Units generated into Qn during the last {@code windowTicks} ticks (causal window). */
    default int recentArrivalsNew(int windowTicks) { return 0; }

    /** Units generated into Qb during the last {@code windowTicks} ticks. */
    default int recentArrivalsBack(int windowTicks) { return 0; }

    /** Units granted from Qn during the last {@code windowTicks} ticks (own past actions). */
    default int recentGrantedNew(int windowTicks) { return 0; }

    /** Units granted from Qb during the last {@code windowTicks} ticks. */
    default int recentGrantedBack(int windowTicks) { return 0; }

    /** Cumulative units ever generated into Qn on this edge. */
    default long totalGeneratedNew() { return 0; }

    /** Cumulative units ever generated into Qb on this edge. */
    default long totalGeneratedBack() { return 0; }

    // ---- Phase 3.5 age statistics (defaults = inert sentinel NaN until SchedulerEntity overrides) ----

    /** Mean age (s) over all queued new-data units at {@code now}; NaN if the queue is empty/untracked. */
    default double meanAgeNew(double now) { return Double.NaN; }

    /** Mean age (s) over all queued accumulated-data units at {@code now}; NaN if empty/untracked. */
    default double meanAgeBack(double now) { return Double.NaN; }

    /** P95-style age (s) of the new queue at {@code now}: age of the unit at head index
     *  floor(0.05*(n-1)) (see EdgeServerDevice); NaN if empty/untracked. */
    default double p95AgeNew(double now) { return Double.NaN; }

    /** P95-style age (s) of the accumulated queue at {@code now}; NaN if empty/untracked. */
    default double p95AgeBack(double now) { return Double.NaN; }

    // ---- Phase 4-Prep blind-center (v36) observed-up / down-detected signals ----

    /** true if the edge counts as OBSERVED-UP for this tick: live link up in IDEAL mode,
     *  believed-up (fresh up-report) in IMPERFECT mode. Defaults to {@link #connected()}. */
    default boolean observedUp() { return connected(); }

    /** true if the center has DETECTED this edge as down at this tick. IDEAL: exactly
     *  {@code !connected()}. IMPERFECT (shadow views): no fresh up-report within 1.0 s, or an
     *  up=false report just arrived. Defaults to {@code !connected()}. */
    default boolean downDetected() { return !connected(); }

    /** Seconds since this edge became down-detected at {@code now}; 0 if not down-detected.
     *  IDEAL default derives from the live link-change time; shadow views override with the
     *  detected-down start tick. */
    default double downElapsedSeconds(double now) {
        if (connected()) return 0.0;
        double since = timeSinceLinkChange(now);
        return Double.isNaN(since) ? 0.0 : Math.max(0.0, since);
    }

    /** Scheduler-built center-supply / pressure context for this tick (Phase 3.5), or null if
     *  untracked. SchedulerEntity views override this with the tick-start snapshot; policies that
     *  call CausalTelemetry.extract without an explicit DcContext pick it up from here. */
    default CausalTelemetry.DcContext dcContext() { return null; }
}