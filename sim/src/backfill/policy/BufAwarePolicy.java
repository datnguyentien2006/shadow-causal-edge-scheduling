package backfill.policy;

import java.util.ArrayList;
import java.util.List;

import backfill.SimParams;

/**
 * Buffer-aware backfill policy (Phase 4-Diag, key "bufaware"): implemented literally from
 * the shared Java/Python specification so both sides agree tick-for-tick. Per-tick
 * algorithm:
 * <ol>
 *   <li>quota = min(tokens, round(0.5 * tokens)) — the backfill reservation for this tick;</li>
 *   <li>order the CONNECTED edges with backCount &gt; 0 by occupancy descending
 *       (occ = backCount / edgeBufferCapacity when capacity &gt; 0, else occ = backCount),
 *       ties broken by edgeIndex ascending;</li>
 *   <li>grant BACK units per edge in that order, up to the quota (each take read from the
 *       live view immediately before granting, so it never exceeds the queued backlog);</li>
 *   <li>spend every remaining token on NEW data in global generation order
 *       ({@link SchedulingPolicy#drainOldestGlobal}).</li>
 * </ol>
 * Stateless across ticks (occupancy order is recomputed from the live views each tick);
 * never grants to a disconnected edge; total granted never exceeds the tick budget.
 */
public final class BufAwarePolicy implements SchedulingPolicy {

    @Override public String key() { return "bufaware"; }
    @Override public String displayName() { return "Buffer-aware (50% quota, occupancy order)"; }
    @Override public String description() {
        return "Backfill quota = 50% of the tick budget, drained from the most buffer-occupied "
             + "connected edges first (add_policy occupancy order); remainder goes to new data oldest-first.";
    }

    private record Scored(EdgeQueueView view, double occupancy) { }

    @Override
    public void allocate(double now, double tokens, List<EdgeQueueView> edges, AllocationSink sink, SimParams params) {
        int tok = (int) tokens;
        if (tok <= 0) return;
        int quota = Math.min(tok, (int) Math.round(0.5 * tok));
        int cap = params.edgeBufferCapacity;

        List<Scored> order = new ArrayList<>();
        for (EdgeQueueView v : edges) {
            if (!v.connected() || v.backCount() <= 0) continue;
            double occ = cap > 0 ? (double) v.backCount() / (double) cap : (double) v.backCount();
            order.add(new Scored(v, occ));
        }
        order.sort((a, b) -> {
            int c = Double.compare(b.occupancy(), a.occupancy());   // occupancy desc
            return c != 0 ? c : Integer.compare(a.view().edgeIndex(), b.view().edgeIndex());
        });

        int granted = 0;
        int quotaLeft = quota;
        for (Scored s : order) {
            if (quotaLeft <= 0) break;
            // Live read immediately before granting: backCount only shrinks as we grant,
            // and each edge appears once, so take never exceeds the queued backlog.
            int take = Math.min(s.view().backCount(), quotaLeft);
            if (take > 0) {
                sink.grant(s.view().edgeIndex(), false, take);
                granted += take;
                quotaLeft -= take;
            }
        }
        int remaining = tok - granted;
        if (remaining > 0) {
            SchedulingPolicy.drainOldestGlobal(edges, sink, remaining, SchedulingPolicy.Queue.NEW);
        }
    }
}