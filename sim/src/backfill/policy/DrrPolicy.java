package backfill.policy;

import java.util.List;

import backfill.SimParams;

/**
 * Deficit round-robin (Phase 4-Prep, key "drr"): implemented literally from the shared
 * Java/Python specification so both sides agree tick-for-tick. Per-tick algorithm:
 * remaining = tokens; activeCount = connected-and-hasAny edges at tick start;
 * Q = max(1, tokensAtStart / activeCount) (integer division). Rounds scan edges from the
 * persistent cursor: inactive edges zero their deficit; each active edge earns Q deficit,
 * drains up to min(deficit, remaining) from its own merged queues (generation order,
 * new+back merged via {@link SchedulingPolicy#drainEdgeMerged}), and pays what it granted.
 * The cursor advances past the last edge granted in a round. Rounds repeat until a round
 * makes no progress or the budget is exhausted. Deficit and cursor are policy-owned
 * scheduling state (like RoundRobinPolicy's cursor), never telemetry.
 */
public final class DrrPolicy implements SchedulingPolicy {

    private int[] deficit = new int[0];
    private int cursor = 0;

    @Override public String key() { return "drr"; }
    @Override public String displayName() { return "Deficit round-robin"; }
    @Override public String description() {
        return "Deficit round-robin: per-tick quantum Q = tokens/activeEdges earned as deficit, "
             + "each edge drains its merged queues oldest-first; cursor rotates past the last grantee.";
    }

    @Override
    public void allocate(double now, double tokens, List<EdgeQueueView> edges, AllocationSink sink, SimParams params) {
        int n = edges.size();
        if (n == 0) return;
        if (deficit.length != n) {
            int[] grown = new int[n];
            System.arraycopy(deficit, 0, grown, 0, Math.min(deficit.length, n));
            deficit = grown;
            cursor = Math.floorMod(cursor, n);
        }
        int remaining = (int) tokens;
        if (remaining <= 0) return;
        int remainingAtStart = remaining;
        int activeCount = 0;
        for (EdgeQueueView v : edges) {
            if (v.connected() && v.hasAny()) activeCount++;
        }
        if (activeCount == 0) return;
        int quantum = Math.max(1, remainingAtStart / activeCount);

        while (true) {
            boolean progress = false;
            int visited = 0;
            int startCursor = cursor;
            int lastGranted = -1;
            for (int k = 0; k < n; k++) {
                int i = (startCursor + k) % n;
                if (remaining <= 0) break;
                EdgeQueueView v = edges.get(i);
                if (!v.connected() || !v.hasAny()) { deficit[i] = 0; continue; }
                visited++;
                deficit[i] += quantum;
                int take = Math.min(deficit[i], remaining);
                int got = SchedulingPolicy.drainEdgeMerged(v, take, sink);
                deficit[i] -= got;
                remaining -= got;
                if (got > 0) { progress = true; lastGranted = i; }
            }
            if (lastGranted >= 0) cursor = (lastGranted + 1) % n;
            if (!progress) break;
        }
    }
}