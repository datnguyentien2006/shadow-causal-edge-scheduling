package backfill.policy;

import java.util.List;

import backfill.SimParams;

/**
 * Proportional rate-limit (Phase 4-Prep): like {@link RateLimitPolicy} (reserve the backfill
 * share first, leftover budget to new data in global generation order) but the reserved share
 * is computed from the CURRENT tick's token budget argument {@code tokens} — never from the
 * nominal constant-mode budget: reserved = round(factor * tokensNow), capped at tokensNow.
 * The factor is fixed per instance by the factory ({@link #of(double)} / constructor):
 * 0.25 -> key "rl_25", 0.50 -> "rl_50", 0.75 -> "rl_75". At the synthetic constant budget
 * (120 tokens) rl_50 coincides with the legacy ratelimit policy (60/tick).
 */
public final class ProportionalRatePolicy implements SchedulingPolicy {

    private final double factor;
    private final String key;

    public ProportionalRatePolicy(double factor) {
        if (!(factor >= 0.0 && factor <= 1.0)) {
            throw new IllegalArgumentException("proportional rate factor must be in [0, 1], got " + factor);
        }
        this.factor = factor;
        this.key = "rl_" + Math.round(factor * 100.0);
    }

    /** Factory on the reserved-backfill fraction of the current tick budget. */
    public static ProportionalRatePolicy of(double factor) {
        return new ProportionalRatePolicy(factor);
    }

    public double factor() { return factor; }

    @Override public String key() { return key; }
    @Override public String displayName() { return "Proportional rate-limit (" + Math.round(factor * 100) + "%)"; }
    @Override public String description() {
        return "Backfill reserves round(" + factor + " x tokensNow) of the CURRENT tick budget "
             + "(reserve-back-then-new); unused reservation flows to fresh data (oldest first).";
    }

    @Override
    public void allocate(double now, double tokens, List<EdgeQueueView> edges, AllocationSink sink, SimParams params) {
        int tok = (int) tokens;
        if (tok <= 0) return;
        int reservedBack = Math.min((int) Math.round(factor * tok), tok);
        int grantedBack = SchedulingPolicy.drainOldestGlobal(edges, sink, reservedBack, Queue.BACK);
        int remaining = tok - grantedBack;
        if (remaining > 0) {
            SchedulingPolicy.drainOldestGlobal(edges, sink, remaining, Queue.NEW);
        }
    }
}