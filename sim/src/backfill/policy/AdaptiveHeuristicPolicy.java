package backfill.policy;

import java.util.List;

import backfill.SimParams;

/**
 * AdaptiveHeuristicPolicy ("adaptive") — causal rule-based baseline (D10).
 * Translates the condition -> policy guidance of the original report (Table 5 /
 * TECHNICAL_SPEC 7.11) into online rules over ONLY causal telemetry:
 * estimated load rhoHat from windowed arrivals (never SimParams.loadFactor),
 * queue sizes, head ages and backlog pressure.
 *
 * Rules per tick (tokens = budget):
 *   total connected backlog == 0            -> FIFO (oldest-first, both queues)
 *   rhoHat >= 1.00 (overload)               -> new-first style: 5% of budget reserved for backlog, rest fresh
 *   oldest backlog age > 60 s OR backlog > 20*tokens -> FIFO (backlog-urgent)
 *   rhoHat >= 0.85 (high load / skewed)     -> rate-limit style: 50% of budget reserved for backlog
 *   rhoHat >= 0.60 (moderate, balanced)     -> round-robin (delegate, cursor state as in RR baseline)
 *   else (low load)                         -> rate-limit style: 50% reserved for backlog
 * rhoHat = (arrivals in last 1 s over all edges) / (ticks-in-1s * tokens).
 */
public class AdaptiveHeuristicPolicy implements SchedulingPolicy {

    private final RoundRobinPolicy rr = new RoundRobinPolicy();

    @Override public String key() { return "adaptive"; }
    @Override public String displayName() { return "Adaptive heuristic (causal)"; }
    @Override public String description() {
        return "Causal rule switch: rhoHat from windowed arrivals + backlog age/pressure "
             + "selects fifo / round-robin / rate-limit-50 / newfirst-5 per tick.";
    }

    @Override
    public void allocate(double now, double tokens, List<EdgeQueueView> edges, AllocationSink sink, SimParams params) {
        int tok = (int) tokens;
        if (tok <= 0) return;
        double dt = params.decisionInterval;
        int w1 = Math.max(1, (int) Math.round(1.0 / dt));
        long arr1s = 0;
        long totBackConn = 0;
        double oldestBackAge = 0.0;
        for (EdgeQueueView v : edges) {
            arr1s += v.recentArrivalsNew(w1) + v.recentArrivalsBack(w1);
            if (v.connected()) totBackConn += v.backCount();
            Double tb = v.backHeadGenTime();
            if (tb != null) oldestBackAge = Math.max(oldestBackAge, now - tb);
        }
        double rhoHat = (double) arr1s / Math.max(1.0, (double) w1 * tok);
        if (totBackConn == 0) {
            SchedulingPolicy.drainOldestGlobal(edges, sink, tok, Queue.BOTH);
            return;
        }
        if (rhoHat >= 1.00) {
            reserveThenNew(edges, sink, tok, (int) Math.ceil(0.05 * tok));
        } else if (oldestBackAge > 60.0 || totBackConn > 20L * tok) {
            SchedulingPolicy.drainOldestGlobal(edges, sink, tok, Queue.BOTH);
        } else if (rhoHat >= 0.85) {
            reserveThenNew(edges, sink, tok, (int) Math.round(0.50 * tok));
        } else if (rhoHat >= 0.60) {
            rr.allocate(now, tokens, edges, sink, params);
        } else {
            reserveThenNew(edges, sink, tok, (int) Math.round(0.50 * tok));
        }
    }

    private static void reserveThenNew(List<EdgeQueueView> edges, AllocationSink sink, int tok, int backQuota) {
        int q = Math.min(Math.max(0, backQuota), tok);
        int grantedBack = SchedulingPolicy.drainOldestGlobal(edges, sink, q, Queue.BACK);
        int remaining = tok - grantedBack;
        if (remaining > 0) SchedulingPolicy.drainOldestGlobal(edges, sink, remaining, Queue.NEW);
    }
}
