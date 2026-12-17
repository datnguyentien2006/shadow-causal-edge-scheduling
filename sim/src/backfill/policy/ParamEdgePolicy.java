package backfill.policy;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import backfill.SimParams;

/**
 * Parametric edge policy (Phase 4-Duel, key "param_edge"): implemented literally from the
 * shared Java/Python specification so both sides agree tick-for-tick. Per-tick algorithm:
 *   tok = (int) tokens; if tok <= 0 return.
 *   quota = min(tok, floor(rb*tok + 0.5))   [clamped to >= 0 for invalid props only]
 *   candidates = connected edges with backCount > 0 (views as given; snapshot at tick start)
 *   w_i = 1.0 + betaOcc*20.0*occ_i^4 + betaAge*log1p(age_b_i)/4.0
 *     (additive decoupling, Train-A3: bo=ba=0 gives uniform weights w_i=1, backward compatible)
 *     occ_i = backCount_i/edgeBufferCapacity if capacity > 0 else backCount_i/1200.0
 *     age_b_i = now - headBackGenTime_i (0 if null)
 *   alloc_i: quota split proportionally to w_i (largest-remainder: floor, then +1 by
 *     fractional part desc, tie edgeIndex asc), capped per edge at backCount_i, single pass;
 *     if all weights are 0 (degenerate), fall back to equal weights w_i = 1.
 *   Phase 1: grant BACK alloc_i per candidate via the sink (live views decrement naturally).
 *   Phase 2 (Candidate 2, Train-A4): NEW allocated proportionally over connected edges
 *     with newCount > 0 by wNew = (1.0 + 4.0*ageN) + betaOcc*40.0*occ^4, where
 *     occ = (newCount+backCount)/edgeBufferCapacity if capacity > 0 else 0 and
 *     ageN = now - newHeadGenTime (0 if null); same largest-remainder/cap pattern capped
 *     at newCount, leftover rolls over to global-oldest NEW drain.
 *   Phase 3: BACK spillover via drainOldestGlobal(BACK, remaining) if NEW is exhausted.
 * Params are JVM-wide statics set from system properties by RunMain
 * (-Dbackfill.paramEdgeRb / -Dbackfill.paramEdgeBetaOcc / -Dbackfill.paramEdgeBetaAge;
 * defaults rb=0.5, betaOcc=0, betaAge=0) so every byKey("param_edge") instance in this
 * JVM shares them. No SimParams fields are used for these knobs.
 */
public final class ParamEdgePolicy implements SchedulingPolicy {

    private static volatile float rb = 0.5f;
    private static volatile float betaOcc = 0.0f;
    private static volatile float betaAge = 0.0f;

    public static void setRb(float v) { rb = v; }
    public static void setBetaOcc(float v) { betaOcc = v; }
    public static void setBetaAge(float v) { betaAge = v; }
    public static float rb() { return rb; }
    public static float betaOcc() { return betaOcc; }
    public static float betaAge() { return betaAge; }

    @Override public String key() { return "param_edge"; }
    @Override public String displayName() { return "Parametric edge (rb/betaOcc/betaAge)"; }
    @Override public String description() {
        return "Parametric backfill split: quota = rb*tokens allocated across backlog edges "
             + "proportionally to w = 1 + betaOcc*20*occ^4 + betaAge*log1p(age)/4 (largest-remainder, "
             + "capped per edge); remainder to new data by (1+4*ageN)+betaOcc*40*totalOcc^4 "
             + "proportional allocation (C2), then backfill spillover.";
    }

    private record Cand(EdgeQueueView view, int backCount, double weight) { }

    @Override
    public void allocate(double now, double tokens, List<EdgeQueueView> edges, AllocationSink sink, SimParams params) {
        int tok = (int) tokens;
        if (tok <= 0) return;
        int quota = Math.max(0, Math.min(tok, (int) Math.floor(rb * tok + 0.5)));

        int cap = params.edgeBufferCapacity;
        List<Cand> cands = new ArrayList<>();
        double totalW = 0.0;
        for (EdgeQueueView v : edges) {
            if (!v.connected() || v.backCount() <= 0) continue;
            int bc = v.backCount();
            double occ = cap > 0 ? (double) bc / (double) cap : (double) bc / 1200.0;
            Double head = v.backHeadGenTime();
            double ageB = head == null ? 0.0 : Math.max(0.0, now - head);
            double w = 1.0 + betaOcc * 20.0 * occ * occ * occ * occ + betaAge * Math.log1p(ageB) / 4.0;
            cands.add(new Cand(v, bc, w));
            totalW += w;
        }
        // No early exit on empty backfill candidates (parity fix #2, Train-A4): with
        // cands empty, Phase 1 below is a no-op (grantedBack stays 0) and execution falls
        // through to the C2 NEW phase with left2 = tok, mirroring the Python twin.
        // (The legacy drainOldestGlobal early exit diverged once C2 landed.)
        if (!cands.isEmpty() && totalW <= 0.0) { // degenerate weights: equal split (documented fallback)
            List<Cand> eq = new ArrayList<>(cands.size());
            for (Cand c : cands) eq.add(new Cand(c.view(), c.backCount(), 1.0));
            cands = eq;
            totalW = cands.size();
        }

        int n = cands.size();
        int[] alloc = new int[n];
        double[] frac = new double[n];
        int used = 0;
        for (int i = 0; i < n; i++) {
            double raw = quota * cands.get(i).weight() / totalW;
            int fl = (int) Math.floor(raw);
            frac[i] = raw - fl;
            alloc[i] = Math.min(fl, cands.get(i).backCount());
            used += alloc[i];
        }
        int rem = quota - used;
        if (rem > 0) {
            Integer[] order = new Integer[n];
            for (int i = 0; i < n; i++) order[i] = i;
            final List<Cand> candsF = cands;
            Arrays.sort(order, (a, b) -> {
                int c = Double.compare(frac[b], frac[a]);
                return c != 0 ? c : Integer.compare(candsF.get(a).view().edgeIndex(), candsF.get(b).view().edgeIndex());
            });
            for (int idx : order) {
                if (rem <= 0) break;
                if (alloc[idx] < cands.get(idx).backCount()) { alloc[idx]++; rem--; }
            }
        }

        int grantedBack = 0;
        for (int i = 0; i < n; i++) {
            if (alloc[i] > 0) {
                sink.grant(cands.get(i).view().edgeIndex(), false, alloc[i]);
                grantedBack += alloc[i];
            }
        }
        int grantedNew = 0;
        int left2 = tok - grantedBack;
        if (left2 > 0) grantedNew = allocateNewC2(now, left2, edges, sink, cap);
        int remaining = tok - grantedBack - grantedNew;
        if (remaining > 0) {
            SchedulingPolicy.drainOldestGlobal(edges, sink, remaining, SchedulingPolicy.Queue.BACK);
        }
    }

    private record NewCand(EdgeQueueView view, int newCount, double weight, double headTime) { }

    /**
     * Phase 2 (Candidate 2, Train-A4): NEW allocation proportional to
     * wNew = (1.0 + 4.0*ageN) + betaOcc*40.0*occ^4 over connected edges with
     * newCount > 0, where occ = (newCount+backCount)/edgeBufferCapacity if capacity > 0
     * else 0.0, and ageN = now - newHeadGenTime (0 if null). Largest-remainder exactly as
     * Phase 1 (floor, cap at newCount, remainder +1 pass by fractional part desc then
     * edgeIndex asc); leftover rolls over via SNAPSHOT-FILL: candidates ordered by
     * (snapshot headTime asc, edgeIndex asc) are granted bulk min(remaining_i, left) from
     * their tick-start snapshot counts. This mirrors the Python twin heap-merge on frozen
     * snapshot heads; the legacy drainOldestGlobal rollover rescans live heads and
     * diverged (parity delivNew java=507717 vs twin=507709). With no NEW candidates this
     * is exactly the legacy drainOldestGlobal(NEW) behaviour.
     *
     * @return units actually granted (proportional + rollover)
     */
    private int allocateNewC2(double now, int remTokens, List<EdgeQueueView> edges, AllocationSink sink, int cap) {
        List<NewCand> ncands = new ArrayList<>();
        double totalW = 0.0;
        for (EdgeQueueView v : edges) {
            if (!v.connected() || v.newCount() <= 0) continue;
            int nc = v.newCount();
            double occ = cap > 0 ? (double) (nc + v.backCount()) / (double) cap : 0.0;
            Double head = v.newHeadGenTime();
            double ageN = head == null ? 0.0 : Math.max(0.0, now - head);
            double wNew = (1.0 + 4.0 * ageN) + betaOcc * 40.0 * occ * occ * occ * occ;
            // head is non-null here (newCount > 0); +inf guard only for defensive safety.
            double headTime = head == null ? Double.POSITIVE_INFINITY : head;
            ncands.add(new NewCand(v, nc, wNew, headTime));
            totalW += wNew;
        }
        if (ncands.isEmpty()) {
            return SchedulingPolicy.drainOldestGlobal(edges, sink, remTokens, SchedulingPolicy.Queue.NEW);
        }
        if (totalW <= 0.0) { // degenerate weights (invalid props only): equal split
            List<NewCand> eq = new ArrayList<>(ncands.size());
            for (NewCand c : ncands) eq.add(new NewCand(c.view(), c.newCount(), 1.0, c.headTime()));
            ncands = eq;
            totalW = ncands.size();
        }

        int m = ncands.size();
        int[] alloc = new int[m];
        double[] frac = new double[m];
        int used = 0;
        for (int i = 0; i < m; i++) {
            double raw = remTokens * ncands.get(i).weight() / totalW;
            int fl = (int) Math.floor(raw);
            frac[i] = raw - fl;
            alloc[i] = Math.min(fl, ncands.get(i).newCount());
            used += alloc[i];
        }
        int rem = remTokens - used;
        if (rem > 0) {
            Integer[] order = new Integer[m];
            for (int i = 0; i < m; i++) order[i] = i;
            final List<NewCand> ncF = ncands;
            Arrays.sort(order, (a, b) -> {
                int c = Double.compare(frac[b], frac[a]);
                return c != 0 ? c : Integer.compare(ncF.get(a).view().edgeIndex(), ncF.get(b).view().edgeIndex());
            });
            for (int idx : order) {
                if (rem <= 0) break;
                if (alloc[idx] < ncands.get(idx).newCount()) { alloc[idx]++; rem--; }
            }
        }

        int granted = 0;
        for (int i = 0; i < m; i++) {
            if (alloc[i] > 0) {
                sink.grant(ncands.get(i).view().edgeIndex(), true, alloc[i]);
                granted += alloc[i];
            }
        }
        int left = remTokens - granted;
        if (left > 0) {
            // Snapshot-fill rollover (see javadoc): bulk grants from the tick-start
            // snapshot in (headTime asc, edgeIndex asc) order.
            Integer[] fillOrder = new Integer[m];
            for (int i = 0; i < m; i++) fillOrder[i] = i;
            final List<NewCand> ncFill = ncands;
            Arrays.sort(fillOrder, (a, b) -> {
                int c = Double.compare(ncFill.get(a).headTime(), ncFill.get(b).headTime());
                return c != 0 ? c : Integer.compare(ncFill.get(a).view().edgeIndex(), ncFill.get(b).view().edgeIndex());
            });
            for (int idx : fillOrder) {
                if (left <= 0) break;
                int g = Math.min(ncands.get(idx).newCount() - alloc[idx], left);
                if (g > 0) {
                    sink.grant(ncands.get(idx).view().edgeIndex(), true, g);
                    granted += g;
                    left -= g;
                }
            }
        }
        return granted;
    }
}
