package backfill.policy;

import java.util.List;

import backfill.SimParams;

/**
 * Buffer-aware DPP policy (Phase 4-Train-B Step-0/1, key "dpp_buf_fixed"): Java mirror of
 * the Python eval_p4diag.DppBufPolicy.allocate, copied exactly:
 *   connected views only; sqn/sqb queue sums; age_n/age_b = max head ages;
 *   max_occ = max(backCount/cap) over connected views, cap = params.edgeBufferCapacity
 *   (static config, same value as the Python v.sim cap source);
 *   C = 1200; p_new = sqn/C + log1p(age_n);
 *   p_back = sqb/C + log1p(age_b) + 5.0*max_occ;
 *   s = clip(p_back/(p_back+p_new+1e-9), 0.05, 1.0) if sum > 0 else 0.05;
 *   q = min(floor(s*tok+0.5), tok); drain BACK q, then NEW remainder.
 * Mirror fidelity notes: Python reads cap per view via v.sim.edge_buffer_capacity
 * (one static config value for the episode); Java reads the single
 * params.edgeBufferCapacity — identical value in both harnesses. Ages use the same
 * max(0-init) accumulation as Python, so log1p arguments stay >= 0.
 */
public final class DppBufPolicy implements SchedulingPolicy {

    @Override public String key() { return "dpp_buf_fixed"; }
    @Override public String displayName() { return "DPP-buf (fixed, Java mirror)"; }
    @Override public String description() {
        return "Buffer-aware Lyapunov DPP: backfill share from pressure ratio incl. 5*max back-occupancy; "
             + "reserve-then-new allocation (Java mirror of eval_p4diag DppBufPolicy).";
    }

    @Override
    public void allocate(double now, double tokens, List<EdgeQueueView> edges, AllocationSink sink, SimParams params) {
        int tok = (int) tokens;
        if (tok <= 0) return;
        long sqn = 0, sqb = 0;
        double ageN = 0.0, ageB = 0.0, maxOcc = 0.0;
        int cap = params.edgeBufferCapacity;
        for (EdgeQueueView v : edges) {
            if (!v.connected()) continue;
            sqn += v.newCount();
            sqb += v.backCount();
            Double tn = v.newHeadGenTime();
            if (tn != null) ageN = Math.max(ageN, now - tn);
            Double tb = v.backHeadGenTime();
            if (tb != null) ageB = Math.max(ageB, now - tb);
            if (cap > 0) maxOcc = Math.max(maxOcc, (double) v.backCount() / (double) cap);
        }
        double pNew = sqn / 1200.0 + Math.log1p(ageN);
        double pBack = sqb / 1200.0 + Math.log1p(ageB) + 5.0 * maxOcc;
        double s = (pBack + pNew) > 0.0
                ? Math.max(0.05, Math.min(1.0, pBack / (pBack + pNew + 1e-9)))
                : 0.05;
        int q = Math.min((int) Math.floor(s * tok + 0.5), tok);
        int gb = SchedulingPolicy.drainOldestGlobal(edges, sink, q, SchedulingPolicy.Queue.BACK);
        int rem = tok - gb;
        if (rem > 0) {
            SchedulingPolicy.drainOldestGlobal(edges, sink, rem, SchedulingPolicy.Queue.NEW);
        }
    }
}