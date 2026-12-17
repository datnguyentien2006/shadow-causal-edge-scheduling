package backfill.policy;

import java.util.List;

import backfill.SimParams;

/**
 * Lyapunov DPP policy (Phase 4-Train-B Step-0/1, key "lyapunov_dpp"): Java mirror of
 * the Python eval_p4prep.LyapunovDPPPolicy.allocate, copied exactly (same pressure
 * ratio as DppBufPolicy but WITHOUT the 5*max_occ buffer term):
 *   connected views only; sqn/sqb sums; age_n/age_b = max head ages; C = 1200;
 *   p_new = sqn/C + log1p(age_n); p_back = sqb/C + log1p(age_b);
 *   s = clip(p_back/(p_back+p_new+1e-9), 0.05, 1.0) if sum > 0 else 0.05;
 *   q = min(floor(s*tok+0.5), tok); drain BACK q, then NEW remainder.
 */
public final class LyapunovDppPolicy implements SchedulingPolicy {

    @Override public String key() { return "lyapunov_dpp"; }
    @Override public String displayName() { return "Lyapunov DPP (Java mirror)"; }
    @Override public String description() {
        return "Lyapunov drift-plus-penalty proportional controller: backfill share from the "
             + "pressure ratio (no buffer-occupancy term); reserve-then-new (Java mirror of eval_p4prep).";
    }

    @Override
    public void allocate(double now, double tokens, List<EdgeQueueView> edges, AllocationSink sink, SimParams params) {
        int tok = (int) tokens;
        if (tok <= 0) return;
        long sqn = 0, sqb = 0;
        double ageN = 0.0, ageB = 0.0;
        for (EdgeQueueView v : edges) {
            if (!v.connected()) continue;
            sqn += v.newCount();
            sqb += v.backCount();
            Double tn = v.newHeadGenTime();
            if (tn != null) ageN = Math.max(ageN, now - tn);
            Double tb = v.backHeadGenTime();
            if (tb != null) ageB = Math.max(ageB, now - tb);
        }
        double pNew = sqn / 1200.0 + Math.log1p(ageN);
        double pBack = sqb / 1200.0 + Math.log1p(ageB);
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
