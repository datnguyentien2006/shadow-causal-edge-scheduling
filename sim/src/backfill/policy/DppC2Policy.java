package backfill.policy;

import java.util.List;

import backfill.SimParams;

/**
 * DPP-C2 policy (Phase 4-Train-C Step 1B, key "dpp_c2"): per allocate call computes the
 * DPP-buf share s(t) EXACTLY as the Python eval_c2baselines.DppC2Policy (pressure logic
 * copied from eval_p4diag.DppBufPolicy): over connected views,
 *   sqn = sum newCount, sqb = sum backCount,
 *   age_n = max(now - newHead), age_b = max(now - backHead)   (0 when no heads)
 *   max_occ = max(backCount/cap) over connected views with cap > 0
 *             (cap = params.edgeBufferCapacity; static config, same in Java/Python)
 *   p_new  = sqn/1200 + log1p(age_n)
 *   p_back = sqb/1200 + log1p(age_b) + 5.0*max_occ
 *   s = clip(p_back/(p_back+p_new+1e-9), 0.05, 1.0) if p_back+p_new > 0 else 0.05
 * then sets ParamEdgePolicy statics (s, betaOccProp, betaAgeProp) and delegates to the
 * C2 allocator. Beta props: backfill.dppC2BetaOcc (default 0.0),
 * backfill.dppC2BetaAge (default 0.75), read per call. No SimParams fields used.
 */
public final class DppC2Policy implements SchedulingPolicy {

    @Override public String key() { return "dpp_c2"; }
    @Override public String displayName() { return "DPP-C2 (DPP share via C2 allocator)"; }
    @Override public String description() {
        return "Per-tick DPP-buf pressure share s(t) (clip [0.05,1]) used as rb_t, with "
             + "betaOcc/betaAge from -Dbackfill.dppC2* props; allocation delegated to param_edge C2.";
    }

    private static volatile double lastShare = 0.0;
    private static volatile double lastBo = 0.0;
    private static volatile double lastBa = 0.75;

    /** Last computed DPP share s(t) (reporting only; 0.0 before first allocate). */
    public double lastShare() { return lastShare; }
    /** Beta props as last applied (reporting only). */
    public double betaOccProp() { return lastBo; }
    public double betaAgeProp() { return lastBa; }

    @Override
    public void allocate(double now, double tokens, List<EdgeQueueView> edges, AllocationSink sink, SimParams params) {
        double s = dppShare(now, edges, params);
        lastShare = s;
        lastBo = Float.parseFloat(System.getProperty("backfill.dppC2BetaOcc", "0.0"));
        lastBa = Float.parseFloat(System.getProperty("backfill.dppC2BetaAge", "0.75"));
        ParamEdgePolicy.setRb((float) s);
        ParamEdgePolicy.setBetaOcc((float) lastBo);
        ParamEdgePolicy.setBetaAge((float) lastBa);
        new ParamEdgePolicy().allocate(now, tokens, edges, sink, params);
    }

    private static double dppShare(double now, List<EdgeQueueView> edges, SimParams params) {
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
        double pNew = sqn / 1200.0 + Math.log1p(Math.max(0.0, ageN));
        double pBack = sqb / 1200.0 + Math.log1p(Math.max(0.0, ageB)) + 5.0 * maxOcc;
        double sum = pBack + pNew;
        if (sum <= 0.0) return 0.05;
        double s = pBack / (sum + 1e-9);
        return Math.max(0.05, Math.min(1.0, s));
    }
}
