package backfill.policy;

import java.util.List;

import backfill.SimParams;

/**
 * Tuned heuristic policy (Phase 4-Train-B Step-0/1, key "tuned_v3"): Java mirror of
 * the Python eval_p4prep.TunedHeuristicPolicy with the BEST_TUNED_V3 constants
 * rho_lo=0.5, rho_hi=0.9, back_age_hi=30.0 (results/rl/tuned_best_config_v3.txt
 * = tuned:0.5:0.9:30.0). Branch logic copied exactly:
 *   w1 = max(1, round(1/dt)) [Java Math.round; Python round() coincides at dt=0.1]
 *   arr = sum over ALL views of recentArrivalsNew(w1)+recentArrivalsBack(w1)
 *   rho_hat = arr / max(1, w1*tok)
 *   tot_back / oldest_back over CONNECTED views only
 *   tot_back==0 or oldest_back > 30 -> drain BOTH (whole budget), return
 *   rho_hat>=0.9 -> frac 0.25; >=0.5 -> 0.50; else 0.75
 *   q = min(floor(frac*tok+0.5), tok); drain BACK q, then NEW remainder.
 * Python drain_oldest_global(views, sink, n, "BOTH"/"BACK"/"NEW") mirrors Java
 * SchedulingPolicy.drainOldestGlobal(..., Queue.BOTH/BACK/NEW) with the same order.
 */
public final class TunedHeuristicPolicy implements SchedulingPolicy {

    private static final double RHO_LO = 0.5;
    private static final double RHO_HI = 0.9;
    private static final double BACK_AGE_HI = 30.0;

    @Override public String key() { return "tuned_v3"; }
    @Override public String displayName() { return "Tuned heuristic v3 (Java mirror)"; }
    @Override public String description() {
        return "Grid-tuned rule policy (rho_lo=0.5, rho_hi=0.9, back_age_hi=30): BOTH-drain on "
             + "empty/oldest backlog, else reserve frac by rho_hat (Java mirror of eval_p4prep).";
    }

    @Override
    public void allocate(double now, double tokens, List<EdgeQueueView> edges, AllocationSink sink, SimParams params) {
        int tok = (int) tokens;
        if (tok <= 0) return;
        int w1 = Math.max(1, (int) Math.round(1.0 / params.decisionInterval));
        long arr = 0;
        for (EdgeQueueView v : edges) {
            arr += v.recentArrivalsNew(w1) + v.recentArrivalsBack(w1);
        }
        double rhoHat = arr / Math.max(1.0, (double) w1 * tok);
        double oldestBack = 0.0;
        long totBack = 0;
        for (EdgeQueueView v : edges) {
            if (!v.connected()) continue;
            totBack += v.backCount();
            Double tb = v.backHeadGenTime();
            if (tb != null) oldestBack = Math.max(oldestBack, now - tb);
        }
        if (totBack == 0 || oldestBack > BACK_AGE_HI) {
            SchedulingPolicy.drainOldestGlobal(edges, sink, tok, SchedulingPolicy.Queue.BOTH);
            return;
        }
        double frac = rhoHat >= RHO_HI ? 0.25 : (rhoHat >= RHO_LO ? 0.50 : 0.75);
        int q = Math.min((int) Math.floor(frac * tok + 0.5), tok);
        int gb = SchedulingPolicy.drainOldestGlobal(edges, sink, q, SchedulingPolicy.Queue.BACK);
        int rem = tok - gb;
        if (rem > 0) {
            SchedulingPolicy.drainOldestGlobal(edges, sink, rem, SchedulingPolicy.Queue.NEW);
        }
    }
}
