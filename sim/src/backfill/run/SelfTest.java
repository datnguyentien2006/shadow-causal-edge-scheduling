package backfill.run;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import backfill.BackfillSim;
import backfill.SimParams;
import backfill.SimParams.ImbalanceMode;
import backfill.SimParams.OutageMode;
import backfill.controllers.SchedulerEntity;
import backfill.policy.AllocationSink;
import backfill.policy.EdgeQueueView;
import backfill.policy.SchedulingPolicy;
import backfill.util.CapacityLoader;
import backfill.util.TraceLoader;
import backfill.devices.EdgeServerDevice;
import backfill.policy.CausalTelemetry;
import backfill.policy.ParamEdgeMlpPolicy;
import backfill.policy.ParamEdgePolicy;

/**
 * Framework self-test (no JUnit dependency). Three independent layers, each catching a
 * different class of bug. Full explanation: {@code docs/SELFTEST.md}.
 *
 * <h3>Part A - policy contract (synthetic queues, no simulation, &lt; 1 s)</h3>
 * Feeds hand-made and random queue states straight into each policy and checks the contract
 * that {@code SchedulingPolicy} documents: never grant to a disconnected edge, never exceed
 * the per-tick budget, never over-grant a queue (applies to EVERY policy returned by
 * {@code SchedulingPolicy.standardPolicies()}), plus the exact allocation rule of each of
 * the four standard policies (executable specification).
 * <ul>
 *   <li><b>A1</b> worked example: a reconnect burst with exact expected numbers per policy.</li>
 *   <li><b>A2</b> randomized contract check (fixed seed, so reproducible).</li>
 *   <li><b>A3</b> the same checks with budgets below the fixed caps (fewer tokens than q or R).</li>
 *   <li><b>A4</b> input validation: the scheduler rejects rate-limit/quota factors outside [0, 1].</li>
 * </ul>
 *
 * <h3>Part B - end-to-end invariants (real iFogSim2 runs, 4 policies, same scenario + seed)</h3>
 * <ol>
 *   <li><b>B1 Equal inputs</b> - all four policies observe identical generation counts, outage
 *       counts and restores-with-backlog (the fairness requirement).</li>
 *   <li><b>B2 Conservation</b> - delivered + left = generated, separately for new data and backfill.</li>
 *   <li><b>B3 Capacity</b> - delivered units never exceed C*(dataEnd - dataStart) + one tick of tokens.</li>
 *   <li><b>B4 Policy separation</b> - the four policies really allocate differently.</li>
 *   <li><b>B5 Predictable rate</b> - per tick, rate-limit never sends more than R backfill units,
 *       new-first never more than its quota q; every policy stays within the token budget.</li>
 *   <li><b>B6 Grant/arrival closure + time-series sanity</b> - nothing arrives that was not granted;
 *       tick rows are evenly spaced and internally consistent.</li>
 * </ol>
 *
 * <h3>Part C - determinism replay</h3>
 * The same (scenario, policy, seed) run twice in one JVM must write byte-identical CSVs.
 *
 * <h3>Part E - TRACE capacity (Phase 3.5): fifo+ratelimit on c0_ep000 with per-tick
 * eff_tokens from capacity.csv; conservation + delivered &lt;= sum of per-tick budgets.
 * Note-skipped when the episode has no capacity.csv yet.</h3>
 *
 * <h3>Part F - blindness &amp; unobservability invariance (Phase 4-Prep): IMPERFECT-mode
 * shadow frames are invariant to hidden live-queue mutation on a down edge until reconnect
 * sync; effCapRatio-only DcContext changes do not move the v36 frame; finite-buffer/TTL runs
 * conserve generated == delivered + left + dropped.</h3>
 *
 * <p>Usage: {@code java backfill.run.SelfTest [fast|default|full]} - {@code fast} = part A only,
 * {@code default} = A + B on the base scenario + C, {@code full} = additionally B on storm,
 * storm + scattered, overload and dominant-imbalance scenarios. Exit code 0 = all hard checks passed, 1 = failure.
 * Soft expectations (qualitative policy ordering) only print {@code WARN}.</p>
 */
public final class SelfTest {

    /** Every registered policy (docs/ADD_POLICY.md: a new policy is picked up automatically). */
    private static final String[] POLICIES = SchedulingPolicy.standardPolicies().stream()
            .map(SchedulingPolicy::key).toArray(String[]::new);
    private static final long FUZZ_SEED = 20261103L;
    private static final int FUZZ_CASES = 2000;
    private static final int TIGHT_CASES = 500;

    private static int hardChecks = 0;
    private static int warnings = 0;

    // =====================================================================================
    // main
    // =====================================================================================

    public static void main(String[] args) throws Exception {
        String mode = args.length > 0 ? args[0].toLowerCase() : "default";
        if (!mode.equals("fast") && !mode.equals("default") && !mode.equals("full")) {
            System.err.println("usage: SelfTest [fast|default|full]");
            System.exit(2);
        }
        System.out.println("[SelfTest] mode=" + mode);

        partAPolicyContract();
        if (mode.equals("fast")) {
            finish(null);
            return;
        }

        Path tmp = Files.createTempDirectory("backfill_selftest");
        System.out.println("[SelfTest] temp dir: " + tmp);

        List<SimParams> cases = new ArrayList<>();
        cases.add(baseCase());
        if (mode.equals("full")) {
            cases.add(stormCase());
            cases.add(stormScatterCase());
            cases.add(overloadCase());
            cases.add(dominantCase());
        }
        for (int i = 0; i < cases.size(); i++) {
            partBEndToEnd(cases.get(i), tmp, /* mandatory scenario */ i == 0);
        }
        partCReplay(cases.get(0), tmp);
        partDTrace(tmp);
        partETraceCapacity(tmp);
        partFBlindInvariance(tmp);
        partGLatency();
        partHForwardParity();
        finish(tmp);
    }

    // ---- scenarios used by part B (kept short so default mode finishes in about a minute) ----

    /** Base: 4 edges, 90 s window, seed 5 -> one reconnect with ~2.6k backlog (exercises every cap). */
    private static SimParams baseCase() {
        SimParams p = ScenarioGrid.base();
        p.numEdges = 4;
        p.simDuration = 90.0;
        p.seed = 5;
        return p;
    }

    private static SimParams stormCase() {
        SimParams p = ScenarioGrid.base();
        p.name = "st_storm";
        p.numEdges = 6;
        p.simDuration = 150.0;
        p.outageMode = OutageMode.COHORT;
        p.seed = 7;
        return p;
    }

    /** COHORT with cohortStormsOnly = false: storms on top of per-edge scattered drops. Two storms
     *  restore inside the window, so storms hit edges that still hold a pending scattered move;
     *  OutageController fails fast if any edge ever runs two outage chains. */
    private static SimParams stormScatterCase() {
        SimParams p = stormCase();
        p.name = "st_storm_scatter";
        p.simDuration = 300.0;
        p.cohortStormsOnly = false;
        return p;
    }

    private static SimParams overloadCase() {
        SimParams p = ScenarioGrid.base();
        p.name = "st_rho1.1";
        p.numEdges = 4;
        p.simDuration = 90.0;
        p.loadFactor = 1.1;
        p.seed = 11;
        return p;
    }

    /** DOMINANT, seed 23: edge 0 (60 % of the load) reconnects with ~8.4k backlog units while the
     *  other 8 restores carry < 1.8k each, so the case exercises the imbalance. (Seed 13 had no
     *  restore with backlog in its 90 s window: every policy produced the same result.) */
    private static SimParams dominantCase() {
        SimParams p = ScenarioGrid.base();
        p.name = "st_dominant";
        p.numEdges = 6;
        p.simDuration = 90.0;
        p.imbalance = ImbalanceMode.DOMINANT;
        p.seed = 23;
        return p;
    }

    // =====================================================================================
    // PART A - policy contract on synthetic queues
    // =====================================================================================

    /** Mutable queue state of one fake edge; the views the policy sees are always live. */
    private static final class FakeEdge implements EdgeQueueView {
        final int idx;
        final boolean up;
        final ArrayDeque<Double> newQ = new ArrayDeque<>();
        final ArrayDeque<Double> backQ = new ArrayDeque<>();

        FakeEdge(int idx, boolean up) { this.idx = idx; this.up = up; }

        FakeEdge copy() {
            FakeEdge c = new FakeEdge(idx, up);
            c.newQ.addAll(newQ);
            c.backQ.addAll(backQ);
            return c;
        }

        @Override public int edgeIndex() { return idx; }
        @Override public boolean connected() { return up; }
        @Override public int newCount() { return newQ.size(); }
        @Override public int backCount() { return backQ.size(); }
        @Override public Double newHeadGenTime() { return newQ.peekFirst(); }
        @Override public Double backHeadGenTime() { return backQ.peekFirst(); }
    }

    /** Executes grants like SchedulerEntity does, but ALSO rejects grants to disconnected edges. */
    private static final class Recorder implements AllocationSink {
        final List<FakeEdge> edges;
        final List<Double> newT = new ArrayList<>();
        final List<Double> backT = new ArrayList<>();
        final Map<Integer, List<Double>> perEdge = new HashMap<>();

        Recorder(List<FakeEdge> edges) { this.edges = edges; }

        @Override
        public void grant(int edgeIndex, boolean isNew, int count) {
            if (count <= 0) return;
            FakeEdge e = edges.get(edgeIndex);
            // The production EdgeServerDevice.applyGrant() silently puts such units back instead of
            // failing, so this is the only place where the "never grant to a down edge" rule is enforced.
            if (!e.up) throw new IllegalStateException("granted to DISCONNECTED edge " + edgeIndex);
            ArrayDeque<Double> q = isNew ? e.newQ : e.backQ;
            if (count > q.size()) {
                throw new IllegalStateException("over-grant edge " + edgeIndex + " request=" + count
                        + " available=" + q.size());
            }
            for (int k = 0; k < count; k++) {
                double t = q.pollFirst();
                (isNew ? newT : backT).add(t);
                perEdge.computeIfAbsent(edgeIndex, x -> new ArrayList<>()).add(t);
            }
        }

        int total() { return newT.size() + backT.size(); }
    }

    private static void partAPolicyContract() {
        System.out.println("[SelfTest] --- A. policy contract (synthetic queues) ---");
        reconnectBurstExample();
        ok("A1 reconnect-burst worked example: exact (back,new) split of fifo/rr/ratelimit/newfirst");

        Random rng = new Random(FUZZ_SEED);
        for (int c = 0; c < FUZZ_CASES; c++) {
            SimParams p = new SimParams();
            p.centerCapacity = pick(rng, 120, 600, 1200, 2500);
            p.rateLimitFactor = pick(rng, 0.25, 0.5, 0.9);
            p.backfillQuotaFactor = pick(rng, 0.02, 0.05, 0.2);
            int tokens = p.centerTokensPerTick();
            List<FakeEdge> state = randomEdges(rng, 1 + rng.nextInt(8), tokens);
            for (String key : POLICIES) {
                verifyPolicyOnState(key, "A2 case#" + c, p, tokens, state);
            }
        }
        ok("A2 randomized contract (" + FUZZ_CASES + " states x " + POLICIES.length + " policies): never grant to a down edge, "
                + "never exceed tokens, never over-grant, exact allocation rule + oldest-first order");

        // A3: a policy must honour the tokens it is given even when its own cap is larger
        // (default knobs: q = 6, R = 60 per tick; budgets of 1..12 tokens).
        SimParams dflt = ScenarioGrid.base();
        int q = dflt.backfillQuotaTokensPerTick();
        for (int c = 0; c < TIGHT_CASES; c++) {
            int tokens = 1 + rng.nextInt(2 * q);
            List<FakeEdge> state = randomEdges(rng, 1 + rng.nextInt(8), tokens);
            for (String key : POLICIES) {
                verifyPolicyOnState(key, "A3 case#" + c, dflt, tokens, state);
            }
        }
        ok("A3 tight budgets (" + TIGHT_CASES + " states, 1-" + 2 * q + " tokens, below the quota q = " + q
                + " and the rate R = " + dflt.rateLimitTokensPerTick() + "): same contract and allocation rules");

        // A4: factors outside [0, 1] would let R or q exceed the per-tick budget
        for (String knob : new String[] {"rateLimitFactor", "backfillQuotaFactor"}) {
            for (double bad : new double[] {-0.1, 1.5, Double.NaN}) {
                SimParams p = ScenarioGrid.base();
                if (knob.equals("rateLimitFactor")) p.rateLimitFactor = bad; else p.backfillQuotaFactor = bad;
                boolean rejected = false;
                try {
                    new SchedulerEntity("scheduler", p, List.of(), SchedulingPolicy.byKey("newfirst"));
                } catch (IllegalArgumentException ex) {
                    rejected = true;
                }
                check(rejected, "A4 SchedulerEntity accepted " + knob + " = " + bad);
            }
        }
        ok("A4 input validation: rateLimitFactor / backfillQuotaFactor outside [0, 1] are rejected");
    }

    /**
     * Reconnect burst, default knobs (C=1200, dT=0.1 -> 120 tokens, R=60/tick, q=6/tick):
     * edge 0 just reconnected with 500 old backlog units; edges 1-3 hold 200 fresh units each.
     */
    private static void reconnectBurstExample() {
        SimParams p = ScenarioGrid.base();
        int tokens = p.centerTokensPerTick();
        check(tokens == 120 && p.rateLimitTokensPerTick() == 60 && p.backfillQuotaTokensPerTick() == 6,
                "default knobs changed (tokens/R/q = " + tokens + "/" + p.rateLimitTokensPerTick() + "/"
                        + p.backfillQuotaTokensPerTick() + "): update the expected numbers of A1");
        List<FakeEdge> burst = new ArrayList<>();
        FakeEdge e0 = new FakeEdge(0, true);
        for (int i = 0; i < 500; i++) e0.backQ.add(10.0 + i * 0.001);       // old backlog
        burst.add(e0);
        for (int e = 1; e <= 3; e++) {
            FakeEdge f = new FakeEdge(e, true);
            for (int i = 0; i < 200; i++) f.newQ.add(100.0 + i * 0.01 + e * 0.001);   // fresh, all later
            burst.add(f);
        }
        // key -> expected {backfill granted, new granted}
        Map<String, int[]> expect = Map.of(
                "fifo",      new int[] {120, 0},    // backlog is older than everything: it takes the whole tick
                "rr",        new int[] {30, 90},    // 120 / 4 active edges = 30 each
                "ratelimit", new int[] {60, 60},    // R reserved for backfill, the rest to fresh data
                "newfirst",  new int[] {6, 114},    // fresh first, tiny quota for backfill
                "rl_25",     new int[] {30, 90},    // 25% of the CURRENT tick budget reserved first
                "rl_50",     new int[] {60, 60},    // 50% of tokensNow (coincides with ratelimit at 120)
                "rl_75",     new int[] {90, 30},    // 75% of tokensNow reserved for backfill
                "drr",       new int[] {30, 90},   // Q = 120/4 = 30 per active edge in round 1 from cursor 0
                "bufaware",  new int[] {60, 60});   // quota = 50% of 120 = 60 back from the only backlog edge (occ = backCount, capacity 0), then 60 new oldest-global
        for (String key : POLICIES) {
            List<FakeEdge> work = copyAll(burst);
            Recorder rec = new Recorder(work);
            SchedulingPolicy.byKey(key).allocate(0.0, tokens, new ArrayList<EdgeQueueView>(work), rec, p);
            int[] want = expect.get(key);
            if (want == null) continue;   // newly added policy: no hand-written expectation
            check(rec.backT.size() == want[0] && rec.newT.size() == want[1],
                    "A1 " + key + ": expected (back,new)=(" + want[0] + "," + want[1] + ") but got ("
                            + rec.backT.size() + "," + rec.newT.size() + ")");
        }
    }

    private static void verifyPolicyOnState(String key, String caseId, SimParams p, int tokens,
                                            List<FakeEdge> state) {
        String ctx = caseId + " " + key + " [N=" + state.size() + ", tokens=" + tokens + "]";
        List<FakeEdge> work = copyAll(state);
        Recorder rec = new Recorder(work);
        try {
            SchedulingPolicy.byKey(key).allocate(0.0, tokens, new ArrayList<EdgeQueueView>(work), rec, p);
        } catch (IllegalStateException ex) {
            check(false, ctx + ": contract violated - " + ex.getMessage());
        }
        check(rec.total() <= tokens, ctx + ": granted " + rec.total() + " > budget " + tokens);

        List<Double> eligNew = eligible(state, true);     // sorted ascending, connected edges only
        List<Double> eligBack = eligible(state, false);
        switch (key) {
            case "fifo" -> {
                List<Double> all = new ArrayList<>(eligNew);
                all.addAll(eligBack);
                Collections.sort(all);
                int k = Math.min(tokens, all.size());
                check(rec.total() == k, ctx + ": not work-conserving, granted " + rec.total() + " expected " + k);
                check(sameMultiset(union(rec.newT, rec.backT), all.subList(0, k)),
                        ctx + ": not strict global generation order");
            }
            case "ratelimit" -> {
                // Phase 4-Prep: reservation scales with the CURRENT tick budget (realized tokens).
                int reserved = Math.min((int) Math.round(p.rateLimitFactor * tokens), tokens);
                int gb = Math.min(reserved, eligBack.size());
                int gn = Math.min(tokens - gb, eligNew.size());
                expectSplit(ctx, rec, gb, gn, eligBack, eligNew);
            }
            case "newfirst" -> {
                int quota = Math.min((int) Math.round(p.backfillQuotaFactor * tokens), tokens);
                int gb = Math.min(quota, eligBack.size());
                int gn = Math.min(Math.max(0, tokens - gb), eligNew.size());
                expectSplit(ctx, rec, gb, gn, eligBack, eligNew);
            }
            case "rl_25", "rl_50", "rl_75" -> {
                double frac = switch (key) { case "rl_25" -> 0.25; case "rl_75" -> 0.75; default -> 0.50; };
                int reserved = Math.min((int) Math.round(frac * tokens), tokens);
                int gb = Math.min(reserved, eligBack.size());
                int gn = Math.min(tokens - gb, eligNew.size());
                expectSplit(ctx, rec, gb, gn, eligBack, eligNew);
            }
            case "rr" -> verifyRoundRobin(ctx, tokens, state, rec);
            default -> { }   // a newly added policy: only the generic contract above applies
        }
    }

    private static void expectSplit(String ctx, Recorder rec, int gb, int gn,
                                    List<Double> eligBack, List<Double> eligNew) {
        check(rec.backT.size() == gb, ctx + ": backfill granted " + rec.backT.size() + " expected " + gb);
        check(rec.newT.size() == gn, ctx + ": new granted " + rec.newT.size() + " expected " + gn);
        check(sameMultiset(rec.backT, eligBack.subList(0, gb)), ctx + ": backfill not oldest-first");
        check(sameMultiset(rec.newT, eligNew.subList(0, gn)), ctx + ": new data not oldest-first");
    }

    private static void verifyRoundRobin(String ctx, int tokens, List<FakeEdge> state, Recorder rec) {
        int eligibleTotal = 0, active = 0;
        for (FakeEdge e : state) {
            if (e.up && (e.newQ.size() + e.backQ.size()) > 0) {
                active++;
                eligibleTotal += e.newQ.size() + e.backQ.size();
            }
        }
        check(rec.total() == Math.min(tokens, eligibleTotal),
                ctx + ": not work-conserving, granted " + rec.total() + " expected " + Math.min(tokens, eligibleTotal));
        for (FakeEdge e : state) {
            List<Double> got = rec.perEdge.getOrDefault(e.idx, List.of());
            if (!e.up) { check(got.isEmpty(), ctx + ": grant to down edge " + e.idx); continue; }
            List<Double> merged = new ArrayList<>(e.newQ);
            merged.addAll(e.backQ);
            Collections.sort(merged);
            check(sameMultiset(got, merged.subList(0, got.size())),
                    ctx + ": edge " + e.idx + " not drained oldest-first");
            if (tokens >= active && (e.newQ.size() + e.backQ.size()) > 0) {
                check(!got.isEmpty(), ctx + ": edge " + e.idx + " starved although tokens >= active edges");
            }
        }
    }

    // ---- random state generation & small helpers for part A ----

    private static List<FakeEdge> randomEdges(Random rng, int n, int tokens) {
        List<FakeEdge> list = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            FakeEdge e = new FakeEdge(i, rng.nextDouble() < 0.7);
            fill(e.newQ, rng, queueSize(rng, tokens));
            fill(e.backQ, rng, queueSize(rng, tokens));
            list.add(e);
        }
        return list;
    }

    private static int queueSize(Random rng, int tokens) {
        return switch (rng.nextInt(4)) {
            case 0 -> 0;
            case 1 -> rng.nextInt(10);
            case 2 -> rng.nextInt(tokens + 1);
            default -> rng.nextInt(4 * tokens + 1);
        };
    }

    private static void fill(ArrayDeque<Double> q, Random rng, int size) {
        for (double t : rng.doubles(size, 0.0, 1000.0).sorted().toArray()) q.add(t);
    }

    private static List<FakeEdge> copyAll(List<FakeEdge> src) {
        List<FakeEdge> out = new ArrayList<>(src.size());
        for (FakeEdge e : src) out.add(e.copy());
        return out;
    }

    /** All generation times of one kind on connected edges, sorted ascending. */
    private static List<Double> eligible(List<FakeEdge> edges, boolean isNew) {
        List<Double> out = new ArrayList<>();
        for (FakeEdge e : edges) if (e.up) out.addAll(isNew ? e.newQ : e.backQ);
        Collections.sort(out);
        return out;
    }

    private static List<Double> union(List<Double> a, List<Double> b) {
        List<Double> out = new ArrayList<>(a);
        out.addAll(b);
        return out;
    }

    private static boolean sameMultiset(List<Double> a, List<Double> b) {
        if (a.size() != b.size()) return false;
        List<Double> x = new ArrayList<>(a), y = new ArrayList<>(b);
        Collections.sort(x);
        Collections.sort(y);
        return x.equals(y);
    }

    private static int pick(Random rng, int... v) { return v[rng.nextInt(v.length)]; }

    private static double pick(Random rng, double... v) { return v[rng.nextInt(v.length)]; }

    // =====================================================================================
    // PART B - end-to-end invariants on real simulation runs
    // =====================================================================================

    /** Minimal CSV table addressed by column NAME, so reordering columns cannot silently break the test. */
    private static final class Table {
        final Map<String, Integer> col = new HashMap<>();
        final List<String[]> rows = new ArrayList<>();
        final String file;

        Table(Path csv) throws IOException {
            this.file = csv.getFileName().toString();
            List<String> lines = Files.readAllLines(csv);
            check(!lines.isEmpty(), file + ": empty csv");
            String[] header = lines.get(0).split(",", -1);
            for (int i = 0; i < header.length; i++) col.put(header[i], i);
            for (int i = 1; i < lines.size(); i++) rows.add(lines.get(i).split(",", -1));
        }

        String s(int row, String name) {
            Integer i = col.get(name);
            check(i != null, file + ": missing column '" + name + "' (schema changed? see UnitRegistry)");
            return rows.get(row)[i];
        }

        double d(int row, String name) { return Double.parseDouble(s(row, name)); }

        long l(int row, String name) { return Long.parseLong(s(row, name)); }
    }

    private static void partBEndToEnd(SimParams p, Path tmp, boolean mandatory) throws Exception {
        String sc = p.name;
        System.out.println("[SelfTest] --- B. end-to-end invariants, scenario=" + p + " window=" + p.simDuration + "s ---");
        for (String key : POLICIES) {
            double end = BackfillSim.run(p.copy(), key, tmp.toString(), runName(sc, key));
            System.out.println("[SelfTest] ran " + key + " end=" + String.format("%.1f", end));
        }

        Map<String, Table> run = new HashMap<>();
        Map<String, Table> tick = new HashMap<>();
        for (String key : POLICIES) {
            run.put(key, new Table(tmp.resolve(runName(sc, key) + "_run.csv")));
            tick.put(key, new Table(tmp.resolve(runName(sc, key) + "_tick.csv")));
            check(run.get(key).rows.size() == 1, runName(sc, key) + "_run.csv must hold header + 1 row");
        }

        int tokens = p.centerTokensPerTick();
        double dt = p.decisionInterval;
        Table ref = run.get(POLICIES[0]);

        // B1 equal inputs -------------------------------------------------------------------
        for (String key : POLICIES) {
            Table t = run.get(key);
            for (String c : new String[] {"scenario", "seed", "N", "dataStart", "dataEnd",
                                          "genNew", "genBack", "outages", "restoresWithBacklog"}) {
                check(t.s(0, c).equals(ref.s(0, c)),
                        "B1 equal inputs: column '" + c + "' differs between " + POLICIES[0] + " and " + key);
            }
        }
        ok("B1 equal inputs across the " + POLICIES.length + " policies (" + sc + ")");

        // B2 conservation, B3 capacity ------------------------------------------------------
        for (String key : POLICIES) {
            Table t = run.get(key);
            check(t.l(0, "delivNew") + t.l(0, "leftNew") == t.l(0, "genNew"), "B2 conservation new data (" + key + ")");
            check(t.l(0, "delivBack") + t.l(0, "leftBack") == t.l(0, "genBack"), "B2 conservation backfill (" + key + ")");
            double window = t.d(0, "dataEnd") - t.d(0, "dataStart");
            // every delivered unit consumed one token; tokens are useful only from dataStart on, plus one tick of slack
            double cap = p.centerCapacity * window + tokens;
            check(t.l(0, "delivNew") + t.l(0, "delivBack") <= cap, "B3 capacity bound (" + key + ")");
        }
        ok("B2 conservation and B3 capacity bound (" + sc + ")");

        // B4 policy separation --------------------------------------------------------------
        boolean distinct = false;
        for (String key : POLICIES) {
            distinct |= !run.get(key).s(0, "delivBack").equals(ref.s(0, "delivBack"))
                    || !run.get(key).s(0, "backDelayMean").equals(ref.s(0, "backDelayMean"));
        }
        if (mandatory) {
            check(distinct, "B4 policies allocate differently (delivered backfill or backfill delay)");
            ok("B4 policy separation (" + sc + ")");
        } else if (distinct) {
            ok("B4 policy separation (" + sc + ")");
        } else {
            warn("B4 " + sc + ": the policies produced identical backfill results (scenario too tame?)");
        }

        // B5 / B6 per-tick checks -----------------------------------------------------------
        for (String key : POLICIES) {
            Table t = tick.get(key);
            Table r = run.get(key);
            int n = t.rows.size();
            check(n > 0, "B6 tick csv empty (" + key + ")");
            double sumNew = 0, sumBack = 0, maxBack = 0;
            for (int i = 0; i < n; i++) {
                double gn = t.d(i, "grantedNew"), gb = t.d(i, "grantedBack");
                check(gn >= 0 && gb >= 0, "B6 negative grant (" + key + ", row " + i + ")");
                check(gn + gb <= tokens, "B5 per-tick budget exceeded (" + key + ", t=" + t.s(i, "t") + "): "
                        + (gn + gb) + " > " + tokens);
                sumNew += gn;
                sumBack += gb;
                maxBack = Math.max(maxBack, gb);
                check(t.l(i, "backlogNewTot") + t.l(i, "backlogBackTot") == t.l(i, "backlogTot"),
                        "B6 backlogTot != new + back (" + key + ", row " + i + ")");
                if (i > 0) {
                    double step = t.d(i, "t") - t.d(i - 1, "t");
                    check(Math.abs(step - dt) < 1e-6, "B6 tick spacing " + step + " != decisionInterval " + dt + " (" + key + ")");
                }
            }
            // B6 closure: a unit can only arrive if some tick granted it (re-grants after a link loss may make
            // the granted total larger than the delivered total, never smaller)
            check(r.l(0, "delivNew") <= sumNew, "B6 closure: delivered new > granted new (" + key + ")");
            check(r.l(0, "delivBack") <= sumBack, "B6 closure: delivered backfill > granted backfill (" + key + ")");

            // B5 predictable backfill rate (rate-limit) / fixed quota (new-first)
            int capTick = switch (key) {
                case "ratelimit" -> Math.min((int) Math.round(p.rateLimitFactor * tokens), tokens);
                case "rl_25" -> Math.min((int) Math.round(0.25 * tokens), tokens);
                case "rl_50" -> Math.min((int) Math.round(0.50 * tokens), tokens);
                case "rl_75" -> Math.min((int) Math.round(0.75 * tokens), tokens);
                case "newfirst" -> Math.min((int) Math.round(p.backfillQuotaFactor * tokens), tokens);
                default -> -1;
            };
            if (capTick > 0) {
                check(maxBack <= capTick, "B5 " + key + ": backfill " + maxBack + "/tick exceeds fixed cap " + capTick);
                double window = r.d(0, "dataEnd") - r.d(0, "dataStart");
                double windowCap = (capTick / dt) * window + capTick;      // = rate * window + one tick
                check(r.l(0, "delivBack") <= windowCap, "B5 " + key + ": delivered backfill exceeds rate x window");
                boolean binding = maxBack == capTick;
                if (mandatory) {
                    check(binding, "B5 " + key + ": cap never reached (max " + maxBack + " < " + capTick
                            + "/tick) - scenario does not exercise the cap, test would be vacuous");
                } else if (!binding) {
                    warn("B5 " + key + " " + sc + ": cap " + capTick + "/tick never reached (max " + maxBack + ") - weak coverage");
                }
                System.out.println("[SelfTest] note: " + key + " backfill max " + (long) maxBack + "/tick, cap " + capTick);
            }
        }
        ok("B5 per-tick budget, rate-limit R cap, new-first quota cap (" + sc + ")");
        ok("B6 grant/arrival closure and tick-series sanity (" + sc + ")");

        // coverage guard: with no outage-induced backlog every cap above is vacuous, so every scenario
        // (not only the mandatory one) must restore at least one edge with backlog
        long genBack = ref.l(0, "genBack"), restores = ref.l(0, "restoresWithBacklog");
        check(genBack > 0 && restores > 0, "B1 scenario " + sc + " produced no backlog/restore (genBack="
                + genBack + ", restoresWithBacklog=" + restores + "): invariants would be vacuous");

        // soft, qualitative expectations from docs/MODEL.md section 6 (WARN only, never fail the build).
        // NOTE: backfill delay is NOT used here on purpose: backDelayMean is averaged over DELIVERED units only,
        // so a policy that delivers very little backlog (new-first) can look "fast" (survivorship bias).
        double newDelayNF = run.get("newfirst").d(0, "newDelayMean"), newDelayFifo = run.get("fifo").d(0, "newDelayMean");
        long delivBackNF = run.get("newfirst").l(0, "delivBack"), delivBackFifo = run.get("fifo").l(0, "delivBack");
        soft(newDelayNF <= newDelayFifo, sc + ": newfirst fresh delay (" + newDelayNF + ") should be <= fifo (" + newDelayFifo + ")");
        soft(delivBackNF <= delivBackFifo, sc + ": newfirst should not drain more backlog than fifo (" + delivBackNF + " > " + delivBackFifo + ")");
    }

    private static String runName(String scenario, String key) { return "st_" + scenario + "_" + key; }

    // =====================================================================================
    // PART C - determinism replay
    // =====================================================================================

    private static void partCReplay(SimParams p, Path tmp) throws Exception {
        System.out.println("[SelfTest] --- C. determinism replay ---");
        String key = "rr";   // round-robin carries a rotating cursor: the most state-sensitive policy
        String replay = "st_replay_" + p.name + "_" + key;
        BackfillSim.run(p.copy(), key, tmp.toString(), replay);
        String first = runName(p.name, key);
        for (String suffix : new String[] {"_run.csv", "_tick.csv"}) {
            long diff = Files.mismatch(tmp.resolve(first + suffix), tmp.resolve(replay + suffix));
            check(diff == -1L, "C determinism: " + key + suffix + " differs between two identical runs (first mismatch at byte " + diff + ")");
        }
        ok("C determinism: re-running " + key + " with the same seed gives byte-identical run and tick CSVs");
    }


    // =====================================================================================
    // PART D - real-trace episodes (Phase 2): B-analogue invariants on canonical traces
    //          + counterfactual invariance of sanitized observations/decisions (D5)
    // =====================================================================================

    private static SimParams traceParams(String dir) throws Exception {
        SimParams p = ScenarioGrid.base().copy();
        p.name = Path.of(dir).getParent().getFileName() + "_" + Path.of(dir).getFileName();
        p.numEdges = TraceLoader.peekNumEdges(dir);
        p.trafficMode = SimParams.TrafficMode.TRACE;
        p.outageMode = SimParams.OutageMode.TRACE;
        p.traceDir = Path.of(dir).toAbsolutePath().toString();
        p.seed = 5;
        return p;
    }

    private static void partDTrace(Path tmp) throws Exception {
        String base = System.getProperty("backfill.traceBase", "data/traces");
        String[][] episodes = { {"v1_v2_train_nominal", "c0_ep000"}, {"v35_val_N32_faulty", "ep000"} }; // ghent Phase-3 dir wiped in P3.5 regen; v35 val_N32 used instead (no locked-split runs)
        String firstDir = null;
        for (String[] ep : episodes) {
            String dir = base + "/" + ep[0] + "/" + ep[1];
            if (!Files.exists(Path.of(dir, "traffic.csv"))) {
                System.out.println("[SelfTest] note: Part D skipped for " + dir + " (canonical trace not found)");
                continue;
            }
            if (firstDir == null) firstDir = dir;
            String label = ep[0] + "_" + ep[1];
            System.out.println("[SelfTest] --- D. trace episode " + dir + " ---");
            SimParams p0 = traceParams(dir);
            Map<String, Table> run = new HashMap<>();
            Map<String, Table> tick = new HashMap<>();
            for (String key : POLICIES) {
                String rn = "tr_" + label + "_" + key;
                BackfillSim.run(p0.copy(), key, tmp.toString(), rn);
                run.put(key, new Table(tmp.resolve(rn + "_run.csv")));
                tick.put(key, new Table(tmp.resolve(rn + "_tick.csv")));
                check(run.get(key).rows.size() == 1, rn + "_run.csv must hold header + 1 row");
            }
            int tokens = p0.centerTokensPerTick();
            double dt = p0.decisionInterval;
            Table ref = run.get(POLICIES[0]);
            // D-B1 equal trace inputs across policies (identical generated/outage streams)
            for (String key : POLICIES) {
                Table t = run.get(key);
                for (String c : new String[] {"scenario", "seed", "N", "dataStart", "dataEnd",
                                              "genNew", "genBack", "outages", "restoresWithBacklog"}) {
                    check(t.s(0, c).equals(ref.s(0, c)),
                            "D-B1 equal inputs: column '" + c + "' differs between " + POLICIES[0] + " and " + key + " (" + label + ")");
                }
            }
            ok("D-B1 equal trace inputs across the " + POLICIES.length + " policies (" + label + ")");
            // D-B2 conservation, D-B3 capacity
            for (String key : POLICIES) {
                Table t = run.get(key);
                check(t.l(0, "delivNew") + t.l(0, "leftNew") == t.l(0, "genNew"), "D-B2 conservation new (" + key + ", " + label + ")");
                check(t.l(0, "delivBack") + t.l(0, "leftBack") == t.l(0, "genBack"), "D-B2 conservation backfill (" + key + ", " + label + ")");
                double window = t.d(0, "dataEnd") - t.d(0, "dataStart");
                double cap = p0.centerCapacity * window + tokens;
                check(t.l(0, "delivNew") + t.l(0, "delivBack") <= cap, "D-B3 capacity bound (" + key + ", " + label + ")");
            }
            ok("D-B2 conservation and D-B3 capacity bound (" + label + ")");
            // D-B5/B6 per-tick budget + closure + spacing
            for (String key : POLICIES) {
                Table t = tick.get(key);
                Table r = run.get(key);
                double sumNew = 0, sumBack = 0;
                for (int i = 0; i < t.rows.size(); i++) {
                    double gn = t.d(i, "grantedNew"), gb = t.d(i, "grantedBack");
                    check(gn >= 0 && gb >= 0, "D-B6 negative grant (" + key + ", row " + i + ")");
                    check(gn + gb <= tokens, "D-B5 per-tick budget exceeded (" + key + ", row " + i + ")");
                    sumNew += gn; sumBack += gb;
                    check(t.l(i, "backlogNewTot") + t.l(i, "backlogBackTot") == t.l(i, "backlogTot"),
                            "D-B6 backlogTot mismatch (" + key + ", row " + i + ")");
                    if (i > 0) {
                        double step = t.d(i, "t") - t.d(i - 1, "t");
                        check(Math.abs(step - dt) < 1e-6, "D-B6 tick spacing " + step + " (" + key + ")");
                    }
                }
                check(r.l(0, "delivNew") <= sumNew, "D-B6 closure new (" + key + ")");
                check(r.l(0, "delivBack") <= sumBack, "D-B6 closure backfill (" + key + ")");
            }
            ok("D-B5 per-tick budget and D-B6 closure/spacing (" + label + ")");
            check(ref.l(0, "genBack") > 0 && ref.l(0, "restoresWithBacklog") > 0,
                    "D coverage: episode " + label + " produced no backlog/restore - invariants would be vacuous");
        }
        // Counterfactual invariance (D5): hidden SimParams must not affect observations/decisions.
        if (firstDir != null) {
            System.out.println("[SelfTest] --- D. counterfactual invariance (adaptive, hidden-param mutation) ---");
            SimParams baseP = traceParams(firstDir);
            SimParams mutP = baseP.copy();
            mutP.seed = 999L;
            mutP.loadFactor = 1.1;
            mutP.dropRatePerEdge = 0.05;
            mutP.downMean = 77.0;
            String rnA = "tr_cf_base_adaptive";
            String rnB = "tr_cf_mut_adaptive";
            BackfillSim.run(baseP.copy(), "adaptive", tmp.toString(), rnA);
            BackfillSim.run(mutP.copy(), "adaptive", tmp.toString(), rnB);
            Table runA = new Table(tmp.resolve(rnA + "_run.csv"));
            Table runB = new Table(tmp.resolve(rnB + "_run.csv"));
            for (String c : new String[] {"genNew", "genBack", "delivNew", "delivBack", "leftNew", "leftBack",
                                          "outages", "restoresWithBacklog", "drains"}) {
                check(runA.s(0, c).equals(runB.s(0, c)),
                        "CF invariance: run column '" + c + "' differs under hidden-param mutation");
            }
            Table tickA = new Table(tmp.resolve(rnA + "_tick.csv"));
            Table tickB = new Table(tmp.resolve(rnB + "_tick.csv"));
            check(tickA.rows.size() == tickB.rows.size(), "CF invariance: tick row counts differ");
            List<String> cols = new ArrayList<>(List.of("grantedNew", "grantedBack", "backlogNewTot", "backlogBackTot", "backlogTot"));
            for (int i = 0; i < baseP.numEdges; i++) {
                cols.add("e" + i + "_new"); cols.add("e" + i + "_back"); cols.add("e" + i + "_up");
            }
            for (String c : cols) {
                boolean all = true;
                for (int i = 0; i < tickA.rows.size(); i++) {
                    if (!tickA.s(i, c).equals(tickB.s(i, c))) { all = false; break; }
                }
                check(all, "CF invariance: tick column '" + c + "' differs under hidden-param mutation (decisions leaked hidden state)");
            }
            ok("D counterfactual invariance: adaptive decisions bit-identical under loadFactor/dropRate/downMean/seed mutation");
        }
    }
    // =====================================================================================
    // PART E - TRACE capacity (Phase 3.5): c0_ep000 replayed with per-tick eff_tokens
    // =====================================================================================

    /**
     * Runs fifo + ratelimit on the nominal train episode with CapacityMode.TRACE and checks
     * conservation plus the supply bound: delivered units never exceed the sum of the actual
     * per-tick token budgets over the simulated ticks (capacity.csv clamped past its last row,
     * matching SchedulerEntity.tokensForTick), plus one tick of slack for tick-boundary
     * alignment. The tick CSV schema is intentionally NOT extended (synthetic bit-identity),
     * so the budget is verified from the run summary + capacity.csv, not per-tick rows.
     * Note-skipped when capacity.csv (or traffic.csv) is absent from the episode.
     */
    private static void partETraceCapacity(Path tmp) throws Exception {
        String base = System.getProperty("backfill.traceBase", "data/traces");
        String dir = base + "/v35_val_N6_derated/ep000";
        if (!Files.exists(Path.of(dir, "capacity.csv")) || !Files.exists(Path.of(dir, "traffic.csv"))) {
            System.out.println("[SelfTest] note: Part E skipped (capacity.csv/traffic.csv not found in " + dir + ")");
            return;
        }
        System.out.println("[SelfTest] --- E. TRACE capacity episode " + dir + " ---");
        double[] eff = CapacityLoader.loadEffTokens(dir);
        long slack = CapacityLoader.maxTokens(eff);   // one tick of alignment slack
        SimParams p0 = traceParams(dir);
        p0.capacityMode = SimParams.CapacityMode.TRACE;
        p0.capacityDir = Path.of(dir).toAbsolutePath().toString();
        boolean any = false;
        for (String key : new String[] {"fifo", "ratelimit"}) {
            if (!Arrays.asList(POLICIES).contains(key)) continue;
            any = true;
            String rn = "trE_v1v2c0_" + key;
            BackfillSim.run(p0.copy(), key, tmp.toString(), rn);
            Table r = new Table(tmp.resolve(rn + "_run.csv"));
            check(r.rows.size() == 1, rn + "_run.csv must hold header + 1 row");
            check(r.l(0, "delivNew") + r.l(0, "leftNew") == r.l(0, "genNew"), "E conservation new (" + key + ")");
            check(r.l(0, "delivBack") + r.l(0, "leftBack") == r.l(0, "genBack"), "E conservation backfill (" + key + ")");
            // Sum of per-tick budgets the scheduler could have spent: ticks from 0 while the
            // simulation runs (dataEnd bounds the last scheduler tick), clamped past the last
            // capacity row exactly like tokensForTick, plus one tick of slack.
            long ticks = (long) Math.ceil(r.d(0, "dataEnd") / p0.decisionInterval) + 2;
            long budget = slack;
            for (long k = 0; k < ticks; k++) budget += CapacityLoader.tokensAt(eff, k);
            long delivered = r.l(0, "delivNew") + r.l(0, "delivBack");
            check(delivered <= budget, "E capacity bound (" + key + "): delivered " + delivered
                    + " > sum of per-tick eff_tokens budgets " + budget + " (incl. one-tick slack " + slack + ")");
        }
        if (any) {
            ok("E TRACE capacity: conservation + delivered <= sum(eff_tokens budgets) + slack (fifo, ratelimit, c0_ep000)");
        }
    }

    // =====================================================================================
    // PART F - blindness & unobservability invariance (Phase 4-Prep)
    // =====================================================================================

    /**
     * Test policy that records the v36 CausalTelemetry frame + believed-connectivity per tick
     * and delegates allocation to FIFO. With mutateEnabled it deletes up to 50 head units from
     * a LIVE down edge's back queue at the first tick that edge is actually down with backlog
     * (device debug hooks bypassing the registry on purpose): the blind center must not see
     * any of that until a post-reconnect report synchronizes its shadow.
     */
    private static final class RecordingPolicy implements SchedulingPolicy {
        private final SchedulingPolicy delegate;
        private final String delegateKey;
        final List<double[]> frames = new ArrayList<>();
        final List<boolean[]> believed = new ArrayList<>();
        List<EdgeServerDevice> devices = null;
        final boolean mutateEnabled;
        boolean mutated = false;
        int mutatedEdge = -1;
        int mutateTick = -1;
        int removedCount = 0;
        private int tick = 0;

        RecordingPolicy(boolean mutateEnabled) { this(mutateEnabled, "fifo"); }

        RecordingPolicy(boolean mutateEnabled, String delegateKey) {
            this.mutateEnabled = mutateEnabled;
            this.delegateKey = delegateKey;
            this.delegate = SchedulingPolicy.byKey(delegateKey);
        }

        @Override public String key() { return delegateKey; }
        @Override public String displayName() { return "Recording " + delegateKey + " (SelfTest Part F)"; }
        @Override public String description() { return "FIFO delegate recording v36 frames per tick (SelfTest only)."; }

        @Override
        public void allocate(double now, double tokens, List<EdgeQueueView> edges, AllocationSink sink, SimParams params) {
            frames.add(CausalTelemetry.extract(edges, now, tokens, params.centerCapacity, params.decisionInterval));
            boolean[] conn = new boolean[edges.size()];
            for (int i = 0; i < edges.size(); i++) conn[i] = edges.get(i).connected();
            believed.add(conn);
            if (mutateEnabled && !mutated && devices != null) {
                for (EdgeServerDevice dev : devices) {
                    if (!dev.isLinkUp() && dev.backCount() >= 20) {
                        int rem = Math.min(50, dev.backCount());
                        for (int k = 0; k < rem; k++) {
                            if (dev.debugRemoveHeadForTest(false) != null) removedCount++;
                        }
                        if (removedCount > 0) {
                            mutated = true;
                            mutatedEdge = dev.edgeIndex;
                            mutateTick = tick;
                        }
                        break;
                    }
                }
            }
            delegate.allocate(now, tokens, edges, sink, params);
            tick++;
        }
    }

    private static void partFBlindInvariance(Path tmp) throws Exception {
        System.out.println("[SelfTest] --- F. blindness & unobservability invariance (Phase 4-Prep) ---");
        partFCeffInvariance();
        String base = System.getProperty("backfill.traceBase", "data/traces");
        String dir = base + "/v35_val_N6_derated/ep000";
        if (!Files.exists(Path.of(dir, "traffic.csv"))) {
            dir = base + "/v1_v2_train_nominal/c0_ep000";
        }
        if (!Files.exists(Path.of(dir, "traffic.csv"))) {
            System.out.println("[SelfTest] note: Part F(i)/(iii) skipped (trace episode not found under " + base + ")");
            return;
        }
        SimParams p0 = traceParams(dir);
        p0.controlPlaneMode = SimParams.ControlPlaneMode.IMPERFECT;
        p0.telemetryDelayTicks = 3;
        p0.telemetryLossPct = 0;
        p0.grantDelayTicks = 0;
        if (Files.exists(Path.of(dir, "capacity.csv"))) {
            p0.capacityMode = SimParams.CapacityMode.TRACE;
            p0.capacityDir = Path.of(dir).toAbsolutePath().toString();
        }

        // F(i): hidden live-queue mutation on a down edge must be invisible until sync.
        RecordingPolicy recA = new RecordingPolicy(false);
        RecordingPolicy recB = new RecordingPolicy(true);
        BackfillSim.run(p0.copy(), recA, tmp.toString(), "trF_inv_base", devs -> recA.devices = devs);
        BackfillSim.run(p0.copy(), recB, tmp.toString(), "trF_inv_mut", devs -> recB.devices = devs);
        check(recB.mutated && recB.removedCount > 0,
                "F(i) recording policy never mutated a down edge's live queue (no outage with backlog in episode?)");
        int syncTick = -1;
        boolean sawBelievedDown = false;
        for (int i = recB.mutateTick + 1; i < recB.believed.size(); i++) {
            boolean conn = recB.believed.get(i)[recB.mutatedEdge];
            if (!conn) sawBelievedDown = true;
            else if (sawBelievedDown) { syncTick = i; break; }
        }
        check(syncTick > recB.mutateTick,
                "F(i) mutated edge never detected-down then reconnect-detected (syncTick=" + syncTick + ")");
        check(recA.frames.size() == recB.frames.size(),
                "F(i) frame counts differ: base=" + recA.frames.size() + " mutated=" + recB.frames.size());
        for (int i = 0; i < syncTick; i++) {
            check(Arrays.equals(recA.frames.get(i), recB.frames.get(i)),
                    "F(i) blind-center frame changed under hidden live-queue mutation at tick " + i
                            + " (before reconnect sync at tick " + syncTick + ")");
        }
        check(!Arrays.equals(recA.frames.get(syncTick), recB.frames.get(syncTick)),
                "F(i) frame at sync tick " + syncTick + " should differ after the mutated queue is reported");
        ok("F(i) blind invariance: frames bit-identical under down-edge live mutation until reconnect+sync (tick "
                + syncTick + ", removed " + recB.removedCount + " units from edge " + recB.mutatedEdge + ")");
        // Release per-run retention before the next in-JVM trace runs: recA/recB hold the
        // full device graphs (edgeDevicesHook) plus per-tick frames; sequential
        // BackfillSim.run calls in one JVM otherwise accumulate heap across Parts A-F
        // (F(iv) OOMed at -Xmx6g during recC device/sensor creation). All comparisons
        // above are complete, so clearing here changes no check semantics.
        recA.frames.clear(); recA.believed.clear(); recA.devices = null;
        recB.frames.clear(); recB.believed.clear(); recB.devices = null;
        System.gc();


        // F(iv): same shadow-invariance pair with the C2 param_edge delegate (Train-A4):
        // param_edge reads only shadow EdgeQueueView quantities, so its frames must also
        // be bit-identical under hidden live-queue mutation until reconnect+sync.
        RecordingPolicy recC = new RecordingPolicy(false, "param_edge");
        RecordingPolicy recD = new RecordingPolicy(true, "param_edge");
        BackfillSim.run(p0.copy(), recC, tmp.toString(), "trF_iv_base", devs -> recC.devices = devs);
        BackfillSim.run(p0.copy(), recD, tmp.toString(), "trF_iv_mut", devs -> recD.devices = devs);
        check(recD.mutated && recD.removedCount > 0,
                "F(iv) param_edge recording policy never mutated a down edge's live queue (no outage with backlog in episode?)");
        int syncTickIv = -1;
        boolean sawBelievedDownIv = false;
        for (int i = recD.mutateTick + 1; i < recD.believed.size(); i++) {
            boolean conn = recD.believed.get(i)[recD.mutatedEdge];
            if (!conn) sawBelievedDownIv = true;
            else if (sawBelievedDownIv) { syncTickIv = i; break; }
        }
        check(syncTickIv > recD.mutateTick,
                "F(iv) mutated edge never detected-down then reconnect-detected (syncTick=" + syncTickIv + ")");
        check(recC.frames.size() == recD.frames.size(),
                "F(iv) frame counts differ: base=" + recC.frames.size() + " mutated=" + recD.frames.size());
        for (int i = 0; i < syncTickIv; i++) {
            check(Arrays.equals(recC.frames.get(i), recD.frames.get(i)),
                    "F(iv) param_edge blind-center frame changed under hidden live-queue mutation at tick " + i
                            + " (before reconnect sync at tick " + syncTickIv + ")");
        }
        check(!Arrays.equals(recC.frames.get(syncTickIv), recD.frames.get(syncTickIv)),
                "F(iv) frame at sync tick " + syncTickIv + " should differ after the mutated queue is reported");
        ok("F(iv) param_edge blind invariance: frames bit-identical under down-edge live mutation until reconnect+sync (tick "
                + syncTickIv + ", removed " + recD.removedCount + " units from edge " + recD.mutatedEdge + ")");
        // Same retention release as after F(i) (comparisons complete above).
        recC.frames.clear(); recC.believed.clear(); recC.devices = null;
        recD.frames.clear(); recD.believed.clear(); recD.devices = null;
        System.gc();

        // F(iii): finite buffer + TTL conservation on the same trace episode.
        SimParams pf = p0.copy();
        pf.edgeBufferCapacity = 50;
        pf.packetTTLSeconds = 30.0;
        BackfillSim.run(pf.copy(), "fifo", tmp.toString(), "trF_finite_fifo");
        Table t = new Table(tmp.resolve("trF_finite_fifo_run.csv"));
        check(t.rows.size() == 1, "trF_finite_fifo_run.csv must hold header + 1 row");
        long genNew = t.l(0, "genNew"), genBack = t.l(0, "genBack");
        long delivNew = t.l(0, "delivNew"), delivBack = t.l(0, "delivBack");
        long leftNew = t.l(0, "leftNew"), leftBack = t.l(0, "leftBack");
        long droppedNew = t.l(0, "droppedNew"), droppedBack = t.l(0, "droppedBack");
        check(genNew == delivNew + leftNew + droppedNew,
                "F(iii) conservation new: genNew=" + genNew + " != deliv+left+dropped="
                        + (delivNew + leftNew + droppedNew));
        check(genBack == delivBack + leftBack + droppedBack,
                "F(iii) conservation back: genBack=" + genBack + " != deliv+left+dropped="
                        + (delivBack + leftBack + droppedBack));
        long genTot = genNew + genBack;
        long dropTot = droppedNew + droppedBack;
        check(dropTot > 0, "F(iii) finite buffer/TTL never dropped a unit (capacity 50 should bind during outages)");
        check(Math.abs(t.d(0, "plr") - (genTot > 0 ? (double) dropTot / (double) genTot : 0.0)) < 1e-5,
                "F(iii) plr != dropped/generated");
        check(Math.abs(t.d(0, "goodput") - (genTot > 0 ? (double) (delivNew + delivBack) / (double) genTot : 0.0)) < 1e-5,
                "F(iii) goodput != delivered/generated");
        ok("F(iii) finite-buffer/TTL conservation: generated == delivered + left + dropped (plr/goodput consistent)");
    }

    /** F(ii): DcContexts differing only in effCapRatio* must give identical v36 frames. */
    private static void partFCeffInvariance() {
        check(CausalTelemetry.FEATURE_DIM == 19 && CausalTelemetry.featureNames().size() == 19,
                "F(ii) v36 frame must have 19 features, got " + CausalTelemetry.FEATURE_DIM);
        for (String name : CausalTelemetry.featureNames()) {
            check(!name.toLowerCase().contains("effcap"),
                    "F(ii) v36 feature name must not expose Ceff/effCapRatio: " + name);
        }
        List<FakeEdge> edges = new ArrayList<>();
        FakeEdge e0 = new FakeEdge(0, true);
        e0.newQ.addAll(List.of(1.0, 2.0, 3.0));
        e0.backQ.addAll(List.of(0.5, 0.6));
        edges.add(e0);
        FakeEdge e1 = new FakeEdge(1, false);
        e1.backQ.addAll(List.of(0.1, 0.2, 0.3, 0.4));
        edges.add(e1);
        edges.add(new FakeEdge(2, true));
        List<EdgeQueueView> views = new ArrayList<EdgeQueueView>(edges);
        CausalTelemetry.DcContext ctxA = new CausalTelemetry.DcContext(
                1.0, 1.0, 1.0, 100L, 500L, 80L, 20L, CausalTelemetry.PREV_RR, 90L, 70L, 12.0);
        CausalTelemetry.DcContext ctxB = new CausalTelemetry.DcContext(
                0.13, 0.42, 0.77, 100L, 500L, 80L, 20L, CausalTelemetry.PREV_RR, 90L, 70L, 12.0);
        double[] fa = CausalTelemetry.extract(views, 10.0, 120.0, 1200.0, 0.1, ctxA);
        double[] fb = CausalTelemetry.extract(views, 10.0, 120.0, 1200.0, 0.1, ctxB);
        check(Arrays.equals(fa, fb), "F(ii) extract() changed when only DcContext effCapRatio* fields differ");
        ok("F(ii) Ceff unobservability: effCapRatio-only DcContext changes leave the v36 frame bit-identical");
    }
    // =====================================================================================
    // PART G - param_edge latency microbenchmark (Phase 4-Train-C)
    // =====================================================================================

    /** Counting sink for latency loops: grants counted, queues never drain (identical path per sample). */
    private static final class CountingSink implements AllocationSink {
        long total;
        @Override public void grant(int edgeIndex, boolean isNew, int count) { if (count > 0) total += count; }
    }

    private static List<FakeEdge> stubEdges(int n) {
        List<FakeEdge> edges = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            FakeEdge e = new FakeEdge(i, true);
            for (int k = 0; k < 300; k++) e.newQ.add(90.0 + k * 0.01 + i * 0.001);
            for (int k = 0; k < 300; k++) e.backQ.add(10.0 + k * 0.01 + i * 0.001);
            edges.add(e);
        }
        return edges;
    }

    private static String fmtLat(long[] nanos) {
        long[] s = nanos.clone();
        java.util.Arrays.sort(s);
        double med = s[(int) Math.round(0.50 * (s.length - 1))] / 1000.0;
        double p95 = s[(int) Math.round(0.95 * (s.length - 1))] / 1000.0;
        double p99 = s[(int) Math.round(0.99 * (s.length - 1))] / 1000.0;
        return String.format(java.util.Locale.ROOT, "med=%.1f p95=%.1f p99=%.1f", med, p95, p99);
    }

    private static void partGLatency() {
        System.out.println("[SelfTest] --- G. param_edge latency microbenchmark (Train-C) ---");
        // Segments: a=obs build (extract+occ+stack), b=MLP forward, c=C2 allocation
        // (ParamEdgePolicy + counting sink), d=total ParamEdgeMlpPolicy.allocate (macro
        // cadence: MLP recompute every 5th call). Samples adaptive per N:
        // max(2000, min(20000, 200000/N)); warmup = min(2000, samples). Counting sink
        // never pops, so every sample replays the identical allocation path.
        ParamEdgeMlpPolicy.Weights w = null;
        try {
            w = ParamEdgeMlpPolicy.loadWeights(Path.of("models/param_edge_balanced_s101.json"));
        } catch (Exception e) {
            System.out.println("[SelfTest] note: Part G b/d segments skipped (weights load failed: " + e.getMessage() + ")");
        }
        ParamEdgePolicy.setRb(0.5f); ParamEdgePolicy.setBetaOcc(0.3f); ParamEdgePolicy.setBetaAge(0.2f);
        SimParams p = new SimParams();
        p.centerCapacity = 1200.0; p.decisionInterval = 0.1; p.edgeBufferCapacity = 2000;
        double tok = 120.0;
        for (int n : new int[] {6, 16, 32, 64, 100, 500, 1000}) {
            List<FakeEdge> edges = stubEdges(n);
            List<EdgeQueueView> views = new ArrayList<>(edges);
            int samples = Math.max(2000, Math.min(20000, 200000 / n));
            int warm = Math.min(2000, samples);
            ParamEdgeMlpPolicy.resetHistory();
            for (int i = 0; i < warm; i++) ParamEdgeMlpPolicy.buildObs(views, 100.0, tok, p);
            long[] aN = new long[samples];
            for (int i = 0; i < samples; i++) {
                long t0 = System.nanoTime();
                ParamEdgeMlpPolicy.buildObs(views, 100.0, tok, p);
                aN[i] = System.nanoTime() - t0;
            }
            String aS = fmtLat(aN);
            String bS = "med=NaN p95=NaN p99=NaN", dS = bS;
            if (w != null) {
                double[] obs = ParamEdgeMlpPolicy.buildObs(views, 100.0, tok, p);
                for (int i = 0; i < warm; i++) ParamEdgeMlpPolicy.forward(obs, w);
                long[] bN = new long[samples];
                for (int i = 0; i < samples; i++) {
                    long t0 = System.nanoTime();
                    ParamEdgeMlpPolicy.forward(obs, w);
                    bN[i] = System.nanoTime() - t0;
                }
                bS = fmtLat(bN);
            }
            String cS;
            {
                ParamEdgePolicy pol = new ParamEdgePolicy();
                CountingSink sink = new CountingSink();
                for (int i = 0; i < warm; i++) pol.allocate(100.0, tok, views, sink, p);
                long[] cN = new long[samples];
                for (int i = 0; i < samples; i++) {
                    long t0 = System.nanoTime();
                    pol.allocate(100.0, tok, views, sink, p);
                    cN[i] = System.nanoTime() - t0;
                }
                cS = fmtLat(cN);
            }
            if (w != null) {
                ParamEdgeMlpPolicy mlp = new ParamEdgeMlpPolicy();
                CountingSink sink = new CountingSink();
                ParamEdgeMlpPolicy.resetHistory();
                for (int i = 0; i < warm; i++) mlp.allocate(100.0, tok, views, sink, p);
                long[] dN = new long[samples];
                for (int i = 0; i < samples; i++) {
                    long t0 = System.nanoTime();
                    mlp.allocate(100.0, tok, views, sink, p);
                    dN[i] = System.nanoTime() - t0;
                }
                dS = fmtLat(dN);
            }
            System.out.println(String.format(java.util.Locale.ROOT,
                    "LATENCY N=%d a_%s b_%s c_%s d_%s (us, samples=%d)", n, aS, bS, cS, dS, samples));
        }
        ok("G param_edge latency microbenchmark printed (a=obs b=forward c=C2-alloc d=MLP-alloc, macro tick, us)");
    }

    // =====================================================================================
    // PART H - param_edge MLP forward parity vs fixture vectors (Phase 4-Train-C)
    // =====================================================================================

    private static void partHForwardParity() {
        System.out.println("[SelfTest] --- H. param_edge MLP forward parity (Train-C) ---");
        Path csv = Path.of("ml/tests/java_mlp_vectors.csv");
        if (!Files.exists(csv)) {
            System.out.println("[SelfTest] H skipped: fixture missing");
            return;
        }
        try {
            List<String> lines = Files.readAllLines(csv);
            check(!lines.isEmpty(), "H fixture empty");
            String[] hdr = lines.get(0).split(",", -1);
            Map<String, Integer> col = new HashMap<>();
            for (int i = 0; i < hdr.length; i++) col.put(hdr[i].trim(), i);
            check(col.containsKey("model_id") && col.containsKey("obs0") && col.containsKey("exp0"),
                    "H fixture header missing model_id/obs/exp columns");
            Map<String, Double> worst = new java.util.LinkedHashMap<>();
            Map<String, ParamEdgeMlpPolicy.Weights> loaded = new HashMap<>();
            for (int r = 1; r < lines.size(); r++) {
                if (lines.get(r).isBlank()) continue;
                String[] cells = lines.get(r).split(",", -1);
                String mid = cells[col.get("model_id")].trim();
                ParamEdgeMlpPolicy.Weights w = loaded.computeIfAbsent(mid, k -> {
                    try { return ParamEdgeMlpPolicy.loadWeights(Path.of("models", k + ".json")); }
                    catch (Exception e) { throw new IllegalStateException("H cannot load weights for " + k, e); }
                });
                double[] obs = new double[55];
                for (int j = 0; j < 55; j++) obs[j] = Double.parseDouble(cells[col.get("obs" + j)].trim());
                double[] out = ParamEdgeMlpPolicy.forward(obs, w);
                double md = 0.0;
                for (int j = 0; j < 3; j++) {
                    double exp = Double.parseDouble(cells[col.get("exp" + j)].trim());
                    md = Math.max(md, Math.abs(out[j] - exp));
                }
                worst.merge(mid, md, Math::max);
            }
            for (Map.Entry<String, Double> e : worst.entrySet()) {
                System.out.println("[SelfTest] H model " + e.getKey() + " max_abs_diff=" + e.getValue());
                check(e.getValue() < 1e-6, "H forward parity " + e.getKey() + ": max_abs_diff " + e.getValue() + " >= 1e-6");
            }
            ok("H param_edge forward parity vs fixture (" + worst.size() + " models, all diffs < 1e-6)");
        } catch (Exception e) {
            check(false, "H forward parity failed with exception: " + e);
        }
    }

    // =====================================================================================
    // reporting
    // =====================================================================================

    private static void check(boolean ok, String what) {
        hardChecks++;
        if (!ok) {
            System.err.println("[SelfTest] FAILED: " + what);
            System.exit(1);
        }
    }

    private static void ok(String what) { System.out.println("[SelfTest] ok: " + what); }

    private static void soft(boolean ok, String what) { if (!ok) warn("expectation: " + what); }

    private static void warn(String what) {
        warnings++;
        System.out.println("[SelfTest] WARN: " + what);
    }

    private static void finish(Path tmp) {
        System.out.println("[SelfTest] ALL CHECKS PASSED (" + hardChecks + " hard checks, " + warnings + " warning(s)"
                + (tmp != null ? ", output " + tmp : "") + ")");
    }

    private SelfTest() { throw new AssertionError(); }
}
