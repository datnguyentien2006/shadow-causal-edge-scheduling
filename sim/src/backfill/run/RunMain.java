package backfill.run;

import java.nio.file.Files;
import java.nio.file.Path;

import backfill.BackfillSim;
import backfill.SimParams;
import backfill.util.TraceLoader;
import backfill.policy.ParamEdgePolicy;

/**
 * Entry point for a single backfill simulation run.
 *
 * <pre>
 *   java backfill.run.RunMain &lt;policyKey&gt; &lt;scenarioName&gt; &lt;seed&gt; [outDir] [runNameOverride] [traceDir]
 * </pre>
 *
 * Synthetic mode: scenarioName from {@link ScenarioGrid} (unchanged behaviour).
 * Trace mode: scenarioName = "trace" and traceDir = canonical episode directory
 * (traffic.csv/outages.csv/meta.json); numEdges/TrafficMode/OutageMode are set from it.
 * Optional system property: -Dbackfill.capacityMode=TRACE makes a trace run replay the
 * episode's capacity.csv as the per-tick token supply (capacityDir = traceDir unless
 * -Dbackfill.capacityDir overrides it). Default CONSTANT keeps synthetic runs unchanged.
 * Optional system property: -Dbackfill.rateLimitFactor=&lt;0..1&gt; sweeps the fixed
 * rate-limit share R = factor * C (default SimParams.rateLimitFactor).
 * Phase 4-Prep properties (all optional, defaults = legacy IDEAL behaviour):
 * backfill.controlPlaneMode=IDEAL|IMPERFECT, backfill.telemetryDelayTicks,
 * backfill.telemetryLossPct, backfill.grantDelayTicks, backfill.switchLagTicks,
 * backfill.switchLagPct, backfill.edgeBufferCapacity, backfill.packetTTLSeconds,
 * backfill.coupledStallMode=true|false, backfill.dcKneeFraction.
 *
 * Writes {@code outDir/runName_*} CSV files (tick time series + run summary), where
 * {@code runName = "run_" + scenario + "_s" + seed + "_" + policyKey}.
 */
public final class RunMain {

    public static void main(String[] args) {
        if (args.length < 3) {
            System.err.println("usage: RunMain <policyKey> <scenarioName> <seed> [outDir] [runNameOverride] [traceDir]");
            System.exit(2);
        }
        try {
            String policyKey = args[0];
            String scenarioName = args[1];
            long seed = Long.parseLong(args[2]);
            String outDir = args.length > 3 ? args[3] : "results/runs";
            String runName = (args.length > 4 && !args[4].isBlank()) ? args[4]
                    : defaultRunName(policyKey, scenarioName, seed);
            String traceDir = args.length > 5 ? args[5] : System.getProperty("backfill.traceDir");

            SimParams p;
            if ("trace".equals(scenarioName)) {
                if (traceDir == null || traceDir.isBlank()) {
                    System.err.println("scenario 'trace' requires traceDir (arg6 or -Dbackfill.traceDir=...)");
                    System.exit(2);
                }
                p = ScenarioGrid.base().copy();
                p.name = traceLabel(traceDir);
                p.numEdges = TraceLoader.peekNumEdges(traceDir);
                p.trafficMode = SimParams.TrafficMode.TRACE;
                p.outageMode = SimParams.OutageMode.TRACE;
                p.traceDir = traceDir;
                String cm = System.getProperty("backfill.capacityMode");
                if (cm != null && cm.equalsIgnoreCase("TRACE")) {
                    p.capacityMode = SimParams.CapacityMode.TRACE;
                    String cd = System.getProperty("backfill.capacityDir");
                    p.capacityDir = (cd != null && !cd.isBlank()) ? cd : traceDir;
                }
            } else {
                p = ScenarioGrid.byName(scenarioName).copy();
            }
            p.seed = seed;
            String rlf = System.getProperty("backfill.rateLimitFactor");
            if (rlf != null && !rlf.isBlank()) {
                p.rateLimitFactor = Double.parseDouble(rlf);
            }
            applyPhase4Props(p);
            applyParamEdgeProps();

            Files.createDirectories(Path.of(outDir));
            double end = BackfillSim.run(p, policyKey, outDir, runName);

            System.out.println("DONE " + runName + " end_sim_time=" + fmt(end));
        } catch (Exception e) {
            System.err.println("FAILED run: " + e);
            e.printStackTrace();
            System.exit(1);
        }
    }

    /** Applies optional Phase 4-Duel ParamEdgePolicy props (defaults rb=0.5, betaOcc=0, betaAge=0). */
    static void applyParamEdgeProps() {
        String v;
        if ((v = System.getProperty("backfill.paramEdgeRb")) != null && !v.isBlank()) ParamEdgePolicy.setRb(Float.parseFloat(v.trim()));
        if ((v = System.getProperty("backfill.paramEdgeBetaOcc")) != null && !v.isBlank()) ParamEdgePolicy.setBetaOcc(Float.parseFloat(v.trim()));
        if ((v = System.getProperty("backfill.paramEdgeBetaAge")) != null && !v.isBlank()) ParamEdgePolicy.setBetaAge(Float.parseFloat(v.trim()));
    }

    /** Applies optional Phase 4-Prep -Dbackfill.* control-plane/buffer/stall properties. */
    static void applyPhase4Props(SimParams p) {
        String v;
        if ((v = System.getProperty("backfill.controlPlaneMode")) != null && !v.isBlank()) {
            p.controlPlaneMode = SimParams.ControlPlaneMode.valueOf(v.trim().toUpperCase(java.util.Locale.ROOT));
        }
        if ((v = System.getProperty("backfill.telemetryDelayTicks")) != null && !v.isBlank()) p.telemetryDelayTicks = Integer.parseInt(v.trim());
        if ((v = System.getProperty("backfill.telemetryLossPct")) != null && !v.isBlank()) p.telemetryLossPct = Integer.parseInt(v.trim());
        if ((v = System.getProperty("backfill.grantDelayTicks")) != null && !v.isBlank()) p.grantDelayTicks = Integer.parseInt(v.trim());
        if ((v = System.getProperty("backfill.switchLagTicks")) != null && !v.isBlank()) p.switchLagTicks = Integer.parseInt(v.trim());
        if ((v = System.getProperty("backfill.switchLagPct")) != null && !v.isBlank()) p.switchLagPct = Integer.parseInt(v.trim());
        if ((v = System.getProperty("backfill.edgeBufferCapacity")) != null && !v.isBlank()) p.edgeBufferCapacity = Integer.parseInt(v.trim());
        if ((v = System.getProperty("backfill.packetTTLSeconds")) != null && !v.isBlank()) p.packetTTLSeconds = Double.parseDouble(v.trim());
        if ((v = System.getProperty("backfill.coupledStallMode")) != null && !v.isBlank()) p.coupledStallMode = Boolean.parseBoolean(v.trim());
        if ((v = System.getProperty("backfill.dcKneeFraction")) != null && !v.isBlank()) p.dcKneeFraction = Double.parseDouble(v.trim());
    }

    static String traceLabel(String traceDir) {
        Path d = Path.of(traceDir).toAbsolutePath();
        String ep = d.getFileName() == null ? "ep" : d.getFileName().toString();
        Path parent = d.getParent();
        String par = (parent == null || parent.getFileName() == null) ? "trace" : parent.getFileName().toString();
        return (par + "_" + ep).replaceAll("[^A-Za-z0-9_.-]", "_");
    }

    static String defaultRunName(String policyKey, String scenarioName, long seed) {
        return "run_" + scenarioName + "_s" + seed + "_" + policyKey;
    }

    private static String fmt(double d) {
        return String.format(java.util.Locale.ROOT, "%.3f", d);
    }
}