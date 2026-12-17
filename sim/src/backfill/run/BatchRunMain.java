package backfill.run;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import backfill.BackfillSim;
import backfill.SimParams;
import backfill.policy.ParamEdgeMlpPolicy;
import backfill.policy.ParamEdgePolicy;
import backfill.util.TraceLoader;

/**
 * Batch trace runner (Phase 5A): runs MANY trace episodes in ONE JVM to amortise
 * JVM/CloudSim startup, with a fresh JVM per chunk owned by the orchestrator.
 *
 * <p>Positional mode (original):
 * <pre>
 *   java backfill.run.BatchRunMain &lt;outDir&gt; &lt;policyKey&gt; &lt;seed&gt; &lt;episodeTraceDir&gt;...
 * </pre>
 * Per-episode SimParams exactly as RunMain's trace branch; outputs land in
 * {@code <outDir>/<traceLabel(epDir)>/run_trace_s<seed>_<policy>_run.csv}.</p>
 *
 * <p>Jobs mode: {@code java backfill.run.BatchRunMain --jobs <jobsFile.tsv>} — UTF-8 TSV,
 * one job per line, fields:
 * epDir, policyKey, seed, outDir, runName, jsonPath, rb, bo, ba, dppBo, dppBa
 * (empty field = leave default/current). Per job: params built as in positional mode,
 * applyPhase4Props(p) (system props are fixed per JVM by the orchestrator per condition
 * group), then per-job prop application (MLP json path + weights invalidation;
 * ParamEdgePolicy statics; DppC2 beta system properties), then
 * BackfillSim.run(p, policyKey, outDir, runName) with the TSV outDir/runName verbatim.
 * Continue-on-failure: a failing job prints FAILED + stack, then the next job runs;
 * exit 0 if at least one job succeeded, 1 only if all failed (completed CSVs on disk).
 * already on disk for orchestrator resume). System.gc() after every episode/job
 * (Train-B/C OOM lesson: sequential in-JVM trace runs accumulate heap).</p>
 */
public final class BatchRunMain {

    public static void main(String[] args) {
        if (args.length >= 1 && "--jobs".equals(args[0])) {
            if (args.length != 2) {
                System.err.println("usage: BatchRunMain --jobs <jobsFile.tsv>");
                System.exit(2);
            }
            runJobs(Path.of(args[1]));
            return;
        }
        if (args.length < 4) {
            System.err.println("usage: BatchRunMain <outDir> <policyKey> <seed> <episodeTraceDir>...");
            System.exit(2);
        }
        String outDir = args[0];
        String policyKey = args[1];
        long seed = Long.parseLong(args[2]);
        int total = args.length - 3;

        RunMain.applyParamEdgeProps();

        for (int i = 0; i < total; i++) {
            String epDir = args[3 + i];
            try {
                SimParams p = traceParams(epDir, seed);
                String epOutDir = Path.of(outDir, RunMain.traceLabel(epDir)).toString();
                Files.createDirectories(Path.of(epOutDir));
                String runName = RunMain.defaultRunName(policyKey, "trace", seed);
                double end = BackfillSim.run(p, policyKey, epOutDir, runName);
                System.out.println("[batch] " + (i + 1) + "/" + total + " " + epDir + " end=" + fmt(end));
                System.out.flush();
                System.gc();
            } catch (Exception e) {
                System.err.println("[batch] FAILED episode " + (i + 1) + "/" + total + " " + epDir + ": " + e);
                e.printStackTrace();
                System.exit(1);
            }
        }
        System.out.println("[batch] DONE " + total + " episodes");
        System.out.flush();
    }

    /** Jobs mode: TSV of (epDir, policyKey, seed, outDir, runName, jsonPath, rb, bo, ba, dppBo, dppBa). */
    private static void runJobs(Path jobsFile) {
        List<String> lines;
        try {
            lines = Files.readAllLines(jobsFile, StandardCharsets.UTF_8);
        } catch (Exception e) {
            System.err.println("[jobs] FAILED reading jobs file " + jobsFile + ": " + e);
            System.exit(1);
            return;
        }
        // Collect non-blank job lines first so i/total matches the executed count.
        java.util.List<String[]> jobs = new java.util.ArrayList<>();
        for (String line : lines) {
            if (line.isBlank()) continue;
            String[] f = line.split("\t", -1);
            String[] padded = new String[11];
            for (int k = 0; k < 11; k++) padded[k] = k < f.length ? f[k].trim() : "";
            jobs.add(padded);
        }
        int total = jobs.size();
        int succeeded = 0, failed = 0;
        int maxJobs = 12;
        try {
            String mj = System.getProperty("backfill.batchMaxJobs");
            if (mj != null && !mj.isBlank()) maxJobs = Integer.parseInt(mj.trim());
        } catch (NumberFormatException e) {
            System.err.println("[jobs] FAILED parsing backfill.batchMaxJobs: " + e);
            System.exit(1);
        }
        RunMain.applyParamEdgeProps();
        for (int i = 0; i < total; i++) {
            String[] f = jobs.get(i);
            String epDir = f[0], policyKey = f[1];
            if (i >= maxJobs) {
                // Self-limit heap creep across BackfillSim.run calls in one JVM
                // (CloudSim static retention; chunk JVMs died mid-chunk at rc=1):
                // stop gracefully, orchestrator resumes remaining jobs in a fresh JVM.
                System.out.println("[jobs] chunk-limit reached " + i + "/" + total);
                System.out.println("[jobs] DONE " + total + " episodes (" + succeeded + " succeeded, " + failed + " failed)");
                System.out.flush();
                return;
            }
            System.out.println("[jobs] " + (i + 1) + "/" + total + " " + epDir + " " + policyKey);
            System.out.flush();
            try {
                long seed = Long.parseLong(f[2]);
                String outDir = f[3];
                String runName = f[4].isBlank() ? RunMain.defaultRunName(policyKey, "trace", seed) : f[4];
                SimParams p = traceParams(epDir, seed);
                RunMain.applyPhase4Props(p);
                if (!f[5].isBlank()) {
                    ParamEdgeMlpPolicy.setJsonPath(f[5]);
                }
                if (!f[6].isBlank()) ParamEdgePolicy.setRb(Float.parseFloat(f[6]));
                if (!f[7].isBlank()) ParamEdgePolicy.setBetaOcc(Float.parseFloat(f[7]));
                if (!f[8].isBlank()) ParamEdgePolicy.setBetaAge(Float.parseFloat(f[8]));
                if (!f[9].isBlank()) System.setProperty("backfill.dppC2BetaOcc", f[9]);
                if (!f[10].isBlank()) System.setProperty("backfill.dppC2BetaAge", f[10]);
                Files.createDirectories(Path.of(outDir));
                double end = BackfillSim.run(p, policyKey, outDir, runName);
                succeeded++;
                System.out.println("[jobs] " + (i + 1) + "/" + total + " " + epDir + " " + policyKey + " end=" + fmt(end));
                System.out.flush();
                System.gc();
            } catch (Throwable t) {
                // Continue-on-failure: catch Throwable (incl. OutOfMemoryError from
                // cross-run heap creep, which an Exception catch cannot see), log, gc,
                // and move to the next job; completed CSVs stay on disk for resume.
                failed++;
                System.err.println("[jobs] FAILED " + (i + 1) + "/" + total + " " + epDir + " " + policyKey + ": " + t);
                t.printStackTrace();
                System.err.flush();
                System.gc();
            }
        }
        System.out.println("[jobs] DONE " + total + " episodes (" + succeeded + " succeeded, " + failed + " failed)");
        System.out.flush();
        if (succeeded == 0) {
            System.err.println("[jobs] FAILED all " + total + " jobs");
            System.exit(1);
        }
    }

    /** Builds trace-mode SimParams exactly as RunMain's trace branch (+ rate-limit prop). */
    private static SimParams traceParams(String epDir, long seed) throws Exception {
        SimParams p = ScenarioGrid.base().copy();
        p.name = RunMain.traceLabel(epDir);
        p.numEdges = TraceLoader.peekNumEdges(epDir);
        p.trafficMode = SimParams.TrafficMode.TRACE;
        p.outageMode = SimParams.OutageMode.TRACE;
        p.traceDir = epDir;
        String cm = System.getProperty("backfill.capacityMode");
        if (cm != null && cm.equalsIgnoreCase("TRACE")) {
            p.capacityMode = SimParams.CapacityMode.TRACE;
            String cd = System.getProperty("backfill.capacityDir");
            p.capacityDir = (cd != null && !cd.isBlank()) ? cd : epDir;
        }
        p.seed = seed;
        String rlf = System.getProperty("backfill.rateLimitFactor");
        if (rlf != null && !rlf.isBlank()) {
            p.rateLimitFactor = Double.parseDouble(rlf);
        }
        return p;
    }

    private static String fmt(double d) {
        return String.format(java.util.Locale.ROOT, "%.3f", d);
    }

    private BatchRunMain() { }
}