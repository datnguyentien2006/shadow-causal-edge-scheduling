package backfill.util;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Loads one canonical trace episode directory (traffic.csv / outages.csv / meta.json,
 * produced by ml/data/prepare_traces.py) for the Java trace-driven hooks.
 * Canonical tick t (0.1 s) maps to sim time t * 0.1; arrivals of a tick are spread
 * deterministically inside the tick (tick start + k * 0.1 / count).
 */
public final class TraceLoader {

    private TraceLoader() { }

    // Single-entry episode cache (Phase 5A acceleration): last canonical dir -> RAW
    // parsed episode data (plain arrays/lists, no iterator state), amortising CSV parsing
    // across batch jobs grouped by episode. FRESHNESS CONTRACT (parity fix #2): every
    // load call returns a DEEP COPY of the cached raw data, never the cached objects
    // themselves - consumers wrap these in stateful iterators (TraceArrivalDistribution
    // idx pointer, OutageController tracePtr) whose state must start fresh per sim run;
    // copy-on-return guarantees no shared mutable structure crosses runs. (Audit:
    // consumers currently only read the returned data, but the copy makes that
    // irrelevant to correctness.)
    private static String cacheDir = null;
    private static int cacheNumEdges = 0;
    private static double[][] cacheTraffic = null;
    private static List<List<double[]>> cacheOutages = null;

    private static String canonical(String dir) {
        return Path.of(dir).toAbsolutePath().normalize().toString();
    }

    /** Deep copy of cached traffic arrays (fresh outer + inner arrays per call). */
    private static double[][] copyTraffic(double[][] raw) {
        double[][] copy = new double[raw.length][];
        for (int i = 0; i < raw.length; i++) copy[i] = raw[i].clone();
        return copy;
    }

    /** Deep copy of cached outage intervals (fresh lists and interval arrays per call). */
    private static List<List<double[]>> copyOutages(List<List<double[]>> raw) {
        List<List<double[]>> copy = new ArrayList<>(raw.size());
        for (List<double[]> perEdge : raw) {
            List<double[]> edgeCopy = new ArrayList<>(perEdge.size());
            for (double[] iv : perEdge) edgeCopy.add(iv.clone());
            copy.add(edgeCopy);
        }
        return copy;
    }

    private static boolean cacheHit(String dir) {
        return canonical(dir).equals(cacheDir);
    }

    /** Number of edges declared in meta.json (regex read; no JSON dependency). */
    public static int peekNumEdges(String dir) throws IOException {
        if (cacheHit(dir) && cacheNumEdges > 0) return cacheNumEdges;
        String meta = Files.readString(Path.of(dir, "meta.json"));
        Matcher m = Pattern.compile("\"num_edges\"\\s*:\\s*(\\d+)").matcher(meta);
        if (!m.find()) throw new IOException("num_edges not found in " + dir + "/meta.json");
        int n = Integer.parseInt(m.group(1));
        if (!cacheHit(dir)) { cacheDir = canonical(dir); cacheTraffic = null; cacheOutages = null; }
        cacheNumEdges = n;
        return n;
    }

    /** Per-edge absolute arrival timestamps (sim seconds), sorted ascending. */
    public static double[][] loadTrafficTimestamps(String dir, int numEdges) throws IOException {
        if (cacheHit(dir) && cacheTraffic != null && cacheNumEdges == numEdges) return copyTraffic(cacheTraffic);
        List<List<Double>> perEdge = new ArrayList<>();
        for (int i = 0; i < numEdges; i++) perEdge.add(new ArrayList<>());
        for (String line : Files.readAllLines(Path.of(dir, "traffic.csv"))) {
            if (line.startsWith("tick,")) continue;
            String[] p = line.split(",");
            if (p.length < 3) continue;
            int tick = Integer.parseInt(p[0]);
            int edge = Integer.parseInt(p[1]);
            int count = Integer.parseInt(p[2]);
            if (edge < 0 || edge >= numEdges || count <= 0) continue;
            double base = tick * 0.1;
            for (int k = 0; k < count; k++) {
                perEdge.get(edge).add(base + k * (0.1 / count));
            }
        }
        double[][] out = new double[numEdges][];
        for (int i = 0; i < numEdges; i++) {
            List<Double> l = perEdge.get(i);
            double[] a = new double[l.size()];
            for (int k = 0; k < a.length; k++) a[k] = l.get(k);
            out[i] = a;
        }
        cacheDir = canonical(dir); cacheNumEdges = numEdges; cacheTraffic = out;
        return copyTraffic(out);
    }

    /** Per-edge outage intervals [startTick, endTick) converted to sim seconds [a, b). */
    public static List<List<double[]>> loadOutages(String dir, int numEdges) throws IOException {
        if (cacheHit(dir) && cacheOutages != null && cacheNumEdges == numEdges) return copyOutages(cacheOutages);
        List<List<double[]>> perEdge = new ArrayList<>();
        for (int i = 0; i < numEdges; i++) perEdge.add(new ArrayList<>());
        for (String line : Files.readAllLines(Path.of(dir, "outages.csv"))) {
            if (line.startsWith("edge_id,")) continue;
            String[] p = line.split(",");
            if (p.length < 3) continue;
            int edge = Integer.parseInt(p[0]);
            if (edge < 0 || edge >= numEdges) continue;
            double a = Integer.parseInt(p[1]) * 0.1;
            double b = Integer.parseInt(p[2]) * 0.1;
            perEdge.get(edge).add(new double[] { a, b });
        }
        for (List<double[]> l : perEdge) l.sort((x, y) -> Double.compare(x[0], y[0]));
        cacheDir = canonical(dir); cacheNumEdges = numEdges; cacheOutages = perEdge;
        return copyOutages(perEdge);
    }
}