package backfill.util;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.TreeMap;

/**
 * Loads the Phase 3 time-varying center supply: capacity.csv in an episode directory
 * (header tick,eff_tokens; tick = canonical 0.1 s tick index, eff_tokens = tokens the
 * center can ingest that tick).
 *
 * <p>tokens(t) for tick index k is the eff_tokens value at tick k, piecewise-constant:
 * missing ticks inherit the previous row's value (the first row's value fills any leading
 * gap), and indices past the last row clamp to the last row. Fails fast (IOException) on a
 * missing/unreadable file, an empty file, or a negative/non-finite eff_tokens value — a real
 * trace episode must never silently fall back to a synthetic constant.</p>
 */
public final class CapacityLoader {

    private CapacityLoader() { }

    /** Loads capacity.csv from an episode directory. */
    public static double[] loadEffTokens(String capacityDir) throws IOException {
        return loadEffTokens(Path.of(capacityDir, "capacity.csv"));
    }

    /** Loads a capacity.csv file into an array indexed by canonical tick (index 0 = tick 0). */
    public static double[] loadEffTokens(Path capacityCsv) throws IOException {
        if (!Files.exists(capacityCsv)) {
            throw new IOException("capacity.csv not found: " + capacityCsv);
        }
        TreeMap<Integer, Double> rows = new TreeMap<>();
        for (String line : Files.readAllLines(capacityCsv)) {
            String s = line.trim();
            if (s.isEmpty() || s.startsWith("tick,")) continue;
            String[] p = s.split(",", -1);
            if (p.length < 2) {
                throw new IOException("malformed capacity.csv row '" + line + "' in " + capacityCsv);
            }
            int tick;
            double eff;
            try {
                tick = Integer.parseInt(p[0].trim());
                eff = Double.parseDouble(p[1].trim());
            } catch (NumberFormatException ex) {
                throw new IOException("malformed capacity.csv row '" + line + "' in " + capacityCsv, ex);
            }
            if (tick < 0 || !Double.isFinite(eff) || eff < 0.0) {
                throw new IOException("invalid capacity.csv row (tick=" + tick + ", eff_tokens=" + eff
                        + ") in " + capacityCsv);
            }
            rows.put(tick, eff); // duplicate tick: last row wins
        }
        if (rows.isEmpty()) {
            throw new IOException("capacity.csv has no data rows: " + capacityCsv);
        }
        int lastTick = rows.lastKey();
        double[] out = new double[lastTick + 1];
        double prev = rows.firstEntry().getValue();
        for (int k = 0; k <= lastTick; k++) {
            Double v = rows.get(k);
            if (v != null) prev = v;
            out[k] = prev;
        }
        return out;
    }

    /**
     * Integer token budget for canonical tick {@code tick}: eff_tokens at that tick rounded
     * to the nearest int (half up), clamped to >= 0 and to the last row past the end.
     */
    public static int tokensAt(double[] effTokens, long tick) {
        if (effTokens == null || effTokens.length == 0) return 0;
        long idx = tick < 0 ? 0L : Math.min(tick, (long) effTokens.length - 1);
        return (int) Math.max(0L, Math.round(effTokens[(int) idx]));
    }

    /** Sum of the per-tick integer budgets over every row (an upper bound on any sub-window sum). */
    public static long totalTokens(double[] effTokens) {
        long sum = 0;
        if (effTokens == null) return 0L;
        for (int i = 0; i < effTokens.length; i++) sum += tokensAt(effTokens, i);
        return sum;
    }

    /** Largest single-tick integer budget (used as one-tick slack in conservation bounds). */
    public static int maxTokens(double[] effTokens) {
        int m = 0;
        if (effTokens == null) return 0;
        for (int i = 0; i < effTokens.length; i++) m = Math.max(m, tokensAt(effTokens, i));
        return m;
    }
}
