package backfill.policy;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import backfill.SimParams;

/**
 * MLP param_edge policy (Phase 4-Train-C Step 1B, key "param_edge_mlp"): pure-Java mirror
 * of the Python twin MLP policy. Every 5th allocate call it rebuilds the 55-dim stacked
 * observation, runs the exported tanh MLP forward pass, sets the ParamEdgePolicy statics
 * (rb/betaOcc/betaAge) from the clipped action, and delegates allocation to a fresh
 * ParamEdgePolicy (single-threaded sim assumption: history and statics are JVM-wide
 * mutable state, same pattern as ParamEdgePolicy's own statics).
 *
 * <p>Observation (55 = 3 stacked frames x 18 + prev_R, frame-major oldest first):
 * frame = CausalTelemetry.extract(...)[0..14] (v36 base) + total-occupancy triple
 * [maxUpBufOcc, meanUpBufOcc, fracUpBufNearFull(occ&gt;=0.70)] over observed-up edges
 * (connected() views: live in IDEAL, believed-up shadow views in IMPERFECT), occ_i =
 * (newCount+backCount)/edgeBufferCapacity (all zero when capacity &lt;= 0 or no
 * observed-up edge) — mapping mirrors ml/env/obs_spec.py [15..17] and the exported
 * obs_feature_names order (frame0..2 x 18, then prev_R). Stack initialises by repeating
 * the first frame; a backwards clock (now &lt; lastNow) reinitialises the stack.
 * prev_R (index 54) is the last executed rb (0.0 initially). Every feature is clipped to
 * [-10, 10] with NaN mapped to 0, matching the twin.</p>
 *
 * <p>Weights are lazy-loaded once from the JSON named by system property
 * backfill.paramEdgeJson (default models/param_edge_balanced_s101.json) using the minimal
 * recursive-descent parser below (schema: weights{W0,b0,W1,b1,W_out,b_out}, obs_dim).
 * Forward: h1=tanh(W0 x+b0), h2=tanh(W1 h1+b1), out=clip(W_out h2+b_out, 0, 1) in double
 * (Python computes in float32; parsed values widen float-&gt;double, parity tolerance
 * 1e-6 abs on outputs).</p>
 */
public final class ParamEdgeMlpPolicy implements SchedulingPolicy {

    static final int BASE18 = 18;
    static final int STACK = 3;
    static final int OBS_DIM = 55;
    private static final int CADENCE = 5;

    /** Exported MLP weights (torch Linear layout [out,in]). */
    public static final class Weights {
        double[][] w0; double[] b0;
        double[][] w1; double[] b1;
        double[][] wOut; double[] bOut;
        int obsDim;
        String modelId;
    }

    private static volatile Weights weights;
    private static volatile String jsonPathOverride = null;
    private static volatile long callCounter = 0;
    private static volatile double lastNow = Double.NEGATIVE_INFINITY;
    private static volatile double lastRb = 0.0;
    private static volatile double lastBo = 0.0;
    private static volatile double lastBa = 0.0;
    private static final double[][] frameHist = new double[STACK][BASE18];
    private static volatile boolean histInit = false;

    @Override public String key() { return "param_edge_mlp"; }
    @Override public String displayName() { return "MLP param_edge (exported JSON)"; }
    @Override public String description() {
        return "Exported tanh-MLP over the 55-dim shadow-causal stacked observation; sets "
             + "ParamEdgePolicy (rb/betaOcc/betaAge) every 5 ticks and delegates allocation (C2).";
    }

    // ------------------------------------------------------------ weights loading

    /** Loads and parses an exported policy JSON (schema: weights{...}, obs_dim, model_id). */
    public static Weights loadWeights(Path jsonPath) throws IOException {
        Object root = new JsonParser(Files.readString(jsonPath)).parseValue();
        if (!(root instanceof Map<?, ?> rootMap)) {
            throw new IOException("policy JSON root is not an object: " + jsonPath);
        }
        Object wObj = rootMap.get("weights");
        if (!(wObj instanceof Map<?, ?> wm)) {
            throw new IOException("policy JSON has no weights object: " + jsonPath);
        }
        Weights w = new Weights();
        w.w0 = toMatrix(wm.get("W0"), "W0", jsonPath);
        w.b0 = toVector(wm.get("b0"), "b0", jsonPath);
        w.w1 = toMatrix(wm.get("W1"), "W1", jsonPath);
        w.b1 = toVector(wm.get("b1"), "b1", jsonPath);
        w.wOut = toMatrix(wm.get("W_out"), "W_out", jsonPath);
        w.bOut = toVector(wm.get("b_out"), "b_out", jsonPath);
        Object od = rootMap.get("obs_dim");
        w.obsDim = od instanceof Number num ? num.intValue() : OBS_DIM;
        Object mid = rootMap.get("model_id");
        w.modelId = mid instanceof String s ? s : jsonPath.getFileName().toString();
        return w;
    }

    /** Overrides the weights JSON path (BatchRunMain jobs mode) and invalidates the cache. */
    public static void setJsonPath(String path) {
        jsonPathOverride = path;
        invalidateWeights();
    }

    /** Clears cached weights and history state; next allocate behaves as a fresh instance. */
    public static void invalidateWeights() {
        synchronized (ParamEdgeMlpPolicy.class) {
            weights = null;
        }
        resetHistory();
    }

    private static Weights ensureWeights() {
        Weights w = weights;
        if (w != null) return w;
        synchronized (ParamEdgeMlpPolicy.class) {
            if (weights != null) return weights;
            String prop = jsonPathOverride != null ? jsonPathOverride
                    : System.getProperty("backfill.paramEdgeJson", "models/param_edge_balanced_s101.json");
            try {
                weights = loadWeights(Path.of(prop));
            } catch (IOException e) {
                throw new IllegalStateException("param_edge_mlp: cannot load weights from " + prop, e);
            }
            return weights;
        }
    }

    private static double[][] toMatrix(Object o, String name, Path p) throws IOException {
        if (!(o instanceof List<?> rows)) throw new IOException("weights." + name + " is not an array in " + p);
        double[][] m = new double[rows.size()][];
        for (int i = 0; i < rows.size(); i++) {
            if (!(rows.get(i) instanceof List<?> row)) throw new IOException("weights." + name + "[" + i + "] is not an array in " + p);
            m[i] = new double[row.size()];
            for (int j = 0; j < row.size(); j++) {
                if (!(row.get(j) instanceof Number num)) throw new IOException("weights." + name + "[" + i + "][" + j + "] is not a number in " + p);
                m[i][j] = num.doubleValue();
            }
        }
        return m;
    }

    private static double[] toVector(Object o, String name, Path p) throws IOException {
        if (!(o instanceof List<?> row)) throw new IOException("weights." + name + " is not an array in " + p);
        double[] v = new double[row.size()];
        for (int i = 0; i < row.size(); i++) {
            if (!(row.get(i) instanceof Number num)) throw new IOException("weights." + name + "[" + i + "] is not a number in " + p);
            v[i] = num.doubleValue();
        }
        return v;
    }

    /** Minimal recursive-descent JSON parser (objects/arrays/strings/numbers/literals). */
    static final class JsonParser {
        private final String s;
        private int pos;

        JsonParser(String s) { this.s = s; }

        Object parseValue() throws IOException {
            skipWs();
            Object v = parseAny();
            skipWs();
            if (pos != s.length()) throw err("trailing characters");
            return v;
        }

        private Object parseAny() throws IOException {
            skipWs(); // exporter pretty-prints spaces after ':' and ',' (object values, array elements)
            if (pos >= s.length()) throw err("unexpected end of input");
            char c = s.charAt(pos);
            return switch (c) {
                case '{' -> parseObject();
                case '[' -> parseArray();
                case '"' -> parseString();
                case 't' -> { expect("true"); yield Boolean.TRUE; }
                case 'f' -> { expect("false"); yield Boolean.FALSE; }
                case 'n' -> { expect("null"); yield null; }
                default -> parseNumber();
            };
        }

        private Map<String, Object> parseObject() throws IOException {
            Map<String, Object> m = new LinkedHashMap<>();
            pos++; // '{'
            skipWs();
            if (peek('}')) { pos++; return m; }
            while (true) {
                skipWs();
                String k = parseString();
                skipWs();
                expect(':');
                m.put(k, parseAny());
                skipWs();
                if (peek(',')) { pos++; continue; }
                if (peek('}')) { pos++; return m; }
                throw err("expected ',' or '}' in object");
            }
        }

        private List<Object> parseArray() throws IOException {
            List<Object> l = new ArrayList<>();
            pos++; // '['
            skipWs();
            if (peek(']')) { pos++; return l; }
            while (true) {
                l.add(parseAny());
                skipWs();
                if (peek(',')) { pos++; continue; }
                if (peek(']')) { pos++; return l; }
                throw err("expected ',' or ']' in array");
            }
        }

        private String parseString() throws IOException {
            if (!peek('"')) throw err("expected string");
            pos++;
            StringBuilder sb = new StringBuilder();
            while (pos < s.length()) {
                char c = s.charAt(pos++);
                if (c == '"') return sb.toString();
                if (c == '\\') {
                    if (pos >= s.length()) break;
                    char e = s.charAt(pos++);
                    switch (e) {
                        case 'n' -> sb.append('\n');
                        case 't' -> sb.append('\t');
                        case 'r' -> sb.append('\r');
                        case 'b' -> sb.append('\b');
                        case 'f' -> sb.append('\f');
                        case 'u' -> {
                            if (pos + 4 > s.length()) throw err("bad unicode escape");
                            sb.append((char) Integer.parseInt(s.substring(pos, pos + 4), 16));
                            pos += 4;
                        }
                        default -> sb.append(e);
                    }
                } else {
                    sb.append(c);
                }
            }
            throw err("unterminated string");
        }

        private Double parseNumber() throws IOException {
            int start = pos;
            while (pos < s.length() && "-+0123456789.eE".indexOf(s.charAt(pos)) >= 0) pos++;
            if (pos == start) throw err("expected a value");
            try {
                return Double.parseDouble(s.substring(start, pos));
            } catch (NumberFormatException ex) {
                throw err("bad number '" + s.substring(start, pos) + "'");
            }
        }

        private void expect(String lit) throws IOException {
            if (!s.startsWith(lit, pos)) throw err("expected '" + lit + "'");
            pos += lit.length();
        }

        private void expect(char c) throws IOException {
            skipWs();
            if (!peek(c)) throw err("expected '" + c + "'");
            pos++;
        }

        private boolean peek(char c) { return pos < s.length() && s.charAt(pos) == c; }

        private void skipWs() {
            while (pos < s.length()) {
                char c = s.charAt(pos);
                if (c == ' ' || c == '\n' || c == '\r' || c == '\t') pos++; else break;
            }
        }

        private IOException err(String msg) {
            return new IOException("policy JSON parse error at offset " + pos + ": " + msg);
        }
    }

    // ------------------------------------------------------------ forward pass

    /** Forward pass with explicitly supplied weights: clip(tanh MLP, 0, 1), dim 3. */
    public static double[] forward(double[] obs, Weights w) {
        double[] h1 = apply(w.w0, w.b0, obs, true);
        double[] h2 = apply(w.w1, w.b1, h1, true);
        double[] out = apply(w.wOut, w.bOut, h2, false);
        for (int i = 0; i < out.length; i++) {
            out[i] = Math.max(0.0, Math.min(1.0, out[i]));
        }
        return out;
    }

    /** Forward pass with the lazily loaded JVM-wide weights. */
    public static double[] forward(double[] obs) {
        return forward(obs, ensureWeights());
    }

    private static double[] apply(double[][] w, double[] b, double[] x, boolean tanh) {
        double[] y = new double[w.length];
        for (int i = 0; i < w.length; i++) {
            double acc = b[i];
            double[] row = w[i];
            for (int j = 0; j < row.length; j++) acc += row[j] * x[j];
            y[i] = tanh ? Math.tanh(acc) : acc;
        }
        return y;
    }

    // ------------------------------------------------------------ observation

    private static double clip10(double v) {
        return Double.isNaN(v) ? 0.0 : Math.max(-10.0, Math.min(10.0, v));
    }

    /**
     * Builds the 55-dim stacked observation and advances the frame history.
     * Frame = CausalTelemetry.extract(...)[0..14] + total-occ triple (see class javadoc);
     * stacking is frame-major oldest-first with first-frame repetition at reset;
     * a backwards clock (now &lt; lastNow) reinitialises the stack. prev_R (index 54) is
     * the last executed rb (0.0 before the first recompute).
     */
    public static double[] buildObs(List<EdgeQueueView> edges, double now, double tokens, SimParams params) {
        double[] base = CausalTelemetry.extract(edges, now, tokens, params.centerCapacity, params.decisionInterval);
        double[] frame = new double[BASE18];
        System.arraycopy(base, 0, frame, 0, 15);
        int cap = params.edgeBufferCapacity;
        if (cap > 0) {
            double mx = 0.0, sum = 0.0;
            int upCount = 0, nearFull = 0;
            for (EdgeQueueView v : edges) {
                if (!v.connected()) continue;
                double occ = (double) (v.newCount() + v.backCount()) / (double) cap;
                if (occ > mx) mx = occ;
                sum += occ;
                upCount++;
                if (occ >= 0.70) nearFull++;
            }
            if (upCount > 0) {
                frame[15] = mx;
                frame[16] = sum / upCount;
                frame[17] = (double) nearFull / upCount;
            }
        }
        for (int i = 0; i < BASE18; i++) frame[i] = clip10(frame[i]);

        if (!histInit || now < lastNow) {
            for (int f = 0; f < STACK; f++) System.arraycopy(frame, 0, frameHist[f], 0, BASE18);
            histInit = true;
        } else {
            System.arraycopy(frameHist[1], 0, frameHist[0], 0, BASE18);
            System.arraycopy(frameHist[2], 0, frameHist[1], 0, BASE18);
            System.arraycopy(frame, 0, frameHist[2], 0, BASE18);
        }
        lastNow = now;

        double[] obs = new double[OBS_DIM];
        int k = 0;
        for (int f = 0; f < STACK; f++) {
            System.arraycopy(frameHist[f], 0, obs, k, BASE18);
            k += BASE18;
        }
        obs[k] = clip10(lastRb);
        return obs;
    }

    /** Last refreshed MLP action components (reporting only; 0.0 before first refresh). */
    public double currentRb() { return lastRb; }
    public double currentBetaOcc() { return lastBo; }
    public double currentBetaAge() { return lastBa; }

    /** Clears cadence/history state (SelfTest determinism; also called on clock reset semantics). */
    public static void resetHistory() {
        synchronized (ParamEdgeMlpPolicy.class) {
            callCounter = 0;
            lastNow = Double.NEGATIVE_INFINITY;
            lastRb = 0.0;
            lastBo = 0.0;
            lastBa = 0.0;
            histInit = false;
        }
    }

    // ------------------------------------------------------------ allocate

    @Override
    public void allocate(double now, double tokens, List<EdgeQueueView> edges, AllocationSink sink, SimParams params) {
        long call = callCounter++;
        if (call % CADENCE == 0) {
            double[] action = forward(buildObs(edges, now, tokens, params));
            ParamEdgePolicy.setRb((float) action[0]);
            ParamEdgePolicy.setBetaOcc((float) action[1]);
            ParamEdgePolicy.setBetaAge((float) action[2]);
            lastRb = action[0];
            lastBo = action[1];
            lastBa = action[2];
        }
        new ParamEdgePolicy().allocate(now, tokens, edges, sink, params);
    }
}