import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Self-contained RFC 8259 JSON parser with typed accessors for the V2 Java bridge.
 *
 * <p>No external dependencies. JSON objects become {@link LinkedHashMap}&lt;String,Object&gt;}
 * (insertion order preserved), arrays become {@link ArrayList}&lt;Object&gt;, strings become
 * {@link String}, booleans become {@link Boolean}, {@code null} becomes {@code null}, and every
 * number becomes a finite {@link Double}. Supports scientific notation, negative numbers,
 * standard escapes and {@code \\uXXXX} unicode escapes. Non-finite numeric literals
 * ({@code NaN}, {@code Infinity}, or overflowing exponents) are rejected.</p>
 *
 * <p>This class is intentionally small and strict; it is only a checkpoint / fixture / receipt
 * codec, never a general-purpose serializer.</p>
 */
public final class MiniJsonParser {
    private static final int MAX_DEPTH = 256;

    private final String text;
    private final int length;
    private int pos;
    private int depth;

    private MiniJsonParser(String text) {
        this.text = text;
        this.length = text.length();
    }

    /**
     * Parses one complete JSON document from {@code json}.
     *
     * @throws IllegalArgumentException if the text is malformed or not a single JSON value
     */
    public static Object parse(String json) {
        if (json == null) {
            throw new IllegalArgumentException("JSON input is null");
        }
        MiniJsonParser parser = new MiniJsonParser(json);
        if (parser.length > 0 && parser.text.charAt(0) == '\uFEFF') {
            parser.pos = 1; // tolerate a UTF-8 BOM decoded as a leading character
        }
        parser.skipWhitespace();
        if (parser.pos >= parser.length) {
            throw parser.error("unexpected end of input");
        }
        Object value = parser.parseValue();
        parser.skipWhitespace();
        if (parser.pos != parser.length) {
            throw parser.error("trailing characters after JSON value");
        }
        return value;
    }

    /**
     * Reads a UTF-8 JSON file and parses it with {@link #parse(String)}.
     */
    public static Object parseFile(String path) throws IOException {
        if (path == null) {
            throw new IllegalArgumentException("JSON path is null");
        }
        byte[] bytes = Files.readAllBytes(Path.of(path));
        return parse(new String(bytes, StandardCharsets.UTF_8));
    }

    private Object parseValue() {
        if (pos >= length) {
            throw error("unexpected end of input");
        }
        char c = text.charAt(pos);
        switch (c) {
            case '{':
                return parseObject();
            case '[':
                return parseArray();
            case '"':
                return parseString();
            case 't':
                expectLiteral("true");
                return Boolean.TRUE;
            case 'f':
                expectLiteral("false");
                return Boolean.FALSE;
            case 'n':
                expectLiteral("null");
                return null;
            default:
                if (c == '-' || (c >= '0' && c <= '9')) {
                    return parseNumber();
                }
                throw error("unexpected character '" + c + "'");
        }
    }

    private Map<String, Object> parseObject() {
        if (++depth > MAX_DEPTH) {
            throw error("maximum JSON nesting depth exceeded");
        }
        try {
            pos++; // '{'
            skipWhitespace();
            Map<String, Object> map = new LinkedHashMap<>();
            if (pos < length && text.charAt(pos) == '}') {
                pos++;
                return map;
            }
            while (true) {
                skipWhitespace();
                if (pos >= length || text.charAt(pos) != '"') {
                    throw error("expected object key string");
                }
                String key = parseString();
                skipWhitespace();
                if (pos >= length || text.charAt(pos) != ':') {
                    throw error("expected ':' after object key");
                }
                pos++;
                skipWhitespace();
                Object value = parseValue();
                map.put(key, value);
                skipWhitespace();
                if (pos >= length) {
                    throw error("unterminated object");
                }
                char c = text.charAt(pos);
                if (c == ',') {
                    pos++;
                } else if (c == '}') {
                    pos++;
                    return map;
                } else {
                    throw error("expected ',' or '}' in object");
                }
            }
        } finally {
            depth--;
        }
    }

    private List<Object> parseArray() {
        if (++depth > MAX_DEPTH) {
            throw error("maximum JSON nesting depth exceeded");
        }
        try {
            pos++; // '['
            skipWhitespace();
            List<Object> list = new ArrayList<>();
            if (pos < length && text.charAt(pos) == ']') {
                pos++;
                return list;
            }
            while (true) {
                skipWhitespace();
                list.add(parseValue());
                skipWhitespace();
                if (pos >= length) {
                    throw error("unterminated array");
                }
                char c = text.charAt(pos);
                if (c == ',') {
                    pos++;
                } else if (c == ']') {
                    pos++;
                    return list;
                } else {
                    throw error("expected ',' or ']' in array");
                }
            }
        } finally {
            depth--;
        }
    }

    private String parseString() {
        pos++; // opening quote
        StringBuilder sb = new StringBuilder();
        while (pos < length) {
            char c = text.charAt(pos++);
            if (c == '"') {
                return sb.toString();
            }
            if (c == '\\') {
                if (pos >= length) {
                    throw error("unterminated escape sequence");
                }
                char esc = text.charAt(pos++);
                switch (esc) {
                    case '"':
                        sb.append('"');
                        break;
                    case '\\':
                        sb.append('\\');
                        break;
                    case '/':
                        sb.append('/');
                        break;
                    case 'b':
                        sb.append('\b');
                        break;
                    case 'f':
                        sb.append('\f');
                        break;
                    case 'n':
                        sb.append('\n');
                        break;
                    case 'r':
                        sb.append('\r');
                        break;
                    case 't':
                        sb.append('\t');
                        break;
                    case 'u':
                        sb.append(parseUnicodeEscape());
                        break;
                    default:
                        throw error("invalid escape '\\" + esc + "'");
                }
            } else if (c < 0x20) {
                throw error("unescaped control character in string");
            } else {
                sb.append(c);
            }
        }
        throw error("unterminated string");
    }

    private char parseUnicodeEscape() {
        if (pos + 4 > length) {
            throw error("incomplete unicode escape");
        }
        int value = 0;
        for (int i = 0; i < 4; i++) {
            char h = text.charAt(pos++);
            int digit;
            if (h >= '0' && h <= '9') {
                digit = h - '0';
            } else if (h >= 'a' && h <= 'f') {
                digit = h - 'a' + 10;
            } else if (h >= 'A' && h <= 'F') {
                digit = h - 'A' + 10;
            } else {
                throw error("invalid hex digit in unicode escape");
            }
            value = (value << 4) | digit;
        }
        return (char) value;
    }

    private Double parseNumber() {
        int start = pos;
        if (text.charAt(pos) == '-') {
            pos++;
            if (pos >= length) {
                throw error("incomplete number");
            }
        }
        char c = text.charAt(pos);
        if (c == '0') {
            pos++;
        } else if (c >= '1' && c <= '9') {
            pos++;
            while (pos < length && isDigit(text.charAt(pos))) {
                pos++;
            }
        } else {
            throw error("invalid number");
        }
        if (pos < length && text.charAt(pos) == '.') {
            pos++;
            if (pos >= length || !isDigit(text.charAt(pos))) {
                throw error("expected digits after decimal point");
            }
            while (pos < length && isDigit(text.charAt(pos))) {
                pos++;
            }
        }
        if (pos < length && (text.charAt(pos) == 'e' || text.charAt(pos) == 'E')) {
            pos++;
            if (pos < length && (text.charAt(pos) == '+' || text.charAt(pos) == '-')) {
                pos++;
            }
            if (pos >= length || !isDigit(text.charAt(pos))) {
                throw error("expected digits in exponent");
            }
            while (pos < length && isDigit(text.charAt(pos))) {
                pos++;
            }
        }
        String token = text.substring(start, pos);
        double value;
        try {
            value = Double.parseDouble(token);
        } catch (NumberFormatException e) {
            throw error("invalid number '" + token + "'");
        }
        if (!Double.isFinite(value)) {
            throw error("number is not a finite double: '" + token + "'");
        }
        return Double.valueOf(value);
    }

    private void expectLiteral(String literal) {
        if (!text.regionMatches(pos, literal, 0, literal.length())) {
            throw error("expected '" + literal + "'");
        }
        pos += literal.length();
    }

    private void skipWhitespace() {
        while (pos < length) {
            char c = text.charAt(pos);
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                pos++;
            } else {
                break;
            }
        }
    }

    private static boolean isDigit(char c) {
        return c >= '0' && c <= '9';
    }

    private IllegalArgumentException error(String message) {
        return new IllegalArgumentException("JSON parse error at char " + pos + ": " + message);
    }

    // ------------------------------------------------------------------
    // Typed access helpers
    // ------------------------------------------------------------------

    public static String typeName(Object value) {
        if (value == null) {
            return "null";
        }
        return value.getClass().getSimpleName();
    }

    /**
     * Narrows a parsed JSON object to a string-keyed map.
     */
    @SuppressWarnings("unchecked")
    public static Map<String, Object> asObject(Object value) {
        if (value instanceof Map<?, ?>) {
            return (Map<String, Object>) value;
        }
        throw new IllegalArgumentException("expected JSON object but got " + typeName(value));
    }

    /**
     * Narrows a parsed JSON array to a list.
     */
    @SuppressWarnings("unchecked")
    public static List<Object> asList(Object value) {
        if (value instanceof List<?>) {
            return (List<Object>) value;
        }
        throw new IllegalArgumentException("expected JSON array but got " + typeName(value));
    }

    public static String asString(Object value) {
        if (value instanceof String s) {
            return s;
        }
        throw new IllegalArgumentException("expected JSON string but got " + typeName(value));
    }

    public static double asDouble(Object value) {
        if (value instanceof Number n) {
            double d = n.doubleValue();
            if (!Double.isFinite(d)) {
                throw new IllegalArgumentException("expected finite JSON number but got " + d);
            }
            return d;
        }
        throw new IllegalArgumentException("expected JSON number but got " + typeName(value));
    }

    public static int asInt(Object value) {
        double d = asDouble(value);
        if (d != Math.rint(d) || d < Integer.MIN_VALUE || d > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("expected 32-bit integer JSON number but got " + d);
        }
        return (int) d;
    }

    public static long asLong(Object value) {
        double d = asDouble(value);
        if (d != Math.rint(d) || d < -9.223372036854776E18 || d >= 9.223372036854776E18) {
            throw new IllegalArgumentException("expected 64-bit integer JSON number but got " + d);
        }
        return (long) d;
    }

    public static boolean asBoolean(Object value) {
        if (value instanceof Boolean b) {
            return b.booleanValue();
        }
        throw new IllegalArgumentException("expected JSON boolean but got " + typeName(value));
    }

    public static Object get(Map<String, Object> map, String key) {
        if (map == null) {
            throw new IllegalArgumentException("JSON object is null while reading key '" + key + "'");
        }
        if (!map.containsKey(key)) {
            throw new IllegalArgumentException("missing required JSON key '" + key + "'");
        }
        return map.get(key);
    }

    public static double getDouble(Map<String, Object> map, String key) {
        try {
            return asDouble(get(map, key));
        } catch (IllegalArgumentException e) {
            throw new IllegalArgumentException("key '" + key + "': " + e.getMessage(), e);
        }
    }

    public static int getInt(Map<String, Object> map, String key) {
        try {
            return asInt(get(map, key));
        } catch (IllegalArgumentException e) {
            throw new IllegalArgumentException("key '" + key + "': " + e.getMessage(), e);
        }
    }

    public static long getLong(Map<String, Object> map, String key) {
        try {
            return asLong(get(map, key));
        } catch (IllegalArgumentException e) {
            throw new IllegalArgumentException("key '" + key + "': " + e.getMessage(), e);
        }
    }

    public static String getString(Map<String, Object> map, String key) {
        try {
            return asString(get(map, key));
        } catch (IllegalArgumentException e) {
            throw new IllegalArgumentException("key '" + key + "': " + e.getMessage(), e);
        }
    }

    public static boolean getBoolean(Map<String, Object> map, String key) {
        try {
            return asBoolean(get(map, key));
        } catch (IllegalArgumentException e) {
            throw new IllegalArgumentException("key '" + key + "': " + e.getMessage(), e);
        }
    }

    public static Map<String, Object> getObject(Map<String, Object> map, String key) {
        try {
            return asObject(get(map, key));
        } catch (IllegalArgumentException e) {
            throw new IllegalArgumentException("key '" + key + "': " + e.getMessage(), e);
        }
    }

    public static List<Object> getList(Map<String, Object> map, String key) {
        try {
            return asList(get(map, key));
        } catch (IllegalArgumentException e) {
            throw new IllegalArgumentException("key '" + key + "': " + e.getMessage(), e);
        }
    }

    /**
     * Converts a parsed 1-D numeric array to {@code double[]}.
     */
    public static double[] toDoubleArray(Object value) {
        List<Object> list = asList(value);
        double[] out = new double[list.size()];
        for (int i = 0; i < out.length; i++) {
            try {
                out[i] = asDouble(list.get(i));
            } catch (IllegalArgumentException e) {
                throw new IllegalArgumentException("array element " + i + ": " + e.getMessage(), e);
            }
        }
        return out;
    }

    /**
     * Converts a parsed 2-D numeric array to {@code double[][]}. Row lengths are preserved so
     * callers can validate expected shapes explicitly.
     */
    public static double[][] toDoubleArray2D(Object value) {
        List<Object> rows = asList(value);
        double[][] out = new double[rows.size()][];
        for (int i = 0; i < out.length; i++) {
            try {
                out[i] = toDoubleArray(rows.get(i));
            } catch (IllegalArgumentException e) {
                throw new IllegalArgumentException("row " + i + ": " + e.getMessage(), e);
            }
        }
        return out;
    }

    public static double[] getDoubleArray(Map<String, Object> map, String key) {
        try {
            return toDoubleArray(get(map, key));
        } catch (IllegalArgumentException e) {
            throw new IllegalArgumentException("key '" + key + "': " + e.getMessage(), e);
        }
    }

    public static double[][] getDoubleArray2D(Map<String, Object> map, String key) {
        try {
            return toDoubleArray2D(get(map, key));
        } catch (IllegalArgumentException e) {
            throw new IllegalArgumentException("key '" + key + "': " + e.getMessage(), e);
        }
    }
}
