import java.lang.foreign.MemorySegment;
import static java.lang.foreign.ValueLayout.*;

// Independent scalar reference. Visit one example at a time and round every
// product and sum at Float precision. Never expand an entire weight matrix.
public final class ProjectionOracle {
    private static float weight(MemorySegment w, int i, String format) {
        return switch (format) {
            case "F16" -> Float.float16ToFloat(w.getAtIndex(JAVA_SHORT, i));
            case "BF16" -> Float.intBitsToFloat(w.getAtIndex(JAVA_SHORT, i) << 16);
            case "F32" -> w.getAtIndex(JAVA_FLOAT, i);
            default -> throw new IllegalArgumentException(format);
        };
    }

    public static float[] apply(MemorySegment w, String format, int rows, int cols,
                                float[] x, int lanes) {
        float[] y = new float[rows * lanes];
        for (int lane = 0; lane < lanes; ++lane)
            for (int row = 0; row < rows; ++row) {
                float sum = 0;
                for (int col = 0; col < cols; ++col)
                    sum += weight(w, row * cols + col, format) * x[col * lanes + lane];
                y[row * lanes + lane] = sum;
            }
        return y;
    }
}
