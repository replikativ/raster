import java.nio.ByteBuffer;
import java.nio.ByteOrder;

// Independent FP32 reference. Matrices are row-major and activations are
// [batch, width]. The backward pass is hand-derived and never forms dW.
public final class GemmaOracle {
    private static float bf16(short bits) {
        return Float.intBitsToFloat(bits << 16);
    }

    private static void checkRows(int n, int cols) {
        if (cols <= 0 || cols % 32 != 0 || n == 0 || n % cols != 0)
            throw new IllegalArgumentException("Expected complete rows of 32-element blocks");
    }

    // This lossy quantizer is specific to the experiment. It is not GGML Q8_0.
    public static byte[] quantize(short[] w, int cols) {
        checkRows(w.length, cols);
        var out = ByteBuffer.allocate(Math.multiplyExact(w.length / 32, 36))
                            .order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < w.length; i += 32) {
            float max = 0;
            for (int j = 0; j < 32; ++j)
                max = Math.max(max, Math.abs(bf16(w[i + j])));
            float scale = max == 0 ? 1 : max / 127;
            if (!(scale > 0 && Float.isFinite(scale)))
                throw new IllegalArgumentException("Unrepresentable scale");
            out.putFloat(scale);
            for (int j = 0; j < 32; ++j) {
                int q = (int) Math.rint(bf16(w[i + j]) / scale);
                out.put((byte) Math.clamp(q, -127, 127));
            }
        }
        return out.array();
    }

    public static float[] decode(byte[] records, int cols) {
        if (records.length % 36 != 0) throw new IllegalArgumentException("Truncated record");
        int n = records.length / 36 * 32;
        checkRows(n, cols);
        var in = ByteBuffer.wrap(records).order(ByteOrder.LITTLE_ENDIAN);
        float[] w = new float[n];
        for (int i = 0; i < n; i += 32) {
            float scale = in.getFloat();
            for (int j = 0; j < 32; ++j) w[i + j] = in.get() * scale;
        }
        return w;
    }

    private static float weight(Object w, int i) {
        return w instanceof short[] s ? bf16(s[i]) : ((float[]) w)[i];
    }

    // x W^T
    private static float[] project(float[] x, Object w, int in, int out) {
        int batch = x.length / in;
        float[] result = new float[Math.multiplyExact(batch, out)];
        for (int b = 0; b < batch; b++)
            for (int j = 0; j < out; j++) {
                float sum = 0;
                for (int k = 0; k < in; k++) sum += x[b*in+k] * weight(w, j*in+k);
                result[b*out+j] = sum;
            }
        return result;
    }

    // dy W
    private static float[] pull(float[] dy, Object w, int in, int out) {
        int batch = dy.length / out;
        float[] dx = new float[Math.multiplyExact(batch, in)];
        for (int b = 0; b < batch; b++)
            for (int j = 0; j < out; j++) {
                float g = dy[b*out+j];
                for (int k = 0; k < in; k++) dx[b*in+k] += g * weight(w, j*in+k);
            }
        return dx;
    }

    // dy^T x
    private static float[] grad(float[] dy, float[] x, int in, int out) {
        float[] dw = new float[Math.multiplyExact(in, out)];
        for (int b = 0; b < x.length / in; b++)
            for (int j = 0; j < out; j++)
                for (int k = 0; k < in; k++) dw[j*in+k] += dy[b*out+j] * x[b*in+k];
        return dw;
    }

    public record Projection(Object w, float[] a, float[] b, int in, int out, int rank, float scale) {
        public Projection {
            if (in <= 0 || out <= 0 || rank <= 0 || !Float.isFinite(scale)
                    || !(w instanceof short[] || w instanceof float[])
                    || java.lang.reflect.Array.getLength(w) != (long) in * out
                    || a.length != (long) rank * in || b.length != (long) rank * out)
                throw new IllegalArgumentException("Incompatible projection");
        }

        private float[] forward(float[] x) {
            float[] y = project(x, w, in, out);
            float[] delta = project(project(x, a, in, rank), b, rank, out);
            for (int i = 0; i < y.length; i++) y[i] += scale * delta[i];
            return y;
        }

        private float[] backward(float[] x, float[] dy, float[][] grads, int pos) {
            float[] dx = pull(dy, w, in, out);
            float[] ds = new float[dy.length];
            for (int i = 0; i < ds.length; i++) ds[i] = scale * dy[i];
            float[] dh = pull(ds, b, rank, out);
            grads[pos] = grad(dh, x, in, rank);
            grads[pos+1] = grad(ds, project(x, a, in, rank), rank, out);
            float[] daBranch = pull(dh, a, in, rank);
            for (int i = 0; i < dx.length; i++) dx[i] += daBranch[i];
            return dx;
        }
    }

    public record Result(float[] y, float[] dx, float[][] grads, float loss) {}

    // Save the local nonlinear terms. No base matrix is multiplied twice
    // in the same direction, and there is a single loss at the final output.
    private record Saved(float[] x, float[] u, float[] z, float[] gelu, float[] derivative) {}

    private static Saved activate(Projection gate, Projection up, float[] x) {
        float[] g = gate.forward(x);
        float[] u = up.forward(x);
        float[] z = new float[g.length];
        float[] gelu = new float[g.length];
        float[] derivative = new float[g.length];
        final float c = 0.7978845608028654f, k = 0.044715f;
        for (int i = 0; i < z.length; i++) {
            float v = g[i];
            float t = (float) Math.tanh(c * (v + k*v*v*v));
            gelu[i] = 0.5f*v*(1+t);
            derivative[i] = 0.5f*(1+t) + 0.5f*v*(1-t*t)*c*(1+3*k*v*v);
            z[i] = gelu[i] * u[i];
        }
        return new Saved(x, u, z, gelu, derivative);
    }

    public static Result reference(Projection[] layers, float[] x, float[] target) {
        if (layers.length == 0 || layers.length % 3 != 0)
            throw new IllegalArgumentException("Expected complete gate/up/down triples");
        int width = layers[0].in;
        int batch = x.length / width;
        if (batch == 0 || x.length % width != 0)
            throw new IllegalArgumentException("Incomplete input batch");
        for (int i = 0; i < layers.length; i += 3) {
            Projection gate = layers[i], up = layers[i+1], down = layers[i+2];
            if (gate.in != width || up.in != width || up.out != gate.out || down.in != gate.out)
                throw new IllegalArgumentException("Incompatible MLP shapes at layer " + i/3);
            width = down.out;
        }
        if (target.length != (long) batch * width)
            throw new IllegalArgumentException("Incompatible target shape");

        Saved[] saved = new Saved[layers.length/3];
        float[] y = x;
        for (int i = 0; i < layers.length; i += 3) {
            Saved s = activate(layers[i], layers[i+1], y);
            saved[i/3] = s;
            y = layers[i+2].forward(s.z);
        }
        float[] dy = new float[y.length];
        float loss = 0;
        for (int b = 0; b < batch; b++) {
            float sum = 0;
            for (int j = b*width; j < (b+1)*width; j++) {
                float e = y[j] - target[j];
                sum += e*e;
                dy[j] = e / batch;
            }
            loss += sum;
        }
        float[][] grads = new float[2*layers.length][];
        for (int i = layers.length - 3; i >= 0; i -= 3) {
            Saved s = saved[i/3];
            float[] dz = layers[i+2].backward(s.z, dy, grads, 2*i+4);
            float[] dg = new float[dz.length];
            float[] du = new float[dz.length];
            for (int j = 0; j < dz.length; j++) {
                dg[j] = dz[j] * s.u[j] * s.derivative[j];
                du[j] = dz[j] * s.gelu[j];
            }
            dy = layers[i].backward(s.x, dg, grads, 2*i);
            float[] other = layers[i+1].backward(s.x, du, grads, 2*i+2);
            for (int j = 0; j < dy.length; j++) dy[j] += other[j];
        }
        return new Result(y, dy, grads, loss);
    }

    // Update private copies of one parameter and its moments.
    public static void adam(float[] x, float[] m, float[] v, float[] g, float cm, float cv) {
        if (x.length != m.length || x.length != v.length || x.length != g.length)
            throw new IllegalArgumentException("Incompatible Adam state");
        for (int i = 0; i < x.length; ++i) {
            m[i] = 0.9f*m[i] + 0.1f*g[i];
            v[i] = 0.99f*v[i] + 0.01f*(g[i]*g[i]);
            x[i] -= 0.001f*(m[i]/cm) / ((float) Math.sqrt(v[i]/cv) + 1e-8f);
        }
    }
}
