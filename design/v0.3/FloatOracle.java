package probe;

import java.lang.invoke.MethodHandle;
import java.lang.management.ManagementFactory;
import com.sun.management.ThreadMXBean;

public final class FloatOracle {
    public static float affine(float a, float b, float c) { return a * b + c; }
    public static float choose(float a, float b) { return a < b ? a : b; }
    public static float div(float a, float b) { return a / b; }
    public static float dot(float[] x, float[] y, float sum) {
        for (int i = 0; i < x.length; ++i) sum += x[i] * y[i];
        return sum;
    }
    public static float[] sgd(float[] weights, float[] gradient, float rate) {
        for (int i = 0; i < weights.length; ++i) weights[i] -= rate * gradient[i];
        return weights;
    }
    public static double[] batch(MethodHandle f, float[] x, float[] y, int n) throws Throwable {
        ThreadMXBean bean = (ThreadMXBean) ManagementFactory.getThreadMXBean();
        long id = Thread.currentThread().threadId();
        long before = bean.getThreadAllocatedBytes(id);
        double checksum = 0;
        long start = System.nanoTime();
        for (int i = 0; i < n; ++i) checksum += (float) f.invokeExact(x, y, 0.0f);
        long nanos = System.nanoTime() - start;
        long bytes = bean.getThreadAllocatedBytes(id) - before;
        if (before < 0) throw new IllegalStateException("No allocation counters");
        return new double[]{checksum, (double) nanos / n, (double) bytes / n};
    }
}
