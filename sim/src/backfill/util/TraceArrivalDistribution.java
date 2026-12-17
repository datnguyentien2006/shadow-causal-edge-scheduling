package backfill.util;

import org.fog.utils.distribution.Distribution;

/**
 * Trace-driven inter-arrival distribution: successive getNextValue() calls return
 * gaps between precomputed absolute arrival timestamps (canonical episode replay).
 * With Sensor.setTransmissionStartDelay(0) the k-th EMIT occurs exactly at the
 * k-th timestamp. After the trace is exhausted a huge gap silences the sensor
 * (the run termination event ends the simulation). Consumes no RNG.
 */
public class TraceArrivalDistribution extends Distribution {

    public static final int TRACE = 43;

    private final double[] timestamps;
    private int idx = 0;
    private double prev = 0.0;

    public TraceArrivalDistribution(double[] timestamps) {
        this.timestamps = timestamps;
    }

    @Override
    public double getNextValue() {
        if (idx >= timestamps.length) return 1e9;
        double t = timestamps[idx++];
        double gap = Math.max(0.0, t - prev);
        prev = t;
        return gap;
    }

    @Override public int getDistributionType() { return TRACE; }

    @Override
    public double getMeanInterTransmitTime() {
        return timestamps.length > 1 ? timestamps[timestamps.length - 1] / Math.max(1, timestamps.length - 1) : 0.0;
    }
}