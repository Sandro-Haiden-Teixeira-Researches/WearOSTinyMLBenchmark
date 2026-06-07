package com.example.wearostinymlbenchmark.benchmark

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.sin
import kotlin.math.sqrt

enum class PreprocessMode {
    FFT_FEATURES,
    RAW_SEQUENCE
}

/**
 * Reimplements in Kotlin the exact preprocessing pipeline used during Python training.
 *
 * FFT_FEATURES mode (dense_nn, mobilenet_1d):
 *   - Circular buffer of 125 samples × 6 axes at 50 Hz
 *   - Direct DFT of 125 samples per axis → 63 complex bins (matches numpy.fft.rfft exactly)
 *   - Log spectrum: ln(|X| + 1e-10) per bin
 *   - Concatenate 6 axes → 378-float feature vector
 *
 * RAW_SEQUENCE mode (lstm, tcn):
 *   - Same circular buffer, no FFT
 *   - Flatten as [ax0,ay0,az0,gx0,gy0,gz0, ax1,...] → 750-float vector
 *   - TCN input is reshaped to (1, 125, 6) by the TFLite interpreter automatically
 */
class Preprocessor(val mode: PreprocessMode) {

    companion object {
        const val WINDOW_SIZE = 125
        const val NUM_AXES = 6
        // rfft of N=125 gives N/2 + 1 = 63 bins (integer division: 125/2 = 62, +1 = 63)
        const val FFT_BINS = WINDOW_SIZE / 2 + 1
        const val FFT_FEATURE_SIZE = NUM_AXES * FFT_BINS   // 6 * 63 = 378
        const val RAW_FEATURE_SIZE = WINDOW_SIZE * NUM_AXES // 125 * 6 = 750

        fun fromModelName(modelName: String): PreprocessMode = when (modelName) {
            "lstm", "tcn" -> PreprocessMode.RAW_SEQUENCE
            else          -> PreprocessMode.FFT_FEATURES
        }
    }

    // Axis order: [ax, ay, az, gx, gy, gz] — must match training order
    private val buffer = Array(NUM_AXES) { FloatArray(WINDOW_SIZE) }
    private var writeIndex = 0
    private var sampleCount = 0

    fun addSample(ax: Float, ay: Float, az: Float, gx: Float, gy: Float, gz: Float) {
        val sample = floatArrayOf(ax, ay, az, gx, gy, gz)
        for (axis in 0 until NUM_AXES) {
            buffer[axis][writeIndex] = sample[axis]
        }
        writeIndex = (writeIndex + 1) % WINDOW_SIZE
        if (sampleCount < WINDOW_SIZE) sampleCount++
    }

    fun isReady(): Boolean = sampleCount >= WINDOW_SIZE

    fun reset() {
        writeIndex = 0
        sampleCount = 0
    }

    /**
     * Returns the feature vector. Call only when isReady() == true.
     * writeIndex currently points to the oldest sample in the circular buffer.
     */
    fun getFeatureVector(): FloatArray {
        check(isReady()) { "Circular buffer not yet full (${sampleCount}/${WINDOW_SIZE} samples)" }

        val ordered = Array(NUM_AXES) { axis ->
            FloatArray(WINDOW_SIZE) { i -> buffer[axis][(writeIndex + i) % WINDOW_SIZE] }
        }

        return when (mode) {
            PreprocessMode.FFT_FEATURES -> computeFFTFeatures(ordered)
            PreprocessMode.RAW_SEQUENCE -> computeRawSequence(ordered)
        }
    }

    private fun computeFFTFeatures(ordered: Array<FloatArray>): FloatArray {
        val features = FloatArray(FFT_FEATURE_SIZE)
        var offset = 0
        for (axis in 0 until NUM_AXES) {
            val magnitudes = realDFT(ordered[axis])
            for (k in 0 until FFT_BINS) {
                features[offset++] = ln(magnitudes[k] + 1e-10f)
            }
        }
        return features
    }

    private fun computeRawSequence(ordered: Array<FloatArray>): FloatArray {
        val features = FloatArray(RAW_FEATURE_SIZE)
        var offset = 0
        for (t in 0 until WINDOW_SIZE) {
            for (axis in 0 until NUM_AXES) {
                features[offset++] = ordered[axis][t]
            }
        }
        return features
    }

    /**
     * Direct DFT of N=125 samples, returns magnitudes for bins 0..N/2 inclusive.
     * Equivalent to numpy.fft.rfft then numpy.abs — handles non-power-of-2 N exactly.
     * FastFourierTransformer (Apache Commons Math3) requires power-of-2 and would require
     * zero-padding to 128, changing frequency resolution. The direct O(N²) DFT is used here
     * because N=125 gives 125×63 = 7,875 multiply-accumulates per axis (~negligible on A78).
     */
    private fun realDFT(samples: FloatArray): FloatArray {
        val n = samples.size          // 125
        val numBins = n / 2 + 1      // 63
        val twoPiOverN = -2.0 * PI / n
        val magnitudes = FloatArray(numBins)
        for (k in 0 until numBins) {
            var re = 0.0
            var im = 0.0
            for (t in 0 until n) {
                val angle = twoPiOverN * k * t
                re += samples[t] * cos(angle)
                im += samples[t] * sin(angle)
            }
            magnitudes[k] = sqrt(re * re + im * im).toFloat()
        }
        return magnitudes
    }
}
