package com.example.wearostinymlbenchmark.benchmark

import android.content.Context
import android.os.PowerManager
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Runs the full energy benchmark sweep:
 *   for each model × each [HardwareDelegate]:
 *     1. 60-second IDLE baseline  → establish P_idle and thermal steady-state
 *     2. 50 warmup inferences     → JIT / cache warm-up (results discarded)
 *     3. 500 measured inferences  → collect latency + current samples
 *     4. Compute [EnergyRecord], append to CSV, publish to MQTT
 *
 * Energy methodology — E = P × t  (AIEnergy framework, DOI: 10.52953/VWLS9762):
 *   P_net (W)  = (I_inference − I_baseline) [µA] × 1e-6 × VOLTAGE_V (3.85 V)
 *   E_mJ       = P_net × mean_latency_s × 1000   → millijoules per inference
 *
 * batterystats correlation:
 *   timestampStartMs / timestampEndMs in the CSV match epoch-ms used by:
 *     adb shell dumpsys batterystats --charged
 *   allowing offline cross-validation of the per-inference energy estimates.
 *
 * WakeLock:
 *   PARTIAL_WAKE_LOCK is held for the entire session so the CPU stays active
 *   during the 30+ minute test without display interaction.
 *
 * Reference: Lee et al. (2025) "Towards On-device Foundation Models for Wearable Signals"
 *   identifies MobileNet-1D as the efficiency-per-accuracy Pareto front on wearable SoCs;
 *   this session quantifies that claim on the Exynos W1000 across all four delegate targets.
 */
class EnergyBenchmarkSession(
    private val context       : Context,
    private val serverBaseUrl : String = ModelLoader.SERVER_BASE_URL
) {
    companion object {
        private const val TAG = "EnergyBenchmarkSession"

        /**
         * TEST_MODE = true  → cada combinação dura ~23 s no total
         *                      (3 s baseline + 2 warmup + 20 s de inferências)
         * TEST_MODE = false → valores de produção para o paper
         *                      (60 s baseline + 50 warmup + 30 s de inferências)
         *
         * Energy methodology — CHARGE_COUNTER delta (AIEnergy DOI: 10.52953/VWLS9762):
         *   Uses BATTERY_PROPERTY_CHARGE_COUNTER (µAh) instead of instantaneous
         *   CURRENT_NOW. The counter integrates charge over the full period, capturing
         *   sub-millisecond inference events that instantaneous 500ms polling misses.
         *
         *   For dense_nn @ 0.07ms: 30s budget → ~430k inferences; charge delta ≈ several µAh.
         *   For LSTM @ 3.2ms: 30s budget → ~9k inferences; charge delta well above quantisation.
         */
        const val TEST_MODE = false

        private val BASELINE_MS       = if (TEST_MODE) 3_000L  else 60_000L
        private val WARMUP_COUNT      = if (TEST_MODE) 2       else 50
        private val MEASURE_BUDGET_MS = if (TEST_MODE) 20_000L else 30_000L
    }

    private val batteryMonitor = BatteryMonitor(context)
    private val modelLoader    = ModelLoader(context)
    private val powerManager   = context.getSystemService(Context.POWER_SERVICE) as PowerManager

    /** Progress callback: (currentStep, totalSteps, description) */
    var onProgress: ((Int, Int, String) -> Unit)? = null

    /**
     * Optional TTS announcer — if set, spoken announcements are made before and
     * after each model × delegate combination. The caller is responsible for
     * calling [SpeechAnnouncer.shutdown] after [run] returns.
     */
    var announcer: SpeechAnnouncer? = null

    /**
     * Runs the full sweep. Call from a background coroutine (Dispatchers.IO).
     * Returns the path to the generated CSV file.
     */
    suspend fun run(): File = withContext(Dispatchers.IO) {
        Log.i(TAG, "run() START — TEST_MODE=$TEST_MODE  " +
            "BASELINE_MS=$BASELINE_MS  WARMUP=$WARMUP_COUNT  " +
            "BUDGET_MS=$MEASURE_BUDGET_MS")

        val delegates  = HardwareDelegate.values()
        val modelNames = listOf("dense_nn", "random_forest", "mobilenet_1d", "lstm")
        val totalSteps = modelNames.size * delegates.size
        var step       = 0

        val records  = mutableListOf<EnergyRecord>()
        val wakeLock = powerManager.newWakeLock(
            PowerManager.PARTIAL_WAKE_LOCK, "WearOSTinyML::EnergyBenchmark"
        ).apply { acquire(4 * 60 * 60 * 1000L) }  // 4 h maximum

        val initialCurrentUa = batteryMonitor.getSnapshot().currentNowMicroA
        val isCharging = initialCurrentUa > 0
        if (isCharging) Log.w(TAG, "⚠️  DEVICE IS CHARGING — energy readings will be invalid")

        try {
            Log.i(TAG, "Starting sweep — ${modelNames.size} models × ${delegates.size} delegates = $totalSteps combinations")
            announcer?.speak("Energy benchmark starting. ${modelNames.size} models across ${delegates.size} chips.")

            for (modelName in modelNames) {
                val preprocessMode = if (modelName == "lstm") "RAW_SEQUENCE" else "FFT_FEATURES"

                // Each model is cached under its own filename so a re-run does not
                // need the server to be online again.
                val modelFile = File(context.filesDir, "${modelName}.tflite")

                if (modelFile.exists() && modelFile.length() > 1024L) {
                    Log.i(TAG, "Using cached $modelName  path=${modelFile.name}  size=${modelFile.length()} bytes")
                } else {
                    Log.i(TAG, "Downloading $modelName  preprocessMode=$preprocessMode")
                    onProgress?.invoke(-1, -1, "Downloading $modelName…")
                    val downloaded = modelLoader.downloadModelToFile(
                        modelName, preprocessMode, modelFile, serverBaseUrl
                    )
                    if (!downloaded) {
                        Log.w(TAG, "Skipping $modelName — download failed and no local cache available")
                        announcer?.speak("${SpeechAnnouncer.modelToSpeech(modelName)}: download failed. Skipping.")
                        for (del in delegates) {
                            records += EnergyRecord.notAvailable(modelName, del).copy(
                                status = "ERROR:download_failed"
                            )
                            step++
                        }
                        continue
                    }
                    Log.i(TAG, "Downloaded $modelName → ${modelFile.name}  size=${modelFile.length()} bytes")
                }

                for (del in delegates) {
                    step++
                    onProgress?.invoke(step, totalSteps, "$modelName / ${del.label}")
                    Log.i(TAG, "=== Step $step/$totalSteps — $modelName / ${del.label} ===")

                    // Announce before — coroutine suspends here until speech finishes
                    announcer?.speak(
                        "Testing ${SpeechAnnouncer.modelToSpeech(modelName)} " +
                        "on ${SpeechAnnouncer.delegateToSpeech(del)}."
                    )

                    val record = try {
                        runSingleConfiguration(modelName, preprocessMode, modelFile, del)
                    } catch (e: Exception) {
                        Log.e(TAG, "runSingleConfiguration CRASHED  model=$modelName  delegate=${del.label}", e)
                        EnergyRecord.notAvailable(modelName, del).copy(
                            status = "ERROR:${e.javaClass.simpleName}:${e.message?.take(60)}"
                        )
                    }
                    records += record
                    Log.i(TAG, "RESULT ${record.modelName}/${record.delegate}: " +
                        "latency=${record.meanLatencyMs}ms  " +
                        "net_current=${record.netCurrentUa}µA  " +
                        "energy=${record.energyPerInfMilliJ}mJ")

                    // Announce result after
                    val modelSpeech    = SpeechAnnouncer.modelToSpeech(modelName)
                    val delegateSpeech = SpeechAnnouncer.delegateToSpeech(del)
                    when {
                        record.status == "OK" -> announcer?.speak(
                            "$modelSpeech on $delegateSpeech done. " +
                            "${record.meanLatencyMs.toInt()} milliseconds."
                        )
                        record.status.startsWith("NOT_AVAILABLE") -> announcer?.speak(
                            "$modelSpeech on $delegateSpeech: not available."
                        )
                        else -> announcer?.speak(
                            "$modelSpeech on $delegateSpeech: error."
                        )
                    }
                }
            }

            announcer?.speak("Benchmark complete. Results saved.")
        } catch (e: Exception) {
            Log.e(TAG, "FATAL error in energy sweep — sweep aborted", e)
        } finally {
            if (wakeLock.isHeld) wakeLock.release()
            Log.i(TAG, "WakeLock released — sweep finished with ${records.size} records")
        }

        val csvFile = writeCSV(records)
        Log.i(TAG, "Energy benchmark complete. CSV: ${csvFile.absolutePath}")
        onProgress?.invoke(totalSteps, totalSteps, "Complete — ${csvFile.name}")
        csvFile
    }

    // ── Single model × delegate run ──────────────────────────────────────────

    private suspend fun runSingleConfiguration(
        modelName      : String,
        preprocessMode : String,
        modelFile      : File,
        delegate       : HardwareDelegate
    ): EnergyRecord {

        // 1. Create interpreter for this delegate
        val runner = DelegateRunner.create(modelFile, delegate)
        if (!runner.available) {
            Log.w(TAG, "${delegate.label} NOT_AVAILABLE: ${runner.errorMsg}")
            return EnergyRecord.notAvailable(modelName, delegate).copy(
                status = "NOT_AVAILABLE:${runner.errorMsg.take(80)}"
            )
        }
        val interpreter = runner.interpreter!!

        // Determine input shape
        val mode = if (preprocessMode == "RAW_SEQUENCE") PreprocessMode.RAW_SEQUENCE
                   else PreprocessMode.FFT_FEATURES
        val inputSize = interpreter.getInputTensor(0).numElements()

        return try {
            // ── 2. IDLE baseline ─────────────────────────────────────────────
            // Record CHARGE_COUNTER at start and end of baseline window.
            // The counter integrates µAh consumed — dividing by duration gives
            // average current without instantaneous-sampling noise.
            Log.d(TAG, "${delegate.label} — IDLE baseline start (${BASELINE_MS / 1000}s)")
            onProgress?.invoke(-1, -1, "$modelName/${delegate.label}: idle baseline…")

            val ccBaselineStart   = batteryMonitor.getSnapshot().chargeCounterMicroAh.toLong()
            val baselineEnd       = System.currentTimeMillis() + BASELINE_MS
            while (currentCoroutineContext().isActive && System.currentTimeMillis() < baselineEnd) {
                delay(500L)   // keep coroutine cancellable; no sampling needed
            }
            val ccBaselineEnd     = batteryMonitor.getSnapshot().chargeCounterMicroAh.toLong()

            // µAh consumed during baseline; clamp to 0 in case of counter wrap / charge
            val baselineDeltaUAh  = (ccBaselineStart - ccBaselineEnd).coerceAtLeast(0L)
            // Average baseline current [µA] = µAh / hours
            val baselineDurationH = BASELINE_MS / 3_600_000.0
            val baselineCurrentUa = if (baselineDurationH > 0)
                (baselineDeltaUAh / baselineDurationH).toLong() else 0L

            Log.d(TAG, "${delegate.label} — baseline: ${baselineCurrentUa}µA  " +
                "(delta=${baselineDeltaUAh}µAh  CC_start=$ccBaselineStart  CC_end=$ccBaselineEnd)")

            // ── 3. Warm-up ────────────────────────────────────────────────────
            Log.d(TAG, "${delegate.label} — warmup ($WARMUP_COUNT inferences)")
            repeat(WARMUP_COUNT) {
                interpreter.run(buildInputBuffer(inputSize), Array(1) { FloatArray(2) })
            }

            // ── 4. Measured inferences (time-budgeted) ────────────────────────
            // Record CHARGE_COUNTER around the entire inference loop.
            // Using a 30 s budget (production) or 20 s (test) ensures enough
            // charge accumulates for reliable µAh measurement even for sub-ms models.
            Log.d(TAG, "${delegate.label} — measuring (budget=${MEASURE_BUDGET_MS}ms)")
            onProgress?.invoke(-1, -1, "$modelName/${delegate.label}: measuring…")

            val ccInferenceStart  = batteryMonitor.getSnapshot().chargeCounterMicroAh.toLong()
            val timestampStartMs  = System.currentTimeMillis()

            // Welford's online algorithm — O(1) memory
            var actualCount   = 0
            var meanLatencyMs = 0.0
            var m2            = 0.0

            while (System.currentTimeMillis() - timestampStartMs < MEASURE_BUDGET_MS
                && currentCoroutineContext().isActive) {

                val t0    = System.nanoTime()
                interpreter.run(buildInputBuffer(inputSize), Array(1) { FloatArray(2) })
                val t1    = System.nanoTime()

                actualCount++
                val latencyMs = (t1 - t0) / 1_000_000.0
                val delta     = latencyMs - meanLatencyMs
                meanLatencyMs += delta / actualCount
                m2            += delta * (latencyMs - meanLatencyMs)
            }

            val timestampEndMs   = System.currentTimeMillis()
            val ccInferenceEnd   = batteryMonitor.getSnapshot().chargeCounterMicroAh.toLong()

            // ── 5. Compute energy from charge-counter delta ───────────────────
            val stdLatencyMs       = if (actualCount > 1) Math.sqrt(m2 / (actualCount - 1)) else 0.0

            val inferenceDeltaUAh  = (ccInferenceStart - ccInferenceEnd).coerceAtLeast(0L)
            val inferenceDurationMs = (timestampEndMs - timestampStartMs).toDouble()
            val inferenceDurationH  = inferenceDurationMs / 3_600_000.0

            // Average inference-period current [µA] from charge counter
            val inferenceCurrentUa = if (inferenceDurationH > 0)
                (inferenceDeltaUAh / inferenceDurationH).toLong() else 0L
            val netCurrentUa       = (inferenceCurrentUa - baselineCurrentUa).coerceAtLeast(0L)

            // Baseline charge consumed during the inference window (proportional)
            val baselineRateUAhPerMs   = if (BASELINE_MS > 0) baselineDeltaUAh.toDouble() / BASELINE_MS else 0.0
            val baselineForInfUAh      = baselineRateUAhPerMs * inferenceDurationMs
            val netChargeUAh           = (inferenceDeltaUAh - baselineForInfUAh).coerceAtLeast(0.0)

            // E [mJ] = Q [µAh] × 3.6 × V  (1 µAh = 3.6 mAs; × V → mJ)
            val totalNetEnergyMJ   = netChargeUAh * 3.6 * EnergyRecord.VOLTAGE_V
            val energyPerInfMilliJ = if (actualCount > 0) totalNetEnergyMJ / actualCount else 0.0

            // Cumulative mAh (net, for all measured inferences)
            val consumedMah        = netChargeUAh / 1000.0

            Log.d(TAG, "${delegate.label} — inference: ${inferenceCurrentUa}µA  net=${netCurrentUa}µA  " +
                "delta=${inferenceDeltaUAh}µAh  netCharge=${String.format("%.2f", netChargeUAh)}µAh  " +
                "E/inf=${String.format("%.6f", energyPerInfMilliJ)}mJ  n=$actualCount")

            EnergyRecord(
                modelName          = modelName,
                delegate           = delegate.label,
                status             = "OK",
                inferenceCount     = actualCount,
                meanLatencyMs      = meanLatencyMs,
                stdLatencyMs       = stdLatencyMs,
                baselineCurrentUa  = baselineCurrentUa,
                inferenceCurrentUa = inferenceCurrentUa,
                netCurrentUa       = netCurrentUa,
                energyPerInfMilliJ = energyPerInfMilliJ,
                consumedMah        = consumedMah,
                timestampStartMs   = timestampStartMs,
                timestampEndMs     = timestampEndMs
            )

        } finally {
            runCatching { interpreter.close() }
            runCatching { runner.delegateRef?.close() }
        }
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    /** Creates a direct ByteBuffer filled with zeros (neutral input for latency measurement). */
    private fun buildInputBuffer(inputSize: Int): ByteBuffer =
        ByteBuffer.allocateDirect(inputSize * 4)
            .order(ByteOrder.nativeOrder())
            .also { it.rewind() }

    private fun writeCSV(records: List<EnergyRecord>): File {
        val ts   = System.currentTimeMillis()
        val file = File(context.filesDir, "energy_benchmark_$ts.csv")
        val sb   = StringBuilder()
        // Header — testMode is persisted here so the MQTT sender can read the correct value
        // even if the source code has been changed between the run and the upload.
        sb.appendLine("# Energy benchmark — Exynos W1000 (Galaxy Watch Ultra)")
        sb.appendLine("# testMode=$TEST_MODE  baseline=${BASELINE_MS}ms  warmup=$WARMUP_COUNT  budget=${MEASURE_BUDGET_MS}ms")
        sb.appendLine("# Correlate timestamps with: adb shell dumpsys batterystats --charged")
        sb.appendLine("# E=Q*V methodology (CHARGE_COUNTER delta) — AIEnergy DOI: 10.52953/VWLS9762")
        sb.appendLine(EnergyRecord.CSV_HEADER)
        records.forEach { sb.appendLine(it.toCsvRow()) }
        file.writeText(sb.toString())
        Log.i(TAG, "CSV written: ${file.absolutePath} (${records.size} rows)")
        return file
    }
}
