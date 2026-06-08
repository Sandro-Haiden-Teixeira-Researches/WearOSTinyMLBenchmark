package com.example.wearostinymlbenchmark.benchmark

import android.content.Context
import android.os.PowerManager
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale

/**
 * Runs the full energy benchmark sweep:
 *   for each [HardwareDelegate] × each model × [numRounds] rounds:
 *     1. 60-second IDLE baseline  → establish P_idle and thermal steady-state (once per model×delegate)
 *     2. 50 warmup inferences     → JIT / cache warm-up, results discarded (once per model×delegate)
 *     3. For each round 1..numRounds:
 *          a. Sample CPU temperature via [TemperatureMonitor]
 *          b. [MEASURE_BUDGET_MS] of back-to-back inferences → collect latency + current
 *          c. Emit one [EnergyRecord] with roundNumber and cpuTemperatureCelsius
 *
 * Execution order rationale:
 *   Iterating delegates in the outer loop ensures the interpreter is rebuilt for each
 *   delegate once. Iterating models in the middle means baseline/warmup run once per
 *   model×delegate pair. Rounds run innermost so consecutive measurements share the
 *   same warm state (no re-baseline between rounds of the same configuration).
 *
 * Energy methodology — E = P × t  (AIEnergy framework, DOI: 10.52953/VWLS9762):
 *   P_net (W)  = (I_inference − I_baseline) [µA] × 1e-6 × VOLTAGE_V (3.85 V)
 *   E_mJ       = P_net × mean_latency_s × 1000   → millijoules per inference
 *
 * WakeLock:
 *   PARTIAL_WAKE_LOCK is held for the entire session so the CPU stays active
 *   during the 35+ minute test without display interaction.
 */
class EnergyBenchmarkSession(
    private val context       : Context,
    private val serverBaseUrl : String = ModelLoader.SERVER_BASE_URL,
    val numRounds             : Int    = DEFAULT_NUM_ROUNDS
) {
    companion object {
        private const val TAG              = "EnergyBenchmarkSession"
        const val DEFAULT_NUM_ROUNDS       = 5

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
        private val MEASURE_BUDGET_MS = if (TEST_MODE) 20_000L else 60_000L
    }

    private val batteryMonitor     = BatteryMonitor(context)
    private val modelLoader        = ModelLoader(context)
    private val temperatureMonitor = TemperatureMonitor(context)
    private val powerManager       = context.getSystemService(Context.POWER_SERVICE) as PowerManager

    /** Progress callback: (currentStep, totalSteps, description) */
    var onProgress: ((Int, Int, String) -> Unit)? = null

    /**
     * Optional TTS announcer — if set, spoken announcements are made before and
     * after each model × delegate combination. The caller is responsible for
     * calling [SpeechAnnouncer.shutdown] after [run] returns.
     *
     * Set to null to run silently (speaker disabled).
     */
    var announcer: SpeechAnnouncer? = null

    /**
     * Runs the full sweep. Call from a background coroutine (Dispatchers.IO).
     * Returns the path to the generated CSV file.
     */
    suspend fun run(): File = withContext(Dispatchers.IO) {
        Log.i(TAG, "run() START — TEST_MODE=$TEST_MODE  numRounds=$numRounds  " +
            "BASELINE_MS=$BASELINE_MS  WARMUP=$WARMUP_COUNT  " +
            "BUDGET_MS=$MEASURE_BUDGET_MS")

        val delegates  = HardwareDelegate.values()
        val modelNames = listOf("dense_nn", "mobilenet_1d", "lstm", "tcn")
        val totalSteps = delegates.size * modelNames.size * numRounds
        var step       = 0

        val records  = mutableListOf<EnergyRecord>()
        // 8 h maximum — numRounds × model × delegate combinations can exceed the old 4 h limit
        val wakeLock = powerManager.newWakeLock(
            PowerManager.PARTIAL_WAKE_LOCK, "WearOSTinyML::EnergyBenchmark"
        ).apply { acquire(8 * 60 * 60 * 1000L) }

        val initialSnapshot  = batteryMonitor.getSnapshot()
        val initialCurrentUa = initialSnapshot.currentNowMicroA
        val isCharging       = initialCurrentUa > 0
        if (isCharging) Log.w(TAG, "⚠️  DEVICE IS CHARGING — energy readings will be invalid")
        Log.i(TAG, "Energy method: ${batteryMonitor.energyMethod}  " +
            "(ENERGY_NWH = nWh counter, CHARGE_UAH = µAh fallback)")

        // ── CURRENT_NOW resolution diagnostic ─────────────────────────────────
        // Samples BATTERY_PROPERTY_CURRENT_NOW at 200 ms for 10 s (50 samples).
        // Filter logcat by tag "CURRENT_DIAG" to evaluate ADC resolution:
        //   • Values varying by 1–500 µA  → fine enough for current-integration method
        //   • Values jumping in steps of ~17 000 µA → same quantisation as CHARGE_COUNTER
        Log.i("CURRENT_DIAG", "=== CURRENT_NOW diagnostic start (50 samples × 200 ms) ===")
        Log.i("CURRENT_DIAG", "idx,currentNowMicroA,chargeCounterMicroAh,timestampMs")
        repeat(50) { idx ->
            val s = batteryMonitor.getSnapshot()
            Log.i("CURRENT_DIAG", "$idx,${s.currentNowMicroA},${s.chargeCounterMicroAh},${s.timestamp}")
            delay(200L)
        }
        Log.i("CURRENT_DIAG", "=== CURRENT_NOW diagnostic end ===")

        try {
            Log.i(TAG, "Starting sweep — ${delegates.size} delegates × ${modelNames.size} models" +
                " × $numRounds rounds = $totalSteps steps")
            announcer?.speak("Energy benchmark starting. ${modelNames.size} models, $numRounds rounds each.")

            // ── Pre-download phase (before the delegate loop) ─────────────────
            // Each model is downloaded at most once, regardless of how many delegates
            // will run it. Without this, a missing model would trigger a separate
            // (always-failing) download attempt for each of the N delegates.
            val failedDownloads = mutableSetOf<String>()
            for (modelName in modelNames) {
                val preprocessMode = if (modelName == "lstm" || modelName == "tcn")
                    "RAW_SEQUENCE" else "FFT_FEATURES"
                val modelFile = File(context.filesDir, "${modelName}.tflite")

                if (modelFile.exists() && modelFile.length() > 1024L) {
                    Log.i(TAG, "Cache hit: $modelName  size=${modelFile.length()} bytes")
                } else {
                    Log.i(TAG, "Downloading $modelName  preprocessMode=$preprocessMode")
                    onProgress?.invoke(-1, -1, "Downloading $modelName…")
                    val downloaded = modelLoader.downloadModelToFile(
                        modelName, preprocessMode, modelFile, serverBaseUrl
                    )
                    if (!downloaded) {
                        Log.w(TAG, "Download failed: $modelName — will record NOT_AVAILABLE for all delegates")
                        announcer?.speak("${SpeechAnnouncer.modelToSpeech(modelName)}: download failed. Skipping.")
                        failedDownloads += modelName
                    } else {
                        Log.i(TAG, "Downloaded $modelName → ${modelFile.name}  size=${modelFile.length()} bytes")
                    }
                }
            }

            for (del in delegates) {

                for (modelName in modelNames) {
                    val preprocessMode = if (modelName == "lstm" || modelName == "tcn")
                        "RAW_SEQUENCE" else "FFT_FEATURES"
                    val modelFile = File(context.filesDir, "${modelName}.tflite")

                    // Model unavailable — fill all rounds with NOT_AVAILABLE records and move on.
                    if (modelName in failedDownloads) {
                        repeat(numRounds) { rIdx ->
                            step++
                            records += EnergyRecord.notAvailable(modelName, del, rIdx + 1).copy(
                                status = "ERROR:download_failed"
                            )
                        }
                        continue
                    }

                    Log.i(TAG, "=== $modelName / ${del.label} — ${numRounds} rounds ===")
                    announcer?.speak(
                        "Testing ${SpeechAnnouncer.modelToSpeech(modelName)} " +
                        "on ${SpeechAnnouncer.delegateToSpeech(del)}."
                    )

                    val roundRecords = try {
                        runModelOnDelegate(modelName, preprocessMode, modelFile, del)
                    } catch (e: Exception) {
                        Log.e(TAG, "runModelOnDelegate CRASHED  model=$modelName  delegate=${del.label}", e)
                        List(numRounds) { rIdx ->
                            EnergyRecord.notAvailable(modelName, del, rIdx + 1).copy(
                                status = "ERROR:${e.javaClass.simpleName}:${e.message?.take(60)}"
                            )
                        }
                    }

                    roundRecords.forEach { r ->
                        step++
                        records += r
                        onProgress?.invoke(step, totalSteps, "$modelName/${del.label} round ${r.roundNumber}")
                        Log.i(TAG, "RESULT ${r.modelName}/${r.delegate} round=${r.roundNumber}: " +
                            "latency=${r.meanLatencyMs}ms  net_current=${r.netCurrentUa}µA  " +
                            "energy=${r.energyPerInfMilliJ}mJ  temp=${r.cpuTemperatureCelsius}°C")
                    }

                    // Announce summary for this model×delegate
                    val modelSpeech    = SpeechAnnouncer.modelToSpeech(modelName)
                    val delegateSpeech = SpeechAnnouncer.delegateToSpeech(del)
                    val okCount        = roundRecords.count { it.status == "OK" }
                    when {
                        okCount == numRounds -> {
                            val avgLatency = roundRecords
                                .filter { it.status == "OK" }
                                .map { it.meanLatencyMs }
                                .average()
                            announcer?.speak(
                                "$modelSpeech on $delegateSpeech done. " +
                                "$numRounds rounds. Average ${avgLatency.toInt()} milliseconds."
                            )
                        }
                        roundRecords.all { it.status.startsWith("NOT_AVAILABLE") } ->
                            announcer?.speak("$modelSpeech on $delegateSpeech: not available.")
                        else ->
                            announcer?.speak("$modelSpeech on $delegateSpeech: $okCount of $numRounds rounds OK.")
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

    // ── Model × delegate run: baseline + warmup + N rounds ───────────────────

    /**
     * Creates the interpreter, runs one shared baseline + warmup, then measures
     * [numRounds] consecutive windows back-to-back, sampling CPU temperature at
     * the start of each round.
     *
     * Returns a list of exactly [numRounds] [EnergyRecord] entries (one per round).
     */
    private suspend fun runModelOnDelegate(
        modelName      : String,
        preprocessMode : String,
        modelFile      : File,
        delegate       : HardwareDelegate
    ): List<EnergyRecord> {

        // 1. Create interpreter for this delegate
        val runner = DelegateRunner.create(modelFile, delegate)
        if (!runner.available) {
            Log.w(TAG, "${delegate.label} NOT_AVAILABLE: ${runner.errorMsg}")
            return List(numRounds) { rIdx ->
                EnergyRecord.notAvailable(modelName, delegate, rIdx + 1).copy(
                    status = "NOT_AVAILABLE:${runner.errorMsg.take(80)}"
                )
            }
        }
        val interpreter = runner.interpreter!!
        val inputSize   = interpreter.getInputTensor(0).numElements()

        return try {
            // ── 2. IDLE baseline (once per model × delegate) ──────────────────
            Log.d(TAG, "${delegate.label}/$modelName — IDLE baseline start (${BASELINE_MS / 1000}s)")
            onProgress?.invoke(-1, -1, "$modelName/${delegate.label}: idle baseline…")

            // Settle delay: the TTS utterance just finished, but the audio subsystem
            // (codec, mixer, amplifier) may still be active for a few hundred ms.
            // 2 s is conservative but costs nothing relative to a 60 s baseline window.
            delay(2_000L)

            // Force GC before the snapshot so the ART collector does not fire mid-baseline.
            // The interpreter was just allocated; without this, a GC pause would inflate the
            // baseline current reading unpredictably.
            Runtime.getRuntime().gc()
            delay(200L) // brief yield for GC finalisers to complete

            // Single delay — avoids 120 IO-thread wakeups that the 500 ms polling loop caused.
            // A single suspension parks the thread until the timer fires; no scheduler activity
            // during the window, which is the closest approximation to true idle achievable
            // on a coroutine-based runtime without NDK thread parking.
            //
            // CURRENT_NOW diagnostic: a parallel sampler collects currentNowMicroA at ~1 s
            // intervals during the baseline window without disrupting the measurement delay.
            val baselineDiagSamples = mutableListOf<Int>()
            val snapBaselineStart = batteryMonitor.getSnapshot()
            coroutineScope {
                val diagJob = launch {
                    while (isActive) {
                        baselineDiagSamples += batteryMonitor.getSnapshot().currentNowMicroA
                        delay(1_000L)
                    }
                }
                delay(BASELINE_MS)
                diagJob.cancel()
            }
            val snapBaselineEnd   = batteryMonitor.getSnapshot()
            val baselineDelta     = batteryMonitor.energyDelta(snapBaselineStart, snapBaselineEnd)
            val baselineCurrentUa = baselineDelta.currentUa

            Log.d(TAG, "${delegate.label}/$modelName — baseline: ${baselineCurrentUa}µA  " +
                "delta=${String.format(Locale.US, "%.3f", baselineDelta.deltaUWh)}µWh  " +
                "method=${baselineDelta.method}")
            Log.i("CURRENT_DIAG", "BASELINE ${delegate.label}/$modelName — " +
                "n=${baselineDiagSamples.size}  " +
                "min=${baselineDiagSamples.minOrNull()}  " +
                "max=${baselineDiagSamples.maxOrNull()}  " +
                "mean=${if (baselineDiagSamples.isNotEmpty()) baselineDiagSamples.average().toInt() else 0}  " +
                "values=[${baselineDiagSamples.joinToString()}]")

            // ── 3. Warm-up (once per model × delegate) ────────────────────────
            Log.d(TAG, "${delegate.label}/$modelName — warmup ($WARMUP_COUNT inferences)")
            repeat(WARMUP_COUNT) {
                interpreter.run(buildInputBuffer(inputSize), Array(1) { FloatArray(2) })
            }

            // ── 4. Measurement rounds (back-to-back) ──────────────────────────
            // Snapshot taken once before round 1 — used for combination-level energy
            // measurement spanning all numRounds windows (~numRounds × MEASURE_BUDGET_MS total).
            val snapCombinationStart = batteryMonitor.getSnapshot()
            val roundRecords = mutableListOf<EnergyRecord>()

            for (round in 1..numRounds) {
                Log.d(TAG, "${delegate.label}/$modelName — round $round/$numRounds start  budget=${MEASURE_BUDGET_MS}ms")
                onProgress?.invoke(-1, -1, "$modelName/${delegate.label}: round $round/$numRounds…")

                // Sample temperature at the start of this round
                val cpuTemp = temperatureMonitor.readCelsius()

                val snapInferenceStart = batteryMonitor.getSnapshot()
                val timestampStartMs   = System.currentTimeMillis()

                // Welford's online algorithm — O(1) memory
                var actualCount   = 0
                var meanLatencyMs = 0.0
                var m2            = 0.0

                while (System.currentTimeMillis() - timestampStartMs < MEASURE_BUDGET_MS
                    && currentCoroutineContext().isActive) {

                    val t0 = System.nanoTime()
                    interpreter.run(buildInputBuffer(inputSize), Array(1) { FloatArray(2) })
                    val t1 = System.nanoTime()

                    actualCount++
                    val latencyMs = (t1 - t0) / 1_000_000.0
                    val delta     = latencyMs - meanLatencyMs
                    meanLatencyMs += delta / actualCount
                    m2            += delta * (latencyMs - meanLatencyMs)
                }

                val timestampEndMs    = System.currentTimeMillis()
                val snapInferenceEnd  = batteryMonitor.getSnapshot()
                val inferenceDelta    = batteryMonitor.energyDelta(snapInferenceStart, snapInferenceEnd)

                // ── Compute net energy ────────────────────────────────────────
                val stdLatencyMs       = if (actualCount > 1) Math.sqrt(m2 / (actualCount - 1)) else 0.0
                val inferenceCurrentUa = inferenceDelta.currentUa
                val netCurrentUa       = (inferenceCurrentUa - baselineCurrentUa).coerceAtLeast(0L)

                val inferenceDurationMs  = (timestampEndMs - timestampStartMs).toDouble()
                val baselineRateUWhPerMs = baselineDelta.deltaUWh / BASELINE_MS.toDouble()
                val baselineForInfUWh    = baselineRateUWhPerMs * inferenceDurationMs
                val netEnergyUWh         = (inferenceDelta.deltaUWh - baselineForInfUWh).coerceAtLeast(0.0)

                val totalNetEnergyMJ   = netEnergyUWh * 3.6
                val energyPerInfMilliJ = if (actualCount > 0) totalNetEnergyMJ / actualCount else 0.0
                val consumedMah        = netEnergyUWh / EnergyRecord.VOLTAGE_V / 1000.0

                Log.d(TAG, "${delegate.label}/$modelName round=$round — " +
                    "n=$actualCount  latency=${String.format(Locale.US, "%.4f", meanLatencyMs)}ms  " +
                    "net=${netCurrentUa}µA  E/inf=${String.format(Locale.US, "%.6f", energyPerInfMilliJ)}mJ  " +
                    "temp=${cpuTemp}°C")
                Log.i("CURRENT_DIAG", "INFERENCE ${delegate.label}/$modelName R$round — " +
                    "start=${snapInferenceStart.currentNowMicroA}  " +
                    "end=${snapInferenceEnd.currentNowMicroA}  " +
                    "n=$actualCount")

                roundRecords += EnergyRecord(
                    modelName             = modelName,
                    delegate              = delegate.label,
                    status                = "OK",
                    inferenceCount        = actualCount,
                    meanLatencyMs         = meanLatencyMs,
                    stdLatencyMs          = stdLatencyMs,
                    baselineCurrentUa     = baselineCurrentUa,
                    inferenceCurrentUa    = inferenceCurrentUa,
                    netCurrentUa          = netCurrentUa,
                    energyPerInfMilliJ    = energyPerInfMilliJ,
                    consumedMah           = consumedMah,
                    cpuTemperatureCelsius = cpuTemp,
                    roundNumber           = round,
                    batteryLevelPercent   = snapInferenceStart.capacityPercent,
                    // combinationEnergyPerInfMilliJ / combinationConsumedMah filled via r.copy() below
                    timestampStartMs      = timestampStartMs,
                    timestampEndMs        = timestampEndMs
                )
            }

            // ── 5. Combination-level energy (all rounds back-to-back) ─────────
            // Measuring the fuel-gauge counter delta over the full combination
            // reduces quantisation error from ±50 % per round to ±0.7 % (20 rounds),
            // making dense_nn and lstm energy detectable. See EnergyRecord KDoc.
            val snapCombinationEnd    = batteryMonitor.getSnapshot()
            val combinationDelta      = batteryMonitor.energyDelta(snapCombinationStart, snapCombinationEnd)
            val totalInferenceTimeMs  = roundRecords.sumOf { it.timestampEndMs - it.timestampStartMs }.toDouble()
            val baselineRateUWhPerMs  = baselineDelta.deltaUWh / BASELINE_MS.toDouble()
            val baselineForCombUWh    = baselineRateUWhPerMs * totalInferenceTimeMs
            val netCombEnergyUWh      = (combinationDelta.deltaUWh - baselineForCombUWh).coerceAtLeast(0.0)
            val totalCombInferences   = roundRecords.sumOf { it.inferenceCount }
            val combinationEnergyPerInfMilliJ = if (totalCombInferences > 0)
                netCombEnergyUWh * 3.6 / totalCombInferences else 0.0
            val combinationConsumedMah = combinationDelta.deltaUWh / EnergyRecord.VOLTAGE_V / 1000.0

            Log.d(TAG, "${delegate.label}/$modelName — combination: " +
                "delta=${String.format(Locale.US, "%.3f", combinationDelta.deltaUWh)}µWh  " +
                "netE/inf=${String.format(Locale.US, "%.6f", combinationEnergyPerInfMilliJ)}mJ  " +
                "totalInf=$totalCombInferences  method=${combinationDelta.method}")

            roundRecords.map { r ->
                r.copy(
                    combinationEnergyPerInfMilliJ = combinationEnergyPerInfMilliJ,
                    combinationConsumedMah        = combinationConsumedMah
                )
            }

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
        sb.appendLine("# Energy benchmark — Exynos W1000 (Galaxy Watch Ultra)")
        sb.appendLine("# testMode=$TEST_MODE  numRounds=$numRounds  baseline=${BASELINE_MS}ms  " +
            "warmup=$WARMUP_COUNT  budget=${MEASURE_BUDGET_MS}ms  energyMethod=${batteryMonitor.energyMethod}")
        sb.appendLine("# Correlate timestamps with: adb shell dumpsys batterystats --charged")
        sb.appendLine("# E=Q*V methodology (CHARGE_COUNTER delta) — AIEnergy DOI: 10.52953/VWLS9762")
        sb.appendLine(EnergyRecord.CSV_HEADER)
        records.forEach { sb.appendLine(it.toCsvRow()) }
        file.writeText(sb.toString())
        Log.i(TAG, "CSV written: ${file.absolutePath} (${records.size} rows)")
        return file
    }
}
