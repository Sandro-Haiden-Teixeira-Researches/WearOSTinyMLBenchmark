package com.example.wearostinymlbenchmark.benchmark

import android.content.Context
import android.os.PowerManager
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.asRequestBody
import org.json.JSONArray
import java.io.File
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.TimeUnit
import kotlin.math.sqrt

/**
 * Runs the GPU/CPU crossover latency experiment.
 *
 * GOAL
 * Find the MAC count at which GPU-Mali latency equals CPU-A78 latency for dilated
 * TCN inference on the Exynos W1000, by sweeping channel widths.
 *
 * PROTOCOL (latency-only — no fuel gauge, no baseline, no energy measurement)
 *   1. Fetch crossover_manifest.json from the server.
 *   2. Download each TCN variant (.tflite) named in the manifest.
 *   3. For each round 1..NUM_ROUNDS:
 *        For each variant (outer) × delegate [CPU-A78, GPU-Mali] (inner):
 *          50 warm-up inferences (discarded)
 *          MEASURE_BUDGET_MS of continuous inference → Welford latency stats
 *          Emit one CrossoverRecord(roundNumber = round)
 *      Round 1 is marked status="WARMUP_ROUND" and excluded from bootstrap CIs.
 *
 * CROSSOVER DETECTION
 *   After all rounds, for each variant compute:
 *     medianGpu  = bootstrap median (rounds 2..NUM_ROUNDS) for GPU-Mali
 *     medianCpu  = bootstrap median (rounds 2..NUM_ROUNDS) for CPU-A78
 *     ratio      = medianGpu / medianCpu
 *   Sort variants by macCount, find adjacent pair (lo, hi) where ratio crosses 1.0,
 *   interpolate linearly to estimate crossoverMac.
 *
 * OUTPUT
 *   • crossover_<timestamp>.csv — one row per (round, variant, delegate)
 *   • Broadcasted via onProgress and returned crossoverMac (-1 if not found)
 */
class CrossoverBenchmarkSession(
    private val context      : Context,
    private val serverBaseUrl: String = ModelLoader.SERVER_BASE_URL
) {

    companion object {
        private const val TAG = "CrossoverSession"

        /** Measurement window per round. 3 s produces thousands of inferences for TCN. */
        const val MEASURE_BUDGET_MS = 3_000L

        /**
         * Total rounds including round 1 (which is excluded from bootstrap).
         * Bootstrap runs on rounds 2..NUM_ROUNDS → NUM_ROUNDS-1 = 4 stable rounds.
         */
        const val NUM_ROUNDS = 5

        /** Warm-up inferences to discard before each measurement window. */
        const val WARMUP_COUNT = 50

        /** Bootstrap replicates for latency CI estimation. */
        const val BOOTSTRAP_REPLICATES = 10_000

        /** MACs per unit step in linear interpolation sanity check. */
        private const val INPUT_ELEMENTS = 125 * 6   // RAW_SEQUENCE: 750 floats
    }

    /** Progress callback: (currentStep, totalSteps, description) */
    var onProgress: ((Int, Int, String) -> Unit)? = null

    // ── Variant descriptor from crossover_manifest.json ──────────────────────

    data class TcnVariant(
        val modelName    : String,
        val channelWidth : Int,
        val macCount     : Long,
        val modelFile    : File
    )

    // ── Public entry point ────────────────────────────────────────────────────

    /**
     * Runs the full crossover sweep.
     * Returns (csvFile, crossoverMac) where crossoverMac is -1L if the ratio
     * never crossed 1.0 within the measured MAC range.
     */
    suspend fun run(): Pair<File, Long> = withContext(Dispatchers.IO) {

        val powerManager = context.getSystemService(Context.POWER_SERVICE) as PowerManager
        val wakeLock = powerManager.newWakeLock(
            PowerManager.PARTIAL_WAKE_LOCK, "WearOSTinyML::CrossoverBenchmark"
        ).apply { acquire(2 * 60 * 60 * 1000L) }   // 2-h ceiling

        try {
            // ── 1. Fetch manifest ─────────────────────────────────────────────
            onProgress?.invoke(0, -1, "Buscando manifesto…")
            val variants = fetchAndDownloadVariants()
            if (variants.isEmpty()) error("Manifest vazio ou falha no download das variantes")

            Log.i(TAG, "Variantes carregadas: ${variants.map { "${it.modelName}(${it.macCount}MACs)" }}")

            // ── 2. Run rounds ─────────────────────────────────────────────────
            val delegates = listOf(HardwareDelegate.CPU_PERFORMANCE, HardwareDelegate.GPU)
            val records   = mutableListOf<CrossoverRecord>()

            val totalSteps = NUM_ROUNDS * variants.size * delegates.size
            var step = 0

            for (round in 1..NUM_ROUNDS) {
                for (variant in variants) {
                    for (delegate in delegates) {
                        step++
                        val desc = "R$round/${NUM_ROUNDS} ${variant.modelName}/${delegate.label}"
                        onProgress?.invoke(step, totalSteps, desc)
                        Log.d(TAG, "Measuring: $desc")

                        records += measureOne(variant, delegate, round)
                    }
                }
            }

            // ── 3. Bootstrap + crossover detection ────────────────────────────
            val crossoverMac = detectCrossover(records, variants)
            Log.i(TAG, "Crossover MAC: $crossoverMac")

            // ── 4. Write CSV ──────────────────────────────────────────────────
            val csvFile = writeCsv(records, crossoverMac)
            Log.i(TAG, "CSV: ${csvFile.name}")

            // ── 5. Auto-upload to server ──────────────────────────────────────
            val uploaded = uploadCsv(csvFile)
            Log.i(TAG, "Upload: ${if (uploaded) "✓ OK" else "✗ failed (file kept locally)"}")

            Pair(csvFile, crossoverMac)

        } finally {
            if (wakeLock.isHeld) wakeLock.release()
        }
    }

    // ── Step 1: fetch manifest and download models ────────────────────────────

    private suspend fun fetchAndDownloadVariants(): List<TcnVariant> {
        // Fetch crossover_manifest.json
        val manifestUrl = "$serverBaseUrl/benchmark/crossover/manifest"
        val jsonText = withContext(Dispatchers.IO) {
            URL(manifestUrl).readText(Charsets.UTF_8)
        }
        val arr = JSONArray(jsonText)

        return (0 until arr.length()).mapNotNull { i ->
            val obj          = arr.getJSONObject(i)
            val modelName    = obj.getString("modelName")
            val channelWidth = obj.getInt("channelWidth")
            val macCount     = obj.getLong("macCount")

            // Download .tflite (reuses existing model-download endpoint)
            val modelFile = File(context.filesDir, "${modelName}.tflite")
            if (!modelFile.exists() || modelFile.length() < 512L) {
                onProgress?.invoke(-1, -1, "Baixando ${modelName}…")
                val loader = ModelLoader(context)
                val ok = loader.downloadModelToFile(modelName, "RAW_SEQUENCE", modelFile, serverBaseUrl)
                if (!ok) {
                    Log.w(TAG, "Falha no download: $modelName — ignorando variante")
                    return@mapNotNull null
                }
            }
            TcnVariant(modelName, channelWidth, macCount, modelFile)
        }.sortedBy { it.macCount }
    }

    // ── Step 2: measure one (variant, delegate, round) ────────────────────────

    private suspend fun measureOne(
        variant  : TcnVariant,
        delegate : HardwareDelegate,
        round    : Int
    ): CrossoverRecord {

        val runner = DelegateRunner.create(variant.modelFile, delegate)

        if (!runner.available) {
            Log.w(TAG, "${delegate.label}/${variant.modelName} NOT_AVAILABLE: ${runner.errorMsg}")
            return CrossoverRecord.notAvailable(
                variant.modelName, variant.channelWidth, variant.macCount,
                delegate.label, round, runner.errorMsg
            )
        }

        val interpreter = runner.interpreter!!
        val inputSize   = interpreter.getInputTensor(0).numElements()   // 750 for RAW_SEQUENCE

        return try {
            // Warm-up (50 inferences discarded)
            repeat(WARMUP_COUNT) {
                interpreter.run(buildInputBuffer(inputSize), Array(1) { FloatArray(2) })
            }

            // Measure window
            val tsStart = System.currentTimeMillis()
            var count   = 0
            var mean    = 0.0
            var m2      = 0.0

            while (System.currentTimeMillis() - tsStart < MEASURE_BUDGET_MS
                && currentCoroutineContext().isActive) {

                val t0 = System.nanoTime()
                interpreter.run(buildInputBuffer(inputSize), Array(1) { FloatArray(2) })
                val t1 = System.nanoTime()

                count++
                val lat   = (t1 - t0) / 1_000_000.0   // ns → ms
                val delta = lat - mean
                mean  += delta / count
                m2    += delta * (lat - mean)
            }

            val tsEnd  = System.currentTimeMillis()
            val stdDev = if (count > 1) sqrt(m2 / (count - 1)) else 0.0

            // Round 1 is flagged as WARMUP_ROUND (shader jitter, JIT residual)
            val status = if (round == 1) "WARMUP_ROUND" else "OK"

            CrossoverRecord(
                modelName        = variant.modelName,
                channelWidth     = variant.channelWidth,
                macCount         = variant.macCount,
                delegate         = delegate.label,
                status           = status,
                roundNumber      = round,
                inferenceCount   = count,
                meanLatencyMs    = mean,
                stdLatencyMs     = stdDev,
                timestampStartMs = tsStart,
                timestampEndMs   = tsEnd
            )

        } finally {
            runCatching { interpreter.close() }
            runCatching { runner.delegateRef?.close() }
        }
    }

    // ── Step 3: bootstrap CI and crossover detection ──────────────────────────

    data class BootstrapResult(
        val median  : Double,
        val ci025   : Double,
        val ci975   : Double
    )

    /** Bootstrap median from stable rounds (status == "OK", i.e. rounds 2..N). */
    private fun bootstrap(latencies: List<Double>): BootstrapResult? {
        if (latencies.isEmpty()) return null
        if (latencies.size == 1) return BootstrapResult(latencies[0], latencies[0], latencies[0])

        val rng = java.util.Random(42L)
        val medians = DoubleArray(BOOTSTRAP_REPLICATES) {
            val resample = DoubleArray(latencies.size) { latencies[rng.nextInt(latencies.size)] }
            resample.sort()
            val n = resample.size
            if (n % 2 == 0) (resample[n / 2 - 1] + resample[n / 2]) / 2.0
            else resample[n / 2]
        }
        medians.sort()
        return BootstrapResult(
            median = medians[BOOTSTRAP_REPLICATES / 2],
            ci025  = medians[(BOOTSTRAP_REPLICATES * 0.025).toInt()],
            ci975  = medians[(BOOTSTRAP_REPLICATES * 0.975).toInt()]
        )
    }

    /**
     * Returns the interpolated MAC count where GPU/CPU ratio = 1.0,
     * or -1L if the ratio does not cross 1.0 within the measured range.
     */
    private fun detectCrossover(
        records  : List<CrossoverRecord>,
        variants : List<TcnVariant>
    ): Long {

        data class VariantRatio(val macCount: Long, val ratio: Double)

        val ratios = variants.mapNotNull { variant ->
            val cpuLats = records.filter {
                it.modelName == variant.modelName && it.delegate == HardwareDelegate.CPU_PERFORMANCE.label
                    && it.status == "OK"
            }.map { it.meanLatencyMs }

            val gpuLats = records.filter {
                it.modelName == variant.modelName && it.delegate == HardwareDelegate.GPU.label
                    && it.status == "OK"
            }.map { it.meanLatencyMs }

            val cpuBs = bootstrap(cpuLats) ?: return@mapNotNull null
            val gpuBs = bootstrap(gpuLats) ?: return@mapNotNull null

            if (cpuBs.median <= 0.0) return@mapNotNull null

            val ratio = gpuBs.median / cpuBs.median
            Log.i(TAG, "Variant ${variant.modelName}  MACs=${variant.macCount}  " +
                "CPU=${String.format(Locale.US, "%.3f", cpuBs.median)}ms  " +
                "GPU=${String.format(Locale.US, "%.3f", gpuBs.median)}ms  " +
                "ratio=${String.format(Locale.US, "%.2f", ratio)}")

            VariantRatio(variant.macCount, ratio)
        }.sortedBy { it.macCount }

        // Find adjacent pair where ratio crosses 1.0 (GPU becomes competitive)
        for (i in 0 until ratios.size - 1) {
            val lo = ratios[i]
            val hi = ratios[i + 1]
            if (lo.ratio > 1.0 && hi.ratio <= 1.0) {
                // Linear interpolation: ratio = lo.ratio + t*(hi.ratio - lo.ratio) = 1.0
                val t = (lo.ratio - 1.0) / (lo.ratio - hi.ratio)
                val crossoverMac = (lo.macCount + t * (hi.macCount - lo.macCount)).toLong()
                Log.i(TAG, "Crossover found by interpolation between " +
                    "${lo.macCount} (ratio=${lo.ratio}) and ${hi.macCount} (ratio=${hi.ratio}): " +
                    "MAC=$crossoverMac")
                return crossoverMac
            }
        }

        // No crossing found — log direction for diagnostics
        if (ratios.isNotEmpty()) {
            val last = ratios.last()
            val msg  = if (last.ratio > 1.0) "GPU ainda mais lento no máximo MAC medido (${last.macCount})"
                       else "GPU já mais rápido no mínimo MAC medido (${ratios.first().macCount})"
            Log.w(TAG, "Crossover não encontrado no intervalo medido: $msg")
        }
        return -1L
    }

    // ── Step 4: write CSV ─────────────────────────────────────────────────────

    private fun writeCsv(records: List<CrossoverRecord>, crossoverMac: Long): File {
        val ts   = System.currentTimeMillis()
        val file = File(context.filesDir, "crossover_${ts}.csv")

        file.bufferedWriter().use { w ->
            w.write("# crossoverBenchmark version=1\n")
            w.write("# measureBudgetMs=$MEASURE_BUDGET_MS  numRounds=$NUM_ROUNDS  " +
                "warmupCount=$WARMUP_COUNT\n")
            w.write("# crossoverMac=$crossoverMac\n")
            w.write("# delegates=CPU-A78,GPU-Mali  note=round1=WARMUP_ROUND excluded from bootstrap\n")
            w.write(CrossoverRecord.CSV_HEADER + "\n")
            records.forEach { w.write(it.toCsvRow() + "\n") }
        }
        return file
    }

    // ── Step 5: upload CSV to server ─────────────────────────────────────────

    /**
     * Uploads [csvFile] to POST /benchmark/upload on the server.
     * Non-blocking best-effort — failures are logged but do not abort the session.
     * The file remains in filesDir regardless of upload success.
     */
    fun uploadCsv(csvFile: File): Boolean {
        return try {
            val client = OkHttpClient.Builder()
                .connectTimeout(10, TimeUnit.SECONDS)
                .writeTimeout(60, TimeUnit.SECONDS)
                .build()

            val body = MultipartBody.Builder()
                .setType(MultipartBody.FORM)
                .addFormDataPart(
                    "file", csvFile.name,
                    csvFile.asRequestBody("text/csv".toMediaType())
                )
                .addFormDataPart("modelName", "crossover")
                .addFormDataPart("timestamp", System.currentTimeMillis().toString())
                .build()

            val request = Request.Builder()
                .url("$serverBaseUrl/benchmark/upload")
                .post(body)
                .build()

            client.newCall(request).execute().use { resp ->
                if (!resp.isSuccessful) {
                    Log.w(TAG, "Upload HTTP ${resp.code}")
                }
                resp.isSuccessful
            }
        } catch (e: Exception) {
            Log.w(TAG, "Upload exception: ${e.message}")
            false
        }
    }

    // ── Input buffer builder ──────────────────────────────────────────────────

    /** Zeroed float buffer sized to [numElements]. Latency benchmark — content irrelevant. */
    private fun buildInputBuffer(numElements: Int): ByteBuffer =
        ByteBuffer.allocateDirect(numElements * 4)
            .order(ByteOrder.nativeOrder())
            .also { it.rewind() }
}
