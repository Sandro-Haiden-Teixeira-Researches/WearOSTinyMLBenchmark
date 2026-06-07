package com.example.wearostinymlbenchmark.benchmark

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Debug
import android.os.PowerManager
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.asRequestBody
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Orchestrates a 30-minute TinyML benchmark session.
 *
 * Workflow:
 *  1. Reads modelName and preprocessMode from model_config.json
 *  2. Loads TFLite Interpreter from current_model.tflite
 *  3. Registers accelerometer + gyroscope at 50 Hz via SensorManager
 *  4. Runs inferences continuously for BENCHMARK_DURATION_MS
 *  5. Keeps a PARTIAL_WAKE_LOCK so the CPU stays active with the display off
 *  6. Records a BatterySnapshot every BATTERY_SNAPSHOT_INTERVAL_MS
 *  7. On completion: generates CSV and uploads it to the server
 *
 * FLAG_KEEP_SCREEN_ON is intentionally NOT set — the display may turn off during the session.
 */
class BenchmarkManager(
    private val context: Context,
    private val serverBaseUrl: String = ModelLoader.SERVER_BASE_URL,
    private val heartRateMonitor: HeartRateMonitor? = null
) {
    companion object {
        private const val TAG                          = "BenchmarkManager"
        const val  BENCHMARK_DURATION_MS               = 30 * 60 * 1000L
        private const val BATTERY_SNAPSHOT_INTERVAL_MS = 5 * 60 * 1000L
        private const val PROGRESS_UPDATE_INTERVAL_MS  = 5_000L   // UI refresh every 5 s
        private const val SAMPLE_RATE_HZ               = 50L   // 50 Hz = 20 ms per sample
        private const val SYNC_EVERY_N_INFERENCES      = 100
    }

    private val modelLoader     = ModelLoader(context)
    private val batteryMonitor  = BatteryMonitor(context)
    private val client          = OkHttpClient()
    private val sensorManager   = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val powerManager    = context.getSystemService(Context.POWER_SERVICE) as PowerManager
    private val scope           = CoroutineScope(Dispatchers.Default + SupervisorJob())

    var onStatusUpdate: ((String) -> Unit)? = null
    var onComplete:     ((String) -> Unit)? = null
    /** Called every ~5 s: elapsedMs, totalMs, inferenceCount */
    var onProgress: ((elapsedMs: Long, totalMs: Long, inferenceCount: Int) -> Unit)? = null

    // Latest IMU values updated by SensorEventListener
    @Volatile private var latestAccel = FloatArray(3)
    @Volatile private var latestGyro  = FloatArray(3)

    private val sensorListener = object : SensorEventListener {
        override fun onSensorChanged(event: SensorEvent) {
            when (event.sensor.type) {
                Sensor.TYPE_ACCELEROMETER -> latestAccel = event.values.copyOf()
                Sensor.TYPE_GYROSCOPE     -> latestGyro  = event.values.copyOf()
            }
        }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
    }

    fun start() {
        scope.launch { runBenchmark() }
    }

    fun stop() {
        unregisterSensors()
        scope.cancel()
    }

    private suspend fun runBenchmark() = withContext(Dispatchers.IO) {
        var config = modelLoader.loadConfig()
        if (config == null) {
            onStatusUpdate?.invoke("Downloading model from server…")
            config = modelLoader.fetchModelFromServer()
        }
        if (config == null) {
            onStatusUpdate?.invoke("Error: model_config.json not found")
            return@withContext
        }

        var interpreter = modelLoader.loadInterpreter()
        if (interpreter == null) {
            onStatusUpdate?.invoke("Downloading model from server…")
            modelLoader.fetchModelFromServer()
            interpreter = modelLoader.loadInterpreter()
        }
        if (interpreter == null) {
            onStatusUpdate?.invoke("Error: current_model.tflite not found")
            return@withContext
        }

        val preprocessMode = if (config.preprocessMode == "RAW_SEQUENCE")
            PreprocessMode.RAW_SEQUENCE else PreprocessMode.FFT_FEATURES
        val preprocessor = Preprocessor(preprocessMode)
        val logger       = InferenceLogger(context, serverBaseUrl)

        val wakeLock = powerManager.newWakeLock(
            PowerManager.PARTIAL_WAKE_LOCK, "WearOSTinyML::BenchmarkWakeLock"
        ).apply { acquire(BENCHMARK_DURATION_MS + 60_000L) }

        registerSensors()
        heartRateMonitor?.start()

        onStatusUpdate?.invoke("Benchmark started: ${config.modelName}")
        Log.i(TAG, "Benchmark started — model=${config.modelName}, mode=${config.preprocessMode}")

        val startTime            = System.currentTimeMillis()
        val startBattery         = batteryMonitor.getSnapshot()
        var lastBatterySnapshot  = startBattery
        var lastProgressUpdate   = startTime
        var inferenceCount       = 0

        try {
            while (isActive && System.currentTimeMillis() - startTime < BENCHMARK_DURATION_MS) {
                val elapsed = System.currentTimeMillis() - startTime

                // 50 Hz sample tick
                preprocessor.addSample(
                    latestAccel[0], latestAccel[1], latestAccel[2],
                    latestGyro[0],  latestGyro[1],  latestGyro[2]
                )

                if (preprocessor.isReady()) {
                    val features = preprocessor.getFeatureVector()
                    val (label, confidence, inferenceTimeMs) = runInference(interpreter, features)

                    val batterySnap = batteryMonitor.getSnapshot()
                    val memInfo     = Debug.MemoryInfo()
                    Debug.getMemoryInfo(memInfo)

                    logger.log(
                        InferenceLog(
                            timestamp           = System.currentTimeMillis(),
                            modelName           = config.modelName,
                            preprocessMode      = config.preprocessMode,
                            batteryLevel        = batterySnap.capacityPercent,
                            chargeMicroAh       = batterySnap.chargeCounterMicroAh,
                            currentMicroA       = batterySnap.currentNowMicroA,
                            inferenceResult     = label,
                            inferenceConfidence = confidence,
                            inferenceTimeMs     = inferenceTimeMs,
                            memoryUsedKb        = memInfo.totalPrivateDirty,
                            heartRateBpm        = heartRateMonitor?.heartRateBpm ?: -1
                        )
                    )
                    inferenceCount++
                }

                val now = System.currentTimeMillis()

                // Progress update every 5 s
                if (now - lastProgressUpdate >= PROGRESS_UPDATE_INTERVAL_MS) {
                    lastProgressUpdate = now
                    onProgress?.invoke(elapsed, BENCHMARK_DURATION_MS, inferenceCount)
                }

                // Battery snapshot and log message every 5 min
                if (now - lastBatterySnapshot.timestamp >= BATTERY_SNAPSHOT_INTERVAL_MS) {
                    lastBatterySnapshot = batteryMonitor.getSnapshot()
                    val elapsedMin = elapsed / 60_000
                    val remainMin  = (BENCHMARK_DURATION_MS - elapsed) / 60_000
                    onStatusUpdate?.invoke("${config.modelName}: ${elapsedMin}min elapsed, ${remainMin}min left")
                    Log.i(TAG, "Progress: $inferenceCount inferences, ${elapsedMin}min elapsed")
                }

                if (inferenceCount % SYNC_EVERY_N_INFERENCES == 0 && inferenceCount > 0) {
                    logger.syncToServer()
                }

                delay(1000L / SAMPLE_RATE_HZ)
            }
        } finally {
            unregisterSensors()
            heartRateMonitor?.stop()
            if (wakeLock.isHeld) wakeLock.release()
            interpreter.close()
        }

        val endBattery            = batteryMonitor.getSnapshot()
        val energyDelta           = batteryMonitor.energyDelta(startBattery, endBattery)
        val consumptionMahPerHour = (energyDelta.currentUa / 1_000.0).toFloat()   // µA → mA = mAh/h
        val durationMs            = endBattery.timestamp - startBattery.timestamp
        val allLogs               = logger.loadAllLogs()
        val meanLatencyMs         = if (allLogs.isEmpty()) 0.0 else allLogs.map { it.inferenceTimeMs }.average()
        val peakMemoryKb          = allLogs.maxOfOrNull { it.memoryUsedKb } ?: 0

        val timestamp = System.currentTimeMillis()
        val csvFile   = generateCSV(config.modelName, timestamp, allLogs)
        val summaryFile = generateSummary(
            modelName          = config.modelName,
            preprocessMode     = config.preprocessMode,
            timestamp          = timestamp,
            durationMs         = durationMs,
            inferenceCount     = inferenceCount,
            consumptionMahPerHour = consumptionMahPerHour,
            meanLatencyMs      = meanLatencyMs,
            peakMemoryKb       = peakMemoryKb,
            startBatteryPct    = startBattery.capacityPercent,
            endBatteryPct      = endBattery.capacityPercent
        )
        uploadCSV(csvFile, config.modelName, timestamp)
        uploadSummary(summaryFile, config.modelName, timestamp)
        logger.shutdown()

        val summary = "Done: $inferenceCount inf | " +
                      "${"%.2f".format(consumptionMahPerHour)} mAh/h | " +
                      "${"%.1f".format(meanLatencyMs)} ms/inf"
        Log.i(TAG, summary)
        onComplete?.invoke(summary)
    }

    private fun runInference(
        interpreter: Interpreter,
        features: FloatArray
    ): Triple<String, Float, Long> {
        val inputSize = interpreter.getInputTensor(0).numElements()
        val inputBuffer = ByteBuffer.allocateDirect(inputSize * 4).order(ByteOrder.nativeOrder())
        for (i in 0 until minOf(features.size, inputSize)) inputBuffer.putFloat(features[i])
        inputBuffer.rewind()

        val outputBuffer = Array(1) { FloatArray(2) }

        val startMs = System.currentTimeMillis()
        interpreter.run(inputBuffer, outputBuffer)
        val elapsedMs = System.currentTimeMillis() - startMs

        val probs    = outputBuffer[0]
        val classIdx = if (probs[1] >= probs[0]) 1 else 0
        val label    = if (classIdx == 1) "fall" else "adl"
        return Triple(label, probs[classIdx], elapsedMs)
    }

    private fun generateCSV(
        modelName: String,
        timestamp: Long,
        logs: List<InferenceLog>
    ): File {
        val csvFile = File(context.filesDir, "benchmark_${modelName}_${timestamp}.csv")
        val sb = StringBuilder()
        sb.appendLine(
            "timestamp,modelName,preprocessMode,batteryLevel,chargeMicroAh," +
            "currentMicroA,inferenceResult,inferenceConfidence,inferenceTimeMs," +
            "memoryUsedKb,heartRateBpm"
        )
        for (log in logs) {
            sb.appendLine(
                "${log.timestamp},${log.modelName},${log.preprocessMode}," +
                "${log.batteryLevel},${log.chargeMicroAh},${log.currentMicroA}," +
                "${log.inferenceResult},${log.inferenceConfidence}," +
                "${log.inferenceTimeMs},${log.memoryUsedKb},${log.heartRateBpm}"
            )
        }
        csvFile.writeText(sb.toString())
        return csvFile
    }

    private fun generateSummary(
        modelName: String,
        preprocessMode: String,
        timestamp: Long,
        durationMs: Long,
        inferenceCount: Int,
        consumptionMahPerHour: Float,
        meanLatencyMs: Double,
        peakMemoryKb: Int,
        startBatteryPct: Int,
        endBatteryPct: Int
    ): File {
        val file = File(context.filesDir, "summary_${modelName}_${timestamp}.json")
        val json = """
            {
              "modelName": "$modelName",
              "preprocessMode": "$preprocessMode",
              "timestamp": $timestamp,
              "durationMs": $durationMs,
              "inferenceCount": $inferenceCount,
              "consumptionMahPerHour": ${"%.4f".format(consumptionMahPerHour)},
              "meanLatencyMs": ${"%.4f".format(meanLatencyMs)},
              "peakMemoryKb": $peakMemoryKb,
              "startBatteryPct": $startBatteryPct,
              "endBatteryPct": $endBatteryPct
            }
        """.trimIndent()
        file.writeText(json)
        Log.i(TAG, "Summary: $json")
        return file
    }

    private fun uploadSummary(file: File, modelName: String, timestamp: Long) {
        runCatching {
            val requestBody = MultipartBody.Builder()
                .setType(MultipartBody.FORM)
                .addFormDataPart("file", file.name, file.asRequestBody("application/json".toMediaType()))
                .addFormDataPart("modelName", modelName)
                .addFormDataPart("timestamp", timestamp.toString())
                .build()
            val request = Request.Builder()
                .url("$serverBaseUrl/benchmark/upload")
                .post(requestBody)
                .build()
            client.newCall(request).execute().close()
            Log.i(TAG, "Summary uploaded: ${file.name}")
        }.onFailure { Log.w(TAG, "Summary upload failed (file kept locally): ${it.message}") }
    }

    private fun uploadCSV(file: File, modelName: String, timestamp: Long) {
        runCatching {
            val requestBody = MultipartBody.Builder()
                .setType(MultipartBody.FORM)
                .addFormDataPart("file", file.name, file.asRequestBody("text/csv".toMediaType()))
                .addFormDataPart("modelName", modelName)
                .addFormDataPart("timestamp", timestamp.toString())
                .build()
            val request = Request.Builder()
                .url("$serverBaseUrl/benchmark/upload")
                .post(requestBody)
                .build()
            client.newCall(request).execute().close()
            Log.i(TAG, "CSV uploaded: ${file.name}")
        }.onFailure { Log.w(TAG, "CSV upload failed (file kept locally): ${it.message}") }
    }

    private fun registerSensors() {
        sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)?.let {
            sensorManager.registerListener(sensorListener, it, SensorManager.SENSOR_DELAY_FASTEST)
        }
        sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)?.let {
            sensorManager.registerListener(sensorListener, it, SensorManager.SENSOR_DELAY_FASTEST)
        }
    }

    private fun unregisterSensors() {
        sensorManager.unregisterListener(sensorListener)
    }
}
