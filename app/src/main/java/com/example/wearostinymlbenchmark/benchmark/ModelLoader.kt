package com.example.wearostinymlbenchmark.benchmark

import android.content.Context
import android.util.Log
import com.google.gson.Gson
import okhttp3.OkHttpClient
import okhttp3.Request
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.TimeUnit

data class ModelConfig(
    val modelName: String,
    val preprocessMode: String
)

/**
 * Loads the active TFLite model and its config from internal storage.
 * Provides OTA update: fetches a new .tflite from the benchmark server,
 * replaces current_model.tflite, and updates model_config.json.
 */
class ModelLoader(private val context: Context) {

    companion object {
        private const val TAG          = "ModelLoader"
        const val MODEL_FILENAME       = "current_model.tflite"
        const val CONFIG_FILENAME      = "model_config.json"

        // 10.0.2.2     = host machine from Android emulator (AVD special alias)
        // 192.168.x.x  = LAN IP for physical Galaxy Watch Ultra on the same Wi-Fi
        //
        // Detect at runtime: the emulator's own IP is always 10.0.2.15;
        // on a real device it will be a routable address (192.168.x.x / etc.).
        val SERVER_BASE_URL: String get() {
            return try {
                val ifaces = java.net.NetworkInterface.getNetworkInterfaces()?.toList() ?: emptyList()
                val isEmulator = ifaces.any { iface ->
                    iface.inetAddresses.toList().any { it.hostAddress == "10.0.2.15" }
                }
                if (isEmulator) "http://10.0.2.2:3000" else "http://192.168.0.125:3000"
            } catch (_: Exception) {
                "http://192.168.0.125:3000"
            }
        }
    }

    private val gson = Gson()

    /**
     * Shared OkHttpClient with aggressive timeouts.
     * connectTimeout = 5 s  → connection-refused / unreachable host fails in ≤ 5 s instead of 10 s.
     * readTimeout    = 30 s → large .tflite files (MobileNet ~1 MB) have plenty of time.
     */
    private val httpClient = OkHttpClient.Builder()
        .connectTimeout(5, TimeUnit.SECONDS)
        .readTimeout(30, TimeUnit.SECONDS)
        .build()

    fun loadConfig(): ModelConfig? {
        val file = File(context.filesDir, CONFIG_FILENAME)
        if (!file.exists()) { Log.d(TAG, "loadConfig: file missing"); return null }
        return runCatching {
            gson.fromJson(file.readText(), ModelConfig::class.java)
        }.onFailure { Log.e(TAG, "loadConfig parse error: ${it.message}") }.getOrNull()
    }

    fun loadInterpreter(): Interpreter? {
        val modelFile = File(context.filesDir, MODEL_FILENAME)
        if (!modelFile.exists()) { Log.e(TAG, "loadInterpreter: file missing (${modelFile.absolutePath})"); return null }
        Log.d(TAG, "loadInterpreter: file size=${modelFile.length()} bytes")
        return runCatching {
            val bytes = modelFile.readBytes()
            val buf = ByteBuffer.allocateDirect(bytes.size).put(bytes).also { it.rewind() }
            Interpreter(buf, Interpreter.Options().apply { numThreads = 2 })
        }.onFailure { Log.e(TAG, "loadInterpreter failed: ${it.message}") }.getOrNull()
    }

    /**
     * Saves new model bytes and config to internal storage.
     * Called after a successful OTA download.
     */
    fun saveModel(tfliteBytes: ByteArray, config: ModelConfig) {
        File(context.filesDir, MODEL_FILENAME).writeBytes(tfliteBytes)
        File(context.filesDir, CONFIG_FILENAME).writeText(gson.toJson(config))
    }

    /**
     * Fetches the list of available models from GET /benchmark/models.
     * Blocks the calling thread — call from a background coroutine.
     */
    fun fetchModelList(serverBaseUrl: String = SERVER_BASE_URL): List<ModelConfig> {
        val client = httpClient
        return runCatching {
            val json = client.newCall(
                Request.Builder().url("$serverBaseUrl/benchmark/models").build()
            ).execute().use { resp ->
                if (!resp.isSuccessful) { Log.e(TAG, "fetchModelList failed: ${resp.code}"); return emptyList() }
                resp.body?.string() ?: run { Log.e(TAG, "fetchModelList body empty"); return emptyList() }
            }
            gson.fromJson(json, Array<ModelConfig>::class.java).toList()
        }.onFailure { Log.e(TAG, "fetchModelList exception: ${it.message}") }.getOrDefault(emptyList())
    }

    /**
     * Downloads a specific model by name and saves it as the active model.
     * Blocks the calling thread — call from a background coroutine.
     */
    fun downloadModel(modelName: String, preprocessMode: String, serverBaseUrl: String = SERVER_BASE_URL): Boolean {
        val client = httpClient
        return runCatching {
            val modelBytes = client.newCall(
                Request.Builder().url("$serverBaseUrl/benchmark/model/$modelName").build()
            ).execute().use { resp ->
                if (!resp.isSuccessful) { Log.e(TAG, "downloadModel failed: ${resp.code}"); return false }
                resp.body?.bytes() ?: run { Log.e(TAG, "downloadModel body empty"); return false }
            }
            saveModel(modelBytes, ModelConfig(modelName, preprocessMode))
            Log.d(TAG, "downloadModel: $modelName saved (${modelBytes.size} bytes)")
            true
        }.onFailure { Log.e(TAG, "downloadModel exception: ${it.message}") }.getOrDefault(false)
    }

    /**
     * Downloads [modelName] and writes it to [targetFile] (instead of the shared
     * current_model.tflite). Used by [EnergyBenchmarkSession] so each model is
     * cached under its own name and survives subsequent sweeps without re-downloading.
     */
    fun downloadModelToFile(
        modelName     : String,
        preprocessMode: String,
        targetFile    : File,
        serverBaseUrl : String = SERVER_BASE_URL
    ): Boolean {
        val client = httpClient
        return runCatching {
            val modelBytes = client.newCall(
                Request.Builder().url("$serverBaseUrl/benchmark/model/$modelName").build()
            ).execute().use { resp ->
                if (!resp.isSuccessful) {
                    Log.e(TAG, "downloadModelToFile HTTP ${resp.code} for $modelName")
                    return false
                }
                resp.body?.bytes() ?: run {
                    Log.e(TAG, "downloadModelToFile empty body for $modelName")
                    return false
                }
            }
            targetFile.parentFile?.mkdirs()
            targetFile.writeBytes(modelBytes)
            Log.d(TAG, "downloadModelToFile: $modelName → ${targetFile.name}  (${modelBytes.size} bytes)")
            true
        }.onFailure { Log.e(TAG, "downloadModelToFile exception for $modelName: ${it.message}") }
         .getOrDefault(false)
    }

    /**
     * OTA update: downloads the active model from GET /benchmark/model.
     * Blocks the calling thread — call from a background coroutine.
     * Returns the loaded ModelConfig on success, null on failure.
     */
    fun fetchModelFromServer(serverBaseUrl: String = SERVER_BASE_URL): ModelConfig? {
        val client = httpClient
        return runCatching {
            val configJson = client.newCall(
                Request.Builder().url("$serverBaseUrl/benchmark/model/config").build()
            ).execute().use { resp ->
                if (!resp.isSuccessful) { Log.e(TAG, "Config fetch failed: ${resp.code}"); return null }
                resp.body?.string() ?: run { Log.e(TAG, "Config body empty"); return null }
            }
            val config = gson.fromJson(configJson, ModelConfig::class.java)
                ?: run { Log.e(TAG, "Config JSON parse failed"); return null }

            Log.d(TAG, "Fetching model: ${config.modelName}")
            val modelBytes = client.newCall(
                Request.Builder().url("$serverBaseUrl/benchmark/model/${config.modelName}").build()
            ).execute().use { resp ->
                if (!resp.isSuccessful) { Log.e(TAG, "Model fetch failed: ${resp.code}"); return null }
                resp.body?.bytes() ?: run { Log.e(TAG, "Model body empty"); return null }
            }

            Log.d(TAG, "Model downloaded: ${modelBytes.size} bytes, saving…")
            saveModel(modelBytes, config)
            Log.d(TAG, "Model saved OK")
            config
        }.onFailure { Log.e(TAG, "fetchModelFromServer exception: ${it.message}") }.getOrNull()
    }
}
