package com.example.wearostinymlbenchmark.benchmark

import android.content.Context
import com.google.gson.Gson
import com.google.gson.reflect.TypeToken
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.File

/**
 * Persists InferenceLogs to local JSON storage and syncs them to the benchmark server.
 *
 * Offline-first: logs are always written locally first. syncToServer() sends pending
 * logs and clears the in-memory pending list only on a successful HTTP response.
 * Accumulated local logs survive process restarts.
 */
class InferenceLogger(
    context: Context,
    private val serverBaseUrl: String
) {
    private val gson   = Gson()
    private val client = OkHttpClient()
    private val scope  = CoroutineScope(Dispatchers.IO + SupervisorJob())

    private val logsFile    = File(context.filesDir, "inference_logs.json")
    private val pendingLogs = mutableListOf<InferenceLog>()

    /** Append a new entry to local storage and to the pending-sync list. */
    fun log(entry: InferenceLog) {
        synchronized(pendingLogs) {
            pendingLogs.add(entry)
            appendToFile(entry)
        }
    }

    /**
     * Sends all pending logs to POST /logs on the server.
     * The existing endpoint payload is extended with modelName and preprocessMode.
     * Runs on the IO dispatcher; non-blocking from the caller's perspective.
     */
    fun syncToServer() {
        val snapshot = synchronized(pendingLogs) { pendingLogs.toList() }
        if (snapshot.isEmpty()) return

        scope.launch {
            runCatching {
                val json = gson.toJson(snapshot)
                val body = json.toRequestBody("application/json".toMediaType())
                val request = Request.Builder()
                    .url("$serverBaseUrl/logs")
                    .post(body)
                    .build()
                client.newCall(request).execute().use { response ->
                    if (response.isSuccessful) {
                        synchronized(pendingLogs) { pendingLogs.removeAll(snapshot.toSet()) }
                    }
                }
            }
            // Exception suppressed: logs remain in pendingLogs for next sync attempt
        }
    }

    /** Returns all logs persisted in local storage (survives restarts). */
    fun loadAllLogs(): List<InferenceLog> {
        if (!logsFile.exists()) return emptyList()
        return runCatching {
            val type = object : TypeToken<List<InferenceLog>>() {}.type
            gson.fromJson<List<InferenceLog>>(logsFile.readText(), type) ?: emptyList()
        }.getOrDefault(emptyList())
    }

    /** Removes the local log file and clears the pending list. */
    fun clearLocalLogs() {
        logsFile.delete()
        synchronized(pendingLogs) { pendingLogs.clear() }
    }

    fun shutdown() {
        syncToServer()
        scope.cancel()
    }

    private fun appendToFile(entry: InferenceLog) {
        val existing = loadAllLogs().toMutableList()
        existing.add(entry)
        logsFile.writeText(gson.toJson(existing))
    }
}
