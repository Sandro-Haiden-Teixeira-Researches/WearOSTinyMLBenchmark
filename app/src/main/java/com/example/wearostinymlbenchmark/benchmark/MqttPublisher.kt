package com.example.wearostinymlbenchmark.benchmark

import android.util.Log
import org.eclipse.paho.client.mqttv3.MqttClient
import org.eclipse.paho.client.mqttv3.MqttConnectOptions
import org.eclipse.paho.client.mqttv3.MqttMessage
import org.eclipse.paho.client.mqttv3.persist.MemoryPersistence
import java.util.UUID
import javax.net.ssl.SSLContext

/**
 * Publishes [EnergyRecord] results to an MQTT broker over WebSocket + TLS (WSS).
 *
 * Broker  : wss://machine.debugon.xyz:9002
 * Topic   : benchmark
 * QoS     : 1 (at-least-once delivery)
 * Payload : JSON (see [EnergyRecord.toJson])
 *
 * Requires: org.eclipse.paho:org.eclipse.paho.client.mqttv3:1.2.5
 * Repository: https://repo.eclipse.org/content/repositories/paho-releases/
 */
class MqttPublisher(
    private val brokerUri : String = "wss://machine.debugon.xyz:9002",
    private val topic     : String = "benchmark"
) {
    private val TAG      = "MqttPublisher"
    private val clientId = "GWU-${UUID.randomUUID().toString().take(8)}"

    private var client: MqttClient? = null

    /** Connect to broker. Call from a background thread (blocking). */
    fun connect(): Boolean = runCatching {
        val persistence = MemoryPersistence()
        val mqttClient  = MqttClient(brokerUri, clientId, persistence)

        val opts = MqttConnectOptions().apply {
            isCleanSession   = true
            connectionTimeout = 15
            keepAliveInterval = 120   // 2 min — covers longest combination (~23s) with margin
            socketFactory = SSLContext.getDefault().socketFactory
        }

        mqttClient.connect(opts)
        client = mqttClient
        Log.i(TAG, "MQTT_CONNECT OK  broker=$brokerUri  clientId=$clientId")
        true
    }.onFailure {
        Log.e(TAG, "MQTT_CONNECT FAIL  broker=$brokerUri  error=${it.message}")
    }.getOrDefault(false)

    /**
     * Publishes a raw string payload — used for smoke-testing the connection.
     */
    fun publishRaw(payload: String) {
        if (!ensureConnected()) {
            Log.w(TAG, "MQTT_RAW SKIP reason=not_connected")
            return
        }
        val c = client ?: return
        runCatching {
            val bytes = payload.toByteArray(Charsets.UTF_8)
            c.publish(topic, MqttMessage(bytes).apply { qos = 1 })
            Log.i(TAG, "MQTT_RAW OK  topic=$topic  payload=$payload  bytes=${bytes.size}")
        }.onFailure {
            Log.e(TAG, "MQTT_RAW FAIL  error=${it.message}", it)
        }
    }

    /** Re-establishes the connection if it dropped (keepalive timeout, network blip). */
    private fun ensureConnected(): Boolean {
        val c = client
        if (c != null && c.isConnected) return true
        Log.w(TAG, "MQTT_RECONNECT attempting…")
        return connect()
    }

    /**
     * Publishes [record] as a JSON message.
     * Attempts reconnect once if the connection dropped. Silently continues on failure.
     */
    fun publish(record: EnergyRecord) {
        if (!ensureConnected()) {
            Log.w(TAG, "MQTT_PUBLISH SKIP  reason=not_connected  model=${record.modelName}  delegate=${record.delegate}")
            return
        }
        val c = client ?: return
        runCatching {
            val json    = record.toJson()
            val payload = json.toByteArray(Charsets.UTF_8)
            val msg     = MqttMessage(payload).apply { qos = 1 }
            val tsMs    = System.currentTimeMillis()
            c.publish(topic, msg)
            Log.i(TAG, "MQTT_PUBLISH OK  ts=$tsMs  topic=$topic  " +
                "model=${record.modelName}  delegate=${record.delegate}  " +
                "latency=${"%.2f".format(record.meanLatencyMs)}ms  " +
                "energy=${"%.4f".format(record.energyPerInfMilliJ)}mJ  " +
                "status=${record.status}  bytes=${payload.size}")
        }.onFailure {
            Log.e(TAG, "MQTT_PUBLISH FAIL  model=${record.modelName}  delegate=${record.delegate}  error=${it.message}")
        }
    }

    /**
     * Publishes the complete sweep summary as a single JSON message.
     * Sent once at the end of [EnergyBenchmarkSession.run()].
     */
    fun publishSummary(records: List<EnergyRecord>, testMode: Boolean) {
        if (!ensureConnected()) {
            Log.w(TAG, "MQTT_SUMMARY SKIP  reason=not_connected")
            return
        }
        val c = client ?: return
        runCatching {
            val ts = System.currentTimeMillis()
            val recordsJson = records.joinToString(",\n    ") { it.toJson() }
            val payload = """
{
  "type": "sweep_summary",
  "ts": $ts,
  "testMode": $testMode,
  "totalRecords": ${records.size},
  "records": [
    $recordsJson
  ]
}""".trimIndent()
            val bytes = payload.toByteArray(Charsets.UTF_8)
            c.publish(topic, MqttMessage(bytes).apply { qos = 1 })
            Log.i(TAG, "MQTT_SUMMARY OK  ts=$ts  records=${records.size}  bytes=${bytes.size}")
        }.onFailure {
            Log.e(TAG, "MQTT_SUMMARY FAIL  error=${it.message}", it)
        }
    }

    /**
     * Publishes the crossover sweep summary as a single JSON message.
     * Mirrors [publishSummary] but for [CrossoverRecord] results.
     *
     * @param records     All per-round CrossoverRecords from the session.
     * @param crossoverMac Interpolated MAC crossover point; -1 if not found in range.
     */
    fun publishCrossoverSummary(records: List<CrossoverRecord>, crossoverMac: Long) {
        if (!ensureConnected()) {
            Log.w(TAG, "MQTT_CROSSOVER SKIP  reason=not_connected")
            return
        }
        val c = client ?: return
        runCatching {
            val ts          = System.currentTimeMillis()
            val recordsJson = records.joinToString(",\n    ") { it.toJson() }
            val payload = """
{
  "type": "crossover_summary",
  "ts": $ts,
  "crossoverMac": $crossoverMac,
  "totalRecords": ${records.size},
  "records": [
    $recordsJson
  ]
}""".trimIndent()
            val bytes = payload.toByteArray(Charsets.UTF_8)
            c.publish(topic, MqttMessage(bytes).apply { qos = 1 })
            Log.i(TAG, "MQTT_CROSSOVER OK  ts=$ts  records=${records.size}  " +
                "crossoverMac=$crossoverMac  bytes=${bytes.size}")
        }.onFailure {
            Log.e(TAG, "MQTT_CROSSOVER FAIL  error=${it.message}", it)
        }
    }

    /** Disconnect gracefully. */
    fun disconnect() {
        runCatching {
            client?.takeIf { it.isConnected }?.disconnect()
            Log.i(TAG, "Disconnected from MQTT broker")
        }
    }
}
