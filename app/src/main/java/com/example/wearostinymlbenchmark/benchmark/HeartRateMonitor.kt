package com.example.wearostinymlbenchmark.benchmark

import android.content.Context
import android.util.Log
import androidx.health.services.client.HealthServices
import androidx.health.services.client.MeasureCallback
import androidx.health.services.client.data.Availability
import androidx.health.services.client.data.DataPointContainer
import androidx.health.services.client.data.DataType
import androidx.health.services.client.data.DeltaDataType
import androidx.health.services.client.data.SampleDataPoint
import androidx.health.services.client.getCapabilities
import androidx.health.services.client.unregisterMeasureCallback
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicInteger

/**
 * Provides real-time heart rate readings using the Wear Health Services MeasureClient.
 *
 * API notes for health-services-client:1.1.0-alpha02:
 *   registerMeasureCallback   — synchronous (fire-and-go, no Future)
 *   unregisterMeasureCallback — suspend extension (MeasureClientExtensionKt)
 *   getCapabilities           — suspend extension (MeasureClientExtensionKt)
 *
 * Requires BODY_SENSORS permission. Returns -1 when no measurement is available.
 */
class HeartRateMonitor(private val context: Context) {

    private val TAG = "HeartRateMonitor"

    private val measureClient = HealthServices.getClient(context).measureClient
    private val scope = CoroutineScope(Dispatchers.Main + SupervisorJob())
    private val _heartRateBpm = AtomicInteger(-1)

    val heartRateBpm: Int get() = _heartRateBpm.get()

    private val callback = object : MeasureCallback {
        override fun onAvailabilityChanged(
            dataType: DeltaDataType<*, *>,
            availability: Availability
        ) {
            Log.d(TAG, "HR availability: $availability")
        }

        override fun onDataReceived(data: DataPointContainer) {
            val samples = data.getData(DataType.HEART_RATE_BPM)
            val latest  = samples.lastOrNull() as? SampleDataPoint<Double> ?: return
            _heartRateBpm.set(latest.value.toInt())
        }
    }

    fun start() {
        scope.launch {
            runCatching {
                // suspend extension: MeasureClientExtensionKt.getCapabilities
                val capabilities = measureClient.getCapabilities()
                if (DataType.HEART_RATE_BPM !in capabilities.supportedDataTypesMeasure) {
                    Log.w(TAG, "HEART_RATE_BPM not supported on this device")
                    return@launch
                }
                // synchronous — no await
                measureClient.registerMeasureCallback(DataType.HEART_RATE_BPM, callback)
                Log.d(TAG, "Heart rate monitor started")
            }.onFailure { Log.e(TAG, "Failed to start HR monitor: ${it.message}") }
        }
    }

    fun stop() {
        scope.launch {
            runCatching {
                // suspend extension: MeasureClientExtensionKt.unregisterMeasureCallback
                measureClient.unregisterMeasureCallback(DataType.HEART_RATE_BPM, callback)
            }
        }
        scope.cancel()
        _heartRateBpm.set(-1)
    }
}
