package com.example.wearostinymlbenchmark.benchmark

import android.content.Context
import android.util.Log
import com.samsung.android.sdk.health.data.HealthDataService
import com.samsung.android.sdk.health.data.HealthDataStore
import com.samsung.android.sdk.health.data.data.HealthDataPoint
import com.samsung.android.sdk.health.data.request.DataType
import com.samsung.android.sdk.health.data.request.DataTypes
import com.samsung.android.sdk.health.data.request.Ordering
import com.samsung.android.sdk.health.data.request.ReadDataRequest
import com.samsung.android.sdk.health.data.response.DataResponse
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

/**
 * Wraps Samsung Health Data API 1.1.0 for reading historical health data.
 *
 * Correct package (v1.1.0): com.samsung.android.sdk.health.data  ← note: no "healthdata" typo
 * Entry point: HealthDataService.getStore(context) → HealthDataStore (coroutine-based interface)
 *
 * This is a historical-data API — not real-time streaming.
 * For real-time heart rate during benchmarks, use HeartRateMonitor (health-services-client).
 *
 * --- BIA DATA (DataTypes.BODY_COMPOSITION) ---
 * Available fields on DataType.BodyCompositionType:
 *   BODY_FAT              Field<Float>   — body fat (%)
 *   BODY_FAT_MASS         Field<Float>   — body fat mass (kg)
 *   SKELETAL_MUSCLE       Field<Float>   — skeletal muscle (%)
 *   SKELETAL_MUSCLE_MASS  Field<Float>   — skeletal muscle mass (kg)
 *   MUSCLE_MASS           Field<Float>   — muscle mass (kg)
 *   FAT_FREE_MASS         Field<Float>   — fat-free mass (kg)
 *   FAT_FREE              Field<Float>   — fat-free percentage (%)
 *   TOTAL_BODY_WATER      Field<Float>   — total body water (%)
 *   BODY_MASS_INDEX       Field<Float>   — BMI (kg/m²)
 *   BASAL_METABOLIC_RATE  Field<Integer> — basal metabolic rate (kcal/day)
 *   WEIGHT                Field<Float>   — weight (kg)
 *   HEIGHT                Field<Float>   — height (cm)
 * Read pattern identical to getLatestHeartRate() using DataTypes.BODY_COMPOSITION.
 * BIA integration not implemented in this version.
 * --- END BIA ---
 */
class SamsungHealthManager(private val context: Context) {

    private val TAG = "SamsungHealthManager"
    private val scope = CoroutineScope(Dispatchers.IO + SupervisorJob())
    private var store: HealthDataStore? = null

    fun connect() {
        runCatching {
            store = HealthDataService.getStore(context)
            Log.d(TAG, "Samsung Health store obtained")
        }.onFailure {
            Log.e(TAG, "Samsung Health SDK not available: ${it.message}")
        }
    }

    fun disconnect() {
        store = null
        scope.cancel()
    }

    /**
     * Reads the most recent heart rate record stored in Samsung Health.
     * Returns null if the store is unavailable, lacks permission, or no data exists.
     *
     * Uses: DataTypes.HEART_RATE.readDataRequestBuilder → ReadDataRequest<HealthDataPoint>
     *       store.readData(request) → DataResponse<HealthDataPoint>  (suspend)
     *       point.getValue(DataType.HeartRateType.HEART_RATE) → Float (bpm)
     */
    fun getLatestHeartRate(onResult: (Int?) -> Unit) {
        val s = store ?: run { onResult(null); return }
        scope.launch {
            runCatching {
                val request: ReadDataRequest<HealthDataPoint> =
                    DataTypes.HEART_RATE.readDataRequestBuilder
                        .setOrdering(Ordering.DESC)
                        .setLimit(1)
                        .build()
                val response: DataResponse<HealthDataPoint> = s.readData(request)
                val bpm = response.dataList
                    .firstOrNull()
                    ?.getValue(DataType.HeartRateType.HEART_RATE)
                    ?.toInt()
                onResult(bpm)
            }.onFailure {
                Log.w(TAG, "Heart rate read failed: ${it.message}")
                onResult(null)
            }
        }
    }
}
