package com.example.wearostinymlbenchmark.benchmark

import android.content.Context
import android.os.BatteryManager

data class BatterySnapshot(
    val timestamp: Long,
    val chargeCounterMicroAh: Int,
    val currentNowMicroA: Int,
    val capacityPercent: Int
)

/**
 * Records battery metrics using Android BatteryManager properties available on WearOS.
 *
 * Properties used:
 *   BATTERY_PROPERTY_CHARGE_COUNTER — remaining charge in µAh
 *   BATTERY_PROPERTY_CURRENT_NOW    — instantaneous current in µA (negative = discharging)
 *   BATTERY_PROPERTY_CAPACITY       — level as a percentage 0–100
 */
class BatteryMonitor(context: Context) {

    private val batteryManager = context.getSystemService(Context.BATTERY_SERVICE) as BatteryManager

    fun getSnapshot(): BatterySnapshot = BatterySnapshot(
        timestamp          = System.currentTimeMillis(),
        chargeCounterMicroAh = batteryManager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER),
        currentNowMicroA     = batteryManager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW),
        capacityPercent      = batteryManager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
    )

    /**
     * Calculates average consumption between two snapshots.
     *
     * Formula: consumo (mAh/h) = (ΔchargeCounter_µAh / duration_s) × 3600 / 1000
     * ΔchargeCounter is positive when the battery discharged (start > end).
     */
    fun calculateConsumptionMahPerHour(start: BatterySnapshot, end: BatterySnapshot): Float {
        val deltaChargeUAh = (start.chargeCounterMicroAh - end.chargeCounterMicroAh).toFloat()
        val durationSeconds = (end.timestamp - start.timestamp) / 1000.0f
        if (durationSeconds <= 0f) return 0f
        return (deltaChargeUAh / durationSeconds) * 3600f / 1000f
    }
}
