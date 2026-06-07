package com.example.wearostinymlbenchmark.benchmark

import android.content.Context
import android.os.BatteryManager
import android.util.Log

data class BatterySnapshot(
    val timestamp           : Long,
    val chargeCounterMicroAh: Int,
    val currentNowMicroA    : Int,
    val capacityPercent     : Int,
    /** Remaining energy in nanowatt-hours. Long.MIN_VALUE if not supported by the device. */
    val energyCounterNwh    : Long
)

/**
 * Records battery metrics using Android BatteryManager properties available on WearOS.
 *
 * Energy counter strategy (auto-detected at first snapshot):
 *
 *   1. BATTERY_PROPERTY_ENERGY_COUNTER (nWh) — preferred.
 *      Resolution is typically 1 nWh = 3.6 µJ, orders of magnitude finer than the
 *      charge counter. Supported on devices that expose a hardware energy gauge.
 *      Returns Long.MIN_VALUE if the device does not support it.
 *
 *   2. BATTERY_PROPERTY_CHARGE_COUNTER (µAh) — fallback.
 *      On the Exynos W1000 this has ~284 µAh quantisation steps, making it
 *      unsuitable for measuring low-power CPU inferences (< 17 mA average).
 *      Used only when ENERGY_COUNTER is unavailable.
 *
 * Use [energyMethod] to know which strategy is active after the first call to [getSnapshot].
 */
class BatteryMonitor(context: Context) {

    companion object {
        private const val TAG = "BatteryMonitor"
    }

    private val batteryManager = context.getSystemService(Context.BATTERY_SERVICE) as BatteryManager

    /**
     * Indicates which energy counter the device supports.
     * Populated on the first call to [getSnapshot].
     */
    enum class EnergyMethod { UNKNOWN, ENERGY_NWH, CHARGE_UAH }
    var energyMethod: EnergyMethod = EnergyMethod.UNKNOWN
        private set

    fun getSnapshot(): BatterySnapshot {
        val energyNwh = batteryManager.getLongProperty(BatteryManager.BATTERY_PROPERTY_ENERGY_COUNTER)

        // Auto-detect on first call
        if (energyMethod == EnergyMethod.UNKNOWN) {
            energyMethod = if (energyNwh != Long.MIN_VALUE) {
                Log.i(TAG, "ENERGY_COUNTER supported — using nWh method (energyNwh=$energyNwh)")
                EnergyMethod.ENERGY_NWH
            } else {
                Log.w(TAG, "ENERGY_COUNTER not supported — falling back to CHARGE_COUNTER (µAh)")
                EnergyMethod.CHARGE_UAH
            }
        }

        return BatterySnapshot(
            timestamp            = System.currentTimeMillis(),
            chargeCounterMicroAh = batteryManager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER),
            currentNowMicroA     = batteryManager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW),
            capacityPercent      = batteryManager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY),
            energyCounterNwh     = energyNwh
        )
    }

    /**
     * Computes the energy delta between two snapshots using the best available method.
     *
     * Returns a [EnergyDelta] with:
     *   - [EnergyDelta.deltaUWh]   — energy consumed in microwatt-hours (µWh)
     *   - [EnergyDelta.currentUa]  — average current in µA derived from the delta
     *   - [EnergyDelta.method]     — which counter was used
     *
     * Conversion: 1 nWh = 0.001 µWh;  µWh → µAh = µWh / VOLTAGE_V
     */
    fun energyDelta(start: BatterySnapshot, end: BatterySnapshot): EnergyDelta {
        val durationH = (end.timestamp - start.timestamp) / 3_600_000.0
        if (durationH <= 0.0) return EnergyDelta(0.0, 0L, energyMethod)

        return when (energyMethod) {
            EnergyMethod.ENERGY_NWH -> {
                // nWh delta: positive when discharging (start > end)
                val deltaNwh  = (start.energyCounterNwh - end.energyCounterNwh).coerceAtLeast(0L)
                val deltaUWh  = deltaNwh / 1_000.0                   // nWh → µWh
                val currentUa = (deltaUWh / EnergyRecord.VOLTAGE_V / durationH).toLong()  // µWh/V/h = µA
                EnergyDelta(deltaUWh, currentUa, EnergyMethod.ENERGY_NWH)
            }
            else -> {
                // µAh delta: positive when discharging
                val deltaUAh  = (start.chargeCounterMicroAh - end.chargeCounterMicroAh)
                    .coerceAtLeast(0).toDouble()
                val deltaUWh  = deltaUAh * EnergyRecord.VOLTAGE_V    // µAh × V = µWh
                val currentUa = (deltaUAh / durationH).toLong()       // µAh/h = µA
                EnergyDelta(deltaUWh, currentUa, EnergyMethod.CHARGE_UAH)
            }
        }
    }
}

/**
 * Result of [BatteryMonitor.energyDelta].
 *
 * @param deltaUWh   Energy consumed in microwatt-hours (µWh). Always ≥ 0.
 * @param currentUa  Average current derived from the delta [µA]. Always ≥ 0.
 * @param method     Which hardware counter produced this result.
 */
data class EnergyDelta(
    val deltaUWh : Double,
    val currentUa: Long,
    val method   : BatteryMonitor.EnergyMethod
) {
    /** Convert µWh to millijoules: 1 µWh = 3.6 mJ */
    val deltaMilliJ: Double get() = deltaUWh * 3.6
}
