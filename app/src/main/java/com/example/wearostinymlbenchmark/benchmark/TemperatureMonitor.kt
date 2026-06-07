package com.example.wearostinymlbenchmark.benchmark

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.util.Log
import java.io.File

/**
 * Reads the current CPU (or battery-fallback) temperature in degrees Celsius.
 *
 * Strategy:
 *   1. Try Exynos W1000 thermal zone sysfs files under /sys/class/thermal/.
 *      Scans every thermal_zone* directory whose "type" file contains one of the
 *      patterns {"cpu", "big", "little", "soc", "ap"} (case-insensitive).
 *      Values are in millidegrees Celsius → divided by 1000.
 *      Returns the first matching zone found (zones are sorted by name, so
 *      thermal_zone0 is preferred over thermal_zone1 etc.).
 *
 *   2. Fallback: battery temperature from the ACTION_BATTERY_CHANGED sticky
 *      broadcast (BatteryManager.EXTRA_TEMPERATURE is in tenths of °C → /10).
 *
 * Returns -1f if no source is readable (e.g. permission denied, paths absent).
 *
 * Usage:
 * ```
 * val monitor = TemperatureMonitor(context)
 * val temp = monitor.readCelsius()   // e.g. 38.5f
 * ```
 */
class TemperatureMonitor(private val context: Context) {

    companion object {
        private const val TAG          = "TemperatureMonitor"
        private const val THERMAL_BASE = "/sys/class/thermal"

        /** Substrings searched for inside the thermal zone "type" file. */
        private val CPU_ZONE_PATTERNS = listOf("cpu", "big", "little", "soc", "ap")
    }

    /**
     * Returns the current temperature in °C, or -1f if unavailable.
     *
     * Blocking file I/O — intended to be called from Dispatchers.IO.
     * Typical latency < 1 ms.
     */
    fun readCelsius(): Float {
        val fromSysfs = readSysfsTemperature()
        if (fromSysfs >= 0f) return fromSysfs
        return readBatteryTemperature()
    }

    // ── Strategy 1: sysfs thermal zones ──────────────────────────────────────

    private fun readSysfsTemperature(): Float {
        val thermalDir = File(THERMAL_BASE)
        if (!thermalDir.exists()) return -1f

        val zones = thermalDir.listFiles { f ->
            f.isDirectory && f.name.startsWith("thermal_zone")
        } ?: return -1f

        for (zone in zones.sortedBy { it.name }) {
            val typeFile = File(zone, "type")
            val tempFile = File(zone, "temp")
            if (!typeFile.exists() || !tempFile.exists()) continue

            val zoneName = runCatching {
                typeFile.readText().trim().lowercase()
            }.getOrNull() ?: continue

            val matchesCpu = CPU_ZONE_PATTERNS.any { zoneName.contains(it) }
            if (!matchesCpu) continue

            val milliDegrees = runCatching {
                tempFile.readText().trim().toLong()
            }.getOrNull() ?: continue

            val celsius = milliDegrees / 1000f
            Log.v(TAG, "thermal_zone ${zone.name} ($zoneName) = $celsius °C")
            return celsius
        }
        return -1f
    }

    // ── Strategy 2: battery temperature sticky broadcast ─────────────────────

    private fun readBatteryTemperature(): Float {
        return try {
            val intent = context.registerReceiver(
                null,
                IntentFilter(Intent.ACTION_BATTERY_CHANGED)
            ) ?: return -1f
            // EXTRA_TEMPERATURE is in tenths of a degree Celsius
            val tenths = intent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
            if (tenths == Int.MIN_VALUE) -1f else tenths / 10f
        } catch (e: Exception) {
            Log.w(TAG, "Battery temperature read failed: ${e.message}")
            -1f
        }
    }
}
