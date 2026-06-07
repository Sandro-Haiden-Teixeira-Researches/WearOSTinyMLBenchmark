package com.example.wearostinymlbenchmark.benchmark

import java.util.Locale

/**
 * One row in the energy benchmark CSV.
 *
 * Energy formula — E = P × t  (AIEnergy, DOI: 10.52953/VWLS9762):
 *   P_net (W)  = (inferenceCurrentUa - baselineCurrentUa) × 1e-6 × VOLTAGE_V
 *   E_mJ       = P_net × meanLatencyMs × 1e-3 × 1e3   → millijoules per inference
 *   mAh total  = netCurrentUa × 1e-6 × (inferenceCount × meanLatencyMs / 3_600_000)
 *
 * Voltage assumed: 3.85 V nominal (Samsung Galaxy Watch Ultra Li-ion, 590 mAh cell).
 *
 * Timestamps (epochMs) enable post-hoc correlation with:
 *   adb shell dumpsys batterystats --charged
 *
 * ── Per-round vs. combination-level energy ────────────────────────────────
 *
 * [energyPerInfMilliJ] is derived from the hardware fuel-gauge counter delta
 * over a single 60-second measurement window.  On the Exynos W1000 the charge
 * counter has a quantisation step of ~284 µAh, equivalent to ~17 038 µA average
 * over 60 s.  Models drawing less than this threshold record 0.0 every round.
 *
 * [combinationEnergyPerInfMilliJ] solves this by measuring the counter delta
 * over the ENTIRE combination (all [roundNumber] rounds back-to-back, typically
 * 20 × 60 s = 1 200 s).  Over 1 200 s the same ~284 µAh step equals only ~852 µA,
 * reducing the detection threshold by 20× and allowing dense_nn and lstm to
 * register measurable values.  Error due to quantisation: ±0.5 step / N_steps ≈
 * ±0.7 % for N = 20 rounds at 59 mA total current.
 *
 *   combinationEnergyPerInfMilliJ = netCombEnergyUWh × 3.6 / totalInferences
 *   where netCombEnergyUWh = (combDelta.deltaUWh − baseline_rate × total_inf_time)
 *
 * Value is −1.0 when not yet measured (e.g. NOT_AVAILABLE records).
 *
 * ── batteryLevelPercent ────────────────────────────────────────────────────
 *
 * Integer battery percentage sampled at the start of each round via
 * BATTERY_PROPERTY_CAPACITY.  Useful for cross-validating fuel-gauge readings
 * and for detecting battery exhaustion mid-sweep.  Resolution: 1 % ≈ 5.9 mAh
 * on the Galaxy Watch Ultra (590 mAh cell).  Value is −1 when unavailable.
 *
 * If BATTERY_PROPERTY_ENERGY_COUNTER (nWh, 1 000× finer) is available on the
 * device, the threshold drops to ~0.017 mA and all four models should register.
 * Check logcat for "Energy method: ENERGY_NWH" to confirm.
 */
data class EnergyRecord(
    val modelName             : String,
    val delegate              : String,   // HardwareDelegate.label
    val status                : String,   // "OK" | "NOT_AVAILABLE" | "ERROR:<msg>"
    val inferenceCount        : Int,
    val meanLatencyMs         : Double,
    val stdLatencyMs          : Double,
    val baselineCurrentUa     : Long,     // µA — idle 60s average
    val inferenceCurrentUa    : Long,     // µA — inference-period average
    val netCurrentUa          : Long,     // inferenceCurrentUa − baselineCurrentUa  [µA]
    /**
     * Energy consumed per inference in millijoules, derived from the fuel-gauge
     * counter delta (nWh or µAh).
     *
     * **May be 0.0** for fast, low-power models (e.g. dense_nn) when the hardware
     * counter resolution (~284 µAh/step on Exynos W1000) is too coarse to register
     * the charge consumed during the 60-second measurement window.  In that case
     * use the analytical estimate:
     *   E ≈ netCurrentUa × 1e-6 [A] × VOLTAGE_V [V] × meanLatencyMs × 1e-3 [s]
     *
     * See class KDoc for the full explanation.
     */
    val energyPerInfMilliJ    : Double,
    val consumedMah           : Double,   // cumulative for inferenceCount inferences  [mAh]
    /** CPU temperature in °C sampled at the start of the measurement round. -1f = unavailable. */
    val cpuTemperatureCelsius : Float  = -1f,
    /** 1-based round index within the same model × delegate combination. */
    val roundNumber           : Int    = 1,
    /**
     * Battery capacity percentage sampled at the start of this round via
     * BATTERY_PROPERTY_CAPACITY. Resolution: 1 % ≈ 5.9 mAh on the Galaxy Watch Ultra.
     * -1 = unavailable.
     */
    val batteryLevelPercent           : Int    = -1,
    /**
     * Energy per inference in millijoules derived from the fuel-gauge counter delta
     * measured over the ENTIRE combination (all rounds back-to-back).
     * Shared across all rounds of the same combination — copied via r.copy() after
     * the last round completes. -1.0 = not yet computed.
     * See class KDoc for the quantisation-error analysis.
     */
    val combinationEnergyPerInfMilliJ : Double = -1.0,
    /**
     * Total battery charge consumed during the combination in mAh (gross, not net).
     * -1.0 = not yet computed.
     */
    val combinationConsumedMah        : Double = -1.0,
    val timestampStartMs      : Long,
    val timestampEndMs        : Long
) {
    companion object {
        const val VOLTAGE_V = 3.85

        /**
         * CSV header — 18 fields, matches field order in [toCsvRow].
         *
         * v1 = 13 fields (no temperatura_celsius, numero_ciclo).
         * v2 = 15 fields (+temperatura_celsius, numero_ciclo).
         * v3 = 18 fields (+nivel_bateria_pct, energia_comb_inf_mJ, consumo_comb_mAh).
         * [fromCsvRow] accepts v1, v2, and v3 rows.
         */
        const val CSV_HEADER =
            "nome_modelo,delegado_hardware,status,n_inferencias," +
            "latencia_media_ms,latencia_std_ms," +
            "corrente_baseline_uA,corrente_inference_uA,corrente_net_uA," +
            "energia_por_inf_mJ,consumo_estimado_mAh," +
            "temperatura_celsius,numero_ciclo," +
            "nivel_bateria_pct," +
            "energia_comb_inf_mJ,consumo_comb_mAh," +
            "timestamp_inicio_ms,timestamp_fim_ms"

        /**
         * Parses a CSV row produced by [toCsvRow]. Returns null if the line is malformed.
         *
         * Backward-compatible: accepts v1 rows (13 fields, no temperature / round),
         * v2 rows (15 fields, +temperatura_celsius / numero_ciclo), and v3 rows
         * (18 fields, +nivel_bateria_pct / energia_comb_inf_mJ / consumo_comb_mAh).
         */
        fun fromCsvRow(line: String): EnergyRecord? = runCatching {
            val c = line.split(",")
            val v3 = c.size >= 18
            val v2 = c.size >= 15
            EnergyRecord(
                modelName                     = c[0],
                delegate                      = c[1],
                status                        = c[2],
                inferenceCount                = c[3].toInt(),
                meanLatencyMs                 = c[4].toDouble(),
                stdLatencyMs                  = c[5].toDouble(),
                baselineCurrentUa             = c[6].toLong(),
                inferenceCurrentUa            = c[7].toLong(),
                netCurrentUa                  = c[8].toLong(),
                energyPerInfMilliJ            = c[9].toDouble(),
                consumedMah                   = c[10].toDouble(),
                cpuTemperatureCelsius         = if (v2) c[11].toFloat()  else -1f,
                roundNumber                   = if (v2) c[12].toInt()    else 1,
                batteryLevelPercent           = if (v3) c[13].toInt()    else -1,
                combinationEnergyPerInfMilliJ = if (v3) c[14].toDouble() else -1.0,
                combinationConsumedMah        = if (v3) c[15].toDouble() else -1.0,
                timestampStartMs              = if (v3) c[16].toLong()   else if (v2) c[13].toLong() else c[11].toLong(),
                timestampEndMs                = if (v3) c[17].toLong()   else if (v2) c[14].toLong() else c[12].toLong()
            )
        }.getOrNull()

        fun notAvailable(
            modelName  : String,
            delegate   : HardwareDelegate,
            roundNumber: Int = 1
        ) = EnergyRecord(
            modelName                     = modelName,
            delegate                      = delegate.label,
            status                        = "NOT_AVAILABLE",
            inferenceCount                = 0,
            meanLatencyMs                 = 0.0,
            stdLatencyMs                  = 0.0,
            baselineCurrentUa             = 0L,
            inferenceCurrentUa            = 0L,
            netCurrentUa                  = 0L,
            energyPerInfMilliJ            = 0.0,
            consumedMah                   = 0.0,
            cpuTemperatureCelsius         = -1f,
            roundNumber                   = roundNumber,
            batteryLevelPercent           = -1,
            combinationEnergyPerInfMilliJ = -1.0,
            combinationConsumedMah        = -1.0,
            timestampStartMs              = System.currentTimeMillis(),
            timestampEndMs                = System.currentTimeMillis()
        )
    }

    fun toCsvRow(): String {
        val f1 = { v: Float  -> String.format(Locale.US, "%.1f", v) }
        val f4 = { v: Double -> String.format(Locale.US, "%.4f", v) }
        val f6 = { v: Double -> String.format(Locale.US, "%.6f", v) }
        val f8 = { v: Double -> String.format(Locale.US, "%.8f", v) }
        return "$modelName,$delegate,$status,$inferenceCount," +
               "${f4(meanLatencyMs)},${f4(stdLatencyMs)}," +
               "$baselineCurrentUa,$inferenceCurrentUa,$netCurrentUa," +
               "${f6(energyPerInfMilliJ)},${f8(consumedMah)}," +
               "${f1(cpuTemperatureCelsius)},$roundNumber," +
               "$batteryLevelPercent," +
               "${f6(combinationEnergyPerInfMilliJ)},${f8(combinationConsumedMah)}," +
               "$timestampStartMs,$timestampEndMs"
    }

    fun toJson(): String {
        val f1 = { v: Float  -> String.format(Locale.US, "%.1f", v) }
        val f4 = { v: Double -> String.format(Locale.US, "%.4f", v) }
        val f6 = { v: Double -> String.format(Locale.US, "%.6f", v) }
        val f8 = { v: Double -> String.format(Locale.US, "%.8f", v) }
        return """
        {
          "device": "GalaxyWatchUltra",
          "soc": "ExynosW1000_3nm",
          "modelName": "$modelName",
          "delegate": "$delegate",
          "status": "$status",
          "inferenceCount": $inferenceCount,
          "meanLatencyMs": ${f4(meanLatencyMs)},
          "stdLatencyMs": ${f4(stdLatencyMs)},
          "baselineCurrentUa": $baselineCurrentUa,
          "inferenceCurrentUa": $inferenceCurrentUa,
          "netCurrentUa": $netCurrentUa,
          "energyPerInfMilliJ": ${f6(energyPerInfMilliJ)},
          "consumedMah": ${f8(consumedMah)},
          "cpuTemperatureCelsius": ${f1(cpuTemperatureCelsius)},
          "roundNumber": $roundNumber,
          "batteryLevelPercent": $batteryLevelPercent,
          "combinationEnergyPerInfMilliJ": ${f6(combinationEnergyPerInfMilliJ)},
          "combinationConsumedMah": ${f8(combinationConsumedMah)},
          "timestampStartMs": $timestampStartMs,
          "timestampEndMs": $timestampEndMs
        }
        """.trimIndent()
    }
}
