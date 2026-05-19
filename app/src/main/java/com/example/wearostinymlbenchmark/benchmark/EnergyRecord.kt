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
 */
data class EnergyRecord(
    val modelName          : String,
    val delegate           : String,   // HardwareDelegate.label
    val status             : String,   // "OK" | "NOT_AVAILABLE" | "ERROR:<msg>"
    val inferenceCount     : Int,
    val meanLatencyMs      : Double,
    val stdLatencyMs       : Double,
    val baselineCurrentUa  : Long,     // µA — idle 60s average
    val inferenceCurrentUa : Long,     // µA — inference-period average
    val netCurrentUa       : Long,     // inferenceCurrentUa − baselineCurrentUa
    val energyPerInfMilliJ : Double,   // E = P_net × t  [mJ]
    val consumedMah        : Double,   // cumulative for inferenceCount inferences
    val timestampStartMs   : Long,
    val timestampEndMs     : Long
) {
    companion object {
        const val VOLTAGE_V = 3.85

        /** CSV header — matches field order in toCsvRow(). */
        const val CSV_HEADER =
            "nome_modelo,delegado_hardware,status,n_inferencias," +
            "latencia_media_ms,latencia_std_ms," +
            "corrente_baseline_uA,corrente_inference_uA,corrente_net_uA," +
            "energia_por_inf_mJ,consumo_estimado_mAh," +
            "timestamp_inicio_ms,timestamp_fim_ms"

        /** Parses a CSV row produced by [toCsvRow]. Returns null if the line is malformed. */
        fun fromCsvRow(line: String): EnergyRecord? = runCatching {
            val c = line.split(",")
            EnergyRecord(
                modelName          = c[0],
                delegate           = c[1],
                status             = c[2],
                inferenceCount     = c[3].toInt(),
                meanLatencyMs      = c[4].toDouble(),
                stdLatencyMs       = c[5].toDouble(),
                baselineCurrentUa  = c[6].toLong(),
                inferenceCurrentUa = c[7].toLong(),
                netCurrentUa       = c[8].toLong(),
                energyPerInfMilliJ = c[9].toDouble(),
                consumedMah        = c[10].toDouble(),
                timestampStartMs   = c[11].toLong(),
                timestampEndMs     = c[12].toLong()
            )
        }.getOrNull()

        fun notAvailable(modelName: String, delegate: HardwareDelegate) = EnergyRecord(
            modelName          = modelName,
            delegate           = delegate.label,
            status             = "NOT_AVAILABLE",
            inferenceCount     = 0,
            meanLatencyMs      = 0.0,
            stdLatencyMs       = 0.0,
            baselineCurrentUa  = 0L,
            inferenceCurrentUa = 0L,
            netCurrentUa       = 0L,
            energyPerInfMilliJ = 0.0,
            consumedMah        = 0.0,
            timestampStartMs   = System.currentTimeMillis(),
            timestampEndMs     = System.currentTimeMillis()
        )
    }

    fun toCsvRow(): String {
        val f4 = { v: Double -> String.format(Locale.US, "%.4f", v) }
        val f6 = { v: Double -> String.format(Locale.US, "%.6f", v) }
        val f8 = { v: Double -> String.format(Locale.US, "%.8f", v) }
        return "$modelName,$delegate,$status,$inferenceCount," +
               "${f4(meanLatencyMs)},${f4(stdLatencyMs)}," +
               "$baselineCurrentUa,$inferenceCurrentUa,$netCurrentUa," +
               "${f6(energyPerInfMilliJ)},${f8(consumedMah)}," +
               "$timestampStartMs,$timestampEndMs"
    }

    fun toJson(): String {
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
          "timestampStartMs": $timestampStartMs,
          "timestampEndMs": $timestampEndMs
        }
        """.trimIndent()
    }
}
