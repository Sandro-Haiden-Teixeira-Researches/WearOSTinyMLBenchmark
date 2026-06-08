package com.example.wearostinymlbenchmark.benchmark

import java.util.Locale

/**
 * One per-round latency measurement from the GPU/CPU crossover sweep.
 *
 * CSV schema is a compatible subset of sweep_records.csv:
 *   • Energy / fuel-gauge columns are omitted (this experiment measures latency only).
 *   • [macCount] and [channelWidth] are added to identify the operating point.
 *
 * Round 1 of every variant×delegate combination is collected but flagged
 * with status "WARMUP_ROUND" so callers can exclude it from bootstrap CIs
 * (GPU shader-compilation jitter, CPU JIT residual).
 */
data class CrossoverRecord(
    val modelName        : String,   // "tcn_w9", "tcn_w20", "tcn_w41", …
    val channelWidth     : Int,      // number of filters in all Conv1D layers
    val macCount         : Long,     // analytic MACs: 1125*W² + 2252*W
    val delegate         : String,   // "CPU-A78" | "GPU-Mali"
    val status           : String,   // "OK" | "WARMUP_ROUND" | "NOT_AVAILABLE:<msg>"
    val roundNumber      : Int,      // 1-based; round 1 should be excluded from CI
    val inferenceCount   : Int,
    val meanLatencyMs    : Double,
    val stdLatencyMs     : Double,
    val timestampStartMs : Long,
    val timestampEndMs   : Long
) {

    companion object {

        const val CSV_HEADER =
            "modelName,channelWidth,macCount,delegate,status," +
            "roundNumber,inferenceCount,meanLatencyMs,stdLatencyMs," +
            "timestampStartMs,timestampEndMs"

        /** Factory for unavailable delegate (e.g. GPU on LSTM). */
        fun notAvailable(
            modelName    : String,
            channelWidth : Int,
            macCount     : Long,
            delegateLabel: String,
            round        : Int,
            reason       : String
        ) = CrossoverRecord(
            modelName        = modelName,
            channelWidth     = channelWidth,
            macCount         = macCount,
            delegate         = delegateLabel,
            status           = "NOT_AVAILABLE:${reason.take(80)}",
            roundNumber      = round,
            inferenceCount   = 0,
            meanLatencyMs    = 0.0,
            stdLatencyMs     = 0.0,
            timestampStartMs = System.currentTimeMillis(),
            timestampEndMs   = System.currentTimeMillis()
        )

        fun fromCsvRow(row: String): CrossoverRecord? = runCatching {
            val c = row.split(",")
            CrossoverRecord(
                modelName        = c[0],
                channelWidth     = c[1].toInt(),
                macCount         = c[2].toLong(),
                delegate         = c[3],
                status           = c[4],
                roundNumber      = c[5].toInt(),
                inferenceCount   = c[6].toInt(),
                meanLatencyMs    = c[7].toDouble(),
                stdLatencyMs     = c[8].toDouble(),
                timestampStartMs = c[9].toLong(),
                timestampEndMs   = c[10].toLong()
            )
        }.getOrNull()
    }

    fun toJson(): String = """
{
  "modelName": "$modelName",
  "channelWidth": $channelWidth,
  "macCount": $macCount,
  "delegate": "$delegate",
  "status": "$status",
  "roundNumber": $roundNumber,
  "inferenceCount": $inferenceCount,
  "meanLatencyMs": ${String.format(Locale.US, "%.6f", meanLatencyMs)},
  "stdLatencyMs": ${String.format(Locale.US, "%.6f", stdLatencyMs)},
  "timestampStartMs": $timestampStartMs,
  "timestampEndMs": $timestampEndMs
}""".trimIndent()

    fun toCsvRow(): String = listOf(
        modelName,
        channelWidth,
        macCount,
        delegate,
        status,
        roundNumber,
        inferenceCount,
        String.format(Locale.US, "%.6f", meanLatencyMs),
        String.format(Locale.US, "%.6f", stdLatencyMs),
        timestampStartMs,
        timestampEndMs
    ).joinToString(",")
}
