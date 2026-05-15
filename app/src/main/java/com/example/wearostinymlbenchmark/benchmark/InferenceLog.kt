package com.example.wearostinymlbenchmark.benchmark

/**
 * Single inference record captured during a benchmark session.
 *
 * @param timestamp          Unix epoch milliseconds of the inference
 * @param modelName          Name of the active model (e.g. "dense_nn")
 * @param preprocessMode     "FFT_FEATURES" or "RAW_SEQUENCE"
 * @param batteryLevel       Battery percentage 0–100 at inference time
 * @param chargeMicroAh      Remaining charge in µAh (BATTERY_PROPERTY_CHARGE_COUNTER)
 * @param currentMicroA      Instantaneous current in µA (BATTERY_PROPERTY_CURRENT_NOW)
 * @param inferenceResult    Predicted class label ("jump" or "no_jump")
 * @param inferenceConfidence Softmax probability of the predicted class [0, 1]
 * @param inferenceTimeMs    Wall-clock duration of interpreter.run() in milliseconds
 * @param memoryUsedKb       Debug.MemoryInfo.totalPrivateDirty in KB at inference time
 * @param heartRateBpm       Heart rate in bpm; -1 if unavailable
 */
data class InferenceLog(
    val timestamp: Long,
    val modelName: String,
    val preprocessMode: String,
    val batteryLevel: Int,
    val chargeMicroAh: Int,
    val currentMicroA: Int,
    val inferenceResult: String,
    val inferenceConfidence: Float,
    val inferenceTimeMs: Long,
    val memoryUsedKb: Int,
    val heartRateBpm: Int
)
