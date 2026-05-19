package com.example.wearostinymlbenchmark.benchmark

/**
 * Four hardware execution targets on the Samsung Galaxy Watch Ultra
 * (Exynos W1000, 3nm GAA — penta-core: 1× Cortex-A78 + 4× Cortex-A55).
 *
 * Methodology reference:
 *   AIEnergy framework — DOI: 10.52953/VWLS9762
 *
 * Architectural reference:
 *   Lee et al. (2025) "Towards On-device Foundation Models for Wearable Signals"
 *   justifies MobileNet-style models as efficiency baselines on constrained SoCs;
 *   the multi-delegate sweep here extends that analysis to the W1000 specifically.
 */
enum class HardwareDelegate(
    /** Human-readable label written to CSV / MQTT. */
    val label: String,
    /** Number of TFLite interpreter threads for this target. */
    val numThreads: Int,
    /** Android thread priority constant (android.os.Process.*). */
    val threadPriority: Int
) {
    /**
     * All four Cortex-A55 efficiency cores.
     * android.os.Process.THREAD_PRIORITY_BACKGROUND = 10  (nice +10)
     * → Linux scheduler prefers little cores for low-priority threads.
     */
    CPU_EFFICIENCY(
        label        = "CPU-A55",
        numThreads   = 4,
        threadPriority = android.os.Process.THREAD_PRIORITY_BACKGROUND
    ),

    /**
     * Single Cortex-A78 performance core.
     * android.os.Process.THREAD_PRIORITY_URGENT_AUDIO = -16  (nice -16, real-time-like)
     * → Scheduler strongly prefers the big core for single high-priority threads.
     * Note: true CPU-set pinning requires NDK sched_setaffinity; this is best-effort.
     */
    CPU_PERFORMANCE(
        label        = "CPU-A78",
        numThreads   = 1,
        threadPriority = android.os.Process.THREAD_PRIORITY_URGENT_AUDIO
    ),

    /**
     * Mali-G68 MP2 GPU via TFLite GpuDelegate (OpenCL / OpenGL ES 3.1 backend).
     * Falls back to NOT_AVAILABLE if the GPU delegate fails to initialise on WearOS.
     */
    GPU(
        label        = "GPU-Mali",
        numThreads   = 1,
        threadPriority = android.os.Process.THREAD_PRIORITY_DEFAULT
    ),

    /**
     * Android Neural Networks API — routes to Samsung NPU on Exynos W1000 if
     * the OEM NNAPI driver is present; otherwise falls back to CPU within NNAPI.
     */
    NNAPI(
        label        = "NNAPI-NPU",
        numThreads   = 1,
        threadPriority = android.os.Process.THREAD_PRIORITY_DEFAULT
    )
}
