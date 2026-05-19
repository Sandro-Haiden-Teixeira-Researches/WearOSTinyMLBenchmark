package com.example.wearostinymlbenchmark.benchmark

import android.os.Process
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer

/**
 * Factory that creates a TFLite Interpreter configured for a specific [HardwareDelegate]
 * and applies the corresponding thread-priority hint to the calling thread.
 *
 * Hardware context — Exynos W1000 (3nm GAA):
 *   Core topology : 1× Cortex-A78 @ 1.4 GHz (performance) + 4× Cortex-A55 @ 1.0 GHz (efficiency)
 *   GPU           : Mali-G68 MP2
 *   NPU           : Samsung dedicated neural processing unit (NNAPI HAL)
 *
 * Thread affinity strategy (Java-layer, no root required):
 *   CPU_EFFICIENCY  → numThreads=4, priority BACKGROUND  (+10 nice)
 *                     Linux CFS places low-priority work on little cores.
 *   CPU_PERFORMANCE → numThreads=1, priority URGENT_AUDIO (−16 nice / RT-like)
 *                     Scheduler strongly prefers the single big core for
 *                     high-priority single-threaded workloads.
 *
 * GPU delegate:
 *   Uses org.tensorflow.lite.gpu.GpuDelegate (from litert-gpu:1.0.1) with direct
 *   import. GpuDelegateFactory.Options enables serialization (reduces init latency
 *   on repeated runs) and forces FP32 precision to match CPU results.
 *
 * NNAPI delegate:
 *   Loaded via reflection to avoid hard link against a class that may not exist on
 *   WearOS firmware. On Exynos W1000 the Samsung NPU is exposed via NNAPI HAL if
 *   the vendor driver supports it. Falls back to NOT_AVAILABLE if unsupported.
 *
 * Reference: Lee et al. (2025) "Towards On-device Foundation Models for Wearable Signals"
 */
object DelegateRunner {

    private const val TAG = "DelegateRunner"

    /**
     * Result of attempting to create an interpreter for a given delegate.
     * [interpreter] is null when [available] == false.
     */
    data class RunnerResult(
        val interpreter : Interpreter?,
        val delegateRef : AutoCloseable?,   // GPU / NNAPI delegate handle to close later
        val available   : Boolean,
        val errorMsg    : String = ""
    )

    /**
     * Loads [modelFile] bytes into a direct ByteBuffer and creates an Interpreter
     * configured for [delegate]. Also calls [applyThreadAffinity] on the calling thread.
     *
     * Always call [RunnerResult.delegateRef.close()] and [RunnerResult.interpreter.close()]
     * when done to release GPU / NNAPI resources.
     */
    fun create(modelFile: File, delegate: HardwareDelegate): RunnerResult {
        applyThreadAffinity(delegate)

        val bytes = runCatching { modelFile.readBytes() }.getOrElse {
            return RunnerResult(null, null, false, "Cannot read model file: ${it.message}")
        }
        val buf = ByteBuffer.allocateDirect(bytes.size).put(bytes).also { it.rewind() }

        return when (delegate) {

            HardwareDelegate.CPU_EFFICIENCY -> {
                val opts = Interpreter.Options().apply { numThreads = delegate.numThreads }
                val interp = runCatching { Interpreter(buf, opts) }.getOrElse {
                    return RunnerResult(null, null, false, it.message ?: "CPU_EFF init failed")
                }
                Log.d(TAG, "[${delegate.label}] Interpreter ready — threads=${delegate.numThreads}")
                RunnerResult(interp, null, true)
            }

            HardwareDelegate.CPU_PERFORMANCE -> {
                val opts = Interpreter.Options().apply { numThreads = delegate.numThreads }
                val interp = runCatching { Interpreter(buf, opts) }.getOrElse {
                    return RunnerResult(null, null, false, it.message ?: "CPU_PERF init failed")
                }
                Log.d(TAG, "[${delegate.label}] Interpreter ready — single thread, high priority")
                RunnerResult(interp, null, true)
            }

            HardwareDelegate.GPU -> {
                // Loaded via reflection — avoids hard link against GpuDelegate which may
                // not be present on all WearOS builds. Tries LiteRT 1.0.1 package first,
                // then legacy TFLite package as fallback.
                runCatching {
                    val gpuClass = runCatching {
                        Class.forName("com.google.ai.edge.litert.gpu.GpuDelegate")
                    }.getOrElse {
                        Class.forName("org.tensorflow.lite.gpu.GpuDelegate")
                    }
                    Log.d(TAG, "[${delegate.label}] GpuDelegate class: ${gpuClass.name}")

                    // Try Options constructor first (FP32 precision), fall back to no-arg
                    val gpuDelegate = runCatching {
                        val optClass = runCatching {
                            Class.forName("${gpuClass.name}\$Options")
                        }.getOrElse {
                            Class.forName("${gpuClass.name.substringBeforeLast('.')}.GpuDelegate\$Options")
                        }
                        val optInstance = optClass.getDeclaredConstructor().newInstance()
                        runCatching {
                            optClass.getMethod("setPrecisionLossAllowed", Boolean::class.java)
                                .invoke(optInstance, false)
                        }
                        gpuClass.getDeclaredConstructor(optClass).newInstance(optInstance)
                    }.getOrElse {
                        gpuClass.getDeclaredConstructor().newInstance()
                    }

                    val opts = Interpreter.Options().apply {
                        numThreads = delegate.numThreads
                        @Suppress("UNCHECKED_CAST")
                        addDelegate(gpuDelegate as org.tensorflow.lite.Delegate)
                    }
                    val interp = Interpreter(buf, opts)
                    Log.i(TAG, "[${delegate.label}] GPU Interpreter ready — Mali-G68 MP2")
                    RunnerResult(interp, gpuDelegate as AutoCloseable, true)
                }.getOrElse { e ->
                    // Unwrap InvocationTargetException to get the real native cause
                    val root = (e as? java.lang.reflect.InvocationTargetException)?.cause ?: e
                    Log.w(TAG, "[${delegate.label}] NOT_AVAILABLE — root cause: ${root.javaClass.name}: ${root.message}", root)
                    RunnerResult(null, null, false, "GPU: ${root.javaClass.simpleName}: ${root.message}")
                }
            }

            HardwareDelegate.NNAPI -> {
                // NNAPI delegate: loaded via reflection so the app compiles even if
                // the class is stripped/absent. On Exynos W1000 the Samsung NPU is
                // exposed through NNAPI HAL when the vendor driver is present.
                runCatching {
                    val nnClass = runCatching {
                        Class.forName("org.tensorflow.lite.nnapi.NnApiDelegate")
                    }.getOrElse {
                        Class.forName("com.google.ai.edge.litert.nnapi.NnApiDelegate")
                    }
                    Log.d(TAG, "[${delegate.label}] NnApiDelegate class: ${nnClass.name}")

                    val optionsClass = runCatching {
                        Class.forName("${nnClass.name}\$Options")
                    }.getOrNull()

                    val nnDelegate = if (optionsClass != null) {
                        val optInstance = optionsClass.getDeclaredConstructor().newInstance()
                        runCatching {
                            optionsClass.getMethod("setAllowFp16", Boolean::class.java)
                                .invoke(optInstance, true)   // allow FP16 on NPU
                        }
                        nnClass.getDeclaredConstructor(optionsClass).newInstance(optInstance)
                    } else {
                        nnClass.getDeclaredConstructor().newInstance()
                    }

                    val opts = Interpreter.Options().apply {
                        numThreads = delegate.numThreads
                        @Suppress("UNCHECKED_CAST")
                        addDelegate(nnDelegate as org.tensorflow.lite.Delegate)
                    }
                    val interp = Interpreter(buf, opts)
                    Log.i(TAG, "[${delegate.label}] NNAPI Interpreter ready — NPU/DSP route")
                    RunnerResult(interp, nnDelegate as AutoCloseable, true)
                }.getOrElse { e ->
                    val root = (e as? java.lang.reflect.InvocationTargetException)?.cause ?: e
                    val reason = when {
                        root.message?.contains("dynamic-sized tensor") == true ->
                            "NNAPI: model has dynamic tensors (LSTM/WHILE op — NNAPI unsupported)"
                        root.message?.contains("Error applying delegate") == true ->
                            "NNAPI: delegate rejected by HAL — ops may be unsupported on this SoC"
                        else -> "NNAPI: ${root.javaClass.simpleName}: ${root.message}"
                    }
                    Log.w(TAG, "[${delegate.label}] NOT_AVAILABLE — $reason", root)
                    RunnerResult(null, null, false, reason)
                }
            }
        }
    }

    /**
     * Sets the calling thread's scheduling priority to hint the OS toward the
     * appropriate physical cores for this delegate.
     */
    fun applyThreadAffinity(delegate: HardwareDelegate) {
        Process.setThreadPriority(delegate.threadPriority)
        Log.v(TAG, "[${delegate.label}] Thread priority set to ${delegate.threadPriority}")
    }
}
