package com.example.wearostinymlbenchmark.benchmark

import android.content.Context
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.suspendCancellableCoroutine
import java.util.Locale
import java.util.UUID
import kotlin.coroutines.resume

/**
 * Thin wrapper around [TextToSpeech] that exposes a suspend [speak] function.
 *
 * Initialization is async; the first [speak] call automatically waits for the
 * engine to become ready (usually < 300 ms). All speech uses [Locale.US] so
 * abbreviations like "LSTM" and "NPU" are pronounced correctly regardless of
 * the device locale.
 *
 * Usage:
 * ```
 * val tts = SpeechAnnouncer(context)
 * tts.speak("Testing dense neural network on CPU.")   // suspends until done
 * tts.shutdown()
 * ```
 */
class SpeechAnnouncer(context: Context) {

    companion object {
        private const val TAG = "SpeechAnnouncer"

        // ── TTS-friendly label helpers ─────────────────────────────────────

        /** Converts a raw model name to a natural spoken phrase. */
        fun modelToSpeech(name: String): String = when (name) {
            "dense_nn"      -> "dense neural network"
            "mobilenet_1d"  -> "MobileNet 1D"
            "lstm"          -> "L S T M"
            "tcn"           -> "temporal convolutional network"
            else            -> name.replace("_", " ")
        }

        /** Converts a [HardwareDelegate] to a short spoken label. */
        fun delegateToSpeech(delegate: HardwareDelegate): String = when (delegate) {
            HardwareDelegate.CPU_EFFICIENCY -> "CPU efficiency cores"
            HardwareDelegate.CPU_PERFORMANCE -> "CPU performance core"
            HardwareDelegate.GPU            -> "GPU"
            HardwareDelegate.NNAPI          -> "NPU"
        }
    }

    private val readyDeferred = CompletableDeferred<Boolean>()
    private var engine: TextToSpeech? = null

    init {
        engine = TextToSpeech(context) { status ->
            if (status == TextToSpeech.SUCCESS) {
                engine?.language = Locale.US
                engine?.setSpeechRate(1.05f)   // slightly faster — less dead air
                Log.d(TAG, "TTS engine ready")
                readyDeferred.complete(true)
            } else {
                Log.e(TAG, "TTS init failed (status=$status)")
                readyDeferred.complete(false)
            }
        }
    }

    /**
     * Speaks [text] and suspends until the utterance finishes (or errors).
     * Returns immediately if TTS failed to initialize.
     */
    suspend fun speak(text: String) {
        val ready = readyDeferred.await()
        if (!ready) {
            Log.w(TAG, "TTS not available — skipping: $text")
            return
        }
        val tts = engine ?: return

        suspendCancellableCoroutine { cont ->
            val id = UUID.randomUUID().toString()
            tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String?) {}

                override fun onDone(utteranceId: String?) {
                    if (utteranceId == id && cont.isActive) cont.resume(Unit)
                }

                @Deprecated("Deprecated in API 21")
                override fun onError(utteranceId: String?) {
                    Log.w(TAG, "TTS onError utteranceId=$utteranceId")
                    if (utteranceId == id && cont.isActive) cont.resume(Unit)
                }

                override fun onError(utteranceId: String?, errorCode: Int) {
                    Log.w(TAG, "TTS onError utteranceId=$utteranceId code=$errorCode")
                    if (utteranceId == id && cont.isActive) cont.resume(Unit)
                }
            })
            tts.speak(text, TextToSpeech.QUEUE_FLUSH, Bundle(), id)
            cont.invokeOnCancellation { tts.stop() }
        }
    }

    /** Releases TTS engine resources. Call when the benchmark session is done. */
    fun shutdown() {
        engine?.stop()
        engine?.shutdown()
        engine = null
        Log.d(TAG, "TTS engine shut down")
    }
}
