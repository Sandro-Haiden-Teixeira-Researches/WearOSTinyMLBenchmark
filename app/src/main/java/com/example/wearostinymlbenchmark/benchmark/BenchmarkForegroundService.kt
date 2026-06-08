package com.example.wearostinymlbenchmark.benchmark

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.Log
import androidx.core.app.NotificationCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

/**
 * Foreground Service that owns the entire energy benchmark sweep.
 *
 * WHY A FOREGROUND SERVICE?
 * The benchmark runs for ~35 minutes in production mode.  If the sweep is
 * driven by a coroutine tied to a Composable scope (rememberCoroutineScope),
 * any Activity destruction — triggered by a tilt gesture, WearOS memory
 * pressure, or display timeout — silently cancels that scope and aborts the
 * test.  A Foreground Service:
 *   • persists independently of the Activity lifecycle
 *   • is protected from process death by the system (OS must show a
 *     notification before killing a foreground service)
 *   • holds a PARTIAL_WAKE_LOCK internally via [EnergyBenchmarkSession]
 *
 * COMMUNICATION WITH MainActivity
 * Progress / completion / errors are published as explicit Broadcasts
 * (setPackage = app package name) so they are only delivered within the app.
 * MainActivity registers a receiver via DisposableEffect and updates the UI.
 *
 * LIFECYCLE
 *   startForegroundService(startIntent(ctx)) → onStartCommand → launchBenchmark()
 *       → session.run() completes / throws → broadcasts COMPLETE or ERROR
 *       → stopSelf()
 */
class BenchmarkForegroundService : Service() {

    companion object {
        private const val TAG = "BenchmarkFgService"

        // ── Broadcast actions sent to MainActivity ────────────────────────
        const val ACTION_PROGRESS = "com.example.wearostinymlbenchmark.PROGRESS"
        const val ACTION_COMPLETE = "com.example.wearostinymlbenchmark.COMPLETE"
        const val ACTION_ERROR    = "com.example.wearostinymlbenchmark.ERROR"

        // ── Broadcast extras ──────────────────────────────────────────────
        const val EXTRA_STEP            = "step"
        const val EXTRA_TOTAL           = "total"
        const val EXTRA_DESC            = "desc"
        const val EXTRA_CSV_NAME        = "csv_name"

        // ── Launch settings ───────────────────────────────────────────────
        const val EXTRA_NUM_ROUNDS      = "num_rounds"
        const val EXTRA_SPEAKER_ENABLED = "speaker_enabled"

        /**
         * Session type discriminator.
         * "energy"    → full EnergyBenchmarkSession (default, existing behaviour)
         * "crossover" → CrossoverBenchmarkSession (latency-only GPU/CPU sweep)
         */
        const val EXTRA_SESSION_TYPE    = "session_type"
        const val SESSION_ENERGY        = "energy"
        const val SESSION_CROSSOVER     = "crossover"

        /** Extra attached to ACTION_COMPLETE for crossover sessions. -1 if not found. */
        const val EXTRA_CROSSOVER_MAC   = "crossover_mac"

        private const val FG_NOTIF_ID   = 2001
        private const val FG_CHANNEL_ID = "benchmark_running"

        /**
         * Creates the Intent to start the full energy sweep.
         *
         * @param numRounds      How many consecutive measurement rounds to run per model × delegate.
         * @param speakerEnabled Whether the TTS announcer should speak during the sweep.
         */
        fun startIntent(
            context        : Context,
            numRounds      : Int     = EnergyBenchmarkSession.DEFAULT_NUM_ROUNDS,
            speakerEnabled : Boolean = true
        ): Intent = Intent(context, BenchmarkForegroundService::class.java).apply {
            putExtra(EXTRA_SESSION_TYPE,    SESSION_ENERGY)
            putExtra(EXTRA_NUM_ROUNDS,      numRounds)
            putExtra(EXTRA_SPEAKER_ENABLED, speakerEnabled)
        }

        /**
         * Creates the Intent to start the GPU/CPU latency crossover sweep.
         * Latency-only — no fuel gauge, no baseline, no energy columns.
         */
        fun startCrossoverIntent(context: Context): Intent =
            Intent(context, BenchmarkForegroundService::class.java).apply {
                putExtra(EXTRA_SESSION_TYPE, SESSION_CROSSOVER)
            }
    }

    // SupervisorJob so a crash in the benchmark doesn't silently kill the scope.
    private val serviceScope = CoroutineScope(Dispatchers.IO + SupervisorJob())

    // ── Service lifecycle ─────────────────────────────────────────────────

    override fun onCreate() {
        super.onCreate()
        createRunningChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        Log.i(TAG, "onStartCommand — promoting to foreground")

        val sessionType    = intent?.getStringExtra(EXTRA_SESSION_TYPE) ?: SESSION_ENERGY
        val numRounds      = intent?.getIntExtra(EXTRA_NUM_ROUNDS, EnergyBenchmarkSession.DEFAULT_NUM_ROUNDS)
            ?: EnergyBenchmarkSession.DEFAULT_NUM_ROUNDS
        val speakerEnabled = intent?.getBooleanExtra(EXTRA_SPEAKER_ENABLED, true) ?: true

        Log.i(TAG, "Settings: sessionType=$sessionType  numRounds=$numRounds  speakerEnabled=$speakerEnabled")

        val notification = buildProgressNotification("Iniciando…", 0, 0)
        // API 34 requires the foreground service type to be declared here AND in the manifest.
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            startForeground(
                FG_NOTIF_ID, notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_HEALTH
            )
        } else {
            startForeground(FG_NOTIF_ID, notification)
        }

        vibrateStart()       // 2 pulsos curtos — "a medir agora"
        when (sessionType) {
            SESSION_CROSSOVER -> launchCrossover()
            else              -> launchBenchmark(numRounds, speakerEnabled)
        }
        return START_NOT_STICKY  // do not restart if killed; user must press Iniciar again
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        serviceScope.cancel()
        super.onDestroy()
        Log.i(TAG, "Service destroyed")
    }

    // ── Benchmark coroutine ───────────────────────────────────────────────

    private fun launchBenchmark(numRounds: Int, speakerEnabled: Boolean) {
        serviceScope.launch {
            // Create TTS announcer only when the speaker is enabled. Null means silent.
            val announcer = if (speakerEnabled) SpeechAnnouncer(this@BenchmarkForegroundService)
                            else null

            val session = EnergyBenchmarkSession(
                context       = this@BenchmarkForegroundService,
                numRounds     = numRounds
            )

            session.announcer  = announcer
            session.onProgress = { step, total, desc ->
                updateProgressNotification(desc, step, total)
                broadcast(ACTION_PROGRESS) {
                    putExtra(EXTRA_STEP,  step)
                    putExtra(EXTRA_TOTAL, total)
                    putExtra(EXTRA_DESC,  desc)
                }
            }

            try {
                val csvFile = session.run()
                Log.i(TAG, "Benchmark complete — ${csvFile.name}")
                broadcast(ACTION_COMPLETE) { putExtra(EXTRA_CSV_NAME, csvFile.name) }
            } catch (e: Exception) {
                Log.e(TAG, "Benchmark failed", e)
                broadcast(ACTION_ERROR) {
                    putExtra(EXTRA_DESC, e.message ?: "Erro desconhecido")
                }
            } finally {
                announcer?.shutdown()
                stopSelf()
            }
        }
    }

    // ── Crossover session coroutine ───────────────────────────────────────

    private fun launchCrossover() {
        serviceScope.launch {
            val session = CrossoverBenchmarkSession(
                context       = this@BenchmarkForegroundService,
                serverBaseUrl = ModelLoader.SERVER_BASE_URL
            )

            session.onProgress = { step, total, desc ->
                updateProgressNotification(desc, step, total)
                broadcast(ACTION_PROGRESS) {
                    putExtra(EXTRA_STEP,  step)
                    putExtra(EXTRA_TOTAL, total)
                    putExtra(EXTRA_DESC,  desc)
                }
            }

            try {
                val (csvFile, crossoverMac) = session.run()
                Log.i(TAG, "Crossover complete — ${csvFile.name}  crossoverMac=$crossoverMac")
                broadcast(ACTION_COMPLETE) {
                    putExtra(EXTRA_CSV_NAME,     csvFile.name)
                    putExtra(EXTRA_CROSSOVER_MAC, crossoverMac)
                }
            } catch (e: Exception) {
                Log.e(TAG, "Crossover failed", e)
                broadcast(ACTION_ERROR) {
                    putExtra(EXTRA_DESC, e.message ?: "Erro desconhecido no crossover")
                }
            } finally {
                stopSelf()
            }
        }
    }

    // ── Helpers ───────────────────────────────────────────────────────────

    /** Sends an explicit in-app broadcast. [block] fills the Intent extras. */
    private fun broadcast(action: String, block: Intent.() -> Unit = {}) {
        sendBroadcast(Intent(action).apply {
            setPackage(packageName)   // explicit → RECEIVER_NOT_EXPORTED safe
            block()
        })
    }

    // ── Foreground notification ───────────────────────────────────────────

    private fun createRunningChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                FG_CHANNEL_ID,
                "Benchmark em andamento",
                NotificationManager.IMPORTANCE_LOW   // low = no sound, no heads-up
            ).apply {
                description = "Progresso do energy benchmark em segundo plano"
                setShowBadge(false)
                enableVibration(false)
                enableLights(false)
            }
            (getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager)
                .createNotificationChannel(channel)
        }
    }

    private fun buildProgressNotification(desc: String, step: Int, total: Int): Notification =
        NotificationCompat.Builder(this, FG_CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_media_play)
            .setContentTitle("⚡ Benchmark em andamento")
            .setContentText(desc)
            .setProgress(
                total.coerceAtLeast(1),
                step.coerceAtLeast(0),
                total == 0   // indeterminate while total is unknown
            )
            .setOngoing(true)
            .setSilent(true)
            .setCategory(NotificationCompat.CATEGORY_PROGRESS)
            .build()

    private fun updateProgressNotification(desc: String, step: Int, total: Int) {
        (getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager)
            .notify(FG_NOTIF_ID, buildProgressNotification(desc, step, total))
    }

    // ── Vibration ─────────────────────────────────────────────────────────

    private fun vibrateStart() {
        val vibrator: Vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            (getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager)
                .defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
        }
        val pattern = longArrayOf(0, 150, 100, 150)   // 2 × 150 ms
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            vibrator.vibrate(VibrationEffect.createWaveform(pattern, -1))
        } else {
            @Suppress("DEPRECATION")
            vibrator.vibrate(pattern, -1)
        }
    }
}
