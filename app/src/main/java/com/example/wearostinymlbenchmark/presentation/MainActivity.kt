package com.example.wearostinymlbenchmark.presentation

import android.Manifest
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import androidx.core.content.ContextCompat
import androidx.core.splashscreen.SplashScreen.Companion.installSplashScreen
import androidx.wear.compose.material.Button
import androidx.wear.compose.material.CircularProgressIndicator
import androidx.wear.compose.material.MaterialTheme
import androidx.wear.compose.material.Text
import androidx.wear.tooling.preview.devices.WearDevices
import com.example.wearostinymlbenchmark.benchmark.BenchmarkForegroundService
import com.example.wearostinymlbenchmark.benchmark.CrossoverBenchmarkSession
import com.example.wearostinymlbenchmark.benchmark.CrossoverRecord
import com.example.wearostinymlbenchmark.benchmark.BenchmarkManager
import com.example.wearostinymlbenchmark.benchmark.EnergyBenchmarkSession
import com.example.wearostinymlbenchmark.benchmark.EnergyRecord
import com.example.wearostinymlbenchmark.benchmark.HeartRateMonitor
import com.example.wearostinymlbenchmark.benchmark.ModelConfig
import com.example.wearostinymlbenchmark.benchmark.ModelLoader
import com.example.wearostinymlbenchmark.benchmark.MqttPublisher
import com.example.wearostinymlbenchmark.presentation.theme.WearOSTinyMLBenchmarkTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale
import kotlin.coroutines.resume

// ── Constants ────────────────────────────────────────────────────────────────

private const val NOTIF_CHANNEL_ID = "benchmark_complete"
private const val NOTIF_ID         = 1001

/** Ordered list of models that the energy sweep will benchmark. */
private val BENCHMARK_MODELS = listOf(
    ModelConfig("dense_nn",     "FFT_FEATURES"),
    ModelConfig("mobilenet_1d", "FFT_FEATURES"),
    ModelConfig("lstm",         "RAW_SEQUENCE"),
    ModelConfig("tcn",          "RAW_SEQUENCE")
)

private const val MIN_ROUNDS = 1
private const val MAX_ROUNDS = 20

// ── Activity ─────────────────────────────────────────────────────────────────

class MainActivity : ComponentActivity() {

    private lateinit var benchmarkManager: BenchmarkManager
    private lateinit var heartRateMonitor: HeartRateMonitor

    override fun onCreate(savedInstanceState: Bundle?) {
        installSplashScreen()
        super.onCreate(savedInstanceState)
        setTheme(android.R.style.Theme_DeviceDefault)

        // Keep screen on while models are being verified / downloaded at startup.
        // Cleared later when the user presses "Iniciar".
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        // Create notification channel (no-op if already created)
        createBenchmarkNotificationChannel()

        // Request POST_NOTIFICATIONS at runtime (Android 13 / API 33+)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 0)
        }

        heartRateMonitor = HeartRateMonitor(this)
        benchmarkManager = BenchmarkManager(
            context          = this,
            serverBaseUrl    = ModelLoader.SERVER_BASE_URL,
            heartRateMonitor = heartRateMonitor
        )

        setContent {
            BenchmarkApp(context = this, benchmarkManager = benchmarkManager)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        benchmarkManager.stop()
    }

    private fun createBenchmarkNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                NOTIF_CHANNEL_ID,
                "Benchmark",
                NotificationManager.IMPORTANCE_HIGH
            ).apply {
                description = "Notifica quando o energy benchmark termina"
                enableVibration(false) // vibração controlada manualmente — evita dupla buzina
            }
            (getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager)
                .createNotificationChannel(channel)
        }
    }
}

// ── App states ───────────────────────────────────────────────────────────────

private enum class AppState {
    DOWNLOADING_ALL,    // verificando cache / baixando os 4 modelos ao iniciar
    READY,              // modelos prontos — aguardando toque em "Iniciar"
    WAITING_SCREEN_OFF, // aguardando a tela apagar antes de medir
    ENERGY_RUNNING,     // sweep a correr (tela apagada, PARTIAL_WAKE_LOCK ativo)
    COMPLETE,           // sweep concluído — pode enviar via MQTT
    SENDING_MQTT,       // a transmitir sweep_summary para o broker
    CROSSOVER_RUNNING,  // crossover GPU/CPU a correr (latência apenas, ~3-5 min)
    CROSSOVER_COMPLETE, // crossover concluído — mostra MAC de crossover
    ERROR               // falha no download — botão retry
}

// ── Composable ───────────────────────────────────────────────────────────────

@Composable
fun BenchmarkApp(
    context         : Context,
    benchmarkManager: BenchmarkManager
) {
    val scope       = rememberCoroutineScope()
    val modelLoader = remember { ModelLoader(context) }

    var appState        by remember { mutableStateOf(AppState.DOWNLOADING_ALL) }
    var statusText      by remember { mutableStateOf("") }
    var downloadStep    by remember { mutableStateOf(0) }   // quantos modelos já prontos (0..4)
    var downloadLabel   by remember { mutableStateOf("") }  // nome atual sendo verificado/baixado
    var energyStep      by remember { mutableStateOf("") }
    var energyProgress  by remember { mutableStateOf(0f) }
    var retryCount      by remember { mutableStateOf(0) }   // incrementado para re-disparar LaunchedEffect
    var crossoverMacResult by remember { mutableStateOf(-1L) } // -1 = não encontrado no intervalo

    // ── User-configurable launch settings ────────────────────────────────
    var numRounds      by remember { mutableStateOf(EnergyBenchmarkSession.DEFAULT_NUM_ROUNDS) }
    var speakerEnabled by remember { mutableStateOf(true) }

    // ── Receiver para broadcasts do BenchmarkForegroundService ───────────
    // O serviço publica progresso / conclusão / erro via Intents explícitos
    // (setPackage = packageName). Este efeito regista o receiver enquanto a
    // composição estiver ativa e desregista-o automaticamente ao sair.
    DisposableEffect(Unit) {
        val receiver = object : BroadcastReceiver() {
            override fun onReceive(ctx: Context, intent: Intent) {
                when (intent.action) {
                    BenchmarkForegroundService.ACTION_PROGRESS -> {
                        val step  = intent.getIntExtra(BenchmarkForegroundService.EXTRA_STEP, -1)
                        val total = intent.getIntExtra(BenchmarkForegroundService.EXTRA_TOTAL, 0)
                        energyStep = intent.getStringExtra(BenchmarkForegroundService.EXTRA_DESC) ?: ""
                        if (step >= 0 && total > 0) energyProgress = step.toFloat() / total
                    }
                    BenchmarkForegroundService.ACTION_COMPLETE -> {
                        val csvName      = intent.getStringExtra(
                            BenchmarkForegroundService.EXTRA_CSV_NAME) ?: ""
                        val crossoverMac = intent.getLongExtra(
                            BenchmarkForegroundService.EXTRA_CROSSOVER_MAC, -1L)
                        notifySweepComplete(context, csvName)

                        if (crossoverMac != -1L || csvName.startsWith("crossover_")) {
                            // Crossover session completed
                            crossoverMacResult = crossoverMac
                            statusText = if (crossoverMac > 0) {
                                "Crossover: ~${formatMac(crossoverMac)}\n$csvName"
                            } else {
                                "Crossover: fora do intervalo\n$csvName"
                            }
                            appState = AppState.CROSSOVER_COMPLETE
                        } else {
                            // Energy session completed
                            statusText = "Concluído →\n$csvName"
                            appState   = AppState.COMPLETE
                        }
                    }
                    BenchmarkForegroundService.ACTION_ERROR -> {
                        statusText = intent.getStringExtra(
                            BenchmarkForegroundService.EXTRA_DESC) ?: "Erro desconhecido"
                        appState = AppState.ERROR
                    }
                }
            }
        }
        val filter = IntentFilter().apply {
            addAction(BenchmarkForegroundService.ACTION_PROGRESS)
            addAction(BenchmarkForegroundService.ACTION_COMPLETE)
            addAction(BenchmarkForegroundService.ACTION_ERROR)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            context.registerReceiver(receiver, filter, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("UnspecifiedRegisterReceiverFlag")
            context.registerReceiver(receiver, filter)
        }
        onDispose { runCatching { context.unregisterReceiver(receiver) } }
    }

    // ── Download inicial (re-executa em retry) ────────────────────────────
    LaunchedEffect(retryCount) {
        appState      = AppState.DOWNLOADING_ALL
        downloadStep  = 0
        downloadLabel = ""

        BENCHMARK_MODELS.forEachIndexed { idx, model ->
            val file = File(context.filesDir, "${model.modelName}.tflite")

            if (file.exists() && file.length() > 1024L) {
                // Já em cache — verifica instantaneamente
                downloadLabel = "✓ ${model.modelName}"
            } else {
                // Precisa de descarregar
                downloadLabel = "↓ ${model.modelName}…"
                val ok = withContext(Dispatchers.IO) {
                    modelLoader.downloadModelToFile(
                        model.modelName, model.preprocessMode, file
                    )
                }
                if (!ok) {
                    statusText = "Falha ao baixar ${model.modelName}.\nVerifique o servidor."
                    appState   = AppState.ERROR
                    return@LaunchedEffect
                }
            }
            downloadStep = idx + 1
        }

        // FLAG_KEEP_SCREEN_ON mantido — utilizador precisa ver o ecrã para tocar "Iniciar"
        appState = AppState.READY
    }

    // ── UI ────────────────────────────────────────────────────────────────
    WearOSTinyMLBenchmarkTheme {
        Box(
            modifier         = Modifier.fillMaxSize().background(MaterialTheme.colors.background),
            contentAlignment = Alignment.Center
        ) {
            when (appState) {

                // ── Verificando / baixando modelos ────────────────────────
                AppState.DOWNLOADING_ALL -> {
                    Column(
                        modifier            = Modifier.fillMaxWidth().padding(horizontal = 16.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        CircularProgressIndicator(
                            progress    = downloadStep.toFloat() / BENCHMARK_MODELS.size,
                            strokeWidth = 4.dp
                        )
                        Text(
                            text      = downloadLabel.ifEmpty { "Verificando modelos…" },
                            fontSize  = 11.sp,
                            textAlign = TextAlign.Center,
                            modifier  = Modifier.fillMaxWidth()
                        )
                        Text(
                            text      = "${downloadStep} / ${BENCHMARK_MODELS.size}",
                            fontSize  = 9.sp,
                            color     = Color.Gray,
                            textAlign = TextAlign.Center,
                            modifier  = Modifier.fillMaxWidth()
                        )
                    }
                }

                // ── Modelos prontos — aguarda início ──────────────────────
                AppState.READY -> {
                    val hasPreviousResult = remember {
                        context.filesDir
                            .listFiles { f -> f.name.startsWith("energy_benchmark_") && f.name.endsWith(".csv") }
                            ?.isNotEmpty() == true
                    }

                    Column(
                        modifier            = Modifier
                            .fillMaxWidth()
                            .verticalScroll(rememberScrollState())
                            .padding(horizontal = 12.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Text(
                            text      = "✓ Modelos prontos",
                            fontSize  = 13.sp,
                            textAlign = TextAlign.Center,
                            modifier  = Modifier.fillMaxWidth()
                        )

                        // ── Speaker toggle ────────────────────────────────
                        Button(
                            onClick  = { speakerEnabled = !speakerEnabled },
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text(
                                text     = if (speakerEnabled) "🔊 Speaker ON" else "🔇 Speaker OFF",
                                fontSize = 10.sp
                            )
                        }

                        // ── Rounds stepper ────────────────────────────────
                        Row(
                            verticalAlignment    = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.Center,
                            modifier             = Modifier.fillMaxWidth()
                        ) {
                            Button(
                                onClick  = { if (numRounds > MIN_ROUNDS) numRounds-- },
                                modifier = Modifier.width(40.dp)
                            ) { Text("−", fontSize = 14.sp) }

                            Text(
                                text      = "$numRounds rounds",
                                fontSize  = 11.sp,
                                textAlign = TextAlign.Center,
                                modifier  = Modifier.padding(horizontal = 8.dp)
                            )

                            Button(
                                onClick  = { if (numRounds < MAX_ROUNDS) numRounds++ },
                                modifier = Modifier.width(40.dp)
                            ) { Text("+", fontSize = 14.sp) }
                        }

                        Text(
                            text      = "Tela desliga ao iniciar.\nVibra ao terminar.",
                            fontSize  = 9.sp,
                            color     = Color.Gray,
                            textAlign = TextAlign.Center,
                            modifier  = Modifier.fillMaxWidth()
                        )

                        // ── Energy sweep button ───────────────────────────
                        Button(onClick = {
                            // Remove keep-screen-on → o sistema apaga a tela pelo timeout
                            (context as? ComponentActivity)?.window
                                ?.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

                            appState = AppState.WAITING_SCREEN_OFF

                            scope.launch {
                                // Aguarda ACTION_SCREEN_OFF antes de iniciar para que a
                                // tela esteja apagada durante as medições de energia.
                                awaitScreenOff(context)

                                energyStep     = "Iniciando…"
                                energyProgress = 0f
                                appState       = AppState.ENERGY_RUNNING

                                context.startForegroundService(
                                    BenchmarkForegroundService.startIntent(
                                        context        = context,
                                        numRounds      = numRounds,
                                        speakerEnabled = speakerEnabled
                                    )
                                )
                            }
                        }) { Text("▶ Iniciar") }

                        // ── Crossover GPU/CPU button ──────────────────────
                        // Latency-only sweep (~3-5 min). Screen does NOT need
                        // to be off — latency is robust to display state.
                        Button(onClick = {
                            energyStep     = "Iniciando crossover…"
                            energyProgress = 0f
                            appState       = AppState.CROSSOVER_RUNNING
                            context.startForegroundService(
                                BenchmarkForegroundService.startCrossoverIntent(context)
                            )
                        }) { Text("⚖ Crossover GPU/CPU") }

                        if (hasPreviousResult) {
                            Button(onClick = {
                                appState   = AppState.SENDING_MQTT
                                statusText = "Conectando…"
                                scope.launch {
                                    val result = withContext(Dispatchers.IO) {
                                        sendLastResultViaMqtt(context)
                                    }
                                    statusText = result
                                    appState   = AppState.COMPLETE
                                }
                            }) { Text("📤 Enviar anterior") }
                        }
                    }
                }

                // ── Aguardando tela apagar ────────────────────────────────
                AppState.WAITING_SCREEN_OFF -> {
                    Column(
                        modifier            = Modifier.fillMaxWidth().padding(horizontal = 16.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        CircularProgressIndicator()
                        Text(
                            text      = "Aguardando tela\napagar…",
                            fontSize  = 12.sp,
                            textAlign = TextAlign.Center,
                            modifier  = Modifier.fillMaxWidth()
                        )
                        Text(
                            text      = "Baixe o pulso\nou aguarde o timeout",
                            fontSize  = 9.sp,
                            color     = Color.Gray,
                            textAlign = TextAlign.Center,
                            modifier  = Modifier.fillMaxWidth()
                        )
                    }
                }

                // ── Sweep a correr (tela apagada a maior parte do tempo) ──
                AppState.ENERGY_RUNNING -> {
                    Column(
                        modifier            = Modifier.fillMaxSize().padding(horizontal = 12.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.Center
                    ) {
                        Text(
                            text      = "⚡ A medir…",
                            fontSize  = 12.sp,
                            textAlign = TextAlign.Center,
                            modifier  = Modifier.fillMaxWidth()
                        )
                        CircularProgressIndicator(
                            progress    = energyProgress,
                            modifier    = Modifier.padding(vertical = 4.dp),
                            strokeWidth = 4.dp
                        )
                        Text(
                            text      = "%d%% — %s".format(
                                (energyProgress * 100).toInt(), energyStep
                            ),
                            fontSize  = 9.sp,
                            color     = Color.Gray,
                            textAlign = TextAlign.Center,
                            modifier  = Modifier.fillMaxWidth()
                        )
                    }
                }

                // ── Sweep concluído ───────────────────────────────────────
                AppState.COMPLETE -> {
                    Column(
                        modifier            = Modifier.fillMaxWidth().padding(12.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text(
                            text      = statusText,
                            fontSize  = 10.sp,
                            textAlign = TextAlign.Center,
                            modifier  = Modifier.fillMaxWidth()
                        )
                        Button(onClick = {
                            appState   = AppState.SENDING_MQTT
                            statusText = "Conectando…"
                            scope.launch {
                                val result = withContext(Dispatchers.IO) {
                                    sendLastResultViaMqtt(context)
                                }
                                statusText = result
                                appState   = AppState.COMPLETE
                            }
                        }) { Text("📤 Enviar MQTT") }
                    }
                }

                // ── A enviar para MQTT ────────────────────────────────────
                AppState.SENDING_MQTT -> {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        CircularProgressIndicator()
                        Text(
                            text      = statusText,
                            fontSize  = 10.sp,
                            textAlign = TextAlign.Center,
                            modifier  = Modifier.fillMaxWidth().padding(horizontal = 12.dp)
                        )
                    }
                }

                // ── Crossover a correr ────────────────────────────────────
                AppState.CROSSOVER_RUNNING -> {
                    Column(
                        modifier            = Modifier.fillMaxSize().padding(horizontal = 12.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.Center
                    ) {
                        Text(
                            text      = "⚖ Crossover…",
                            fontSize  = 12.sp,
                            textAlign = TextAlign.Center,
                            modifier  = Modifier.fillMaxWidth()
                        )
                        CircularProgressIndicator(
                            progress    = energyProgress,
                            modifier    = Modifier.padding(vertical = 4.dp),
                            strokeWidth = 4.dp
                        )
                        Text(
                            text      = "%d%% — %s".format(
                                (energyProgress * 100).toInt(), energyStep
                            ),
                            fontSize  = 9.sp,
                            color     = Color.Gray,
                            textAlign = TextAlign.Center,
                            modifier  = Modifier.fillMaxWidth()
                        )
                    }
                }

                // ── Crossover concluído ───────────────────────────────────
                AppState.CROSSOVER_COMPLETE -> {
                    Column(
                        modifier            = Modifier
                            .fillMaxWidth()
                            .verticalScroll(rememberScrollState())
                            .padding(12.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text(
                            text      = statusText,
                            fontSize  = 10.sp,
                            textAlign = TextAlign.Center,
                            modifier  = Modifier.fillMaxWidth()
                        )
                        // MQTT button (same broker as energy sweep)
                        Button(onClick = {
                            appState   = AppState.SENDING_MQTT
                            statusText = "Conectando MQTT…"
                            scope.launch {
                                val result = withContext(Dispatchers.IO) {
                                    sendLastCrossoverViaMqtt(context)
                                }
                                statusText = result
                                appState   = AppState.CROSSOVER_COMPLETE
                            }
                        }) { Text("📡 Enviar MQTT") }

                        // Upload to HTTP server
                        Button(onClick = {
                            appState   = AppState.SENDING_MQTT
                            statusText = "Enviando CSV…"
                            scope.launch {
                                val result = withContext(Dispatchers.IO) {
                                    uploadLastCrossoverCsv(context)
                                }
                                statusText = result
                                appState   = AppState.CROSSOVER_COMPLETE
                            }
                        }) { Text("📤 Enviar servidor") }

                        Button(onClick = {
                            (context as? ComponentActivity)?.window
                                ?.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                            appState = AppState.READY
                        }) { Text("← Voltar") }
                    }
                }

                // ── Erro no download ──────────────────────────────────────
                AppState.ERROR -> {
                    Column(
                        modifier            = Modifier.fillMaxWidth().padding(12.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text(
                            text      = statusText,
                            fontSize  = 10.sp,
                            textAlign = TextAlign.Center,
                            modifier  = Modifier.fillMaxWidth()
                        )
                        Button(onClick = {
                            (context as? ComponentActivity)?.window
                                ?.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                            retryCount++ // re-dispara LaunchedEffect
                        }) { Text("Tentar novamente") }
                    }
                }
            }
        }
    }
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/**
 * Suspende a coroutine até a tela apagar (ACTION_SCREEN_OFF).
 * No WearOS isso acontece quando o utilizador baixa o pulso ou quando
 * o timeout de ecrã expira. O receiver é desregistado automaticamente
 * ao retomar ou ao cancelar a coroutine.
 */
private suspend fun awaitScreenOff(context: Context) =
    suspendCancellableCoroutine { cont ->
        val receiver = object : BroadcastReceiver() {
            override fun onReceive(ctx: Context?, intent: Intent?) {
                if (intent?.action == Intent.ACTION_SCREEN_OFF) {
                    runCatching { context.unregisterReceiver(this) }
                    if (cont.isActive) cont.resume(Unit)
                }
            }
        }
        context.registerReceiver(receiver, IntentFilter(Intent.ACTION_SCREEN_OFF))
        cont.invokeOnCancellation {
            runCatching { context.unregisterReceiver(receiver) }
        }
    }

/**
 * Vibra 3 pulsos e posta uma notificação persistente.
 * A vibração ocorre mesmo se a permissão POST_NOTIFICATIONS não foi concedida.
 */
private fun notifySweepComplete(context: Context, csvName: String) {
    // 1. Vibração — 3 × 400 ms
    val vibrator: Vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        (context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager)
            .defaultVibrator
    } else {
        @Suppress("DEPRECATION")
        context.getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
    }
    val pattern = longArrayOf(0, 400, 200, 400, 200, 400)
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
        vibrator.vibrate(VibrationEffect.createWaveform(pattern, -1))
    } else {
        @Suppress("DEPRECATION")
        vibrator.vibrate(pattern, -1)
    }

    // 2. Notificação — toque abre o app no estado COMPLETE
    val intent = Intent(context, MainActivity::class.java).apply {
        flags = Intent.FLAG_ACTIVITY_SINGLE_TOP
    }
    val pendingIntent = PendingIntent.getActivity(
        context, 0, intent, PendingIntent.FLAG_IMMUTABLE
    )
    val notification = NotificationCompat.Builder(context, NOTIF_CHANNEL_ID)
        .setSmallIcon(android.R.drawable.ic_popup_reminder)
        .setContentTitle("⚡ Benchmark concluído")
        .setContentText("$csvName — toque para enviar resultados")
        .setPriority(NotificationCompat.PRIORITY_HIGH)
        .setContentIntent(pendingIntent)
        .setAutoCancel(true)
        .build()

    val hasPermission = Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU ||
        ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) ==
            PackageManager.PERMISSION_GRANTED

    if (hasPermission) {
        NotificationManagerCompat.from(context).notify(NOTIF_ID, notification)
    } else {
        android.util.Log.w("MainActivity",
            "POST_NOTIFICATIONS não concedido — notificação ignorada (vibração OK)")
    }
}

/**
 * Lê o CSV mais recente em filesDir, faz parse e publica via MQTT.
 * Retorna uma string de status para a UI.
 */
private fun sendLastResultViaMqtt(context: Context): String {
    val csvFile = context.filesDir
        .listFiles { f -> f.name.startsWith("energy_benchmark_") && f.name.endsWith(".csv") }
        ?.maxByOrNull { it.lastModified() }
        ?: return "Nenhum resultado encontrado"

    val records = mutableListOf<EnergyRecord>()
    val lines   = csvFile.readLines()
    val header  = lines.firstOrNull { !it.startsWith("#") } ?: return "CSV inválido"
    for (line in lines) {
        if (line.startsWith("#") || line == header || line.isBlank()) continue
        val r = EnergyRecord.fromCsvRow(line)
        if (r != null) records += r
    }
    if (records.isEmpty()) return "CSV sem dados"

    // Read testMode from the CSV comment written at collection time.
    // Falls back to the current source value if the comment is absent (old CSVs).
    val testModeLine    = lines.firstOrNull { it.startsWith("# testMode=") }
    val csvTestMode     = testModeLine?.contains("testMode=true") ?: EnergyBenchmarkSession.TEST_MODE

    val mqtt = MqttPublisher()
    if (!mqtt.connect()) return "MQTT: falha na ligação"
    mqtt.publishSummary(records, csvTestMode)
    mqtt.disconnect()
    return "Enviados ${records.size} registos ✓"
}

/**
 * Reads the most recent crossover_*.csv, parses it and publishes via MQTT.
 * Returns a status string for the UI.
 */
private fun sendLastCrossoverViaMqtt(context: Context): String {
    val csvFile = context.filesDir
        .listFiles { f -> f.name.startsWith("crossover_") && f.name.endsWith(".csv") }
        ?.maxByOrNull { it.lastModified() }
        ?: return "Nenhum crossover_*.csv encontrado"

    val records    = mutableListOf<CrossoverRecord>()
    val lines      = csvFile.readLines()
    val header     = lines.firstOrNull { !it.startsWith("#") } ?: return "CSV inválido"
    var crossoverMac = -1L

    // Extract crossoverMac from comment header
    lines.firstOrNull { it.startsWith("# crossoverMac=") }
        ?.removePrefix("# crossoverMac=")
        ?.toLongOrNull()
        ?.let { crossoverMac = it }

    for (line in lines) {
        if (line.startsWith("#") || line == header || line.isBlank()) continue
        val r = CrossoverRecord.fromCsvRow(line)
        if (r != null) records += r
    }
    if (records.isEmpty()) return "CSV sem dados"

    val mqtt = MqttPublisher()
    if (!mqtt.connect()) return "MQTT: falha na ligação"
    mqtt.publishCrossoverSummary(records, crossoverMac)
    mqtt.disconnect()
    return "Enviados ${records.size} registos ✓  (crossoverMac=$crossoverMac)"
}

/**
 * Finds the most recent crossover_*.csv in filesDir and uploads it to the server.
 * Returns a status string for the UI.
 */
private fun uploadLastCrossoverCsv(context: Context): String {
    val csvFile = context.filesDir
        .listFiles { f -> f.name.startsWith("crossover_") && f.name.endsWith(".csv") }
        ?.maxByOrNull { it.lastModified() }
        ?: return "Nenhum crossover_*.csv encontrado"

    val session = CrossoverBenchmarkSession(context, ModelLoader.SERVER_BASE_URL)
    val ok = session.uploadCsv(csvFile)
    return if (ok) "Enviado: ${csvFile.name} ✓" else "Falha no upload — ficheiro em ${csvFile.name}"
}

/** Formats a MAC count for display: 1 200 000 → "1.2M", 495 000 → "495k". */
private fun formatMac(mac: Long): String = when {
    mac >= 1_000_000L -> String.format(Locale.US, "%.1fM MACs", mac / 1_000_000.0)
    mac >= 1_000L     -> String.format(Locale.US, "%.0fk MACs", mac / 1_000.0)
    else              -> "$mac MACs"
}

// ── Preview ───────────────────────────────────────────────────────────────────

@Preview(device = WearDevices.SMALL_ROUND, showSystemUi = true)
@Composable
fun DefaultPreview() {
    WearOSTinyMLBenchmarkTheme {
        Box(
            modifier         = Modifier.fillMaxSize().background(Color.Black),
            contentAlignment = Alignment.Center
        ) {
            Text("TinyML Benchmark", textAlign = TextAlign.Center)
        }
    }
}
