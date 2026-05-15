package com.example.wearostinymlbenchmark.presentation

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.splashscreen.SplashScreen.Companion.installSplashScreen
import androidx.wear.compose.foundation.lazy.ScalingLazyColumn
import androidx.wear.compose.foundation.lazy.items
import androidx.compose.ui.graphics.Color
import androidx.wear.compose.material.Button
import androidx.wear.compose.material.Chip
import androidx.wear.compose.material.ChipDefaults
import androidx.wear.compose.material.CircularProgressIndicator
import androidx.wear.compose.material.MaterialTheme
import androidx.wear.compose.material.Text
import androidx.wear.tooling.preview.devices.WearDevices
import com.example.wearostinymlbenchmark.benchmark.BenchmarkManager
import com.example.wearostinymlbenchmark.benchmark.HeartRateMonitor
import com.example.wearostinymlbenchmark.benchmark.ModelConfig
import com.example.wearostinymlbenchmark.benchmark.ModelLoader
import com.example.wearostinymlbenchmark.benchmark.PreprocessorValidator
import com.example.wearostinymlbenchmark.presentation.theme.WearOSTinyMLBenchmarkTheme
import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {

    private lateinit var benchmarkManager: BenchmarkManager
    private lateinit var heartRateMonitor: HeartRateMonitor

    override fun onCreate(savedInstanceState: Bundle?) {
        installSplashScreen()
        super.onCreate(savedInstanceState)
        setTheme(android.R.style.Theme_DeviceDefault)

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
}

private enum class AppState { LOADING, SELECTING, DOWNLOADING, VALIDATING, RUNNING, COMPLETE, ERROR }

@Composable
fun BenchmarkApp(
    context: Context,
    benchmarkManager: BenchmarkManager
) {
    val scope      = rememberCoroutineScope()
    val modelLoader = remember { ModelLoader(context) }

    var appState       by remember { mutableStateOf(AppState.LOADING) }
    var statusText     by remember { mutableStateOf("Connecting…") }
    var modelList      by remember { mutableStateOf<List<ModelConfig>>(emptyList()) }
    var activeModel    by remember { mutableStateOf<ModelConfig?>(null) }
    var elapsedMs      by remember { mutableStateOf(0L) }
    var inferenceCount by remember { mutableStateOf(0) }
    val totalMs = BenchmarkManager.BENCHMARK_DURATION_MS

    benchmarkManager.onStatusUpdate = { msg ->
        scope.launch(Dispatchers.Main) { statusText = msg }
    }
    benchmarkManager.onComplete = { msg ->
        scope.launch(Dispatchers.Main) {
            statusText = msg
            appState   = AppState.COMPLETE
        }
    }
    benchmarkManager.onProgress = { elapsed, _, count ->
        scope.launch(Dispatchers.Main) {
            elapsedMs      = elapsed
            inferenceCount = count
        }
    }

    // Fetch model list on first composition
    LaunchedEffect(Unit) {
        val models = withContext(Dispatchers.IO) { modelLoader.fetchModelList() }
        if (models.isEmpty()) {
            statusText = "No models on server"
            appState   = AppState.ERROR
        } else {
            modelList = models
            appState  = AppState.SELECTING
        }
    }

    WearOSTinyMLBenchmarkTheme {
        Box(
            modifier           = Modifier.fillMaxSize().background(MaterialTheme.colors.background),
            contentAlignment   = Alignment.Center
        ) {
            when (appState) {

                AppState.LOADING -> {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        CircularProgressIndicator()
                        Text("Loading…", fontSize = 11.sp, modifier = Modifier.padding(top = 8.dp))
                    }
                }

                AppState.SELECTING -> {
                    ScalingLazyColumn(
                        modifier            = Modifier.fillMaxSize(),
                        contentPadding      = PaddingValues(vertical = 32.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        item {
                            Text(
                                text      = "Select model",
                                fontSize  = 12.sp,
                                textAlign = TextAlign.Center,
                                modifier  = Modifier.fillMaxWidth().padding(bottom = 4.dp)
                            )
                        }
                        items(modelList) { model ->
                            Chip(
                                modifier = Modifier.fillMaxWidth(),
                                label    = { Text(model.modelName, fontSize = 12.sp) },
                                secondaryLabel = {
                                    Text(model.preprocessMode, fontSize = 9.sp)
                                },
                                colors   = ChipDefaults.primaryChipColors(),
                                onClick  = {
                                    activeModel = model
                                    statusText  = "Downloading ${model.modelName}…"
                                    appState    = AppState.DOWNLOADING
                                    scope.launch {
                                        val ok = withContext(Dispatchers.IO) {
                                            modelLoader.downloadModel(model.modelName, model.preprocessMode)
                                        }
                                        if (!ok) {
                                            statusText = "Download failed"
                                            appState   = AppState.ERROR
                                            return@launch
                                        }
                                        statusText = "Validating…"
                                        appState   = AppState.VALIDATING
                                        val result = withContext(Dispatchers.IO) {
                                            PreprocessorValidator(context).downloadAndValidate()
                                        }
                                        statusText = result.message
                                        if (result.passed) {
                                            appState = AppState.RUNNING
                                            benchmarkManager.start()
                                        } else {
                                            appState = AppState.ERROR
                                        }
                                    }
                                }
                            )
                        }
                    }
                }

                AppState.DOWNLOADING, AppState.VALIDATING -> {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        CircularProgressIndicator()
                        Text(statusText, fontSize = 11.sp, textAlign = TextAlign.Center,
                            modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp))
                    }
                }

                AppState.RUNNING -> {
                    val progress   = if (totalMs > 0) elapsedMs.toFloat() / totalMs else 0f
                    val elapsedMin = elapsedMs / 60_000
                    val elapsedSec = (elapsedMs % 60_000) / 1_000
                    val remainMs   = (totalMs - elapsedMs).coerceAtLeast(0)
                    val remainMin  = remainMs / 60_000
                    val remainSec  = (remainMs % 60_000) / 1_000

                    Column(
                        modifier            = Modifier.fillMaxSize().padding(horizontal = 12.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.Center
                    ) {
                        Text(
                            text     = activeModel?.modelName ?: "",
                            fontSize = 13.sp,
                            textAlign = TextAlign.Center,
                            modifier = Modifier.fillMaxWidth()
                        )
                        CircularProgressIndicator(
                            progress  = progress,
                            modifier  = Modifier.padding(vertical = 4.dp),
                            strokeWidth = 4.dp
                        )
                        Text(
                            text     = "%02d:%02d / 30:00".format(elapsedMin, elapsedSec),
                            fontSize = 12.sp,
                            textAlign = TextAlign.Center,
                            modifier = Modifier.fillMaxWidth()
                        )
                        Text(
                            text     = "-%02d:%02d  •  %,d inf".format(remainMin, remainSec, inferenceCount),
                            fontSize = 10.sp,
                            color    = Color.Gray,
                            textAlign = TextAlign.Center,
                            modifier = Modifier.fillMaxWidth().padding(bottom = 6.dp)
                        )
                        Button(onClick = {
                            benchmarkManager.stop()
                            statusText = "Stopped"
                            appState   = AppState.SELECTING
                        }) { Text("Stop") }
                    }
                }

                AppState.COMPLETE -> {
                    Column(
                        modifier            = Modifier.fillMaxWidth().padding(12.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text(statusText, fontSize = 10.sp, textAlign = TextAlign.Center,
                            modifier = Modifier.fillMaxWidth())
                        Button(onClick = {
                            statusText = "Select model"
                            appState   = AppState.SELECTING
                        }) { Text("Back") }
                    }
                }

                AppState.ERROR -> {
                    Column(
                        modifier            = Modifier.fillMaxWidth().padding(12.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text(statusText, fontSize = 10.sp, textAlign = TextAlign.Center,
                            modifier = Modifier.fillMaxWidth())
                        Button(onClick = {
                            statusText = "Connecting…"
                            appState   = AppState.LOADING
                            scope.launch {
                                val models = withContext(Dispatchers.IO) { modelLoader.fetchModelList() }
                                if (models.isEmpty()) {
                                    statusText = "No models on server"
                                    appState   = AppState.ERROR
                                } else {
                                    modelList = models
                                    appState  = AppState.SELECTING
                                }
                            }
                        }) { Text("Retry") }
                    }
                }
            }
        }
    }
}

@Preview(device = WearDevices.SMALL_ROUND, showSystemUi = true)
@Composable
fun DefaultPreview() {
    WearOSTinyMLBenchmarkTheme {
        Box(
            modifier         = Modifier.fillMaxSize().background(androidx.compose.ui.graphics.Color.Black),
            contentAlignment = Alignment.Center
        ) {
            Text("TinyML Benchmark", textAlign = TextAlign.Center)
        }
    }
}
