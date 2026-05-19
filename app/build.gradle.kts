plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace = "com.example.wearostinymlbenchmark"
    compileSdk {
        version = release(36)
    }

    defaultConfig {
        applicationId = "com.example.wearostinymlbenchmark"
        minSdk = 30
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        // Target Galaxy Watch 4 (ARM64) + ARMv7 fallback
        ndk {
            abiFilters += listOf("armeabi-v7a", "arm64-v8a")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    kotlinOptions {
        jvmTarget = "11"
    }
    useLibrary("wear-sdk")
    buildFeatures {
        compose = true
    }
}

dependencies {
    // --- Existing Wear OS Compose dependencies ---
    implementation(libs.play.services.wearable)
    implementation(platform(libs.compose.bom))
    implementation(libs.ui)
    implementation(libs.ui.graphics)
    implementation(libs.ui.tooling.preview)
    implementation(libs.compose.material)
    implementation(libs.compose.foundation)
    implementation(libs.wear.tooling.preview)
    implementation(libs.activity.compose)
    implementation(libs.core.splashscreen)

    // --- LiteRT (TFLite successor, supports FC op v12+ from TF 2.17+) ---
    implementation("com.google.ai.edge.litert:litert:1.0.1")
    implementation("com.google.ai.edge.litert:litert-support:1.0.1")

    // --- HTTP client and JSON ---
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("com.google.code.gson:gson:2.10.1")

    // --- Kotlin coroutines (for benchmark loop and health services) ---
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.7.3")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-guava:1.7.3")

    // --- Apache Commons Math3 (required by preprocessing pipeline) ---
    implementation("org.apache.commons:commons-math3:3.6.1")

    // --- Wear Health Services (real-time heart rate via MeasureClient) ---
    implementation("androidx.health:health-services-client:1.1.0-alpha02")

    // --- Samsung Health Data API (BIA and historical health data, local AAR) ---
    implementation(files("../samsung-sdk/libs/samsung-health-data-api-1.1.0.aar"))

    // --- GPU delegate for LiteRT (Mali-G68 MP2 on Exynos W1000) ---
    // litert-gpu      : native .so (libgpu_delegate.so)
    // litert-gpu-api  : Java classes (GpuDelegate, GpuDelegateFactory, GpuDelegateFactory$Options)
    //                   GpuDelegate() no-arg constructor internally calls GpuDelegateFactory.Options()
    //                   — without litert-gpu-api the no-arg constructor throws NoClassDefFoundError.
    implementation("com.google.ai.edge.litert:litert-gpu:1.0.1")
    implementation("com.google.ai.edge.litert:litert-gpu-api:1.0.1")

    // --- MQTT over WebSocket/TLS (broker: wss://machine.debugon.xyz:9002) ---
    implementation("org.eclipse.paho:org.eclipse.paho.client.mqttv3:1.2.5")

    // --- Tests ---
    androidTestImplementation(platform(libs.compose.bom))
    androidTestImplementation(libs.ui.test.junit4)
    debugImplementation(libs.ui.tooling)
    debugImplementation(libs.ui.test.manifest)
}
