# TinyML Inference Benchmarking on the Exynos W1000

Companion code and data for:

> **"Latency-Driven Execution-Target Selection for TinyML Inertial Sensing on the Exynos W1000"**  
> IEEE Sensors Letters (submitted, 2026)

This repository contains the WearOS benchmark application, model training pipeline,
and raw experimental data for a characterisation study of TFLite inference across four
execution targets on the Samsung Galaxy Watch Ultra (Exynos W1000, 3 nm GAA, WearOS 5).

---

## Hardware Platform

| Component | Specification |
|---|---|
| Device | Samsung Galaxy Watch Ultra (2024) |
| SoC | Exynos W1000 — 1× Cortex-A78 + 4× Cortex-A55 + Mali-G68 MP2 |
| Process | 3 nm GAA (Samsung Foundry) |
| OS | WearOS 5 / Android API 34 |
| Battery | 590 mAh Li-ion |
| Energy instrument | `BATTERY_PROPERTY_CHARGE_COUNTER` (≈ 284 µAh/step) |

---

## Repository Structure

```
├── app/                        Android / WearOS benchmark application
│   └── src/main/java/.../
│       ├── benchmark/          Core measurement classes
│       │   ├── EnergyBenchmarkSession.kt   Full energy sweep (20 rounds × 16 configs)
│       │   ├── CrossoverBenchmarkSession.kt GPU/CPU crossover experiment
│       │   ├── BatteryMonitor.kt
│       │   ├── DelegateRunner.kt
│       │   └── ...
│       └── presentation/
│           └── MainActivity.kt  WearOS UI
│
├── scripts/
│   ├── train_and_export.py     Train 4 TFLite INT8 models on FallTL dataset
│   └── generate_tcn_variants.py Generate scaled TCN variants for crossover experiment
│
├── server/
│   ├── server.js               Node.js model-serving + result-upload server
│   └── benchmark_results/      Raw CSV results from the watch
│
├── sweep_records.csv           ← canonical dataset (320 records)
│
├── MODEL_ARCHITECTURES.md      Architecture specs for all 4 models
├── ENERGY_SWEEP_RESULTS.md     Canonical energy + latency results
└── CROSSOVER_EXPERIMENT.md     GPU/CPU crossover experiment results
```

---

## Dataset

### `sweep_records.csv` — canonical energy sweep

320 records · 4 models × 4 delegates × 20 rounds · 5 h 14 min · battery 93 % → 32 %

**Models:** `dense_nn`, `mobilenet_1d`, `lstm`, `tcn`  
**Delegates:** CPU-A55, CPU-A78, GPU-Mali, NNAPI-NPU

See [`ENERGY_SWEEP_RESULTS.md`](ENERGY_SWEEP_RESULTS.md) for full results and methodology.

### Crossover experiment

30 records · 3 TCN variants × 2 delegates × 5 rounds · ≈ 100 s  
Raw data: `server/benchmark_results/benchmark_crossover_*.csv`

See [`CROSSOVER_EXPERIMENT.md`](CROSSOVER_EXPERIMENT.md) for results and analysis.

### FallTL dataset (external)

DOI: [10.5281/zenodo.17552449](https://doi.org/10.5281/zenodo.17552449)  
Left-wrist IMU sensor (LW) — AccX/Y/Z + GyrX/Y/Z @ 200 Hz, downsampled to 50 Hz.  
Subject-independent split: ADL subjects 1–64 train / 65–81 test; Fall subjects 1–20 train / 21–26 test.

---

## Quick Results

### Inference Latency (µ ± σ, N=20 rounds)

| Model | CPU-A55 | CPU-A78 | GPU-Mali | NNAPI |
|---|---|---|---|---|
| dense_nn | 0.069 ms | **0.065 ms** | 1.80 ms (27.7×) | 0.066 ms |
| mobilenet_1d | 0.119 ms | 0.119 ms | 2.30 ms (19.4×) | **0.119 ms** |
| lstm | 3.00 ms | 2.98 ms | — | **2.96 ms** |
| tcn | 0.393 ms | 0.393 ms | 3.47 ms (8.8×) | **0.393 ms** |

GPU overhead: **8.8–27.7×** vs. CPU-A78. NNAPI falls back to CPU (no NPU on Exynos W1000).

### Energy per Inference (µJ, combination-level, 95 % CI)

| Model | CPU-A55 | CPU-A78 | GPU-Mali | NNAPI |
|---|---|---|---|---|
| dense_nn | 1.04 | 1.74 | 84.0 | 1.76 |
| mobilenet_1d | 1.29 | 10.69 | 99.4 | 2.99 |
| lstm | n/d | n/d | — | n/d |
| tcn | floor | 1.33 | 149.6 | floor |

GPU energy penalty: **77–112×** vs. best CPU target.  
LSTM and TCN/CPU: below fuel-gauge detection floor (net current < 852 µA).

**Decision rule:** Keep inference on CPU. At 5 Hz the worst CPU target adds < 0.2 mA
to a 590 mAh battery — target selection is governed by latency, not energy.

---

## Reproducing the Experiment

### 1. Install dependencies

```bash
# Python (model training)
cd scripts && pip install -r requirements.txt

# Node.js (model server)
cd server && npm install
```

### 2. Train and export models

```bash
cd scripts
python train_and_export.py --dataset /path/to/FallTL --server http://<host>:3000
```

### 3. Start the model server

```bash
cd server && node server.js
```

### 4. Build and install the WearOS app

```bash
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

### 5. Run the energy sweep

Set `TEST_MODE = false` in `EnergyBenchmarkSession.kt`, then in the app:
- Set rounds to 20 · tap **▶ Iniciar**
- Screen turns off automatically before measurement begins
- Duration: ≈ 5.5 hours · battery should start ≥ 93 %

### 6. Run the crossover experiment (optional)

```bash
cd scripts
python generate_tcn_variants.py --server http://<host>:3000
```

Then in the app, tap **⚖ Crossover GPU/CPU** (≈ 2 minutes, WiFi required).

---

## Documentation

| File | Contents |
|---|---|
| [`MODEL_ARCHITECTURES.md`](MODEL_ARCHITECTURES.md) | Layer-by-layer specs, input preprocessing, TFLite export procedure |
| [`ENERGY_SWEEP_RESULTS.md`](ENERGY_SWEEP_RESULTS.md) | Full latency/energy tables, detectability map, key claims C1–C10 |
| [`CROSSOVER_EXPERIMENT.md`](CROSSOVER_EXPERIMENT.md) | GPU/CPU crossover results across 111k–2M MACs, fixed overhead analysis |
