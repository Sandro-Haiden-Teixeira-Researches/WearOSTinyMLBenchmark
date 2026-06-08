# GPU/CPU Latency Crossover Experiment

**Objective:** Determine the MAC count at which Mali-G68 MP2 GPU latency equals
CPU-A78 latency for dilated TCN inference on the Exynos W1000 — i.e., the scale
beyond which GPU becomes the correct execution target.

**Date:** 2026-06-08 · Device: Samsung Galaxy Watch Ultra (Exynos W1000, 3 nm GAA)

---

## Rationale

The energy sweep (see `ENERGY_SWEEP_RESULTS.md`) benchmarks all models at a common
operating point of ≈ 53 k MACs/inference. This experiment asks whether the GPU latency
disadvantage (8.8–27.7× at that point) shrinks as model compute grows. The GPU's fixed
per-inference overhead (driver dispatch, CPU→GPU tensor transfer, shader kernel launch)
is amortised by larger compute — at sufficient MAC counts the GPU should become
competitive.

**Latency-only experiment.** The GPU penalty in latency was shown to precede any energy
concern (at 5 Hz, even the worst GPU energy adds < 0.2 mA to a 590 mAh budget). If the
GPU is never faster, energy is irrelevant. Fuel-gauge measurement is therefore omitted.

---

## Methodology

### Architecture variants

All variants share the production TCN graph structure; only the number of Conv1D filters W
is varied. This keeps the number of kernel launches constant and isolates compute volume:

```
Input (1, 125, 6)
Conv1D(W, k=3, dilation=1, causal, relu)
Conv1D(W, k=3, dilation=2, causal, relu)
Conv1D(W, k=3, dilation=4, causal, relu)
Conv1D(W, k=3, dilation=8, causal, relu)
GlobalAveragePooling1D()
Dense(2, softmax)
```

MAC formula (analytic):
```
MACs = 125×3×6×W  +  3×(125×3×W²)  +  W×2  ≈  1125W²  +  2252W
```

| Variant | W (filters) | MACs | Parameters | TFLite size |
|---|:---:|---:|---:|---:|
| tcn_w9 | 9 | 111 393 | 947 | 9.1 KB |
| tcn_w20 | 20 | 495 040 | 4 082 | 11.5 KB |
| tcn_w41 | 41 | 1 983 457 | 16 115 | 25.2 KB |

Production TCN (W=32): ≈ 1.22 M MACs — within the tested range.

### Measurement protocol

- **Delegates:** CPU-A78 (numThreads=1) and GPU-Mali only
- **Rounds:** 5 total; round 1 discarded (status = `WARMUP_ROUND` — shader compilation
  jitter on GPU, JIT residual on CPU); analysis on rounds 2–5
- **Window per round:** 3 s continuous inference + 50 warm-up inferences discarded
- **Execution order:** Interleaved by variant × delegate within each round to eliminate
  the thermal/battery confound present in the main energy sweep
- **Total sweep duration:** ≈ 100 s

Bootstrap medians and 95 % CIs are computed over rounds 2–5 (N = 4).

---

## Results

### Bootstrap medians (rounds 2–5)

| Variant | MACs | CPU-A78 median (ms) | GPU-Mali median (ms) | Ratio GPU/CPU |
|---|---:|:---:|:---:|:---:|
| tcn_w9 | 111 k | 0.237 | 3.445 | **14.5×** |
| tcn_w20 | 495 k | 0.150 | 3.855 | **25.8×** |
| tcn_w41 | 1.98 M | 0.303 | 4.502 | **14.8×** |

**No crossover found.** The minimum ratio across all variants and all rounds is 13.5×.

### Per-round data (rounds 2–5, CoV)

| Variant | Delegate | R2 (ms) | R3 (ms) | R4 (ms) | R5 (ms) | Median | CoV |
|---|---|---|---|---|---|---|---|
| tcn_w9 | CPU-A78 | 0.243 | 0.237 | 0.237 | 0.235 | 0.237 | 1.4 % |
| tcn_w9 | GPU-Mali | 3.524 | 3.454 | 3.435 | 3.368 | 3.445 | 1.7 % |
| tcn_w20 | CPU-A78 | 0.151 | 0.147 | 0.151 | 0.149 | 0.150 | 1.1 % |
| tcn_w20 | GPU-Mali | 3.871 | 3.898 | 3.838 | 3.784 | 3.855 | 1.2 % |
| tcn_w41 | CPU-A78 | 0.303 | 0.311 | 0.299 | 0.304 | 0.303 | 1.6 % |
| tcn_w41 | GPU-Mali | 4.187 | 4.383 | 4.620 | 4.700 | 4.502 | **4.9 %** |

CoV < 5 % on all combinations. Four rounds are sufficient for this conclusion.

### GPU/CPU ratio vs. MACs

```
Ratio
  26 |            ●  tcn_w20 (25.8×)
     |
  20 |
     |
  15 |  ●                    ●
     |  tcn_w9 (14.5×)       tcn_w41 (14.8×)
  10 |
     |
   1 |─────────────────────────────────── crossover target
     +───────────────────────────────────
        111k          495k        1.98M   MACs
```

The ratio is **non-monotonic**: it rises from 14.5× (w9) to 25.8× (w20), then returns
to 14.8× (w41). No decreasing trend toward 1.0 is observed.

---

## Analysis

### GPU: fixed overhead dominates

```
GPU latency at tcn_w9  (111 k MACs): 3.445 ms
GPU latency at tcn_w41 (1.98M MACs): 4.502 ms
Δ latency for 17.8× more MACs:       +1.057 ms

Estimated fixed overhead: ≈ 3.0–3.4 ms per inference
(CPU→GPU tensor transfer + kernel launch + driver dispatch)
```

The compute-variable portion adds only 1.1 ms over an 18× increase in MACs, confirming
that the GPU operates far from its compute-bound regime at these model scales.

### Theoretical crossover MAC

Assuming compute eventually dominates for both CPU and GPU:
```
crossover ≈ overhead_GPU × CPU_throughput
           ≈ 3.0 ms × 6 500 MMAC/s
           ≈ 19 500 MMAC = ~19 billion MACs
```

This is orders of magnitude above the TinyML range (< 10 M MACs). **The crossover
is not reachable within the TinyML workload domain on the Mali-G68 MP2.**

### Unexpected CPU non-linearity

| Variant | MACs | CPU latency | CPU throughput |
|---|---:|:---:|:---:|
| tcn_w9 | 111 k | 0.237 ms | 470 MMAC/s |
| **tcn_w20** | 495 k | **0.150 ms** | **3 300 MMAC/s** |
| tcn_w41 | 1.98 M | 0.303 ms | 6 540 MMAC/s |

tcn_w20 is 37 % faster than tcn_w9 despite having 4.5× more MACs. The likely cause is
NEON SIMD vectorisation in TFLite's INT8 GEMM: W=9 filters (2 groups of 4 + 1 remainder)
vectorise inefficiently, whereas W=20 (5 groups of 4) and W=41 (10+ groups) utilise the
Cortex-A78 NEON lanes fully. This non-linearity is invisible on the GPU.

---

## Conclusions

**C-X1:** The GPU/CPU latency ratio remains 14–26× across the 111 k–2 M MAC range.
No crossover was observed. The Mali-G68 fixed per-inference overhead (~3.0–3.4 ms) cannot
be amortised within the TinyML MAC domain.

**C-X2:** Scaling the TCN width by 18× increases GPU latency by only 31 % (3.4→4.5 ms)
while CPU latency is non-monotonic — confirming that both targets are overhead-bound,
not compute-bound, at these scales.

**C-X3:** CPU-A78 single-thread execution is the correct target for sub-2 M MAC inertial
inference on the Exynos W1000, regardless of model scale. This result extends and
strengthens the main energy-sweep finding.

---

## Artefacts

| Artefact | Location |
|---|---|
| Measurement app | `app/src/main/java/.../benchmark/CrossoverBenchmarkSession.kt` |
| Variant generation | `scripts/generate_tcn_variants.py` |
| Variant TFLite models | `server/models/tcn_w9.tflite`, `tcn_w20.tflite`, `tcn_w41.tflite` |
| Manifest | `server/models/crossover_manifest.json` |
| Raw data | `server/benchmark_results/benchmark_crossover_*.csv` |
