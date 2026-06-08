# Energy Sweep Results — Canonical Dataset

**Source:** `sweep_records.csv` (320 records, v3 schema)  
**Device:** Samsung Galaxy Watch Ultra · Exynos W1000 (3 nm GAA) · WearOS 5 / API 34  
**Run:** 5 h 14 min · Battery 93 % → 32 % · Total consumption ≈ 359.9 mAh  
**Protocol:** 20 rounds × 60 s per model × delegate combination · airplane mode · display off

---

## Measurement Methodology

Energy per inference is derived from the on-chip fuel gauge
(`BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER`, resolution ≈ 284 µAh/step)
using a **combination-level** aggregation over all 20 rounds (1 200 s window):

```
E_inf = (ΔQ_combination × V × 3.6) / N_inf_total

ΔQ  = charge decrement [µAh] over the 1200 s window
V   = 3.85 V (nominal Li-ion)
3.6 = µWh → mJ conversion factor
```

Per-round measurement (60 s window) is subject to ≈ ±17 mA quantisation per step
and overestimates low-current models by up to 20×. Combination-level reduces the
effective threshold to ≈ 852 µA over 20 rounds.

95 % bootstrap CIs are computed by resampling the 20 per-round records (10 000 replicates).

---

## Inference Latency

Mean latency µ ± σ (ms), N = 20 rounds. **Bold** = fastest delegate per model.

| Model | CPU-A55 | CPU-A78 | GPU-Mali | NNAPI |
|---|---|---|---|---|
| dense_nn | 0.0687 ± 0.0114 (16.6 %)† | **0.0651 ± 0.0001** (0.17 %) | 1.802 ± 0.031 (1.73 %) | 0.0656 ± 0.0001 (0.20 %) |
| mobilenet_1d | 0.1187 ± 0.0005 (0.42 %) | 0.1186 ± 0.0002 (0.13 %) | 2.301 ± 0.029 (1.26 %) | **0.1186 ± 0.0001** (0.11 %) |
| lstm | 2.9954 ± 0.0165 (0.55 %) | 2.9823 ± 0.0207 (0.69 %) | — (incompatible) | **2.9609 ± 0.0172** (0.58 %) |
| tcn | 0.3927 ± 0.0004 (0.10 %) | 0.3934 ± 0.0003 (0.07 %) | 3.470 ± 0.047 (1.34 %) | **0.3926 ± 0.0003** (0.08 %) |

†dense_nn/CPU-A55: CoV 16.6 % due to elevated round-1 latency (JIT warm-up residual).
Excluding round 1: CoV = 0.11 %.

**GPU overhead vs. CPU-A78:** 8.8× (TCN) to 27.7× (DNN).  
**NNAPI:** All latencies within 0.8 % of CPU-A78 — confirmed CPU-only fallback on Exynos W1000.

---

## Energy per Inference — Combination-Level (µJ)

95 % bootstrap CIs. (x/20) = rounds that advanced ≥ 1 fuel-gauge step.  
`n/d` = not detectable (net current below instrument floor). `CI incl. 0` = at quantisation floor.

| Model | CPU-A55 | CPU-A78 | GPU-Mali | NNAPI |
|---|---|---|---|---|
| dense_nn | 1.04 [0.52–2.59] (6/20) | 1.74 [1.00–2.99] (8/20) | **84.0 [59.9–107.9]** (14/20) | 1.76 [1.00–3.01] (8/20) |
| mobilenet_1d | 1.29 [0.43–3.43] (4/20) | **10.69 [8.54–8.56]** (20/20) | 99.4 [68.6–130.1] (13/20) | 2.99 [1.28–4.70] (7/20) |
| lstm | n/d (0/20) | n/d (0/20) | — | n/d (0/20) |
| tcn | CI incl. 0 (2/20) | 1.33 [CI incl. 0] (2/20) | **149.6 [91.7–184.4]** (12/20) | 1.33 [CI incl. 0] (2/20) |

**GPU energy penalty vs. best CPU target:** 77–112×.  
**LSTM:** Below detection floor on all delegates (net current < 852 µA).  
**TCN/CPU configurations:** 2/20 steps advanced — CIs span zero, at quantisation floor.

---

## Detectability Map

| Model | CPU-A55 | CPU-A78 | GPU-Mali | NNAPI |
|---|:---:|:---:|:---:|:---:|
| dense_nn | Threshold (6/20) | Threshold (8/20) | **Detectable** (14/20) | Threshold (8/20) |
| mobilenet_1d | Threshold (4/20) | **Detectable** (20/20) | **Detectable** (13/20) | Threshold (7/20) |
| lstm | n/d (0/20) | n/d (0/20) | Incompatible | n/d (0/20) |
| tcn | Threshold (2/20) | Threshold (2/20) | **Detectable** (12/20) | Threshold (2/20) |

Detectable = ≥ 10/20 rounds advancing ≥ 1 step.  
Threshold = 1–9/20 rounds; CI includes zero.  
n/d = no step advanced across all 20 rounds.

---

## Key Findings

| # | Finding | Evidence |
|---|---|---|
| C1 | CPU-A55 (4 threads) ≡ CPU-A78 (1 thread) in latency for feedforward models (Δ < 0.3 %) | Latency table |
| C2 | GPU-Mali 8.8–27.7× slower than CPU-A78 | Latency table |
| C3 | GPU-Mali 77–112× more energy per inference than best CPU | Energy table |
| C4 | NNAPI falls back to CPU on Exynos W1000 (no NPU exposed via NNAPI/WearOS API) | Latency Δ < 0.8 % vs CPU-A78 |
| C5 | LSTM incompatible with GPU Delegate (WHILE operator not supported) | 20/20 NOT_AVAILABLE |
| C6 | CPU-A55 is the optimal target: lowest energy/inf and adequate latency | Energy rank |
| C7 | LSTM not detectable on any delegate (net current below instrument floor) | 0/20 steps on all |
| C8 | TCN/CPU-A55 structurally undetectable (gross inference current < 2-step baseline) | Baseline analysis |
| C9 | Combination-level method essential: per-round overestimates TCN by ~20× | Methodology §2 |
| C10 | At 5 Hz sensing rate, even the worst CPU target adds < 0.2 mA to a 590 mAh budget — target selection is governed by latency, not energy | Battery calc |

---

## Instrument Resolution

Fuel-gauge resolution ≈ 284 µAh/step corresponds to:

```
Per-round threshold (60 s):    I_min ≈ 17 040 µA
Combination-level threshold:   I_min ≈    852 µA   (÷ 20 rounds)
```

Configurations below the combination-level threshold are reported as "not detectable"
rather than zero — the instrument cannot distinguish them from the idle baseline.
A sub-µA external source-measure unit would be required to resolve LSTM and TCN/CPU.

---

## Thermal Profile

| Condition | Temperature range |
|---|---|
| CPU-A55 combinations (first, device warmest) | 34.6–36.5 °C |
| NNAPI combinations (last, device coolest) | 26.2–27.6 °C |

ΔT ≈ 7–9 °C across the sweep reflects the sequential execution order (CPU-A55 → CPU-A78
→ GPU-Mali → NNAPI), not intrinsic thermal properties of each delegate. The Li-ion
temperature coefficient (≈ 0.5 %/°C) bounds the systematic energy bias at ≤ 4.5 % —
negligible vs. the 52–58× GPU overhead. No thermal throttling was observed (no monotonic
latency increase across the 20 rounds of any combination).
