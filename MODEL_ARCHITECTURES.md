# TinyML Model Architectures

**Task:** Binary fall detection — classes: fall / activities of daily living (ADL)  
**Dataset:** FallTL (DOI: https://doi.org/10.5281/zenodo.17552449) — left-wrist IMU sensor (LW)  
**Sensor axes:** AccX, AccY, AccZ, GyrX, GyrY, GyrZ @ 50 Hz (downsampled from 200 Hz)  
**Window:** 125 samples = 2.5 s · stride = 62 samples (50 % overlap)  
**Quantization:** Dynamic-range INT8 (`tf.lite.Optimize.DEFAULT`) · Export: TFLite flatbuffer

---

## Input Preprocessing

Two modes depending on the model:

### FFT_FEATURES — used by: `dense_nn`, `mobilenet_1d`

```
Window (125 × 6) → per-axis DFT (N=125, non-power-of-2)
→ 63 magnitude bins per axis  (N/2 + 1)
→ log(|X[k]| + 1e-10)
→ concatenate 6 axes → 378-float vector
```

> Direct O(N²) DFT to preserve exact parity with `numpy.fft.rfft` used at training time.
> Zero-padding to a power-of-2 FFT would change the spectral resolution and break
> the train↔inference alignment.

### RAW_SEQUENCE — used by: `lstm`, `tcn`

```
Window (125 × 6) → flatten → 750 floats  (lstm)
Window (125 × 6) → directly as 2D tensor  (tcn)
```

---

## Models

### 1. dense_nn

```
Input:  (378,)  — FFT features
Dense(64, relu)
Dense(32, relu)
Dense(2,  softmax)
Output: (2,)
```

| Field | Value |
|---|---|
| TFLite file | `dense_nn.tflite` |
| Size | ~112 KB |
| Parameters | ~26 k |
| On-device input shape | `[1, 378]` |
| Input type | FFT_FEATURES |

---

### 2. lstm

```
Input:  (125, 6)  — raw IMU sequence
LSTM(32, unroll=False)   ← dynamic graph (WHILE operator)
Dense(2,  softmax)
Output: (2,)
```

| Field | Value |
|---|---|
| TFLite file | `lstm.tflite` |
| Size | ~40 KB |
| Parameters | ~10 k |
| On-device input shape | `[1, 125, 6]` |
| Input type | RAW_SEQUENCE |
| GPU note | `unroll=False` generates a WHILE op → **incompatible with GPU Delegate** (Mali-G68 does not support WHILE). `unroll=True` would eliminate the WHILE but produce a graph ~125× larger (~380 KB). |

---

### 3. tcn *(Temporal Convolutional Network)*

```
Input:  (125, 6)  — raw IMU sequence
Conv1D(32, kernel=3, dilation=1, padding=causal, relu)
Conv1D(32, kernel=3, dilation=2, padding=causal, relu)
Conv1D(32, kernel=3, dilation=4, padding=causal, relu)
Conv1D(32, kernel=3, dilation=8, padding=causal, relu)
GlobalAveragePooling1D()
Dense(2,  softmax)
Output: (2,)
```

| Field | Value |
|---|---|
| TFLite file | `tcn.tflite` |
| Size | ~60 KB |
| Parameters | ~15 k |
| On-device input shape | `[1, 125, 6]` |
| Input type | RAW_SEQUENCE |
| Receptive field | 1 + (3−1) × (1+2+4+8) = **31 timesteps** = 0.62 s @ 50 Hz |
| TFLite ops | CONV_2D + PAD (no WHILE) → **compatible with GPU Delegate** |

> Causal padding ensures each output depends only on past and present samples — no look-ahead.
> Exponential dilations (1→2→4→8) expand the receptive field without increasing parameters.

---

### 4. mobilenet_1d

```
Input:  (378, 1)  — FFT features as a 1D signal
DepthwiseConv1D(kernel=3, padding=same, relu)
Conv1D(32, kernel=1, relu)             ← pointwise (channel expansion)
GlobalAveragePooling1D()
Dense(2,  softmax)
Output: (2,)
```

| Field | Value |
|---|---|
| TFLite file | `mobilenet_1d.tflite` |
| Size | ~4.4 KB |
| Parameters | ~134 |
| On-device input shape | `[1, 378, 1]` |
| Input type | FFT_FEATURES (reshaped to 3D) |
| Note | Smallest model in the sweep. Separates spatial filtering (depthwise) from channel mixing (pointwise) — MobileNet pattern adapted to 1D. |

---

## Comparison

| Model | Input | Size | Parameters | Receptive field | GPU-compatible |
|---|---|---:|:---:|:---:|:---:|
| dense_nn | 378 FFT features | ~112 KB | ~26 k | — (no temporal dim) | ✓ |
| mobilenet_1d | 378×1 FFT features | ~4.4 KB | ~134 | — | ✓ |
| lstm | 125×6 raw | ~40 KB | ~10 k | 125 timesteps (2.5 s) | ✗ (WHILE op) |
| tcn | 125×6 raw | ~60 KB | ~15 k | 31 timesteps (0.62 s) | ✓ |

---

## TFLite Export

All models use `static_input_shape` — variables are frozen via
`convert_variables_to_constants_v2` before conversion. Required to eliminate
`READ_VARIABLE` ops that crash the Mali-G68 GPU Delegate and NNAPI at runtime.

```python
@tf.function(input_signature=[tf.TensorSpec([1, <shape>], tf.float32)])
def _serve(x): return model(x, training=False)

frozen = convert_variables_to_constants_v2(_serve.get_concrete_function())
converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen], model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]  # dynamic-range INT8
tflite_bytes = converter.convert()
```

*Source: `scripts/train_and_export.py`*
