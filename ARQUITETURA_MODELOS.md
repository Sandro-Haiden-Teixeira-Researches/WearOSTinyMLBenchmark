# Arquitetura dos Modelos TinyML

**Tarefa:** Classificação de queda (fall detection) — 2 classes: queda / não-queda
**Dataset:** FallTL (DOI: https://doi.org/10.5281/zenodo.17552449) — IMU de pulso esquerdo (LW)
**Sensor:** 6 eixos — AccX, AccY, AccZ, GyrX, GyrY, GyrZ @ 50 Hz
**Janela:** 125 amostras = 2,5 s · stride = 62 amostras (50 % overlap)
**Quantização:** INT8 dinâmico (`tf.lite.Optimize.DEFAULT`) · Export: TFLite flatbuffer

---

## Pré-processamento de entrada

Dois modos, dependendo do modelo:

### FFT_FEATURES — usado por: `dense_nn`, `mobilenet_1d`

```
Janela (125 × 6) → DFT por eixo (N=125, não-potência de 2)
→ 63 bins de magnitude por eixo  (N/2 + 1)
→ log(|X[k]| + 1e-10)
→ concatenar 6 eixos → vetor de 378 floats
```

> DFT direto O(N²) para preservar paridade exata com `numpy.fft.rfft` do treinamento.
> Zero-padding para FFT de potência de 2 mudaria a resolução espectral e quebraria o alinhamento treino↔inferência.

### RAW_SEQUENCE — usado por: `lstm`, `tcn`

```
Janela (125 × 6) → flatten → 750 floats  (para lstm)
Janela (125 × 6) → direto como tensor 2D (para tcn)
```

---

## Modelos

### 1. dense_nn

```
Input:  (378,)  — FFT features
Dense(64, relu)
Dense(32, relu)
Dense(2,  softmax)
Output: (2,)
```

| Campo | Valor |
|---|---|
| Arquivo TFLite | `dense_nn.tflite` |
| Tamanho | ~112 KB |
| Parâmetros | ~26 k |
| Input shape on-device | `[1, 378]` |
| Tipo de entrada | FFT_FEATURES |

---

### 2. lstm

```
Input:  (125, 6)  — sequência IMU bruta
LSTM(32, unroll=False)   ← grafo dinâmico (operador WHILE)
Dense(2,  softmax)
Output: (2,)
```

| Campo | Valor |
|---|---|
| Arquivo TFLite | `lstm.tflite` |
| Tamanho | ~40 KB |
| Parâmetros | ~10 k |
| Input shape on-device | `[1, 125, 6]` |
| Tipo de entrada | RAW_SEQUENCE |
| Nota GPU | `unroll=False` gera operador WHILE → **incompatível com GPU delegate** (Mali-G68 não suporta WHILE). `unroll=True` eliminaria o WHILE mas produziria grafo ~125× maior (~380 KB). |

---

### 3. tcn  *(Temporal Convolutional Network)*

```
Input:  (125, 6)  — sequência IMU bruta
Conv1D(32, kernel=3, dilation=1, padding=causal, relu)
Conv1D(32, kernel=3, dilation=2, padding=causal, relu)
Conv1D(32, kernel=3, dilation=4, padding=causal, relu)
Conv1D(32, kernel=3, dilation=8, padding=causal, relu)
GlobalAveragePooling1D()
Dense(2,  softmax)
Output: (2,)
```

| Campo | Valor |
|---|---|
| Arquivo TFLite | `tcn.tflite` |
| Tamanho | ~60 KB |
| Parâmetros | ~15 k |
| Input shape on-device | `[1, 125, 6]` |
| Tipo de entrada | RAW_SEQUENCE |
| Campo receptivo | 1 + (3−1) × (1+2+4+8) = **31 timesteps** = 0,62 s @ 50 Hz |
| Ops TFLite | CONV_2D + PAD (sem WHILE) → **compatível com GPU delegate** |

> O padding causal garante que cada saída dependa apenas de amostras passadas e presentes — sem look-ahead. As dilatações exponenciais (1→2→4→8) expandem o campo receptivo sem aumentar parâmetros.

---

### 4. mobilenet_1d

```
Input:  (378, 1)  — FFT features como sinal 1D
DepthwiseConv1D(kernel=3, padding=same, relu)
Conv1D(32, kernel=1, relu)             ← pointwise (expansão de canais)
GlobalAveragePooling1D()
Dense(2,  softmax)
Output: (2,)
```

| Campo | Valor |
|---|---|
| Arquivo TFLite | `mobilenet_1d.tflite` |
| Tamanho | ~4,4 KB |
| Parâmetros | ~134 |
| Input shape on-device | `[1, 378, 1]` |
| Tipo de entrada | FFT_FEATURES (reshape para 3D) |
| Nota | Menor modelo do sweep. Separa filtragem espacial (depthwise) de combinação de canais (pointwise) — padrão MobileNet adaptado para 1D. |

---

## Comparativo

| Modelo | Input | Tamanho | Parâmetros | Campo receptivo | GPU ok |
|--------|-------|--------:|:----------:|:---------------:|:------:|
| dense_nn | 378 FFT feats | ~112 KB | ~26 k | — (sem dimensão temporal) | ✓ |
| mobilenet_1d | 378×1 FFT feats | ~4,4 KB | ~134 | — | ✓ |
| lstm | 125×6 raw | ~40 KB | ~10 k | 125 timesteps (2,5 s) | ✗ (WHILE) |
| tcn | 125×6 raw | ~60 KB | ~15 k | 31 timesteps (0,62 s) | ✓ |

---

## Export TFLite

Todos os modelos com `static_input_shape` → variáveis congeladas via `convert_variables_to_constants_v2` antes da conversão. Necessário para evitar o erro `READ_VARIABLE` em inferência on-device.

```python
@tf.function(input_signature=[tf.TensorSpec([1, <shape>], tf.float32)])
def _serve(x): return model(x, training=False)

frozen = convert_variables_to_constants_v2(_serve.get_concrete_function())
converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen], model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]  # INT8 dinâmico
tflite_bytes = converter.convert()
```

*Fonte: `scripts/train_and_export.py`*
