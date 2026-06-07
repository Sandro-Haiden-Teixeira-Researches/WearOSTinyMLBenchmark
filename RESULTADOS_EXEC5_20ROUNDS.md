# Resultados — Execução 5 · 20 rounds por combinação
**Dispositivo:** Galaxy Watch Ultra · Exynos W1000 (3 nm)  
**Arquivo:** `benchmark_results.csv`  
**Timestamp início:** `1779724545490` (2026-05-25, ~6h antes da Execução 6)  
**Timestamp fim:** `1779743555147`  
**Duração total:** ~5h17m (19 009 s)  
**Registros:** 320 (16 combinações × 20 rounds) + 20 NOT_AVAILABLE (LSTM × GPU)

---

## 1. Estrutura do dataset

| Campo extra | Valor único |
|-------------|-------------|
| `device`    | GalaxyWatchUltra |
| `soc`       | ExynosW1000_3nm |

> **Nota:** este CSV inclui colunas `device` e `soc` no início (17 colunas total), diferindo ligeiramente do formato base de 15 colunas de `EnergyRecord.CSV_HEADER`. Os campos de análise são idênticos.

**Modelos:** `dense_nn`, `mobilenet_1d`, `lstm`, `tcn`  
**Delegados:** `CPU-A55` (4× Cortex-A55, 4 threads), `CPU-A78` (1× Cortex-A78, 1 thread), `GPU-Mali` (Mali-G68 MP2), `NNAPI-NPU` (Samsung NPU via NNAPI)  
**Ordem de execução:** CPU-A55 → CPU-A78 → GPU-Mali → NNAPI-NPU (externo) × dense_nn → mobilenet_1d → lstm → tcn (interno)

---

## 2. Latência média por inferência

### 2.1 Tabela completa (µ e σ sobre 20 rounds)

| Modelo | Delegado | µ (ms) | σ (ms) | Min (ms) | Max (ms) | N rounds OK |
|--------|----------|--------|--------|----------|----------|-------------|
| dense_nn | CPU-A55 | **0.0658** | 0.0011 | 0.0654 | 0.0704 | 20 |
| dense_nn | CPU-A78 | **0.0652** | 0.0001 | 0.0650 | 0.0653 | 20 |
| dense_nn | GPU-Mali | **1.792** | 0.023 | 1.751 | 1.844 | 20 |
| dense_nn | NNAPI-NPU | **0.0652** | 0.0001 | 0.0651 | 0.0654 | 20 |
| mobilenet_1d | CPU-A55 | **0.1181** | 0.0005 | 0.1178 | 0.1199 | 20 |
| mobilenet_1d | CPU-A78 | **0.1183** | 0.0002 | 0.1180 | 0.1186 | 20 |
| mobilenet_1d | GPU-Mali | **2.324** | 0.042 | 2.226 | 2.392 | 20 |
| mobilenet_1d | NNAPI-NPU | **0.1183** | 0.0001 | 0.1180 | 0.1185 | 20 |
| lstm | CPU-A55 | **2.947** | 0.004 | 2.941 | 2.958 | 20 |
| lstm | CPU-A78 | **2.983** | 0.015 | 2.941 | 2.998 | 20 |
| lstm | GPU-Mali | — | — | — | — | 0 / 20 |
| lstm | NNAPI-NPU | **2.937** | 0.009 | 2.926 | 2.965 | 20 |
| tcn | CPU-A55 | **0.3949** | 0.0003 | 0.3944 | 0.3957 | 20 |
| tcn | CPU-A78 | **0.3939** | 0.0002 | 0.3936 | 0.3943 | 20 |
| tcn | GPU-Mali | **3.479** | 0.034 | 3.410 | 3.534 | 20 |
| tcn | NNAPI-NPU | **0.3943** | 0.0005 | 0.3940 | 0.3960 | 20 |

> **LSTM × GPU-Mali:** `NOT_AVAILABLE` em todos os 20 rounds — TFLite GPU delegate não suporta operação `WHILE` (loop recorrente) no Mali-G68. Erro: `IllegalArgumentException: Internal error: Failed to apply delegate`.

### 2.2 Heatmap de latência (µ ms) — excluindo GPU

```
            dense_nn  mobilenet_1d   lstm     tcn
CPU-A55      0.0658     0.1181      2.947   0.3949
CPU-A78      0.0652     0.1183      2.983   0.3939
NNAPI-NPU    0.0652     0.1183      2.937   0.3943
```

### 2.3 Round 1 (warmup) vs rounds estabilizados

Alguns modelos exibem latência levemente elevada no R1:

| Modelo × Delegado | R1 (ms) | µ R2–R20 (ms) | Δ% |
|-------------------|---------|---------------|-----|
| dense_nn CPU-A55 | 0.0704 | 0.0655 | +7.5% |
| lstm CPU-A78 | 2.9906 | 2.9820 | +0.3% |
| mobilenet_1d GPU | 2.3445 | 2.3237 | +0.9% |
| tcn GPU | 3.4327 | 3.4818 | −1.4% |

Para os demais a variação de R1 é < 0,3% — pouco significativa.

---

## 3. Overhead de GPU vs CPU (Mali-G68 MP2)

| Modelo | µ CPU-A55 (ms) | µ GPU (ms) | Fator de lentidão GPU |
|--------|----------------|------------|----------------------|
| dense_nn | 0.0658 | 1.792 | **27.2×** |
| mobilenet_1d | 0.1181 | 2.324 | **19.7×** |
| lstm | 2.947 | N/A | — |
| tcn | 0.3949 | 3.479 | **8.8×** |

> **Causa:** para modelos 1-D de wearable (< 1 MB, < 1 M parâmetros), o overhead de transferência CPU↔GPU e compilação de shaders supera em muito o benefício de paralelismo. O Mali-G68 só começa a valer para modelos > ~5 M operações que saturem os 2 shader arrays.

---

## 4. NNAPI-NPU vs CPU

### 4.1 Razão de latência NNAPI / CPU-A78

| Modelo | µ NNAPI (ms) | µ A78 (ms) | Razão | Aceleração? |
|--------|-------------|------------|-------|-------------|
| dense_nn | 0.0652 | 0.0652 | 1.000 | ❌ nenhuma |
| mobilenet_1d | 0.1183 | 0.1183 | 1.000 | ❌ nenhuma |
| lstm | 2.937 | 2.983 | 0.985 | ~1.5% (ruído) |
| tcn | 0.3943 | 0.3939 | 1.001 | ❌ nenhuma |

**Conclusão:** NNAPI roteia todos os grafos para CPU (provavelmente A78) nestas arquiteturas 1-D. O NPU Samsung no W1000 não executa Conv1D, LSTM ou Dense direto via NNAPI para o runtime TFLite usado. Os valores de baseline (NNAPI ~16 903 µA ≈ CPU-A78 ~16 960 µA) confirmam o mesmo cluster ativo.

---

## 5. CPU-A55 (4 threads) vs CPU-A78 (1 thread)

| Modelo | µ A55 (ms) | µ A78 (ms) | Δ% | Vencedor |
|--------|------------|------------|-----|---------|
| dense_nn | 0.0658 | 0.0652 | A78 1.0% mais rápido | A78 |
| mobilenet_1d | 0.1181 | 0.1183 | < 0.2% | empate |
| lstm | **2.947** | 2.983 | A55 1.2% mais rápido | **A55** |
| tcn | 0.3949 | 0.3939 | < 0.3% | empate |

> **LSTM favorece A55:** as operações matriciais do LSTM (matmul no gate) são paralelizáveis entre threads. Os 4 núcleos A55 compensam a vantagem IPC do A78. Para modelos puramente sequenciais (dense, tcn), o A78 vale pelo menor contexto de overhead.

---

## 6. Energia por inferência

### 6.1 Leituras do fuel gauge (energyPerInfMilliJ > 0)

| Modelo × Delegado | µ mJ/inf (rounds com leitura) | Rounds com leitura | Obs. |
|-------------------|-------------------------------|-------------------|------|
| dense_nn CPU-A78 | ~0.00499 | ~12/20 (1-step) | alguns rounds: 0.0099–0.0150 (2–3 steps) |
| dense_nn NNAPI-NPU | ~0.00500 | ~8/20 | padrão similar |
| mobilenet_1d CPU-A55 | ~0.00852 | ~5/20 | R4, R9, R13, R14, R18 |
| mobilenet_1d NNAPI-NPU | ~0.00854 | ~6/20 | R4, R7, R10, R12, R15, R18 |
| tcn CPU-A55 | **0.02678–0.02684** | 19/20 (R1=0) | leitura mais confiável do conjunto |
| tcn CPU-A78 | ~0.02670 | 2/20 (R10, R12) | |
| tcn NNAPI-NPU | ~0.02682 | 2/20 (R9, R19) | |
| lstm (todos) | 0.0 | 0/20 | net ~191 µA → 0.003 mAh/60s << resolução 0.284 mAh |

### 6.2 Estimativa analítica (E = I_net × V × t) para casos sem leitura direta

```
dense_nn × CPU-A55:
  Maior netCurrentUa observado = 63 µA (ruído)
  E_analítica ≈ 63e-6 × 3.85 × 0.0658e-3 ≈ 1.59e-8 J = 0.0000159 mJ/inf
  → abaixo do limite de detectabilidade do fuel gauge ✓

lstm × CPU-A55:
  netCurrentUa ≈ 191 µA
  E_analítica ≈ 191e-6 × 3.85 × 2.947e-3 ≈ 2.17e-6 J = 0.00217 mJ/inf

tcn × CPU-A55 (verificação cruzada):
  netCurrentUa = 17 122 µA
  E_analítica = 17122e-6 × 3.85 × 0.3949e-3 = 2.602e-5 J = 0.026 mJ/inf
  E_fuel_gauge = 0.026 79 mJ/inf  → Δ ≈ +3% ✓ (coerente)
```

### 6.3 Quantização do fuel gauge (Exynos W1000)

- Passo de carga: **0.284 mAh** (= 1 step de BATTERY_PROPERTY_CHARGE_COUNTER)
- Corrente equivalente por 60s: 0.284 mAh / (60s / 3600 s·h⁻¹) = **17 040 µA**
- Modelos que consomem < 17 040 µA net → registram 0.0 mJ na maioria dos rounds
- Modelos acima desse limiar (tcn, mobilenet_1d com carga suficiente) registram valores discretos em múltiplos de 0.284 mAh

---

## 7. Corrente de baseline por segmento

| Delegado | Modelo | Baseline µA | Comentário |
|----------|--------|-------------|------------|
| CPU-A55 | dense_nn | 51 053 | cluster A55 aquecido de run anterior |
| CPU-A55 | mobilenet_1d | 33 817 | cluster mais frio no início deste modelo |
| CPU-A55 | lstm | 33 885 | — |
| CPU-A55 | tcn | 16 955 | baseline mais baixo do bloco A55 |
| CPU-A78 | dense_nn | 16 960 | single big core, idle eficiente |
| CPU-A78 | mobilenet_1d | 50 925 | — |
| CPU-A78 | lstm | 51 004 | — |
| CPU-A78 | tcn | 34 038 | — |
| GPU-Mali | todos | 34 055–51 102 | GPU shader stack ativo |
| NNAPI-NPU | todos | 16 903–50 751 | — |

> Variação de baseline entre modelos do mesmo delegado reflete o estado térmico/governador deixado pelo modelo anterior, não uma diferença intrínseca ao modelo em si.

---

## 8. Temperatura da CPU

### 8.1 Perfil por bloco

| Bloco | Modelo | T_início (°C) | T_fim (°C) | ΔT | Tendência |
|-------|--------|---------------|------------|-----|-----------|
| CPU-A55 | dense_nn | 36.7 | 36.9 | +0.2 | estável |
| CPU-A55 | mobilenet_1d | 36.0 | 36.7 | +0.7 | leve aquecimento |
| CPU-A55 | lstm | 35.7 | 35.1 | **−0.6** | resfriando! |
| CPU-A55 | tcn | 34.6 | 32.5 | **−2.1** | resfriamento acentuado |
| CPU-A78 | dense_nn | 31.9 | 35.1 | +3.2 | aquecimento (cold start) |
| CPU-A78 | mobilenet_1d | 34.3 | 36.0 | +1.7 | aquecimento |
| CPU-A78 | lstm | 35.3 | 34.8 | −0.5 | resfriando |
| CPU-A78 | tcn | 34.2 | 35.7 | +1.5 | aquecimento |
| GPU-Mali | dense_nn | 34.9 | 34.7 | −0.2 | estável |
| GPU-Mali | mobilenet_1d | 33.4 | 32.7 | −0.7 | resfriando |
| GPU-Mali | tcn | 32.7 | 33.5 | +0.8 | leve aquecimento |
| NNAPI-NPU | dense_nn | 33.1 | 36.0 | +2.9 | aquecimento |
| NNAPI-NPU | lstm | 35.1 | 33.3 | **−1.8** | resfriamento |
| NNAPI-NPU | tcn | 32.0 | 31.0 | −1.0 | resfriando (nadir: R9 30.8°C) |

### 8.2 Interpretação

- **Resfriamento durante LSTM e TCN:** carga térmica dos rounds CPU-A55 (dense_nn/mobilenet_1d) aqueceu o relógio. Os rounds de LSTM e TCN posteriores coincidem com a disipação natural de calor entre sessões (~72 min de run desde o início do bloco CPU-A55).
- **CPU-A78 cold start:** A78 começou ~4 °C mais frio que A55 (pausa entre delegates), aqueceu +3.2 °C nos primeiros 20 rounds de dense_nn.
- **Temperatura não afeta latência:** correlação entre T_cpu e meanLatencyMs < 0.05 em todos os blocos (coeficiente de variação < 0.3%), confirmando estabilidade do governador.

---

## 9. Estabilidade entre rounds (CoV = σ/µ)

| Modelo × Delegado | CoV latência | Avaliação |
|-------------------|--------------|-----------|
| dense_nn CPU-A55 | 1.7% | ⚠ alto — puxado por R1 outlier (0.0704 vs 0.0655 ms) |
| dense_nn CPU-A55 (R2–R20) | **0.15%** | ✅ excelente |
| dense_nn CPU-A78 | **0.15%** | ✅ |
| mobilenet_1d CPU-A55 | **0.42%** | ✅ (R10 outlier 0.1199) |
| mobilenet_1d CPU-A78 | **0.17%** | ✅ |
| lstm CPU-A55 | **0.14%** | ✅ |
| lstm CPU-A78 | **0.50%** | ✅ |
| tcn CPU-A55 | **0.08%** | ✅ excelente |
| tcn CPU-A78 | **0.05%** | ✅ excelente |
| dense_nn GPU | **1.28%** | ⚠ GPU com variância intrínseca |
| mobilenet_1d GPU | **1.77%** | ⚠ |
| tcn GPU | **0.98%** | ⚠ |

---

## 10. Contagem de inferências por round (throughput)

| Modelo | Delegado | µ inferences/round | Throughput/s |
|--------|----------|---------------------|--------------|
| dense_nn | CPU-A55 | ~782 000 | ~13 030/s |
| dense_nn | CPU-A78 | ~788 500 | ~13 142/s |
| dense_nn | NNAPI | ~787 700 | ~13 128/s |
| mobilenet_1d | CPU-A55 | ~461 500 | ~7 692/s |
| mobilenet_1d | CPU-A78 | ~460 200 | ~7 670/s |
| lstm | CPU-A55 | ~20 262 | ~338/s |
| lstm | CPU-A78 | ~20 050 | ~334/s |
| lstm | NNAPI | ~20 325 | ~339/s |
| tcn | CPU-A55 | ~146 930 | ~2 449/s |
| tcn | CPU-A78 | ~147 340 | ~2 456/s |
| dense_nn | GPU | ~33 000 | ~550/s |
| mobilenet_1d | GPU | ~25 500 | ~425/s |
| tcn | GPU | ~17 000 | ~283/s |

---

## 11. Comparação com Execução 6 (JSON, ts ≈ 1779746539728)

A Execução 6 foi coletada ~6h depois. Diferenças médias de latência:

| Modelo × Delegado | Exec 5 µ (ms) | Exec 6 µ (ms) | Δ% |
|-------------------|---------------|---------------|-----|
| dense_nn CPU-A55 | 0.0658 | 0.0658 | 0.0% |
| mobilenet_1d CPU-A55 | 0.1181 | 0.1181 | 0.0% |
| lstm CPU-A55 | 2.947 | 2.947 | 0.0% |
| tcn CPU-A55 | 0.3949 | 0.3950 | < 0.1% |
| dense_nn CPU-A78 | 0.0652 | 0.0652 | 0.0% |
| lstm CPU-A78 | 2.983 | 2.981 | 0.1% |
| tcn GPU | 3.479 | 3.479 | 0.0% |

**Reprodutibilidade excelente** — desvio máximo entre execuções < 0.2%. Os valores de latência são determinísticos e independentes do estado térmico inicial (dentro da faixa operacional normal de 30–37 °C).

---

## 12. Achados principais

### 12.1 Latência

1. **GPU é drasticamente inadequado** para estes modelos no W1000: 8.8× a 27.2× mais lento que CPU-A55. O overhead CPU↔GPU supera o benefício de paralelismo para grafos com < ~10M operações.

2. **NNAPI não oferece aceleração** nenhuma: latências idênticas ao CPU-A78 (razão ≈ 1.000), sugerindo fallback automático para CPU em todos os 4 modelos. O NPU Samsung no W1000 não tem suporte direto via TFLite NNAPI para estas arquiteturas 1-D temporais.

3. **CPU-A55 vs CPU-A78 praticamente empate** exceto em LSTM (A55 ≈ 1.2% mais rápido via paralelismo de threads). Para publicação acadêmica, os dois são intercambiáveis dentro do erro de medição.

4. **Estabilidade excepcional:** CoV < 0.1% para TCN em ambas as CPUs — adequado para comparação pub-quality.

### 12.2 Energia

5. **TCN × CPU-A55 = referência energética mais confiável** do conjunto: 19/20 rounds com leitura de fuel gauge válida, µ = 0.02679 mJ/inf, CoV < 0.3%.

6. **LSTM consome energia não detectável** pelo fuel gauge (net ≈ 191 µA << resolução de 17 040 µA). Estimativa analítica: ~0.00217 mJ/inf.

7. **GPU consome energia comparável à CPU** para estes workloads (net current ≈ 0–22 µA), mas com latência 8–27× maior → eficiência energética por inferência é **pior** na GPU.

### 12.3 Temperatura

8. **Temperatura não impacta latência** na faixa 30–37 °C observada (governador estável).

9. **Resfriamento durante LSTM/TCN** observado após dense_nn/mobilenet_1d — o relógio dissipa calor naturalmente com workloads mais leves.

---

## 13. Recomendação de delegate por modelo (aplicação wearable)

| Modelo | Delegate recomendado | Justificativa |
|--------|---------------------|---------------|
| dense_nn | CPU-A78 (ou NNAPI*) | Marginal vantagem A78, menor baseline current |
| mobilenet_1d | CPU-A55 ou CPU-A78 | Empate — A55 favorece throughput, A78 favorece energy |
| lstm | **CPU-A55** | 1.2% mais rápido, 4 threads exploram paralelismo gate |
| tcn | CPU-A78 (ou NNAPI*) | Marginal vantagem A78 |

*NNAPI equivale a CPU-A78 neste runtime — sem penalidade, mas sem ganho.

---

*Gerado automaticamente com base nos 320 registros de `benchmark_results.csv` — Galaxy Watch Ultra, Exynos W1000 3nm, WearOS 5, TFLite 2.x, 2026-05-25.*
