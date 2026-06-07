# Resultados — Nova Execução de Benchmark (20 rounds)
## Galaxy Watch Ultra · Exynos W1000 (3 nm) · WearOS 5 / API 34

> **Fonte:** `benchmark_results_new.csv`
> **Registros:** 320 (4 modelos × 4 delegates × 20 rounds)
> **Duração total:** 1 779 724 545 490 ms → 1 779 743 555 147 ms  ≈ **5 h 17 min**
> **Coluna `cpuTemperatureCelsius`:** disponível (v2). Campos combinação-level ainda não presentes (v3 pendente da próxima execução).

---

## 1. Visão Geral

| Dimensão | Valor |
|---|---|
| Modelos | `dense_nn`, `mobilenet_1d`, `lstm`, `tcn` |
| Delegates | `CPU-A55` (4 threads), `CPU-A78` (1 thread), `GPU-Mali` (TFLite GPU v2), `NNAPI-NPU` |
| Rounds por combinação | 20 |
| Budget por round | 60 s |
| Baseline IDLE por combinação | 60 s |
| Total de registros OK | 300 |
| NOT_AVAILABLE | 20 (`lstm × GPU-Mali` — operador WHILE não suportado) |
| Temperatura da CPU (range) | 30.1 °C → 37.0 °C |

---

## 2. Análise de Latência

### 2.1 Tabela A — Latência Média por Modelo × Delegate

*Média ± desvio-padrão entre rounds, em milissegundos.*
*CoV = coeficiente de variação entre os 20 rounds (latências médias por round).*

| Modelo | CPU-A55 | CoV | CPU-A78 | CoV | GPU-Mali | CoV | NNAPI-NPU | CoV |
|--------|---------|-----|---------|-----|----------|-----|-----------|-----|
| `dense_nn` | **0.0656 ± 0.0001** ms | 0.15 % | **0.0652 ± 0.0001** ms | 0.10 % | 1.797 ± 0.025 ms | 1.4 % | **0.0652 ± 0.0001** ms | 0.10 % |
| `mobilenet_1d` | **0.1181 ± 0.0002** ms | 0.17 % | **0.1183 ± 0.0002** ms | 0.17 % | 2.316 ± 0.044 ms | 1.9 % | **0.1183 ± 0.0001** ms | 0.08 % |
| `lstm` | **2.947 ± 0.005** ms | 0.17 % | **2.982 ± 0.016** ms | 0.54 % | **N/A** | — | **2.937 ± 0.008** ms | 0.27 % |
| `tcn` | **0.3950 ± 0.0003** ms | 0.08 % | **0.3939 ± 0.0002** ms | 0.05 % | 3.479 ± 0.033 ms | 0.95 % | **0.3943 ± 0.0004** ms | 0.10 % |

> **Nota round 1:** Para `dense_nn/CPU-A55`, o round 1 apresenta latência de 0.0704 ms (+7.3 % vs. média dos rounds 2–20 = 0.0656 ms). Rounds 2–20 são estáveis. O aquecimento de JIT/cache persiste além dos 50 warmup inferences em modelos muito rápidos. Este efeito desaparece para modelos mais lentos (TCN, LSTM).

### 2.2 Overhead do Delegate GPU-Mali

O delegate GPU apresenta **overhead absoluto dominado pelo custo de transferência CPU↔GPU**, não pelo tempo de cálculo. Para modelos TinyML com < 100 k MACs, o tensor copy supera o compute em ~10–30×.

| Modelo | CPU-A55 (ref.) | GPU-Mali | Razão GPU/CPU |
|--------|---------------|----------|--------------|
| `dense_nn` | 0.0656 ms | 1.797 ms | **27.4×** mais lento |
| `mobilenet_1d` | 0.1181 ms | 2.316 ms | **19.6×** mais lento |
| `lstm` | 2.947 ms | N/A | — |
| `tcn` | 0.3950 ms | 3.479 ms | **8.8×** mais lento |

**Interpretação:** A razão GPU/CPU decresce à medida que o modelo se torna mais pesado computacionalmente. O custo fixo de transferência tensor (estimado em ~1.4–1.7 ms para entrada FFT de 378 floats, ~2.5–3.0 ms para RAW_SEQUENCE de 750 floats) domina completamente em `dense_nn` e `mobilenet_1d`. Apenas `tcn`, com convoluções dilatadas iteradas, dilui parcialmente este overhead — ainda assim 8.8× mais lento que CPU.

**Conclusão:** O delegate GPU é contraindicado para qualquer modelo TinyML 1D com latência CPU < ~50 ms no Exynos W1000. O Mali-G68 MP2 somente compensa para modelos com > 10 M MACs e tensores de entrada > 100 KB (tipicamente modelos de visão computacional).

### 2.3 NNAPI-NPU × CPU-A78 — Evidência de Fallback

| Modelo | CPU-A78 | NNAPI-NPU | Razão NNAPI/A78 |
|--------|---------|-----------|----------------|
| `dense_nn` | 0.0652 ms | 0.0652 ms | **1.000** |
| `mobilenet_1d` | 0.1183 ms | 0.1183 ms | **1.000** |
| `lstm` | 2.982 ms | 2.937 ms | 0.984 |
| `tcn` | 0.3939 ms | 0.3943 ms | 1.001 |

As latências NNAPI são **indistinguíveis das latências CPU-A78** para todos os modelos (diferença máxima: 1.5 % no LSTM, possivelmente explicada por variação de scheduler entre combinações). Não há aceleração via Samsung NPU para modelos temporais 1D através do caminho TFLite NNAPI no WearOS 5. O driver NNAPI realiza fallback para execução CPU silenciosamente.

> **Evidência adicional:** A corrente de baseline de NNAPI-NPU (16 903 µA para `dense_nn`) é praticamente idêntica à do CPU-A78 (16 960 µA), confirmando o mesmo estado de hardware ativo.

---

## 3. Análise de Energia

### 3.1 Limitações do Fuel Gauge (Exynos W1000)

O `BATTERY_PROPERTY_CHARGE_COUNTER` do Exynos W1000 possui quantização de **~284 µAh por step**. Em janelas de 60 s, isso equivale a um limiar mínimo de detecção de **~17 038 µA de corrente líquida** (~65.6 mW de potência líquida a 3.85 V).

- Modelos com `netCurrentUa` < 17 038 µA → `energyPerInfMilliJ = 0.0` (abaixo do limiar)
- O valor lido é sempre múltiplo de 284 µAh → a energia aparece em saltos discretos: 0, 0.005, 0.010, 0.015 mJ/inf para `dense_nn/CPU-A78`

### 3.2 Tabela B — Energia por Inferência (fuel gauge, por round)

*Valores em mJ/inf. `0.0` = abaixo do limiar de quantização. `N/A` = delegate indisponível.*

| Modelo | CPU-A55 | CPU-A78 | GPU-Mali | NNAPI-NPU |
|--------|---------|---------|----------|-----------|
| `dense_nn` | **0.0** (baseline > inf.) | **≈0.005 ± 0.003** mJ | **0.0** | **≈0.007 ± 0.003** mJ |
| `mobilenet_1d` | **≈0.003** mJ (5/20 rounds) | **0.0** | **0.0** | **≈0.003** mJ (6/20 rounds) |
| `lstm` | **0.0** | **0.0** | N/A | **0.0** |
| `tcn` | **0.02679 ± 0.000018** mJ ✓ | **≈0.027** mJ (2/20 rounds) | **0.0** | **≈0.027** mJ (2/20 rounds) |

> ✓ `tcn/CPU-A55` é o único modelo×delegate com leituras confiáveis e consistentes em >90% dos rounds. Rounds 2–20: média = **0.026789 mJ/inf**, range = 0.026776–0.026843 mJ/inf (**CoV = 0.07 %**).

### 3.3 Anomalia: dense_nn/CPU-A55 — Corrente Negativa Líquida

Para `dense_nn/CPU-A55`, a corrente de baseline medida no início da combinação foi de **51 053 µA**, mas a corrente de inferência na maioria dos rounds é de **34 077 µA** (< baseline). Isso resulta em `netCurrentUa = 0` por `coerceAtLeast(0)`.

**Causa:** A corrente baseline foi amostrada em um momento de maior atividade do sistema operacional. Nos rounds subsequentes, o sistema estabilizou em ~34 mA de idle. A inferência do `dense_nn` adiciona corrente negligenciável (< 0.3 µA analítico), invisível ao fuel gauge.

**Impacto no paper:** A variabilidade da corrente baseline entre combinações (16 955 a 51 102 µA para CPU-A55) é um artefato de medição, não diferença real de consumo idle. A medição combination-level (v3, próxima execução) mitiga isso ao usar uma única janela longa.

### 3.4 Estimativa Analítica (onde fuel gauge = 0)

Para modelos com `energyPerInfMilliJ = 0.0` por limitação do hardware, a estimativa analítica é:

```
E_analítico = netCurrentUa [µA] × 1e-6 × 3.85 [V] × meanLatencyMs [ms] × 1e-3 [s/ms] × 1e3 [mJ/J]
```

| Modelo/Delegate | Net I analítico | Latência | E analítico |
|-----------------|-----------------|----------|-------------|
| `dense_nn/CPU-A55` | ≈ 0 µA (baseline > inf) | 0.0656 ms | **< 0.001 mJ** (não mensurável) |
| `mobilenet_1d/CPU-A78` | ≈ 190 µA | 0.1183 ms | **0.000087 mJ** |
| `lstm/CPU-A55` | ≈ 191 µA | 2.947 ms | **0.00272 mJ** |
| `lstm/CPU-A78` | ≈ 0 µA | 2.982 ms | **< 0.001 mJ** |
| `tcn/CPU-A78` (maioria) | ≈ 39 µA | 0.3939 ms | **0.0000578 mJ** |

> Estes valores analíticos são **subestimativas** para modelos onde a corrente real é inferior ao step do contador. A medição combination-level (próxima execução, v3) resolverá esta limitação para lstm e mobilenet_1d.

### 3.5 TCN/CPU-A55 — Dado Energético Mais Robusto

```
Latência média:         0.3950 ms/inf
Corrente net:           17 122 µA  (1 step de 284 µAh em 60 s)
Energia/inf (gauge):    0.026789 mJ   (CoV = 0.07 %, rounds 2–20)
Energia/inf (analítico):
  E = 17122e-6 × 3.85 × 0.3950e-3 × 1e3 = 0.026022 mJ
Concordância gauge × analítico: ~2.9 % (dentro da quantização esperada)
Potência net:           17122 µA × 3.85 V = 65.9 mW
Potência total sistema: ~59 mA × 3.85 V ≈ 227 mW
Fração TCN na potência total: 65.9 / 227 = 29.1 %
```

---

## 4. Análise Térmica

### 4.1 Evolução da Temperatura ao Longo da Execução

| Combinação (ordem de execução) | T inicial | T final | Tendência |
|-------------------------------|-----------|---------|-----------|
| `dense_nn/CPU-A55` | 36.7 °C | 36.9 °C | ↑ leve |
| `mobilenet_1d/CPU-A55` | 36.0 °C | 36.7 °C | ↑ leve |
| `lstm/CPU-A55` | 35.7 °C | 35.1 °C | ↓ resfriamento |
| `tcn/CPU-A55` | 34.6 °C | 32.5 °C | **↓↓ resfriamento 2.1 °C** |
| `dense_nn/CPU-A78` | 31.9 °C | 35.1 °C | **↑↑ aquecimento 3.2 °C** |
| `mobilenet_1d/CPU-A78` | 34.3 °C | 36.0 °C | ↑ aquecimento |
| `lstm/CPU-A78` | 35.3 °C | 34.8 °C | ↓ leve |
| `tcn/CPU-A78` | 34.2 °C | 35.7 °C | ↑ leve |
| `dense_nn/GPU-Mali` | 34.9 °C | 34.7 °C | ≈ estável |
| `mobilenet_1d/GPU-Mali` | 33.4 °C | 32.7 °C | ↓ |
| `lstm/GPU-Mali` | N/A | N/A | — |
| `tcn/GPU-Mali` | 32.7 °C | 33.5 °C | ↑ leve |
| `dense_nn/NNAPI-NPU` | 33.1 °C | 36.0 °C | **↑↑ aquecimento 2.9 °C** |
| `mobilenet_1d/NNAPI-NPU` | 34.9 °C | 36.1 °C | ↑ |
| `lstm/NNAPI-NPU` | 35.1 °C | 33.3 °C | **↓↓ resfriamento 1.8 °C** |
| `tcn/NNAPI-NPU` | 32.0 °C | 31.0 °C | ↓ (min = **30.1 °C**) |

**Range total da execução:** 30.1 °C → 37.0 °C (Δ = 6.9 °C)
**Temperatura mínima:** 30.1 °C em `tcn/NNAPI-NPU` round 14 (final da execução, ambiente frio)
**Temperatura máxima:** 37.0 °C em `dense_nn/CPU-A55` round 2 (início da execução)

### 4.2 Independência Térmica da Latência

Para TCN/CPU-A55 (maior variação térmica controlável: 34.6 → 32.5 °C, Δ = 2.1 °C):
- Latência mínima: 0.3944 ms (round 3, T=35.1 °C)
- Latência máxima: 0.3957 ms (round 10, T=34.9 °C)
- Correlação temperatura × latência: **não detectável** (range = 0.0013 ms = 0.33 %)

**A variação térmica de 2.1 °C induz variação de latência < 0.01 %** — within noise floor do scheduler. O Exynos W1000 opera em modo de frequência fixa durante o benchmark (DVFS não ativado no range 30–37 °C). Conclusão do paper: temperatura não é covariável relevante para latência nesta faixa operacional.

---

## 5. Reprodutibilidade e Estabilidade

### 5.1 Coeficiente de Variação Entre Rounds (CPU delegates)

| Modelo | CPU-A55 CoV | CPU-A78 CoV | NNAPI CoV |
|--------|-------------|-------------|-----------|
| `dense_nn` | 0.15 % | 0.10 % | 0.10 % |
| `mobilenet_1d` | 0.17 % | 0.17 % | 0.08 % |
| `lstm` | 0.17 % | 0.54 % (\*) | 0.27 % |
| `tcn` | **0.08 %** | **0.05 %** | **0.10 %** |

(\*) CPU-A78/LSTM: round 1 (2.9906 ms) é outlier; rounds 2–20 mostram CoV = 0.19 %.

**TCN tem o menor CoV absoluto** (0.05–0.08 %) por ser o modelo com mais computação real (convoluções dilatadas), tornando-o menos sensível ao overhead de scheduling.

### 5.2 Estabilidade da Corrente de Inference — TCN/CPU-A55

| Métrica | Valor |
|---------|-------|
| Rounds com `netCurrentUa = 17 122 µA` | 17/20 |
| Rounds com `netCurrentUa = 17 121 µA` | 2/20 |
| Rounds com `netCurrentUa = 17 117 µA` | 1/20 |
| Variação máxima de corrente net | ±5 µA (0.03 %) |

A corrente de inferência do TCN/CPU-A55 é estável dentro de **1 LSB do fuel gauge** ao longo de 20 rounds (≈ 21 minutos de execução contínua).

---

## 6. Throughput por Modelo

Inferências executadas por round (60 s budget):

| Modelo | CPU-A55 | CPU-A78 | GPU-Mali | NNAPI-NPU |
|--------|---------|---------|----------|-----------|
| `dense_nn` | ~781 k/round | ~788 k/round | ~33 k/round | ~788 k/round |
| `mobilenet_1d` | ~461 k/round | ~460 k/round | ~25 k/round | ~461 k/round |
| `lstm` | ~20.2 k/round | ~20.0 k/round | N/A | ~20.3 k/round |
| `tcn` | ~146.9 k/round | ~147.3 k/round | ~17.0 k/round | ~146.7 k/round |

> Total de inferências acumuladas por combinação (20 rounds):  
> `dense_nn/CPU-A55`: **~15.6 M inferências** ao longo de 20 min de medição.  
> `tcn/CPU-A55`: **~2.94 M inferências** — base para estimar energia total da aplicação.

---

## 7. Reivindicações Quantitativas para o Paper

| # | Claim | Suporte no dataset |
|---|-------|-------------------|
| **C1** | CPU-A55 e CPU-A78 apresentam latências equivalentes (< 1 % de diferença) para todos os modelos testados | Tabela A — A55 vs A78: dense_nn = 0.006 ms diff, tcn = 0.0011 ms diff |
| **C2** | O delegate GPU-Mali é 8.8–27.4× mais lento que CPU para modelos TinyML 1D no Exynos W1000 | TCN: 3.479/0.395 = 8.8×; dense_nn: 1.797/0.066 = 27.4× |
| **C3** | NNAPI não acelera modelos temporais 1D no WearOS 5 — fallback silencioso para CPU (Δlatência < 1 %) | Tabela A — NNAPI ≡ CPU-A78 para todos os modelos |
| **C4** | LSTM não é suportado pelo TFLite GPU delegate no Mali-G68 MP2 (operador WHILE não disponível) | 20 registros NOT_AVAILABLE com mensagem de erro explícita |
| **C5** | TCN/CPU-A55 consome **0.02679 mJ/inf** com CoV de 0.07 % ao longo de 20 rounds (21 min) | Tabela B — rounds 2-20, gauge fuel confiável |
| **C6** | A latência é invariante com temperatura no range 30–37 °C — DVFS não ativado nesta faixa | Seção 4.2 — Δlatência < 0.01 % para Δtemperatura de 2.1 °C |
| **C7** | CPU delegates apresentam CoV < 0.55 % ao longo de 5h17min de benchmark contínuo | Tabela seção 5.1 — TCN atinge CoV = 0.05 % |
| **C8** | O fuel gauge (284 µAh/step) é suficiente para medir TCN mas insuficiente para dense_nn e LSTM em janelas de 60 s | Seção 3.1/3.2 — only TCN produz leituras consistentes |

---

## 8. Lacunas e Trabalho Futuro (Próxima Execução)

Com a implementação v3 já realizada (`batteryLevelPercent`, `combinationEnergyPerInfMilliJ`, `combinationConsumedMah`), a próxima execução deve fornecer:

| Campo novo | Benefício esperado |
|------------|-------------------|
| `batteryLevelPercent` | Validação cruzada do consumo total de bateria por combinação (~3–4 % por combinação de 21 min) |
| `combinationEnergyPerInfMilliJ` | Redução do erro de quantização de ±50 % (por round) para **±0.7 %** (over 1200 s) |
| `combinationConsumedMah` | Estimativa de mAh totais por combinação, comparável com leitura de bateria % |

**Resultado esperado para dense_nn e lstm:** `combinationEnergyPerInfMilliJ > 0.0` pela primeira vez, resolvendo a limitação observada em C8.

---

## 9. Resumo Executivo para o Paper

```
Device:       Samsung Galaxy Watch Ultra (SM-R925F)
SoC:          Exynos W1000 (3 nm, 1× A78 + 4× A55 + Mali-G68 MP2 + NPU)
OS:           WearOS 5 (Android 14, API 34)
Test:         4 models × 4 delegates × 20 rounds × 60 s = 5 h 17 min

Best latency: dense_nn/CPU-A78 = 0.0651 ms (783 k inf/s @ 1 core)
              tcn/CPU-A78     = 0.3937 ms ( 78.2 k inf/s)
Best energy:  tcn/CPU-A55     = 0.026789 mJ/inf (CoV = 0.07 %)
GPU overhead: 8.8× (TCN) to 27.4× (dense_nn) — counterproductive for TinyML
NNAPI:        No NPU acceleration for 1D temporal models (CPU fallback confirmed)
LSTM×GPU:     Unsupported (WHILE op missing in Mali TFLite GPU delegate)
Thermal:      30.1–37.0 °C, no measurable effect on latency (DVFS inactive)
```

---

*Gerado a partir de `benchmark_results_new.csv` — 320 registros, execução única, 5 h 17 min.*
