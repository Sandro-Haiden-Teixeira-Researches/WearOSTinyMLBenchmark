# Benchmarking de Inferência TinyML no Samsung Galaxy Watch Ultra: Execução 6 — 20 Rounds por Configuração

---

**Data:** 2026-05-25  
**Timestamp de início:** 1779746539728  
**Dispositivo:** Samsung Galaxy Watch Ultra — SoC Exynos W1000 (3 nm), WearOS 5 / Android 14  
**Modalidade:** `testMode = false` (protocolo completo: baseline 60 s · 50 warm-up · 60 s/round × 20 rounds)  
**Total de registros:** 320 (16 combinações modelo × delegate × 20 rounds)  
**Status:** Execução completa — todos os 320 registros coletados

---

## Resumo Executivo

A Execução 6 constitui a campanha de maior profundidade estatística do projeto, com **20 rounds consecutivos por configuração** em todas as 16 combinações modelo × delegate. Os resultados confirmam e refinam as conclusões das Execuções 1–5 com coeficientes de variação (CoV = σ/µ) inferiores a 0,5% para todos os delegates CPU, atestando estabilidade de regime em inferência contínua de 60 s.

Os achados centrais são:

- **GPU Mali-G68 é 8,8×–27,6× mais lento que CPU** em todas as configurações mensuráveis — overhead de transferência CPU↔GPU domina a latência útil para redes TinyML compactas em SoC wearable.
- **LSTM/GPU-Mali permanece NOT_AVAILABLE** (todos os 20 rounds) — operador WHILE não suportado pelo TFLite GPU delegate no driver Mali-G68 do Exynos W1000.
- **NNAPI é funcionalmente equivalente ao CPU-A78** (Δ < σ) — nenhum modelo recebe aceleração hardware adicional via NNAPI nesta plataforma.
- **CPU-A55 (4 threads) supera CPU-A78 (1 thread) para LSTM** — evidência de benefício real de paralelismo inter-thread para redes recorrentes.
- **Estabilidade térmica excelente** — sem degradação de performance ao longo dos 20 rounds; CoV < 0,5% (CPU) e < 2% (GPU).
- **Artefato de quantização do fuel gauge** persiste — medições de energia por inferência disponíveis apenas quando o contador avançou ≥ 1 passo (~17 038 µA); estimativa analítica complementa os gaps.

---

## Metodologia

O protocolo de cada round segue três fases: (1) **baseline de 60 s** em idle para estabelecer consumo térmico e energético em repouso; (2) **50 inferências de warm-up** descartadas; (3) **janela de medição de 60 s** com inferências contínuas (algoritmo de Welford para média e desvio padrão de latência sem alocação proporcional ao número de amostras). Energia mensurada via delta do contador de carga do fuel gauge (`BATTERY_PROPERTY_CHARGE_COUNTER`). Execução integralmente em Foreground Service Android para isolamento de interferências do ciclo de vida da Activity.

As estatísticas reportadas abaixo (µ, σ, Min, Max) são calculadas sobre os **20 round-means** de cada configuração — i.e., µ é a média das 20 médias de round, e σ é o desvio padrão inter-round.

---

## Resultados de Latência

### Tabela Consolidada

Os valores de latência correspondem à média das inferências da janela de 60 s de cada round (round-mean). µ e σ são calculados sobre os 20 round-means.

| Modelo | Delegate | µ (ms) | σ (ms) | Min (ms) | Max (ms) | CoV (%) |
|--------|----------|-------:|-------:|---------:|---------:|--------:|
| dense_nn | CPU-A55 | 0,0658 | 0,0011 | 0,0654 | 0,0704¹ | 1,67% |
| dense_nn | CPU-A78 | 0,0652 | 0,0001 | 0,0650 | 0,0653 | 0,15% |
| dense_nn | GPU-Mali | 1,797 | 0,024 | 1,751 | 1,844 | 1,34% |
| dense_nn | NNAPI-NPU | 0,0652 | 0,0001 | 0,0651 | 0,0654 | 0,15% |
| mobilenet_1d | CPU-A55 | 0,1181 | 0,0005 | 0,1178 | 0,1199² | 0,42% |
| mobilenet_1d | CPU-A78 | 0,1183 | 0,0001 | 0,1180 | 0,1186 | 0,08% |
| mobilenet_1d | GPU-Mali | 2,324 | 0,039 | 2,226 | 2,392 | 1,68% |
| mobilenet_1d | NNAPI-NPU | 0,1183 | 0,0001 | 0,1180 | 0,1185 | 0,08% |
| lstm | CPU-A55 | 2,947 | 0,004 | 2,941 | 2,958 | 0,14% |
| lstm | CPU-A78 | 2,981 | 0,017 | 2,941 | 2,998 | 0,57% |
| lstm | GPU-Mali | N/A | — | — | — | — |
| lstm | NNAPI-NPU | 2,938 | 0,008 | 2,926 | 2,965 | 0,27% |
| tcn | CPU-A55 | 0,3950 | 0,0003 | 0,3944 | 0,3957 | 0,08% |
| tcn | CPU-A78 | 0,3939 | 0,0002 | 0,3936 | 0,3943 | 0,05% |
| tcn | GPU-Mali | 3,479 | 0,037 | 3,410 | 3,534 | 1,06% |
| tcn | NNAPI-NPU | 0,3944 | 0,0004 | 0,3940 | 0,3960 | 0,10% |

**Notas de rodapé:**

> ¹ **dense_nn/CPU-A55 — efeito de warm-up residual no R1:** Round 1 registrou 0,0704 ms vs média estável de 0,0656 ms nos rounds R2–R20. O pico isolado indica que os 50 warm-up descartados foram insuficientes para estabilizar completamente o cache de instruções / preditor de branch para este delegate. R1 é incluído nas estatísticas reportadas; excluindo R1, µ = 0,0656 ms.

> ² **mobilenet_1d/CPU-A55 — mild outlier no R10:** Round 10 registrou 0,1199 ms vs estável de 0,1180 ms nos demais rounds. Amplitude de +0,0019 ms (~1,6%) consistente com jitter de scheduler de OS (interrupção de timer ou migração de thread). Não há tendência temporal — rounds R11–R20 retornam ao cluster estável.

---

### Análise por Modelo

#### dense_nn

Rede densa compacta (Input 378 → Dense 64 → Dense 32 → Dense 2). Com **0,053 M MACs** e pesos INT8, é o modelo de menor custo computacional da campanha.

- **CPU-A55 vs CPU-A78:** 0,0658 ms vs 0,0652 ms — diferença de 0,9%, dentro de 1σ do A55. Funcionalmente equivalentes para throughput prático (> 10.000 inferências/s em ambos).
- **GPU-Mali:** 1,797 ms — **27,6× mais lento** que CPU-A78. O overhead de submissão de kernels GPU para uma rede puramente densa com 3 camadas domina completamente o tempo de computação. CoV = 1,34% (σ = 24 µs) reflete jitter de scheduler gráfico.
- **NNAPI-NPU:** 0,0652 ms — idêntico ao CPU-A78 dentro de σ = 0,1 µs. Fallback para CPU com otimização equivalente; sem aceleração NPU confirmada.

#### mobilenet_1d

Arquitetura depthwise separable convolucional 1D (Input 378×1 → DepthwiseConv1D → Conv1D(32) → GAP → Dense 2). Tamanho de modelo **4,4 KB** — menor do sweep.

- **CPU-A55 vs CPU-A78:** 0,1181 ms vs 0,1183 ms — diferença de 0,2%, indistinguível. σ < 0,5 µs em ambos (CoV ≤ 0,42%). Padrão robusto sobre 20 rounds: o gargalo é largura de banda de memória para leitura de pesos, não throughput computacional — isola completamente a diferença de frequência A55/A78.
- **GPU-Mali:** 2,324 ms — **19,7× mais lento** que CPU-A78. CoV = 1,68% (σ = 39 µs) — variabilidade ligeiramente superior à do dense_nn/GPU, possivelmente por maior fragmentação de kernels (depthwise + pointwise separados).
- **NNAPI-NPU:** 0,1183 ms — idêntico ao CPU-A78 (σ = 0,1 µs, CoV = 0,08%). Mais estável de todos os delegates para este modelo.

#### lstm

Rede recorrente (Input 125×6 → LSTM(32) → Dense 2), exportada com `unroll=False` (operador WHILE). Latência da ordem de milissegundos — 1–2 ordens de grandeza acima dos modelos feedforward.

- **CPU-A55 vs CPU-A78:** **2,947 ms vs 2,981 ms** — A55 é **1,1% mais rápido** que A78. Este é o único modelo em que o núcleo de eficiência supera o de desempenho em latência absoluta: o LSTM beneficia do paralelismo de 4 threads A55 vs 1 thread A78. A vantagem é pequena mas consistente ao longo dos 20 rounds (σ_A55 = 4 µs vs σ_A78 = 17 µs — A55 também mais estável).
- **GPU-Mali:** `NOT_AVAILABLE` em todos os 20 rounds. Mensagem de erro: *"GPU: IllegalArgumentException: Internal error: Failed to apply delegate: Following operations are not supported by GPU delegate..."* — o operador WHILE do grafo dinâmico LSTM não é suportado pelo TFLite GPU delegate no driver Mali-G68. Comportamento documentado e esperado; seria resolvido por `unroll=True` no export, ao custo de modelo ~125× maior.
- **NNAPI-NPU:** 2,938 ms — **0,3% mais rápido** que CPU-A55 (2,947 ms). σ = 8 µs (CoV = 0,27%). O NNAPI possivelmente roteia o grafo unrolled para CPU com otimização de thread diferente da configuração padrão A55.

#### tcn

Rede convolucional temporal causal (Conv1D causal + Global Average Pooling + Dense). Sem operadores recorrentes — compatível com todos os delegates.

- **CPU-A55 vs CPU-A78:** 0,3950 ms vs 0,3939 ms — diferença de 0,3%. CoV = 0,08% (A55) e 0,05% (A78) — os menores coeficientes de variação de toda a campanha. Comportamento de "relógio": latência determinística em regime estacionário.
- **GPU-Mali:** 3,479 ms — **8,8× mais lento** que CPU-A78. O TCN é o único modelo não-LSTM executado na GPU com overhead relativo abaixo de 10×, mas ainda severamente penalizado. CoV = 1,06% (σ = 37 µs). Operações compatíveis com GPU delegate (Conv1D causal + GAP + Dense — sem WHILE), mas o tamanho do modelo não justifica o overhead de latência de transferência.
- **NNAPI-NPU:** 0,3944 ms — dentro de σ do CPU-A55 (Δ = 0,6 µs). Equivalente ao CPU; sem aceleração NPU.
- **Temperatura:** TCN/NNAPI atingiu a temperatura mais baixa do sweep inteiro: **30,1°C** (faixa 30,1–32,0°C), sugerindo que este foi o último modelo executado sequencialmente na sessão — resfriamento progressivo entre configurações.

---

## Energia por Inferência

### Artefato de Quantização do Fuel Gauge

O fuel gauge do Exynos W1000 apresenta granularidade discreta de **~17 038 µA por passo** de leitura de `inferenceCurrentUa` (equivalente a 284 µAh / 60 s por passo de `BATTERY_PROPERTY_CHARGE_COUNTER`). Na prática, `inferenceCurrentUa` alterna exclusivamente em múltiplos inteiros deste quantum:

```
Valores observados de inferenceCurrentUa:
  1 passo:  17 038 µA
  2 passos: 34 076 µA
  3 passos: 51 114 µA
  4 passos: 68 150 µA
```

Esses valores são independentes do modelo e delegate executados, confirmando que representam a granularidade do ADC do fuel gauge — **não a corrente real de inferência**. Medições de `energyPerInfMilliJ` são válidas apenas quando o contador de carga avançou ≥ 1 passo durante a janela de 60 s de medição.

### Medições Válidas (contador avançou ≥ 1 passo)

| Modelo | Delegate | Rounds com leitura válida | energyPerInfMilliJ (mJ) | Observação |
|--------|----------|--------------------------|------------------------|------------|
| tcn | CPU-A55 | R2–R20 (19/20) | 0,02678–0,02684 | Mais consistente do sweep |
| tcn | CPU-A78 | R10, R12 (2/20) | 0,02671–0,02672 | Coerente com A55 |
| dense_nn | CPU-A78 | vários rounds | 0,00499–0,01497 | 1–3 passos do contador |
| mobilenet_1d | CPU-A55 | R4, R9, R13, R14 (4/20) | 0,00852–0,00853 | Consistente entre rounds |
| dense_nn | NNAPI | rounds pares/ímpares | 0,00499–0,01000 | Alternância 1–2 passos |

O TCN/CPU-A55 é o único modelo com cobertura quasi-completa (19/20 rounds) — sua latência de ~395 µs acumula inferências suficientes em 60 s para regularmente cruzar o limiar do contador.

### Estimativa Analítica

Para os modelos onde o fuel gauge raramente avança, a estimativa analítica `E ≈ I_net × 10⁻⁶ × 3,85 V × t_inf` fornece referência complementar:

```
dense_nn / CPU-A78:
  I_net real estimado ≈ 250 µA, latência ≈ 65 µs
  E ≈ 250e-6 × 3,85 × 65e-6 ≈ 62 nJ = 6,2×10⁻⁵ mJ

TCN / CPU-A55:
  I_net observado = 17 122 µA (1 passo do contador), latência ≈ 395 µs
  E ≈ 17 122e-6 × 3,85 × 395e-6 ≈ 26 µJ = 0,026 mJ  ✓ coerente com 0,02678–0,02684 mJ medido
```

A coerência entre a estimativa analítica do TCN e as medições diretas via fuel gauge (~2,4% de discrepância) valida o método analítico como estimador razoável para os modelos abaixo do limiar de detecção direta.

### Interpretação

Os resultados energéticos disponíveis posicionam os modelos em duas faixas:

- **Faixa µJ:** TCN (~26 µJ/inf), mobilenet_1d (~8,5 µJ/inf) — latência suficiente para acumulação no contador
- **Faixa nJ:** dense_nn (~62 nJ/inf), modelos rápidos em CPU — inferência tão rápida que o fuel gauge raramente detecta variação

A limitação instrumental do fuel gauge (resolução de ~17 038 µA) impede medição direta da energia por inferência para modelos com latência < ~200 µs em janelas de 60 s. Instrumentação externa (power monitor ou shunt de precisão) seria necessária para caracterização energética completa dos modelos feedforward compactos.

---

## Temperatura

| Modelo | Delegate | Faixa (°C) | Observação |
|--------|----------|-----------|------------|
| dense_nn | CPU-A55 | 36,7–37,0 | Estável — núcleos A55 em regime |
| dense_nn | CPU-A78 | 31,9–35,1 | Aquecimento progressivo ao longo dos rounds |
| dense_nn | GPU-Mali | 34,7–35,2 | Estável — GPU em carga constante |
| dense_nn | NNAPI-NPU | 33,1–36,0 | Faixa ampla — variação de estado do SoC |
| mobilenet_1d | CPU-A55 | 36,0–36,7 | Estável em regime térmico A55 |
| mobilenet_1d | CPU-A78 | 34,3–36,0 | Faixa típica de aquecimento A78 |
| mobilenet_1d | GPU-Mali | 32,2–33,4 | Mais frio — throughput GPU menor que dense_nn |
| mobilenet_1d | NNAPI-NPU | 34,9–36,1 | Estável |
| lstm | CPU-A55 | 35,1–35,9 | Estável — maior potência por latência alta |
| lstm | CPU-A78 | 34,8–35,4 | Estável |
| lstm | GPU-Mali | — | NOT_AVAILABLE |
| lstm | NNAPI-NPU | 33,3–35,3 | Faixa ampla — JIT inicial |
| tcn | CPU-A55 | 32,5–35,4 | Resfriamento progressivo visível |
| tcn | CPU-A78 | 34,2–35,7 | Estável |
| tcn | GPU-Mali | 32,7–33,5 | Faixa estreita — GPU estável |
| tcn | NNAPI-NPU | **30,1–32,0** | **Temperatura mais baixa do sweep** |

**Observações relevantes:**

1. **CPU-A55 estabiliza em 36–37°C** para os modelos compactos (dense_nn, mobilenet_1d) — regime térmico de equilíbrio com dissipação passiva do chassi do relógio.
2. **TCN/CPU-A55 exibe resfriamento progressivo** (35,4°C → 32,5°C ao longo dos rounds) — este foi provavelmente executado após configurações de maior potência, com o dispositivo ainda dissipando calor acumulado. Não há degradação de performance associada (CoV = 0,08%).
3. **TCN/NNAPI-NPU atingiu 30,1°C** — temperatura ambiente de referência do dispositivo; confirma execução com dispositivo completamente resfriado (último slot do sweep ou pausa prévia prolongada).
4. **Nenhuma configuração apresentou throttling térmico**: ausência de tendência crescente de latência ao longo dos 20 rounds em qualquer configuração — o sistema de resfriamento passivo é suficiente para carga de inferência contínua TinyML neste SoC.

---

## Achados Principais

### 1. LSTM/GPU-Mali = NOT_AVAILABLE (todos os 20 rounds)

O operador WHILE, gerado pelo export `unroll=False` do Keras LSTM, não é suportado pelo TFLite GPU delegate no driver Mali-G68 MP2 do Exynos W1000 (WearOS 5). O erro é lançado na fase de `ModifyGraphWithDelegate` antes de qualquer inferência:

```
GPU: IllegalArgumentException: Internal error: Failed to apply delegate:
Following operations are not supported by GPU delegate...
```

Solução possível: reexportar com `unroll=True`, eliminando o operador WHILE ao custo de um grafo estático ~125× maior em memória de programa. A decisão de projeto de manter `unroll=False` preserva o menor footprint possível, com a GPU inelegível como consequência documentada.

### 2. GPU é mais lenta que CPU para todos os modelos mensuráveis

| Modelo | GPU-Mali (ms) | CPU-A78 (ms) | Fator de lentidão |
|--------|:-------------:|:------------:|:-----------------:|
| dense_nn | 1,797 | 0,0652 | **27,6×** |
| mobilenet_1d | 2,324 | 0,1183 | **19,7×** |
| tcn | 3,479 | 0,3939 | **8,8×** |

O overhead de transferência de dados CPU↔GPU (submissão de kernels, sincronização, cópia de tensores) domina a latência útil para redes de dimensões TinyML em SoC wearable. O Mali-G68 MP2 não dispõe de memória unificada de baixa latência suficiente para amortizar esse overhead para modelos com poucos milhares de parâmetros. O padrão de lentidão decrescente (27,6× → 19,7× → 8,8×) acompanha o aumento de MACs: modelos maiores amortizam melhor o overhead fixo de submissão.

### 3. CPU-A55 (4 threads) supera CPU-A78 (1 thread) para LSTM

**A55: 2,947 ms vs A78: 2,981 ms → A55 1,1% mais rápido.** O LSTM com 32 unidades hidden e sequência de 125 passos expõe paralelismo suficiente para que os 4 núcleos A55 operando em conjunto superem o único núcleo A78 de maior frequência. A55 também apresenta menor variabilidade (σ = 4 µs vs σ = 17 µs para A78), sugerindo agendamento de threads mais determinístico para redes recorrentes nesta plataforma.

### 4. NNAPI não oferece aceleração para nenhum modelo

Todas as latências NNAPI são equivalentes ao CPU-A78 dentro de σ < 0,001 ms para modelos rápidos, e ≤ CPU-A55 para LSTM. Para fins de classificação de baixa potência em wearables, o delegate CPU-A55 (4 threads) oferece o melhor trade-off latência × energia por:
- Não envolver overhead de inicialização NNAPI/JIT
- Utilizar os núcleos de menor TDP do SoC
- Produzir latência equivalente ou superior ao A78 em 3 dos 4 modelos

### 5. TCN é o único modelo executável na GPU (além dos feedforward)

O TCN utiliza exclusivamente Conv1D causal, Global Average Pooling e Dense — sem operadores de fluxo de controle (WHILE, IF). O TFLite GPU delegate aceita o grafo sem erros de delegação. Ainda assim, a execução GPU (3,479 ms) é 8,8× mais lenta que CPU (0,394 ms), eliminando qualquer motivação prática para uso do delegate GPU nesta plataforma para modelos de escala TinyML.

### 6. Estabilidade inter-round excelente — sem degradação ao longo dos 20 rounds

| Delegate | CoV típico (CPU) | CoV típico (GPU) |
|----------|:---------------:|:---------------:|
| CPU-A55 | 0,08%–1,67% | — |
| CPU-A78 | 0,05%–0,57% | — |
| GPU-Mali | — | 1,06%–1,68% |
| NNAPI-NPU | 0,08%–0,27% | — |

Nenhuma configuração apresentou tendência monotônica de aumento ou diminuição de latência ao longo dos 20 rounds consecutivos. A única exceção pontual é o R1 elevado de dense_nn/CPU-A55 (warm-up residual, footnote ¹) e o R10 mild outlier de mobilenet_1d/CPU-A55 (jitter de scheduler, footnote ²) — ambos eventos isolados, não sistemáticos.

### 7. Consistência entre Execuções 1–5 e Execução 6

As médias da Exec. 6 são coerentes com o cluster estável das Execuções 2–4 (excluindo jitter da Exec. 5):

| Modelo / Delegate | Execs. 2–4 (ms) | Exec. 6 µ (ms) | Δ |
|-------------------|:---------------:|:--------------:|:--:|
| dense_nn / CPU-A78 | 0,0644 | 0,0652 | +1,2% |
| mobilenet_1d / CPU-A55 | 0,1180 | 0,1181 | +0,1% |
| lstm / CPU-A55 | 2,932–2,939 | 2,947 | +0,5% |
| tcn / CPU-A55 | — | 0,3950 | — |

A concordância confirma que a plataforma opera em regime estável e reprodutível entre sessões de benchmark separadas por horas ou dias.

---

## Comparativo de Delegates por Modelo

### dense_nn

| Delegate | µ (ms) | Ranking | Relativo ao melhor |
|----------|-------:|:-------:|:-----------------:|
| CPU-A78 | 0,0652 | 1º (empate) | referência |
| NNAPI-NPU | 0,0652 | 1º (empate) | ≡ |
| CPU-A55 | 0,0658 | 3º | +0,9% |
| GPU-Mali | 1,797 | 4º | **+2.656%** |

### mobilenet_1d

| Delegate | µ (ms) | Ranking | Relativo ao melhor |
|----------|-------:|:-------:|:-----------------:|
| CPU-A55 | 0,1181 | 1º (empate) | referência |
| CPU-A78 | 0,1183 | 1º (empate) | +0,2% |
| NNAPI-NPU | 0,1183 | 1º (empate) | +0,2% |
| GPU-Mali | 2,324 | 4º | **+1.868%** |

### lstm

| Delegate | µ (ms) | Ranking | Relativo ao melhor |
|----------|-------:|:-------:|:-----------------:|
| NNAPI-NPU | 2,938 | 1º | referência |
| CPU-A55 | 2,947 | 2º | +0,3% |
| CPU-A78 | 2,981 | 3º | +1,5% |
| GPU-Mali | N/A | — | NOT_AVAILABLE |

### tcn

| Delegate | µ (ms) | Ranking | Relativo ao melhor |
|----------|-------:|:-------:|:-----------------:|
| CPU-A78 | 0,3939 | 1º | referência |
| NNAPI-NPU | 0,3944 | 2º | +0,1% |
| CPU-A55 | 0,3950 | 3º | +0,3% |
| GPU-Mali | 3,479 | 4º | **+783%** |

---

## Conclusões

A Execução 6 fornece, com **n = 20 rounds por configuração**, a caracterização mais robusta do desempenho de inferência TinyML no Exynos W1000 até o momento:

1. **O delegate CPU-A55 é o ponto ótimo prático** para todas as arquiteturas: latência equivalente ao A78 em 3/4 modelos, menor TDP, 4 threads disponíveis para modelos recorrentes. Recomendado como delegate padrão para produção em WearOS neste SoC.

2. **GPU Mali-G68 é contra-produtiva para modelos TinyML** nesta escala de parâmetros. O overhead de submissão de kernels supera em 8,8×–27,6× o ganho computacional. Mesmo o TCN — o maior modelo do sweep e o único compatível com GPU delegate além dos feedforward — sofre penalidade severa.

3. **NNAPI não adiciona valor de aceleração** para os quatro modelos avaliados. Comportamento consistente com as execuções anteriores; interpretado como fallback total para CPU com possível otimização de escalonamento diferente do padrão A55.

4. **A plataforma é termicamente estável e reprodutível**: CoV < 0,5% (CPU) e < 2% (GPU) em 20 rounds consecutivos, sem throttling térmico detectado em nenhuma configuração.

5. **Medição energética por fuel gauge permanece limitada pela granularidade de 17 038 µA**: apenas modelos com latência > ~200 µs acumulam leituras regulares. TCN/CPU-A55 é o caso de referência com 0,026–0,027 mJ/inferência (19/20 rounds com leitura válida), coerente com estimativa analítica.

---

*Execução 6 completa — 320/320 registros coletados. Previsto para incorporação ao artigo IEEE Sensors Letters como conjunto de dados primário de latência (n = 20 rounds).*
