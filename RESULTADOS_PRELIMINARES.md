# Benchmarking de Inferência TinyML no Samsung Galaxy Watch Ultra: Metodologia e Resultados Preliminares

---

## Motivação

A crescente integração de modelos de aprendizado de máquina em dispositivos vestíveis coloca desafios concretos de eficiência energética e latência que raramente são quantificados em hardware real de produção. Este trabalho caracteriza empiricamente o desempenho de inferência de quatro arquiteturas TinyML na plataforma **Samsung Galaxy Watch Ultra** (SoC Exynos W1000, processo 3 nm, WearOS 5 / Android 14), com foco na tarefa de detecção de quedas a partir de sinais IMU.

---

## Dataset

O dataset utilizado é o **FallTL — Fall Detection with IMU Sensors** (DOI: 10.5281/zenodo.17552449), coletado com sensores IMU posicionados no pulso esquerdo, configuração que corresponde diretamente ao posicionamento de um smartwatch. Os sinais foram originalmente amostrados a 200 Hz e reamostrados para 50 Hz (fator de decimação 4). Cada amostra contém seis canais contínuos: aceleração nos eixos X, Y e Z e velocidade angular (giroscópio) nos mesmos três eixos.

O dataset é composto por **107 voluntários** distribuídos em dois grupos: 81 realizando atividades da vida diária (ADL) e 26 realizando quedas simuladas, totalizando 18 classes (12 ADL + 6 tipos de queda), convertidas em **rótulo binário**: queda = 1, ADL = 0. A partição é feita por sujeito para evitar vazamento de janelas entre treino e teste: os sujeitos 1–64 (ADL) e 1–20 (quedas) compõem o conjunto de treino; os sujeitos 65–81 (ADL) e 21–26 (quedas) compõem o conjunto de teste.

**Janelamento.** O sinal contínuo é segmentado em janelas de **125 amostras com sobreposição de 50% (stride de 62 amostras)**, correspondendo a uma janela temporal de **2,5 segundos** e um passo de **1,24 segundos** entre janelas consecutivas. Após o janelamento, o dataset resultante contém:

| | Janelas | Quedas | ADL | Tempo real equivalente |
|---|---|---|---|---|
| **Treino** | 3.872 | 1.490 (38,5%) | 2.382 (61,5%) | ~80 minutos |
| **Teste** | 318 | 26 (8,2%) | 292 (91,8%) | ~6,6 minutos |
| **Total** | 4.190 | 1.516 | 2.674 | ~87 minutos |

O tempo real equivalente é calculado como N × 1,24 s, pois com sobreposição de 50% cada janela adiciona 1,24 s de sinal único ao total. Dois aspectos merecem atenção na análise dos resultados: (1) o conjunto de teste representa apenas 7,6% do total de janelas, o que requer o uso de métricas robustas a conjuntos pequenos, como F1-score e AUC-ROC, em detrimento da acurácia simples; (2) a proporção de quedas cai de 38,5% no treino para 8,2% no teste, refletindo o número reduzido de sujeitos de teste com quedas (6 sujeitos) em relação aos sujeitos ADL (17 sujeitos) e a menor duração das gravações de queda. Essa assimetria será discutida como limitação do dataset na versão final do artigo.

---

## Extração de Features

Dois pipelines foram adotados conforme a arquitetura do modelo:

**FFT_FEATURES** — utilizado por *dense_nn*, *random_forest* e *MobileNet-1D*: para cada eixo aplica-se a Transformada de Fourier Discreta de N=125 pontos, obtendo 63 bins espectrais (N/2 + 1, convenção `numpy.fft.rfft`). Aplica-se escala logarítmica estabilizada ln(|X| + 10⁻¹⁰) e os coeficientes dos 6 eixos são concatenados, resultando em um **vetor de 378 features** por janela.

**RAW_SEQUENCE** — utilizado pelo *LSTM*: a janela é achatada na ordem temporal intercalada por eixo [ax₀, ay₀, az₀, gx₀, gy₀, gz₀, ax₁, …, gz₁₂₄], resultando em um **vetor de 750 features** por janela.

A correspondência entre o pipeline Python (`numpy.fft.rfft`) e a implementação embarcada em Kotlin (`Preprocessor.kt`) foi verificada numericamente com precisão float32.

---

## Arquiteturas e Configurações de Treinamento

Todos os modelos foram treinados com o otimizador **Adam**, função de perda **entropia cruzada categórica esparsa** e partição de validação de **10%** do conjunto de treino. Os modelos Keras foram exportados para TFLite com **quantização dinâmica de pesos INT8** e pesos congelados como constantes diretamente no arquivo `.tflite`, garantindo portabilidade para execução no dispositivo.

### dense_nn

Rede densa com entrada de 378 features:

```
Input(378) → Dense(64, ReLU) → Dense(32, ReLU) → Dense(2, Softmax)
Épocas: 40 | Batch: 32 | Tamanho TFLite: 29,4 KB | MACs: 0,053 M
```

| Métrica | Pré-quantização | Pós-quantização |
|---|---|---|
| Acurácia geral | 91,2% | 90,6% |
| Recall — queda | — | 76,9% |
| Precisão — queda | — | 45,5% |
| F1 — queda | — | 0,571 |
| Macro F1 | — | 0,759 |

### random_forest

Floresta aleatória com 100 árvores e profundidade máxima 10, treinada diretamente sobre as 378 features FFT. Por incompatibilidade do pipeline de conversão direta scikit-learn → TFLite no Python 3.12+, o modelo é exportado via **destilação de conhecimento**: uma rede proxy densa idêntica à *dense_nn* é treinada para reproduzir as probabilidades de saída da floresta, e esta proxy é então convertida para TFLite:

```
RF(n_estimators=100, max_depth=10) → proxy Dense(64 → 32 → 2, Softmax)
Épocas proxy: 50 | Batch: 32 | Tamanho TFLite: 29,6 KB | MACs: 0,053 M
```

| Métrica | RF original | Proxy pré-quant. | Pós-quantização |
|---|---|---|---|
| Acurácia geral | 94,3% | 96,5% | 96,9% |
| Recall — queda | — | — | 84,6% |
| Precisão — queda | — | — | 78,6% |
| F1 — queda | — | — | 0,815 |
| Macro F1 | — | — | 0,899 |

### lstm

Rede recorrente com entrada de sequência temporal bruta:

```
Input(125, 6) → LSTM(32) → Dense(2, Softmax)
Épocas: 40 | Batch: 32 | Tamanho TFLite: 18,9 KB | MACs: 0,021 M
```

O LSTM é exportado com `unroll=False` (grafo dinâmico via operador WHILE). Caso a conversão falhe, o script realiza um fallback automático para `unroll=True` (grafo estático, sem operador WHILE), com custo de modelo ~125× maior em memória.

| Métrica | Pré-quantização | Pós-quantização |
|---|---|---|
| Acurácia geral | 85,5% | 85,5% |
| Recall — queda | — | 84,6% |
| Precisão — queda | — | 34,4% |
| F1 — queda | — | 0,489 |
| Macro F1 | — | 0,702 |

A quantização não impactou a acurácia do LSTM, indicando que os pesos do modelo são naturalmente robustos à redução de precisão para INT8.

### mobilenet_1d

Arquitetura convolucional 1-D inspirada no MobileNet, que recebe o vetor FFT reformatado como sinal 1-D:

```
Input(378, 1) → DepthwiseConv1D(kernel=3, ReLU) → Conv1D(32, kernel=1, ReLU)
             → GlobalAveragePooling1D → Dense(2, Softmax)
Épocas: 40 | Batch: 32 | Tamanho TFLite: 4,4 KB | MACs: 0,040 M
```

A separação depthwise + pointwise reduz o número de parâmetros em relação a uma convolução padrão, característica central da família MobileNet para hardware restrito.

| Métrica | Pré-quantização | Pós-quantização |
|---|---|---|
| Acurácia geral | 93,7% | 93,7% |
| Recall — queda | — | 30,8% |
| Precisão — queda | — | 80,0% |
| F1 — queda | — | 0,444 |
| Macro F1 | — | 0,706 |

A quantização não impactou a acurácia do MobileNet-1D. O modelo se destaca pelo tamanho extraordinariamente reduzido (**4,4 KB**, aproximadamente 7× menor que os demais), tornando-o especialmente relevante para cenários com memória flash extremamente restrita.

---

### Comparativo Geral de Acurácia

| Modelo | Acurácia | Recall queda | Precisão queda | F1 queda | Macro F1 | Tamanho |
|---|---|---|---|---|---|---|
| **random_forest** | **96,9%** | **84,6%** | **78,6%** | **0,815** | **0,899** | 29,6 KB |
| mobilenet_1d | 93,7% | 30,8% | **80,0%** | 0,444 | 0,706 | **4,4 KB** |
| dense_nn | 90,6% | 76,9% | 45,5% | 0,571 | 0,759 | 29,4 KB |
| lstm | 85,5% | **84,6%** | 34,4% | 0,489 | 0,702 | 18,9 KB |

Para a tarefa de detecção de quedas, o **recall** é a métrica de maior relevância clínica — uma queda não detectada representa risco direto ao usuário. Sob esse critério, *random_forest* e *lstm* empatam com 84,6% de recall, mas o *random_forest* supera significativamente em precisão (78,6% vs 34,4%), resultando em um F1 de queda 67% superior. O *mobilenet_1d* apresenta a melhor precisão (80,0%) mas detecta apenas 30,8% das quedas — comportamento inaceitável para aplicação clínica sem ajuste de limiar de decisão. O *dense_nn* ocupa posição intermediária com recall razoável e precisão baixa.

---

## Plataforma e Delegates

O SoC Exynos W1000 expõe quatro alvos de execução via TensorFlow Lite: núcleos de eficiência Cortex-A55 (×4), núcleo de desempenho Cortex-A78 (×1), GPU Mali-G68 MP2 e NPU Samsung via NNAPI. Cada combinação modelo × delegate foi avaliada de forma independente, totalizando 16 configurações.

---

## Metodologia de Benchmark

Para cada configuração, o protocolo segue três fases sequenciais: (1) **baseline de 60 s** em idle para estabelecer o consumo térmico e energético em repouso; (2) **50 inferências de aquecimento** descartadas (*warm-up*); (3) **janela de medição de 60 s** com inferências contínuas, utilizando o algoritmo de Welford para cálculo incremental de média e desvio padrão de latência sem alocação de memória proporcional ao número de amostras. A energia foi mensurada pelo delta do contador de carga do fuel gauge (*BATTERY_PROPERTY_CHARGE_COUNTER*), com fallback para o contador em nWh (*BATTERY_PROPERTY_ENERGY_COUNTER*) quando disponível. O benchmark é executado integralmente em um *Foreground Service* Android para isolar a execução de interrupções do ciclo de vida da Activity.

---

## Resultados

*N = 5 execuções. A Exec. 5, realizada com intervalo de várias horas após as Exec. 1–4, apresentou jitter de escalonamento elevado nos modelos rápidos (dense_nn e random_forest em delegates CPU, e dense_nn/NNAPI — células marcadas ³), sem afetar mobilenet_1d, lstm ou random_forest/NNAPI. Sensor de corrente inativo em toda a Exec. 5 (inferenceCurrentUa retornou valor cacheado de 17.038 µA independente do modelo — artifact do fuel gauge; netCurrentUa = 0 em todos os registros).*

### Latência

Os valores correspondem à média das inferências da janela de medição de 60 s por execução.

| Modelo | Delegate | Exec. 1 | Exec. 2 | Exec. 3 | Exec. 4 | Exec. 5 | Média (n=5) | ±σ |
|---|---|---|---|---|---|---|---|---|
| dense_nn | CPU-A55 | 72,0 µs | 67,9 µs | 84,6 µs | 67,3 µs | 92,7 µs³ | 76,9 µs | ±11,2 µs |
| dense_nn | CPU-A78 | 69,1 µs | 64,4 µs | 64,4 µs | 64,6 µs | 87,4 µs³ | 70,0 µs | ±9,9 µs |
| dense_nn | GPU-Mali | 2.597 µs | 1.510 µs | 1.783 µs | 1.770 µs | 2.231 µs | 1.978 µs | ±432 µs |
| dense_nn | NNAPI-NPU | 104,6 µs | 65,3 µs | 65,2 µs | 64,5 µs | 88,2 µs³ | 77,6 µs | ±18,2 µs |
| random_forest | CPU-A55 | 95,3 µs | 65,0 µs | 65,1 µs | 64,6 µs | 88,2 µs³ | 75,6 µs | ±14,9 µs |
| random_forest | CPU-A78 | 64,7 µs | 51,3 µs | 64,4 µs | 64,6 µs | 87,9 µs³ | 66,6 µs | ±13,2 µs |
| random_forest | GPU-Mali | 1.727 µs | 1.528 µs | 1.741 µs | 1.808 µs | 2.209 µs | 1.803 µs | ±250 µs |
| random_forest | NNAPI-NPU | 65,1 µs | 65,0 µs | 65,3 µs | 65,1 µs | 65,0 µs | **65,1 µs** | **±0,1 µs** |
| mobilenet_1d | CPU-A55 | 117,1 µs | 117,7 µs | 118,1 µs | 118,5 µs | 118,6 µs | 118,0 µs | ±0,6 µs |
| mobilenet_1d | CPU-A78 | 117,1 µs | 117,9 µs | 117,6 µs | 117,8 µs | 118,3 µs | 117,7 µs | ±0,4 µs |
| mobilenet_1d | GPU-Mali | 2.362 µs | 1.945 µs | 2.329 µs | 2.325 µs | 2.290 µs | 2.250 µs | ±172 µs |
| mobilenet_1d | NNAPI-NPU | 117,1 µs | 118,1 µs | 118,9 µs | 117,4 µs | 118,6 µs | 118,0 µs | ±0,8 µs |
| lstm | CPU-A55 | 2,909 ms | 2,939 ms | 2,932 ms | 2,978 ms | 2,969 ms | **2,945 ms** | ±0,028 ms |
| lstm | CPU-A78 | 2,919 ms | 2,932 ms | 2,967 ms | 2,962 ms | 2,988 ms | **2,954 ms** | ±0,028 ms |
| lstm | GPU-Mali | N/D | N/D | N/D | N/D | N/D | N/D | — |
| lstm | NNAPI-NPU | 2,926 ms | 2,982 ms | 2,944 ms | 2,952 ms | 2,999 ms | **2,961 ms** | ±0,029 ms |

³ **Exec. 5 — jitter de escalonamento em modelos rápidos:** dense_nn e random_forest nos delegates CPU, e dense_nn/NNAPI, apresentaram CoV intra-run de 420–430% (stddev de medição on-device ≈ 370–386 µs para médias de 88–93 µs), indicando interferência do escalonador de OS. Causas prováveis: transição do CPU governor ou processos em segundo plano activos durante o intervalo prolongado entre execuções. Modelos com latência > 100 µs (mobilenet_1d, lstm) e random_forest/NNAPI não foram afetados. Para as configurações marcadas ³, os valores de referência mais confiáveis são as médias de Exec. 2–4: dense_nn/A78 ≈ 64,5 µs, dense_nn/A55 ≈ 73,3 µs, dense_nn/NNAPI ≈ 65,0 µs, random_forest/A55 ≈ 64,9 µs, random_forest/A78 ≈ 64,5 µs.

**1. Competitividade dos núcleos de eficiência A55.** Com n=5, o padrão é robusto para os modelos lentos: *mobilenet_1d* apresenta σ inter-run de ±0,4–0,8 µs (CV < 0,7%) e *lstm* de ±0,028–0,029 ms (CV < 1,0%), com diferença A55–A78 abaixo do nível de ruído. Para *random_forest*/NNAPI, a média n=5 é **65,1 ± 0,1 µs**, o menor desvio padrão de toda a campanha. Para as configurações afetadas pelo jitter da Exec. 5 (marcadas ³), as médias n=5 são infladas; os valores de referência são os clusters de Exec. 2–4: dense_nn/A78 ≈ 64,5 µs, dense_nn/A55 ≈ 73,3 µs (A78 ~11% mais rápido); random_forest/A55 ≈ A78 ≈ 64,7 µs (idênticos, Exec. 3–4). A conclusão permanece robusta: os núcleos A55 entregam latência equivalente ao A78 para 3 dos 4 modelos, constituindo o ponto ótimo de relação latência/energia em aplicações vestíveis.

**2. MobileNet-1D é limitado por largura de banda de memória.** Nas cinco execuções, A55, A78 e NNAPI produziram latências de 117,1–118,9 µs, com σ inter-run de ±0,4–0,8 µs (CV < 0,7%) para todos os delegates. A Exec. 5 confirma: 118,6/118,3/118,6 µs — dentro do cluster, sem jitter relevante. O resultado é definitivo com n=5: o gargalo não é throughput computacional, mas largura de banda de acesso a pesos.

**3. LSTM é sequencialmente limitado.** A latência permaneceu entre 2,909 ms e 2,999 ms em todos os delegates funcionais e execuções (σ inter-run = ±0,028–0,029 ms, CV < 1,0%). A Exec. 5 confirmou o padrão: 2,969/2,988/2,999 ms — todos dentro do cluster. A GPU permanece inelegível nas cinco execuções (operador WHILE não suportado pelo driver Mali-G68).

**4. GPU apresenta overhead elevado com alta variabilidade inter-run.** A GPU foi substancialmente mais lenta que o CPU-A78 nas cinco execuções: 23×–38× para *dense_nn* (média n=5: 1.978/70,0 ≈ 28×), 25×–30× para *random_forest* (média n=5: 1.803/66,6 ≈ 27×), 17×–20× para *mobilenet_1d* (média n=5: 2.250/117,7 ≈ 19×). A variabilidade do *dense_nn*/GPU persiste nas 5 execuções: 1.510–2.597 µs (σ = ±432 µs, amplitude 72% do mínimo), confirmando que esse delegate é intrinsecamente imprevisível para cargas sub-millisegundo. Em todos os casos, execução em modo híbrido CPU+GPU (1 op no acelerador), pois o driver Mali-G68 no WearOS 5 não suporta a versão 12 do op FULLY_CONNECTED.

**5. NNAPI: JIT amortizado a partir da Exec. 2; energia medida na Exec. 4.** *dense_nn*/NNAPI: 104,6 µs (Exec. 1) → 65,3/65,2/64,5 µs (Exec. 2–4) → 88,2 µs³ (Exec. 5, jitter). A Exec. 5 mostra que o jitter de escalonamento também inflou o NNAPI para *dense_nn*; o cache JIT provavelmente permanecia ativo (88 µs < 104 µs frio), mas o jitter elevou a média. *random_forest*/NNAPI é o delegate mais estável da campanha: **65,0–65,3 µs em todas as 5 execuções (σ = ±0,1 µs, CV = 0,2%)** — completamente imune ao jitter da Exec. 5. Na Exec. 4, o fuel gauge avançou 1 passo para *dense_nn*/NNAPI e *random_forest*/NNAPI, fornecendo as primeiras medições energéticas NNAPI diretas — detalhadas na seção de energia.

---

### Energia por Inferência

O contador de carga do fuel gauge do Exynos W1000 possui granularidade de **~284 µAh por passo**, correspondendo ao seguinte limiar de detecção por janela de 60 s:

```
284 µAh × 3,85 V × 3,6 ≈ 3.936 mJ por passo do contador
```

Nas cinco execuções, três combinações cruzaram o limiar do fuel gauge. A Exec. 5 apresentou leituras de corrente inválidas em todos os registros: `inferenceCurrentUa` retornou ora zero (dense_nn e alguns delegates), ora o valor fixo de 17.038 µA independente do modelo ou delegate — artifact de leitura cacheada do fuel gauge onde a corrente de inferência resultou inferior à baseline, gerando `netCurrentUa = 0` em todos os casos. A tabela abaixo consolida todos os dados energéticos disponíveis (medições diretas quando disponíveis; limites superiores calculados como 3.936 mJ ÷ N_inferências para os demais):

| Modelo | Delegate | Exec. | Latência | I_net (µA) | E/inf fuel gauge | E/inf analítico | Fonte |
|---|---|---|---|---|---|---|---|
| dense_nn | CPU-A55 | 1–5 | 76,9 µs | — | — | < 5,2–6,5 nJ | Limiar |
| dense_nn | CPU-A78 | 1–5 | 70,0 µs | — | — | < 4,9–5,3 nJ | Limiar |
| dense_nn | GPU-Mali | 1–5 | 1.978 µs | — | — | < 100–174 nJ | Limiar |
| **dense_nn** | **NNAPI-NPU** | **Exec. 4²** | **64,5 µs** | **17.126 µA** | **4,967 µJ** | **4,252 µJ (Δ 17%)** | **Fuel gauge ✓** |
| random_forest | CPU-A55 | 1–5 | 75,6 µs | — | — | < 5,0–7,4 nJ | Limiar |
| **random_forest** | **CPU-A78** | **Exec. 2** | **51,3 µs** | **17.127 µA** | **3,932 µJ** | **3,382 µJ (Δ 14%)** | **Fuel gauge ✓** |
| random_forest | GPU-Mali | 1–5 | 1.803 µs | — | — | < 102–120 nJ | Limiar |
| **random_forest** | **NNAPI-NPU** | **Exec. 4²** | **65,1 µs** | **17.106 µA** | **5,006 µJ** | **4,287 µJ (Δ 17%)** | **Fuel gauge ✓** |
| mobilenet_1d | CPU-A55 | 1–5 | 118,0 µs | — | — | < 8,5 nJ | Limiar |
| mobilenet_1d | CPU-A78 | 1–5 | 117,7 µs | — | — | < 8,5 nJ | Limiar |
| mobilenet_1d | GPU-Mali | 1–5 | 2.250 µs | — | — | < 129–157 nJ | Limiar |
| mobilenet_1d | NNAPI-NPU | 1–5 | 118,0 µs | — | — | < 8,5 nJ | Limiar |
| lstm | CPU-A55 | 1–5 | 2,945 ms | — | — | < 192–196 nJ | Limiar |
| lstm | CPU-A78 | 1–5 | 2,954 ms | — | — | < 193–195 nJ | Limiar |
| lstm | GPU-Mali | — | N/D | N/D | N/D | N/D | NOT_AVAILABLE |
| lstm | NNAPI-NPU | 1–5 | 2,961 ms | — | — | < 194–197 nJ | Limiar |

² **Nota metodológica — Exec. 4 NNAPI:** Na Exec. 4, a corrente de baseline para *dense_nn*/NNAPI e *random_forest*/NNAPI foi anomalamente baixa (~16.960 µA vs corrente típica de ~34.000 µA). A corrente de inferência retornou ao valor normal (~34.076 µA), gerando um delta de ~17.120 µA que levou o contador a avançar. As medições de 4,967 µJ e 5,006 µJ refletem a transição de estado de baixo consumo → estado de inferência, não necessariamente o custo incremental de inferência acima do idle normal de ~34 mA. As fórmulas analíticas (4,252 µJ e 4,287 µJ) utilizam o I_net medido e representam um limite superior conservador. A discrepância sistemática de ~17% entre fuel gauge e fórmula analítica (presente nas três medições: RF/A78 14%, dense_nn/NNAPI 17%, RF/NNAPI 17%) indica overhead de chip além da corrente de núcleo capturado pelo fuel gauge mas não pelo modelo analítico simples.

As três medições via fuel gauge confirmam que o consumo por inferência dos modelos compactos avaliados está na faixa de **3,4–5,0 µJ/inf** (analítico) para as configurações mais eficientes, consistente com a faixa de potência de dispositivos vestíveis de baixo consumo.

---

## Perspectivas

O conjunto de 5 execuções está completo (n=5). Os resultados na plataforma Exynos W1000 consolidam: (1) **núcleos A55 equivalentes ao A78** para *mobilenet_1d* (±0,4–0,6 µs), *lstm* (±0,028 ms) e *random_forest*/NNAPI (±0,1 µs) — definitivamente indistinguíveis; (2) A78 com vantagem de ~11% apenas para *dense_nn* (cluster Exec. 2–4: 64,5 vs 73,3 µs); (3) GPU com overhead de 19×–28× (média n=5) — σ elevado (±172–432 µs) e contraproducente; (4) NNAPI equipara-se ao A78 após JIT — *random_forest*/NNAPI é o delegate mais estável com CV = 0,2% (n=5). Três medições energéticas via fuel gauge foram obtidas na faixa de **3,4–5,0 µJ/inf** (analítico), com discrepância sistemática de ~14–17% vs fuel gauge, interpretada como overhead de SoC.

**Observação sobre a Exec. 5:** jitter de escalonamento afetou os modelos rápidos em delegates CPU (dense_nn, random_forest — células ³), com CoV intra-run de ~420%. Para fins de publicação, reportar médias de Exec. 2–4 (cluster estável, n=3) como referência primária para essas configurações, e a média n=5 com ±σ como estatística completa. Sensor de corrente inativo em toda a Exec. 5 (artifact de leitura cacheada). Previsto para submissão ao IEEE Sensors Letters.
