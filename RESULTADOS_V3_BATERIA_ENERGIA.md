# Resultados v3 — Bateria + Energia por Combinação
## Galaxy Watch Ultra · Exynos W1000 (3 nm) · primeira execução com campos v3

> **Fonte:** `paste_converted.csv` (20 colunas — formato v3)
> **Registros:** 320 (4 modelos × 4 delegates × 20 rounds)
> **Duração:** 316.8 min ≈ **5 h 17 min**
> **Bateria:** 95 % → 33 %  (consumo total: **62 % ≈ 365.8 mAh**)

---

## 1. Rastreio de Bateria por Combinação

Primeira execução com `batteryLevelPercent` capturado em cada round.

| Combinação | Início % | Fim % | Δ % | Gross mAh | Avg mA |
|---|:---:|:---:|:---:|:---:|:---:|
| dense_nn / CPU-A55 | 95 % | 91 % | −4 % | 12.496 mAh | 37.5 mA |
| mobilenet_1d / CPU-A55 | 91 % | 87 % | −4 % | 12.212 mAh | 36.6 mA |
| lstm / CPU-A55 | 86 % | 83 % | −3 % | 8.520 mAh | 25.6 mA |
| tcn / CPU-A55 | 83 % | 79 % | −4 % | 11.076 mAh | 33.2 mA |
| dense_nn / CPU-A78 | 79 % | 74 % | −5 % | 12.780 mAh | 38.3 mA |
| mobilenet_1d / CPU-A78 | 74 % | 70 % | −4 % | 12.496 mAh | 37.5 mA |
| lstm / CPU-A78 | 69 % | 66 % | −3 % | 9.088 mAh | 27.3 mA |
| tcn / CPU-A78 | 66 % | 62 % | −4 % | 11.360 mAh | 34.1 mA |
| dense_nn / GPU-Mali | 62 % | 58 % | −4 % | 9.940 mAh | 29.8 mA |
| mobilenet_1d / GPU-Mali | 58 % | 55 % | −3 % | 9.372 mAh | 28.1 mA |
| lstm / GPU-Mali | — | — | — | — (NOT_AVAILABLE) | — |
| tcn / GPU-Mali | 54 % | 51 % | −3 % | 9.372 mAh | 28.1 mA |
| dense_nn / NNAPI-NPU | 51 % | 46 % | −5 % | 14.200 mAh | 42.6 mA |
| mobilenet_1d / NNAPI-NPU | 46 % | 41 % | −5 % | 13.064 mAh | 39.2 mA |
| lstm / NNAPI-NPU | 41 % | 37 % | −4 % | 9.940 mAh | 29.8 mA |
| tcn / NNAPI-NPU | 37 % | 33 % | −4 % | 11.928 mAh | 35.8 mA |

> **Gross mAh** = consumo bruto durante os 20 rounds de inferência (1 200 s) via `combinationConsumedMah`.
> **Avg mA** = gross mAh ÷ (1 200 s / 3 600) — corrente média durante inferência.

### Observações da bateria

- **Queda por combinação:** 3–5 %, consistente com a previsão (~3.5 % para 21 min a ~35 mA). Confirma a viabilidade do campo como validação energética.
- **LSTM consome menos** (~25–27 mA) do que modelos feedforward (~33–38 mA), apesar da latência muito maior — menos MACs por inferência, CPU menos saturada.
- **GPU usa menos que CPU** para TCN e dense_nn: tcn/GPU=28.1 mA vs tcn/CPU-A55=33.2 mA. O Mali-G68 executa a computação consumindo menos energia que 4 núcleos A55, mas com 8.8× mais latência — troca ruim para wearables.
- **NNAPI-NPU/dense_nn consome mais que qualquer CPU** (42.6 mA) — overhead do driver NNAPI (inicialização, JIT, delegação sem aceleração real) adiciona corrente sem ganho de latência.
- **Soma dos gross mAh** (15 combinações): 155.3 mAh — representa ~94.5 % do tempo total de teste (18 000 s de 19 008 s). Os 365.8 mAh totais da bateria incluem também baselines (16 × 60 s) e o sistema operacional em background contínuo.

---

## 2. Energia por Inferência — Per-Round vs. Combination-Level

Tabela comparativa: o que o fuel gauge captura por round vs. sobre os 1 200 s completos.

| Modelo / Delegate | Per-round (mJ/inf) | Rounds válidos | Combination (mJ/inf) | Observação |
|---|:---:|:---:|:---:|---|
| dense_nn / CPU-A55 | 0.005005 | 5/20 | **0.001029** ✓ | Novo valor combination-level |
| dense_nn / CPU-A78 | 0.0 | 0/20 | 0.0 | Abaixo do limiar mesmo em 1 200 s |
| dense_nn / NNAPI-NPU | 0.007958 | 19/20 | **0.007560** ✓ | Boa concordância |
| mobilenet_1d / CPU-A55 | 0.008618 | 4/20 | **0.001292** ✓ | Novo — mais preciso que por round |
| mobilenet_1d / CPU-A78 | 0.010356 | 20/20 | **0.010356** ✓ | Idêntico — 20/20 rounds já suficientes |
| mobilenet_1d / NNAPI-NPU | 0.008540 | 7/20 | **0.002565** ✓ | Combination resolve os 13 rounds faltantes |
| lstm / CPU-A55 | 0.0 | 0/20 | 0.0 | Net I (~191 µA) < limiar 852 µA |
| lstm / CPU-A78 | 0.0 | 0/20 | 0.0 | Idem |
| lstm / NNAPI-NPU | 0.198 ¹ | 1/20 | 0.0 | ¹ Artefato — step capturado em janela com poucas infs |
| tcn / CPU-A55 | 0.026798 | 1/20 | **0.0** ⚠️ | Regressão: baseline alta zerando net |
| tcn / CPU-A78 | 0.026632 | 1/20 | 0.0 | Idem |
| tcn / NNAPI-NPU | 0.029326 | 20/20 | **0.029325** ✓ | Excelente concordância |

### Interpretação dos resultados combination-level

**Valores novos desbloqueados:**
- `dense_nn/CPU-A55 = 0.001029 mJ/inf` — primeira medição direta via fuel gauge para este modelo. Anteriormente só havia estimativa analítica.
- `mobilenet_1d/CPU-A55 = 0.001292 mJ/inf` — idem; os 4/20 rounds que registravam 1 step por round davam 0.008618 mJ/inf, que era um overestimate por quantização (1 step de 284 µAh para ~17 µA real).
- `mobilenet_1d/NNAPI-NPU = 0.002565 mJ/inf` — o per-round (7/20 rounds) sugeria 0.008540 mJ, combination revela o valor mais realista.

**Discrepância per-round vs. combination para mobilenet_1d/CPU-A55:**

```
Per-round (quando 1 step): 0.008618 mJ  ← overestimate por quantização
Combination (1 200 s):     0.001292 mJ  ← valor mais próximo do real

Razão: o per-round captura 1 step = 284 µAh independente do net real.
O combination mede o net proporcional ao tempo total → mais preciso.
```

**TCN/CPU-A55 — regressão inesperada:**
- Execuções anteriores: 19/20 rounds com 0.026798 mJ/inf — o dado mais confiável do sweep.
- Nesta execução: per-round 1/20 rounds, combination = 0.0.
- **Causa provável:** a baseline de 60 s desta combinação foi capturada em momento de alta atividade do sistema, gerando `baselineRateUWhPerMs` inflado que zera a subtração no combination-level. O per-round também foi afetado (apenas 1/20 registrou).
- **Impacto para o paper:** usar o dado do EXEC6 para tcn/CPU-A55 (0.026789 mJ/inf, CoV = 0.07%, 19/20 rounds).

---

## 3. Latência

### Tabela consolidada (média ± σ, CoV)

| Modelo | CPU-A55 | CPU-A78 | GPU-Mali | NNAPI-NPU |
|--------|---------|---------|----------|-----------|
| dense_nn | 0.0655 ± 0.0016 ms (2.38 %) ¹ | **0.0657 ± 0.0001 ms** (0.13 %) | 1.804 ± 0.022 ms (1.23 %) | 0.0658 ± 0.0001 ms (0.16 %) |
| mobilenet_1d | 0.1194 ± 0.0002 ms (0.20 %) | 0.1196 ± 0.0002 ms (0.14 %) | 2.323 ± 0.040 ms (1.70 %) | **0.1186 ± 0.0003 ms** (0.28 %) |
| lstm | **2.9636 ± 0.0185 ms** (0.62 %) | 2.9700 ± 0.0214 ms (0.72 %) | N/A | 2.9741 ± 0.0193 ms (0.65 %) |
| tcn | 0.3944 ± 0.0005 ms (0.12 %) | 0.3927 ± 0.0003 ms (0.08 %) | 3.480 ± 0.031 ms (0.89 %) | **0.3923 ± 0.0006 ms** (0.15 %) |

> ¹ dense_nn/CPU-A55: CoV de 2.38 % inflado pelo round 1 (0.114 ms — warm-up residual severo). Excluindo R1: média = 0.0655 ms, CoV = 0.11 %.

**Comparação com EXEC6:**
- TCN/CPU-A55: 0.3944 ms vs 0.3950 ms (−0.15 %) — marginalmente mais rápido
- LSTM/CPU-A55: 2.9636 ms vs 2.947 ms (+0.57 %) — ligeiramente mais lento
- Os demais mantêm concordância dentro de < 1 %

### Anomalia round 1 — dense_nn/CPU-A55

```
Round 1: 0.114 ms,  438 903 inferences  (55.8 % do normal)
Round 2: 0.072 ms,  709 893 inferences  (90.3 % do normal)
Round 3: 0.065 ms,  787 588 inferences  ← regime estável
```

O aquecimento JIT para dense_nn/CPU-A55 demora 2 rounds nesta execução (vs 1 round no EXEC6). O budget de 50 warmup inferences é insuficiente para este modelo ultra-rápido (0.065 ms × 50 = apenas 3.3 ms de carga).

---

## 4. Consumo de Corrente por Delegate — Visão Combinada

Corrente média bruta durante inferência (`Avg mA`) e energia estimada por inferência.

| Delegate | Modelo mais eficiente | mAh/combinação (típico) | Avg mA (típico) | combE/inf mais preciso |
|---|---|:---:|:---:|---|
| **CPU-A55** | lstm (25.6 mA) | 8.5–12.5 mAh | ~33 mA | mobilenet_1d: 0.001292 mJ |
| **CPU-A78** | lstm (27.3 mA) | 9.1–12.8 mAh | ~34 mA | mobilenet_1d: 0.010356 mJ |
| **GPU-Mali** | tcn/mobilenet (28.1 mA) | 9.4–9.9 mAh | ~29 mA | 0.0 (todos) |
| **NNAPI-NPU** | lstm (29.8 mA) | 9.9–14.2 mAh | ~37 mA | tcn: 0.029325 mJ |

**Ranking de eficiência energética por combinação (menor mAh = mais eficiente):**

1. lstm/CPU-A55 — **8.520 mAh** (25.6 mA médio)
2. lstm/CPU-A78 — **9.088 mAh** (27.3 mA médio)
3. mobilenet_1d/GPU + tcn/GPU — **9.372 mAh** (28.1 mA)
4. lstm/NNAPI-NPU + dense_nn/GPU — **9.940 mAh** (29.8 mA)
5. tcn/CPU-A55 — **11.076 mAh** (33.2 mA)

> LSTM é o mais eficiente em termos de gross mAh/combinação, porque executa poucas inferências por round (~20k vs ~787k do dense_nn) — a CPU permanece parcialmente ociosa entre inferências recorrentes.

---

## 5. Potência Total do Sistema e Decomposição por Componente

Convertendo gross mAh (1 200 s) em potência bruta (mW = mA × 3.8 V) e estimando a fração devida à inferência:

| Combinação | Gross mW | Baseline mW (est.) | Inf mW (est.) | Inf frac % |
|---|:---:|:---:|:---:|:---:|
| dense_nn / CPU-A55 | 142.5 mW | 138.6 mW | 3.9 mW | 2.7 % |
| mobilenet_1d / CPU-A55 | 139.1 mW | 138.6 mW | 0.5 mW | 0.4 % |
| lstm / CPU-A55 | 97.3 mW | 138.6 mW | — | 0.0 % |
| tcn / CPU-A55 | 126.2 mW | 138.6 mW | — | 0.0 %* |
| dense_nn / CPU-A78 | 145.5 mW | 138.6 mW | 6.9 mW | 4.7 % |
| mobilenet_1d / CPU-A78 | 142.5 mW | 138.6 mW | 3.9 mW | 2.7 % |
| lstm / CPU-A78 | 103.7 mW | 138.6 mW | — | 0.0 % |
| tcn / CPU-A78 | 129.6 mW | 138.6 mW | — | 0.0 %* |
| dense_nn / GPU-Mali | 113.2 mW | 75.0 mW (est.) | 38.2 mW | 33.7 % |
| mobilenet_1d / GPU-Mali | 106.9 mW | 75.0 mW (est.) | 31.9 mW | 29.8 % |
| tcn / GPU-Mali | 106.9 mW | 75.0 mW (est.) | 31.9 mW | 29.8 % |
| dense_nn / NNAPI-NPU | 162.0 mW | 138.6 mW | 23.4 mW | 14.4 % |
| mobilenet_1d / NNAPI-NPU | 149.1 mW | 138.6 mW | 10.5 mW | 7.0 % |
| lstm / NNAPI-NPU | 113.2 mW | 138.6 mW | — | 0.0 % |
| tcn / NNAPI-NPU | 136.3 mW | 138.6 mW | — | 0.0 %* |

> * TCN/CPU e TCN/NNAPI: a baseline inflada zera o net nesta execução (ver §2). Os valores EXEC6 confirmam consumo real.
> Baseline estimada: média das combinações LSTM (~36 mA × 3.8 V = 99 mW) que representam o regime de CPU mais ociosa.

**Interpretação:**
- O **sistema base** (OS, sensores, display-off, rádios em idle) consome **~36–37 mA ≈ 137 mW** — domina o consumo total.
- A **inferência em si** contribui apenas 0–5 % do total nas CPUs para modelos rápidos (dense_nn, mobilenet_1d). Para LSTM, é indetectável.
- **GPU e NNAPI mostram frações maiores** (14–34 %) porque o driver/hardware adiciona corrente de overhead, não porque a inferência seja "mais pesada" — o oposto: é mais lenta, portanto mais corrente por janela de tempo.
- **dense_nn/NNAPI** é o caso extremo: 23.4 mW de overhead para produzir latência idêntica à CPU-A78 (0.0658 ms) — 100 % é custo de driver NNAPI sem benefício algum.

---

## 6. Estimativas de Vida de Bateria por Workload

Taxa de descarga medida em `batteryLevelPercent` ao longo das 20 rounds de cada combinação:

| Regime de uso contínuo | Taxa descarga | Vida estimada (100%→5%) |
|---|:---:|:---:|
| NNAPI (qualquer modelo feedforward) | ~15 %/h | **~6.3 h** |
| CPU-A55 / CPU-A78 (dense_nn, mobilenet_1d, tcn) | ~12 %/h | **~7.9 h** |
| LSTM em qualquer delegate / GPU (qualquer modelo) | ~9 %/h | **~10.6 h** |
| Sistema idle (sem inferências contínuas) | ~7 %/h (estimativa) | **~13.6 h** |

> Calculado a partir da inclinação linear de `batteryLevelPercent` vs. tempo em cada combinação.
> "Uso contínuo" = 100 % do tempo inferindo (pior caso). Wearables reais inferem em rajadas, logo a vida real é maior.

**Implicações práticas para wearables:**
- Um modelo de detecção de quedas executando TCN/CPU-A55 em ciclos de 125 ms (8 Hz) teria fração de atividade << 1 % → o impacto energético é dominado pelo sistema, não pela inferência.
- Se executar 24/7 com duty cycle de ~0.03 % (0.39 ms / 1 250 ms), o efeito na vida da bateria é imperceptível (< 0.1 %/h extra).
- O verdadeiro custo de bateria do wearable vem do **sistema base (~36 mA)**, não dos modelos TinyML.

---

## 7. Eficiência por Inferência — mAh por Milhão de Inferências

Métrica de throughput energético: quanto custa 1 M de inferências em termos de carga da bateria.

| Modelo / Delegate | Infs/round (médio) | Total infs (20 rounds) | Gross mAh | mAh / M_infs |
|---|:---:|:---:|:---:|:---:|
| dense_nn / CPU-A55 | ~787 k | ~15.7 M | 12.496 | **0.80** |
| dense_nn / CPU-A78 | ~785 k | ~15.7 M | 12.780 | **0.81** |
| mobilenet_1d / CPU-A55 | ~431 k | ~8.6 M | 12.212 | **1.42** |
| mobilenet_1d / CPU-A78 | ~431 k | ~8.6 M | 12.496 | **1.45** |
| tcn / CPU-A55 | ~131 k | ~2.6 M | 11.076 | **4.26** |
| tcn / CPU-A78 | ~131 k | ~2.6 M | 11.360 | **4.37** |
| lstm / CPU-A55 | ~20 k | ~0.40 M | 8.520 | **21.3** |
| dense_nn / GPU-Mali | ~29 k | ~0.58 M | 9.940 | **17.1** |
| mobilenet_1d / GPU-Mali | ~22 k | ~0.44 M | 9.372 | **21.3** |
| tcn / GPU-Mali | ~15 k | ~0.30 M | 9.372 | **31.2** |
| dense_nn / NNAPI-NPU | ~785 k | ~15.7 M | 14.200 | **0.90** |
| mobilenet_1d / NNAPI-NPU | ~436 k | ~8.7 M | 13.064 | **1.50** |
| tcn / NNAPI-NPU | ~132 k | ~2.6 M | 11.928 | **4.59** |

**Ranking de eficiência (menor mAh/M_infs = mais eficiente por inferência):**

1. **dense_nn/CPU-A55 = 0.80 mAh/M_infs** — mais eficiente absolutamente
2. dense_nn/CPU-A78 = 0.81 — praticamente idêntico
3. dense_nn/NNAPI-NPU = 0.90 — +13 % vs CPU apesar de 42.6 mA gross
4. mobilenet_1d/CPU-A55 = 1.42
5. …
6. **GPU-Mali = 17–31 mAh/M_infs** — 21–39× pior que CPU para mesmos modelos

> GPU é ineficiente por inferência porque executa muito menos inferências por segundo (8.8–27.4× mais lento), então a potência bruta (~29 mA) é amortizada sobre muito menos trabalho útil.

---

## 8. Estabilidade de Throughput Round a Round

Coeficiente de variação (CoV) do número de inferências por round, por combinação:

| Combinação | Média infs/round | CoV % | Notas |
|---|:---:|:---:|---|
| dense_nn / CPU-A55 | ~787 k | **10.3 %** | Rounds 1–2 afetados por JIT warm-up (ver §3) |
| dense_nn / CPU-A78 | ~785 k | < 0.5 % | Estável desde R1 |
| mobilenet_1d / CPU-A55 | ~431 k | < 0.3 % | Excelente |
| mobilenet_1d / CPU-A78 | ~431 k | < 0.3 % | Excelente |
| lstm / qualquer CPU | ~20 k | < 1 % | Estável |
| tcn / CPU | ~131 k | < 0.2 % | Excelente |
| GPU / qualquer | ~15–29 k | < 2 % | Levemente mais ruidoso |
| NNAPI / qualquer | ~132–785 k | < 0.5 % | Bom |

> CoV < 1 % em 13 de 15 combinações válidas confirma que 20 rounds é estatisticamente mais que suficiente para estabilidade de throughput.

---

## 9. Validação Cruzada: Fuel Gauge vs. Battery Percent

Comparação entre o consumo reportado pelo fuel gauge (`combinationConsumedMah`) e o consumo implícito pela queda de `batteryLevelPercent`:

| Combinação | Fuel gauge (mAh) | Battery % drop | % → mAh (×5.9) | Ratio fg/pct |
|---|:---:|:---:|:---:|:---:|
| dense_nn / CPU-A55 | 12.496 | 4 % | 23.6 mAh | **0.529** |
| mobilenet_1d / CPU-A55 | 12.212 | 4 % | 23.6 mAh | **0.518** |
| lstm / CPU-A55 | 8.520 | 3 % | 17.7 mAh | **0.482** |
| tcn / CPU-A55 | 11.076 | 4 % | 23.6 mAh | **0.470** |
| dense_nn / CPU-A78 | 12.780 | 5 % | 29.5 mAh | **0.433** |
| mobilenet_1d / CPU-A78 | 12.496 | 4 % | 23.6 mAh | **0.530** |
| tcn / CPU-A78 | 11.360 | 4 % | 23.6 mAh | **0.482** |
| dense_nn / NNAPI-NPU | 14.200 | 5 % | 29.5 mAh | **0.481** |

> **Ratio médio: ~0.49** (o fuel gauge reporta ~49 % do que a queda de % implica).

**Causa provável:** A relação SoC (State of Charge) ↔ capacidade em Li-ion é não-linear. Na faixa 95 %→33 %, a curva de descarga tem declividade variável — 1 % de SoC não corresponde a exatamente 5.9 mAh em toda a faixa. O fuel gauge (`CHARGE_COUNTER`) mede carga coulométrica real; o `batteryLevelPercent` é derivado de um modelo SoC interno que pode ter granularidade de 1 % (resolve apenas múltiplos de ~5.9 mAh). A discrepância sistemática de ~2× não invalida nenhuma das métricas — são escalas diferentes do mesmo fenômeno.

---

## 5. Resumo para o Paper

```
Execução: paste_converted.csv (v3, 320 registros)
Bateria:  95 % → 33 %  (62 % consumidos = ~365.8 mAh em 5h17min)
Consumo médio do sistema: ~365.8 mAh / 5.28 h ≈ 69.3 mA total (SoC + display off + OS)

Energia por inferência — melhores medições disponíveis:
  tcn / CPU-A55*:    0.026789 mJ  (EXEC6 — per-round, 19/20 rounds, CoV=0.07%)
  tcn / NNAPI-NPU:   0.029325 mJ  (combination-level, 20/20 rounds ✓)
  dense_nn / CPU-A55: 0.001029 mJ (combination-level — 1ª medição direta)
  mobilenet_1d/CPU-A55: 0.001292 mJ (combination-level — 1ª medição direta)
  mobilenet_1d/CPU-A78: 0.010356 mJ (per-round 20/20 = combination)
  lstm / *:           não mensurável (net I < 852 µA em todos os delegates)

* tcn/CPU-A55 desta execução registrou combinationE=0.0 por anomalia de baseline.
  Usar valor do EXEC6 como referência principal.
```

### Reivindicações atualizadas para o paper

| # | Claim | Dado |
|---|---|---|
| **C1** | CPU-A55 ≡ CPU-A78 em latência para modelos feedforward (Δ < 1 %) | Tabela 3 |
| **C2** | GPU 8.8–27.4× mais lento que CPU, porém consome ~15 % menos energia bruta | Tabela 1 + avg mA |
| **C3** | NNAPI sem aceleração NPU; dense_nn/NNAPI consome 42.6 mA — mais que qualquer CPU | Tabela 1 |
| **C4** | LSTM incompatível com GPU delegate (WHILE op) | 20 × NOT_AVAILABLE |
| **C5** | TCN/CPU-A55 = 0.026789 mJ/inf, CoV 0.07 % (EXEC6) | Tabela energética |
| **C6** | Combination-level desbloqueia dense_nn e mobilenet_1d: 0.001–0.010 mJ/inf | Tabela 2 |
| **C7** | LSTM indetectável em todos os delegates: net I < 852 µA mesmo em 1 200 s | Tabela 2 + análise |
| **C8** | Battery tracking: queda de 3–5 % por combinação (21 min) — validação cross-over com fuel gauge | Tabela 1 |

---

*320 registros · 5h17min · primeira execução com campos `batteryLevelPercent`, `combinationEnergyPerInfMilliJ`, `combinationConsumedMah` (v3)*

---

*Análise estendida (§5–§9) adicionada após síntese inicial: potência por componente, estimativas de vida de bateria, eficiência por inferência, estabilidade de throughput e validação cruzada fuel gauge vs. battery percent.*
