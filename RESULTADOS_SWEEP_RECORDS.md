# Resultados — sweep_records.csv
## Galaxy Watch Ultra · Exynos W1000 (3 nm) · execução mais recente

> **Fonte:** `sweep_records.csv` (20 colunas — formato v3)
> **Registros:** 320 (4 modelos × 4 delegates × 20 rounds) + 20 NOT_AVAILABLE (lstm/GPU)
> **Duração:** 314.3 min ≈ **5 h 14 min**
> **Bateria:** 93 % → 32 %  (consumo total: **61 % ≈ 359.9 mAh**)

---

## 1. Temperatura — Qual Esquenta Mais

Ranking completo por temperatura média durante inferência (°C):

| # | Combinação | Faixa (°C) | Média |
|:---:|---|:---:|:---:|
| 1 🔴 | **dense_nn / CPU-A55** | 36.0–36.7 | **36.5°C** |
| 2 | mobilenet_1d / CPU-A55 | 35.5–36.5 | 36.3°C |
| 3 | lstm / CPU-A55 | 34.9–35.7 | 35.2°C |
| 4 | tcn / CPU-A55 | 34.1–34.9 | 34.6°C |
| 5 | dense_nn / CPU-A78 | 33.2–34.3 | 34.1°C |
| 6 | mobilenet_1d / CPU-A78 | 32.6–33.3 | 33.0°C |
| 7 | lstm / CPU-A78 | 30.1–31.7 | 30.9°C |
| 8 | tcn / CPU-A78 | 29.2–30.3 | 30.1°C |
| 9 | mobilenet_1d / NNAPI-NPU | 28.2–29.4 | 29.2°C |
| 10 | dense_nn / GPU-Mali | 28.8–29.5 | 29.1°C |
| 11 | dense_nn / NNAPI-NPU | 26.5–29.5 | 28.7°C |
| 12 | mobilenet_1d / GPU-Mali | 27.8–28.3 | 28.1°C |
| 13 | lstm / NNAPI-NPU | 27.1–28.3 | 27.6°C |
| 14 | tcn / GPU-Mali | 27.1–27.6 | 27.4°C |
| 15 🟢 | **tcn / NNAPI-NPU** | 26.2–27.6 | **27.3°C** |

### Padrão térmico

- **CPU-A55 é o delegate mais quente** em todos os modelos. Os 4 núcleos de eficiência rodando em paralelo a carga total geram mais calor por conjunto que o único núcleo A78.
- **A diferença CPU-A55 vs CPU-A78 é de ~2–4°C** para o mesmo modelo — consistente com maior dissipação acumulada de 4 núcleos vs 1.
- **GPU-Mali e NNAPI-NPU aparecem mais frios (27–29°C), mas há um confound importante:** a ordem de execução do sweep é CPU-A55 → CPU-A78 → GPU → NNAPI, ou seja, GPU e NNAPI são executados nas últimas ~2 horas, quando o dispositivo já resfriou progressivamente. A diferença de ~7–9°C entre CPU-A55 e NNAPI não pode ser atribuída exclusivamente ao delegate — parte dela reflete o estado térmico acumulado do dispositivo ao longo do sweep. Para isolamento térmico real por delegate seria necessário executar cada combinação com dispositivo à temperatura ambiente de referência.
- **Nenhuma combinação apresentou throttling térmico** — sem tendência de latência crescente ao longo dos 20 rounds em nenhuma configuração.

---

## 2. Latência — Tabela Consolidada

| Modelo | CPU-A55 | CPU-A78 | GPU-Mali | NNAPI-NPU |
|--------|---------|---------|----------|-----------|
| dense_nn | 0.0687 ± 0.0114 ms (16.6 %) ¹ | **0.0651 ± 0.0001 ms** (0.17 %) | 1.802 ± 0.031 ms (1.73 %) | 0.0656 ± 0.0001 ms (0.20 %) |
| mobilenet_1d | 0.1187 ± 0.0005 ms (0.42 %) | 0.1186 ± 0.0002 ms (0.13 %) | 2.301 ± 0.029 ms (1.26 %) | **0.1186 ± 0.0001 ms** (0.11 %) |
| lstm | 2.9954 ± 0.0165 ms (0.55 %) | 2.9823 ± 0.0207 ms (0.69 %) | N/A | **2.9609 ± 0.0172 ms** (0.58 %) |
| tcn | 0.3927 ± 0.0004 ms (0.10 %) | 0.3934 ± 0.0003 ms (0.07 %) | 3.470 ± 0.047 ms (1.34 %) | **0.3926 ± 0.0003 ms** (0.08 %) |

> ¹ dense_nn/CPU-A55: CoV 16.6 % devido ao round 1 com latência elevada (warm-up JIT residual). Excluindo R1: CoV = 0.11 %.

### Overhead GPU vs CPU-A78

| Modelo | GPU (ms) | CPU-A78 (ms) | Fator |
|--------|:--------:|:------------:|:-----:|
| dense_nn | 1.802 | 0.0651 | **27.7×** mais lento |
| mobilenet_1d | 2.301 | 0.1186 | **19.4×** mais lento |
| tcn | 3.470 | 0.3934 | **8.8×** mais lento |

---

## 3. Energia por Inferência — PRIMEIRA MEDIÇÃO GPU

Esta execução produziu pela primeira vez valores combination-level para o delegate GPU-Mali e para combinações CPU antes não mensuráveis.

### Tabela completa combination-level (mJ/inf)

| Modelo | CPU-A55 | CPU-A78 | GPU-Mali | NNAPI-NPU |
|--------|:-------:|:-------:|:--------:|:---------:|
| dense_nn | **0.001036** | **0.001743** | **0.083986** ← *novo* | **0.001755** |
| mobilenet_1d | **0.001286** | **0.010687** | **0.099375** ← *novo* | **0.002993** |
| lstm | 0.0 (n/d) | 0.0 (n/d) | N/A | 0.0 (n/d) |
| tcn | 0.0 (n/d) | **0.001333** ← *novo* | **0.149563** ← *novo* | **0.001330** ← *novo* |

> **n/d** = não detectável — net I abaixo do limiar físico do fuel gauge.

### Penalidade energética do GPU por inferência

| Modelo | GPU (mJ/inf) | Melhor CPU (mJ/inf) | GPU pior por |
|--------|:-----------:|:-------------------:|:------------:|
| dense_nn | 0.083986 | 0.001036 (A55) | **81×** |
| mobilenet_1d | 0.099375 | 0.001286 (A55) | **77×** |
| tcn | 0.149563 | 0.001333 (A78) | **112×** |

> O GPU é 77–112× **mais caro energeticamente por inferência** que CPU. O penalidade de latência (8.8–27.7×) é menor que a energética — o GPU consome corrente mesmo durante o overhead de submissão de kernels.

### NNAPI vs CPU-A55

| Modelo | NNAPI (mJ/inf) | CPU-A55 (mJ/inf) | Razão |
|--------|:--------------:|:----------------:|:-----:|
| dense_nn | 0.001755 | 0.001036 | **1.69×** mais caro |
| mobilenet_1d | 0.002993 | 0.001286 | **2.33×** mais caro |
| tcn | 0.001330 | — (n/d) | — |

> NNAPI sem aceleração NPU: consome ~1.7–2.3× mais energia/inf que CPU-A55 com overhead de driver (não de computação real).

### Nota metodológica: per-round overestima TCN em 20×

O método per-round (delta de 60 s por round) captura **1 passo fixo de 17.038 µA** do fuel gauge sempre que o contador avança, independentemente da corrente real de inferência. Para TCN/CPU, onde o net real é pequeno (~880 µA), qualquer round em que o contador avance por flutuação do sistema registra o passo cheio, produzindo um valor inflado.

```
Per-round TCN (quando 1 passo avança):  0.026633 mJ/inf  ← artefato de quantização
Combination-level TCN/CPU-A78:          0.001333 mJ/inf  ← valor real
Combination-level TCN/NNAPI-NPU:        0.001330 mJ/inf  ← confirmação cruzada

Discrepância: 0.026633 / 0.001333 = 20×  overestimate pelo per-round
```

O combination-level (delta sobre os 1.200 s completos) dilui o efeito do passo de quantização por todos os ~2,95 M de inferências do sweep — é o único método confiável para modelos com net I < 17.038 µA.

---

## 4. Gasto Energético Total — Qual Gasta Mais

### Por combinação: corrente bruta e gross mAh

| Combinação | Início % | Fim % | Δ% | Gross mAh | Avg mA |
|---|:---:|:---:|:---:|:---:|:---:|
| dense_nn / CPU-A55 | 93 % | 88 % | −5 % | 12.496 mAh | 37.5 mA |
| mobilenet_1d / CPU-A55 | 88 % | 84 % | −4 % | 12.212 mAh | 36.6 mA |
| lstm / CPU-A55 | 84 % | 81 % | −3 % | 8.804 mAh | 26.4 mA |
| tcn / CPU-A55 | 80 % | 77 % | −3 % | 11.076 mAh | 33.2 mA |
| dense_nn / CPU-A78 | 76 % | 72 % | −4 % | 13.348 mAh | 40.0 mA |
| mobilenet_1d / CPU-A78 | 71 % | 67 % | −4 % | 12.780 mAh | 38.3 mA |
| lstm / CPU-A78 | 67 % | 64 % | −3 % | 8.804 mAh | 26.4 mA |
| tcn / CPU-A78 | 63 % | 60 % | −3 % | 11.644 mAh | 34.9 mA |
| dense_nn / GPU-Mali | 59 % | 56 % | −3 % | 9.656 mAh | 29.0 mA |
| mobilenet_1d / GPU-Mali | 56 % | 53 % | −3 % | 9.372 mAh | 28.1 mA |
| lstm / GPU-Mali | — | — | — | — NOT_AVAILABLE | — |
| tcn / GPU-Mali | 52 % | 49 % | −3 % | 9.372 mAh | 28.1 mA |
| dense_nn / NNAPI-NPU | 49 % | 44 % | −5 % | 13.348 mAh | 40.0 mA |
| mobilenet_1d / NNAPI-NPU | 44 % | 39 % | −5 % | 13.348 mAh | 40.0 mA |
| lstm / NNAPI-NPU | 39 % | 36 % | −3 % | 9.088 mAh | 27.3 mA |
| tcn / NNAPI-NPU | 36 % | 32 % | −4 % | 11.644 mAh | 34.9 mA |

### Ranking de corrente média (gross mA): maior → menor

1. **dense_nn/NNAPI + mobilenet_1d/NNAPI — 40.0 mA** ← mais gasto bruto
2. dense_nn/CPU-A78 — 40.0 mA (empate)
3. mobilenet_1d/CPU-A78 — 38.3 mA
4. dense_nn/CPU-A55 — 37.5 mA
5. mobilenet_1d/CPU-A55 — 36.6 mA
6. tcn/CPU-A78 + tcn/NNAPI — 34.9 mA
7. tcn/CPU-A55 — 33.2 mA
8. lstm/NNAPI-NPU — 27.3 mA
9. lstm/CPU-A78 + lstm/CPU-A55 — 26.4 mA
10. tcn/GPU + mobilenet_1d/GPU — 28.1 mA
11. **lstm/CPU — 26.4 mA** ← menos gasto bruto (excluindo GPU com NOT_AVAILABLE)

> CPU-A78 consome mais corrente total que CPU-A55 para modelos feedforward (+2–7 %) — o núcleo de alta performance a voltagem maior compensa a maior eficiência por operação com maior corrente total.

---

## 5. Análise de Baseline — Por Que o TCN/CPU-A55 é Indetectável

O campo `baselineCurrentUa` revela que a medição de baseline é **quantizada em passos do fuel gauge**:

| Tipo de combinação | Baseline registrada | Passos fuel gauge |
|---|:---:|:---:|
| CPU-A55, CPU-A78, NNAPI | ~33.850–34.075 µA | **2 × 17.038 µA** |
| GPU-Mali | ~16.897–17.032 µA | **1 × 17.038 µA** |

O baseline não reflete a corrente real de idle — é o delta do `CHARGE_COUNTER` capturado em 60 s, sujeito à mesma quantização das inferências.

**Por que o TCN/CPU-A55 é indetectável:**
- Baseline = 2 passos = 33.896 µA
- TCN gross durante inferência = 33.2 mA → net = 33.200 − 33.896 = **−0.7 mA** (negativo)
- `coerceAtLeast(0.0)` → resultado clampado para zero

**Por que o GPU consegue medir energia:**
- Baseline GPU = 1 passo = ~17 µA
- GPU durante inferência draw muito mais que 17 mA → net positivo e alto → detectável

A combinação `tcn/CPU-A55` é **estruturalmente indetectável** nesta plataforma com `CHARGE_COUNTER`: o TCN não aumenta a corrente total acima do patamar de 2 passos do baseline. Não é artefato de execução — é limitação física.

---

## 6. Eficiência por Inferência — Ranking Completo

### Throughput por combinação

Inferências realizadas por round (janela de 60 s) e throughput efetivo:

| Combinação | Infs/round (média) | Infs/s | Latência média |
|---|:---:|:---:|:---:|
| dense_nn / CPU-A55 | 760.256 | 14.561/s | 0.0687 ms |
| dense_nn / CPU-A78 | 790.200 | 15.365/s | 0.0651 ms |
| dense_nn / GPU-Mali | 32.807 | 555/s | 1.802 ms |
| dense_nn / NNAPI-NPU | 784.806 | 15.250/s | 0.0656 ms |
| mobilenet_1d / CPU-A55 | 459.134 | 8.427/s | 0.1187 ms |
| mobilenet_1d / CPU-A78 | 460.386 | 8.429/s | 0.1186 ms |
| mobilenet_1d / GPU-Mali | 25.746 | 435/s | 2.301 ms |
| mobilenet_1d / NNAPI-NPU | 460.277 | 8.434/s | 0.1186 ms |
| lstm / CPU-A55 | 19.928 | 334/s | 2.9954 ms |
| lstm / CPU-A78 | 20.016 | 335/s | 2.9823 ms |
| lstm / NNAPI-NPU | 20.159 | 338/s | 2.9609 ms |
| tcn / CPU-A55 | 147.896 | 2.547/s | 0.3927 ms |
| tcn / CPU-A78 | 147.612 | 2.542/s | 0.3934 ms |
| tcn / GPU-Mali | 17.106 | 288/s | 3.470 ms |
| tcn / NNAPI-NPU | 148.017 | 2.547/s | 0.3926 ms |

> Infs/s = 1000 ÷ latência média (ms). CPU-A55 tem throughput ligeiramente menor que CPU-A78 para dense_nn por conta do round 1 com warm-up JIT (0.114 ms) que eleva a média. Excluindo R1, CPU-A55 e CPU-A78 são equivalentes.

### Ranking de eficiência energética (mJ/inf)

Usando combination-level como referência canônica:

| Ranking | Combinação | mJ/inf | Infs/s | µJ/inf |
|:---:|---|:---:|:---:|:---:|
| 1 🏆 | dense_nn / CPU-A55 | **0.001036** | 14.561/s | 1.04 |
| 2 | mobilenet_1d / CPU-A55 | 0.001286 | 8.427/s | 1.29 |
| 3 | tcn / NNAPI-NPU | 0.001330 | 2.547/s | 1.33 |
| 4 | tcn / CPU-A78 | 0.001333 | 2.542/s | 1.33 |
| 5 | dense_nn / CPU-A78 | 0.001743 | 15.365/s | 1.74 |
| 6 | dense_nn / NNAPI-NPU | 0.001755 | 15.250/s | 1.76 |
| 7 | mobilenet_1d / NNAPI-NPU | 0.002993 | 8.434/s | 2.99 |
| 8 | mobilenet_1d / CPU-A78 | 0.010687 | 8.429/s | 10.7 |
| 9 | dense_nn / GPU-Mali | 0.083986 | 555/s | 84.0 |
| 10 | mobilenet_1d / GPU-Mali | 0.099375 | 435/s | 99.4 |
| 11 | tcn / GPU-Mali | **0.149563** | 288/s | 149.6 |

> CPU-A55 é o delegate **mais eficiente energeticamente** para dense_nn e mobilenet_1d.
> TCN tem melhor eficiência via NNAPI-NPU e CPU-A78 (CPU-A55 é estruturalmente indetectável).
> GPU é 77–112× menos eficiente por inferência — contra-indicado para wearables.

---

## 7. Resumo para o Paper

### Tabela energética canônica (combination-level, esta execução)

```
Modelo / Delegate     mJ/inf         Observação
─────────────────────────────────────────────────────────────────
dense_nn  / CPU-A55   0.001036       ✓ confirmado (2ª exec v3)
dense_nn  / CPU-A78   0.001743       ✓ NOVA medição
dense_nn  / GPU-Mali  0.083986       ✓ PRIMEIRA medição GPU
dense_nn  / NNAPI     0.001755       ✓ NOVA medição

mobilenet / CPU-A55   0.001286       ✓ confirmado (2ª exec v3)
mobilenet / CPU-A78   0.010687       ✓ consistente com anterior
mobilenet / GPU-Mali  0.099375       ✓ PRIMEIRA medição GPU
mobilenet / NNAPI     0.002993       ✓ consistente com anterior

lstm      / *         0.0            hardware limit (net I < 852 µA)

tcn       / CPU-A55   0.0            estruturalmente indetectável (net negativo)
tcn       / CPU-A78   0.001333       ✓ combination-level (per-round overestima 20×)
tcn       / GPU-Mali  0.149563       ✓ PRIMEIRA medição GPU
tcn       / NNAPI     0.001330       ✓ NOVA medição
```

### Claims atualizados para o paper

| # | Claim | Dado |
|---|---|---|
| **C1** | CPU-A55 ≡ CPU-A78 em latência feedforward (Δ < 1 %) | Tabela latência |
| **C2** | GPU 8.8–27.7× mais lento que CPU | Tabela latência |
| **C3** | GPU 77–112× mais caro energeticamente por inferência | Tabela energia §3 |
| **C4** | NNAPI sem aceleração NPU; 1.7–2.3× mais caro que CPU-A55 | §3 NNAPI vs CPU |
| **C5** | LSTM incompatível com GPU delegate (WHILE op) | 20 × NOT_AVAILABLE |
| **C6** | CPU-A55 é o delegate ótimo: menor energia/inf + térmica razoável | §6 ranking |
| **C7** | LSTM indetectável em todos os delegates (net I < limiar) | §3 tabela + §5 |
| **C8** | TCN/CPU-A55 indetectável estruturalmente (net negativo) | §5 análise baseline |
| **C9** | Battery tracking: queda 3–5 % por combinação (21 min) | Tabela §4 |
| **C10** | Per-round overestima TCN em 20×: fuel gauge captura 1 passo fixo (17 µA) independente da corrente real; combination-level é o único método confiável | §3 revisão + §5 |

---

*320 registros · 5h14min · bateria 93%→32% · primeira execução com medição GPU combination-level*
