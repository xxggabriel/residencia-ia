# 09. Alarmes, Latência de Detecção e Conversão em Ação (`ADWIN` e `DDM`)
**Atualização de Modelos de Aprendizado de Máquina sob Deriva de Conceito — Avaliação de Políticas quanto à Qualidade e ao Custo**

[← Capítulo 08: Custos de Infraestrutura AWS](08-Custos-Infraestrutura-AWS.md) · [Índice (README)](README.md) · [Próximo: 10. Esquecimento, Retenção e Replay →](10-Esquecimento-Retencao-e-Replay.md)

---

## 1. Taxonomia dos Alarmes, Resets e Conversão em Ação (`caused_action`)

A análise granular a seguir baseia-se diretamente nas tabelas `alarms` (**`12.929.156`** eventos de monitoramento), `decisions` (**`7.870`**) e `batches` (**`7.870`**) extraídas do S3 via `selected_attempt` de `origem.ndjson` para as `270` trajetórias operacionais.

Em todas as execuções, os detectores **ADWIN** (`delta=0.002`, `clock=32`) e **DDM** (`warm_start=30`, `warning_threshold=2.0`, `drift_threshold=3.0`) monitoram continuamente o erro binário 0–1 em paralelo:
- Quando o detector governa a política (`adwin_*`, `ddm_*`), atua com papel `trigger`; nas demais políticas (`frozen`, `periodic_*`, `cara*`, `upf`), atua como `monitor` passivo.
- Sempre que ocorre uma promoção (`full_fit` ou `fine_tune`), ambos os detectores são reiniciados (`detector_resets = 2 × (full_fits + fine_tunes)`).

| Dataset | Política | Detector (`trigger`) | Alarmes `drift` | `caused_action=True` | Conversão (%) | Fora de `[cp, cp+10k]` (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `electricity` | `adwin_refit` | `adwin` | 19 | 19 | **100,0%** | — |
| `electricity` | `adwin_finetune` | `adwin` | 19 | 17 | 89,5% | — |
| `electricity` | `ddm_refit` | `ddm` | 45 | 42 | 93,3% | — |
| `electricity` | `ddm_finetune` | `ddm` | 62 | 56 | 90,3% | — |
| `airlines` | `adwin_refit` | `adwin` | 2 | 2 | **100,0%** | — |
| `airlines` | `adwin_finetune` | `adwin` | 2 | 2 | **100,0%** | — |
| `airlines` | `ddm_refit` | `ddm` | 2 | 2 | **100,0%** | — |
| `airlines` | `ddm_finetune` | `ddm` | 3 | 2 | 66,7% | — |
| `insects_abrupt` | `adwin_refit` | `adwin` | 16 | 16 | **100,0%** | **50,0%** |
| `insects_abrupt` | `adwin_finetune` | `adwin` | 15 | 15 | **100,0%** | 53,3% |
| `insects_abrupt` | `ddm_refit` | `ddm` | 11 | 11 | **100,0%** | 54,5% |
| `insects_abrupt` | `ddm_finetune` | `ddm` | 11 | 10 | 90,9% | 63,6% |
| `insects_reocc.` | `adwin_refit` | `adwin` | 43 | 43 | **100,0%** | 81,4% |
| `insects_reocc.` | `adwin_finetune` | `adwin` | 35 | 35 | **100,0%** | **77,1%** |
| `insects_reocc.` | `ddm_refit` | `ddm` | 23 | 23 | **100,0%** | 78,3% |
| `insects_reocc.` | `ddm_finetune` | `ddm` | 17 | 17 | **100,0%** | 94,1% |

*Nota:* quando múltiplos alarmes de *drift* ocorrem dentro do mesmo lote antes do fechamento, apenas um dispara promoção efetiva na fronteira do lote (por exemplo, `19` alarmes → `7` refits em `Electricity · adwin_refit`; `43` alarmes → `35` refits em `INSECTS Recorrente · adwin_refit`).

| ![Alarmes por Política](plot/alertas-detectores-politicas.png) | ![Alarmes por Família de Modelo](plot/alertas-detectores-modelos-insects.png) |
| :---: | :---: |

---

## 2. Latência Exata de Detecção após *Changepoints* no INSECTS

A latência medida em **eventos decorridos** entre cada *changepoint* oficial de Souza et al. (2020) e o primeiro alarme `kind='drift'` subsequente evidencia por que o **ADWIN** supera o **DDM** e explica o colapso do `ddm_finetune`:

| Dataset | *Changepoint* (índice) | `adwin_refit` | `adwin_finetune` | `ddm_refit` | `ddm_finetune` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `INSECTS Abrupto` | `83.859` | **41** | **41** | 828 | **41** |
| `INSECTS Abrupto` | `128.651` | **81** | 9.281 | 5.887 | 932 |
| `INSECTS Abrupto` | `182.320` | 1.420 | **444** | 30.136 | 62.192 |
| `INSECTS Abrupto` | `242.883` | **57** | **57** | 437 | 1.629 |
| `INSECTS Abrupto` | `268.380` | 496 | 1.424 | **90** | 82.993 |
| `INSECTS Recorrente` | `150.683` | 81 | **49** | 3.158 | 6.667 |
| `INSECTS Recorrente` | `301.365` | **39** | 71 | 254 | 13.039 |

- **Reação sub-100 eventos do ADWIN:** em `4` dos `5` *changepoints* do Abrupto (`41`, `81`, `57`, `496` eventos) e em ambos do Recorrente (`81` e `39` eventos), `adwin_refit` detecta a mudança quase imediatamente.
- **Cegueira prolongada do `ddm_finetune`:** após os *changepoints* `182.320` e `268.380` no Abrupto, o DDM demora **`62.192`** e **`82.993` eventos** para cruzar o limiar de `drift`, mantendo o modelo desatualizado por mais de `6–8` lotes inteiros.
- **Alarmes fora das janelas abruptas:** no `INSECTS Recorrente`, `77,1–94,1%` dos alarmes ocorrem fora de `[cp, cp + 10k]` porque, além dos `2` *changepoints* anotados entre as `3` réplicas, cada réplica contém **`14` trocas internas de composição de espécies** (`44` mudanças estruturais reais ao todo no fluxo).

![Latência após Changepoints](plot/alarmes-latencia-changepoints.png)

---

## 3. DDM `warning` vs. `drift` e Taxa de Conversão

Agrupando eventos consecutivos de `kind='warning'` (lacuna $\le 10$ eventos) em episódios distintos, quantificamos quantos episódios de aviso efetivamente progridem para `drift`:

| Dataset | Política | Eventos `warning` | Episódios `warning` | Episódios convertidos em `drift` | Taxa de conversão |
| --- | --- | ---: | ---: | ---: | ---: |
| `electricity` | `ddm_refit` | 2.925 | 109 | 47 | 43,1% |
| `electricity` | `ddm_finetune` | 2.791 | 138 | 73 | **52,9%** |
| `airlines` | `ddm_refit` | 13.711 | 6 | 2 | 33,3% |
| `airlines` | `ddm_finetune` | 10.217 | 11 | 3 | 27,3% |
| `insects_abrupt` | `ddm_refit` | 52.368 | 126 | 11 | **8,7%** |
| `insects_abrupt` | `ddm_finetune` | 101.831 | 115 | 11 | **9,6%** |
| `insects_reocc.` | `ddm_refit` | 58.818 | 183 | 23 | 12,6% |
| `insects_reocc.` | `ddm_finetune` | 160.552 | 104 | 17 | 16,3% |
| `insects_reocc.` | `frozen` | 103.705 | 49 | 7 | 14,3% |

**Diagnóstico estrutural do DDM:** no INSECTS, o monitor DDM entra em zona de *warning* durante **`52 mil` a `160 mil` eventos**, mas **menos de `17%` dos episódios** atingem `drift_threshold = 3.0`. Quando o erro médio se estabiliza em um patamar elevado sem picos súbitos (como em `frozen` ou após *fine-tuning* ruim), $p_{\min} + 3 s_{\min}$ deixa de ser ultrapassado, reduzindo o número de disparos úteis.

![DDM Warnings vs Drifts](plot/alarmes-warnings-vs-drifts.png)

---

## 4. Linhas do Tempo Individuais (20 Trajetórias: Acurácia, F1, Alarmes e `effective_from`)

### 4.1 Electricity
| `adwin_refit` | `ddm_refit` | `adwin_finetune` |
| :---: | :---: | :---: |
| ![Electricity ADWIN Refit](plot/timeline-individual-electricity-adwin_refit.png) | ![Electricity DDM Refit](plot/timeline-individual-electricity-ddm_refit.png) | ![Electricity ADWIN FT](plot/timeline-individual-electricity-adwin_finetune.png) |

| `ddm_finetune` | `cara` |
| :---: | :---: |
| ![Electricity DDM FT](plot/timeline-individual-electricity-ddm_finetune.png) | ![Electricity CARA](plot/timeline-individual-electricity-cara.png) |

### 4.2 Airlines
| `adwin_refit` | `ddm_refit` | `adwin_finetune` |
| :---: | :---: | :---: |
| ![Airlines ADWIN Refit](plot/timeline-individual-airlines-adwin_refit.png) | ![Airlines DDM Refit](plot/timeline-individual-airlines-ddm_refit.png) | ![Airlines ADWIN FT](plot/timeline-individual-airlines-adwin_finetune.png) |

| `ddm_finetune` | `cara` |
| :---: | :---: |
| ![Airlines DDM FT](plot/timeline-individual-airlines-ddm_finetune.png) | ![Airlines CARA](plot/timeline-individual-airlines-cara.png) |

### 4.3 INSECTS Abrupto
| `adwin_refit` | `ddm_refit` | `adwin_finetune` |
| :---: | :---: | :---: |
| ![INSECTS Abrupto ADWIN Refit](plot/timeline-individual-insects_abrupt_imbalanced-adwin_refit.png) | ![INSECTS Abrupto DDM Refit](plot/timeline-individual-insects_abrupt_imbalanced-ddm_refit.png) | ![INSECTS Abrupto ADWIN FT](plot/timeline-individual-insects_abrupt_imbalanced-adwin_finetune.png) |

| `ddm_finetune` | `cara` |
| :---: | :---: |
| ![INSECTS Abrupto DDM FT](plot/timeline-individual-insects_abrupt_imbalanced-ddm_finetune.png) | ![INSECTS Abrupto CARA](plot/timeline-individual-insects_abrupt_imbalanced-cara.png) |

### 4.4 INSECTS Recorrente
| `adwin_refit` | `ddm_refit` | `adwin_finetune` |
| :---: | :---: | :---: |
| ![INSECTS Recorrente ADWIN Refit](plot/timeline-individual-insects_incremental_abrupt_reoccurring_imbalanced-adwin_refit.png) | ![INSECTS Recorrente DDM Refit](plot/timeline-individual-insects_incremental_abrupt_reoccurring_imbalanced-ddm_refit.png) | ![INSECTS Recorrente ADWIN FT](plot/timeline-individual-insects_incremental_abrupt_reoccurring_imbalanced-adwin_finetune.png) |

| `ddm_finetune` | `cara` |
| :---: | :---: |
| ![INSECTS Recorrente DDM FT](plot/timeline-individual-insects_incremental_abrupt_reoccurring_imbalanced-ddm_finetune.png) | ![INSECTS Recorrente CARA](plot/timeline-individual-insects_incremental_abrupt_reoccurring_imbalanced-cara.png) |
