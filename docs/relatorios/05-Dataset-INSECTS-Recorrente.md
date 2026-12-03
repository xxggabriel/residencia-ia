# 05. Estudo de Caso: INSECTS Recorrente (`insects-reoccurring-retraining` & `streaming`)
**Atualização de Modelos de Aprendizado de Máquina sob Deriva de Conceito — Avaliação de Políticas quanto à Qualidade e ao Custo**

[← Capítulo 04: Dataset INSECTS Abrupto](04-Dataset-INSECTS-Abrupto.md) · [Índice (README)](README.md) · [Próximo: 06. Refit vs. Fine-Tuning e Janelas →](06-Familias-Refit-vs-FineTuning-e-Janelas.md)

---

## 1. Natureza da Deriva, Colapso do `frozen` e *Changepoints*

O fluxo **INSECTS Incremental-Abrupt-Reoccurring Imbalanced** (`452.044` eventos totais, `442.044` eventos na coorte factual com `label_delay = 3`, 6 classes `C0–C5`) combina **recorrência entre `3` réplicas ambientais quase idênticas** (`r = 0,988–0,992` em $P(y)$ e `r = 0,95` nos sensores) separadas por **2 *changepoints* abruptos anotados** nos índices:
- **`150.683`** (`~D14`) e **`301.365`** (`~D29`).

Dentro de cada uma das `3` réplicas ocorrem **`14` trocas internas de composição de espécies** nas mesmas posições relativas (`4k, 8k, 18k, 22k, 33k, 40k, 54k, 65k, 80k, 99k, 118k, 127k, 137k, 144k`), totalizando **`44` mudanças estruturais reais** (`14 × 3 + 2`). Esse padrão explica tanto a magnitude da perda de conceito (`88%` da perda de AUC frente a `12%` de *covariate shift*) quanto o fato de `cara` e `cara_cumulative` executarem exatamente **`44` *full fits*** na campanha.

Diferentemente do `INSECTS Abrupto`, onde `frozen` ainda retinha `0,5539` de F1 Macro, no **INSECTS Recorrente** o modelo congelado **`frozen` colapsa integralmente** para **acurácia `0,2613` e F1 Macro `0,2265`** (`ROC-AUC = 0,6124`, `Log Loss = 3,3351`). Políticas adaptativas são obrigatórias e entregam ganhos de até **`+0,3401` em F1 Macro**.

**Cobertura das campanhas:**
- `insects-reoccurring-retraining`: **`357 / 366` (97,5%)** — `195` `original` + `162` `reexecucao`; `9` falhas em `rf` (`adwin_refit`×3, `ddm_refit`×3, `periodic_refit_history`×3).
- `insects-reoccurring-streaming`: **`30 / 36` (83,3%)** — `27` `original` + `3` `reexecucao`; `3` `FAILED` em `arf · online` e `3` `RUNNING` em `leveraging_bagging · online`.

---

## 2. Ranking Completo das Políticas com XGBoost ($\alpha = 0{,}30$)

| Pos. | Política | Acurácia | F1 Macro | Balanced Acc | AP (PR-AUC) | ROC-AUC | Log Loss | Wall (s) | RSS (MiB) | Full Fits | Fine-Tunes | $C_{0{,}30}$ |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `cara` | 0,7024 | **0,5666** | **0,5618** | 0,5727 | 0,8873 | 1,1266 | 535,08 | 1.081 | 44 | 0 | 26,4841 |
| 1 | `cara_cumulative` | 0,7024 | **0,5666** | **0,5618** | 0,5727 | 0,8873 | 1,1266 | 379,61 | 1.088 | 44 | 0 | 26,4841 |
| 3 | `periodic_refit_recent` | 0,6772 | 0,5449 | 0,5425 | 0,5476 | 0,8703 | 1,2650 | 306,36 | 942 | 22 | 0 | 20,9684 |
| 4 | `adwin_refit` | **0,7068** | 0,5423 | 0,5411 | **0,6021** | **0,9115** | **0,8039** | 1.322,46 | 1.177 | 35 | 0 | 23,5572 |
| 5 | `periodic_refit_history` | 0,7042 | 0,5406 | 0,5396 | 0,5974 | 0,9095 | 0,8169 | 659,71 | 1.002 | 22 | 0 | 19,7734 |
| 6 | `ddm_refit` | 0,7027 | 0,5395 | 0,5383 | 0,5975 | 0,9096 | 0,8186 | 748,07 | 1.023 | 19 | 0 | 18,9425 |
| 7 | `cara_periodic` | 0,6703 | 0,5379 | 0,5360 | 0,5445 | 0,8681 | 1,2884 | 543,16 | 1.108 | 21 | 0 | 20,9742 |
| 8 | `periodic_finetune_history` | 0,6657 | 0,5337 | 0,5292 | 0,5576 | 0,8894 | 0,9665 | 555,98 | 1.192 | 0 | 22 | **14,9322** |
| 9 | `periodic_finetune_recent` | 0,6188 | 0,5093 | 0,5121 | 0,4736 | 0,8283 | 2,6369 | 209,51 | 1.138 | 0 | 22 | 17,0290 |
| 10 | `adwin_finetune` | 0,6247 | 0,5072 | 0,5079 | 0,4734 | 0,8187 | 3,0593 | 328,57 | 1.239 | 0 | 28 | 16,7977 |
| 11 | `upf` *(3 seeds)* | 0,6322 ± 0,0740 | 0,4912 ± 0,0580 | 0,4958 ± 0,0645 | 0,4951 | 0,8341 | 1,6219 ± 0,2279 | 776,52 | 1.229 | 5,33 | 0 | 18,1139 |
| 12 | `ddm_finetune` | 0,5755 | 0,4798 | 0,4845 | 0,4330 | 0,8009 | 3,5873 | 253,17 | 1.125 | 0 | 16 | 19,1610 |
| 13 | `frozen` | 0,2613 | 0,2265 | 0,2258 | 0,2529 | 0,6124 | 3,3351 | **46,74** | **889** | 0 | 0 | 33,2574 |

### Detalhamento por *Seed* da Política Estocástica `upf` (`xgboost`)

| *Seed* | Acurácia | F1 Macro | Balanced Acc | Log Loss | Wall (s) | Full Fits | Observação |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `42` | 0,6592 | 0,5132 | 0,5239 | 1,6651 | 769,65 | 5 | 5 refits espaçados; boa recuperação pós-drift |
| `43` | **0,6889** | **0,5349** | **0,5416** | **1,3756** | 764,66 | 5 | Melhor alinhamento aos regimes com apenas 5 refits |
| `44` | 0,5486 | 0,4255 | 0,4219 | 1,8251 | 795,25 | 6 | Apesar de 6 refits, atraso na transição derruba F1 |

| ![Qualidade INSECTS Recorrente](plot/detalhe-qualidade-insects_incremental_abrupt_reoccurring_imbalanced.png) | ![Recursos INSECTS Recorrente](plot/detalhe-recursos-insects_incremental_abrupt_reoccurring_imbalanced.png) |
| :---: | :---: |

---

## 3. Interpretação Causal e Comparação XGBoost vs. Random Forest vs. Streaming

1. **Eficiência computacional de `cara_cumulative` vs. `adwin_refit`:** `cara` e `cara_cumulative` atingem o topo em F1 Macro (`0,5666`, `+0,3401` vs. `frozen`) com `44` refits, porém `cara_cumulative` consome **`379,61 s`**, sendo **`3,48×` mais rápida** que `adwin_refit` (`1.322,46 s`, F1 `0,5423`, `35` refits). Isso ocorre porque `adwin_refit` acumula o histórico completo (`1.014,44 s` só em `candidate_fit_seconds`), enquanto `cara_cumulative` limpa/restringe a janela efetiva com menor sobrecarga de ajuste.
2. **Menor custo combinado $C_{0{,}30}$ (`periodic_finetune_history = 14,9322`):** custa **menos da metade de `frozen` (`33,2574`)** porque reduz drasticamente os erros sem pagar a penalidade $\alpha \cdot R$ de refits completos.
3. **Random Forest (`rf`) e Streaming (River):** conforme a tabela abaixo, `rf · cara` acompanha de perto `xgboost · cara` (`0,5645` vs. `0,5666` F1), enquanto modelos incrementais `naive_bayes` (`0,4410` F1) e `hoeffding` (`0,3693` F1) consomem `9–14×` mais tempo de CPU (`4.256–5.341 s`) entregando qualidade muito inferior:

| Família · Modelo · Política | Acurácia | F1 Macro | Balanced Acc | Log Loss | Wall (s) | RSS (MiB) | Full Fits / Updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rf · cara` *(3 seeds)* | **0,7062 ± 0,0005** | **0,5645 ± 0,0005** | **0,5592** | **1,4642** | 507,89 | 733 | `44` refits |
| `rf · cara_cumulative` *(3 seeds)* | **0,7062 ± 0,0005** | **0,5645 ± 0,0005** | **0,5592** | **1,4642** | 549,61 | 739 | `44` refits |
| `rf · periodic_refit_recent` *(3 seeds)* | 0,6809 ± 0,0001 | 0,5424 ± 0,0002 | 0,5400 | 1,6854 | 475,15 | 2.076 | `22` refits |
| `rf · cara_periodic` *(3 seeds)* | 0,6730 ± 0,0001 | 0,5345 ± 0,0002 | 0,5329 | 1,7302 | 446,34 | 727 | `21` refits |
| `rf · upf` *(3 seeds)* | 0,6604 ± 0,0087 | 0,5166 ± 0,0132 | 0,5250 | 2,2163 | 570,51 | 1.681 | `5,67` refits |
| `rf · frozen` *(3 seeds)* | 0,2580 ± 0,0068 | 0,2147 ± 0,0024 | 0,2212 | 5,6523 | **62,81** | 1.014 | `0` refits |
| `naive_bayes · online` | 0,5225 | 0,4410 | 0,4971 | 3,4181 | 5.341,34 | 968 | `452.043` updates |
| `hoeffding · online` | 0,3977 | 0,3693 | 0,4298 | 7,2139 | 4.256,21 | 626 | `452.043` updates |
| `majority · online` | 0,4024 | 0,2133 | 0,2473 | 20,6405 | 965,52 | 874 | `452.043` updates |
| `no_change · online` | 0,2813 | 0,2106 | 0,2106 | 24,8244 | 1.132,06 | 1.137 | `452.043` updates |
| `arf · frozen` *(online falhou)* | 0,2773 | 0,0724 | 0,1667 | 24,9611 | 847,65 | 912 | `0` updates |

4. **Por que `frozen` colapsa em todas as classes:** nos painéis da matriz de confusão e revocação por classe ([Capítulo 04](04-Dataset-INSECTS-Abrupto.md)), `frozen` falha globalmente em todas as 6 classes (`C0: 0,151`, `C1: 0,453`, `C2: 0,158`, `C3: 0,058`, `C4: 0,229`, `C5: 0,306`), confundindo `47%` de C0 com C5, `40%` de C4 com C0 e `65%` de C5 com C1. Já `cara` restaura a diagonal principal (`C0: 0,782`, `C1: 0,747`, `C2: 0,304`, `C4: 0,685`, `C5: 0,757`).

![Timeline INSECTS Recorrente](plot/timeline-alertas-insects_incremental_abrupt_reoccurring_imbalanced.png)

---

## 4. Trajetórias de Candidatos e Modelo em Uso (Incluindo *Seeds* Individuais da `upf`)

| `frozen` | `adwin_refit` | `ddm_refit` |
| :---: | :---: | :---: |
| ![Recorrente frozen](plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-frozen.png) | ![Recorrente adwin_refit](plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-adwin_refit.png) | ![Recorrente ddm_refit](plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-ddm_refit.png) |

| `adwin_finetune` | `ddm_finetune` | `periodic_refit_history` |
| :---: | :---: | :---: |
| ![Recorrente adwin_finetune](plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-adwin_finetune.png) | ![Recorrente ddm_finetune](plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-ddm_finetune.png) | ![Recorrente periodic_refit_history](plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-periodic_refit_history.png) |

| `periodic_refit_recent` | `periodic_finetune_history` | `periodic_finetune_recent` |
| :---: | :---: | :---: |
| ![Recorrente periodic_refit_recent](plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-periodic_refit_recent.png) | ![Recorrente periodic_finetune_history](plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-periodic_finetune_history.png) | ![Recorrente periodic_finetune_recent](plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-periodic_finetune_recent.png) |

| `cara` | `cara_cumulative` | `cara_periodic` |
| :---: | :---: | :---: |
| ![Recorrente cara](plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-cara.png) | ![Recorrente cara_cumulative](plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-cara_cumulative.png) | ![Recorrente cara_periodic](plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-cara_periodic.png) |

| `upf` (média ± DP, 3 seeds) |
| :---: |
| ![Recorrente upf](plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-upf.png) |

### Trajetórias Individuais por *Seed* da Política `upf` (`42`, `43`, `44`)

| `seed 42` (`F1 = 0,5132`) | `seed 43` (`F1 = 0,5349`) | `seed 44` (`F1 = 0,4255`) |
| :---: | :---: | :---: |
| ![Recorrente upf s42](plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-upf-seed42.png) | ![Recorrente upf s43](plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-upf-seed43.png) | ![Recorrente upf s44](plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-upf-seed44.png) |
