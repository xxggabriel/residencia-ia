# 04. Estudo de Caso: INSECTS Abrupto (`insects-abrupt-retraining` & `streaming`)
**Atualização de Modelos de Aprendizado de Máquina sob Deriva de Conceito — Avaliação de Políticas quanto à Qualidade e ao Custo**

[← Capítulo 03: Dataset Airlines](03-Dataset-Airlines.md) · [Índice (README)](README.md) · [Próximo: 05. Dataset INSECTS Recorrente →](05-Dataset-INSECTS-Recorrente.md)

---

## 1. Natureza da Deriva e *Changepoints*

O benchmark multiclasse **INSECTS Abrupt Imbalanced** (Souza et al., 2020; 33 atributos ópticos de batimentos de asas, 6 classes desbalanceadas `C0–C5`) totaliza `355.275` eventos, dos quais os primeiros `10.000` formam o prefixo inicial (nos perfis de retreinamento em lote) e os **`345.275` eventos seguintes** compõem a coorte factual (`label_delay = 3`, lotes de `10.000` eventos).

O fluxo apresenta **5 *changepoints* abruptos anotados** nos índices de evento:
- **`83.859`** (`~D7`) · **`128.651`** (`~D12`) · **`182.320`** (`~D17`) · **`242.883`** (`~D23`) · **`268.380`** (`~D26`).

**Cobertura das campanhas:**
- `insects-abrupt-retraining`: **`359 / 366` (98,1%)** — `195` `original` + `164` `reexecucao`; `7` falhas em `rf` (`adwin_refit`×3, `periodic_refit_history`×3, `ddm_refit` seed 44).
- `insects-abrupt-streaming`: **`31 / 36` (86,1%)** — `3` `FAILED` em `arf · online`; `2` `RUNNING` em `leveraging_bagging · online` (seeds 42 e 43).

**Comportamento determinístico vs. estocástico:** com `xgboost`, `12` das `13` políticas operacionais são determinísticas (`DP = 0`); apenas `upf` apresenta variação real entre *seeds* (`42, 43, 44`), enquanto `rf` varia em todas as políticas por natureza estocástica do algoritmo.

---

## 2. Ranking Completo das Políticas com XGBoost ($\alpha = 0{,}30$)

| Pos. | Política | Acurácia | F1 Macro | Balanced Acc | AP (PR-AUC) | ROC-AUC | Log Loss | Wall (s) | RSS (MiB) | Full Fits | Fine-Tunes | $C_{0{,}30}$ |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `cara` | 0,7203 | **0,5843** | **0,5769** | **0,6145** | 0,9009 | 1,1415 | 305,61 | 960 | 34 | 0 | 19,9492 |
| 1 | `cara_cumulative` | 0,7203 | **0,5843** | **0,5769** | **0,6145** | 0,9009 | 1,1415 | 274,11 | 943 | 34 | 0 | 19,9492 |
| 3 | `periodic_refit_history` | **0,7287** | 0,5630 | 0,5616 | 0,6067 | **0,9069** | **0,8200** | 500,14 | 859 | 17 | 0 | 14,5912 |
| 4 | `adwin_refit` | 0,7190 | 0,5543 | 0,5535 | 0,5926 | 0,9050 | 0,8346 | 343,41 | 792 | 12 | 0 | 13,4235 |
| 5 | `cara_periodic` | 0,6955 | 0,5542 | 0,5498 | 0,5858 | 0,8850 | 1,3249 | 314,81 | 941 | 16 | 0 | 15,4197 |
| 6 | `frozen` | 0,7121 | 0,5539 | 0,5566 | 0,5799 | 0,8878 | 1,2257 | **43,57** | **710** | 0 | 0 | **10,0632** |
| 7 | `periodic_refit_recent` | 0,6950 | 0,5535 | 0,5491 | 0,5851 | 0,8848 | 1,3270 | 200,94 | 787 | 17 | 0 | 15,7370 |
| 8 | `ddm_refit` | 0,7106 | 0,5492 | 0,5478 | 0,5854 | 0,9001 | 0,8656 | 276,24 | 807 | 9 | 0 | 12,8156 |
| 9 | `periodic_finetune_history` | 0,6876 | 0,5489 | 0,5454 | 0,5572 | 0,8859 | 1,1190 | 268,28 | 969 | 0 | 17 | 10,9243 |
| 10 | `periodic_finetune_recent` | 0,6572 | 0,5334 | 0,5345 | 0,5114 | 0,8261 | 2,4507 | 207,74 | 949 | 0 | 17 | 11,9616 |
| 11 | `adwin_finetune` | 0,6418 | 0,5258 | 0,5280 | 0,5027 | 0,8432 | 2,1012 | 124,65 | 890 | 0 | 12 | 12,4949 |
| 12 | `upf` *(3 seeds)* | 0,6015 ± 0,0948 | 0,4671 ± 0,0800 | 0,4676 ± 0,0685 | 0,5053 | 0,8594 | 1,4253 ± 0,1950 | 284,37 | 943 | 1,0 | 0 | 14,2575 |
| 13 | `ddm_finetune` | 0,5557 | 0,4558 | 0,4552 | 0,4155 | 0,7824 | 3,4109 | 115,48 | 809 | 0 | 8 | 15,5389 |

### Detalhamento por *Seed* da Política Estocástica `upf` (`xgboost`)

| *Seed* | Acurácia | F1 Macro | Balanced Acc | Log Loss | Wall (s) | Full Fits | Causa da Variação |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `42` | 0,6579 | **0,5137** | 0,5071 | **1,2934** | 195,46 | 1 | Retreino único após transição inicial (`D6`) |
| `43` | 0,4920 | 0,3747 | 0,3884 | 1,6492 | 330,08 | 1 | Amostragem Monte Carlo escolhe instante subótimo de refit |
| `44` | 0,6545 | 0,5128 | 0,5072 | 1,3332 | 327,57 | 1 | Retreino único com trajetória próxima à *seed* 42 |

| ![Qualidade INSECTS Abrupto](plot/detalhe-qualidade-insects_abrupt_imbalanced.png) | ![Recursos INSECTS Abrupto](plot/detalhe-recursos-insects_abrupt_imbalanced.png) |
| :---: | :---: |

---

## 3. Comparação entre Famílias: XGBoost, Random Forest (`rf`) e Streaming (River)

| Família · Modelo · Política | Cobertura | Acurácia | F1 Macro | Balanced Acc | Log Loss | Wall (s) | RSS (MiB) | Full Fits / Updates |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `xgboost · cara` | Determinístico | 0,7203 | **0,5843** | **0,5769** | 1,1415 | 305,61 | 960 | `34` refits |
| `rf · cara` *(3 seeds)* | 3/3 (`reexecucao`) | **0,7207 ± 0,0001** | 0,5794 ± 0,0003 | 0,5710 | 1,5941 | 385,24 | 654 | `34` refits |
| `rf · cara_cumulative` *(3 seeds)* | 3/3 (`reexecucao`) | **0,7207 ± 0,0001** | 0,5794 ± 0,0003 | 0,5710 | 1,5941 | 415,07 | 653 | `34` refits |
| `rf · cara_periodic` *(3 seeds)* | 3/3 (`reexecucao`) | 0,6952 ± 0,0002 | 0,5473 ± 0,0005 | 0,5424 | 1,9136 | 337,09 | 641 | `16` refits |
| `rf · periodic_refit_recent` *(3 seeds)* | 3/3 | 0,6950 ± 0,0001 | 0,5467 ± 0,0005 | 0,5418 | 1,9142 | 266,98 | 1.639 | `17` refits |
| `rf · frozen` *(3 seeds)* | 3/3 | 0,7100 ± 0,0011 | 0,5449 ± 0,0012 | 0,5497 | 1,7541 | 48,01 | 794 | `0` refits |
| `rf · ddm_refit` *(2 seeds)* | 2/3 (`seed 44` falhou) | 0,7055 ± 0,0014 | 0,5344 ± 0,0012 | 0,5358 | 1,2187 | 696,14 | 1.819 | `7,5` refits |
| `rf · upf` *(3 seeds)* | 3/3 | 0,5949 ± 0,1036 | 0,4495 ± 0,0830 | 0,4529 | 1,7225 | 433,23 | 1.302 | `1,0` refit |
| `leveraging_bagging · online` | 1/3 (`seeds 42,43 RUNNING`) | 0,5944 | 0,5388 | 0,6153 | 2,3430 | 11.866,44 | 1.792 | `355.274` updates |
| `naive_bayes · online` | Determinístico | 0,5205 | 0,4438 | 0,5085 | 3,7205 | 4.782,20 | 814 | `355.274` updates |
| `hoeffding · online` | Determinístico | 0,4077 | 0,3801 | 0,4497 | 7,3029 | 2.244,96 | 1.701 | `355.274` updates |
| `majority · online` | Determinístico | 0,4105 | 0,2687 | 0,2836 | 20,3619 | 616,47 | 728 | `355.274` updates |
| `no_change · online` | Determinístico | 0,2916 | 0,2296 | 0,2296 | 24,4678 | 562,25 | 778 | `355.274` updates |
| `arf · frozen` *(online falhou)* | 3/3 `frozen` | 0,1893 | 0,0530 | 0,1667 | 28,0023 | 504,87 | 764 | `0` updates |

![Modelos INSECTS](plot/insects-modelos-qualidade.png)

---

## 4. Desempenho por Classe (C0–C5) e Matriz de Confusão

Embora a acurácia global de `cara` e `periodic_refit_history` supere `72%`, o **F1 Macro estaciona em `0,56–0,58`** devido ao forte desbalanceamento das classes minoritárias (**C2** = `20.491` eventos; **C3** = `11.536` eventos contra `98.458` em **C0** e `97.067` em **C5**):
- **C0, C1, C4 e C5:** atingem revocação (`recall`) entre **`0,72` e `0,82`** nas políticas de *refit* (`cara`, `periodic_refit_history`, `adwin_refit`).
- **Gargalo em C2 e C3:** mesmo na líder **`cara`**, **`52%` da classe C2 é confundida com C0** (`recall C2 = 0,284`, `F1 = 0,339`) e **`67%` da classe C3 é confundida com C1** (`recall C3 = 0,134`, `F1 = 0,145`).
- **Efeito do *fine-tuning*:** `adwin_finetune` e `ddm_finetune` elevam ligeiramente a sensibilidade em **C3** (`recall = 0,185` e `0,170` vs. `0,051` em `adwin_refit`), mas às custas de forte perda nas classes majoritárias (`C0` cai de `0,778` para `0,614` no `ddm_finetune`; `Log Loss` sobe para `3,4109`).

![Recall por Classe INSECTS](plot/insects-recall-por-classe.png)

![Matrizes de Confusão INSECTS](plot/heatmap-matriz-confusao-erros.png)

![Timeline INSECTS Abrupto](plot/timeline-alertas-insects_abrupt_imbalanced.png)

---

## 5. Trajetórias de Candidatos e Modelo em Uso (Incluindo *Seeds* Individuais da `upf`)

| `frozen` | `adwin_refit` | `ddm_refit` |
| :---: | :---: | :---: |
| ![Abrupto frozen](plot/candidatos-uso-insects_abrupt_imbalanced-frozen.png) | ![Abrupto adwin_refit](plot/candidatos-uso-insects_abrupt_imbalanced-adwin_refit.png) | ![Abrupto ddm_refit](plot/candidatos-uso-insects_abrupt_imbalanced-ddm_refit.png) |

| `adwin_finetune` | `ddm_finetune` | `periodic_refit_history` |
| :---: | :---: | :---: |
| ![Abrupto adwin_finetune](plot/candidatos-uso-insects_abrupt_imbalanced-adwin_finetune.png) | ![Abrupto ddm_finetune](plot/candidatos-uso-insects_abrupt_imbalanced-ddm_finetune.png) | ![Abrupto periodic_refit_history](plot/candidatos-uso-insects_abrupt_imbalanced-periodic_refit_history.png) |

| `periodic_refit_recent` | `periodic_finetune_history` | `periodic_finetune_recent` |
| :---: | :---: | :---: |
| ![Abrupto periodic_refit_recent](plot/candidatos-uso-insects_abrupt_imbalanced-periodic_refit_recent.png) | ![Abrupto periodic_finetune_history](plot/candidatos-uso-insects_abrupt_imbalanced-periodic_finetune_history.png) | ![Abrupto periodic_finetune_recent](plot/candidatos-uso-insects_abrupt_imbalanced-periodic_finetune_recent.png) |

| `cara` | `cara_cumulative` | `cara_periodic` |
| :---: | :---: | :---: |
| ![Abrupto cara](plot/candidatos-uso-insects_abrupt_imbalanced-cara.png) | ![Abrupto cara_cumulative](plot/candidatos-uso-insects_abrupt_imbalanced-cara_cumulative.png) | ![Abrupto cara_periodic](plot/candidatos-uso-insects_abrupt_imbalanced-cara_periodic.png) |

| `upf` (média ± DP, 3 seeds) |
| :---: |
| ![Abrupto upf](plot/candidatos-uso-insects_abrupt_imbalanced-upf.png) |

### Trajetórias Individuais por *Seed* da Política `upf` (`42`, `43`, `44`)

| `seed 42` (`F1 = 0,5137`) | `seed 43` (`F1 = 0,3747`) | `seed 44` (`F1 = 0,5128`) |
| :---: | :---: | :---: |
| ![Abrupto upf s42](plot/candidatos-uso-insects_abrupt_imbalanced-upf-seed42.png) | ![Abrupto upf s43](plot/candidatos-uso-insects_abrupt_imbalanced-upf-seed43.png) | ![Abrupto upf s44](plot/candidatos-uso-insects_abrupt_imbalanced-upf-seed44.png) |
