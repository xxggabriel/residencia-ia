# 03. Estudo de Caso: Airlines (`airlines-upf`)
**Atualização de Modelos de Aprendizado de Máquina sob Deriva de Conceito — Avaliação de Políticas quanto à Qualidade e ao Custo**

[← Capítulo 02: Dataset Electricity](02-Dataset-Electricity.md) · [Índice (README)](README.md) · [Próximo: 04. Dataset INSECTS Abrupto →](04-Dataset-INSECTS-Abrupto.md)

---

## 1. Natureza da Deriva e Regime Operacional

O fluxo **Airlines** (OpenML-1169 / Scikit-Multiflow, classificação binária de atraso de voos a partir de 7 atributos operacionais e sazonais como `Airline`, `Flight`, `AirportFrom`, `AirportTo`, `DayOfWeek`, `Time`, `Length`) utiliza os primeiros `21.000` eventos (`7` lotes) como prefixo inicial e avalia **`24.000` eventos na coorte factual (`8` lotes de `3.000` eventos, `D0–D7`)**, com `label_delay = 0` e cobertura de **`189/189 = 100%`**.

Ao contrário do `Electricity` e do `INSECTS`, o `Airlines` exibe **estabilidade em $P(X)$ com forte ciclo semanal**, mas apresenta **deriva real de rótulos ($P(y)$) e de conceito ($P(y \mid X)$)**:
- **Separação entre $P(X)$ e $P(y \mid X)$:** controlando o dia da semana (`ARI = 1,00` entre *clusters* diários), não há deriva real de covariáveis (`AUC = 0,488` no comparativo entre mesmo dia da semana). Por outro lado, a taxa de atrasos cresce de `34,5%` (semana 1) para `47,9%` (semana 4) e `100%` da perda do modelo congelado ao longo do fluxo completo decorre de deriva residual $P(y \mid X)$ (`0,053` de perda média de AUC, atingindo `0,13` nos dias `25–27`). A abstenção de `UPF`/`CARA`/`Oracle` a $\alpha = 0{,}30$ reflete, portanto, um custo de adaptação ($\alpha_{\max} = 0{,}1790$) superior ao ganho marginal de erro na coorte avaliada, e não ausência de deriva de conceito.
- O modelo inicial `frozen` já alcança F1 Macro de `0,6162` (acurácia `0,6543`, `Balanced Accuracy = 0,6286`).
- O teto absoluto de ganho sobre `frozen` em F1 Macro é de apenas **`+0,0071`** (`adwin_refit`, `0,6233`).
- Consequentemente, atualizar o modelo mal planejado (especialmente descartando histórico) gera **degradação líquida** pior do que não fazer nada.
- Todas as 13 políticas operacionais com `xgboost` são **100% determinísticas** (`DP = 0`).

---

## 2. Ranking Completo das 13 Políticas Operacionais (XGBoost, $\alpha = 0{,}30$)

*(Nota: em `Airlines`, o preço máximo em que o `oracle` ainda realiza algum retreinamento é $\alpha_{\max} = 0{,}1790 < 0{,}30$; portanto, a $\alpha = 0{,}30$ o `oracle` também executa `0` refits e coincide integralmente com `frozen`.)*

| Pos. | Política | Acurácia | F1 Macro | Balanced Acc | AP (PR-AUC) | ROC-AUC | Log Loss | Wall (s) | RSS (MiB) | Full Fits | Fine-Tunes | $C_{0{,}30}$ |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `adwin_refit` | 0,6773 | **0,6233** | 0,6258 | 0,6463 | 0,6810 | 0,6257 | 2,68 | 309 | 2 | 0 | 3,1820 |
| 2 | `ddm_refit` | 0,6887 | 0,6194 | 0,6166 | 0,6446 | 0,6793 | 0,6042 | 2,33 | 308 | 1 | 0 | 2,7907 |
| 3 | `periodic_finetune_history` | **0,7007** | 0,6194 | 0,6140 | 0,6443 | 0,6795 | 0,6021 | 2,67 | 309 | 0 | 4 | **2,3947** |
| 4 | `periodic_refit_history` | 0,6966 | 0,6179 | 0,6131 | **0,6475** | **0,6832** | **0,5926** | 3,26 | 312 | 4 | 0 | 3,6270 |
| 5 | `frozen` | 0,6543 | 0,6162 | **0,6286** | 0,6418 | 0,6757 | 0,6561 | **1,18** | 300 | 0 | 0 | 2,7657 |
| 5 | `cara` | 0,6543 | 0,6162 | **0,6286** | 0,6418 | 0,6757 | 0,6561 | 3,93 | 312 | 0 | 0 | 2,7657 |
| 5 | `cara_periodic` | 0,6543 | 0,6162 | **0,6286** | 0,6418 | 0,6757 | 0,6561 | 4,31 | 312 | 0 | 0 | 2,7657 |
| 5 | `cara_cumulative` | 0,6543 | 0,6162 | **0,6286** | 0,6418 | 0,6757 | 0,6561 | 4,42 | 311 | 0 | 0 | 2,7657 |
| 5 | `upf` | 0,6543 | 0,6162 | **0,6286** | 0,6418 | 0,6757 | 0,6561 | 5,38 | 313 | 0 | 0 | 2,7657 |
| 10 | `adwin_finetune` | 0,6695 | 0,6132 | 0,6152 | 0,6339 | 0,6635 | 0,6518 | 2,10 | 311 | 0 | 2 | 2,6437 |
| 11 | `ddm_finetune` | 0,6744 | 0,6119 | 0,6116 | 0,6313 | 0,6649 | 0,6361 | 1,66 | 303 | 0 | 1 | 2,6047 |
| 12 | `periodic_finetune_recent` | 0,6837 | 0,6074 | 0,6039 | 0,6302 | 0,6650 | 0,6332 | 2,24 | 314 | 0 | 4 | 2,5303 |
| 13 | `periodic_refit_recent` | 0,6547 | 0,5608 | 0,5593 | 0,5736 | 0,5972 | 0,7539 | 2,25 | **296** | 4 | 0 | 3,9627 |

---

## 3. Interpretação Causal: O Risco de Descartar Histórico e o Conservadorismo Racional

1. **Por que `periodic_refit_recent` colapsa (`F1 = 0,5608`, pior que `frozen`):** treinar o XGBoost do zero usando apenas o último lote de `3.000` voos elimina a diversidade dos dias da semana (`DayOfWeek`), rotas e horários observados no histórico acumulado. Com isso, o F1 Macro cai **`-0,0554`** abaixo de `frozen` (`0,6162`), a calibração piora (`Log Loss` sobe de `0,6561` para `0,7539`) e o custo combinado sobe para o pior valor do conjunto ($C_{0{,}30} = 3{,}9627$).
2. **O valor do histórico acumulado (`periodic_finetune_history` e `periodic_refit_history`):** ao preservar os padrões sazonais de longo prazo, `periodic_finetune_history` alcança a **maior acurácia global (`0,7007`, `+4,64 p.p.` sobre `frozen`)** com **`4` *fine-tunes*** e o **menor custo combinado $C_{0{,}30} = 2{,}3947$** (além da menor AUC na grade $\alpha$, `0,429`). Já `periodic_refit_history` registra o **melhor `Log Loss` (`0,5926`)**, **AP (`0,6475`)** e **ROC-AUC (`0,6832`)**.
3. **Disparos cirúrgicos dos detectores (`adwin_refit` e `ddm_refit`):** `adwin_refit` realiza apenas `2` refits e lidera em F1 Macro (`0,6233`), enquanto `ddm_refit` realiza apenas `1` refit e atinge `0,6194` de F1 (`2,33 s`, $C_{0{,}30} = 2{,}7907$).
4. **Conservadorismo econômico de `UPF` e `CARA`:** dado que o limiar de rentabilidade do `oracle` é $\alpha_{\max} = 0{,}1790$, ao custo operacional $\alpha = 0{,}30$ nenhum refit completo compensa economicamente a redução marginal de erro. `UPF`, `CARA`, `CARA-CT` e `CARA-P` abstêm-se de promover (`0` refits), porém incorrem em `3,93–5,38 s` de *wall-clock* apenas avaliando candidatos (`0,65–0,75 s`), `replay` (`0,61–0,71 s`) e modelagem probabilística (`0,96 s` no `upf`).
5. **Memória e tempo por fase:** pico de memória estável entre `296` e `314 MiB`, e tempo de execução total entre `1,18 s` (`frozen`) e `5,38 s` (`upf`).

| ![Qualidade Airlines](plot/detalhe-qualidade-airlines.png) | ![Recursos Airlines](plot/detalhe-recursos-airlines.png) |
| :---: | :---: |

![Timeline Airlines](plot/timeline-alertas-airlines.png)

---

## 4. Trajetórias de Candidatos e Modelo em Uso (`D0–D7`)

| `frozen` | `adwin_refit` | `ddm_refit` |
| :---: | :---: | :---: |
| ![Airlines frozen](plot/candidatos-uso-airlines-frozen.png) | ![Airlines adwin_refit](plot/candidatos-uso-airlines-adwin_refit.png) | ![Airlines ddm_refit](plot/candidatos-uso-airlines-ddm_refit.png) |

| `adwin_finetune` | `ddm_finetune` | `periodic_refit_history` |
| :---: | :---: | :---: |
| ![Airlines adwin_finetune](plot/candidatos-uso-airlines-adwin_finetune.png) | ![Airlines ddm_finetune](plot/candidatos-uso-airlines-ddm_finetune.png) | ![Airlines periodic_refit_history](plot/candidatos-uso-airlines-periodic_refit_history.png) |

| `periodic_refit_recent` | `periodic_finetune_history` | `periodic_finetune_recent` |
| :---: | :---: | :---: |
| ![Airlines periodic_refit_recent](plot/candidatos-uso-airlines-periodic_refit_recent.png) | ![Airlines periodic_finetune_history](plot/candidatos-uso-airlines-periodic_finetune_history.png) | ![Airlines periodic_finetune_recent](plot/candidatos-uso-airlines-periodic_finetune_recent.png) |

| `cara` | `cara_cumulative` | `cara_periodic` |
| :---: | :---: | :---: |
| ![Airlines cara](plot/candidatos-uso-airlines-cara.png) | ![Airlines cara_cumulative](plot/candidatos-uso-airlines-cara_cumulative.png) | ![Airlines cara_periodic](plot/candidatos-uso-airlines-cara_periodic.png) |

| `upf` |
| :---: |
| ![Airlines upf](plot/candidatos-uso-airlines-upf.png) |
