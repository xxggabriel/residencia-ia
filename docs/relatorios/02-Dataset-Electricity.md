# 02. Estudo de Caso: Electricity (`electricity-upf`)
**Atualização de Modelos de Aprendizado de Máquina sob Deriva de Conceito — Avaliação de Políticas quanto à Qualidade e ao Custo**

[← Capítulo 01: Metodologia e Cobertura](01-Metodologia-Protocolo-e-Cobertura.md) · [Índice (README)](README.md) · [Próximo: 03. Dataset Airlines →](03-Dataset-Airlines.md)

---

## 1. Natureza da Deriva e Regime Operacional

O fluxo **Electricity** (OpenML-151, classificação binária de variação de preço no mercado elétrico australiano com 6 atributos) possui `45.312` eventos cronológicos, dos quais os primeiros `14.000` (`7` lotes) formam o prefixo inicial e os **`16.000` eventos seguintes (`8` lotes de `2.000` eventos, `D0–D7`)** compõem a coorte factual (`label_delay = 0`, cobertura de `219/219 = 100%` das trajetórias planejadas).

Sua característica dominante é uma **deriva de conceito ($P(y \mid X)$) gradual e sazonal** combinada a descontinuidades estruturais do próprio *benchmark* e mudança progressiva no balanço das classes:
- **Artefatos e descontinuidades do fluxo:** as três variáveis de Victoria (`vicprice`, `vicdemand`, `transfer`) permanecem constantes por imputação até a linha `17.424` (`38%` do fluxo), e a coluna `date` apresenta `4` saltos abruptos (`11.471`, `29.039`, `35.903`, `40.607`), correspondendo a `5` segmentos contíguos concatenados. Ainda assim, mesmo isolando apenas as variáveis de NSW (`period`, `nswprice`, `nswdemand`), `98%` da perda preditiva do modelo congelado decorre de deriva pura de conceito $P(y \mid X)$ (contra apenas `2%` de *covariate shift*).
- Mantido congelado (`frozen`), o modelo `xgboost` ainda sustenta acurácia de `0,6900`, porém seu **F1 Macro cai para `0,5991`** (`Balanced Accuracy = 0,6208`), revelando degradação acentuada na classe minoritária.
- Políticas adaptativas recuperam até **`+0,0760` em F1 Macro** entre políticas causais (`0,6751`) e **`+0,0896`** no limite retrospectivo não causal (`oracle` em $\alpha = 0{,}2951$: `0,6887`).
- Todas as 13 políticas operacionais com `xgboost` (bem como o `oracle`) são **100% determinísticas** entre *seeds*.

---

## 2. Ranking Completo das 14 Políticas (XGBoost, $\alpha = 0{,}30$)

A tabela abaixo ordena as **13 políticas causais operacionais** ($\alpha = 0{,}30$, cenário `primary`) junto ao **`oracle` (referência retrospectiva não causal no ponto de varredura $\alpha = 0{,}2951$, mais próximo de $0{,}30$)** por **F1 Macro** decrescente:

| Pos. | Política | Acurácia | F1 Macro | Balanced Acc | AP (PR-AUC) | ROC-AUC | Log Loss | Wall (s) | RSS (MiB) | Full Fits | Fine-Tunes | $C_{0{,}30}$ |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *ref.* | `oracle` *(não causal, $\alpha=0{,}2951$)* | **0,7315** | **0,6887** | **0,6853** | 0,7475 | 0,7652 | 1,2028 | 1,53 | 268 | 1 | 0 | *2,4480*\* |
| 1 | `adwin_refit` | **0,7167** | **0,6751** | **0,6725** | 0,7625 | 0,7761 | 0,8596 | 2,88 | 271 | 7 | 0 | 4,3665 |
| 1 | `ddm_refit` | **0,7167** | **0,6751** | **0,6725** | 0,7625 | 0,7761 | 0,8596 | 3,24 | 273 | 7 | 0 | 4,3665 |
| 3 | `periodic_finetune_recent` | 0,7046 | 0,6697 | 0,6666 | 0,6827 | 0,7084 | 1,7264 | 1,63 | 268 | 0 | 4 | **2,3630** |
| 4 | `adwin_finetune` | 0,7034 | 0,6692 | 0,6661 | 0,6748 | 0,7055 | 2,3829 | 1,97 | 269 | 0 | 5 | 2,3725 |
| 5 | `periodic_finetune_history` | 0,7032 | 0,6657 | 0,6631 | 0,7426 | 0,7551 | 1,5206 | 2,35 | 269 | 0 | 4 | 2,3745 |
| 6 | `periodic_refit_history` | 0,7062 | 0,6607 | 0,6599 | **0,7727** | **0,7799** | **0,7921** | 1,83 | 267 | 4 | 0 | 3,5505 |
| 7 | `periodic_refit_recent` | 0,6961 | 0,6604 | 0,6579 | 0,7516 | 0,7619 | 1,0002 | 1,66 | 262 | 4 | 0 | 3,6315 |
| 8 | `frozen` | 0,6900 | 0,5991 | 0,6208 | 0,7238 | 0,7317 | 1,4828 | **1,07** | **260** | 0 | 0 | 2,4800 |
| 8 | `cara` | 0,6900 | 0,5991 | 0,6208 | 0,7238 | 0,7317 | 1,4828 | 2,31 | 270 | 0 | 0 | 2,4800 |
| 8 | `cara_periodic` | 0,6900 | 0,5991 | 0,6208 | 0,7238 | 0,7317 | 1,4828 | 2,19 | 270 | 0 | 0 | 2,4800 |
| 8 | `cara_cumulative` | 0,6900 | 0,5991 | 0,6208 | 0,7238 | 0,7317 | 1,4828 | 2,38 | 270 | 0 | 0 | 2,4800 |
| 8 | `upf` | 0,6900 | 0,5991 | 0,6208 | 0,7238 | 0,7317 | 1,4828 | 3,60 | 270 | 0 | 0 | 2,4800 |
| 13 | `ddm_finetune` | 0,6011 | 0,5984 | 0,6082 | 0,5635 | 0,5941 | 9,7036 | 1,60 | 270 | 0 | 7 | 3,1910 |

*\*Nota sobre `oracle`:* na grade de varredura, em $\alpha = 0{,}2951$ o `oracle` executa `1` refit com `4.296` erros ($C_{0{,}2951} = 2{,}4431$; projetado a $\alpha = 0{,}30$: $4296/2000 + 0{,}30 = 2{,}4480$). A partir de $\alpha_{\max} = 0{,}3320$, o próprio `oracle` converge para `0` refits (`C = 2,4800`, idêntico a `frozen`).

---

## 3. Interpretação Causal: Qualidade, Calibração e Recursos

1. **Empate de topo entre `adwin_refit` e `ddm_refit`:** ambos os detectores registram alarmes em todos os intervalos elegíveis e promovem **`7` refits completos em `8` lotes** (`14` resets de detectores), atingindo F1 Macro `0,6751` (`+0,0760` vs. `frozen`) e acurácia `0,7167`. A diferença de custo entre eles está apenas no tempo *wall-clock* (`2,88 s` no ADWIN vs. `3,24 s` no DDM).
2. **Eficiência e armadilha de calibração do *fine-tuning*:** `periodic_finetune_recent` (`0,6697` F1) e `adwin_finetune` (`0,6692` F1) capturam **`93%`** do ganho em F1 de `adwin_refit` com o **menor custo combinado $C_{0{,}30}$ do benchmark (`2,363` e `2,373`)** e metade do tempo (`1,63–1,97 s`). Contudo, como o *fine-tuning* adiciona `+10` árvores sobre o estado anterior sem recalibrar os pesos globais, o `Log Loss` deteriora de `0,8596` (`adwin_refit`) para `1,7264` (`periodic_finetune_recent`) e `2,3829` (`adwin_finetune`). O caso extremo ocorre em `ddm_finetune`, que realiza `7` *fine-tunes* consecutivos sobre a janela recente e sofre colapso probabilístico (`Log Loss = 9,7036`, acurácia `0,6011`, AP `0,5635`).
3. **Melhor calibração global (`periodic_refit_history`):** ao retreinar do zero com histórico acumulado a cada 2 lotes (`4` refits), `periodic_refit_history` obtém o **menor `Log Loss` (`0,7921`)**, o maior **AP (`0,7727`)** e o maior **ROC-AUC (`0,7799`)**, em apenas `1,83 s`.
4. **Conservadorismo racional de `UPF` e `CARA` a $\alpha = 0{,}30$:** como $\alpha = 0{,}30$ está muito próximo do ponto de indiferença do `oracle` ($\alpha_{\max} = 0{,}3320$), todas as políticas baseadas em custo (`upf`, `cara`, `cara_cumulative`, `cara_periodic`) decidem racionalmente por **`0` promoções**, igualando exatamente a qualidade de `frozen` (`0,5991` F1), embora paguem `2,19–3,60 s` pela avaliação de candidatos e estimação de risco/staleness (`policy_seconds = 0,82 s` no `upf`). Quando $\alpha$ cai abaixo de `0,20` (ver [Capítulo 07](07-Politicas-de-Custo-UPF-CARA-e-Pareto.md)), `cara_periodic` passa a promover (`2` refits em $\alpha = 0{,}10$) e reduz $C_\alpha$ abaixo de `frozen`.
5. **Consumo de memória e decomposição de tempo:** o pico de memória é enxuto e uniforme (`260–273 MiB`), e em todas as políticas sem *refit* frequente o tempo de `replay` (`0,29–0,60 s`) supera o de inferência factual (`0,03–0,07 s`).

| ![Qualidade Electricity](plot/detalhe-qualidade-electricity.png) | ![Recursos Electricity](plot/detalhe-recursos-electricity.png) |
| :---: | :---: |

![Timeline Electricity](plot/timeline-alertas-electricity.png)

---

## 4. Trajetórias de Candidatos e Modelo em Uso (`D0–D7`)

Os 13 painéis abaixo mostram a matriz de desempenho de cada candidato $M_k$ avaliado sobre os lotes futuros $D_b$ (**Acurácia** em azul; **F1 Macro** em terracota) e a trajetória efetiva do modelo em uso no painel inferior (com linhas verticais tracejadas em verde-azulado indicando as promoções):

| `frozen` | `adwin_refit` | `ddm_refit` |
| :---: | :---: | :---: |
| ![Electricity frozen](plot/candidatos-uso-electricity-frozen.png) | ![Electricity adwin_refit](plot/candidatos-uso-electricity-adwin_refit.png) | ![Electricity ddm_refit](plot/candidatos-uso-electricity-ddm_refit.png) |

| `adwin_finetune` | `ddm_finetune` | `periodic_refit_history` |
| :---: | :---: | :---: |
| ![Electricity adwin_finetune](plot/candidatos-uso-electricity-adwin_finetune.png) | ![Electricity ddm_finetune](plot/candidatos-uso-electricity-ddm_finetune.png) | ![Electricity periodic_refit_history](plot/candidatos-uso-electricity-periodic_refit_history.png) |

| `periodic_refit_recent` | `periodic_finetune_history` | `periodic_finetune_recent` |
| :---: | :---: | :---: |
| ![Electricity periodic_refit_recent](plot/candidatos-uso-electricity-periodic_refit_recent.png) | ![Electricity periodic_finetune_history](plot/candidatos-uso-electricity-periodic_finetune_history.png) | ![Electricity periodic_finetune_recent](plot/candidatos-uso-electricity-periodic_finetune_recent.png) |

| `cara` | `cara_cumulative` | `cara_periodic` |
| :---: | :---: | :---: |
| ![Electricity cara](plot/candidatos-uso-electricity-cara.png) | ![Electricity cara_cumulative](plot/candidatos-uso-electricity-cara_cumulative.png) | ![Electricity cara_periodic](plot/candidatos-uso-electricity-cara_periodic.png) |

| `upf` |
| :---: |
| ![Electricity upf](plot/candidatos-uso-electricity-upf.png) |
