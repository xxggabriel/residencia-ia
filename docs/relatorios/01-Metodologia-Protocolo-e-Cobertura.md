# 01. Metodologia, Protocolo Experimental e Cobertura da Campanha
**Atualização de Modelos de Aprendizado de Máquina sob Deriva de Conceito — Avaliação de Políticas quanto à Qualidade e ao Custo**

[← Voltar ao Índice (README)](README.md) · [Anterior: 00. Análise dos Notebooks](00-Analise-Notebooks-Deriva-e-Tuning.md) · [Próximo: 02. Dataset Electricity →](02-Dataset-Electricity.md)

---

## 1. Formulação do Problema: Qualidade versus Custo

Em fluxos contínuos de dados (*data streams*), a distribuição conjunta $P_t(X, y)$ altera-se ao longo do tempo (*concept drift*). Manter um modelo estático (`frozen`) minimiza o custo de atualização (zero retreinamentos), mas expõe o sistema à obsolescência quando a fronteira de decisão se desloca. Por outro lado, retreinar indiscriminadamente a cada lote ou alarme eleva o consumo de CPU, memória e faturamento em nuvem sem garantia de ganho proporcional em qualidade preditiva, podendo inclusive induzir sobreajuste local ou perda de conhecimento sazonal.

Para avaliar sistematicamente esse compromisso, este trabalho adota duas dimensões complementares sobre a execução estritamente causal da AWS ([prequential-metrics--20261201t181805216562z — Google Drive](https://drive.google.com/drive/folders/1bNr0MU07kWyhhZgjQ0mxtCxi30ku7BVM)):

1. **Qualidade Preditiva e Retenção:**
   - **Coorte factual (*online*):** `Acurácia`, `F1 Macro`, `Balanced Accuracy`, `Average Precision (PR-AUC)`, `ROC-AUC`, `Log Loss` e `Brier Score`, além de métricas por classe (`per_class.parquet`) e matrizes de confusão (`confusions.parquet`).
   - **Avaliação prospectiva (*replay*):** avaliação de cada *snapshot* promovido $v$ em todos os lotes futuros $b \ge v$ (`replay.parquet`), medindo degradação por idade do modelo e retenção futura.
2. **Custo Físico e Econômico:**
   - **Custo computacional físico:** tempo de execução *wall-clock* (`wall_seconds`) decomposto por fase (`initial_fit`, `candidate_fit`, `factual_inference`, `replay`, `policy`), pico de memória (`peak_rss`) e contagem de ações (`full_fits`, `fine_tunes`, `detector_resets`), além da modelagem financeira completa em nuvem AWS (`us-east-1`).
   - **Custo econômico combinado ($C_\alpha$):** seguindo Regol et al. (2025), o custo adimensional combina a soma das taxas de erro por lote com a penalidade de retreinamentos completos ($R$):
     $$C_\alpha = \alpha \cdot R + \sum_{t=0}^{B-1} \frac{\text{errors}_t}{\text{support}_t}$$
     onde $\alpha$ representa o preço relativo de um retreinamento completo em unidades de erro de lote (`operational_alpha = 0,30` no cenário `primary`, além das sensibilidades `0,10` e `0,90` em `Electricity`, da variante `event_weighted` e da varredura linear de 10 pontos em $[0, \alpha_{\max}]$ para o cálculo da área sob a curva `cost_auc_raw`).
   - **Fronteiras de Pareto multicritério:** identificação das políticas não dominadas simultaneamente nos espaços **(Tempo *Wall-Clock* × F1 Macro)** e **(Custo $C_{0{,}30}$ × F1 Macro)**.

---

## 2. Protocolo Temporal, Estimadores e Políticas Avaliadas

O motor prequential ([src/continual_bench/prequential/engine.py](../../src/continual_bench/prequential/engine.py)) garante causalidade estrita sem vazamento de futuro:

- **Relógio de eventos e atraso de rótulos (`label_delay`):** para cada instância $i$, o modelo ativo emite sua predição antes de conhecer o rótulo $y_i$. Nos perfis UPF (`airlines-upf`, `electricity-upf`) e `*-streaming`, `label_delay = 0`; nos perfis `insects-*-retraining`, `label_delay = 3`.
- **Fração de treino e ativação no próximo lote (`next-batch activation`):** nos protocolos em lote (`train_fraction = 0,80`), apenas os 80% iniciais de cada lote cujo rótulo já foi liberado entram no treino de candidatos; os 20% finais funcionam como sufixo de validação interna e monitoramento. Qualquer atualização decidida no fechamento do lote $t$ só passa a atender o fluxo no início do lote $t + 1$.
- **Estimadores base:**
  - **Em lote:** **XGBoost** (`eta=0.3`, `max_depth=6`, `100` rodadas no treino inicial/refit e `+10` rodadas incrementais via `xgb_model` no *fine-tuning*) e **Random Forest** (`n_estimators=100`, `max_features="sqrt"`, sem suporte a *fine-tuning*).
  - **Incrementais (*streaming*, via River):** `hoeffding` (VFDT), `naive_bayes`, `leveraging_bagging`, `arf` e baselines `majority` e `no_change`.
- **As 13 políticas causais operacionais + 1 referência retrospectiva (`oracle`):**
  - *Baseline:* `frozen`.
  - *Periódicas (a cada 2 lotes):* `periodic_refit_history`, `periodic_refit_recent`, `periodic_finetune_history`, `periodic_finetune_recent`.
  - *Reativas a detectores (`ADWIN` e `DDM` sobre erro 0–1, com `reset_on_promotion=true`):* `adwin_refit`, `adwin_finetune`, `ddm_refit`, `ddm_finetune`.
  - *Baseadas em custo:* `cara` (CARA-T), `cara_cumulative` (CARA-CT), `cara_periodic` (CARA-P) e `upf` (Monte Carlo com `100` amostras e quantil $\delta = 0{,}95$).
  - *Referência não causal:* `oracle` (programação dinâmica retrospectiva sobre a matriz completa de erros futuros na grade $\alpha$).

### Geometria dos Quatro Conjuntos de Dados

| Dataset | Eventos Totais | Atributos | Classes | Prefixo Inicial | Coorte Factual (lotes) | Tamanho do Lote | *Changepoints* Anotados |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| **Electricity** | 45.312 | 6 | 2 | `[0, 14.000)` | `16.000` (8 lotes) | 2.000 | Deriva gradual / sazonal |
| **Airlines** | 539.383 | 7 | 2 | `[0, 21.000)` | `24.000` (8 lotes) | 3.000 | Baixa deriva / sazonal |
| **INSECTS Abrupto** | 355.275 | 33 | 6 (C0–C5) | `[0, 10.000)` | `345.275` (35 lotes)* | 10.000 | `83.859`, `128.651`, `182.320`, `242.883`, `268.380` |
| **INSECTS Recorrente** | 452.044 | 33 | 6 (C0–C5) | `[0, 10.000)` | `442.044` (45 lotes)* | 10.000 | `150.683`, `301.365` (+ deriva incremental) |

*\*Nota:* nos perfis em lote do INSECTS, `cobertura` e `metrics.parquet` registram 36 e 46 índices de lote no total (incluindo o lote final parcial/sondas reservadas conforme a geometria de cada perfil; a coorte factual efetiva soma `345.275` e `442.044` eventos).

---

## 3. Cobertura da Campanha AWS (`1.185 / 1.212` Trajetórias)

O pacote oficial de exportação ([`prequential-metrics--20261201t181805216562z`](https://drive.google.com/drive/folders/1bNr0MU07kWyhhZgjQ0mxtCxi30ku7BVM), Job Batch `afe382df-40c0-493c-aaa9-0cd79bafbc67`, capturado em `2026-12-01T18:18:05Z`) consolida **1.185 de 1.212 trajetórias planejadas (97,77%)** nas 6 campanhas, combinando **`856`** execuções da rodada `original` e **`329`** da rodada `reexecucao`. As **27 trajetórias ausentes** correspondem exatamente a **22 falhas (`FAILED`)** e **5 tarefas ainda em execução (`RUNNING`)** no momento do corte:

| Campanha (`profile`) | Planejadas | Incluídas | Cobertura | Rodada `original` | Rodada `reexecucao` | Detalhe das Ausências (22 `FAILED`, 5 `RUNNING`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `electricity-upf` | 219 | 219 | **100,0%** | 219 | 0 | — |
| `airlines-upf` | 189 | 189 | **100,0%** | 189 | 0 | — |
| `insects-abrupt-retraining` | 366 | 359 | 98,1% | 195 | 164 | 7 `FAILED` em `rf` (`adwin_refit`×3, `periodic_refit_history`×3, `ddm_refit`×1 seed 44) |
| `insects-abrupt-streaming` | 36 | 31 | 86,1% | 31 | 0 | 3 `FAILED` (`arf · online`), 2 `RUNNING` (`leveraging_bagging · online` seeds 42, 43) |
| `insects-reoccurring-retraining` | 366 | 357 | 97,5% | 195 | 162 | 9 `FAILED` em `rf` (`adwin_refit`×3, `ddm_refit`×3, `periodic_refit_history`×3) |
| `insects-reoccurring-streaming` | 36 | 30 | 83,3% | 27 | 3 | 3 `FAILED` (`arf · online`), 3 `RUNNING` (`leveraging_bagging · online` seeds 42, 43, 44) |
| **Total** | **1.212** | **1.185** | **97,77%** | **856** | **329** | **22 `FAILED` + 5 `RUNNING`** |

O pacote exportado contém:
- `metricas_gerais.csv` (`1.185` linhas) e `cobertura.csv` (`1.212` linhas);
- `origem.ndjson` (com os ponteiros `selected_attempt` para o S3);
- `tabelas/metrics.parquet` (`566.428` linhas), `tabelas/costs.parquet` (`4.918`), `tabelas/resources.parquet` (`23.517`), `tabelas/per_class.parquet` (`6.920.124`), `tabelas/replay.parquet` (`600.836`), `tabelas/confusions.parquet` (`41.353.824`) e `tabelas/continual.parquet` (`7.110`).

Além disso, as tabelas granulares no S3 para as `270` trajetórias operacionais ($\alpha = 0{,}30$ ou sem dependência de $\alpha$) fornecem **`12.929.156`** registros em `alarms`, **`7.870`** em `decisions` e **`7.870`** em `batches`.

---

## 4. Regra Metodológica: Determinismo vs. Estocasticidade entre *Seeds* (`42, 43, 44`)

Embora o plano experimental execute todas as configurações com as *seeds* `[42, 43, 44]`, a auditoria empírica sobre as **85 tuplas `(dataset, modelo, política)`** com múltiplas *seeds* no ponto operacional revela um fato metodológico crucial:

- **70 de 85 tuplas (82,4%) são 100% determinísticas (`DP = 0,0000` em todas as métricas preditivas e contagens de atualização):**
  - `Electricity · xgboost` (todas as 13 políticas operacionais + `oracle`): `DP = 0` — inclusive `upf`, porque a $\alpha = 0{,}30$ o `UPF` realiza `0` promoções em todas as *seeds*.
  - `Airlines · xgboost` (todas as 13 políticas operacionais): `DP = 0`.
  - `INSECTS Abrupto · xgboost` e `INSECTS Recorrente · xgboost`: `12` de `13` políticas têm `DP = 0`.
  - Modelos *streaming* (`hoeffding`, `naive_bayes`, `majority`, `no_change`, `arf`, `leveraging_bagging`): `DP = 0`.
- **Apenas 15 tuplas (17,6%) apresentam variação estocástica real (`DP > 0`):**
  1. **`xgboost · upf` no `INSECTS Abrupto`** (`F1 = 0,4671 ± 0,0800`; `Acc = 0,6015 ± 0,0948`) e **`xgboost · upf` no `INSECTS Recorrente`** (`F1 = 0,4912 ± 0,0580`; `Acc = 0,6322 ± 0,0740`), devido à amostragem Monte Carlo (`samples = 100`) e ajuste `ElasticNetCV` nas decisões ativas ao longo de 35–45 lotes.
  2. **Todas as configurações de `Random Forest (rf)` no `INSECTS`** (`7` políticas no Abrupto e `6` no Recorrente), devido à aleatoriedade inerente de *bootstrap* e seleção de subespaços de atributos do algoritmo (`seed`), incluindo `rf · upf` (`F1 = 0,4495 ± 0,0830` no Abrupto; `0,5166 ± 0,0132` no Recorrente).

> **Convenção rigorosa aplicada nesta série de relatórios:** não reportamos "média de 3 seeds" nem `± 0,0000` onde o processo é determinístico. Variância (`média ± DP`, `ddof = 1`) e gráficos individuais por *seed* (`seed42`, `seed43`, `seed44`) são exibidos **exclusivamente** onde há variação real (`upf` no INSECTS e `rf`).

![Cobertura e Determinismo entre Seeds](plot/cobertura-campanhas-aws.png)
