# Atualização de Modelos de Aprendizado de Máquina sob Deriva de Conceito
### Avaliação de Políticas quanto à Qualidade e ao Custo

Esta série modular de relatórios técnicos apresenta a análise experimental completa do benchmark prequential executado na AWS a partir do pacote oficial [prequential-metrics--20261201t181805216562z (Google Drive — `dados-benchmarks`)](https://drive.google.com/drive/folders/1bNr0MU07kWyhhZgjQ0mxtCxi30ku7BVM) (capturado em `2026-12-01T18:18:05Z`, Job Batch `afe382df-40c0-493c-aaa9-0cd79bafbc67`), das tabelas granulares no S3 (`alarms`, `decisions`, `batches` via `selected_attempt` de `origem.ndjson`) e da especificação de infraestrutura em [infra/cloudformation/root.yaml](../../infra/cloudformation/root.yaml).

Todas as `116` figuras em `plot/` são geradas de forma reprodutível por [scripts/generate_relatorios_plots.py](../../scripts/generate_relatorios_plots.py) seguindo o padrão visual de [notebooks/benchmark_plot_style.py](../../notebooks/benchmark_plot_style.py) (Arial ≥ 11 pt, 300 DPI, paleta canônica, linhas de *drift* real em vermelho-carmim traço-ponto `#B22222` e distinção estrita entre resultados determinísticos e estocásticos).

---

## Síntese Executiva (`XGBoost`, ponto operacional $\alpha = 0{,}30$)

| Dataset | Deriva Dominante | Coorte (eventos) | Líder F1 Macro (Causal) | Líder Acurácia | Menor $C_{0{,}30}$ | `Congelado` (F1 / Acc / $C_{0{,}30}$) | Fronteira Pareto (Tempo × F1) |
| --- | --- | ---: | --- | --- | ---: | :---: | --- |
| **Electricity** | Gradual / Sazonal | 16.000 | **0,6751** (`adwin_refit`, `ddm_refit`) *(Oracle ref.: 0,6887)* | **0,7167** *(Oracle: 0,7315)* | **2,3630** (`periodic_finetune_recent`) | 0,5991 / 0,6900 / 2,4800 | `frozen` → `periodic_finetune_recent` → `adwin_refit` |
| **Airlines** | Sazonal / Baixa Deriva | 24.000 | **0,6233** (`adwin_refit`) | **0,7007** (`periodic_finetune_history`) | **2,3947** (`periodic_finetune_history`) | 0,6162 / 0,6543 / 2,7657 | `frozen` → `ddm_refit` → `adwin_refit` |
| **INSECTS Abrupto** | Abrupta (5 *changepoints*) | 345.275 | **0,5843** (`cara`, `cara_cumulative`) | **0,7287** (`periodic_refit_history`) | **10,0632** (`frozen`) | 0,5539 / 0,7121 / 10,0632 | `frozen` → `cara_cumulative` |
| **INSECTS Recorrente** | Incremental + Abrupta + Recorrente | 442.044 | **0,5666** (`cara`, `cara_cumulative`) | **0,7068** (`adwin_refit`) | **14,9322** (`periodic_finetune_history`) | 0,2265 / 0,2613 / 33,2574 | `frozen` → `periodic_finetune_recent` → `periodic_refit_recent` → `cara_cumulative` |

### Principais Achados Transversais
1. **Regimes determinísticos vs. estocásticos:** das `85` tuplas `(dataset, modelo, política)` com múltiplas *seeds* (`42, 43, 44`), **`70` (`82,4%`) são 100% determinísticas (`DP = 0`)**. Variação real ocorre apenas em **`upf` no INSECTS** (amostragem Monte Carlo) e nas execuções de **`Random Forest (rf)`**.
2. **Fine-tuning reduz custo $C_{0{,}30}$ e tempo, mas exige cautela com calibração:** em `14 de 16` pares equivalentes, o *fine-tuning* reduz $C_{0{,}30}$ e corta até `75,2%` do tempo *wall-clock*, porém eleva o `Log Loss` em `15 de 16` pares — atingindo colapso severo em `ddm_finetune` devido ao atraso de disparo do DDM.
3. **Preservação de histórico evita esquecimento sob recorrência:** descartar histórico (`periodic_refit_recent`) prejudica fluxos sazonais (`Airlines`, F1 `0,5608`) e cria faixas de esquecimento no `INSECTS Recorrente`, enquanto políticas com histórico (`adwin_refit`, `periodic_refit_history`) preservam os regimes anteriores na matriz `Versão × Lote` e mantêm retenção no *replay* até `0,5398` (Abrupto) e `0,4252` (Recorrente).
4. **Custo completo em nuvem AWS (`us-east-1`):** em tarefas curtas (`< 60 s`), o *pull* via VPC PrivateLink (`\$2,97/1k`) e o piso mínimo de 60 s (`\$0,88/1k`) tornam todas as políticas equivalentes (`\$4,18/1k` On-Demand; `\$3,60/1k` Spot). Em fluxos longos (`INSECTS Recorrente`), `xgboost · cara_cumulative` (`\$8,92/1k` On-Demand, `\$5,28/1k` Spot) lidera em F1 Macro custando `2,56×` menos que `adwin_refit` (`\$22,84/1k`) e `7,4–9,2×` menos que algoritmos *streaming* (`\$66–82/1k`).

---

## Mapa de Leitura dos Capítulos (`11` Módulos Independentes)

| # | Capítulo | Conteúdo Principal |
| :---: | --- | --- |
| **00** | **[Análise dos Notebooks: Deriva e Tuning](00-Analise-Notebooks-Deriva-e-Tuning.md)** | Síntese dos resultados salvos de `drift_airlines.ipynb`, `drift_electricity.ipynb` e `drift_insects.ipynb` (decomposição $P(X)/P(y)/P(y\mid X)$, artefatos, detectores *online*, simuladores e *tuning* em 2 etapas). |
| **01** | **[Metodologia, Protocolo e Cobertura](01-Metodologia-Protocolo-e-Cobertura.md)** | Formulação ($C_\alpha$, Pareto, *replay*), protocolo prequential, cobertura (`1.185 / 1.212` trajetórias, `22 FAILED`, `5 RUNNING`) e regra de determinismo entre *seeds*. |
| **02** | **[Dataset Electricity](02-Dataset-Electricity.md)** | Deriva gradual/sazonal, ranking das 14 políticas (incluindo `oracle` em $\alpha=0{,}2951$), calibração/`Log Loss`, recursos e 13 painéis `candidatos-uso`. |
| **03** | **[Dataset Airlines](03-Dataset-Airlines.md)** | Baixa deriva/sazonalidade, risco de descartar histórico (`periodic_refit_recent`), conservadorismo de `UPF`/`CARA`, recursos e 13 painéis `candidatos-uso`. |
| **04** | **[Dataset INSECTS Abrupto](04-Dataset-INSECTS-Abrupto.md)** | 5 *changepoints*, rankings XGBoost/RF/Streaming, desbalanceamento `C0–C5` (`C2`/`C3`), matriz de confusão e painéis individuais por *seed* da `upf`. |
| **05** | **[Dataset INSECTS Recorrente](05-Dataset-INSECTS-Recorrente.md)** | Deriva incremental + 2 *changepoints*, colapso do `frozen`, comparação XGBoost/RF/Streaming, eficiência de `cara_cumulative` e *seeds* individuais da `upf`. |
| **06** | **[Famílias: Refit vs. Fine-Tuning e Janelas](06-Familias-Refit-vs-FineTuning-e-Janelas.md)** | Análise pareada de 16 pares (*Refit vs. FT*) e 8 pares (*Janela Recente vs. Histórico*) em F1, Acurácia, `Log Loss`, $C_{0{,}30}$ e tempo. |
| **07** | **[Políticas de Custo (`UPF`, `CARA`, `Oracle`) e Pareto](07-Politicas-de-Custo-UPF-CARA-e-Pareto.md)** | Decomposição $C_{0{,}30}$, grade $\alpha$ (`primary`, `event_weighted`, `sensitivity`), *regret*, `cost_auc_raw` e fronteiras de Pareto multicritério. |
| **08** | **[Custos de Infraestrutura AWS (`us-east-1`)](08-Custos-Infraestrutura-AWS.md)** | Modelagem financeira completa: Fargate On-Demand vs. Spot, piso de 60 s, VPC PrivateLink (`319 MB` ECR), S3 Storage/Reqs, CloudWatch e Step Functions. |
| **09** | **[Alarmes, Latência e Detecção (`ADWIN` e `DDM`)](09-Alarmes-Latencia-e-Deteccao.md)** | `12,93M` registros do S3: `warning` vs. `drift`, conversão `caused_action`, `detector_resets`, latência pós-*changepoint* e 20 linhas do tempo individuais. |
| **10** | **[Esquecimento, Retenção e Replay](10-Esquecimento-Retencao-e-Replay.md)** | Auditoria formal de `continual.parquet` (`no_reserved_task_probes`), curvas por idade, lacuna factual vs. replay, matriz `Versão × Lote` e queda/recuperação no drift. |

---

## Catálogo Completo de Figuras (`116` arquivos em `plot/`)

### Capítulo 01 — Metodologia e Cobertura (`1` figura)
- `plot/cobertura-campanhas-aws.png`

### Capítulos 02 a 05 — Estudos de Caso por Dataset (`73` figuras)
- **Qualidade detalhada (4 figuras):** `plot/detalhe-qualidade-{electricity,airlines,insects_abrupt_imbalanced,insects_incremental_abrupt_reoccurring_imbalanced}.png`
- **Recursos e atualizações (4 figuras):** `plot/detalhe-recursos-{electricity,airlines,insects_abrupt_imbalanced,insects_incremental_abrupt_reoccurring_imbalanced}.png`
- **Evolução temporal multi-política (4 figuras):** `plot/timeline-alertas-{electricity,airlines,insects_abrupt_imbalanced,insects_incremental_abrupt_reoccurring_imbalanced}.png`
- **Famílias de modelos e classes no INSECTS (3 figuras):** `plot/insects-modelos-qualidade.png`, `plot/insects-recall-por-classe.png`, `plot/heatmap-matriz-confusao-erros.png`
- **Candidatos e modelo em uso (52 figuras agregadas + 6 individuais `upf` no INSECTS = 58 figuras):**
  - `plot/candidatos-uso-<dataset>-<politica>.png` para os 4 datasets e as 13 políticas operacionais (`frozen`, `adwin_refit`, `ddm_refit`, `adwin_finetune`, `ddm_finetune`, `periodic_refit_history`, `periodic_refit_recent`, `periodic_finetune_history`, `periodic_finetune_recent`, `cara`, `cara_cumulative`, `cara_periodic`, `upf`).
  - `plot/candidatos-uso-insects_abrupt_imbalanced-upf-seed{42,43,44}.png` e `plot/candidatos-uso-insects_incremental_abrupt_reoccurring_imbalanced-upf-seed{42,43,44}.png`.

### Capítulo 06 — Famílias e Janelas (`3` figuras)
- `plot/comparativo-refit-vs-finetune.png`
- `plot/comparativo-janelas-recente-vs-historico.png`
- `plot/familias-refit-vs-finetune.png`

### Capítulo 07 — Políticas de Custo e Fronteiras de Pareto (`7` figuras)
- `plot/custo-combinado-operacional.png`
- `plot/comparativo-cara-variantes-upf.png`
- `plot/auc-custo-comparativo.png`
- `plot/pareto-multicriterio-{electricity,airlines,insects_abrupt_imbalanced,insects_incremental_abrupt_reoccurring_imbalanced}.png`

### Capítulo 08 — Custos de Infraestrutura AWS (`2` figuras)
- `plot/custo-aws-fargate-ondemand.png`
- `plot/custo-infra-completa-aws.png`

### Capítulo 09 — Alarmes, Latência e Detecção (`24` figuras)
- `plot/alarmes-latencia-changepoints.png`
- `plot/alarmes-warnings-vs-drifts.png`
- `plot/alertas-detectores-politicas.png`
- `plot/alertas-detectores-modelos-insects.png`
- `plot/timeline-individual-<dataset>-<politica>.png` (`20` figuras: 4 datasets × `{adwin_refit, ddm_refit, adwin_finetune, ddm_finetune, cara}`).

### Capítulo 10 — Esquecimento, Retenção e Replay (`6` figuras)
- `plot/esquecimento-replay-por-idade.png`
- `plot/esquecimento-retencao-media-replay.png`
- `plot/esquecimento-matriz-versao-lote-insects.png`
- `plot/esquecimento-antes-depois-drift.png`
- `plot/esquecimento-taxa-retencao-por-familia.png`
- `plot/esquecimento-comparativo-recorrencia.png`
