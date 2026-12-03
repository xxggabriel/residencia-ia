# 10. Esquecimento, Retenção Prospectiva e Obsolescência (`continual.parquet` e `replay.parquet`)
**Atualização de Modelos de Aprendizado de Máquina sob Deriva de Conceito — Avaliação de Políticas quanto à Qualidade e ao Custo**

[← Capítulo 09: Alarmes, Latência e Detecção](09-Alarmes-Latencia-e-Deteccao.md) · [Índice (README)](README.md)

---

## 1. Auditoria Formal de `continual.parquet` (`7.110` Linhas) e S3 `retention`

A auditoria direta das tabelas de Aprendizado Contínuo exportadas pela AWS ([`dados-benchmarks` no Google Drive](https://drive.google.com/drive/folders/1bNr0MU07kWyhhZgjQ0mxtCxi30ku7BVM)) para todas as `1.185` trajetórias (`6` métricas × `1.185` = **`7.110` linhas** em `tabelas/continual.parquet`) confirma:
- Todas as `7.110` entradas correspondentes às métricas clássicas **`AA`**, **`AIA`**, **`FM`** (*Forgetting Measure*), **`BWT`** (*Backward Transfer*), **`FWT`** (*Forward Transfer*) e **`IM`** (*Intransigence Measure*) registram **`value = NaN`** com **`reason = 'no_reserved_task_probes'`** (`cohort = NaN`).
- Em `tabelas/replay.parquet` (**`600.836` linhas**), existem exatamente **`0` linhas com `batch < version`**, e a tabela `retention` no S3 possui `0` linhas nos perfis executados.

**Significado metodológico:** os perfis executados na campanha AWS (`upf-prequential-extension-v1` e `insects-multiclass-retraining-extension-v1`) operam em avaliação estritamente prospectiva (*forward-only*, $b \ge v$), sem reter sondas retrospectivas estáticas de tarefas passadas para calcular $R[k, j]$ ($j < k$). Assim, a mensuração empírica de esquecimento, estabilidade e obsolescência apoia-se em três instrumentos exatos derivados de `replay.parquet` e `metrics.parquet`:
1. **Degradação prospectiva por idade (`age`)** de cada versão promovida;
2. **Lacuna Factual vs. Replay ($\Delta = \text{F1}_{\text{factual}} - \overline{\text{F1}}_{\text{replay}}$)**, que quantifica o sobreajuste de curto prazo;
3. **Matriz Versão × Lote ($M_k \times D_b$)** no `INSECTS Recorrente` e dinâmica de queda/recuperação em torno dos *changepoints*.

---

## 2. Degradação por Idade e Lacuna Factual vs. Replay (`replay.parquet`)

### 2.1 INSECTS Abrupto vs. INSECTS Recorrente (`xgboost`, $\alpha = 0{,}30$)

| Política | Abrupto: F1 Factual | Abrupto: $\overline{\text{F1}}$ Replay | Abrupto: Lacuna ($\Delta$) | Retenção Rel. Abrupto | Recorrente: F1 Factual | Recorrente: $\overline{\text{F1}}$ Replay | Recorrente: Lacuna ($\Delta$) | Retenção Rel. Recorrente |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adwin_refit` | 0,5543 | **0,5398** | **+0,0145** | 97,4% | 0,5423 | **0,4252** | +0,1171 | 78,4% |
| `ddm_refit` | 0,5492 | 0,5386 | **+0,0106** | **98,1%** | 0,5395 | 0,4152 | +0,1243 | 77,0% |
| `periodic_refit_history` | 0,5630 | 0,5383 | +0,0247 | 95,6% | 0,5406 | 0,4201 | +0,1205 | 77,7% |
| `periodic_finetune_history` | 0,5489 | 0,5284 | +0,0205 | 96,3% | 0,5337 | 0,4069 | +0,1268 | 76,2% |
| `cara` / `cara_cumulative` | **0,5843** | 0,4570 | **+0,1273** | 78,2% | **0,5666** | 0,4156 | **+0,1510** | 73,3% |
| `cara_periodic` | 0,5542 | 0,4570 | +0,0972 | 82,5% | 0,5379 | 0,4156 | +0,1223 | 77,3% |
| `periodic_refit_recent` | 0,5535 | 0,4676 | +0,0859 | 84,5% | 0,5449 | 0,3968 | **+0,1481** | 72,8% |
| `periodic_finetune_recent` | 0,5334 | 0,4718 | +0,0616 | 88,5% | 0,5093 | 0,3857 | +0,1236 | 75,7% |
| `adwin_finetune` | 0,5258 | 0,4504 | +0,0754 | 85,7% | 0,5072 | 0,3843 | +0,1229 | 75,8% |
| `ddm_finetune` | 0,4558 | 0,4386 | +0,0172 | 96,2% | 0,4798 | 0,3776 | +0,1022 | 78,7% |
| `upf` *(3 seeds)* | 0,4671 | 0,4570 | +0,0101 | 97,8% | 0,4912 | 0,4156 | +0,0756 | 84,6% |
| `frozen` | 0,5539 | 0,5141 | +0,0398 | 92,8% | 0,2265 | **0,2110** | +0,0155 | *93,2%\** |

*\*Nota:* em `INSECTS Recorrente`, `frozen` exibe retenção relativa alta (`93,2%`) apenas porque já colapsou para `0,2265` na coorte factual e permanece baixo (`0,2110`) no *replay*.

### 2.2 `Electricity` e `Airlines` (Inclinação por `10k` Eventos)

| Dataset | `max_age` | Política Líder ($\overline{\text{F1}}$ Replay) | F1 (`age=0`) | F1 (`max_age`) | Inclinação ($\Delta\text{F1} / 10\text{k}$) |
| --- | ---: | --- | ---: | ---: | ---: |
| `electricity` | 14.000 | `adwin_finetune` (**0,5853**) / `periodic_finetune_recent` (**0,5840**) | 0,6672 / 0,6761 | 0,4293 | -0,1592 / -0,1600 |
| `airlines` | 21.000 | `frozen` (**0,5957**) / `periodic_finetune_history` (**0,5941**) | 0,5995 / 0,6068 | 0,6046 | -0,0148 / -0,0076 |

*(Em `age = max_age`, apenas `version = 0` alcança o último lote, razão pela qual todas as políticas convergem ao mesmo valor em `f1_max_age`.)*

| ![Obsolescência por Idade](plot/esquecimento-replay-por-idade.png) | ![Lacuna Factual vs Replay](plot/esquecimento-retencao-media-replay.png) |
| :---: | :---: |

---

## 3. Interpretação Causal dos Quatro Mecanismos de Esquecimento

### 3.1 Adaptação Imediata (*Factual*) vs. Generalização Futura (*Replay*)
Políticas que trocam de modelo em quase todo lote — como `cara` e `cara_cumulative` no `INSECTS Abrupto` (`34` refits) — maximizam o desempenho no lote imediato (**`F1 Factual = 0,5843`**), mas produzem versões hiperespecializadas cuja média prospectiva no *replay* despenca **`-0,1273`** (`0,4570`, perda relativa de `21,8%`). Em contraste, `adwin_refit` (`12` refits) e `ddm_refit` (`9` refits) mantêm **retenção absoluta superior (`0,5398` e `0,5386`, lacuna de apenas `+0,0145` e `+0,0106`)**.

### 3.2 Esquecimento Catastrófico na Recorrência de Regimes (`Versão × Lote`)
No `INSECTS Recorrente` (*changepoints* em `150,7k` / `D14` e `301,4k` / `D29`), a matriz **`M_k × D_b`** revela duas assinaturas opostas:
- **Preservação com histórico acumulado (`adwin_refit` e `periodic_refit_history`):** após incorporar os dados pós-transição, praticamente todas as versões permanecem em azul escuro (`F1 ≈ 0,55–0,65`) ao longo de todo o horizonte futuro.
- **Faixas horizontais de esquecimento (`periodic_refit_recent` e `adwin_finetune`):** versões treinadas na vizinhança imediata das transições (`M8` e `M16` em `periodic_refit_recent`; `M10` e `M20` em `adwin_finetune`) formam **faixas amarelo-claras (`F1 ≈ 0,15–0,25`)** em lotes futuros, provando que descartar o histórico ou acumular árvores em janela local apaga os conceitos anteriores e destrói a calibração (`Log Loss` sobe de `0,8039` para `1,2650–3,0593`).

| ![Matriz Versão x Lote](plot/esquecimento-matriz-versao-lote-insects.png) | ![Comparativo Recorrência](plot/esquecimento-comparativo-recorrencia.png) |
| :---: | :---: |

### 3.3 Queda e Recuperação Imediata ao Redor do 1º *Changepoint*
- **No lote da ruptura (`D7` no Abrupto; `D14` no Recorrente):** todas as políticas causais caem bruscamente de `0,53–0,61` para `0,17–0,29`, pois os rótulos do novo regime ainda não foram observados até a fronteira anterior.
- **Recuperação (`D9` no Abrupto; `D16` no Recorrente):** no Abrupto, `cara` e `periodic_refit_recent` recuperam para `0,61` em `D9` (vs. `0,38` em `adwin_refit`), porém às custas de esquecimento posterior. No Recorrente, `cara` (`0,50`), `adwin_refit` (`0,41`) e `periodic_refit_history` (`0,41`) recuperam significativamente melhor em `D16` do que `periodic_refit_recent` (`0,26`) e `adwin_finetune` (`0,28`).

### 3.4 Retenção Relativa vs. Qualidade Absoluta
A taxa percentual de retenção (`mean_f1_replay / F1_factual × 100%`) deve ser lida sempre junto aos valores absolutos: `ddm_refit` (`98,1%`, `0,54 / 0,55`) e `adwin_refit` (`97,4%`, `0,54 / 0,55`) no `INSECTS Abrupto` combinam **alta retenção e alto F1 absoluto**, ao passo que `frozen` (`93,2%`, `0,21 / 0,23`) no `INSECTS Recorrente` apresenta alta retenção apenas por estagnação em erro extremo.

| ![Antes e Depois do Drift](plot/esquecimento-antes-depois-drift.png) | ![Taxa de Retenção por Família](plot/esquecimento-taxa-retencao-por-familia.png) |
| :---: | :---: |

---

*Nota:* as `58` matrizes completas de candidatos (`candidatos-uso-*.png`, incluindo as trajetórias individuais `seed42`, `seed43` e `seed44` da política `upf` no INSECTS) estão integradas diretamente nos capítulos dedicados de cada conjunto de dados ([02-Electricity](02-Dataset-Electricity.md), [03-Airlines](03-Dataset-Airlines.md), [04-INSECTS Abrupto](04-Dataset-INSECTS-Abrupto.md) e [05-INSECTS Recorrente](05-Dataset-INSECTS-Recorrente.md)).
