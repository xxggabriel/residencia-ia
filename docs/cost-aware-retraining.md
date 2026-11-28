# Políticas de atualização com custo: CARA, UPF e Oracle

Substituem a antiga `cost_heuristic`, removida do código, dos campaigns e dos testes. Implementam:

- **CARA** (Mahadevan e Mathioudakis, *Cost-aware retraining for machine learning*, Knowledge-Based Systems 293, 111610, 2024): `cara` (CARA-T, limiar de obsolescência), `cara_cumulative` (CARA-CT) e `cara_periodic` (CARA-P). Os parâmetros são otimizados na fase offline.
- **UPF** (Regol et al., *When to retrain a machine learning model*, ICML 2025, arXiv 2505.14903): `upf`.
- **Oracle**: `oracle`, o escalonamento retrospectivamente ótimo por programação dinâmica (CARA, Algoritmos 2 e 3; UPF, seção 5). Usa lotes futuros, logo é um **limite inferior**, não uma política implantável.

Código em `src/continual_bench/retraining/`; as políticas se registram em `PolicyStrategy` (`retraining/policies.py`). Rodam no pipeline **batch-prequential Zia** (`evaluation/zia.py`) e no [binário incremental](#binário-incremental) (`evaluation/binary_retraining.py`). O motor por amostra (`core/engine.py`) as recusa com erro explícito, pois decidem por lote e dependem de uma matriz de desempenho.

## Protocolo Zia

Os fluxos são divididos em `B` lotes (blocos do Zia). `err[i, j]` é a taxa de erro 0-1 do modelo treinado ao fim do lote `i` no lote `j > i`. O modelo de `i` usa a mesma janela de reposição do `periodic` (últimos `REPLAY_BLOCKS` blocos).

1. **Matriz de desempenho** (`retraining/matrix.py`). Uma passada pelo fluxo treina um modelo por lote e avalia cada modelo em cada lote posterior: `B` ajustes e `B(B-1)/2` predições. O rodízio guarda também 512 pontos e 100 queries por lote para a obsolescência do CARA.
2. **Fase offline**: os primeiros `w` lotes (`retraining.offline_blocks`, padrão `max(2, B // 3)`). O CARA otimiza `τ`, `τ_cum` ou o par período/deslocamento repetindo o Algoritmo 1 sobre eles. O UPF usa o histórico inicial de erros para ajustar o previsor durante a fase online.
3. **Fase online**: do lote `w` ao fim. O modelo do lote `w-1` (o último offline) é implantado, como o `f_0` do UPF. Após observar o lote `t`, a política decide; um retreino passa a valer no lote `t+1`.
4. **Execução**: ao decidir *retrain*, o runner carrega o modelo já treinado para a matriz (mesma janela, mesmo seed), sem ajuste duplicado. O stream avaliado reproduz a matriz exatamente, e `verify_realised` falha o run se divergir.

**Temporização e objetivo.** No protocolo UPF com holdout, o modelo novo pode servir a partição de teste do próprio lote sem ter sido treinado nesses exemplos. O CARA separa a contabilização do custo, com obsolescência zero no lote do retreino, da acurácia prequential deslocada em um lote (§7.5). Essas duas convenções não equivalem a avaliar nos mesmos exemplos usados no fit. No fluxo operacional daqui, o modelo passa a servir no lote seguinte, para todas as políticas e para o Oracle. Os números não são comparáveis célula a célula com as tabelas dos artigos.

**Sem vazamento do futuro.** A política só recebe uma `MatrixView` com os erros de modelos *treinados* em lotes `≤ t`. Um teste altera tudo o que seria observado depois de um lote e confere que as decisões anteriores não mudam. Só o Oracle lê entradas futuras.

## Binário incremental

A configuração usa `mode: incremental` e uma das políticas `cara`, `cara_cumulative`,
`cara_periodic`, `upf` ou `oracle`. O avaliador materializa o fluxo limitado e constrói
a matriz com `batch_size` e `replay_window` da execução. A fase offline ajusta ou
inicializa as políticas; a comparação online aplica os modelos escolhidos a partir do
lote seguinte. Os probes reservados no fluxo não entram na matriz de decisão. O relatório
separa a construção dos candidatos do custo das atualizações escolhidas. O protocolo por
evento e o holdout offline não aceitam essas políticas.

A construção retrospectiva usa no máximo 24 blocos contíguos, ampliando o tamanho
efetivo acima de `batch_size` quando necessário. A cauda curta é incorporada ao bloco
anterior e a fase offline ocupa aproximadamente o primeiro terço dos blocos. Os
intervalos realizados são registrados no relatório; essa divisão difere dos 15
blocos usados pelo protocolo UPF integral descrito adiante.

Na revisão corretiva, cada candidato usa somente rótulos liberados até o corte do fim
do bloco. O replay contém no máximo as últimas `replay_window` linhas elegíveis, na
ordem dos eventos; a cauda pendente pode entrar em cortes posteriores. A vista usada
pela política também filtra as perdas e a obsolescência por `available_at`. A matriz
retrospectiva continua disponível para pontuação e para a agenda do Oracle, cujos
candidatos obedecem às mesmas restrições de treino. O relatório distingue linhas
pontuadas, linhas treinadas, cortes e observações realmente disponíveis. Esse contrato
e o limite exato do replay diferem dos arquivos históricos da Semana 10.
Veja [protocolo corretivo e execução](benchmark-corrections.md).

A matriz histórica da Semana 10 planejou 72 runs e arquivou 66 concluídos. A campanha da
[matriz corretiva](../configs/matrices/insects-corrected.yaml) concluiu os 60 runs de outro
recorte: duas fontes INSECTS integrais, dois modelos, cinco políticas e as seeds 42,
43 e 44. Inclui Congelado, ADWIN, CARA, UPF e Oracle. Online ficou
para a próxima rodada, com quatro combinações de fonte e modelo e 12 runs; isso não
completa as seis pendências históricas de Online com Hoeffding. O
[registro da campanha corretiva](evidencias/benchmark-corrigido/README.md) identifica o
estado da execução e da conferência dos artefatos, sem substituir os resultados anteriores.

Nos baselines binários prequential, o relatório também pode construir essa matriz
depois da avaliação para publicar referências CARA, UPF e Oracle, desde que haja
lotes suficientes. As curvas desse diagnóstico representam cronogramas simulados;
as atualizações realmente aplicadas no benchmark ficam em `report.updates`.

O binário admite `policy.params.alpha` ou `policy.params.lambda`. Quando há λ, o avaliador
calcula `α = λ × custo_retreino_usd` e rejeita um α explícito conflitante. O custo por ação
pode vir de `policy.params.custo_retreino_usd` ou do cenário Fargate On-Demand. O
[perfil INSECTS](../configs/base/tracking-fargate.yaml) fixa a referência em 2 vCPU,
4 GiB e 50 GiB de disco efêmero, com modo `dedicated_task` e mínimo de 60 s. A
[matriz histórica](../configs/matrices/insects-72.yaml) configura λ = 10 para CARA, UPF e
Oracle; a [matriz corretiva de 60 runs](../configs/matrices/insects-corrected.yaml) herda
esse cenário de preço. O perfil normaliza a comparação e fica separado dos recursos
observados em cada execução e da fatura. Consulte [contabilidade de custos](cost-accounting.md).

## Algoritmos

**Custo** (UPF, eq. 3 e 24, com `eN = 1`): `Ĉα(θ) = α‖θ‖₁ + Σₜ err[modelo implantado em t, t]`. `α` é o custo de retreinar relativo ao de errar um lote inteiro; é o `κ` do CARA por query. No Zia, vem de `tracking.upf_alpha` (padrão 1,0). No binário, segue a resolução descrita acima.

**CARA** (`retraining/rules.py`, `matrix.staleness`). Obsolescência relativa `Ψ̄(t, t') = Ψ(Q_t, D_t, M_t') − Ψ(Q_t, D_t', M_t')`, com `Ψ(q, D, M) = 1/|D| Σ sim(q,x)·ℓ(M,x,y)`, kernel RBF com `γ = 1/(d · Var(X_offline))`, atributos brutos e média sobre as queries no pipeline.
- `cara`: retreina se `Ψ̄ ≥ τ`.
- `cara_cumulative`: soma `Ψ̄` desde o último retreino e retreina ao atingir `τ_cum`.
- `cara_periodic`: retreina nos lotes da fase do deslocamento ajustado, repetindo a cada `φ` lotes.

A otimização offline busca candidatos para `τ` entre os valores observados e usa quantis quando a quantidade de valores excede o limite implementado. Para `τ_cum`, avalia uma grade de 200 pontos e o caso sem retreino. Em empate, prefere o maior limiar. O benchmark de referência do CARA usa *dual annealing* para `τ` e `τ_cum`.

**UPF**. O `ElasticNetCV` do scikit-learn prevê o erro médio usando `[i, j, j−i, z_shift]`.
O termo `z_shift` é a distância L1 entre as médias dos atributos dos dois últimos lotes observados.
A média e a escala residual definem uma distribuição Beta (eq. 58 a 60). A cada decisão, o UPF amostra
`samples` (100) realizações dos erros futuros. De trás para frente, cada estado escolhe uma
continuação compartilhada por todas as amostras, comparando os quantis de custo de retreinar e
manter. O UPF retreina quando o quantil `δ` (0,95) do primeiro ramo é estritamente menor
(eq. 16 a 22). Com `δ = 0,5`, a comparação usa as medianas (ablação PF).

**Oracle**. A programação dinâmica calcula em `O(B²)` o cronograma ótimo para `err` (`oracle`, objetivo usado pela campanha Zia) ou `Ψ̄` (`oracle_staleness`, referência para a análise de obsolescência). Os testes comparam com busca exaustiva.

## Métricas rastreadas

No `report.json`/MLflow (`tracking_v1/summary/<nome>`), para os protocolos e escopos que calculam essas métricas:

| Métrica | Artigo | Significado |
|---|---|---|
| `retraining_c_hat` | UPF | `Ĉα(θ)` da fase online no `α` configurado |
| `upf_paper_auc` | UPF Tab. 1 | AUC de `Ĉα` em `[0, α_max]` (10 pontos, trapézio), política reexecutada por `α` |
| `retraining_alpha_max` | UPF §5 | menor `α` em que o Oracle não retreina: `max_r (E₀−E_r)/r` |
| `retraining_oracle_c_hat`, `retraining_oracle_retrains` | UPF, CARA | custo e retreinos do Oracle no mesmo `α` |
| `cost_scpe`, `retraining_mean_scpe` | Forma do SCPE da Tab. 2 de CARA aplicada ao objetivo de erro | `100·(Ĉ−Ĉ_oracle)/Ĉ_oracle` no `α` do run e média na grade. A curva de obsolescência usa `strategy_scpe` com seu próprio Oracle. |
| `retraining_online_retrains` | CARA Tab. 4, UPF Tab. 2 | decisões de retreino online (sem o aquecimento) |
| `retraining_average_accuracy` | CARA Tab. 3, UPF Tab. 2 | acurácia média online (as queries são amostras dos lotes) |
| `performance_forecast_mae`, `performance_forecast_bias` | UPF §A.7 | erro e viés do previsor frente às entradas realizadas (só `upf`) |
| `retraining_lipschitz_L`, `retraining_retrain_upper_bound` | UPF Prop. 3.1 | `L` empírico e `r* ≤ T − √(α/L)` |
| `retraining_offline_seconds`, `retraining_online_decision_seconds` | UPF Tab. 6 | tempo offline e de uma decisão online |
| `retraining_matrix_fit_seconds` | Diagnóstico local | custo de medir a matriz (não entra em `train_seconds`) |
| `retraining_offline_batches`, `retraining_online_batches` | Diagnóstico local | `w` e `T` |

Séries (passo = índice da grade de `α`, ou lote online): `retraining/{cost,retrains,average_accuracy,scpe,strategy_cost}_vs_alpha/<política>` e `retraining/cumulative_strategy_cost/<política>`. O relatório traz ainda `retraining` com a matriz de desempenho, a de obsolescência, as curvas por política, a tabela `α` baixo/alto (0,1 e 0,9 de `α_max`), a robustez a `α` errado e os pares previsto×realizado do UPF. As definições estão em `configs/contracts/metric-definitions.json`.

`α_max`, a grade e a AUC usam a matriz do próprio run. A análise simula `retraining.comparison_rules` na mesma grade. O padrão inclui CARA-T/CT/P, UPF, Oracle de erro e Frozen. Compare `upf_paper_auc` entre runs com o mesmo snapshot, a mesma matriz e a mesma grade.

## Gráficos

Gerados em todo run destas políticas, em PNG (matplotlib, `plots/retraining/*.png`, via `mlflow.log_figure`) e em SVG sem dependências (`artifacts/plots/retraining/*.svg` com os dados em `artifacts/data/retraining/`).

| Artefato | Figura do artigo |
|---|---|
| `retraining_problem` | UPF Fig. 1: acurácia de cada modelo `D_i` por lote, com o escalonamento do run |
| `cost_and_retrains_vs_alpha` | UPF Fig. 2: `Ĉα` e nº de retreinos × `α`, todas as políticas |
| `retrain_bounds` | UPF Fig. 4 / A.4: retas em `α = L(T−r)²` para `r* ≤ 0, 1, 2` |
| `wrong_alpha` | UPF Fig. 3: aumento % de `Ĉ` com `α` informado ≠ real (CARA e UPF) |
| `auc_table`, `low_high_alpha_table` | UPF Tab. 1 e 2 |
| `forecast_quality` | UPF §A.7: previsto × observado, MAE e viés |
| `cost_matrix` | CARA Fig. 3a, A.8, A.9: matriz de obsolescência com a estratégia e o Oracle |
| `cara_parameters` | CARA Fig. 3b: `τ*`, `τ_cum*`, `φ*` × `κ` |
| `strategy_retrains_accuracy` | CARA Fig. 4 a 7: custo da estratégia, retreinos e acurácia × `κ` |
| `cumulative_strategy_cost` | CARA Fig. B.10 |

As figuras de cenário único não têm as bandas de confiança dos artigos (10 repetições): cada run é um único fluxo.

## Uso

```bash
python -m continual_bench.evaluation.zia <root> social smoke upf out/social-upf
make aws-campaign-full-cost-aware   # cara, cara_cumulative, cara_periodic, upf e oracle em Social
```

Configuração opcional (ausente por padrão) em `tracking.retraining`: `offline_blocks`, `mc_samples`, `delta`, `n_alphas`, `seed`, `comparison_rules`.

## Limites

- Cada job repete a passada da matriz, que custa `B` ajustes e `O(B²)` predições; em `full` é a parte mais cara do run. Os pedidos integrais Zia incluem essas políticas. Use `campaign-social-full-cost-aware.json` para executar somente as cinco políticas por custo em Social.
- Um dataset com menos de quatro blocos de fluxo falha com erro explícito. Em dados que o modelo já separa perfeitamente o Oracle custa 0, e `cost_scpe` fica indefinido.
- Resultados de smoke validam algoritmo e integração, não desempenho (veja [reliability.md](reliability.md)).

## Benchmark das Tabelas 1 e 2 do UPF

Instale o extra `large-datasets` para o XGBoost.

Esta seção descreve o caminho de janela, separado da campanha integral corretiva.
O exemplo com dez sementes conserva esse modo de comparação; a rodada integral usa
as três seeds indicadas abaixo.

```bash
python scripts/replicate_upf.py gauss circles electricity airlines \
  --trials 10 --electricity /caminho/entradas/electricity.arff \
  --airlines /caminho/entradas/airlines.csv --output /caminho/resultados/upf-janela.json
```

O benchmark divide cada lote em treino e teste. O UPF decide antes de cada um dos oito lotes
online usando o histórico até o lote anterior. Se decidir retreinar, usa a partição de treino do
próprio lote e avalia a partição de teste. O Oracle usa a mesma matriz de erros e contabiliza o
erro de teste do modelo novo em cada retreino. Os sete lotes offline fornecem os 21 pares da
Tabela 4. Os erros na diagonal online entram no histórico após a avaliação de um modelo ativado.

O comando usa 10 sementes, XGBoost com 100 rodadas, `δ = 0,95`, 100 amostras de Monte Carlo e 10
pontos no intervalo de α da Tabela 4. O JSON contém a AUC, as curvas e as médias e desvios padrão
nos pontos de custo baixo e alto. Para Electricity, esses pontos são exatamente α = 0,1 e 0,9.
Use o CSV numérico do Scikit-Multiflow para preservar a codificação de Airplanes indicada em
A.6. Sem `--airlines`, o comando usa o OpenML ARFF do cache, que codifica as categorias em
outra ordem e permite comparar com as execuções locais anteriores.

O split aleatório de treino/teste (80/20), as sementes e o uso do índice do lote como `t`
são escolhas locais. A fórmula de Gauss tem um parêntese ausente no artigo e Circles usa
`ε = 1` por convenção local. O benchmark cobre quatro datasets e usa CARA e Frozen como
baselines locais, além do Oracle. Os números do pipeline prequential usam a temporização
operacional descrita acima.

O caminho de janela usa a família `UPF-train-reference-v2-window`, com sufixos de
comparação e temporização: o CARA local calcula sua referência
com rótulos de treino e usa apenas os atributos das consultas de teste. Alterar os
rótulos do teste não altera esse sinal nem os parâmetros ou a agenda CARA. Os rótulos
continuam necessários para pontuar os candidatos e os resultados. A formulação local
de obsolescência é relativa; a baseline da seção A.12 do UPF usa uma adaptação absoluta.
O identificador distingue essa variante dos números publicados e dos resultados
individuais históricos. O JSON agora conserva cada ensaio e ponto da grade, além dos
agregados com `n` e `ddof=0`.

A [campanha integral corretiva](benchmark-corrections.md) concluiu a avaliação com a família
`UPF-train-reference-v3-full-source`, com sufixos de comparação e temporização.
Electricity e Airlines usaram todas as 45.312 e 539.383 linhas dos ARFFs admitidos,
incluindo a cauda. Cada arquivo foi distribuído em 15 blocos contíguos: sete offline e oito online, com holdout interno de
20% fixado pela seed. Foram três ensaios por dataset individual, nas seeds 42, 43 e 44,
nos quatro conjuntos Gauss, Circles, Electricity e Airlines. Gauss e Circles usaram
75.000 exemplos gerados por ensaio. Os pares Electricity/Airlines usaram três ensaios
por dataset em cada timing, somando 24 ensaios concluídos em oito jobs nessas duas famílias.

Para uma nova execução individual com o mesmo perfil de cobertura e retenção:

```bash
out=state/upf-integral
mkdir -p "$out"
uv run --frozen --extra large-datasets --extra services python scripts/replicate_upf.py \
  gauss circles electricity airlines --full-source --seeds 42 43 44 --metrics-only \
  --electricity /caminho/entradas/electricity.arff \
  --airlines /caminho/entradas/airlines.arff --samples 100 --output "$out/upf.json"
```

Os blocos integrais têm tamanhos efetivos próprios e deixam de selecionar as janelas
parciais anteriores. A grade de custo permanece identificada, mas a AUC publicada no
artigo não é tratada como comparação equivalente desse protocolo. O
[pacote da campanha corretiva](evidencias/benchmark-corrigido/README.md) registra a execução
e a situação da conferência das métricas, dos hashes e dos escopos. A conclusão das
execuções não equivale à aprovação desses artefatos. O custo de cenário permanece
separado de uma fatura; a portabilidade do código não comprova execução na AWS.
Online ficou adiado para a rodada seguinte da matriz INSECTS.

## Comparação pareada de CARA, UPF e os dois Oracles em Electricity e Airlines

O exemplo abaixo preserva o caminho de janela com dez ensaios. Na campanha integral
concluída, o launcher aplicou a cobertura e as três seeds descritas na seção
anterior; os dois modos não compartilham o mesmo identificador de protocolo.

```bash
uv sync --locked --inexact --extra large-datasets --extra plots
out=state/cara-upf-pareado
mkdir -p "$out"
uv run --no-sync python scripts/prepare_real_sources.py --directory "$out/inputs"
for timing in next-batch same-batch; do
  uv run --no-sync python scripts/replicate_upf.py electricity airlines \
    --electricity "$out/inputs/electricity.arff" --airlines "$out/inputs/airlines.arff" \
    --compare-oracles --decision-timing "$timing" --trials 10 --samples 100 \
    --output "$out/$timing.json"
done
uv run --no-sync python scripts/plot_replication.py "$out/next-batch.json" \
  "$out/same-batch.json" --output "$out/plots"
```

Em cada dataset e semente, todas as políticas usam os mesmos candidatos XGBoost e os mesmos lotes.
São sete lotes offline e oito online, com 2.000 linhas por lote, partições 80/20 e 100 rodadas de
boosting por candidato. A janela de 15 lotes é contígua na ordem publicada. Janelas de sementes
diferentes podem se sobrepor. O CARA usa rótulos da partição de treino para estimar obsolescência
e apenas atributos da partição de teste para as queries. O UPF usa quantil de 95% e 100 amostras de
Monte Carlo por padrão. O JSON registra
o SHA-256 da fonte por dataset. Para manter a mesma codificação de Airlines entre execuções,
use sempre o mesmo arquivo. O CLI também aceita o CSV numérico do Scikit-Multiflow.

Em `next-batch`, ambas as políticas decidem após o mesmo lote e o modelo novo serve o seguinte.
Em `same-batch`, o modelo novo pode servir o teste do próprio lote. Nesse protocolo, o CARA usa
as queries e a referência de treino do lote corrente e o UPF decide com o histórico anterior.
A informação disponível para as duas políticas nesse timing é deliberadamente
distinta; o pareamento dos dados não elimina essa diferença.

Cada cronograma é avaliado pelo custo combinado de erro e pelo custo de obsolescência. Os dois
Oracles otimizam seus respectivos objetivos com a mesma temporização das políticas. O JSON contém
as curvas, os desvios nos pontos 0,1 e 0,9 e os cronogramas por semente. A grade numérica de 20
preços é comum, com resolução maior perto de zero. A escala de α difere da escala de κ, e o
gráfico por frequência mostra o erro e a obsolescência sem a parcela do preço do retreino. A AUC
dessa grade de 0 a 1 descreve a comparação local. Compare cada política com o Oracle do mesmo
objetivo, dataset e temporização. O benchmark referenciado na Tabela 1 do UPF usa o comando da seção anterior,
com lotes de 3.000 linhas e grade de 0 a 0,7 em Airlines.

### Campanhas por YAML com `protocol: upf`

No comando `continual-bench benchmark`, o holdout de cada lote é reservado para a
pontuação. O UPF observa erros de modelos de lotes anteriores em uma amostra rotulada do treino.
As variantes CARA e Markov usam essa referência de treino com atributos das consultas sem
rótulos. Os detectores consultam erros na partição de treino do lote. O Oracle de erro é
retrospectivo e usa a matriz de teste como referência. Quando a grade de preços é dinâmica,
ela é calibrada pelos erros da referência de treino **offline**, com implantação no lote seguinte
para estimar o limite. As grades publicadas de Electricity e Airlines continuam disponíveis.

Os CSVs, Parquets e o MLflow, quando configurado, registram acurácia, F1 macro e ponderado,
precisão macro e recall macro. As métricas de classificação são calculadas por lote sobre
o conjunto de classes da execução, com zero para divisões indefinidas, e depois promediadas
entre lotes. Cada ponto da grade tem métricas por política e seed. Os regimes nomeados também
têm trajetórias por lote. Os eventos de retreino registram as amostras da partição usada no ajuste.

## Piloto multiclasse INSECTS em ordem de chegada

O [piloto INSECTS](../configs/campaigns/insects-pilot.yaml) usa os quatro perfis de campanha
como referência para um replay pareado por variante. As 16 políticas usam os mesmos
candidatos XGBoost (`multi:softprob`, `eta=0.3`, 100 rodadas) e a mesma seed 0.
O replay mantém a ordem publicada dos CSVs e inclui o último bloco parcial.

```sh
continual-bench insects-pilot configs/campaigns/insects-pilot.yaml --dry-run
continual-bench insects-pilot configs/campaigns/insects-pilot.yaml --output-dir state/insects-pilot
```

Os CSVs originais podem ser localizados pelo cache de datasets ou pelo diretório `BENCH_DATASETS`.
Após sete blocos iniciais, a política decide a cada 10.000 eventos. Um retreino passa a servir no
bloco seguinte. A janela móvel reúne até 10.000 exemplos com rótulos liberados e usa os 20%
mais recentes para validação de cada candidato. O atraso simulado de rótulos é de três eventos.
Uma de cada 20 linhas é reservada para avaliação, fora do ajuste e das decisões operacionais.
`oracle` e `oracle_staleness` são referências retrospectivas e usam a matriz futura.

Cada dataset gera CSVs e um `metadata.json` com a configuração resolvida e o hash dos dados.

| Arquivo | Conteúdo |
|---|---|
| `candidate_round_metrics.csv` | Log loss, Brier, acurácia, erro, F1 macro e ponderado, precisão e recall macro por rodada em treino e validação |
| `window_metrics.csv` | Métricas preditivas a cada 1.000 eventos, ROC AUC e average precision macro OvR para classes avaliáveis e versão do modelo em serviço |
| `confusion_matrices.csv` | Contagens e percentuais por classe real e por classe predita em cada janela |
| `retention.csv` | Desempenho em amostras fixas por regime e queda de acurácia e F1 macro frente ao melhor valor anterior da política |
| `candidate_training.csv` e `retrain_events.csv` | Corte de rótulos, tamanho das partições, tempo de ajuste e início da implantação |
| `summary.csv` e `price_grid.csv` | Métricas de aprendizagem contínua, custo, retreinos e qualidade por preço |

As séries por janela, confusão e retenção são exportadas para os regimes de preço baixo e alto.
A pontuação por janela é retrospectiva e inclui os rótulos que chegam após o fechamento do bloco.

## Benchmark do CARA com o protocolo dos autores

O benchmark em `scripts/replicate_cara.py` segue o repositório fornecido com o artigo, revisão
`ac2a600a3bbc5729087318087c9def96104c9023`. Os JSONs gerados incluem o campo `reference` com
essa revisão. Os resultados arquivados de `docs/results/` ficaram no histórico Git anterior ao
commit `80f86c2`. Para gerar resultados do código atual, execute os comandos desta seção.

| Código dos autores | Implementação do benchmark |
|---|---|
| `datasets/*.py`, `config/dataset/` | Geradores com seed zero fixa, CSVs originais de Electricity e Airlines, e Covertype binário escalado do LIBSVM. Airlines usa *one-hot* esparso e MaxAbsScaler. |
| `utils.get_online_offline_data_dict`, `qdm.py` | Fases de 25 e 75 lotes com modelos independentes, split de 10% por lote com seed zero, perda 0-1 e obsolescência relativa somada nas queries. RBF com `gamma=20` ou `1/n_features` em Airlines. |
| `algorithms/threshold.py`, `cum_threshold.py`, `markov.py` | Comparação estrita `>`. CARA-T e CARA-CT usam os limites dos autores no *dual annealing*. O benchmark fixa a seed do otimizador à do Random Forest. |
| `algorithms/periodic.py`, `dp.py` | Períodos inteiros, menor período em empate e fase preservada no início online. Oracle por programação dinâmica, com decisão também no último lote. |
| `find_max_retraining_cost.py`, `analyse.py` | Grade de 100 custos sobre o menor limite do Oracle **offline** entre as seeds, elevado ao próximo inteiro. A busca local delimita a fronteira por bisseção, pois a função usada com `fsolve` no original tem um platô. |
| `utils.py`, `plotting.py` | Custo inclui o treino inicial de cada fase. A contagem dos algoritmos CARA exclui esse treino. A acurácia usa a avaliação prequential do repositório, incluindo o recorte do deslocamento no último lote. O SCPE usa referência com sinal, exclui referência zero e preserva resultados iguais a zero. O resumo sobre a grade exclui `κ=0`. |

Informe os arquivos de dados originais quando necessário. Para os gráficos, instale o extra `plots`.

```sh
python scripts/replicate_cara.py covcon-d circle-s electricity --seeds 5 \
  --electricity /path/to/elec.csv --output /path/to/cara.json
```

O CLI aceita `--airlines` para `airlines.csv` e `--covertype` para o arquivo
`covtype.libsvm.binary.scale`, também em `.bz2`. A opção `--kappa-max` define um teto explícito para
comparações na mesma grade. `--drift-backend skmultiflow` usa os detectores do ambiente original, quando
disponíveis. `--drift-backend river` oferece uma comparação com os detectores deste projeto, que têm
implementações diferentes. O experimento de classificação incremental dos apêndices usa outros modelos
e fica fora desse CLI.

Para gerar as comparações entre os resultados locais e os artigos, passe os JSONs de cada
benchmark ao script. Ele gera SCPE e acurácia para o CARA, AUC para o UPF e a comparação
da Tabela 2 quando o JSON de Electricity inclui os pontos de custo baixo e alto.

```sh
python scripts/plot_replication.py /path/to/cara.json /path/to/upf.json --output /path/to/plots
```

Os resultados e as limitações das rodadas da Semana 10 estão nos arquivos
[Electricity e Airlines](evidencias/semana-10/cara-upf/README.md) e
[INSECTS](evidencias/semana-10/insects/README.md). Cada conjunto de arquivos preserva o
protocolo que gerou seus números. A [campanha corretiva](evidencias/benchmark-corrigido/README.md)
tem recorte e identificadores próprios; a execução concluiu 60 runs INSECTS e 24 ensaios UPF.
Os resultados posteriores não reescrevem o histórico.
