# Metodologia dos Benchmarks Prequential

![Diagrama da Metodologia dos Benchmarks Prequential](../diagramas/metodologia-benchmarks-prequential.svg)

> Fonte editável no draw.io: [metodologia-benchmarks-prequential.drawio](../diagramas/metodologia-benchmarks-prequential.drawio) · [Versão PNG](../diagramas/metodologia-benchmarks-prequential.png)

Este documento detalha a metodologia experimental implementada nos benchmarks configurados em [configs/campaigns/prequential](../../configs/campaigns/prequential). Ele consolida o desenho do protocolo temporal, a preparação e geometria dos datasets, os estimadores avaliados, os detectores de *concept drift*, as políticas de retreinamento e atualização, o modelo de custo operacional e as métricas de desempenho e aprendizado contínuo, com suas respectivas referências bibliográficas.

Para detalhes operacionais complementares, consulte também:
- [Visão geral da execução e contratos](01-Visao-Geral-e-Contratos.md)
- [Fontes e protocolos de referência](03-Fontes-e-Protocolos.md)
- [Parâmetros dos seis perfis](../perfis-prequential/README.md)
- [Contrato de artefatos e métricas](06-Artefatos-Tabelas-e-Metricas.md)

---

## 1. Visão Geral e Unidade Experimental

Os benchmarks avaliam o impacto de diferentes **políticas de atualização e retreinamento** sobre modelos de classificação em fluxos de dados (*data streams*) sujeitos a *concept drift* (mudança na distribuição dos dados ou na relação entre atributos e rótulos ao longo do tempo).

A **unidade científica experimental** é definida pela tupla:

$$\text{(dataset + revisão, protocolo, estimador, política, seed)}$$

com `seeds` fixadas em `[42, 43, 44]` em todas as campanhas ([plan.py](../../src/continual_bench/prequential/plan.py)).

- **Comparação entre políticas**: deve ser feita mantendo fixos o dataset, o protocolo, o estimador e a *seed* (comparação pareada).
- **Comparação entre estimadores** (ex.: XGBoost vs. Random Forest nos perfis `*-retraining`, ou famílias MOA/River nos perfis `*-streaming`): caracteriza uma comparação entre sistemas.

As campanhas versionadas dividem-se em **6 perfis principais** e **3 perfis de validação rápida (*smoke*)**:

| Perfil | Arquivo de Configuração | Foco Metodológico |
| :--- | :--- | :--- |
| `airlines-upf` | [airlines-upf.yaml](../../configs/campaigns/prequential/airlines-upf.yaml) | Protocolo UPF (Regol et al., 2025) sobre fluxo binário de voos |
| `electricity-upf` | [electricity-upf.yaml](../../configs/campaigns/prequential/electricity-upf.yaml) | Protocolo UPF sobre fluxo binário de mercado de energia, com análise de sensibilidade de $\alpha$ |
| `insects-abrupt-retraining` | [insects-abrupt-retraining.yaml](../../configs/campaigns/prequential/insects-abrupt-retraining.yaml) | Políticas por lote com `label_delay=3` em fluxo multiclasse com *drifts* abruptos |
| `insects-abrupt-streaming` | [insects-abrupt-streaming.yaml](../../configs/campaigns/prequential/insects-abrupt-streaming.yaml) | Aprendizado incremental (*test-then-train*) adaptado de Souza et al. (2020) |
| `insects-reoccurring-retraining` | [insects-reoccurring-retraining.yaml](../../configs/campaigns/prequential/insects-reoccurring-retraining.yaml) | Políticas por lote com `label_delay=3` em fluxo multiclasse com *drifts* recorrentes |
| `insects-reoccurring-streaming` | [insects-reoccurring-streaming.yaml](../../configs/campaigns/prequential/insects-reoccurring-streaming.yaml) | Aprendizado incremental adaptado de Souza et al. (2020) em regime recorrente |
| `smoke`, `smoke-multiclass`, `smoke-references` | [smoke.yaml](../../configs/campaigns/prequential/smoke.yaml) | *Fixtures* sintéticas (160 eventos, rotação de sinal no evento 80) para testes de regressão |

---

## 2. Datasets, Fontes e Geometria dos Recortes

Todos os conjuntos de dados preservam estritamente a **ordem cronológica original** de publicação (sem embaralhamento). O índice inteiro base zero (`0`-based row index) atua como identificador único e relógio discreto de eventos.

| Dataset | Origem / Revisão | Eventos Totais | Atributos | Classes | Prefixo Inicial | Coorte Factual | Lote (`batch_size`) | Sondas de Retenção |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | ---: | :--- |
| **Airlines** | Scikit-Multiflow CSV (`f1eb9f06...`) / OpenML 1169 | 539.383 | 7 | 2 (`0`, `1`) | `[0, 21.000)` | `[21.000, 45.000)` (8 lotes) | 3.000 | `[45.000, 48.000)` |
| **Electricity** | OpenML 151 (`v1`, ARFF normalizado) | 45.312 | 6 | 2 (`DOWN`, `UP`) | `[0, 14.000)` | `[14.000, 30.000)` (8 lotes) | 2.000 | `[30.000, 33.000)` |
| **INSECTS Abrupt** | USP DS Repository (`abrupt_imbalanced.csv`) | 355.275 | 33 | 6 (`2,3,4,5,11,12`) | `[0, 10.000)` (ret.) / `[0, 1)` (str.) | `[10.000, 352.275)` (35 lotes) / `[1, 352.275)` | 10.000 | `[352.275, 355.275)` |
| **INSECTS Reoccurring** | USP DS Repository (`incremental_abrupt_imbalanced.csv`) | 452.044 | 33 | 6 (`2,3,4,5,11,12`) | `[0, 10.000)` (ret.) / `[0, 1)` (str.) | `[10.000, 447.000)` (44 lotes) / `[1, 447.000)` | 10.000 | `[447.000, 450.000)` |

### Notas Metodológicas sobre os Datasets
1. **Airlines** (Ikonomovska, OpenML 1169): Contém registros de voos (`Airline`, `Flight`, `AirportFrom`, `AirportTo`, `DayOfWeek`, `Time`, `Length`) para prever atraso (`Delay`). Seguindo a Tabela 4 de Regol et al. (2025), utilizam-se 7 lotes iniciais ($7 \times 3.000 = 21.000$) e 8 lotes de avaliação ($8 \times 3.000 = 24.000$), totalizando os primeiros 45.000 eventos (8,3% do arquivo), mais 3.000 eventos reservados para sondas de retenção.
2. **Electricity** (Harries, 1999; OpenML 151): Contém medições de meia hora do mercado elétrico australiano (`period`, `nswprice`, `nswdemand`, `vicprice`, `vicdemand`, `transfer`, excluindo `date` e `day`) para prever subida/descida de preço. Segue a mesma geometria de 7 lotes iniciais ($14.000$) e 8 lotes de avaliação ($16.000$), cobrindo 66,2% da série até o evento 30.000.
3. **INSECTS** (Souza et al., 2020): Dados reais de sensores ópticos capturando batimentos de asas de mosquitos de diferentes espécies e sexos em laboratório sob variações controladas de temperatura.
   - **Abrupt Imbalanced**: Possui 5 *changepoints* abruptos anotados (Tabela 2 de Souza et al., 2020) nos índices `83.859`, `128.651`, `182.320`, `242.883` e `268.380`.
   - **Incremental-Abrupt-Reoccurring Imbalanced**: Possui 2 *changepoints* abruptos entre regimes recorrentes nos índices `150.683` e `301.365`. As últimas 2.044 linhas ficam fora do protocolo para garantir suporte das 6 classes nas três sondas finais `[447.000, 450.000)`.
   - Os *changepoints* anotados são usados **exclusivamente para diagnóstico pós-execução** no relatório (com tolerância de 1.000 eventos), nunca sendo expostos às políticas causais.

---

## 3. Protocolo Temporal, Relógio Prequential e Causalidade

O motor de execução ([engine.py](../../src/continual_bench/prequential/engine.py)) implementa uma avaliação **estritamente causal** (*prequential* / *test-then-train* generalizado para lotes e atraso de rótulos).

### 3.1 Relógio de Eventos e Atraso de Rótulos (`label_delay`)
Para cada evento de índice $i$:
1. **Predição**: O modelo ativo vigente emite probabilidades e predição $\hat{y}_i$ antes de observar o rótulo verdadeiro $y_i$.
2. **Liberação de rótulos**: Um rótulo de índice $j$ torna-se disponível no instante simulado $j + \text{label\_delay}$.
   - Nos perfis UPF e `*-streaming`: `label_delay = 0` (o rótulo é liberado imediatamente após a predição do evento $i$).
   - Nos perfis `insects-*-retraining`: `label_delay = 3` (simula atraso realista de rotulagem; o rótulo de $j$ só é liberado após o evento $j + 3$).
3. **Pontuação e Monitoramento**: Assim que um rótulo pendente é liberado, o executor contabiliza seu erro 0–1 contra a predição previamente registrada e alimenta os detectores de drift (ADWIN e DDM).
4. **Elegibilidade de Treino (`train_fraction`)**:
   - Nos perfis por lote (`train_fraction = 0.8`), apenas os **80% iniciais** de cada lote (e cujos rótulos já foram liberados até o *cutoff* de fechamento) são elegíveis para treinar ou retreinar modelos. Os 20% finais funcionam como sufixo de avaliação interna (`paper_test_suffix` nos perfis UPF) e alimentam os detectores, mas não entram no conjunto de treino daquele lote.
   - Nos perfis de streaming (`train_fraction = 1.0`), 100% dos eventos liberados podem atualizar o modelo incremental.

### 3.2 Fronteiras de Lote e Ativação no Próximo Lote (*Next-Batch Activation*)
Nos protocolos em lote (`decision_clock = batch`), o estado servido permanece congelado durante todo o lote $t$. Qualquer decisão de promoção (refit, fine-tuning ou política de referência) tomada no fechamento do lote $t$ **só entra em vigor no evento seguinte** (início do lote $t + 1$). Isso impede vazamento de informação intra-lote e garante que toda decisão dependa apenas de dados e rótulos estritamente passados.

### 3.3 Os Três Modos de Avaliação
1. **Avaliação Factual**: Mede o desempenho real do sistema ao longo da coorte factual, registrando as predições emitidas pelo modelo vigente no momento de cada evento.
2. **Avaliação de Replay**: Cada *snapshot* de modelo congelado (inicial ou promovido no fechamento de um lote $t$, além dos candidatos gerados pelas políticas de referência) é avaliado retrospectivamente em todos os lotes $t' > t$ para construir a matriz de desempenho futuro usada pelo Oracle e diagnósticos.
3. **Avaliação de Retenção (Sondas Reservadas)**: Todos os 6 perfis principais reservam **3 coortes cronológicas fixas de 1.000 eventos** após o fim da coorte factual. Nenhum modelo, calibrador ou detector tem acesso a esses dados durante a execução; apenas os *snapshots* congelados nos *checkpoints* predefinidos são pontuados nessas sondas para calcular métricas de aprendizado contínuo.

---

## 4. Estimadores (Modelos Base)

A implementação dos adaptadores reside em [learners.py](../../src/continual_bench/prequential/learners.py).

### 4.1 Estimadores em Lote (`airlines-upf`, `electricity-upf`, `insects-*-retraining`)
- **XGBoost** (Chen & Guestrin, 2016):
  - Hiperparâmetros fixos: `eta=0.3`, `max_depth=6`, `min_child_weight=1`, `subsample=1.0`, `colsample_bytree=1.0`.
  - Função objetivo: `binary:logistic` (binário) ou `multi:softprob` (6 classes).
  - Treino inicial e *refit*: `100` rodadas de *boosting* (`fit_rounds`).
  - *Fine-tuning* (continuação de estado): carrega o *booster* ativo via `xgb_model` e adiciona `10` rodadas (`continuation_rounds`).
- **Random Forest** (`rf`, Breiman, 2001 — apenas nos perfis `insects-*-retraining`):
  - `n_estimators=100`, `max_features="sqrt"`, `min_samples_leaf=1`. Não suporta *fine-tuning* incremental.

### 4.2 Estimadores Incrementais (`insects-*-streaming`, via River)
Adaptados das especificações do MOA descritas na Seção 7.1 de Souza et al. (2020) para a biblioteca River:
- **`no_change`** (Baseline): Prediz o rótulo mais recentemente liberado.
- **`majority`** (Baseline): Prediz a classe majoritária em uma janela deslizante dos últimos `1.000` rótulos liberados.
- **`naive_bayes`**: `GaussianNB` incremental para atributos contínuos.
- **`hoeffding`** (VFDT — Domingos & Hulten, 2000): `HoeffdingTreeClassifier` com folhas Naive Bayes (`leaf_prediction="nb"`, `nb_threshold=0`), `grace_period=200`, `split_criterion="info_gain"`, `delta=1e-7`, `tau=0.05`.
- **`leveraging_bagging`** (Bifet et al., 2010): *Ensemble* de `10` árvores Hoeffding com fator de reamostragem Poisson `w=6.0` e detector interno ADWIN (`adwin_delta=0.002`).
- **`arf`** (Adaptive Random Forest — Gomes et al., 2017): *Ensemble* de `100` árvores, `max_features=20` (~60% dos 33 atributos), `lambda_value=6`, `grace_period=50`, `delta=0.01`, `tau=0.05`, folhas `nba` (`Adaptive`), e detectores ADWIN internos (padrões MOA: `0.001` para *drift* e `0.01` para *warning*).

---

## 5. Algoritmos de Detecção de Drift

Independentemente da política executada, **todas as trajetórias** executam simultaneamente dois detectores externos da biblioteca River — **ADWIN** e **DDM** — alimentados pelo erro binário $e_i = \mathbb{I}(\hat{y}_i \neq y_i)$ no momento em que o rótulo $y_i$ é liberado. Na configuração padrão (`reset_on_promotion=true`), ambos os detectores são reiniciados sempre que uma promoção de modelo ocorre.

- **ADWIN (*Adaptive Windowing*)** (Bifet & Gavaldà, 2007):
  Mantém uma janela de tamanho variável com os erros recentes, comprimida em *buckets* exponenciais, e testa se existem duas subjanelas cujas médias diferem acima de um limiar derivado da desigualdade de Hoeffding controlado por $\delta$.
  - **Parâmetros fixados**: `delta=0.002`, `clock=32` (verifica cortes a cada 32 observações), `max_buckets=5`, `min_window_length=5`, `grace_period=10`.
- **DDM (*Drift Detection Method*)** (Gama et al., 2004):
  Modela a taxa de erro do classificador como uma variável binomial com probabilidade $p_t$ e desvio padrão $s_t = \sqrt{p_t(1-p_t)/t}$, rastreando os valores mínimos históricos $(p_{\min}, s_{\min})$. Sinaliza *warning* quando $p_t + s_t \ge p_{\min} + \text{warning\_threshold} \cdot s_{\min}$ e *drift* quando $p_t + s_t \ge p_{\min} + \text{drift\_threshold} \cdot s_{\min}$.
  - **Parâmetros fixados**: `warm_start=30`, `warning_threshold=2.0`, `drift_threshold=3.0`. Apenas o sinal de *drift* aciona políticas reativas (`ddm_refit`, `ddm_finetune`), embora os *warnings* fiquem registrados na tabela de alarmes.

---

## 6. Políticas de Atualização e Referências

As políticas determinam **quando** e **com quais dados** o modelo ativo é atualizado ([plan.py](../../src/continual_bench/prequential/plan.py), [rules.py](../../src/continual_bench/retraining/rules.py), [references.py](../../src/continual_bench/prequential/references.py)).

### 6.1 Políticas Baselines, Periódicas e Reativas
- **`frozen`**: Mantém o modelo inicial intacto durante toda a coorte factual.
- **`online`**: Disponível apenas para estimadores com `learn_one`; atualiza o modelo a cada rótulo liberado elegível.
- **`periodic_refit_recent`** / **`periodic_refit_history`**: Retreina do zero a cada `period=2` lotes (a partir de `first_batch=0`) usando apenas o último lote (`window_batches=1`) ou todo o histórico elegível acumulado até o *cutoff*.
- **`periodic_finetune_recent`** / **`periodic_finetune_history`**: Equivalentes periódicos que realizam *fine-tuning* (+10 rodadas no XGBoost ativo) em vez de retreinar do zero.
- **`adwin_refit`** / **`ddm_refit`**: Disparam *refit* do zero com todo o histórico elegível no fechamento do lote em que o respectivo detector emitiu alarme de *drift*.
- **`adwin_finetune`** / **`ddm_finetune`**: Disparam *fine-tuning* no XGBoost usando apenas a janela recente (`window_batches=1`) quando o respectivo detector sinaliza *drift*.

### 6.2 CARA (*Cost-Aware Retraining Algorithm*) — Mahadevan & Mathioudakis (2024)
O framework CARA equilibra o custo computacional/financeiro de retreinar ($\kappa$) contra o custo de obsolescência (*staleness*) do modelo ativo.

- **Estimativa de *Staleness***: Calculada de forma não paramétrica via perda ponderada por kernel RBF (`similarity_weighted_loss`) entre uma amostra de *queries* do lote atual (`n_queries=100`) e exemplos rotulados liberados (`n_points=512`), com $\gamma$ calibrado pela variância do aquecimento (ou fixado em `gamma=20.0` em `electricity-upf`). O modo padrão é `staleness="absolute"`.
- **Calibração Offline**: Nos perfis UPF (`calibration_batches=7`), o algoritmo reproduz o Algoritmo 1 de Mahadevan & Mathioudakis (2024) sobre os blocos do prefixo inicial para otimizar o limiar que minimiza o custo total para o preço operacional $\alpha \cdot \text{kappa\_scale}$. Nos perfis `insects-*-retraining` (`calibration_batches=1`), como não há blocos suficientes para calibração offline, utilizam-se parâmetros fixos (`tau=0.01`, `tau_cum=0.03`, `period=2`).
- **Variantes**:
  - **`cara` (CARA-T)**: Retreina quando a *staleness* do modelo ativo no lote atual atinge ou supera o limiar $\tau$.
  - **`cara_cumulative` (CARA-CT)**: Acumula a *staleness* ao longo dos lotes e retreina quando a soma acumulada atinge $\tau_{\text{cum}}$ (zerando o acumulador após o retreino).
  - **`cara_periodic` (CARA-P)**: Seleciona offline uma periodicidade ótima $(\phi, \text{offset})$ que minimiza o custo total.

### 6.3 UPF (*Uncertainty-Performance Forecaster*) — Regol et al. (2025)
O UPF formula a decisão de retreinamento como um problema de decisão sequencial sob incerteza:

1. **Modelo de Previsão de Erro**: A cada fechamento de lote $t$, o UPF ajusta um regressor linear regularizado (`ElasticNetCV`) usando apenas as observações causais já liberadas (em uma janela de até `history_batches=16` lotes). As *features* de entrada são $[i, j, j - i, z_{\text{shift}}(j)]$, onde $i$ é o lote de treino do candidato, $j$ é o lote servido, $j - i$ é a idade do modelo e $z_{\text{shift}}(j) = \|\mu_j - \mu_{j-1}\|_1$ mede o deslocamento médio das *features* do lote $j$.
2. **Modelagem Probabilística e Monte Carlo**: Para cada par futuro $(u, k)$ ao longo de um horizonte de previsão (`forecast_batches=8`, limitado ao restante da coorte), o erro previsto é modelado como uma distribuição $\text{Beta}(a, b)$ parametrizada pela média predita pelo regressor e pelo desvio padrão residual empírico. São geradas `samples=100` trajetórias Monte Carlo.
3. **Regra de Decisão Aversa ao Risco**: Por programação dinâmica retroativa sobre as amostras, compara-se o **quantil $\delta = 0.95$** do custo acumulado caso se retreine agora versus o quantil $\delta = 0.95$ caso se mantenha o modelo atual. O retreinamento só é disparado se o quantil de custo de retreinar for estritamente menor que o de manter.

### 6.4 Oracle (Limite Inferior Retrospectivo)
O **`oracle`** não é uma política causal: ele recebe a matriz completa de erros futuros de todos os candidatos (`OracleMatrix` em [cost.py](../../src/continual_bench/prequential/cost.py)) e calcula, via programação dinâmica para um preço $\alpha$, a sequência exata de retreinamentos que minimiza o custo global. Serve exclusivamente como **referência de limite inferior teórico**.

---

## 7. Modelo de Custo e Métricas de Avaliação

### 7.1 Função de Custo Adimensional e Grade de $\alpha$
Seguindo Regol et al. (2025), o custo operacional de uma trajetória é expresso em unidades relativas ao custo de um lote inteiramente classificado errado:

$$C_\alpha = \alpha \cdot R + \sum_{t=0}^{B-1} \frac{\text{errors}_t}{\text{support}_t}$$

onde $R$ é o número de retreinamentos completos (*full retrains*), $B$ é o número de lotes factuais (com lotes parciais recebendo o mesmo peso unitário) e $\alpha = \frac{c}{e \cdot N}$ representa o custo relativo de um retreino.

- **Preços operacionais**: Os perfis definem `operational_alpha = 0.3` (e sensibilidades `0.1` e `0.9` em `electricity-upf`, alinhadas à Tabela 2 de Regol et al., 2025).
- **Eixo retrospectivo e AUC de Custo (`cost_auc_raw`)**: Para cada *seed*, calcula-se $\alpha_{\max}$ como o menor preço não negativo em que o Oracle escolhe zero retreinamentos. O maior $\alpha_{\max}$ entre as *seeds* define uma grade linear comum de 10 pontos em $[0, \alpha_{\max}]$. A área sob a curva de custo (`cost_auc_raw`) é integrada pela regra trapezoidal nessa grade.
- **Sensibilidades adicionais**: O executor também reporta o custo ponderado por eventos ($B \cdot \frac{\text{erros\_totais}}{\text{eventos\_totais}} + \alpha \cdot R$) e o custo com peso explícito de *fine-tuning* (`fine_tune_weight`) quando configurado.

### 7.2 Métricas de Classificação e Probabilísticas
Calculadas tanto globalmente na coorte factual quanto por lote/janela de relatório ([metrics.py](../../src/continual_bench/prequential/metrics.py)):
- **Acurácia** e **Balanced Accuracy** (média da revocação das classes presentes).
- **Macro-F1**: reportado tanto na forma global (calculado sobre a matriz de confusão acumulada da coorte) quanto como média dos Macro-F1 por lote.
- **Log Loss**: entropia cruzada com piso de probabilidade $10^{-15}$.
- **Brier Score**: soma dos erros quadráticos médios sobre as $K$ classes.
- **AP (*Average Precision*)** e **ROC-AUC**: calculados no esquema *one-vs-rest* sobre classes com suporte positivo e negativo válido.

### 7.3 Métricas de Aprendizado Contínuo (Sondas de Retenção)
Avaliando os *snapshots* congelados em 3 *checkpoints* predefinidos $k \in \{0, 1, 2\}$ sobre as 3 sondas reservadas $j \in \{0, 1, 2\}$, constrói-se a matriz de acurácia $R[k, j]$ ([continual.py](../../src/continual_bench/prequential/continual.py)):

- **Average Accuracy ($\text{AA}_k$)**: $\frac{1}{k+1} \sum_{j=0}^{k} R[k, j]$ (maior é melhor).
- **Average Incremental Accuracy ($\text{AIA}_k$)**: $\frac{1}{k+1} \sum_{i=0}^{k} \text{AA}_i$ (maior é melhor).
- **Forgetting Measure ($\text{FM}_k$)**: $\frac{1}{k} \sum_{j=0}^{k-1} \left( \max_{j \le i < k} R[i, j] - R[k, j] \right)$ (menor é melhor; mede queda em relação ao pico anterior).
- **Backward Transfer ($\text{BWT}_k$)**: $\frac{1}{k} \sum_{j=0}^{k-1} (R[k, j] - R[j, j])$ (maior é melhor; positivo indica ganho retroativo).
- **Forward Transfer ($\text{FWT}_k$)**: $\frac{1}{k} \sum_{j=1}^{k} (R[j-1, j] - \text{initial}[j])$ (maior é melhor; compara contra *baseline* inicial uniforme).
- **Intransigence Measure ($\text{IM}_k$)**: $\text{joint}[k] - R[k, k]$ (menor é melhor; compara contra o estimador treinado em conjunto com todo o histórico elegível até o *checkpoint* $k$).

---

## 8. Referências Bibliográficas

### Políticas de Retreinamento e Protocolos de Benchmark
1. **UPF & Protocolo Airlines/Electricity**: Regol, F., Schwinn, L., Sprague, K., Coates, M., & Markovich, T. L. (2025). *When to retrain a machine learning model*. Proceedings of the 42nd International Conference on Machine Learning (PMLR v267) / arXiv:2505.14903. [PMLR](https://proceedings.mlr.press/v267/regol25a.html) · [arXiv](https://arxiv.org/html/2505.14903v1)
2. **CARA (CARA-T, CARA-CT, CARA-P)**: Mahadevan, A., & Mathioudakis, M. (2024). *Cost-Effective Retraining of Machine Learning Models*. Knowledge-Based Systems (2024). [PDF dos autores](https://ananthmahadevan.com/publication/cost-aware-retraining/cost-aware-retraining.pdf)
3. **INSECTS & Benchmark de Stream Learning**: Souza, V. M. A., dos Reis, D. M., Maletzke, A. G., & Batista, G. E. A. P. A. (2020). *Challenges in Benchmarking Stream Learning Algorithms with Real-world Data*. Data Mining and Knowledge Discovery / arXiv:2005.00113. [arXiv](https://arxiv.org/html/2005.00113) · [USP DS Repository](https://sites.google.com/view/uspdsrepository)

### Datasets Adicionais
4. **Electricity (Elec2)**: Harries, M. (1999). *SPLICE-2 Comparative Evaluation: Electricity Pricing*. Technical Report UNSW-CSE-TR-9905, University of New South Wales. [OpenML 151](https://www.openml.org/api/v1/json/data/151)
5. **Airlines Delay**: Ikonomovska, E. (2009/2011). *Airlines Dataset* (derivado de dados RITA/BTS). [OpenML 1169](https://www.openml.org/api/v1/json/data/1169) · [Scikit-Multiflow](https://github.com/scikit-multiflow/streaming-datasets/blob/f1eb9f068c3450233721c3beac6fb0e880e9e7d7/README.md)

### Algoritmos de Detecção de Concept Drift
6. **ADWIN**: Bifet, A., & Gavaldà, R. (2007). *Learning from Time-Changing Data with Adaptive Windowing*. Proceedings of the 2007 SIAM International Conference on Data Mining (SDM), pp. 443–448.
7. **DDM**: Gama, J., Medas, P., Castillo, G., & Rodrigues, P. (2004). *Learning with Drift Detection*. Advances in Artificial Intelligence – SBIA 2004, Lecture Notes in Computer Science, vol. 3171, pp. 286–295.

### Estimadores Base (Lote e Streaming)
8. **XGBoost**: Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD), pp. 785–794.
9. **Random Forest**: Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
10. **Hoeffding Tree (VFDT)**: Domingos, P., & Hulten, G. (2000). *Mining High-Speed Data Streams*. Proceedings of the 6th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD), pp. 71–80.
11. **Leveraging Bagging**: Bifet, A., Holmes, G., & Pfahringer, B. (2010). *Leveraging Bagging for Evolving Data Streams*. Machine Learning and Knowledge Discovery in Databases (ECML PKDD 2010), LNCS 6321, pp. 135–150.
12. **Adaptive Random Forest (ARF)**: Gomes, H. M., Bifet, A., Read, J., Barddal, J. P., Enembreck, F., Pfharinger, B., Holmes, G., & Abdessalem, T. (2017). *Adaptive random forests for evolving data stream classification*. Machine Learning, 106(9–10), 1469–1495.

### Métricas de Aprendizado Contínuo
13. **GEM (AA, BWT, FWT)**: Lopez-Paz, D., & Ranzato, M. (2017). *Gradient Episodic Memory for Continual Learning*. Advances in Neural Information Processing Systems (NeurIPS 30), pp. 6467–6476.
14. **Esquecimento e Intransigência (FM, IM, AIA)**: Chaudhry, A., Dokania, P. K., Ajanthan, T., & Torr, P. H. S. (2018). *Riemannian Walk for Incremental Learning: Understanding Forgetting and Intransigence*. Proceedings of the European Conference on Computer Vision (ECCV), pp. 532–547.
