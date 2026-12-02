# Parâmetros comuns dos perfis prequential

| Perfil | Configuração |
| --- | --- |
| [Airlines UPF](airlines-upf.md) | [airlines-upf.yaml](../../configs/campaigns/prequential/airlines-upf.yaml) |
| [Electricity UPF](electricity-upf.md) | [electricity-upf.yaml](../../configs/campaigns/prequential/electricity-upf.yaml) |
| [INSECTS Abrupt Retraining](insects-abrupt-retraining.md) | [insects-abrupt-retraining.yaml](../../configs/campaigns/prequential/insects-abrupt-retraining.yaml) |
| [INSECTS Abrupt Streaming](insects-abrupt-streaming.md) | [insects-abrupt-streaming.yaml](../../configs/campaigns/prequential/insects-abrupt-streaming.yaml) |
| [INSECTS Reoccurring Retraining](insects-reoccurring-retraining.md) | [insects-reoccurring-retraining.yaml](../../configs/campaigns/prequential/insects-reoccurring-retraining.yaml) |
| [INSECTS Reoccurring Streaming](insects-reoccurring-streaming.md) | [insects-reoccurring-streaming.yaml](../../configs/campaigns/prequential/insects-reoccurring-streaming.yaml) |

Os valores abaixo vêm dos YAMLs e do executor. Onde o repositório registra apenas o valor, a coluna de justificativa descreve seu papel experimental. Isso permite distinguir uma escolha fixa de um resultado medido de tuning. Os campos de identidade, hashes, licença, transformação e classes estão no [contrato de fontes](../protocolo-prequential/03-Fontes-e-Protocolos.md).

## Recursos, seeds e publicação

| Parâmetro | Valor | Motivo e efeito |
| --- | --- | --- |
| `resources.vcpus`, `resources.memory_mib` | `1`, `2048` | Perfil comum do AWS Batch no Fargate. Mantém o orçamento de CPU e RAM comparável entre trajetórias. O adaptador usa uma thread no XGBoost e um job na Random Forest. |
| `resources.inference_rows` | `8192` | Tamanho do bloco interno de inferência vetorizada. Limita a quantidade de linhas processadas numa chamada. O relógio e os lotes científicos seguem o protocolo de cada perfil. |
| `seeds` | `[42, 43, 44]` | Mesmas três seeds para comparar políticas de forma pareada. O plano valida a lista e a ordem. Estimadores determinísticos podem produzir trajetórias idênticas. |
| `use_mlflow` | `false` | Desabilita o espelho opcional no MLflow. A execução AWS publica os artefatos canônicos no S3. |

## Detectores externos

Todos os perfis fixam os mesmos defaults do planejador, iguais aos defaults dos detectores River usados pelo executor. ADWIN observa mudanças na média do erro binário. DDM monitora a taxa de erro e sua incerteza em relação ao menor nível histórico. Ambos recebem o erro da predição factual quando chega o rótulo. Fixar os parâmetros dá a todos os braços o mesmo critério de monitoramento.

| Parâmetro | Valor | Motivo e efeito |
| --- | --- | --- |
| `adwin.delta` | `0.002` | Nível usado no teste de mudança. Reduzir o valor exige evidência mais forte para sinalizar drift. |
| `adwin.clock` | `32` | Verifica cortes a cada 32 atualizações do detector. A verificação periódica reduz o trabalho em relação a testar a cada rótulo e pode adiar a sinalização. |
| `adwin.max_buckets` | `5` | Limita os buckets por tamanho na representação comprimida da janela. Controla a granularidade do histórico. |
| `adwin.min_window_length` | `5` | Exige tamanho mínimo para as subjanelas usadas no teste. Evita comparar os menores recortes. |
| `adwin.grace_period` | `10` | Define o aquecimento antes dos testes de mudança. |
| `ddm.warm_start` | `30` | Define quantas observações aquecem a estimativa de erro antes dos alertas. |
| `ddm.warning_threshold`, `ddm.drift_threshold` | `2.0`, `3.0` | Multiplicadores do desvio estimado. O aviso usa o nível mais sensível e a decisão usa somente o sinal de drift como gatilho. |

O padrão efetivo `reset_on_promotion=true` reinicia os dois detectores externos em uma promoção por lote. Nos perfis de streaming, ADWIN e DDM externos registram alarmes e as políticas `frozen` e `online` seguem seus respectivos regimes de atualização. Os ADWIN internos dos ensembles River pertencem ao estimador. [Defaults e compatibilidade do planejador](../../src/continual_bench/prequential/plan.py) · [Relógio e decisões do executor](../../src/continual_bench/prequential/engine.py)

## XGBoost e Random Forest por lote

| Parâmetro | Valor | Motivo e efeito |
| --- | --- | --- |
| XGBoost `eta` | `0.3` | Taxa de aprendizado por rodada, herdada do benchmark anterior. Fixa quanto cada rodada nova contribui para o booster. |
| XGBoost `max_depth` | `6` | Limita a profundidade das árvores e a complexidade de cada rodada. Valor fixo local comum aos quatro perfis que usam XGBoost. |
| XGBoost `min_child_weight` | `1` | Peso mínimo de segunda ordem (Hessiana) em um nó filho. Dá um piso de evidência aos splits, sobretudo quando o lote elegível é pequeno. |
| XGBoost `subsample`, `colsample_bytree` | `1.0`, `1.0` | Usa todas as linhas elegíveis por rodada e todas as colunas candidatas por árvore. Essas duas opções retiram a subamostragem da comparação de políticas. |
| XGBoost `fit_rounds`, `continuation_rounds` | `100`, `10` | Orçamentos herdados para ajuste do zero e continuação. O fine-tuning acrescenta um décimo do número de rodadas de um ajuste completo ao booster existente. |
| RF `n_estimators` | `100` | Fixa o tamanho da floresta por lote para comparar políticas sob uma mesma capacidade nominal. |
| RF `max_features` | `sqrt` | Sorteia aproximadamente a raiz quadrada das features por split. No INSECTS, a regra nominal dá cinco atributos entre os 33. Favorece diversidade entre árvores. |
| RF `min_samples_leaf` | `1` | Permite folhas com uma única amostra. É um piso permissivo, equivalente ao default da biblioteca. |

O adaptador escolhe `binary:logistic` para duas classes e `multi:softprob` para as seis classes INSECTS. Fine-tuning fica disponível para XGBoost. O braço `online` declarado nos YAMLs por lote é descartado para XGBoost e RF porque o executor exige `learn_one`. [Adaptador de modelos](../../src/continual_bench/prequential/learners.py) · [Parâmetros XGBoost 3.2](https://xgboost.readthedocs.io/en/release_3.2.0/parameter.html) · [Parâmetros Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)

## Políticas por lote e preço do retreinamento

| Parâmetro | Valor | Motivo e efeito |
| --- | --- | --- |
| `policy_settings.period`, `first_batch` | `2`, `0` | Dá aos baselines periódicos uma oportunidade a cada dois lotes a partir do primeiro fechamento, quando ainda resta avaliação. |
| `policy_settings.window_batches` | `1` | Usa um lote nas atualizações recentes, criando um comparador para os braços com prefixo inicial e histórico elegível. As políticas de detector usam o gatilho do próprio detector. |
| `cost.mode`, `cost.operational_alpha` | `retrospective`, `0.3` | Calcula uma grade a partir do menor preço em que o Oracle pode optar por zero promoções. O preço operacional `0.3` é um ponto fixo local, em unidades do objetivo científico, para comparar políticas também a um preço predefinido. |
| `references.history_batches` | `16` | Limita o histórico factual recente disponível para a previsão do UPF. Cobre todos os oito lotes factuais de Airlines e Electricity e limita o histórico factual nos fluxos mais longos do INSECTS. As observações válidas de calibração podem ser mantidas à parte. |
| `references.n_points`, `n_queries` | `512`, `100` | Limitam os exemplos rotulados e as consultas usados pelo CARA ao calcular o erro ponderado pelo kernel. Usam o lote elegível completo quando ele cabe no respectivo limite. |
| `references.staleness` | `absolute` | Usa o erro atual ponderado por similaridade como sinal de CARA. A opção relativa subtrairia o erro ponderado na amostra de treino do estado ativo. |
| `references.kappa_scale` | `1.0` | Mantém a conversão direta `κ = α` para calibrar CARA quando o gatilho é aprendido. Gatilhos fixos preservam suas regras em toda a grade. |
| `references.upf.delta` | `0.95` | Quantil de custo de Regol et al. O UPF compara os custos simulados de manter e retreinar na cauda superior da distribuição. |
| `references.upf.samples` | `100` | Orçamento local de 100 simulações Monte Carlo por decisão, com seed da execução e índice do lote. |
| `references.upf.forecast_batches` | `8` | Limita o planejamento às próximas oito janelas e ao número de lotes futuros realmente disponíveis. |

A grade comum tem dez preços lineares quando seu limite é positivo. O Oracle usa a superfície futura de erros para definir a agenda retrospectiva. UPF e CARA recebem o preço do braço e os dados disponíveis até a decisão. O preço principal incide sobre promoções de retreino completo. Ajustes iniciais, fine-tuning, candidatos e atualizações por evento recebem contabilidade própria. [Contrato de comparação e custos](../protocolo-prequential/01-Visao-Geral-e-Contratos.md#métricas-científicas) · [Código das referências](../../src/continual_bench/prequential/references.py) · [Regol et al.](https://proceedings.mlr.press/v267/regol25a.html) · [Mahadevan e Mathioudakis](https://ananthmahadevan.com/publication/cost-aware-retraining/cost-aware-retraining.pdf)

## Protocolo por lote do INSECTS

Os perfis de retreinamento usam `initial_size=10000` e `batch_size=10000` como escolhas locais do piloto. A geometria usa um bloco inicial e uma fronteira de decisão a cada bloco factual. O atraso simulado de `label_delay=3` restringe os rótulos disponíveis no fechamento. Com `train_fraction=0.8`, até 8.000 exemplos do início de um lote completo entram no treino do lote quando seus rótulos estão disponíveis. O lote inteiro integra a avaliação factual. `report_window=1000` dá uma série de qualidade mais detalhada, com o passo efetivo de 1.000 eventos pelo default `report_stride=report_window`. O perfil opera com o relógio efetivo `batch`.

| Parâmetro | Valor | Motivo e efeito |
| --- | --- | --- |
| `references.calibration_batches` | `1` | Espelha o único bloco inicial. Uma matriz de desempenho que exige dois ou mais blocos fica sem pares de calibração. O UPF passa a formar evidência com lotes observados e rótulos liberados. |
| `references.cara.tau` | `0.01` | Limiar local para a staleness instantânea. Uma observação finita que atinge esse valor habilita o gatilho. |
| `references.cara_cumulative.tau_cum` | `0.03` | Limiar local para acumular staleness. Define um braço sensível à persistência de sinais menores, com reinício do acumulado após o gatilho. |
| `references.cara_periodic.period` | `2` | Dá ao CARA-P uma agenda fixa. Com offset efetivo zero e a condição `t > offset`, a primeira oportunidade é o lote 2 em base zero, quando há lote futuro. |
| `kernel_gamma` | Default do executor | Calculado do prefixo como `1 / (n_features × variância)`, após preencher faltantes pela média do prefixo. Para variância de até `1e-12`, usa 1 como fator de variância. Adapta a escala do RBF ao tamanho e à dispersão dos dados iniciais. |

Os três gatilhos CARA são escolhas fixas para viabilizar sua avaliação com um único bloco inicial. O repositório registra os valores e suas regras. A frequência de promoções e a qualidade resultante são resultados a medir. [Protocolo e regras CARA](../../src/continual_bench/retraining/rules.py)

## Estimadores de streaming do INSECTS

Os dois perfis usam River `0.26.1`. Souza et al. descrevem as famílias, a janela de maioria, as folhas Naive Bayes na VFDT e as dez árvores de Leveraging Bagging. A implementação adapta esses estimadores de MOA para River. Os valores de árvore e ensemble combinam as opções locais documentadas nos YAMLs com os defaults de referência do MOA e da biblioteca instalada.

| Modelo e parâmetro | Valor | Motivo e efeito |
| --- | --- | --- |
| `no_change.params` | `{}` | Prediz o último rótulo liberado. Mede quanto a sucessão imediata de rótulos já explica. |
| `majority.window_size` | `1000` | Prediz a moda dos últimos mil rótulos elegíveis. Reaproveita a escala de memória da baseline publicada. |
| `naive_bayes.params` | `{}` | Usa GaussianNB incremental com defaults River, adequado aos 33 atributos numéricos contínuos do perfil. |
| `hoeffding.grace_period`, `split_criterion` | `200`, `info_gain` | A VFDT acumula peso de observações entre tentativas de dividir a folha. O ganho de informação classifica os candidatos a split. |
| `hoeffding.delta`, `tau` | `1e-7`, `0.05` | Define a confiança do teste de Hoeffding e o limiar que permite decidir em empates aproximados entre candidatos. |
| `hoeffding.leaf_prediction`, `nb_threshold` | `nb`, `0` | Configura Naive Bayes nas folhas como no desenho de referência. Zero elimina um aquecimento mínimo adicional para habilitar NB. |
| `leveraging_bagging.n_models`, `tree` | `10`, mesma VFDT | Mantém a quantidade publicada e replica a configuração da árvore individual por meio da âncora YAML. |
| `leveraging_bagging.w`, `bagging_method` | `6.0`, `bag` | Usa o modo padrão de leveraging bagging, no qual o peso de reamostragem de cada evento segue Poisson com média 6. |
| `leveraging_bagging.adwin_delta` | `0.002` | Configura a sensibilidade dos ADWIN internos usados para acompanhar o erro das árvores. |
| `arf.n_models`, `max_features` | `100`, `20` | Ensaio com o tamanho de floresta de referência do MOA. Usa 20 atributos por split, arredondamento de 60% dos 33 atributos. |
| `arf.lambda_value` | `6` | Média de Poisson dos pesos de reamostragem online da floresta. |
| `arf.grace_period`, `delta`, `tau` | `50`, `0.01`, `0.05` | Fixa a cadência de tentativa de split, o parâmetro de confiança de Hoeffding e o desempate. Nesta configuração, `delta` pertence ao split da árvore. |
| `arf.leaf_prediction`, `nb_threshold` | `nba`, `0` | Usa Naive Bayes adaptativo, com escolha da folha entre maioria e NB a partir do desempenho observado. Zero dispensa aquecimento adicional para habilitar a alternativa NB. |

O ARF usa os defaults River de ADWIN interno com delta `0.001` para drift e `0.01` para aviso. Esses monitores são independentes dos dois detectores externos do benchmark. [Souza et al., §7.1](https://arxiv.org/html/2005.00113#S7.SS1) · [MOA de referência](https://github.com/Waikato/moa/tree/b99a9b38215ff4752a1f65127b117b2b7c34968a) · [Adaptador River](../../src/continual_bench/prequential/learners.py)

## Sondas e comparadores de aprendizado contínuo

Os seis perfis reservam três intervalos disjuntos de 1.000 eventos depois do fim factual, com limites de base zero e extremo final exclusivo. As sondas permanecem fora do treino, da calibração de políticas, dos detectores e da avaliação factual. Elas são reutilizadas pelas versões do modelo e permitem acompanhar retenção e esquecimento sobre o mesmo conjunto de exemplos. Cada página descreve os lotes associados às sondas em `continual_task_probes`.

| Parâmetro | Valor | Motivo e efeito |
| --- | --- | --- |
| `continual_initial_baseline` | `uniform_canonical_argmax` | Dá ao FWT uma referência sem treino. As probabilidades uniformes empatam e o argmax escolhe a primeira classe canônica. |
| `continual_joint_baseline` | `true` | Dá ao IM uma referência do mesmo estimador ajustado com o histórico elegível até cada checkpoint. Seus ajustes extras fazem parte do tempo da execução. |

Em INSECTS, as sondas vêm do regime final de cada variante. As métricas comparam checkpoints sobre essas sondas fixas. A comparação por regime exigiria um desenho com sondas independentes de cada regime. FM, BWT e FWT passam a ter tarefas anteriores a partir do segundo checkpoint. [Fórmulas e disponibilidade](../protocolo-prequential/06-Artefatos-Tabelas-e-Metricas.md#retenção-e-aprendizado-contínuo)
