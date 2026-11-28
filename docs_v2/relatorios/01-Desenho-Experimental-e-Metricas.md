# 1. Desenho experimental e métricas

[← Índice](README.md) · [Próximo: custo total →](02-Custo-Total.md)

Este relatório descreve o que foi executado e como os resultados se tornam comparáveis: as oito campanhas, os fluxos, os dois protocolos, as políticas, as grades de preço e as métricas, incluindo as três métricas normalizadas usadas em todos os relatórios seguintes.

## Campanhas

| Campanha | Protocolo | Fluxo | Modelo | Lotes (offline + online) | Grade de preço | Políticas |
|---|---|---|---|---|---|---|
| `cara-electricity` | CARA | Electricity | Random Forest (100 árvores) | 100 (25 + 75) | 99 valores de κ em [0,75; 74] | 8 |
| `cara-airlines` | CARA | Airlines | Random Forest (100 árvores) | 100 (25 + 75) | 99 valores de κ em [5,47; 542] | 8 |
| `cara-insects-abrupt` | CARA | INSECTS abrupto | Random Forest (100 árvores) | 100 (25 + 75) | 99 valores de κ em [4,02; 398] | 8 |
| `cara-insects-reoccurring` | CARA | INSECTS recorrente | Random Forest (100 árvores) | 100 (25 + 75) | 99 valores de κ em [45,03; 4.458] | 8 |
| `upf-electricity` | UPF | Electricity | XGBoost (η = 0,3; 100 rodadas) | 15 (7 + 8), lotes de 2.000 | 10 valores de α em [0; 1,0] | 11 |
| `upf-airlines` | UPF | Airlines | XGBoost (η = 0,3; 100 rodadas) | 15 (7 + 8), lotes de 3.000 | 10 valores de α em [0; 0,70] | 11 |
| `upf-insects-abrupt` | UPF | INSECTS abrupto | XGBoost (η = 0,3; 100 rodadas) | 15 (7 + 8), lotes de 10.000 | 10 valores de α em [0; 1,202] | 11 |
| `upf-insects-reoccurring` | UPF | INSECTS recorrente | XGBoost (η = 0,3; 100 rodadas) | 15 (7 + 8), lotes de 10.000 | 10 valores de α em [0; 0,395] | 11 |

As oito campanhas usam as seeds **41, 42 e 43**, num total de 24 execuções. Cada campanha produz os mesmos artefatos:

| Arquivo | Conteúdo | Uso nestes relatórios |
|---|---|---|
| `aggregate_summary.csv` | Média e DP por política, regime e métrica | Métricas oficiais (SCPE, AUC do custo, regimes UPF) |
| `regime_metrics.csv` | Custo, acurácia e retreinos por seed, política e preço da grade | Métricas normalizadas, curvas por preço, regimes e vitórias |
| `batch_metrics.csv` | Acurácia, erro, obsolescência e decisão de retreino por lote online | Trajetórias, mapas de decisão e obsolescência × erro |
| `retrain_events.csv` | Cada modelo treinado: lote, amostras, tempo de ajuste, acurácia pós-retreino | Esforço computacional |
| `paper_comparison.csv` | Valor observado × publicado (Electricity e Airlines) | Relatório 8 |

## Fluxos de dados

| Fluxo | Tarefa | Tipo de mudança | Amostras por treino (CARA / UPF) |
|---|---|---|---|
| Electricity | Binária: o preço da energia sobe ou desce | Mudanças de regime de mercado, intermitentes | 408 / 2.000 |
| Airlines | Binária: o voo atrasa ou não | Mudança lenta e contínua, sinal fraco | 4.855 / 3.000 |
| INSECTS abrupto | Multiclasse (6 espécies), desbalanceada | Mudanças abruptas e persistentes de temperatura | 3.198 / 10.000 |
| INSECTS recorrente | Multiclasse (6 espécies), desbalanceada | Mudanças incrementais e abruptas, com retorno de conceitos | 4.068 / 10.000 |

Detalhes de origem e preparação em [Datasets](../Datasets.md).

## Os dois protocolos

| Aspecto | Protocolo CARA | Protocolo UPF |
|---|---|---|
| Origem | *Cost-aware retraining for machine learning* (2024) | *When to retrain a machine learning model* (2025) |
| Implementação | `src/continual_bench/protocols/cara.py` | `src/continual_bench/protocols/upf.py` |
| Divisão do fluxo | Fluxo inteiro em 100 lotes contíguos | Uma janela contígua de 15 lotes, sorteada por seed |
| Fase offline / online | 25 / 75 lotes | 7 / 8 lotes |
| Divisão do lote | 90% treino, 10% consultas | 80% treino, 20% teste |
| Custo de manter o modelo | Obsolescência estimada (escala relativa) | Erro observado (obsolescência em escala absoluta) |
| Custo total | Σ obsolescência dos modelos implantados + κ × treinos | Σ erro nos lotes online + α × retreinos |
| Grade de preços | 99 valores de κ, de κ_max/99 a κ_max | 10 valores de α, de 0 a α_max |
| Métrica oficial | SCPE: excesso percentual sobre o Oracle, médio na grade | AUC do custo combinado sobre a grade α |
| Regimes destacados | — | Barato (α = 10% de α_max) e caro (90%) |
| Papel da seed | Aleatoriedade do Random Forest e da otimização dos limiares | Também sorteia a janela do fluxo |

Em ambos, a fase offline serve para que cada política ajuste seus parâmetros para cada preço (limiar, período). Na fase online, as decisões de retreino são tomadas e pontuadas. A obsolescência do protocolo CARA é estimada sem rótulos do lote corrente, pela semelhança entre as consultas e os dados de treino (kernel RBF; γ = 20 em Electricity e 1 / nº de atributos nos demais).

## Políticas avaliadas

| Família | Política | Protocolos | Regra de decisão |
|---|---|---|---|
| Referência | **Oracle** | ambos | Cronograma ótimo por programação dinâmica, com acesso à matriz de custos futura. É a referência inferior de custo, não uma política implantável |
| Sensível a custo | **CARA-T** | ambos | Retreina quando a obsolescência estimada do modelo atual ultrapassa um limiar τ ajustado na fase offline para cada preço |
| Sensível a custo | **CARA-CT** | ambos | Como CARA-T, mas compara com o limiar a obsolescência **acumulada** desde o último retreino |
| Sensível a custo | **CARA-P** | ambos | Retreina a cada *p* lotes, com *p* escolhido na fase offline para minimizar o custo naquele preço |
| Sensível a custo | **UPF** | UPF | Prevê o erro futuro com ElasticNet, sorteia cenários de erro (Monte Carlo, distribuição Beta) e retreina quando o quantil δ do custo de retreinar agora é menor que o de manter |
| Referência simples | **Markov** | CARA | Regra míope: retreina quando a obsolescência do lote supera o próprio preço κ |
| Referência simples | **Congelado** | CARA | Nunca retreina após o treino inicial |
| Detector de drift | **ADWIN**, **DDM** | CARA | Retreinam quando o detector sinaliza mudança no erro; independem do preço |
| Detector de drift | **ADWIN**, **FHDDM** (δ = 0,05 e 0,50), **KSWIN** (α = 0,05 e 0,50) | UPF | Idem, com dois níveis de sensibilidade cada |

Valores maiores de δ (ADWIN, FHDDM) ou de α (KSWIN) tornam o detector mais sensível: mais alarmes e, portanto, mais retreinos. O α do KSWIN é um nível de significância estatística e não tem relação com o preço α do protocolo UPF.

## Métricas comuns aos dois protocolos

As métricas oficiais dos protocolos (SCPE e AUC do custo) não são diretamente comparáveis: usam escalas de custo diferentes, e a AUC é uma integral, não uma razão. Para comparar políticas entre protocolos, todos os relatórios usam três métricas calculadas **da mesma forma** a partir de `regime_metrics.csv`, primeiro por seed e depois em média:

| Métrica | Definição | Leitura |
|---|---|---|
| **Excesso de custo sobre o Oracle** | Média, sobre os preços da grade, de `100 × |custo − custo do Oracle| / custo do Oracle` | 0% = tão barato quanto o Oracle. No protocolo CARA, coincide exatamente com o SCPE |
| **Acurácia média** | Média, sobre os preços da grade, da acurácia média do modelo implantado nos lotes online | Mais alto = melhor qualidade preditiva |
| **Taxa de retreino** | Retreinos médios na grade ÷ número de lotes online (75 no CARA, 8 no UPF) | Fração dos lotes online em que a política retreina |

Duas métricas derivadas aparecem nos relatórios de síntese:

- **Regimes barato e caro.** No UPF são os regimes registrados pela campanha (α = 10% e 90% de α_max). No CARA, para manter a simetria, são os valores de κ da grade mais próximos de 10% e 90% de κ_max (10º e 89º valores).
- **Posição média normalizada.** Em cada campanha, as políticas implantáveis são ordenadas em cada dimensão e a posição é normalizada entre 0 (melhor) e 1 (pior), para comparar campanhas com 7 e 10 políticas. As dimensões são custo (excesso), acurácia, frequência de retreino (distância, em escala log, até a taxa do Oracle) e estabilidade (DP do excesso de custo entre seeds).

As métricas oficiais continuam disponíveis: SCPE em `dados/cara-resumo.csv` e AUC do custo em `dados/upf-resumo.csv` (ver também a [figura de AUC](02-Custo-Total.md#métrica-oficial-do-upf-auc-do-custo-combinado)).

## Como ler as comparações

- **Médias na grade resumem toda a faixa de preços.** Uma política pode ter média ruim e ser a melhor em parte da grade. Os relatórios 2 e 6 mostram as curvas por preço.
- **O mesmo nome de política em dois protocolos não garante o mesmo comportamento.** CARA-T no protocolo CARA decide sobre 75 lotes de um fluxo completo; no UPF, sobre 8 lotes de uma janela curta. O [relatório 2](02-Custo-Total.md#a-mesma-política-nos-dois-protocolos) compara as duas situações.
- **Trajetórias por lote** são registradas no κ mediano (CARA) e no regime barato (UPF). Elas ilustram um ponto da grade, não a média.
- **Comparações entre fluxos são descritivas.** Fluxos diferentes não formam uma população única.
