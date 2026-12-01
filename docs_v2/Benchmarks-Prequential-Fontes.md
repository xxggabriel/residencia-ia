# Fontes e protocolos de referência dos benchmarks prequential

As [campanhas versionadas](../configs/campaigns/prequential) registram revisões, ordem, classes, geometria, parâmetros efetivos e as seeds 42, 43 e 44. A preparação da fonte e a geometria da coorte são comuns às seeds e políticas. O manifesto da execução identifica a fonte admitida e a configuração resolvida.

[Hiperparâmetros dos seis perfis](perfis-prequential/README.md)

## Airlines e Electricity

As campanhas usam a geometria da Tabela 4 de Regol et al. São sete lotes iniciais e oito lotes de avaliação, sem sobreposição. O recorte começa na primeira linha cronológica e é igual para todas as seeds. A publicação usa dez trials e descreve a ordem temporal. A origem do recorte por trial, a divisão interna dos lotes e os hiperparâmetros tabulares exatos não são especificados. A geometria, a seleção, a arquitetura do estimador e as adaptações estão nos planos [Airlines](../configs/campaigns/prequential/airlines-upf.yaml) e [Electricity](../configs/campaigns/prequential/electricity-upf.yaml). [Regol et al., §5 e Apêndice A.6](https://arxiv.org/html/2505.14903v1#S5)

| Dataset | Fonte admitida | Prefixo inicial | Coorte factual | Janela de decisão |
| --- | --- | ---: | ---: | ---: |
| Airlines | CSV numérico Scikit-Multiflow, revisão `f1eb9f068c3450233721c3beac6fb0e880e9e7d7` | `[0, 21000)` | `[21000, 45000)` | 3.000 eventos |
| Electricity | OpenML 151, versão 1, ARFF normalizado | `[0, 14000)` | `[14000, 30000)` | 2.000 eventos |

O recorte completo, incluindo prefixo inicial e coorte factual, cobre 8,3% das 539.383 linhas de Airlines e 66,2% das 45.312 linhas de Electricity. Os notebooks analisam o drift ao longo do fluxo e usam esse recorte para a comparação das políticas e o segundo estágio do ajuste. [Protocolo de ajuste](Benchmarks-Prequential-Hiperparametros.md)

**Airlines.** A fonte tem 539.383 voos, sete atributos e classes `Delay=0/1` com 299.119 e 240.264 linhas. Os códigos publicados de companhia, origem e destino são lidos como números. A comparação linha a linha com o ARFF do OpenML 1169 confirmou ordem, valores dos atributos não recodificados e alvos. Os códigos do CSV seguem a codificação do Scikit-Multiflow. Por exemplo, `CO=4`, `US=14` e `AA=1` no CSV. Uma recodificação pela primeira ocorrência atribuiria 0, 1 e 2 a essas companhias. A data de calendário dos voos não vem nesse arquivo. O relógio usa a ordem publicada e o ID é o índice da linha. O catálogo OpenML registra a licença como Public e o snapshot Scikit-Multiflow omite termos específicos para seu CSV derivado. [Fonte Scikit-Multiflow na revisão fixada](https://github.com/scikit-multiflow/streaming-datasets/blob/f1eb9f068c3450233721c3beac6fb0e880e9e7d7/README.md) · [Metadados OpenML 1169](https://www.openml.org/api/v1/json/data/1169)

**Electricity.** Os seis atributos são período, preços e demandas de NSW e Victoria, e transferência. O arquivo declara normalização e imputação prévias, com escopo de ajuste desconhecido. A seleção exclui `date` e `day`. A comparação com o CSV Scikit-Multiflow confirmou as mesmas 45.312 linhas, alvos e valores após conversão para `float32`. Os 26.075 `DOWN` e os 19.237 `UP` são mapeados aos índices 0 e 1. Cada evento corresponde a um intervalo de meia hora. O índice da linha resolve empates e identifica o evento. [Metadados OpenML 151](https://www.openml.org/api/v1/json/data/151) · [CSV de comparação](https://github.com/scikit-multiflow/streaming-datasets/blob/f1eb9f068c3450233721c3beac6fb0e880e9e7d7/elec.csv)

Cada lote factual é pontuado integralmente com o estado em serviço. Só o primeiro 80% temporal de cada lote factual pode fornecer exemplos para futuras atualizações. A coorte suplementar `paper_test_suffix` reporta o 20% final para comparação interna sob o recorte local. O prefixo inicial é observado antes da primeira previsão factual. Seus rótulos já liberados treinam o estado inicial; as vistas dos candidatos de calibração seguem o corte temporal e a disponibilidade do prefixo. O atraso zero é simulado. A promoção passa a servir no próximo lote. O protocolo publicado usa avaliações na diagonal da matriz para caracterizar candidatos no próprio lote. A trajetória factual deste benchmark usa a regra causal descrita e o replay cobre somente lotes posteriores. [Regol et al., §3 e A.6](https://arxiv.org/html/2505.14903v1#S3)

XGBoost é a arquitetura publicada. Os valores locais fixam `eta=0,3`, profundidade 6, peso mínimo do nó filho 1, frações de amostragem de linhas e colunas 1, 100 rounds de treino inicial ou retreino e 10 rounds adicionais na continuação do booster. O objetivo é `binary:logistic` nos dois datasets. A semente do modelo é 42, 43 ou 44 e as threads seguem o perfil de vCPU. O UPF usa quantil de 95% informado em §5. O número de 100 simulações Monte Carlo e o limite de previsão de oito lotes, reduzido quando resta menos avaliação, são escolhas locais. Os cortes `alpha=0,1` e `0,9` de Electricity são sensibilidades identificadas para o domínio dessa tabela. A faixa principal usa a regra retrospectiva comum do executor. [Regol et al., §5, Tabela 2 e apêndices](https://arxiv.org/html/2505.14903v1#S5.T2)

## INSECTS

As duas fontes USP são as variantes desbalanceadas. A ordem dos CSVs é preservada. Os índices canônicos correspondem a `[2, 3, 4, 5, 11, 12]`, na ordem declarada, e o identificador é o índice original de linha. São 33 atributos e seis classes de espécie e sexo. Os pontos de mudança anotados entram apenas nas avaliações de adaptação do relatório, com tolerância configurada de 1.000 eventos. [Souza et al., §5.5 e Tabela 2](https://arxiv.org/html/2005.00113#S5.SS5) · [Fonte e licença CC BY 4.0](https://sites.google.com/view/uspdsrepository)

| Stream | Linhas | Contagens nas classes 2, 3, 4, 5, 11, 12 | Inícios dos regimes abruptos, base zero |
| --- | ---: | --- | --- |
| Abrupt Imbalanced | 355.275 | 101.256, 67.237, 21.204, 11.701, 54.320, 99.557 | 83.859, 128.651, 182.320, 242.883, 268.380 |
| Incremental-Abrupt-Reoccurring Imbalanced | 452.044 | 125.354, 83.794, 29.953, 13.331, 64.895, 134.717 | 150.683, 301.365 |

O perfil `*-streaming` usa um primeiro evento de inicialização e avaliação por evento com rótulo disponível imediatamente após a predição, num relógio simulado. A janela móvel de qualidade abrange 1.000 observações, como no artigo, e é apresentada a cada 100 eventos por escolha local. A materialização de versão a cada 10.000 eventos é uma extensão para comparar estados congelados. O perfil Abrupt tem 36 lotes e 2.274 eventos no último. O Incremental-Abrupt-Reoccurring tem 45 lotes e 6.999 eventos no último. Os triângulos entre snapshots de fim de lote têm 630 e 990 pares. Cada catálogo inclui também a versão inicial e seus pares. [Perfil Abrupt](../configs/campaigns/prequential/insects-abrupt-streaming.yaml) · [Perfil Incremental-Abrupt-Reoccurring](../configs/campaigns/prequential/insects-reoccurring-streaming.yaml)

No artigo, os estimadores são do MOA. As adaptações usam River 0.26.1 e o mesmo protocolo de observação para comparar cada estimador congelado com sua forma online. No-change usa o rótulo liberado mais recente e Majority Class usa a maioria dos últimos 1.000 rótulos elegíveis. NB mapeia para GaussianNB. VFDT mapeia para Hoeffding Tree com folhas NB, ganho de informação, grace period 200, split confidence `1e-7`, limiar de empate 0,05 e limiar NB 0. Leveraging Bagging usa 10 dessas árvores, peso 6 e ADWIN interno 0,002. ARF usa 100 árvores, 20 das 33 features por split, Poisson 6, grace period 50, delta de árvore 0,01 e folhas NBA. Os ADWIN internos de ARF detectam drift em 0,001 e avisos em 0,01. O artigo especifica as famílias de estimadores, a configuração das folhas VFDT e o número de árvores de Leveraging Bagging. Os demais valores são a adaptação a partir dos padrões verificados de MOA 2020.06 e River. As implementações, as folhas e os geradores aleatórios podem produzir trajetórias diferentes das do artigo. [Souza et al., §7.1](https://arxiv.org/html/2005.00113#S7.SS1) · [Implementação MOA fixada](https://github.com/Waikato/moa/tree/b99a9b38215ff4752a1f65127b117b2b7c34968a)

Os perfis `*-retraining` usam XGBoost multiclasse e Random Forest por lote para estudar políticas sobre o mesmo estimador. O primeiro bloco de 10.000 eventos é inicialização. O atraso simulado é de três eventos e a elegibilidade de treino é o prefixo de 80% de cada lote factual. São 35 e 44 lotes factuais completos ou parciais, com caudas de 2.275 e 7.000 eventos. Esse protocolo é uma extensão do piloto e o comparativo XGBoost versus Random Forest é entre sistemas. A execução histórica CARA no homelab usou Random Forest e 75 lotes online. A execução UPF usou XGBoost binário e oito lotes online. Os resultados históricos pertencem aos recortes e modelos registrados na época. [Manifest CARA](../evidencias/homelab/cara-insects-abrupt/metadata.json) · [Lotes CARA](../evidencias/homelab/cara-insects-abrupt/batch_metrics.csv) · [Manifest UPF](../evidencias/homelab/upf-insects-abrupt/metadata.json) · [Lotes UPF](../evidencias/homelab/upf-insects-abrupt/batch_metrics.csv) [Perfil Abrupt](../configs/campaigns/prequential/insects-abrupt-retraining.yaml) · [Perfil Incremental-Abrupt-Reoccurring](../configs/campaigns/prequential/insects-reoccurring-retraining.yaml)

## Retenção e aprendizado contínuo nos seis perfis

Cada perfil reserva três blocos cronológicos de 1.000 eventos depois do fim factual. As sondas ficam fora do treino, da calibração de políticas, dos detectores e da avaliação factual. Os perfis INSECTS de streaming e retreinamento compartilham as mesmas sondas por variante. No Reoccurring, as últimas 2.044 linhas da fonte ficam fora do protocolo para que as três sondas tenham suporte para as seis classes. Todos os pontos de mudança anotados continuam dentro da avaliação factual.

| Fonte | Fim factual exclusivo | Intervalo das três sondas |
| --- | ---: | ---: |
| Airlines | 45.000 | [45.000, 48.000) |
| Electricity | 30.000 | [30.000, 33.000) |
| INSECTS Abrupt | 352.275 | [352.275, 355.275) |
| INSECTS Reoccurring | 447.000 | [447.000, 450.000) |

Cada versão é avaliada nas três sondas. Três checkpoints predefinidos, incluindo o último lote, formam a matriz de acurácia a partir dessas avaliações. O comparador inicial usa probabilidades uniformes com desempate pela primeira classe canônica. O comparador conjunto treina o mesmo estimador com o histórico elegível até o checkpoint usando o relógio de rótulos do perfil. Esse treinamento adicional conta no tempo medido da execução.

Os checkpoints são tarefas temporais operacionais. Em INSECTS, as três sondas vêm do último regime da fonte, então o esquecimento mede a variação de acurácia nessas sondas fixas ao longo dos checkpoints. Uma estimativa de esquecimento por regime anotado exigiria sondas independentes de cada regime. No primeiro checkpoint ainda faltam tarefas anteriores para FM, BWT e FWT. Veja as fórmulas e a regra de disponibilidade no [contrato de artefatos](Benchmarks-Prequential-Artefatos.md#retenção-e-aprendizado-contínuo).

## Evidência de admissão

Os quatro arquivos reais iniciais foram admitidos localmente, com verificação completa da distribuição, schema, ordem publicada, hashes e contagem. Os hashes estão versionados nos YAMLs. O hash preparado para os CSVs e o ARFF cobre as sequências concatenadas de atributos `float32`, alvos canônicos `int64` e IDs `int64`, em little-endian. A admissão dessas fontes verifica os dados. O relatório de execução registra separadamente quais trajetórias foram executadas.
