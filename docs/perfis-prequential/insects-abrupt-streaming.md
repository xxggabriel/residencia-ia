# INSECTS Abrupt Streaming

O perfil compara classificação congelada e adaptação por evento no Abrupt Imbalanced, com seis classes e 33 atributos. O CSV tem 355.275 eventos. Os pontos `83859`, `128651`, `182320`, `242883` e `268380` marcam os drifts abruptos anotados. A tolerância de 1.000 eventos pertence à análise dos alarmes e fica na escala da janela de relatório. [YAML do perfil](../../configs/campaigns/prequential/insects-abrupt-streaming.yaml) · [Souza et al., seções 5.5 e 7.1](https://arxiv.org/html/2005.00113#S7.SS1)

## Relógio, janela e políticas

| Parâmetro | Valor | Motivo |
| --- | --- | --- |
| `initial_size`, `decision_clock` | `1`, `event` | Um evento inicializa o estimador. Cada evento factual é previsto antes de sua atualização, seguindo o desenho test-then-train. |
| `label_delay`, `train_fraction` | `0`, `1.0` | Inicialmente, a observação serve ao primeiro ajuste. Na avaliação, cada rótulo fica disponível logo depois da própria previsão para a política `online`. |
| `batch_size` | `10000` | Congela versões nessas fronteiras para replay e retenção. A aprendizagem online continua por evento. |
| `report_window`, `report_stride` | `1000`, `100` | A janela de 1.000 observações vem de Souza et al. O passo de 100 é local e amostra a curva com janelas sobrepostas. |
| `evaluation_end` | `352275` | Preserva todos os drifts anotados e deixa três sondas no fim da fonte. São 36 fronteiras de avaliação, com 2.274 eventos no último lote. |
| `policies`, `cost` | `frozen` e `online`, `prospective` com `alpha_max=0.0` | Compara manter o primeiro estado com incorporar todos os rótulos. A grade é o ponto único `[0.0]`. A análise de custo das promoções por retreino é objeto do perfil por lote. |

Os campos `period=2`, `window_batches=1` e `first_batch=0` mantêm a configuração comum de políticas. Os dois braços de streaming têm cadência própria. ADWIN e DDM externos registram alarmes de ambas as trajetórias. [Detectores](README.md#detectores-externos) · [Relógio e coortes](../protocolo-prequential/01-Visao-Geral-e-Contratos.md#relógio-e-coortes)

## Estimadores

As duas referências simples são No-Change e Majority Class com janela de 1.000 rótulos. GaussianNB e VFDT oferecem comparadores incrementais individuais. Leveraging Bagging usa 10 VFDT e ARF usa 100 árvores com 20 features por split. Essa combinação retoma as famílias de Souza et al. e fixa os parâmetros da adaptação para River. [Valores e justificativas por estimador](README.md#estimadores-de-streaming-do-insects) · [Seeds e orçamento Fargate](README.md#recursos-seeds-e-publicação)

## Retenção e aprendizado contínuo

Os checkpoints se alinham aos do perfil de retreinamento com diferença de um evento nas duas primeiras fronteiras. O primeiro antecede o primeiro drift abrupto. O segundo observa um estágio intermediário e o terceiro fecha a avaliação.

| Sonda | Intervalo | Lote zero-based | Fim exclusivo do lote |
| --- | --- | ---: | ---: |
| `temporal_probe_1` | `[352275, 353275)` | 7 | 80001 |
| `temporal_probe_2` | `[353275, 354275)` | 19 | 200001 |
| `temporal_probe_3` | `[354275, 355275)` | 35 | 352275 |

As três sondas vêm do regime final. Os comparadores inicial e conjunto seguem o contrato comum. [Sondas e comparadores](README.md#sondas-e-comparadores-de-aprendizado-contínuo) · [Perfil Abrupt Retraining](insects-abrupt-retraining.md)
