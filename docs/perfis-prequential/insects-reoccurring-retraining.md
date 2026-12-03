# INSECTS Reoccurring Retraining

O perfil compara políticas de atualização por lote no Incremental-Abrupt-Reoccurring Imbalanced. São 452.044 eventos, 33 atributos e seis classes. A fonte contém evolução incremental dentro dos regimes e mudanças abruptas em `150683` e `301365`. O relatório usa tolerância de 1.000 eventos para parear alarmes a essas mudanças. [YAML do perfil](../../configs/campaigns/prequential/insects-reoccurring-retraining.yaml) · [Souza et al., seção 5.5](https://arxiv.org/html/2005.00113#S5.SS5)

## Protocolo e modelos

- `initial_size=batch_size=10000` mantém a geometria por lote da extensão local, comum ao Abrupt. `evaluation_end=447000` deixa 44 lotes factuais, com 7.000 eventos no último. Os eventos de 447.000 a 449.999 formam as três sondas de retenção. As últimas 2.044 linhas ficam fora do protocolo porque a cauda escolhida para as sondas precisa ter as seis classes em cada bloco.
- `label_delay=3` simula supervisão atrasada. `train_fraction=0.8` permite treinar com até 8.000 linhas do início de um lote completo. O lote inteiro é avaliado. `report_window=1000` separa a escala da qualidade reportada da escala de decisão, com passo efetivo também de 1.000. [Protocolo por lote](README.md#protocolo-por-lote-do-insects)
- XGBoost usa `multi:softprob`, taxa 0,3, profundidade 6, peso mínimo 1, amostragem integral e 100/10 rodadas. Random Forest usa 100 árvores, `sqrt` atributos candidatos por split e piso de uma amostra por folha. Reaproveitar esses ajustes do Abrupt permite comparar trajetórias sob configurações comuns. [Parâmetros dos modelos](README.md#xgboost-e-random-forest-por-lote) · [Perfil Abrupt Retraining](insects-abrupt-retraining.md)

## Políticas e custo

- Frozen, refit e fine-tuning periódicos, gatilhos ADWIN/DDM, UPF, CARA e Oracle formam os comparadores. Os braços que usam dados recentes têm uma janela de um lote. Os periódicos usam período dois e começam no lote zero. O planejador aplica fine-tuning ao XGBoost e descarta o braço `online` para ambos os estimadores por lote. [Políticas e compatibilidade](../protocolo-prequential/01-Visao-Geral-e-Contratos.md#políticas-e-compatibilidade)
- O único lote inicial explica `calibration_batches=1`. O perfil usa gatilhos fixos `tau=0.01`, `tau_cum=0.03` e `period=2` para CARA. O UPF usa histórico factual de até 16 lotes, quantil 0,95, 100 simulações e horizonte máximo de oito lotes. Esses parâmetros preservam o mesmo desenho do Abrupt com uma trajetória de mudanças distinta. [Calibração e gatilhos](README.md#protocolo-por-lote-do-insects) · [Parâmetros das referências](README.md#políticas-por-lote-e-preço-do-retreinamento)
- O braço de custo usa grade retrospectiva, preço operacional `0.3` e Oracle com promoções para o lote seguinte. Detectores, seeds, inferência e Fargate seguem o perfil comum. [Custo](README.md#políticas-por-lote-e-preço-do-retreinamento) · [Detectores](README.md#detectores-externos) · [Recursos](README.md#recursos-seeds-e-publicação)

## Retenção e aprendizado contínuo

Os checkpoints caem antes da primeira mudança abrupta, entre as duas mudanças e no fim da avaliação. A matriz mede cada estado nessas mesmas sondas finais, com os comparadores inicial e conjunto habilitados.

| Sonda | Intervalo | Lote zero-based | Fim exclusivo do lote |
| --- | --- | ---: | ---: |
| `temporal_probe_1` | `[447000, 448000)` | 12 | 140000 |
| `temporal_probe_2` | `[448000, 449000)` | 27 | 290000 |
| `temporal_probe_3` | `[449000, 450000)` | 43 | 447000 |

[Sondas e comparadores](README.md#sondas-e-comparadores-de-aprendizado-contínuo) · [Perfil Reoccurring Streaming](insects-reoccurring-streaming.md)
