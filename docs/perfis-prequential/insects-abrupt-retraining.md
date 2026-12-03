# INSECTS Abrupt Retraining

O perfil testa políticas de atualização por lote no Abrupt Imbalanced, com 33 atributos e seis classes. O CSV tem 355.275 eventos. Os pontos de mudança `83859`, `128651`, `182320`, `242883` e `268380` permitem avaliar alarmes com tolerância de 1.000 eventos. Essas posições entram no relatório, mantendo as decisões dependentes dos dados observados. [YAML do perfil](../../configs/campaigns/prequential/insects-abrupt-retraining.yaml) · [Souza et al., seção 5.5](https://arxiv.org/html/2005.00113#S5.SS5)

## Protocolo e modelos

- `initial_size=batch_size=10000` usa um bloco inicial e fronteiras regulares de decisão, escolhas da extensão local. `evaluation_end=352275` deixa 35 lotes factuais, com 2.275 eventos no último, e reserva os últimos 3.000 eventos como sondas.
- `label_delay=3` simula atraso de supervisão. `train_fraction=0.8` limita cada lote completo a 8.000 linhas elegíveis de seu início. A janela de relatório é de 1.000 eventos, com passo efetivo igual, para visualizar variações dentro dos lotes de decisão. [Protocolo por lote](README.md#protocolo-por-lote-do-insects)
- XGBoost usa `multi:softprob`, `eta=0.3`, profundidade 6, peso mínimo 1, amostragem integral e 100/10 rodadas. Random Forest usa 100 árvores, `sqrt` atributos candidatos por split e mínimo de uma amostra por folha. O primeiro permite medir o efeito da continuação de um booster. O segundo amplia a avaliação de refit para outra família de estimadores por lote. [Parâmetros dos modelos](README.md#xgboost-e-random-forest-por-lote)

## Políticas e custo

- Frozen fornece a referência sem atualização. Os braços periódicos comparam uma janela recente de um lote com o histórico elegível, usando oportunidade a cada dois lotes a partir do lote zero. Os braços ADWIN/DDM usam alarmes para habilitar refits ou fine-tuning. Fine-tuning é aplicado ao XGBoost. A entrada `online` é descartada pelo planejador para os dois modelos deste perfil. [Políticas e compatibilidade](../protocolo-prequential/01-Visao-Geral-e-Contratos.md#políticas-e-compatibilidade)
- `calibration_batches=1` acompanha o prefixo de um bloco. Os gatilhos fixos CARA-T `0.01`, CARA-CT `0.03` e CARA-P período `2` permitem avaliar as três variantes com essa geometria. O UPF acumula observações causais, com histórico factual de até 16 lotes, quantil 0,95, 100 simulações e horizonte máximo de oito lotes. [Calibração e gatilhos](README.md#protocolo-por-lote-do-insects) · [Parâmetros das referências](README.md#políticas-por-lote-e-preço-do-retreinamento)
- O custo é retrospectivo com ponto operacional `0.3` e Oracle next-batch como referência. Detectores externos, seeds, inferência e Fargate usam os parâmetros comuns. [Custo](README.md#políticas-por-lote-e-preço-do-retreinamento) · [Detectores](README.md#detectores-externos) · [Recursos](README.md#recursos-seeds-e-publicação)

## Retenção e aprendizado contínuo

Os estados escolhidos ficam perto de 80 mil eventos, de 200 mil e do fim factual. Isso dá um ponto anterior ao primeiro drift abrupto, um intermediário e um final. O perfil streaming usa fronteiras praticamente iguais por compartilhar as mesmas sondas e iniciar após um único evento.

| Sonda | Intervalo | Lote zero-based | Fim exclusivo do lote |
| --- | --- | ---: | ---: |
| `temporal_probe_1` | `[352275, 353275)` | 6 | 80000 |
| `temporal_probe_2` | `[353275, 354275)` | 18 | 200000 |
| `temporal_probe_3` | `[354275, 355275)` | 34 | 352275 |

As três sondas vêm do regime final. Os comparadores inicial e conjunto seguem o contrato comum. [Sondas e comparadores](README.md#sondas-e-comparadores-de-aprendizado-contínuo) · [Perfil Abrupt Streaming](insects-abrupt-streaming.md)
