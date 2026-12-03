# INSECTS Reoccurring Streaming

O perfil mede adaptação por evento no Incremental-Abrupt-Reoccurring Imbalanced. O fluxo tem 452.044 observações, seis classes e 33 atributos. Os dois pontos abruptos publicados, `150683` e `301365`, são usados pelo relatório de alarmes com tolerância local de 1.000 eventos. A avaliação também cobre os períodos de evolução incremental entre essas fronteiras. [YAML do perfil](../../configs/campaigns/prequential/insects-reoccurring-streaming.yaml) · [Souza et al., seção 5.5](https://arxiv.org/html/2005.00113#S5.SS5)

## Relógio, janela e políticas

| Parâmetro | Valor | Motivo |
| --- | --- | --- |
| `initial_size`, `decision_clock` | `1`, `event` | Inicializa com uma observação e faz a predição individual antes do aprendizado. Dessa forma a comparação frozen/online segue o mesmo relógio causal do Abrupt. |
| `label_delay`, `train_fraction` | `0`, `1.0` | Simula liberação imediatamente após a predição. Cada rótulo factual pode atualizar a política online. |
| `batch_size` | `10000` | Registra snapshots em fronteiras fixas para avaliação posterior dos estados. |
| `report_window`, `report_stride` | `1000`, `100` | Usa a janela do artigo para visualizar acurácia e outras métricas, com um ponto a cada 100 eventos por escolha local. |
| `evaluation_end` | `447000` | Mantém as mudanças anotadas na avaliação e compartilha as sondas com o retreinamento. São 45 lotes factuais e 6.999 eventos no último. As últimas 2.044 linhas da fonte ficam fora do protocolo de sondas com cobertura das seis classes. |
| `policies`, `cost` | `frozen` e `online`, `prospective` com `alpha_max=0.0` | A comparação mede a trajetória do estado inicial frente ao estado atualizado por rótulo. O preço único da grade é zero, pois esse perfil compara aprendizagem por evento. |

Os parâmetros comuns `period=2`, `window_batches=1` e `first_batch=0` são usados pelos braços periódicos quando há políticas desse tipo. Neste perfil, os alarmes externos ADWIN/DDM documentam a qualidade de detecção das duas trajetórias. [Detectores](README.md#detectores-externos) · [Relógio e coortes](../protocolo-prequential/01-Visao-Geral-e-Contratos.md#relógio-e-coortes)

## Estimadores

No-Change e Majority Class com memória de 1.000 rótulos medem a dependência do rótulo mais recente e da distribuição recente de classes. GaussianNB, VFDT, Leveraging Bagging com 10 VFDT e ARF com 100 árvores são os mesmos estimadores do Abrupt Streaming. Usar os mesmos ajustes permite comparar o comportamento diante de regimes recorrentes sem variar a configuração do estimador. [Valores e justificativas por estimador](README.md#estimadores-de-streaming-do-insects) · [Seeds e orçamento Fargate](README.md#recursos-seeds-e-publicação) · [Perfil Abrupt Streaming](insects-abrupt-streaming.md)

## Retenção e aprendizado contínuo

Os checkpoints ficam antes da primeira mudança abrupta, entre as duas mudanças e no fim factual. A posição é aproximadamente a mesma da avaliação por lote, com um evento de diferença nas duas primeiras fronteiras. As três sondas pertencem ao regime final.

| Sonda | Intervalo | Lote zero-based | Fim exclusivo do lote |
| --- | --- | ---: | ---: |
| `temporal_probe_1` | `[447000, 448000)` | 13 | 140001 |
| `temporal_probe_2` | `[448000, 449000)` | 28 | 290001 |
| `temporal_probe_3` | `[449000, 450000)` | 44 | 447000 |

[Sondas e comparadores](README.md#sondas-e-comparadores-de-aprendizado-contínuo) · [Perfil Reoccurring Retraining](insects-reoccurring-retraining.md)
