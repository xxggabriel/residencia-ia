# 5. Detecção de drift

[← Retreinamentos e esforço](04-Retreinamentos-e-Esforco.md) · [Índice](README.md) · [Próximo: preço do retreino e regimes →](06-Preco-do-Retreino-e-Regimes.md)

Detectores de drift são o gatilho de retreino mais usado na prática: monitoram o erro do modelo e disparam um retreino quando detectam mudança. As campanhas avaliam **oito configurações de detector**: ADWIN e DDM no protocolo CARA, e ADWIN, FHDDM e KSWIN, cada um com sensibilidade 0,05 e 0,50, no protocolo UPF. Este relatório responde se eles são bons gatilhos de retreino e em que condições.

## Panorama: oito detectores em oito campanhas

![Panorama dos detectores](figuras/04-drift/panorama-dos-detectores.svg)

O painel da esquerda cruza a frequência de alarmes com o excesso de custo. O da direita compara cada detector com a melhor política sensível a custo da mesma campanha: quanto ganha em acurácia (eixo x) e quanto paga a mais (eixo y).

**Melhor detector de cada campanha contra a melhor política sensível a custo**

| Campanha | Melhor política sensível a custo | Melhor detector | Custo do detector ÷ custo da política | Acurácia do detector − política |
|---|---|---|---:|---:|
| CARA · Electricity | CARA-T (7,8%) | DDM (123,0%) | 2,07× | +2,8 p.p. |
| CARA · Airlines | CARA-CT (4,7%) | ADWIN (96,8%) | 1,88× | +1,1 p.p. |
| CARA · INSECTS abrupto | CARA-T (19,8%) | ADWIN (58,5%) | 1,32× | +5,7 p.p. |
| CARA · INSECTS recorrente | CARA-CT (75,1%) | DDM (246,7%) | 1,98× | +6,4 p.p. |
| UPF · Electricity | UPF (9,7%) | FHDDM δ=0,05 (26,0%) | 1,15× | +10,2 p.p. |
| UPF · Airlines | UPF (0,9%) | ADWIN δ=0,05 (7,6%) | 1,07× | +0,2 p.p. |
| UPF · INSECTS abrupto | CARA-CT (11,5%) | FHDDM δ=0,05 (26,0%) | 1,13× | +10,7 p.p. |
| UPF · INSECTS recorrente | CARA-CT (5,1%) | FHDDM δ=0,05 (10,0%) | 1,05× | +3,4 p.p. |

Razão de custo calculada como `(1 + excesso do detector) ÷ (1 + excesso da política)`, com excessos médios na grade.

- **Em nenhuma das 32 combinações de detector e campanha o detector é mais barato que a melhor política sensível a custo.** Nem o melhor detector de cada campanha chega lá: paga de 5% a 107% a mais.
- **Em troca, o melhor detector de cada campanha sempre ganha acurácia**: de +0,2 p.p. (ADWIN δ=0,05 em Airlines, UPF) a +10,7 p.p. (FHDDM δ=0,05 em INSECTS abrupto, UPF).
- **Mais alarmes, mais custo.** Dentro de cada protocolo, os detectores que disparam com mais frequência tendem a ter maior excesso de custo (painel da esquerda).
- **FHDDM δ=0,05 é o detector mais equilibrado do UPF:** é o melhor detector em três dos quatro fluxos e tem a frequência de retreino mais próxima da do Oracle entre todos os detectores.

## Detectores ignoram o preço

Um detector decide só com base no erro observado. Por isso, **a frequência de retreino de um detector é a mesma em todos os preços da grade**, enquanto o cronograma ótimo varia muito com o preço:

| Campanha | Taxa do detector (fixa) | Taxa do Oracle: preço mínimo → máximo |
|---|---|---|
| CARA · Electricity | ADWIN 23,6% · DDM 12,0% | 87% → 0,4% |
| CARA · Airlines | ADWIN 29,8% · DDM 7,1% | 99% → 2% |
| CARA · INSECTS abrupto | ADWIN 33,3% · DDM 12,4% | 99% → 5% |
| CARA · INSECTS recorrente | ADWIN 47,6% · DDM 22,7% | 99% → 0% |
| UPF (quatro fluxos) | 8% a 54%, conforme detector e fluxo | 88%–100% → 0% |

Um detector só fica perto do ótimo na faixa estreita de preços em que sua frequência fixa coincide com a frequência ótima. Fora dela, **erra para os dois lados**:

| Campanha | Excesso no regime barato | Excesso no regime caro | Diagnóstico |
|---|---:|---:|---|
| CARA · Airlines · ADWIN | 188,8% | 33,4% | Retreina pouco quando o ótimo é retreinar em 99% dos lotes |
| CARA · Airlines · DDM | 262,4% | **7,1%** | Idem; no regime caro, seus 5 alarmes se aproximam do ótimo e ele fica entre os melhores |
| CARA · INSECTS recorrente · ADWIN | 88,7% | 924,9% | Retreina demais quando o ótimo é não retreinar |
| CARA · Electricity · ADWIN | 66,8% | 406,9% | Idem |
| UPF · Airlines · KSWIN | 6,9% | 105,3% | Competitivo no barato, o mais caro no caro |

(Regime barato = 10% do preço máximo; regime caro = 90%. Detalhes no [relatório 6](06-Preco-do-Retreino-e-Regimes.md).)

## Custo relativo ao longo do preço

![Razão de custo dos detectores ao longo do preço](figuras/04-drift/razao-de-custo-vs-preco.svg)

A figura compara, em cada ponto da grade, o custo do detector com o da melhor política sensível a custo.

- **No protocolo CARA**, ADWIN só fica abaixo da melhor variante CARA em INSECTS abrupto (11% da grade, perto de κ ≈ 100), e DDM em Airlines (29% da grade, no extremo superior de κ). Em Electricity e INSECTS recorrente, ADWIN termina a grade custando 5,3× e 11× a melhor variante CARA.
- **No protocolo UPF**, o melhor detector (escolhido ponto a ponto, o que o favorece) fica abaixo de 1× só no terço inferior ou na região central da grade: α de 11% a 33% de α_max em Electricity (mínimo 0,81×), de 13% a 53% em INSECTS abrupto (0,91×) e de 13% a 26% em INSECTS recorrente (0,96×). Em Airlines, no máximo empata. No preço máximo, custa de 1,13× a 1,43× a melhor política sensível a custo.

## Onde os alarmes acontecem

### Protocolo CARA

![Alarmes ao longo do fluxo no CARA](figuras/04-drift/alarmes-ao-longo-do-fluxo-cara.svg)

- **ADWIN** produz rajadas de alarmes perto das mudanças (lotes 25–40 em todos os fluxos) e continua disparando em trechos estáveis. Em INSECTS recorrente, retreina em quase metade dos lotes online.
- **DDM** é mais seletivo e concentra os alarmes no início da fase online e perto das quedas de acurácia.
- **CARA-T** retreina bem menos no κ mediano (de 1 a 12 vezes) e, em INSECTS abrupto, nas mesmas regiões que os detectores (lotes 26, 34–38, 59, 68–73 e 78).

### Protocolo UPF

![Decisões por lote no UPF](figuras/04-drift/decisoes-por-lote-upf.svg)

No regime barato do UPF, cada ponto mostra em quantas das 3 seeds a política retreinou naquele lote:

- **O Oracle retreina em quase todos os lotes em Electricity e em INSECTS recorrente**, e em poucos em Airlines.
- **CARA-T, CARA-CT e CARA-P retreinam em quase todos os lotes em Airlines e nos fluxos INSECTS**, de forma consistente entre seeds (pontos grandes). Em Electricity, CARA-T não retreina nenhuma vez.
- **UPF retreina pouco e de forma pouco consistente** (pontos pequenos, uma seed por vez), o que explica sua baixa acurácia no regime barato.
- **Os detectores têm padrões regulares:** KSWIN α=0,50 dispara a cada dois lotes (8, 10, 12 e 14) em praticamente todas as seeds e fluxos.

## Efeito da sensibilidade

![Sensibilidade dos detectores](figuras/04-drift/sensibilidade-dos-detectores.svg)

| Detector | Taxa de retreino média (0,05 → 0,50) | Acurácia | Excesso de custo |
|---|---|---|---|
| ADWIN | 25,0% → 41,7% | sobe nos 4 fluxos (até +8,2 p.p. em Electricity) | piora nos 4 fluxos (até +20,7 p.p. em INSECTS abrupto) |
| FHDDM | 32,3% → 42,7% | sobe em 3 fluxos, cai 1,0 p.p. em INSECTS abrupto | piora nos 4 fluxos (até +13,6 p.p. em Airlines) |
| KSWIN | 45,8% → 50,0% | igual em 2 fluxos; +1,4 p.p. em Electricity e −0,6 p.p. em INSECTS abrupto | piora em Electricity e INSECTS abrupto, igual nos demais |

Aumentar a sensibilidade troca custo por acurácia, mas **nunca reduz o custo**. A sensibilidade de um detector deveria ser escolhida em função do preço do retreino, algo que o detector não faz sozinho. A dispersão entre seeds também cresce: ADWIN δ=0,50 tem DP de 26,6 p.p. no excesso de custo em INSECTS abrupto, contra 0,8 p.p. de CARA-CT.

## Quando usar detectores de drift

| Situação | Recomendação |
|---|---|
| Retreino barato frente ao custo do erro | Detectores sensíveis (FHDDM, KSWIN, ADWIN δ=0,50) são competitivos (de 3% a 21% acima do Oracle no regime barato do UPF) e simples de operar |
| Retreino caro ou orçamento de retreinos limitado | Usar uma política sensível a custo; detectores chegam a custar 2× (UPF) ou 10× (CARA) o Oracle |
| Prioridade absoluta para acurácia | Detectores entregam a maior acurácia em todas as campanhas |
| Conceitos recorrentes | Evitar disparar retreinos a cada queda: ADWIN custa 541% acima do Oracle em INSECTS recorrente (CARA) |
| Monitoramento | Os alarmes coincidem com as mudanças reais e são um bom **sinal de entrada** para uma decisão que também considere o preço |

## Principais conclusões

1. **Detectores de drift detectam bem e decidem mal.** Os alarmes coincidem com as mudanças, mas a frequência de retreino não se ajusta ao preço.
2. **Nenhum detector, em nenhuma campanha, supera a melhor política sensível a custo em custo médio**, embora todos ganhem acurácia.
3. **O erro é para os dois lados:** os detectores retreinam pouco quando retreinar é barato e demais quando é caro.
4. **No UPF, FHDDM δ=0,05 é o detector mais equilibrado**; no CARA, nenhum detector fica abaixo de 58% de excesso médio.
5. **Mais sensibilidade compra acurácia e nunca reduz custo.**
