# 3. Qualidade preditiva

[← Custo total](02-Custo-Total.md) · [Índice](README.md) · [Próximo: retreinamentos e esforço →](04-Retreinamentos-e-Esforco.md)

Custo e acurácia são objetivos diferentes. Uma política pode acertar mais e ainda assim custar mais, se retreinar com frequência demais para o preço cobrado. Este relatório compara a **acurácia média do modelo implantado** e mostra o que cada política obtém em acurácia em troca do que paga em custo.

## Acurácia por política

![Acurácia por fluxo e protocolo](figuras/02-qualidade/acuracia-por-fluxo.svg)

**Protocolo CARA: acurácia média na grade κ**

| Política | Electricity | Airlines | INSECTS abrupto | INSECTS recorrente |
|---|---:|---:|---:|---:|
| Oracle | 73,3% | **62,9%** | 77,2% | 68,2% |
| CARA-T | 69,6% | 60,7% | 72,2% | 59,3% |
| CARA-CT | 67,6% | 61,0% | 72,7% | 64,2% |
| CARA-P | 69,7% | 60,7% | 68,2% | 65,8% |
| Markov | 62,8% | 59,0% | 60,0% | 67,4% |
| Congelado | 62,0% | 53,6% | 28,9% | 67,7% |
| ADWIN | **73,4%** | 62,1% | **77,9%** | **72,5%** |
| DDM | 72,4% | 60,9% | 72,2% | 70,6% |

**Protocolo UPF: acurácia média na grade α**

| Política | Electricity | Airlines | INSECTS abrupto | INSECTS recorrente |
|---|---:|---:|---:|---:|
| Oracle | 70,5% | 61,4% | 72,1% | 70,7% |
| UPF | 65,9% | 60,8% | 61,0% | 62,8% |
| CARA-T | 64,7% | 62,4% | 63,7% | 67,3% |
| CARA-CT | 64,7% | 62,5% | 62,8% | 67,1% |
| CARA-P | 66,9% | 63,1% | 65,1% | 66,4% |
| ADWIN δ=0,05 | 67,2% | 61,0% | 75,7% | 70,1% |
| ADWIN δ=0,50 | 75,4% | 61,7% | **77,4%** | 71,4% |
| FHDDM δ=0,05 | 76,1% | 62,1% | 73,5% | 70,5% |
| FHDDM δ=0,50 | 77,8% | **64,0%** | 72,5% | 71,0% |
| KSWIN α=0,05 | 77,0% | 63,5% | 76,8% | **71,5%** |
| KSWIN α=0,50 | **78,4%** | 63,5% | 76,2% | **71,5%** |

Os DPs entre seeds ficam em até 1,2 p.p. no protocolo CARA, exceto CARA-T e DDM em Electricity (2,5 e 2,6 p.p.). No UPF chegam a 6,0 p.p. (FHDDM δ=0,05 em INSECTS abrupto), porque cada seed vê uma janela diferente do fluxo (valores completos em `dados/metricas-normalizadas.csv`).

### Padrões

- **Detectores de drift lideram em acurácia nos dois protocolos.** Estão no topo em todas as oito campanhas: ADWIN no CARA; KSWIN, FHDDM e ADWIN δ=0,50 no UPF.
- **As políticas sensíveis a custo ficam no meio.** No protocolo CARA, CARA-T fica de 2,2 a 9,0 p.p. abaixo do Oracle. No UPF, de 8,4 p.p. abaixo (INSECTS abrupto) a 1,0 p.p. acima (Airlines).
- **UPF tem a menor acurácia em três dos quatro fluxos do protocolo UPF** (Airlines, INSECTS abrupto e INSECTS recorrente). Retreina pouco: em média, de 7,5% a 16,7% dos lotes online, contra 12,9% a 41,7% do Oracle.
- **A amplitude entre a melhor e a pior política depende do fluxo.** Em Airlines todas as políticas adaptativas ficam numa faixa de 4 p.p. nos dois protocolos. Em INSECTS abrupto (CARA), a amplitude chega a 49 p.p., com o Congelado em 28,9%.

## Diferença para o Oracle

![Diferença de acurácia para o Oracle](figuras/02-qualidade/diferenca-de-acuracia-para-o-oracle.svg)

O Oracle minimiza **custo**, não erro. Por isso, políticas que retreinam mais podem superá-lo em acurácia:

- **No CARA, ADWIN supera o Oracle em três fluxos**: +0,1 p.p. em Electricity, +0,7 p.p. em INSECTS abrupto e +4,3 p.p. em INSECTS recorrente. DDM supera em INSECTS recorrente (+2,4 p.p.).
- **No UPF, os detectores sensíveis superam o Oracle em Electricity** em até +8,0 p.p. (KSWIN α=0,50). O Oracle desse fluxo retreina pouco na metade superior da grade α, onde retreinar não compensa.
- **As maiores perdas vêm de não retreinar**: o Congelado perde 48,3 p.p. em INSECTS abrupto e Markov, 17,1 p.p. Em INSECTS recorrente, porém, os dois perdem menos de 1 p.p.

## Acurácia contra custo

![Fronteira custo × acurácia](figuras/02-qualidade/fronteira-custo-acuracia.svg)

Cada ponto posiciona uma política pelo excesso de custo (eixo x, log) e pela acurácia (eixo y). O canto superior esquerdo (barato e preciso) é ocupado só pelo Oracle. As políticas implantáveis formam uma fronteira de compromisso:

| Campanha | Política mais barata | Política mais precisa | Ganho de acurácia | Custo da mais precisa ÷ custo da mais barata |
|---|---|---|---:|---:|
| CARA · Electricity | CARA-T (7,8%; 69,6%) | ADWIN (262,3%; 73,4%) | +3,8 p.p. | 3,4× |
| CARA · Airlines | CARA-CT (4,7%; 61,0%) | ADWIN (96,8%; 62,1%) | +1,1 p.p. | 1,9× |
| CARA · INSECTS abrupto | CARA-T (19,8%; 72,2%) | ADWIN (58,5%; 77,9%) | +5,7 p.p. | 1,3× |
| CARA · INSECTS recorrente | Markov (2,1%; 67,4%) | ADWIN (541,3%; 72,5%) | +5,1 p.p. | 6,3× |
| UPF · Electricity | UPF (9,7%; 65,9%) | KSWIN α=0,50 (41,1%; 78,4%) | +12,5 p.p. | 1,3× |
| UPF · Airlines | UPF (0,9%; 60,8%) | FHDDM δ=0,50 (33,2%; 64,0%) | +3,2 p.p. | 1,3× |
| UPF · INSECTS abrupto | CARA-CT (11,5%; 62,8%) | ADWIN δ=0,50 (53,4%; 77,4%) | +14,6 p.p. | 1,4× |
| UPF · INSECTS recorrente | CARA-CT (5,1%; 67,1%) | KSWIN (11,5%; 71,5%) | +4,4 p.p. | 1,06× |

A razão de custo é `(1 + excesso da mais precisa) ÷ (1 + excesso da mais barata)`.

- **No protocolo CARA, a acurácia extra é cara.** ADWIN ganha de 1,1 a 5,7 p.p. sobre a política mais barata, pagando de 1,3× a 6,3× o custo.
- **No protocolo UPF, a acurácia extra é relativamente barata.** Os detectores ganham de 3 a 15 p.p. por 1,06× a 1,4× o custo. Com 8 lotes online, o preço acumulado dos retreinos extras é menor em relação ao erro que eles evitam.
- **INSECTS recorrente no UPF é o caso mais equilibrado:** KSWIN ganha 4,4 p.p. pagando só 6% a mais que CARA-CT.

## Principais conclusões

1. **Maximizar acurácia e minimizar custo levam a políticas diferentes.** Os detectores de drift ficam no topo da acurácia em todas as campanhas e nunca no topo do custo.
2. **O Oracle não é um teto de acurácia.** Políticas que retreinam mais o superam em até 8 p.p.
3. **O preço da acurácia extra varia muito.** No protocolo CARA, ganhar 4 a 6 p.p. pode custar de 1,3× a 6× mais; no UPF, ganhar 3 a 15 p.p. custa no máximo 1,4×.
4. **UPF prioriza economia de retreinos** e tem a menor acurácia do protocolo UPF em três fluxos.
5. **Na escolha prática,** o preço real de um retreino determina se a acurácia extra dos detectores vale a pena ([relatório 6](06-Preco-do-Retreino-e-Regimes.md)).
