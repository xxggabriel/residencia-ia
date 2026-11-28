# 2. Custo total

[← Desenho experimental](01-Desenho-Experimental-e-Metricas.md) · [Índice](README.md) · [Próximo: qualidade preditiva →](03-Qualidade-Preditiva.md)

O objetivo de uma política de retreino é minimizar o custo total: os erros cometidos pelo modelo implantado mais o preço pago a cada retreino. Este relatório compara esse custo entre todas as políticas, nos dois protocolos, usando o **excesso de custo sobre o Oracle**: quanto cada política gasta a mais que o melhor cronograma possível, em média sobre a grade de preços.

## Visão por campanha

![Excesso de custo por fluxo e protocolo](figuras/01-custo/excesso-de-custo-por-fluxo.svg)

**Protocolo CARA: excesso de custo sobre o Oracle (média ± DP; igual ao SCPE)**

| Política | Electricity | Airlines | INSECTS abrupto | INSECTS recorrente |
|---|---:|---:|---:|---:|
| CARA-T | **7,8% ± 1,4** | 5,2% ± 0,4 | **19,8% ± 1,5** | 91,7% ± 2,5 |
| CARA-CT | 48,5% ± 14,3 | **4,7% ± 0,2** | 20,3% ± 0,9 | 75,1% ± 1,1 |
| CARA-P | 63,3% ± 1,7 | 5,1% ± 0,4 | 34,8% ± 0,3 | 79,8% ± 0,3 |
| Markov | 16,3% ± 2,6 | 8,0% ± 0,3 | 57,2% ± 0,3 | **2,1% ± 0,0** |
| Congelado | 22,7% ± 3,0 | 168,1% ± 1,1 | 357,4% ± 2,9 | 3,8% ± 0,0 |
| ADWIN | 262,3% ± 35,1 | 96,8% ± 2,2 | 58,5% ± 3,0 | 541,3% ± 65,3 |
| DDM | 123,0% ± 19,4 | 119,9% ± 6,5 | 72,0% ± 6,6 | 246,7% ± 17,7 |

**Protocolo UPF: excesso de custo sobre o Oracle (média ± DP)**

| Política | Electricity | Airlines | INSECTS abrupto | INSECTS recorrente |
|---|---:|---:|---:|---:|
| UPF | **9,7% ± 4,0** | **0,9% ± 0,4** | 17,1% ± 2,5 | 14,0% ± 2,3 |
| CARA-T | 9,9% ± 3,7 | 5,7% ± 1,7 | 12,0% ± 0,3 | 5,6% ± 0,2 |
| CARA-CT | 9,9% ± 3,7 | 6,5% ± 2,0 | **11,5% ± 0,8** | **5,1% ± 0,6** |
| CARA-P | 21,0% ± 5,2 | 13,8% ± 2,5 | 21,8% ± 2,0 | 10,6% ± 0,8 |
| ADWIN δ=0,05 | 26,8% ± 8,5 | 7,6% ± 10,7 | 32,7% ± 11,4 | 11,4% ± 5,1 |
| ADWIN δ=0,50 | 39,6% ± 11,5 | 13,3% ± 6,7 | 53,4% ± 26,6 | 13,8% ± 1,0 |
| FHDDM δ=0,05 | 26,0% ± 5,6 | 19,6% ± 8,6 | 26,0% ± 9,1 | 10,0% ± 4,0 |
| FHDDM δ=0,50 | 37,5% ± 3,8 | 33,2% ± 5,5 | 35,8% ± 5,1 | 10,8% ± 4,6 |
| KSWIN α=0,05 | 28,6% ± 7,2 | 38,0% ± 3,9 | 42,1% ± 16,1 | 11,5% ± 3,4 |
| KSWIN α=0,50 | 41,1% ± 3,7 | 38,0% ± 3,9 | 50,6% ± 1,3 | 11,5% ± 3,4 |

### O que os números mostram

- **Políticas sensíveis a custo lideram em sete das oito campanhas.** A exceção é INSECTS recorrente no protocolo CARA, onde Markov e o Congelado vencem porque retreinar quase nunca compensa (seção [INSECTS recorrente](#insects-recorrente-o-caso-em-que-não-retreinar-é-o-melhor)).
- **Os detectores de drift nunca são a opção mais barata.** O melhor detector de cada campanha custa de 1,05× (FHDDM δ=0,05 em INSECTS recorrente, UPF) a 2,07× (DDM em Electricity, CARA) o custo da melhor política sensível a custo. No protocolo CARA, ADWIN e DDM ficam sempre acima de 58% de excesso.
- **No protocolo UPF, as diferenças são menores.** Com só 8 lotes online e uma grade de 10 preços, os detectores ficam de 8% a 53% acima do Oracle, contra 58% a 541% no CARA. Ainda assim, a ordem se mantém: as políticas sensíveis a custo ficam à frente.
- **A variação entre seeds é maior no UPF**, porque cada seed observa uma janela diferente do fluxo. ADWIN δ=0,05 em Airlines tem DP de 10,7 p.p. sobre uma média de 7,6%; ADWIN δ=0,50 em INSECTS abrupto, de 26,6 p.p. sobre 53,4%. Diferenças menores que cerca de 5 p.p. no UPF não sustentam uma ordenação firme.

## Quem vence em cada ponto da grade

![Vitórias na grade de preços](figuras/01-custo/vitorias-na-grade-de-precos.svg)

A média esconde em que faixa de preço cada política se destaca. A figura conta em que fração da grade cada política obtém o menor custo médio. Empates contam para todas as políticas empatadas: por exemplo, quando todas as políticas sensíveis a custo retreinam em todo lote no preço mínimo, ou quando todas param de retreinar no preço máximo.

| Campanha | Fração da grade com menor custo (empates incluídos) |
|---|---|
| CARA · Electricity | CARA-T **82%**, Markov 16%, Congelado 11%, CARA-CT 2% |
| CARA · Airlines | CARA-T **44%**, CARA-P 41%, Markov 36%, CARA-CT 30%, DDM 29% |
| CARA · INSECTS abrupto | CARA-T **40%**, CARA-CT 28%, Markov 26%, DDM 9%, CARA-P 8%, ADWIN 4% |
| CARA · INSECTS recorrente | Congelado **95%**, Markov 92%, CARA-T 4%, CARA-CT 4%, CARA-P 1%, DDM 1% |
| UPF · Electricity | CARA-T / CARA-CT **70%**, UPF 60%, FHDDM δ=0,05 20%, KSWIN α=0,50 10% |
| UPF · Airlines | UPF **80%**, CARA-T 70%, CARA-CT 60%, ADWIN δ=0,50 10% |
| UPF · INSECTS abrupto | CARA-T / CARA-CT **60%**, UPF 50%, FHDDM δ=0,05 20%, CARA-P 10%, KSWIN α=0,05 10% |
| UPF · INSECTS recorrente | CARA-T / CARA-CT **60%**, FHDDM δ=0,05 40%, UPF 0% |

- **CARA-T é a política que vence com mais frequência** em seis das oito campanhas (sozinha ou empatada).
- **Os detectores só vencem em faixas estreitas da grade**: DDM no extremo superior de κ em Airlines (κ ≥ 367); no UPF, KSWIN e ADWIN δ=0,50 no segundo valor de α e FHDDM δ=0,05 entre 22% e 67% de α_max. São os pontos em que a frequência fixa de alarmes coincide com a frequência ótima ([relatório 5](05-Deteccao-de-Drift.md)).
- **UPF não vence em nenhum ponto da grade em INSECTS recorrente.** No regime barato, retreina bem menos que o necessário ([relatório 6](06-Preco-do-Retreino-e-Regimes.md)).

## A mesma política nos dois protocolos

![Políticas CARA nos dois protocolos](figuras/01-custo/politicas-cara-nos-dois-protocolos.svg)

CARA-T, CARA-CT e CARA-P foram avaliadas nos dois protocolos. A figura compara, para cada uma, o excesso de custo, a diferença de acurácia para o Oracle e a frequência de retreino relativa à do Oracle.

| Política | Electricity (CARA → UPF) | Airlines | INSECTS abrupto | INSECTS recorrente |
|---|---|---|---|---|
| CARA-T | 7,8% → 9,9% | 5,2% → 5,7% | 19,8% → 12,0% | **91,7% → 5,6%** |
| CARA-CT | 48,5% → 9,9% | 4,7% → 6,5% | 20,3% → 11,5% | **75,1% → 5,1%** |
| CARA-P | 63,3% → 21,0% | 5,1% → 13,8% | 34,8% → 21,8% | 79,8% → 10,6% |

- **Em Electricity e Airlines, CARA-T tem custo parecido nos dois protocolos** (diferença de até 2 p.p.).
- **Em INSECTS recorrente, a mesma política vai do pior ao melhor desempenho.** No protocolo CARA, o fluxo completo tem longos trechos em que o conceito inicial volta, e o Oracle retreina em só 2,7% dos lotes; CARA-T retreina 3,5× mais. No UPF, cada seed vê uma janela de 15 lotes, onde o Oracle retreina em 42% dos lotes; aí a propensão de CARA-T a retreinar é adequada (taxa de 45%).
- **CARA-P perde mais no UPF** em Airlines (5,1% → 13,8%): com só 8 lotes online, o período ajustado na fase offline tem pouca margem para se encaixar no cronograma ótimo.

A lição é que **o desempenho de uma política depende tanto do fluxo quanto da escala de tempo da decisão**. A mesma regra de limiar funciona quando o horizonte de decisão é curto e as mudanças são persistentes dentro dele, e falha quando os conceitos voltam depois de longos intervalos.

## INSECTS recorrente: o caso em que não retreinar é o melhor

No protocolo CARA, o Oracle de INSECTS recorrente retreina em média só **2,0 vezes** em 75 lotes e **nenhuma vez** a partir de κ ≈ 630 (86 dos 99 valores da grade). O modelo treinado no último lote offline continua tão bom quanto qualquer modelo mais recente, porque o conceito em que foi treinado volta a dominar o fluxo.

- **Markov** usa o próprio κ como limiar, para de retreinar cedo e fica 2,1% acima do Oracle.
- **O Congelado** já está no cronograma ótimo na maior parte da grade (3,8%).
- **As variantes CARA** ajustam limiares na fase offline (lotes 0–24), em que retreinar compensava, e continuam retreinando cerca de 7 vezes por execução. Pagam o preço dos retreinos e ainda perdem acurácia, porque os modelos treinados durante as quedas transitórias generalizam pior quando o conceito antigo volta ([relatório 7](07-Evolucao-Temporal-e-Obsolescencia.md#insects-recorrente-no-protocolo-cara)).

## Métrica oficial do UPF: AUC do custo combinado

![AUC do custo no UPF](figuras/01-custo/upf-auc-do-custo.svg)

O artigo UPF resume cada política pela área sob a curva de custo na grade α. A ordem coincide com a do excesso de custo na maior parte das posições:

| Fluxo | 1º (fora o Oracle) | 2º | 3º | Melhor detector |
|---|---|---|---|---|
| Electricity | UPF 2,866 (+7,1%) | CARA-T / CARA-CT 2,900 (+8,4%) | — | ADWIN δ=0,05 3,127 (+16,8%) |
| Airlines | UPF 2,210 (+0,7%) | CARA-T 2,334 (+6,3%) | ADWIN δ=0,05 2,345 (+6,8%) | ADWIN δ=0,05 |
| INSECTS abrupto | CARA-CT 3,797 (+12,6%) | CARA-T 3,815 (+13,1%) | UPF 3,898 (+15,6%) | FHDDM δ=0,05 4,230 (+25,4%) |
| INSECTS recorrente | CARA-CT 1,157 (+5,8%) | CARA-T 1,163 (+6,3%) | FHDDM δ=0,05 1,191 (+8,9%) | FHDDM δ=0,05 |

Entre parênteses, o excesso da AUC em relação à AUC do Oracle. Em INSECTS recorrente, UPF tem a maior AUC entre as 10 políticas implantáveis (1,246, +13,9%).

## Principais conclusões

1. **CARA-T e CARA-CT são as escolhas mais seguras para minimizar custo:** ficam entre as três mais baratas em sete das oito campanhas.
2. **UPF é a melhor política em Electricity e Airlines no protocolo UPF**, mas perde posições nos fluxos INSECTS.
3. **Detectores de drift nunca minimizam o custo médio**, em nenhum protocolo ou fluxo.
4. **Markov e o Congelado são referências indispensáveis:** quando retreinar raramente compensa, superam todas as políticas sofisticadas.
5. **O desempenho depende da escala de tempo:** a mesma política pode ser a melhor num horizonte curto e uma das piores no fluxo completo.
