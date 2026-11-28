# 6. Preço do retreino e regimes

[← Detecção de drift](05-Deteccao-de-Drift.md) · [Índice](README.md) · [Próximo: evolução temporal e obsolescência →](07-Evolucao-Temporal-e-Obsolescencia.md)

O preço de um retreino (κ no CARA, α no UPF) representa tudo o que retreinar custa em produção: dados rotulados, computação, validação e implantação. Ele é o fator que mais muda a ordem das políticas. Este relatório mostra como o excesso de custo e a frequência de retreino variam ao longo da grade de preços e compara dois extremos: o **regime barato** (10% do preço máximo da grade) e o **regime caro** (90%).

## Excesso de custo ao longo da grade

![Excesso de custo ao longo da grade](figuras/05-precos-e-regimes/excesso-vs-preco.svg)

O eixo x normaliza o preço pelo máximo da grade, para comparar os dois protocolos na mesma escala.

**Protocolo CARA**

- **Preço baixo (início da grade):** retreinar em quase todo lote é ótimo. As políticas sensíveis a custo e Markov aprendem isso na fase offline e chegam a excesso zero. O Congelado e os detectores ficam muito acima, porque retreinam pouco quando retreinar é praticamente grátis. Em Airlines, todas as políticas sensíveis a custo empatam com o Oracle até cerca de 30% da grade.
- **Preço intermediário:** é a faixa que separa as políticas. Em Electricity, CARA-T fica quase sempre entre 1% e 30%, enquanto CARA-CT e CARA-P sobem para 50% a 90%. Em INSECTS abrupto, as três variantes CARA ficam abaixo de Markov a partir de cerca de metade da grade.
- **Preço alto (fim da grade):** os detectores pioram continuamente, porque continuam retreinando com a mesma frequência enquanto cada retreino fica mais caro. O Congelado e Markov convergem para o Oracle em Electricity e INSECTS recorrente, onde não retreinar passa a ser ótimo.

**Protocolo UPF**

- **Preço baixo:** UPF fica de 28% a 40% acima do Oracle nos fluxos Electricity e INSECTS, por retreinar pouco. Os detectores ficam de 3% a 21% acima (exceto ADWIN δ=0,05 em Electricity, 43%).
- **Preço alto:** UPF, CARA-T e CARA-CT param de retreinar e convergem para o Oracle, com excesso de 0% a 4%. Os detectores sobem para 11% a 105%.
- **CARA-T e CARA-CT têm um pico de excesso no meio da grade em Airlines** (cerca de 30% em 33% de α_max): continuam retreinando em quase todo lote quando o Oracle já parou, e só depois param.

## Regimes barato e caro

![Excesso nos regimes barato e caro](figuras/05-precos-e-regimes/excesso-nos-regimes.svg)

No UPF, os regimes são os registrados pela campanha (α = 10% e 90% de α_max). No CARA, são os valores de κ da grade mais próximos de 10% e 90% de κ_max (10º e 89º valores).

**Excesso de custo sobre o Oracle: regime barato → regime caro**

| Política | Electricity | Airlines | INSECTS abrupto | INSECTS recorrente |
|---|---|---|---|---|
| *Protocolo CARA* | | | | |
| CARA-T | 22,9% → **0,5%** | **0,0%** → 10,7% | 0,1% → 28,6% | 26,5% → 165,9% |
| CARA-CT | **21,6%** → 45,9% | **0,0%** → 8,2% | 0,2% → 28,2% | 20,1% → 131,7% |
| CARA-P | 26,0% → 46,6% | **0,0%** → 9,7% | 0,2% → 46,1% | 32,7% → 58,4% |
| Markov | 46,9% → 1,5% | **0,0%** → 16,3% | **0,0%** → 153,3% | **0,9%** → **0,0%** |
| Congelado | 46,9% → 1,5% | 355,5% → 16,3% | 519,8% → 153,3% | **0,9%** → **0,0%** |
| ADWIN | 66,8% → 406,9% | 188,8% → 33,4% | 41,3% → 67,0% | 88,7% → 924,9% |
| DDM | 28,0% → 192,6% | 262,4% → **7,1%** | 104,5% → **26,0%** | 32,7% → 425,3% |
| *Protocolo UPF* | | | | |
| UPF | 39,7% → **0,0%** | 4,4% → **0,0%** | 27,6% → **2,5%** | 30,1% → 4,1% |
| CARA-T | 57,6% → **0,0%** | 11,5% → **0,0%** | 9,8% → **2,5%** | **0,5%** → **2,1%** |
| CARA-CT | 50,0% → **0,0%** | 12,8% → **0,0%** | 8,9% → **2,5%** | **0,5%** → **2,1%** |
| CARA-P | 52,2% → 23,2% | 10,9% → 25,0% | 10,5% → 25,4% | 1,8% → 11,0% |
| ADWIN δ=0,05 | 42,9% → 17,2% | **2,7%** → 16,9% | 8,0% → 54,1% | 12,9% → 12,1% |
| ADWIN δ=0,50 | 20,7% → 65,4% | 3,1% → 34,3% | 8,8% → 92,8% | 9,7% → 19,7% |
| FHDDM δ=0,05 | 14,2% → 44,2% | 4,2% → 52,1% | 11,8% → 37,7% | 11,2% → 11,0% |
| FHDDM δ=0,50 | 12,4% → 69,6% | 4,8% → 94,8% | 17,9% → 50,9% | 10,1% → 13,5% |
| KSWIN α=0,05 | 12,0% → 51,7% | 6,9% → 105,3% | **7,2%** → 72,7% | 8,9% → 15,9% |
| KSWIN α=0,50 | **11,5%** → 77,8% | 6,9% → 105,3% | 11,7% → 84,9% | 8,9% → 15,9% |

Em negrito, o menor excesso de cada coluna e regime dentro de cada protocolo.

### Leitura dos regimes

- **No regime caro, as políticas sensíveis a custo vencem.** No UPF, UPF, CARA-T e CARA-CT ficam no máximo 4% acima do Oracle nos quatro fluxos; no CARA, CARA-T fica a 0,5% em Electricity. Os detectores pagam até 105% (UPF) e 925% (CARA) a mais.
- **No regime barato, o quadro depende do protocolo.** No UPF, os detectores sensíveis estão entre os mais baratos em Electricity (KSWIN α=0,50, 11,5%) e INSECTS abrupto (KSWIN α=0,05, 7,2%), enquanto o UPF fica de 28% a 40% acima. No CARA, o regime barato pede retreinar em 96% a 99% dos lotes em Airlines e INSECTS abrupto: as políticas sensíveis a custo fazem isso e empatam com o Oracle, enquanto ADWIN e DDM, com taxas fixas de 7% a 33%, ficam de 41% a 262% acima.
- **DDM é o caso do relógio parado.** Em Airlines e INSECTS abrupto (CARA), seus poucos alarmes coincidem com o ótimo do regime caro: fica com 7,1% e 26,0% de excesso, entre os melhores. No regime barato desses mesmos fluxos, é o pior ou o segundo pior.
- **CARA-T nem sempre se ajusta.** No UPF, não retreina em Electricity mesmo no regime barato (57,6% de excesso). No CARA, em INSECTS recorrente, retreina demais no regime caro (165,9%).

## Frequência de retreino nos dois regimes

![Retreino nos regimes barato e caro](figuras/05-precos-e-regimes/retreino-nos-regimes.svg)

| Política | Comportamento entre os regimes |
|---|---|
| Oracle | Cai de 92% para 0% (UPF Electricity) e de 99% para 3% (CARA Airlines). É a referência de quanto a frequência deveria mudar |
| CARA-T e CARA-CT | Acompanham a queda do Oracle na maioria das campanhas: de 62% a 100% para 0% (UPF Airlines e INSECTS) e de 98% a 99% para 1% a 6% (CARA Airlines e INSECTS abrupto) |
| UPF | Varia pouco: de 8% a 21% no regime barato para 0% a 4% no caro, sempre abaixo do Oracle no barato |
| CARA-P | Cai, mas mantém ao menos um retreino no regime caro (12% dos lotes no UPF), porque o período máximo é limitado pela fase offline |
| Detectores | **Não mudam**: os dois pontos coincidem em todas as campanhas |

## Custo absoluto no protocolo UPF

![Custo combinado em função de α](figuras/05-precos-e-regimes/upf-custo-vs-alpha.svg)

Nas curvas de custo absoluto, a inclinação de cada reta é o número médio de retreinos. Os detectores e CARA-P crescem linearmente com α, porque o número de retreinos não muda com o preço. As políticas sensíveis a custo se achatam quando param de retreinar: o custo passa a ser só o erro do modelo inicial. Em Electricity, CARA-T se achata já em α ≈ 0,11, UPF em α ≈ 0,44 e o Oracle em α ≈ 0,67.

## Principais conclusões

1. **O preço do retreino é a variável que mais muda a ordem das políticas.** A mesma política pode ser a melhor num regime e a pior no outro (KSWIN α=0,50 em Electricity, DDM em Airlines).
2. **Políticas sensíveis a custo adaptam a frequência ao preço**; detectores não.
3. **No regime caro, UPF, CARA-T e CARA-CT são as escolhas seguras** (até 4% acima do Oracle no UPF).
4. **No regime barato, a política ideal retreina com frequência.** Detectores sensíveis são competitivos quando a frequência ótima é intermediária (UPF). Quando o ótimo é retreinar em quase todo lote (CARA), as políticas sensíveis a custo vencem.
5. **Conhecer o preço real do retreino é pré-requisito** para escolher a política.
