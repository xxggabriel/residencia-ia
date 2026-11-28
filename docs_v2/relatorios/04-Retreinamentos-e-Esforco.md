# 4. Retreinamentos e esforço computacional

[← Qualidade preditiva](03-Qualidade-Preditiva.md) · [Índice](README.md) · [Próximo: detecção de drift →](05-Deteccao-de-Drift.md)

O número de retreinos é a alavanca que cada política controla. Retreinar pouco deixa o modelo envelhecer, e retreinar demais desperdiça custo e computação. Este relatório compara **com que frequência** cada política retreina, **como essa frequência responde ao preço** e **quanto tempo de treino** ela consome.

## Frequência de retreino comparada à do Oracle

![Taxa de retreino](figuras/03-retreinos-e-esforco/taxa-de-retreino.svg)

A taxa de retreino é a fração dos lotes online em que a política retreina, em média sobre a grade de preços. A taxa do Oracle é a referência: é a frequência que minimiza o custo naquela campanha.

**Protocolo CARA: lotes online com retreino (retreinos médios por execução entre parênteses)**

| Política | Electricity | Airlines | INSECTS abrupto | INSECTS recorrente |
|---|---:|---:|---:|---:|
| **Oracle** | **3,1% (2,3)** | **39,1% (29,3)** | **24,0% (18,0)** | **2,7% (2,0)** |
| CARA-T | 3,1% (2,3) | 40,7% (30,5) | 25,8% (19,3) | 9,5% (7,1) |
| CARA-CT | 7,0% (5,2) | 38,7% (29,0) | 25,5% (19,1) | 9,5% (7,1) |
| CARA-P | 10,1% (7,6) | 36,5% (27,4) | 24,5% (18,4) | 10,6% (8,0) |
| Markov | 1,9% (1,4) | 35,8% (26,9) | 19,2% (14,4) | 2,3% (1,7) |
| ADWIN | 23,6% (17,7) | 29,8% (22,3) | 33,3% (25,0) | 47,6% (35,7) |
| DDM | 12,0% (9,0) | 7,1% (5,3) | 12,4% (9,3) | 22,7% (17,0) |

**Protocolo UPF: lotes online com retreino (retreinos médios por execução entre parênteses)**

| Política | Electricity | Airlines | INSECTS abrupto | INSECTS recorrente |
|---|---:|---:|---:|---:|
| **Oracle** | **25,0% (2,0)** | **12,9% (1,0)** | **23,8% (1,9)** | **41,7% (3,3)** |
| UPF | 12,1% (1,0) | 7,5% (0,6) | 10,0% (0,8) | 16,7% (1,3) |
| CARA-T | 8,3% (0,7) | 33,8% (2,7) | 22,5% (1,8) | 44,6% (3,6) |
| CARA-CT | 8,3% (0,7) | 36,2% (2,9) | 18,3% (1,5) | 42,5% (3,4) |
| CARA-P | 20,0% (1,6) | 40,8% (3,3) | 22,5% (1,8) | 43,3% (3,5) |
| ADWIN δ=0,05 | 12,5% (1,0) | 8,3% (0,7) | 37,5% (3,0) | 41,7% (3,3) |
| ADWIN δ=0,50 | 41,7% (3,3) | 16,7% (1,3) | 54,2% (4,3) | 54,2% (4,3) |
| FHDDM δ=0,05 | 33,3% (2,7) | 25,0% (2,0) | 29,2% (2,3) | 41,7% (3,3) |
| FHDDM δ=0,50 | 45,8% (3,7) | 45,8% (3,7) | 33,3% (2,7) | 45,8% (3,7) |
| KSWIN α=0,05 | 37,5% (3,0) | 50,0% (4,0) | 45,8% (3,7) | 50,0% (4,0) |
| KSWIN α=0,50 | 50,0% (4,0) | 50,0% (4,0) | 50,0% (4,0) | 50,0% (4,0) |

### Quem acerta a frequência

- **CARA-T reproduz a frequência do Oracle** em Electricity (3,1% contra 3,1%), Airlines (40,7% contra 39,1%) e INSECTS abrupto (25,8% contra 24,0%) no protocolo CARA, e em INSECTS abrupto (22,5% contra 23,8%) e recorrente (44,6% contra 41,7%) no UPF. É por isso que tem custo baixo nessas campanhas.
- **UPF retreina menos que o Oracle em todas as campanhas**, de 0,4× a 0,6× a frequência ótima. É uma política conservadora.
- **ADWIN retreina demais quando o ótimo é raro:** 7,6× o Oracle em Electricity e 17,6× em INSECTS recorrente (CARA). Em Airlines, retreina *menos* que o Oracle (29,8% contra 39,1%), porque ali o ótimo é retreinar em quase todo lote enquanto o preço é baixo.
- **DDM é o detector mais conservador do CARA.** Em Airlines retreina 5,3 vezes contra 29,3 do Oracle, com DP de 4,2 entre seeds.
- **No UPF, os detectores ficam entre 8% e 54%** e as configurações com sensibilidade 0,50 sempre retreinam mais. KSWIN α=0,50 dispara em metade dos lotes nos quatro fluxos.
- **FHDDM δ=0,05 é o detector com frequência mais próxima do Oracle** na média das campanhas UPF (posição 0,19 no [perfil das políticas](README.md#principais-conclusões)).

## Frequência de retreino em função do preço

![Retreino ao longo da grade de preços](figuras/03-retreinos-e-esforco/retreino-vs-preco.svg)

- **As políticas sensíveis a custo reduzem a frequência em degraus à medida que o preço sobe**, acompanhando o Oracle. No CARA, partem de 100% dos lotes no preço mínimo (Airlines, INSECTS abrupto) e caem para menos de 10%.
- **Os detectores aparecem como linhas horizontais:** retreinam com a mesma frequência em todos os preços.
- **No UPF, CARA-T e CARA-CT erram a frequência de formas diferentes conforme o fluxo.** Em Electricity, param de retreinar já em 11% de α_max, enquanto o Oracle ainda retreina até 56%. Em Airlines, fazem o contrário: retreinam em mais de 90% dos lotes até 22% de α_max, quando o Oracle já retreina em 8% ou menos, e só param em 44%. Nos fluxos INSECTS, retreinam mais que o Oracle nos preços baixos e param antes dele: em 33% (abrupto) e 67% (recorrente) de α_max, enquanto o Oracle continua retreinando de 12% a 33% dos lotes até 89% da grade.
- **UPF cai rápido demais nos fluxos INSECTS:** em INSECTS recorrente, retreina em 21% dos lotes no segundo ponto da grade, quando o Oracle retreina em 79%.
- **Em INSECTS recorrente (CARA), Markov e o Oracle param de retreinar a partir de 10% e 14% da grade**, respectivamente, enquanto CARA-T e CARA-CT continuam retreinando em 3% a 11% dos lotes até quase o fim.

## Acurácia contra frequência de retreino

![Fronteira acurácia × retreino](figuras/03-retreinos-e-esforco/fronteira-acuracia-retreino.svg)

- **Mais retreinos geralmente trazem mais acurácia.** Nos dois protocolos, as políticas que retreinam em mais de 30% dos lotes ficam no topo da acurácia.
- **A relação satura.** No UPF, KSWIN α=0,50 retreina em 50% dos lotes e ganha só 1 a 3 p.p. de acurácia sobre FHDDM δ=0,05, que retreina em 25% a 42%.
- **INSECTS recorrente (CARA) é a exceção:** o Congelado (0% de retreinos) tem 67,7% de acurácia, mais que CARA-T (9,5% dos lotes, 59,3%). Retreinar no momento errado reduz a acurácia.

## Esforço computacional

![Esforço de treino](figuras/03-retreinos-e-esforco/esforco-de-treino.svg)

O tempo de treino acumulado mede o custo computacional real de cada política. Os eventos de retreino são registrados no κ mediano (CARA) e no regime barato (UPF).

| Campanha | Tempo por ajuste | Maior tempo acumulado | CARA-T | UPF |
|---|---:|---|---|---|
| CARA · Electricity (408 amostras) | ≈ 0,2 s | ADWIN 3,6 s (17,7 retreinos) | 0,2 s (1,0) | — |
| CARA · Airlines (4.855) | ≈ 1,4–1,6 s | ADWIN 34,7 s (22,3) | 13,6 s (10,0) | — |
| CARA · INSECTS abrupto (3.198) | ≈ 1,8 s | ADWIN 44,6 s (25,0) | 21,3 s (12,0) | — |
| CARA · INSECTS recorrente (4.068) | ≈ 2,0 s | ADWIN 71,5 s (35,7) | 9,1 s (4,7) | — |
| UPF · Electricity (2.000) | ≈ 0,07 s | Oracle 0,5 s (7,3) | 0 s (0) | 0,1 s (1,7) |
| UPF · Airlines (3.000) | ≈ 0,08 s | CARA-CT 0,6 s (7,7) | 0,6 s (7,3) | 0,05 s (0,7) |
| UPF · INSECTS abrupto (10.000) | ≈ 3,1 s | CARA-T 18,6 s (6,0) | 18,6 s (6,0) | 3,8 s (1,3) |
| UPF · INSECTS recorrente (10.000) | ≈ 3,2 s | CARA-T / CARA-CT 25,8 s (8,0) | 25,8 s (8,0) | 5,5 s (1,7) |

- **Dentro de cada campanha, o tempo por ajuste é praticamente constante**, porque todas as políticas treinam com os dados de um lote. O esforço total é proporcional ao número de retreinos.
- **No CARA, ADWIN é sempre a política mais custosa** e consome de 2,1× (INSECTS abrupto) a 18× (Electricity) o tempo de treino de CARA-T no κ mediano.
- **No regime barato do UPF, as políticas CARA são as mais custosas** nos fluxos INSECTS, porque retreinam em quase todo lote, como o Oracle. UPF consome de 4× a 5× menos tempo que CARA-T nesses fluxos, ao custo de menor acurácia.
- **A escala absoluta é pequena:** mesmo no pior caso, o tempo de treino por execução fica em 72 s (ADWIN, INSECTS recorrente, CARA). O custo de retreino relevante em produção (dados, validação, implantação) é o que o preço κ ou α representa.

## Principais conclusões

1. **CARA-T é a política que mais vezes acerta a frequência ótima de retreino**, nos dois protocolos.
2. **UPF retreina sistematicamente menos que o ótimo** (de 0,4× a 0,6× o Oracle), o que reduz esforço e acurácia.
3. **Detectores de drift têm frequência fixa**, que só coincide com a ótima por acaso, e retreinam até 17,6× mais que o necessário.
4. **Mais retreinos tendem a dar mais acurácia, com saturação**, e podem prejudicar quando os conceitos são recorrentes.
5. **O esforço computacional acompanha o número de retreinos**: escolher a política certa reduz o tempo de treino em até uma ordem de grandeza.
