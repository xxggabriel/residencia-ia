# 8. Comparação com os artigos de referência

[← Evolução temporal e obsolescência](07-Evolucao-Temporal-e-Obsolescencia.md) · [Índice](README.md) · [Próximo: síntese e recomendações →](09-Sintese-e-Recomendacoes.md)

As campanhas seguem os protocolos dos artigos *Cost-aware retraining for machine learning* (2024) e *When to retrain a machine learning model* (2025). Os dois artigos publicam resultados para Electricity e Airlines, o que permite comparar os valores observados com os publicados. Os valores de referência estão em `configs/contracts/published-reference-values.csv`, e o pareamento por política em `paper_comparison.csv` de cada campanha.

> **Natureza da comparação.** A comparação é descritiva. As execuções usam 3 seeds (o artigo CARA usa 5, o UPF usa 10), versões atuais das bibliotecas (scikit-learn, XGBoost) e, no UPF, janelas do fluxo sorteadas por seed. Diferenças de alguns pontos percentuais são esperadas mesmo com protocolo equivalente. O que se avalia é se **a ordem das políticas, a escala dos valores e as conclusões qualitativas** se mantêm.

## Visão geral

![Valores publicados × observados](figuras/07-artigos/publicado-vs-observado.svg)

![Concordância entre publicados e observados](figuras/07-artigos/concordancia.svg)

| Artigo | Fluxo | Métrica | Políticas | Spearman ρ | Diferença relativa absoluta média |
|---|---|---|---:|---:|---:|
| CARA (2024) | Electricity | SCPE | 7 | **1,00** | 19,8% |
| CARA (2024) | Airlines | SCPE | 7 | 0,96 | 13,8% |
| CARA (2024) | Electricity | Acurácia média | 8 | 0,90 | 2,0% |
| CARA (2024) | Airlines | Acurácia média | 8 | 0,93 | 1,2% |
| CARA (2024) | Electricity | Retreinamentos | 8 | **1,00** | 7,6% |
| CARA (2024) | Airlines | Retreinamentos | 8 | 0,95 | 18,0% |
| UPF (2025) | Electricity | AUC do custo | 11 | 0,90 | 10,7% |
| UPF (2025) | Airlines | AUC do custo | 11 | 0,90 | 5,1% |

- **A ordem das políticas se mantém.** A correlação de Spearman entre publicados e observados fica entre 0,90 e 1,00 em todas as combinações, e é perfeita para SCPE e retreinamentos em Electricity.
- **A escala se mantém.** A mediana da diferença relativa absoluta é de 6,1% nas 44 comparações do artigo CARA e de 6,8% nas 61 do artigo UPF; 59% e 66% delas, respectivamente, ficam a até 10% do valor publicado.
- **As maiores diferenças relativas ocorrem em valores pequenos.** O SCPE de Markov em Electricity é de 16,3% contra 11,0% publicado: diferença absoluta de 5,3 p.p., relativa de 48%.

## Artigo CARA (2024)

**SCPE (%) na grade κ**

| Política | Electricity: publicado | Electricity: observado | Δ | Airlines: publicado | Airlines: observado | Δ |
|---|---:|---:|---:|---:|---:|---:|
| CARA-T | 8,32 | 7,83 ± 1,41 | −5,9% | 6,11 | 5,20 ± 0,43 | −14,9% |
| CARA-CT | 40,32 | 48,54 ± 14,27 | +20,4% | 5,48 | 4,70 ± 0,22 | −14,2% |
| CARA-P | 64,07 | 63,27 ± 1,66 | −1,2% | 5,45 | 5,11 ± 0,36 | −6,2% |
| Markov | 11,01 | 16,30 ± 2,61 | +48,0% | 8,99 | 8,04 ± 0,32 | −10,5% |
| Congelado | 17,08 | 22,73 ± 2,96 | +33,1% | 141,13 | 168,15 ± 1,12 | +19,1% |
| ADWIN | 285,78 | 262,27 ± 35,05 | −8,2% | 86,41 | 96,77 ± 2,22 | +12,0% |
| DDM | 156,55 | 123,04 ± 19,35 | −21,4% | 99,95 | 119,89 ± 6,49 | +19,9% |

**Acurácia média**

| Política | Electricity: publicado | Electricity: observado | Δ | Airlines: publicado | Airlines: observado | Δ |
|---|---:|---:|---:|---:|---:|---:|
| Oracle | 0,710 | 0,733 ± 0,008 | +3,2% | 0,620 | 0,629 ± 0,002 | +1,4% |
| CARA-T | 0,680 | 0,696 ± 0,025 | +2,3% | 0,600 | 0,607 ± 0,002 | +1,2% |
| CARA-CT | 0,690 | 0,676 ± 0,004 | −2,0% | 0,600 | 0,610 ± 0,001 | +1,8% |
| CARA-P | 0,700 | 0,697 ± 0,001 | −0,5% | 0,600 | 0,607 ± 0,001 | +1,2% |
| Markov | 0,640 | 0,628 ± 0,011 | −1,9% | 0,580 | 0,590 ± 0,001 | +1,8% |
| Congelado | 0,640 | 0,620 ± 0,012 | −3,1% | 0,540 | 0,536 ± 0,001 | −0,7% |
| ADWIN | 0,720 | 0,734 ± 0,008 | +1,9% | 0,620 | 0,621 ± 0,001 | +0,2% |
| DDM | 0,730 | 0,724 ± 0,026 | −0,9% | 0,600 | 0,609 ± 0,003 | +1,4% |

**Retreinamentos médios**

| Política | Electricity: publicado | Electricity: observado | Δ | Airlines: publicado | Airlines: observado | Δ |
|---|---:|---:|---:|---:|---:|---:|
| Oracle | 2,36 | 2,32 ± 0,08 | −1,8% | 25,23 | 29,29 ± 0,04 | +16,1% |
| CARA-T | 2,39 | 2,34 ± 0,39 | −1,9% | 27,69 | 30,53 ± 0,28 | +10,3% |
| CARA-CT | 5,08 | 5,24 ± 0,68 | +3,1% | 25,29 | 29,01 ± 0,49 | +14,7% |
| CARA-P | 7,83 | 7,59 ± 0,11 | −3,1% | 24,43 | 27,37 ± 0,46 | +12,0% |
| Markov | 1,53 | 1,39 ± 0,01 | −8,9% | 23,12 | 26,85 ± 0,13 | +16,1% |
| ADWIN | 20,00 | 17,67 ± 2,31 | −11,7% | 24,00 | 22,33 ± 0,58 | −6,9% |
| DDM | 11,60 | 9,00 ± 1,73 | −22,4% | 10,60 | 5,33 ± 4,16 | −49,7% |

### Conclusões do artigo CARA que se confirmam

1. **CARA-T tem o menor SCPE em Electricity:** 7,8% observado contra 8,3% publicado, com CARA-CT e CARA-P bem atrás.
2. **Em Airlines, as três variantes CARA ficam praticamente empatadas,** entre 4,7% e 5,2% (5,5% a 6,1% publicado), à frente de Markov (8,0% contra 9,0%).
3. **Detectores de drift têm SCPE de uma a duas ordens de grandeza acima de CARA-T:** ADWIN fica em 262% em Electricity e 97% em Airlines (286% e 86% publicado).
4. **A frequência de retreino de CARA-T acompanha a do Oracle:** 2,34 contra 2,32 em Electricity (2,39 contra 2,36 publicado).

### Onde as diferenças se concentram

- **Airlines, retreinamentos:** todas as políticas sensíveis a custo retreinam de 10% a 16% mais que o publicado, inclusive o Oracle (29,3 contra 25,2). Como o Oracle é determinado só pela matriz de custos, esse deslocamento comum indica uma matriz de obsolescência ligeiramente diferente nesse fluxo, e não um comportamento diferente das políticas. O SCPE, que é relativo ao Oracle, fica *menor* que o publicado para as variantes CARA.
- **DDM em Airlines:** 5,3 ± 4,2 retreinos contra 10,6 publicado. O DP alto mostra que DDM é instável neste fluxo: o número de alarmes varia bastante entre seeds.
- **CARA-CT em Electricity:** SCPE de 48,5% ± 14,3 contra 40,3% publicado; o valor publicado fica dentro de um DP da média observada.
- **Congelado e Markov em Electricity:** SCPE de 33% a 48% acima do publicado, mas em valores absolutos pequenos (5 a 6 p.p.).

## Artigo UPF (2025)

**AUC do custo combinado na grade α**

| Política | Electricity: publicado | Electricity: observado | Δ | Airlines: publicado | Airlines: observado | Δ |
|---|---:|---:|---:|---:|---:|---:|
| Oracle | 2,422 | 2,676 ± 0,025 | +10,5% | 2,230 | 2,195 ± 0,013 | −1,6% |
| UPF | 2,578 | 2,866 ± 0,106 | +11,2% | 2,287 | 2,210 ± 0,015 | −3,4% |
| CARA-T | 2,720 | 2,900 ± 0,111 | +6,6% | 2,275 | 2,334 ± 0,052 | +2,6% |
| CARA-CT | 2,715 | 2,900 ± 0,111 | +6,8% | 2,290 | 2,355 ± 0,060 | +2,8% |
| CARA-P | 2,899 | 3,211 ± 0,158 | +10,8% | 2,406 | 2,509 ± 0,063 | +4,3% |
| ADWIN δ=0,05 | 2,810 | 3,127 ± 0,280 | +11,3% | 2,635 | 2,345 ± 0,228 | −11,0% |
| ADWIN δ=0,50 | 2,813 | 3,634 ± 0,439 | +29,2% | 2,715 | 2,471 ± 0,164 | −9,0% |
| FHDDM δ=0,05 | 3,152 | 3,244 ± 0,151 | +2,9% | 2,658 | 2,613 ± 0,192 | −1,7% |
| FHDDM δ=0,50 | 3,404 | 3,608 ± 0,137 | +6,0% | 2,708 | 2,917 ± 0,107 | +7,7% |
| KSWIN α=0,05 | 3,898 | 3,338 ± 0,157 | −14,4% | 3,230 | 3,023 ± 0,098 | −6,4% |
| KSWIN α=0,50 | 4,052 | 3,724 ± 0,070 | −8,1% | 3,204 | 3,023 ± 0,098 | −5,7% |

Em Electricity, a maioria das AUC observadas (7 de 11) fica de 6% a 12% acima das publicadas, **inclusive a do Oracle** (+10,5%). Um deslocamento comum ao Oracle indica que os trechos do fluxo observados aqui são, em média, mais difíceis, e não que as políticas se comportam de outro modo. Normalizando pelo Oracle, a vantagem de UPF praticamente coincide: 6,4% acima do Oracle no artigo e 7,1% aqui.

### Regimes barato e caro em Electricity

![UPF Electricity nos regimes](figuras/07-artigos/upf-electricity-regimes.svg)

| Política | Regime | Custo: publicado → observado | Retreinos: publicado → observado | Acurácia: publicado → observado |
|---|---|---|---|---|
| Oracle | barato | 1,93 → 1,91 | 5,6 → 7,3 | 0,83 → 0,85 |
| UPF | barato | 2,24 → 2,66 | 2,5 → 1,7 | 0,75 → 0,69 |
| CARA-T | barato | 2,73 → 3,00 | 0,33 → 0 | 0,66 → 0,63 |
| CARA-P | barato | 2,54 → 2,89 | 1,0 → 1,0 | 0,69 → 0,65 |
| ADWIN δ=0,50 | barato | 2,39 → 2,30 | 1,17 → 3,33 | 0,72 → 0,75 |
| Oracle | caro | 2,68 → 3,00 | 0 → 0 | 0,66 → 0,63 |
| UPF | caro | 2,69 → 3,00 | 0,1 → 0 | 0,68 → 0,63 |
| CARA-T / CARA-CT | caro | 2,78 → 3,00 | 0 → 0 | 0,65 → 0,63 |

- O **Oracle no regime barato** coincide com o publicado: custo de 1,91 contra 1,93 e acurácia de 0,85 contra 0,83.
- No **regime caro**, todas as políticas sensíveis a custo deixam de retreinar, como no artigo. O custo observado (3,00) é o erro do modelo inicial, de 0,2 a 0,3 acima do publicado.
- **UPF é mais conservador aqui que no artigo no regime barato:** 1,7 retreinos contra 2,5, com custo 19% maior. É a única divergência qualitativa relevante: no artigo, UPF fica 16% acima do Oracle nesse regime; aqui, 39%.

### Conclusões do artigo UPF que se confirmam

1. **UPF é a política implantável com menor AUC em Electricity** (2,866, contra 2,900 de CARA-T e CARA-CT), como no artigo (2,578 contra 2,715).
2. **Em Airlines, UPF e as variantes CARA ficam próximos do Oracle,** com excesso de 0,7% a 7,3% aqui e de 2,0% a 2,7% no artigo (UPF, CARA-T e CARA-CT). A ordem entre UPF e CARA-T se inverte: aqui UPF é melhor (2,210 contra 2,334); no artigo, CARA-T é marginalmente melhor (2,275 contra 2,287).
3. **KSWIN α=0,50 está entre as duas configurações mais caras nos dois fluxos,** no artigo e aqui.
4. **As configurações com sensibilidade 0,50 custam mais que as com 0,05** para ADWIN e FHDDM, nos dois fluxos e nos dois conjuntos de resultados.

## Principais conclusões

1. **As execuções reproduzem a ordem das políticas publicada nos dois artigos** (Spearman de 0,90 a 1,00) e a escala dos valores (mediana de 6% a 7% de diferença relativa).
2. **As conclusões centrais dos dois artigos se mantêm:** CARA-T é a melhor política em Electricity no protocolo CARA, UPF é a melhor em Electricity no protocolo UPF, e os detectores de drift ficam muito atrás em custo.
3. **Deslocamentos comuns ao Oracle**, como os retreinamentos em Airlines no CARA e a AUC em Electricity no UPF, refletem diferenças nas matrizes de custo, não nas políticas. As métricas relativas ao Oracle (SCPE, excesso de custo) são as mais estáveis para comparação.
4. **A única divergência qualitativa é a frequência de retreino do UPF no regime barato de Electricity**, mais baixa que a publicada. Isso é coerente com o comportamento conservador do UPF nas demais campanhas ([relatório 4](04-Retreinamentos-e-Esforco.md#quem-acerta-a-frequência)).
