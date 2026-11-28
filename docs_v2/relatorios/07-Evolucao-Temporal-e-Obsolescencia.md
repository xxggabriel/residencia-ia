# 7. Evolução temporal e obsolescência

[← Preço do retreino e regimes](06-Preco-do-Retreino-e-Regimes.md) · [Índice](README.md) · [Próximo: comparação com os artigos →](08-Comparacao-com-Artigos.md)

Os relatórios anteriores usam médias sobre a grade de preços. Este relatório olha para **dentro do fluxo**: como a acurácia evolui lote a lote, onde cada política retreina e se a **obsolescência estimada**, sinal usado pelas políticas CARA, de fato antecipa o erro.

> **Escopo.** As trajetórias por lote (`batch_metrics.csv`) são registradas em um único ponto da grade: no protocolo CARA, o **κ mediano** de cada fluxo (κ = 37,4 em Electricity, 273,7 em Airlines, 201,0 em INSECTS abrupto e 2.251,5 em INSECTS recorrente); no protocolo UPF, o **regime barato**. São ilustrações de um preço típico, não médias sobre a grade.

## Trajetórias no protocolo CARA

![Trajetórias de acurácia no CARA](figuras/06-evolucao/trajetorias-cara.svg)

### Electricity

As políticas adaptativas oscilam entre 0,55 e 0,85, com quedas comuns por volta dos lotes 33, 50 e 70. Como as quedas acontecem nos mesmos lotes para todas as políticas, refletem mudanças de regime do mercado, não falhas de uma política. O Congelado e Markov (que não retreina no κ mediano) ficam a maior parte do tempo entre 0,52 e 0,72. CARA-T retreina uma única vez por execução e acompanha o Oracle de perto após o lote 75.

### Airlines

A acurácia de todas as políticas cai de cerca de 0,72 para 0,60 nos primeiros 15 lotes online e depois se estabiliza. O Congelado continua caindo até cerca de 0,45 no fim do fluxo. As políticas adaptativas ficam numa faixa estreita (0,58–0,64).

### INSECTS abrupto

Por volta do lote 35, uma mudança abrupta derruba o Congelado de 0,70 para menos de 0,20. Ele se recupera parcialmente entre os lotes 50 e 65 (cerca de 0,42), sinal de que parte do conceito original volta, e depois cai para cerca de 0,10. As políticas adaptativas retreinam logo após a mudança e voltam a 0,75–0,85. CARA-T concentra seus retreinos nos lotes 25–38, 55–63 e 68–79, as mesmas regiões em que o Oracle retreina.

### INSECTS recorrente no protocolo CARA

O fluxo tem duas quedas fortes, por volta dos lotes 35 e 68, com recuperação espontânea em seguida, porque o conceito anterior volta. Como o Oracle não retreina no κ mediano, sua trajetória coincide com a do Congelado. O comportamento de CARA-T explica o resultado ruim das variantes CARA neste fluxo:

1. No lote 34, durante a primeira queda, a obsolescência estimada sobe e CARA-T retreina.
2. O novo modelo aprende o conceito transitório. Quando o conceito original volta (lotes 40–65), ele fica de 10 a 25 p.p. abaixo do Congelado.
3. O padrão se repete após o retreino perto do lote 72: a acurácia de CARA-T cai para cerca de 0,45 por volta do lote 90, enquanto as demais políticas ficam acima de 0,75.

Com retreino baseado nos dados de um único lote, cada retreino durante uma queda transitória **descarta** o conhecimento do conceito que vai voltar.

## Trajetórias no protocolo UPF

![Trajetórias de acurácia no UPF](figuras/06-evolucao/trajetorias-upf.svg)

As trajetórias do UPF têm só 8 pontos, e cada seed observa uma janela diferente do fluxo, por isso as curvas são mais irregulares. Ainda assim, três padrões aparecem:

- **O Oracle fica no topo em Electricity** (0,84 a 0,88 em todos os lotes), porque retreina em quase todos eles no regime barato. CARA-T não retreina nesse fluxo e fica entre 0,58 e 0,68.
- **A acurácia de UPF cai nos últimos lotes** em Airlines (0,56 no lote 14), INSECTS abrupto (0,70) e INSECTS recorrente (0,61), enquanto o Oracle, CARA-T e os detectores ficam entre 0,60 e 0,85. Com só 7 lotes offline para ajustar o previsor, o UPF parece subestimar o ganho de retreinar.
- **Nos fluxos INSECTS, CARA-T acompanha o Oracle de perto**, ao contrário do que acontece no protocolo CARA em INSECTS recorrente. Na janela curta do UPF, retreinar com frequência é o comportamento ótimo.

## Ganho sobre o modelo congelado (protocolo CARA)

![Ganho sobre o Congelado](figuras/06-evolucao/ganho-sobre-congelado-cara.svg)

A diferença lote a lote em relação ao Congelado (média móvel de 5 lotes) mostra onde cada política agrega valor:

- **INSECTS abrupto:** após a mudança no lote 35, todas as políticas adaptativas ganham de 25 a 75 p.p. sobre o Congelado até o fim do fluxo.
- **Airlines:** o ganho cresce gradualmente, de 0–5 p.p. no início para 10–20 p.p. no fim, acompanhando a degradação lenta do Congelado.
- **Electricity:** os ganhos são intermitentes, com picos de 20 a 30 p.p. nos lotes 40–48 e 78–82. Entre os lotes 63 e 73, a maioria das políticas fica até 7 p.p. abaixo do Congelado.
- **INSECTS recorrente:** CARA-T fica abaixo do Congelado na maior parte do fluxo a partir do lote 40 (exceto entre os lotes 66 e 74), chegando a −39 p.p. por volta do lote 91. ADWIN e DDM têm ganhos pequenos, de até +23 p.p. e só durante as quedas.

### Ganho por segmento do fluxo

![Ganho por segmento](figuras/06-evolucao/ganho-por-segmento-cara.svg)

Os 75 lotes online são divididos em cinco segmentos de 15. A primeira linha mostra a acurácia absoluta do Congelado; as demais, a diferença em p.p.

| Fluxo | Acurácia do Congelado por segmento | Destaque |
|---|---|---|
| Electricity | 64,0% → 57,1% → 66,8% → 56,5% → 65,6% | O maior ganho de quase todas as políticas ocorre no segmento 2 (lotes 40–54); CARA-T ganha de +2,7 a +16,6 p.p. em todos os segmentos |
| Airlines | 62,2% → 53,3% → 50,8% → 55,3% → 46,5% | O ganho cresce ao longo do fluxo; no último segmento, CARA-T ganha +13,8 p.p. e o Oracle +16,4 p.p. |
| INSECTS abrupto | 54,2% → 23,6% → 37,9% → 17,2% → 11,4% | Ganhos de +48 a +72 p.p. nos segmentos 2, 4 e 5 para CARA-T, CARA-CT, ADWIN e Oracle |
| INSECTS recorrente | 58,8% → 70,1% → 67,1% → 66,2% → 76,5% | O Congelado *melhora* ao longo do fluxo; CARA-T perde −6,3, −14,9, −3,5 e −25,2 p.p. nos segmentos 2 a 5 |

## Quando cada política retreina (protocolo CARA)

![Mapa de retreinos no CARA](figuras/06-evolucao/mapa-de-retreinos-cara.svg)

- **ADWIN** dispara ao longo de todo o fluxo, com rajadas perto das mudanças. As decisões variam entre seeds (muitos pontos claros), porque o detector reage ao ruído do erro de cada Random Forest.
- **CARA-P** retreina em intervalos regulares, quase sempre idênticos nas 3 seeds: o período é ajustado na fase offline e, depois disso, ignora o fluxo.
- **CARA-T e CARA-CT** concentram os retreinos perto das mudanças. Em INSECTS abrupto, coincidem com o Oracle nos lotes 25, 34–38 e 78–79.
- **O Oracle** retreina em poucos lotes, bem definidos e consistentes entre seeds. Em INSECTS recorrente, não retreina nenhuma vez no κ mediano.

O mapa equivalente do protocolo UPF está no [relatório 5](05-Deteccao-de-Drift.md#protocolo-upf).

## A obsolescência estimada antecipa o erro?

![Obsolescência × erro](figuras/06-evolucao/obsolescencia-vs-erro.svg)

As políticas sensíveis a custo decidem com base em uma estimativa do quanto o modelo implantado envelheceu. A figura cruza essa obsolescência estimada com o erro observado em cada lote online (todas as políticas e seeds, apenas lotes em que o modelo tem idade maior que zero).

| Fluxo | Protocolo CARA: ρ (n) | Protocolo UPF: ρ (n) |
|---|---:|---:|
| Electricity | 0,68 (1.776) | 0,80 (179) |
| Airlines | 0,89 (1.776) | 0,62 (146) |
| INSECTS abrupto | 0,98 (1.776) | 0,91 (149) |
| INSECTS recorrente | 0,97 (1.776) | 0,97 (102) |

ρ é a correlação de Spearman. Todos os p-valores ficam abaixo de 10⁻¹⁶ (`dados/obsolescencia-vs-erro.csv`). Os pontos não são independentes (lotes consecutivos e seeds sobre o mesmo fluxo), então o ρ deve ser lido como medida descritiva.

- **O sinal funciona nos dois protocolos e nas duas escalas** (relativa no CARA, absoluta no UPF). Nos fluxos INSECTS, a associação é quase perfeita (0,91 a 0,98).
- **As associações mais fracas** aparecem em Electricity no CARA (0,68), com muita dispersão para obsolescência entre 1,5 e 3,5, e em Airlines no UPF (0,62), onde os erros variam pouco (0,32 a 0,49).
- **O sinal não diz se retreinar vai ajudar.** Em INSECTS recorrente, o erro alto durante uma queda é transitório. A obsolescência indica corretamente que o modelo atual está errando, mas o modelo novo não erraria menos nos lotes seguintes. As políticas CARA estimam o custo de **manter** o modelo, não o benefício futuro de **trocá-lo**.

## Principais conclusões

1. **As mudanças de distribuição são visíveis e sincronizadas entre políticas**: as quedas de acurácia acontecem nos mesmos lotes, o que confirma que refletem o fluxo.
2. **INSECTS abrupto é o caso típico a favor do retreino**: uma mudança persistente inutiliza o modelo inicial, e qualquer política adaptativa recupera mais de 40 p.p.
3. **INSECTS recorrente no protocolo CARA é o caso típico contra o retreino em janela curta**: retreinar durante uma queda transitória substitui um modelo que voltaria a ser bom.
4. **A escala de tempo muda a conclusão**: na janela de 15 lotes do UPF, retreinar com frequência em INSECTS recorrente é ótimo, e CARA-T acompanha o Oracle.
5. **A obsolescência estimada correlaciona fortemente com o erro (ρ de 0,62 a 0,98)**. O que limita as políticas CARA não é a qualidade do sinal, mas a premissa implícita de que o modelo novo será melhor que o atual nos lotes seguintes.
