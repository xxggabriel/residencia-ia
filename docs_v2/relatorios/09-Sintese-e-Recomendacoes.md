# 9. Síntese, recomendações e limitações

[← Comparação com os artigos](08-Comparacao-com-Artigos.md) · [Índice](README.md) · [Próximo: piloto INSECTS →](10-INSECTS-Piloto-Prequential.md)

Este relatório reúne os resultados das oito campanhas em um perfil de cada política, transforma esse perfil em recomendações práticas e registra o que os dados permitem e não permitem afirmar.

## Perfil das políticas

![Perfil das políticas](figuras/00-visao-geral/perfil-das-politicas.svg)

Em cada campanha, as políticas implantáveis são ordenadas em quatro dimensões, e a posição é normalizada de 0 (sempre a melhor) a 1 (sempre a pior). A tabela mostra a média dessas posições.

| Política | Custo | Acurácia | Frequência próxima do Oracle | Estabilidade entre seeds | Campanhas |
|---|---:|---:|---:|---:|---:|
| CARA-T | **0,18** | 0,67 | 0,31 | 0,22 | 8 |
| CARA-CT | **0,18** | 0,62 | 0,37 | 0,26 | 8 |
| CARA-P | 0,40 | 0,61 | 0,31 | 0,28 | 8 |
| UPF | 0,31 | 0,94 | 0,75 | 0,33 | 4 |
| Markov | 0,29 | 0,75 | 0,29 | **0,21** | 4 |
| Congelado | 0,62 | 0,83 | 0,88 | 0,46 | 4 |
| ADWIN | 0,83 | **0,00** | 0,83 | 0,92 | 4 |
| DDM | 0,83 | 0,25 | 0,79 | 0,92 | 4 |
| ADWIN δ=0,05 | 0,50 | 0,58 | 0,31 | 0,92 | 4 |
| ADWIN δ=0,50 | 0,81 | 0,36 | 0,53 | 0,78 | 4 |
| FHDDM δ=0,05 | 0,44 | 0,47 | **0,19** | 0,75 | 4 |
| FHDDM δ=0,50 | 0,67 | 0,25 | 0,56 | 0,61 | 4 |
| KSWIN α=0,05 | 0,75 | 0,11 | 0,61 | 0,67 | 4 |
| KSWIN α=0,50 | 0,92 | 0,14 | 0,81 | 0,42 | 4 |

As posições comparam cada política apenas com as demais políticas da mesma campanha. CARA-T, CARA-CT e CARA-P aparecem nas oito campanhas; as demais, em quatro.

- **CARA-T e CARA-CT combinam o menor custo com boa estabilidade**, mas ficam no meio em acurácia.
- **ADWIN (CARA) é a política mais precisa** e uma das mais caras e instáveis.
- **UPF economiza retreinos**: custo razoável (0,31), mas a pior acurácia (0,94) e a frequência mais distante do Oracle entre as políticas sensíveis a custo (0,75).
- **FHDDM δ=0,05 é o detector mais equilibrado**: frequência mais próxima do Oracle (0,19) e custo intermediário (0,44).
- **Markov é estável e barata nos fluxos em que retreinar compensa pouco**, mas tem acurácia baixa.

## Síntese por fluxo

| Fluxo | Perfil de mudança | Retreinar compensa? | Melhor no CARA | Melhor no UPF | Observação |
|---|---|---|---|---|---|
| Electricity | Mudanças de regime intermitentes | Pouco no fluxo completo (Oracle em 3% dos lotes no CARA); bastante na janela do UPF (25%) | CARA-T (7,8%) | UPF (9,7%) | Detectores retreinam até 7,6× mais que o necessário no CARA |
| Airlines | Mudança lenta e contínua, sinal fraco | Muito no CARA (39%); pouco no UPF (13%) | CARA-CT (4,7%) | UPF (0,9%) | Qualquer política sensível a custo funciona; o Congelado é a pior opção no CARA |
| INSECTS abrupto | Mudanças abruptas persistentes | Sim (24% nos dois protocolos) | CARA-T (19,8%) | CARA-CT (11,5%) | Políticas adaptativas ganham mais de 40 p.p. sobre o Congelado |
| INSECTS recorrente | Quedas transitórias com retorno de conceitos | Quase nunca no fluxo completo (3%); com frequência na janela curta (42%) | Markov (2,1%) | CARA-CT (5,1%) | Retreinar durante quedas transitórias prejudica a acurácia no horizonte longo |

## Síntese por família

| Família | Pontos fortes | Pontos fracos |
|---|---|---|
| **Sensíveis a custo** (CARA-T, CARA-CT, CARA-P, UPF) | Adaptam a frequência ao preço; dominam o custo médio em sete das oito campanhas; empatam com o Oracle no regime caro | Dependem de a fase offline representar o regime online; CARA-T falha com conceitos recorrentes no horizonte longo; UPF retreina pouco quando retreinar é barato |
| **Referências simples** (Markov, Congelado) | Quase ótimas quando retreinar raramente compensa (INSECTS recorrente); custo operacional mínimo | Inviáveis com mudança persistente (Congelado com 28,9% de acurácia em INSECTS abrupto) |
| **Detectores de drift** | Maior acurácia em todas as campanhas; alarmes coincidem com as mudanças reais; competitivos no regime barato do UPF | Frequência fixa, que ignora o preço; nunca têm o menor custo médio; alta variação entre seeds |

## Recomendações

### Para escolher uma política de retreino

1. **Estime o preço relativo do retreino antes de tudo.** É o fator que mais muda a ordem das políticas ([relatório 6](06-Preco-do-Retreino-e-Regimes.md)).
2. **Use CARA-T ou CARA-CT como padrão** quando o preço for conhecido e a fase de calibração representar a operação. São as políticas com desempenho mais consistente entre fluxos e protocolos.
3. **Prefira UPF quando o retreino for caro**: ele empata com o Oracle no regime caro e tem o menor custo em Electricity e Airlines no protocolo UPF.
4. **Use detectores sensíveis (FHDDM, KSWIN) quando o retreino for barato e a acurácia for prioritária.** Prefira FHDDM δ=0,05, o detector mais equilibrado entre custo e frequência.
5. **Desconfie de retreinos em janela curta quando houver conceitos recorrentes.** Avalie sempre o Congelado e Markov como alternativas e considere manter modelos anteriores disponíveis.
6. **Use os alarmes de drift como sinal, não como decisão.** Eles indicam bem quando o fluxo muda, mas não se retreinar compensa.

### Para avaliar políticas de retreino

1. **Reporte a curva por preço, não só a média.** A mesma política pode ser a melhor numa faixa e a pior em outra.
2. **Inclua o Oracle e o Congelado.** O Oracle normaliza o custo e torna os fluxos comparáveis; o Congelado mostra se o fluxo exige adaptação.
3. **Use métricas relativas ao Oracle** (SCPE, excesso de custo) para comparar execuções e protocolos: elas absorvem deslocamentos da matriz de custos ([relatório 8](08-Comparacao-com-Artigos.md#onde-as-diferenças-se-concentram)).
4. **Separe custo e acurácia.** A política mais precisa e a mais barata quase nunca coincidem.
5. **Avalie em mais de uma escala de tempo.** CARA-T vai de 91,7% (fluxo completo) a 5,6% (janela de 15 lotes) de excesso em INSECTS recorrente.

## Limitações

| Limitação | Efeito sobre a interpretação |
|---|---|
| **Três seeds por campanha** | Os DPs são descritivos, não intervalos de confiança. Diferenças menores que um DP (por exemplo, entre as variantes CARA em Airlines) não sustentam uma ordenação |
| **Seeds no CARA não são amostras independentes** | O fluxo é o mesmo; a seed altera só o Random Forest e a otimização do limiar. A variação reportada subestima a incerteza sobre outros fluxos |
| **Janelas diferentes por seed no UPF** | Cada seed avalia um trecho distinto, o que aumenta o DP (até 26,6 p.p. no excesso de custo) e mistura variação de dados com variação de modelo |
| **Trajetórias e eventos de retreino em um único preço** | O relatório 7 e o esforço do relatório 4 valem para o κ mediano (CARA) e o regime barato (UPF) |
| **Um modelo por protocolo** | Random Forest no CARA e XGBoost no UPF. A ordem das políticas pode mudar com outros modelos ou janelas de treino maiores |
| **Janela de treino de um lote** | Todas as políticas retreinam com os dados do lote corrente. O resultado em INSECTS recorrente depende dessa escolha |
| **Métricas comuns são derivadas** | O excesso de custo do UPF é calculado a partir de `regime_metrics.csv` com a mesma fórmula do SCPE; não é a métrica oficial do artigo UPF (AUC), embora as ordens coincidam na maior parte das posições |
| **Regimes do CARA são aproximados** | Os regimes barato e caro do CARA usam os valores de κ da grade mais próximos de 10% e 90% de κ_max (10,1% e 89,9%) |
| **Dois fluxos da mesma família** | INSECTS abrupto e recorrente compartilham sensor, classes e atributos |
| **Comparação com artigos só para Electricity e Airlines** | Os artigos não publicam resultados para INSECTS |
| **Oracle não é teto de acurácia** | O Oracle minimiza custo; políticas com mais retreinos o superam em acurácia em até 8 p.p. |

## Próximos passos sugeridos pelos resultados

1. **Retreino com memória de conceitos.** Testar janelas acumuladas ou um repositório de modelos em INSECTS recorrente, para medir quanto do prejuízo das variantes CARA vem da janela de um lote.
2. **Decisão sensível a custo alimentada por detectores.** Usar os alarmes de FHDDM/ADWIN como entrada de uma regra que pondere o preço do retreino.
3. **Calibração do UPF no regime barato.** Investigar por que o UPF retreina de 0,4× a 0,6× o Oracle (tamanho da fase offline, quantil δ, número de amostras de Monte Carlo).
4. **Mais seeds e mais fluxos.** Ampliar para 5 a 10 seeds e incluir fluxos sintéticos com drift controlado.
5. **Trajetórias em vários preços.** Registrar `batch_metrics` e `retrain_events` em mais pontos da grade (por exemplo, quartis) para analisar o comportamento temporal fora do κ mediano e do regime barato.
