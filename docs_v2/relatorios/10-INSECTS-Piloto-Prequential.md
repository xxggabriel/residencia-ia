# 10. Piloto INSECTS: avaliação prequential por evento e por lote

[← Síntese e recomendações](09-Sintese-e-Recomendacoes.md) · [Índice](README.md)

Este relatório analisa a matriz `insects-pilot` (`configs/matrices/insects-pilot.yaml`), cujos resultados estão em `evidencias/insects-pilot-full/latest/`. Diferentemente das campanhas CARA e UPF dos relatórios 1 a 9, que comparam cronogramas de retreino sobre uma matriz de desempenho por lotes, este piloto executa as políticas **dentro do motor prequential**: cada evento é previsto antes de ser aprendido, os rótulos chegam com atraso, e o retreino acontece de fato no fluxo. A pergunta é como as políticas se comportam nessas condições operacionais, nos dois fluxos INSECTS.

## Configuração

| Item | Valor |
|---|---|
| Fluxos | INSECTS abrupto (355.275 eventos, 5 mudanças anotadas) e INSECTS recorrente (452.044 eventos, 2 mudanças anotadas) |
| Tarefa | Binária *one-vs-rest*: classe de origem `2` = positiva (39,7% a 11,7% de positivos por regime no abrupto; 27,7% em todos os regimes do recorrente) |
| Modelo | Regressão logística online (River, taxa de aprendizado 0,05) |
| Seed | 42 (uma execução por caso) |
| Atraso de rótulo | 3 eventos (simulado) |
| Aquecimento | 1.000 eventos |
| Lote (modo por lote) | 500 eventos |
| Retreino | `reset_retrain` com as últimas 2.048 linhas liberadas (*replay window*) |
| Políticas em lote | CARA, UPF e Oracle com λ = 10; matriz de 24 blocos (8 offline + 16 online) |
| Custos do cenário | Falso positivo = 1, falso negativo = 39 (limiar de Bayes p ≥ 0,025) |

### Casos executados

| Estratégia | Detector / política | Modos | Fluxos | Grupo metodológico |
|---|---|---|---|---|
| Congelado | sem detector, sem atualização | por evento e por lote | abrupto (2 modos), recorrente (por lote) | `streaming_incremental` |
| ADWIN | ADWIN dispara `reset_retrain` | por evento e por lote | abrupto (2 modos), recorrente (por lote) | `streaming_incremental` |
| CARA | limiar de obsolescência | por lote | ambos | `batch_retraining` |
| UPF | previsão de erro com Monte Carlo | por lote | ambos | `batch_retraining` |
| Oracle | cronograma retrospectivo | por lote | ambos | `batch_retraining` (referência) |

A matriz registra **12 casos concluídos** (`matrix.json`, `complete: true`). Três observações sobre a cobertura:

- **INSECTS recorrente no modo por evento** (Congelado e ADWIN) não aparece entre os casos concluídos.
- **A estratégia `online` (`learn_one`)** está listada em `typed_policies` e não gerou casos nesta matriz.
- **Seis diretórios em `binary/`** (`263d7054…`, `68ef1fc3…`, `6d550659…`, `79848c2e…`, `f341302c…`, `fb5e5255…`) contêm só o fluxo materializado e, em dois deles, metadados de modelo, sem `report.json`. Não fazem parte da matriz e foram ignorados.

## Coorte comum: por que as métricas foram recalculadas

As políticas em lote (CARA, UPF, Oracle) usam os primeiros 8 dos 24 blocos para calibrar a matriz de desempenho e só começam a ser pontuadas depois disso. As demais estratégias são pontuadas desde o fim do aquecimento. Por isso, as métricas do `summary.json` cobrem populações diferentes:

| Fluxo | Pontuação de Congelado e ADWIN | Pontuação de CARA, UPF e Oracle |
|---|---|---|
| INSECTS abrupto | eventos 1.001 a 355.274 (353.891) | eventos 118.418 a 355.274 (236.587) |
| INSECTS recorrente | eventos 1.001 a 452.043 (450.852) | eventos 150.689 a 452.043 (301.228) |

Comparar essas acurácias diretamente favoreceria quem é pontuado num trecho mais fácil. Todas as comparações deste relatório usam, portanto, uma **coorte comum**: as posições pontuadas por todas as execuções do mesmo fluxo (eventos 118.418 a 355.274 no abrupto e 150.689 a 452.043 no recorrente). As métricas foram recalculadas a partir de `predictions.jsonl`. Na coorte completa, os valores recalculados reproduzem exatamente os reportados (por exemplo, acurácia 0,81055 para CARA no abrupto). Os valores originais estão em `dados/insects-piloto-metricas-reportadas.csv`.

## Qualidade preditiva

![Qualidade na coorte comum](figuras/08-insects-piloto/qualidade-coorte-comum.svg)

**Coorte comum (limiar 0,5)**

| Fluxo | Estratégia | Acurácia | Acurácia balanceada | F1 | ROC AUC | Retreinos na coorte |
|---|---|---:|---:|---:|---:|---:|
| INSECTS abrupto | Oracle | 0,848 | 0,796 | 0,710 | 0,894 | 6 |
| | CARA | 0,811 | 0,763 | 0,655 | 0,865 | 5 |
| | UPF | 0,809 | 0,756 | 0,647 | 0,838 | 6 |
| | ADWIN (por evento) | 0,849 | 0,796 | 0,711 | 0,905 | 13 |
| | **ADWIN (por lote)** | **0,851** | 0,795 | **0,711** | **0,911** | 14 |
| | Congelado | 0,807 | 0,790 | 0,680 | 0,850 | 0 |
| INSECTS recorrente | Oracle | 0,793 | 0,766 | 0,654 | 0,846 | 5 |
| | CARA | 0,754 | 0,722 | 0,594 | 0,808 | 6 |
| | UPF | 0,775 | 0,758 | 0,640 | 0,844 | 4 |
| | **ADWIN (por lote)** | **0,825** | **0,783** | **0,686** | **0,886** | 34 |
| | Congelado | 0,614 | 0,533 | 0,336 | 0,592 | 0 |

- **ADWIN tem a melhor qualidade preditiva nos dois fluxos.** No abrupto, empata com o Oracle em acurácia (0,851 contra 0,848) e o supera em ROC AUC (0,911 contra 0,894). No recorrente, supera o Oracle em 3,2 p.p. de acurácia (0,825 contra 0,793).
- **No INSECTS abrupto, CARA e UPF ficam no nível do Congelado** (0,811 e 0,809 contra 0,807 de acurácia). A acurácia balanceada e o F1 de ambos ficam *abaixo* dos do Congelado, cujo modelo inicial tem recall maior para a classe positiva (0,75 contra 0,66 de CARA).
- **No INSECTS recorrente, o Congelado colapsa** (acurácia 0,614, ROC AUC 0,592): o modelo treinado nos primeiros 1.000 eventos não serve para o resto do fluxo. Qualquer política com retreino ganha de 14 a 21 p.p.
- **O modo por evento e o modo por lote produzem resultados praticamente iguais.** O Congelado é idêntico nos dois modos, o que é esperado sem atualizações. O ADWIN difere em 0,2 p.p. de acurácia (13 contra 14 alarmes na coorte): no modo por lote, os rótulos são liberados no fim de cada lote de 500 eventos, o que muda ligeiramente quando o detector vê cada erro.

## Ao longo do fluxo

![Trajetórias](figuras/08-insects-piloto/trajetorias.svg)

- **INSECTS abrupto.** Antes da coorte comum, a primeira mudança (evento 83.859) derruba o Congelado de 0,81 para 0,53, e o ADWIN se recupera em poucos milhares de eventos. Dentro da coorte, o trecho mais difícil é o regime 4 (eventos 182.320 a 242.883): entre os eventos 210 mil e 235 mil, UPF e o ADWIN por evento caem até 0,61, e CARA, o Oracle e o Congelado até 0,68–0,69. Só o ADWIN por lote fica acima de 0,73.
- **INSECTS recorrente.** As políticas em lote começam a coorte com acurácia de 0,40–0,47: o modelo implantado ao fim da calibração foi treinado antes da mudança do evento 150.683. Elas só se recuperam no primeiro retreino, perto do evento 170 mil. Na segunda mudança (evento 301.365), CARA cai para 0,43 e leva cerca de 20 mil eventos para voltar acima de 0,70, enquanto o ADWIN fica entre 0,72 e 0,89 no mesmo trecho.
- **Os retreinos das políticas em lote só acontecem em fronteiras de bloco** (cerca de 14.800 eventos no abrupto e 18.800 no recorrente). O ADWIN reage em qualquer evento.

### Por regime anotado

![Acurácia por regime](figuras/08-insects-piloto/acuracia-por-regime.svg)

| Fluxo e regime | Congelado | Oracle | CARA | UPF | ADWIN (por lote) |
|---|---:|---:|---:|---:|---:|
| Abrupto · R2 (parcial, 118 a 129 mil) | 60,1% | +21,4 | +21,4 | +21,4 | +23,6 |
| Abrupto · R3 (129 a 182 mil) | 81,0% | +2,7 | +1,1 | +3,7 | +7,0 |
| Abrupto · R4 (182 a 243 mil) | 77,7% | +4,3 | +3,1 | −1,5 | +6,5 |
| Abrupto · R5 (243 a 268 mil) | 82,8% | +6,5 | −7,1 | −8,0 | +10,5 |
| Abrupto · R6 (268 a 355 mil) | 84,3% | +2,2 | −2,2 | −0,8 | −2,6 |
| Recorrente · R2 (151 a 301 mil) | 61,4% | +16,2 | +13,2 | +12,4 | +20,1 |
| Recorrente · R3 (301 a 452 mil) | 61,4% | +19,5 | +14,7 | +19,8 | +22,0 |

Valores das políticas em p.p. em relação ao Congelado. No R2 parcial do abrupto, CARA, UPF e Oracle coincidem porque ainda usam o mesmo modelo inicial (o primeiro retreino ocorre no evento 133.225). No regime 5 do abrupto, o mais curto (25 mil eventos), CARA e UPF ficam 7 a 8 p.p. abaixo do Congelado: nenhum dos dois retreina durante o regime (CARA retreina nos eventos 222.053 e 281.301; UPF, nos eventos 236.857 e 281.301), e o modelo treinado no regime anterior não serve para o novo. O Oracle retreina duas vezes dentro do regime (eventos 251.674 e 266.499) e ganha 6,5 p.p.

## Custo de erros

![Custo de erros](figuras/08-insects-piloto/custo-de-erros.svg)

A matriz usa um cenário de custos em que um falso negativo vale 39 vezes um falso positivo. As métricas acima usam limiar 0,5; para esse cenário, o limiar ótimo para probabilidades calibradas é p ≥ 0,025 (regra de Bayes).

| Fluxo | Estratégia | Custo por 1.000 eventos, limiar 0,5 | Custo por 1.000 eventos, limiar 0,025 |
|---|---|---:|---:|
| INSECTS abrupto | Oracle | 3.465 | 713 |
| | CARA | 3.754 | 701 |
| | UPF | 3.930 | 917 |
| | ADWIN (por evento) | 3.508 | 609 |
| | ADWIN (por lote) | 3.566 | **599** |
| | Congelado | **2.765** | 772 |
| INSECTS recorrente | Oracle | 3.297 | 750 |
| | CARA | 3.936 | 797 |
| | UPF | **3.166** | 707 |
| | ADWIN (por lote) | 3.453 | **624** |
| | Congelado | 7.215 | 1.161 |

- **Com limiar 0,5, o custo é dominado pelos falsos negativos** e não acompanha a acurácia. No abrupto, o Congelado tem o menor custo porque seu modelo inicial tem o maior recall (0,75), apesar da menor acurácia.
- **Com o limiar de Bayes, o custo cai de 3,6 a 6,2 vezes**, e a ordem passa a refletir a qualidade das probabilidades: o ADWIN tem o menor custo nos dois fluxos.
- **A decisão no limiar 0,5 desperdiça a maior parte do valor do modelo neste cenário de custos.** Para avaliar políticas por custo de erros, o limiar precisa ser coerente com os custos declarados.

## Detecção de drift

![Alarmes do ADWIN](figuras/08-insects-piloto/alarmes-adwin.svg)

| Caso | Alarmes | VP | FP | FN | Precisão | Recall | Atraso médio | Mudanças recuperadas | Atraso de recuperação |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Abrupto · por evento | 15 | 5 | 10 | 0 | 0,33 | 1,00 | 127 eventos | 4 de 5 | 2.485 eventos |
| Abrupto · por lote | 18 | 4 | 14 | 1 | 0,22 | 0,80 | 89 eventos | 5 de 5 | 6.379 eventos |
| Recorrente · por lote | 50 | 2 | 48 | 0 | 0,04 | 1,00 | 32 eventos | 2 de 2 | 5.574 eventos |

- **O ADWIN detecta as mudanças rapidamente** (atraso médio de 32 a 127 eventos) e quase não perde nenhuma (recall de 0,80 a 1,00).
- **A maioria dos alarmes não corresponde a mudanças anotadas**: 10 a 14 falsos positivos no abrupto e 48 no recorrente (precisão de 0,04). Esses alarmes refletem variação real no erro dentro dos regimes, que as anotações não registram, e o retreino que eles disparam é útil: o ADWIN tem a melhor acurácia nos dois fluxos.
- **A precisão de detecção, sozinha, não mede o valor de um detector como gatilho de retreino.** No recorrente, 48 "falsos" alarmes coexistem com o maior ganho de acurácia do piloto.

## Retreinos, retenção e recursos

![Retreinos contra acurácia](figuras/08-insects-piloto/retreinos-vs-acuracia.svg)

![Retenção e esquecimento](figuras/08-insects-piloto/retencao-e-esquecimento.svg)

| Fluxo | Estratégia | Retreinos (total) | Apresentações de treino | Retenção final | Esquecimento |
|---|---|---:|---:|---:|---:|
| INSECTS abrupto | Oracle | 6 | 13.288 | 0,805 | 0,072 |
| | CARA | 5 | 11.240 | 0,820 | 0,019 |
| | UPF | 6 | 13.288 | 0,820 | 0,069 |
| | ADWIN (por lote) | 18 | 37.864 | 0,742 | 0,113 |
| | ADWIN (por evento) | 15 | 31.720 | 0,763 | 0,116 |
| | Congelado | 0 | 1.000 | 0,789 | 0,000 |
| INSECTS recorrente | Oracle | 5 | 11.240 | 0,786 | 0,008 |
| | CARA | 6 | 13.288 | 0,792 | −0,008 |
| | UPF | 4 | 9.192 | 0,776 | 0,023 |
| | ADWIN (por lote) | 50 | 103.400 | 0,760 | 0,055 |
| | Congelado | 0 | 1.000 | 0,516 | 0,000 |

Retenção e esquecimento são medidos em probes de 64 exemplos por conceito, reservados fora do treino (`continual-probes.json`).

- **O ADWIN compra acurácia com mais retreinos:** de 2,4× a 11× mais apresentações de treino que CARA e UPF.
- **Mais retreinos com janela curta aumentam o esquecimento.** O ADWIN tem o maior esquecimento (0,113 a 0,116 no abrupto) e a menor retenção dos conceitos antigos. Entre as estratégias que retreinam, CARA tem o menor esquecimento nos dois fluxos (0,019 e −0,008). Esse é o mesmo compromisso entre estabilidade e plasticidade observado no [relatório 7](07-Evolucao-Temporal-e-Obsolescencia.md#insects-recorrente-no-protocolo-cara).
- **Recursos computacionais são semelhantes entre estratégias:** latência média de predição de 42 a 58 µs (17 a 24 mil predições por segundo), pico de memória de 1,9 a 3,2 GB e tempo de avaliação de 130 a 272 s. As políticas em lote levam mais tempo (cerca de 265 s contra 130 a 200 s) por causa da construção da matriz de desempenho.
- **A estimativa de custo AWS é a mesma em todos os casos** (US$ 0,00165), que corresponde ao faturamento mínimo de 60 s de uma tarefa Fargate com 2 vCPUs e 4 GB. Ela não diferencia as estratégias.

## Métricas internas das políticas em lote

As políticas CARA, UPF e Oracle também reportam, sobre sua própria matriz de 16 blocos online, as métricas dos protocolos dos artigos:

| Fluxo | Política | SCPE | SCPE médio na grade | AUC de custo (UPF) |
|---|---|---:|---:|---:|
| INSECTS abrupto | Oracle | 0,0% | 0,0% | 10,75 |
| | CARA | 22,9% | 30,0% | 13,80 |
| | UPF | 24,7% | 29,0% | 13,77 |
| INSECTS recorrente | Oracle | 0,0% | 0,0% | 16,76 |
| | CARA | 19,1% | 22,4% | 20,45 |
| | UPF | 7,9% | 23,9% | 20,79 |

Os valores de SCPE têm ordem de grandeza semelhante à do excesso de custo das campanhas UPF nos fluxos INSECTS ([relatório 2](02-Custo-Total.md#visão-por-campanha)), embora modelo, tarefa e tamanho de bloco sejam diferentes, e por isso os valores não são diretamente comparáveis.

## Probabilidades

![Qualidade das probabilidades](figuras/08-insects-piloto/probabilidades.svg)

O ADWIN tem os menores Brier e log loss nos dois fluxos (Brier de 0,107 a 0,109 no abrupto e 0,123 no recorrente) e o menor ECE (0,029 no modo por evento do abrupto; 0,036 no recorrente). O Congelado no recorrente é o pior caso (Brier 0,299, log loss 1,09, ECE 0,257). Como a regra de Bayes do cenário de custos pressupõe probabilidades calibradas, a boa calibração do ADWIN explica por que ele se beneficia mais da mudança de limiar.

## Principais conclusões

1. **No motor prequential, com regressão logística online, o ADWIN foi a melhor estratégia do piloto** em acurácia, ROC AUC, calibração e custo de erros com o limiar de Bayes, nos dois fluxos.
2. **CARA e UPF ficam abaixo do Oracle e, no INSECTS abrupto, no nível do Congelado.** Uma explicação compatível com os dados é que eles só podem retreinar em fronteiras de blocos de 15 a 19 mil eventos, o que não acompanha regimes curtos como o R5 do abrupto.
3. **O retreino é indispensável no INSECTS recorrente:** o Congelado perde de 14 a 21 p.p. para qualquer política com retreino.
4. **Os modos por evento e por lote dão resultados equivalentes** para as estratégias testadas.
5. **O limiar de decisão importa tanto quanto a política:** com o limiar 0,5, o custo de erros não reflete a qualidade das políticas; com o limiar de Bayes (0,025), o custo cai de 3,6 a 6,2 vezes e ordena as políticas pela qualidade das probabilidades.
6. **Mais retreinos trazem mais acurácia e mais esquecimento:** no INSECTS recorrente, o ADWIN retreina 50 vezes, contra 4 a 6 das políticas em lote, e esquece mais os conceitos antigos.

## Limitações

| Limitação | Efeito |
|---|---|
| Uma seed por caso | Não há medida de variação; diferenças pequenas (como entre os modos do ADWIN) não sustentam uma ordenação |
| Cobertura incompleta | Faltam o INSECTS recorrente por evento e a estratégia `online` |
| Coorte comum exclui o início do fluxo | O primeiro terço dos eventos fica fora das comparações nos dois fluxos, incluindo a primeira mudança do abrupto |
| Tarefa binária *one-vs-rest* | A classe `2` contra as demais; resultados multiclasse podem diferir |
| Um modelo | Regressão logística online; modelos não lineares podem mudar a ordem |
| Custo AWS no mínimo de faturamento | A estimativa não diferencia as estratégias |
| Métricas internas das políticas em lote | Calculadas sobre a matriz de blocos de cada execução, não sobre a coorte comum |

## Como regenerar

```bash
uv run python scripts/generate_insects_pilot_plots.py
```

| Saída | Conteúdo |
|---|---|
| `figuras/08-insects-piloto/` | 8 figuras deste relatório |
| `dados/insects-piloto-coorte-comum.csv` | Métricas recalculadas na coorte comum, custos nos dois limiares e retreinos |
| `dados/insects-piloto-metricas-reportadas.csv` | Métricas originais de cada execução (coorte própria), recursos, retenção e métricas internas |
| `dados/insects-piloto-regimes.csv` | Acurácia por regime anotado dentro da coorte comum |
| `dados/insects-piloto-deteccao.csv` | Métricas de detecção e recuperação do ADWIN |
