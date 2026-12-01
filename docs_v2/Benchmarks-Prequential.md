# Benchmarks de drift e retreinamento

O executor mede o efeito da política de atualização em uma trajetória cronológica de classificação. A unidade científica usa um dataset e revisão, um recorte fixo, um estimador, uma política e uma das seeds 42, 43 e 44. Compare políticas com o mesmo estimador, seed e coorte. Comparações que trocam o estimador descrevem sistemas. Estimadores determinísticos ainda têm três execuções lógicas. O relatório conta assinaturas distintas das predições e decisões e apresenta diferenças pareadas e desvio padrão amostral.

- [Fontes, parâmetros dos artigos e extensão de datasets](Benchmarks-Prequential-Fontes.md)
- [Hiperparâmetros dos seis perfis](perfis-prequential/README.md)
- [Ajuste de hiperparâmetros e análise de drift nos notebooks](Benchmarks-Prequential-Hiperparametros.md)
- [Execução local, AWS e validações](Execucao-Benchmarks-Prequential.md)
- [Artefatos, consultas e relatório](Benchmarks-Prequential-Artefatos.md)

## Relógio e coortes

A chave do adaptador dá a ordem estável. O índice nessa ordem é o relógio discreto do executor, com origem zero. O tamanho e a unidade física de um evento estão no manifesto do dataset. A disponibilidade simulada do rótulo de índice `i` é `i + label_delay`. O primeiro modelo usa os rótulos do prefixo disponíveis estritamente antes da primeira predição. Na avaliação, o executor prediz, libera rótulos vencidos, pontua a predição registrada, atualiza ADWIN e DDM e, se permitido, aprende. Um rótulo que chega na mesma posição de sua predição somente influencia predições posteriores. O modo online também pode incorporar rótulos pendentes do prefixo, à medida que chegam.

O lote congela o estado servido até seu último evento. Promoções decididas no fechamento valem a partir do evento seguinte. O treino usa o prefixo elegível de cada lote, em ordem, limitado aos rótulos liberados no cutoff. O último lote parcial integra a coorte. Após o último evento, o executor pontua os rótulos pendentes sem acionar novo treino. Em braços sem atualização online, `decision_clock=event` permite validar a equivalência da inferência linha a linha com a inferência vetorizada no lote e mantém as mesmas fronteiras de decisão.

Os braços usam três tipos de avaliação.

| Avaliação | Dados e estado |
| --- | --- |
| Factual | Todos os eventos da coorte, com as probabilidades e a revisão produzidas antes de incorporar o rótulo. |
| Replay | Cada estado congelado na inicialização ou emitido no fechamento, pontuado em todos os lotes cujo início sucede a emissão. Candidatos de referência também entram no catálogo. |
| Retenção | Coortes reservadas e fixas, pontuadas com os snapshots congelados. Nenhum componente de treino, calibração ou política recebe os dados dessas coortes. |

A configuração UPF inclui uma métrica suplementar no sufixo de avaliação de cada lote. O sufixo integra a trajetória factual e fornece rótulos aos detectores na ordem de liberação. Os exemplos ficam fora da entrada dos ajustes do lote. A retenção reservada tem contrato separado. A janela de relatório é parametrizada independentemente do lote de decisão.

## Políticas e compatibilidade

| Política | Gatilho | Atualização e dados |
| --- | --- | --- |
| `frozen` | Nenhum | Estado inicial durante toda a coorte. |
| `periodic_refit_recent` | Fronteira periódica | Treina do zero na janela recente. |
| `periodic_refit_history` | Fronteira periódica | Treina do zero com prefixo e histórico elegíveis. |
| `periodic_finetune_recent` | Fronteira periódica | Acrescenta rodadas do XGBoost com a janela recente. |
| `periodic_finetune_history` | Fronteira periódica | Acrescenta rodadas do XGBoost com prefixo e histórico elegíveis. |
| `adwin_finetune`, `ddm_finetune` | Drift do detector escolhido | Acrescenta rodadas do XGBoost com a janela recente. |
| `adwin_refit`, `ddm_refit` | Drift do detector escolhido | Treina do zero com prefixo e histórico elegíveis. |
| `online` | Liberação de rótulo | `learn_one` em um exemplo de treino por vez. |
| `upf`, `cara`, `cara_cumulative`, `cara_periodic` | Decisão causal de referência | Pode ativar o candidato do lote após seu fechamento. |
| `oracle` | Agenda retrospectiva | Seleciona promoções next-batch com a matriz de erros futuros dos candidatos. |

A configuração determina o período, o primeiro lote elegível e a janela de atualização. O fine-tuning carrega o booster atual como `xgb_model` e acrescenta a quantidade configurada de rodadas. O núcleo mantém o número canônico de classes e registra os parâmetros efetivos. Os modelos River listados no plano suportam atualização por evento. O plano informa por que descartou combinações incompatíveis. Os snapshots online registram o número acumulado de updates. A revisão factual dentro do lote é o par versão de fronteira e número acumulado de updates.

UPF e CARA recebem apenas observações de modelos já conhecidos em lotes disponíveis, com erros calculados em rótulos que chegaram até a decisão. O horizonte do UPF termina na última fronteira avaliável. CARA parametriza a staleness absoluta ou relativa, a calibração no prefixo, o kernel e a conversão entre preço e κ. Uma política causal recebe o preço de sua própria execução. Em perfis retrospectivos, a matriz futura entra na construção do eixo e na agenda do braço marcado como Oracle. O preço operacional marcado no manifesto é fixado previamente.

## Dois detectores em todas as trajetórias

ADWIN e DDM do River recebem o mesmo erro 0–1 produzido pelo estado que fez a predição. Começam na primeira liberação da coorte e aplicam os parâmetros de aquecimento do manifesto. Os avisos DDM ficam registrados e somente o sinal de drift habilita uma política acionada por detector. Na configuração padrão, a promoção reinicia os dois monitores. Rótulos pendentes de versões anteriores continuam chegando ao estado corrente de ambos os detectores, com a versão que produziu a predição registrada em cada linha.

Alarmes simultâneos conservam duas linhas. O gatilho escolhido pode habilitar uma atualização no fechamento, e o outro detector atua como monitor. `alarms` registra evento, relógio do rótulo, lote de predição, lote da decisão, papel, tipo, versão servida, motivo, ação e vínculo com a promoção. `caused_action` identifica os alarmes que habilitaram a decisão. Vários alarmes do mesmo detector podem apontar para uma promoção única. Para rótulos que chegam após a avaliação, a ação é manter e o motivo é `evaluation_ended`. As anotações de mudanças publicadas são usadas no relatório e ficam fora da política de atualização.

## Métricas científicas

A predição usa argmax e resolve empates pelo menor índice canônico. As probabilidades são normalizadas. Na ausência de distribuições de um modelo online, o vetor é uniforme. Matrizes de confusão seguem ordem canônica com linhas verdadeiras e colunas preditas. Uma linha de confusão sem suporte tem normalização indisponível. O macro-F1 global calcula por classe a partir das contagens de toda a coorte e tira a média das K classes, com zero quando precisão, revocação ou F1 ficam sem denominador. O relatório guarda separadamente a média dos macro-F1 dos lotes. Balanced accuracy é a média da revocação das classes presentes. Log loss usa o log natural e o piso de probabilidade `1e-15`. Brier usa a soma dos quadrados sobre as K colunas. AP e ROC-AUC usam one-vs-rest, ficam indisponíveis sem positivos ou negativos e só classes elegíveis entram nas médias.

A referência de custo usa `Cα = α × R + Σ(errors_t / support_t)`, com R igual às promoções por retreino completo. O lote parcial tem peso igual ao dos demais. Promoções por fine-tuning, ajustes iniciais, candidatos e updates por evento têm contabilidade própria. O cenário de sensibilidade ponderado por eventos usa `α × R + B × erros_totais / eventos_totais`, com B igual ao número de lotes. Um peso explícito de fine-tuning cria outro cenário. α é `c/(eN)`, adimensional. Valores USD do perfil correspondem a estimativas de infraestrutura.

O limite retrospectivo por seed é o preço mínimo em que Oracle next-batch pode escolher zero promoções, com empate contra a trajetória congelada a favor de zero promoções. O maior limite do stream define dez pontos lineares comuns. Limite zero publica um ponto e sinaliza AUC degenerada. A AUC bruta é trapezoidal no domínio da grade. As sensibilidades 0,1 e 0,9 pertencem ao perfil Electricity e ao domínio publicado da tabela. A calibração e o preço de operação permanecem identificáveis nos artefatos.

As métricas de aprendizado contínuo usam a matriz `R[k,j]` de acurácia do estado após a tarefa k, na coorte reservada da tarefa j. AA usa a média das coortes aprendidas em k. AIA é a média dos AA até k. FM usa a média da queda em relação à melhor acurácia anterior, e BWT a média das diferenças em relação à diagonal. FWT compara a acurácia imediatamente anterior à tarefa com o baseline inicial na mesma coorte. IM usa acurácia do comparador conjunto menos a diagonal. FM e IM maiores indicam maior perda e BWT ou FWT positivos indicam ganho. A falta de uma coorte, checkpoint ou comparador fica explicitada em `continual`. Curvas de retenção com uma única coorte são descritivas.

## Referências primárias

- Regol et al. (2025), seção 5, tabela 2 e apêndices A.6 e A.12. [Artigo na PMLR](https://proceedings.mlr.press/v267/regol25a.html), [texto e apêndices](https://arxiv.org/html/2505.14903v1).
- Mahadevan e Mathioudakis, CARA, seção 7. [Artigo dos autores](https://ananthmahadevan.com/publication/cost-aware-retraining/cost-aware-retraining.pdf).
- Souza et al. (2020), seções 5.5 e 7.1. [Artigo INSECTS](https://arxiv.org/html/2005.00113).
