# Ajuste de hiperparâmetros dos benchmarks prequential

Os notebooks analisam mudanças nas entradas, nos rótulos e no desempenho ao longo dos fluxos e comparam 14 trajetórias com XGBoost. A comparação inclui UPF, CARA-T, CARA-CT, CARA-P, ADWIN, DDM, quatro combinações periódicas de refit e fine-tune, Frozen e Oracle retrospectivo. A decisão de ajuste se aplica aos perfis de retreinamento. Os perfis `*-streaming` do INSECTS preservam os hiperparâmetros derivados dos padrões do MOA para manter a comparação com o protocolo de Souza et al. [Airlines](../../notebooks/drift_airlines.ipynb) · [Electricity](../../notebooks/drift_electricity.ipynb) · [INSECTS](../../notebooks/drift_insects.ipynb) · [Fontes e protocolos](03-Fontes-e-Protocolos.md)

## Protocolo em dois estágios

1. O primeiro estágio varia um hiperparâmetro de política por vez em janelas fora da campanha. O Airlines usa quatro trechos de 45.000 linhas após as primeiras 45.000, com seeds 42 e 43. O Electricity usa a cauda entre as linhas 30.000 e 45.000, com as mesmas seeds. Nesse caso, a grade de 15 lotes de 1.000 e as duas de 15 lotes de 500 cobrem linhas em comum entre si. No INSECTS, os lotes de cada variante servem para selecionar os candidatos da outra, com seeds 42 e 43. A consistência entre direções é descritiva.
2. A métrica das políticas é o regret, custo da trajetória menos custo do Oracle para a mesma matriz e preço. O custo soma os erros dos lotes online mais α por refit completo. Cada fine-tune conta como `continuation_rounds / fit_rounds` de um refit. O Oracle otimiza refits e pode ter custo maior que uma trajetória com fine-tune. Regret negativo é possível nessa comparação. Para cada grade, a regra de um erro-padrão escolhe a posição mais próxima do valor atual na grade entre os valores até um erro-padrão acima do menor regret médio.
3. O segundo estágio incorpora os grupos candidatos em sequência na janela da própria campanha. Cada combinação precisa preservar ou reduzir o regret médio de todos os grupos frente à configuração atual. Isso cobre interações de período, janela, rodadas de fine-tune e detectores. A decisão segue a ordem da tabela de validação. O regret pode variar entre políticas individuais do mesmo grupo.
4. Para Airlines e Electricity, a grade do XGBoost varia a taxa de aprendizado, a profundidade e as rodadas pelo erro no lote seguinte com seed 42. Entre os candidatos dentro de um erro-padrão, prefere-se menor produto de profundidade e rodadas. O segundo estágio exige que o erro também se mantenha na janela da campanha e valida o regret dos grupos ao adicionar o novo modelo às mudanças de política. No INSECTS, a grade mantém o XGBoost base e inclui as rodadas de fine-tune.

A janela da campanha participa da seleção final de grupos. A comparação nessa janela mede transferência do ajuste e interação entre as mudanças. O motor real executa a configuração resultante nas mesmas três seeds da campanha.

`operational_alpha` permanece como preço de entrada. O α de equilíbrio é o primeiro preço da grade em que o Oracle deixa de promover refits. As grades da simulação avançam em passos de 0,05 para essa leitura. O α de equilíbrio depende do recorte, do modelo e da matriz de desempenho.

## Resultados da simulação

**Airlines.** A α = 0,30, o Oracle, UPF e as três variantes de CARA não promoveram refits na janela da campanha. O α de equilíbrio foi 0,25. A periódica com fine-tune no histórico teve o menor custo entre as políticas implantáveis na configuração atual, com regret de −0,058. O ajuste aceitou período 6, janela recente de dois lotes e limiar DDM 6. A redução para cinco rodadas de fine-tune elevou o regret médio do grupo ADWIN de 0,225 para 0,226 na combinação. A troca do XGBoost reduziu o erro no lote seguinte de 0,337 para 0,300 e elevou o regret dos grupos fine-tune, ADWIN, CARA-T e CARA-CT. Os dois candidatos foram rejeitados.

**Electricity.** A α = 0,30, o Oracle promoveu um refit e o α de equilíbrio foi 0,35. DDM com fine-tune teve o menor custo da configuração atual, com regret de −0,032. O grupo das periódicas passou de 0,498 para −0,025 de regret com período 4. O ajuste de UPF passou com o XGBoost atual e manteve o regret em 0,028. O candidato de CARA-CT com τ acumulado de 0,8 elevou o regret de 0,018 para 0,210 e foi rejeitado. O novo XGBoost reduziria o erro no lote seguinte de 0,308 para 0,271. Com as mudanças de política acumuladas, ele elevaria o regret de UPF em 527%, de CARA-T em 276% e de CARA-CT em 4.457%. Por isso, os hiperparâmetros do modelo atual foram mantidos.

**INSECTS Abrupt.** A α = 0,30, Frozen teve o menor custo entre as políticas implantáveis, com regret de 0,040. O α de equilíbrio foi 0,35. Com a seed 42, UPF respondeu a uma das cinco mudanças publicadas, sem promoção fora dessas janelas. CARA-T e CARA-CT responderam às cinco e fizeram 18 promoções fora dessas janelas cada. A mudança das periódicas reduziu o regret do grupo de 3,633 para 2,790 e elevou o do grupo de fine-tune de 2,010 para 2,265. As decisões preservaram o período e a janela das periódicas.

**INSECTS Incremental-abrupt-reoccurring.** A periódica com fine-tune no histórico teve o menor custo entre as políticas implantáveis, com regret de 1,756 a α = 0,30. O α de equilíbrio foi 13,00. Com a seed 42, UPF respondeu a uma das duas fronteiras publicadas. CARA-T e CARA-CT responderam às duas com 35 promoções fora dessas janelas cada. O segundo estágio aceitou apenas reduzir o horizonte de UPF de oito para dois lotes, com regret de 5,906 para 3,938. A calibração offline de CARA-T, CARA-CT e CARA-P elevou o regret e foi rejeitada.

## Hiperparâmetros por campanha

`adotar` indica que o valor passou no segundo estágio da simulação. `manter` indica que o valor atual permaneceu na configuração final após a avaliação da grade ou fora do escopo da grade.

### `airlines-upf`

| Hiperparâmetro | Atual | Adotado na simulação | Decisão |
| --- | ---: | ---: | --- |
| Periódicas · período | 2 | 6 | adotar |
| Janela recente (lotes) | 1 | 2 | adotar |
| Fine-tune · rodadas XGBoost | 10 | 10 | manter |
| ADWIN · δ | 0,002 | 0,002 | manter |
| DDM · limiar de drift | 3 | 6 | adotar |
| UPF · δ | 0,95 | 0,95 | manter |
| UPF · amostras | 100 | 100 | manter |
| UPF · horizonte | 8 | 8 | manter |
| CARA-T · τ | calibração offline | calibração offline | manter |
| CARA-CT · τ acumulado | calibração offline | calibração offline | manter |
| CARA-P · período | calibração offline | calibração offline | manter |
| XGBoost · eta | 0,3 | 0,3 | manter |
| XGBoost · profundidade | 6 | 6 | manter |
| XGBoost · rodadas de fit | 100 | 100 | manter |

### `electricity-upf`

| Hiperparâmetro | Atual | Adotado na simulação | Decisão |
| --- | ---: | ---: | --- |
| Periódicas · período | 2 | 4 | adotar |
| Janela recente (lotes) | 1 | 1 | manter |
| Fine-tune · rodadas XGBoost | 10 | 10 | manter |
| ADWIN · δ | 0,002 | 0,0005 | adotar |
| DDM · limiar de drift | 3 | 6 | adotar |
| UPF · δ | 0,95 | 0,8 | adotar |
| UPF · amostras | 100 | 200 | adotar |
| UPF · horizonte | 8 | todos os lotes restantes | adotar |
| CARA-T · τ | calibração offline | calibração offline | manter |
| CARA-CT · τ acumulado | calibração offline | calibração offline | manter |
| CARA-P · período | calibração offline | 4 | adotar |
| XGBoost · eta | 0,3 | 0,3 | manter |
| XGBoost · profundidade | 6 | 6 | manter |
| XGBoost · rodadas de fit | 100 | 100 | manter |

### `insects-abrupt-retraining`

| Hiperparâmetro | Atual | Adotado na simulação | Decisão |
| --- | ---: | ---: | --- |
| Periódicas · período | 2 | 2 | manter |
| Janela recente (lotes) | 1 | 1 | manter |
| Fine-tune · rodadas XGBoost | 10 | 10 | manter |
| ADWIN · δ | 0,002 | 0,0005 | adotar |
| DDM · limiar de drift | 3 | 5 | adotar |
| UPF · δ | 0,95 | 0,8 | adotar |
| UPF · amostras | 100 | 100 | manter |
| UPF · horizonte | 8 | 2 | adotar |
| CARA-T · τ | 0,01 | 0,2 | adotar |
| CARA-CT · τ acumulado | 0,03 | 0,8 | adotar |
| CARA-P · período | 2 | 4 | adotar |
| XGBoost · eta | 0,3 | 0,3 | manter |
| XGBoost · profundidade | 6 | 6 | manter |
| XGBoost · rodadas de fit | 100 | 100 | manter |

### `insects-reoccurring-retraining`

| Hiperparâmetro | Atual | Adotado na simulação | Decisão |
| --- | ---: | ---: | --- |
| Periódicas · período | 2 | 2 | manter |
| Janela recente (lotes) | 1 | 1 | manter |
| Fine-tune · rodadas XGBoost | 10 | 10 | manter |
| ADWIN · δ | 0,002 | 0,002 | manter |
| DDM · limiar de drift | 3 | 3 | manter |
| UPF · δ | 0,95 | 0,95 | manter |
| UPF · amostras | 100 | 100 | manter |
| UPF · horizonte | 8 | 2 | adotar |
| CARA-T · τ | 0,01 | 0,01 | manter |
| CARA-CT · τ acumulado | 0,03 | 0,03 | manter |
| CARA-P · período | 2 | 2 | manter |
| XGBoost · eta | 0,3 | 0,3 | manter |
| XGBoost · profundidade | 6 | 6 | manter |
| XGBoost · rodadas de fit | 100 | 100 | manter |

## Validação no motor real

O confronto cobre Airlines e Electricity, com 39 pares por perfil, a partir de acurácia factual, refits e fine-tunes de `dados/por-seed.csv` na configuração operacional. As linhas foram pareadas com a configuração atual por política e seed. A contagem de promoções soma refits e fine-tunes. Os efeitos no motor são observados na coorte avaliada. [Comparação por política e seed](../../notebooks/engine_validation_comparison.csv)

**Airlines.** A configuração ajustada concluiu 189 de 189 trajetórias em 415 s. O relatório levou 248 s. As quatro periódicas passaram de quatro para duas promoções cada. Na janela recente, o refit passou de 65,47% para 67,70% de acurácia e o fine-tune passou de 68,37% para 69,66%. As periódicas com histórico perderam 0,95 ponto percentual no refit e 0,13 ponto percentual no fine-tune. DDM com refit passou de 68,87% para 65,43% e deixou de promover. UPF e as três variantes CARA mantiveram 65,43% e zero promoções.

**Electricity.** A configuração ajustada concluiu 219 de 219 trajetórias em 338 s. A geração do relatório levou 180 s. Entre as 13 políticas com referência por seed, DDM com fine-tune passou de 56,90% para 70,84% de acurácia e de sete para uma promoção. DDM com refit passou de 71,67% para 70,74%, com sete para cinco promoções. As quatro periódicas passaram de quatro para duas promoções cada, com perdas entre 1,23 e 2,24 pontos percentuais de acurácia. CARA-P passou de 69,00% para 68,51% e de zero para uma promoção. UPF manteve 69,00% e zero promoções. A escolha entre esses braços depende do custo atribuído a cada promoção.

**INSECTS.** O preflight do motor aceitou os dois YAMLs ajustados com as fontes admitidas e as seeds 42, 43 e 44. Os resultados de acurácia e promoção dessas configurações vêm da simulação. A comparação factual com o motor abrange os dois perfis com referência por seed disponível.

## Limitações

A simulação inicializa o modelo no último lote offline e mede o erro no sufixo de teste dos lotes. No motor, o estado inicial é treinado no prefixo disponível e a acurácia factual considera a coorte inteira. Os detectores da simulação têm implementação e relógio simplificados. O motor também pode contar promoções que não chegam a servir nenhum lote. Na configuração atual, a correlação de postos de Spearman entre as acurácias da simulação e do motor, entre as 13 políticas comparáveis, foi 0,45 em Airlines e 0,43 em Electricity. DDM com refit fez uma promoção no motor em Airlines e zero na simulação. DDM e ADWIN com refit fizeram sete promoções tanto no motor quanto na simulação em Electricity. [Métricas da configuração atual no motor](../../notebooks/engine_validation.csv)

A simulação do INSECTS usa seis classes, dois lotes offline completos e ignora o atraso de três eventos e o lote parcial. O histórico de treinamento é limitado a 30.000 linhas para manter a análise local executável. O motor inclui XGBoost e Random Forest, enquanto a recomendação simulada foi produzida com XGBoost. A medida de reação das políticas usa as mudanças publicadas e a primeira promoção que serve em até três lotes depois de cada mudança. As mudanças internas da variante recorrente, inferidas a partir da composição dos rótulos, complementam a leitura das fronteiras entre réplicas. [Fontes e geometria da coorte](03-Fontes-e-Protocolos.md)

As faixas das varreduras descrevem a dispersão entre janelas e seeds. As duas granularidades do Electricity reutilizam parte das observações. As réplicas da variante recorrente do INSECTS também são dependentes. A regra de um erro-padrão orienta a escolha nessas grades e a transferência entre variantes.
