# Relatórios de benchmarks — políticas de retreinamento em quatro fluxos

Este conjunto de relatórios compara **políticas de retreinamento**, **detectores de drift**, **custos** e **qualidade preditiva** nas oito campanhas registradas em `evidencias/homelab/`. Os dois protocolos de avaliação, **CARA** (*Cost-aware retraining for machine learning*, 2024) e **UPF** (*When to retrain a machine learning model*, 2025), foram aplicados a quatro fluxos de dados reais: **Electricity**, **Airlines**, **INSECTS abrupto** e **INSECTS recorrente**. Cada campanha tem três seeds (41, 42 e 43).

A pergunta central é: **quando vale a pena retreinar um modelo em produção, sabendo que retreinar custa e que o modelo envelhece?** Cada política é avaliada pelo custo total que gera (erros + preço pago por retreino) ao longo de uma grade de preços e comparada a um **Oracle** retrospectivo, que conhece o futuro e define o menor custo possível.

Os relatórios são organizados por **tema**, e em cada tema os dois protocolos aparecem lado a lado. Para isso, três métricas normalizadas são calculadas da mesma forma nos dois protocolos (ver [relatório 1](01-Desenho-Experimental-e-Metricas.md#métricas-comuns-aos-dois-protocolos)):

| Métrica comum | Pergunta que responde |
|---|---|
| **Excesso de custo sobre o Oracle** | Quanto a política gasta a mais que o melhor cronograma possível? |
| **Acurácia média** | Quão bem o modelo implantado acerta? |
| **Taxa de retreino** | Em que fração dos lotes online a política retreina? |

## Panorama em uma figura

![Painel geral de excesso de custo](figuras/00-visao-geral/painel-excesso-de-custo.svg)

## Principais conclusões

1. **CARA-T e CARA-CT são as políticas mais robustas.** Têm o menor custo médio entre as 14 políticas implantáveis (posição média normalizada de 0,18, em que 0 significa ser sempre a melhor). Cada uma fica entre as três mais baratas em sete das oito campanhas: CARA-T só fica de fora em INSECTS recorrente e CARA-CT em Electricity, ambos no protocolo CARA.
2. **Nenhuma política vence em todas as campanhas.** O menor custo fica com CARA-CT em 3 campanhas, CARA-T em 2, UPF em 2 e Markov em 1. O UPF é o melhor do protocolo UPF em Airlines (0,9% acima do Oracle) e em Electricity (9,7%), mas tem a pior acurácia média do conjunto.
3. **Detectores de drift compram acurácia com custo.** ADWIN tem a maior acurácia em todos os fluxos do protocolo CARA, e os detectores mais sensíveis (KSWIN, FHDDM, ADWIN δ=0,50) lideram em acurácia no UPF. Mas **nenhuma das oito configurações de detector, em nenhuma das oito campanhas, tem custo médio menor que a melhor política sensível a custo**: pagam de 1,05× a 3,7× o custo dela.
4. **Detectores erram para os dois lados.** Como a frequência de alarmes não depende do preço, retreinam pouco quando retreinar é barato e demais quando é caro. No CARA, ADWIN fica 189% acima do Oracle no regime barato de Airlines e 925% acima no regime caro de INSECTS recorrente.
5. **O preço do retreino reordena as políticas.** No regime barato do UPF, os detectores ficam de 3% a 21% acima do Oracle (exceto ADWIN δ=0,05 em Electricity, 43%) e o UPF de 4% a 40%. No regime caro, UPF, CARA-T e CARA-CT ficam no máximo 4% acima do Oracle, enquanto os detectores chegam a 105%.
6. **Retreinar nem sempre ajuda.** Em INSECTS recorrente, os conceitos antigos voltam. No protocolo CARA, o Congelado (3,8%) e Markov (2,1%) ficam quase no nível do Oracle, enquanto as variantes CARA, que retreinam durante quedas transitórias, ficam de 75% a 92% acima dele.
7. **A obsolescência estimada prevê o erro nos dois protocolos.** A correlação de Spearman entre a obsolescência estimada do modelo implantado e o erro observado vai de 0,62 a 0,98. É esse sinal que torna as políticas sensíveis a custo competitivas.
8. **A ordem das políticas publicada nos artigos se mantém** (Spearman de 0,90 a 1,00), com diferença relativa mediana de 6% a 7%.

![Perfil das políticas](figuras/00-visao-geral/perfil-das-politicas.svg)

## Índice

| # | Relatório | Pergunta |
|---|---|---|
| 1 | [Desenho experimental e métricas](01-Desenho-Experimental-e-Metricas.md) | O que foi executado, como as políticas decidem e como os protocolos se tornam comparáveis |
| 2 | [Custo total](02-Custo-Total.md) | Qual política gasta menos e quão longe fica do Oracle |
| 3 | [Qualidade preditiva](03-Qualidade-Preditiva.md) | Qual política acerta mais e quanto isso custa |
| 4 | [Retreinamentos e esforço computacional](04-Retreinamentos-e-Esforco.md) | Quantas vezes cada política retreina e quanto tempo de treino consome |
| 5 | [Detecção de drift](05-Deteccao-de-Drift.md) | Os detectores são bons gatilhos de retreino? |
| 6 | [Preço do retreino e regimes](06-Preco-do-Retreino-e-Regimes.md) | Como a ordem das políticas muda quando retreinar fica barato ou caro |
| 7 | [Evolução temporal e obsolescência](07-Evolucao-Temporal-e-Obsolescencia.md) | O que acontece lote a lote e se a obsolescência antecipa o erro |
| 8 | [Comparação com os artigos de referência](08-Comparacao-com-Artigos.md) | Os resultados concordam com os publicados? |
| 9 | [Síntese, recomendações e limitações](09-Sintese-e-Recomendacoes.md) | Qual política usar em cada cenário e o que os dados não permitem afirmar |
| 10 | [Piloto INSECTS: avaliação prequential por evento e por lote](10-INSECTS-Piloto-Prequential.md) | Como as políticas se comportam executadas no motor prequential, com rótulos atrasados e retreino real |

## Piloto INSECTS no motor prequential

O [relatório 10](10-INSECTS-Piloto-Prequential.md) analisa a matriz `insects-pilot` (`evidencias/insects-pilot-full/`). Ela executa Congelado, ADWIN, CARA, UPF e Oracle dentro do motor prequential, com regressão logística online, tarefa binária (classe 2 contra as demais), rótulos com atraso de 3 eventos e retreino real no fluxo. As métricas são recalculadas numa coorte comum, porque as políticas em lote só são pontuadas após a calibração.

- **ADWIN foi a melhor estratégia do piloto** nos dois fluxos: acurácia de 0,851 (abrupto) e 0,825 (recorrente), igual ou acima do Oracle.
- **CARA e UPF ficam no nível do Congelado no INSECTS abrupto** (0,811 e 0,809 contra 0,807): só retreinam em fronteiras de blocos de 15 a 19 mil eventos.
- **No INSECTS recorrente, retreinar é indispensável:** o Congelado cai para 0,614 de acurácia.
- **O limiar de decisão importa tanto quanto a política:** no cenário de custos da matriz (FN = 39 × FP), usar o limiar de Bayes em vez de 0,5 reduz o custo de erros de 3,6 a 6,2 vezes.

## Tabela-resumo

As três políticas com menor excesso de custo sobre o Oracle, por campanha (Oracle excluído):

| Fluxo | Protocolo CARA | Protocolo UPF |
|---|---|---|
| Electricity | **CARA-T** 7,8% · Markov 16,3% · Congelado 22,7% | **UPF** 9,7% · CARA-T / CARA-CT 9,9% · CARA-P 21,0% |
| Airlines | **CARA-CT** 4,7% · CARA-P 5,1% · CARA-T 5,2% | **UPF** 0,9% · CARA-T 5,7% · CARA-CT 6,5% |
| INSECTS abrupto | **CARA-T** 19,8% · CARA-CT 20,3% · CARA-P 34,8% | **CARA-CT** 11,5% · CARA-T 12,0% · UPF 17,1% |
| INSECTS recorrente | **Markov** 2,1% · Congelado 3,8% · CARA-CT 75,1% | **CARA-CT** 5,1% · CARA-T 5,6% · FHDDM δ=0,05 10,0% |

## Como regenerar

As 31 figuras (SVG) e as 11 tabelas (CSV) dos relatórios 1 a 9 são derivadas apenas dos arquivos de `evidencias/homelab/`:

```bash
uv run python scripts/generate_evidencias_relatorios_plots.py
```

| Saída | Conteúdo |
|---|---|
| `figuras/` | Figuras organizadas por tema (00 a 07) |
| `dados/metricas-normalizadas.csv` | Excesso de custo, acurácia e taxa de retreino de todas as políticas nas 8 campanhas |
| `dados/regimes-barato-caro.csv` | As mesmas métricas nos regimes barato (10% do preço máximo) e caro (90%) |
| `dados/perfil-das-politicas.csv` | Posição média normalizada por dimensão |
| `dados/vitorias-na-grade.csv` | Fração da grade de preços em que cada política tem o menor custo |
| `dados/esforco-de-treino.csv` | Tempo de treino e retreinos por execução |
| `dados/obsolescencia-vs-erro.csv` | Correlação entre obsolescência estimada e erro |
| `dados/cara-resumo.csv`, `dados/upf-resumo.csv` | Métricas oficiais de cada protocolo (SCPE, AUC do custo, regimes) |
| `dados/cara-ganho-por-segmento.csv` | Ganho de acurácia sobre o Congelado por quinto do fluxo |
| `dados/artigos-comparacao.csv`, `dados/artigos-concordancia.csv` | Valores publicados × observados |

As 8 figuras e as 4 tabelas do relatório 10 (`figuras/08-insects-piloto/`, `dados/insects-piloto-*.csv`) são versionadas. Para regenerá-las, a execução bruta do piloto precisa estar disponível localmente em `evidencias/insects-pilot-full/latest/`.

```bash
uv run python scripts/generate_insects_pilot_plots.py
```

Cada script remove e recria apenas as próprias pastas de figuras. As figuras no formato de notebook ficam em `evidencias/plots/` e são geradas por `uv run python scripts/generate_evidencias_notebook_plots.py`. Para gerar também cópias PNG das figuras dos relatórios, defina `RELATORIOS_PNG_PREVIEW=<diretório>`.

## Convenções

- Números no padrão brasileiro (vírgula decimal); "p.p." indica pontos percentuais.
- "Média ± DP" é a média e o desvio padrão amostral entre as três seeds. As dispersões são descritivas, não intervalos de confiança.
- **Políticas sensíveis a custo:** CARA-T, CARA-CT, CARA-P e UPF. **Referências simples:** Markov e Congelado. **Detectores de drift:** ADWIN e DDM (protocolo CARA); ADWIN, FHDDM e KSWIN com duas sensibilidades (protocolo UPF). Descrições no [relatório 1](01-Desenho-Experimental-e-Metricas.md#políticas-avaliadas).
- Definições formais das métricas: [Métricas](../Metricas.md). Regras de causalidade: [Metodologia experimental](../Metodologia-Experimental.md).
