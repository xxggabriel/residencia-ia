# Atualização de Modelos de Aprendizado de Máquina sob Deriva de Conceito

*Avaliações de Políticas quanto à Qualidade e ao Custo*

Este repositório reúne o código, os experimentos e a documentação do trabalho desenvolvido na disciplina de **Residência em Inteligência Artificial da Universidade Federal de Goiás (UFG), Turma 4**.

O trabalho investiga quando e como atualizar classificadores em fluxos de dados sujeitos à deriva de conceito. Os experimentos comparam a qualidade das predições ao longo do tempo, a frequência das atualizações e o custo de manter ou retreinar os modelos.

## Como os experimentos funcionam

A avaliação *prequential* segue a ordem do fluxo. Para cada evento, o modelo faz a predição antes de incorporar o rótulo. Quando o rótulo fica disponível, o executor mede o erro, atualiza os detectores ADWIN e DDM e aplica a política de atualização configurada. Nos perfis por lote, uma versão promovida passa a servir a partir do lote seguinte.

- **Políticas de atualização** incluem modelo congelado, aprendizado online por evento, retreinamento ou ajuste fino periódico e atualizações acionadas por ADWIN ou DDM. Os perfis por lote também incluem, conforme a configuração, as referências UPF, CARA e Oracle retrospectivo.
- **Qualidade preditiva** é medida com acurácia, macro-F1, métricas por classe e matrizes de confusão. Os artefatos permitem acompanhar as predições efetivamente servidas, reavaliar versões congeladas em lotes futuros e medir retenção em coortes reservadas.
- **Custo de atualização** combina as taxas de erro por lote com uma penalidade por retreinamento completo. O executor registra também contagens de ajustes e atualizações, tempos por etapa e, no perfil AWS, estimativas de infraestrutura.
- **Comparações pareadas** usam o mesmo dataset, recorte, estimador e semente para avaliar políticas diferentes. Os perfis versionados usam as sementes 42, 43 e 44.

O desenho experimental, as definições das métricas e as referências científicas estão na [documentação do benchmark prequential](docs/protocolo-prequential/01-Visao-Geral-e-Contratos.md).

## Conjuntos de dados e perfis

| Dados | Avaliação | Perfis |
| --- | --- | --- |
| Airlines | Classificação binária por lote com XGBoost e políticas de retreinamento, incluindo UPF | [Airlines UPF](configs/campaigns/prequential/airlines-upf.yaml) |
| Electricity | Classificação binária por lote com XGBoost e políticas de retreinamento, incluindo UPF | [Electricity UPF](configs/campaigns/prequential/electricity-upf.yaml) |
| INSECTS | Classificação de seis classes nas variantes Abrupt e Incremental-Abrupt-Reoccurring. Os perfis por lote usam XGBoost e Random Forest. Os perfis de streaming usam modelos incrementais, incluindo Hoeffding Tree e Adaptive Random Forest | [Perfis INSECTS](docs/perfis-prequential/README.md) |
| Dados sintéticos | Verificação do fluxo com duas ou seis classes e um perfil para as políticas de referência | [Binário](configs/campaigns/prequential/smoke.yaml), [multiclasse](configs/campaigns/prequential/smoke-multiclass.yaml), [referências](configs/campaigns/prequential/smoke-references.yaml) |

Consulte as revisões, representações e regras de ordenação no [contrato de fontes](docs/protocolo-prequential/03-Fontes-e-Protocolos.md).

## Executar localmente

É preciso ter Python 3.12, `uv` e `make`. A CLI do projeto se chama `continual-bench`. Os comandos abaixo executam um perfil sintético multiclasse com atraso de rótulos, sem precisar baixar um dataset ou configurar serviços externos.

```bash
uv sync --frozen --inexact --extra datasets --extra large-datasets --extra plots --extra aws --extra dev
make prequential-list
make prequential-plan PROFILE=smoke-multiclass
make prequential-run PROFILE=smoke-multiclass
```

O comando de execução exibe `final_uri`. Para gerar o relatório, atribua essa URI à variável `FINAL_URI` e execute os comandos abaixo.

```bash
uv run --frozen continual-bench prequential report "$FINAL_URI" \
  --output-dir state/prequential/smoke-multiclass/report
uv run --frozen pytest -q tests/unit/prequential
```

O relatório inclui tabelas CSV, figuras em PNG, PDF e SVG e um recibo de cobertura. O [guia de execução](docs/protocolo-prequential/05-Execucao-Local-e-AWS.md) descreve como informar fontes locais, validar dados antes da execução e preparar os perfis com grade retrospectiva de custos. O [contrato de artefatos](docs/protocolo-prequential/06-Artefatos-Tabelas-e-Metricas.md) descreve os manifestos, as tabelas Parquet e os snapshots dos modelos.

## Execução na AWS

O pipeline usa Step Functions para orquestrar as campanhas, AWS Batch no Fargate para executar as trajetórias e S3 para publicar os artefatos. O Athena pode consultar as tabelas publicadas após a implantação do catálogo. O espelhamento no MLflow é opcional e vem desabilitado nos perfis prequential.

Para submeter uma campanha, o guia descreve os requisitos da release, os parâmetros de orçamento e concorrência, a validação em modo de simulação e a retomada de unidades pendentes. [Guia de execução na AWS](docs/protocolo-prequential/05-Execucao-Local-e-AWS.md#aws)

## Análises e evidências

- [Documentação central do projeto](docs/README.md) e [relatórios experimentais finais](docs/relatorios/README.md) (`11` capítulos e `116` figuras da campanha AWS, com dados consolidados em [`dados-benchmarks`](https://drive.google.com/drive/folders/1bNr0MU07kWyhhZgjQ0mxtCxi30ku7BVM)).
- Notebooks de análise de deriva e de ajuste de hiperparâmetros para [Airlines](notebooks/drift_airlines.ipynb), [Electricity](notebooks/drift_electricity.ipynb) e [INSECTS](notebooks/drift_insects.ipynb).
- Metodologia e resultados do [ajuste de hiperparâmetros](docs/protocolo-prequential/04-Hiperparametros-e-Ajuste.md).

## Estrutura do repositório

| Diretório | Conteúdo |
| --- | --- |
| [`src/continual_bench/`](src/continual_bench/) | CLI, modelos, políticas, datasets e motores de avaliação |
| [`configs/`](configs/) | Perfis de campanha, matrizes e contratos de dados e métricas |
| [`docs/`](docs/README.md) | Documentação do projeto, protocolo prequential, perfis, diagramas e relatórios finais |
| [`notebooks/`](notebooks/) | Análises e figuras dos experimentos |
| [`infra/`](infra/) e [`dags/`](dags/) | Infraestrutura AWS, consultas Athena e fluxos Airflow |
| [`tests/`](tests/) | Testes unitários e de integração |
