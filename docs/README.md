# Documentação do Projeto — Continual Bench

**Título:** *Atualização de Modelos de Aprendizado de Máquina sob Deriva de Conceito*  
**Subtítulo:** *Avaliação de Políticas quanto à Qualidade e ao Custo*  
**Instituição:** Universidade Federal de Goiás (UFG) — Residência em Inteligência Artificial (Turma 4)

---

## 1. Visão Geral do Projeto

O **Continual Bench** é uma plataforma experimental reprodutível para avaliar **políticas de atualização e retreinamento de modelos de aprendizado de máquina em fluxos contínuos (*data streams*)** sujeitos à deriva de conceito (*concept drift*).

O sistema executa simulações estritamente causais (*prequential* / *test-then-train* generalizado para lotes e atraso de rótulos) tanto localmente quanto em escala na AWS (Step Functions + AWS Batch sobre Fargate + S3 + Athena), comparando:
- **Qualidade preditiva e retenção:** Acurácia, F1 Macro, Balanced Accuracy, AP (PR-AUC), ROC-AUC, Log Loss, Brier Score, métricas por classe, matrizes de confusão e avaliação prospectiva de *replay* ($\text{lote} \ge \text{versão}$).
- **Custo operacional e financeiro:** custo adimensional $C_\alpha = \alpha \cdot R + \sum_t \text{erro}_t$, tempo de execução por fase, consumo de memória, fronteiras de Pareto multicritério e custo completo de infraestrutura AWS (`us-east-1`).

![Diagrama da Metodologia Prequential](diagramas/metodologia-benchmarks-prequential.svg)

---

## 2. Mapa da Documentação (`docs/`)

| Diretório | Finalidade | Documentos Principais |
| --- | --- | --- |
| **[`protocolo-prequential/`](protocolo-prequential/README.md)** | Especificação científica, protocolo temporal, fontes, hiperparâmetros, execução e contratos de dados | [01-Visão Geral](protocolo-prequential/01-Visao-Geral-e-Contratos.md) · [02-Metodologia](protocolo-prequential/02-Metodologia-Experimental.md) · [03-Fontes](protocolo-prequential/03-Fontes-e-Protocolos.md) · [04-Hiperparâmetros](protocolo-prequential/04-Hiperparametros-e-Ajuste.md) · [05-Execução](protocolo-prequential/05-Execucao-Local-e-AWS.md) · [06-Artefatos](protocolo-prequential/06-Artefatos-Tabelas-e-Metricas.md) |
| **[`perfis-prequential/`](perfis-prequential/README.md)** | Parametrização detalhada das 6 campanhas versionadas (`airlines-upf`, `electricity-upf`, `insects-*`) | [Índice dos Perfis](perfis-prequential/README.md) · [Airlines](perfis-prequential/airlines-upf.md) · [Electricity](perfis-prequential/electricity-upf.md) · [INSECTS Abrupt](perfis-prequential/insects-abrupt-retraining.md) |
| **[`relatorios/`](relatorios/README.md)** | Relatórios experimentais finais (`11` capítulos modulares + `116` figuras a 300 DPI) da campanha AWS (`1.185 / 1.212` trajetórias) | [Índice Executivo](relatorios/README.md) · [01-Cobertura](relatorios/01-Metodologia-Protocolo-e-Cobertura.md) · [06-Refit vs. FT](relatorios/06-Familias-Refit-vs-FineTuning-e-Janelas.md) · [07-Pareto](relatorios/07-Politicas-de-Custo-UPF-CARA-e-Pareto.md) · [08-Custos AWS](relatorios/08-Custos-Infraestrutura-AWS.md) · [09-Alarmes](relatorios/09-Alarmes-Latencia-e-Deteccao.md) · [10-Esquecimento](relatorios/10-Esquecimento-Retencao-e-Replay.md) |
| **[`diagramas/`](diagramas/)** | Diagramas de arquitetura AWS, ciclo de vida e metodologia | `metodologia-benchmarks-prequential.{drawio,svg,png}` · `infraestrutura-aws-benchmarks.{drawio,png}` · `ciclo-de-vida-sistema.drawio` |

---

## 3. Arquitetura do Repositório

| Caminho | Responsabilidade |
| --- | --- |
| [`src/continual_bench/`](../src/continual_bench/) | Núcleo da CLI `continual-bench`, motores `prequential/` (`engine.py`, `plan.py`, `learners.py`, `references.py`, `cost.py`, `metrics.py`, `continual.py`), políticas de retreinamento (`retraining/rules.py`), detectores (`detectors/`), adaptadores de datasets (`datasets/`), infraestrutura (`infrastructure/`) e orquestração (`orchestration/`). |
| [`configs/`](../configs/) | Perfis de campanha YAML (`configs/campaigns/prequential/`), matrizes, contratos de dados e documentação de configuração ([configs/README.md](../configs/README.md)). |
| [`infra/`](../infra/) | Templates CloudFormation da stack AWS (`root.yaml`, `persistent.yaml`, `cicd.yaml` e módulos `network.yaml`, `interface-endpoints.yaml`, `execution.yaml`, `analytics.yaml`, `observability.yaml`, `billing.yaml`) e consultas Athena (`infra/athena/`). |
| [`dags/`](../dags/) | DAGs Airflow 3 para orquestração de pipelines e campanhas (`benchmark_drift_retraining.py`, `bench_jobs.py`, etc.). |
| [`notebooks/`](../notebooks/) | Notebooks de análise exploratória e ajuste de hiperparâmetros (`drift_airlines.ipynb`, `drift_electricity.ipynb`, `drift_insects.ipynb`), além do módulo de estilo gráfico compartilhado ([benchmark_plot_style.py](../notebooks/benchmark_plot_style.py)). |
| [`scripts/`](../scripts/) | Scripts utilitários de preparação de fontes, validação, exportação AWS e geração das figuras finais dos relatórios ([generate_relatorios_plots.py](../scripts/generate_relatorios_plots.py)). |
| [`tests/`](../tests/) | Suítes de testes unitários (`tests/unit/`), integração (`tests/integration/`) e ponta a ponta (`tests/e2e/`). |

---

## 4. Arquitetura na AWS e Dados Consolidados

A execução em nuvem utiliza uma **VPC 100% privada** (`10.42.0.0/16`, sem Internet Gateway ou NAT Gateway), com **S3 Gateway Endpoint** gratuito e **Interface VPC Endpoints** (*PrivateLink* para ECR e CloudWatch Logs), executando contêineres `continual-bench-benchmark` (`1 vCPU`, `2 GiB RAM`, `50 GiB` efêmeros) no **AWS Batch sobre Fargate Spot / On-Demand**, orquestrados pelo **AWS Step Functions**.

- **Pacote oficial consolidado (`prequential-metrics--20261201t181805216562z`):** disponibilizado publicamente na pasta [`dados-benchmarks` (Google Drive)](https://drive.google.com/drive/folders/1bNr0MU07kWyhhZgjQ0mxtCxi30ku7BVM), contendo `cobertura.csv`, `metricas_gerais.csv`, `origem.ndjson`, `manifesto.json`, `SHA256SUMS` e as 7 tabelas Parquet em `tabelas/`.
- **Diagramas de infraestrutura:** [Parte 1](diagramas/infraestrutura-aws-benchmarks-p1.png) · [Parte 2](diagramas/infraestrutura-aws-benchmarks-p2.png) · [Fonte Draw.io](diagramas/infraestrutura-aws-benchmarks.drawio).

---

## 5. Guia Rápido de Uso e Reprodução

### Execução de Validação Local (*Smoke Test*)
```bash
uv sync --frozen --inexact --extra datasets --extra large-datasets --extra plots --extra aws --extra dev
make prequential-plan PROFILE=smoke-multiclass
make prequential-run PROFILE=smoke-multiclass
uv run --frozen pytest -q tests/unit/prequential
```

### Regeneração das Figuras dos Relatórios (`300 DPI`)
```bash
python3 scripts/generate_relatorios_plots.py --output-dir docs/relatorios/plot
```
