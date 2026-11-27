# Execução Local

Esta página mostra como executar o benchmark na máquina local pela linha de comando `continual-bench`, o que cada subcomando faz e grava, e como funciona o perfil Docker Compose com Airflow, MinIO, MLflow, Kafka e Graylog (opcional). A instalação está em [Instalação e Configuração](Instalacao-e-Configuracao); o perfil gerenciado na nuvem, em [Execução na AWS](Execucao-na-AWS).

## Linha de comando

O ponto de entrada é `continual-bench` (`src/continual_bench/cli.py`). Cada subcomando é registrado por um decorador e aceita `--help`. Os subcomandos atuais são:

| Subcomando | Argumentos e opções (padrões) | Função |
|---|---|---|
| `run` | `config`; `--state` (`state`), `--services` | Uma execução binária (`streaming`, `incremental` ou `offline`) a partir de um arquivo `Config` |
| `smoke` | `--state` (`state`), `--services`, `--baselines`, `--samples` (600) | Conjunto curto de execuções binárias sintéticas |
| `matrix` | `config`; `--state` (`state/matrices`), `--cache` (`state/datasets`), `--real-directory`, `--dry-run`, `--services` | Expande e executa uma `ExperimentMatrix` |
| `campaign` | `config`; `--state` (`state/task_evaluation`), `--services` | Campanha declarativa |
| `typed` | `config`; `--state` (`state/task_evaluation-typed`), `--services` | Avaliação prequential multiclasse ou de regressão (`TypedConfig`) |
| `datasets` | `--dataset` (`all`), `--cache` (`state/datasets`), `--state` (`state/dataset-epochs`), `--real-directory`, `--download` | Treino por épocas de um dataset do catálogo ou verificação de todos |
| `epoch-job` | `config`; `--cache`, `--state`, `--real-directory` (obrigatórios), `--download`, `--services` | Treino por épocas a partir de um arquivo `EpochConfig` |
| `iterative-worker` | `--cache`, `--real-directory`, `--out` (obrigatórios), `--dataset` (repetível; padrão: os 17 datasets de `datasets.catalog.DATASETS`), `--max-epochs` (100), `--patience` (10), `--worker`, `--campaign` (`local`) | Avaliação iterativa com *early stopping* |
| `components` | `--plugin` (repetível) | Lista datasets, modelos, detectores e políticas registrados |
| `serve` | nenhum | Servidor HTTP de jobs (`/runs`, `/campaign-seeds`, `/campaign-consolidate`) na porta 8088 |
| `serve-datasets` | nenhum | Servidor HTTP de jobs por épocas |
| `aws` | subcomandos `acquire`, `prepare`, `publish-snapshot`, `publish-matrix-source`, `run-unit`, `selftest`, `local-smoke`, `plan`, `refresh-prices`, `query`, `reconcile`, `cancel`, `mlflow-url`, `studio-url` | Perfil AWS; ver [Execução na AWS](Execucao-na-AWS) |

Todos os subcomandos que executam avaliações imprimem um resumo em JSON no terminal. As opções comuns significam:

- `--state`: diretório raiz onde cada execução cria `<run_key>/` (ver [Arquitetura](Arquitetura#conteúdo-de-staterun_key)). `state/` está no `.gitignore`.
- `--services`: exige MLflow autenticado e publica em MLflow e MinIO; no modo `streaming`, também usa Kafka. Sem essa opção, nada sai da máquina.

## Primeiros comandos

```bash
make test
uv run --frozen continual-bench components
uv run --frozen continual-bench run configs/runs/streaming.yaml
uv run --frozen continual-bench run configs/runs/incremental.yaml
uv run --frozen continual-bench run configs/runs/offline.yaml
make smoke
```

| Configuração | Dataset | Modo | Detector | Política |
|---|---|---|---|---|
| `configs/runs/streaming.yaml` | SEA | `streaming` | ADWIN (`delta: 0.002`) | `drift` |
| `configs/runs/incremental.yaml` | Agrawal | `incremental` (lotes de 32) | DDM | `periodic` |
| `configs/runs/offline.yaml` | STAGGER | `offline` (60% para treino) | ADWIN (padrão) | `none` |
| `configs/runs/metrics.yaml` | Agrawal, 3000 amostras | `streaming` | nenhum | `online` com Hoeffding Tree |

Os três primeiros herdam de `configs/base/run.yaml` 1200 amostras, semente 42 e atraso de rótulo 3. O resumo impresso por `run` contém `run_key`, `protocol`, `metrics` e `complete`.

### Smoke

`make smoke` executa `uv run continual-bench smoke --state state/smoke --samples 600 --baselines`. O código percorre SEA, Agrawal e STAGGER nos três modos. Com `--baselines`, os modos `streaming` e `incremental` usam as políticas `none`, `periodic` e `drift`, e o modo `offline` usa `none`, totalizando 21 execuções (3 fontes × (3 + 3 + 1)). Sem `--baselines`, são 9 execuções, com `drift` nos modos prequential. Todas usam o modelo e o detector padrão (`logistic`, `adwin`), `warmup: 50` e atraso de rótulo 3, e leem o fluxo de um JSONL local, sem Kafka. O resumo vai para `state/smoke/smoke-summary.json`.

O smoke valida integração e protocolo, não desempenho.

### Matriz de experimentos

```bash
uv run --frozen continual-bench matrix configs/matrices/binary-comparison.yaml --dry-run
uv run --frozen continual-bench matrix configs/matrices/binary-comparison.yaml --state state/matrices
```

`--dry-run` só imprime o plano expandido e as combinações descartadas por incompatibilidade, sem executar. Para `binary-comparison.yaml` (5 datasets × 3 modelos × 4 estratégias × 2 modos × 3 sementes), o plano tem 360 casos e nenhum descartado. A execução grava em `state/matrices/<identidade>/` um diário retomável (`matrix.json`) e um resumo (`summary.json`); casos concluídos são reaproveitados numa nova execução. `configs/matrices/any-model.yaml` usa o avaliador typed com regressão.

### Outras avaliações

```bash
uv run --frozen continual-bench typed configs/typed/friedman-smoke.yaml
uv run --frozen continual-bench campaign configs/campaigns/task-smoke.yaml
uv run --frozen continual-bench iterative-worker --cache /caminho/cache \
  --real-directory /caminho/datasets --out /caminho/estado --campaign minha-campanha
```

O `iterative-worker` reivindica cada dataset criando `--out/claims/<dataset>` de forma atômica, então vários workers podem compartilhar o mesmo diretório de saída sem repetir trabalho. Falhas são registradas em `results/<dataset>/failed.json` e o worker segue para o próximo dataset. Com `MLFLOW_TRACKING_URI` definido, ele publica no MLflow; credenciais autenticadas vêm de `MLFLOW_TRACKING_USERNAME` e `MLFLOW_TRACKING_PASSWORD`. Datasets reais precisam estar previamente disponíveis em `--real-directory`; a preparação e a admissão estão em [Datasets](Datasets).

### Comparação ampliada por script

```bash
uv run --frozen python scripts/benchmark_matrix.py --samples 30000 --seeds 42 43 44
```

O script repete a grade do smoke com baselines para cada semente (21 configurações por semente, 63 para três sementes), cada uma em um subprocesso separado para isolar a medição de memória, e grava `state/full-benchmark/matrix-summary.json`. É um experimento explícito, nunca disparado pelo pytest. `--services` só deve ser usado com os serviços ativos. Para campanhas CARA e UPF unificadas, use `make bench` ou `make bench-paper` (`scripts/run_experiment.py`), que suportam `ENV=local`, `ENV=docker` (Airflow) e `ENV=aws`.

## Retomada e reexecução

Reexecutar a mesma configuração com o mesmo `--state` retoma do último ponto de recuperação (`checkpoint.bin`), desde que o contrato de retomada seja idêntico: configuração, SHA-256 da fonte, Python, pacotes, hash do código, `PYTHONHASHSEED`, definições de métricas, plugins e transporte. Qualquer diferença faz a execução falhar com erro explícito, sem carregar estado antigo. Se a execução já terminou, o relatório existente é devolvido. Duas execuções da mesma identidade no mesmo diretório são impedidas por um *lock* de arquivo.

Como `PYTHONHASHSEED` entra no contrato e o padrão do Python é aleatório, uma retomada local fora do Compose só é aceita quando a variável tem o mesmo valor nas duas execuções. O Compose fixa `PYTHONHASHSEED=0`.

### Garantias e limites da recuperação

- **Checkpoints locais.** Ficam apenas no volume de estado. Ao concluir com `--services`, os arquivos da execução (relatório, eventos e checkpoint final) são copiados para o MinIO, mas não há restauração automática a partir dessa cópia: se o volume local se perder no meio da execução, a execução recomeça do início a partir da fonte e da semente.
- **Kafka.** O produtor usa idempotência e `acks=all`, num tópico `bench-<run_key>` de uma partição com retenção de 24 h ou 256 MiB (`infrastructure/services.py`). Reprocessamentos podem duplicar mensagens no tópico; o consumidor descarta sequências já vistas e rejeita lacunas, inversões e conteúdo diferente do `events.jsonl`. Se a retenção apagou parte do tópico, a leitura falha em vez de aceitar um fluxo incompleto. Não há garantia de processamento distribuído exatamente uma vez.
- **Publicação.** O MinIO usa chaves determinísticas `<run_key>/...` e o MLflow localiza o run pela etiqueta `run_key`; mais de um run com a mesma etiqueta faz a publicação falhar para reconciliação manual. Uma queda entre os dois destinos pode deixar um deles completo; repetir a publicação converge ao mesmo estado. `receipt.json` só é gravado depois dos dois destinos. Não é uma transação distribuída.
- **Prontidão.** Os servidores de jobs distinguem processo vivo (`/health`) de pilha pronta (`/ready`) e respondem 503 a submissões quando o MLflow não está pronto. A CLI falha antes de criar artefatos nessa situação.

Para uma réplica nova, mude `name` ou a semente; para comparar transportes (JSONL local e Kafka), use diretórios de estado distintos. Os detalhes estão em [Reprodutibilidade e Artefatos](Reprodutibilidade-e-Artefatos).

## Perfil Docker Compose

O perfil com serviços reais é definido em `compose.yaml` e descrito aqui sem procedimento de implantação completo. Ele publica apenas as interfaces web no endereço `WEB_BIND_IP`; Kafka, PostgreSQL, a API S3 do MinIO e a API de jobs ficam restritos à rede Docker `bench`. Os containers usam `no-new-privileges`, limites de PIDs, rotação de logs e não montam o socket do Docker.

### Serviços

| Serviço | Imagem | Porta publicada | Limites | Papel |
|---|---|---|---|---|
| `postgres` | `postgres:17.10-bookworm` | nenhuma | 1 CPU, 512 MiB | Banco do Airflow |
| `minio` | `continual-bench-minio:2025-10-15-9e49d5e7` (compilada de `docker/minio/Dockerfile`) | 19001 (console) | 2 CPUs, 1 GiB | Armazenamento compatível com S3 |
| `kafka` | `apache/kafka:4.3.1` | nenhuma | 2 CPUs, 1536 MiB | Nó único KRaft; retenção de 24 h ou 256 MiB; criação automática de tópicos desligada |
| `mlflow` | `continual-bench-mlflow:3.17.2` | 15000 | 4 CPUs, 3 GiB | MLflow com `basic-auth`, SQLite e artefatos em `s3://mlflow` |
| `storage-init` | `continual-bench-worker:0.1.0` | nenhuma | 1 CPU, 256 MiB | Cria os buckets `benchmarks` e `mlflow` e termina |
| `worker` | `continual-bench-worker:0.1.0` | nenhuma | 0,25 CPU, 256 MiB | Distribuidor `worker_pool` para oito backends |
| `worker-1` a `worker-8` | `continual-bench-worker:0.1.0` | nenhuma | 1 CPU, 2 GiB, sem swap | `continual-bench serve`, um job por vez (`BENCH_CONCURRENCY=1`) |
| `airflow-init`, `airflow-api`, `airflow-scheduler`, `airflow-dag-processor` | `continual-bench-airflow:3.3.2` | 18081 (API e interface) | 2 CPUs e 2 GiB; scheduler com 4 CPUs e 4 GiB | Airflow 3.3.2 com `LocalExecutor`, paralelismo 8, DAGs pausadas na criação |
| `log-forwarder`, `graylog-mongo`, `graylog-search`, `graylog` (perfil `observability`) | `continual-bench-worker:0.1.0`, `mongo:7.0.30`, `opensearch:2.19.5`, `graylog:7.1.0` | 19000 (UI Graylog) | 128 MiB a 2 GiB | Encaminhamento GELF de logs operacionais e de tarefas |

O distribuidor `worker` consulta a ocupação dos backends, encaminha cada `POST` a um backend livre e devolve HTTP 429 quando todos estão ocupados. Cada backend recusa um segundo job local, valida o corpo, rejeita `plugins` e responde 503 se o MLflow não estiver pronto.

### Arquivos complementares

| Arquivo | Uso |
|---|---|
| `compose.policies-parallel.yaml` | Aplicado depois de `compose.yaml`: ajusta recursos e paralelismo para campanhas em lote |
| `compose.dataset-benchmark.yaml` | Pool alternativo `dataset-worker-*` com `serve-datasets`, montando código e estado externos |
| `compose.task-validation.yaml` | Cliente de teste transitório (`run --rm --no-deps validation ...`), nunca `up` |
| `compose.homelab.yaml` | Define a sub-rede e ajustes da rede `bench` no homelab |

O perfil `observability` disponibiliza o Graylog e o encaminhador de eventos. Veja [Logs dos workers no homelab](Logs-no-Homelab.md).

### DAGs do Airflow

Todas as DAGs usam `schedule=None`, isto é, só rodam por disparo manual (ou via `make bench` / `scripts/run_experiment.py`).

| DAG | Arquivo | Finalidade |
|---|---|---|
| `benchmark_campaign` | `dags/benchmark_campaign.py` | Executa campanhas CARA e UPF (e comparação com artigos) em paralelo por seed nos workers (`prepare` → `/campaign-seeds` [mapeada] → `/campaign-consolidate`) |
| `bench_readiness` | `dags/bench_readiness.py` | Verifica prontidão do pool de workers e serviços (`MLflow`, `MinIO`) antes de submeter tarefas |

Na DAG `benchmark_campaign`, os parâmetros de disparo incluem `env` (`local`, `docker`, `aws`), `config_path` (ex.: `configs/campaigns/cara-electricity.yaml`), `protocol` (`cara` ou `upf`), `dataset`, `campaign`, `model`, `policies`, `seeds` e `save_checkpoints`. A tarefa de prontidão falha explicitamente se algum serviço não responder, e nenhuma execução é submetida.

### Comandos de operação

Os comandos abaixo constam do `README.md` e do `Makefile`. Eles constroem imagens e sobem serviços, por isso devem ser usados apenas numa implantação aprovada:

```bash
make compose-check   # docker compose --env-file .env.example config --quiet
python3 scripts/preflight.py
docker compose -f compose.yaml --env-file /caminho/privado/benchmark.env config --quiet
docker compose -f compose.yaml --env-file /caminho/privado/benchmark.env build
docker compose -f compose.yaml --env-file /caminho/privado/benchmark.env up -d --wait --wait-timeout 300
docker compose -f compose.yaml --env-file /caminho/privado/benchmark.env \
  exec worker-1 pytest -q -m services tests/e2e/infrastructure/test_services.py
```

Não use `docker compose down -v` nem remova volumes: eles guardam execuções, checkpoints, bancos SQLite e artefatos.

Interfaces publicadas em `WEB_BIND_IP`: Airflow na porta 18081, MLflow na 15000 e console do MinIO na 19001 (e Graylog na 19000 em `127.0.0.1` quando o perfil `observability` está ativo). O MLflow usa `WEB_USER` com a senha exclusiva `MLFLOW_PASSWORD`. Se `--cors-allowed-origins` não corresponder ao endereço usado no navegador, a interface do MLflow mostra `INTERNAL_ERROR` mesmo com a API funcionando.

`scripts/preflight.py` lê as variáveis do processo, então o arquivo de ambiente precisa estar exportado no shell antes de executá-lo. A operação detalhada de campanhas e diagnósticos está em [Operação e Diagnóstico](Operacao-e-Diagnostico).

Limites conhecidos do perfil: Kafka de nó único, SQLite no MLflow, volumes Docker locais sem cópia de segurança automática e MinIO comunitário compilado de uma versão de outubro de 2025 (projeto arquivado, licença AGPL). Não é um ambiente de produção.

## Estado das capacidades

| Capacidade | Classificação | Evidência |
|---|---|---|
| Subcomandos da CLI listados | Implementado | `continual-bench --help` e `<subcomando> --help` |
| `run`, `smoke`, `matrix`, `typed`, `campaign` locais | Validado | `tests/integration/application/test_application.py`, `tests/unit/config/test_config_files.py` e `tests/integration/application/test_matrix_checkpoint_resume.py` |
| Planejamento e contrato das DAGs | Validado | `tests/integration/orchestration/test_benchmark_dags.py` |
| Perfil Compose com serviços reais | Experimental | Testes `services` (`tests/e2e/infrastructure/test_services.py`) exigem a pilha ativa e não rodam no CI |
| Restauração automática de checkpoint remoto no perfil local | Pendente | `application/runner.py` lê apenas `LocalCheckpoints`; nenhum código baixa o checkpoint publicado no MinIO |
