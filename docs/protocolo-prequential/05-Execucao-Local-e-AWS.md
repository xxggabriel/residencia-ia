# Executar benchmarks prequential

## Local

Os comandos usam as dependências do lock do repositório. `plan` expande perfis, capacidades dos estimadores, seeds, geometria, regra de preços, cardinalidade factual e limites do replay. `preflight` também abre a fonte e verifica os bytes, o esquema, as classes, a ordem e a representação preparada. Para uma fonte real, passe `--source` ou configure `BENCH_DATASETS`.

```bash
uv sync --frozen --extra datasets --extra large-datasets --extra services --extra dev
make prequential-list
make prequential-plan PROFILE=smoke-multiclass
uv run --frozen continual-bench prequential preflight configs/campaigns/prequential/smoke-multiclass.yaml
MLFLOW_TRACKING_URI=http://127.0.0.1:1 \
  make prequential-run PROFILE=smoke-multiclass
```

O padrão é `PROFILE=smoke`. Para uma fonte local, passe `SOURCE=/caminho/arquivo`
ao alvo `prequential-run`. Use `STATE` para escolher o diretório de estado.

O comando retorna `final_uri`. Use essa referência para regenerar os CSVs e as figuras.

```bash
uv run --frozen continual-bench prequential report "$FINAL_URI" \
  --state state/prequential/smoke-multiclass --output-dir state/prequential/smoke-multiclass/report
uv run --frozen pytest -q tests/unit/prequential
```

Use `smoke.yaml` para o perfil binário, `smoke-multiclass.yaml` para seis classes e rótulos atrasados e `smoke-references.yaml` para Oracle, UPF, CARA e a grade retrospectiva. Os dois primeiros incluem atualização por evento. Repetir o mesmo comando de execução com a mesma revisão, configuração, fonte e diretório reutiliza as unidades já consolidadas. Se a unidade foi interrompida, o checkpoint retoma no próximo lote ou snapshot. Use a mesma revisão e o mesmo ambiente ao retomar.

Nos perfis retrospectivos, `run` calcula primeiro o eixo comum e expande o plano resolvido. `prepare-axis` calcula o mesmo eixo e grava uma configuração local resolvida para inspeção ou reuso.

```bash
uv run --frozen continual-bench prequential prepare-axis \
  configs/campaigns/prequential/electricity-upf.yaml \
  --source state/datasets/electricity.arff --output /tmp/electricity-resolved.json
```

## Notebooks de análise de drift

Use um kernel `python3` com NumPy, pandas, SciPy, scikit-learn, Matplotlib, seaborn, PyYAML e XGBoost. O mesmo ambiente precisa ter IPython, ipykernel, nbformat e nbclient para executar os geradores. Use `DRIFT_DATA_DIR` para apontar para uma pasta com as fontes locais: `airlines.arff` do OpenML, `electricity.arff` normalizado e os dois CSVs do INSECTS. O Airlines usa o ARFF para analisar os atributos categóricos e reproduz a codificação do CSV da campanha na simulação. Os notebooks versionados guardam as figuras e tabelas das execuções completas.

Execute um gerador por vez a partir da raiz. Passe `DRIFT_FAST=1` e grave em `/tmp` para um teste com uma seed e grades reduzidas. Remova a variável para obter os resultados de análise. `DRIFT_LOG` registra o progresso das matrizes e políticas. Após a execução, `extract.py` extrai as imagens PNG e resume as saídas, inclusive erros. [Protocolo e resultados do ajuste](04-Hiperparametros-e-Ajuste.md)

```bash
DRIFT_LOG=/tmp/drift-airlines.log python notebooks/_build/gen_airlines.py notebooks/drift_airlines.ipynb
python notebooks/_build/extract.py notebooks/drift_airlines.ipynb /tmp/figuras-airlines
```

Em uma execução sequencial em macOS ARM64, com 10 núcleos, 16 GiB de RAM, Python 3.13.5 e XGBoost 3.2.0, a geração completa levou 2 min 34 s no Airlines, 1 min 15 s no Electricity e 23 min 23 s no INSECTS. As três execuções usaram até quatro threads nas bibliotecas numéricas.

Para validar no motor, crie uma cópia `/tmp/<campanha>-tuned.yaml`, dê à configuração o nome `<campanha>-tuned` e aplique somente os valores que passaram no segundo estágio. Preserve o dataset, a coorte, os modelos, as políticas e as seeds 42, 43 e 44. Use o CSV numérico original no motor para Airlines, o ARFF normalizado para Electricity e os CSVs admitidos para INSECTS. Mantenha o YAML versionado para o fluxo de releases, que verifica seu SHA. Use um diretório de estado para cada configuração e execute separadamente de qualquer notebook.

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:1 .venv/bin/continual-bench prequential run \
  /tmp/electricity-upf-tuned.yaml --source /caminho/electricity.arff --state /tmp/electricity-upf-tuned-state
.venv/bin/continual-bench prequential report "$FINAL_URI" \
  --output-dir /tmp/electricity-upf-tuned-report
```

Copie `final_uri` da saída de `run` para `FINAL_URI`. Em `dados/por-seed.csv`, compare as métricas `accuracy`, `full_fits` e `fine_tunes` por estimador, política e seed, usando a avaliação operacional quando houver pontos adicionais na grade de preços. Some `full_fits` e `fine_tunes` para comparar o total de promoções.

Na validação local dos perfis ajustados, o motor levou 415 s no Airlines e 338 s no Electricity. Os relatórios levaram 248 s e 180 s, respectivamente. Os tempos incluem as grades de preço resolvidas para essas configurações. [Comparação no motor local](04-Hiperparametros-e-Ajuste.md#validação-no-motor-real)

## AWS

A integração reutiliza o Step Functions Standard, o Map, as filas Batch e a publicação S3 do repositório. Cada job executa uma trajetória inteira. Uma release da mesma revisão deve incluir a versão publicada do workflow, suas funções qualificadas e a definição Batch com imagem por digest. O SHA da configuração é verificado contra o conteúdo empacotado nessa release. O preflight ativo também valida a fila, a capacidade, o orçamento, a versão e o corpo dos objetos.

O exemplo usa o perfil sintético binário. Exporte `BENCH_BUCKET` e `RELEASE_SHA` com o bucket
de dados e o SHA completo da release publicada. O Makefile calcula o SHA-256 do perfil.
Use `aws-prequential-plan` para validar o pedido sem iniciar a campanha e
`aws-prequential-submit` para iniciar a execução.

```bash
make aws-prequential-plan PROFILE=smoke MAX_FARGATE_USD=10
make aws-prequential-submit PROFILE=smoke MAX_FARGATE_USD=10
```

Para perfis reais, publique a fonte e prepare o eixo quando exigido pelo perfil.
Os alvos AWS aceitam `GRID_SHA256`, `MAX_PARALLEL`, `RUN_TIMEOUT_SECONDS`,
`QUEUE_TIMEOUT_SECONDS`, `CAMPAIGN_ID` e `RESUME`. Para opções adicionais,
consulte `uv run --frozen continual-bench aws prequential-submit --help`.

Uma nova submissão usa o nome do arquivo YAML sem a extensão e o horário de início em UTC com precisão de microssegundos, como `smoke--20261201t143025123456z`. Use `--campaign-id` para escolher um nome base. O ID retornado identifica a execução inicial no Step Functions, o prefixo `campaigns/<id>/` no S3 e os jobs do Batch. Os artefatos científicos ficam em `campaigns/<id>/prequential-v1/` e podem ser consultados no Athena com o mesmo ID. A submissão usa uma release com suporte a IDs datados no planejador e no worker.

Use `PROFILE=smoke-multiclass` para a segunda verificação. Consulte o status com `aws prequential-status --execution-arn "$EXECUTION_ARN"`. Reenvie o mesmo pedido com `CAMPAIGN_ID` igual ao ID completo retornado para recuperar a execução anterior. Para retomar unidades faltantes de uma execução encerrada, acrescente `RESUME` com um token de retomada ao mesmo pedido. O token distingue a retomada no Step Functions e mantém a data da submissão original, o prefixo S3 e a identidade do plano. O worker readmite somente unidades pendentes, reaproveita recibos já escritos e restaura checkpoints quando presentes. Veja a [semântica de StartExecution](https://docs.aws.amazon.com/step-functions/latest/apireference/API_StartExecution.html).

A publicação da fonte real usa `aws prequential-publish-source --bucket "$BENCH_BUCKET" --config "$CFG" --input "$SOURCE"`. A preparação de um eixo retrospectivo usa `aws prequential-prepare-grid --bucket "$BENCH_BUCKET" --config "$CFG" --release "$RELEASE_SHA" --input "$SOURCE"`; forneça o SHA retornado em `--grid-sha256`. O plano verifica a associação entre eixo, fontes, configuração e release. O worker Oracle lê a superfície correspondente ao seu modelo e seed. As políticas causais recebem a grade de preços e as observações disponíveis nas suas próprias fronteiras.

A DAG manual `benchmark_drift_retraining` recebe bucket, ID da campanha, revisão da release, caminho e digest da configuração, digest opcional do eixo, perfil de recursos, limites de concorrência, tempo, orçamento e retomada. `dry_run` é booleano e começa em `true`. `use_mlflow` é booleano e começa em `false`. Nesse modo o worker ignora URI herdada e usa S3 e Batch. O espelho opcional exige `tracking_uri`. A espera usa o triggerer do Airflow 3. XCom contém referências de execução, plano e consolidação. O perfil `release` verifica a reserva de 1 vCPU e 2048 MiB na definição Batch publicada. O produto entre as tentativas do Batch e as submissões permitidas entra na admissão.

Na DAG, deixe `campaign_id` vazio para usar o nome do YAML. A data usada no ID vem do início da execução da DAG e permanece a mesma nas tentativas do operador. Para retomar, informe o ID completo da campanha anterior e o token em `resume`.

Para pedidos JSON, use `make aws-campaign REQUEST=<arquivo.json>` para submeter uma campanha
e `make aws-dataset REQUEST=<arquivo.json>` para preparar um dataset. Ambos aceitam `SUFFIX`
para distinguir uma retomada.

## Verificações e capacidade

O worker do Batch grava snapshots e blocos de previsões no disco efêmero da tarefa. Os checkpoints
do Spot arquivam os arquivos por conteúdo e restauram a trajetória a partir do último limite confirmado,
incluindo os rótulos ainda pendentes. O replay abre uma versão do modelo por vez.

Os smokes locais provam o encadeamento de configuração, amostra, treino, métricas, monitores, checkpoints, Parquet e relatório. A perspectiva de custo computacional vem de contagens de inferência, tipos de ajuste e tempos separados por etapa. O limite do replay estritamente futuro para B fronteiras e uma versão emitida por fronteira é B(B−1)/2, mais B pares do estado inicial. No perfil INSECTS de 10.000 eventos, os limites são 666 pares para Abrupt e 1.081 para Incremental-Abrupt-Reoccurring. Publicar probabilidades de todos os pares aumenta o volume proporcionalmente aos eventos pontuados e às classes. Os planos futuros Zia têm validação por fixtures de representação. A materialização integral das suas trajetórias e checkpoints, o particionamento distribuído do replay, arrays Batch e comparação entre tamanhos de CPU/RAM ainda precisam de medição.

Em 30/11/2026, a leitura da AWS em `us-east-1` confirmou filas de execução e preparação `DISABLED`, ambientes com 64 vCPU Spot e 16 vCPU on-demand de preparo, e definição ativa com 2 vCPU e 4 GiB. O teto teórico do Spot é de 32 workers quando a fila está aberta, sob disponibilidade efetiva. A release observada era anterior ao executor. A confirmação por digest do corpo cobriu os dois objetos INSECTS e Electricity. O objeto da representação numérica de Airlines não foi encontrado. O smoke remoto com a imagem desta revisão e a projeção calibrada em latência de jobs AWS seguem pendentes. Testes do caminho do worker sobre o ObjectStore local exercitam o contrato sem iniciar jobs. Em uma verificação adicional, três trajetórias sintéticas multiclasse foram produzidas em CPU local com retreino periódico e rótulos atrasados, publicadas no bucket S3 gerenciado e consolidadas em 3/3. O relatório foi regenerado diretamente desse manifesto, com 47 arquivos CSV e 22 figuras em cada formato PNG, PDF e SVG.

No smoke retrospectivo local em Darwin ARM64, a mediana do UPF foi 0,185 s por trajetória, incluindo 0,075 s em política e 0,074 s em replay. A mediana do CARA-T foi 0,103 s, dos quais 0,072 s em replay. Esses tempos excluem espera do Batch e I/O no S3.

Uma projeção com dados do smoke remoto usa a duração por trajetória, a taxa de inferência dos pares, o tempo de download/preparo e os tempos de fila e startup. A capacidade efetiva limita a concorrência do Map. Multiplique durações por reserva de vCPU, memória e armazenamento por tarefa para estimar USD no perfil. Compare com os tempos e o faturamento atribuível do serviço em registros próprios. O replay integral é quadrático nas fronteiras quando uma versão é emitida em cada uma delas, e extrapolações dos fixtures locais não incluem Spot, I/O S3 ou cold start.
