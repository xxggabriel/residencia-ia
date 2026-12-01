.PHONY: test lint format install-hooks smoke compose-check aws-validate aws-smoke aws-images aws-lambda \
        prequential-list prequential-plan prequential-run aws-prequential-plan aws-prequential-submit \
        aws-bootstrap aws-dataset aws-campaign \
        aws-mlflow-ui aws-studio-ui aws-cancel aws-teardown aws-teardown-all

REPOSITORY ?= xxggabriel/residencia-ia
OVERRIDES ?= infra/params/runtime-overrides.example.json
PROFILE ?= smoke
STATE ?= state/prequential/$(PROFILE)
PREQUENTIAL_DIR := configs/campaigns/prequential
PREQUENTIAL_CONFIG := $(PREQUENTIAL_DIR)/$(PROFILE).yaml

test:
	MLFLOW_ASYNC_LOGGING_THREADPOOL_SIZE=1 uv run --frozen pytest -q -n 6 --dist=loadfile

lint:
	uv run ruff check src tests dags examples scripts

format:
	uv run ruff format src tests dags examples scripts
	uv run ruff check --fix src tests dags examples scripts

install-hooks:
	git config core.hooksPath .githooks
	chmod +x .githooks/*

smoke:
	uv run continual-bench smoke --state state/smoke --samples 600 --baselines

compose-check:
	docker compose --env-file .env.example config --quiet

prequential-list:
	@printf '%s\n' $(notdir $(basename $(wildcard $(PREQUENTIAL_DIR)/*.yaml)))

prequential-plan:
	uv run --frozen continual-bench prequential plan "$(PREQUENTIAL_CONFIG)"

prequential-run:
	uv run --frozen continual-bench prequential run "$(PREQUENTIAL_CONFIG)" --state "$(STATE)" \
		$(if $(SOURCE),--source "$(SOURCE)")

aws-prequential-plan aws-prequential-submit:
	@test -n "$(BENCH_BUCKET)" && test -n "$(RELEASE_SHA)" && test -n "$(MAX_FARGATE_USD)" || { \
		echo "Defina BENCH_BUCKET, RELEASE_SHA e MAX_FARGATE_USD." >&2; exit 1; }
	@checksum=$$(shasum -a 256 "$(PREQUENTIAL_CONFIG)") && \
		uv run --frozen continual-bench aws prequential-submit \
			--bucket "$(BENCH_BUCKET)" --release "$(RELEASE_SHA)" --max-fargate-usd "$(MAX_FARGATE_USD)" \
			--config "$(PREQUENTIAL_CONFIG)" --config-sha256 "$${checksum%% *}" \
			$(if $(CAMPAIGN_ID),--campaign-id "$(CAMPAIGN_ID)") \
			$(if $(GRID_SHA256),--grid-sha256 "$(GRID_SHA256)") \
			$(if $(MAX_PARALLEL),--max-parallel "$(MAX_PARALLEL)") \
			$(if $(RUN_TIMEOUT_SECONDS),--run-timeout-seconds "$(RUN_TIMEOUT_SECONDS)") \
			$(if $(QUEUE_TIMEOUT_SECONDS),--queue-timeout-seconds "$(QUEUE_TIMEOUT_SECONDS)") \
			$(if $(RESUME),--resume "$(RESUME)") \
			$(if $(filter aws-prequential-plan,$@),--dry-run)

aws-validate:
	CFN_LINT="uvx --from cfn-lint==1.60.0 cfn-lint" uv run python scripts/aws/validate_templates.py
	uv run python scripts/aws/validate_asl.py infra/statemachines/benchmark.asl.json infra/statemachines/dataset.asl.json

aws-smoke:
	uv run continual-bench aws local-smoke --root state/aws-local-smoke

aws-images:
	docker buildx build --platform linux/amd64 -f docker/aws/Dockerfile --target runtime -t continual-bench-runtime:local --load .
	docker buildx build --platform linux/amd64 -f docker/aws/Dockerfile --target ml -t continual-bench-ml:local --load .
	docker run --rm --platform linux/amd64 continual-bench-runtime:local
	bash scripts/aws/check_inference_image.sh continual-bench-ml:local

aws-lambda:
	uv run python scripts/aws/build_control_lambda.py local --output build/control.zip --build-output build/build-output.json

aws-bootstrap:
	REPOSITORY=$(REPOSITORY) OVERRIDES=$(OVERRIDES) scripts/aws/bootstrap.sh

aws-dataset:
	scripts/aws/start_dataset.sh "$(REQUEST)" $(if $(SUFFIX),"$(SUFFIX)")

aws-campaign:
	scripts/aws/start_campaign.sh "$(REQUEST)" $(if $(SUFFIX),"$(SUFFIX)")

aws-mlflow-ui:
	uv run continual-bench aws mlflow-url

aws-studio-ui:
	uv run continual-bench aws studio-url

aws-cancel:
	@if [ -z "$(CAMPAIGN)" ]; then echo "Uso: make aws-cancel CAMPAIGN=<id>"; exit 1; fi
	scripts/aws/cancel_campaign.sh "$(CAMPAIGN)" $(if $(EXECUTION_NAME),"$(EXECUTION_NAME)")

aws-teardown:
	scripts/aws/teardown.sh

aws-teardown-all:
	scripts/aws/teardown.sh --with-cicd

