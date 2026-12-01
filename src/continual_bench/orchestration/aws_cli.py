"""`continual-bench aws <action>`: entry points of CodeBuild, Batch jobs and operators."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _store(args):
    if getattr(args, "local_root", None):
        from continual_bench.infrastructure.object_store import LocalObjectStore

        return LocalObjectStore(args.local_root)
    from continual_bench.infrastructure.aws.s3 import S3ObjectStore

    bucket = args.bucket or os.environ.get("BENCH_BUCKET")
    if not bucket:
        raise SystemExit("--bucket or BENCH_BUCKET is required (or --local-root for offline runs)")
    return S3ObjectStore(bucket, kms_key_id=os.environ.get("BENCH_KMS_KEY_ID"))


def _emit(value):
    print(json.dumps(value, indent=2, default=str))


def acquire(args):
    from continual_bench.application.cloud.contracts import DatasetRequest
    from continual_bench.application.cloud.snapshots import acquire as run

    request = DatasetRequest(
        dataset=args.dataset,
        scope=args.scope,
        revision=args.revision,
        mode=args.mode,
        import_uri=args.import_uri,
    )
    store = _store(args)
    importer = getattr(store, "download_uri", None)
    with tempfile.TemporaryDirectory(dir=args.workdir) as workdir:
        result = run(
            store,
            request.snapshot(),
            workdir,
            mode=request.mode,
            import_uri=request.import_uri,
            importer=importer,
        )
    _emit(
        {k: result[k] for k in ("raw_manifest_uri", "created")}
        | {
            "files": [
                {k: f.get(k) for k in ("name", "sha256", "bytes", "retrieval", "version_id")}
                for f in result["files"]
            ]
        }
    )


def prepare(args):
    from continual_bench.application.cloud.contracts import DatasetRequest
    from continual_bench.application.cloud.snapshots import prepare_snapshot
    from continual_bench.evaluation.system_metrics import SystemMetricsSampler

    snapshot = DatasetRequest(
        dataset=args.dataset, scope=args.scope, revision=args.revision, mode="prepare"
    ).snapshot()
    with (
        tempfile.TemporaryDirectory(dir=args.workdir) as workdir,
        SystemMetricsSampler(workdir, 5) as sampler,
    ):
        result = prepare_snapshot(
            _store(args), snapshot, workdir, image_digest=os.environ.get("BENCH_IMAGE_DIGEST")
        )
    _emit(
        {
            "reused": result["reused"],
            "rows": result["prepared"]["rows"],
            "sha256": result["prepared"]["sha256"],
            "resources": sampler.report()["summary"],
        }
    )


def publish_snapshot(args):
    from continual_bench.application.cloud.contracts import DatasetRequest
    from continual_bench.application.cloud.snapshots import publish_snapshot as run

    snapshot = DatasetRequest(
        dataset=args.dataset, scope=args.scope, revision=args.revision, mode="prepare"
    ).snapshot()
    result = run(_store(args), snapshot)
    _emit({k: result[k] for k in ("manifest_uri", "marker_uri", "created", "snapshot_id")})


def publish_matrix_source(args):
    from continual_bench.application.cloud.matrix_sources import publish_source

    if not args.local_root and not os.environ.get("BENCH_KMS_KEY_ID"):
        raise SystemExit("BENCH_KMS_KEY_ID must contain the data bucket KMS key ARN")
    with tempfile.TemporaryDirectory() as workdir:
        _emit(
            publish_source(
                _store(args),
                args.dataset,
                cache=args.cache,
                workdir=workdir,
                examples=args.examples,
                seed=args.seed,
                real_directory=args.real_directory,
                download=args.download,
            )
        )


def run_unit(args):
    from continual_bench.application.cloud.contracts import RunUnit
    from continual_bench.infrastructure.object_store import get_json, split_uri

    workdir = Path(args.workdir or tempfile.mkdtemp(prefix="cb-run-"))
    workdir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if args.local_root or not env.get("S3_ENDPOINT_URL"):
        store = _store(args)
        key = split_uri(args.unit_uri)[1] if "://" in args.unit_uri else args.unit_uri
        manifest = get_json(store, key)
        if manifest["kind"] == "prequential":
            from continual_bench.prequential.cloud import execute_unit, run_environment

            unit = RunUnit.model_validate(manifest)
            if key != unit.unit_key or ("://" in args.unit_uri and args.unit_uri != store.uri(unit.unit_key)):
                raise ValueError("Prequential unit URI does not match the selected object store")
            run_environment(unit.contract["release"])
            try:
                result = execute_unit(store, unit, workdir, env)
            except InterruptedError as error:
                _emit({"status": "interrupted", "reason": str(error)})
                raise SystemExit(75) from None
            _emit(result)
            return

    from continual_bench.application.cloud.dependencies import (
        build_aws_runtime,
        build_cli_runtime,
        build_container_runtime,
    )
    from continual_bench.application.cloud.worker import run_unit as execute
    from continual_bench.infrastructure.aws.emf import emit

    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    if args.local_root:
        runtime = build_cli_runtime(args.local_root, env=env)
    elif env.get("S3_ENDPOINT_URL"):
        runtime = build_container_runtime(
            bucket=args.bucket or env.get("BENCH_BUCKET", "benchmarks"),
            endpoint_url=env.get("S3_ENDPOINT_URL"),
            mlflow_tracking_uri=env.get("MLFLOW_TRACKING_URI"),
            env=env,
        )
    else:
        bucket = args.bucket or env.get("BENCH_BUCKET")
        if not bucket:
            raise SystemExit("--bucket or BENCH_BUCKET is required (or --local-root for offline runs)")
        runtime = build_aws_runtime(
            bucket,
            kms_key_id=env.get("BENCH_KMS_KEY_ID"),
            inference_image=env.get("BENCH_INFERENCE_IMAGE"),
            mlflow_tracking_uri=env.get("MLFLOW_TRACKING_URI"),
            enable_sagemaker_experiments=env.get("BENCH_SAGEMAKER_EXPERIMENTS", "false") == "true",
            enable_model_registry=env.get("BENCH_MODEL_REGISTRY", "false") == "true",
            env=env,
        )

    code = execute(runtime.store, args.unit_uri, workdir, runtime=runtime, emit=emit)
    sys.exit(code)


def run_seed(args):
    from continual_bench.orchestration.aws_campaign import resolve_campaign_config, run_seed_aws

    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    if args.workdir:
        Path(args.workdir).mkdir(parents=True, exist_ok=True)
    config = resolve_campaign_config(
        config_ref=args.config,
        payload_uri=args.payload_uri,
        protocol=args.protocol,
        dataset=args.dataset,
        campaign=args.campaign,
        model=args.model,
        model_params=args.model_params,
        policies=args.policies,
        seeds=args.seeds,
        seed=args.seed,
        staleness_mode=args.staleness_mode,
        overrides=args.overrides,
        output_dir=args.output_dir,
        tracking_uri=args.tracking_uri,
    )
    seed_val = args.seed if args.seed is not None else config.seeds[0]
    result = run_seed_aws(
        config,
        seed_val,
        env_name=args.env,
        output_dir=args.output_dir,
        tracking_uri=args.tracking_uri,
        workdir=args.workdir,
    )
    _emit(result)
    sys.exit(int(result.get("exit_code", 0)))


def submit_prequential(args):
    from continual_bench.prequential.launch import launch_campaign

    _emit(launch_campaign(vars(args)))


def status_prequential(args):
    from continual_bench.prequential.launch import describe_execution

    _emit(describe_execution({"execution_arn": args.execution_arn, "region": args.region}))


def prepare_prequential_grid(args):
    from continual_bench.infrastructure.object_store import sha256_path
    from continual_bench.prequential.grid_store import prepare_grid
    from continual_bench.prequential.plan import load_campaign
    from continual_bench.prequential.sources import open_source

    if not args.local_root and not os.environ.get("BENCH_KMS_KEY_ID"):
        raise SystemExit("BENCH_KMS_KEY_ID must contain the data bucket KMS key ARN")
    deployed = os.environ.get("BENCH_GIT_REVISION")
    if not deployed:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        deployed = result.stdout.strip()
        tracked_changes = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        )
        if tracked_changes.stdout.strip():
            raise ValueError("Prepare the retrospective axis from a clean checkout of the release")
    if deployed != args.release:
        raise ValueError("The retrospective axis must be prepared by its benchmark release revision")
    config = load_campaign(args.config)
    source = open_source(config, input_path=args.input)
    _emit(prepare_grid(_store(args), config, source, sha256_path(args.config), deployed))


def publish_prequential_source(args):
    from continual_bench.application.cloud.layout import matrix_source_key
    from continual_bench.infrastructure.object_store import ObjectExists
    from continual_bench.prequential.plan import load_campaign
    from continual_bench.prequential.sources import open_source

    if not args.local_root and not os.environ.get("BENCH_KMS_KEY_ID"):
        raise SystemExit("BENCH_KMS_KEY_ID must contain the data bucket KMS key ARN")
    config = load_campaign(args.config)
    dataset = config["dataset"]
    if dataset["adapter"] == "synthetic":
        raise ValueError("Synthetic fixtures require no published source")
    open_source(config, input_path=args.input)
    store = _store(args)
    key = dataset.get("s3_key") or matrix_source_key(dataset["name"], dataset["sha256"])
    if not key.startswith("datasets/"):
        raise ValueError("Prequential sources must be under the managed datasets prefix")
    try:
        item = store.put_file(key, args.input, if_absent=True, sha256=dataset["sha256"])
    except ObjectExists:
        item = store.head(key)
        if item is None or item.sha256 != dataset["sha256"]:
            raise
    _emit({"uri": item.uri, "sha256": item.sha256, "bytes": item.size, "version_id": item.version_id})


def consolidate_campaign(args):
    from continual_bench.orchestration.aws_campaign import consolidate_aws, resolve_campaign_config

    config = resolve_campaign_config(
        config_ref=args.config,
        payload_uri=args.payload_uri,
        protocol=args.protocol,
        dataset=args.dataset,
        campaign=args.campaign,
        model=args.model,
        model_params=args.model_params,
        policies=args.policies,
        seeds=args.seeds,
        staleness_mode=args.staleness_mode,
        overrides=args.overrides,
        output_dir=args.output_dir,
        tracking_uri=args.tracking_uri,
    )
    result = consolidate_aws(
        config,
        env_name=args.env,
        output_dir=args.output_dir,
        tracking_uri=args.tracking_uri,
    )
    _emit(result)


def run_campaign_aws(args):
    from continual_bench.orchestration.aws_campaign import resolve_campaign_config, submit_aws_campaign

    config = resolve_campaign_config(
        config_ref=args.config,
        payload_uri=args.payload_uri,
        protocol=args.protocol,
        dataset=args.dataset,
        campaign=args.campaign,
        model=args.model,
        model_params=args.model_params,
        policies=args.policies,
        seeds=args.seeds,
        seed=args.seed,
        staleness_mode=args.staleness_mode,
        overrides=args.overrides,
        output_dir=args.output_dir,
        tracking_uri=args.tracking_uri,
    )
    result = submit_aws_campaign(
        config,
        job_queue=args.job_queue,
        job_definition=args.job_definition,
        env_name=args.env,
        output_dir=args.output_dir,
        tracking_uri=args.tracking_uri,
        vcpus=args.vcpus,
        memory_mib=args.memory_mib,
        dry_run=args.dry_run,
    )
    _emit(result)


def selftest(args):
    """Image contract: imports, CLI entry point, locked runtime and scientific stack."""
    import importlib
    import importlib.util
    import platform

    checks = {"python": platform.python_version(), "machine": platform.machine()}
    modules = {
        "runtime": [
            "continual_bench.evaluation.stream_benchmark",
            "continual_bench.evaluation.stream_benchmark",
            "continual_bench.infrastructure.tracking",
            "continual_bench.application.cloud.worker",
            "continual_bench.infrastructure.aws.s3",
            "continual_bench.infrastructure.aws.experiments",
            "continual_bench.infrastructure.aws.mlflow_tracking",
            "continual_bench.models.training.loop",
            "duckdb",
            "pyarrow",
            "xgboost",
            "boto3",
        ],
        "ml": [
            "continual_bench.orchestration.sagemaker",
            "continual_bench.infrastructure.aws.experiments",
            "continual_bench.infrastructure.aws.mlflow_tracking",
            "continual_bench.models.stream_models",
            "continual_bench.models.training.loop",
            "pandas",
            "xgboost",
            "scipy",
        ],
    }[args.role]
    for name in modules:
        importlib.import_module(name)
    if args.role == "runtime":
        # MLflow's native async logging must be installed, yet only imported once a run logs.
        missing = [m for m in ("mlflow", "sagemaker_mlflow") if importlib.util.find_spec(m) is None]
        if missing:
            raise SystemExit(f"runtime image lacks MLflow async logging packages: {missing}")
    forbidden = [m for m in ("mlflow", "confluent_kafka", "airflow") if m in sys.modules]
    if forbidden:
        raise SystemExit(f"AWS profile imported forbidden services: {forbidden}")
    if args.require_x86_64 and platform.machine() != "x86_64":
        raise SystemExit(f"image architecture is {platform.machine()}, expected x86_64")
    _emit({**checks, "role": args.role, "imports": modules, "status": "ok"})


def local_smoke(args):
    """CI smoke with fixtures: plan → four parallel unit processes → consolidate, no AWS calls."""
    from continual_bench.application.cloud import layout, lifecycle, planning
    from continual_bench.application.cloud.contracts import CampaignRequest
    from continual_bench.application.cloud.fixtures import publish_fixture_release, publish_fixture_snapshot
    from continual_bench.application.cloud.snapshots import verify_snapshot
    from continual_bench.infrastructure.object_store import LocalObjectStore, get_json

    root = Path(args.root).resolve()
    store = LocalObjectStore(root / "store")
    snapshot = publish_fixture_snapshot(store, root, args.dataset)
    release = publish_fixture_release(store)
    request = CampaignRequest(
        campaign_id=args.campaign, snapshot=snapshot.model_dump(), max_parallel=args.parallel
    )
    plan = planning.build_plan(
        request, release, snapshot_manifest=verify_snapshot(store, snapshot), project_root="."
    )
    published = planning.publish_plan(store, plan)
    codes, running, pending = {}, {}, list(enumerate(published["items"]))
    while pending or running:
        while pending and len(running) < published["concurrency"]:
            index, item = pending.pop(0)
            env = {
                **os.environ,
                "AWS_BATCH_JOB_ID": f"local-{index}",
                "AWS_BATCH_JOB_ATTEMPT": "1",
                "OMP_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "BENCH_IMAGE_DIGEST": release.images["runtime"].digest,
            }
            running[index] = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "continual_bench.cli",
                    "aws",
                    "run-unit",
                    "--local-root",
                    str(root / "store"),
                    "--unit-uri",
                    store.uri(layout.unit_key(item["campaign_id"], item["run_id"])),
                    "--workdir",
                    str(root / "work" / item["run_id"]),
                ],
                env=env,
                stdout=subprocess.DEVNULL,
            )
        for index, process in list(running.items()):
            if process.poll() is not None:
                codes[index] = running.pop(index).returncode
        time.sleep(0.2)
    items = published["items"]
    results = [
        {"run_id": item["run_id"], "status": "SUCCEEDED" if codes[i] == 0 else "FAILED"}
        for i, item in enumerate(items)
    ]
    summary = lifecycle.consolidate(store, args.campaign, results)
    windows = []
    for index, item in enumerate(items):
        status = get_json(
            store,
            layout.attempt_status_key(
                item["campaign_id"], item["run_id"], layout.attempt_key_for(f"local-{index}", 1)
            ),
        )
        windows.append((status["started_at"], status["finished_at"]))
    codes = [codes[i] for i in range(len(items))]
    overlap = max(start for start, _ in windows) < min(end for _, end in windows)
    _emit({**summary, "exit_codes": codes, "overlapping": overlap, "store": str(root / "store")})
    if not summary["complete"]:
        sys.exit(1)


def plan_command(args):
    from continual_bench.orchestration.aws_control import Context, plan_campaign

    request = json.loads(Path(args.request).read_text())
    _emit(plan_campaign(Context(), {"request": request}))


def refresh_prices(args):
    from continual_bench.infrastructure.aws.pricing import fetch

    snapshot = fetch(args.region)
    Path(args.output).write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n")
    _emit({k: v.get("status") for k, v in snapshot["prices"].items()})


def query(args):
    from continual_bench.infrastructure.aws.athena import run_query

    sql = Path(args.sql).read_text()
    for name, value in (item.split("=", 1) for item in args.param):
        if not value.replace("-", "").replace("_", "").isalnum():
            raise SystemExit(f"parameter {name} must be alphanumeric with - or _")
        sql = sql.replace("${" + name + "}", value)
    _emit(run_query(sql, workgroup=args.workgroup, database=args.database))


def reconcile(args):
    from continual_bench.application.cloud import lifecycle
    from continual_bench.infrastructure.aws.batch import BatchJobs

    store = _store(args)
    jobs = BatchJobs(args.queue or os.environ["BENCH_JOB_QUEUE"])
    for attempt in range(args.checks):
        report = lifecycle.reconcile_campaign(store, jobs, args.campaign, args.reason)
        if report["clean"]:
            break
        if attempt + 1 < args.checks:
            time.sleep(args.interval)
    _emit(report)
    sys.exit(0 if report["clean"] else 1)


def cancel(args):
    from continual_bench.application.cloud.lifecycle import cancel_campaign
    from continual_bench.infrastructure.aws.session import client

    execution_name = args.execution_arn.rsplit(":", 1)[-1]
    if execution_name != args.campaign and not execution_name.startswith(f"{args.campaign}--"):
        raise SystemExit("execution ARN does not belong to this campaign")
    cancel_campaign(_store(args), args.campaign)
    client("stepfunctions").stop_execution(
        executionArn=args.execution_arn,
        error="CampaignCancelled",
        cause=f"cancelled by operator for campaign {args.campaign}",
    )
    args.reason = "operator cancellation"
    reconcile(args)


def mlflow_url(args):
    from continual_bench.infrastructure.aws.mlflow_tracking import presigned_mlflow_url

    result = presigned_mlflow_url(
        args.arn,
        project=args.project,
        expires_in_seconds=args.expires,
        session_duration_seconds=args.session_duration,
    )
    _emit(result)


def studio_url(args):
    """Generate URLs to access SageMaker AI Studio, Unified Studio portal, and MLflow UI."""
    from continual_bench.infrastructure.aws.mlflow_tracking import presigned_mlflow_url
    from continual_bench.infrastructure.aws.session import client as make_client

    sm = make_client("sagemaker")
    links: dict[str, str] = {}

    # 1. SageMaker AI Studio / Classic Studio Presigned URL
    try:
        domains = sm.list_domains().get("Domains", [])
        for d in domains:
            d_id = d.get("DomainId")
            ups = sm.list_user_profiles(DomainIdEquals=d_id).get("UserProfiles", [])
            for u in ups:
                if u.get("Status") == "InService":
                    try:
                        resp = sm.create_presigned_domain_url(
                            DomainId=d_id,
                            UserProfileName=u["UserProfileName"],
                            SessionExpirationDurationInSeconds=args.session_duration,
                        )
                        links["sagemaker_studio_url"] = resp["AuthorizedUrl"]
                        links["sagemaker_domain_id"] = d_id
                        break
                    except Exception:
                        continue
            if "sagemaker_studio_url" in links:
                break
    except Exception as err:
        links["sagemaker_studio_error"] = str(err)

    # 2. SageMaker Unified Studio Portal URL (via Amazon DataZone)
    try:
        dz = make_client("datazone")
        dz_domains = dz.list_domains().get("items", [])
        if dz_domains:
            links["sagemaker_unified_studio_portal"] = dz_domains[0].get("portalUrl", "")
            links["sagemaker_unified_studio_domain_id"] = dz_domains[0].get("id", "")
    except Exception as err:
        links["sagemaker_unified_studio_error"] = str(err)

    # 3. SageMaker MLflow UI Presigned URL
    try:
        mf = presigned_mlflow_url(
            args.arn,
            project=args.project,
            expires_in_seconds=args.expires,
            session_duration_seconds=args.session_duration,
            sagemaker_client=sm,
        )
        links["sagemaker_mlflow_url"] = mf.get("authorized_url", "")
        links["sagemaker_mlflow_arn"] = mf.get("arn", "")
    except Exception as err:
        links["sagemaker_mlflow_error"] = str(err)

    _emit(links)


def configure(parser: argparse.ArgumentParser):
    sub = parser.add_subparsers(dest="aws_command", required=True)

    def add(name, handler, *options, store=True):
        command = sub.add_parser(name)
        if store:
            command.add_argument("--bucket")
            command.add_argument("--local-root")
        for option in options:
            option(command)
        command.set_defaults(aws_handler=handler)
        return command

    def dataset(command):
        command.add_argument("--dataset", required=True, choices=["fraud", "social", "ecommerce"])
        command.add_argument("--scope", required=True, choices=["smoke", "full"])
        command.add_argument("--revision", default="pinned")
        command.add_argument("--workdir", default=None)

    add(
        "acquire",
        acquire,
        dataset,
        lambda c: (
            c.add_argument("--mode", default="download", choices=["download", "import"]),
            c.add_argument("--import-uri"),
        ),
    )
    add("prepare", prepare, dataset)
    add("publish-snapshot", publish_snapshot, dataset)
    matrix_source = add("publish-matrix-source", publish_matrix_source)
    matrix_source.add_argument("--dataset", required=True)
    matrix_source.add_argument("--cache", default="state/datasets")
    matrix_source.add_argument("--real-directory")
    matrix_source.add_argument("--examples", type=int, default=100)
    matrix_source.add_argument("--seed", type=int, default=42)
    matrix_source.add_argument("--download", action="store_true")
    add(
        "run-unit",
        run_unit,
        lambda c: (c.add_argument("--unit-uri", required=True), c.add_argument("--workdir")),
    )

    def campaign_options(command):
        command.add_argument("--config", default=None)
        command.add_argument("--payload-uri", default=None)
        command.add_argument("--protocol", choices=["cara", "upf"], default=None)
        command.add_argument("--dataset", default=None)
        command.add_argument("--campaign", default=None)
        command.add_argument("--model", default=None)
        command.add_argument("--model-params", default=None)
        command.add_argument("--policies", default=None)
        command.add_argument("--seeds", default=None)
        command.add_argument("--staleness-mode", choices=["relative", "absolute"], default=None)
        command.add_argument("--overrides", default=None)
        command.add_argument("--env", default="aws")
        command.add_argument("--output-dir", default=None)
        command.add_argument("--tracking-uri", default=None)

    add(
        "run-seed",
        run_seed,
        campaign_options,
        lambda c: (
            c.add_argument("--seed", type=int, default=None),
            c.add_argument("--workdir", default=None),
        ),
        store=False,
    )
    add("consolidate", consolidate_campaign, campaign_options, store=False)
    add(
        "run-campaign",
        run_campaign_aws,
        campaign_options,
        lambda c: (
            c.add_argument("--seed", type=int, default=None),
            c.add_argument("--vcpus", default=None),
            c.add_argument("--memory-mib", type=int, default=None),
            c.add_argument("--job-queue", default=os.environ.get("BENCH_JOB_QUEUE", "continual-bench-jobs")),
            c.add_argument(
                "--job-definition",
                default=os.environ.get("BENCH_JOB_DEFINITION", "continual-bench-benchmark"),
            ),
            c.add_argument("--dry-run", action="store_true"),
        ),
        store=False,
    )
    add(
        "selftest",
        selftest,
        lambda c: (
            c.add_argument("--role", choices=["runtime", "ml"], default="runtime"),
            c.add_argument("--require-x86-64", action="store_true"),
        ),
        store=False,
    )
    add(
        "local-smoke",
        local_smoke,
        lambda c: (
            c.add_argument("--root", default="state/aws-local-smoke"),
            c.add_argument("--campaign", default="local-smoke"),
            c.add_argument("--dataset", choices=["fraud", "social", "ecommerce"], default="social"),
            c.add_argument("--parallel", type=int, default=4),
            c.add_argument("--timeout", type=int, default=900),
        ),
        store=False,
    )
    add("plan", plan_command, lambda c: c.add_argument("--request", required=True), store=False)
    prequential = add("prequential-submit", submit_prequential, store=False)
    prequential.add_argument("--bucket", default=os.environ.get("BENCH_BUCKET", ""))
    prequential.add_argument("--campaign-id", required=True)
    prequential.add_argument("--release", required=True)
    prequential.add_argument("--config", required=True)
    prequential.add_argument("--config-sha256", required=True)
    prequential.add_argument("--grid-sha256")
    prequential.add_argument("--resource-profile", choices=["release"], default="release")
    prequential.add_argument("--dry-run", action="store_true")
    prequential.add_argument("--use-mlflow", action="store_true")
    prequential.add_argument("--tracking-uri")
    prequential.add_argument("--max-fargate-usd", type=float, required=True)
    prequential.add_argument("--max-task-attempts", type=int, default=5)
    prequential.add_argument("--max-attempts", type=int, default=1)
    prequential.add_argument("--max-parallel", type=int, default=2)
    prequential.add_argument("--run-timeout-seconds", type=int, default=900)
    prequential.add_argument("--queue-timeout-seconds", type=int, default=900)
    prequential.add_argument("--resume")
    prequential_status = add("prequential-status", status_prequential, store=False)
    prequential_status.add_argument("--execution-arn", required=True)
    prequential_status.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    prequential_source = add("prequential-publish-source", publish_prequential_source)
    prequential_source.add_argument("--config", required=True, type=Path)
    prequential_source.add_argument("--input", required=True, type=Path)
    prequential_grid = add("prequential-prepare-grid", prepare_prequential_grid)
    prequential_grid.add_argument("--config", required=True, type=Path)
    prequential_grid.add_argument("--release", required=True)
    prequential_grid.add_argument("--input", type=Path)
    add(
        "refresh-prices",
        refresh_prices,
        lambda c: (
            c.add_argument("--region", default="us-east-1"),
            c.add_argument("--output", default="configs/contracts/aws-prices.us-east-1.json"),
        ),
        store=False,
    )
    add(
        "query",
        query,
        lambda c: (
            c.add_argument("sql"),
            c.add_argument("--param", action="append", default=[]),
            c.add_argument("--workgroup", default="continual-bench"),
            c.add_argument("--database", default="continual_bench"),
        ),
        store=False,
    )

    def stop(command):
        command.add_argument("--campaign", required=True)
        command.add_argument("--queue")
        command.add_argument("--project", default=os.environ.get("BENCH_STACK", "continual-bench"))
        command.add_argument("--checks", type=int, default=10)
        command.add_argument("--interval", type=int, default=30)

    add("reconcile", reconcile, stop, lambda c: c.add_argument("--reason", default="operator reconciliation"))
    add("cancel", cancel, stop, lambda c: c.add_argument("--execution-arn", required=True))
    add(
        "mlflow-url",
        mlflow_url,
        lambda c: (
            c.add_argument("--arn", default=None),
            c.add_argument("--project", default="continual-bench"),
            c.add_argument("--expires", type=int, default=300),
            c.add_argument("--session-duration", type=int, default=43200),
        ),
        store=False,
    )
    add(
        "studio-url",
        studio_url,
        lambda c: (
            c.add_argument("--arn", default=None),
            c.add_argument("--project", default="continual-bench"),
            c.add_argument("--expires", type=int, default=300),
            c.add_argument("--session-duration", type=int, default=43200),
        ),
        store=False,
    )


def handle(args):
    args.aws_handler(args)
