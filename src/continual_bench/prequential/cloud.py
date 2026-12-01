"""Prequential workloads on the existing Step Functions and AWS Batch lifecycle."""

from __future__ import annotations

import logging
import os
import pickle
import platform
import re
import time
from pathlib import Path

from continual_bench.application.cloud import layout, planning
from continual_bench.application.cloud.contracts import (
    BENCHMARK_MEMORY_MIB,
    BENCHMARK_VCPUS,
    SPOT_BACKEND,
    RunUnit,
    run_identity,
)
from continual_bench.application.cloud.costs import attempt_estimate
from continual_bench.infrastructure.object_store import get_json, put_json_once, sha256_bytes, sha256_path

WORKLOAD = "prequential"
LOGGER = logging.getLogger(__name__)


def source_reference(store, dataset: dict, *, read_body: bool) -> dict:
    if dataset["adapter"] == "synthetic":
        return {"kind": "synthetic", "sha256": dataset.get("sha256")}
    expected = dataset.get("sha256")
    if not expected or not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise ValueError(f"{dataset['name']}: a verified input SHA-256 is required")
    key = dataset.get("s3_key") or layout.matrix_source_key(dataset["name"], expected)
    if not key.startswith("datasets/"):
        raise ValueError(f"{dataset['name']}: source must be in the managed datasets prefix")
    head = store.head(key)
    if head is None:
        raise ValueError(f"Missing source object {store.uri(key)}")
    if head.sha256 != expected or (dataset.get("version_id") and dataset["version_id"] != head.version_id):
        raise ValueError(f"Source checksum metadata or object version differs for {store.uri(key)}")
    if read_body:
        if hasattr(store, "object_digest"):
            actual = store.object_digest(key, version_id=head.version_id)
        else:
            actual = sha256_bytes(store.get_bytes(key))
        if actual != expected:
            raise ValueError(f"Source body checksum differs for {store.uri(key)}")
    return {
        "kind": "object",
        "key": key,
        "uri": store.uri(key),
        "version_id": head.version_id,
        "size": head.size,
        "sha256": expected,
    }


def inspect_profile(release, profile: dict, *, batch=None) -> dict:
    if batch is None:
        from continual_bench.infrastructure.aws.session import client

        batch = client("batch", region_name=release.region)
    pinned = release.job_definitions["benchmark"]
    definitions = batch.describe_job_definitions(jobDefinitions=[pinned])["jobDefinitions"]
    if len(definitions) != 1 or definitions[0]["status"] != "ACTIVE":
        raise ValueError(f"Revision-qualified Batch job definition is inactive or missing: {pinned}")
    job = definitions[0]
    container = job["containerProperties"]
    if container["image"] != release.images["runtime"].uri or job["platformCapabilities"] != ["FARGATE"]:
        raise ValueError("Batch job definition image digest or compute platform differs from the release")
    resources = {item["type"]: item["value"] for item in container["resourceRequirements"]}
    requested = profile["vcpus"], profile["memory_mib"]
    if requested != (BENCHMARK_VCPUS, BENCHMARK_MEMORY_MIB):
        raise ValueError("Fargate benchmarks require 1 vCPU and 2048 MiB")
    if (float(resources["VCPU"]), int(resources["MEMORY"])) != requested:
        raise ValueError(f"Configured resources differ from revision-qualified Batch definition {pinned}")
    return {
        "name": "release",
        "job_definition": pinned,
        "vcpus": profile["vcpus"],
        "memory_mib": profile["memory_mib"],
        "ephemeral_gib": container.get("ephemeralStorage", {}).get("sizeInGiB", 20),
        "architecture": container.get("runtimePlatform", {}).get("cpuArchitecture", "X86_64"),
        "batch_attempts": job.get("retryStrategy", {}).get("attempts", 1),
    }


def build_cloud_plan(ctx, request, release, *, dry_run=False) -> tuple[dict, dict]:
    from continual_bench.prequential.grid_store import load_axis
    from continual_bench.prequential.plan import build_plan, load_campaign

    root = Path(ctx.project_root)
    spec = request.matrix
    config_sha = planning.file_sha256(root, spec.path)
    if config_sha != spec.sha256:
        raise ValueError(f"Campaign file SHA-256 mismatch for {spec.path} in {release.git_sha}")
    if not release.prequential:
        raise ValueError(f"Release {release.git_sha} predates the prequential workflow")
    running_sha = ctx.env.get("BENCH_GIT_REVISION")
    if running_sha and release.git_sha != running_sha:
        raise ValueError("Control Lambda and requested release have different Git revisions")
    config = load_campaign(root / spec.path)
    config.pop("tracking_uri", None)
    config.update(use_mlflow=spec.use_mlflow)
    if spec.use_mlflow:
        config["tracking_uri"] = spec.tracking_uri
    axis = None
    if spec.grid_sha256:
        axis = load_axis(
            ctx.store, config_sha, spec.grid_sha256, release.git_sha, config["dataset"].get("sha256")
        )
        if config["cost"]["mode"] != "retrospective":
            raise ValueError("An external retrospective axis requires a retrospective campaign configuration")
        config["cost"].update(axis["cost"])
    initial = build_plan(config)
    if not initial["units"]:
        raise ValueError("No runnable prequential units")
    if not dry_run and initial["cost_grid"]["requires_preparation"]:
        raise ValueError("Run aws prequential-prepare-grid and supply --grid-sha256 before submitting")

    profile = ctx.prequential_profile(release, initial["config"]["resources"])
    retries = request.max_attempts * profile["batch_attempts"]
    if retries > spec.max_task_attempts:
        raise ValueError(
            f"Batch retries × Step Functions submissions yields {retries} task attempts "
            f"per unit, above the requested limit of {spec.max_task_attempts}"
        )
    estimate = attempt_estimate(
        started_ms=0,
        stopped_ms=request.run_timeout_seconds * 1000,
        vcpus=profile["vcpus"],
        memory_gib=profile["memory_mib"] / 1024,
        ephemeral_gib=profile["ephemeral_gib"],
        prices=ctx.prices(),
    )
    estimate["scope"] = "Fargate task reservations at on-demand prices and configured runtime only"
    estimate["max_task_attempts_per_unit"] = retries
    estimate["planned_total_usd"] = estimate["total_usd"] * len(initial["units"]) * retries
    if not dry_run and estimate["planned_total_usd"] > spec.max_fargate_usd:
        raise ValueError(
            f"Fargate reservation estimate USD {estimate['planned_total_usd']:.2f} exceeds "
            f"the requested limit of USD {spec.max_fargate_usd:.2f}"
        )
    spot = release.benchmark_compute == SPOT_BACKEND
    requested_parallel = min(request.max_parallel or (32 if spot else 4), len(initial["units"]))
    try:
        capacity = ctx.capacity(requested_parallel, queue_excess=True)
    except planning.CapacityError as error:
        if not dry_run:
            raise
        capacity = {"blocker": str(error)}
    concurrency = min(requested_parallel, capacity.get("max_parallel_admitted", requested_parallel))
    capacity["requested_parallel"] = requested_parallel
    capacity["concurrency"] = concurrency
    capacity["memory_mib_at_admitted_concurrency"] = concurrency * profile["memory_mib"]
    # Active admission already verifies actual capacity before streaming the source.
    try:
        source = source_reference(ctx.store, config["dataset"], read_body=not dry_run)
    except ValueError as error:
        if not dry_run:
            raise
        source = {"sha256": config["dataset"].get("sha256"), "blocker": str(error)}
    release_contract = {
        "aws_campaign_id": request.campaign_id,
        "git_sha": release.git_sha,
        "runtime_image": release.images["runtime"].digest,
        "job_definition": profile["job_definition"],
        "control_function": release.control_function,
        "compute": release.benchmark_compute,
        "resources": profile,
        "workflow": release.prequential,
        "configuration_sha256": config_sha,
        "retrospective_grid_sha256": spec.grid_sha256,
        "source_object": source,
    }
    scientific = build_plan(config, release=release_contract)
    units = []
    for member in scientific["units"]:
        params = {
            "prequential_unit": member,
            "prequential_plan_id": scientific["id"],
            "use_mlflow": spec.use_mlflow,
            "source_sha256": source.get("sha256"),
        }
        if axis and member["policy"] == "oracle":
            params["oracle_surface"] = axis["surfaces"][f"{member['model']}/{member['seed']}"]
        contract = {
            "protocol": member["protocol"],
            "kind": WORKLOAD,
            "params": params,
            "release": release_contract,
        }
        run_id, contract_sha = run_identity(request.campaign_id, contract)
        units.append(
            RunUnit(
                run_id=run_id,
                campaign_id=request.campaign_id,
                kind=WORKLOAD,
                params=params,
                contract=contract,
                contract_sha256=contract_sha,
                job_name=f"cb-{request.campaign_id}-{run_id}",
                unit_key=layout.unit_key(request.campaign_id, run_id),
                labels={field: str(member[field]) for field in ("dataset", "policy", "seed", "model")},
            ).model_dump(mode="json")
        )
    plan = {
        "version": planning.PLAN_VERSION,
        "campaign_id": request.campaign_id,
        "request": request.model_dump(mode="json"),
        "release": release.model_dump(mode="json"),
        "snapshot": None,
        "units": units,
        "prequential": scientific,
        "concurrency": concurrency,
        "mode": "distributed" if len(units) > planning.INLINE_LIMIT else "inline",
        "timeouts": {
            "queue_seconds": request.queue_timeout_seconds,
            "run_seconds": request.run_timeout_seconds,
            "task_seconds": (request.queue_timeout_seconds + request.run_timeout_seconds)
            * profile["batch_attempts"]
            + 300,
        },
        "max_attempts": request.max_attempts,
    }
    return plan, {"capacity": capacity, "estimate": estimate, "source": source, "profile": profile}


class _CheckpointAdapter:
    def __init__(self, checkpoint, grant):
        self.checkpoint = checkpoint
        self.grant = grant
        self.directory = checkpoint.output

    def load(self):
        document = self.checkpoint.load()
        if document is None:
            return None
        if "prequential_state" in document:
            return document.pop("prequential_state")
        return pickle.loads(document.pop("prequential"))

    def save(self, fingerprint, state):
        if self.checkpoint.due():
            self.checkpoint.save({"prequential_state": (fingerprint, state)}, force=True)
        self.grant.check_publication()


def _optional_mirror(config, scientific, marker):
    if not config["use_mlflow"]:
        return
    try:
        from mlflow.tracking import MlflowClient

        mirror = MlflowClient(tracking_uri=config["tracking_uri"])
        name = "continual-bench-prequential"
        experiment = mirror.get_experiment_by_name(name)
        experiment_id = experiment.experiment_id if experiment else mirror.create_experiment(name)
        tag = "continual_bench_unit_id"
        unit_id = scientific["id"]
        runs = mirror.search_runs([experiment_id], f"tags.{tag} = '{unit_id}'", max_results=1)
        run = runs[0] if runs else mirror.create_run(experiment_id, tags={tag: unit_id})
        mirror.set_tag(run.info.run_id, "s3_final_manifest", marker["scientific_final"]["uri"])
        for name in ("dataset", "revision", "model", "policy", "seed", "alpha"):
            mirror.log_param(run.info.run_id, name, scientific[name])
        mirror.set_terminated(run.info.run_id)
    except Exception:
        LOGGER.warning("Optional MLflow mirror failed; S3 final remains authoritative", exc_info=True)


def _artifact(store, reference):
    key = reference["key"]
    head = store.head(key)
    if (
        head is None
        or head.sha256 != reference["sha256"]
        or head.size != reference["size"]
        or head.version_id != reference["version_id"]
    ):
        raise ValueError(f"Invalid prequential publication reference: {key}")
    return reference


def execute_unit(store, cloud_unit, workdir: Path, env: dict) -> dict:
    """Run one planned trajectory, sharing the evaluator and Parquet pipeline with the local CLI."""
    from continual_bench.application.cloud.checkpoints import SpotAttempt, SpotCheckpoint
    from continual_bench.models.training.callbacks import GracefulTerminationHandler
    from continual_bench.prequential.artifacts import (
        finalize_unit,
        publish_attempt,
        read_manifest,
        selected_unit,
        unit_attempt_prefix,
    )
    from continual_bench.prequential.engine import run_unit
    from continual_bench.prequential.grid_store import load_surface
    from continual_bench.prequential.sources import open_source

    if cloud_unit.kind != WORKLOAD:
        raise ValueError(f"Unsupported workload: {cloud_unit.kind}")
    identity, checksum = run_identity(cloud_unit.campaign_id, cloud_unit.contract)
    if (identity, checksum) != (cloud_unit.run_id, cloud_unit.contract_sha256):
        raise ValueError("Prequential unit differs from its execution contract")
    cloud = get_json(store, layout.plan_key(cloud_unit.campaign_id))
    if cloud_unit.model_dump(mode="json") not in cloud["units"]:
        raise ValueError("Prequential unit does not belong to the immutable campaign plan")
    plan = cloud["prequential"]
    scientific = cloud_unit.params["prequential_unit"]
    release = plan["release"]
    for key, expected in (
        ("BENCH_GIT_REVISION", release["git_sha"]),
        ("BENCH_IMAGE_DIGEST", release["runtime_image"]),
    ):
        if env.get("AWS_BATCH_JOB_ID") and env.get(key) != expected:
            raise ValueError(f"Worker environment {key} differs from the release")
    final_key = layout.final_key(cloud_unit.campaign_id, cloud_unit.run_id)
    if store.head(final_key) is not None:
        final = get_json(store, final_key)
        if final.get("contract_sha256") != cloud_unit.contract_sha256:
            raise ValueError("Prequential completion marker differs from the execution contract")
        _artifact(store, final["scientific_final"])
        return final

    job_id = env.get("AWS_BATCH_JOB_ID")
    attempt_id = layout.attempt_key_for(job_id, env.get("AWS_BATCH_JOB_ATTEMPT"))
    if not job_id and env.get("BENCH_PREQUENTIAL_LOCAL_ATTEMPT"):
        attempt_id = env["BENCH_PREQUENTIAL_LOCAL_ATTEMPT"]
    with GracefulTerminationHandler() as stop:
        grant = SpotAttempt(
            store, cloud_unit, job_id or "local", attempt_id, stop_requested=lambda: stop.terminated
        )
        grant.acquire()
        checkpoint = SpotCheckpoint(
            store,
            cloud_unit,
            workdir / "checkpoint-files",
            grant.attempt,
            interval=float(env.get("BENCH_CHECKPOINT_INTERVAL_SECONDS", "60")),
            requested=lambda: stop.terminated,
        )
        ref = selected_unit(store, plan, scientific)
        if ref is None:
            prefix = unit_attempt_prefix(plan, scientific)
            for key in store.list(prefix):
                previous = key.removeprefix(prefix).split("/")
                if len(previous) != 2 or previous[1] != "receipt.json":
                    continue
                grant.check_publication(strict=True)
                try:
                    ref = finalize_unit(store, plan, scientific, previous[0])
                except (ValueError, KeyError, FileNotFoundError):
                    LOGGER.warning("Failed to verify previous attempt receipt %s", store.uri(key))
                    continue
                break
        if ref is None:
            source_path = None
            source_ref = release["source_object"]
            started = time.perf_counter()
            if source_ref["kind"] == "object":
                name = Path(plan["config"]["dataset"]["filename"]).name
                source_path = workdir / name
                source_path = store.download(
                    source_ref["key"],
                    source_path,
                    **({"version_id": source_ref["version_id"]} if hasattr(store, "object_digest") else {}),
                )
                if sha256_path(source_path) != source_ref["sha256"]:
                    raise ValueError("Downloaded source body differs from the plan")
            source = open_source(plan["config"], input_path=source_path)
            download_and_preparation_seconds = time.perf_counter() - started
            prepared = None
            if surface := cloud_unit.params.get("oracle_surface"):
                prepared = load_surface(store, surface, scientific)
            result = run_unit(
                plan,
                scientific,
                source,
                disk_checkpoint=_CheckpointAdapter(checkpoint, grant),
                prepared=prepared,
            )
            result.tables["resources"].append(
                {
                    "metric": "source_open_seconds",
                    "value": download_and_preparation_seconds,
                    "unit": "seconds",
                }
            )
            grant.check_publication(strict=True)
            publish_attempt(
                store,
                plan,
                scientific,
                attempt_id,
                result.tables,
                snapshots=result.snapshots,
                execution={
                    "attempt_id": attempt_id,
                    "resumed_from": checkpoint.resumed,
                    "architecture": platform.machine(),
                    "python": platform.python_version(),
                    "download_and_preparation_seconds": download_and_preparation_seconds,
                    "source": source.metadata,
                    "release": release,
                },
            )
            grant.check_publication(strict=True)
            ref = finalize_unit(store, plan, scientific, attempt_id)
        winner = read_manifest(store, ref)
        selected_attempt = read_manifest(store, winner["selected_attempt"])
        marker = {
            "version": "prequential-worker-final-v1",
            "run_id": cloud_unit.run_id,
            "contract_sha256": cloud_unit.contract_sha256,
            "scientific_final": _artifact(store, ref),
            "attempt": selected_attempt["attempt"],
            "use_mlflow": cloud_unit.params["use_mlflow"],
        }
        _, created = put_json_once(store, final_key, marker)
        if created:
            _optional_mirror(plan["config"], scientific, marker)
        return marker


def run_environment(release: dict) -> None:
    threads = str(release["resources"]["vcpus"])
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = threads
