"""Campaign planning: resolve the release and snapshot, expand the matrix, publish the plan first.

Each matrix combination becomes an independent `RunUnit` with a deterministic `run_id`
derived from the campaign and its execution contract (protocol, parameters, snapshot,
release image and job definition, tracking profile). The plan is written once; re-planning
the same campaign must reproduce it byte for byte, otherwise the request is refused.
"""

import hashlib
from pathlib import Path

from continual_bench.infrastructure.object_store import ObjectExists, get_json, put_json, put_json_once

from . import layout
from .contracts import (
    EVALUATION_PROTOCOL,
    OFFLINE_MATRIX_FAMILIES,
    SPOT_BACKEND,
    STREAM_METRICS_PROTOCOL,
    CampaignRequest,
    ReleaseManifest,
    RunUnit,
    run_identity,
)

PLAN_VERSION = "campaign-plan-v1"
INLINE_LIMIT = 40  # Larger fan-outs use a Distributed Map reading items from S3.


class CampaignConflict(ValueError):
    """The campaign already has a different plan (another release, snapshot or matrix)."""


class CapacityError(ValueError):
    """Quota, compute environment or queue cannot run the requested parallelism."""


def resolve_release(store, release: str) -> ReleaseManifest:
    if release == "latest":
        pointer = get_json(store, layout.LATEST_RELEASE)
        release = pointer["git_sha"]
    return ReleaseManifest(**get_json(store, layout.release_key(release)))


def file_sha256(project_root, relative) -> str:
    path = Path(project_root) / relative
    if not path.resolve().is_relative_to(Path(project_root).resolve()):
        raise ValueError("configuration path escapes the project root")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def admit_capacity(
    concurrency: int,
    vcpus_per_job: float,
    *,
    quota_vcpus: float,
    queue: dict,
    queue_excess: bool = False,
) -> dict:
    """Check the regional quota and the queue against the parallel tasks.

    On-demand campaigns fail when the requested parallelism does not fit. Spot campaigns
    (``queue_excess``) submit every unit at once: Batch starts as many tasks as the quota and
    the compute environment allow and keeps the rest RUNNABLE, so only a single task that can
    never start is refused.
    """
    required = concurrency * vcpus_per_job
    evidence = {
        "concurrency": concurrency,
        "vcpus_per_job": vcpus_per_job,
        "required_vcpus": required,
        "fargate_vcpu_quota": quota_vcpus,
        "queue": queue,
    }
    if queue.get("queue_state") != "ENABLED" or queue.get("queue_status") != "VALID":
        raise CapacityError(f"job queue not usable: {queue.get('queue_state')}/{queue.get('queue_status')}")
    limit = min(queue["max_vcpus"], quota_vcpus)
    running = int(limit // vcpus_per_job)
    evidence["max_parallel_admitted"] = running
    if queue_excess:
        if running < 1:
            raise CapacityError(f"a {vcpus_per_job}-vCPU task exceeds the usable limit of {limit} vCPUs")
        evidence["running_in_parallel"] = min(running, concurrency)
        evidence["queued"] = max(0, concurrency - running)
        return evidence
    if required > queue["max_vcpus"]:
        raise CapacityError(f"{required} vCPUs exceed the compute environment limit {queue['max_vcpus']}")
    if required > quota_vcpus:
        raise CapacityError(f"{required} vCPUs exceed the regional Fargate quota {quota_vcpus}")
    return evidence


def _zia_units(request, release, snapshot_manifest, tracking_sha256, stream_manifest=None):
    snapshot = request.snapshot
    for policy in request.matrix.policies:
        for seed in request.matrix.seeds:
            params = {
                "dataset": request.dataset,
                "scope": request.scope,
                "policy": policy,
                "tracking": request.tracking,
            }
            labels = {"policy": policy, "dataset": request.dataset, "scope": request.scope}
            # Omit default values for the original one-seed full-retention
            # requests so existing immutable plans and run IDs remain valid.
            if (
                "seeds" in request.matrix.model_fields_set
                or request.matrix.kind == "stream"
                or request.matrix.iterative_training
                or request.matrix.artifact_mode == "metrics_only"
            ):
                params["seed"] = seed
                labels["seed"] = str(seed)
                from continual_bench.datasets.streams import stream_spec

                labels["model"] = stream_spec(request.dataset).model
            if request.matrix.artifact_mode != "full":
                params["artifact_mode"] = request.matrix.artifact_mode
            if request.matrix.iterative_training:
                from continual_bench.config import IterativeTrainingConfig

                params["iterative_training"] = IterativeTrainingConfig.model_validate(
                    {**request.matrix.iterative_training, "seed": seed}
                ).model_dump(mode="json")
            if seed in request.matrix.metric_cache_sources:
                params["matrix_metrics_cache"] = request.matrix.metric_cache_sources[seed].model_dump()
            if snapshot is not None:
                params["snapshot"] = snapshot.model_dump()
                extra = {
                    "snapshot": {
                        "id": snapshot.snapshot_id,
                        "manifest_sha256": snapshot_manifest["manifest_sha256"],
                        "prepared_sha256": snapshot_manifest["prepared"]["sha256"],
                    }
                }
            else:
                if stream_manifest is None:
                    raise ValueError("stream planning requires a verified prepared stream manifest")
                expected = request.source_digests[request.dataset]
                if stream_manifest["prepared_sha256"] != expected:
                    raise ValueError("prepared stream differs from the requested source digest")
                params["source_sha256"] = expected
                extra = {"stream_source": dict(stream_manifest)}
            yield "zia", params, labels, extra


def _matrix_units(request, release, project_root):
    from continual_bench.application.matrix import ExperimentMatrix, case_key, describe
    from continual_bench.config import Config, EpochConfig, TypedConfig, load_model
    from continual_bench.datasets.catalog import CATALOG

    if request.matrix.kind == "project_suite":
        from continual_bench.application.project_suite import project_configurations

        matrix = request.matrix.model_dump(exclude={"kind", "seed"})
        matrix["seeds"] = [request.matrix.seed]
        cases = project_configurations(matrix, release.git_sha)
        configs = [
            (Config if case["kind"] == "binary" else EpochConfig).model_validate(case["config"])
            for case in cases
        ]
        matrix_id = "project-suite-v1"
    elif request.matrix.kind == "benchmark":
        workload = request.matrix
        datasets = [
            {
                "name": name,
                **({"samples": workload.samples} if workload.samples is not None else {}),
                **({"label_delay": workload.label_delay} if workload.label_delay is not None else {}),
                **({"params": dict(workload.dataset_params)} if workload.dataset_params else {}),
            }
            for name in workload.datasets
        ]
        models = [
            {"name": name, **({"params": dict(workload.model_params)} if workload.model_params else {})}
            for name in workload.models
        ]
        strategies = [
            {
                "detector": {"name": detector},
                "policy": {"name": policy, **dict(workload.policy_params)},
            }
            for detector in workload.detectors
            for policy in workload.policies
        ]
        typed_policies = tuple(p for p in workload.policies if p in ("none", "online", "periodic")) or (
            "online",
        )
        if workload.evaluator == "binary":
            configs, seen_keys = [], set()
            all_strategies = []
            for mode in workload.modes:
                if mode == "streaming":
                    mode_strategies = [
                        {"detector": {"name": "none"}, "policy": {"name": "online", "action": "learn_one"}}
                    ]
                elif mode == "offline":
                    mode_strategies = [{"detector": {"name": "none"}, "policy": {"name": "none"}}]
                else:
                    mode_strategies = []
                    for policy in workload.policies:
                        if policy == "online":
                            mode_strategies.append(
                                {
                                    "detector": {"name": "none"},
                                    "policy": {"name": "online", "action": "learn_one"},
                                }
                            )
                        elif policy == "drift":
                            for detector in workload.detectors:
                                mode_strategies.append(
                                    {
                                        "detector": {"name": detector},
                                        "policy": {"name": "drift", **dict(workload.policy_params)},
                                    }
                                )
                        else:
                            mode_strategies.append(
                                {
                                    "detector": {"name": "none"},
                                    "policy": {"name": policy, **dict(workload.policy_params)},
                                }
                            )
                for strategy in mode_strategies:
                    if strategy not in all_strategies:
                        all_strategies.append(strategy)
                mode_plan = ExperimentMatrix.model_validate(
                    {
                        "name": request.campaign_id,
                        "evaluator": workload.evaluator,
                        "datasets": datasets,
                        "models": models,
                        "strategies": mode_strategies,
                        "modes": (mode,),
                        "typed_policies": typed_policies,
                        "seeds": workload.seeds,
                        "base": workload.base,
                        "on_incompatible": workload.on_incompatible,
                    }
                ).plan()
                for cfg in mode_plan["cases"]:
                    k = case_key(cfg)
                    if k not in seen_keys:
                        seen_keys.add(k)
                        configs.append(cfg)
            matrix_id = ExperimentMatrix.model_validate(
                {
                    "name": request.campaign_id,
                    "evaluator": workload.evaluator,
                    "datasets": datasets,
                    "models": models,
                    "strategies": all_strategies,
                    "modes": workload.modes,
                    "typed_policies": typed_policies,
                    "seeds": workload.seeds,
                    "base": workload.base,
                    "on_incompatible": workload.on_incompatible,
                }
            ).identity()
        else:
            plan = ExperimentMatrix.model_validate(
                {
                    "name": request.campaign_id,
                    "evaluator": workload.evaluator,
                    "datasets": datasets,
                    "models": models,
                    "strategies": strategies,
                    "modes": workload.modes,
                    "typed_policies": typed_policies,
                    "seeds": workload.seeds,
                    "base": workload.base,
                    "on_incompatible": workload.on_incompatible,
                }
            ).plan()
            configs, matrix_id = plan["cases"], plan["matrix"]
    else:
        loaded = load_model(ExperimentMatrix, str(Path(project_root) / request.matrix.path))
        base = dict(loaded.base)
        if getattr(request.matrix, "max_seconds", None) is not None:
            base["max_seconds"] = request.matrix.max_seconds
        if getattr(request.matrix, "artifact_mode", None) is not None:
            base["artifact_mode"] = request.matrix.artifact_mode
        if base != loaded.base:
            loaded = loaded.model_copy(update={"base": base})
        plan = loaded.plan()
        configs, matrix_id = plan["cases"], plan["matrix"]
    missing = {
        describe(config)["dataset"]
        for config in configs
        if CATALOG.get(describe(config)["dataset"]).family not in OFFLINE_MATRIX_FAMILIES
    } - request.source_digests.keys()
    if missing:
        raise ValueError(f"matrix needs published source_digests for: {', '.join(sorted(missing))}")
    for config in configs:
        coordinates = describe(config)
        family = CATALOG.get(coordinates["dataset"]).family
        if (
            family in ("openml", "usp_stream")
            and not isinstance(config, EpochConfig)
            and config.dataset.params
        ):
            label = "OpenML" if family == "openml" else "USP stream"
            raise ValueError(f"{label} matrix inputs are resolved exclusively by their published digest")
        if family not in (*OFFLINE_MATRIX_FAMILIES, "openml", "usp_stream") and not isinstance(
            config, EpochConfig
        ):
            raise ValueError(f"prepared source {coordinates['dataset']} requires the epochs evaluator")
        evaluator = {Config: "binary", TypedConfig: "typed", EpochConfig: "epochs"}[type(config)]
        params = {
            "evaluator": evaluator,
            "config": config.model_dump(mode="json"),
            "case_key": case_key(config),
            "matrix": matrix_id,
        }
        if family not in OFFLINE_MATRIX_FAMILIES:
            params["source_sha256"] = request.source_digests[coordinates["dataset"]]
        if request.execution_stamp:
            params["execution_stamp"] = request.execution_stamp
        if request.mlflow_experiment:
            params["mlflow_experiment"] = request.mlflow_experiment
        labels = {k: str(v) for k, v in coordinates.items() if v is not None}
        yield "matrix_case", params, labels, {"matrix": matrix_id}


def build_plan(
    request: CampaignRequest,
    release: ReleaseManifest,
    *,
    snapshot_manifest=None,
    stream_manifest=None,
    project_root=".",
) -> dict:
    tracking_sha256 = file_sha256(project_root, request.tracking)
    if request.matrix.kind in {"zia", "stream"}:
        expansions = _zia_units(request, release, snapshot_manifest, tracking_sha256, stream_manifest)
    else:
        expansions = _matrix_units(request, release, project_root)
    spot = release.benchmark_compute == SPOT_BACKEND
    release_contract = {
        "git_sha": release.git_sha,
        "runtime_image": release.images["runtime"].digest,
        "job_definition": release.job_definitions["benchmark"],
        **({"compute": SPOT_BACKEND} if spot else {}),
    }
    units = []
    for kind, params, labels, extra in expansions:
        contract = {
            "protocol": (
                STREAM_METRICS_PROTOCOL
                if kind == "zia" and params.get("artifact_mode") == "metrics_only"
                else EVALUATION_PROTOCOL
                if kind == "zia"
                else f"matrix-{params['evaluator']}"
            ),
            "kind": kind,
            "params": params,
            "tracking_sha256": tracking_sha256,
            "release": release_contract,
            **extra,
        }
        run_id, contract_sha256 = run_identity(request.campaign_id, contract)
        units.append(
            RunUnit(
                run_id=run_id,
                campaign_id=request.campaign_id,
                kind=kind,
                params=params,
                contract=contract,
                contract_sha256=contract_sha256,
                job_name=f"cb-{request.campaign_id}-{run_id}",
                unit_key=layout.unit_key(request.campaign_id, run_id),
                labels=labels,
            )
        )
    if len({u.run_id for u in units}) != len(units):
        raise ValueError("matrix produced duplicate execution contracts")
    if not units:
        raise ValueError("campaign matrix expanded to no runnable units")
    # Fargate Spot submits up to 32 units at once; Batch runs as many as the vCPU quota allows.
    concurrency = min(request.max_parallel or (32 if spot else 4), len(units))
    recorded_request = request.model_dump(mode="json")
    if request.matrix.kind in {"zia", "stream"}:
        for field in ("seeds", "artifact_mode", "iterative_training", "metric_cache_sources"):
            if field not in request.matrix.model_fields_set:
                recorded_request["matrix"].pop(field, None)
    if not spot:
        recorded_request.setdefault("max_parallel", 4)  # Match existing legacy plan documents.
    return {
        "version": PLAN_VERSION,
        "campaign_id": request.campaign_id,
        "request": recorded_request,
        "release": release.model_dump(mode="json"),
        "snapshot": (
            {
                "id": request.snapshot.snapshot_id,
                "manifest_uri": snapshot_manifest["manifest_uri"],
                "manifest_sha256": snapshot_manifest["manifest_sha256"],
            }
            if request.snapshot
            else None
        ),
        "units": [u.model_dump(mode="json") for u in units],
        "concurrency": concurrency,
        "mode": "distributed" if len(units) > INLINE_LIMIT else "inline",
        "timeouts": {
            "queue_seconds": request.queue_timeout_seconds,
            "run_seconds": request.run_timeout_seconds,
            "task_seconds": request.queue_timeout_seconds + request.run_timeout_seconds + 300,
        },
        "max_attempts": request.max_attempts,
    }


def map_items(plan: dict, store) -> list[dict]:
    """Only URIs and identifiers travel through Step Functions state; documents stay in S3."""
    return [
        {
            "campaign_id": plan["campaign_id"],
            "run_id": u["run_id"],
            "job_name": u["job_name"],
            "unit_uri": store.uri(u["unit_key"]),
            "job_definition": plan["release"]["job_definitions"]["benchmark"],
            "max_attempts": plan["max_attempts"],
            "run_timeout_seconds": plan["timeouts"]["run_seconds"],
            "task_timeout_seconds": plan["timeouts"]["task_seconds"],
            "labels": u["labels"],
        }
        for u in plan["units"]
    ]


def publish_plan(store, plan: dict) -> dict:
    """Write request, units and plan once; an identical re-plan is accepted, a different one refused."""
    campaign = plan["campaign_id"]
    try:
        put_json_once(store, layout.plan_key(campaign), plan)
    except ObjectExists as error:
        existing = get_json(store, layout.plan_key(campaign))
        changed = sorted(k for k in plan if existing.get(k) != plan[k])
        raise CampaignConflict(
            f"campaign {campaign} was planned with different {changed}; use a new campaign_id"
        ) from error
    put_json_once(store, layout.request_key(campaign), plan["request"])
    for unit in plan["units"]:
        put_json_once(store, unit["unit_key"], unit)
    items = map_items(plan, store)
    if "prequential" in plan:
        put_json_once(store, layout.plan_items_key(campaign), items)
    else:
        put_json(store, layout.plan_items_key(campaign), items)
    return {
        "plan_uri": store.uri(layout.plan_key(campaign)),
        "items_uri": store.uri(layout.plan_items_key(campaign)),
        "items_key": layout.plan_items_key(campaign),
        "items": items if plan["mode"] == "inline" else [],
        "mode": plan["mode"],
        "concurrency": plan["concurrency"],
        "campaign_id": campaign,
        "release": plan["release"]["git_sha"],
        "units": len(items),
    }
