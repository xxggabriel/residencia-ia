import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from continual_bench.application.cloud import layout, lifecycle, planning
from continual_bench.application.cloud.contracts import CampaignRequest, RunUnit
from continual_bench.application.cloud.costs import load_prices
from continual_bench.application.cloud.fixtures import publish_fixture_release
from continual_bench.infrastructure.object_store import LocalObjectStore, get_json, sha256_path
from continual_bench.orchestration import aws_cli, aws_control
from continual_bench.prequential import artifacts, cloud, engine
from continual_bench.prequential.launch import launch_campaign, make_request

SMOKE = Path("configs/campaigns/prequential/smoke.yaml")
WORKFLOW = "arn:aws:states:us-east-1:123456789012:stateMachine:benchmark:1"


class Context:
    def __init__(self, root, store):
        self.project_root = root
        self.store = store
        self.env = {"BENCH_BUCKET": "test", "BENCH_GIT_REVISION": "a" * 40}
        self.disabled = False

    def prequential_profile(self, release, resources):
        return resources | {
            "job_definition": release.job_definitions["benchmark"],
            "ephemeral_gib": 20,
            "batch_attempts": 2,
            "architecture": "X86_64",
        }

    def capacity(self, count, queue_excess):
        if self.disabled:
            raise planning.CapacityError("job queue not usable: DISABLED/VALID")
        return {"max_parallel_admitted": 2, "queued": max(0, count - 2)}

    def prices(self):
        return load_prices()


@pytest.fixture
def cloud_case(tmp_path):
    store = LocalObjectStore(tmp_path / "bucket")
    original = publish_fixture_release(store)
    release = original.model_copy(
        update={
            "git_sha": "a" * 40,
            "prequential": {
                "state_machine_arn": WORKFLOW,
                "definition_sha256": "a" * 64,
                "requirements_sha256": "b" * 64,
                "endpoints_function": original.control_function,
            },
        }
    )
    release_document = layout.release_key(release.git_sha)
    store.put_bytes(release_document, release.model_dump_json().encode())
    config_path = tmp_path / SMOKE
    config_path.parent.mkdir(parents=True)
    cfg = yaml.safe_load(SMOKE.read_text())
    cfg["policies"] = ["frozen", "online"]
    config_path.write_text(yaml.safe_dump(cfg))
    request = make_request(
        {
            "campaign_id": "prequential-smoke",
            "config": str(SMOKE),
            "config_sha256": sha256_path(config_path),
            "release": release.git_sha,
            "max_fargate_usd": 10,
            "max_parallel": 8,
        }
    )
    return Context(tmp_path, store), request, release


def test_preflight_tracks_capacity_and_enforces_retry_budget_without_writes(cloud_case):
    ctx, request, release = cloud_case
    dry = aws_control.plan_campaign(ctx, {"request": request, "dry_run": True})
    first = dry["plan"]
    assert aws_control.plan_campaign(ctx, {"request": request, "dry_run": True})["plan"] == first
    assert not list(ctx.store.list("campaigns"))
    assert dry["evidence"]["capacity"]["concurrency"] == 2
    assert dry["evidence"]["estimate"]["max_task_attempts_per_unit"] == 2
    assert {u["seed"] for u in first["units"]} == {42, 43, 44}
    assert all(not u["use_mlflow"] for u in first["units"])
    assert first["config"]["dataset"]["adapter"] == "synthetic"
    assert "tracker" not in first["config"]
    with pytest.raises(ValueError, match="above the requested limit"):
        modified = request | {"matrix": request["matrix"] | {"max_task_attempts": 1}}
        cloud.build_cloud_plan(ctx, CampaignRequest.model_validate(modified), release, dry_run=True)
    ctx.disabled = True
    assert (
        "DISABLED"
        in aws_control.plan_campaign(ctx, {"request": request, "dry_run": True})["evidence"]["capacity"][
            "blocker"
        ]
    )
    with pytest.raises(planning.CapacityError, match="DISABLED"):
        aws_control.plan_campaign(ctx, {"request": request})


def test_worker_route_ignores_inherited_mlflow_and_matches_local_science(cloud_case, tmp_path, monkeypatch):
    ctx, request, _release = cloud_case
    campaign_id = f"{'a' * 40}--20261201t143025123456z"
    request = request | {"campaign_id": campaign_id}
    published = aws_control.plan_campaign(ctx, {"request": request})
    cloud_plan = get_json(ctx.store, layout.plan_key(request["campaign_id"]))
    plan = cloud_plan["prequential"]
    unit = next(
        item for item in cloud_plan["units"] if item["params"]["prequential_unit"]["policy"] == "online"
    )
    assert unit["job_name"] == f"cb-{campaign_id}-{unit['run_id']}"
    args = type(
        "Args",
        (),
        {
            "local_root": str(tmp_path / "bucket"),
            "bucket": None,
            "unit_uri": ctx.store.uri(unit["unit_key"]),
            "workdir": str(tmp_path / "scratch"),
        },
    )()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://tracking-disabled.invalid")
    monkeypatch.setenv("BENCH_SAGEMAKER_EXPERIMENTS", "true")
    monkeypatch.setenv("BENCH_MODEL_REGISTRY", "true")

    class ForbiddenDependency:
        def __call__(self, *args, **kwargs):
            pytest.fail("prequential built a legacy tracking runtime")

    monkeypatch.setattr(
        "continual_bench.application.cloud.dependencies.build_cli_runtime", ForbiddenDependency()
    )
    aws_cli.run_unit(args)
    aws_cli.run_unit(args)
    final = get_json(ctx.store, layout.final_key(unit["campaign_id"], unit["run_id"]))
    assert not final["use_mlflow"]
    assert published["scientific_plan"]["uri"] == ctx.store.uri(artifacts.plan_key(plan))
    assert published["scientific_plan"]["key"] == f"campaigns/{campaign_id}/prequential-v1/plan.json"
    assert final["scientific_final"]["key"].startswith(f"campaigns/{campaign_id}/prequential-v1/runs/")

    from continual_bench.prequential.sources import open_source

    scientific = unit["params"]["prequential_unit"]
    local_result = engine.run_unit(plan, scientific, open_source(plan["config"]))
    local = LocalObjectStore(tmp_path / "other")
    local_receipt = artifacts.publish_attempt(
        local,
        plan,
        scientific,
        "local",
        local_result.tables,
        snapshots=local_result.snapshots,
    )
    remote_final = artifacts.read_manifest(ctx.store, final["scientific_final"])
    assert remote_final["scientific_sha256"] == local_receipt["scientific_sha256"]
    summary = lifecycle.consolidate(ctx.store, unit["campaign_id"])
    assert summary["succeeded"] == 1
    assert len(summary["missing"]) == len(plan["units"]) - 1
    assert summary["final_uri"] is None


def test_worker_resubmits_after_lost_receipt_and_selects_only_completed_attempt(
    cloud_case, tmp_path, monkeypatch
):
    ctx, request, release = cloud_case
    aws_control.plan_campaign(ctx, {"request": request})
    cloud_plan = get_json(ctx.store, layout.plan_key(request["campaign_id"]))
    plan = cloud_plan["prequential"]
    unit = RunUnit.model_validate(cloud_plan["units"][0])
    scientific = unit.params["prequential_unit"]
    first_attempt = artifacts.attempt_receipt_key(plan, scientific, "job-1")
    put_bytes = ctx.store.put_bytes

    def fail_first_receipt(key, data, **kwargs):
        if key == first_attempt:
            raise RuntimeError("receipt lost")
        return put_bytes(key, data, **kwargs)

    monkeypatch.setattr(ctx.store, "put_bytes", fail_first_receipt)
    env = {
        "AWS_BATCH_JOB_ID": "job",
        "AWS_BATCH_JOB_ATTEMPT": "1",
        "BENCH_GIT_REVISION": release.git_sha,
        "BENCH_IMAGE_DIGEST": release.images["runtime"].digest,
    }
    with pytest.raises(RuntimeError, match="receipt lost"):
        cloud.execute_unit(ctx.store, unit, tmp_path / "first", env)
    assert ctx.store.head(first_attempt) is None
    assert artifacts.selected_unit(ctx.store, plan, scientific) is None
    marker = cloud.execute_unit(ctx.store, unit, tmp_path / "second", env | {"AWS_BATCH_JOB_ATTEMPT": "2"})
    assert marker["attempt"] == "job-2"
    ref = artifacts.selected_unit(ctx.store, plan, scientific)
    final = artifacts.read_manifest(ctx.store, ref)
    receipt = artifacts.read_manifest(ctx.store, final["selected_attempt"])
    assert receipt["execution"]["resumed_from"]
    assert receipt["execution"]["source"]["prepared_sha256"] == plan["config"]["dataset"]["sha256"]


@pytest.mark.parametrize("boundary", ["next_batch", "next_replay"])
def test_disk_spool_restores_delayed_labels_and_model_snapshots(cloud_case, tmp_path, monkeypatch, boundary):
    from continual_bench.prequential.sources import open_source

    ctx, request, release = cloud_case
    path = ctx.project_root / SMOKE
    config = yaml.safe_load(path.read_text())
    config["protocol"]["label_delay"] = 2
    path.write_text(yaml.safe_dump(config))
    request["matrix"]["sha256"] = sha256_path(path)
    aws_control.plan_campaign(ctx, {"request": request})
    cloud_plan = get_json(ctx.store, layout.plan_key(request["campaign_id"]))
    plan = cloud_plan["prequential"]
    unit = RunUnit.model_validate(next(u for u in cloud_plan["units"] if u["labels"]["policy"] == "online"))
    scientific = unit.params["prequential_unit"]
    local = engine.run_unit(plan, scientific, open_source(plan["config"]))
    local_store = LocalObjectStore(tmp_path / "local-baseline")
    baseline = artifacts.publish_attempt(
        local_store, plan, scientific, "baseline", local.tables, snapshots=local.snapshots
    )
    save = cloud._CheckpointAdapter.save
    crashed = False

    def interrupt(adapter, fingerprint, state):
        nonlocal crashed
        save(adapter, fingerprint, state)
        if not crashed and state[boundary] == 1:
            crashed = True
            raise InterruptedError("simulated interruption after checkpoint")

    monkeypatch.setattr(cloud._CheckpointAdapter, "save", interrupt)
    env = {
        "AWS_BATCH_JOB_ID": "spooled",
        "AWS_BATCH_JOB_ATTEMPT": "1",
        "BENCH_CHECKPOINT_INTERVAL_SECONDS": "0.000001",
        "BENCH_GIT_REVISION": release.git_sha,
        "BENCH_IMAGE_DIGEST": release.images["runtime"].digest,
    }
    with pytest.raises(InterruptedError, match="after checkpoint"):
        cloud.execute_unit(ctx.store, unit, tmp_path / "first", env)
    marker = cloud.execute_unit(ctx.store, unit, tmp_path / "second", env | {"AWS_BATCH_JOB_ATTEMPT": "2"})
    final = artifacts.read_manifest(ctx.store, marker["scientific_final"])
    receipt = artifacts.read_manifest(ctx.store, final["selected_attempt"])
    assert receipt["execution"]["resumed_from"]
    assert receipt["scientific_sha256"] == baseline["scientific_sha256"]


def test_resume_prefers_verified_receipt_from_previous_attempt(cloud_case, tmp_path, monkeypatch):
    ctx, request, _ = cloud_case
    aws_control.plan_campaign(ctx, {"request": request})
    cloud_plan = get_json(ctx.store, layout.plan_key(request["campaign_id"]))
    unit = RunUnit.model_validate(cloud_plan["units"][0])
    plan = cloud_plan["prequential"]
    scientific = unit.params["prequential_unit"]
    from continual_bench.prequential.sources import open_source

    result = engine.run_unit(plan, scientific, open_source(plan["config"]))
    artifacts.publish_attempt(
        ctx.store, plan, scientific, "previous", result.tables, snapshots=result.snapshots
    )

    def should_not_evaluate(*args, **kwargs):
        pytest.fail("recovery reevaluated despite a complete prior receipt")

    monkeypatch.setattr(engine, "run_unit", should_not_evaluate)
    marker = cloud.execute_unit(ctx.store, unit, tmp_path, {})
    assert marker["attempt"] == "previous"
    assert artifacts.selected_unit(ctx.store, plan, scientific) == marker["scientific_final"]


def test_oracle_grid_only_exposes_future_surface_to_oracle_workers(cloud_case):
    ctx, request, release = cloud_case
    config_path = ctx.project_root / SMOKE
    config = yaml.safe_load(config_path.read_text())
    config["cost"]["mode"] = "retrospective"
    config["policies"] = ["frozen", "oracle"]
    config_path.write_text(yaml.safe_dump(config))
    digest = sha256_path(config_path)
    from continual_bench.prequential.grid_store import load_surface, prepare_grid
    from continual_bench.prequential.sources import open_source

    source = open_source(config)
    axis = prepare_grid(ctx.store, config, source, digest, release.git_sha)
    request["matrix"].update(sha256=digest, grid_sha256=axis["grid_sha256"])
    plan, _ = cloud.build_cloud_plan(ctx, CampaignRequest.model_validate(request), release)
    assert plan["prequential"]["cost_grid"]["alphas"] == axis["cost"]["resolved_alphas"]
    assert axis["surfaces"] == 3
    for unit in plan["units"]:
        scientific = unit["params"]["prequential_unit"]
        if scientific["policy"] == "oracle":
            surface = load_surface(ctx.store, unit["params"]["oracle_surface"], scientific)
            assert surface.threshold() <= axis["cost"]["resolved_alphas"][-1]
        else:
            assert "oracle_surface" not in unit["params"]


def test_named_step_functions_execution_reconciles_closed_and_can_resume():
    from continual_bench.prequential.launch import _digest

    states, s3 = Mock(), Mock()
    control = "arn:aws:lambda:us-east-1:123456789012:function:control:1"
    definition = {"States": {"Plan": {"Parameters": {"FunctionName": control}}}}
    release = {
        "git_sha": "a" * 40,
        "region": "us-east-1",
        "control_function": control,
        "prequential": {"state_machine_arn": WORKFLOW, "definition_sha256": _digest(definition)},
    }
    s3.get_object.side_effect = lambda **kw: {"Body": io.BytesIO(json.dumps(release).encode())}
    states.describe_state_machine.return_value = {"type": "STANDARD", "definition": json.dumps(definition)}
    cache = {}

    class MissingExecution(Exception):
        response = {"Error": {"Code": "ExecutionDoesNotExist"}}

    def describe_execution(executionArn):
        if executionArn not in cache:
            raise MissingExecution()
        return cache[executionArn]

    def start_execution(stateMachineArn, name, input):
        assert stateMachineArn == WORKFLOW
        key = f"arn:aws:states:us-east-1:123456789012:execution:benchmark:{name}"
        cache[key] = {
            "input": input,
            "status": "SUCCEEDED",
            "stateMachineVersionArn": WORKFLOW,
            "output": json.dumps({"summary": {"complete": True, "summary_uri": "s3://test/final"}}),
        }
        return {"executionArn": key}

    states.describe_execution.side_effect = describe_execution
    states.start_execution.side_effect = start_execution
    params = {
        "dry_run": False,
        "bucket": "test",
        "release": "a" * 40,
        "config": str(SMOKE),
        "config_sha256": "a" * 64,
        "max_fargate_usd": 10,
    }
    started_at = datetime(2026, 12, 1, 11, 30, 25, 123456, tzinfo=timezone(timedelta(hours=-3)))
    first = launch_campaign(params, started_at=started_at, s3=s3, states=states)
    campaign_id = "smoke--20261201t143025123456z"
    assert first["campaign_id"] == campaign_id
    assert first["execution_arn"].endswith(f":{campaign_id}")
    assert first["plan_uri"] == f"s3://test/campaigns/{campaign_id}/plan.json"
    submitted_request = json.loads(states.start_execution.call_args.kwargs["input"])["request"]
    assert submitted_request["campaign_id"] == campaign_id
    duplicate = launch_campaign(params, started_at=started_at, s3=s3, states=states)
    assert duplicate["execution_arn"] == first["execution_arn"]
    assert duplicate["status"] == "SUCCEEDED"
    assert duplicate["summary_uri"] == "s3://test/final"
    assert duplicate["reused"]
    assert states.start_execution.call_count == 1
    explicit_id = params | {"campaign_id": campaign_id}
    assert launch_campaign(explicit_id, s3=s3, states=states)["reused"]
    with pytest.raises(ValueError, match="original campaign ID"):
        launch_campaign(params | {"resume": "retry-1"}, s3=s3, states=states)
    resumed = launch_campaign(explicit_id | {"resume": "retry-1"}, s3=s3, states=states)
    assert resumed["execution_arn"] != first["execution_arn"]
    assert first["plan_uri"] == resumed["plan_uri"]
    assert states.start_execution.call_count == 2
    assert launch_campaign(explicit_id | {"resume": "retry-1"}, s3=s3, states=states)["reused"]
    resumed_name = resumed["execution_arn"].rsplit(":", 1)[-1]
    assert aws_control._observed_campaign({}, resumed_name) == campaign_id

    later = launch_campaign(params, started_at=started_at + timedelta(microseconds=1), s3=s3, states=states)
    assert later["plan_uri"] != first["plan_uri"]
    assert later["execution_arn"] != first["execution_arn"]

    longest = launch_campaign(params | {"campaign_id": "a" * 40}, started_at=started_at, s3=s3, states=states)
    longest_resume = launch_campaign(
        params | {"campaign_id": longest["campaign_id"], "resume": "retry"}, s3=s3, states=states
    )
    assert len(longest_resume["execution_arn"].rsplit(":", 1)[-1]) == 80
    legacy_resume = launch_campaign(
        params | {"campaign_id": "legacy", "resume": "retry"}, s3=s3, states=states
    )
    assert legacy_resume["plan_uri"] == "s3://test/campaigns/legacy/plan.json"
