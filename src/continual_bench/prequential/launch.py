"""Submit or reconcile the same immutable campaign from Airflow or the CLI."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import PurePosixPath

from continual_bench.application.cloud import layout
from continual_bench.infrastructure.aws.session import client, error_code

_RUNNING = {"RUNNING"}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def make_request(params):
    matrix = {
        "kind": "prequential",
        "path": params["config"],
        "sha256": params["config_sha256"],
        "resource_profile": params.get("resource_profile") or "release",
        "use_mlflow": params.get("use_mlflow", False),
        "max_fargate_usd": params["max_fargate_usd"],
        "max_task_attempts": params.get("max_task_attempts", 5),
    }
    if matrix["use_mlflow"]:
        matrix["tracking_uri"] = params.get("tracking_uri")
    if params.get("grid_sha256"):
        matrix["grid_sha256"] = params["grid_sha256"]
    return {
        "campaign_id": params["campaign_id"],
        "release": params["release"],
        "matrix": matrix,
        "max_parallel": params.get("max_parallel", 2),
        "max_attempts": params.get("max_attempts", 1),
        "queue_timeout_seconds": params.get("queue_timeout_seconds", 900),
        "run_timeout_seconds": params.get("run_timeout_seconds", 900),
        "notify": False,
    }


def launch_campaign(params, *, started_at=None, s3=None, states=None, functions=None):
    bucket = params["bucket"]
    git_sha = params["release"]
    if not re.fullmatch(r"[a-f0-9]{40}", git_sha):
        raise ValueError("An immutable 40-character release SHA is required")
    resume = params.get("resume") or ""
    if resume and not re.fullmatch(r"[a-zA-Z0-9_-]{1,32}", resume):
        raise ValueError("Resume token must contain at most 32 alphanumeric, underscore or hyphen characters")
    campaign_id = params.get("campaign_id")
    if resume and not campaign_id:
        raise ValueError("Resume requires the original campaign ID")
    campaign_id = campaign_id or PurePosixPath(params["config"]).stem
    dated_id = re.fullmatch(layout.PREQUENTIAL_CAMPAIGN_ID, campaign_id)
    if not dated_id and not re.fullmatch(layout.CAMPAIGN_ID, campaign_id):
        raise ValueError("Campaign name must be at most 40 lowercase alphanumeric or hyphen characters")
    if not dated_id and not resume:
        started_at = started_at or datetime.now(timezone.utc)
        stamp = started_at.astimezone(timezone.utc).strftime("%Y%m%dt%H%M%S%fz")
        campaign_id = f"{campaign_id}--{stamp}"
    request = make_request(params | {"campaign_id": campaign_id})
    if not bucket:
        raise ValueError("A data bucket must be specified")
    s3 = s3 or client("s3")
    with s3.get_object(Bucket=bucket, Key=f"releases/{git_sha}/release.json")["Body"] as body:
        release = json.load(body)
    workflow = release.get("prequential")
    if release.get("git_sha") != git_sha or not workflow:
        raise ValueError("Expected a release containing an immutable prequential workflow version")
    arn = workflow["state_machine_arn"]
    if not re.fullmatch(r"arn:aws:states:[a-z0-9-]+:\d{12}:stateMachine:[\w-]+:\d+", arn):
        raise ValueError("Benchmark workflow must be a version ARN")
    states = states or client("stepfunctions", region_name=release["region"])
    detail = states.describe_state_machine(stateMachineArn=arn)
    definition = json.loads(detail["definition"])
    if (
        detail["type"] != "STANDARD"
        or _digest(definition) != workflow["definition_sha256"]
        or definition["States"]["Plan"]["Parameters"]["FunctionName"] != release["control_function"]
    ):
        raise ValueError("State machine or the planning Lambda differs from the immutable release")
    if params.get("dry_run", True):
        functions = functions or client("lambda", region_name=release["region"], read_timeout=310)
        response = functions.invoke(
            FunctionName=release["control_function"],
            Payload=_json({"action": "plan_campaign", "request": request, "dry_run": True}).encode(),
        )
        with response["Payload"] as stream:
            result = json.load(stream)
        if response.get("FunctionError"):
            raise ValueError(f"AWS preflight failed: {result.get('errorMessage', result)}")
        return result

    payload = _json({"request": request})
    name = campaign_id
    if resume:
        resume_digest = _digest({"request": request, "workflow": workflow, "resume": resume})
        suffix_length = min(20, 80 - len(campaign_id) - len("--"))
        name = f"{campaign_id}--{resume_digest[:suffix_length]}"
    execution_arn = f"{arn.rsplit(':', 1)[0].replace(':stateMachine:', ':execution:')}:{name}"
    ref = {
        "execution_arn": execution_arn,
        "region": release["region"],
        "campaign_id": campaign_id,
        "plan_uri": f"s3://{bucket}/{layout.plan_key(campaign_id)}",
        "resume": resume or None,
    }
    try:
        previous = states.describe_execution(executionArn=execution_arn)
    except Exception as error:
        if error_code(error) != "ExecutionDoesNotExist":
            raise
    else:
        return _reconcile(previous, payload, arn) | ref
    try:
        submitted = states.start_execution(stateMachineArn=arn, name=name, input=payload)
    except Exception as error:
        if error_code(error) != "ExecutionAlreadyExists":
            raise
        previous = states.describe_execution(executionArn=execution_arn)
        return _reconcile(previous, payload, arn) | ref
    if submitted["executionArn"] != execution_arn:
        raise ValueError("Step Functions returned an unexpected execution ARN")
    return ref | {"status": "RUNNING", "reused": False}


def _reconcile(previous, payload, workflow_arn):
    if previous.get("input") != payload or previous.get("stateMachineVersionArn") != workflow_arn:
        raise ValueError("Existing Step Functions execution has a different request or workflow version")
    return terminal_state(previous) | {"reused": True}


def terminal_state(detail):
    output = json.loads(detail.get("output") or "{}")
    summary = output.get("summary") or {}
    scientific = (output.get("planned") or {}).get("plan", {}).get("scientific_plan")
    return {
        "status": detail["status"],
        "running": detail["status"] in _RUNNING,
        "failure_type": detail.get("error"),
        "scientific_plan": scientific,
        "summary_uri": summary.get("summary_uri"),
        "complete": summary.get("complete"),
    }


def describe_execution(reference, *, states=None):
    states = states or client("stepfunctions", region_name=reference["region"])
    return terminal_state(states.describe_execution(executionArn=reference["execution_arn"]))
