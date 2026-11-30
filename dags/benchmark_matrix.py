"""Airflow DAG for executing ExperimentMatrix cases in parallel across workers."""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.request
from datetime import timedelta

from airflow.exceptions import AirflowFailException
from airflow.sdk import Param, dag, get_current_context, task
from bench_readiness import require_dependencies

WORKER_URL = os.environ.get("BENCH_WORKER_URL", "http://worker:8088").rstrip("/")


def _worker_request(path: str, payload: dict | None = None) -> dict:
    request = urllib.request.Request(
        f"{WORKER_URL}{path}",
        data=None if payload is None else json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def build_matrix_plan_payload(params: dict) -> dict:
    """Build normalized matrix plan request payload from Airflow DAG params."""
    matrix_path = str(params.get("matrix_path") or "configs/matrices/insects-pilot.yaml").strip()
    payload: dict = {
        "matrix_path": matrix_path,
        "services": bool(params.get("services", True)),
    }
    if cache := str(params.get("cache") or "").strip():
        payload["cache"] = cache
    if state := str(params.get("state") or "").strip():
        payload["state"] = state
    if params.get("max_seconds") is not None:
        payload["max_seconds"] = int(params["max_seconds"])
    if artifact_mode := str(params.get("artifact_mode") or "").strip():
        payload["artifact_mode"] = artifact_mode
    if policies := [str(p).strip() for p in (params.get("policies") or []) if str(p).strip()]:
        payload["policies"] = policies
    if seeds := [int(s) for s in (params.get("seeds") or [])]:
        payload["seeds"] = seeds
    return payload


def _poll_job(status_path: str, *, deadline_seconds: int = 86_400) -> dict:
    started = time.monotonic()
    while time.monotonic() - started < deadline_seconds:
        status = _worker_request(status_path)
        if status["status"] == "succeeded":
            return status
        if status["status"] == "failed":
            raise RuntimeError(f"Job {status_path} failed: {status.get('error')}")
        time.sleep(3)
    raise TimeoutError(f"Job still incomplete after {deadline_seconds}s: {status_path}")


def execute_matrix_case_job(case: dict, *, deadline_seconds: int = 86_400) -> dict:
    """Submit one individual matrix case to the worker pool and wait for completion."""
    submitted = _worker_request("/matrix-cases", case)
    case_key = submitted["case_key"]
    return _poll_job(f"/matrix-cases/{case_key}", deadline_seconds=deadline_seconds)


def execute_matrix_consolidate_job(
    case_results: list[dict],
    cases: list[dict],
    *,
    matrix_meta: dict | None = None,
) -> dict:
    """Consolidate completed matrix case reports into matrix.json, summary.json, and comparison.json."""
    first = cases[0] if cases else {}
    meta = matrix_meta or {}
    payload = {
        "matrix_id": meta.get("matrix_id") or first.get("matrix_id"),
        "matrix_name": meta.get("matrix_name") or first.get("matrix_name"),
        "matrix": meta.get("matrix") or {"name": first.get("matrix_name", "matrix")},
        "skipped": meta.get("skipped") or [],
        "state": meta.get("state") or first.get("state"),
        "services": meta.get("services", first.get("services", True)),
        "execution_stamp": meta.get("execution_stamp") or first.get("execution_stamp"),
        "mlflow_experiment": meta.get("mlflow_experiment") or first.get("mlflow_experiment"),
        "case_results": list(case_results),
    }
    submitted = _worker_request("/matrix-consolidate", payload)
    cons_key = submitted["consolidate_key"]
    return _poll_job(f"/matrix-consolidate/{cons_key}")


@dag(
    dag_id="benchmark_matrix",
    schedule=None,
    catchup=False,
    max_active_runs=4,
    max_active_tasks=32,
    tags=["benchmark", "matrix", "parallel", "mlflow"],
    params={
        "matrix_path": Param(
            "configs/matrices/insects-pilot.yaml",
            type="string",
            description="Path to ExperimentMatrix YAML (e.g. configs/matrices/insects-pilot.yaml)",
        ),
        "services": Param(True, type="boolean"),
        "cache": Param("", type="string"),
        "state": Param("", type="string"),
        "max_seconds": Param(14400, type="integer"),
        "artifact_mode": Param("", type="string", enum=["", "full", "metrics_only"]),
        "policies": Param([], type="array", items={"type": "string"}),
        "seeds": Param([], type="array", items={"type": "integer"}),
    },
    default_args={"retries": 1, "retry_delay": timedelta(seconds=30)},
    description="Execute ExperimentMatrix cases (1 job per policy/case/seed) in parallel across workers.",
)
def benchmark_matrix():
    @task(retries=1, retry_delay=timedelta(seconds=15), execution_timeout=timedelta(minutes=5))
    def services_ready():
        try:
            return require_dependencies()
        except RuntimeError as error:
            raise AirflowFailException(str(error)) from None

    @task
    def plan_matrix(params=None):
        ti = get_current_context()["ti"]
        payload = build_matrix_plan_payload(params or {})
        payload["dag_run_id"] = ti.run_id
        planned = _worker_request("/matrix-plan", payload)
        ti.xcom_push(
            key="matrix_meta",
            value={
                "matrix_id": planned["matrix_id"],
                "matrix_name": planned["matrix_name"],
                "matrix": planned["matrix"],
                "skipped": planned["skipped"],
                "state": planned["state"],
                "services": planned["services"],
                "execution_stamp": planned["execution_stamp"],
                "mlflow_experiment": planned["mlflow_experiment"],
            },
        )
        return planned["cases"]

    @task(max_active_tis_per_dagrun=8, execution_timeout=timedelta(hours=24))
    def run_matrix_case(case):
        deadline = int((case.get("config") or {}).get("max_seconds") or 14400) + 600
        return execute_matrix_case_job(case, deadline_seconds=deadline)

    @task(execution_timeout=timedelta(minutes=30))
    def consolidate_matrix(case_results, cases):
        ti = get_current_context()["ti"]
        meta = ti.xcom_pull(task_ids="plan_matrix", key="matrix_meta")
        result = execute_matrix_consolidate_job(list(case_results), list(cases), matrix_meta=meta)
        logging.info("Completed matrix consolidation: %s", result.get("mlflow_experiment"))
        return result

    ready = services_ready()
    cases = plan_matrix()
    ready >> cases
    case_results = run_matrix_case.expand(case=cases)
    consolidate_matrix(case_results, cases)


benchmark_matrix()
