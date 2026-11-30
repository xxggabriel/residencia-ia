"""Tests for parallel per-case matrix orchestration, O(N) consolidation, and MLflow immutability."""

from __future__ import annotations

import json
import re
from unittest.mock import Mock

import pytest

from continual_bench.application.cloud import lifecycle, planning
from continual_bench.application.cloud.contracts import CampaignRequest
from continual_bench.application.cloud.fixtures import publish_fixture_release
from continual_bench.application.matrix import (
    ExperimentMatrix,
    classify_methodology,
    consolidate_matrix_reports,
    matrix_experiment_name,
)
from continual_bench.config import load_model
from continual_bench.datasets.real_streams import SPECS as STREAM_SPECS
from continual_bench.evaluation.binary_retraining import MAX_RETRAINING_BLOCKS
from continual_bench.infrastructure.aws.matrix_tracking import MatrixMlflowRun
from continual_bench.infrastructure.benchmark_tracking import publish_local_benchmark
from continual_bench.infrastructure.object_store import LocalObjectStore, get_json, put_json
from continual_bench.orchestration import server
from continual_bench.orchestration.worker_pool import WorkerPool


def test_insects_pilot_expands_one_unit_per_case_and_seed(tmp_path):
    matrix = load_model(ExperimentMatrix, "configs/matrices/insects-pilot.yaml")
    plan = matrix.plan()
    # 2 datasets × 1 model × 1 seed × (3 streaming + 6 incremental) = 18 independent cases.
    assert len(plan["cases"]) == 18
    assert all(c.dataset.seed == 42 for c in plan["cases"])
    policies_by_mode = {(c.mode, c.policy.name, c.detector.name, c.dataset.name) for c in plan["cases"]}
    assert len(policies_by_mode) == 18

    # AWS build_plan also expands 1 RunUnit per case without grouping by policy or seed.
    store = LocalObjectStore(tmp_path / "store")
    release = publish_fixture_release(store)
    digests = {
        ds: STREAM_SPECS[ds]["expected_sha256"]
        for ds in ("insects_abrupt_imbalanced", "insects_incremental_abrupt_reoccurring_imbalanced")
    }
    request = CampaignRequest(
        campaign_id="insects-pilot-test",
        matrix={
            "kind": "experiment_matrix",
            "path": "configs/matrices/insects-pilot.yaml",
            "max_seconds": 14400,
            "artifact_mode": "metrics_only",
        },
        source_digests=digests,
        execution_stamp="20261128T020000Z",
    )
    aws_plan = planning.build_plan(request, release, project_root=".")
    assert len(aws_plan["units"]) == 18
    assert all(u["kind"] == "matrix_case" for u in aws_plan["units"])
    assert all(u["params"]["config"]["max_seconds"] == 14400 for u in aws_plan["units"])
    assert all(u["params"]["config"]["artifact_mode"] == "metrics_only" for u in aws_plan["units"])
    assert all(u["params"]["execution_stamp"] == "20261128T020000Z" for u in aws_plan["units"])


def test_consolidate_matrix_reports_reads_only_reports_and_separates_methodology(tmp_path, monkeypatch):
    # Ensure PerformanceMatrix is never instantiated during consolidation.
    def forbid_matrix(*args, **kwargs):
        raise AssertionError("PerformanceMatrix must not be recomputed during consolidation")

    monkeypatch.setattr("continual_bench.retraining.matrix.PerformanceMatrix", forbid_matrix)

    cases_specs = [
        ("case_stream", "streaming", "online", "none", 0.85, 0.01),
        ("case_cara", "incremental", "cara", "none", 0.88, 0.12),
        ("case_oracle", "incremental", "oracle", "none", 0.91, 0.10),
        ("case_offline", "offline", "none", "none", 0.79, 0.0),
    ]
    entries = []
    for c_key, mode, policy, detector, acc, cost in cases_specs:
        r_dir = tmp_path / "binary" / c_key
        r_dir.mkdir(parents=True)
        r_path = r_dir / "report.json"
        report = {
            "run_key": f"rk-{c_key}",
            "complete": True,
            "metrics": {"accuracy": acc, "f1": acc - 0.02, "brier": 0.1, "log_loss": 0.3, "roc_auc": 0.9},
            "updates": [{"train_samples": 100}] if policy != "none" else [],
            "alarms": [],
            "costs": {"metrics": {"cost_total": cost}, "aws": {"metrics": {"aws_cost_total_usd": cost}}},
            "tracking": {"metrics": {"bwt": -0.01, "detection_delay": 5.0}},
        }
        r_path.write_text(json.dumps(report))
        entries.append(
            {
                "case_key": c_key,
                "status": "succeeded",
                "run_key": report["run_key"],
                "report_path": str(r_path),
                "describe": {
                    "dataset": "sea",
                    "seed": 42,
                    "model": "logistic",
                    "mode": mode,
                    "detector": detector,
                    "policy": policy,
                },
            }
        )

    out_dir = tmp_path / "consolidated"
    journal = consolidate_matrix_reports(
        {"name": "unit-matrix"},
        out_dir,
        entries,
        execution_stamp="20261128T020000Z",
    )
    assert journal["complete"] is True
    assert journal["mlflow_experiment"] == "continual-bench/local-matrix/unit-matrix_20261128T020000Z"
    assert set(journal["methodology_groups"]) == {
        "streaming_incremental",
        "batch_retraining",
        "offline_holdout",
    }
    assert journal["retrospective_references"] == ["case_oracle"]

    comparison = json.loads((out_dir / "comparison.json").read_text())
    assert (
        comparison["methodology_groups"]["batch_retraining"]["max_retraining_blocks"] == MAX_RETRAINING_BLOCKS
    )
    assert comparison["methodology_groups"]["streaming_incremental"]["max_retraining_blocks"] is None

    summary = json.loads((out_dir / "summary.json").read_text())
    by_case = {row["case"]: row for row in summary}
    assert by_case["case_oracle"]["retrospective_reference"] is True
    assert by_case["case_cara"]["retrospective_reference"] is False
    assert by_case["case_cara"]["methodology_group"] == "batch_retraining"
    assert by_case["case_stream"]["methodology_group"] == "streaming_incremental"
    assert by_case["case_stream"]["cl_metrics"]["bwt"] == pytest.approx(-0.01)


def test_mlflow_experiment_names_include_timestamp_suffix_and_never_collide(tmp_path):
    exp1 = matrix_experiment_name("insects-pilot", execution_stamp="20261128T020000Z")
    exp2 = matrix_experiment_name("insects-pilot", execution_stamp="20261128T030000Z")
    assert exp1 != exp2
    assert re.search(r"_20261128T020000Z$", exp1)
    assert re.search(r"_20261128T030000Z$", exp2)

    # AWS MatrixMlflowRun uses shared timestamped experiment when execution_stamp is present.
    store = LocalObjectStore(tmp_path / "store")
    release = publish_fixture_release(store)
    req = CampaignRequest(
        campaign_id="insects-ts",
        matrix={"kind": "experiment_matrix", "path": "configs/matrices/binary-comparison.yaml"},
        execution_stamp="20261128T020000Z",
    )
    plan = planning.build_plan(req, release, project_root=".")
    from continual_bench.application.cloud.contracts import RunUnit

    u0 = RunUnit(**plan["units"][0])
    u1 = RunUnit(**plan["units"][1])
    t0 = MatrixMlflowRun(u0, "job-0", "job", "http://fake", log=Mock())
    t1 = MatrixMlflowRun(u1, "job-1", "job", "http://fake", log=Mock())
    assert t0.experiment_name == t1.experiment_name
    assert t0.experiment_name.endswith("_20261128T020000Z")

    # Local publish_local_benchmark appends execution_stamp when provided.
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    report = {
        "run_key": "abc123",
        "complete": True,
        "metrics": {"accuracy": 0.9},
        "updates": [],
        "alarms": [],
        "config": {
            "dataset": {"name": "sea", "seed": 42},
            "model": {"name": "logistic"},
            "policy": {"name": "none"},
            "detector": {"name": "none"},
            "mode": "streaming",
        },
    }
    (run_dir / "report.json").write_text(json.dumps(report))
    created_experiments = []

    class FakeClient:
        def get_experiment_by_name(self, name):
            return None

        def create_experiment(self, name):
            created_experiments.append(name)
            return f"exp-{len(created_experiments)}"

        def search_runs(self, *args, **kwargs):
            return []

        def create_run(self, exp_id, tags=None):
            return type(
                "Run",
                (),
                {"info": type("Info", (), {"run_id": "run-1"})(), "data": type("Data", (), {"tags": tags})()},
            )()

        def set_tag(self, *args, **kwargs):
            pass

        def log_batch(self, *args, **kwargs):
            pass

        def log_artifact(self, *args, **kwargs):
            pass

        def log_artifacts(self, *args, **kwargs):
            pass

        def get_metric_history(self, *args, **kwargs):
            return []

        def get_run(self, run_id):
            return type(
                "Run",
                (),
                {
                    "info": type("Info", (), {"run_id": run_id})(),
                    "data": type("Data", (), {"metrics": {}, "tags": {}})(),
                },
            )()

        def set_terminated(self, *args, **kwargs):
            pass

    publish_local_benchmark(
        run_dir,
        report,
        experiment_name="local/matrix",
        client=FakeClient(),
        execution_stamp="20261128T020000Z",
    )
    publish_local_benchmark(
        run_dir,
        report,
        experiment_name="local/matrix",
        client=FakeClient(),
        execution_stamp="20261128T020001Z",
    )
    assert created_experiments == ["local/matrix_20261128T020000Z", "local/matrix_20261128T020001Z"]


def test_server_matrix_plan_and_consolidate_and_worker_pool_routes(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ROOT", tmp_path / "runs")
    plan = server._resolve_matrix_plan(
        {
            "matrix_path": "configs/matrices/insects-pilot.yaml",
            "state": str(tmp_path / "matrices"),
            "cache": str(tmp_path / "datasets"),
            "services": False,
            "max_seconds": 7200,
            "artifact_mode": "metrics_only",
            "execution_stamp": "20261128T020000Z",
        }
    )
    assert len(plan["cases"]) == 18
    assert plan["mlflow_experiment"].endswith("_20261128T020000Z")
    assert all(c["config"]["max_seconds"] == 7200 for c in plan["cases"])
    assert all(c["config"]["artifact_mode"] == "metrics_only" for c in plan["cases"])

    # WorkerPool accepts /matrix-plan, /matrix-cases, /matrix-consolidate.
    pool = WorkerPool([f"http://w{i}:8088" for i in range(8)], opener=Mock())
    assert pool.submit("/unknown", b"{}")[0] == 404
    assert pool.get("/matrix-cases/bad")[0] == 404


def test_aws_matrix_consolidation_and_submit_script(tmp_path):
    from scripts.aws.submit_matrix import build_matrix_campaign_request, resolve_matrix_sources

    matrix = load_model(ExperimentMatrix, "configs/matrices/insects-pilot.yaml")
    digests = resolve_matrix_sources(matrix)
    assert set(digests) == {"insects_abrupt_imbalanced", "insects_incremental_abrupt_reoccurring_imbalanced"}
    req = build_matrix_campaign_request(
        "configs/matrices/insects-pilot.yaml",
        source_digests=digests,
        execution_stamp="20261128T020000Z",
        max_seconds=14400,
        artifact_mode="metrics_only",
    )
    assert req.execution_stamp == "20261128T020000Z"
    assert req.mlflow_experiment == "continual-bench/aws-matrix/insects-pilot_20261128T020000Z"

    # Test AWS lifecycle.consolidate adds methodology_groups and comparison.json for matrix_case.
    store = LocalObjectStore(tmp_path / "aws-store")
    release = publish_fixture_release(store)
    plan = planning.build_plan(
        CampaignRequest(
            campaign_id="matrix-cons",
            matrix={"kind": "experiment_matrix", "path": "configs/matrices/binary-comparison.yaml"},
            execution_stamp="20261128T020000Z",
        ),
        release,
        project_root=".",
    )
    # Limit to 2 units for a fast consolidation check.
    plan["units"] = plan["units"][:2]
    put_json(store, "campaigns/matrix-cons/plan.json", plan)
    for unit in plan["units"]:
        rid = unit["run_id"]
        report_key = f"campaigns/matrix-cons/runs/{rid}/report.json"
        put_json(store, report_key, {"run_key": rid, "complete": True})
        put_json(store, f"campaigns/matrix-cons/runs/{rid}/artifacts/data/index.json", {})
        put_json(
            store,
            f"campaigns/matrix-cons/runs/{rid}/final.json",
            {
                "run_id": rid,
                "contract_sha256": unit["contract_sha256"],
                "report_uri": store.uri(report_key),
                "report_sha256": store.head(report_key).sha256,
                "artifacts_index_uri": store.uri(
                    f"campaigns/matrix-cons/runs/{rid}/artifacts/data/index.json"
                ),
                "metrics": {"accuracy": 0.9},
                "attempt": {"attempt_key": "a1"},
                "rows_uri": None,
            },
        )
    res = lifecycle.consolidate(store, "matrix-cons")
    assert "comparison_uri" in res
    summary = get_json(store, "campaigns/matrix-cons/summary.json")
    assert "methodology_groups" in summary
    assert (
        classify_methodology({"policy": "oracle", "mode": "incremental"})["retrospective_reference"] is True
    )
