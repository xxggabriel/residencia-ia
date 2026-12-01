"""Manual Step Functions entry point for immutable drift and retraining benchmarks."""

from __future__ import annotations

from datetime import timedelta

from airflow.exceptions import AirflowException
from airflow.sdk import BaseOperator, Param, dag

from continual_bench.prequential.airflow_trigger import BenchmarkExecutionTrigger


class PrequentialBenchmarkOperator(BaseOperator):
    def execute(self, context):
        from continual_bench.prequential.launch import launch_campaign

        result = launch_campaign(context["params"], started_at=context["dag_run"].start_date)
        if result.get("dry_run"):
            # Return references and counts to Airflow, keeping the full plan out of its metadata DB.
            plan = result["plan"]
            return {
                "dry_run": True,
                "plan_id": plan["id"],
                "unit_count": len(plan["units"]),
                "geometry": plan["geometry"],
                "evidence": result["evidence"],
            }
        context["ti"].xcom_push(key="execution", value=result)
        if result["status"] == "RUNNING":
            self.defer(
                trigger=BenchmarkExecutionTrigger(result),
                method_name="execute_complete",
                kwargs={"reference": result},
                timeout=timedelta(days=30),
            )
        return self.execute_complete(context, reference=result, event=result)

    def execute_complete(self, context, event=None, *, reference):
        result = {**reference, **(event or {})}
        context["ti"].xcom_push(key="manifest_state", value=result)
        if result["status"] != "SUCCEEDED" or not result.get("complete"):
            raise AirflowException(
                f"Execution {result['status']}: {result.get('failure_type')}; plan {result['plan_uri']}"
            )
        return result


@dag(
    dag_id="benchmark_drift_retraining",
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["benchmark", "prequential", "aws"],
    params={
        "campaign_id": Param("", type="string"),
        "bucket": Param("", type="string"),
        "config": Param("configs/campaigns/prequential/smoke.yaml", type="string"),
        "config_sha256": Param("", type="string"),
        "grid_sha256": Param("", type="string"),
        "release": Param("", type="string"),
        "resource_profile": Param("release", type="string", enum=["release"]),
        "dry_run": Param(True, type="boolean"),
        "use_mlflow": Param(False, type="boolean"),
        "tracking_uri": Param("", type="string"),
        "max_parallel": Param(2, type="integer", minimum=1, maximum=256),
        "max_attempts": Param(1, type="integer", minimum=1, maximum=5),
        "max_task_attempts": Param(5, type="integer", minimum=1, maximum=25),
        "run_timeout_seconds": Param(900, type="integer", minimum=900),
        "queue_timeout_seconds": Param(900, type="integer", minimum=600),
        "max_fargate_usd": Param(10.0, type="number", exclusiveMinimum=0),
        "resume": Param("", type="string"),
    },
)
def benchmark_drift_retraining():
    PrequentialBenchmarkOperator(task_id="submit_and_wait")


benchmark_drift_retraining()
