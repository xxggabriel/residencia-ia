"""Declarative experiment matrices: datasets × models × strategies × modes × seeds.

Builder pattern: `ExperimentMatrix.plan()` expands the Cartesian product into
validated case configurations for one evaluator and reports every combination
it skipped (with the reason) instead of silently dropping it. `execute_matrix`
runs the plan with a resumable journal and writes a flat metrics summary for
cross-strategy comparison.
"""

import hashlib
import json
import re
import time
from copy import deepcopy
from itertools import product
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from continual_bench.config import Component, Config, EpochConfig, PolicyConfig, Strict, TypedConfig
from continual_bench.core.policies import BATCH_POLICY_KINDS, MAX_RETRAINING_BLOCKS
from continual_bench.core.tasks import BINARY, MULTICLASS
from continual_bench.datasets.catalog import CATALOG
from continual_bench.infrastructure.storage import atomic_write, run_lock
from continual_bench.models import MODELS

MAX_CASES = 4096
_STAMP_SUFFIX_RE = re.compile(r"_\d{8}(?:T\d{6}Z|_\d{6})$")


class Strategy(Strict):
    """One adaptation strategy: a drift detector paired with a retraining policy."""

    detector: Component = Field(default_factory=lambda: Component(name="none"))
    policy: PolicyConfig = Field(default_factory=lambda: PolicyConfig(name="none"))


class MatrixDataset(Strict):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    samples: int | None = Field(default=None, ge=10, le=100_000_000)
    label_delay: int | None = Field(default=None, ge=0, le=10_000)
    params: dict = Field(default_factory=dict)


class ExperimentMatrix(Strict):
    version: Literal["matrix-v1"] = "matrix-v1"
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    evaluator: Literal["binary", "typed", "epochs"] = "binary"
    datasets: tuple[MatrixDataset, ...] = Field(min_length=1)
    models: tuple[Component, ...] = Field(default=(Component(name="logistic"),), min_length=1)
    strategies: tuple[Strategy, ...] = Field(default=(Strategy(),), min_length=1)
    modes: tuple[Literal["streaming", "incremental", "offline"], ...] = ("streaming",)
    typed_policies: tuple[Literal["none", "online", "periodic"], ...] = ("online",)
    seeds: tuple[int, ...] = Field(default=(42,), min_length=1)
    policy_seed_from_dataset: bool = Field(default=False, exclude_if=lambda value: not value)
    # Shared fields merged into every case (e.g. warmup, metric_window, tracking, epochs).
    base: dict = Field(default_factory=dict)
    on_incompatible: Literal["skip", "error"] = "skip"

    @model_validator(mode="after")
    def bounded(self):
        size = (
            len(self.datasets)
            * len(self.models)
            * len(self.seeds)
            * (
                len(self.modes) * len(self.strategies)
                if self.evaluator == "binary"
                else len(self.typed_policies)
                if self.evaluator == "typed"
                else 1
            )
        )
        if size > MAX_CASES:
            raise ValueError(f"matrix expands to {size} combinations; limit is {MAX_CASES}")
        return self

    def identity(self) -> str:
        raw = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()[:24]

    @staticmethod
    def task_for(evaluator: str, dataset: str) -> str | None:
        """Target type the model must support; binary streams become two classes off-engine."""
        task = CATALOG.get(dataset).task if dataset in CATALOG else None
        if evaluator != "binary" and task == BINARY:
            return MULTICLASS
        return task

    def _incompatibility(self, dataset: str, model: str) -> str | None:
        task = self.task_for(self.evaluator, dataset)
        if self.evaluator == "binary" and task not in (None, BINARY):
            return f"dataset {dataset} has {task} targets; binary engine requires binary"
        if task is not None and model in MODELS and not MODELS.get(model).supports(task):
            return f"model {model} does not support {task}"
        return None

    def _dataset(self, entry: MatrixDataset, seed: int) -> dict:
        dataset = {"name": entry.name, "seed": seed, "params": entry.params}
        if entry.samples is not None:
            dataset["samples"] = entry.samples
        if entry.label_delay is not None:
            dataset["label_delay"] = entry.label_delay
        return dataset

    def _binary(self, entry, model, seed):
        for mode, strategy in product(self.modes, self.strategies):
            if mode == "offline" and strategy.policy.name != "none":
                continue  # Offline is a frozen holdout; adaptive strategies do not apply.
            if mode == "streaming" and strategy.policy.name in BATCH_POLICY_KINDS:
                continue  # Batch policies decide per batch in incremental mode.
            policy = strategy.policy.model_dump()
            if self.policy_seed_from_dataset and strategy.policy.name == "upf":
                policy["params"] = {**policy.get("params", {}), "seed": seed}
            yield (
                {
                    **deepcopy(self.base),
                    "name": self.name,
                    "mode": mode,
                    "model": model.model_dump(),
                    "dataset": self._dataset(entry, seed),
                    "detector": strategy.detector.model_dump(),
                    "policy": policy,
                },
                Config,
            )

    def _typed(self, entry, model, seed):
        for policy in self.typed_policies:
            yield (
                {
                    **deepcopy(self.base),
                    "policy": policy,
                    "model": model.model_dump(),
                    "dataset": self._dataset(entry, seed),
                },
                TypedConfig,
            )

    def _epochs(self, entry, model, seed):
        case = {**deepcopy(self.base), "dataset": entry.name, "seed": seed, "model": model.model_dump()}
        if entry.samples is not None:
            case["examples"] = entry.samples
        yield case, EpochConfig

    def plan(self) -> dict:
        builder = {"binary": self._binary, "typed": self._typed, "epochs": self._epochs}[self.evaluator]
        cases, skipped, keys = [], [], set()
        for entry, model, seed in product(self.datasets, self.models, self.seeds):
            reason = self._incompatibility(entry.name, model.name)
            if reason is not None:
                if self.on_incompatible == "error":
                    raise ValueError(reason)
                skipped.append({"dataset": entry.name, "model": model.name, "seed": seed, "reason": reason})
                continue
            for data, schema in builder(entry, model, seed):
                try:
                    config = schema.model_validate(data)
                except ValidationError as error:
                    if self.on_incompatible == "error":
                        raise
                    skipped.append(
                        {
                            "dataset": entry.name,
                            "model": model.name,
                            "seed": seed,
                            "reason": error.errors()[0]["msg"],
                        }
                    )
                    continue
                key = case_key(config)
                if key not in keys:  # Offline cases repeat across strategies.
                    keys.add(key)
                    cases.append(config)
        return {"matrix": self.identity(), "evaluator": self.evaluator, "cases": cases, "skipped": skipped}


def case_key(config) -> str:
    if isinstance(config, Config):
        return config.identity()
    raw = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def describe(config) -> dict:
    """Comparison coordinates of a case, independent of its evaluator."""
    if isinstance(config, Config):
        return {
            "dataset": config.dataset.name,
            "seed": config.dataset.seed,
            "model": config.model.name,
            "mode": config.mode,
            "detector": config.detector.name,
            "policy": config.policy.name,
        }
    if isinstance(config, TypedConfig):
        return {
            "dataset": config.dataset.name,
            "seed": config.dataset.seed,
            "model": config.model.name if config.model else None,
            "mode": "typed_prequential",
            "detector": None,
            "policy": config.policy,
        }
    return {
        "dataset": config.dataset,
        "seed": config.seed,
        "model": config.model.name if config.model else None,
        "mode": "epochs",
        "detector": None,
        "policy": None,
    }


def _execute_case(
    config,
    root: Path,
    cache: str,
    real_directory: str | None,
    *,
    source=None,
    progress=None,
    checkpoint=None,
):
    if isinstance(config, Config):
        from .runner import run

        return run(config, str(root / "binary"), source=source, progress=progress, checkpoint=checkpoint)
    if isinstance(config, TypedConfig):
        from continual_bench.evaluation.typed import run_typed

        from .components import default_registry, make_source

        if source is None:
            source = make_source(default_registry(), config.dataset)
        return run_typed(
            source,
            str(root / "typed"),
            progress=progress,
            checkpoint=checkpoint,
            **config.model_dump(exclude={"dataset"}),
        )
    from continual_bench.evaluation.epochs import run_epochs

    return run_epochs(
        config,
        str(root / "epochs"),
        cache,
        real_directory=real_directory,
        source=source,
        progress=progress,
        checkpoint=checkpoint,
    )


def _headline(report) -> dict:
    """Comparable final metrics: binary aggregate, typed test/train split or last epoch."""
    if "epochs" in report:
        return report["epochs"][-1]["metrics"] | {"cost_total": report["costs"]["metrics"]["cost_total"]}
    if "per_task" in report:
        split = next((s for s in ("test", "validation", "train") if report["metrics"][s]["n"]), "train")
        return report["metrics"][split] | {
            "split": split,
            "cost_total": report["costs"]["metrics"]["cost_total"],
        }
    summary = {k: report["metrics"].get(k) for k in ("accuracy", "f1", "brier", "log_loss", "roc_auc")}
    return summary | {"updates": len(report.get("updates", [])), "alarms": len(report.get("alarms", []))}


def execution_timestamp(clock=None) -> str:
    """UTC timestamp suffix (YYYYMMDDTHHMMSSZ) for immutable MLflow experiment isolation."""
    now = clock() if clock is not None else time.time()
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now))


def matrix_experiment_name(name: str, *, execution_stamp: str | None = None) -> str:
    """Shared MLflow experiment name for one matrix execution, suffixed with date/time."""
    base = f"continual-bench/local-matrix/{name}"
    if _STAMP_SUFFIX_RE.search(base):
        return base
    stamp = execution_stamp or execution_timestamp()
    return f"{base}_{stamp}"


def classify_methodology(coordinates: dict) -> dict:
    """Separate methodologically distinct adaptation groups and flag retrospective oracle."""
    policy = coordinates.get("policy") or "none"
    mode = coordinates.get("mode") or "streaming"
    is_oracle = policy == "oracle"
    if mode == "offline":
        group = "offline_holdout"
        max_blocks = None
    elif policy in BATCH_POLICY_KINDS:
        group = "batch_retraining"
        max_blocks = MAX_RETRAINING_BLOCKS
    else:
        group = "streaming_incremental"
        max_blocks = None
    return {
        "methodology_group": group,
        "retrospective_reference": is_oracle,
        "max_retraining_blocks": max_blocks,
    }


def _extract_case_observables(report: dict) -> dict:
    """Extract cost, Fargate, continual-learning, and drift summaries from report.json."""
    import math

    costs = report.get("costs") or {}
    cost_metrics = {
        k: v
        for k, v in (costs.get("metrics") or {}).items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    }
    aws_metrics = {
        k: v
        for k, v in ((costs.get("aws") or {}).get("metrics") or {}).items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    }
    tracking_metrics = (report.get("tracking") or {}).get("metrics") or {}
    cl_prefixes = ("bwt", "fwt", "forgetting", "retention", "continual")
    drift_prefixes = ("detection_delay", "false_alarm", "mtfa", "mtr", "drift", "alarm")
    fargate_prefixes = ("aws_", "fargate_")

    cl_metrics, drift_metrics, fargate_metrics = {}, {}, dict(aws_metrics)
    for key, value in tracking_metrics.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            continue
        low = key.lower()
        if any(p in low for p in cl_prefixes):
            cl_metrics[key] = value
        if any(p in low for p in drift_prefixes):
            drift_metrics[key] = value
        if any(low.startswith(p) for p in fargate_prefixes):
            fargate_metrics[key] = value
    for key, value in (report.get("metrics") or {}).items():
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            continue
        low = key.lower()
        if any(low.startswith(p) for p in fargate_prefixes):
            fargate_metrics.setdefault(key, value)
    return {
        "costs": cost_metrics,
        "fargate": fargate_metrics,
        "cl_metrics": cl_metrics,
        "drift_metrics": drift_metrics,
    }


def _aggregate_group_metrics(rows: list[dict]) -> dict:
    """Compute mean/min/max aggregates across numeric headline and observable metrics."""
    import math

    buckets: dict[str, list[float]] = {}
    for row in rows:
        if row.get("status") not in ("passed", "SUCCEEDED"):
            continue
        for namespace, source in (
            ("metrics", row.get("metrics") or {}),
            ("costs", row.get("costs") or {}),
            ("fargate", row.get("fargate") or {}),
            ("cl", row.get("cl_metrics") or {}),
            ("drift", row.get("drift_metrics") or {}),
        ):
            for k, v in source.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                    buckets.setdefault(f"{namespace}/{k}", []).append(float(v))
    return {
        key: {
            "count": len(vals),
            "mean": sum(vals) / len(vals),
            "min": min(vals),
            "max": max(vals),
        }
        for key, vals in sorted(buckets.items())
    }


def _publish_local_case(
    directory,
    name,
    config,
    report=None,
    *,
    run_key=None,
    experiment_name=None,
    execution_stamp=None,
):
    from continual_bench.infrastructure.benchmark_tracking import publish_local_benchmark

    evaluator = "epochs"
    if isinstance(config, Config):
        evaluator = "binary"
    elif isinstance(config, TypedConfig):
        evaluator = "typed"
    run_dir = directory / evaluator / (run_key if report is None else report["run_key"])
    if report is None:
        report_path = run_dir / ("epoch-report.json" if evaluator == "epochs" else "report.json")
        report = json.loads(report_path.read_bytes())
    exp_name = experiment_name or matrix_experiment_name(name, execution_stamp=execution_stamp)
    return publish_local_benchmark(run_dir, report, experiment_name=exp_name)


def consolidate_matrix_reports(
    matrix: ExperimentMatrix | dict,
    directory: Path,
    case_entries: list[dict],
    *,
    skipped: list[dict] | None = None,
    execution_stamp: str | None = None,
    mlflow_experiment: str | None = None,
) -> dict:
    """Single-pass O(N_cases) consolidation reading only pre-computed report.json files."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    matrix_dict = matrix.model_dump(mode="json") if isinstance(matrix, ExperimentMatrix) else dict(matrix)
    matrix_name = matrix_dict.get("name", "matrix")
    stamp = execution_stamp or execution_timestamp()
    exp_name = mlflow_experiment or matrix_experiment_name(matrix_name, execution_stamp=stamp)

    cases_journal: dict[str, dict] = {}
    rows: list[dict] = []
    groups: dict[str, list[dict]] = {
        "streaming_incremental": [],
        "batch_retraining": [],
        "offline_holdout": [],
    }
    retrospective_references: list[dict] = []

    for entry in case_entries:
        key = str(entry.get("logical_case_key") or entry.get("case_key"))
        coordinates = dict(entry.get("describe") or {})
        methodology = classify_methodology(coordinates)
        status_val = entry.get("status", "failed")
        if status_val == "succeeded":
            status_val = "passed"
        row: dict = {
            "case": key,
            "status": status_val,
            **coordinates,
            **methodology,
        }
        report_path_raw = entry.get("report_path")
        if status_val == "passed" and report_path_raw:
            report_path = Path(report_path_raw)
            report = json.loads(report_path.read_bytes())
            observables = _extract_case_observables(report)
            row.update(
                {
                    "run_key": report.get("run_key") or entry.get("run_key"),
                    "report_path": str(report_path),
                    "metrics": _headline(report),
                    **observables,
                }
            )
        elif entry.get("error"):
            row["error"] = entry["error"]
        if entry.get("tracking"):
            row["tracking"] = entry["tracking"]

        cases_journal[key] = {k: v for k, v in row.items() if k != "case"}
        rows.append(row)
        groups.setdefault(methodology["methodology_group"], []).append(row)
        if methodology["retrospective_reference"]:
            retrospective_references.append(row)

    all_passed = bool(rows) and all(r["status"] == "passed" for r in rows)
    methodology_summary = {
        group_name: {
            "count": len(group_rows),
            "passed": sum(1 for r in group_rows if r["status"] == "passed"),
            "max_retraining_blocks": MAX_RETRAINING_BLOCKS if group_name == "batch_retraining" else None,
            "aggregates": _aggregate_group_metrics(group_rows),
            "cases": group_rows,
        }
        for group_name, group_rows in groups.items()
        if group_rows
    }
    comparison = {
        "version": "matrix-comparison-v1",
        "matrix_name": matrix_name,
        "execution_stamp": stamp,
        "mlflow_experiment": exp_name,
        "complete": all_passed,
        "total": len(rows),
        "succeeded": sum(1 for r in rows if r["status"] == "passed"),
        "methodology_groups": methodology_summary,
        "retrospective_references": [
            {
                "case": r["case"],
                "dataset": r.get("dataset"),
                "model": r.get("model"),
                "mode": r.get("mode"),
                "policy": r.get("policy"),
                "seed": r.get("seed"),
                "metrics": r.get("metrics"),
            }
            for r in retrospective_references
        ],
        "overall_aggregates": _aggregate_group_metrics(rows),
    }
    journal = {
        "matrix": matrix_dict,
        "execution_stamp": stamp,
        "mlflow_experiment": exp_name,
        "skipped": skipped or [],
        "cases": cases_journal,
        "methodology_groups": {
            k: {"count": v["count"], "passed": v["passed"], "aggregates": v["aggregates"]}
            for k, v in methodology_summary.items()
        },
        "retrospective_references": [r["case"] for r in retrospective_references],
        "aggregates": comparison["overall_aggregates"],
        "complete": all_passed,
    }
    atomic_write(directory / "matrix.json", json.dumps(journal, indent=2).encode())
    atomic_write(directory / "summary.json", json.dumps(rows, indent=2).encode())
    atomic_write(directory / "comparison.json", json.dumps(comparison, indent=2).encode())
    return journal


def execute_matrix(
    matrix: ExperimentMatrix,
    root,
    *,
    cache="state/datasets",
    real_directory=None,
    max_seconds=86_400,
    services=False,
):
    """Run every planned case once; a rerun resumes, reusing completed reports."""
    plan = matrix.plan()
    directory = Path(root) / matrix.identity()
    journal_path = directory / "matrix.json"
    with run_lock(root, "matrix-" + matrix.identity()):
        journal = (
            json.loads(journal_path.read_text())
            if journal_path.exists()
            else {
                "matrix": matrix.model_dump(mode="json"),
                "execution_stamp": execution_timestamp(),
                "skipped": plan["skipped"],
                "cases": {},
                "complete": False,
            }
        )
        stamp = journal.setdefault("execution_stamp", execution_timestamp())
        exp_name = journal.setdefault(
            "mlflow_experiment", matrix_experiment_name(matrix.name, execution_stamp=stamp)
        )
        started = time.monotonic()
        for config in plan["cases"]:
            key = case_key(config)
            prior = journal["cases"].get(key, {})
            if prior.get("status") == "passed":
                if services and not prior.get("tracking"):
                    prior["tracking"] = _publish_local_case(
                        directory,
                        matrix.name,
                        config,
                        run_key=prior["run_key"],
                        experiment_name=exp_name,
                    )
                    atomic_write(journal_path, json.dumps(journal, indent=2).encode())
                continue
            if time.monotonic() - started >= max_seconds:
                raise TimeoutError("matrix deadline reached before next case")
            coords = describe(config)
            methodology = classify_methodology(coords)
            journal["cases"][key] = {"status": "running", **coords, **methodology}
            atomic_write(journal_path, json.dumps(journal, indent=2).encode())
            try:
                report = _execute_case(config, directory, cache, real_directory)
                tracking = None
                if services:
                    tracking = _publish_local_case(
                        directory,
                        matrix.name,
                        config,
                        report,
                        experiment_name=exp_name,
                    )
            except Exception as error:
                # Store type only: third-party error strings can contain credential URLs.
                journal["cases"][key] = {
                    "status": "failed",
                    "error_type": type(error).__name__,
                    **coords,
                    **methodology,
                }
                atomic_write(journal_path, json.dumps(journal, indent=2).encode())
                raise
            journal["cases"][key] = {
                "status": "passed",
                **coords,
                **methodology,
                "run_key": report["run_key"],
                "metrics": _headline(report),
                **_extract_case_observables(report),
            }
            if tracking:
                journal["cases"][key]["tracking"] = tracking
            atomic_write(journal_path, json.dumps(journal, indent=2).encode())
        journal["complete"] = True
        atomic_write(journal_path, json.dumps(journal, indent=2).encode())
        rows = [{"case": key, **row} for key, row in journal["cases"].items()]
        atomic_write(directory / "summary.json", json.dumps(rows, indent=2).encode())
        return journal
