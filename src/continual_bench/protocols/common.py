"""Shared utilities for benchmark protocol implementations (CARA and UPF)."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

from continual_bench.core.evaluation_metrics import task_matrix_metrics
from continual_bench.core.metrics import Metrics
from continual_bench.datasets.streams_unified import BatchSplit
from continual_bench.detectors import make_detector
from continual_bench.models.adapters import ModelAdapter, build_model_adapter
from continual_bench.tracking.tracker import BenchmarkTracker

CONTINUAL_METRICS = (
    "gem_average_accuracy",
    "gem_backward_transfer",
    "gem_forward_transfer",
    "postlearning_forgetting",
    "past_task_retention_accuracy",
    "cl_average_accuracy",
    "cl_average_incremental_accuracy",
    "cl_forgetting",
    "cl_backward_transfer",
)


def binary_classification_and_calibration_scores(
    y_true: np.ndarray,
    y_prob_pos: np.ndarray,
) -> dict[str, float]:
    """Compute binary classification, ranking, and calibration metrics from ``core.metrics.Metrics``."""
    acc = Metrics()
    for yt, yp in zip(y_true, y_prob_pos, strict=True):
        p = float(np.clip(float(yp), 0.0, 1.0))
        acc.add(bool(int(yt) == 1), p)
    raw = acc.values()
    out: dict[str, float] = {}
    for k, v in raw.items():
        if v is not None and math.isfinite(float(v)):
            out[k] = float(v)
    if "average_precision" in out:
        out["pr_auc"] = out["average_precision"]
    return out


def continual_forgetting_metrics(
    accuracy_matrix: np.ndarray,
    deployed_models: list[int],
    offline: int,
    *,
    initial_model: int | None = None,
) -> dict[str, float]:
    """Compute continual-learning retention and forgetting metrics from an accuracy matrix."""
    n_online = len(deployed_models)
    if n_online == 0:
        return {}
    task_mat: list[list[float | None]] = []
    for i in range(n_online):
        m_idx = deployed_models[i]
        row: list[float | None] = []
        for j in range(n_online):
            val = float(accuracy_matrix[m_idx, offline + j])
            row.append(val if np.isfinite(val) else None)
        task_mat.append(row)

    initial_row: list[float | None] | None = None
    if initial_model is not None:
        initial_row = []
        for j in range(n_online):
            val = float(accuracy_matrix[initial_model, offline + j])
            initial_row.append(val if np.isfinite(val) else None)

    summary = task_matrix_metrics(task_mat, initial=initial_row)
    raw = summary.get("metrics", {})
    out = {name: float(val) for name, val in raw.items() if val is not None and np.isfinite(float(val))}

    last = n_online - 1
    last_row = [task_mat[last][j] for j in range(n_online)]
    if all(v is not None for v in last_row):
        out["cl_average_accuracy"] = float(np.mean([float(v) for v in last_row]))
    inc_accs = []
    for k in range(n_online):
        prefix = [task_mat[k][j] for j in range(k + 1)]
        if all(v is not None for v in prefix):
            inc_accs.append(float(np.mean([float(v) for v in prefix])))
    if len(inc_accs) == n_online:
        out["cl_average_incremental_accuracy"] = float(np.mean(inc_accs))
    if last >= 1:
        cl_forg, cl_bwt = [], []
        for j in range(last):
            cur = task_mat[last][j]
            diag = task_mat[j][j]
            hist = [task_mat[i][j] for i in range(last)]
            if cur is not None and all(v is not None for v in hist):
                cl_forg.append(max(float(v) for v in hist) - float(cur))
            if cur is not None and diag is not None:
                cl_bwt.append(float(cur) - float(diag))
        if len(cl_forg) == last:
            out["cl_forgetting"] = float(np.mean(cl_forg))
        if len(cl_bwt) == last:
            out["cl_backward_transfer"] = float(np.mean(cl_bwt))
    return out


def canonical_dataset_name(name: str) -> str:
    """Return canonical dataset name for known aliases."""
    lower = name.strip().lower()
    if lower in {"airplanes", "airlines"}:
        return "airlines"
    if lower in {"electricity", "elecnormnew"}:
        return "electricity"
    return lower


def trapezoid_auc(y: list[float] | np.ndarray, x: list[float] | np.ndarray) -> float:
    """Compute trapezoidal AUC using ``np.trapezoid`` with fallback to ``np.trapz``."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))  # type: ignore[attr-defined]


class AdapterLearner:
    """Shared ``Learner`` adapter wrapping ``ModelConfig`` (``fit`` and ``losses``)."""

    def __init__(self, model_cfg: Any) -> None:
        self.model_cfg = model_cfg

    def fit(self, index: int, x: Any, y: np.ndarray, *context: np.ndarray) -> ModelAdapter:
        """Fit a fresh model adapter on batch ``(x, y)``."""
        del index, context
        return build_model_adapter(self.model_cfg).fit(x, y)

    def losses(self, state: ModelAdapter, x: Any, y: np.ndarray) -> np.ndarray:
        """Compute per-sample 0-1 classification losses for ``state`` on ``(x, y)``."""
        preds = state.predict(x)
        return (preds != y).astype(np.float64)


def _build_detector(
    detector_name: str,
    *,
    backend: str = "skmultiflow",
    detector_params: dict[str, Any] | None = None,
) -> Any:
    params = dict(detector_params or {})
    try:
        return make_detector(detector_name, backend=backend, **params)
    except TypeError as exc:
        if "backend" in str(exc):
            return make_detector(detector_name, **params)
        raise


def _batch_errors(
    state: Any,
    batch: BatchSplit,
    split: Literal["train", "test", "both"],
) -> np.ndarray:
    """Compute binary 0-1 prediction errors for ``state`` on the requested batch split."""
    if split == "train":
        preds = state.predict(batch.X_train)
        return (preds != batch.y_train).astype(np.int64)
    if split == "test":
        preds = state.predict(batch.X_test)
        return (preds != batch.y_test).astype(np.int64)
    if split == "both":
        return np.concatenate(
            [
                _batch_errors(state, batch, "train"),
                _batch_errors(state, batch, "test"),
            ]
        )
    raise ValueError(f"Unsupported split: {split!r}")


def run_error_detector_schedule(
    detector_name: str,
    batches: list[BatchSplit],
    states: list[Any],
    offline: int,
    *,
    backend: str = "skmultiflow",
    detector_params: dict[str, Any] | None = None,
    reset_on_drift: bool = False,
    warm_start_on_reset: bool = False,
    initial_model: int | None = None,
    eval_split: Literal["train", "test"] = "test",
    warm_start_split: Literal["train", "test", "both"] = "both",
    include_offline_in_schedule: bool = True,
) -> list[int]:
    """Run sequential binary prediction-error drift detection across online batches.

    Supports both CARA semantics (``reset_on_drift=False``: scans every sample in a batch,
    keeps detector state across triggers, defers model deployment to the next batch) and
    UPF semantics (``reset_on_drift=True``: stops batch scan on first alarm, deploys
    immediately, resets detector, and optionally warm-starts on the new model's batch).
    """
    detector = _build_detector(detector_name, backend=backend, detector_params=detector_params)
    retrains: list[int] = []
    deployed = offline if initial_model is None else initial_model

    if reset_on_drift:
        for t in range(offline, len(batches)):
            errors = _batch_errors(states[deployed], batches[t], eval_split)
            triggered = False
            for err in errors:
                if detector.update(int(err)):
                    triggered = True
                    break
            if triggered:
                retrains.append(t if include_offline_in_schedule else t - offline)
                deployed = t
                if hasattr(detector, "reset"):
                    detector.reset()
                else:
                    detector = _build_detector(
                        detector_name, backend=backend, detector_params=detector_params
                    )
                if warm_start_on_reset:
                    warm_errors = _batch_errors(states[deployed], batches[deployed], warm_start_split)
                    if hasattr(detector, "warm_start"):
                        detector.warm_start(warm_errors)
                    else:
                        for w_err in warm_errors:
                            detector.update(int(w_err))
        return retrains

    detected = False
    for t in range(offline, len(batches)):
        if detected:
            deployed = t - 1
        detected = False
        errors = _batch_errors(states[deployed], batches[t], eval_split)
        for err in errors:
            if detector.update(int(err)):
                detected = True
        if detected:
            retrains.append(t if include_offline_in_schedule else t - offline)
    return retrains


def aggregate_seed_summary(
    records: list[dict[str, Any]],
    *,
    protocol: str,
    dataset: str,
    policies: list[str],
    metrics: tuple[str, ...],
    regime: str = "price_grid",
    extra_fields: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate per-seed metrics into mean/std/n_seeds rows per ``(policy, metric)``."""
    dataset_canonical = canonical_dataset_name(dataset)
    aggregate_rows: list[dict[str, Any]] = []
    for pol in policies:
        pol_rows = [
            r for r in records if r.get("policy") == pol and ("regime" not in r or r.get("regime") == regime)
        ]
        for metric in metrics:
            vals = [float(r[metric]) for r in pol_rows if metric in r and r[metric] is not None]
            row: dict[str, Any] = {
                "protocol": protocol,
                "dataset": dataset_canonical,
                "policy": pol,
                "regime": regime,
                "metric": metric,
                "mean": float(np.mean(vals)) if vals else 0.0,
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "n_seeds": len(vals),
            }
            if extra_fields:
                row.update(extra_fields)
            aggregate_rows.append(row)
    return aggregate_rows


def log_protocol_outputs(
    tracker: BenchmarkTracker,
    seed_summaries: list[dict[str, Any]],
    regime_records: list[dict[str, Any]],
) -> None:
    """Log per-regime records and per-seed summaries to ``tracker``."""
    for r in regime_records:
        payload = {k: v for k, v in r.items() if k not in {"seed", "policy"}}
        tracker.log_regime(r["seed"], r["policy"], payload)
    for s in seed_summaries:
        payload = {k: v for k, v in s.items() if k not in {"seed", "policy"}}
        tracker.log_seed_summary(s["seed"], s["policy"], payload)
