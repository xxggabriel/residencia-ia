"""Supplemental continual-learning metrics from independent reserved task probes."""

from __future__ import annotations

import math
from collections.abc import Sequence

from continual_bench.core.evaluation_metrics import task_matrix_metrics

DEFINITIONS = {
    "AA": ("mean(R[k,j], 0 <= j <= k)", "higher"),
    "AIA": ("mean(AA[i], 0 <= i <= k)", "higher"),
    "FM": ("mean(max(R[i,j], j <= i < k) - R[k,j], j < k)", "lower"),
    "BWT": ("mean(R[k,j] - R[j,j], j < k)", "higher"),
    "IM": ("joint[k] - R[k,k]", "lower"),
    "FWT": ("mean(R[j-1,j] - initial[j], 1 <= j <= k)", "higher"),
}


def continual_rows(
    matrix: Sequence[Sequence[float | None]] | None = None,
    *,
    initial: Sequence[float | None] | None = None,
    joint: Sequence[float | None] | None = None,
    cohort: str | None = None,
) -> list[dict]:
    """Summarize accuracy on disjoint task probes, with no imputation of evidence.

    R[k,j] is the accuracy of the learner frozen immediately after task k on
    the fixed probe for task j. Initial and joint references use those exact
    probes. Initial is the accuracy before any task is learned. Joint[k] is
    the comparator trained on eligible tasks 0 through k and scored on probe k.
    Future-version replay is a separate artifact.
    """
    if matrix is not None and not cohort:
        raise ValueError("a reserved probe cohort is required for the task-accuracy matrix")
    if matrix is None or len(matrix) == 0:
        return [_row(name, None, "no_reserved_task_probes", None, cohort) for name in DEFINITIONS]
    materialized = [list(row) for row in matrix]
    initial = list(initial) if initial is not None else None
    if joint is not None and (
        len(joint) != len(materialized)
        or any(value is not None and (not math.isfinite(value) or not 0 <= value <= 1) for value in joint)
    ):
        raise ValueError("joint reference accuracy must have one value or null per completed task")

    results = []
    average_accuracies = []
    for checkpoint, task_scores in enumerate(materialized):
        current = task_matrix_metrics(materialized[: checkpoint + 1], initial)
        values = current["metrics"]
        availability = current["availability"]
        metric = {
            "AA": "gem_average_accuracy",
            "FM": "postlearning_forgetting",
            "BWT": "gem_backward_transfer",
            "FWT": "gem_forward_transfer",
        }
        average_accuracies.append(values["gem_average_accuracy"])
        average = (
            math.fsum(average_accuracies) / len(average_accuracies)
            if all(value is not None for value in average_accuracies)
            else None
        )
        comparator = joint[checkpoint] if joint is not None else None
        diagonal = task_scores[checkpoint]
        im = comparator - diagonal if comparator is not None and diagonal is not None else None
        values_by_name = {
            **{name: (values[key], availability[key]["reason"]) for name, key in metric.items()},
            "AIA": (average, "missing_required_cell" if average is None else None),
            "IM": (
                im,
                "missing_joint_baseline"
                if comparator is None
                else "missing_required_cell"
                if im is None
                else None,
            ),
        }
        results.extend(_row(name, *values_by_name[name], checkpoint, cohort) for name in DEFINITIONS)
    return results


def _row(name, value, reason, checkpoint, cohort):
    formula, orientation = DEFINITIONS[name]
    return {
        "metric": name,
        "value": value,
        "reason": reason,
        "checkpoint": checkpoint,
        "cohort": cohort,
        "formula": formula,
        "orientation": orientation,
        "unit": "accuracy_fraction",
    }
