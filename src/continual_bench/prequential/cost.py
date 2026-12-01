"""UPF's dimensionless 0–1 loss objective on strictly next-batch activations."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from continual_bench.protocols.common import trapezoid_auc
from continual_bench.retraining.schedule import alpha_max, optimal_schedule

GRID_POINTS = 10


def _price(value: float) -> float:
    price = float(value)
    if not math.isfinite(price) or price < 0:
        raise ValueError("relative price must be finite and nonnegative")
    return price


@dataclass(frozen=True)
class OracleMatrix:
    """Scoring-only error surface. Row -1 denotes the shared initial model.

    Every admissible candidate corresponds to one scratch fit after closing a
    batch, and must have an error for every strictly later factual batch.
    """

    batches: int
    errors: Mapping[tuple[int, int], float]
    candidates: tuple[int, ...]

    def _array(self) -> tuple[np.ndarray, tuple[int, ...]]:
        if self.batches < 1:
            raise ValueError("the Oracle needs at least one evaluation batch")
        if len(set(self.candidates)) != len(self.candidates) or any(
            not 0 <= candidate < self.batches - 1 for candidate in self.candidates
        ):
            raise ValueError("the Oracle requires unique candidates with a future batch")
        array = np.full((self.batches + 1, self.batches + 1), np.nan)
        for model in (-1, *self.candidates):
            for batch in range(model + 1, self.batches):
                value = self.errors.get((model, batch))
                if value is None or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"missing or invalid Oracle loss for candidate {model}, batch {batch}")
                array[model + 1, batch + 1] = value
        return array, tuple(candidate + 1 for candidate in self.candidates)

    def threshold(self) -> float:
        """Smallest nonnegative price at which the no-retrain plan is optimal."""
        losses, candidates = self._array()
        return alpha_max(losses, 0, 1, self.batches, allowed_retrains=candidates)

    def schedule(self, alpha: float) -> tuple[tuple[int, ...], float]:
        """Return decision batches and objective, preferring zero retrains on a tie."""
        losses, candidates = self._array()
        points, value = optimal_schedule(
            losses, 0, 1, self.batches, _price(alpha), allowed_retrains=candidates
        )
        return tuple(point - 1 for point in points), value


def common_alpha_grid(
    error_matrices: Mapping[int, OracleMatrix] | None = None,
    *,
    prospective_alpha_max: float | None = None,
) -> dict:
    """Build one scoring grid per stream and comparison family, shared by all seeds.

    Callers must freeze operational policy prices and calibration before making
    observations available to a retrospective grid. This axis is for scoring.
    """
    if (error_matrices is None) == (prospective_alpha_max is None):
        raise ValueError("choose either a retrospective error surface or a frozen prospective bound")
    if error_matrices is not None:
        if not error_matrices:
            raise ValueError("a retrospective price range requires at least one seed")
        if len({matrix.batches for matrix in error_matrices.values()}) != 1:
            raise ValueError("retrospective price bounds must share the evaluation geometry")
        by_seed = {str(seed): matrix.threshold() for seed, matrix in sorted(error_matrices.items())}
        bound = max(by_seed.values())
        mode = "retrospective_next_batch_oracle_axis"
    else:
        by_seed = {}
        bound = _price(prospective_alpha_max)
        mode = "prospective_fixed_before_evaluation"
    return {
        "mode": mode,
        "alpha_max": bound,
        "seed_alpha_max": by_seed,
        "alpha_grid": np.linspace(0.0, bound, GRID_POINTS).tolist() if bound > 0 else [0.0],
        "degenerate_auc": bound == 0,
    }


def cost_curve(
    batch_support_errors: Iterable[tuple[int, int]],
    retrains: int,
    alphas: Iterable[float],
    *,
    fine_tunes: int = 0,
    fine_tune_weight: float | None = None,
    online_updates: int = 0,
) -> dict:
    """Charge full retrains in the primary objective and report other actions explicitly.

    An event-weighted sensitivity rescales the pooled error rate by the number
    of evaluated batches, keeping the price in the same relative units.
    """
    batches = tuple(batch_support_errors)
    prices = tuple(_price(alpha) for alpha in alphas)
    if not batches or any(
        not isinstance(support, Integral)
        or not isinstance(errors, Integral)
        or support < 1
        or not 0 <= errors <= support
        for support, errors in batches
    ):
        raise ValueError("every scored batch needs positive support and integer 0–1 error count")
    if any(not isinstance(count, Integral) or count < 0 for count in (retrains, fine_tunes, online_updates)):
        raise ValueError("action counts must be nonnegative integers")
    if not prices or any(left >= right for left, right in zip(prices, prices[1:])):
        raise ValueError("alpha points must be nonempty and strictly increasing")
    weight = None if fine_tune_weight is None else _price(fine_tune_weight)
    batch_loss = math.fsum(errors / support for support, errors in batches)
    examples = int(sum(support for support, _ in batches))
    errors = int(sum(errors for _, errors in batches))
    event_rate = errors / examples
    points = [
        {
            "alpha": alpha,
            "cost": batch_loss + alpha * retrains,
            "event_weighted_cost": len(batches) * event_rate + alpha * retrains,
            "weighted_fine_tune_cost": (
                batch_loss + alpha * (retrains + fine_tunes * weight) if weight is not None else None
            ),
        }
        for alpha in prices
    ]
    return {
        "unit": "relative_cost_of_one_fully_misclassified_batch",
        "price_definition": "alpha = c / (e * N)",
        "objective": "alpha * full_retrains + sum(errors_t / support_t)",
        "partial_batch_weight": "same_as_full_batch",
        "event_weighted_objective": "alpha * full_retrains + batch_count * pooled_error_rate",
        "batches": len(batches),
        "events": examples,
        "errors": errors,
        "batch_error_sum": batch_loss,
        "event_error_rate": event_rate,
        "full_retrains": int(retrains),
        "fine_tunes": int(fine_tunes),
        "online_updates": int(online_updates),
        "fine_tune_weight": weight,
        "points": points,
        "cost_auc_raw": trapezoid_auc([point["cost"] for point in points], prices)
        if len(prices) > 1
        else 0.0,
        "degenerate_auc": len(prices) == 1,
    }
