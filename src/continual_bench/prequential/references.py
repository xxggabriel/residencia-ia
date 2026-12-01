"""Causal batch-close adapters for the existing CARA and UPF decision rules."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from sklearn.metrics.pairwise import rbf_kernel

from continual_bench.retraining.rules import UPF, CaraCT, CaraP, CaraT

CAUSAL_RULES = {
    "upf": UPF,
    "cara": CaraT,
    "cara_cumulative": CaraCT,
    "cara_periodic": CaraP,
}
RETROSPECTIVE_RULE = "oracle"


class DecisionView:
    """Materialized observations at one cutoff, with no reference to future data.

    Indices are batch indices. The initial model can have a negative training
    index. Every supplied cell was scored on labels released by the cutoff.
    """

    def __init__(
        self,
        upto: int,
        *,
        models: Sequence[int],
        errors: Mapping[tuple[int, int], float] | None = None,
        shifts: Mapping[int, float] | None = None,
        staleness_values: Mapping[tuple[int, int], float] | None = None,
    ) -> None:
        self.upto = upto
        self.models = frozenset(models)
        self._errors = dict(errors or {})
        self._shifts = dict(shifts or {})
        self._staleness = dict(staleness_values or {})
        if any(model > upto for model in self.models):
            raise ValueError("future model in decision view")
        if any(
            model not in self.models or not model < batch <= upto or not 0 <= value <= 1
            for (model, batch), value in self._errors.items()
        ):
            raise ValueError("invalid or unavailable error in decision view")
        if any(
            batch > upto or not math.isfinite(value) or value < 0 for batch, value in self._shifts.items()
        ):
            raise ValueError("invalid or unavailable shift in decision view")
        if any(
            model not in self.models or not model < batch <= upto or not math.isfinite(value)
            for (batch, model), value in self._staleness.items()
        ):
            raise ValueError("invalid or unavailable staleness in decision view")

    def observations(self) -> list[tuple[int, int, float]]:
        return [(model, batch, value) for (model, batch), value in sorted(self._errors.items())]

    def shift(self, batch: int) -> float:
        if batch > self.upto:
            raise ValueError("future shift requested from decision view")
        return self._shifts.get(batch, 0.0)

    def staleness(self, batch: int, model: int) -> float:
        if model not in self.models or not model < batch <= self.upto:
            raise ValueError("unavailable staleness requested from decision view")
        return self._staleness.get((batch, model), math.nan)


def similarity_weighted_loss(
    queries: np.ndarray,
    examples: np.ndarray,
    losses: np.ndarray,
    *,
    gamma: float,
    query_block: int = 128,
) -> float | None:
    """Mean RBF-weighted error, using only the supplied released examples."""
    if (
        not math.isfinite(gamma)
        or gamma <= 0
        or query_block < 1
        or queries.ndim != 2
        or examples.ndim != 2
        or queries.shape[1] != examples.shape[1]
        or losses.shape != (len(examples),)
        or not np.isin(losses, (0, 1)).all()
    ):
        raise ValueError("invalid CARA RBF inputs")
    if len(queries) == 0 or len(examples) == 0:
        return None
    total = math.fsum(
        float((rbf_kernel(queries[start : start + query_block], examples, gamma=gamma) @ losses).sum())
        for start in range(0, len(queries), query_block)
    )
    return total / (len(queries) * len(examples))


class ReferencePolicy:
    """Existing reference rules with next-batch activation and explicit lineage.

    Oracle consumes a schedule planned outside the causal runner. The causal
    branches only receive a frozen operational price and DecisionView values.
    """

    def __init__(
        self,
        name: str,
        *,
        alpha: float,
        seed: int,
        batches: int,
        settings: Mapping | None = None,
        schedule: Sequence[int] = (),
        calibration: DecisionView | None = None,
    ) -> None:
        if name not in (*CAUSAL_RULES, RETROSPECTIVE_RULE):
            raise ValueError(f"unsupported reference policy {name!r}")
        if not math.isfinite(alpha) or alpha < 0 or batches < 1:
            raise ValueError("invalid operational price or evaluation horizon")
        if len(set(schedule)) != len(schedule) or any(not 0 <= point < batches - 1 for point in schedule):
            raise ValueError("retrospective schedule must have unique decisions with a future batch")
        if schedule and name != RETROSPECTIVE_RULE:
            raise ValueError("retrospective schedule is isolated from causal reference policies")
        params = dict(settings or {})
        self.name, self.alpha, self.seed, self.batches = name, alpha, seed, batches
        self.schedule = tuple(sorted(schedule))
        self.rule = None
        self.calibration_source = None
        self.forecast_batches = None
        self.kappa_scale = None
        self.last_decision: dict = {}

        if name == RETROSPECTIVE_RULE:
            if params or calibration is not None:
                raise ValueError("Oracle needs only a retrospective schedule and its objective price")
            return
        if name == "upf":
            self.forecast_batches = params.pop("forecast_batches", None)
            self.rule = UPF(seed=seed, forecast_batches=self.forecast_batches, **params)
            self.rule.horizon = batches
            self.rule.fit_offline(None, alpha)
            self.calibration_source = "released_observations_after_model_training"
        else:
            self.kappa_scale = float(params.pop("kappa_scale", 1.0))
            self.cara_staleness = params.pop("staleness", "absolute")
            if not math.isfinite(self.kappa_scale) or self.kappa_scale <= 0:
                raise ValueError("CARA's kappa scale must be finite and positive")
            if self.cara_staleness not in {"absolute", "relative"}:
                raise ValueError("CARA staleness must be absolute or relative")
            self.rule = CAUSAL_RULES[name](same_batch=False, **params)
            if calibration is None and not self.rule._fixed:
                raise ValueError("CARA requires a fixed trigger or a prefix calibration view")
            if calibration is not None and (calibration.upto < 1 or 0 not in calibration.models):
                raise ValueError("CARA prefix calibration needs at least two prefix blocks")
            self.calibration_source = "fixed_config" if self.rule._fixed else "prefix_only"
            self.rule.fit_offline(calibration or DecisionView(0, models=[0]), alpha * self.kappa_scale)
        self.rule.begin_online()

    def decide(self, batch: int, active: int, view: DecisionView | None) -> bool:
        if not 0 <= batch < self.batches or active >= batch:
            raise ValueError("invalid active model or decision batch")
        self.last_decision = {}
        if batch == self.batches - 1:
            self.last_decision = {"reason": "no_future_batch"}
            return False
        if self.name == RETROSPECTIVE_RULE:
            return batch in self.schedule
        if view is None or view.upto != batch or active not in view.models:
            raise ValueError("a causal decision needs the active model and current cutoff")
        if self.name == "upf":
            remaining = self.batches - batch - 1
            horizon = min(self.forecast_batches or remaining, remaining)
            self.rule.forecast_batches = horizon
            # The forecast arrays are internal work, so a checkpoint only needs
            # the summary used for the decision. UPF derives its RNG from the cutoff.
            self.rule.forecasts.clear()
            choice = self.rule.decide(batch, active, view)
            self.last_decision = {"forecast_batches": horizon, "rng_seed": [self.seed, batch]}
            if self.rule.forecasts:
                last = self.rule.forecasts.pop()
                self.last_decision.update(
                    quantile_retrain=last["quantile_retrain"], quantile_keep=last["quantile_keep"]
                )
            else:
                self.last_decision["reason"] = "no_released_label_observations"
            return choice
        value = view.staleness(batch, active)
        self.last_decision = {
            "staleness": value if math.isfinite(value) else None,
            "staleness_kind": self.cara_staleness,
        }
        return self.rule.decide(batch, active, view)

    def parameters(self) -> dict:
        return {
            "policy": self.name,
            "operational_alpha": self.alpha,
            "seed": self.seed,
            "timing": "next_batch",
            "retrospective": self.name == RETROSPECTIVE_RULE,
            "calibration": self.calibration_source,
            "forecast_batches": self.forecast_batches,
            "kappa_scale": self.kappa_scale,
            "staleness_kind": getattr(self, "cara_staleness", None),
            "schedule": list(self.schedule) if self.name == RETROSPECTIVE_RULE else None,
            **{
                key: None if isinstance(value, float) and not math.isfinite(value) else value
                for key, value in (self.rule.parameters().items() if self.rule is not None else ())
            },
        }


def _candidate_params(config: dict, name: str) -> dict:
    return next(model for model in config["models"] if model["name"] == name)


def _error_count(learner, source, rows, size: int) -> int:
    count = 0
    for start in range(0, len(rows), size):
        part = rows[start : start + size]
        count += int(np.count_nonzero(learner.predict(source.x[part]).argmax(axis=1) != source.y[part]))
    return count


def prepare_matrix(plan: dict, source, model: str, seed: int):
    """Fit allowed candidates on the exact history available at each close.

    Full target-batch labels are consumed exclusively for retrospective scoring.
    The engine that realizes an Oracle schedule must use the same candidate
    training rule, including empty batches, cutoffs, and seed.
    """
    from continual_bench.prequential.cost import OracleMatrix
    from continual_bench.prequential.engine import eligible_rows, initial_rows, score_rows
    from continual_bench.prequential.learners import fit
    from continual_bench.prequential.plan import boundaries

    config = plan["config"]
    protocol = config["protocol"]
    batches = boundaries(protocol)
    resources = config["resources"]
    classes = len(config["dataset"]["classes"])
    spec = _candidate_params(config, model)
    errors = {}
    candidates = []
    for batch in range(-1, len(batches) - 1):
        indices = initial_rows(protocol) if batch == -1 else eligible_rows(protocol, batches, batch)
        if len(indices) == 0:
            continue
        learner = fit(spec, seed, classes, resources["vcpus"], source.x[indices], source.y[indices])
        if batch >= 0:
            candidates.append(batch)
        for later in range(batch + 1, len(batches)):
            start, stop = batches[later]
            cohort = score_rows(source, protocol, start, stop)
            errors[batch, later] = _error_count(learner, source, cohort, resources["inference_rows"]) / len(
                cohort
            )
    return OracleMatrix(len(batches), errors, tuple(candidates))


def prepare_references(plan: dict, source) -> dict:
    """Build the retrospective surfaces once per eligible batch model and seed."""
    from continual_bench.prequential.plan import SEEDS, incompatible

    return {
        (spec["name"], seed): prepare_matrix(plan, source, spec["name"], seed)
        for spec in plan["config"]["models"]
        if incompatible(spec["name"], RETROSPECTIVE_RULE) is None
        for seed in SEEDS
    }


def resolve_grid(plan: dict, prepared: Mapping) -> dict:
    """Resolve the alpha axis and rebuild the immutable expanded plan."""
    from copy import deepcopy

    from continual_bench.prequential.cost import common_alpha_grid
    from continual_bench.prequential.plan import SEEDS, build_plan, incompatible

    if plan["config"]["cost"]["mode"] == "prospective":
        return plan
    expected = {
        (spec["name"], seed)
        for spec in plan["config"]["models"]
        if incompatible(spec["name"], RETROSPECTIVE_RULE) is None
        for seed in SEEDS
    }
    if not expected or set(prepared) != expected:
        raise ValueError("retrospective grid requires every compatible learner and seed surface")
    if {surface.batches for surface in prepared.values()} != {plan["geometry"]["batches"]}:
        raise ValueError("retrospective surfaces must share the planned evaluation geometry")
    by_model_seed = {
        f"{model}/{seed}": matrix.threshold() for (model, seed), matrix in sorted(prepared.items())
    }
    by_seed = {
        str(seed): max(
            by_model_seed[f"{model}/{candidate_seed}"]
            for model, candidate_seed in prepared
            if candidate_seed == seed
        )
        for seed in sorted({seed for _, seed in prepared})
    }
    bound = max(by_seed.values())
    axis = common_alpha_grid(prospective_alpha_max=bound)
    config = deepcopy(plan["config"])
    config["cost"]["resolved_alphas"] = axis["alpha_grid"]
    config["cost"]["resolved_axis"] = {
        **axis,
        "mode": "retrospective_next_batch_oracle_axis",
        "seed_alpha_max": by_seed,
        "model_seed_alpha_max": by_model_seed,
    }
    return build_plan(config, release=plan["release"])


class CausalInputs:
    """Build safe policy observations incrementally from already arrived batches."""

    def __init__(
        self,
        source,
        protocol: dict,
        batches: Sequence[tuple[int, int]],
        *,
        seed: int,
        history_batches: int = 16,
        calibration_batches: int = 7,
        inference_rows: int = 8192,
        kernel_gamma: float | None = None,
        n_points: int = 512,
        n_queries: int = 100,
    ) -> None:
        if min(history_batches, calibration_batches, inference_rows, n_points, n_queries) < 1:
            raise ValueError("reference windows, sample counts and inference block must be positive")
        self.source, self.protocol, self.batches = source, protocol, tuple(batches)
        self.seed, self.history_batches, self.calibration_batches = seed, history_batches, calibration_batches
        self.inference_rows, self.n_points, self.n_queries = inference_rows, n_points, n_queries
        warmup = source.x[: protocol["initial_size"]]
        valid = np.isfinite(warmup)
        counts = valid.sum(axis=0)
        sums = warmup.sum(axis=0, where=valid, dtype=np.float64)
        self.fill = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        warmup = np.where(valid, warmup, self.fill)
        variance = float(warmup.var())
        self.gamma = (
            float(kernel_gamma)
            if kernel_gamma is not None
            else 1 / (warmup.shape[1] * (variance if variance > 1e-12 else 1.0))
        )
        if not math.isfinite(self.gamma) or self.gamma <= 0:
            raise ValueError("CARA kernel gamma must be positive and finite")
        self._means = {-1: warmup.mean(axis=0)}
        self._counts: dict[tuple[int, int], tuple[int, int]] = {}
        self._calibration_errors: dict[tuple[int, int], float] = {}
        self._calibration_shifts: dict[int, float] = {}

    def _features(self, rows):
        values = self.source.x[rows]
        return np.where(np.isfinite(values), values, self.fill)

    def __getstate__(self):
        # Checkpoints bind source identity separately. Never serialize the full
        # on-disk/source copy with the learner and detector cursor.
        return {name: value for name, value in vars(self).items() if name != "source"}

    def _rows(self, batch: int, cutoff: int) -> np.ndarray:
        start, stop = self.batches[batch]
        stop = min(stop, cutoff - self.protocol["label_delay"] + 1)
        return np.arange(start, max(start, stop))

    def _sample(self, rows, count: int, stage: int, batch: int):
        if len(rows) <= count:
            return rows
        rng = np.random.default_rng([self.seed, stage, batch + self.calibration_batches + 1])
        return np.sort(rng.choice(rows, count, replace=False))

    def _weight(self, learner, queries, rows):
        if not len(rows):
            return None
        losses = learner.predict(self.source.x[rows]).argmax(axis=1) != self.source.y[rows]
        return similarity_weighted_loss(queries, self._features(rows), losses, gamma=self.gamma)

    def calibration(
        self,
        fit_prefix,
        *,
        absolute: bool = True,
        include_errors: bool = False,
        include_staleness: bool = True,
    ) -> DecisionView:
        """Use sequential scratch candidates and future-only observations inside the prefix."""
        initial = self.protocol["initial_size"]
        size = self.protocol["batch_size"]
        count = min(self.calibration_batches, initial // size)
        if count < 2:
            count = min(3, self.calibration_batches, initial // max(2, self.protocol["label_delay"] + 1))
            size = initial // max(1, count)
        self.calibration_geometry = {"batches": count, "batch_size": size}
        if count < 2:
            # A tiny fixture may use a fixed CARA trigger and no prefix calibration.
            return DecisionView(0, models=[0])
        first = initial - count * size
        edges = np.linspace(first, initial, count + 1, dtype=int)
        models, model_rows, staleness, errors, shifts = {}, {}, {}, {}, {}
        previous_mean = None
        for batch, (start, stop) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            cohort = np.arange(start, stop)
            features = self._features(cohort)
            mean = features.mean(axis=0)
            shifts[batch] = float(np.abs(mean - previous_mean).sum()) if previous_mean is not None else 0.0
            previous_mean = mean
            delay = self.protocol["label_delay"]
            released = cohort[cohort <= stop - 1 - delay]
            if include_staleness:
                queries = self._features(self._sample(cohort, self.n_queries, 1, batch))
                points = self._sample(released, self.n_points, 2, batch)
            for model, learner in models.items():
                if include_errors and len(released):
                    errors[model, batch] = _error_count(
                        learner, self.source, released, self.inference_rows
                    ) / len(released)
                stale = self._weight(learner, queries, points) if include_staleness else None
                if stale is not None:
                    if not absolute:
                        stale -= self._weight(learner, queries, model_rows[model])
                    staleness[batch, model] = stale
            train_stop = start + max(1, int((stop - start) * self.protocol["train_fraction"]))
            train = released[released < train_stop]
            if len(train):
                models[batch] = fit_prefix(train)
                model_rows[batch] = self._sample(train, self.n_points, 3, batch)
        if include_errors:
            self._calibration_errors = {
                (model - count - 1, batch - count - 1): value for (model, batch), value in errors.items()
            }
            self._calibration_shifts = {batch - count - 1: value for batch, value in shifts.items()}
        return DecisionView(
            count - 1,
            models=tuple(models),
            errors=errors,
            shifts=shifts,
            staleness_values=staleness,
        )

    def view(
        self,
        batch: int,
        known: Mapping,
        active: int,
        train_rows: Mapping,
        *,
        policy: str,
        absolute: bool = True,
        load_model=None,
    ) -> DecisionView:
        """Return observations whose label releases precede or equal the current cutoff."""
        first = max(0, batch + 1 - self.history_batches)
        cutoff = self.batches[batch][1] - 1
        stale = {}
        if active not in known or any(model > batch for model in known):
            raise ValueError("decision view requires only previously trained models")
        loaded = {}

        def learner(model):
            if model not in loaded:
                loaded[model] = load_model(known[model]) if load_model is not None else known[model]
            return loaded[model]

        if policy != "upf" and policy != "cara_periodic":
            start, stop = self.batches[batch]
            queries = self._features(self._sample(np.arange(start, stop), self.n_queries, 1, batch))
            points = self._sample(self._rows(batch, cutoff), self.n_points, 2, batch)
            value = self._weight(learner(active), queries, points)
            if value is not None and not absolute:
                trained = self._sample(train_rows[active], self.n_points, 3, active)
                value -= self._weight(learner(active), queries, trained)
            if value is not None:
                stale[batch, active] = value
        if policy != "upf":
            return DecisionView(batch, models=[active], staleness_values=stale)

        for j in range(first - 1 if first else 0, batch + 1):
            if j not in self._means:
                start, stop = self.batches[j]
                self._means[j] = self._features(slice(start, stop)).mean(axis=0)
        shifts = dict(self._calibration_shifts)
        shifts.update(
            {j: float(np.abs(self._means[j] - self._means[j - 1]).sum()) for j in range(first, batch + 1)}
        )
        self._counts = {(model, j): value for (model, j), value in self._counts.items() if j >= first}
        self._means = {j: value for j, value in self._means.items() if j >= first - 1}
        errors = dict(self._calibration_errors)
        for j in range(first, batch + 1):
            indices = self._rows(j, cutoff)
            if not len(indices):
                continue
            for model in known:
                if model >= j:
                    continue
                previous, count = self._counts.get((model, j), (0, 0))
                if previous < len(indices):
                    count += _error_count(
                        learner(model), self.source, indices[previous:], self.inference_rows
                    )
                    self._counts[model, j] = (len(indices), count)
                errors[model, j] = count / len(indices)
        return DecisionView(
            batch,
            models=tuple(sorted({*known, *(model for model, _ in self._calibration_errors)})),
            errors=errors,
            shifts=shifts,
        )
