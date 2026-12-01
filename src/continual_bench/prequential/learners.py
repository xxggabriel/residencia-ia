"""Adapters for fixed-class probabilities and explicit continuation semantics."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from continual_bench.models.adapters import ModelConfig, build_model_adapter


@dataclass
class Learner:
    name: str
    model: object
    classes: int
    params: dict
    seed: int

    def learn(self, row, label: int) -> None:
        self.model.learn_one(_features(row), label)

    def predict(self, features) -> np.ndarray:
        rows = len(features)
        if self.model is None:
            return np.full((rows, self.classes), 1.0 / self.classes)
        if self.name == "xgboost":
            raw = self.model.inplace_predict(np.asarray(features, dtype=np.float32))
            values = np.column_stack((1 - raw, raw)) if raw.ndim == 1 else raw
        elif self.name in {"rf", "random_forest"}:
            values = self.model.predict_proba(features)
        else:
            values = np.zeros((rows, self.classes), dtype=np.float64)
            for index, row in enumerate(features):
                for label, probability in self.model.predict_proba_one(_features(row)).items():
                    values[index, int(label)] = probability
        result = np.zeros((rows, self.classes), dtype=np.float64)
        result[:, : values.shape[1]] = values
        if np.any(result < 0) or not np.isfinite(result).all():
            raise ValueError("learner returned invalid probabilities")
        totals = result.sum(axis=1, keepdims=True)
        return np.divide(result, totals, out=np.full_like(result, 1.0 / self.classes), where=totals > 0)


class _RuleClassifier:
    def __init__(self, majority, window_size=None):
        self.majority = majority
        if window_size is not None and (type(window_size) is not int or window_size < 1):
            raise ValueError("majority window_size must be a positive event count")
        self.window_size = window_size
        self.history = deque()
        self.counts = Counter()
        self.last = None

    def learn_one(self, row, label):
        if self.majority:
            self.counts[label] += 1
            if self.window_size is not None:
                self.history.append(label)
                if len(self.history) > self.window_size:
                    removed = self.history.popleft()
                    self.counts[removed] -= 1
                    if self.counts[removed] == 0:
                        del self.counts[removed]
        self.last = label

    def predict_proba_one(self, row):
        if self.last is None:
            return {}
        choice = (
            min(self.counts, key=lambda label: (-self.counts[label], label)) if self.majority else self.last
        )
        return {choice: 1.0}


def _features(row) -> dict:
    return {index: float(value) for index, value in enumerate(row) if np.isfinite(value)}


def fit(spec: dict, seed: int, classes: int, vcpus: int, x, y, *, previous=None) -> Learner:
    name = spec["name"]
    params = dict(spec.get("params", {}))
    if name == "xgboost":
        import xgboost as xgb

        rounds = int(
            params.pop("num_boost_round", spec.get("fit_rounds", 100))
            if previous is None
            else spec.get("continuation_rounds", 20)
        )
        params.pop("num_boost_round", None)
        params.update(seed=seed, nthread=vcpus)
        params.setdefault("base_score", 0.5)
        params["objective"] = "binary:logistic" if classes == 2 else "multi:softprob"
        if classes > 2:
            params["num_class"] = classes
        else:
            params.pop("num_class", None)
        prior = previous.model if previous is not None else None
        model = xgb.train(
            params, xgb.DMatrix(x, label=y, nthread=vcpus), num_boost_round=rounds, xgb_model=prior
        )
    elif name in {"rf", "random_forest"}:
        params["n_jobs"] = vcpus
        model = build_model_adapter(ModelConfig(name="random_forest", params=params, seed=seed)).fit(x, y)
    else:
        from river import ensemble, forest, naive_bayes, tree

        if name == "hoeffding":
            model = tree.HoeffdingTreeClassifier(**params)
        elif name in {"no_change", "majority"}:
            model = _RuleClassifier(name == "majority", **params)
        elif name == "naive_bayes":
            model = naive_bayes.GaussianNB(**params)
        elif name == "leveraging_bagging":
            base = tree.HoeffdingTreeClassifier(**params.pop("tree", {}))
            model = ensemble.LeveragingBaggingClassifier(model=base, seed=seed, **params)
        else:
            model = forest.ARFClassifier(seed=seed, **params)
        for row, label in zip(x, y, strict=True):
            model.learn_one(_features(row), int(label))
    return Learner(name, model, classes, params, seed)
