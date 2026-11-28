"""Paired multiclass INSECTS replay on the original arrival order."""

from __future__ import annotations

import hashlib
import json
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.metrics import average_precision_score, roc_auc_score

from continual_bench.datasets.real_streams import SPECS
from continual_bench.datasets.streams_unified import _load_generic_raw, resolve_dataset_path
from continual_bench.detectors import make_detector
from continual_bench.models.adapters import XGBoostAdapter
from continual_bench.models.classification_metrics import label_classification_scores
from continual_bench.protocols.campaign import load_campaign_config
from continual_bench.protocols.common import continual_forgetting_metrics, trapezoid_auc
from continual_bench.protocols.upf import (
    _DETECTOR_SPECS,
    _dynamic_alpha_max,
    _to_absolute_staleness_matrix,
    detector_settings,
)
from continual_bench.retraining.matrix import build_matrix
from continual_bench.retraining.rules import RULES, UPF
from continual_bench.retraining.simulate import simulate

_DATASETS = frozenset({"insects_abrupt_imbalanced", "insects_incremental_abrupt_reoccurring_imbalanced"})


class PilotPair(BaseModel):
    model_config = ConfigDict(extra="forbid")
    campaigns: tuple[Path, Path]


class InsectsPilot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str
    name: str
    seed: int = Field(ge=0)
    decision_batch_size: int = Field(ge=2)
    metric_window: int = Field(ge=1)
    replay_window: int = Field(ge=2)
    label_delay: int = Field(ge=0)
    forecast_batches: int = Field(ge=1)
    probe_stride: int = Field(ge=2)
    probe_samples: int = Field(ge=1)
    pairs: list[PilotPair] = Field(min_length=1)

    @model_validator(mode="after")
    def check_windows(self):
        if self.version != "insects-ordered-pilot-v1":
            raise ValueError("unsupported INSECTS pilot version")
        if self.metric_window > self.decision_batch_size:
            raise ValueError("metric_window must fit inside a decision block")
        return self


def load_pilot(path: Path):
    pilot = InsectsPilot.model_validate(yaml.safe_load(path.read_text()))
    resolved = []
    for pair in pilot.pairs:
        configs = [load_campaign_config(path.parent / campaign) for campaign in pair.campaigns]
        left, right = configs
        if left.dataset.name != right.dataset.name or left.dataset.name not in _DATASETS:
            raise ValueError("each pair must reference the same INSECTS stream")
        shared = (
            "model",
            "staleness_mode",
            "kernel_gamma",
            "upf_delta",
            "upf_mc_samples",
            "policies",
            "alpha_grid",
            "regimes",
        )
        if any(getattr(left, key) != getattr(right, key) for key in shared) or (
            left.dataset != right.dataset
        ):
            raise ValueError(f"incompatible paired campaign hyperparameters: {pair.campaigns}")
        if left.model.name != "xgboost" or left.model.params.get("objective") != "multi:softprob":
            raise ValueError("the INSECTS pilot requires XGBoost multi:softprob")
        if pilot.seed not in left.seeds or pilot.seed not in right.seeds:
            raise ValueError("pilot seed must be present in both campaigns")
        policies = set(left.policies)
        if not {"cara", "upf"} <= policies or policies - (RULES.keys() | _DETECTOR_SPECS.keys()):
            raise ValueError("the pair must define CARA and UPF and use supported policies")
        resolved.append((pair, left, right))
    names = [config.dataset.name for _, config, _ in resolved]
    if len(set(names)) != len(names):
        raise ValueError("each INSECTS stream must appear in only one paired case")
    return pilot, resolved


def run_pilot(path: Path, output_dir: Path | None = None, *, dry_run: bool = False):
    pilot, cases = load_pilot(path)
    if dry_run:
        plan = []
        for pair, config, _ in cases:
            dataset = config.dataset.name
            rows = SPECS[dataset]["expected_rows"]
            blocks = ceil(rows / pilot.decision_batch_size)
            plan.append(
                {
                    "dataset": dataset,
                    "campaigns": [str(name) for name in pair.campaigns],
                    "model": {**config.model.model_dump(mode="json"), "seed": pilot.seed},
                    "policies": config.policies,
                    "expected_events": rows,
                    "expected_blocks": blocks,
                    "offline_blocks": config.dataset.offline_batches,
                    "expected_online_blocks": blocks - config.dataset.offline_batches,
                }
            )
        return {"config": pilot.model_dump(mode="json"), "cases": plan}
    directory = output_dir or Path("state") / pilot.name
    directory.mkdir(parents=True, exist_ok=False)
    return {
        "output_dir": str(directory),
        "cases": [
            run_case(pilot, pair, config, other, directory / config.dataset.name)
            for pair, config, other in cases
        ],
    }


def _quality(y, probabilities, classes, *, ranking=False):
    predicted = probabilities.argmax(axis=1)
    counts = np.bincount(len(classes) * y + predicted, minlength=len(classes) ** 2)
    counts = counts.reshape((len(classes), len(classes)))
    p_true = probabilities[np.arange(len(y)), y]
    scores = {
        "accuracy": float(np.mean(predicted == y)),
        "error": float(np.mean(predicted != y)),
        "log_loss": float(-np.log(p_true.clip(1e-15, 1.0)).mean()),
        "brier": float(np.mean((probabilities**2).sum(axis=1) - 2 * p_true + 1)),
        "confusion_counts": counts,
        **label_classification_scores(y, predicted, classes),
    }
    if ranking:
        support = counts.sum(axis=1)
        eligible = np.flatnonzero((support > 0) & (support < len(y)))
        scores["roc_auc_ovr_macro"] = _mean(
            [roc_auc_score(y == col, probabilities[:, col]) for col in eligible]
        )
        scores["average_precision_ovr_macro"] = _mean(
            [average_precision_score(y == col, probabilities[:, col]) for col in eligible]
        )
    return scores


def _mean(values):
    valid = [value for value in values if np.isfinite(value)]
    return float(np.mean(valid)) if valid else float("nan")


class OrderedLearner:
    def __init__(self, config, pilot, x, y, available, classes):
        self.config, self.pilot = config, pilot
        self.x, self.y, self.available, self.classes = x, y, available, classes
        self.training_records = []
        self.round_metrics = []

    def fit(self, index, x, y, cutoff):
        end = int(cutoff[0])
        rows = np.flatnonzero(self.available[: end + 1] <= end)[-self.pilot.replay_window :]
        if len(rows) < 2:
            raise ValueError("the decision block released fewer than two labeled examples")
        train_size = max(1, min(len(rows) - 1, round(len(rows) * self.config.dataset.split_ratio)))
        train, validation = rows[:train_size], rows[train_size:]
        adapter = XGBoostAdapter(
            {**self.config.model.params, "num_class": len(self.classes)}, seed=self.pilot.seed
        )
        started = perf_counter()
        adapter.fit(self.x[train], self.y[train])
        fit_seconds = perf_counter() - started
        for split, split_rows in (("train", train), ("validation", validation)):
            for step, probabilities in adapter.round_probabilities(self.x[split_rows]):
                scores = _quality(self.y[split_rows], probabilities, self.classes)
                scores.pop("confusion_counts")
                self.round_metrics.append({"candidate_batch": index, "round": step, "split": split, **scores})
        self.training_records.append(
            {
                "candidate_batch": index,
                "decision_cutoff": end,
                "train_samples": train_size,
                "validation_samples": len(validation),
                "earliest_train_seq": int(train[0]),
                "latest_train_seq": int(train[-1]),
                "latest_validation_seq": int(validation[-1]),
                "latest_label_release": int(self.available[rows].max()),
                "fit_seconds": fit_seconds,
            }
        )
        return adapter

    def losses(self, state, x, y):
        return state.predict(x) != y


def _detected_schedule(matrix, policy, window, seed):
    name, params = detector_settings(policy, window, seed)
    detector = make_detector(name, backend="skmultiflow", **params)
    pending = []
    deployed, retrains = matrix.initial, []
    for batch in range(matrix.offline, matrix.batches - 1):
        pending.extend(zip(matrix.label_available_at[batch], matrix.row_loss[deployed, batch], strict=True))
        cutoff = matrix.decision_cutoffs[batch]
        alarm = False
        future = []
        for available, error in pending:
            if available <= cutoff:
                alarm = bool(detector.update(int(error))) or alarm
            elif available <= matrix.decision_cutoffs[-1]:
                future.append((available, error))
        pending = future
        if alarm:
            retrains.append(batch)
            deployed = batch
            detector = make_detector(name, backend="skmultiflow", **params)
    return retrains


def _deployed_schedule(matrix, retrains):
    deployed = matrix.initial
    decisions = set(retrains)
    for batch in range(matrix.offline, matrix.batches):
        yield deployed
        if batch in decisions:
            deployed = batch


def _policies(config, pilot, matrix):
    return {
        name: _detected_schedule(matrix, name, pilot.metric_window, pilot.seed)
        for name in config.policies
        if name in _DETECTOR_SPECS
    }


def _schedule(policy, alpha, config, pilot, matrix, detectors):
    if policy in detectors:
        train = detectors[policy]
        return train, list(_deployed_schedule(matrix, train))
    rule = (
        UPF(config.upf_delta, config.upf_mc_samples, pilot.seed, pilot.forecast_batches)
        if policy == "upf"
        else RULES[policy]()
    )
    result = simulate(rule, matrix, alpha)
    return result.retrains, result.deployed


def _boundaries(dataset, count):
    drift_points = SPECS[dataset]["changepoints"]
    return [0, *(index for index in drift_points if index < count), count]


def _reference_accuracy(models, blocks, offline, x, y, reserved):
    accuracy = np.full((len(models), len(blocks)), np.nan)
    for batch, (start, stop) in enumerate(blocks[offline:], start=offline):
        sample = reserved[start:stop]
        if sample.any():
            inputs, labels = x[start:stop][sample], y[start:stop][sample]
            for index, model in enumerate(models):
                accuracy[index, batch] = np.mean(model.predict(inputs) == labels)
    return accuracy


def _retention(models, model_ids, probes, cutoffs, x, y, classes):
    best = {}
    for model_idx in model_ids:
        for ref, refs in enumerate(probes):
            if not len(refs) or refs[-1] > cutoffs[model_idx]:
                continue
            scores = _quality(y[refs], models[model_idx].predict_proba(x[refs]), classes)
            scores.pop("confusion_counts")
            for metric in ("accuracy", "f1_macro"):
                prior = best.get((ref, metric), scores[metric])
                scores[f"forgetting_{metric}"] = max(0.0, prior - scores[metric])
                best[(ref, metric)] = max(prior, scores[metric])
            yield {"candidate_batch": model_idx, "reference_regime": ref, "support": len(refs), **scores}


def _export(directory, outputs):
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        pd.DataFrame(rows).to_csv(directory / f"{name}.csv", index=False)


def run_case(pilot, pair, config, other, directory):
    path = resolve_dataset_path(config.dataset.name, source_path=config.dataset.source_path)
    x, y = _load_generic_raw(path, config.dataset.name)
    classes = np.unique(y)
    if not np.array_equal(classes, np.arange(6)) or x.shape[1] != SPECS[config.dataset.name]["features"]:
        raise ValueError("expected original multiclass INSECTS input with six classes and 33 features")
    event_index = np.arange(len(y))
    reserved = event_index % pilot.probe_stride == 0
    available = np.where(reserved, len(y) + pilot.label_delay, event_index + pilot.label_delay)
    stops = np.minimum(
        np.arange(pilot.decision_batch_size, len(y) + pilot.decision_batch_size, pilot.decision_batch_size),
        len(y),
    )
    cuts = stops - 1
    starts = np.r_[0, stops[:-1]]
    if not 2 <= config.dataset.offline_batches <= len(stops) - 2:
        raise ValueError("the pilot needs at least two offline and two online blocks")
    blocks = list(zip(starts, stops, strict=True))
    learner = OrderedLearner(config, pilot, x, y, available, classes)
    matrix, models = build_matrix(
        ((x[start:stop], y[start:stop], np.array([stop - 1])) for start, stop in blocks),
        learner,
        offline=config.dataset.offline_batches,
        seed=pilot.seed,
        loss_dtype=np.bool_,
        label_available_at=[available[start:stop] for start, stop in blocks],
        decision_cutoffs=cuts,
    )
    if config.staleness_mode == "absolute":
        matrix = _to_absolute_staleness_matrix(matrix, gamma=config.kernel_gamma)
    elif config.kernel_gamma is not None:
        matrix._gamma = config.kernel_gamma
    if config.alpha_grid:
        alpha_grid = config.alpha_grid
    else:
        alpha_grid = np.linspace(0, _dynamic_alpha_max([(pilot.seed, matrix, {})]), 10).tolist()
    regimes = config.regimes or {
        "low": round(alpha_grid[-1] * 0.1, 6),
        "high": round(alpha_grid[-1] * 0.9, 6),
    }
    boundaries = _boundaries(config.dataset.name, len(y))
    probes = [
        event_index[start:stop][reserved[start:stop]][: pilot.probe_samples]
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]
    reference_accuracy = _reference_accuracy(models, blocks, matrix.offline, x, y, reserved)
    detectors = _policies(config, pilot, matrix)
    windows, confusions, retention, events, summaries, grid_rows = [], [], [], [], [], []
    first_online = starts[matrix.offline]
    scores_cache = {}

    def scores_for(model_idx, left, right):
        key = (model_idx, left, right)
        if key not in scores_cache:
            scores_cache[key] = _quality(
                y[left:right], models[model_idx].predict_proba(x[left:right]), classes, ranking=True
            )
        return scores_cache[key]

    price_sets = {"price_grid": alpha_grid, **{name: [value] for name, value in regimes.items()}}
    for policy in config.policies:
        for regime, prices in price_sets.items():
            regime_rows = []
            for alpha in prices:
                coordinates = {
                    "policy": policy,
                    "regime": regime,
                    "alpha": alpha,
                    "retrospective": policy in {"oracle", "oracle_staleness"},
                }
                retrains, deployed = _schedule(policy, alpha, config, pilot, matrix, detectors)
                # Old model scores the whole block, including rows whose labels arrive later.
                block_scores = [
                    scores_for(idx, left, right)
                    for (left, right), idx in zip(blocks[matrix.offline :], deployed, strict=True)
                ]
                metrics = {
                    name: _mean([row[name] for row in block_scores])
                    for name in block_scores[0]
                    if name != "confusion_counts"
                }
                metrics.update(
                    continual_forgetting_metrics(
                        reference_accuracy, deployed, matrix.offline, initial_model=matrix.initial
                    )
                )
                metrics.update(
                    retrains=len(retrains),
                    retrain_fit_seconds=sum(
                        learner.training_records[index]["fit_seconds"] for index in retrains
                    ),
                    cost=float(sum(scores["error"] for scores in block_scores) + alpha * len(retrains)),
                    strategy_cost=float(
                        sum(
                            matrix.staleness(batch, idx)
                            for batch, idx in enumerate(deployed, start=matrix.offline)
                        )
                        + alpha * len(retrains)
                    ),
                )
                regime_rows.append({**coordinates, **metrics})
                if regime == "price_grid":
                    continue
                stale = [
                    matrix.staleness(batch, idx, cutoff=int(cuts[batch]))
                    for batch, idx in enumerate(deployed, start=matrix.offline)
                ]
                for batch, (left, right), idx, sloss in zip(
                    range(matrix.offline, matrix.batches),
                    blocks[matrix.offline :],
                    deployed,
                    stale,
                    strict=True,
                ):
                    for start in range(left, right, pilot.metric_window):
                        end = min(start + pilot.metric_window, right)
                        quality = scores_for(idx, start, end)
                        windows.append(
                            {
                                **coordinates,
                                "batch": batch,
                                "model_batch": idx,
                                "start_seq": start,
                                "end_seq_exclusive": end,
                                "support": end - start,
                                "batch_staleness_at_decision": sloss,
                                "retrain_after_block": batch in retrains and end == right,
                                **{k: v for k, v in quality.items() if k != "confusion_counts"},
                            }
                        )
                        counts = quality["confusion_counts"]
                        for truth, prediction in np.ndindex(counts.shape):
                            count = int(counts[truth, prediction])
                            row_total, col_total = counts[truth].sum(), counts[:, prediction].sum()
                            confusions.append(
                                {
                                    **coordinates,
                                    "start_seq": start,
                                    "end_seq_exclusive": end,
                                    "actual": truth,
                                    "predicted": prediction,
                                    "count": count,
                                    "actual_support": int(row_total),
                                    "predicted_support": int(col_total),
                                    "pct_of_actual": 100 * count / row_total if row_total else None,
                                    "pct_of_prediction": 100 * count / col_total if col_total else None,
                                }
                            )
                for val in _retention(models, [matrix.initial, *retrains], probes, cuts, x, y, classes):
                    retention.append({**coordinates, **val})
                for index in retrains:
                    events.append(
                        {
                            **coordinates,
                            **learner.training_records[index],
                            "first_served_seq": int(stops[index]),
                        }
                    )
            if regime == "price_grid":
                grid_rows.extend(regime_rows)
                summaries.append(
                    {
                        "policy": policy,
                        "regime": regime,
                        "retrospective": policy in {"oracle", "oracle_staleness"},
                        "combined_cost_auc": trapezoid_auc([row["cost"] for row in regime_rows], alpha_grid),
                    }
                )
            else:
                summaries.extend(regime_rows)

    _export(
        directory,
        {
            "candidate_round_metrics": learner.round_metrics,
            "candidate_training": learner.training_records,
            "window_metrics": windows,
            "confusion_matrices": confusions,
            "retention": retention,
            "retrain_events": events,
            "summary": summaries,
            "price_grid": grid_rows,
        },
    )
    with path.open("rb") as source:
        source_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    metadata = {
        "dataset": config.dataset.name,
        "source": str(path),
        "source_sha256": source_sha256,
        "campaign_files": [str(name) for name in pair.campaigns],
        "campaign_names": [config.name, other.name],
        "model": {**config.model.model_dump(mode="json"), "seed": pilot.seed},
        "staleness_mode": config.staleness_mode,
        "upf_delta": config.upf_delta,
        "upf_mc_samples": config.upf_mc_samples,
        "policies": config.policies,
        "seed": pilot.seed,
        "events": len(y),
        "classes": classes.tolist(),
        "blocks": len(blocks),
        "offline_blocks": matrix.offline,
        "first_online_seq": int(first_online),
        "drift_boundaries": boundaries[1:-1],
        "alpha_grid": alpha_grid,
        "regimes": regimes,
        "replay": pilot.model_dump(mode="json"),
    }
    spec = SPECS[config.dataset.name]
    if source_sha256 == spec["expected_sha256"]:
        metadata["source_labels_by_class_id"] = sorted(map(int, spec["original_class_distribution"]))
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata
