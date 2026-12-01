"""Immutable campaign expansion using a common prequential geometry."""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

import yaml

from continual_bench.application.cloud.contracts import BENCHMARK_MEMORY_MIB, BENCHMARK_VCPUS

SEEDS = (42, 43, 44)
ONLINE_MODELS = frozenset({"hoeffding", "naive_bayes", "leveraging_bagging", "arf", "no_change", "majority"})
MODELS = ONLINE_MODELS | {"rf", "random_forest", "xgboost"}
REFERENCES = frozenset({"upf", "cara", "cara_cumulative", "cara_periodic", "oracle"})
POLICIES = (
    "frozen",
    "periodic_refit_recent",
    "periodic_refit_history",
    "periodic_finetune_recent",
    "periodic_finetune_history",
    "adwin_finetune",
    "ddm_finetune",
    "adwin_refit",
    "ddm_refit",
    "online",
    "upf",
    "cara",
    "cara_cumulative",
    "cara_periodic",
    "oracle",
)
DETECTOR_DEFAULTS = {
    "adwin": {"delta": 0.002, "clock": 32, "max_buckets": 5, "min_window_length": 5, "grace_period": 10},
    "ddm": {"warm_start": 30, "warning_threshold": 2.0, "drift_threshold": 3.0},
}


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def load_campaign(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def boundaries(protocol: dict) -> list[tuple[int, int]]:
    initial, end, size = (protocol[key] for key in ("initial_size", "evaluation_end", "batch_size"))
    return [(start, min(start + size, end)) for start in range(initial, end, size)]


def incompatible(model: str, policy: str) -> str | None:
    if policy == "online" and model not in ONLINE_MODELS:
        return "model has no learn_one implementation"
    if "finetune" in policy and model != "xgboost":
        return "state continuation is implemented for XGBoost boosting rounds"
    if policy in REFERENCES and model not in {"rf", "random_forest", "xgboost"}:
        return "reference requires batch candidates with a fixed supervised estimator"
    return None


def build_plan(config: dict, *, release: dict | None = None) -> dict:
    config = deepcopy(config)
    dataset, protocol = config["dataset"], config["protocol"]
    dataset["revision"] = str(dataset["revision"])
    if not isinstance(config.setdefault("use_mlflow", False), bool):
        raise ValueError("use_mlflow must be boolean")
    if config["use_mlflow"] and not config.get("tracking_uri"):
        raise ValueError("optional MLflow mirror requires an explicit tracking_uri")
    if tuple(config.setdefault("seeds", list(SEEDS))) != SEEDS:
        raise ValueError("every campaign must use seeds 42, 43 and 44 in that order")
    if len(dataset["classes"]) < 2 or len(set(dataset["classes"])) != len(dataset["classes"]):
        raise ValueError("dataset classes must be a unique canonical vocabulary of at least two labels")
    protocol.setdefault("label_delay", 0)
    protocol.setdefault("train_fraction", 1.0)
    protocol.setdefault("evaluation_end", dataset["rows"])
    protocol.setdefault("decision_clock", "batch")
    protocol.setdefault("report_window", protocol["batch_size"])
    protocol.setdefault("report_stride", protocol["report_window"])
    if any(
        type(protocol[k]) is not int
        for k in (
            "initial_size",
            "evaluation_end",
            "batch_size",
            "label_delay",
            "report_window",
            "report_stride",
        )
    ):
        raise ValueError("row boundaries, delay and window must be integers")
    initial, end, size, delay = (
        protocol[k] for k in ("initial_size", "evaluation_end", "batch_size", "label_delay")
    )
    if (
        not 0 < initial < end <= dataset["rows"]
        or size < 1
        or delay < 0
        or min(protocol["report_window"], protocol["report_stride"]) < 1
    ):
        raise ValueError("invalid initial/evaluation bounds, batch size, reporting window or label delay")
    if initial <= delay:
        raise ValueError("initial prefix has no label released before evaluation")
    if not 0 < protocol["train_fraction"] <= 1:
        raise ValueError("train_fraction must be in (0, 1]")
    if protocol["decision_clock"] not in {"event", "batch"}:
        raise ValueError("decision_clock must be event or batch")
    occupied = end
    retention = protocol.get("retention_ranges", {})
    for start, stop in sorted(retention.values()):
        if not occupied <= start < stop <= dataset["rows"]:
            raise ValueError("retention coortes must be disjoint and after evaluation_end")
        occupied = stop
    probes = protocol.get("continual_task_probes", {})
    if not isinstance(probes, dict):
        raise ValueError("continual_task_probes must map reserved coortes to decision boundaries")
    task_batches = list(probes.values())
    batch_count = (end - initial + size - 1) // size
    if (
        probes.keys() - retention.keys()
        or any(type(batch) is not int or not 0 <= batch < batch_count for batch in task_batches)
        or len(set(task_batches)) != len(task_batches)
    ):
        raise ValueError("each continual task needs a separate reserved coorte and decision boundary")
    if protocol.get("continual_initial_baseline") not in (None, "uniform_canonical_argmax"):
        raise ValueError("unsupported continual initial baseline")
    if type(protocol.get("continual_joint_baseline", False)) is not bool:
        raise ValueError("continual_joint_baseline must be boolean")
    settings = config.setdefault("policy_settings", {})
    for key, default in (("period", 1), ("window_batches", 1), ("first_batch", 0)):
        value = settings.setdefault(key, default)
        if type(value) is not int or value < (0 if key == "first_batch" else 1):
            raise ValueError(f"invalid policy_settings.{key}")
    detectors = config.setdefault("detectors", {})
    if detectors.keys() - DETECTOR_DEFAULTS.keys():
        raise ValueError("the prequential monitor set is ADWIN and DDM")
    config["detectors"] = {
        detector: defaults | detectors.get(detector, {}) for detector, defaults in DETECTOR_DEFAULTS.items()
    }
    protocol.setdefault("reset_on_promotion", True)
    resources = config.setdefault("resources", {})
    if any(
        type(resources.setdefault(key, default)) is not int or resources[key] <= 0
        for key, default in (
            ("vcpus", BENCHMARK_VCPUS),
            ("memory_mib", BENCHMARK_MEMORY_MIB),
            ("inference_rows", 8192),
        )
    ):
        raise ValueError("resources must be positive integers")
    cost = config.setdefault("cost", {})
    mode = cost.setdefault("mode", "prospective")
    if mode not in {"prospective", "retrospective"}:
        raise ValueError("cost mode must be prospective or retrospective")
    if mode == "prospective":
        maximum = float(cost.setdefault("alpha_max", 1.0))
        if not math.isfinite(maximum) or maximum < 0:
            raise ValueError("alpha_max must be finite and nonnegative")
        alphas = [maximum * i / 9 for i in range(10)] if maximum else [0.0]
    else:
        alphas = cost.get("resolved_alphas")
        if alphas is not None and (
            len(alphas) not in {1, 10}
            or alphas[0] != 0
            or not all(math.isfinite(a) for a in alphas)
            or (len(alphas) == 1 and alphas != [0])
            or (
                len(alphas) == 10
                and (
                    alphas[-1] <= 0
                    or any(not math.isclose(alpha, alphas[-1] * i / 9) for i, alpha in enumerate(alphas))
                )
            )
        ):
            raise ValueError("resolved_alphas must be a 10-point linear zero-based grid or [0]")
    for key in ("operational_alpha", "fine_tune_weight"):
        if key in cost and (not math.isfinite(cost[key]) or cost[key] < 0):
            raise ValueError(f"invalid cost.{key}")
    sensitivities = cost.get("sensitivity_alphas", [])
    if sorted(set(sensitivities)) != sensitivities or any(
        not math.isfinite(alpha) or alpha < 0 for alpha in sensitivities
    ):
        raise ValueError("sensitivity prices must be unique, finite, nonnegative and sorted")
    supplemental_prices = [(alpha, "sensitivity") for alpha in sensitivities]
    if "operational_alpha" in cost:
        supplemental_prices.append((cost["operational_alpha"], "operational"))
    policies = config["policies"]
    if not policies or len(set(policies)) != len(policies) or set(policies) - set(POLICIES):
        raise ValueError("campaign must declare unique supported policies")
    models = [model["name"] for model in config["models"]]
    if not models or len(set(models)) != len(models) or set(models) - MODELS:
        raise ValueError("campaign must declare unique supported models")
    identity = {"schema": "prequential-plan/v1", "config": config, "release": release}
    plan_id = digest(identity)
    batches = boundaries(protocol)
    count = len(batches)
    units, skipped = [], []
    for model in models:
        for policy in policies:
            reason = incompatible(model, policy)
            if reason:
                skipped.append({"model": model, "policy": policy, "reason": reason})
                continue
            cases = [(None, "sweep")]
            if policy in REFERENCES:
                cases = [(alpha, "sweep") for alpha in alphas or [None]]
                cases += [
                    item for item in supplemental_prices if policy != "oracle" or item[1] == "sensitivity"
                ]
            for seed in SEEDS:
                for alpha, scope in cases:
                    unit = {
                        "dataset": dataset["name"],
                        "revision": dataset["revision"],
                        "protocol": protocol.get("name", "ordered-prequential-v1"),
                        "model": model,
                        "policy": policy,
                        "seed": seed,
                        "alpha": alpha,
                        "alpha_scope": scope,
                        "use_mlflow": config["use_mlflow"],
                    }
                    units.append({"id": digest({"plan": plan_id, "unit": unit})[:24], **unit})
    if not units:
        raise ValueError("all configured model/policy combinations are incompatible")
    reference_candidates = count * (count - 1) // 2
    return {
        **identity,
        "id": plan_id,
        "units": units,
        "skipped": skipped,
        "cost_grid": {
            "mode": mode,
            "alphas": alphas,
            "requires_preparation": alphas is None,
            "supplemental_prices": [{"alpha": price, "scope": scope} for price, scope in supplemental_prices],
        },
        "geometry": {
            "batches": count,
            "initial_size": initial,
            "evaluation_rows": end - initial,
            "last_batch_rows": batches[-1][1] - batches[-1][0],
            "snapshot_triangle_pairs": reference_candidates,
            "pairs_with_initial_and_boundary_snapshots": reference_candidates + count,
            "reference_scoring_row_upper_bound_per_trajectory": sum(
                (i + 2) * (stop - start) for i, (start, stop) in enumerate(batches)
            ),
            "factual_rows_per_trajectory": end - initial,
            "replay_cells_minimum_per_trajectory": count,
            "replay_cells_maximum_per_trajectory": reference_candidates + count,
            "confusion_rows_per_cell": len(dataset["classes"]) ** 2,
            "campaign_factual_rows": (end - initial) * len(units) if alphas is not None else None,
        },
    }
