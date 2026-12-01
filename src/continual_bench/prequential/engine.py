"""One ordered evaluator for local and AWS workers."""

from __future__ import annotations

import pickle
import resource
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Protocol

import numpy as np

from continual_bench.detectors import DETECTORS

from .learners import fit
from .metrics import quality
from .plan import REFERENCES, boundaries, digest
from .sources import Source
from .spool import FactualSpool


def make_detector(name, **settings):
    return DETECTORS.get(name).build(**settings)


class Checkpoint(Protocol):
    def load(self) -> bytes | None: ...
    def save(self, body: bytes) -> None: ...


class DiskCheckpoint(Protocol):
    directory: Path

    def load(self) -> tuple | None: ...
    def save(self, fingerprint: tuple, state: dict) -> None: ...


@dataclass
class RunResult:
    tables: dict
    snapshots: dict[int, bytes | Path]


def _load_snapshot(snapshot):
    if isinstance(snapshot, Path):
        with snapshot.open("rb") as stream:
            return pickle.load(stream)
    return pickle.loads(snapshot)


def initial_rows(protocol):
    """Prefix labels known strictly before the first prediction."""
    return np.arange(protocol["initial_size"] - protocol["label_delay"], dtype=np.int64)


def eligible_rows(protocol, batches, batch, *, history=False, include_initial=False, window=1):
    """Training subpartitions released at this decision boundary."""
    delay = protocol["label_delay"]
    cutoff = batches[batch][1] - 1 - delay
    first = 0 if history else max(0, batch + 1 - window)
    pieces = []
    if include_initial:
        pieces.append(np.arange(min(protocol["initial_size"], cutoff + 1), dtype=np.int64))
    for start, end in batches[first : batch + 1]:
        if start > cutoff:
            break
        fraction = protocol["train_fraction"]
        train_stop = start + max(1, int((end - start) * fraction))
        pieces.append(np.arange(start, min(train_stop, cutoff + 1), dtype=np.int64))
    return np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64)


def score_rows(source, protocol, start, stop):
    """Every example in the factual coorte is scored before its label is learned."""
    return np.arange(start, stop, dtype=np.int64)


def _read_checkpoint(checkpoint, fingerprint):
    if checkpoint is None or (body := checkpoint.load()) is None:
        return None
    key, state = pickle.loads(body)
    if key != fingerprint:
        raise ValueError("checkpoint does not match this source, plan and run unit")
    return state


def _write_checkpoint(checkpoint, fingerprint, state):
    if checkpoint is not None:
        checkpoint.save(pickle.dumps((fingerprint, state), protocol=5))


class _Run:
    def __init__(self, plan, unit, source, prepared=None, directory=None):
        self.config = plan["config"]
        self.protocol = self.config["protocol"]
        self.unit = unit
        self.source = source
        self.classes = len(self.config["dataset"]["classes"])
        self.threads = self.config["resources"]["vcpus"]
        self.inference_rows = self.config["resources"]["inference_rows"]
        self.batches = boundaries(self.protocol)
        self.delay = self.protocol["label_delay"]
        self.end = self.protocol["evaluation_end"]
        self.initial = self.protocol["initial_size"]
        self.settings = self.config["policy_settings"]
        self.policy = unit["policy"]
        self.spec = next(model for model in self.config["models"] if model["name"] == unit["model"])
        self.prepared = prepared
        self.directory = directory
        self.input_digest = digest(source.metadata)

    def train(self, rows, prior=None):
        return fit(
            self.spec,
            self.unit["seed"],
            self.classes,
            self.threads,
            self.source.x[rows],
            self.source.y[rows],
            previous=prior,
        )

    def predict(self, learner, start, end):
        pieces = [
            learner.predict(self.source.x[i : min(i + self.inference_rows, end)])
            for i in range(start, end, self.inference_rows)
        ]
        return np.concatenate(pieces) if pieces else np.empty((0, self.classes))

    def initialize(self):
        tick = perf_counter()
        prefix = initial_rows(self.protocol)
        active = self.train(prefix)
        detectors = {
            name: make_detector(name, **settings) for name, settings in self.config["detectors"].items()
        }
        tables = {
            name: []
            for name in (
                "batches",
                "versions",
                "factual",
                "metrics",
                "per_class",
                "confusions",
                "replay",
                "alarms",
                "decisions",
                "resources",
                "costs",
                "retention",
                "continual",
            )
        }
        if self.protocol.get("replay_probabilities", False):
            tables["replay_probabilities"] = []
        state = {
            "learner": active,
            "active": 0,
            "detectors": detectors,
            "queue": deque(),
            "tables": tables,
            "snapshots": {},
            "next_batch": 0,
            "next_replay": 0,
            "full_fits": 0,
            "fine_tunes": 0,
            "online_updates": 0,
            "detector_resets": 0,
            "last_training": int(prefix[-1]),
            "reference_models": {-1: 0},
            "reference_active": -1,
            "reference": None,
            "reference_inputs": None,
            "durations": {
                "initial_fit_seconds": perf_counter() - tick,
                "factual_inference_seconds": 0.0,
                "candidate_fit_seconds": 0.0,
                "online_update_seconds": 0.0,
                "replay_seconds": 0.0,
                "policy_seconds": 0.0,
            },
        }
        self.snapshot(
            state,
            active,
            emitted_at=self.initial - 1,
            effective=self.initial,
            last_training=state["last_training"],
            kind="initial",
        )
        if self.policy in REFERENCES:
            self._initialize_reference(state)
        return state

    def _initialize_reference(self, state):
        from .references import CausalInputs, ReferencePolicy

        tick = perf_counter()
        settings = self.config.get("references", {})
        variant = dict(settings.get(self.policy, {}))
        calibration, schedule = None, ()
        if self.policy == "oracle":
            if self.prepared is None:
                raise ValueError("oracle requires a retrospective candidate matrix")
            schedule, _ = self.prepared.schedule(self.unit["alpha"])
        else:
            inputs = CausalInputs(
                self.source,
                self.protocol,
                self.batches,
                seed=self.unit["seed"],
                inference_rows=self.inference_rows,
                **{
                    key: settings[key]
                    for key in (
                        "history_batches",
                        "calibration_batches",
                        "kernel_gamma",
                        "n_points",
                        "n_queries",
                    )
                    if key in settings
                },
            )
            state["reference_inputs"] = inputs
            if self.policy == "upf":
                inputs.calibration(self.train, include_errors=True, include_staleness=False)
            else:
                for key in ("staleness", "kappa_scale"):
                    if key in settings:
                        variant.setdefault(key, settings[key])
                fixed = {"cara": "tau", "cara_cumulative": "tau_cum", "cara_periodic": "period"}
                if fixed[self.policy] not in variant:
                    calibration = inputs.calibration(
                        self.train,
                        absolute=variant.get("staleness", "absolute") == "absolute",
                    )
        state["reference"] = ReferencePolicy(
            self.policy,
            alpha=self.unit["alpha"],
            seed=self.unit["seed"],
            batches=len(self.batches),
            settings=variant,
            schedule=schedule,
            calibration=calibration,
        )
        state["durations"]["reference_calibration_seconds"] = perf_counter() - tick

    def snapshot(self, state, learner, *, emitted_at, effective, last_training, kind):
        version = len(state["snapshots"])
        if self.directory is None:
            state["snapshots"][version] = pickle.dumps(learner, protocol=5)
        else:
            path = self.directory / "snapshots" / f"{version:08d}.pickle"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as stream:
                pickle.dump(learner, stream, protocol=5)
            state["snapshots"][version] = path
        state["tables"]["versions"].append(
            {
                "version": version,
                "emitted_at": emitted_at,
                "first_active": effective,
                "last_training": last_training,
                "kind": kind,
                "update_count": state["online_updates"],
                "learner_seed": None
                if learner.name in {"hoeffding", "naive_bayes", "no_change", "majority"}
                else learner.seed,
                "learner_params": learner.params,
            }
        )
        return version

    def release(self, state, clock, decision_batch, *, update):
        # Sequence and release clocks can coincide. Caller predicts first and releases second.
        queue, tables = state["queue"], state["tables"]
        while queue and queue[0][0] <= clock:
            released_at, index, record, eligible = queue.popleft()
            if record is not None:
                label = int(self.source.y[index])
                record["label"] = label
                record["released_at"] = released_at
                error = int(record["prediction"] != label)
                for detector, monitor in state["detectors"].items():
                    alarm = monitor.update(error)
                    warning = bool(getattr(monitor.inner, "warning_detected", False))
                    if not alarm and not warning:
                        continue
                    trigger = alarm and self.policy.startswith(f"{detector}_")
                    tables["alarms"].append(
                        {
                            "alarm": str(len(tables["alarms"])),
                            "detector": detector,
                            "role": "trigger" if trigger else "monitor",
                            "kind": "drift" if alarm else "warning",
                            "batch": record["batch"],
                            "decision_batch": decision_batch,
                            "sequence": index,
                            "event_id": record["event_id"],
                            "released_at": released_at,
                            "served_version": record["version"],
                            "served_update_count": record["update_count"],
                            "detector_params": self.config["detectors"][detector],
                            "error": error,
                        }
                    )
            if update and eligible and self.policy == "online":
                tick = perf_counter()
                state["learner"].learn(self.source.x[index], int(self.source.y[index]))
                state["durations"]["online_update_seconds"] += perf_counter() - tick
                state["online_updates"] += 1
                state["last_training"] = index

    def _reference_decision(self, state, batch, candidate):
        models, active = state["reference_models"], state["reference_active"]
        models[batch] = candidate
        reference = state["reference"]
        view = None
        inputs = state["reference_inputs"]
        if inputs is not None:
            inputs.source = self.source
            absolute = getattr(reference, "cara_staleness", None) != "relative"
            train_rows = {}
            if not absolute:
                train_rows[active] = (
                    initial_rows(self.protocol)
                    if active == -1
                    else eligible_rows(self.protocol, self.batches, active)
                )
            view = inputs.view(
                batch,
                models,
                active,
                train_rows,
                policy=self.policy,
                absolute=absolute,
                load_model=lambda version: _load_snapshot(state["snapshots"][version]),
            )
        return reference.decide(batch, active, view)

    def decide(self, state, batch, cutoff, alarm_start):
        tables = state["tables"]
        target = next((name for name in ("adwin", "ddm") if self.policy.startswith(f"{name}_")), None)
        alarms = tables["alarms"][alarm_start:]
        reason, action, promoted, effective = "frozen", "keep", None, None
        has_future = batch + 1 < len(self.batches)
        if self.policy == "online":
            state["active"] = self.snapshot(
                state,
                state["learner"],
                emitted_at=cutoff,
                effective=cutoff + 1 if has_future else None,
                last_training=state["last_training"],
                kind="online_snapshot",
            )
            action, reason = "keep", "online_updates_at_label_release"
        elif self.policy in REFERENCES:
            rows = eligible_rows(self.protocol, self.batches, batch)
            candidate = None
            if rows.size:
                tick = perf_counter()
                learner = self.train(rows)
                state["durations"]["candidate_fit_seconds"] += perf_counter() - tick
                candidate = self.snapshot(
                    state,
                    learner,
                    emitted_at=cutoff,
                    effective=None,
                    last_training=int(rows[-1]),
                    kind="reference_candidate",
                )
            tick = perf_counter()
            if has_future and candidate is not None and self._reference_decision(state, batch, candidate):
                action, reason, promoted = "refit", "reference_decision", candidate
                state["learner"] = learner
                state["last_training"] = int(rows[-1])
                state["reference_active"] = batch
                tables["versions"][promoted]["first_active"] = cutoff + 1
            elif not has_future:
                reason = "no_future_batch"
                state["reference"].last_decision = {}
            elif candidate is None:
                reason = "no_released_training_labels"
                state["reference"].last_decision = {}
            else:
                reason = state["reference"].last_decision.get("reason", "reference_keep")
            state["durations"]["policy_seconds"] += perf_counter() - tick
        elif self.policy != "frozen":
            first = self.settings["first_batch"]
            if not has_future:
                reason = "no_future_batch"
            elif batch < first:
                reason = "before_first_eligible_boundary"
            elif target and not any(alarm["role"] == "trigger" for alarm in alarms):
                reason = "no_trigger_alarm"
            elif not target and (batch - first) % self.settings["period"]:
                reason = "outside_period"
            else:
                history = self.policy.endswith("_history") or self.policy.endswith("_refit")
                rows = eligible_rows(
                    self.protocol,
                    self.batches,
                    batch,
                    history=history,
                    include_initial=history,
                    window=self.settings["window_batches"],
                )
                reason = "no_released_training_labels"
                if rows.size:
                    action = "fine_tune" if "finetune" in self.policy else "refit"
                    reason = f"{target}_alarm" if target else "periodic_boundary"
                    tick = perf_counter()
                    prior = state["learner"] if action == "fine_tune" else None
                    if prior is None:
                        state["learner"] = None
                    state["learner"] = self.train(rows, prior)
                    state["durations"]["candidate_fit_seconds"] += perf_counter() - tick
                    state["last_training"] = int(rows[-1])
                    promoted = self.snapshot(
                        state,
                        state["learner"],
                        emitted_at=cutoff,
                        effective=cutoff + 1,
                        last_training=state["last_training"],
                        kind=action,
                    )
        if promoted is not None:
            effective = cutoff + 1
            state["active"] = promoted
            state["full_fits"] += int(action == "refit")
            state["fine_tunes"] += int(action == "fine_tune")
            if self.protocol["reset_on_promotion"]:
                for detector in state["detectors"].values():
                    detector.reset()
                    state["detector_resets"] += 1
        decision = {
            "batch": batch,
            "cutoff": cutoff,
            "action": action,
            "reason": reason,
            "promoted_version": promoted,
            "effective_from": effective,
            "retrospective": self.policy == "oracle",
        }
        if state["reference"] is not None:
            reference = state["reference"]
            inputs = state["reference_inputs"]
            params = reference.parameters()
            if inputs is not None:
                params.update(
                    kernel_gamma=inputs.gamma,
                    n_points=inputs.n_points,
                    n_queries=inputs.n_queries,
                    history_batches=inputs.history_batches,
                    calibration_geometry=getattr(inputs, "calibration_geometry", None),
                )
            decision["reference_parameters"] = params
            decision["reference_evidence"] = reference.last_decision.copy()
        tables["decisions"].append(decision)
        for alarm in alarms:
            alarm.update({key: value for key, value in decision.items() if key != "batch"})
            alarm["action_at_release"] = (
                "online_update"
                if self.policy == "online" and self._eligible_index(alarm["sequence"])
                else None
            )
            alarm["caused_action"] = bool(alarm["role"] == "trigger" and promoted is not None)

    def _eligible_index(self, index):
        if index < self.initial:
            return True
        batch = (index - self.initial) // self.protocol["batch_size"]
        start, end = self.batches[batch]
        return index < start + max(1, int((end - start) * self.protocol["train_fraction"]))

    def factual_batch(self, state, batch):
        start, end = self.batches[batch]
        tables = state["tables"]
        alarm_start = len(tables["alarms"])
        tables["batches"].append({"batch": batch, "start": start, "end": end, "support": end - start})
        if batch == 0 and self.policy == "online":
            for index in range(len(initial_rows(self.protocol)), self.initial):
                state["queue"].append((index + self.delay, index, None, True))
        vectorized = self.policy != "online" and self.protocol["decision_clock"] == "batch"
        if vectorized:
            tick = perf_counter()
            probabilities = self.predict(state["learner"], start, end)
            state["durations"]["factual_inference_seconds"] += perf_counter() - tick
        for sequence in range(start, end):
            if vectorized:
                probability = probabilities[sequence - start]
            else:
                tick = perf_counter()
                probability = self.predict(state["learner"], sequence, sequence + 1)[0]
                state["durations"]["factual_inference_seconds"] += perf_counter() - tick
            row = {
                "sequence": sequence,
                "event_id": str(self.source.ids[sequence]),
                "batch": batch,
                "version": state["active"],
                "update_count": state["online_updates"],
                "probabilities": probability.tolist(),
                "prediction": int(probability.argmax()),
            }
            tables["factual"].append(row)
            state["queue"].append((sequence + self.delay, sequence, row, self._eligible_index(sequence)))
            self.release(state, sequence, batch, update=True)
        self.decide(state, batch, end - 1, alarm_start)
        state["next_batch"] = batch + 1

    def finish_label_clock(self, state):
        if not state["queue"]:
            return
        alarms = state["tables"]["alarms"]
        start = len(alarms)
        self.release(state, self.end - 1 + self.delay, None, update=False)
        for alarm in alarms[start:]:
            alarm.update(
                action="keep",
                reason="evaluation_ended",
                promoted_version=None,
                cutoff=None,
                effective_from=None,
                action_at_release=None,
                caused_action=False,
                retrospective=self.policy == "oracle",
            )

    def add_quality(self, tables, table, labels, probabilities, **keys):
        metrics, per_class, confusions = quality(labels, probabilities, self.classes, **keys)
        tables[table].append(metrics)
        tables["per_class"].extend(per_class)
        tables["confusions"].extend(confusions)

    def replay_version(self, state, version):
        tick = perf_counter()
        tables = state["tables"]
        entry = tables["versions"][version]
        learner = _load_snapshot(state["snapshots"][version])
        for batch, (start, end) in enumerate(self.batches):
            if entry["emitted_at"] >= start:
                continue
            records = tables["factual"][start - self.initial : end - self.initial]
            if self.policy != "online" and records[0]["version"] == version:
                probabilities = np.asarray([record["probabilities"] for record in records])
            else:
                probabilities = self.predict(learner, start, end)
            self.add_quality(
                tables,
                "replay",
                self.source.y[start:end],
                probabilities,
                batch=batch,
                version=version,
                cohort="replay",
                age=start - entry["emitted_at"] - 1,
            )
            if "replay_probabilities" in tables:
                tables["replay_probabilities"].extend(
                    {
                        "sequence": index,
                        "event_id": str(self.source.ids[index]),
                        "batch": batch,
                        "version": version,
                        "label": int(self.source.y[index]),
                        "probabilities": row.tolist(),
                        "cohort": "replay",
                    }
                    for index, row in zip(range(start, end), probabilities, strict=True)
                )
        for cohort, (start, end) in sorted(self.protocol.get("retention_ranges", {}).items()):
            self.add_quality(
                tables,
                "retention",
                self.source.y[start:end],
                self.predict(learner, start, end),
                batch=None,
                version=version,
                cohort=cohort,
            )
        state["next_replay"] = version + 1
        state["durations"]["replay_seconds"] += perf_counter() - tick

    def supplemental_metrics(self, tables):
        def score(start, end, batch, cohort):
            records = tables["factual"][start - self.initial : end - self.initial]
            self.add_quality(
                tables,
                "metrics",
                [row["label"] for row in records],
                [row["probabilities"] for row in records],
                batch=batch,
                version=None,
                cohort=cohort,
                start=start,
                end=end,
            )

        window, stride = (self.protocol[key] for key in ("report_window", "report_stride"))
        if (window, stride) != (self.protocol["batch_size"],) * 2:
            for batch, end in enumerate(
                range(min(self.initial + window, self.end), self.end + stride, stride)
            ):
                stop = min(end, self.end)
                score(max(self.initial, stop - window), stop, batch, "report_window")
                if stop == self.end:
                    break
        if self.protocol.get("report_test_suffix"):
            for batch, (start, end) in enumerate(self.batches):
                suffix = start + max(1, int((end - start) * self.protocol["train_fraction"]))
                if suffix < end:
                    score(suffix, end, batch, "paper_test_suffix")

    def complete(self, state, alphas, started):
        from .cost import cost_curve

        metric_tick = perf_counter()
        tables = state["tables"]
        for batch, (start, end) in enumerate(self.batches):
            records = tables["factual"][start - self.initial : end - self.initial]
            self.add_quality(
                tables,
                "metrics",
                [row["label"] for row in records],
                [row["probabilities"] for row in records],
                batch=batch,
                version=None,
                cohort="factual",
            )
        batches = tables["metrics"].copy()
        self.add_quality(
            tables,
            "metrics",
            [row["label"] for row in tables["factual"]],
            [row["probabilities"] for row in tables["factual"]],
            batch=None,
            version=None,
            cohort="factual",
        )
        tables["metrics"][-1]["mean_batch_macro_f1"] = float(np.mean([row["macro_f1"] for row in batches]))
        priced = [(self.unit["alpha_scope"], [self.unit["alpha"]])]
        bound = alphas[-1] if alphas is not None else None
        reference = state["reference"]
        if self.policy not in REFERENCES:
            cost = self.config["cost"]
            priced = [("sweep", alphas), ("sensitivity", cost.get("sensitivity_alphas"))]
            if "operational_alpha" in cost:
                priced.append(("operational", [cost["operational_alpha"]]))
        for scope, points in priced:
            if not points:
                continue
            curve = cost_curve(
                [(row["support"], row["errors"]) for row in batches],
                state["full_fits"],
                points,
                fine_tunes=state["fine_tunes"],
                online_updates=state["online_updates"],
                fine_tune_weight=self.config["cost"].get("fine_tune_weight"),
            )
            cost_points = curve.pop("points")
            for point in cost_points:
                rows = [("primary", point["cost"]), ("event_weighted", point["event_weighted_cost"])]
                if point["weighted_fine_tune_cost"] is not None:
                    rows.append(("weighted_fine_tune", point["weighted_fine_tune_cost"]))
                tables["costs"].extend(
                    curve
                    | point
                    | {
                        "scenario": scenario,
                        "alpha_scope": scope,
                        "cost": value,
                        "within_sweep_domain": 0 <= point["alpha"] <= bound if bound is not None else None,
                        "degenerate_auc": scope == "sweep" and bound == 0,
                        "auc_scope": "trajectory"
                        if scope == "sweep" and (reference is None or bound == 0)
                        else None,
                        "cost_auc_raw": curve["cost_auc_raw"]
                        if scenario == "primary" and scope == "sweep" and (reference is None or bound == 0)
                        else None,
                    }
                    for scenario, value in rows
                )
        tables["continual"].extend(self._continual_metrics(state))
        self.supplemental_metrics(tables)
        state["durations"]["metrics_seconds"] = perf_counter() - metric_tick
        elapsed = perf_counter() - started
        resources = {
            "wall_seconds": (elapsed, "seconds"),
            "peak_rss": (
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * (1 if sys.platform == "darwin" else 1024),
                "bytes",
            ),
            **{name: (value, "seconds") for name, value in state["durations"].items()},
            "initial_fits": (1, "count"),
            "full_fits": (state["full_fits"], "count"),
            "fine_tunes": (state["fine_tunes"], "count"),
            "online_updates": (state["online_updates"], "count"),
            "detector_resets": (state["detector_resets"], "count"),
            "snapshots": (len(state["snapshots"]), "count"),
            "reference_candidate_fits": (
                sum(row["kind"] == "reference_candidate" for row in tables["versions"]),
                "count",
            ),
        }
        for name in state["detectors"]:
            resources[f"{name}_alarms"] = (
                sum(row["detector"] == name and row["kind"] == "drift" for row in tables["alarms"]),
                "count",
            )
        rate = self.config["resources"].get("estimated_usd_per_hour")
        if rate is not None:
            resources["estimated_compute"] = (elapsed * rate / 3600, "USD_estimate")
        tables["resources"].extend(
            {"metric": name, "value": value, "unit": units} for name, (value, units) in resources.items()
        )

    def _continual_metrics(self, state):
        from .continual import continual_rows

        probes = sorted(self.protocol.get("continual_task_probes", {}).items(), key=lambda item: item[1])
        if not probes:
            return continual_rows()
        started = perf_counter()
        tables = state["tables"]
        retention = {(row["version"], row["cohort"]): row["accuracy"] for row in tables["retention"]}
        snapshots = {
            row["emitted_at"]: row["version"]
            for row in tables["versions"]
            if row["kind"] == "online_snapshot"
        }
        versions = []
        active = 0
        for decision in tables["decisions"]:
            if decision["promoted_version"] is not None:
                active = decision["promoted_version"]
            versions.append(snapshots.get(decision["cutoff"], active))
        matrix = [[retention[versions[batch], cohort] for cohort, _ in probes] for _, batch in probes]
        ranges = self.protocol["retention_ranges"]
        initial = None
        if self.protocol.get("continual_initial_baseline") == "uniform_canonical_argmax":
            initial = [float(np.mean(self.source.y[slice(*ranges[cohort])] == 0)) for cohort, _ in probes]
        joint = None
        if self.protocol.get("continual_joint_baseline", False):
            joint = []
            for cohort, batch in probes:
                rows = eligible_rows(self.protocol, self.batches, batch, history=True, include_initial=True)
                start, stop = ranges[cohort]
                trained = self.train(rows)
                preds = self.predict(trained, start, stop).argmax(axis=1)
                joint.append(float(np.mean(preds == self.source.y[start:stop])))
        scored = continual_rows(matrix, cohort="reserved_task_probes", initial=initial, joint=joint)
        for row in scored:
            checkpoint = row["checkpoint"]
            cohort, batch = probes[checkpoint]
            row.update(
                task_probe=cohort,
                batch=batch,
                version=versions[batch],
                initial_baseline=initial[checkpoint] if initial is not None else None,
                joint_baseline=joint[checkpoint] if joint is not None else None,
            )
        state["durations"]["continual_metrics_seconds"] = perf_counter() - started
        return scored


def run_unit(
    plan,
    unit,
    source: Source,
    *,
    checkpoint: Checkpoint | None = None,
    disk_checkpoint: DiskCheckpoint | None = None,
    prepared=None,
) -> RunResult:
    """Evaluate one immutable unit, checkpointing only committed processing boundaries."""
    start = perf_counter()
    if unit not in plan["units"]:
        raise ValueError("run unit is not part of the immutable plan")
    if unit["policy"] in REFERENCES and unit["alpha"] is None:
        raise ValueError("resolve the retrospective cost axis before executing reference policies")
    if unit["policy"] == "oracle" and prepared is None:
        from .references import prepare_matrix

        prepared = prepare_matrix(plan, source, unit["model"], unit["seed"])
    if checkpoint is not None and disk_checkpoint is not None:
        raise ValueError("Specify only one checkpoint backend")
    directory = disk_checkpoint.directory if disk_checkpoint is not None else None
    run = _Run(plan, unit, source, prepared, directory)
    fingerprint = (plan["id"], unit["id"], run.input_digest)
    if disk_checkpoint is None:
        state = _read_checkpoint(checkpoint, fingerprint) or run.initialize()
    else:
        saved = disk_checkpoint.load()
        if saved is None:
            state = run.initialize()
        else:
            key, state = saved
            if key != fingerprint:
                raise ValueError("checkpoint does not match this source, plan and run unit")
            del saved
        factual = state["tables"]["factual"]
        if isinstance(factual, FactualSpool):
            factual.directory = directory / "factual"
        else:
            factual = state["tables"]["factual"] = FactualSpool(directory / "factual", factual)
            factual.flush()
        for version, snapshot in state["snapshots"].items():
            path = directory / "snapshots" / f"{version:08d}.pickle"
            if isinstance(snapshot, bytes):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(snapshot)
            state["snapshots"][version] = path
            del snapshot
        if state["learner"] is None and state["next_batch"] < len(run.batches):
            state["learner"] = _load_snapshot(state["snapshots"][state["active"]])

    def save_boundary():
        if disk_checkpoint is None:
            _write_checkpoint(checkpoint, fingerprint, state)
        else:
            factual.flush()
            # The active learner is already represented by its archived snapshot.
            disk_checkpoint.save(fingerprint, state | {"learner": None})

    for batch in range(state["next_batch"], len(run.batches)):
        run.factual_batch(state, batch)
        save_boundary()
    run.finish_label_clock(state)
    state["learner"] = None
    for version in range(state["next_replay"], len(state["snapshots"])):
        run.replay_version(state, version)
        save_boundary()
    run.complete(state, plan["cost_grid"]["alphas"], start)
    return RunResult(state["tables"], state["snapshots"])
