import pickle
from collections import Counter

import numpy as np
import pytest

from continual_bench.prequential import engine
from continual_bench.prequential.cli import local_release
from continual_bench.prequential.learners import fit
from continual_bench.prequential.metrics import quality
from continual_bench.prequential.plan import boundaries, build_plan
from continual_bench.prequential.sources import Source


def configuration(*policies, clock="batch", delay=2, models=None):
    return {
        "name": "test",
        "dataset": {"name": "test", "revision": "1", "classes": [2, 3, 11], "rows": 29},
        "protocol": {
            "initial_size": 6,
            "batch_size": 4,
            "evaluation_end": 23,
            "label_delay": delay,
            "decision_clock": clock,
            "retention_ranges": {"reserved": [24, 29]},
        },
        "models": models or [{"name": "hoeffding", "params": {"grace_period": 4}}],
        "policies": list(policies),
        "resources": {"vcpus": 1, "memory_mib": 1024},
    }


def fixture():
    features = np.arange(29, dtype=np.float32)
    classes = (features.astype(int) // 7) % 3
    return Source(np.c_[features % 3, features % 5], classes, np.arange(29), {"fixture": 1})


def run(policy, *, source=None, clock="batch", delay=2, checkpoint=None, models=None):
    plan = build_plan(configuration(policy, clock=clock, delay=delay, models=models))
    return engine.run_unit(plan, plan["units"][0], source or fixture(), checkpoint=checkpoint)


class MemoryCheckpoint:
    body = None
    writes = 0

    def __init__(self, interrupt):
        self.interrupt = interrupt

    def load(self):
        return self.body

    def save(self, data):
        self.body = data
        self.writes += 1
        if self.writes == self.interrupt:
            raise InterruptedError("simulated worker eviction")


def scientific(result):
    return {key: rows for key, rows in result.tables.items() if key != "resources"}


@pytest.mark.parametrize("interrupt", [1, 5, 7])
def test_checkpoint_preserves_delayed_labels_and_replay(interrupt):
    uninterrupted = run("online")
    checkpoint = MemoryCheckpoint(interrupt)
    with pytest.raises(InterruptedError):
        run("online", checkpoint=checkpoint)
    resumed = run("online", checkpoint=checkpoint)
    assert scientific(uninterrupted) == scientific(resumed)
    assert uninterrupted.snapshots.keys() == resumed.snapshots.keys()
    for version in uninterrupted.snapshots:
        expected = pickle.loads(uninterrupted.snapshots[version]).predict(fixture().x)
        actual = pickle.loads(resumed.snapshots[version]).predict(fixture().x)
        np.testing.assert_array_equal(expected, actual)


def test_checkpoint_refuses_other_source():
    checkpoint = MemoryCheckpoint(1)
    with pytest.raises(InterruptedError):
        run("online", checkpoint=checkpoint)
    source = fixture()
    source.metadata["fixture"] = 2
    with pytest.raises(ValueError, match="does not match"):
        run("online", source=source, checkpoint=checkpoint)


@pytest.mark.parametrize("delay", [0, 2])
def test_prediction_precedes_label_and_future_mutations(delay):
    source = fixture()
    cutoff = 12
    mutated = Source(source.x.copy(), source.y.copy(), source.ids.copy(), source.metadata)
    mutated.x[cutoff + 1 :] += 13
    mutated.y[cutoff - delay :] = (mutated.y[cutoff - delay :] + 1) % 3
    before, after = (run("online", source=item, delay=delay).tables for item in (source, mutated))
    keys = ("sequence", "probabilities", "prediction", "version", "update_count")

    def signature(rows):
        return [tuple(row[key] for key in keys) for row in rows if row["sequence"] <= cutoff]

    assert signature(before["factual"]) == signature(after["factual"])
    assert before["decisions"][:1] == after["decisions"][:1]
    assert before["factual"][0]["update_count"] == 0
    for row in before["factual"]:
        assert row["released_at"] == row["sequence"] + delay
        assert len(row["probabilities"]) == 3
        assert sum(row["probabilities"]) == pytest.approx(1)


def test_base_geometry_replay_and_frozen_clock_parity():
    batch, event = (run("frozen", clock=clock) for clock in ("batch", "event"))
    assert scientific(batch) == scientific(event)
    assert batch.tables["batches"][-1]["support"] == 1
    assert len(batch.tables["replay"]) == 5
    assert [row["accuracy"] for row in batch.tables["replay"]] == [
        row["accuracy"] for row in batch.tables["metrics"] if row["batch"] is not None
    ]
    online = run("online")
    assert len(online.tables["versions"]) == 6
    assert online.tables["versions"][-1]["first_active"] is None
    assert len(online.tables["replay"]) == 5 * 6 // 2
    assert all(
        online.tables["versions"][row["version"]]["emitted_at"]
        < online.tables["batches"][row["batch"]]["start"]
        for row in online.tables["replay"]
    )
    assert len(online.tables["retention"]) == 6
    assert all(row["support"] == 5 for row in online.tables["retention"])


class EveryErrorDetector:
    def __init__(self):
        self.inner = self
        self.samples = 0
        self.warning_detected = False

    def update(self, error):
        self.samples += 1
        return True

    def reset(self):
        self.samples = 0


@pytest.mark.parametrize("trigger", ["adwin", "ddm"])
def test_two_detector_paths_and_alarm_action_lineage(monkeypatch, trigger):
    monkeypatch.setattr(engine, "make_detector", lambda *args, **kwargs: EveryErrorDetector())
    model = [{"name": "xgboost", "fit_rounds": 2, "continuation_rounds": 1}]
    monitored = run("frozen", delay=2).tables
    activated = run(f"{trigger}_finetune", delay=2, models=model).tables
    assert Counter(alarm["detector"] for alarm in monitored["alarms"]) == {"adwin": 17, "ddm": 17}
    assert {alarm["action"] for alarm in monitored["alarms"]} == {"keep"}
    for alarm in activated["alarms"]:
        assert alarm["role"] == ("trigger" if alarm["detector"] == trigger else "monitor")
        if alarm["promoted_version"] is not None:
            assert alarm["action"] == "fine_tune"
            assert alarm["effective_from"] == alarm["cutoff"] + 1
            assert alarm["caused_action"] == (alarm["role"] == "trigger")
        if alarm["released_at"] >= 23:
            assert alarm["reason"] == "evaluation_ended"
    assert activated["decisions"][-1]["promoted_version"] is None
    assert {row["metric"]: row["value"] for row in activated["resources"]}["detector_resets"] == 8


def test_eligibility_and_real_booster_continuation():
    config = configuration("frozen", delay=2)
    config["protocol"]["train_fraction"] = 0.75
    plan = build_plan(config)
    protocol = plan["config"]["protocol"]
    batches = boundaries(protocol)
    assert engine.eligible_rows(protocol, batches, 1).tolist() == [10, 11]
    assert engine.eligible_rows(protocol, batches, 1, history=True, include_initial=True).tolist() == [
        *range(9),
        10,
        11,
    ]
    source = fixture()
    spec = {"name": "xgboost", "fit_rounds": 3, "continuation_rounds": 2}
    initial = fit(spec, 42, 3, 1, source.x[:3], source.y[:3])
    continuation = fit(spec, 42, 3, 1, source.x[7:12], source.y[7:12], previous=initial)
    assert initial.model.num_boosted_rounds() == 3
    assert continuation.model.num_boosted_rounds() == 5
    assert continuation.predict(source.x[:3]).shape == (3, 3)


def test_fixed_width_metrics_and_support_zero():
    scores, classes, confusion = quality([0, 0, 2], [[1, 0, 0], [0.25, 0.25, 0.5], [0, 0, 1]], 3)
    assert scores["support"] == 3
    assert scores["accuracy"] == pytest.approx(2 / 3)
    assert scores["macro_f1"] == pytest.approx(4 / 9)
    assert scores["balanced_accuracy"] == pytest.approx(3 / 4)
    assert classes[1]["average_precision"] is None
    assert {row["normalized"] for row in confusion if row["label"] == 1} == {None}


def test_dry_plan_id_seeds_and_model_capabilities():
    config = configuration("frozen", "online", "periodic_finetune_recent")
    plan = build_plan(config)
    assert plan == build_plan(config)
    assert [unit["seed"] for unit in plan["units"]] == [42, 43, 44] * 2
    assert [skip["policy"] for skip in plan["skipped"]] == ["periodic_finetune_recent"]
    assert plan["geometry"]["snapshot_triangle_pairs"] == 10
    assert plan["geometry"]["campaign_factual_rows"] == 102


def test_container_provenance_uses_packaged_release_without_git(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("BENCH_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("BENCH_GIT_REVISION", "e" * 40)
    (tmp_path / "requirements-aws.lock").write_text("# test dependency lock\n")
    release = local_release()
    assert release["git_sha"] == "e" * 40
    assert release["lockfile"] == "requirements-aws.lock"
    assert len(release["lockfile_sha256"]) == 64
