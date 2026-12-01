import copy
import io
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from continual_bench.infrastructure.aws.s3 import S3ObjectStore
from continual_bench.infrastructure.object_store import LocalObjectStore
from continual_bench.prequential.artifacts import (
    attempt_receipt_key,
    consolidate,
    finalize_unit,
    publish_attempt,
    publish_plan,
    read_manifest,
    selected_unit,
)
from continual_bench.prequential.report import _cost_points, generate_report, read_rows


class _VersionedS3:
    def __init__(self):
        self.objects = {}

    def put_object(self, *, Bucket, Key, Body, Metadata, IfNoneMatch, **kwargs):
        assert IfNoneMatch == "*"
        if Key in self.objects:
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        version = str(len(self.objects) + 1)
        self.objects[Key] = (Body, Metadata, version)
        return {"VersionId": version}

    def head_object(self, *, Bucket, Key):
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "HeadObject")
        body, metadata, version = self.objects[Key]
        return {"ContentLength": len(body), "Metadata": metadata, "VersionId": version}

    def get_object(self, *, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key][0])}

    def download_file(self, bucket, key, target):
        Path(target).write_bytes(self.objects[key][0])


@pytest.fixture
def sample():
    unit = {
        "id": "one",
        "dataset": "fixture",
        "revision": "test",
        "protocol": "ordered-prequential-v1",
        "model": "test",
        "policy": "frozen",
        "seed": 42,
    }
    plan = {
        "id": "example",
        "schema": "prequential-plan/v1",
        "config": {
            "dataset": {
                "name": "fixture",
                "revision": "test",
                "classes": [2, 3, 4],
                "changepoints": [4],
                "drift_match_tolerance": 2,
            },
            "protocol": {"initial_size": 3, "evaluation_end": 6},
        },
        "units": [unit],
        "cost_grid": {"alphas": [0.0, 1.0]},
    }
    tables = {
        "batches": [
            {"batch": 0, "start": 3, "end": 5, "support": 2},
            {"batch": 1, "start": 5, "end": 6, "support": 1},
        ],
        "versions": [
            {"version": 0, "emitted_at": 2, "first_active": 3, "last_training": 2, "kind": "initial"},
            {"version": 1, "emitted_at": 4, "first_active": 5, "last_training": 4, "kind": "refit"},
            {"version": 2, "emitted_at": 5, "first_active": None, "last_training": 5, "kind": "snapshot"},
        ],
        "factual": [
            {
                "sequence": seq,
                "event_id": seq,
                "batch": batch,
                "version": version,
                "label": label,
                "released_at": seq,
                "probabilities": [0.5, 0.5, 0.0],
                "prediction": 0,
            }
            for seq, batch, version, label in [(3, 0, 0, 0), (4, 0, 0, 1), (5, 1, 1, 0)]
        ],
        "replay": [
            {"version": 0, "batch": 0, "support": 2, "accuracy": 0.5, "cohort": "replay"},
            {"version": 0, "batch": 1, "support": 1, "accuracy": 1.0, "cohort": "replay"},
            {"version": 1, "batch": 1, "support": 1, "accuracy": 1.0, "cohort": "replay"},
        ],
        "metrics": [
            {"accuracy": 2 / 3, "macro_f1": 0.8, "support": 3, "cohort": "factual"},
            {"accuracy": 0.5, "macro_f1": 0.2, "support": 2, "cohort": "factual", "batch": 0},
            {"accuracy": 1.0, "macro_f1": 1 / 3, "support": 1, "cohort": "factual", "batch": 1},
        ],
        "confusions": [],
        "per_class": [],
        "alarms": [
            {
                "alarm": index,
                "detector": detector,
                "role": "monitor",
                "batch": 0,
                "sequence": 4,
                "released_at": 4,
                "served_version": 0,
                "action": "keep",
                "reason": "monitor",
            }
            for index, detector in enumerate(("ddm", "adwin"))
        ],
        "decisions": [{"batch": 0, "cutoff": 4, "action": "keep", "reason": "frozen"}],
        "resources": [{"metric": "peak_rss_bytes", "unit": "bytes", "value": 1024}],
        "costs": [{"alpha": alpha, "cost": 0.5, "event_weighted_cost": 2 / 3} for alpha in (0.0, 1.0)],
        "retention": [{"version": 0, "cohort": "reserved", "support": 1, "accuracy": 1.0}],
    }
    for score in tables["metrics"] + tables["replay"] + tables["retention"]:
        identity = {"cohort": score["cohort"], "batch": score.get("batch"), "version": score.get("version")}
        supports = (score["support"], 0, 0)
        tables["confusions"].extend(
            {
                **identity,
                "label": label,
                "prediction": prediction,
                "count": supports[label] if prediction == 0 else 0,
            }
            for label in range(3)
            for prediction in range(3)
        )
        tables["per_class"].extend(
            {**identity, "label": label, "support": support} for label, support in enumerate(supports)
        )
    return plan, unit, tables


def test_immutable_attempts_and_retry_science(tmp_path, sample):
    plan, unit, tables = sample
    store = LocalObjectStore(tmp_path)
    assert publish_plan(store, plan) == publish_plan(store, plan)
    partial = consolidate(store, plan)
    assert not partial["complete"] and partial["missing"] == [unit["id"]] and partial["final_uri"] is None
    receipt = publish_attempt(
        store, plan, unit, "first", tables, snapshots={0: b"same", 1: b"same", 2: b"new"}
    )
    assert receipt["snapshots"]["0"] == receipt["snapshots"]["1"]
    assert read_manifest(store, attempt_receipt_key(plan, unit, "first")) == receipt
    assert receipt["coverage"] == {"batches": 2, "versions": 3, "factual": 3, "replay": 3}
    assert list(read_rows(store, receipt, "factual"))[0]["event_id"] == "3"

    first = finalize_unit(store, plan, unit, "first")
    assert selected_unit(store, plan, unit) == first
    tables["resources"][0]["value"] *= 2
    another = publish_attempt(store, plan, unit, "second", tables)
    assert another["scientific_sha256"] == receipt["scientific_sha256"]
    assert finalize_unit(store, plan, unit, "second") == first
    final = consolidate(store, plan)
    assert final["complete"] and final["units"] == {"one": first}
    assert final == consolidate(store, plan)
    assert not read_manifest(store, partial["ref"])["complete"]

    tables["metrics"][0]["macro_f1"] = 0.5
    publish_attempt(store, plan, unit, "divergent", tables)
    with pytest.raises(ValueError, match="conflicting scientific results"):
        finalize_unit(store, plan, unit, "divergent")


def test_partial_publication_can_resume_after_data_is_staged(tmp_path, sample):
    plan, unit, tables = sample

    class FailBeforeReceipt(LocalObjectStore):
        fail = True

        def put_bytes(self, key, data, **kwargs):
            if self.fail and key.endswith("/receipt.json"):
                self.fail = False
                raise OSError("simulated interruption after uploading data")
            return super().put_bytes(key, data, **kwargs)

    store = FailBeforeReceipt(tmp_path)
    with pytest.raises(OSError, match="simulated interruption"):
        publish_attempt(store, plan, unit, "retried", tables)
    assert selected_unit(store, plan, unit) is None
    staged = set(store.list())
    assert any(key.endswith(".parquet") for key in staged)
    publish_attempt(store, plan, unit, "retried", tables)
    assert set(store.list()) - staged == {attempt_receipt_key(plan, unit, "retried")}
    finalize_unit(store, plan, unit, "retried")
    assert consolidate(store, plan)["complete"]


@pytest.mark.parametrize("mutation", ["gap", "diagonal", "duplicate", "bad_probability", "missing_class"])
def test_attempt_rejects_invalid_coverage(tmp_path, sample, mutation):
    plan, unit, tables = sample
    store = LocalObjectStore(tmp_path)
    tables = copy.deepcopy(tables)
    if mutation == "gap":
        tables["replay"].pop()
    elif mutation == "diagonal":
        tables["replay"][2].update(batch=0, support=2)
    elif mutation == "duplicate":
        tables["replay"][2] = tables["replay"][0]
    elif mutation == "missing_class":
        tables["per_class"].pop()
    else:
        tables["factual"][0]["probabilities"] = [0.5, 0.5]
    with pytest.raises(ValueError, match="incomplete|invalid|duplicate"):
        publish_attempt(store, plan, unit, "invalid", tables)
    assert store.head(attempt_receipt_key(plan, unit, "invalid")) is None


@pytest.mark.parametrize("s3", [False, True])
def test_report_regenerates_all_applicable_figure_types(tmp_path, sample, s3):
    plan, unit, tables = sample
    client = _VersionedS3()
    store = (
        S3ObjectStore("prequential-evidence", client=client) if s3 else LocalObjectStore(tmp_path / "store")
    )
    receipt = publish_attempt(store, plan, unit, "available", tables)
    finalize_unit(store, plan, unit, "available")
    final = consolidate(store, plan)["ref"]
    output = tmp_path / "output"
    report = generate_report(store, final, output)
    assert report["coverage"]["complete"]
    figures = {
        "alarmes-e-acoes",
        "confusao",
        "replay",
        "idade-do-modelo",
        "retencao",
        "accuracy",
        "macro_f1",
        "peak_rss_bytes",
        "custo-primary",
        "custo-event_weighted",
    }
    for extension in ("png", "pdf", "svg"):
        assert {path.stem for path in output.rglob(f"*.{extension}")} == figures
    assert "grid_complete" in (output / "dados" / "auc-custo.csv").read_text()
    assert "tolerance_samples" in (output / "dados" / "deteccao.json").read_text()

    part = receipt["tables"]["replay"]["parts"][0]
    body = store.get_bytes(part["key"])
    altered = body[:-1] + bytes([body[-1] ^ 1])
    if s3:
        _, metadata, version = client.objects[part["key"]]
        client.objects[part["key"]] = altered, metadata, version
    else:
        (store.root / part["key"]).write_bytes(altered)
    with pytest.raises(ValueError, match="download checksum mismatch"):
        generate_report(store, final, tmp_path / "tampered")


def test_prices_keep_sensitivity_and_sweep_scopes_distinct(sample):
    _, unit, _ = sample
    rows = [
        {"alpha": 0.1, "alpha_scope": "sweep", "scenario": "primary", "cost": 0.3},
        {"alpha": 0.1, "alpha_scope": "sensitivity", "scenario": "primary", "cost": 0.3},
        {"alpha": 0.1, "alpha_scope": "sweep", "scenario": "event_weighted", "cost": 0.4},
    ]
    assert [
        (point["alpha_scope"], point["scenario"], point["value"]) for point in _cost_points(unit, rows)
    ] == [
        ("sweep", "primary", 0.3),
        ("sensitivity", "primary", 0.3),
        ("sweep", "event_weighted", 0.4),
    ]
