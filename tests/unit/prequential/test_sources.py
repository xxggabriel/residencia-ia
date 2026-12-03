from datetime import date, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from continual_bench.datasets import zia
from continual_bench.infrastructure.object_store import sha256_path
from continual_bench.prequential.engine import run_unit
from continual_bench.prequential.plan import build_plan, load_campaign
from continual_bench.prequential.sources import Source, open_source, prepare_zia_campaign, register_source

CONFIGS = Path(__file__).parents[3] / "configs" / "campaigns" / "prequential"


@pytest.mark.parametrize(
    ("file", "batches", "tail", "classes"),
    [
        ("airlines-upf", 8, 3000, 2),
        ("electricity-upf", 8, 2000, 2),
        ("insects-abrupt-streaming", 36, 2274, 6),
        ("insects-reoccurring-streaming", 45, 6999, 6),
        ("insects-abrupt-retraining", 35, 2275, 6),
        ("insects-reoccurring-retraining", 44, 7000, 6),
    ],
)
def test_versioned_source_plans_have_fixed_geometry(file, batches, tail, classes):
    config = load_campaign(CONFIGS / f"{file}.yaml")
    plan = build_plan(config)
    assert plan == build_plan(config)
    assert plan["config"]["resources"]["vcpus"] == 1
    assert plan["config"]["resources"]["memory_mib"] == 2048
    assert plan["geometry"]["batches"] == batches
    assert plan["geometry"]["last_batch_rows"] == tail
    assert plan["geometry"]["snapshot_triangle_pairs"] == batches * (batches - 1) // 2
    assert len(plan["config"]["dataset"]["classes"]) == classes
    assert {unit["seed"] for unit in plan["units"]} == {42, 43, 44}


@pytest.mark.parametrize(
    ("profile", "end", "checkpoints"),
    [
        ("airlines-upf", 45000, [1, 4, 7]),
        ("electricity-upf", 30000, [1, 4, 7]),
        ("insects-abrupt-streaming", 352275, [7, 19, 35]),
        ("insects-abrupt-retraining", 352275, [6, 18, 34]),
        ("insects-reoccurring-streaming", 447000, [13, 28, 44]),
        ("insects-reoccurring-retraining", 447000, [12, 27, 43]),
    ],
)
def test_real_profiles_configure_disjoint_continual_probes(profile, end, checkpoints):
    plan = build_plan(load_campaign(CONFIGS / f"{profile}.yaml"))
    config = plan["config"]
    protocol = config["protocol"]
    assert protocol["evaluation_end"] == end
    assert all(point < end for point in config["dataset"].get("changepoints", []))
    cohorts = [f"temporal_probe_{index}" for index in range(1, 4)]
    assert protocol["retention_ranges"] == {
        name: [end + index * 1000, end + (index + 1) * 1000] for index, name in enumerate(cohorts)
    }
    assert protocol["continual_task_probes"] == dict(zip(cohorts, checkpoints, strict=True))
    assert checkpoints[-1] == plan["geometry"]["batches"] - 1
    assert protocol["continual_initial_baseline"] == "uniform_canonical_argmax"
    assert protocol["continual_joint_baseline"] is True


def _raw_zia_fixture(name, root, monkeypatch):
    spec = dict(zia.DATASETS[name], rows=4)
    raw = root / "raw"
    raw.mkdir()
    ids = ["z", "d", "a", "m"]
    months = [1, 2, 1, 3]
    if name == "fraud":
        raw_fields = {
            "transaction_id": ids,
            "timestamp": [datetime(2024, m, 1) for m in months],
            "fraud_label": [0, 0, 1, 0],
            "amount": [8.0, 2.0, 3.0, 4.0],
            "account_age_days": [100] * 4,
            "prev_transaction_amt": [99.0] * 4,
            "is_international": [True] * 4,
            "shipping_zip": [1000] * 4,
            "billing_zip": [1000] * 4,
            "currency": ["USD"] * 4,
            "merchant_category": ["Travel"] * 4,
            "card_type": ["Credit"] * 4,
            "location_country": ["US"] * 4,
            "fraud_type": ["unknown", "unknown", "identity", "unknown"],
        }
    elif name == "ecommerce":
        raw_fields = {
            "order_id": ids,
            "order_date": [f"2024-{m:02d}-01" for m in months],
            "order_status": ["delivered", "cancelled", "returned", "shipped"],
            "quantity": [1] * 4,
            "unit_price": [10.0] * 4,
            "order_total": [13.0] * 4,
            "shipping_cost": [3.0] * 4,
            "discount_applied": [False] * 4,
            "product_category": ["Food"] * 4,
            "payment_method": ["Card"] * 4,
        }
    else:
        raw_fields = {
            "edge_id": ids,
            "created_date": [date(2024, m, 1) for m in months],
            "edge_type": ["friend", "block", "follow", "mute"],
            "source_user_id": ["U1", "U2", "U1", "U2"],
            "target_user_id": ["U2", "U1", "U2", "U3"],
            "interaction_weight": [0.0, 1.0, 2.0, 3.0],
        }
        nodes = raw / spec["nodes"]
        pq.write_table(
            pa.table(
                {
                    "user_id": ["U1", "U2", "U3"],
                    "region_id": [1, 1, 2],
                    "join_date": [date(2023, 1, 1)] * 3,
                }
            ),
            nodes,
        )
        spec["nodes_sha256"] = sha256_path(nodes)
        monkeypatch.setattr(zia, "SOCIAL_NODE_COUNT", 3)
    path = raw / spec["file"]
    pq.write_table(pa.table(raw_fields), path)
    spec["sha256"] = sha256_path(path)
    monkeypatch.setitem(zia.DATASETS, name, spec)
    return spec


@pytest.mark.parametrize(
    ("name", "labels", "features"),
    [
        (
            "fraud",
            [1, 0, 0, 0],
            "amount account_age_days international zip_mismatch currency_code "
            "merchant_category_code card_type_code country_code hour_of_day weekday",
        ),
        (
            "ecommerce",
            [1, 0, 0, 0],
            "quantity unit_price order_total shipping_cost discount category_code payment_code weekday",
        ),
        (
            "social",
            [0, 1, 2, 3],
            "same_region source_age target_age source_in source_out target_in target_out",
        ),
    ],
)
def test_zia_preparation_retains_original_ids_and_causal_columns(
    name, labels, features, tmp_path, monkeypatch
):
    spec = _raw_zia_fixture(name, tmp_path, monkeypatch)
    cfg = {
        "name": name,
        "dataset": {
            "name": name,
            "adapter": "zia_parquet",
            "revision": spec["revision"],
            "raw_sha256": spec["sha256"],
            "sha256": None,
            "rows": spec["rows"],
            "preparation": zia.PREQUENTIAL_FORMAT,
            "classes": spec["classes"],
            "features": features.split(),
            "source": spec["file"],
            "license": "Repository fixture",
            "order": "event time and original event ID",
            "time_unit": "event",
            "transformation": "Zia prequential feature projection",
        },
        "protocol": {"initial_size": 1, "batch_size": 1},
        "models": [{"name": "xgboost"}],
        "policies": ["frozen"],
    }
    if "nodes" in spec:
        cfg["dataset"]["nodes_sha256"] = spec["nodes_sha256"]
    prepared = prepare_zia_campaign(cfg, tmp_path)
    path = tmp_path / prepared["dataset"]["filename"]
    ds = open_source(prepared, input_path=path)
    assert cfg["dataset"]["sha256"] is None
    assert ds.ids[:] == ["a", "z", "d", "m"]
    assert ds.y.tolist() == labels
    assert isinstance(ds.x, np.memmap)
    assert ds.metadata["raw_sha256"] == spec["sha256"]
    assert ds.metadata["prepared_sha256"] == sha256_path(path)
    assert sum(ds.metadata["distribution"].values()) == 4
    assert set(pq.ParquetFile(path).schema_arrow.names).isdisjoint(
        {"prev_transaction_amt", "fraud_type", "order_status", "edge_type", "interaction_weight"}
    )
    if name == "social":
        # Both tied events see empty degrees; the next day's source has two prior incoming edges.
        np.testing.assert_allclose(ds.x[:2, 3:], 0)
        assert ds.x[2, 3] == pytest.approx(np.log(3) / 10)

    monkeypatch.setattr(zia, "SMOKE_ROWS", 3)
    bounded = prepare_zia_campaign(cfg, tmp_path, scope="smoke")
    assert bounded["name"].endswith("-smoke")
    bounded_ds = open_source(bounded, input_path=tmp_path / bounded["dataset"]["filename"])
    assert bounded_ds.ids[:] == ["a", "z", "d"]
    np.testing.assert_array_equal(bounded_ds.x, ds.x[:3])
    assert build_plan(bounded)["geometry"]["evaluation_rows"] == 2

    prepared_data = pq.read_table(path)
    scrambled = path.with_stem("scrambled")
    pq.write_table(prepared_data.take(pa.array([3, 2, 1, 0])), scrambled)
    with pytest.raises(ValueError, match="SHA-256"):
        open_source(prepared, input_path=scrambled)
    prepared["dataset"].update(
        sha256=sha256_path(scrambled), prepared_sha256=sha256_path(scrambled), bytes=scrambled.stat().st_size
    )
    physical_reorder = open_source(prepared, input_path=scrambled)
    assert physical_reorder.ids[:] == ds.ids[:]
    np.testing.assert_array_equal(physical_reorder.x, ds.x)

    pq.write_table(
        prepared_data.set_column(1, "event_id", pa.array(["repeat", "z", "d", "repeat"])), scrambled
    )
    prepared["dataset"].update(
        sha256=sha256_path(scrambled), prepared_sha256=sha256_path(scrambled), bytes=scrambled.stat().st_size
    )
    with pytest.raises(ValueError, match="duplicate stable IDs"):
        open_source(prepared, input_path=scrambled)


def test_registered_adapter_runs_the_same_evaluator():
    config = load_campaign(CONFIGS / "smoke.yaml")
    config["dataset"].update(adapter="prequential_test_adapter", name="new-source", classes=["n", "y"])
    config["models"] = [config["models"][1]]
    config["policies"] = ["frozen"]

    def new_source(dataset, _path):
        ids = np.arange(dataset["rows"])
        return Source((ids % 2).reshape(-1, 1), ids % 2, ids + 42, {"adapter": "prequential_test_adapter"})

    register_source("prequential_test_adapter", new_source)
    plan = build_plan(config)
    source = open_source(config)
    result = run_unit(plan, plan["units"][0], source)
    assert set(source.metadata["distribution"]) == {"n", "y"}
    assert len(result.tables["factual"]) == 113
