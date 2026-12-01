"""Contract tests for paper campaign configs, backend parity, and benchmark CLI."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from scipy.sparse import csr_matrix, issparse

from continual_bench import cli
from continual_bench.backends.aws import AwsBackend
from continual_bench.backends.base import CHECKPOINT_EXTENSIONS
from continual_bench.datasets.streams_unified import (
    StreamDatasetSpec,
    load_stream_batches,
    register_stream_source,
)
from continual_bench.models.adapters import ModelConfig
from continual_bench.models.classification_metrics import LABEL_METRICS
from continual_bench.orchestration.aws_campaign import (
    deserialize_seed_result,
    serialize_seed_result,
)
from continual_bench.protocols import CampaignConfig, load_campaign_config, run_campaign
from continual_bench.protocols.upf import UpfProtocol, _dynamic_alpha_max, _replay_rule_with_retrains


def _synthetic_parity_stream(spec: StreamDatasetSpec):
    rng = np.random.default_rng(spec.seed)
    n_rows = 1200
    X = rng.normal(size=(n_rows, 4))
    shift = np.linspace(-1.0, 1.0, n_rows)
    y = ((X[:, 0] + 0.5 * shift * X[:, 1]) > 0.0).astype(np.int64)
    return X, y


class _FakeS3Client:
    def __init__(self) -> None:
        self.puts: list[dict[str, Any]] = []

    def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> dict[str, Any]:
        self.puts.append({"Bucket": Bucket, "Key": Key, "Body": Body})
        return {"ETag": "fake-etag"}


@pytest.mark.parametrize(
    ("config_path", "dataset_name"),
    [
        ("configs/campaigns/cara-electricity.yaml", "electricity"),
        ("configs/campaigns/cara-airlines.yaml", "airlines"),
    ],
)
def test_cara_paper_campaign_configs(config_path: str, dataset_name: str) -> None:
    cfg = load_campaign_config(config_path)
    assert isinstance(cfg, CampaignConfig)
    assert cfg.protocol == "cara"
    assert cfg.dataset.name == dataset_name
    assert cfg.dataset.protocol == "cara"
    assert cfg.dataset.num_batches == 100
    assert cfg.dataset.offline_batches == 25
    assert cfg.dataset.online_batches == 75
    assert cfg.dataset.split_ratio == 0.9
    assert cfg.dataset.query_ratio == 0.1
    assert cfg.model.name == "random_forest"
    assert cfg.model.params["n_estimators"] == 100
    assert cfg.seeds == [0, 1, 2, 3, 4]
    assert cfg.policies == [
        "cara",
        "cara_cumulative",
        "cara_periodic",
        "oracle_staleness",
        "frozen",
        "markov",
        "adwin",
        "ddm",
    ]
    assert cfg.staleness_mode == "relative"


@pytest.mark.parametrize("campaign_strategy", ["cara", "upf"])
@pytest.mark.parametrize(
    ("dataset_name", "batch_size", "alpha_max"), [("airlines", 3000, 0.7), ("electricity", 2000, 1.0)]
)
def test_when_to_retrain_campaign_replays_all_policies(
    campaign_strategy: str,
    dataset_name: str,
    batch_size: int,
    alpha_max: float,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_campaign_config(
        f"configs/campaigns/baseline-paper-when-to-retrain-{campaign_strategy}-{dataset_name}.yaml"
    )
    assert cfg.protocol == cfg.dataset.protocol == "upf"
    assert cfg.dataset.name == dataset_name
    assert cfg.dataset.batch_size == batch_size
    assert cfg.dataset.num_batches == 15
    assert cfg.dataset.offline_batches == 7
    assert cfg.dataset.online_batches == 8
    assert cfg.dataset.split_ratio == 0.8
    assert cfg.model.name == "xgboost"
    assert cfg.model.params == {
        "eta": 0.3,
        "objective": "binary:logistic",
        "num_boost_round": 100,
        "nthread": 2,
    }
    assert cfg.seeds == list(range(10))
    assert cfg.staleness_mode == "absolute"
    assert cfg.upf_delta == 0.95
    expected_regimes = (
        {"low": 0.07, "high": 0.63} if dataset_name == "airlines" else {"low": 0.1, "high": 0.9}
    )
    assert cfg.regimes == expected_regimes
    np.testing.assert_allclose(cfg.alpha_grid, np.linspace(0.0, alpha_max, 10))
    assert cfg.policies == [
        "upf",
        "cara",
        "cara_cumulative",
        "cara_periodic",
        "oracle",
        "adwin_5",
        "adwin_50",
        "fhddm_5",
        "fhddm_50",
        "kswin_5",
        "kswin_50",
        "oracle_staleness",
        "frozen",
        "markov",
        "adwin",
        "ddm",
    ]

    register_stream_source("when_to_retrain_policy_contract", _synthetic_parity_stream)
    dataset = cfg.dataset.model_copy(
        update={
            "name": "when_to_retrain_policy_contract",
            "batch_size": 80,
            "num_batches": 7,
            "offline_batches": 3,
            "online_batches": 4,
        }
    )
    model = cfg.model.model_copy(update={"params": {**cfg.model.params, "num_boost_round": 5}})
    smoke_cfg = cfg.model_copy(
        update={"dataset": dataset, "model": model, "seeds": [0], "alpha_grid": [0.0, 0.7]}
    )
    monkeypatch.chdir(tmp_path)
    result = run_campaign(
        smoke_cfg,
        platform="local",
        output_dir=str(tmp_path / "campaign"),
        save_model_checkpoints=False,
    )
    assert {row["policy"] for row in result.aggregate_summary} == set(cfg.policies)
    assert all(row["retrains"] == 0 for row in result.regime_records if row["policy"] == "frozen")
    assert all(set(LABEL_METRICS).issubset(row) for row in result.regime_records)
    assert all(set(LABEL_METRICS).issubset(row) for row in result.seed_summaries)
    events = json.loads(Path(result.artifacts["retrain_events.json"]).read_text())
    assert events and all(event["train_samples"] == event["window_size"] == 64 for event in events)


def test_cara_seed_result_round_trips_current_and_legacy_records() -> None:
    values = np.array([[0.25, np.nan], [0.0, 0.75]])
    legacy = (42, values, values, values, {"adwin": [2]}, [0.15], [20])
    restored = deserialize_seed_result(serialize_seed_result("cara", legacy))
    assert len(restored) == 7
    assert restored[0] == legacy[0]
    assert restored[4:] == legacy[4:]
    for actual, expected in zip(restored[1:4], legacy[1:4], strict=True):
        np.testing.assert_allclose(actual, expected, equal_nan=True)

    current = (*legacy, {"macro_f1": values})
    restored = deserialize_seed_result(serialize_seed_result("cara", current))
    assert len(restored) == 8
    np.testing.assert_allclose(restored[7]["macro_f1"], values, equal_nan=True)


def test_upf_seed_matrix_supports_sparse_cara_batches() -> None:
    def synthetic_sparse_stream(spec: StreamDatasetSpec):
        assert spec.protocol == "cara"
        features, labels = _synthetic_parity_stream(spec)
        return csr_matrix(features), labels

    register_stream_source("sparse_cara_batch_contract", synthetic_sparse_stream)
    cfg = CampaignConfig(
        name="sparse_cara_batches",
        protocol="upf",
        dataset=StreamDatasetSpec(
            name="sparse_cara_batch_contract", protocol="cara", num_batches=7, offline_batches=3
        ),
        model=ModelConfig(name="random_forest", params={"n_estimators": 5, "n_jobs": 1}),
        seeds=[0],
        policies=["upf", "cara"],
        staleness_mode="relative",
    )
    seed_result = UpfProtocol().build_seed_matrix(cfg, seed=0)
    _, matrix, _ = seed_result
    _, restored, _ = deserialize_seed_result(serialize_seed_result("upf", seed_result))
    assert issparse(restored.points[0]) and issparse(restored.queries[0])
    np.testing.assert_allclose(restored.err, matrix.err, equal_nan=True)
    np.testing.assert_array_equal(restored.train_rows, matrix.train_rows)
    assert restored.train_reference_decisions
    for name in LABEL_METRICS:
        np.testing.assert_allclose(restored.label_metrics[name], matrix.label_metrics[name], equal_nan=True)
    assert restored.staleness(1, 0) == pytest.approx(matrix.staleness(1, 0))


def test_upf_holdout_labels_change_scores_without_changing_prospective_decisions(monkeypatch) -> None:
    register_stream_source("isolated_holdout_contract", _synthetic_parity_stream)
    cfg = CampaignConfig(
        name="isolated_holdout",
        protocol="upf",
        dataset=StreamDatasetSpec(name="isolated_holdout_contract", batch_size=80, protocol="upf"),
        model=ModelConfig(name="random_forest", params={"n_estimators": 5, "n_jobs": 1}),
        seeds=[0],
        policies=["upf", "cara", "cara_cumulative", "cara_periodic", "markov", "frozen", "adwin", "ddm"],
        staleness_mode="absolute",
    )
    batches = load_stream_batches(cfg.dataset)
    protocol = UpfProtocol()
    original = protocol.build_seed_matrix(cfg, 0)
    monkeypatch.setattr(
        "continual_bench.protocols.upf.load_stream_batches",
        lambda _: [replace(batch, y_test=1 - batch.y_test) for batch in batches],
    )
    changed = protocol.build_seed_matrix(cfg, 0)
    base, altered = original[1], changed[1]
    assert original[2] == changed[2]
    assert base.offline_view().observations() == altered.offline_view().observations()
    assert base.view(8, range(9)).observations() == altered.view(8, range(9)).observations()
    assert all(i < j for i, j, _ in base.view(8, range(9)).observations())
    np.testing.assert_array_equal(base.staleness_matrix(), altered.staleness_matrix())
    assert _dynamic_alpha_max([original]) == _dynamic_alpha_max([changed])
    assert not np.allclose(base.err, altered.err, equal_nan=True)
    assert not np.allclose(base.label_metrics["f1_macro"], altered.label_metrics["f1_macro"], equal_nan=True)
    for name in ("upf", "cara", "cara_cumulative", "cara_periodic", "markov", "frozen", "oracle_staleness"):
        assert (
            _replay_rule_with_retrains(base, name, 0.1, 0, 0.95, 10)[1]
            == (_replay_rule_with_retrains(altered, name, 0.1, 0, 0.95, 10)[1])
        )


def test_homelab_and_aws_backend_parity_and_zero_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    register_stream_source("contract_parity_synth", _synthetic_parity_stream)
    monkeypatch.setenv("BENCH_SAVE_MODEL_CHECKPOINTS", "false")
    monkeypatch.chdir(tmp_path)

    fake_s3 = _FakeS3Client()
    monkeypatch.setattr(AwsBackend, "_get_s3_client", lambda self: fake_s3)

    base_cfg = CampaignConfig(
        name="parity_check",
        protocol="cara",
        dataset=StreamDatasetSpec(
            name="contract_parity_synth",
            protocol="cara",
            num_batches=8,
            offline_batches=3,
            online_batches=5,
            split_ratio=0.8,
            query_ratio=0.1,
            seed=13,
        ),
        model=ModelConfig(name="random_forest", params={"n_estimators": 10, "n_jobs": 1}, seed=0),
        seeds=[0],
        policies=["cara", "cara_periodic", "frozen"],
        kappa_grid=[0.1, 1.0],
        staleness_mode="relative",
    )

    homelab_out = tmp_path / "homelab_out"
    homelab_result = run_campaign(
        base_cfg,
        platform="homelab",
        output_dir=str(homelab_out),
    )

    aws_result = run_campaign(
        base_cfg,
        platform="aws",
        output_dir="s3://mock-bench-bucket/parity",
    )

    assert len(homelab_result.aggregate_summary) == len(aws_result.aggregate_summary) > 0
    for row_h, row_a in zip(homelab_result.aggregate_summary, aws_result.aggregate_summary):
        assert row_h.keys() == row_a.keys()
        for key in row_h:
            val_h, val_a = row_h[key], row_a[key]
            if isinstance(val_h, (int, float)) and isinstance(val_a, (int, float)):
                assert val_h == pytest.approx(val_a)
            else:
                assert val_h == val_a

    # Verify zero model checkpoint files on both backends
    homelab_ckpts = [
        p for p in homelab_out.rglob("*") if p.is_file() and p.suffix.lower() in CHECKPOINT_EXTENSIONS
    ]
    assert homelab_ckpts == []

    aws_staging = tmp_path / "state" / "benchmarks" / "aws_staging"
    aws_ckpts = [
        p for p in aws_staging.rglob("*") if p.is_file() and p.suffix.lower() in CHECKPOINT_EXTENSIONS
    ]
    assert aws_ckpts == []
    assert len(fake_s3.puts) > 0
    assert all(Path(put["Key"]).suffix.lower() not in CHECKPOINT_EXTENSIONS for put in fake_s3.puts)


def test_cli_benchmark_subcommand_executes_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    register_stream_source("contract_cli_synth", _synthetic_parity_stream)
    cfg_path = tmp_path / "cli_campaign.yaml"
    payload = {
        "name": "cli_benchmark_test",
        "protocol": "cara",
        "dataset": {
            "name": "contract_cli_synth",
            "protocol": "cara",
            "num_batches": 8,
            "offline_batches": 3,
            "online_batches": 5,
            "split_ratio": 0.8,
            "query_ratio": 0.1,
            "seed": 5,
        },
        "model": {"name": "random_forest", "params": {"n_estimators": 10, "n_jobs": 1}, "seed": 0},
        "seeds": [0],
        "policies": ["cara", "frozen"],
        "kappa_grid": [0.1, 1.0],
        "staleness_mode": "relative",
    }
    cfg_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    assert "benchmark" in cli.COMMANDS
    out_dir = tmp_path / "cli_out"
    cli.main(
        [
            "benchmark",
            str(cfg_path),
            "--platform",
            "local",
            "--output-dir",
            str(out_dir),
        ]
    )

    captured = capsys.readouterr()
    emitted = json.loads(captured.out)
    assert emitted["protocol"] == "cara"
    assert emitted["dataset"] == "contract_cli_synth"
    assert isinstance(emitted["aggregate_summary"], list)
    assert len(emitted["aggregate_summary"]) > 0
    assert "metadata.json" in emitted["artifacts"]
    assert "aggregate_summary.json" in emitted["artifacts"]
