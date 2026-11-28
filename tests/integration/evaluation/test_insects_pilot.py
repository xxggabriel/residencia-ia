from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from continual_bench.cli import main
from continual_bench.evaluation.insects_pilot import load_pilot, run_pilot
from continual_bench.protocols.common import CONTINUAL_METRICS

PILOT = Path(__file__).resolve().parents[3] / "configs" / "campaigns" / "insects-pilot.yaml"


def test_insects_pilot_ordered_replay(tmp_path, monkeypatch, capsys):
    pilot, cases = load_pilot(PILOT)
    assert len(cases) == 2
    campaign_dir = tmp_path / "campaigns"
    campaign_dir.mkdir()
    data_dir = tmp_path / "datasets"
    data_dir.mkdir()
    monkeypatch.setenv("BENCH_DATASETS", str(data_dir))
    for pair, config, _ in cases:
        rng = np.random.default_rng(0)
        features = rng.normal(size=(148, 33))
        labels = (np.tile([2, 3, 4, 5, 11, 12], 25)[:148]).astype(float)
        features[:, 0] += np.where(np.arange(148) < 80, labels, -labels)
        np.savetxt(data_dir / f"{config.dataset.name}.csv", np.c_[features, labels], delimiter=",")
        for name in pair.campaigns:
            source = yaml.safe_load((PILOT.parent / name).read_text())
            source["dataset"].update(offline_batches=3, online_batches=4, num_batches=7, batch_size=20)
            source["model"]["params"].update(num_boost_round=3, nthread=1)
            source["alpha_grid"] = [0.0, 1.0]
            source["regimes"] = {"low": 0.0, "high": 1.0}
            (campaign_dir / name).write_text(yaml.safe_dump(source))

    config = campaign_dir / "insects-pilot.yaml"
    config.write_text(
        yaml.safe_dump(
            pilot.model_dump(mode="json")
            | {
                "decision_batch_size": 20,
                "metric_window": 5,
                "replay_window": 20,
                "probe_stride": 4,
                "probe_samples": 8,
            }
        )
    )
    output = tmp_path / "output"
    main(["insects-pilot", str(PILOT), "--dry-run", "--output-dir", str(output)])
    assert not output.exists()
    assert '"expected_online_blocks": 39' in capsys.readouterr().out

    result = run_pilot(config, output)
    for case in result["cases"]:
        root = output / case["dataset"]
        rounds = pd.read_csv(root / "candidate_round_metrics.csv")
        candidates = pd.read_csv(root / "candidate_training.csv")
        windows = pd.read_csv(root / "window_metrics.csv")
        confusion = pd.read_csv(root / "confusion_matrices.csv")
        retention = pd.read_csv(root / "retention.csv")
        events = pd.read_csv(root / "retrain_events.csv")
        summary = pd.read_csv(root / "summary.csv")
        assert case["events"] == 148
        assert case["blocks"] == 8
        assert set(summary.policy) == set(case["policies"])
        assert set(CONTINUAL_METRICS) <= set(summary.columns)
        assert set(rounds.split) == {"train", "validation"}
        assert set(rounds["round"]) == {1, 2, 3}
        assert rounds[["log_loss", "f1_macro", "accuracy"]].notna().all().all()
        assert (candidates.latest_label_release <= candidates.decision_cutoff).all()
        assert (candidates.latest_validation_seq <= candidates.decision_cutoff - 3).all()
        assert (candidates.train_samples + candidates.validation_samples <= 20).all()
        assert len(events) > 0
        assert (events.first_served_seq == events.decision_cutoff + 1).all()
        assert (windows.model_batch < windows.batch).all()
        assert len(retention) > 0
        assert (retention.forgetting_accuracy >= 0).all()
        assert (retention.forgetting_f1_macro >= 0).all()
        assert windows.groupby(["policy", "regime"]).support.sum().eq(88).all()
        key = ["policy", "regime", "start_seq", "end_seq_exclusive"]
        assert confusion.groupby(key)["count"].sum().eq(windows.set_index(key).support).all()
        populated = confusion[confusion.actual_support > 0]
        assert np.allclose(populated.groupby([*key, "actual"]).pct_of_actual.sum(), 100)
