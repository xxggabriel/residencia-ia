from itertools import combinations

import numpy as np
import pytest

from continual_bench.prequential.continual import continual_rows
from continual_bench.prequential.cost import OracleMatrix, common_alpha_grid, cost_curve
from continual_bench.prequential.engine import run_unit
from continual_bench.prequential.plan import build_plan, load_campaign
from continual_bench.prequential.references import (
    CausalInputs,
    DecisionView,
    ReferencePolicy,
    prepare_references,
    resolve_grid,
    similarity_weighted_loss,
)
from continual_bench.prequential.sources import Source, open_source


def _exhaustive(surface, alpha):
    candidates = surface.candidates
    scores = []
    for picks in range(len(candidates) + 1):
        for schedule in combinations(candidates, picks):
            active = -1
            cost = alpha * picks
            for batch in range(surface.batches):
                cost += surface.errors[active, batch]
                if batch in schedule:
                    active = batch
            scores.append((schedule, cost))
    return sorted(scores, key=lambda item: (item[1], len(item[0])))


def test_oracle_next_batch_schedule_and_tie_break_match_exhaustive():
    surface = OracleMatrix(
        4,
        {
            (-1, 0): 0.1,
            (-1, 1): 0.6,
            (-1, 2): 0.7,
            (-1, 3): 0.9,
            (0, 1): 0.2,
            (0, 2): 0.4,
            (0, 3): 0.5,
            (2, 3): 0.0,
        },
        (0, 2),
    )
    no_retrain = next(value for schedule, value in _exhaustive(surface, 0.0) if not schedule)
    exhaustive_bound = max(
        (no_retrain - value) / len(schedule) for schedule, value in _exhaustive(surface, 0.0) if schedule
    )
    bound = surface.threshold()
    assert bound == pytest.approx(exhaustive_bound)
    for alpha in (0, 0.1, 0.35, 0.65, bound + 0.1):
        exact_path, exact_total = _exhaustive(surface, alpha)[0]
        path, total = surface.schedule(alpha)
        assert path == exact_path
        assert total == pytest.approx(exact_total)
    assert surface.schedule(bound)[0] == ()
    assert surface.schedule(bound - 1e-5)[0]
    assert surface.schedule(0)[0][-1] < surface.batches - 1
    flat = OracleMatrix(1, {(-1, 0): 0.3}, ())
    assert common_alpha_grid({42: flat})["alpha_grid"] == [0.0]
    assert common_alpha_grid({42: flat})["degenerate_auc"]
    with pytest.raises(ValueError, match="missing or invalid"):
        OracleMatrix(2, {(-1, 0): 0.0}, ()).threshold()
    with pytest.raises(ValueError, match="future batch"):
        OracleMatrix(1, {(-1, 0): 0.0}, (0,)).schedule(0.0)


def test_primary_partial_batch_and_finetune_sensitivities():
    curve = cost_curve(
        [(10, 2), (2, 1)], 1, [0, 0.5, 1.0], fine_tunes=2, fine_tune_weight=0.25, online_updates=100
    )
    assert curve["batch_error_sum"] == pytest.approx(0.7)
    assert curve["event_error_rate"] == pytest.approx(0.25)
    assert curve["points"][1] == pytest.approx(
        {"alpha": 0.5, "cost": 1.2, "event_weighted_cost": 1.0, "weighted_fine_tune_cost": 1.45}
    )
    assert curve["cost_auc_raw"] == pytest.approx(1.2)
    assert curve["online_updates"] == 100
    assert cost_curve([(30, 0)], 0, [0], online_updates=30)["degenerate_auc"]


class _Zero:
    @staticmethod
    def predict(x):
        return np.tile([1.0, 0.0], (len(x), 1))


def test_upf_view_and_trajectory_are_invariant_to_unreleased_data():
    x = np.arange(24).reshape(-1, 1).astype(float)
    y = np.arange(24) % 2
    first = Source(x, y, list(range(24)), {})
    mutated_x, mutated_y = x.copy(), y.copy()
    mutated_x[12:] *= -20
    mutated_y[10:] = 1 - mutated_y[10:]
    second = Source(mutated_x, mutated_y, list(range(24)), {})
    protocol = {"initial_size": 8, "batch_size": 4, "label_delay": 2, "train_fraction": 1.0}
    batches = [(index, index + 4) for index in (8, 12, 16, 20)]
    decisions = []
    for source in (first, second):
        inputs = CausalInputs(source, protocol, batches, seed=42)
        view = inputs.view(0, {-1: _Zero(), 0: _Zero()}, -1, {}, policy="upf")
        assert view.observations() == [(-1, 0, 0.5)]
        rule = ReferencePolicy(
            "upf", alpha=0.2, seed=42, batches=len(batches), settings={"samples": 4, "forecast_batches": 100}
        )
        decisions.append((rule.decide(0, -1, view), rule.last_decision))
        assert rule.last_decision["forecast_batches"] == 3
        assert rule.last_decision["rng_seed"] == [42, 0]
        assert not rule.decide(3, -1, None)
    assert decisions[0] == decisions[1]
    with pytest.raises(ValueError, match="future model"):
        DecisionView(0, models=[-1, 1])
    with pytest.raises(ValueError, match="unavailable error"):
        DecisionView(0, models=[-1], errors={(-1, 1): 0.5})


def test_cara_kernel_blocking_equivalence_and_cost_metadata():
    features = np.arange(8, dtype=float).reshape(4, 2)
    losses = np.array([0, 1, 0, 1])
    gamma = 0.4
    equivalent = similarity_weighted_loss(features, features, losses, gamma=gamma, query_block=100)
    assert similarity_weighted_loss(features, features, losses, gamma=gamma, query_block=1) == pytest.approx(
        equivalent
    )
    rule = ReferencePolicy(
        "cara",
        alpha=0.2,
        seed=42,
        batches=4,
        settings={"tau": 0.3, "kappa_scale": 2.0, "staleness": "relative"},
    )
    assert rule.decide(0, -1, DecisionView(0, models=[-1], staleness_values={(0, -1): 0.4}))
    assert rule.parameters()["kappa"] == pytest.approx(0.4)
    assert rule.parameters()["staleness_kind"] == "relative"
    assert not rule.decide(1, 0, DecisionView(1, models=[0]))


def test_continual_task_metrics_require_comparator_and_prior_probe_scores():
    matrix = [[0.9, 0.4, None], [0.6, 0.8, 0.5], [0.7, 0.75, 0.6]]
    rows = continual_rows(matrix, initial=[0.1, 0.2, 0.3], joint=[1.0, 0.9, 0.8], cohort="independent_tasks")
    final = {row["metric"]: row["value"] for row in rows if row["checkpoint"] == 2}
    assert final == pytest.approx(
        {"AA": 2.05 / 3, "AIA": (0.9 + 0.7 + 2.05 / 3) / 3, "FM": 0.125, "BWT": -0.125, "FWT": 0.2, "IM": 0.2}
    )
    assert all(row["reason"] == "no_reserved_task_probes" for row in continual_rows())
    without_references = {row["metric"]: row for row in continual_rows(matrix, cohort="probes")[-6:]}
    assert without_references["FWT"]["reason"] == "missing_initial_baseline"
    assert without_references["IM"]["reason"] == "missing_joint_baseline"


def test_reference_campaign_sweep_and_reserved_probes(tmp_path):
    from continual_bench.infrastructure.object_store import LocalObjectStore
    from continual_bench.prequential.artifacts import publish_attempt

    cfg = load_campaign("configs/campaigns/prequential/smoke.yaml")
    cfg["models"] = [cfg["models"][0]]
    cfg["policies"] = ["upf", "cara", "cara_cumulative", "cara_periodic", "oracle"]
    cfg["protocol"]["retention_ranges"] = {"first": [143, 150], "second": [150, 160]}
    cfg["protocol"]["continual_task_probes"] = {"first": 0, "second": 3}
    cfg["protocol"]["continual_initial_baseline"] = "uniform_canonical_argmax"
    cfg["protocol"]["continual_joint_baseline"] = True
    cfg["cost"] = {"mode": "retrospective"}
    cfg["references"] = {"upf": {"samples": 4, "forecast_batches": 2}}
    source = open_source(cfg)
    unresolved = build_plan(cfg)
    prepared = prepare_references(unresolved, source)
    plan = resolve_grid(unresolved, prepared)
    axis = plan["config"]["cost"]["resolved_axis"]
    assert len(axis["alpha_grid"]) == 10 and set(axis["seed_alpha_max"]) == {"42", "43", "44"}
    assert not plan["cost_grid"]["requires_preparation"]
    selected = [unit for unit in plan["units"] if unit["seed"] == 42 and unit["alpha"] == 0]
    assert len(selected) == 5
    for unit in selected:
        kwargs = {"prepared": prepared[unit["model"], unit["seed"]]} if unit["policy"] == "oracle" else {}
        result = run_unit(plan, unit, source, **kwargs)
        tables = result.tables
        assert all(row["reference_parameters"]["policy"] == unit["policy"] for row in tables["decisions"])
        assert tables["decisions"][-1]["promoted_version"] is None
        assert len(tables["versions"]) == 6
        assert tables["costs"][0]["alpha"] == 0
        assert len(tables["continual"]) == 12
        if unit["policy"] == "oracle":
            _, expected = prepared[unit["model"], 42].schedule(0.0)
            assert tables["costs"][0]["cost"] == pytest.approx(expected)
            receipt = publish_attempt(
                LocalObjectStore(tmp_path),
                plan,
                unit,
                "oracle-fixture",
                tables,
                snapshots=result.snapshots,
            )
            assert receipt["tables"]["continual"]["rows"] == 12


def test_resume_upf_keeps_calibration_and_released_observations():
    class Checkpoint:
        body = None
        writes = 0

        def load(self):
            return self.body

        def save(self, body):
            self.body = body
            self.writes += 1
            if self.writes == 2:
                raise InterruptedError("interrupt after second decision boundary")

    cfg = load_campaign("configs/campaigns/prequential/smoke-references.yaml")
    cfg["policies"] = ["upf"]
    cfg["cost"] = {"mode": "prospective", "alpha_max": 0.8}
    source = open_source(cfg)
    plan = build_plan(cfg)
    unit = plan["units"][2]
    checkpoint = Checkpoint()
    uninterrupted = run_unit(plan, unit, source)
    with pytest.raises(InterruptedError, match="second decision"):
        run_unit(plan, unit, source, checkpoint=checkpoint)
    resumed = run_unit(plan, unit, source, checkpoint=checkpoint)
    assert {key: rows for key, rows in uninterrupted.tables.items() if key != "resources"} == {
        key: rows for key, rows in resumed.tables.items() if key != "resources"
    }
