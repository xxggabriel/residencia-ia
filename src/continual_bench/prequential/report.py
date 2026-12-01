"""Regenerate prequential tables and figures exclusively from immutable evidence."""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from continual_bench.infrastructure.object_store import json_bytes, sha256_bytes

from .artifacts import SCHEMA, download_ref, read_manifest, table_schemas

_METRICS = (
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "balanced_accuracy",
    "log_loss",
    "brier",
    "average_precision",
    "roc_auc",
    "mean_batch_macro_f1",
)
_FORMATS = ("png", "pdf", "svg")
_EXPORTS = (
    "batches",
    "versions",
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


def read_rows(store, receipt, name):
    """Stream rows from a selected receipt; reject incompatible or corrupt Parquet."""
    from pyarrow.parquet import ParquetFile

    descriptor = receipt["tables"].get(name)
    if descriptor is None:
        return
    schema = table_schemas()[name]
    with TemporaryDirectory(prefix="prequential-read-") as work:
        for part in descriptor["parts"]:
            path = download_ref(store, part, Path(work) / "table.parquet")
            parquet = ParquetFile(path)
            if (
                not parquet.schema_arrow.equals(schema)
                or parquet.schema_arrow.metadata != schema.metadata
                or parquet.metadata.num_rows != part["rows"]
            ):
                raise ValueError(f"unexpected Parquet schema or row count: {part['key']}")
            for batch in parquet.iter_batches():
                for row in batch.to_pylist():
                    extras = json.loads(row.pop("payload_json") or "{}")
                    yield {**row, **extras}


def _csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w", newline="", encoding="utf-8") as output:
        if fields:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def _save(plt, figure, output, name):
    figure.tight_layout()
    for extension in _FORMATS:
        metadata = {"CreationDate": None, "ModDate": None} if extension == "pdf" else {}
        if extension == "svg":
            metadata["Date"] = None
        figure.savefig(output / f"{name}.{extension}", dpi=150, metadata=metadata)
    plt.close(figure)


def _timeline(plt, output, alarms, decisions, changes, clock):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    detectors = {"adwin": 0, "ddm": 1}
    actions = sorted({row["action"] or "manter" for row in alarms})
    for index, action in enumerate(actions):
        for warning in (False, True):
            group = [
                row
                for row in alarms
                if (row["action"] or "manter") == action and (row.get("kind") == "warning") == warning
            ]
            if group:
                ax.scatter(
                    [row["released_at"] for row in group],
                    [detectors[row["detector"].lower()] for row in group],
                    color=f"C{index % 10}",
                    marker="x" if warning else "o",
                    s=22,
                    label=f"{action} (aviso)" if warning else action,
                )
    promotions = [row["effective_from"] for row in decisions if row.get("promoted_version") is not None]
    if promotions:
        ax.scatter(promotions, [2] * len(promotions), color="#172554", marker="v", s=21, label="Promoção")
    for index, change in enumerate(changes):
        ax.axvline(change, color="#52525b", ls="--", lw=0.9, label="Drift anotado" if index == 0 else None)
    ax.set_yticks([0, 1, 2], ["ADWIN", "DDM", "Vigência"])
    ax.set_ylim(-0.4, 2.4)
    ax.set_xlabel(f"Relógio de liberação e ativação ({clock})")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", ncol=3, fontsize=7)
    _save(plt, fig, output, "alarmes-e-acoes")


def _confusions(plt, output, rows, classes):
    import numpy as np

    if not rows:
        return
    counts = np.zeros((len(classes), len(classes)), dtype=np.int64)
    for row in rows:
        counts[row["label"], row["prediction"]] += row["count"]
    support = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(counts, support, out=np.full_like(counts, np.nan, dtype=float), where=support != 0)
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    for axis, matrix, title in zip(
        axs, (counts, normalized), ("Contagem", "Proporção por classe"), strict=True
    ):
        image = axis.imshow(matrix, cmap="Blues")
        fig.colorbar(image, ax=axis, shrink=0.72)
        axis.set_title(title)
        axis.set_xticks(range(len(classes)), classes, rotation=40, ha="right")
        axis.set_yticks(range(len(classes)), classes)
        axis.set_xlabel("Predição")
        axis.set_ylabel("Rótulo")
    _save(plt, fig, output, "confusao")


def _replay(plt, output, rows, batches, versions):
    import numpy as np

    if not rows:
        return
    batch_ids = {
        row["batch"]: index for index, row in enumerate(sorted(batches, key=lambda row: row["start"]))
    }
    version_ids = {
        row["version"]: index
        for index, row in enumerate(sorted(versions, key=lambda row: (row["emitted_at"], row["version"])))
    }
    width, height = min(280, len(batch_ids)), min(280, len(version_ids))
    sums, weights = np.zeros((height, width)), np.zeros((height, width))
    starts = {row["batch"]: row["start"] for row in batches}
    emitted = {row["version"]: row["emitted_at"] for row in versions}
    ages = defaultdict(lambda: [0.0, 0, 0])
    for row in rows:
        version, batch, support = row["version"], row["batch"], row["support"]
        x = batch_ids[batch] * width // len(batch_ids)
        y = version_ids[version] * height // len(version_ids)
        sums[y, x] += row["accuracy"] * support
        weights[y, x] += support
        age = starts[batch] - emitted[version] - 1
        ages[age][0] += row["accuracy"] * support
        ages[age][1] += support
        ages[age][2] += 1
    matrix = np.divide(sums, weights, out=np.full_like(sums, np.nan), where=weights != 0)
    age_rows = [
        {"age_rows": age, "accuracy": correct / support, "support": support, "pairs": count}
        for age, (correct, support, count) in sorted(ages.items())
    ]
    _csv(output / "dados" / "idade-do-modelo.csv", age_rows)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    image = ax.imshow(
        matrix,
        vmin=0,
        vmax=1,
        aspect="auto",
        origin="lower",
        extent=(0, len(batch_ids), 0, len(version_ids)),
        cmap="viridis",
        interpolation="nearest",
    )
    fig.colorbar(image, ax=ax, label="Acurácia")
    ax.set(xlabel="Posição do lote", ylabel="Posição da versão")
    _save(plt, fig, output, "replay")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot([row["age_rows"] for row in age_rows], [row["accuracy"] for row in age_rows], marker=".", ms=3)
    ax.set(
        xlabel="Eventos entre emissão da versão e início do lote", ylabel="Acurácia ponderada pelo suporte"
    )
    _save(plt, fig, output, "idade-do-modelo")


def _retention(plt, output, rows):
    if not rows:
        return
    grouped = defaultdict(list)
    for row in rows:
        if row.get("accuracy") is not None:
            grouped[row["cohort"]].append((row["version"], row["accuracy"]))
    if not grouped:
        return
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for cohort, pairs in grouped.items():
        x, y = zip(*sorted(pairs), strict=True)
        ax.plot(x, y, marker=".", ms=3, label=cohort)
    ax.set(xlabel="Versão", ylabel="Acurácia na coorte reservada")
    ax.legend()
    _save(plt, fig, output, "retencao")


def _cost_points(unit, rows):
    """Take the diagonal for a trajectory intentionally built at a requested alpha."""
    points = []
    for row in rows:
        if row.get("alpha") is None or row.get("cost") is None:
            continue
        if unit.get("alpha") is not None and not math.isclose(unit["alpha"], row["alpha"]):
            continue
        if row.get("scenario"):
            scenarios = [("cost", row["scenario"])]
        else:
            scenarios = [
                ("cost", "primary"),
                ("event_weighted_cost", "event_weighted"),
                ("weighted_fine_tune_cost", "weighted_fine_tune"),
            ]
        for field, scenario in scenarios:
            if row.get(field) is not None:
                points.append(
                    {
                        "policy": unit["policy"],
                        "seed": unit["seed"],
                        "alpha": row["alpha"],
                        "scenario": scenario,
                        "alpha_scope": row.get("alpha_scope") or unit.get("alpha_scope") or "sweep",
                        "within_sweep_domain": row.get("within_sweep_domain"),
                        "value": row[field],
                    }
                )
    return points


def _costs(plt, output, rows, grid):
    sweep = [row for row in rows if row["alpha_scope"] == "sweep"]
    if not sweep:
        return []
    grouped = defaultdict(dict)
    for row in sweep:
        grouped[row["scenario"], row["policy"], row["seed"]][row["alpha"]] = row["value"]
    aucs = []
    for scenario in sorted({key[0] for key in grouped}):
        fig, ax = plt.subplots(figsize=(8, 4.4))
        policies = sorted({key[1] for key in grouped if key[0] == scenario})
        for index, policy in enumerate(policies):
            color = f"C{index % 10}"
            for seed in sorted({key[2] for key in grouped if key[:2] == (scenario, policy)}):
                pairs = sorted(grouped[scenario, policy, seed].items())
                x, y = zip(*pairs, strict=True)
                ax.plot(x, y, color=color, alpha=0.65, marker=".", ms=3, label=policy if seed == 42 else None)
                area = math.fsum(
                    (right[0] - left[0]) * (right[1] + left[1]) / 2 for left, right in zip(pairs, pairs[1:])
                )
                aucs.append(
                    {
                        "model": sweep[0]["model"],
                        "scenario": scenario,
                        "policy": policy,
                        "seed": seed,
                        "alpha_min": x[0],
                        "alpha_max": x[-1],
                        "points": len(x),
                        "cost_auc_raw": area,
                        "degenerate_auc": len(x) == 1,
                        "planned_points": len(grid) or None,
                        "grid_complete": tuple(grid) == x,
                    }
                )
        ax.set(xlabel="Preço relativo α", ylabel="Custo relativo da política")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, ncol=2)
        _save(plt, fig, output, f"custo-{scenario}")
    return aucs


def _comparison_rows(unit, cohort, resources):
    ident = {name: unit[name] for name in ("dataset", "revision", "protocol", "model", "policy", "seed")}
    ident["alpha"] = unit.get("alpha")
    ident["alpha_scope"] = unit.get("alpha_scope")
    rows = [
        {**ident, "metric": name, "unit": "nats" if name == "log_loss" else "ratio", "value": cohort[name]}
        for name in _METRICS
        if cohort.get(name) is not None
    ]
    for row in resources:
        if row.get("metric") and row.get("value") is not None:
            rows.append({**ident, "metric": row["metric"], "unit": row["unit"], "value": row["value"]})
    return rows


def _comparisons(rows):
    key_fields = (
        "dataset",
        "revision",
        "protocol",
        "model",
        "policy",
        "alpha",
        "alpha_scope",
        "metric",
        "unit",
    )
    groups, frozen = defaultdict(list), {}
    for row in rows:
        key = tuple(row[name] for name in key_fields)
        groups[key].append((row["seed"], row["value"]))
        if row["policy"] == "frozen":
            frozen[key[:4], key[-2:], row["seed"]] = row["value"]
    summary, differences = [], []
    for key, values in groups.items():
        base = dict(zip(key_fields, key, strict=True))
        scores, deltas = [], []
        for seed, value in sorted(values):
            scores.append(value)
            counterpart = frozen.get((key[:4], key[-2:], seed))
            if counterpart is not None:
                delta = value - counterpart
                deltas.append(delta)
                differences.append(
                    {**base, "seed": seed, "value": value, "frozen": counterpart, "delta": delta}
                )
        summary.append(
            {
                **base,
                "n": len(scores),
                "mean": statistics.fmean(scores),
                "sample_sd": statistics.stdev(scores) if len(scores) > 1 else None,
                "n_paired": len(deltas),
                "paired_mean": statistics.fmean(deltas) if deltas else None,
                "paired_sample_sd": statistics.stdev(deltas) if len(deltas) > 1 else None,
            }
        )
    return summary, differences


def _bars(plt, output, rows, model, metric, alphas):
    operational = {
        row["policy"]
        for row in rows
        if row["model"] == model and row["metric"] == metric and row["alpha_scope"] == "operational"
    }
    selected = [
        row
        for row in rows
        if row["model"] == model
        and row["metric"] == metric
        and (
            row["alpha"] is None
            or row["alpha_scope"] == "operational"
            or (
                row["policy"] not in operational
                and row["alpha_scope"] != "sensitivity"
                and row["alpha"] == alphas
            )
        )
    ]
    if not selected:
        return
    policy_data = defaultdict(list)
    for row in selected:
        policy_data[row["policy"]].append((row["seed"], row["value"]))
    labels = sorted(policy_data)
    fig, ax = plt.subplots(figsize=(max(7, 0.64 * len(labels)), 4.8))
    for index, label in enumerate(labels):
        points = sorted(policy_data[label])
        values = [value for _, value in points]
        ax.bar(
            index,
            statistics.fmean(values),
            color="#cae3ed",
            zorder=1,
            yerr=statistics.stdev(values) if len(values) > 1 else None,
            capsize=3,
        )
        for seed, value in points:
            ax.scatter(
                index + (seed - 43) * 0.11,
                value,
                color=f"C{seed - 42}",
                s=18,
                zorder=2,
                label=str(seed) if index == 0 else None,
            )
    ax.set_xticks(range(len(labels)), labels, rotation=42, ha="right")
    ax.set_ylabel(f"{metric} ({selected[0]['unit']})")
    ax.legend(title="Seed", fontsize=7)
    _save(plt, fig, output, metric)


def _detection(alarms, batches, dataset):
    from continual_bench.evaluation.tracking import detector_metrics

    tolerance = dataset.get("drift_match_tolerance") or (dataset.get("drift_annotations") or {}).get(
        "tolerance_events"
    )
    points = dataset.get("changepoints")
    if not tolerance or not points:
        return {}
    end = max(row["end"] for row in batches)
    evaluated = sum(row["support"] for row in batches)
    return {
        detector: detector_metrics(
            {
                "dataset": {"changepoints": [point for point in points if point < end]},
                "config": {"detector": {"name": detector}, "dataset": {"epoch": 0}},
                "observed": end,
                "metrics": {"n": evaluated},
                "alarms": [
                    {"seq": row["sequence"], "released_at": row["released_at"]}
                    for row in alarms
                    if row["detector"].lower() == detector and row.get("kind") != "warning"
                ],
            },
            {"detection_window": tolerance},
        )[:2]
        for detector in ("adwin", "ddm")
    }


def _receipt_from_final(store, final_ref, unit_id, plan_ref):
    final = read_manifest(store, final_ref)
    if final["kind"] != "unit" or final["plan"] != plan_ref or final["unit"]["id"] != unit_id:
        raise ValueError(f"invalid selected unit lineage: {unit_id}")
    receipt = read_manifest(store, final["selected_attempt"])
    if (
        receipt["kind"] != "attempt"
        or receipt["unit"] != final["unit"]
        or receipt["scientific_sha256"] != final["scientific_sha256"]
        or receipt["plan"] != plan_ref
    ):
        raise ValueError(f"invalid selected attempt lineage: {unit_id}")
    return receipt


def generate_report(store, final_key, output_dir):
    """Produce seed plots, paired tables and immutable provenance from the selected attempts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams["svg.hashsalt"] = SCHEMA
    final = read_manifest(store, final_key)
    if final["schema"] != SCHEMA or final["kind"] != "campaign":
        raise ValueError("report input must be a prequential campaign manifest")
    plan = read_manifest(store, final["plan"])
    dataset = plan["config"]["dataset"]
    grid = plan.get("cost_grid", {}).get("alphas") or []
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    comparisons, cost_points, distinct = [], defaultdict(list), defaultdict(set)
    detections = {}
    for unit_id, ref in sorted(final["units"].items()):
        receipt = _receipt_from_final(store, ref, unit_id, final["plan"])
        unit = receipt["unit"]
        path = output / "trajetorias" / unit_id
        path.mkdir(parents=True, exist_ok=True)
        tables = {name: list(read_rows(store, receipt, name)) for name in _EXPORTS}
        for name, rows in tables.items():
            _csv(path / "dados" / f"{name}.csv", rows)
        cohorts = [row for row in tables["metrics"] if row["batch"] is None and row["cohort"] == "factual"]
        if len(cohorts) != 1:
            raise ValueError(f"expected one factual metrics row for {unit_id}")
        comparisons.extend(_comparison_rows(unit, cohorts[0], tables["resources"]))
        cost_points[unit["model"]].extend(
            {**row, "model": unit["model"], "planned_points": len(grid) or None}
            for row in _cost_points(unit, tables["costs"])
        )
        distinct[(unit["model"], unit["policy"], unit.get("alpha"), unit.get("alpha_scope"))].add(
            (
                receipt["tables"]["factual"]["scientific_sha256"],
                sha256_bytes(
                    json_bytes(
                        [
                            [
                                decision[key]
                                for key in ("batch", "cutoff", "action", "promoted_version", "effective_from")
                            ]
                            for decision in tables["decisions"]
                        ]
                    )
                ),
            )
        )
        changes = dataset.get("changepoints", [])
        _timeline(
            plt, path, tables["alarms"], tables["decisions"], changes, dataset.get("time_unit", "eventos")
        )
        confusions = [
            row
            for row in tables["confusions"]
            if row["batch"] is None and row["version"] is None and row["cohort"] == "factual"
        ]
        _confusions(plt, path, confusions, dataset["classes"])
        _replay(plt, path, tables["replay"], tables["batches"], tables["versions"])
        _retention(plt, path, tables["retention"])
        detections[unit_id] = _detection(tables["alarms"], tables["batches"], dataset)
    aggregate, differences = _comparisons(comparisons)
    _csv(output / "dados" / "por-seed.csv", comparisons)
    _csv(output / "dados" / "comparacoes.csv", aggregate)
    _csv(output / "dados" / "diferencas-pareadas.csv", differences)
    default_alpha = grid[0] if grid else None
    configured_alpha = plan.get("config", {}).get("cost", {}).get("operational_alpha")
    target_alpha = default_alpha if configured_alpha is None else configured_alpha
    display_alpha = min(grid, key=lambda price: abs(price - target_alpha)) if grid else None
    aucs = []
    for model in sorted({row["model"] for row in comparisons}):
        path = output / "comparacoes" / model
        path.mkdir(parents=True, exist_ok=True)
        for metric in (
            "accuracy",
            "macro_f1",
            "runtime_seconds",
            "wall_seconds",
            "peak_rss",
            "peak_rss_bytes",
            "full_fits",
            "full_retrains",
        ):
            _bars(plt, path, comparisons, model, metric, display_alpha)
        _csv(path / "dados" / "pontos-custo.csv", cost_points[model])
        aucs.extend(_costs(plt, path, cost_points[model], grid))
    _csv(output / "dados" / "auc-custo.csv", aucs)
    auc_comparisons = [
        {
            "dataset": dataset["name"],
            "revision": dataset["revision"],
            "protocol": "prequential",
            "model": row["model"],
            "policy": row["policy"],
            "alpha": None,
            "alpha_scope": "sweep",
            "seed": row["seed"],
            "metric": f"raw_cost_auc_{row['scenario']}",
            "unit": "relative_cost_times_alpha",
            "value": row["cost_auc_raw"],
        }
        for row in aucs
        if row["grid_complete"] and not row["degenerate_auc"]
    ]
    auc_summary, auc_differences = _comparisons(auc_comparisons)
    _csv(output / "dados" / "auc-custo-resumo.csv", auc_summary)
    _csv(output / "dados" / "auc-custo-diferencas-pareadas.csv", auc_differences)
    _csv(
        output / "dados" / "trajetorias-distintas.csv",
        [
            {
                "model": key[0],
                "policy": key[1],
                "alpha": key[2],
                "alpha_scope": key[3],
                "distinct": len(signatures),
            }
            for key, signatures in distinct.items()
        ],
    )
    (output / "dados" / "deteccao.json").write_bytes(json_bytes(detections))
    summary = {
        "schema": SCHEMA,
        "campaign_id": final["campaign_id"],
        "plan": final["plan"],
        "coverage": {key: final[key] for key in ("complete", "succeeded", "total", "missing", "invalid")},
        "source_manifest": final_key,
        "display_alpha_sweep": display_alpha,
        "configured_operational_alpha": configured_alpha,
        "resolved_alpha_grid": grid,
        "class_vocabulary": dataset["classes"],
    }
    (output / "relatorio.json").write_bytes(json_bytes(summary))
    status = "Completa" if final["complete"] else "Parcial"
    report = (
        f"# Benchmark prequential de {dataset['name']}\n\n"
        f"Cobertura {status.lower()}, com {final['succeeded']} de {final['total']} "
        "trajetórias verificadas.\n\n"
        "As diferenças pareadas usam o braço congelado do mesmo modelo e seed. "
        "O desvio padrão usa a fórmula amostral. As barras usam o preço operacional quando "
        f"a política tem esse braço. O preço exibido nos demais braços da grade é α = {display_alpha}. "
        "O domínio completo está nas tabelas de custo.\n\n"
        "Os gráficos por trajetória incluem alarmes e ações, confusão e replay estritamente futuro. "
        "Retenção aparece quando há coorte reservada. Os custos de infraestrutura e o preço relativo "
        "são registrados em conjuntos distintos.\n"
    )
    (output / "README.md").write_text(report, encoding="utf-8")
    return summary
