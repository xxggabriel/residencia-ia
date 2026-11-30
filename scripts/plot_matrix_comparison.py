"""Generate comparative plots from a consolidated ExperimentMatrix directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
from benchmark_plot_style import BLUE, INK, MUTED, POLICY_COLORS  # noqa: E402


def _apply_clean_style() -> None:
    plt.switch_backend("Agg")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": "#DDE7EC",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 220,
        }
    )


def _label(row: dict) -> str:
    policy = row.get("policy") or "none"
    detector = row.get("detector") or "none"
    mode = row.get("mode") or "streaming"
    base = f"{policy}+{detector}" if detector != "none" else policy
    if row.get("retrospective_reference"):
        base = f"{base}*"
    return f"{base}\n({mode[:3]})"


def _color(row: dict) -> str:
    policy = row.get("policy") or "none"
    if policy == "none":
        return POLICY_COLORS["frozen"]
    return POLICY_COLORS.get(policy, BLUE)


def _load_cases(matrix_dir: Path) -> tuple[dict, list[dict], dict[str, dict]]:
    comparison = json.loads((matrix_dir / "comparison.json").read_text())
    summary = json.loads((matrix_dir / "summary.json").read_text())
    reports: dict[str, dict] = {}
    for row in summary:
        r_path = row.get("report_path")
        if r_path:
            local_p = matrix_dir / "binary" / str(row.get("run_key")) / "report.json"
            target = local_p if local_p.is_file() else Path(r_path)
            if target.is_file():
                reports[row["case"]] = json.loads(target.read_text())
    return comparison, summary, reports


def _sorted_rows(rows: list[dict]) -> list[dict]:
    order = {"streaming_incremental": 0, "batch_retraining": 1, "offline_holdout": 2}
    return sorted(
        rows,
        key=lambda r: (
            order.get(r.get("methodology_group", ""), 9),
            r.get("mode", ""),
            1 if r.get("retrospective_reference") else 0,
            r.get("policy", ""),
        ),
    )


def _save(fig, out_dir: Path, stem: str, fmt: str) -> list[Path]:
    saved = []
    formats = ["png", "svg"] if fmt == "both" else [fmt]
    for ext in formats:
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, format=ext)
        saved.append(path)
    plt.close(fig)
    return saved


def plot_predictive_quality(summary: list[dict], out_dir: Path, stamp: str, fmt: str = "png") -> list[Path]:
    datasets = sorted({r["dataset"] for r in summary})
    fig, axes = plt.subplots(len(datasets), 2, figsize=(14, 4.5 * len(datasets)), squeeze=False)
    for i, ds in enumerate(datasets):
        rows = _sorted_rows([r for r in summary if r["dataset"] == ds and r["status"] == "passed"])
        labels = [_label(r) for r in rows]
        colors = [_color(r) for r in rows]
        x = np.arange(len(rows))
        for j, (metric, title) in enumerate([("accuracy", "Accuracy"), ("f1", "F1-Score")]):
            ax = axes[i, j]
            vals = [float((r.get("metrics") or {}).get(metric) or 0.0) for r in rows]
            bars = ax.bar(x, vals, color=colors, edgecolor="white", linewidth=0.7)
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.01,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=25, ha="right")
            ax.set_ylim(0, min(1.08, max(vals or [1.0]) + 0.12))
            ax.set_title(f"{ds} — {title}")
            ax.grid(axis="y", color="#EEF3F6", linestyle="--", linewidth=0.7)
    fig.suptitle(
        f"INSECTS 5% Parallel Matrix — Predictive Quality (* oracle = retrospective reference) [{stamp}]",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save(fig, out_dir, "01_predictive_quality" if fmt == "png" else "qualidade-preditiva", fmt)


def plot_calibration_and_roc(summary: list[dict], out_dir: Path, stamp: str, fmt: str = "png") -> list[Path]:
    datasets = sorted({r["dataset"] for r in summary})
    fig, axes = plt.subplots(len(datasets), 3, figsize=(16, 4.5 * len(datasets)), squeeze=False)
    for i, ds in enumerate(datasets):
        rows = _sorted_rows([r for r in summary if r["dataset"] == ds and r["status"] == "passed"])
        labels = [_label(r) for r in rows]
        colors = [_color(r) for r in rows]
        x = np.arange(len(rows))
        for j, (metric, title) in enumerate(
            [
                ("roc_auc", "ROC-AUC (higher better)"),
                ("log_loss", "Log Loss (lower better)"),
                ("brier", "Brier Score (lower better)"),
            ]
        ):
            ax = axes[i, j]
            vals = [float((r.get("metrics") or {}).get(metric) or 0.0) for r in rows]
            bars = ax.bar(x, vals, color=colors, edgecolor="white", linewidth=0.7)
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + (0.01 if vals else 0),
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=30, ha="right")
            ax.set_title(f"{ds} — {title}")
            ax.grid(axis="y", color="#EEF3F6", linestyle="--", linewidth=0.7)
    fig.suptitle(
        f"INSECTS 5% Parallel Matrix — Calibration & Ranking (* oracle = retrospective) [{stamp}]",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save(fig, out_dir, "02_calibration_and_cl" if fmt == "png" else "calibracao-e-roc", fmt)


def plot_costs_and_updates(
    summary: list[dict], reports: dict[str, dict], out_dir: Path, stamp: str, fmt: str = "png"
) -> list[Path]:
    datasets = sorted({r["dataset"] for r in summary})
    fig, axes = plt.subplots(len(datasets), 2, figsize=(14, 4.5 * len(datasets)), squeeze=False)
    for i, ds in enumerate(datasets):
        rows = _sorted_rows([r for r in summary if r["dataset"] == ds and r["status"] == "passed"])
        labels = [_label(r) for r in rows]
        colors = [_color(r) for r in rows]
        x = np.arange(len(rows))

        updates = [int((r.get("metrics") or {}).get("updates") or 0) for r in rows]
        wall = [float((reports.get(r["case"]) or {}).get("compute_seconds") or 0.0) for r in rows]

        ax0 = axes[i, 0]
        bars0 = ax0.bar(x, updates, color=colors, edgecolor="white", linewidth=0.7)
        for bar, val in zip(bars0, updates):
            ax0.text(bar.get_x() + bar.get_width() / 2, val, str(val), ha="center", va="bottom", fontsize=7.5)
        ax0.set_xticks(x)
        ax0.set_xticklabels(labels, rotation=25, ha="right")
        ax0.set_title(f"{ds} — Model Updates / Retrains")
        ax0.grid(axis="y", color="#EEF3F6", linestyle="--", linewidth=0.7)

        ax1 = axes[i, 1]
        bars1 = ax1.bar(x, wall, color=colors, edgecolor="white", linewidth=0.7)
        for bar, val in zip(bars1, wall):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val,
                f"{val:.1f}s",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=25, ha="right")
        ax1.set_title(f"{ds} — Compute Time (seconds)")
        ax1.grid(axis="y", color="#EEF3F6", linestyle="--", linewidth=0.7)

    fig.suptitle(
        f"INSECTS 5% Parallel Matrix — Adaptation Frequency & Compute Cost [{stamp}]",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save(fig, out_dir, "03_costs_and_updates" if fmt == "png" else "custos-e-atualizacoes", fmt)


def plot_window_trajectories(
    summary: list[dict], reports: dict[str, dict], out_dir: Path, stamp: str, fmt: str = "png"
) -> list[Path]:
    datasets = sorted({r["dataset"] for r in summary})
    fig, axes = plt.subplots(len(datasets), 2, figsize=(15, 4.8 * len(datasets)), squeeze=False)
    for i, ds in enumerate(datasets):
        for j, (group, title) in enumerate(
            [
                ("streaming_incremental", "Streaming & Incremental (post-warmup)"),
                ("batch_retraining", "Batch Retraining (CARA / UPF / Oracle*)"),
            ]
        ):
            ax = axes[i, j]
            rows = _sorted_rows(
                [
                    r
                    for r in summary
                    if r["dataset"] == ds and r["status"] == "passed" and r.get("methodology_group") == group
                ]
            )
            for row in rows:
                rep = reports.get(row["case"]) or {}
                windows = rep.get("windows") or []
                if not windows:
                    continue
                xs = [w["end_seq"] for w in windows]
                ys = [w["accuracy"] for w in windows]
                lbl = f"{row['policy']} ({row['mode'][:3]})"
                if row.get("retrospective_reference"):
                    lbl += "*"
                ls = "--" if row["mode"] == "streaming" else "-"
                ax.plot(xs, ys, label=lbl, color=_color(row), linestyle=ls, linewidth=1.6, alpha=0.9)
            ax.set_title(f"{ds} — {title}")
            ax.set_xlabel("Event sequence")
            ax.set_ylabel("Window accuracy")
            ax.set_ylim(0.4, 1.02)
            ax.grid(color="#EEF3F6", linestyle="--", linewidth=0.7)
            ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.85)
    fig.suptitle(
        f"INSECTS 5% Parallel Matrix — Prequential Accuracy Trajectories [{stamp}]",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save(fig, out_dir, "04_window_trajectories" if fmt == "png" else "trajetorias-prequenciais", fmt)


def plot_continual_learning(summary: list[dict], out_dir: Path, stamp: str, fmt: str = "png") -> list[Path]:
    datasets = sorted({r["dataset"] for r in summary})
    fig, axes = plt.subplots(len(datasets), 2, figsize=(14, 4.5 * len(datasets)), squeeze=False)
    for i, ds in enumerate(datasets):
        rows = _sorted_rows([r for r in summary if r["dataset"] == ds and r["status"] == "passed"])
        labels = [_label(r) for r in rows]
        colors = [_color(r) for r in rows]
        x = np.arange(len(rows))
        for j, (metric, title) in enumerate(
            [
                ("retention_final_mean_accuracy", "Retention Mean Accuracy (higher better)"),
                ("cl_forgetting", "Continual Forgetting (lower better)"),
            ]
        ):
            ax = axes[i, j]
            vals = [float((r.get("cl_metrics") or {}).get(metric) or 0.0) for r in rows]
            bars = ax.bar(x, vals, color=colors, edgecolor="white", linewidth=0.7)
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + (0.005 if val >= 0 else -0.012),
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=25, ha="right")
            ax.set_title(f"{ds} — {title}")
            ax.grid(axis="y", color="#EEF3F6", linestyle="--", linewidth=0.7)
    fig.suptitle(
        f"INSECTS Full Matrix — Continual Learning & Retention (* oracle = retrospective) [{stamp}]",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    stem = "05_continual_learning" if fmt == "png" else "continual-learning-e-retencao"
    return _save(fig, out_dir, stem, fmt)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate comparative plots for a consolidated matrix.")
    parser.add_argument("--matrix-dir", default="evidencias/insects-pilot-5pct/latest")
    parser.add_argument("--out-dir", default="evidencias/insects-pilot-5pct/plots")
    parser.add_argument("--format", choices=["png", "svg", "both"], default="png")
    args = parser.parse_args()

    _apply_clean_style()
    matrix_dir = Path(args.matrix_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comparison, summary, reports = _load_cases(matrix_dir)
    stamp = comparison.get("execution_stamp", "unknown")

    paths = [
        *plot_predictive_quality(summary, out_dir, stamp, args.format),
        *plot_calibration_and_roc(summary, out_dir, stamp, args.format),
        *plot_costs_and_updates(summary, reports, out_dir, stamp, args.format),
        *plot_window_trajectories(summary, reports, out_dir, stamp, args.format),
        *plot_continual_learning(summary, out_dir, stamp, args.format),
    ]
    print(json.dumps({"generated": [str(p) for p in paths], "stamp": stamp}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
