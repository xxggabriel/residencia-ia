"""Generate metric comparison plots for the 5% INSECTS pilot matrix run."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATA_PATH = Path("evidencias/insects-pilot-5pct/detailed_metrics.json")
OUT_DIR = Path("evidencias/insects-pilot-5pct/plots")

DATASETS = [
    ("insects_abrupt_imbalanced", "INSECTS Abrupt Imbalanced (5% = 17,764)"),
    (
        "insects_incremental_abrupt_reoccurring_imbalanced",
        "INSECTS Incremental Abrupt Reoccurring (5% = 22,602)",
    ),
]

STRATEGIES = [
    ("streaming", "none", "stream: none"),
    ("streaming", "online", "stream: online"),
    ("streaming", "drift", "stream: adwin+drift"),
    ("incremental", "none", "inc: none"),
    ("incremental", "online", "inc: online"),
    ("incremental", "drift", "inc: adwin+drift"),
    ("incremental", "cara", "inc: cara"),
    ("incremental", "upf", "inc: upf"),
    ("incremental", "oracle", "inc: oracle"),
]

COLORS = {
    ("streaming", "none"): "#94a3b8",
    ("streaming", "online"): "#38bdf8",
    ("streaming", "drift"): "#0284c7",
    ("incremental", "none"): "#64748b",
    ("incremental", "online"): "#818cf8",
    ("incremental", "drift"): "#4f46e5",
    ("incremental", "cara"): "#f59e0b",
    ("incremental", "upf"): "#10b981",
    ("incremental", "oracle"): "#ef4444",
}


def load_index() -> dict[tuple[str, str, str], dict]:
    rows = json.loads(DATA_PATH.read_text())
    return {(r["dataset"], r["mode"], r["policy"]): r for r in rows}


def _grouped_bars(
    index: dict,
    metrics: list[tuple[str, str, str]],
    title: str,
    out_name: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), constrained_layout=True)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    x = np.arange(len(STRATEGIES))
    width = 0.38

    for ax, (key, label, fmt) in zip(axes.flat, metrics):
        vals_a = [index[(DATASETS[0][0], m, p)]["all_metrics"].get(key) or 0.0 for m, p, _ in STRATEGIES]
        vals_b = [index[(DATASETS[1][0], m, p)]["all_metrics"].get(key) or 0.0 for m, p, _ in STRATEGIES]

        bars_a = ax.bar(x - width / 2, vals_a, width, label=DATASETS[0][1], color="#2563eb", alpha=0.88)
        bars_b = ax.bar(x + width / 2, vals_b, width, label=DATASETS[1][1], color="#ea580c", alpha=0.88)

        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, _, lbl in STRATEGIES], rotation=30, ha="right", fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

        for bar in (*bars_a, *bars_b):
            h = bar.get_height()
            ax.annotate(
                fmt.format(h),
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90 if len(fmt.format(h)) > 5 else 0,
            )

        ymax = max(max(vals_a), max(vals_b), 1e-9)
        ax.set_ylim(0, ymax * 1.18)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(OUT_DIR / out_name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_costs_and_updates(index: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), constrained_layout=True)
    fig.suptitle(
        "INSECTS Pilot (5%) — Scenario Cost, AWS Fargate Cost, Updates & Alarms",
        fontsize=14,
        fontweight="bold",
    )
    x = np.arange(len(STRATEGIES))
    width = 0.38

    specs = [
        ("cost_total", "Scenario Total Cost (units)", "{:.0f}", False),
        ("aws_cost_total_usd", "AWS Fargate Total Cost (USD)", "{:.5f}", False),
        ("updates", "Model Updates (log scale)", "{:.0f}", True),
        ("compute_seconds", "Case Wall Compute Time (s)", "{:.1f}", False),
    ]

    for ax, (key, label, fmt, use_log) in zip(axes.flat, specs):
        vals_a = [index[(DATASETS[0][0], m, p)]["all_metrics"].get(key) or 0.0 for m, p, _ in STRATEGIES]
        vals_b = [index[(DATASETS[1][0], m, p)]["all_metrics"].get(key) or 0.0 for m, p, _ in STRATEGIES]

        plot_a = [max(v, 0.5) if use_log else v for v in vals_a]
        plot_b = [max(v, 0.5) if use_log else v for v in vals_b]

        bars_a = ax.bar(x - width / 2, plot_a, width, label=DATASETS[0][1], color="#2563eb", alpha=0.88)
        bars_b = ax.bar(x + width / 2, plot_b, width, label=DATASETS[1][1], color="#ea580c", alpha=0.88)

        if use_log:
            ax.set_yscale("log")
            ax.set_ylim(0.4, max(max(plot_a), max(plot_b)) * 3.0)
        else:
            ax.set_ylim(0, max(max(vals_a), max(vals_b), 1e-9) * 1.18)

        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, _, lbl in STRATEGIES], rotation=30, ha="right", fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

        for bar, raw in zip((*bars_a, *bars_b), (*vals_a, *vals_b)):
            h = bar.get_height()
            ax.annotate(
                fmt.format(raw),
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
            )

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(OUT_DIR / "03_costs_and_updates.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_window_trajectories(index: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    fig.suptitle(
        "INSECTS Pilot (5%) — Prequential Window Trajectories (Incremental & Streaming)",
        fontsize=14,
        fontweight="bold",
    )

    for col, (ds_key, ds_title) in enumerate(DATASETS):
        for row_idx, (metric_key, metric_label) in enumerate(
            [("accuracy", "Window Accuracy"), ("f1", "Window F1")]
        ):
            ax = axes[row_idx, col]
            for mode, policy, label in STRATEGIES:
                rec = index[(ds_key, mode, policy)]
                wins = rec.get("windows") or []
                xs = [w["end_seq"] for w in wins]
                ys = [w[metric_key] for w in wins]
                ls = "--" if mode == "streaming" else "-"
                lw = 1.6 if mode == "streaming" else 2.0
                ax.plot(
                    xs,
                    ys,
                    linestyle=ls,
                    linewidth=lw,
                    marker="o" if policy in {"cara", "upf", "oracle"} else None,
                    markersize=3.5,
                    color=COLORS[(mode, policy)],
                    label=label,
                    alpha=0.9,
                )
            ax.set_title(f"{ds_title} — {metric_label}", fontsize=10.5, fontweight="bold")
            ax.set_xlabel("Event Sequence (end_seq)")
            ax.set_ylabel(metric_label)
            ax.set_ylim(0.0, 1.02)
            ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.savefig(OUT_DIR / "04_window_trajectories.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    index = load_index()
    _grouped_bars(
        index,
        [
            ("accuracy", "Accuracy", "{:.3f}"),
            ("f1", "F1 Score", "{:.3f}"),
            ("roc_auc", "ROC-AUC", "{:.3f}"),
            ("log_loss", "Log Loss (lower is better)", "{:.3f}"),
        ],
        "INSECTS Pilot (5%) — Predictive Quality Metrics",
        "01_predictive_quality.png",
    )
    _grouped_bars(
        index,
        [
            ("balanced_accuracy", "Balanced Accuracy", "{:.3f}"),
            ("brier", "Brier Score (lower is better)", "{:.3f}"),
            ("ece", "ECE (lower is better)", "{:.3f}"),
            ("cl_average_accuracy", "CL Average Accuracy (probes)", "{:.3f}"),
        ],
        "INSECTS Pilot (5%) — Calibration, Balanced Accuracy & Continual Learning",
        "02_calibration_and_cl.png",
    )
    plot_costs_and_updates(index)
    plot_window_trajectories(index)
    print("Generated plots in", OUT_DIR)


if __name__ == "__main__":
    main()
