"""Generate all notebook-style publication figures from evidencias/homelab into evidencias/plots."""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))

from benchmark_plot_style import (  # noqa: E402
    BLUE,
    GRID,
    INK,
    MUTED,
    ORANGE,
    POLICY_COLORS,
    TEAL,
    apply_style,
    decorate,
    export_bundle,
)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

HOMELAB_DIR = ROOT / "evidencias/homelab"
OUT_DIR = ROOT / "evidencias/plots"

DATASET_INFO = [
    ("cara-electricity", "upf-electricity", "electricity", "Electricity"),
    ("cara-airlines", "upf-airlines", "airlines", "Airlines"),
    ("cara-insects-abrupt", "upf-insects-abrupt", "insects_abrupt_imbalanced", "INSECTS abrupto"),
    (
        "cara-insects-reoccurring",
        "upf-insects-reoccurring",
        "insects_incremental_abrupt_reoccurring_imbalanced",
        "INSECTS recorrente",
    ),
]

LABELS = {
    "cara": "CARA-T",
    "cara_cumulative": "CARA-CT",
    "cara_periodic": "CARA-P",
    "upf": "UPF",
    "frozen": "Congelado",
    "oracle": "Oracle",
    "oracle_staleness": "Oracle",
    "markov": "Markov",
    "adwin": "ADWIN",
    "ddm": "DDM",
    "adwin_5": "ADWIN δ=0,05",
    "adwin_50": "ADWIN δ=0,50",
    "fhddm_5": "FHDDM δ=0,05",
    "fhddm_50": "FHDDM δ=0,50",
    "kswin_5": "KSWIN α=0,05",
    "kswin_50": "KSWIN α=0,50",
}

EXTRA_COLORS = {
    "cara_cumulative": "#3D85A7",
    "cara_periodic": "#A55A83",
    "adwin_5": "#087F78",
    "adwin_50": "#335671",
    "fhddm_5": "#C39327",
    "fhddm_50": "#8A762B",
    "kswin_5": "#608AAB",
    "kswin_50": "#7D594E",
}

LINESTYLES = {
    "cara": "-",
    "cara_cumulative": "-.",
    "cara_periodic": ":",
    "upf": "-",
    "frozen": ":",
    "oracle": "--",
    "oracle_staleness": "--",
    "markov": "-.",
    "adwin": "--",
    "ddm": ":",
    "adwin_5": "--",
    "adwin_50": ":",
    "fhddm_5": "-.",
    "fhddm_50": ":",
    "kswin_5": "--",
    "kswin_50": ":",
}

METRIC_META = {
    "cost": ("Custo combinado", "Custo"),
    "strategy_cost": ("Custo da estratégia", "Custo"),
    "strategy_scpe": ("SCPE (%)", "SCPE (%)"),
    "average_accuracy": ("Acurácia média", "Acurácia"),
    "retrains": ("Retreinamentos", "Retreinos"),
    "combined_cost_auc": ("AUC do custo combinado", "AUC do custo"),
}


def _color(policy: str) -> str:
    return POLICY_COLORS.get(policy, EXTRA_COLORS.get(policy, MUTED))


def _label(policy: str) -> str:
    return LABELS.get(policy, policy)


def _read_notebook_gz(path: Path) -> dict:
    raw = path.read_bytes()
    data = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    return data[0]


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _summary_lookup(path: Path) -> dict[tuple[str, str, str], tuple[float, float]]:
    table = {}
    for r in _read_csv(path):
        mean = float(r["mean"])
        std = float(r["std"]) if r.get("std") not in (None, "") else 0.0
        table[(r["policy"], r["regime"], r["metric"])] = (mean, std)
    return table


def _plot_curve_pair(
    record: dict,
    metrics: tuple[str, ...],
    protocol: str,
    dataset_label: str,
    show_title: bool,
    show_footer: bool,
    part: int,
):
    n_panels = len(metrics)
    height = 5.6 if n_panels == 2 else 4.1
    fig, axes = plt.subplots(n_panels, 1, figsize=(6.2, height), sharex=True)
    if n_panels == 1:
        axes = [axes]
    fig.subplots_adjust(
        left=0.14,
        right=0.97,
        top=0.82 if show_title else 0.94,
        bottom=0.28 if show_footer else 0.21,
        hspace=0.32,
    )

    grid_vals = np.asarray(record["grid_values"], dtype=float)
    policies = record["policies"]
    xlabel = "Preço κ (CARA)" if protocol == "cara" else "Preço α (UPF)"

    for ax, metric in zip(axes, metrics, strict=True):
        title_m, ylabel = METRIC_META[metric]
        ax.set_title(title_m, loc="left", fontsize=11, fontweight="bold", pad=5)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for pol, pdata in policies.items():
            vals = pdata["mean"].get(metric)
            if vals is None:
                continue
            y = np.asarray([float(v) if v is not None else np.nan for v in vals], dtype=float)
            ax.plot(
                grid_vals,
                y,
                color=_color(pol),
                linestyle=LINESTYLES.get(pol, "-"),
                linewidth=1.5 if pol in ("cara", "upf", "oracle", "oracle_staleness") else 1.1,
                label=_label(pol),
                alpha=0.95 if pol in ("cara", "upf", "oracle", "oracle_staleness", "frozen") else 0.78,
            )
        ax.set_ylabel(ylabel, fontsize=11)
        ax.yaxis.set_major_locator(MaxNLocator(4))

    axes[-1].set_xlabel(xlabel, fontsize=11)
    axes[-1].xaxis.set_major_locator(MaxNLocator(5))

    handles, labels = axes[0].get_legend_handles_labels()
    ncol = 4 if len(handles) <= 8 else 4
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.085 if show_footer else 0.02),
        ncol=ncol,
        frameon=False,
        fontsize=11,
        columnspacing=0.8,
        handlelength=1.4,
        handletextpad=0.3,
        labelspacing=0.25,
    )

    proto_name = "CARA" if protocol == "cara" else "UPF"
    title = f"Protocolo {proto_name} — {dataset_label} (parte {part})"
    caption = f"Curvas médias nas seeds 41, 42 e 43 para {dataset_label} no protocolo {proto_name}."
    return decorate(
        fig,
        title,
        caption,
        show_title=show_title,
        show_footer=show_footer,
        footer="Média das seeds 41, 42 e 43.",
    )


def _plot_trajectory(traj_path: Path, dataset_label: str, show_title: bool, show_footer: bool):
    data = json.loads(traj_path.read_text(encoding="utf-8"))
    policies = data["policies"]
    fig, ax = plt.subplots(figsize=(6.2, 4.1))
    fig.subplots_adjust(
        left=0.14,
        right=0.97,
        top=0.80 if show_title else 0.93,
        bottom=0.29 if show_footer else 0.22,
    )
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for pol, pdata in policies.items():
        batches = np.asarray([row["batch_index"] for row in pdata], dtype=float)
        acc = np.asarray([row["accuracy"] for row in pdata], dtype=float)
        ax.plot(
            batches,
            acc,
            color=_color(pol),
            linestyle=LINESTYLES.get(pol, "-"),
            linewidth=1.6 if pol in ("cara", "adwin") else 1.2,
            label=_label(pol),
        )
    ax.set_xlabel("Lote", fontsize=11)
    ax.set_ylabel("Acurácia", fontsize=11)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.085 if show_footer else 0.02),
        ncol=3,
        frameon=False,
        fontsize=11,
        columnspacing=1.0,
        handlelength=1.5,
    )
    title = f"Trajetória de acurácia por lote — {dataset_label}"
    caption = f"Acurácia média por lote (seeds 41, 42 e 43) para {dataset_label} no protocolo CARA."
    return decorate(
        fig,
        title,
        caption,
        show_title=show_title,
        show_footer=show_footer,
        footer="Média por lote nas seeds 41, 42 e 43.",
    )


def _plot_upf_auc(show_title: bool, show_footer: bool):
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 6.0), sharey=True)
    fig.subplots_adjust(
        left=0.22,
        right=0.97,
        top=0.83 if show_title else 0.93,
        bottom=0.14 if show_footer else 0.08,
        hspace=0.40,
        wspace=0.14,
    )
    focus_pols = [
        "oracle",
        "upf",
        "cara",
        "cara_cumulative",
        "cara_periodic",
        "adwin_5",
        "fhddm_5",
        "kswin_5",
    ]
    for ax, (_, upf_dir, _, dlabel) in zip(axes.flat, DATASET_INFO, strict=True):
        tbl = _summary_lookup(HOMELAB_DIR / upf_dir / "aggregate_summary.csv")
        pols = [p for p in reversed(focus_pols) if (p, "price_grid", "combined_cost_auc") in tbl]
        y_pos = np.arange(len(pols))
        means = [tbl[(p, "price_grid", "combined_cost_auc")][0] for p in pols]
        stds = [tbl[(p, "price_grid", "combined_cost_auc")][1] for p in pols]
        colors = [_color(p) for p in pols]
        ax.barh(
            y_pos, means, xerr=stds, color=colors, height=0.65, error_kw={"elinewidth": 1.0, "ecolor": INK}
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels([_label(p) for p in pols], fontsize=11)
        ax.set_title(dlabel, loc="left", fontsize=11, fontweight="bold", pad=5)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(3))
    axes[1, 0].set_xlabel("AUC do custo", fontsize=11)
    axes[1, 1].set_xlabel("AUC do custo", fontsize=11)
    return decorate(
        fig,
        "UPF — AUC do custo combinado nos 4 datasets",
        "AUC do custo combinado (média ± DP amostral, seeds 41, 42 e 43) nos quatro fluxos.",
        show_title=show_title,
        show_footer=show_footer,
        footer="Média ± DP amostral (n=3 seeds). Menor AUC indica menor custo.",
    )


def _plot_cara_summary(show_title: bool, show_footer: bool):
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 6.0), sharey=True)
    fig.subplots_adjust(
        left=0.22,
        right=0.97,
        top=0.83 if show_title else 0.93,
        bottom=0.14 if show_footer else 0.08,
        hspace=0.40,
        wspace=0.14,
    )
    focus_pols = ["cara", "cara_cumulative", "cara_periodic", "markov", "frozen", "adwin", "ddm"]
    for ax, (cara_dir, _, _, dlabel) in zip(axes.flat, DATASET_INFO, strict=True):
        tbl = _summary_lookup(HOMELAB_DIR / cara_dir / "benchmark_summary.csv")
        pols = [p for p in reversed(focus_pols) if (p, "price_grid", "strategy_scpe") in tbl]
        y_pos = np.arange(len(pols))
        means = [tbl[(p, "price_grid", "strategy_scpe")][0] for p in pols]
        stds = [tbl[(p, "price_grid", "strategy_scpe")][1] for p in pols]
        colors = [_color(p) for p in pols]
        ax.barh(
            y_pos, means, xerr=stds, color=colors, height=0.65, error_kw={"elinewidth": 1.0, "ecolor": INK}
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels([_label(p) for p in pols], fontsize=11)
        ax.set_title(dlabel, loc="left", fontsize=11, fontweight="bold", pad=5)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(3))
    axes[1, 0].set_xlabel("SCPE (%)", fontsize=11)
    axes[1, 1].set_xlabel("SCPE (%)", fontsize=11)
    return decorate(
        fig,
        "CARA — SCPE médio nos 4 datasets",
        "SCPE (%) médio ± DP amostral (seeds 41, 42 e 43) na grade de 99 preços κ.",
        show_title=show_title,
        show_footer=show_footer,
        footer="Média ± DP amostral (n=3 seeds). Menor SCPE é melhor.",
    )


def _plot_published_comparison(paper: str, metric: str, show_title: bool, show_footer: bool):
    is_cara = paper == "cara_2024"
    dirs = (
        [("cara-electricity", "Electricity"), ("cara-airlines", "Airlines")]
        if is_cara
        else [
            ("upf-electricity", "Electricity"),
            ("upf-airlines", "Airlines"),
        ]
    )
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 5.8))
    fig.subplots_adjust(
        left=0.22,
        right=0.97,
        top=0.83 if show_title else 0.93,
        bottom=0.23 if show_footer else 0.16,
        hspace=0.45,
    )
    for ax, (dname, dlabel) in zip(axes, dirs, strict=True):
        rows = [
            r
            for r in _read_csv(HOMELAB_DIR / dname / "paper_comparison.csv")
            if r["metric"] == metric and r["regime"] == "price_grid"
        ]
        rows = list(reversed(rows))
        y_pos = np.arange(len(rows))
        h = 0.36
        obs = [float(r["observed_mean"]) for r in rows]
        std = [float(r["observed_std"]) if r["observed_std"] else 0.0 for r in rows]
        pub = [float(r["published_value"]) for r in rows]
        ax.barh(
            y_pos + h / 2,
            obs,
            height=h,
            xerr=std,
            color=BLUE,
            label="Local (seeds 41–43)",
            error_kw={"elinewidth": 1.0, "ecolor": INK},
        )
        ax.barh(y_pos - h / 2, pub, height=h, color=ORANGE, alpha=0.85, label="Artigo publicado")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([_label(r["policy"]) for r in rows], fontsize=11)
        ax.set_title(dlabel, loc="left", fontsize=11, fontweight="bold", pad=5)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(4))

    _, xlabel = METRIC_META[metric]
    axes[-1].set_xlabel(xlabel, fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.075 if show_footer else 0.015),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    ref = "CARA (2024)" if is_cara else "UPF (2025)"
    title = f"Comparativo {ref} — {METRIC_META[metric][0]}"
    caption = f"Cotejo descritivo entre execução local (seeds 41, 42 e 43) e valores publicados em {ref}."
    return decorate(
        fig,
        title,
        caption,
        show_title=show_title,
        show_footer=show_footer,
        footer="Barras locais: média ± DP (n=3). Artigo sem desvio publicado na grade.",
    )


def _plot_upf_regimes(show_title: bool, show_footer: bool):
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 5.8), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.14,
        right=0.97,
        top=0.83 if show_title else 0.93,
        bottom=0.24 if show_footer else 0.17,
        hspace=0.38,
        wspace=0.14,
    )
    focus = ["oracle", "upf", "cara", "adwin_5", "fhddm_5", "kswin_5"]
    for ax, (_, upf_dir, _, dlabel) in zip(axes.flat, DATASET_INFO, strict=True):
        tbl = _summary_lookup(HOMELAB_DIR / upf_dir / "aggregate_summary.csv")
        pols = [p for p in focus if (p, "low", "cost") in tbl and (p, "high", "cost") in tbl]
        x = np.arange(len(pols))
        w = 0.36
        low_v = [tbl[(p, "low", "cost")][0] for p in pols]
        high_v = [tbl[(p, "high", "cost")][0] for p in pols]
        ax.bar(x - w / 2, low_v, width=w, color=TEAL, label="Regime low (α baixo)")
        ax.bar(x + w / 2, high_v, width=w, color=ORANGE, label="Regime high (α alto)")
        ax.set_xticks(x)
        ax.set_xticklabels([_label(p) for p in pols], rotation=28, ha="right", fontsize=11)
        ax.set_title(dlabel, loc="left", fontsize=11, fontweight="bold", pad=5)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(4))
    axes[0, 0].set_ylabel("Custo", fontsize=11)
    axes[1, 0].set_ylabel("Custo", fontsize=11)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.075 if show_footer else 0.015),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    return decorate(
        fig,
        "UPF — Custo nos regimes low e high",
        "Custo combinado nos regimes low e high de α para os quatro datasets (seeds 41, 42 e 43).",
        show_title=show_title,
        show_footer=show_footer,
        footer="Média das seeds 41, 42 e 43 nos regimes low e high.",
    )


def _plot_pareto(show_title: bool, show_footer: bool):
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 6.0))
    fig.subplots_adjust(
        left=0.14,
        right=0.97,
        top=0.83 if show_title else 0.93,
        bottom=0.25 if show_footer else 0.18,
        hspace=0.42,
        wspace=0.26,
    )
    for ax, (cara_dir, upf_dir, _, dlabel) in zip(axes.flat, DATASET_INFO, strict=True):
        c_tbl = _summary_lookup(HOMELAB_DIR / cara_dir / "benchmark_summary.csv")
        u_tbl = _summary_lookup(HOMELAB_DIR / upf_dir / "aggregate_summary.csv")
        c_pols = sorted({p for (p, reg, m) in c_tbl if reg == "price_grid" and m == "average_accuracy"})
        for p in c_pols:
            if (p, "price_grid", "retrains") in c_tbl:
                ax.scatter(
                    c_tbl[(p, "price_grid", "retrains")][0],
                    c_tbl[(p, "price_grid", "average_accuracy")][0],
                    color=_color(p),
                    marker="o",
                    s=34,
                    alpha=0.9,
                )
        for p in ("upf", "cara", "oracle", "adwin_5", "fhddm_5", "kswin_5"):
            if (p, "high", "retrains") in u_tbl and (p, "high", "average_accuracy") in u_tbl:
                ax.scatter(
                    u_tbl[(p, "high", "retrains")][0],
                    u_tbl[(p, "high", "average_accuracy")][0],
                    color=_color(p),
                    marker="D",
                    s=30,
                    alpha=0.85,
                )
        ax.set_title(dlabel, loc="left", fontsize=11, fontweight="bold", pad=5)
        ax.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    axes[1, 0].set_xlabel("Retreinamentos", fontsize=11)
    axes[1, 1].set_xlabel("Retreinamentos", fontsize=11)
    axes[0, 0].set_ylabel("Acurácia média", fontsize=11)
    axes[1, 0].set_ylabel("Acurácia média", fontsize=11)
    handles = [
        Line2D([], [], color=INK, marker="o", linestyle="", label="Protocolo CARA"),
        Line2D([], [], color=INK, marker="D", linestyle="", label="Protocolo UPF"),
        Line2D([], [], color=_color("cara"), marker="o", linestyle="", label="CARA-T"),
        Line2D([], [], color=_color("upf"), marker="D", linestyle="", label="UPF"),
        Line2D([], [], color=_color("oracle"), marker="o", linestyle="", label="Oracle"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.075 if show_footer else 0.015),
        ncol=3,
        frameon=False,
        fontsize=11,
        columnspacing=0.9,
    )
    return decorate(
        fig,
        "Fronteira Acurácia vs. Retreinamentos (CARA e UPF)",
        "Trade-off entre acurácia média e retreinamentos médios nos quatro datasets (seeds 41–43).",
        show_title=show_title,
        show_footer=show_footer,
        footer="Círculos: protocolo CARA. Losangos: protocolo UPF.",
    )


def build_all(show_title: bool, show_footer: bool) -> dict:
    apply_style()
    plt.rcParams["figure.max_open_warning"] = 0
    figs = {}

    for cara_dir, upf_dir, ds_key, dlabel in DATASET_INFO:
        cara_rec = _read_notebook_gz(HOMELAB_DIR / cara_dir / f"notebook_cara_{ds_key}.json.gz")
        for part, metrics in enumerate(
            (("strategy_cost", "strategy_scpe"), ("average_accuracy", "retrains")), 1
        ):
            figs[f"protocolo-cara-{ds_key}-{part}"] = _plot_curve_pair(
                cara_rec, metrics, "cara", dlabel, show_title, show_footer, part
            )

        upf_rec = _read_notebook_gz(HOMELAB_DIR / upf_dir / f"notebook_upf_{ds_key}.json.gz")
        for part, metrics in enumerate((("cost", "average_accuracy"), ("retrains",)), 1):
            figs[f"protocolo-upf-{ds_key}-{part}"] = _plot_curve_pair(
                upf_rec, metrics, "upf", dlabel, show_title, show_footer, part
            )

        figs[f"trajetoria-{ds_key}"] = _plot_trajectory(
            HOMELAB_DIR / cara_dir / "notebook_trajectories.json", dlabel, show_title, show_footer
        )

    figs["upf-auc-4datasets"] = _plot_upf_auc(show_title, show_footer)
    figs["cara-scpe-4datasets"] = _plot_cara_summary(show_title, show_footer)
    figs["upf-regimes-low-high-4datasets"] = _plot_upf_regimes(show_title, show_footer)
    figs["tradeoff-pareto-4datasets"] = _plot_pareto(show_title, show_footer)

    for metric in ("strategy_scpe", "average_accuracy", "retrains"):
        figs[f"comparativo-cara_2024-{metric}"] = _plot_published_comparison(
            "cara_2024", metric, show_title, show_footer
        )
    figs["comparativo-upf_2025-combined_cost_auc"] = _plot_published_comparison(
        "upf_2025", "combined_cost_auc", show_title, show_footer
    )

    return figs


def main():
    nb_figs = build_all(show_title=True, show_footer=True)
    export_bundle(nb_figs, OUT_DIR, variant="notebook")
    for fig in nb_figs.values():
        plt.close(fig)

    docs_figs = build_all(show_title=False, show_footer=False)
    export_bundle(docs_figs, OUT_DIR, variant="docs")
    for fig in docs_figs.values():
        plt.close(fig)

    print(f"Generated {len(nb_figs)} notebook figures and {len(docs_figs)} docs figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
