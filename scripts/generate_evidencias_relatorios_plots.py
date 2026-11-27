"""Generate docs_v2/relatorios figures from evidencias/homelab matching the exact reference layouts."""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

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
    validate_figure,
)

HOMELAB = ROOT / "evidencias/homelab"
OUT = ROOT / "evidencias/plots/relatorios"

DATASETS = [
    ("cara-electricity", "upf-electricity", "electricity", "Electricity"),
    ("cara-airlines", "upf-airlines", "airlines", "Airlines"),
    ("cara-insects-abrupt", "upf-insects-abrupt", "insects_abrupt_imbalanced", "INSECTS Abrupto"),
    (
        "cara-insects-reoccurring",
        "upf-insects-reoccurring",
        "insects_incremental_abrupt_reoccurring_imbalanced",
        "INSECTS Incr. Abr. Recorr.",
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
    "adwin_5": "ADWIN-5%",
    "adwin_50": "ADWIN-50%",
    "fhddm_5": "FHDDM-5%",
    "fhddm_50": "FHDDM-50%",
    "kswin_5": "KSWIN-5%",
    "kswin_50": "KSWIN-50%",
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

MARKERS = {
    "frozen": "o",
    "markov": "s",
    "adwin": "^",
    "ddm": "v",
    "cara": "D",
    "cara_cumulative": "P",
    "cara_periodic": "X",
    "oracle_staleness": "*",
    "oracle": "*",
}


def _color(pol: str) -> str:
    return POLICY_COLORS.get(pol, EXTRA_COLORS.get(pol, MUTED))


def _label(pol: str) -> str:
    return LABELS.get(pol, pol)


def _comma(val: float, decimals: int = 3) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _summary_map(path: Path) -> dict[tuple[str, str, str], tuple[float, float]]:
    out = {}
    for r in _read_csv(path):
        out[(r["policy"], r["regime"], r["metric"])] = (
            float(r["mean"]),
            float(r["std"]) if r.get("std") not in (None, "") else 0.0,
        )
    return out


def _batch_series(cara_dir: str, policies=None):
    rows = _read_csv(HOMELAB / cara_dir / "batch_metrics.csv")
    acc = defaultdict(lambda: defaultdict(list))
    err = defaultdict(lambda: defaultdict(list))
    retrains = defaultdict(lambda: defaultdict(list))
    deployed = defaultdict(lambda: defaultdict(list))
    fit_times = defaultdict(lambda: defaultdict(float))
    for r in rows:
        pol = r["policy"]
        if policies and pol not in policies:
            continue
        b = int(r["batch_index"])
        s = int(r["seed"])
        acc[pol][b].append(float(r["accuracy"]))
        err[pol][b].append(float(r["error"]))
        retrains[pol][b].append(1.0 if r["retrain_decision"] == "True" else 0.0)
        deployed[pol][b].append(float(r["deployed_model"]))
        fit_times[pol][s] += float(r["fit_time_s"])
    return acc, err, retrains, deployed, fit_times


def _save(fig, rel_path: str, *, strict_62: bool = False):
    if strict_62:
        validate_figure(fig)
    target = OUT / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target.with_suffix(".svg"))
    fig.savefig(target.with_suffix(".png"), dpi=300)
    plt.close(fig)


def _title_and_footer(fig, title: str, footer: str | None = None, subtitle: str | None = None):
    fig.text(0.03, 0.965, title, ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.03, 0.915, subtitle, ha="left", va="top", fontsize=11, color=MUTED)
    if footer:
        fig.text(0.03, 0.015, footer, ha="left", va="bottom", fontsize=10, color=MUTED)


# ---------------------------------------------------------------------------
# 1. Zebra-striped Dot Plots: a4-quality-* & a4-resources-* (matching exact layout)
# ---------------------------------------------------------------------------
def _zebra_dot_panels(
    title: str,
    footer: str,
    panels: list[tuple[list[tuple[str, float, float]], str, tuple[float, float] | None, int]],
):
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 6.4))
    fig.subplots_adjust(left=0.22, right=0.86, top=0.84, bottom=0.14, hspace=0.45)
    for ax, (rows, xlabel, xlim, decimals) in zip(axes, panels, strict=True):
        n = len(rows)
        y_pos = np.arange(n)[::-1]
        for idx, y in enumerate(y_pos):
            if idx % 2 == 0:
                ax.axhspan(y - 0.45, y + 0.45, color="#F4F7F9", zorder=0)
        ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=1)
        ax.set_axisbelow(True)
        for y, (pol, mean, std) in zip(y_pos, rows, strict=True):
            c = _color(pol)
            ax.errorbar(
                mean,
                y,
                xerr=std if std > 0 else None,
                fmt="o",
                color=c,
                markersize=5.5,
                elinewidth=1.2,
                capsize=2.5,
                zorder=3,
            )
            ax.text(
                1.02,
                y,
                _comma(mean, decimals),
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=11,
                fontweight="bold" if pol == "cara" else "normal",
                color=c,
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels([_label(pol) for pol, _, _ in rows], fontsize=11)
        ax.set_ylim(-0.6, n - 0.4)
        if xlim:
            ax.set_xlim(*xlim)
            ax.set_xticks(np.linspace(xlim[0], xlim[1], 5))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _comma(v, 2)))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel(xlabel, fontsize=11)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    return decorate(fig, title, footer, show_title=True, show_footer=True, footer=footer)


def gen_qualidade_e_recursos():
    pol_order = [
        "frozen",
        "markov",
        "adwin",
        "ddm",
        "cara",
        "cara_cumulative",
        "cara_periodic",
        "oracle_staleness",
    ]
    for cara_dir, _, ds_key, dlabel in DATASETS:
        smap = _summary_map(HOMELAB / cara_dir / "benchmark_summary.csv")
        q_rows1 = [
            (p, *smap[(p, "price_grid", "average_accuracy")])
            for p in pol_order
            if (p, "price_grid", "average_accuracy") in smap
        ]
        q_rows2 = [
            (p, *smap[(p, "price_grid", "strategy_scpe")])
            for p in pol_order
            if (p, "price_grid", "strategy_scpe") in smap
        ]
        fig_q = _zebra_dot_panels(
            f"{dlabel}: qualidade e excesso de custo",
            "Média e DP amostral de 3 seeds (41–43); DP não é intervalo de confiança.",
            [
                (q_rows1, "Acurácia média", (0.0, 1.0), 3),
                (q_rows2, "SCPE (%)", None, 1),
            ],
        )
        _save(fig_q, f"qualidade/a4-quality-{ds_key}.svg", strict_62=True)

        _, _, _, _, fit_times = _batch_series(cara_dir, pol_order)
        r_rows1 = []
        for p in pol_order:
            vals = list(fit_times[p].values())
            if vals:
                r_rows1.append(
                    (p, float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
                )
        r_rows2 = [
            (p, *smap[(p, "price_grid", "retrains")])
            for p in pol_order
            if (p, "price_grid", "retrains") in smap
        ]
        fig_r = _zebra_dot_panels(
            f"{dlabel}: esforço físico e adaptação",
            "Média e DP amostral de 3 seeds (41–43) no protocolo CARA.",
            [
                (r_rows1, "Treino físico acumulado (s)", None, 1),
                (r_rows2, "Retreinamentos médios (grade de preços)", None, 1),
            ],
        )
        _save(fig_r, f"recursos-e-custos/a4-resources-{ds_key}.svg", strict_62=True)


# ---------------------------------------------------------------------------
# 2. Temporal 2-panel stacked plots: evolucao-temporal/temporal-*
# ---------------------------------------------------------------------------
def gen_temporal_stacked():
    focus = ["frozen", "markov", "adwin", "ddm", "cara", "oracle_staleness"]
    for cara_dir, _, ds_key, dlabel in DATASETS:
        acc, err, _, _, _ = _batch_series(cara_dir, focus)
        fig, axes = plt.subplots(2, 1, figsize=(6.2, 6.4), sharex=True)
        fig.subplots_adjust(left=0.14, right=0.96, top=0.84, bottom=0.30, hspace=0.22)
        for ax, series_dict, ylabel in [(axes[0], acc, "Acurácia"), (axes[1], err, "Taxa de erro")]:
            ax.grid(axis="y", color=GRID, linewidth=0.7)
            ax.set_axisbelow(True)
            for pol in focus:
                batches = sorted(series_dict[pol])
                means = np.array([np.mean(series_dict[pol][b]) for b in batches])
                ax.plot(
                    batches,
                    means,
                    color=_color(pol),
                    marker=MARKERS.get(pol, "o"),
                    markevery=max(1, len(batches) // 8),
                    markersize=4.5,
                    linewidth=1.4,
                    label=_label(pol),
                )
            ax.set_ylim(0.0, 1.0)
            ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _comma(v, 2)))
            ax.set_ylabel(ylabel, fontsize=11)
        axes[1].set_xlabel("Lote avaliado no fluxo", fontsize=11)
        axes[1].xaxis.set_major_locator(MaxNLocator(5))

        handles = []
        for pol in focus:
            b_last = max(acc[pol])
            a_last = np.mean(acc[pol][b_last])
            e_last = np.mean(err[pol][b_last])
            handles.append(
                Line2D(
                    [],
                    [],
                    color=_color(pol),
                    marker=MARKERS.get(pol, "o"),
                    markersize=5,
                    linewidth=1.4,
                    label=f"{_label(pol)}\nAcc {_comma(a_last, 2)} · Err {_comma(e_last, 2)}",
                )
            )
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.51, 0.065),
            ncol=3,
            frameon=False,
            fontsize=11,
            columnspacing=0.9,
        )
        fig = decorate(
            fig,
            f"{dlabel}: evolução por lote",
            "Média das seeds 41–43; legenda indica os valores no lote final.",
            show_title=True,
            show_footer=True,
            footer="Média das seeds 41–43; legenda indica os valores no lote final.",
        )
        _save(fig, f"evolucao-temporal/temporal-{ds_key}.svg", strict_62=True)


# ---------------------------------------------------------------------------
# 3. 2x2 Grid Plots (aws-quality-vs-cost, aws-decomposicao-custos, aws-evolucao-vs-congelado, etc.)
# ---------------------------------------------------------------------------
def gen_aws_2x2_grids():
    # aws-quality-vs-cost (distinct markers, top 2-row legend, dashed grid)
    pols = [
        "frozen",
        "markov",
        "adwin",
        "ddm",
        "cara",
        "cara_cumulative",
        "cara_periodic",
        "oracle_staleness",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.8))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.12, hspace=0.38, wspace=0.22)
    for ax, (cara_dir, _, _, dlabel) in zip(axes.flat, DATASETS, strict=True):
        smap = _summary_map(HOMELAB / cara_dir / "benchmark_summary.csv")
        ax.set_title(dlabel, loc="left", fontweight="bold", fontsize=11.5)
        ax.grid(True, linestyle="--", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        for pol in pols:
            if (pol, "price_grid", "strategy_cost") in smap:
                ax.scatter(
                    smap[(pol, "price_grid", "strategy_cost")][0],
                    smap[(pol, "price_grid", "average_accuracy")][0],
                    color=_color(pol),
                    marker=MARKERS[pol],
                    s=55,
                    zorder=3,
                )
        ax.set_xlabel(
            "Custo da estratégia (grade κ)",
            fontsize=10.5,
        )
        ax.set_ylabel(
            "Acurácia média",
            fontsize=10.5,
        )
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    handles = [
        Line2D([], [], color=_color(p), marker=MARKERS[p], linestyle="", markersize=7, label=_label(p))
        for p in pols
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.915),
        ncol=4,
        frameon=False,
        fontsize=10.5,
        columnspacing=1.3,
    )
    _title_and_footer(
        fig,
        "Qualidade preditiva vs. custo da estratégia no protocolo CARA",
        "Média das seeds 41, 42 e 43 sobre a grade de 99 valores de κ.",
    )
    _save(fig, "recursos-e-custos/aws-quality-vs-cost.svg")

    # aws-decomposicao-custos (horizontal paired bars, 2x2, top legend)
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.8))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.81, bottom=0.12, hspace=0.38, wspace=0.28)
    bar_pols = [
        "frozen",
        "markov",
        "ddm",
        "adwin",
        "cara",
        "cara_cumulative",
        "cara_periodic",
        "oracle_staleness",
    ]
    for ax, (cara_dir, _, _, dlabel) in zip(axes.flat, DATASETS, strict=True):
        smap = _summary_map(HOMELAB / cara_dir / "benchmark_summary.csv")
        _, err, _, _, _ = _batch_series(cara_dir, bar_pols)
        y = np.arange(len(bar_pols))
        h = 0.36
        err_costs = [sum(np.mean(err[p][b]) for b in err[p]) for p in bar_pols]
        tot_costs = [smap[(p, "price_grid", "strategy_cost")][0] for p in bar_pols]
        ax.barh(y + h / 2, err_costs, height=h, color=BLUE, label="Custo de erro acumulado")
        ax.barh(y - h / 2, tot_costs, height=h, color=ORANGE, label="Custo total da estratégia (médio em κ)")
        ax.set_yticks(y)
        ax.set_yticklabels(
            [_label(p) for p in bar_pols],
            fontsize=10,
        )
        ax.set_title(dlabel, loc="left", fontweight="bold", fontsize=11.5)
        ax.set_xlabel(
            "Custo",
            fontsize=10.5,
        )
        ax.grid(axis="x", linestyle="--", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(4))
    h_leg, l_leg = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        h_leg, l_leg, loc="upper center", bbox_to_anchor=(0.50, 0.91), ncol=2, frameon=False, fontsize=10.5
    )
    _title_and_footer(
        fig,
        "Decomposição de custos: erro acumulado vs. custo total da estratégia",
        "Comparação entre erro acumulado no fluxo e custo total médio na grade κ (seeds 41–43).",
    )
    _save(fig, "recursos-e-custos/aws-decomposicao-custos.svg")

    # aws-tamanho-modelo-e-tempo-treino (horizontal purple bars + inline text annotations)
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.8))
    fig.subplots_adjust(left=0.14, right=0.96, top=0.83, bottom=0.12, hspace=0.40, wspace=0.28)
    for ax, (cara_dir, _, _, dlabel) in zip(axes.flat, DATASETS, strict=True):
        rows = _read_csv(HOMELAB / cara_dir / "retrain_events.csv")
        by_pol = defaultdict(list)
        for r in rows:
            by_pol[r["policy"]].append((float(r["train_samples"]), float(r["fit_seconds"])))
        present = [
            p
            for p in reversed(
                ["markov", "ddm", "adwin", "cara", "cara_cumulative", "cara_periodic", "oracle_staleness"]
            )
            if p in by_pol
        ]
        y = np.arange(len(present))
        samples_mean = [np.mean([x[0] for x in by_pol[p]]) for p in present]
        fit_mean = [np.mean([x[1] for x in by_pol[p]]) for p in present]
        ax.barh(y, samples_mean, height=0.58, color="#8B5CF6")
        max_x = max(samples_mean) if samples_mean else 1.0
        ax.set_xlim(0, max_x * 1.48)
        for yi, sm, fm in zip(y, samples_mean, fit_mean, strict=True):
            ax.text(
                sm + max_x * 0.02,
                yi,
                f"{int(round(sm))} am. ({fm:.2f}s/ver)",
                va="center",
                fontsize=9.5,
                color=INK,
            )
        ax.set_yticks(y)
        ax.set_yticklabels(
            [_label(p) for p in present],
            fontsize=10,
        )
        ax.set_title(dlabel, loc="left", fontweight="bold", fontsize=11.5)
        ax.set_xlabel(
            "Amostras médias por retreinamento",
            fontsize=10.5,
        )
        ax.grid(axis="x", linestyle="--", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
    _title_and_footer(
        fig,
        "Amostras de treino e tempo médio por versão (retrain_events)",
        "Fonte: retrain_events.csv (seeds 41–43). Rótulos exibem amostras médias e tempo por versão.",
    )
    _save(fig, "recursos-e-custos/aws-tamanho-modelo-e-tempo-treino.svg")

    # aws-evolucao-vs-congelado & aws-ganho-sobre-congelado (2x2 line plots + top legend)
    line_pols = [("frozen", "--"), ("cara", "-."), ("adwin", "-"), ("ddm", ":"), ("markov", "-")]
    fig_ev, axes_ev = plt.subplots(2, 2, figsize=(8.8, 6.8))
    fig_ev.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.12, hspace=0.38, wspace=0.20)
    for ax, (cara_dir, _, _, dlabel) in zip(axes_ev.flat, DATASETS, strict=True):
        acc, _, _, _, _ = _batch_series(cara_dir, [p for p, _ in line_pols])
        ax.set_title(dlabel, loc="left", fontweight="bold", fontsize=11.5)
        ax.grid(True, linestyle="--", color=GRID, linewidth=0.7)
        for pol, ls in line_pols:
            batches = sorted(acc[pol])
            ax.plot(
                batches,
                [np.mean(acc[pol][b]) for b in batches],
                color=_color(pol),
                linestyle=ls,
                linewidth=1.5,
                label=_label(pol),
            )
        ax.set_xlabel(
            "Lote no stream",
            fontsize=10.5,
        )
        ax.set_ylabel(
            "Acurácia no lote",
            fontsize=10.5,
        )
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    h, lbls = axes_ev[0, 0].get_legend_handles_labels()
    fig_ev.legend(
        h,
        lbls,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.91),
        ncol=5,
        frameon=False,
        fontsize=10.5,
    )
    _title_and_footer(
        fig_ev,
        "Evolução completa por lote vs. modelo congelado",
        "Média das seeds 41, 42 e 43 por lote avaliado no fluxo.",
    )
    _save(fig_ev, "evolucao-temporal/aws-evolucao-vs-congelado.svg")

    # aws-ganho-sobre-congelado (2x2 line plots in p.p. with y=0 dotted line)
    gain_pols = [("cara", "-."), ("adwin", "-"), ("ddm", "--"), ("markov", ":")]
    fig_g, axes_g = plt.subplots(2, 2, figsize=(8.8, 6.8))
    fig_g.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.12, hspace=0.38, wspace=0.20)
    for ax, (cara_dir, _, _, dlabel) in zip(axes_g.flat, DATASETS, strict=True):
        acc, _, _, _, _ = _batch_series(cara_dir, ["frozen"] + [p for p, _ in gain_pols])
        ax.set_title(dlabel, loc="left", fontweight="bold", fontsize=11.5)
        ax.axhline(0.0, color=MUTED, linestyle=":", linewidth=1.1)
        ax.grid(True, linestyle="--", color=GRID, linewidth=0.7)
        for pol, ls in gain_pols:
            batches = sorted(acc[pol])
            gains = [(np.mean(acc[pol][b]) - np.mean(acc["frozen"][b])) * 100.0 for b in batches]
            ax.plot(batches, gains, color=_color(pol), linestyle=ls, linewidth=1.4, label=_label(pol))
        ax.set_xlabel(
            "Lote no stream",
            fontsize=10.5,
        )
        ax.set_ylabel(
            "Ganho vs. Congelado (p.p.)",
            fontsize=10.5,
        )
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    h, lbls = axes_g[0, 0].get_legend_handles_labels()
    fig_g.legend(
        h,
        lbls,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.91),
        ncol=4,
        frameon=False,
        fontsize=10.5,
    )
    _title_and_footer(
        fig_g,
        "Ganho de acurácia em pontos percentuais sobre o modelo congelado",
        "Valores positivos indicam ganho ao retreinar; negativos indicam degradação vs. Congelado.",
    )
    _save(fig_g, "evolucao-temporal/aws-ganho-sobre-congelado.svg")


# ---------------------------------------------------------------------------
# 4. Drift & Retrains (horizontal 2x2 bars, timelines with markers, action tile heatmap)
# ---------------------------------------------------------------------------
def gen_drift_and_retreinos():
    # aws-drift-alarmes-e-retreinos: 2x2 horizontal bars
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.8))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.81, bottom=0.12, hspace=0.38, wspace=0.25)
    pols = [
        "oracle_staleness",
        "cara",
        "cara_cumulative",
        "cara_periodic",
        "adwin",
        "ddm",
        "markov",
        "frozen",
    ]
    for ax, (cara_dir, _, _, dlabel) in zip(axes.flat, DATASETS, strict=True):
        smap = _summary_map(HOMELAB / cara_dir / "benchmark_summary.csv")
        y = np.arange(len(pols))
        vals = [smap[(p, "price_grid", "retrains")][0] for p in pols]
        ax.barh(y, vals, height=0.62, color=[_color(p) for p in pols])
        ax.set_yticks(y)
        ax.set_yticklabels(
            [_label(p) for p in pols],
            fontsize=10,
        )
        ax.set_title(dlabel, loc="left", fontweight="bold", fontsize=11.5)
        ax.set_xlabel(
            "Retreinamentos médios por execução",
            fontsize=10.5,
        )
        ax.grid(axis="x", linestyle="--", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
    _title_and_footer(
        fig,
        "Retreinamentos médios por política nos quatro fluxos",
        "Média sobre os 99 valores de κ e seeds 41, 42 e 43.",
    )
    _save(fig, "drift-e-retreinos/aws-drift-alarmes-e-retreinos.svg")

    # Timelines with markers
    def _timeline(entries, title, footer, out_rel):
        fig, axes = plt.subplots(len(entries), 1, figsize=(8.8, 6.2 if len(entries) == 2 else 4.2))
        if len(entries) == 1:
            axes = [axes]
        fig.subplots_adjust(
            left=0.09, right=0.97, top=0.78 if len(entries) == 2 else 0.72, bottom=0.14, hspace=0.42
        )
        for ax, (cara_dir, dlabel) in zip(axes, entries, strict=True):
            acc, _, retrains, _, _ = _batch_series(cara_dir, ["frozen", "adwin", "ddm", "cara"])
            batches = sorted(acc["adwin"])
            ax.plot(
                batches,
                [np.mean(acc["frozen"][b]) for b in batches],
                color=_color("frozen"),
                linestyle="--",
                linewidth=1.3,
                label="Congelado",
            )
            ax.plot(
                batches, [np.mean(acc["adwin"][b]) for b in batches], color=BLUE, linewidth=1.4, label="ADWIN"
            )
            ax.plot(
                batches, [np.mean(acc["ddm"][b]) for b in batches], color=TEAL, linewidth=1.4, label="DDM"
            )
            r_adwin = [b for b in batches if np.mean(retrains["adwin"][b]) >= 0.5]
            ax.scatter(
                r_adwin,
                [np.mean(acc["adwin"][b]) for b in r_adwin],
                color=ORANGE,
                marker="^",
                s=34,
                zorder=4,
                label="Retreino ADWIN",
            )
            r_cara = [b for b in batches if np.mean(retrains["cara"][b]) >= 0.5]
            ax.scatter(
                r_cara,
                [np.mean(acc["adwin"][b]) for b in r_cara],
                color=INK,
                marker="s",
                s=24,
                zorder=4,
                label="Retreino CARA",
            )
            ax.set_title(f"{dlabel} · ADWIN vs. DDM", loc="left", fontweight="bold", fontsize=11)
            ax.set_ylabel(
                "Acurácia",
                fontsize=10.5,
            )
            ax.grid(True, linestyle="--", color=GRID, linewidth=0.7)
            ax.yaxis.set_major_locator(MaxNLocator(4))
        axes[-1].set_xlabel(
            "Lote avaliado",
            fontsize=10.5,
        )
        h, lbls = axes[0].get_legend_handles_labels()
        fig.legend(
            h,
            lbls,
            loc="upper center",
            bbox_to_anchor=(0.50, 0.90),
            ncol=5,
            frameon=False,
            fontsize=10,
        )
        _title_and_footer(fig, title, footer)
        _save(fig, out_rel)

    _timeline(
        [("cara-electricity", "Electricity"), ("cara-airlines", "Airlines")],
        "Retreinamentos disparados por ADWIN e DDM em Electricity e Airlines",
        "Marcadores indicam lotes em que houve decisão de retreinamento (seeds 41–43).",
        "drift-e-retreinos/aws-drift-timeline-electricity-airlines.svg",
    )
    _timeline(
        [("cara-insects-abrupt", "INSECTS Abrupto")],
        "Retreinamentos e acurácia no fluxo INSECTS Abrupto",
        "Marcadores indicam decisões de retreinamento por lote (seeds 41–43).",
        "drift-e-retreinos/aws-drift-timeline-insects-abrupto.svg",
    )
    _timeline(
        [("cara-insects-reoccurring", "INSECTS Recorrente")],
        "Retreinamentos e acurácia no fluxo INSECTS Incremental-Abrupto-Recorrente",
        "Marcadores indicam decisões de retreinamento por lote (seeds 41–43).",
        "drift-e-retreinos/aws-drift-timeline-insects-recorrente.svg",
    )
    _timeline(
        [("cara-insects-abrupt", "INSECTS Abrupto"), ("cara-insects-reoccurring", "INSECTS Recorrente")],
        "Acurácia e atualizações por posição nos dois fluxos INSECTS",
        "Comparação entre INSECTS Abrupto e Recorrente (seeds 41–43).",
        "drift-e-retreinos/aws-acuracia-alarmes-atualizacoes-insects.svg",
    )

    # aws-versoes-e-retreinos-timeline: 2x2 discrete action tile grid
    tile_pols = [
        "frozen",
        "markov",
        "ddm",
        "adwin",
        "cara",
        "cara_cumulative",
        "cara_periodic",
        "oracle_staleness",
    ]
    cmap = LinearSegmentedColormap.from_list("actions", ["#E8EEF2", "#176B91", "#7C3AED"])
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.8))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.80, bottom=0.12, hspace=0.40, wspace=0.22)
    for ax, (cara_dir, _, _, dlabel) in zip(axes.flat, DATASETS, strict=True):
        _, _, retrains, _, _ = _batch_series(cara_dir, tile_pols)
        batches = sorted(retrains["cara"])
        step = max(1, len(batches) // 25)
        sampled = batches[::step][:25]
        mat = np.zeros((len(tile_pols), len(sampled)))
        for r_i, pol in enumerate(tile_pols):
            for c_i, b in enumerate(sampled):
                if c_i == 0:
                    mat[r_i, c_i] = 2.0
                elif np.mean(retrains[pol][b]) >= 0.5:
                    mat[r_i, c_i] = 1.0
        ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        ax.set_yticks(np.arange(len(tile_pols)))
        ax.set_yticklabels([_label(p) for p in tile_pols], fontsize=9.5)
        xt = np.linspace(0, len(sampled) - 1, 5, dtype=int)
        ax.set_xticks(xt)
        ax.set_xticklabels([f"B{sampled[i]}" for i in xt], fontsize=9.5)
        ax.set_xticks(np.arange(-0.5, len(sampled), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(tile_pols), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", length=0)
        ax.set_title(dlabel, loc="left", fontweight="bold", fontsize=11.5)
        ax.set_xlabel(
            "Bloco amostrado no fluxo",
            fontsize=10,
        )
    leg = [
        Patch(facecolor="#7C3AED", label="Treino inicial"),
        Patch(facecolor="#176B91", label="Retreino (decisão média ≥ 0,5)"),
        Patch(facecolor="#E8EEF2", edgecolor=GRID, label="Sem atualização"),
    ]
    fig.legend(
        handles=leg, loc="upper center", bbox_to_anchor=(0.50, 0.91), ncol=3, frameon=False, fontsize=10.5
    )
    _title_and_footer(
        fig,
        "Mapa de ações por bloco: treino inicial e retreinamentos",
        "Cada célula representa um bloco amostrado do fluxo (média das seeds 41–43).",
    )
    _save(fig, "drift-e-retreinos/aws-versoes-e-retreinos-timeline.svg")


# ---------------------------------------------------------------------------
# 5. Regimes & Matrices
# ---------------------------------------------------------------------------
def gen_regimes_e_matrizes():
    div_cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#FAFBFC", TEAL])
    norm = TwoSlopeNorm(vmin=-35, vcenter=0, vmax=35)
    reg_pols = [
        "frozen",
        "markov",
        "ddm",
        "adwin",
        "cara",
        "cara_cumulative",
        "cara_periodic",
        "oracle_staleness",
    ]

    # aws-regimes-insects-abrupto & recorrente (annotated heatmap)
    for cara_dir, out_rel, dlabel in [
        ("cara-insects-abrupt", "regimes-e-matrizes/aws-regimes-insects-abrupto.svg", "INSECTS Abrupto"),
        (
            "cara-insects-reoccurring",
            "regimes-e-matrizes/aws-regimes-insects-recorrente.svg",
            "INSECTS Recorrente",
        ),
    ]:
        acc, _, _, _, _ = _batch_series(cara_dir, reg_pols)
        batches = sorted(acc["frozen"])
        q = max(1, len(batches) // 5)
        chunks = [batches[i * q : (i + 1) * q] for i in range(5)]
        mat = np.zeros((len(reg_pols), 5))
        frozen_vals = [np.mean([np.mean(acc["frozen"][b]) for b in ch]) * 100.0 for ch in chunks]
        for r_i, pol in enumerate(reg_pols):
            for c_i, ch in enumerate(chunks):
                v = np.mean([np.mean(acc[pol][b]) for b in ch]) * 100.0
                mat[r_i, c_i] = 0.0 if pol == "frozen" else (v - frozen_vals[c_i])

        fig, ax = plt.subplots(figsize=(7.6, 5.2))
        fig.subplots_adjust(left=0.20, right=0.84, top=0.84, bottom=0.16)
        im = ax.imshow(mat, aspect="auto", cmap=div_cmap, norm=norm)
        for r_i, pol in enumerate(reg_pols):
            for c_i in range(5):
                if pol == "frozen":
                    txt = f"{frozen_vals[c_i]:.1f}%".replace(".", ",")
                    fw, col = "bold", INK
                else:
                    diff = mat[r_i, c_i]
                    txt = f"{diff:+.1f}".replace(".", ",")
                    fw = "normal"
                    col = "white" if abs(diff) > 22 else INK
                ax.text(c_i, r_i, txt, ha="center", va="center", fontsize=10, fontweight=fw, color=col)
        ax.set_yticks(np.arange(len(reg_pols)))
        ax.set_yticklabels(
            [_label(p) for p in reg_pols],
            fontsize=10.5,
        )
        ax.set_xticks(np.arange(5))
        ax.set_xticklabels(
            [f"R{i + 1}" for i in range(5)],
            fontsize=10.5,
        )
        ax.set_xlabel(
            "Regime (quinto do stream)",
            fontsize=10.5,
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
        cbar.set_label(
            "Diferença vs. Congelado (p.p.)",
            fontsize=10.5,
        )
        _title_and_footer(
            fig,
            f"Ganho por segmento do stream · {dlabel}",
            (
                "Linha Congelado mostra acurácia absoluta (%); "
                "demais linhas mostram diferença em p.p. (seeds 41–43)."
            ),
        )
        _save(fig, out_rel)

    # aws-acuracia-por-lote-modelos-* (wide single plot + bold black "Em uso · CARA")
    for cara_dir, slug, dlabel in [
        ("cara-airlines", "airlines", "Airlines"),
        ("cara-electricity", "electricity", "Electricity"),
        ("cara-insects-abrupt", "insects-abrupto", "INSECTS Abrupto"),
        ("cara-insects-reoccurring", "insects-recorrente", "INSECTS Recorrente"),
    ]:
        line_pols = ["cara_cumulative", "cara_periodic", "adwin", "ddm", "markov", "frozen"]
        acc, _, _, _, _ = _batch_series(cara_dir, line_pols + ["cara"])
        batches = sorted(acc["cara"])
        fig, ax = plt.subplots(figsize=(9.5, 5.0))
        fig.subplots_adjust(left=0.09, right=0.97, top=0.79, bottom=0.22)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        for pol in line_pols:
            ax.plot(
                batches,
                [np.mean(acc[pol][b]) * 100.0 for b in batches],
                color=_color(pol),
                linewidth=1.4,
                label=_label(pol),
                alpha=0.85,
            )
        ax.plot(
            batches,
            [np.mean(acc["cara"][b]) * 100.0 for b in batches],
            color=INK,
            linestyle="-.",
            linewidth=2.2,
            label="Em uso · CARA-T",
            zorder=5,
        )
        ax.set_ylabel(
            "Acurácia (%)",
            fontsize=10.5,
        )
        ax.set_xlabel(
            "Lote avaliado (média das seeds 41–43)",
            fontsize=10.5,
        )
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v))}%"))
        h, lbls = ax.get_legend_handles_labels()
        fig.legend(
            h,
            lbls,
            loc="lower center",
            bbox_to_anchor=(0.50, 0.02),
            ncol=4,
            frameon=False,
            fontsize=10,
        )
        _title_and_footer(
            fig,
            f"{dlabel} · acurácia por lote das políticas",
            subtitle="Campanha CARA (seeds 41, 42 e 43) · comparação com trajetória em uso CARA-T",
        )
        _save(fig, f"regimes-e-matrizes/aws-acuracia-por-lote-modelos-{slug}.svg")

    # aws-matriz-trajetoria-electricity & airlines (heatmap + trajectory)
    for cara_dir, slug, dlabel in [
        ("cara-electricity", "electricity", "Electricity"),
        ("cara-airlines", "airlines", "Airlines"),
    ]:
        heat_pols = [
            "frozen",
            "markov",
            "ddm",
            "adwin",
            "cara_periodic",
            "cara_cumulative",
            "cara",
            "oracle_staleness",
        ]
        acc, _, retrains, _, _ = _batch_series(cara_dir, heat_pols)
        batches = sorted(acc["cara"])
        step = max(1, len(batches) // 24)
        sampled = batches[::step][:24]
        mat = np.array([[np.mean(acc[p][b]) * 100.0 for b in sampled] for p in heat_pols])

        fig, axes = plt.subplots(2, 1, figsize=(8.4, 6.4), gridspec_kw={"height_ratios": [1.3, 1.0]})
        fig.subplots_adjust(left=0.16, right=0.90, top=0.86, bottom=0.14, hspace=0.40)
        im = axes[0].imshow(mat, aspect="auto", cmap="Blues")
        axes[0].set_yticks(np.arange(len(heat_pols)))
        axes[0].set_yticklabels([_label(p) for p in heat_pols], fontsize=9.5)
        xt = np.linspace(0, len(sampled) - 1, 4, dtype=int)
        axes[0].set_xticks(xt)
        axes[0].set_xticklabels([f"B{sampled[i]}" for i in xt], fontsize=9.5)
        axes[0].set_title("Mapa de acurácia por política e lote", loc="left", fontweight="bold", fontsize=11)
        cax = fig.add_axes([0.92, 0.52, 0.018, 0.34])
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label(
            "Acurácia (%)",
            fontsize=10,
        )

        cara_acc = [np.mean(acc["cara"][b]) * 100.0 for b in batches]
        axes[1].plot(batches, cara_acc, color=BLUE, linewidth=1.6, label="CARA-T (acurácia por lote)")
        r_b = [b for b in batches if np.mean(retrains["cara"][b]) >= 0.5]
        axes[1].scatter(
            r_b,
            [np.mean(acc["cara"][b]) * 100.0 for b in r_b],
            facecolor="white",
            edgecolor=BLUE,
            marker="s",
            s=45,
            linewidth=1.8,
            zorder=5,
            label="Retreinamento",
        )
        axes[1].set_title(
            "Acurácia em uso ao longo dos lotes e pontos de retreinamento",
            loc="left",
            fontweight="bold",
            fontsize=11,
        )
        axes[1].set_xlabel(
            "Lote do stream",
            fontsize=10.5,
        )
        axes[1].set_ylabel(
            "Acurácia (%)",
            fontsize=10.5,
        )
        axes[1].grid(True, linestyle="--", color=GRID, linewidth=0.7)
        axes[1].legend(
            loc="lower left",
            frameon=False,
            fontsize=10,
        )
        _title_and_footer(
            fig,
            f"Mapa de desempenho e trajetória em uso · {dlabel} (CARA)",
            "Quadrados vazados na curva inferior marcam lotes com retreinamento médio ≥ 0,5 (seeds 41–43).",
        )
        _save(fig, f"regimes-e-matrizes/aws-matriz-trajetoria-{slug}.svg")


# ---------------------------------------------------------------------------
# 6. Papers & Metodologia Artigos (side-by-side 2-panel horizontal grouped bars + value labels)
# ---------------------------------------------------------------------------
def _grouped_hbars_panel(ax, categories, series, xlabel, title, decimals=2, suffix=""):
    y = np.arange(len(categories))[::-1]
    n_s = len(series)
    h = 0.72 / n_s
    all_vals = [v for _, _, vals in series for v in vals]
    max_v = max(all_vals) if all_vals else 1.0
    ax.set_xlim(0, max_v * 1.24)
    for idx, (lbl, color, vals) in enumerate(series):
        offset = (n_s - 1) / 2.0 - idx
        bars = ax.barh(y + offset * h, vals, height=h, color=color, label=lbl)
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                val + max_v * 0.015,
                bar.get_y() + bar.get_height() / 2,
                _comma(val, decimals) + suffix,
                va="center",
                ha="left",
                fontsize=9.0,
                color=INK,
            )
    ax.set_yticks(y)
    ax.set_yticklabels(
        categories,
        fontsize=10,
    )
    ax.set_xlabel(
        xlabel,
        fontsize=10.5,
    )
    ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
    ax.grid(axis="x", linestyle="--", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def gen_papers_and_metodologia():
    # 1. papers/papers-valores-publicados-referencia & papers-acuracia-e-retreinos-referencia
    def _paper_side_by_side(
        cara_metric, upf_metric, cara_xlabel, upf_xlabel, title, out_rel, cara_dec=2, cara_suf="", upf_dec=3
    ):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2))
        fig.subplots_adjust(left=0.10, right=0.97, top=0.74, bottom=0.16, wspace=0.28)
        ce = {
            (r["policy"], r["metric"], r["regime"]): r
            for r in _read_csv(HOMELAB / "cara-electricity/paper_comparison.csv")
        }
        ca = {
            (r["policy"], r["metric"], r["regime"]): r
            for r in _read_csv(HOMELAB / "cara-airlines/paper_comparison.csv")
        }
        ue = {
            (r["policy"], r["metric"], r["regime"]): r
            for r in _read_csv(HOMELAB / "upf-electricity/paper_comparison.csv")
        }
        ua = {
            (r["policy"], r["metric"], r["regime"]): r
            for r in _read_csv(HOMELAB / "upf-airlines/paper_comparison.csv")
        }

        c_pols = ["cara", "cara_cumulative", "cara_periodic"]
        _grouped_hbars_panel(
            axes[0],
            [_label(p) for p in c_pols],
            [
                (
                    "Artigo · Electricity",
                    "#176B91",
                    [float(ce[(p, cara_metric, "price_grid")]["published_value"]) for p in c_pols],
                ),
                (
                    "Local · Electricity",
                    "#93C5FD",
                    [float(ce[(p, cara_metric, "price_grid")]["observed_mean"]) for p in c_pols],
                ),
                (
                    "Artigo · Airlines",
                    "#C55D32",
                    [float(ca[(p, cara_metric, "price_grid")]["published_value"]) for p in c_pols],
                ),
                (
                    "Local · Airlines",
                    "#FDBA74",
                    [float(ca[(p, cara_metric, "price_grid")]["observed_mean"]) for p in c_pols],
                ),
            ],
            cara_xlabel,
            "CARA (2024) vs. Local",
            decimals=cara_dec,
            suffix=cara_suf,
        )
        u_pols = ["upf", "cara", "cara_cumulative", "cara_periodic", "oracle"]
        _grouped_hbars_panel(
            axes[1],
            [_label(p) for p in u_pols],
            [
                (
                    "Artigo · Electricity",
                    "#176B91",
                    [float(ue[(p, upf_metric, "price_grid")]["published_value"]) for p in u_pols],
                ),
                (
                    "Local · Electricity",
                    "#93C5FD",
                    [float(ue[(p, upf_metric, "price_grid")]["observed_mean"]) for p in u_pols],
                ),
                (
                    "Artigo · Airlines",
                    "#C55D32",
                    [float(ua[(p, upf_metric, "price_grid")]["published_value"]) for p in u_pols],
                ),
                (
                    "Local · Airlines",
                    "#FDBA74",
                    [float(ua[(p, upf_metric, "price_grid")]["observed_mean"]) for p in u_pols],
                ),
            ],
            upf_xlabel,
            "UPF (2025) vs. Local",
            decimals=upf_dec,
        )
        h, lbls = axes[0].get_legend_handles_labels()
        fig.legend(
            h,
            lbls,
            loc="upper center",
            bbox_to_anchor=(0.48, 0.89),
            ncol=2,
            frameon=False,
            fontsize=10,
        )
        _title_and_footer(
            fig,
            title,
            "Fonte: published-reference-values.csv e paper_comparison.csv (média das seeds 41, 42 e 43).",
        )
        _save(fig, out_rel)

    _paper_side_by_side(
        "strategy_scpe",
        "combined_cost_auc",
        "Excesso de custo relativo ao Oracle (%)",
        "AUC do custo combinado",
        "Valores publicados nos artigos base vs. médias locais (3 seeds)",
        "papers/papers-valores-publicados-referencia.svg",
        cara_dec=2,
        cara_suf="%",
        upf_dec=3,
    )
    _paper_side_by_side(
        "average_accuracy",
        "combined_cost_auc",
        "Acurácia média",
        "AUC do custo combinado",
        "Acurácia média CARA e AUC UPF: artigos vs. execução local (3 seeds)",
        "papers/papers-acuracia-e-retreinos-referencia.svg",
        cara_dec=3,
        cara_suf="",
        upf_dec=3,
    )

    # 2. metodologia_artigos/reproducao-papers-4streams.svg
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.74, bottom=0.16, wspace=0.28)
    ce = {
        (r["policy"], r["metric"], r["regime"]): r
        for r in _read_csv(HOMELAB / "cara-electricity/paper_comparison.csv")
    }
    ca = {
        (r["policy"], r["metric"], r["regime"]): r
        for r in _read_csv(HOMELAB / "cara-airlines/paper_comparison.csv")
    }
    ue = {
        (r["policy"], r["metric"], r["regime"]): r
        for r in _read_csv(HOMELAB / "upf-electricity/paper_comparison.csv")
    }
    ua = {
        (r["policy"], r["metric"], r["regime"]): r
        for r in _read_csv(HOMELAB / "upf-airlines/paper_comparison.csv")
    }
    c_pols = ["cara", "cara_cumulative", "cara_periodic", "markov"]
    _grouped_hbars_panel(
        axes[0],
        [_label(p) for p in c_pols],
        [
            (
                "CARA Paper · Electricity",
                "#176B91",
                [float(ce[(p, "strategy_scpe", "price_grid")]["published_value"]) for p in c_pols],
            ),
            (
                "Local · Electricity",
                "#93C5FD",
                [float(ce[(p, "strategy_scpe", "price_grid")]["observed_mean"]) for p in c_pols],
            ),
            (
                "CARA Paper · Airlines",
                "#C55D32",
                [float(ca[(p, "strategy_scpe", "price_grid")]["published_value"]) for p in c_pols],
            ),
            (
                "Local · Airlines",
                "#FDBA74",
                [float(ca[(p, "strategy_scpe", "price_grid")]["observed_mean"]) for p in c_pols],
            ),
        ],
        "SCPE (%) sobre 99 valores de κ",
        "Reprodução CARA (2024): SCPE (%, ↓ melhor)",
        decimals=2,
        suffix="%",
    )
    u_pols = ["oracle", "upf", "cara", "cara_periodic", "adwin_5", "fhddm_5"]
    _grouped_hbars_panel(
        axes[1],
        [_label(p) for p in u_pols],
        [
            (
                "UPF Paper · Electricity",
                "#176B91",
                [float(ue[(p, "combined_cost_auc", "price_grid")]["published_value"]) for p in u_pols],
            ),
            (
                "Local · Electricity",
                "#93C5FD",
                [float(ue[(p, "combined_cost_auc", "price_grid")]["observed_mean"]) for p in u_pols],
            ),
            (
                "UPF Paper · Airlines",
                "#087F78",
                [float(ua[(p, "combined_cost_auc", "price_grid")]["published_value"]) for p in u_pols],
            ),
            (
                "Local · Airlines",
                "#99F6E4",
                [float(ua[(p, "combined_cost_auc", "price_grid")]["observed_mean"]) for p in u_pols],
            ),
        ],
        "AUC do custo combinado (↓)",
        "Reprodução UPF (2025): Combined Cost AUC (↓)",
        decimals=3,
    )
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper left", bbox_to_anchor=(0.06, 0.89), ncol=2, frameon=False, fontsize=9.5)
    fig.legend(h2, l2, loc="upper right", bbox_to_anchor=(0.97, 0.89), ncol=2, frameon=False, fontsize=9.5)
    _title_and_footer(
        fig,
        "Validação da Metodologia Atualizada frente aos Artigos Originais (Electricity & Airlines)",
        "Fonte: published-reference-values.csv e evidencias/homelab (seeds 41, 42 e 43).",
    )
    _save(fig, "metodologia_artigos/reproducao-papers-4streams.svg")

    # 3. metodologia_artigos/cara-insects-comparativo.svg
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.76, bottom=0.15, wspace=0.25)
    ia = _summary_map(HOMELAB / "cara-insects-abrupt/benchmark_summary.csv")
    ir = _summary_map(HOMELAB / "cara-insects-reoccurring/benchmark_summary.csv")
    scpe_pols = ["cara", "cara_cumulative", "cara_periodic", "markov", "ddm", "adwin", "frozen"]
    acc_pols = ["oracle_staleness"] + scpe_pols
    _grouped_hbars_panel(
        axes[0],
        [_label(p) for p in scpe_pols],
        [
            ("INSECTS Abrupto", "#176B91", [ia[(p, "price_grid", "strategy_scpe")][0] for p in scpe_pols]),
            ("INSECTS Recorrente", "#C55D32", [ir[(p, "price_grid", "strategy_scpe")][0] for p in scpe_pols]),
        ],
        "Strategy Cost Percentage Error (%)",
        "SCPE vs. Oracle (%, ↓ melhor)",
        decimals=1,
        suffix="%",
    )
    _grouped_hbars_panel(
        axes[1],
        [_label(p) for p in acc_pols],
        [
            ("INSECTS Abrupto", "#176B91", [ia[(p, "price_grid", "average_accuracy")][0] for p in acc_pols]),
            (
                "INSECTS Recorrente",
                "#C55D32",
                [ir[(p, "price_grid", "average_accuracy")][0] for p in acc_pols],
            ),
        ],
        "Acurácia média (grade κ, seeds 41–43)",
        "Acurácia Média por Lote (↑ melhor)",
        decimals=3,
    )
    h, lbls = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        lbls,
        loc="upper left",
        bbox_to_anchor=(0.06, 0.89),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    _title_and_footer(
        fig,
        "Protocolo CARA (2024) em INSECTS: Abrupt Imbalanced vs. Incremental Abrupt Reoccurring",
        "Fonte: evidencias/homelab (Random Forest n_estimators=100, 99 kappas, seeds 41–43, 6 classes).",
    )
    _save(fig, "metodologia_artigos/cara-insects-comparativo.svg")

    # 4. metodologia_artigos/upf-insects-auc-e-regimes.svg
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.75, bottom=0.15, wspace=0.25)
    ua_s = _summary_map(HOMELAB / "upf-insects-abrupt/aggregate_summary.csv")
    ur_s = _summary_map(HOMELAB / "upf-insects-reoccurring/aggregate_summary.csv")
    u_all = [
        "oracle",
        "upf",
        "cara",
        "cara_cumulative",
        "cara_periodic",
        "adwin_5",
        "fhddm_5",
        "kswin_5",
        "fhddm_50",
        "adwin_50",
        "kswin_50",
    ]
    _grouped_hbars_panel(
        axes[0],
        [_label(p) for p in u_all],
        [
            ("INSECTS Abrupto", "#176B91", [ua_s[(p, "price_grid", "combined_cost_auc")][0] for p in u_all]),
            (
                "INSECTS Recorrente",
                "#087F78",
                [ur_s[(p, "price_grid", "combined_cost_auc")][0] for p in u_all],
            ),
        ],
        "Integral trapezoidal do custo combinado",
        "AUC do Custo Combinado (↓ melhor)",
        decimals=3,
    )
    u_reg = ["oracle", "upf", "cara", "cara_cumulative", "cara_periodic", "adwin_5", "fhddm_5", "kswin_5"]
    _grouped_hbars_panel(
        axes[1],
        [_label(p) for p in u_reg],
        [
            ("Abrupto · Low", "#176B91", [ua_s[(p, "low", "retrains")][0] for p in u_reg]),
            ("Abrupto · High", "#93C5FD", [ua_s[(p, "high", "retrains")][0] for p in u_reg]),
            ("Recorrente · Low", "#087F78", [ur_s[(p, "low", "retrains")][0] for p in u_reg]),
            ("Recorrente · High", "#99F6E4", [ur_s[(p, "high", "retrains")][0] for p in u_reg]),
        ],
        "Média de retreinamentos (seeds 41–43)",
        "Retreinamentos: Regime Barato vs. Caro",
        decimals=2,
    )
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper left", bbox_to_anchor=(0.06, 0.89), ncol=1, frameon=False, fontsize=9.5)
    fig.legend(h2, l2, loc="upper right", bbox_to_anchor=(0.97, 0.89), ncol=2, frameon=False, fontsize=9.5)
    _title_and_footer(
        fig,
        "Protocolo UPF (2025) em INSECTS: AUC do Custo Combinado e Sensibilidade ao Custo",
        "Fonte: evidencias/homelab (seeds 41, 42 e 43, regimes low e high).",
    )
    _save(fig, "metodologia_artigos/upf-insects-auc-e-regimes.svg")

    # 5. metodologia_artigos/tradeoff-acuracia-retreinos-4streams.svg
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.8))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.12, hspace=0.38, wspace=0.22)
    for ax, (cara_dir, upf_dir, _, dlabel) in zip(axes.flat, DATASETS, strict=True):
        cs = _summary_map(HOMELAB / cara_dir / "benchmark_summary.csv")
        us = _summary_map(HOMELAB / upf_dir / "aggregate_summary.csv")
        ax.set_title(dlabel, loc="left", fontweight="bold", fontsize=11.5)
        ax.grid(True, linestyle="--", color=GRID, linewidth=0.7)
        for p in [
            "cara",
            "cara_cumulative",
            "cara_periodic",
            "oracle_staleness",
            "adwin",
            "ddm",
            "markov",
            "frozen",
        ]:
            if (p, "price_grid", "retrains") in cs:
                ax.scatter(
                    cs[(p, "price_grid", "retrains")][0],
                    cs[(p, "price_grid", "average_accuracy")][0],
                    color=_color(p),
                    marker="o",
                    s=44,
                )
        for p in ["upf", "cara", "oracle", "adwin_5", "fhddm_5", "kswin_5"]:
            if (p, "high", "retrains") in us:
                ax.scatter(
                    us[(p, "high", "retrains")][0],
                    us[(p, "high", "average_accuracy")][0],
                    color=_color(p),
                    marker="D",
                    s=40,
                )
        ax.set_xlabel(
            "Retreinamentos médios",
            fontsize=10.5,
        )
        ax.set_ylabel(
            "Acurácia média",
            fontsize=10.5,
        )
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    leg = [
        Line2D([], [], color=INK, marker="o", linestyle="", markersize=6, label="Protocolo CARA"),
        Line2D([], [], color=INK, marker="D", linestyle="", markersize=6, label="Protocolo UPF"),
        Line2D([], [], color=_color("cara"), marker="o", linestyle="", markersize=6, label="CARA-T"),
        Line2D([], [], color=_color("upf"), marker="D", linestyle="", markersize=6, label="UPF"),
        Line2D([], [], color=_color("oracle"), marker="o", linestyle="", markersize=6, label="Oracle"),
    ]
    fig.legend(
        handles=leg, loc="upper center", bbox_to_anchor=(0.50, 0.91), ncol=5, frameon=False, fontsize=10
    )
    _title_and_footer(
        fig,
        "Fronteira Acurácia vs. Retreinamentos nos 4 fluxos (CARA e UPF)",
        "Círculos: protocolo CARA (grade κ). Losangos: protocolo UPF (regime high). Seeds 41–43.",
    )
    _save(fig, "metodologia_artigos/tradeoff-acuracia-retreinos-4streams.svg")


def main():
    apply_style()
    gen_qualidade_e_recursos()
    gen_temporal_stacked()
    gen_aws_2x2_grids()
    gen_drift_and_retreinos()
    gen_regimes_e_matrizes()
    gen_papers_and_metodologia()
    svgs = list(OUT.rglob("*.svg"))
    pngs = list(OUT.rglob("*.png"))
    print(f"Generated {len(svgs)} SVGs and {len(pngs)} PNGs matching reference layouts under {OUT}")


if __name__ == "__main__":
    main()
