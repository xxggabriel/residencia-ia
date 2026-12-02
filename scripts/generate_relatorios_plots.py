#!/usr/bin/env python3
"""Generate all analytical and diagnostic plots for docs/relatorios/plot/.

Reads directly from:
- state/prequential/exports/prequential-metrics--20261201t181805216562z/ (or .zip)
- S3 granular cache (alarms.parquet, decisions.parquet, batches.parquet)
- Summary CSV/Parquet tables in SUMMARY_DIR

Follows notebooks/benchmark_plot_style.py (Arial >= 11pt, canonical palette, 300 DPI).
Enforces the seed determinism rule: only shows 3-seed variance / per-seed plots where
actual variance exists across seeds (UPF in INSECTS and Random Forest).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))
import benchmark_plot_style as bps  # noqa: E402

INK = bps.INK
MUTED = bps.MUTED
GRID = bps.GRID
BLUE = bps.BLUE
TEAL = bps.TEAL
ORANGE = bps.ORANGE
DRIFT_COL = "#B22222"

DEFAULT_EXPORT_DIR = (
    ROOT / "state" / "prequential" / "exports" / "prequential-metrics--20261201t181805216562z"
)
DEFAULT_ZPATH = ROOT / "state" / "prequential" / "exports" / "prequential-metrics--20261201t181805216562z.zip"
DEFAULT_PLOT_DIR = ROOT / "docs" / "relatorios" / "plot"
DEFAULT_SUMMARY_DIR = Path(
    "/Users/gabrieloliveira/.gemini/antigravity/brain/07270cd3-2a28-4f8d-99bd-d499829885a6/scratch/summary"
)
DEFAULT_S3_CACHE_DIR = Path(
    "/Users/gabrieloliveira/.gemini/antigravity/brain/07270cd3-2a28-4f8d-99bd-d499829885a6/scratch/s3_cache"
)

POLICY_COLORS = {
    "frozen": bps.POLICY_COLORS["frozen"],
    "cara": bps.POLICY_COLORS["cara"],
    "cara_cumulative": "#0F4C6C",
    "cara_periodic": "#3D85A7",
    "upf": bps.POLICY_COLORS["upf"],
    "oracle": bps.POLICY_COLORS["oracle"],
    "adwin_refit": bps.POLICY_COLORS["adwin"],
    "adwin_finetune": "#10A39A",
    "ddm_refit": bps.POLICY_COLORS["ddm"],
    "ddm_finetune": "#88B0CE",
    "periodic_refit_history": bps.POLICY_COLORS["periodic"],
    "periodic_refit_recent": "#D9AE4E",
    "periodic_finetune_history": "#A55A83",
    "periodic_finetune_recent": "#C982A8",
}

POLICY_LABELS = {
    "frozen": "Congelado",
    "cara": "CARA",
    "cara_cumulative": "CARA Cumulativa",
    "cara_periodic": "CARA Periódica",
    "upf": "UPF",
    "oracle": "Oracle (ref.)",
    "adwin_refit": "ADWIN Refit",
    "adwin_finetune": "ADWIN FT",
    "ddm_refit": "DDM Refit",
    "ddm_finetune": "DDM FT",
    "periodic_refit_history": "Periód. Refit (Hist.)",
    "periodic_refit_recent": "Periód. Refit (Rec.)",
    "periodic_finetune_history": "Periód. FT (Hist.)",
    "periodic_finetune_recent": "Periód. FT (Rec.)",
}

CAUSAL_POLICIES = [p for p in POLICY_LABELS if p != "oracle"]

DATASET_LABELS = {
    "electricity": "Electricity",
    "airlines": "Airlines",
    "insects_abrupt_imbalanced": "INSECTS Abrupto",
    "insects_incremental_abrupt_reoccurring_imbalanced": "INSECTS Recorrente",
}

DATASETS_ORDER = [
    "electricity",
    "airlines",
    "insects_abrupt_imbalanced",
    "insects_incremental_abrupt_reoccurring_imbalanced",
]

CHANGEPOINTS_EVENTS = {
    "insects_abrupt_imbalanced": [83859, 128651, 182320, 242883, 268380],
    "insects_incremental_abrupt_reoccurring_imbalanced": [150683, 301365],
}

CHANGEPOINTS_BATCH_X = {
    "insects_abrupt_imbalanced": [7.39, 11.87, 17.23, 23.29, 25.84],
    "insects_incremental_abrupt_reoccurring_imbalanced": [14.07, 29.14],
}


def _pct(val, _):
    return f"{round(val * 100):d}%"


def is_long_ds(ds: str) -> bool:
    return ds.startswith("insects")


def _read_export_csv(export_dir: Path, zpath: Path, rel_path: str) -> pd.DataFrame:
    f = export_dir / rel_path
    if f.exists():
        return pd.read_csv(f)
    with zipfile.ZipFile(zpath) as z:
        return pd.read_csv(z.open(rel_path))


def _read_export_parquet(export_dir: Path, zpath: Path, rel_path: str, filters=None) -> pd.DataFrame:
    f = export_dir / rel_path
    if f.exists():
        return pd.read_parquet(f, filters=filters)
    with zipfile.ZipFile(zpath) as z:
        return pd.read_parquet(io.BytesIO(z.read(rel_path)), filters=filters)


def pareto_front(df: pd.DataFrame, x_col: str, y_col: str, minimize_x=True, maximize_y=True) -> np.ndarray:
    """Return boolean mask of Pareto-optimal rows."""
    pts = df[[x_col, y_col]].values
    is_opt = np.ones(len(df), dtype=bool)
    for i in range(len(df)):
        if np.isnan(pts[i]).any():
            is_opt[i] = False
            continue
        for j in range(len(df)):
            if i == j or np.isnan(pts[j]).any():
                continue
            bx = pts[j, 0] <= pts[i, 0] if minimize_x else pts[j, 0] >= pts[i, 0]
            by = pts[j, 1] >= pts[i, 1] if maximize_y else pts[j, 1] <= pts[i, 1]
            sx = pts[j, 0] < pts[i, 0] if minimize_x else pts[j, 0] > pts[i, 0]
            sy = pts[j, 1] > pts[i, 1] if maximize_y else pts[j, 1] < pts[i, 1]
            if bx and by and (sx or sy):
                is_opt[i] = False
                break
    return is_opt


# ---------------------------------------------------------------------------
# 0. Campaign Coverage & Seed Determinism Plot (Chapter 01)
# ---------------------------------------------------------------------------
def plot_coverage_and_determinism(export_dir: Path, zpath: Path, plot_dir: Path):
    cob = _read_export_csv(export_dir, zpath, "cobertura.csv")
    mg = _read_export_csv(export_dir, zpath, "metricas_gerais.csv")

    profiles_order = [
        "electricity-upf",
        "airlines-upf",
        "insects-abrupt-retraining",
        "insects-reoccurring-retraining",
        "insects-abrupt-streaming",
        "insects-reoccurring-streaming",
    ]
    prof_labels = {
        "electricity-upf": "Electricity (UPF)",
        "airlines-upf": "Airlines (UPF)",
        "insects-abrupt-retraining": "INSECTS Abrupto (Retrain)",
        "insects-reoccurring-retraining": "INSECTS Recorrente (Retrain)",
        "insects-abrupt-streaming": "INSECTS Abrupto (Stream)",
        "insects-reoccurring-streaming": "INSECTS Recorrente (Stream)",
    }

    fig, axes = plt.subplots(
        1, 2, figsize=(16.5, 5.8), constrained_layout=True, gridspec_kw={"width_ratios": [1.25, 1.0]}
    )

    # Panel A: Campaign Coverage
    ax = axes[0]
    y = np.arange(len(profiles_order))
    orig_c, reex_c, fail_c, run_c = [], [], [], []
    for prof in profiles_order:
        sub = cob[cob["profile"] == prof]
        orig_c.append(int((sub["selected_round"] == "original").sum()))
        reex_c.append(int((sub["selected_round"] == "reexecucao").sum()))
        miss = sub[sub["selected_round"].isna()]
        fail_c.append(int((miss["reexecucao_batch_status"] == "FAILED").sum()))
        run_c.append(int((miss["reexecucao_batch_status"] == "RUNNING").sum()))

    orig_c = np.array(orig_c)
    reex_c = np.array(reex_c)
    fail_c = np.array(fail_c)
    run_c = np.array(run_c)
    tot = orig_c + reex_c + fail_c + run_c

    ax.barh(y, orig_c, height=0.58, color=BLUE, label="Concluídas (original)")
    ax.barh(y, reex_c, left=orig_c, height=0.58, color=TEAL, label="Concluídas (reexecução)")
    ax.barh(y, fail_c, left=orig_c + reex_c, height=0.58, color=ORANGE, label="FAILED")
    ax.barh(y, run_c, left=orig_c + reex_c + fail_c, height=0.58, color="#C39327", label="RUNNING")

    for yi, o, r, f, rn, t in zip(y, orig_c, reex_c, fail_c, run_c, tot):
        inc = o + r
        pct = inc / t * 100.0
        ax.text(t + 6, yi, f"{inc}/{t} ({pct:.1f}%)", va="center", ha="left", fontsize=11, color=INK)

    ax.set_xlim(0, max(tot) * 1.24)
    ax.set_yticks(y)
    ax.set_yticklabels([prof_labels[p] for p in profiles_order], fontsize=11, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("Trajetórias planejadas", fontsize=11, color=MUTED)
    ax.set_title(
        "A. Cobertura da Campanha AWS (1.185 / 1.212 = 97,8%)", fontsize=11.5, fontweight="bold", color=INK
    )
    ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)

    # Panel B: Determinism vs Stochasticity across operational tuples (count > 1)
    ax1 = axes[1]
    op = mg[mg["alpha"].isna() | np.isclose(mg["alpha"], 0.30, atol=1e-4)].copy()
    g = op.groupby(["dataset", "model", "policy"])[["accuracy", "macro_f1", "log_loss"]].agg(
        ["count", lambda s: s.std(ddof=1)]
    )
    g.columns = [f"{c}_{'sd' if s == '<lambda_0>' else s}" for c, s in g.columns]
    g = g.reset_index()
    g = g[g["accuracy_count"] > 1].copy()
    g["is_stoch"] = (
        (g["accuracy_sd"].fillna(0) > 1e-12)
        | (g["macro_f1_sd"].fillna(0) > 1e-12)
        | (g["log_loss_sd"].fillna(0) > 1e-12)
    )

    cats = [
        (
            "XGBoost\n(não-UPF / UPF UPF-2)",
            (g["model"] == "xgboost") & (~g["is_stoch"]),
            (g["model"] == "xgboost") & (g["is_stoch"]),
        ),
        (
            "Random Forest\n(INSECTS)",
            (g["model"] == "rf") & (~g["is_stoch"]),
            (g["model"] == "rf") & (g["is_stoch"]),
        ),
        (
            "Streaming\n(River)",
            (~g["model"].isin(["xgboost", "rf"])) & (~g["is_stoch"]),
            (~g["model"].isin(["xgboost", "rf"])) & (g["is_stoch"]),
        ),
    ]
    cat_labels = ["XGBoost\n(4 campanhas)", "Random Forest\n(INSECTS)", "Streaming River\n(INSECTS)"]
    det_counts = [int(m_det.sum()) for _, m_det, _ in cats]
    sto_counts = [int(m_sto.sum()) for _, _, m_sto in cats]

    x = np.arange(len(cat_labels))
    w = 0.36
    ax1.bar(x - w / 2, det_counts, width=w, color=BLUE, label="Determinístico (DP = 0)")
    ax1.bar(x + w / 2, sto_counts, width=w, color=ORANGE, label="Estocástico (DP > 0 entre seeds)")
    for xi, d, s in zip(x, det_counts, sto_counts):
        ax1.text(
            xi - w / 2, d + 1.0, str(d), ha="center", va="bottom", fontsize=11, color=INK, fontweight="bold"
        )
        ax1.text(
            xi + w / 2, s + 1.0, str(s), ha="center", va="bottom", fontsize=11, color=INK, fontweight="bold"
        )

    ax1.set_ylim(0, max(det_counts) * 1.18)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_labels, fontsize=11, color=INK)
    ax1.set_ylabel("Tuplas (dataset, modelo, política) com ≥2 seeds", fontsize=11, color=MUTED)
    ax1.set_title(
        "B. Determinismo vs. Variação Real entre Seeds", fontsize=11.5, fontweight="bold", color=INK
    )
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)

    fig.suptitle(
        "Cobertura Experimental da Campanha AWS e Regime de Determinismo entre Seeds (42, 43, 44)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    out = plot_dir / "cobertura-campanhas-aws.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out.name)


# ---------------------------------------------------------------------------
# 1. Dataset Quality & Resource Detail Plots (Chapters 02-05)
# ---------------------------------------------------------------------------
def plot_dataset_details(summary_dir: Path, plot_dir: Path):
    df_q = pd.read_csv(summary_dir / "quality_summary.csv")
    df_r = pd.read_csv(summary_dir / "resources_summary.csv")

    for ds in DATASETS_ORDER:
        sub = (
            df_q[(df_q["dataset"] == ds) & (df_q["model"] == "xgboost")]
            .sort_values("macro_f1_mean")
            .reset_index(drop=True)
        )
        y = np.arange(len(sub))
        labels = [POLICY_LABELS.get(p, p) for p in sub["policy"]]
        colors = [POLICY_COLORS.get(p, "#718390") for p in sub["policy"]]
        metrics = [
            ("accuracy", "Acurácia", True),
            ("macro_f1", "F1 Macro", True),
            ("balanced_accuracy", "Balanced Accuracy", True),
            ("average_precision", "AP (PR-AUC)", True),
            ("roc_auc", "ROC-AUC", True),
            ("log_loss", "Log Loss (menor = melhor)", False),
        ]
        fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), sharey=True, constrained_layout=True)
        for idx, (col, title, hb) in enumerate(metrics):
            ax = axes.ravel()[idx]
            means = sub[f"{col}_mean"].values
            sds = sub[f"{col}_sd"].fillna(0.0).values
            ax.hlines(y, xmin=means.min() * 0.95 if hb else 0, xmax=means, color=colors, alpha=0.35, lw=2.2)
            nz = sds > 1e-6
            if nz.any():
                ax.errorbar(
                    means[nz],
                    y[nz],
                    xerr=sds[nz],
                    fmt="none",
                    ecolor=INK,
                    elinewidth=1.2,
                    capsize=3,
                    zorder=3,
                )
            ax.scatter(means, y, c=colors, s=55, zorder=4, edgecolors="white", linewidths=0.7)
            xmin, xmax = means.min(), means.max()
            span = max(xmax - xmin, 0.02)
            ax.set_xlim(max(0.0, xmin - span * 0.18), xmax + span * 0.34)
            for yi, m_val, sd_val in zip(y, means, sds):
                ax.text(
                    m_val + sd_val + span * 0.03,
                    yi,
                    f"{m_val:.3f}",
                    va="center",
                    ha="left",
                    fontsize=11,
                    color=INK,
                )
            ax.set_title(title, fontsize=11.5, fontweight="bold", color=INK, pad=8)
            ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7, alpha=0.8)
            ax.set_axisbelow(True)
            if idx % 3 == 0:
                ax.set_yticks(y)
                ax.set_yticklabels(labels, fontsize=11, color=INK)

        if ds.startswith("insects"):
            subtitle_note = " (UPF: média ± DP de 3 seeds; demais determinísticas)"
        elif ds == "electricity":
            subtitle_note = " (Oracle ref. retrospectiva em α = 0,295)"
        else:
            subtitle_note = ""
        fig.suptitle(
            f"Qualidade Preditiva por Política — {DATASET_LABELS[ds]} (XGBoost, α = 0,30{subtitle_note})",
            fontsize=13.5,
            fontweight="bold",
            color=INK,
        )
        fig.savefig(plot_dir / f"detalhe-qualidade-{ds}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # Resources
        sub_r = df_r[(df_r["dataset"] == ds) & (df_r["model"] == "xgboost")].copy()
        sub_m = (
            sub_r.merge(sub[["policy", "macro_f1_mean"]], on="policy")
            .sort_values("wall_seconds_mean")
            .reset_index(drop=True)
        )
        y = np.arange(len(sub_m))
        labels = [POLICY_LABELS.get(p, p) for p in sub_m["policy"]]

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(16.5, 6.8),
            sharey=True,
            constrained_layout=True,
            gridspec_kw={"width_ratios": [1.5, 0.9, 1.3]},
        )
        ax0 = axes[0]
        phases = [
            ("initial_fit_seconds_mean", "Fit inicial", "#718390"),
            ("candidate_fit_seconds_mean", "Fit candidatos", BLUE),
            ("factual_inference_seconds_mean", "Inferência factual", TEAL),
            ("replay_seconds_mean", "Replay", "#C39327"),
            ("policy_seconds_mean", "Política/Detect.", ORANGE),
        ]
        left = np.zeros(len(sub_m))
        for col, pname, pcol in phases:
            vals = sub_m[col].fillna(0.0).values
            ax0.barh(y, vals, left=left, height=0.62, label=pname, color=pcol, alpha=0.9)
            left += vals
        walls = sub_m["wall_seconds_mean"].values
        max_w = max(walls.max(), left.max())
        for yi, w_val in zip(y, walls):
            ax0.text(
                max(w_val, left[yi]) + max_w * 0.02,
                yi,
                f"{w_val:.1f}s",
                va="center",
                ha="left",
                fontsize=11,
                color=INK,
            )
        ax0.set_xlim(0, max_w * 1.22)
        ax0.set_yticks(y)
        ax0.set_yticklabels(labels, fontsize=11, color=INK)
        ax0.set_xlabel("Tempo (segundos)", fontsize=11, color=MUTED)
        ax0.set_title(
            "Decomposição do Tempo (Wall-clock)", fontsize=11.5, fontweight="bold", color=INK, pad=8
        )
        ax0.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)
        ax0.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)

        ax1 = axes[1]
        rss_mib = sub_m["peak_rss_mean"].values / (1024.0**2)
        ax1.barh(y, rss_mib, height=0.6, color="#608AAB", alpha=0.88)
        max_r = rss_mib.max()
        for yi, r_val in zip(y, rss_mib):
            ax1.text(r_val + max_r * 0.02, yi, f"{r_val:.0f}", va="center", ha="left", fontsize=11, color=INK)
        ax1.set_xlim(0, max_r * 1.22)
        ax1.set_xlabel("Pico de Memória RSS (MiB)", fontsize=11, color=MUTED)
        ax1.set_title("Pico de Memória (peak_rss)", fontsize=11.5, fontweight="bold", color=INK, pad=8)
        ax1.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)

        ax2 = axes[2]
        h = 0.25
        ff = sub_m["full_fits_mean"].fillna(0.0).values
        ft = sub_m["fine_tunes_mean"].fillna(0.0).values
        dr = sub_m["detector_resets_mean"].fillna(0.0).values
        ax2.barh(y + h, ff, height=h, label="full_fits", color=BLUE)
        ax2.barh(y, ft, height=h, label="fine_tunes", color="#A55A83")
        ax2.barh(y - h, dr, height=h, label="detector_resets", color=TEAL)
        max_c = max(ff.max(), ft.max(), dr.max(), 1.0)
        for yi in y:
            parts = []
            if ff[yi] > 0:
                parts.append(f"R:{ff[yi]:.1f}" if (ff[yi] % 1 > 0.05) else f"R:{ff[yi]:.0f}")
            if ft[yi] > 0:
                parts.append(f"FT:{ft[yi]:.0f}")
            if dr[yi] > 0:
                parts.append(f"Det:{dr[yi]:.0f}")
            txt = " ".join(parts) if parts else "0"
            ax2.text(
                max(ff[yi], ft[yi], dr[yi]) + max_c * 0.02,
                yi,
                txt,
                va="center",
                ha="left",
                fontsize=11,
                color=INK,
            )
        ax2.set_xlim(0, max_c * 1.48)
        ax2.set_xlabel("Contagem de eventos", fontsize=11, color=MUTED)
        ax2.set_title("Atualizações e Resets de Detector", fontsize=11.5, fontweight="bold", color=INK, pad=8)
        ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)
        ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)

        fig.suptitle(
            f"Recursos Computacionais e Atualizações — {DATASET_LABELS[ds]} (XGBoost, α = 0,30)",
            fontsize=13.5,
            fontweight="bold",
            color=INK,
        )
        fig.savefig(plot_dir / f"detalhe-recursos-{ds}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    print("Dataset detail plots generated.")


# ---------------------------------------------------------------------------
# 2. Candidatos e Modelo em Uso (52 + 6 UPF per-seed = 58 plots)
# ---------------------------------------------------------------------------
def _draw_candidatos_uso(
    ds: str,
    pol: str,
    piv_acc: pd.DataFrame,
    piv_f1: pd.DataFrame,
    periods: np.ndarray,
    acc_mean: np.ndarray,
    f1_mean: np.ndarray,
    retrain_batches: set[int],
    out_path: Path,
    title_suffix: str = "",
    acc_sd: np.ndarray | None = None,
    f1_sd: np.ndarray | None = None,
):
    cmap_acc = LinearSegmentedColormap.from_list("acc_blue", ["#F1F7FA", "#75AEC2", "#164D68"])
    cmap_acc.set_bad("#F4F6F7")
    cmap_f1 = LinearSegmentedColormap.from_list("f1_terra", ["#FBF3EE", "#E29B6B", "#9E4116"])
    cmap_f1.set_bad("#F4F6F7")

    n_ver, n_bat = piv_acc.shape
    acc_mat = piv_acc.values
    f1_mat = piv_f1.values

    is_long = n_bat > 15
    fig_w = 10.6 if is_long else 8.6
    fig_h = 9.4 if is_long else 8.6
    fig, (ax_acc, ax_f1, lower) = plt.subplots(
        3,
        1,
        figsize=(fig_w, fig_h),
        gridspec_kw={"height_ratios": [0.95, 0.95, 1.15], "hspace": 0.44},
    )
    fig.subplots_adjust(left=0.10, right=0.86, top=0.91, bottom=0.12)

    all_batches = list(piv_acc.columns)
    versions = list(piv_acc.index)

    def _style_matrix_ax(ax, mat, cmap, title, cb_title, cb_color):
        img = ax.imshow(
            np.ma.masked_invalid(mat),
            origin="upper",
            aspect="auto",
            vmin=0.0,
            vmax=1.0,
            cmap=cmap,
            interpolation="nearest",
        )
        if is_long:
            xt = list(range(0, n_bat, 5))
            ax.set_xticks(xt)
            ax.set_xticklabels([f"D{all_batches[i]}" for i in xt], fontsize=11)
            y_step = max(1, n_ver // 5)
            yt = list(range(0, n_ver, y_step))
            ax.set_yticks(yt)
            ax.set_yticklabels([f"M{versions[i]}" for i in yt], fontsize=11)
        else:
            ax.set_xticks(range(n_bat))
            ax.set_xticklabels([f"D{b}" for b in all_batches], fontsize=11)
            ax.set_yticks(range(n_ver))
            ax.set_yticklabels([f"M{v}" for v in versions], fontsize=11)
        ax.set_ylabel("Candidato", fontsize=11, color=MUTED)
        ax.set_title(title, fontsize=11, fontweight="bold", color=INK, loc="left", pad=5)
        b = ax.get_position()
        cax = fig.add_axes([0.885, b.y0, 0.020, b.height])
        cb = fig.colorbar(img, cax=cax, ticks=[0.0, 0.5, 1.0])
        cb.ax.yaxis.set_major_formatter(FuncFormatter(_pct))
        cb.ax.tick_params(labelsize=11)
        cb.ax.set_title(cb_title, fontsize=11, color=cb_color, pad=4)

    _style_matrix_ax(ax_acc, acc_mat, cmap_acc, "Candidatos — Acurácia", "Acc", BLUE)
    _style_matrix_ax(ax_f1, f1_mat, cmap_f1, "Candidatos — F1 Macro", "F1", ORANGE)
    ax_f1.set_xlabel("Lote avaliado", fontsize=11, color=MUTED)

    if acc_sd is not None and acc_sd.max() > 1e-6:
        lower.fill_between(
            periods,
            np.clip(acc_mean - acc_sd, 0, 1),
            np.clip(acc_mean + acc_sd, 0, 1),
            color=BLUE,
            alpha=0.14,
            lw=0,
        )
    if f1_sd is not None and f1_sd.max() > 1e-6:
        lower.fill_between(
            periods,
            np.clip(f1_mean - f1_sd, 0, 1),
            np.clip(f1_mean + f1_sd, 0, 1),
            color=ORANGE,
            alpha=0.14,
            lw=0,
        )

    lower.plot(
        periods,
        acc_mean,
        color=BLUE,
        lw=2.2,
        marker="o" if not is_long else None,
        ms=4.5,
        label="Acurácia em uso",
    )
    lower.plot(
        periods,
        f1_mean,
        color=ORANGE,
        lw=2.2,
        linestyle="-",
        marker="^" if not is_long else None,
        ms=4.5,
        label="F1 Macro em uso",
    )

    upd_sorted = sorted(b for b in retrain_batches if b in set(periods))
    for i, b in enumerate(upd_sorted):
        lower.axvline(
            b,
            color=TEAL,
            linestyle="--",
            lw=1.05,
            alpha=0.60,
            zorder=2,
            label="Atualização do modelo" if i == 0 else None,
        )

    cps = CHANGEPOINTS_BATCH_X.get(ds, [])
    for i, cp_x in enumerate(cps):
        lower.axvspan(cp_x - 0.25, cp_x + 0.25, color=DRIFT_COL, alpha=0.10, zorder=1)
        lower.axvline(
            cp_x,
            color=DRIFT_COL,
            linestyle="-.",
            lw=2.3,
            alpha=0.92,
            zorder=3,
            label="Drift real (changepoint)" if i == 0 else None,
        )

    if is_long:
        xt_l = periods[::5]
        lower.set_xticks(xt_l)
        lower.set_xticklabels([f"D{p}" for p in xt_l], fontsize=11)
    else:
        lower.set_xticks(periods)
        lower.set_xticklabels([f"D{p}" for p in periods], fontsize=11)

    low_all = min(acc_mean.min(), f1_mean.min())
    high_all = max(acc_mean.max(), f1_mean.max())
    lower.set_ylim(max(0.0, float(low_all) - 0.06), min(1.0, float(high_all) + 0.06))
    lower.yaxis.set_major_formatter(FuncFormatter(_pct))
    lower.grid(axis="y", color=GRID, linestyle="-", linewidth=0.7)
    lower.set_axisbelow(True)
    lower.set_xlabel("Lote atendido pelo modelo em uso", fontsize=11, color=MUTED)
    lower.set_ylabel("Desempenho em uso", fontsize=11, color=MUTED)
    lower.set_title(
        "Modelo em uso (Acurácia, F1 Macro, Atualizações e Drift Real)",
        fontsize=11,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=6,
    )

    handles = [
        Line2D([], [], color=BLUE, marker="o", lw=2.2, label="Acurácia em uso"),
        Line2D([], [], color=ORANGE, marker="^", lw=2.2, label="F1 Macro em uso"),
        Line2D([], [], color=TEAL, linestyle="--", lw=1.4, label="Atualização do modelo"),
    ]
    if cps:
        handles.append(
            Line2D([], [], color=DRIFT_COL, linestyle="-.", lw=2.3, label="Drift real (changepoint)")
        )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.47, 0.015),
        ncols=len(handles),
        frameon=False,
        fontsize=11,
    )

    fig.suptitle(
        f"{DATASET_LABELS[ds]} — {POLICY_LABELS.get(pol, pol)}: candidatos e modelo em uso{title_suffix}",
        x=0.10,
        y=0.965,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_all_candidatos_uso(export_dir: Path, zpath: Path, s3_cache_dir: Path, plot_dir: Path):
    mg = _read_export_csv(export_dir, zpath, "metricas_gerais.csv")
    op_mg = mg[mg["alpha"].isna() | np.isclose(mg["alpha"], 0.30, atol=1e-4)]
    op_rids = set(op_mg[op_mg["model"] == "xgboost"]["run_id"].tolist())

    rep = _read_export_parquet(
        export_dir, zpath, "tabelas/replay.parquet", filters=[("model", "==", "xgboost")]
    )
    rep = rep[rep["run_id"].isin(op_rids)].copy()
    met = _read_export_parquet(
        export_dir,
        zpath,
        "tabelas/metrics.parquet",
        filters=[("model", "==", "xgboost"), ("cohort", "==", "factual")],
    )
    met = met[met["run_id"].isin(op_rids) & met["batch"].notna()].copy()

    dec = pd.read_parquet(s3_cache_dir / "decisions.parquet")
    dec = dec[(dec["model"] == "xgboost") & (dec["action"] != "keep")].copy()

    count = 0
    for ds in DATASETS_ORDER:
        rep_ds = rep[rep["dataset"] == ds]
        met_ds = met[met["dataset"] == ds]
        dec_ds = dec[dec["dataset"] == ds]
        for pol in sorted(met_ds["policy"].unique()):
            r_sub = rep_ds[rep_ds["policy"] == pol]
            m_sub = met_ds[met_ds["policy"] == pol]
            d_sub = dec_ds[dec_ds["policy"] == pol]
            all_batches = sorted(m_sub["batch"].astype(int).unique())

            if pol == "upf" and ds.startswith("insects"):
                for sd_val in [42, 43, 44]:
                    rs = r_sub[r_sub["seed"] == sd_val]
                    ms = m_sub[m_sub["seed"] == sd_val].sort_values("batch")
                    ds_dec = d_sub[d_sub["seed"] == sd_val]
                    p_acc = rs.pivot(index="version", columns="batch", values="accuracy").reindex(
                        columns=all_batches
                    )
                    p_f1 = rs.pivot(index="version", columns="batch", values="macro_f1").reindex(
                        columns=all_batches
                    )
                    retrains = set((ds_dec["batch"].astype(int) + 1).tolist())
                    _draw_candidatos_uso(
                        ds,
                        pol,
                        p_acc,
                        p_f1,
                        ms["batch"].astype(int).values,
                        ms["accuracy"].values,
                        ms["macro_f1"].values,
                        retrains,
                        plot_dir / f"candidatos-uso-{ds}-{pol}-seed{sd_val}.png",
                        title_suffix=f" (seed {sd_val})",
                    )
                    count += 1
                piv_acc = (
                    r_sub.groupby(["version", "batch"])["accuracy"]
                    .mean()
                    .unstack("batch")
                    .reindex(columns=all_batches)
                )
                piv_f1 = (
                    r_sub.groupby(["version", "batch"])["macro_f1"]
                    .mean()
                    .unstack("batch")
                    .reindex(columns=all_batches)
                )
                acc_agg = (
                    m_sub.groupby("batch")["accuracy"].agg(["mean", lambda s: s.std(ddof=1)]).sort_index()
                )
                f1_agg = (
                    m_sub.groupby("batch")["macro_f1"].agg(["mean", lambda s: s.std(ddof=1)]).sort_index()
                )
                retrains = set((d_sub["batch"].astype(int) + 1).tolist())
                _draw_candidatos_uso(
                    ds,
                    pol,
                    piv_acc,
                    piv_f1,
                    acc_agg.index.astype(int).values,
                    acc_agg["mean"].values,
                    f1_agg["mean"].values,
                    retrains,
                    plot_dir / f"candidatos-uso-{ds}-{pol}.png",
                    title_suffix=" (média ± DP, 3 seeds)",
                    acc_sd=acc_agg["<lambda_0>"].fillna(0).values,
                    f1_sd=f1_agg["<lambda_0>"].fillna(0).values,
                )
                count += 1
            else:
                rs = r_sub[r_sub["seed"] == 42]
                ms = m_sub[m_sub["seed"] == 42].sort_values("batch")
                ds_dec = d_sub[d_sub["seed"] == 42]
                p_acc = rs.pivot(index="version", columns="batch", values="accuracy").reindex(
                    columns=all_batches
                )
                p_f1 = rs.pivot(index="version", columns="batch", values="macro_f1").reindex(
                    columns=all_batches
                )
                retrains = set((ds_dec["batch"].astype(int) + 1).tolist())
                _draw_candidatos_uso(
                    ds,
                    pol,
                    p_acc,
                    p_f1,
                    ms["batch"].astype(int).values,
                    ms["accuracy"].values,
                    ms["macro_f1"].values,
                    retrains,
                    plot_dir / f"candidatos-uso-{ds}-{pol}.png",
                    title_suffix="",
                )
                count += 1
    print(f"Generated {count} candidatos-uso plots.")


# ---------------------------------------------------------------------------
# 3. INSECTS Model Families & Per-Class Recall + Confusion Matrices (Ch 04-05)
# ---------------------------------------------------------------------------
def plot_insects_models_and_classes(export_dir: Path, zpath: Path, summary_dir: Path, plot_dir: Path):
    df_q = pd.read_csv(summary_dir / "quality_summary.csv")

    # A. Model families comparison (XGBoost key policies + RF + Streaming)
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2), constrained_layout=True)
    datasets = ["insects_abrupt_imbalanced", "insects_incremental_abrupt_reoccurring_imbalanced"]

    model_pretty = {
        "xgboost": "XGBoost",
        "rf": "RF",
        "leveraging_bagging": "Lev. Bagging",
        "naive_bayes": "Naive Bayes",
        "hoeffding": "Hoeffding",
        "majority": "Majority",
        "no_change": "No Change",
        "arf": "ARF",
    }

    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        sub = df_q[df_q["dataset"] == ds].copy()
        # Keep representative XGBoost policies + all RF + all non-frozen Streaming (plus ARF frozen)
        keep_mask = (
            (
                (sub["model"] == "xgboost")
                & (
                    sub["policy"].isin(
                        [
                            "cara",
                            "periodic_refit_history",
                            "adwin_refit",
                            "periodic_refit_recent",
                            "ddm_refit",
                            "upf",
                            "frozen",
                        ]
                    )
                )
            )
            | (sub["model"] == "rf")
            | (
                (~sub["model"].isin(["xgboost", "rf"]))
                & ((sub["policy"] == "online") | (sub["model"] == "arf"))
            )
        )
        sub = sub[keep_mask].copy()
        # Deduplicate cara/cara_cumulative in RF for readability (keep cara)
        sub = sub[~((sub["model"] == "rf") & (sub["policy"] == "cara_cumulative"))].copy()

        def _lbl(r):
            m = model_pretty.get(r["model"], r["model"])
            p = "Online" if r["policy"] == "online" else POLICY_LABELS.get(r["policy"], r["policy"])
            tag = " *" if (r["model"] == "rf" or r["policy"] == "upf") else ""
            if r["model"] == "leveraging_bagging" and r["policy"] == "online":
                tag = " (1/3)"
            return f"{m} · {p}{tag}"

        sub["lbl"] = sub.apply(_lbl, axis=1)
        sub = sub.sort_values("macro_f1_mean", ascending=True).reset_index(drop=True)
        y = np.arange(len(sub))
        h = 0.36
        ax.barh(y + h / 2, sub["accuracy_mean"], height=h, color=BLUE, label="Acurácia", alpha=0.9)
        ax.barh(y - h / 2, sub["macro_f1_mean"], height=h, color=TEAL, label="F1 Macro", alpha=0.9)

        # Error bars ONLY where sd > 1e-6 (RF and UPF)
        sds_f1 = sub["macro_f1_sd"].fillna(0).values
        nz = sds_f1 > 1e-6
        if nz.any():
            ax.errorbar(
                sub["macro_f1_mean"].values[nz],
                y[nz] - h / 2,
                xerr=sds_f1[nz],
                fmt="none",
                ecolor=INK,
                elinewidth=1.1,
                capsize=2.5,
                zorder=5,
            )

        for yi, (_, r) in enumerate(sub.iterrows()):
            ax.text(
                max(r["accuracy_mean"], r["macro_f1_mean"]) + 0.012,
                yi,
                f"{r['macro_f1_mean']:.3f} / {r['accuracy_mean']:.3f}",
                va="center",
                ha="left",
                fontsize=11,
                color=INK,
            )

        ax.set_xlim(0, 1.06)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["lbl"], fontsize=11, color=INK)
        ax.set_xlabel("Pontuação (F1 Macro / Acurácia)", fontsize=11, color=MUTED)
        ax.set_title(DATASET_LABELS[ds], fontsize=11.5, fontweight="bold", color=INK)
        ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
        ax.set_axisbelow(True)
        if idx == 0:
            ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)

    fig.suptitle(
        "INSECTS: Famílias de Modelos "
        "(XGBoost vs. Random Forest vs. Streaming River; * = média ± DP de 3 seeds)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    out_mod = plot_dir / "insects-modelos-qualidade.png"
    fig.savefig(out_mod, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_mod.name)

    # B. Per-class Recall Heatmap (XGBoost, 13 policies, C0-C5)
    mg = _read_export_csv(export_dir, zpath, "metricas_gerais.csv")
    op = mg[mg["alpha"].isna() | np.isclose(mg["alpha"], 0.30, atol=1e-4)]
    op_rids = set(op[op["model"] == "xgboost"]["run_id"].tolist())
    pc = _read_export_parquet(
        export_dir,
        zpath,
        "tabelas/per_class.parquet",
        filters=[("cohort", "==", "factual"), ("model", "==", "xgboost")],
    )
    pc = pc[pc["run_id"].isin(op_rids) & pc["batch"].isna() & pc["version"].isna()].copy()

    pol_order = [
        "cara",
        "cara_cumulative",
        "periodic_refit_history",
        "adwin_refit",
        "ddm_refit",
        "periodic_refit_recent",
        "cara_periodic",
        "periodic_finetune_history",
        "periodic_finetune_recent",
        "adwin_finetune",
        "ddm_finetune",
        "upf",
        "frozen",
    ]
    classes = sorted(pc["label"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.6), sharey=True, constrained_layout=True)
    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        sub = pc[pc["dataset"] == ds]
        # UPF averages across 3 seeds; deterministic policies have identical values across seeds
        piv = (
            sub.groupby(["policy", "label"])["recall"]
            .mean()
            .unstack("label")
            .reindex(index=pol_order, columns=classes)
        )
        mat = piv.values
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=0.90, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_col = "white" if val > 0.50 else INK
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=11, color=txt_col)
        ax.set_xticks(np.arange(len(classes)))
        ax.set_xticklabels([f"C{c}" for c in classes], fontsize=11, color=INK)
        ax.set_xlabel("Classe (C2 e C3 são minoritárias)", fontsize=11, color=MUTED)
        ax.set_title(DATASET_LABELS[ds], fontsize=11.5, fontweight="bold", color=INK)
        if idx == 0:
            ax.set_yticks(np.arange(len(pol_order)))
            ax.set_yticklabels(
                [
                    f"{POLICY_LABELS[p]} (média 3 seeds)" if p == "upf" else POLICY_LABELS[p]
                    for p in pol_order
                ],
                fontsize=11,
                color=INK,
            )

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cbar.set_label("Revocação (Recall)", fontsize=11, color=MUTED)
    fig.suptitle(
        "INSECTS: Revocação por Classe (C0–C5) e Política (XGBoost, α = 0,30)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    out_rec = plot_dir / "insects-recall-por-classe.png"
    fig.savefig(out_rec, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_rec.name)

    # C. Normalized Confusion Heatmaps (Best vs Worst in Abrupto & Recorrente)
    targets = [
        ("insects_abrupt_imbalanced", "cara", "Abrupto · Melhor (CARA, F1=0,584)"),
        ("insects_abrupt_imbalanced", "ddm_finetune", "Abrupto · Pior (DDM FT, F1=0,456)"),
        ("insects_incremental_abrupt_reoccurring_imbalanced", "cara", "Recorrente · Melhor (CARA, F1=0,567)"),
        (
            "insects_incremental_abrupt_reoccurring_imbalanced",
            "frozen",
            "Recorrente · Pior (Congelado, F1=0,227)",
        ),
    ]
    target_ids = {}
    for ds, pol, _ in targets:
        # Use seed 42 (deterministic)
        rids = op[
            (op["dataset"] == ds) & (op["model"] == "xgboost") & (op["policy"] == pol) & (op["seed"] == 42)
        ]["run_id"].tolist()
        target_ids[(ds, pol)] = set(rids)
    all_rids = set().union(*target_ids.values())
    conf = _read_export_parquet(
        export_dir,
        zpath,
        "tabelas/confusions.parquet",
        filters=[("cohort", "==", "factual"), ("model", "==", "xgboost")],
    )
    conf = conf[conf["run_id"].isin(all_rids)].copy()

    c_labels = [f"C{c}" for c in classes]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.2), constrained_layout=True)
    axes_flat = axes.ravel()
    for idx, (ds, pol, title) in enumerate(targets):
        ax = axes_flat[idx]
        sub = conf[conf["run_id"].isin(target_ids[(ds, pol)])]
        agg = sub.groupby(["label", "prediction"])["count"].sum().unstack(fill_value=0)
        agg = agg.reindex(index=classes, columns=classes, fill_value=0)
        norm = agg.div(agg.sum(axis=1), axis=0).values

        im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        for i in range(len(classes)):
            for j in range(len(classes)):
                val = norm[i, j]
                txt_col = "white" if val > 0.52 else INK
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=11, color=txt_col)

        ax.set_xticks(np.arange(len(classes)))
        ax.set_yticks(np.arange(len(classes)))
        ax.set_xticklabels(c_labels, fontsize=11, color=INK)
        ax.set_yticklabels(c_labels, fontsize=11, color=INK)
        ax.set_xlabel("Predição", fontsize=11, color=MUTED)
        ax.set_ylabel("Classe Real", fontsize=11, color=MUTED)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=INK, pad=8)
        for r_idx in (2, 3):
            ax.add_patch(
                plt.Rectangle((-0.5, r_idx - 0.5), len(classes), 1, fill=False, edgecolor=ORANGE, lw=1.8)
            )

    cbar = fig.colorbar(im, ax=axes_flat, fraction=0.025, pad=0.02)
    cbar.set_label("Proporção normalizada por classe real", fontsize=11, color=MUTED)
    fig.suptitle(
        "Matrizes de Confusão Normalizadas — INSECTS (XGBoost; destaque laranja em C2 e C3)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    out_cm = plot_dir / "heatmap-matriz-confusao-erros.png"
    fig.savefig(out_cm, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_cm.name)


# ---------------------------------------------------------------------------
# 4. Refit vs Fine-Tuning, Windows & Policy Families (Chapter 06)
# ---------------------------------------------------------------------------
def plot_families_and_windows(summary_dir: Path, plot_dir: Path):
    df_rvf = pd.read_csv(summary_dir / "refit_vs_finetune.csv")
    df_q = pd.read_csv(summary_dir / "quality_summary.csv")
    df_r = pd.read_csv(summary_dir / "resources_summary.csv")

    # Add delta_log_loss to refit_vs_finetune
    xgb_q = df_q[df_q["model"] == "xgboost"].set_index(["dataset", "policy"])
    df_rvf["delta_logloss"] = [
        xgb_q.loc[(r["dataset"], r["finetune_policy"]), "log_loss_mean"]
        - xgb_q.loc[(r["dataset"], r["refit_policy"]), "log_loss_mean"]
        for _, r in df_rvf.iterrows()
    ]
    df_rvf["ds_label"] = df_rvf["dataset"].map(DATASET_LABELS)
    df_rvf["label"] = df_rvf["ds_label"] + " · " + df_rvf["pair"]
    y = np.arange(len(df_rvf))

    # A. 5-panel Refit vs Fine-Tuning (including ΔLog Loss!)
    fig, axes = plt.subplots(1, 5, figsize=(20.5, 7.8), sharey=True, constrained_layout=True)
    specs = [
        ("delta_f1_ft_minus_refit", "ΔF1 Macro\n(FT − Refit)", "{:+.3f}", True),
        ("delta_acc_ft_minus_refit", "ΔAcurácia\n(FT − Refit)", "{:+.3f}", True),
        ("delta_logloss", "ΔLog Loss (FT − Refit)\n(< 0 favorece FT)", "{:+.2f}", False),
        ("delta_cost_ft_minus_refit", "ΔCusto Cα (FT − Refit)\n(< 0 favorece FT)", "{:+.2f}", False),
        ("time_reduction_pct", "Redução de Tempo (%)\n(> 0 favorece FT)", "{:+.1f}%", True),
    ]
    for idx, (col, title, fmt, higher_favors_ft) in enumerate(specs):
        ax = axes[idx]
        vals = df_rvf[col].values
        colors = [TEAL if ((v > 0) if higher_favors_ft else (v < 0)) else ORANGE for v in vals]
        ax.axvline(0, color=INK, linewidth=1.0, linestyle="--", alpha=0.6)
        ax.barh(y, vals, height=0.62, color=colors, alpha=0.88)
        span = max(vals.max() - vals.min(), 0.05)
        ax.set_xlim(vals.min() - span * 0.34, vals.max() + span * 0.34)
        for yi, v in zip(y, vals):
            ha = "left" if v >= 0 else "right"
            off = span * 0.03 if v >= 0 else -span * 0.03
            ax.text(v + off, yi, fmt.format(v), va="center", ha=ha, fontsize=11, color=INK)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=INK, pad=8)
        ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
        ax.set_axisbelow(True)
        if idx == 0:
            ax.set_yticks(y)
            ax.set_yticklabels(df_rvf["label"], fontsize=11, color=INK)
            ax.invert_yaxis()

    fig.suptitle(
        "Comparação Pareada: Fine-Tuning vs. Refit Completo (16 Pares, XGBoost, α = 0,30)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    out_rvf = plot_dir / "comparativo-refit-vs-finetune.png"
    fig.savefig(out_rvf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_rvf.name)

    # B. Recent vs History paired comparison across Refit and FT
    xgb_r = df_r[df_r["model"] == "xgboost"].set_index(["dataset", "policy"])
    win_rows = []
    for ds in DATASETS_ORDER:
        for mode, p_hist, p_rec in [
            ("Refit Periódico", "periodic_refit_history", "periodic_refit_recent"),
            ("Fine-Tuning Periódico", "periodic_finetune_history", "periodic_finetune_recent"),
        ]:
            win_rows.append(
                {
                    "label": f"{DATASET_LABELS[ds]} · {mode}",
                    "delta_f1": xgb_q.loc[(ds, p_rec), "macro_f1_mean"]
                    - xgb_q.loc[(ds, p_hist), "macro_f1_mean"],
                    "delta_ll": xgb_q.loc[(ds, p_rec), "log_loss_mean"]
                    - xgb_q.loc[(ds, p_hist), "log_loss_mean"],
                    "time_red_pct": (
                        xgb_r.loc[(ds, p_hist), "wall_seconds_mean"]
                        - xgb_r.loc[(ds, p_rec), "wall_seconds_mean"]
                    )
                    / xgb_r.loc[(ds, p_hist), "wall_seconds_mean"]
                    * 100.0,
                }
            )
    df_win = pd.DataFrame(win_rows)
    y_w = np.arange(len(df_win))
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8), sharey=True, constrained_layout=True)
    win_specs = [
        ("delta_f1", "ΔF1 Macro (Recente − Histórico)\n(> 0 favorece Recente)", "{:+.3f}", True),
        ("delta_ll", "ΔLog Loss (Recente − Histórico)\n(< 0 favorece Recente)", "{:+.2f}", False),
        ("time_red_pct", "Economia de Tempo (%)\n(> 0 favorece Recente)", "{:+.1f}%", True),
    ]
    for idx, (col, title, fmt, hb) in enumerate(win_specs):
        ax = axes[idx]
        vals = df_win[col].values
        colors = [TEAL if ((v > 0) if hb else (v < 0)) else ORANGE for v in vals]
        ax.axvline(0, color=INK, linewidth=1.0, linestyle="--", alpha=0.6)
        ax.barh(y_w, vals, height=0.58, color=colors, alpha=0.88)
        span = max(vals.max() - vals.min(), 0.02)
        ax.set_xlim(vals.min() - span * 0.34, vals.max() + span * 0.34)
        for yi, v in zip(y_w, vals):
            ha = "left" if v >= 0 else "right"
            off = span * 0.03 if v >= 0 else -span * 0.03
            ax.text(v + off, yi, fmt.format(v), va="center", ha=ha, fontsize=11, color=INK)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=INK, pad=8)
        ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
        ax.set_axisbelow(True)
        if idx == 0:
            ax.set_yticks(y_w)
            ax.set_yticklabels(df_win["label"], fontsize=11, color=INK)
            ax.invert_yaxis()

    fig.suptitle(
        "Janela Recente vs. Histórico Acumulado: Qualidade, Calibração e Tempo (XGBoost)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    out_win = plot_dir / "comparativo-janelas-recente-vs-historico.png"
    fig.savefig(out_win, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_win.name)

    # C. Policy Families Overview (4 datasets: ΔF1 vs Frozen & Wall-clock ratio)
    fam_groups = {
        "Refit Completo\n(Detectores/Periód.)": [
            "adwin_refit",
            "ddm_refit",
            "periodic_refit_history",
            "periodic_refit_recent",
        ],
        "Fine-Tuning\n(Detectores/Periód.)": [
            "adwin_finetune",
            "ddm_finetune",
            "periodic_finetune_history",
            "periodic_finetune_recent",
        ],
        "Baseadas em Custo\n(CARA / UPF)": ["cara", "cara_cumulative", "cara_periodic", "upf"],
    }
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0), constrained_layout=True)
    x = np.arange(len(DATASETS_ORDER))
    w = 0.24
    fam_cols = [BLUE, TEAL, ORANGE]
    for f_idx, (fname, pols) in enumerate(fam_groups.items()):
        df1s, w_ratios = [], []
        for ds in DATASETS_ORDER:
            fr_f1 = xgb_q.loc[(ds, "frozen"), "macro_f1_mean"]
            fr_w = xgb_r.loc[(ds, "frozen"), "wall_seconds_mean"]
            best_f1 = max(xgb_q.loc[(ds, p), "macro_f1_mean"] for p in pols)
            med_w = np.median([xgb_r.loc[(ds, p), "wall_seconds_mean"] / fr_w for p in pols])
            df1s.append(best_f1 - fr_f1)
            w_ratios.append(med_w)
        axes[0].bar(
            x + (f_idx - 1) * w,
            df1s,
            width=w,
            color=fam_cols[f_idx],
            label=fname.replace("\n", " "),
            alpha=0.9,
        )
        axes[1].bar(
            x + (f_idx - 1) * w,
            w_ratios,
            width=w,
            color=fam_cols[f_idx],
            label=fname.replace("\n", " "),
            alpha=0.9,
        )
        for xi, v1, v2 in zip(x + (f_idx - 1) * w, df1s, w_ratios):
            axes[0].text(
                xi, v1 + 0.008, f"{v1:+.3f}", ha="center", va="bottom", fontsize=11, color=INK, rotation=90
            )
            axes[1].text(
                xi, v2 + 0.3, f"{v2:.1f}×", ha="center", va="bottom", fontsize=11, color=INK, rotation=90
            )

    axes[0].axhline(0, color=INK, lw=0.9, linestyle="--", alpha=0.6)
    axes[0].set_ylim(-0.02, 0.44)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([DATASET_LABELS[d] for d in DATASETS_ORDER], fontsize=11, color=INK)
    axes[0].set_ylabel("Melhor ΔF1 Macro sobre Congelado", fontsize=11, color=MUTED)
    axes[0].set_title("A. Ganho Máximo de F1 Macro por Família", fontsize=11.5, fontweight="bold", color=INK)
    axes[0].grid(axis="y", color=GRID, linestyle="--", linewidth=0.7)
    axes[0].legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)

    axes[1].axhline(1.0, color=INK, lw=0.9, linestyle="--", alpha=0.6)
    axes[1].set_ylim(0, 17.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([DATASET_LABELS[d] for d in DATASETS_ORDER], fontsize=11, color=INK)
    axes[1].set_ylabel("Razão Mediana de Tempo (× Congelado)", fontsize=11, color=MUTED)
    axes[1].set_title(
        "B. Multiplicador de Tempo de Execução vs. Congelado", fontsize=11.5, fontweight="bold", color=INK
    )
    axes[1].grid(axis="y", color=GRID, linestyle="--", linewidth=0.7)

    fig.suptitle(
        "Comparação Estrutural entre Famílias de Políticas (XGBoost, α = 0,30)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    out_fam = plot_dir / "familias-refit-vs-finetune.png"
    fig.savefig(out_fam, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_fam.name)


# ---------------------------------------------------------------------------
# 5. Cost Policies (UPF / CARA / Oracle), C_alpha, AUC & Pareto (Chapter 07)
# ---------------------------------------------------------------------------
def plot_cost_policies_and_pareto(export_dir: Path, zpath: Path, summary_dir: Path, plot_dir: Path):
    df_c = pd.read_csv(summary_dir / "costs_summary.csv")
    df_q = pd.read_csv(summary_dir / "quality_summary.csv")
    df_r = pd.read_csv(summary_dir / "resources_summary.csv")

    # A. CARA variants, UPF & Oracle
    policies = ["cara", "cara_cumulative", "cara_periodic", "upf", "oracle"]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.4), constrained_layout=True)

    # Panel A: Electricity sweep
    ax = axes[0, 0]
    sub = df_c[
        (df_c["dataset"] == "electricity")
        & (df_c["model"] == "xgboost")
        & (df_c["scenario"] == "primary")
        & (df_c["alpha_scope"] == "sweep")
        & (df_c["policy"].isin(policies))
    ].sort_values("alpha")
    for p in policies:
        p_df = sub[sub["policy"] == p]
        if p_df.empty:
            continue
        ax.plot(
            p_df["alpha"],
            p_df["cost_mean"],
            marker="o",
            ms=4,
            lw=2.0,
            color=POLICY_COLORS[p],
            label=POLICY_LABELS[p],
        )
    ax.set_ylim(1.98, 2.86)
    ax.set_title(
        "A. Electricity — Custo Cα na grade α (primary)", fontsize=11.5, fontweight="bold", color=INK
    )
    ax.set_xlabel("α (preço relativo do retreinamento)", fontsize=11, color=MUTED)
    ax.set_ylabel("Custo Combinado Cα", fontsize=11, color=MUTED)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.7)
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)

    # Panel B: Electricity Regret vs Oracle
    ax = axes[0, 1]
    elec_all = df_c[
        (df_c["dataset"] == "electricity")
        & (df_c["model"] == "xgboost")
        & (df_c["scenario"] == "primary")
        & (df_c["alpha_scope"].isin(["sweep", "sensitivity"]))
        & (df_c["policy"].isin(policies))
    ].copy()
    ora = elec_all[elec_all["policy"] == "oracle"][["alpha", "cost_mean"]].rename(
        columns={"cost_mean": "ora_cost"}
    )
    reg = elec_all[elec_all["policy"] != "oracle"].merge(ora, on="alpha")
    reg["regret"] = reg["cost_mean"] - reg["ora_cost"]
    for p in ["cara", "cara_cumulative", "cara_periodic", "upf"]:
        p_df = reg[reg["policy"] == p].sort_values("alpha")
        ax.plot(
            p_df["alpha"],
            p_df["regret"],
            marker="o",
            ms=4,
            lw=2.0,
            color=POLICY_COLORS[p],
            label=POLICY_LABELS[p],
        )
    ax.axhline(0, color=POLICY_COLORS["oracle"], linestyle="--", lw=1.2, label="Oracle (regret = 0)")
    ax.set_title(
        "B. Electricity — Regret vs. Oracle (sweep + sensitivity)",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
    )
    ax.set_xlabel("α", fontsize=11, color=MUTED)
    ax.set_ylabel("Regret (Cα − Cα Oracle)", fontsize=11, color=MUTED)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.7)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)

    # Panel C: INSECTS Recorrente sweep (primary vs event_weighted)
    ax = axes[1, 0]
    sub_ir = df_c[
        (df_c["dataset"] == "insects_incremental_abrupt_reoccurring_imbalanced")
        & (df_c["model"] == "xgboost")
        & (df_c["alpha_scope"] == "sweep")
        & (df_c["policy"].isin(["cara", "cara_cumulative", "cara_periodic", "upf"]))
    ].sort_values("alpha")
    for p in ["cara", "cara_cumulative", "cara_periodic", "upf"]:
        p_pri = sub_ir[(sub_ir["policy"] == p) & (sub_ir["scenario"] == "primary")]
        p_ew = sub_ir[(sub_ir["policy"] == p) & (sub_ir["scenario"] == "event_weighted")]
        ls = "-" if p != "cara_cumulative" else "--"
        mk = "o" if p != "cara_cumulative" else "s"
        ax.plot(
            p_pri["alpha"],
            p_pri["cost_mean"],
            marker=mk,
            ms=4,
            lw=2.0,
            linestyle=ls,
            color=POLICY_COLORS[p],
            label=f"{POLICY_LABELS[p]} (primary)",
        )
        if not p_ew.empty:
            ax.plot(
                p_ew["alpha"], p_ew["cost_mean"], linestyle=":", lw=1.4, alpha=0.65, color=POLICY_COLORS[p]
            )
    ax.set_title(
        "C. INSECTS Recorrente — primary vs. event_weighted (pontilhado)",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
    )
    ax.set_xlabel("α", fontsize=11, color=MUTED)
    ax.set_ylabel("Custo Combinado Cα", fontsize=11, color=MUTED)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.7)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)

    # Panel D: Electricity sensitivity (0.1, 0.3/0.295, 0.9)
    ax = axes[1, 1]
    sens = df_c[
        (df_c["dataset"] == "electricity")
        & (df_c["model"] == "xgboost")
        & (df_c["policy"].isin(policies))
        & (df_c["scenario"] == "primary")
    ].copy()
    # Map Oracle sweep 0.2951 as proxy for 0.30 label
    sens_rows = {}
    for p in policies:
        v01 = sens[
            (sens["policy"] == p) & np.isclose(sens["alpha"], 0.1) & (sens["alpha_scope"] == "sensitivity")
        ]["cost_mean"].values[0]
        if p == "oracle":
            v03 = sens[(sens["policy"] == p) & np.isclose(sens["alpha"], 0.295111, atol=1e-3)][
                "cost_mean"
            ].values[0]
        else:
            v03 = sens[
                (sens["policy"] == p)
                & np.isclose(sens["alpha"], 0.3)
                & (sens["alpha_scope"] == "operational")
            ]["cost_mean"].values[0]
        v09 = sens[
            (sens["policy"] == p) & np.isclose(sens["alpha"], 0.9) & (sens["alpha_scope"] == "sensitivity")
        ]["cost_mean"].values[0]
        sens_rows[p] = (v01, v03, v09)

    x = np.arange(len(policies))
    w = 0.25
    bar_labels = ["α = 0,1", "α = 0,3 (Oracle: 0,295)", "α = 0,9"]
    for i in range(3):
        vals = [sens_rows[p][i] for p in policies]
        ax.bar(x + (i - 1) * w, vals, width=w, label=bar_labels[i], color=[TEAL, BLUE, ORANGE][i], alpha=0.88)
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=11, color=INK, rotation=90)
    ax.set_ylim(0, 3.85)
    ax.set_xticks(x)
    ax.set_xticklabels([POLICY_LABELS[p] for p in policies], rotation=15, ha="right", fontsize=11, color=INK)
    ax.set_ylabel("Custo Cα (primary)", fontsize=11, color=MUTED)
    ax.set_title(
        "D. Electricity — Sensibilidade a α (0,1 vs. 0,3 vs. 0,9)",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
    )
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)

    fig.suptitle(
        "Políticas Baseadas em Custo: CARA, Variantes, UPF e Oracle (XGBoost)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    out_cara = plot_dir / "comparativo-cara-variantes-upf.png"
    fig.savefig(out_cara, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_cara.name)

    # B. Operational C_alpha decomposition (error + alpha*R) across 4 datasets
    op_c = df_c[
        (df_c["model"] == "xgboost")
        & (df_c["scenario"] == "primary")
        & (df_c["alpha_scope"] == "operational")
        & np.isclose(df_c["alpha"], 0.30, atol=1e-4)
    ].copy()
    op_c["retrain_cost"] = 0.30 * op_c["full_retrains_mean"]
    op_c["error_cost"] = op_c["cost_mean"] - op_c["retrain_cost"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.4), constrained_layout=True)
    for idx, ds in enumerate(DATASETS_ORDER):
        ax = axes.ravel()[idx]
        sub = op_c[op_c["dataset"] == ds].sort_values("cost_mean", ascending=True).reset_index(drop=True)
        y = np.arange(len(sub))
        ax.barh(y, sub["error_cost"], height=0.62, color=BLUE, label="Erro preditivo (Σ erro_t)", alpha=0.9)
        ax.barh(
            y,
            sub["retrain_cost"],
            left=sub["error_cost"],
            height=0.62,
            color=ORANGE,
            label="Penalidade de retreinamento (α·R)",
            alpha=0.9,
        )
        max_x = sub["cost_mean"].max()
        for yi, tot, r_cnt in zip(y, sub["cost_mean"], sub["full_retrains_mean"]):
            r_str = f"R={r_cnt:.1f}" if (r_cnt % 1 > 0.05) else f"R={r_cnt:.0f}"
            ax.text(
                tot + max_x * 0.015,
                yi,
                f"{tot:.2f} ({r_str})",
                va="center",
                ha="left",
                fontsize=11,
                color=INK,
            )
        ax.set_xlim(0, max_x * 1.28)
        ax.set_yticks(y)
        ax.set_yticklabels([POLICY_LABELS[p] for p in sub["policy"]], fontsize=11, color=INK)
        ax.set_xlabel("Custo Combinado C_{0,30}", fontsize=11, color=MUTED)
        ax.set_title(DATASET_LABELS[ds], fontsize=11.5, fontweight="bold", color=INK)
        ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
        ax.set_axisbelow(True)

    handles_c = [
        plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.9, label="Erro preditivo (Σ erro_t)"),
        plt.Rectangle((0, 0), 1, 1, color=ORANGE, alpha=0.9, label="Penalidade de retreinamento (α·R)"),
    ]
    fig.legend(
        handles=handles_c,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.035),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=GRID,
        fontsize=11,
    )
    fig.suptitle(
        "Decomposição do Custo Combinado C_{0,30} = α·R + Σ erro_t (XGBoost, primary)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    out_c = plot_dir / "custo-combinado-operacional.png"
    fig.savefig(out_c, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_c.name)

    # C. AUC of Cost across all 14 policies (computed cleanly via trapezoid)
    costs_raw = _read_export_parquet(
        export_dir, zpath, "tabelas/costs.parquet", filters=[("model", "==", "xgboost")]
    )
    sw = costs_raw[(costs_raw["scenario"] == "primary") & (costs_raw["alpha_scope"] == "sweep")].copy()
    auc_rows = []
    for (ds, pol, sd), grp in sw.groupby(["dataset", "policy", "seed"]):
        grp = grp.sort_values("alpha")
        auc_rows.append(
            {
                "dataset": ds,
                "policy": pol,
                "seed": sd,
                "auc": np.trapezoid(grp["cost"].values, grp["alpha"].values),
            }
        )
    df_auc = pd.DataFrame(auc_rows).groupby(["dataset", "policy"])["auc"].mean().reset_index()

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.2), constrained_layout=True)
    for idx, ds in enumerate(DATASETS_ORDER):
        ax = axes.ravel()[idx]
        sub = df_auc[df_auc["dataset"] == ds].sort_values("auc", ascending=True).reset_index(drop=True)
        y = np.arange(len(sub))
        cols = [POLICY_COLORS.get(p, "#718390") for p in sub["policy"]]
        ax.barh(y, sub["auc"], height=0.62, color=cols, alpha=0.9)
        max_a = sub["auc"].max()
        for yi, v in zip(y, sub["auc"]):
            fmt = f"{v:.3f}" if max_a < 20 else f"{v:,.1f}".replace(",", ".")
            ax.text(v + max_a * 0.015, yi, fmt, va="center", ha="left", fontsize=11, color=INK)
        ax.set_xlim(0, max_a * 1.24)
        ax.set_yticks(y)
        ax.set_yticklabels([POLICY_LABELS[p] for p in sub["policy"]], fontsize=11, color=INK)
        ax.set_xlabel("AUC de Custo (cost_auc_raw)", fontsize=11, color=MUTED)
        ax.set_title(DATASET_LABELS[ds], fontsize=11.5, fontweight="bold", color=INK)
        ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
        ax.set_axisbelow(True)

    fig.suptitle(
        "Integral de Custo na Grade α (cost_auc_raw, cenário primary, XGBoost)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    out_auc = plot_dir / "auc-custo-comparativo.png"
    fig.savefig(out_auc, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_auc.name)

    # D. Multicriteria Pareto plots (13 causal operational policies + Oracle marker in Electricity)
    op_cost_map = op_c.set_index(["dataset", "policy"])["cost_mean"].to_dict()
    for ds in DATASETS_ORDER:
        sub_q = df_q[
            (df_q["dataset"] == ds) & (df_q["model"] == "xgboost") & (df_q["policy"].isin(CAUSAL_POLICIES))
        ].copy()
        sub_r = df_r[(df_r["dataset"] == ds) & (df_r["model"] == "xgboost")][["policy", "wall_seconds_mean"]]
        sub = sub_q.merge(sub_r, on="policy")
        sub["cost_mean"] = [op_cost_map.get((ds, p), np.nan) for p in sub["policy"]]
        sub["pareto_time_f1"] = pareto_front(sub, "wall_seconds_mean", "macro_f1_mean", True, True)
        sub["pareto_cost_f1"] = pareto_front(sub, "cost_mean", "macro_f1_mean", True, True)

        ora_row = None
        if ds == "electricity":
            oq = df_q[(df_q["dataset"] == ds) & (df_q["model"] == "xgboost") & (df_q["policy"] == "oracle")]
            or_r = df_r[(df_r["dataset"] == ds) & (df_r["model"] == "xgboost") & (df_r["policy"] == "oracle")]
            if not oq.empty and not or_r.empty:
                ora_row = {
                    "wall_seconds_mean": float(or_r["wall_seconds_mean"].iloc[0]),
                    "cost_mean": 4296.0 / 2000.0 + 0.30 * 1.0,  # exact C_0.30 for Oracle 1-retrain solution
                    "macro_f1_mean": float(oq["macro_f1_mean"].iloc[0]),
                }

        fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), sharey=True, constrained_layout=True)
        panels = [
            (
                "wall_seconds_mean",
                "pareto_time_f1",
                "A. F1 Macro × Tempo Wall-Clock (s)",
                "Tempo total Wall-Clock (s)",
            ),
            (
                "cost_mean",
                "pareto_cost_f1",
                "B. F1 Macro × Custo Combinado C_{0,30}",
                "Custo Combinado C_{0,30} (primary)",
            ),
        ]

        for idx, (x_col, p_col, title, xlabel) in enumerate(panels):
            ax = axes[idx]
            opt = sub[sub[p_col]].sort_values(x_col)
            dom = sub[~sub[p_col]]

            ax.plot(
                opt[x_col],
                opt["macro_f1_mean"],
                color=INK,
                linestyle="--",
                lw=1.4,
                alpha=0.65,
                zorder=2,
                label="Fronteira de Pareto (causal)",
            )
            for _, r in dom.iterrows():
                ax.scatter(
                    r[x_col],
                    r["macro_f1_mean"],
                    s=70,
                    color=POLICY_COLORS.get(r["policy"], "#718390"),
                    alpha=0.55,
                    edgecolors="white",
                    linewidths=0.8,
                    zorder=3,
                )
            for _, r in opt.iterrows():
                ax.scatter(
                    r[x_col],
                    r["macro_f1_mean"],
                    s=130,
                    color=POLICY_COLORS.get(r["policy"], BLUE),
                    edgecolors=INK,
                    linewidths=1.5,
                    zorder=5,
                )

            if ora_row is not None:
                ax.scatter(
                    ora_row[x_col],
                    ora_row["macro_f1_mean"],
                    s=180,
                    marker="*",
                    color=POLICY_COLORS["oracle"],
                    edgecolors=INK,
                    lw=1.0,
                    zorder=6,
                    label="Oracle (não-causal, ref.)",
                )
                ax.annotate(
                    "Oracle (ref.)",
                    xy=(ora_row[x_col], ora_row["macro_f1_mean"]),
                    xytext=(10, -4),
                    textcoords="offset points",
                    ha="left",
                    fontsize=11,
                    fontweight="bold",
                    color=POLICY_COLORS["oracle"],
                    arrowprops=dict(
                        arrowstyle="-", color=POLICY_COLORS["oracle"], lw=0.8, shrinkA=0, shrinkB=5
                    ),
                )

            # Group identical coordinates on the Pareto frontier so labels never overlap
            grouped_opt: list[tuple[float, float, list[str]]] = []
            for _, r in opt.iterrows():
                rx, ry = float(r[x_col]), float(r["macro_f1_mean"])
                lbl_name = POLICY_LABELS.get(r["policy"], r["policy"])
                if (
                    grouped_opt
                    and abs(grouped_opt[-1][0] - rx) < 1e-4
                    and abs(grouped_opt[-1][1] - ry) < 1e-4
                ):
                    grouped_opt[-1][2].append(lbl_name)
                else:
                    grouped_opt.append((rx, ry, [lbl_name]))

            offsets = [(8, 18), (6, -24), (-10, 32), (12, -36), (12, 10), (-12, -18)]
            if ds == "insects_incremental_abrupt_reoccurring_imbalanced" and x_col == "cost_mean":
                offsets = [(0, -24), (-14, 24), (2, -38), (12, 28), (10, 12)]
            for i, (rx, ry, lbls) in enumerate(grouped_opt):
                dx, dy = offsets[i % len(offsets)]
                ha = "left" if dx >= 0 else "right"
                combined_lbl = " / ".join(lbls) + "*"
                ax.annotate(
                    combined_lbl,
                    xy=(rx, ry),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    fontsize=11,
                    fontweight="bold",
                    color=INK,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkA=0, shrinkB=4),
                )

            all_x = list(sub[x_col].values) + ([ora_row[x_col]] if ora_row else [])
            all_y = list(sub["macro_f1_mean"].values) + ([ora_row["macro_f1_mean"]] if ora_row else [])
            x_span = max(max(all_x) - min(all_x), 1e-3)
            y_span = max(max(all_y) - min(all_y), 1e-3)
            ax.set_xlim(min(all_x) - 0.10 * x_span, max(all_x) + 0.28 * x_span)
            ax.set_ylim(min(all_y) - 0.14 * y_span, max(all_y) + 0.14 * y_span)
            ax.set_title(title, fontsize=11.5, fontweight="bold", color=INK, pad=8)
            ax.set_xlabel(xlabel, fontsize=11, color=MUTED)
            if idx == 0:
                ax.set_ylabel("F1 Macro", fontsize=11, color=MUTED)
            ax.grid(True, color=GRID, linestyle="--", linewidth=0.7)
            ax.set_axisbelow(True)
            ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)

        seed_note = " (UPF média 3 seeds; demais determinísticas)" if ds.startswith("insects") else ""
        fig.suptitle(
            f"Fronteira de Pareto Multicritério — {DATASET_LABELS[ds]} "
            f"(XGBoost, α = 0,30; * = Pareto-ótima{seed_note})",
            fontsize=13.5,
            fontweight="bold",
            color=INK,
        )
        out_p = plot_dir / f"pareto-multicriterio-{ds}.png"
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Saved", out_p.name)


# ---------------------------------------------------------------------------
# 6. AWS Infrastructure Costs (Chapter 08)
# ---------------------------------------------------------------------------
def plot_aws_costs(summary_dir: Path, plot_dir: Path):
    # A. Fargate On-Demand proportional & Pareto (INSECTS)
    df_f = pd.read_csv(summary_dir / "fargate_costs.csv")
    ab = df_f[df_f["dataset"] == "insects_abrupt_imbalanced"].set_index("policy")
    rec = df_f[df_f["dataset"] == "insects_incremental_abrupt_reoccurring_imbalanced"].set_index("policy")
    order = rec.sort_values("usd_prop_per_1k_runs", ascending=True).index.tolist()
    y = np.arange(len(order))
    labels = [POLICY_LABELS.get(p, p) for p in order]

    fig, axes = plt.subplots(
        1, 2, figsize=(16.0, 6.8), constrained_layout=True, gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    ax0 = axes[0]
    h = 0.36
    v_ab = [ab.loc[p, "usd_prop_per_1k_runs"] for p in order]
    v_rec = [rec.loc[p, "usd_prop_per_1k_runs"] for p in order]
    ax0.barh(y - h / 2, v_ab, height=h, color=TEAL, label="INSECTS Abrupto", alpha=0.9)
    ax0.barh(y + h / 2, v_rec, height=h, color=BLUE, label="INSECTS Recorrente", alpha=0.9)
    for yi, va, vr in zip(y, v_ab, v_rec):
        ax0.text(va + 0.25, yi - h / 2, f"${va:.2f}", va="center", ha="left", fontsize=11, color=INK)
        ax0.text(vr + 0.25, yi + h / 2, f"${vr:.2f}", va="center", ha="left", fontsize=11, color=INK)
    ax0.set_xlim(0, max(v_rec) * 1.24)
    ax0.set_yticks(y)
    ax0.set_yticklabels(labels, fontsize=11, color=INK)
    ax0.set_xlabel(
        "Custo AWS Fargate On-Demand proporcional (USD / 1.000 execuções)", fontsize=11, color=MUTED
    )
    ax0.set_title(
        "A. Custo Fargate On-Demand por 1.000 Execuções (1 vCPU, 2 GiB, 50 GiB)",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
    )
    ax0.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
    ax0.set_axisbelow(True)
    ax0.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)

    ax1 = axes[1]
    pts = rec.reset_index()
    pts["pareto"] = pareto_front(pts, "usd_prop_per_1k_runs", "macro_f1_mean", True, True)
    opt = pts[pts["pareto"]].sort_values("usd_prop_per_1k_runs")
    dom = pts[~pts["pareto"]]
    ax1.plot(
        opt["usd_prop_per_1k_runs"],
        opt["macro_f1_mean"],
        color=INK,
        linestyle="--",
        lw=1.3,
        alpha=0.65,
        zorder=2,
    )
    for _, r in dom.iterrows():
        ax1.scatter(
            r["usd_prop_per_1k_runs"],
            r["macro_f1_mean"],
            s=70,
            color=POLICY_COLORS.get(r["policy"], "#718390"),
            alpha=0.55,
            edgecolors="white",
            lw=0.8,
            zorder=3,
        )
    for _, r in opt.iterrows():
        ax1.scatter(
            r["usd_prop_per_1k_runs"],
            r["macro_f1_mean"],
            s=130,
            color=POLICY_COLORS.get(r["policy"], BLUE),
            edgecolors=INK,
            lw=1.5,
            zorder=5,
        )

    offsets_f = [(12, 8), (12, -14), (12, 14), (12, 6)]
    for i, (_, r) in enumerate(opt.iterrows()):
        dx, dy = offsets_f[i % len(offsets_f)]
        ax1.annotate(
            f"{POLICY_LABELS.get(r['policy'], r['policy'])}*",
            xy=(r["usd_prop_per_1k_runs"], r["macro_f1_mean"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left",
            fontsize=11,
            fontweight="bold",
            color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkA=0, shrinkB=4),
        )
    ax1.set_xlim(-0.8, pts["usd_prop_per_1k_runs"].max() * 1.18)
    ax1.set_ylim(0.18, 0.62)
    ax1.set_xlabel("Custo AWS Fargate On-Demand (USD / 1.000 execuções)", fontsize=11, color=MUTED)
    ax1.set_ylabel("F1 Macro", fontsize=11, color=MUTED)
    ax1.set_title(
        "B. F1 Macro × Custo Fargate no INSECTS Recorrente (* = Pareto-ótima)",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
    )
    ax1.grid(True, color=GRID, linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)

    fig.suptitle(
        "Estimativa de Custo AWS Fargate On-Demand (us-east-1, Linux/x86_64: $0,0527/h)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    out_fg = plot_dir / "custo-aws-fargate-ondemand.png"
    fig.savefig(out_fg, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_fg.name)

    # B. Full AWS Infrastructure Cost Breakdown
    df_inf = pd.read_csv(summary_dir / "full_infra_costs.csv")
    rec_i = df_inf[df_inf["dataset"] == "insects_incremental_abrupt_reoccurring_imbalanced"].copy()
    keep = rec_i[
        (rec_i["model"] == "xgboost")
        | ((rec_i["model"] == "rf") & (rec_i["policy"].isin(["cara", "periodic_refit_recent", "frozen"])))
        | ((rec_i["model"].isin(["naive_bayes", "hoeffding"])) & (rec_i["policy"] == "online"))
    ].copy()

    def _lbl_inf(r):
        if r["model"] == "xgboost":
            return f"XGB · {POLICY_LABELS.get(r['policy'], r['policy'])}"
        m_map = {"rf": "RF", "naive_bayes": "Naive Bayes", "hoeffding": "Hoeffding"}
        p_map = {"online": "Online", "frozen": "Congelado"}
        p_lbl = p_map.get(r["policy"], POLICY_LABELS.get(r["policy"], r["policy"]))
        return f"{m_map.get(r['model'], r['model'])} · {p_lbl}"

    keep["label"] = keep.apply(_lbl_inf, axis=1)
    keep = keep.sort_values("total_infra_ondemand_min60_1k", ascending=True).reset_index(drop=True)
    y = np.arange(len(keep))

    fig, axes = plt.subplots(
        1, 2, figsize=(17.2, 7.8), constrained_layout=True, gridspec_kw={"width_ratios": [1.28, 1.0]}
    )
    ax0 = axes[0]
    comps = [
        ("compute_ondemand_min60_1k", "Fargate On-Demand (1vCPU/2GiB/50GiB)", BLUE),
        ("vpc_total_1k", "VPC PrivateLink (Endpoints + ECR Pull)", ORANGE),
        ("cw_orch_1k", "CloudWatch Logs + Step Functions", "#8369A4"),
        ("storage_s3_total_1k", "S3 Storage (1 mês) + PUT/GET", TEAL),
    ]
    left = np.zeros(len(keep))
    for col, name, color in comps:
        vals = keep[col].values
        ax0.barh(y, vals, left=left, height=0.64, color=color, label=name, alpha=0.92)
        left += vals
    max_x = keep["total_infra_ondemand_min60_1k"].max()
    for yi, tot, spot in zip(y, keep["total_infra_ondemand_min60_1k"], keep["total_infra_spot_min60_1k"]):
        ax0.text(
            tot + max_x * 0.012,
            yi,
            f"USD {tot:.2f} (Spot {spot:.2f})",
            va="center",
            ha="left",
            fontsize=11,
            color=INK,
        )
    ax0.set_xlim(0, max_x * 1.44)
    ax0.set_yticks(y)
    ax0.set_yticklabels(keep["label"], fontsize=11, color=INK)
    ax0.set_xlabel("Custo Total de Infraestrutura AWS (USD / 1.000 execuções)", fontsize=11, color=MUTED)
    ax0.set_title(
        "A. Decomposição Completa da Infraestrutura (INSECTS Recorrente)",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
    )
    ax0.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
    ax0.set_axisbelow(True)
    ax0.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)

    ax1 = axes[1]
    for grp_name, mask, marker, col in [
        ("XGBoost", keep["model"] == "xgboost", "o", BLUE),
        ("Random Forest", keep["model"] == "rf", "^", TEAL),
        ("Streaming (River)", keep["model"].isin(["naive_bayes", "hoeffding"]), "D", ORANGE),
    ]:
        sub = keep[mask]
        ax1.scatter(
            sub["total_infra_ondemand_min60_1k"],
            sub["macro_f1_mean"],
            s=95,
            marker=marker,
            color=col,
            edgecolors=INK,
            lw=1.0,
            label=grp_name,
            zorder=4,
        )

    # Non-overlapping annotation offsets
    highlights = [
        ("XGB · Congelado", (14, 4)),
        ("XGB · Periód. FT (Rec.)", (16, -24)),
        ("XGB · Periód. Refit (Rec.)", (16, 4)),
        ("XGB · CARA Cumulativa", (14, 18)),
        ("XGB · ADWIN Refit", (14, -4)),
        ("Naive Bayes · Online", (-12, 14)),
        ("Hoeffding · Online", (-12, -18)),
    ]
    for lbl, (dx, dy) in highlights:
        row = keep[keep["label"] == lbl]
        if row.empty:
            continue
        r = row.iloc[0]
        ha = "left" if dx >= 0 else "right"
        ax1.annotate(
            lbl,
            xy=(r["total_infra_ondemand_min60_1k"], r["macro_f1_mean"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=11,
            color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkA=0, shrinkB=4),
        )
    ax1.set_xlim(-2, max_x * 1.12)
    ax1.set_ylim(0.18, 0.62)
    ax1.set_xlabel(
        "Custo Total de Infraestrutura On-Demand (USD / 1.000 execuções)", fontsize=11, color=MUTED
    )
    ax1.set_ylabel("F1 Macro", fontsize=11, color=MUTED)
    ax1.set_title(
        "B. Qualidade vs. Custo Total de Infraestrutura (por Família)",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
    )
    ax1.grid(True, color=GRID, linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)

    fig.suptitle(
        "Custo Completo de Infraestrutura AWS "
        "(Fargate + VPC PrivateLink + S3 + Logs/Orquestração, us-east-1)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    out_inf = plot_dir / "custo-infra-completa-aws.png"
    fig.savefig(out_inf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_inf.name)


# ---------------------------------------------------------------------------
# 7. Alarms, Latency, Warnings vs Drifts & Timelines (Chapter 09)
# ---------------------------------------------------------------------------
def plot_alarms_and_timelines(
    export_dir: Path, zpath: Path, s3_cache_dir: Path, summary_dir: Path, plot_dir: Path
):
    lat = pd.read_csv(summary_dir / "alarms_changepoint_latency.csv")
    rates = pd.read_csv(summary_dir / "alarms_action_rates.csv")
    wd = pd.read_csv(summary_dir / "warnings_vs_drifts.csv")
    df_r = pd.read_csv(summary_dir / "resources_summary.csv")

    # A. Changepoint Latency & Action Conversion (fixed Panel C legend)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.8), constrained_layout=True)
    for col_idx, ds in enumerate(
        ["insects_abrupt_imbalanced", "insects_incremental_abrupt_reoccurring_imbalanced"]
    ):
        ax = axes[0, col_idx]
        cps = CHANGEPOINTS_EVENTS[ds]
        sub = lat[
            (lat["dataset"] == ds)
            & (lat["policy"].isin(["adwin_refit", "ddm_refit", "adwin_finetune", "ddm_finetune"]))
        ]
        sub = sub[
            ((sub["policy"].str.startswith("adwin")) & (sub["detector"] == "adwin"))
            | ((sub["policy"].str.startswith("ddm")) & (sub["detector"] == "ddm"))
        ]
        agg = sub.groupby(["changepoint", "policy"])["delay_events"].mean().unstack("policy")
        pols = [p for p in ["adwin_refit", "ddm_refit", "adwin_finetune", "ddm_finetune"] if p in agg.columns]
        x = np.arange(len(cps))
        w = 0.19
        for i, p in enumerate(pols):
            vals = agg[p].reindex(cps).fillna(0).values
            ax.bar(
                x + (i - (len(pols) - 1) / 2) * w,
                vals,
                width=w,
                color=POLICY_COLORS[p],
                label=POLICY_LABELS[p],
                alpha=0.9,
            )
            for xi, v in zip(x + (i - (len(pols) - 1) / 2) * w, vals):
                ax.text(
                    xi,
                    v + max(vals.max(), 100) * 0.02,
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=11,
                    color=INK,
                    rotation=90,
                )
        ymax = max(agg[pols].max().max(), 500) * 1.28
        ax.set_ylim(0, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{cp / 1000:.1f}k" for cp in cps], fontsize=11, color=INK)
        ax.set_xlabel("Changepoint anotado (índice do evento)", fontsize=11, color=MUTED)
        ax.set_ylabel("Atraso até 1º alarme (eventos)", fontsize=11, color=MUTED)
        ax.set_title(
            f"{DATASET_LABELS[ds]} — Latência de Detecção", fontsize=11.5, fontweight="bold", color=INK
        )
        ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7)
        ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)

    ax = axes[1, 0]
    r_sub = rates[
        rates["dataset"].isin(CHANGEPOINTS_EVENTS.keys())
        & (rates["role"] == "trigger")
        & (rates["policy"].isin(["adwin_refit", "ddm_refit", "adwin_finetune", "ddm_finetune"]))
    ]
    r_agg = r_sub.groupby(["dataset", "policy"])["out_window_10k_pct"].mean().unstack("dataset")
    pols = ["adwin_refit", "ddm_refit", "adwin_finetune", "ddm_finetune"]
    y = np.arange(len(pols))
    h = 0.35
    for i, ds in enumerate(
        ["insects_abrupt_imbalanced", "insects_incremental_abrupt_reoccurring_imbalanced"]
    ):
        vals = r_agg[ds].reindex(pols).fillna(0).values
        ax.barh(
            y + (i - 0.5) * h, vals, height=h, color=[BLUE, ORANGE][i], label=DATASET_LABELS[ds], alpha=0.88
        )
        for yi, v in zip(y + (i - 0.5) * h, vals):
            ax.text(v + 1.5, yi, f"{v:.1f}%", va="center", ha="left", fontsize=11, color=INK)
    ax.set_xlim(0, 118)
    ax.set_yticks(y)
    ax.set_yticklabels([POLICY_LABELS[p] for p in pols], fontsize=11, color=INK)
    ax.set_xlabel("Alarmes fora de [cp, cp+10k] (%)", fontsize=11, color=MUTED)
    ax.set_title("Taxa de Alarmes Fora das Janelas de Mudança", fontsize=11.5, fontweight="bold", color=INK)
    ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=GRID,
        fontsize=11,
    )

    ax = axes[1, 1]
    ca_sub = rates[
        (rates["role"] == "trigger")
        & (rates["policy"].isin(["adwin_refit", "ddm_refit", "adwin_finetune", "ddm_finetune"]))
    ]
    ca_agg = ca_sub.groupby(["dataset", "policy"])["caused_action_pct"].mean().unstack("dataset")
    y = np.arange(len(pols))
    h = 0.19
    ds_cols = [TEAL, BLUE, ORANGE, "#8369A4"]
    for i, ds in enumerate(DATASETS_ORDER):
        vals = ca_agg[ds].reindex(pols).fillna(0).values
        ax.barh(y + (i - 1.5) * h, vals, height=h, color=ds_cols[i], label=DATASET_LABELS[ds], alpha=0.9)
        for yi, v in zip(y + (i - 1.5) * h, vals):
            ax.text(v + 1.2, yi, f"{v:.0f}%", va="center", ha="left", fontsize=11, color=INK)
    ax.set_xlim(0, 118)
    ax.set_yticks(y)
    ax.set_yticklabels([POLICY_LABELS[p] for p in pols], fontsize=11, color=INK)
    ax.set_xlabel("Alarmes trigger com caused_action=True (%)", fontsize=11, color=MUTED)
    ax.set_title("Conversão de Alarmes em Ação Efetiva", fontsize=11.5, fontweight="bold", color=INK)
    ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
    ax.set_ylim(-0.6, len(pols) - 0.1)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=GRID,
        fontsize=11,
    )

    fig.suptitle(
        "Latência de Detecção após Changepoints, Sensibilidade e Conversão em Ação (XGBoost)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    out_lat = plot_dir / "alarmes-latencia-changepoints.png"
    fig.savefig(out_lat, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_lat.name)

    # B. Warnings vs Drifts (crimson dash-dot changepoints, clean shared legend)
    al = pd.read_parquet(s3_cache_dir / "alarms.parquet")
    al_xgb = al[(al["model"] == "xgboost") & (al["policy"] == "ddm_refit") & (al["seed"] == 42)].copy()
    al_adw = al[(al["model"] == "xgboost") & (al["policy"] == "adwin_refit") & (al["seed"] == 42)].copy()

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), constrained_layout=True)
    for idx, ds in enumerate(DATASETS_ORDER):
        ax = axes.ravel()[idx]
        sub_d = al_xgb[al_xgb["dataset"] == ds]
        sub_a = al_adw[al_adw["dataset"] == ds]

        w_seqs = sub_d[sub_d["kind"] == "warning"]["sequence"].values / 1000.0
        d_seqs = sub_d[sub_d["kind"] == "drift"]["sequence"].values / 1000.0
        a_seqs = sub_a[sub_a["kind"] == "drift"]["sequence"].values / 1000.0

        if len(w_seqs) > 0:
            ax.scatter(w_seqs, np.full_like(w_seqs, 2.0), marker="|", s=120, color=ORANGE, alpha=0.40)
        if len(d_seqs) > 0:
            ax.scatter(d_seqs, np.full_like(d_seqs, 1.0), marker="^", s=65, color=BLUE, zorder=4)
        if len(a_seqs) > 0:
            ax.scatter(a_seqs, np.full_like(a_seqs, 0.0), marker="o", s=55, color=TEAL, zorder=4)

        if ds in CHANGEPOINTS_EVENTS:
            for cp in CHANGEPOINTS_EVENTS[ds]:
                ax.axvline(cp / 1000.0, color=DRIFT_COL, linestyle="-.", linewidth=2.1, alpha=0.88, zorder=2)

        w_row = wd[(wd["dataset"] == ds) & (wd["policy"] == "ddm_refit") & (wd["seed"] == 42)].iloc[0]
        ep_tot = int(w_row["ddm_warning_episodes"])
        ep_conv = int(w_row["ddm_episodes_converted_to_drift"])
        conv_pct = (ep_conv / ep_tot * 100.0) if ep_tot > 0 else 0.0
        ax.text(
            0.02,
            0.96,
            f"Episódios warning: {ep_tot} | Convertidos em drift: {ep_conv} ({conv_pct:.0f}%)",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=11,
            color=INK,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=GRID, alpha=0.92),
        )
        ax.set_yticks([0.0, 1.0, 2.0])
        ax.set_yticklabels(["ADWIN Drift", "DDM Drift", "DDM Warning"], fontsize=11, color=INK)
        ax.set_ylim(-0.6, 2.85)
        ax.set_xlabel("Posição no fluxo (milhares de eventos)", fontsize=11, color=MUTED)
        ax.set_title(DATASET_LABELS[ds], fontsize=11.5, fontweight="bold", color=INK)
        ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)

    handles = [
        Line2D([], [], marker="|", ls="None", ms=12, color=ORANGE, label="DDM Warning"),
        Line2D([], [], marker="^", ls="None", ms=8, color=BLUE, label="DDM Drift"),
        Line2D([], [], marker="o", ls="None", ms=7, color=TEAL, label="ADWIN Drift"),
        Line2D([], [], color=DRIFT_COL, linestyle="-.", lw=2.1, label="Drift real (changepoint INSECTS)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor=GRID,
        fontsize=11,
    )
    fig.suptitle(
        "DDM Warnings vs. DDM Drift vs. Alertas ADWIN ao Longo do Fluxo (XGBoost)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    out_wd = plot_dir / "alarmes-warnings-vs-drifts.png"
    fig.savefig(out_wd, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_wd.name)

    # C. Detector Alarm Counts across XGBoost policies (4 datasets)
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.2), constrained_layout=True)
    for idx, ds in enumerate(DATASETS_ORDER):
        ax = axes.ravel()[idx]
        sub = df_r[
            (df_r["dataset"] == ds) & (df_r["model"] == "xgboost") & (df_r["policy"].isin(CAUSAL_POLICIES))
        ].copy()
        sub = sub.sort_values("adwin_alarms_mean", ascending=True).reset_index(drop=True)
        y = np.arange(len(sub))
        h = 0.36
        ax.barh(y + h / 2, sub["adwin_alarms_mean"], height=h, color=TEAL, label="ADWIN drift")
        ax.barh(y - h / 2, sub["ddm_alarms_mean"], height=h, color=BLUE, label="DDM drift")
        max_v = max(sub["adwin_alarms_mean"].max(), sub["ddm_alarms_mean"].max(), 1.0)
        for yi, a_v, d_v in zip(y, sub["adwin_alarms_mean"], sub["ddm_alarms_mean"]):
            ax.text(
                a_v + max_v * 0.015,
                yi + h / 2,
                f"{a_v:.0f}" if a_v % 1 < 0.05 else f"{a_v:.1f}",
                va="center",
                ha="left",
                fontsize=11,
                color=INK,
            )
            ax.text(
                d_v + max_v * 0.015,
                yi - h / 2,
                f"{d_v:.0f}" if d_v % 1 < 0.05 else f"{d_v:.1f}",
                va="center",
                ha="left",
                fontsize=11,
                color=INK,
            )
        ax.set_xlim(0, max_v * 1.20)
        ax.set_yticks(y)
        ax.set_yticklabels([POLICY_LABELS[p] for p in sub["policy"]], fontsize=11, color=INK)
        ax.set_xlabel("Contagem de alarmes de drift", fontsize=11, color=MUTED)
        ax.set_title(DATASET_LABELS[ds], fontsize=11.5, fontweight="bold", color=INK)
        ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
        if idx == 0:
            ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)

    fig.suptitle(
        "Volume de Alarmes de Drift (ADWIN vs. DDM) por Política (XGBoost)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    out_ap = plot_dir / "alertas-detectores-politicas.png"
    fig.savefig(out_ap, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_ap.name)

    # D. Detector Alarms across Model Families in INSECTS
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.8), constrained_layout=True)
    for idx, ds in enumerate(
        ["insects_abrupt_imbalanced", "insects_incremental_abrupt_reoccurring_imbalanced"]
    ):
        ax = axes[idx]
        sub = df_r[df_r["dataset"] == ds].copy()
        keep_m = (
            (
                (sub["model"] == "xgboost")
                & (
                    sub["policy"].isin(
                        ["cara", "adwin_refit", "ddm_refit", "periodic_refit_recent", "frozen"]
                    )
                )
            )
            | ((sub["model"] == "rf") & (sub["policy"].isin(["cara", "periodic_refit_recent", "frozen"])))
            | ((~sub["model"].isin(["xgboost", "rf"])) & (sub["policy"] == "online"))
        )
        sub = sub[keep_m].copy()
        sub["lbl"] = [
            f"{r['model']} · "
            f"{'Online' if r['policy'] == 'online' else POLICY_LABELS.get(r['policy'], r['policy'])}"
            for _, r in sub.iterrows()
        ]
        sub = sub.sort_values("adwin_alarms_mean", ascending=True).reset_index(drop=True)
        y = np.arange(len(sub))
        h = 0.36
        ax.barh(y + h / 2, sub["adwin_alarms_mean"], height=h, color=TEAL, label="ADWIN drift")
        ax.barh(y - h / 2, sub["ddm_alarms_mean"], height=h, color=BLUE, label="DDM drift")
        max_v = max(sub["adwin_alarms_mean"].max(), sub["ddm_alarms_mean"].max(), 1.0)
        for yi, a_v, d_v in zip(y, sub["adwin_alarms_mean"], sub["ddm_alarms_mean"]):
            ax.text(
                a_v + max_v * 0.015, yi + h / 2, f"{a_v:.0f}", va="center", ha="left", fontsize=11, color=INK
            )
            ax.text(
                d_v + max_v * 0.015, yi - h / 2, f"{d_v:.0f}", va="center", ha="left", fontsize=11, color=INK
            )
        ax.set_xlim(0, max_v * 1.18)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["lbl"], fontsize=11, color=INK)
        ax.set_xlabel("Contagem de alarmes de drift", fontsize=11, color=MUTED)
        ax.set_title(DATASET_LABELS[ds], fontsize=11.5, fontweight="bold", color=INK)
        ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
        if idx == 0:
            ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)

    fig.suptitle(
        "Alarmes de Drift por Família de Modelo no INSECTS (XGBoost, RF e Streaming)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    out_am = plot_dir / "alertas-detectores-modelos-insects.png"
    fig.savefig(out_am, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_am.name)

    # E. Multi-policy dataset timelines (4 plots: timeline-alertas-<ds>.png)
    # Plus 20 individual timelines (timeline-individual-<ds>-<pol>.png)
    target_pols = ["adwin_refit", "ddm_refit", "adwin_finetune", "ddm_finetune", "cara"]
    mg = _read_export_csv(export_dir, zpath, "metricas_gerais.csv")
    op_mg = mg[mg["alpha"].isna() | np.isclose(mg["alpha"], 0.30, atol=1e-4)]
    op_rids = set(
        op_mg[(op_mg["model"] == "xgboost") & (op_mg["policy"].isin(target_pols + ["frozen"]))][
            "run_id"
        ].tolist()
    )
    metrics = _read_export_parquet(
        export_dir,
        zpath,
        "tabelas/metrics.parquet",
        filters=[("model", "==", "xgboost"), ("policy", "in", target_pols + ["frozen"])],
    )
    metrics = metrics[metrics["run_id"].isin(op_rids) & metrics["batch"].notna()].copy()

    al_f = al[
        (al["model"] == "xgboost")
        & (al["policy"].isin(target_pols))
        & (al["kind"] == "drift")
        & (al["seed"] == 42)
    ].copy()
    dec = pd.read_parquet(s3_cache_dir / "decisions.parquet")
    dec = dec[
        (dec["model"] == "xgboost")
        & (dec["policy"].isin(target_pols))
        & (dec["action"] != "keep")
        & (dec["seed"] == 42)
    ].copy()
    bat = pd.read_parquet(s3_cache_dir / "batches.parquet")
    bat = bat[
        (bat["model"] == "xgboost") & (bat["policy"].isin(target_pols + ["frozen"])) & (bat["seed"] == 42)
    ].copy()

    for ds in DATASETS_ORDER:
        is_ins = is_long_ds(ds)
        cohort = "report_window" if is_ins else "factual"
        ds_m = metrics[
            (metrics["dataset"] == ds) & (metrics["cohort"] == cohort) & (metrics["seed"] == 42)
        ].copy()
        if is_ins:
            pj = ds_m["payload_json"].apply(json.loads)
            ds_m["x_mid"] = (pj.apply(lambda d: d["start"]) + pj.apply(lambda d: d["end"])) / 2.0 / 1000.0
        else:
            b_sub = bat[bat["dataset"] == ds][["run_id", "batch", "start", "end"]].drop_duplicates()
            ds_m = ds_m.merge(b_sub, on=["run_id", "batch"], how="left")
            ds_m["x_mid"] = (ds_m["start"] + ds_m["end"]) / 2.0 / 1000.0

        # Multi-policy overview timeline
        fig, ax = plt.subplots(figsize=(13.0, 5.4), constrained_layout=True)
        for p in ["cara", "adwin_refit", "ddm_refit", "adwin_finetune", "frozen"]:
            sub = ds_m[ds_m["policy"] == p].sort_values("x_mid")
            if sub.empty:
                continue
            ls = "--" if p == "frozen" else "-"
            ax.plot(
                sub["x_mid"],
                sub["macro_f1"],
                lw=2.0,
                linestyle=ls,
                marker="o" if not is_ins else None,
                ms=4.5,
                color=POLICY_COLORS[p],
                label=POLICY_LABELS[p],
            )
        if ds in CHANGEPOINTS_EVENTS:
            for i, cp in enumerate(CHANGEPOINTS_EVENTS[ds]):
                cp_k = cp / 1000.0
                ax.axvspan(cp_k - 2.0, cp_k + 2.0, color=DRIFT_COL, alpha=0.10, zorder=1)
                ax.axvline(
                    cp_k,
                    color=DRIFT_COL,
                    linestyle="-.",
                    lw=2.2,
                    alpha=0.90,
                    zorder=2,
                    label="Drift real (changepoint)" if i == 0 else None,
                )
        ax.set_xlabel("Posição no fluxo (milhares de eventos)", fontsize=11, color=MUTED)
        ax.set_ylabel("F1 Macro por janela/lote", fontsize=11, color=MUTED)
        ax.set_title(
            f"Evolução Temporal de F1 Macro — {DATASET_LABELS[ds]} (XGBoost, α = 0,30)",
            fontsize=13.0,
            fontweight="bold",
            color=INK,
        )
        ax.grid(True, color=GRID, linestyle="--", linewidth=0.7)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=3,
            frameon=True,
            facecolor="white",
            edgecolor=GRID,
            fontsize=11,
        )
        fig.savefig(plot_dir / f"timeline-alertas-{ds}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # Individual 20 timelines (legend outside below axes -> zero overlap)
        for pol in target_pols:
            sub = ds_m[ds_m["policy"] == pol].sort_values("x_mid")
            al_sub = al_f[(al_f["dataset"] == ds) & (al_f["policy"] == pol)]
            if pol.startswith("ddm"):
                al_sub = al_sub[al_sub["detector"] == "ddm"]
            else:
                al_sub = al_sub[al_sub["detector"] == "adwin"]
            dec_sub = dec[(dec["dataset"] == ds) & (dec["policy"] == pol)]

            fig, ax = plt.subplots(figsize=(12.5, 5.4), constrained_layout=True)
            ax.plot(
                sub["x_mid"],
                sub["accuracy"],
                color=BLUE,
                lw=2.0,
                marker="o" if not is_ins else None,
                ms=5,
                label="Acurácia",
            )
            ax.plot(
                sub["x_mid"],
                sub["macro_f1"],
                color=ORANGE,
                lw=1.9,
                marker="^" if not is_ins else None,
                ms=4.5,
                label="F1 Macro",
            )

            if ds in CHANGEPOINTS_EVENTS:
                for i, cp in enumerate(CHANGEPOINTS_EVENTS[ds]):
                    cp_k = cp / 1000.0
                    ax.axvspan(cp_k - 2.0, cp_k + 2.0, color=DRIFT_COL, alpha=0.10, zorder=1)
                    ax.axvline(
                        cp_k,
                        color=DRIFT_COL,
                        linestyle="-.",
                        lw=2.3,
                        alpha=0.92,
                        zorder=3,
                        label="Drift real (changepoint)" if i == 0 else None,
                    )

            effs = dec_sub["effective_from"].dropna().unique() / 1000.0
            for i, ef in enumerate(effs):
                ax.axvline(
                    ef,
                    color=TEAL,
                    linestyle="--",
                    lw=1.05,
                    alpha=0.60,
                    zorder=2,
                    label="Atualização (effective_from)" if i == 0 else None,
                )

            al_x = al_sub["sequence"].values / 1000.0
            if len(al_x) > 0:
                al_y = np.interp(al_x, sub["x_mid"].values, sub["accuracy"].values)
                ax.scatter(
                    al_x,
                    al_y,
                    marker="^",
                    s=60,
                    color=DRIFT_COL,
                    zorder=5,
                    label=f"Alarme drift (n={len(al_x)})",
                )

            ymin = max(0.0, min(sub["accuracy"].min(), sub["macro_f1"].min()) - 0.08)
            ymax = min(1.02, max(sub["accuracy"].max(), sub["macro_f1"].max()) + 0.08)
            ax.set_ylim(ymin, ymax)
            ax.set_xlabel("Posição no fluxo (milhares de eventos)", fontsize=11, color=MUTED)
            ax.set_ylabel("Desempenho por janela/lote", fontsize=11, color=MUTED)
            ax.set_title(
                f"Linha do Tempo — {DATASET_LABELS[ds]} · {POLICY_LABELS[pol]} (XGBoost, α = 0,30)",
                fontsize=12.5,
                fontweight="bold",
                color=INK,
                pad=10,
            )
            ax.grid(True, color=GRID, linestyle="--", linewidth=0.7)
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.15),
                ncol=5,
                frameon=True,
                facecolor="white",
                edgecolor=GRID,
                fontsize=11,
            )
            fig.savefig(plot_dir / f"timeline-individual-{ds}-{pol}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)
    print("Alarms and timeline plots generated.")


# ---------------------------------------------------------------------------
# 8. Forgetting, Replay Degradation & Retention (Chapter 10)
# ---------------------------------------------------------------------------
def plot_forgetting_all(export_dir: Path, zpath: Path, summary_dir: Path, plot_dir: Path):
    # A. Replay by Age (4 datasets)
    df_age = pd.read_csv(summary_dir / "replay_by_age.csv")
    pols = [
        "adwin_refit",
        "adwin_finetune",
        "periodic_refit_history",
        "periodic_refit_recent",
        "cara",
        "frozen",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5), constrained_layout=True)
    for idx, ds in enumerate(DATASETS_ORDER):
        ax = axes.ravel()[idx]
        sub = df_age[df_age["dataset"] == ds]
        for p in pols:
            p_df = sub[sub["policy"] == p].sort_values("age")
            if p_df.empty:
                continue
            x = p_df["age"].values / 1000.0
            y = p_df["macro_f1_mean"].values
            ax.plot(
                x,
                y,
                lw=2.0,
                marker="o" if len(x) <= 10 else None,
                ms=4,
                color=POLICY_COLORS[p],
                label=POLICY_LABELS[p],
            )
        ax.set_title(DATASET_LABELS[ds], fontsize=11.5, fontweight="bold", color=INK)
        ax.set_xlabel(
            "Idade do modelo no replay (milhares de eventos após atualização)", fontsize=11, color=MUTED
        )
        ax.set_ylabel("F1 Macro no replay", fontsize=11, color=MUTED)
        ax.grid(True, color=GRID, linestyle="--", linewidth=0.7)
        if idx == 0:
            ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)
    fig.suptitle(
        "Obsolescência e Esquecimento Prospectivo: F1 Macro por Idade do Modelo (Replay, XGBoost)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(plot_dir / "esquecimento-replay-por-idade.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # B. Factual vs Replay Gap
    q = pd.read_csv(summary_dir / "quality_summary.csv")
    ret = pd.read_csv(summary_dir / "replay_retention_summary.csv")
    q_xgb = q[q["model"] == "xgboost"][["dataset", "policy", "macro_f1_mean"]].rename(
        columns={"macro_f1_mean": "f1_factual"}
    )
    m = ret.merge(q_xgb, on=["dataset", "policy"])
    m["gap"] = m["f1_factual"] - m["mean_f1_replay"]

    datasets_ins = ["insects_abrupt_imbalanced", "insects_incremental_abrupt_reoccurring_imbalanced"]
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.8), constrained_layout=True)
    for idx, ds in enumerate(datasets_ins):
        ax = axes[idx]
        sub = m[m["dataset"] == ds].sort_values("mean_f1_replay", ascending=True).reset_index(drop=True)
        y = np.arange(len(sub))
        labels = [POLICY_LABELS.get(p, p) for p in sub["policy"]]
        ax.hlines(y, sub["mean_f1_replay"], sub["f1_factual"], color=MUTED, lw=2.2, alpha=0.6)
        ax.scatter(
            sub["mean_f1_replay"], y, s=80, color=TEAL, zorder=4, label="F1 Médio no Replay (retenção)"
        )
        ax.scatter(
            sub["f1_factual"], y, s=80, color=ORANGE, marker="D", zorder=4, label="F1 Factual (online)"
        )
        xmin = min(sub["mean_f1_replay"].min(), sub["f1_factual"].min()) - 0.04
        xmax = max(sub["mean_f1_replay"].max(), sub["f1_factual"].max()) + 0.11
        ax.set_xlim(max(0.0, xmin), xmax)
        for yi, r in sub.iterrows():
            hi = max(r["mean_f1_replay"], r["f1_factual"])
            ax.text(hi + 0.008, yi, f"Δ={r['gap']:+.3f}", va="center", ha="left", fontsize=11, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=11, color=INK)
        ax.set_xlabel("F1 Macro", fontsize=11, color=MUTED)
        ax.set_title(
            f"{DATASET_LABELS[ds]} — Factual vs. Retenção Média", fontsize=11.5, fontweight="bold", color=INK
        )
        ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)
    fig.suptitle(
        "Lacuna de Generalização (Factual vs. Replay): Evidência de Esquecimento em Políticas Locais",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(plot_dir / "esquecimento-retencao-media-replay.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # C. Version x Batch Heatmaps (INSECTS Recorrente)
    vb = pd.read_parquet(summary_dir / "replay_version_batch_insects.parquet")
    sub_vb = vb[vb["dataset"] == "insects_incremental_abrupt_reoccurring_imbalanced"]
    pol_specs = [
        ("adwin_refit", "ADWIN Refit — preserva regimes anteriores"),
        ("periodic_refit_history", "Periód. Refit (Hist.) — preserva regimes anteriores"),
        ("periodic_refit_recent", "Periód. Refit (Rec.) — faixas claras = esquecimento"),
        ("adwin_finetune", "ADWIN FT — faixas claras = esquecimento"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), constrained_layout=True)
    max_b = int(sub_vb["batch"].max())
    for idx, (pol, subtitle) in enumerate(pol_specs):
        ax = axes.ravel()[idx]
        p_df = sub_vb[sub_vb["policy"] == pol]
        piv = p_df.pivot(index="version", columns="batch", values="macro_f1").reindex(
            columns=range(0, max_b + 1)
        )
        cmap = plt.cm.YlGnBu.copy()
        cmap.set_bad(color="#F4F6F7")
        im = ax.imshow(piv.values, cmap=cmap, vmin=0.10, vmax=0.70, aspect="auto", origin="lower")
        ax.set_title(f"{subtitle} ({len(piv)} versões)", fontsize=11.5, fontweight="bold", color=INK)
        ax.set_xlabel("Lote futuro avaliado (D_b)", fontsize=11, color=MUTED)
        ax.set_ylabel("Versão do modelo (M_k)", fontsize=11, color=MUTED)
        ax.axvline(14.07, color=DRIFT_COL, linestyle="-.", lw=2.2, alpha=0.92)
        ax.axvline(29.14, color=DRIFT_COL, linestyle="-.", lw=2.2, alpha=0.92)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cbar.set_label("F1 Macro (versão v avaliada no lote b ≥ v)", fontsize=11, color=MUTED)
    fig.suptitle(
        "Matriz Versão × Lote no INSECTS Recorrente (linhas vermelho-carmim = drift real em 150,7k e 301,4k)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(plot_dir / "esquecimento-matriz-versao-lote-insects.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # D. Before / During / After Drift
    mg = _read_export_csv(export_dir, zpath, "metricas_gerais.csv")
    op_mg = mg[mg["alpha"].isna() | np.isclose(mg["alpha"], 0.30, atol=1e-4)]
    op_rids = set(op_mg[op_mg["model"] == "xgboost"]["run_id"].tolist())
    met = _read_export_parquet(
        export_dir,
        zpath,
        "tabelas/metrics.parquet",
        filters=[("model", "==", "xgboost"), ("cohort", "==", "factual")],
    )
    met = met[met["run_id"].isin(op_rids) & met["batch"].notna() & (met["seed"] == 42)].copy()

    sel_pols = [
        "adwin_refit",
        "periodic_refit_history",
        "periodic_refit_recent",
        "adwin_finetune",
        "cara",
        "frozen",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.2), sharey=True, constrained_layout=True)
    specs = [
        ("insects_abrupt_imbalanced", [6, 7, 9], "INSECTS Abrupto (1º Drift em D7 / 83,9k)"),
        (
            "insects_incremental_abrupt_reoccurring_imbalanced",
            [13, 14, 16],
            "INSECTS Recorrente (1º Drift em D14 / 150,7k)",
        ),
    ]
    for idx, (ds, (b_pre, b_drift, b_post), title) in enumerate(specs):
        ax = axes[idx]
        sub = met[met["dataset"] == ds]
        x = np.arange(len(sel_pols))
        w = 0.25
        v_pre = [sub[(sub["policy"] == p) & (sub["batch"] == b_pre)]["macro_f1"].values[0] for p in sel_pols]
        v_dr = [sub[(sub["policy"] == p) & (sub["batch"] == b_drift)]["macro_f1"].values[0] for p in sel_pols]
        v_post = [
            sub[(sub["policy"] == p) & (sub["batch"] == b_post)]["macro_f1"].values[0] for p in sel_pols
        ]
        ax.bar(x - w, v_pre, width=w, color="#718390", label=f"Antes do drift (D{b_pre})")
        ax.bar(x, v_dr, width=w, color=ORANGE, label=f"No drift (D{b_drift})")
        ax.bar(x + w, v_post, width=w, color=BLUE, label=f"Após atualização (D{b_post})")
        for xi, a_v, d_v, p_v in zip(x, v_pre, v_dr, v_post):
            ax.text(
                xi - w,
                a_v + 0.01,
                f"{a_v:.2f}",
                ha="center",
                va="bottom",
                fontsize=11,
                color=INK,
                rotation=90,
            )
            ax.text(
                xi, d_v + 0.01, f"{d_v:.2f}", ha="center", va="bottom", fontsize=11, color=INK, rotation=90
            )
            ax.text(
                xi + w,
                p_v + 0.01,
                f"{p_v:.2f}",
                ha="center",
                va="bottom",
                fontsize=11,
                color=INK,
                rotation=90,
            )
        ax.set_ylim(0, 0.92)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [POLICY_LABELS[p] for p in sel_pols], rotation=18, ha="right", fontsize=11, color=INK
        )
        ax.set_ylabel("F1 Macro", fontsize=11, color=MUTED)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=INK)
        ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7)
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=11)
    fig.suptitle(
        "Esquecimento e Recuperação Imediata ao Redor do Drift Real (XGBoost)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(plot_dir / "esquecimento-antes-depois-drift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # E. Retention Rate % by Family
    m_ret = ret.merge(
        q[q["model"] == "xgboost"][["dataset", "policy", "macro_f1_mean"]], on=["dataset", "policy"]
    )
    m_ret["retention_pct"] = (m_ret["mean_f1_replay"] / m_ret["macro_f1_mean"]) * 100.0
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.6), sharey=False, constrained_layout=True)
    for idx, ds in enumerate(datasets_ins):
        ax = axes[idx]
        sub = (
            m_ret[m_ret["dataset"] == ds].sort_values("retention_pct", ascending=True).reset_index(drop=True)
        )
        y = np.arange(len(sub))
        cols = [
            "#718390" if pol == "frozen" else (TEAL if v >= 85 else (BLUE if v >= 75 else ORANGE))
            for pol, v in zip(sub["policy"], sub["retention_pct"])
        ]
        ax.barh(y, sub["retention_pct"], height=0.62, color=cols, alpha=0.9)
        for yi, (_, row) in enumerate(sub.iterrows()):
            v = row["retention_pct"]
            ax.text(
                v + 1.2,
                yi,
                f"{v:.1f}% ({row['mean_f1_replay']:.2f}/{row['macro_f1_mean']:.2f})",
                va="center",
                ha="left",
                fontsize=11,
                color=INK,
            )
        ax.set_xlim(0, 142)
        ax.set_yticks(y)
        ax.set_yticklabels(
            [
                f"{POLICY_LABELS[pol]} (baseline)" if pol == "frozen" else POLICY_LABELS[pol]
                for pol in sub["policy"]
            ],
            fontsize=11,
            color=INK,
        )
        ax.set_xlabel("Retenção (% do F1 Factual mantido no Replay)", fontsize=11, color=MUTED)
        ax.set_title(DATASET_LABELS[ds], fontsize=11.5, fontweight="bold", color=INK)
        ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
    fig.suptitle(
        "Taxa de Retenção Prospectiva por Política (100% = zero esquecimento no futuro)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(plot_dir / "esquecimento-taxa-retencao-por-familia.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # F. History vs Recent vs FT under Reoccurrence
    sub_q = q[
        (q["dataset"] == "insects_incremental_abrupt_reoccurring_imbalanced") & (q["model"] == "xgboost")
    ].set_index("policy")
    sub_r = ret[ret["dataset"] == "insects_incremental_abrupt_reoccurring_imbalanced"].set_index("policy")
    sel = [
        "adwin_refit",
        "periodic_refit_history",
        "periodic_refit_recent",
        "adwin_finetune",
        "ddm_finetune",
        "frozen",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6), constrained_layout=True)
    x = np.arange(len(sel))
    lbls = [POLICY_LABELS[p] for p in sel]
    bar_cols = [POLICY_COLORS[p] for p in sel]
    panels = [
        (
            [sub_r.loc[p, "mean_f1_replay"] for p in sel],
            "Retenção Média F1 (Replay)",
            "F1 Macro (maior = menos esquecimento)",
        ),
        (
            [sub_q.loc[p, "macro_f1_mean"] for p in sel],
            "Qualidade Factual (F1 Macro)",
            "F1 Macro (maior = melhor)",
        ),
        ([sub_q.loc[p, "log_loss_mean"] for p in sel], "Calibração (Log Loss)", "Log Loss (menor = melhor)"),
    ]
    for ax, (vals, title, ylabel) in zip(axes, panels):
        ax.bar(x, vals, width=0.58, color=bar_cols, alpha=0.9)
        top = max(vals) * 1.18
        ax.set_ylim(0, top)
        for xi, v in zip(x, vals):
            ax.text(xi, v + top * 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=11, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, rotation=22, ha="right", fontsize=11, color=INK)
        ax.set_ylabel(ylabel, fontsize=11, color=MUTED)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=INK)
        ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7)
    fig.suptitle(
        "Por que Histórico > Janela Recente e Fine-Tuning sob Deriva Recorrente (INSECTS Recorrente)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(plot_dir / "esquecimento-comparativo-recorrencia.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Forgetting plots generated.")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate all plots for docs/relatorios/plot/.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PLOT_DIR)
    parser.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZPATH)
    parser.add_argument("--s3-cache-dir", type=Path, default=DEFAULT_S3_CACHE_DIR)
    parser.add_argument("--summary-dir", type=Path, default=DEFAULT_SUMMARY_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    bps.apply_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_coverage_and_determinism(args.export_dir, args.zip_path, args.output_dir)
    plot_dataset_details(args.summary_dir, args.output_dir)
    plot_all_candidatos_uso(args.export_dir, args.zip_path, args.s3_cache_dir, args.output_dir)
    plot_insects_models_and_classes(args.export_dir, args.zip_path, args.summary_dir, args.output_dir)
    plot_families_and_windows(args.summary_dir, args.output_dir)
    plot_cost_policies_and_pareto(args.export_dir, args.zip_path, args.summary_dir, args.output_dir)
    plot_aws_costs(args.summary_dir, args.output_dir)
    plot_alarms_and_timelines(
        args.export_dir, args.zip_path, args.s3_cache_dir, args.summary_dir, args.output_dir
    )
    plot_forgetting_all(args.export_dir, args.zip_path, args.summary_dir, args.output_dir)
    print("ALL PLOTS GENERATED SUCCESSFULLY in", args.output_dir)


if __name__ == "__main__":
    main()
