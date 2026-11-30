"""Analisa a matriz insects-pilot (evidencias/insects-pilot-full) e gera figuras e tabelas do relatório.

Uso:
    uv run python scripts/generate_insects_pilot_plots.py

Saídas:
    docs_v2/relatorios/figuras/08-insects-piloto/*.svg
    docs_v2/relatorios/dados/insects-piloto-*.csv

As execuções de retreino em lote (CARA, UPF, Oracle) só são pontuadas depois da fase de calibração offline,
enquanto as demais estratégias são pontuadas desde o fim do aquecimento. As métricas comparativas deste
script são, por isso, recalculadas a partir de predictions.jsonl numa coorte comum: as posições do fluxo
pontuadas por todas as execuções do mesmo dataset.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from generate_evidencias_relatorios_plots import (  # noqa: E402
    INK,
    MUTED,
    NEG,
    PANEL,
    POS,
    SOFT,
    TEXT,
    adjust,
    apply_style,
    br,
    frame,
    legend_row,
    style_axis,
)

PILOT = ROOT / "evidencias/insects-pilot-full/latest"
OUT = ROOT / "docs_v2/relatorios/figuras/08-insects-piloto"
DATA_OUT = ROOT / "docs_v2/relatorios/dados"
SOURCE = "Fonte: evidencias/insects-pilot-full · regressão logística online, seed 42, rótulos com atraso de 3"

COST_FP, COST_FN = 1.0, 39.0  # perfil de custos da matriz (configs/base/tracking.yaml)
BAYES_THRESHOLD = COST_FP / (COST_FP + COST_FN)

DATASETS = {
    "insects_abrupt_imbalanced": "INSECTS abrupto",
    "insects_incremental_abrupt_reoccurring_imbalanced": "INSECTS recorrente",
}

# (chave, rótulo, cor, marcador)
STRATEGIES = {
    ("none", "none"): ("Congelado", "#94A3B8", "o"),
    ("adwin", "drift"): ("ADWIN", "#059669", "^"),
    ("none", "cara"): ("CARA", "#1D4ED8", "D"),
    ("none", "upf"): ("UPF", "#EA580C", "o"),
    ("none", "oracle"): ("Oracle", "#7C3AED", "*"),
}
ORDER = ["Oracle", "CARA", "UPF", "ADWIN", "Congelado"]
MODE_LABEL = {"streaming": "por evento", "incremental": "por lote"}


def strat(case: dict) -> tuple[str, str, str]:
    return STRATEGIES[(case["detector"], case["policy"])]


def case_label(case: dict) -> str:
    name = strat(case)[0]
    if name in ("ADWIN", "Congelado"):
        return f"{name} ({MODE_LABEL[case['mode']]})"
    return name


# ---------------------------------------------------------------------------
# Leitura
# ---------------------------------------------------------------------------
def load_cases() -> dict[str, dict]:
    matrix = json.loads((PILOT / "matrix.json").read_text(encoding="utf-8"))
    cases = {}
    for key, case in matrix["cases"].items():
        if case["status"] != "passed":
            continue
        run = PILOT / "binary" / key
        case = dict(case)
        case["key"] = key
        case["run"] = run
        case["metrics_full"] = json.loads((run / "artifacts/data/summary/metrics.json").read_text())[
            "metrics"
        ]
        case["manifest"] = json.loads((run / "manifest.json").read_text())
        cases[key] = case
    return cases


def load_predictions(case: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seq, prob, label = [], [], []
    with (case["run"] / "predictions.jsonl").open("rb") as f:
        for line in f:
            d = json.loads(line)
            seq.append(d["seq"])
            prob.append(d["probability"])
            label.append(d["label"])
    order = np.argsort(seq)
    return np.asarray(seq)[order], np.asarray(prob, dtype=float)[order], np.asarray(label, dtype=bool)[order]


def update_positions(case: dict) -> list[int]:
    run = case["run"] / "artifacts/data/events"
    if case["policy"] == "drift":
        return [int(a["seq"]) for a in json.loads((run / "alarms.json").read_text())]
    if case["policy"] in ("cara", "upf", "oracle"):
        data = json.loads((run / "adaptations.json").read_text())
        return [int(c["seq"]) for c in data["candidates"] if c.get("promoted")]
    return []


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def ece(prob: np.ndarray, label: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(prob[m].mean() - label[m].mean())
    return float(total)


def metrics(prob: np.ndarray, label: np.ndarray) -> dict[str, float]:
    pred = prob >= 0.5
    tp = int(np.sum(pred & label))
    tn = int(np.sum(~pred & ~label))
    fp = int(np.sum(pred & ~label))
    fn = int(np.sum(~pred & label))
    n = len(label)
    recall = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    p = np.clip(prob, 1e-15, 1 - 1e-15)
    bayes = prob >= BAYES_THRESHOLD
    fp_b = int(np.sum(bayes & ~label))
    fn_b = int(np.sum(~bayes & label))
    return {
        "n": n,
        "accuracy": (tp + tn) / n,
        "balanced_accuracy": (recall + spec) / 2,
        "precision": prec,
        "recall": recall,
        "f1": 2 * prec * recall / (prec + recall) if prec + recall else 0.0,
        "roc_auc": float(roc_auc_score(label, prob)),
        "brier": float(np.mean((prob - label) ** 2)),
        "log_loss": float(-np.mean(label * np.log(p) + (~label) * np.log(1 - p))),
        "ece": ece(prob, label),
        "cost_05_per_1000": (COST_FP * fp + COST_FN * fn) / n * 1000,
        "cost_bayes_per_1000": (COST_FP * fp_b + COST_FN * fn_b) / n * 1000,
    }


def build(cases: dict[str, dict]) -> dict:
    preds = {k: load_predictions(c) for k, c in cases.items()}
    out = {"preds": preds, "cohort": {}, "common": {}, "regimes": {}}
    for ds in DATASETS:
        keys = [k for k, c in cases.items() if c["dataset"] == ds]
        start = max(int(preds[k][0][0]) for k in keys)
        end = min(int(preds[k][0][-1]) for k in keys)
        out["cohort"][ds] = (start, end)
        cps = cases[keys[0]]["manifest"]["changepoints"]
        bounds = [0, *cps, int(cases[keys[0]]["manifest"]["samples"])]
        for k in keys:
            seq, prob, lab = preds[k]
            m = (seq >= start) & (seq <= end)
            out["common"][k] = metrics(prob[m], lab[m])
            regs = []
            for r in range(len(bounds) - 1):
                mm = m & (seq >= bounds[r]) & (seq < bounds[r + 1])
                regs.append(
                    (
                        r + 1,
                        bounds[r],
                        bounds[r + 1],
                        float(np.mean((prob[mm] >= 0.5) == lab[mm])) if mm.any() else float("nan"),
                        int(mm.sum()),
                    )
                )
            out["regimes"][k] = regs
    return out


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / name
    fig.savefig(target, format="svg", metadata={"Date": None})
    preview = os.environ.get("RELATORIOS_PNG_PREVIEW")
    if preview:
        Path(preview).mkdir(parents=True, exist_ok=True)
        fig.savefig(
            Path(preview) / f"08-insects-piloto__{name.replace('.svg', '.png')}", format="png", dpi=110
        )
    plt.close(fig)
    print(f"  · {target.relative_to(ROOT)}")


def ordered(cases: dict[str, dict], ds: str) -> list[str]:
    keys = [k for k, c in cases.items() if c["dataset"] == ds]
    return sorted(keys, key=lambda k: (ORDER.index(strat(cases[k])[0]), cases[k]["mode"] != "streaming"))


def fig_quality(cases, res) -> None:
    metrics_show = [
        ("accuracy", "Acurácia"),
        ("balanced_accuracy", "Acurácia balanceada"),
        ("f1", "F1 (classe 2)"),
        ("roc_auc", "ROC AUC"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 8.2), sharey="row")
    adjust(fig, header=1.15, footer=0.85, left=0.13, right=0.98, hspace=0.42, wspace=0.12)
    for r_i, ds in enumerate(DATASETS):
        keys = ordered(cases, ds)[::-1]
        for c_i, (mk, title) in enumerate(metrics_show):
            ax = axes[r_i, c_i]
            style_axis(ax, grid="x")
            vals = [res["common"][k][mk] for k in keys]
            y = np.arange(len(keys))
            colors = [strat(cases[k])[1] for k in keys]
            ax.barh(
                y,
                vals,
                color=colors,
                height=0.62,
                alpha=[
                    0.55
                    if cases[k]["mode"] == "streaming" and strat(cases[k])[0] in ("ADWIN", "Congelado")
                    else 1.0
                    for k in keys
                ][0],
            )
            for yi, v, k in zip(y, vals, keys, strict=True):
                if cases[k]["mode"] == "streaming":
                    ax.barh(
                        yi,
                        v,
                        color="white",
                        height=0.62,
                        hatch="////",
                        edgecolor=strat(cases[k])[1],
                        linewidth=0,
                    )
                ax.text(v + 0.01, yi, br(v, 3), va="center", fontsize=8.3, color=TEXT)
            lo = min(vals)
            ax.set_xlim(max(0, lo - 0.12), 1.0)
            ax.set_yticks(y)
            ax.set_yticklabels([case_label(cases[k]) for k in keys], fontsize=8.8)
            ax.spines["left"].set_visible(False)
            ax.set_title(title if r_i == 0 else "", fontsize=10.5)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: br(v, 2)))
        fig.text(
            0.012,
            (axes[r_i, 0].get_position().y0 + axes[r_i, 0].get_position().y1) / 2,
            DATASETS[ds],
            rotation=90,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=INK,
        )
    frame(
        fig,
        "Piloto INSECTS · qualidade preditiva na coorte comum",
        "Métricas recalculadas sobre as posições pontuadas por todas as execuções do dataset; "
        "hachura = modo por evento.",
        SOURCE,
    )
    save(fig, "qualidade-coorte-comum.svg")


def fig_trajectories(cases, res) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(13.0, 9.0))
    adjust(fig, header=1.5, footer=0.85, left=0.07, right=0.98, hspace=0.35)
    width = 5000
    for ax, ds in zip(axes, DATASETS, strict=True):
        style_axis(ax)
        start, end = res["cohort"][ds]
        cps = cases[ordered(cases, ds)[0]]["manifest"]["changepoints"]
        for cp in cps:
            ax.axvline(cp, color=INK, linewidth=0.9, linestyle=(0, (2, 2)), alpha=0.6)
        ax.axvspan(0, start, color=PANEL, zorder=0)
        ax.text(
            start / 2,
            0.06,
            "calibração das políticas\nem lote (sem pontuação)",
            ha="center",
            fontsize=8,
            color=MUTED,
            transform=ax.get_xaxis_transform(),
        )
        for k in ordered(cases, ds):
            c = cases[k]
            name, color, marker = strat(c)
            if c["mode"] == "streaming" and name == "Congelado":
                continue  # idêntico ao Congelado por lote
            seq, prob, lab = res["preds"][k]
            bins = np.arange(0, seq.max() + width, width)
            idx = np.digitize(seq, bins)
            xs, ys = [], []
            for b in np.unique(idx):
                m = idx == b
                if m.sum() < width * 0.5:
                    continue
                xs.append(seq[m].mean())
                ys.append(np.mean((prob[m] >= 0.5) == lab[m]))
            ls = (0, (3, 1.5)) if c["mode"] == "streaming" else "-"
            ax.plot(
                xs,
                ys,
                color=color,
                linewidth=2.2 if name in ("CARA", "UPF", "Oracle") else 1.6,
                linestyle=ls,
                label=case_label(c),
            )
            ups = update_positions(c)
            yb = {
                "Oracle": 0.97,
                "CARA": 0.93,
                "UPF": 0.89,
                "ADWIN": 0.85 if c["mode"] == "incremental" else 0.81,
            }
            if ups and name in yb:
                ax.scatter(
                    ups,
                    np.full(len(ups), yb[name]),
                    transform=ax.get_xaxis_transform(),
                    marker="|",
                    s=80,
                    color=color,
                    linewidth=1.8,
                )
        ax.set_xlim(0, max(res["preds"][k][0].max() for k in ordered(cases, ds)))
        ax.set_ylim(0.3, 1.0)
        ax.set_title(DATASETS[ds])
        ax.set_ylabel(f"Acurácia (blocos de {br(width, 0)})")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{br(v / 1000, 0)} mil"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: br(v, 2)))
    axes[-1].set_xlabel("Posição no fluxo (eventos)")
    handles = [
        Line2D([], [], color=STRATEGIES[s][1], linewidth=2, label=STRATEGIES[s][0]) for s in STRATEGIES
    ]
    handles += [
        Line2D([], [], color=SOFT, linestyle=(0, (3, 1.5)), linewidth=2, label="ADWIN por evento"),
        Line2D([], [], color=INK, linestyle=(0, (2, 2)), label="mudança anotada"),
        Line2D(
            [],
            [],
            color=SOFT,
            marker="|",
            linestyle="",
            markersize=10,
            markeredgewidth=2,
            label="retreino / alarme (topo)",
        ),
    ]
    legend_row(fig, [], 0.82, extra=handles)
    frame(
        fig,
        "Piloto INSECTS · acurácia ao longo do fluxo",
        "Acurácia em blocos de 5.000 eventos; traços no topo marcam retreinos (CARA, UPF, Oracle) "
        "e alarmes (ADWIN).",
        SOURCE,
    )
    save(fig, "trajetorias.svg")


def fig_cost(cases, res) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6))
    adjust(fig, header=1.5, footer=0.85, left=0.13, right=0.98, wspace=0.55)
    for ax, ds in zip(axes, DATASETS, strict=True):
        keys = ordered(cases, ds)[::-1]
        y = np.arange(len(keys))
        style_axis(ax, grid="x")
        c05 = [res["common"][k]["cost_05_per_1000"] for k in keys]
        cb = [res["common"][k]["cost_bayes_per_1000"] for k in keys]
        ax.barh(y + 0.18, c05, height=0.34, color=[strat(cases[k])[1] for k in keys], label="limiar 0,5")
        ax.barh(
            y - 0.18,
            cb,
            height=0.34,
            color="white",
            edgecolor=[strat(cases[k])[1] for k in keys],
            hatch="////",
            linewidth=1.0,
            label=f"limiar de Bayes {br(BAYES_THRESHOLD, 3)}",
        )
        mx = max(max(c05), max(cb))
        for yi, a, b in zip(y, c05, cb, strict=True):
            ax.text(a + mx * 0.01, yi + 0.18, br(a, 0), va="center", fontsize=8, color=TEXT)
            ax.text(b + mx * 0.01, yi - 0.18, br(b, 0), va="center", fontsize=8, color=MUTED)
        ax.set_yticks(y)
        ax.set_yticklabels([case_label(cases[k]) for k in keys], fontsize=9)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0, mx * 1.18)
        ax.set_title(DATASETS[ds])
        ax.set_xlabel("Custo de erros por 1.000 eventos (FP = 1, FN = 39)")
    legend_row(
        fig,
        [],
        0.82,
        extra=[
            Patch(facecolor=SOFT, label="decisão com limiar 0,5 (usado nas métricas)"),
            Patch(
                facecolor="white",
                edgecolor=SOFT,
                hatch="////",
                label=f"decisão com limiar de Bayes p ≥ {br(BAYES_THRESHOLD, 3)}",
            ),
        ],
    )
    frame(
        fig,
        "Piloto INSECTS · custo de erros por política na coorte comum",
        "Custo do cenário da matriz: um falso positivo vale 1 e um falso negativo vale 39.",
        SOURCE,
    )
    save(fig, "custo-de-erros.svg")


def fig_regimes(cases, res) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), gridspec_kw={"width_ratios": [1.6, 1]})
    adjust(fig, header=1.15, footer=0.85, left=0.13, right=0.93, wspace=0.55)
    cmap = LinearSegmentedColormap.from_list("div", [NEG, "#FFF7ED", "#F8FAFC", "#ECFEFF", POS])
    im = None
    for ax, ds in zip(axes, DATASETS, strict=True):
        keys = ordered(cases, ds)
        ref = next(k for k in keys if strat(cases[k])[0] == "Congelado")
        regs = res["regimes"][ref]
        valid = [i for i, r in enumerate(regs) if r[4] > 0]
        base = np.array([regs[i][3] for i in valid]) * 100
        rows = [k for k in keys if strat(cases[k])[0] != "Congelado"]
        mat = np.array([[res["regimes"][k][i][3] * 100 - base[j] for j, i in enumerate(valid)] for k in rows])
        im = ax.imshow(
            np.vstack([np.zeros(len(valid)), mat]),
            cmap=cmap,
            norm=TwoSlopeNorm(vcenter=0, vmin=-20, vmax=40),
            aspect="auto",
        )
        for j, b in enumerate(base):
            ax.text(
                j, 0, f"{br(b, 1)}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color=INK
            )
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                ax.text(
                    j,
                    i + 1,
                    f"{v:+.1f}".replace(".", ","),
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if abs(v) > 25 else INK,
                )
        ax.set_yticks(range(len(rows) + 1))
        ax.set_yticklabels(["Congelado (abs.)"] + [case_label(cases[k]) for k in rows], fontsize=8.8)
        ax.set_xticks(range(len(valid)))
        start = res["cohort"][ds][0]
        partial = {i: start - regs[i][1] > 0.01 * (regs[i][2] - regs[i][1]) for i in valid}
        ax.set_xticklabels(
            [
                f"R{regs[i][0]}{' (parcial)' if partial[i] else ''}\n"
                f"{br(max(regs[i][1], start) / 1000, 0)}–{br(regs[i][2] / 1000, 0)} mil"
                for i in valid
            ],
            fontsize=8,
        )
        ax.set_xticks(np.arange(-0.5, len(valid)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows) + 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(DATASETS[ds])
    cax = fig.add_axes([0.95, 0.2, 0.012, 0.55])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.set_label("Δ acurácia vs. Congelado (p.p.)", fontsize=9)
    frame(
        fig,
        "Piloto INSECTS · acurácia por regime anotado (coorte comum)",
        "Regimes delimitados pelas mudanças anotadas no manifesto; só a parte de cada regime "
        "dentro da coorte comum.",
        SOURCE,
    )
    save(fig, "acuracia-por-regime.svg")


def fig_drift(cases, res) -> None:
    adw = sorted(
        [k for k, c in cases.items() if c["policy"] == "drift"],
        key=lambda k: (cases[k]["dataset"], cases[k]["mode"]),
    )
    fig, axes = plt.subplots(len(adw), 1, figsize=(13.0, 2.0 * len(adw) + 2.4), sharex=False)
    adjust(fig, header=1.5, footer=0.85, left=0.04, right=0.98, hspace=0.9)
    for ax, k in zip(axes, adw, strict=True):
        c = cases[k]
        m = c["metrics_full"]
        cps = c["manifest"]["changepoints"]
        ups = update_positions(c)
        style_axis(ax, grid="x")
        ax.set_yticks([])
        for s in ("left",):
            ax.spines[s].set_visible(False)
        for cp in cps:
            ax.axvline(cp, color=INK, linewidth=1.4, linestyle=(0, (2, 2)))
        ax.scatter(
            ups, np.zeros(len(ups)), marker="|", s=420, color=STRATEGIES[("adwin", "drift")][1], linewidth=2
        )
        ax.set_xlim(0, c["manifest"]["samples"])
        ax.set_ylim(-1, 1)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{br(v / 1000, 0)} mil"))
        ax.set_title(f"{DATASETS[c['dataset']]} · ADWIN {MODE_LABEL[c['mode']]}", fontsize=10.5)
        txt = (
            f"{m['drift_alarm_count']} alarmes · VP {m['drift_true_positives']} · "
            f"FP {m['drift_false_positives']}"
            f" · FN {m['drift_false_negatives']} · precisão {br(m['drift_precision'], 2)} · recall "
            f"{br(m['drift_recall'], 2)} · atraso médio {br(m['drift_detection_delay'], 0)} eventos"
        )
        ax.text(1.0, 1.04, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=TEXT)
    axes[-1].set_xlabel("Posição no fluxo (eventos)")
    legend_row(
        fig,
        [],
        0.82,
        extra=[
            Line2D(
                [],
                [],
                color=STRATEGIES[("adwin", "drift")][1],
                marker="|",
                linestyle="",
                markersize=14,
                markeredgewidth=2,
                label="alarme do ADWIN (retreino)",
            ),
            Line2D([], [], color=INK, linestyle=(0, (2, 2)), label="mudança anotada no dataset"),
        ],
    )
    frame(
        fig,
        "Piloto INSECTS · alarmes do ADWIN contra as mudanças anotadas",
        "Métricas de detecção do relatório da execução; VP = alarme associado a uma mudança anotada.",
        SOURCE,
    )
    save(fig, "alarmes-adwin.svg")


def fig_probabilistic(cases, res) -> None:
    mets = [("brier", "Brier"), ("log_loss", "Log loss"), ("ece", "ECE (10 bins)")]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 5.4), sharey=True)
    adjust(fig, header=1.5, footer=0.85, left=0.17, right=0.98, wspace=0.1)
    ds_col = {
        "insects_abrupt_imbalanced": "#1D4ED8",
        "insects_incremental_abrupt_reoccurring_imbalanced": "#BE185D",
    }
    names = ["Oracle", "CARA", "UPF", "ADWIN (por lote)", "ADWIN (por evento)", "Congelado (por lote)"]
    for ax, (mk, title) in zip(axes, mets, strict=True):
        style_axis(ax, grid="x")
        for j, ds in enumerate(DATASETS):
            for k in ordered(cases, ds):
                lab = case_label(cases[k])
                if lab not in names:
                    continue
                yi = len(names) - 1 - names.index(lab) + (0.18 if j == 0 else -0.18)
                v = res["common"][k][mk]
                ax.barh(yi, v, height=0.34, color=ds_col[ds])
                ax.text(v, yi, f" {br(v, 3)}", va="center", fontsize=7.8, color=TEXT)
        ax.set_title(title, fontsize=10.5)
        ax.margins(x=0.2)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels(names[::-1], fontsize=9)
    legend_row(fig, [], 0.82, extra=[Patch(facecolor=c, label=DATASETS[d]) for d, c in ds_col.items()])
    frame(
        fig,
        "Piloto INSECTS · qualidade das probabilidades na coorte comum",
        "Brier, log loss e ECE (10 bins) da probabilidade da classe positiva; menor é melhor.",
        SOURCE,
    )
    save(fig, "probabilidades.svg")


def fig_continual(cases, res) -> None:
    mets = [
        ("retention_final_mean_accuracy", "Retenção final (acurácia nos probes)"),
        ("cl_forgetting", "Esquecimento"),
        ("cl_backward_transfer", "Transferência para trás"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 5.4), sharey=True)
    adjust(fig, header=1.5, footer=0.85, left=0.17, right=0.98, wspace=0.12)
    ds_col = {
        "insects_abrupt_imbalanced": "#1D4ED8",
        "insects_incremental_abrupt_reoccurring_imbalanced": "#BE185D",
    }
    names = ["Oracle", "CARA", "UPF", "ADWIN (por lote)", "ADWIN (por evento)", "Congelado (por lote)"]
    for ax, (mk, title) in zip(axes, mets, strict=True):
        style_axis(ax, grid="x")
        ax.axvline(0, color=SOFT, linewidth=1)
        for j, ds in enumerate(DATASETS):
            for k in ordered(cases, ds):
                lab = case_label(cases[k])
                if lab not in names:
                    continue
                yi = len(names) - 1 - names.index(lab) + (0.18 if j == 0 else -0.18)
                v = cases[k]["metrics_full"][mk]
                ax.barh(yi, v, height=0.34, color=ds_col[ds])
                ax.text(
                    v,
                    yi,
                    f" {br(v, 3)}",
                    va="center",
                    fontsize=7.8,
                    color=TEXT,
                    ha="left" if v >= 0 else "right",
                )
        ax.set_title(title, fontsize=10.5)
        ax.margins(x=0.25)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels(names[::-1], fontsize=9)
    legend_row(fig, [], 0.82, extra=[Patch(facecolor=c, label=DATASETS[d]) for d, c in ds_col.items()])
    frame(
        fig,
        "Piloto INSECTS · retenção e esquecimento entre conceitos",
        "Probes de 64 exemplos por conceito, reservados fora do treino; "
        "valores do relatório de cada execução.",
        SOURCE,
    )
    save(fig, "retencao-e-esquecimento.svg")


def fig_updates_vs_quality(cases, res) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4))
    adjust(fig, header=1.5, footer=0.85, left=0.07, right=0.98, wspace=0.22)
    for ax, ds in zip(axes, DATASETS, strict=True):
        style_axis(ax, grid="both")
        start, _ = res["cohort"][ds]
        for k in ordered(cases, ds):
            c = cases[k]
            name, color, marker = strat(c)
            ups = [u for u in update_positions(c) if u >= start]
            acc = res["common"][k]["accuracy"]
            ax.scatter(
                len(ups),
                acc,
                s=130 if name in ("CARA", "UPF", "Oracle") else 90,
                color=color,
                marker=marker,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
                facecolor="white" if c["mode"] == "streaming" else color,
            )
            ax.annotate(
                case_label(c),
                (len(ups), acc),
                xytext=(7, -11 if c["mode"] == "streaming" else 4),
                textcoords="offset points",
                fontsize=8,
                color=TEXT,
            )
        ax.set_title(DATASETS[ds])
        ax.set_xlabel("Retreinos dentro da coorte comum")
        ax.set_ylabel("Acurácia na coorte comum")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: br(v, 2)))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.margins(x=0.15, y=0.15)
    frame(
        fig,
        "Piloto INSECTS · retreinos contra acurácia",
        "Marcador vazado = modo por evento. Retreinos contados a partir do início da coorte comum.",
        SOURCE,
    )
    save(fig, "retreinos-vs-acuracia.svg")


# ---------------------------------------------------------------------------
# Tabelas
# ---------------------------------------------------------------------------
def write(name: str, header: list[str], rows: list[list]) -> None:
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    with (DATA_OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  · {(DATA_OUT / name).relative_to(ROOT)}")


def write_tables(cases, res) -> None:
    rows = []
    for ds in DATASETS:
        start, end = res["cohort"][ds]
        for k in ordered(cases, ds):
            c, m, f = cases[k], res["common"][k], cases[k]["metrics_full"]
            ups = update_positions(c)
            rows.append(
                [
                    DATASETS[ds],
                    case_label(c),
                    c["mode"],
                    c["detector"],
                    c["policy"],
                    k,
                    start,
                    end,
                    m["n"],
                    *(
                        f"{m[x]:.6f}"
                        for x in (
                            "accuracy",
                            "balanced_accuracy",
                            "precision",
                            "recall",
                            "f1",
                            "roc_auc",
                            "brier",
                            "log_loss",
                            "ece",
                        )
                    ),
                    f"{m['cost_05_per_1000']:.3f}",
                    f"{m['cost_bayes_per_1000']:.3f}",
                    len(ups),
                    sum(u >= start for u in ups),
                ]
            )
    write(
        "insects-piloto-coorte-comum.csv",
        [
            "fluxo",
            "estrategia",
            "modo",
            "detector",
            "politica",
            "caso",
            "coorte_inicio",
            "coorte_fim",
            "n",
            "acuracia",
            "acuracia_balanceada",
            "precisao",
            "recall",
            "f1",
            "roc_auc",
            "brier",
            "log_loss",
            "ece",
            "custo_erros_limiar05_por_1000",
            "custo_erros_limiar_bayes_por_1000",
            "retreinos_total",
            "retreinos_na_coorte",
        ],
        rows,
    )

    keys_full = [
        "n",
        "accuracy",
        "f1",
        "roc_auc",
        "brier",
        "log_loss",
        "ece",
        "update_count",
        "alarm_count",
        "training_presentations",
        "retention_final_mean_accuracy",
        "cl_forgetting",
        "cl_backward_transfer",
        "recovery_recovered_changes",
        "recovery_delay_mean_samples",
        "prediction_latency_mean_seconds",
        "prediction_throughput_per_second",
        "evaluation_compute_seconds",
        "peak_rss_bytes",
        "aws_cost_total_usd",
        "scpe",
        "retraining_mean_scpe",
        "upf_paper_auc",
        "retraining_alpha",
    ]
    rows = []
    for ds in DATASETS:
        for k in ordered(cases, ds):
            f = cases[k]["metrics_full"]
            rows.append(
                [DATASETS[ds], case_label(cases[k]), cases[k]["methodology_group"], k]
                + ["" if f.get(x) is None else f.get(x) for x in keys_full]
            )
    write(
        "insects-piloto-metricas-reportadas.csv", ["fluxo", "estrategia", "grupo", "caso"] + keys_full, rows
    )

    rows = []
    for ds in DATASETS:
        for k in ordered(cases, ds):
            for reg, a, b, acc, n in res["regimes"][k]:
                rows.append(
                    [DATASETS[ds], case_label(cases[k]), reg, a, b, n, "" if np.isnan(acc) else f"{acc:.6f}"]
                )
    write(
        "insects-piloto-regimes.csv",
        ["fluxo", "estrategia", "regime", "inicio", "fim", "n_na_coorte", "acuracia"],
        rows,
    )

    rows = []
    for k, c in cases.items():
        if c["policy"] != "drift":
            continue
        f = c["metrics_full"]
        rows.append(
            [DATASETS[c["dataset"]], MODE_LABEL[c["mode"]], k]
            + [
                f.get(x)
                for x in (
                    "drift_alarm_count",
                    "drift_true_positives",
                    "drift_false_positives",
                    "drift_false_negatives",
                    "drift_precision",
                    "drift_recall",
                    "drift_f1",
                    "drift_detection_delay",
                    "drift_delay_release_mean",
                    "drift_false_alarm_rate_per_1000",
                    "recovery_recovered_changes",
                    "recovery_delay_mean_samples",
                )
            ]
        )
    write(
        "insects-piloto-deteccao.csv",
        [
            "fluxo",
            "modo",
            "caso",
            "alarmes",
            "vp",
            "fp",
            "fn",
            "precisao",
            "recall",
            "f1",
            "atraso_medio",
            "atraso_liberacao_medio",
            "falsos_alarmes_por_1000",
            "mudancas_recuperadas",
            "atraso_recuperacao_medio",
        ],
        rows,
    )


def coverage_note(cases) -> None:
    expected = {
        (ds, mode, det, pol)
        for ds in DATASETS
        for mode in ("streaming", "incremental")
        for det, pol in (("none", "none"), ("adwin", "drift"))
    }
    expected |= {(ds, "incremental", "none", p) for ds in DATASETS for p in ("cara", "upf", "oracle")}
    got = {(c["dataset"], c["mode"], c["detector"], c["policy"]) for c in cases.values()}
    missing = sorted(expected - got)
    print("Casos esperados ausentes da matriz:", missing)
    dirs = {p.name for p in (PILOT / "binary").iterdir() if p.is_dir() and not p.name.startswith(".")}
    print("Diretórios sem caso na matriz:", sorted(dirs - set(cases)))


def main() -> None:
    apply_style()
    cases = load_cases()
    coverage_note(cases)
    res = build(cases)
    for ds in DATASETS:
        print(ds, "coorte comum", res["cohort"][ds])
    print("Figuras:")
    fig_quality(cases, res)
    fig_trajectories(cases, res)
    fig_cost(cases, res)
    fig_regimes(cases, res)
    fig_drift(cases, res)
    fig_probabilistic(cases, res)
    fig_continual(cases, res)
    fig_updates_vs_quality(cases, res)
    print("Tabelas:")
    write_tables(cases, res)


if __name__ == "__main__":
    main()
