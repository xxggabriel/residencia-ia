"""Gera as figuras e tabelas dos relatórios em docs_v2/relatorios a partir de evidencias/homelab.

Uso:
    uv run python scripts/generate_evidencias_relatorios_plots.py

Saídas:
    docs_v2/relatorios/figuras/<tema>/*.svg   figuras vetoriais (texto convertido em curvas)
    docs_v2/relatorios/dados/*.csv            tabelas consolidadas usadas nos relatórios

Variável opcional:
    RELATORIOS_PNG_PREVIEW=<dir>              também salva uma cópia PNG de cada figura

Todas as figuras são derivadas exclusivamente dos CSVs das oito campanhas em
evidencias/homelab (protocolos CARA e UPF x quatro fluxos, seeds 41, 42 e 43).

Métricas normalizadas comuns aos dois protocolos (calculadas por seed e depois promediadas):
    excesso de custo (%)  = média na grade de preços de 100 * |custo - custo do Oracle| / custo do Oracle
                            (no protocolo CARA coincide com o SCPE)
    acurácia média        = média na grade de preços da acurácia média do modelo implantado
    taxa de retreino      = retreinos médios na grade / número de lotes online (75 no CARA, 8 no UPF)
"""

from __future__ import annotations

import csv
import os
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HOMELAB = ROOT / "evidencias/homelab"
OUT = ROOT / "docs_v2/relatorios/figuras"
DATA_OUT = ROOT / "docs_v2/relatorios/dados"

# ---------------------------------------------------------------------------
# Identidade visual
# ---------------------------------------------------------------------------
INK = "#0F172A"
TEXT = "#334155"
MUTED = "#64748B"
SOFT = "#94A3B8"
GRID = "#E2E8F0"
PANEL = "#F8FAFC"
ACCENT = "#1D4ED8"
POS = "#0F766E"
NEG = "#C2410C"
DS_COLORS = ["#1D4ED8", "#0891B2", "#EA580C", "#BE185D"]
PROTO_COLORS = {"cara": "#1D4ED8", "upf": "#EA580C"}

FONT_CANDIDATES = ["Avenir Next", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]

DATASETS = [
    # (chave, rótulo, diretório CARA, diretório UPF)
    ("electricity", "Electricity", "cara-electricity", "upf-electricity"),
    ("airlines", "Airlines", "cara-airlines", "upf-airlines"),
    ("insects_abrupt", "INSECTS abrupto", "cara-insects-abrupt", "upf-insects-abrupt"),
    ("insects_reoccurring", "INSECTS recorrente", "cara-insects-reoccurring", "upf-insects-reoccurring"),
]

POLICY = {
    # chave: (rótulo, cor, marcador, estilo de linha)
    "oracle_staleness": ("Oracle", "#7C3AED", "*", (0, (4, 2))),
    "oracle": ("Oracle", "#7C3AED", "*", (0, (4, 2))),
    "cara": ("CARA-T", "#1D4ED8", "D", "-"),
    "cara_cumulative": ("CARA-CT", "#0891B2", "P", "-"),
    "cara_periodic": ("CARA-P", "#6366F1", "X", (0, (1, 1.5))),
    "upf": ("UPF", "#EA580C", "o", "-"),
    "frozen": ("Congelado", "#94A3B8", "o", (0, (1, 1.5))),
    "markov": ("Markov", "#B45309", "s", (0, (5, 1.5, 1, 1.5))),
    "adwin": ("ADWIN", "#059669", "^", "-"),
    "ddm": ("DDM", "#DB2777", "v", "-"),
    "adwin_5": ("ADWIN δ=0,05", "#059669", "^", "-"),
    "adwin_50": ("ADWIN δ=0,50", "#34D399", "^", (0, (3, 1.5))),
    "fhddm_5": ("FHDDM δ=0,05", "#CA8A04", "v", "-"),
    "fhddm_50": ("FHDDM δ=0,50", "#FACC15", "v", (0, (3, 1.5))),
    "kswin_5": ("KSWIN α=0,05", "#BE185D", "s", "-"),
    "kswin_50": ("KSWIN α=0,50", "#F472B6", "s", (0, (3, 1.5))),
}

CARA_POLICIES = [
    "oracle_staleness",
    "cara",
    "cara_cumulative",
    "cara_periodic",
    "markov",
    "adwin",
    "ddm",
    "frozen",
]
UPF_POLICIES = [
    "oracle",
    "upf",
    "cara",
    "cara_cumulative",
    "cara_periodic",
    "adwin_5",
    "adwin_50",
    "fhddm_5",
    "fhddm_50",
    "kswin_5",
    "kswin_50",
]
ORACLE = {"cara": "oracle_staleness", "upf": "oracle"}
POLICIES = {"cara": CARA_POLICIES, "upf": UPF_POLICIES}
NO_ORACLE = {k: [p for p in v if p != ORACLE[k]] for k, v in POLICIES.items()}
DETECTORS = {
    "cara": ["adwin", "ddm"],
    "upf": ["adwin_5", "adwin_50", "fhddm_5", "fhddm_50", "kswin_5", "kswin_50"],
}
COST_AWARE = {"cara": ["cara", "cara_cumulative", "cara_periodic"], "upf": ["upf", "cara", "cara_cumulative"]}
ONLINE_BATCHES = {"cara": 75, "upf": 8}
PRICE_COL = {"cara": "kappa", "upf": "alpha"}
COST_COL = {"cara": "strategy_cost", "upf": "cost"}
PROTO_LABEL = {"cara": "Protocolo CARA", "upf": "Protocolo UPF"}

# Linhas da tabela-painel: uma linha por política, unindo os dois protocolos.
PANEL_ROWS = [
    ("Oracle", {"cara": "oracle_staleness", "upf": "oracle"}),
    ("CARA-T", {"cara": "cara", "upf": "cara"}),
    ("CARA-CT", {"cara": "cara_cumulative", "upf": "cara_cumulative"}),
    ("CARA-P", {"cara": "cara_periodic", "upf": "cara_periodic"}),
    ("UPF", {"upf": "upf"}),
    ("Markov", {"cara": "markov"}),
    ("Congelado", {"cara": "frozen"}),
    ("ADWIN", {"cara": "adwin"}),
    ("DDM", {"cara": "ddm"}),
    ("ADWIN δ=0,05", {"upf": "adwin_5"}),
    ("ADWIN δ=0,50", {"upf": "adwin_50"}),
    ("FHDDM δ=0,05", {"upf": "fhddm_5"}),
    ("FHDDM δ=0,50", {"upf": "fhddm_50"}),
    ("KSWIN α=0,05", {"upf": "kswin_5"}),
    ("KSWIN α=0,50", {"upf": "kswin_50"}),
]

OWN_FIGURE_DIRS = (
    "00-visao-geral",
    "01-custo",
    "02-qualidade",
    "03-retreinos-e-esforco",
    "04-drift",
    "05-precos-e-regimes",
    "06-evolucao",
    "07-artigos",
)
SOURCE = "Fonte: evidencias/homelab · média de 3 seeds (41, 42, 43)"


def lbl(p: str) -> str:
    return POLICY.get(p, (p,))[0]


def col(p: str) -> str:
    return POLICY.get(p, (None, MUTED))[1]


def mrk(p: str) -> str:
    return POLICY.get(p, (None, None, "o"))[2]


def lsty(p: str):
    return POLICY.get(p, (None, None, None, "-"))[3]


def br(v: float, d: int = 2) -> str:
    """Formata número no padrão brasileiro (vírgula decimal, ponto de milhar)."""
    s = f"{v:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def pct_fmt(v, _=None) -> str:
    if v <= 0:
        return "0%"
    if v < 1:
        return f"{br(v, 1)}%"
    return f"{br(v, 0)}%"


def apply_style() -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in FONT_CANDIDATES if f in available), "DejaVu Sans")
    matplotlib.rcdefaults()
    matplotlib.rcParams.update(
        {
            "font.family": family,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "text.color": INK,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "xtick.major.pad": 5,
            "ytick.major.pad": 5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.titlepad": 8,
            "axes.titlecolor": INK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "legend.frameon": False,
            "svg.fonttype": "path",
            "lines.solid_capstyle": "round",
            "figure.max_open_warning": 0,
            "svg.hashsalt": "continual-bench-relatorios",
        }
    )


# ---------------------------------------------------------------------------
# Leitura de dados
# ---------------------------------------------------------------------------
_CACHE: dict = {}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def cached(kind: str, directory: str, filename: str) -> list[dict]:
    key = (kind, directory)
    if key not in _CACHE:
        path = HOMELAB / directory / filename
        _CACHE[key] = read_csv(path) if path.exists() else []
    return _CACHE[key]


def summary(directory: str) -> dict[tuple[str, str, str], tuple[float, float]]:
    """(policy, regime, metric) -> (média, DP amostral)."""
    key = ("summary-map", directory)
    if key not in _CACHE:
        _CACHE[key] = {
            (r["policy"], r["regime"], r["metric"]): (float(r["mean"]), float(r["std"] or 0.0))
            for r in cached("summary", directory, "aggregate_summary.csv")
        }
    return _CACHE[key]


def regime_rows(directory: str) -> list[dict]:
    return cached("regime", directory, "regime_metrics.csv")


def batch_rows(directory: str) -> list[dict]:
    return cached("batch", directory, "batch_metrics.csv")


def event_rows(directory: str) -> list[dict]:
    return cached("events", directory, "retrain_events.csv")


def paper_rows(directory: str) -> list[dict]:
    return cached("paper", directory, "paper_comparison.csv")


def cdir(proto: str, ds: tuple) -> str:
    return ds[2] if proto == "cara" else ds[3]


def unified(proto: str, directory: str) -> dict[str, dict[str, float]]:
    """Métricas normalizadas por política (ver docstring do módulo)."""
    key = ("unified", directory)
    if key in _CACHE:
        return _CACHE[key]
    price, cost, orc = PRICE_COL[proto], COST_COL[proto], ORACLE[proto]
    rows = [r for r in regime_rows(directory) if r["regime"] == "price_grid"]
    oc = {(r["seed"], r[price]): float(r[cost]) for r in rows if r["policy"] == orc}
    per = defaultdict(lambda: defaultdict(lambda: {"exc": [], "acc": [], "ret": []}))
    for r in rows:
        o = oc[(r["seed"], r[price])]
        d = per[r["policy"]][r["seed"]]
        d["exc"].append(100.0 * abs(float(r[cost]) - o) / o if o else 0.0)
        d["acc"].append(float(r["average_accuracy"]))
        d["ret"].append(float(r["retrains"]))
    out = {}
    for p, seeds in per.items():
        exc = [np.mean(s["exc"]) for s in seeds.values()]
        acc = [np.mean(s["acc"]) for s in seeds.values()]
        ret = [np.mean(s["ret"]) for s in seeds.values()]
        out[p] = {
            "exc": float(np.mean(exc)),
            "exc_sd": float(np.std(exc, ddof=1)) if len(exc) > 1 else 0.0,
            "acc": float(np.mean(acc)),
            "acc_sd": float(np.std(acc, ddof=1)) if len(acc) > 1 else 0.0,
            "ret": float(np.mean(ret)),
            "rate": float(np.mean(ret)) / ONLINE_BATCHES[proto],
        }
    _CACHE[key] = out
    return out


def regime_point(proto: str, directory: str, which: str) -> dict[str, dict[str, float]]:
    """Excesso de custo, acurácia e taxa de retreino no regime barato (10%) ou caro (90%) da grade.

    UPF: regimes `low` e `high` registrados pela campanha (α = 10% e 90% de α_max).
    CARA: valores de κ da grade mais próximos de 10% e 90% de κ_max (10º e 89º valores).
    """
    price, cost, orc = PRICE_COL[proto], COST_COL[proto], ORACLE[proto]
    if proto == "upf":
        rows = [r for r in regime_rows(directory) if r["regime"] == which]
    else:
        grid = sorted({float(r[price]) for r in regime_rows(directory) if r["regime"] == "price_grid"})
        target = grid[9] if which == "low" else grid[88]
        rows = [
            r for r in regime_rows(directory) if r["regime"] == "price_grid" and float(r[price]) == target
        ]
    oc = {r["seed"]: float(r[cost]) for r in rows if r["policy"] == orc}
    per = defaultdict(lambda: {"exc": [], "acc": [], "ret": [], "cost": []})
    for r in rows:
        o = oc[r["seed"]]
        d = per[r["policy"]]
        d["exc"].append(100.0 * abs(float(r[cost]) - o) / o if o else 0.0)
        d["acc"].append(float(r["average_accuracy"]))
        d["ret"].append(float(r["retrains"]))
        d["cost"].append(float(r[cost]))
    return {
        p: {
            "exc": float(np.mean(d["exc"])),
            "acc": float(np.mean(d["acc"])),
            "ret": float(np.mean(d["ret"])),
            "rate": float(np.mean(d["ret"])) / ONLINE_BATCHES[proto],
            "cost": float(np.mean(d["cost"])),
            "price": float(rows[0][price]) if rows else float("nan"),
        }
        for p, d in per.items()
    }


def grid_excess_curve(proto: str, directory: str):
    """(posição relativa, preços, {policy: excesso % por preço}, {policy: taxa de retreino por preço})."""
    price, cost, orc = PRICE_COL[proto], COST_COL[proto], ORACLE[proto]
    rows = [r for r in regime_rows(directory) if r["regime"] == "price_grid"]
    oc = {(r["seed"], r[price]): float(r[cost]) for r in rows if r["policy"] == orc}
    exc = defaultdict(lambda: defaultdict(list))
    ret = defaultdict(lambda: defaultdict(list))
    for r in rows:
        o = oc[(r["seed"], r[price])]
        k = float(r[price])
        exc[r["policy"]][k].append(100.0 * abs(float(r[cost]) - o) / o if o else 0.0)
        ret[r["policy"]][k].append(float(r["retrains"]) / ONLINE_BATCHES[proto])
    prices = sorted({float(r[price]) for r in rows})
    xs = np.array(prices) / max(prices)
    return (
        xs,
        np.array(prices),
        {p: np.array([np.mean(d[k]) for k in prices]) for p, d in exc.items()},
        {p: np.array([np.mean(d[k]) for k in prices]) for p, d in ret.items()},
    )


def grid_curve(directory: str, price_col: str, metric: str, regime: str = "price_grid"):
    acc = defaultdict(lambda: defaultdict(list))
    for r in regime_rows(directory):
        if r["regime"] != regime:
            continue
        acc[r["policy"]][float(r[price_col])].append(float(r[metric]))
    prices = sorted({k for d in acc.values() for k in d})
    return np.array(prices), {p: np.array([np.mean(d[k]) for k in prices]) for p, d in acc.items()}


def batch_series(directory: str, field: str = "accuracy", regime: str | None = None):
    """{policy: (lotes, média por lote, fração de seeds com retreino)}."""
    vals = defaultdict(lambda: defaultdict(list))
    ret = defaultdict(lambda: defaultdict(list))
    for r in batch_rows(directory):
        if regime and r["regime"] != regime:
            continue
        b = int(r["batch_index"])
        vals[r["policy"]][b].append(float(r[field]))
        ret[r["policy"]][b].append(1.0 if r["retrain_decision"] == "True" else 0.0)
    out = {}
    for p in vals:
        bs = sorted(vals[p])
        out[p] = (
            np.array(bs),
            np.array([np.mean(vals[p][b]) for b in bs]),
            np.array([np.mean(ret[p][b]) for b in bs]),
        )
    return out


def grid_wins(proto: str, directory: str) -> dict[str, float]:
    _, cur = grid_curve(directory, PRICE_COL[proto], COST_COL[proto])
    pols = NO_ORACLE[proto]
    mat = np.vstack([cur[p] for p in pols])
    best = mat.min(axis=0)
    return {p: float(np.mean(np.isclose(mat[i], best, rtol=1e-9, atol=1e-9))) for i, p in enumerate(pols)}


def staleness_stats(directory: str) -> tuple[float, float, int]:
    s, e = [], []
    for r in batch_rows(directory):
        if int(r["model_age"]) > 0:
            s.append(float(r["staleness"]))
            e.append(float(r["error"]))
    rho, pv = spearmanr(s, e)
    return float(rho), float(pv), len(s)


def training_effort(proto: str, directory: str) -> dict[str, tuple[float, float, float]]:
    """{policy: (segundos acumulados por execução, retreinos por execução, amostras por treino)}.

    CARA: eventos registrados no κ mediano. UPF: eventos do regime barato.
    """
    by = defaultdict(list)
    for e in event_rows(directory):
        if proto == "upf" and e["regime"] != "low":
            continue
        by[e["policy"]].append(e)
    out = {}
    for p in POLICIES[proto]:
        es = by.get(p, [])
        out[p] = (
            sum(float(e["fit_seconds"]) for e in es) / 3.0,
            len(es) / 3.0,
            float(np.mean([float(e["train_samples"]) for e in es])) if es else 0.0,
        )
    return out


# ---------------------------------------------------------------------------
# Utilidades de layout
# ---------------------------------------------------------------------------
def frame(fig, title: str, subtitle: str | None = None, footer: str | None = SOURCE) -> None:
    h = fig.get_size_inches()[1]
    fig.text(0.035, 1 - 0.22 / h, title, ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.035, 1 - 0.52 / h, subtitle, ha="left", va="top", fontsize=10, color=MUTED)
    if footer:
        fig.text(0.035, 0.12 / h, footer, ha="left", va="bottom", fontsize=8, color=SOFT)


def adjust(fig, *, header: float = 1.5, footer: float = 0.85, left: float = 0.09, right: float = 0.97, **kw):
    h = fig.get_size_inches()[1]
    fig.subplots_adjust(top=1 - header / h, bottom=footer / h, left=left, right=right, **kw)


def legend_row(fig, policies, y_in: float, *, ncol: int | None = None, kind: str = "line", extra=None):
    h = fig.get_size_inches()[1]
    handles = []
    for p in policies:
        if kind == "marker":
            handles.append(
                Line2D([], [], color=col(p), marker=mrk(p), linestyle="", markersize=7, label=lbl(p))
            )
        elif kind == "patch":
            handles.append(Patch(facecolor=col(p), label=lbl(p)))
        else:
            handles.append(Line2D([], [], color=col(p), linestyle=lsty(p), linewidth=2.0, label=lbl(p)))
    if extra:
        handles.extend(extra)
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.03, 1 - y_in / h),
        ncol=ncol or len(handles),
        frameon=False,
        handlelength=2.0,
        columnspacing=1.4,
        handletextpad=0.5,
        fontsize=9,
    )


def style_axis(ax, *, grid: str | None = "y") -> None:
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def log_pct_axis(ax, axis: str = "x", lo: float = 0.5, hi: float = 1000.0, sparse: bool = False) -> None:
    base = (1, 10, 100, 1000) if sparse else (0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 5000)
    ticks = [t for t in base if lo <= t <= hi]
    target = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    (ax.set_xlim if axis == "x" else ax.set_ylim)(lo, hi)
    target.set_major_locator(FixedLocator(ticks))
    target.set_major_formatter(FuncFormatter(pct_fmt))
    target.set_minor_formatter(NullFormatter())


def proto_row_label(fig, ax, proto: str) -> None:
    pos = ax.get_position()
    fig.text(
        0.012,
        (pos.y0 + pos.y1) / 2,
        PROTO_LABEL[proto],
        rotation=90,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color=PROTO_COLORS[proto],
    )


def save(fig, rel: str) -> None:
    target = OUT / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, format="svg", metadata={"Date": None})
    preview = os.environ.get("RELATORIOS_PNG_PREVIEW")
    if preview:
        png = Path(preview) / rel.replace("/", "__").replace(".svg", ".png")
        png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png, format="png", dpi=110)
    plt.close(fig)
    print(f"  · {target.relative_to(ROOT)}")


def write_table(name: str, header: list[str], rows: list[list]) -> None:
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    with (DATA_OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  · {(DATA_OUT / name).relative_to(ROOT)}")


def _smooth(y: np.ndarray, k: int = 5) -> np.ndarray:
    if len(y) < k:
        return y
    pad = np.pad(y, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def _campaign_heatmap_axes(fig, ax, cols, rows_labels, top_in: float) -> None:
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([ds[1].replace(" ", "\n") for _, ds in cols], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows_labels)))
    ax.set_yticklabels(rows_labels, fontsize=9.5)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows_labels)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.2)
    ax.tick_params(which="minor", length=0)
    ax.axvline(3.5, color=INK, linewidth=1.4)
    for s in ax.spines.values():
        s.set_visible(False)
    h = fig.get_size_inches()[1]
    pos = ax.get_position()
    for frac, proto in ((0.25, "cara"), (0.75, "upf")):
        fig.text(
            pos.x0 + (pos.x1 - pos.x0) * frac,
            1 - top_in / h,
            PROTO_LABEL[proto],
            ha="center",
            fontsize=11,
            fontweight="bold",
            color=PROTO_COLORS[proto],
        )


# ---------------------------------------------------------------------------
# 0. Visão geral
# ---------------------------------------------------------------------------
def fig_scorecard() -> None:
    """Painel único: excesso de custo sobre o Oracle para todas as políticas nas oito campanhas."""
    cols = [(proto, ds) for proto in ("cara", "upf") for ds in DATASETS]
    vals = np.full((len(PANEL_ROWS), len(cols)), np.nan)
    for j, (proto, ds) in enumerate(cols):
        u = unified(proto, cdir(proto, ds))
        for i, (_, keys) in enumerate(PANEL_ROWS):
            if proto in keys:
                vals[i, j] = u[keys[proto]]["exc"]
    fig, ax = plt.subplots(figsize=(12.0, 8.4))
    adjust(fig, header=1.9, footer=0.85, left=0.13, right=0.84)
    cmap = LinearSegmentedColormap.from_list(
        "exc", ["#0F766E", "#99F6E4", "#FEF3C7", "#FDBA74", "#C2410C", "#7C2D12"]
    )
    norm = LogNorm(vmin=1, vmax=600)
    disp = np.clip(vals, 1, 600)
    disp[0, :] = np.nan
    im = ax.imshow(np.ma.masked_invalid(disp), cmap=cmap, norm=norm, aspect="auto")
    for j in range(len(cols)):
        best = np.nanmin(vals[1:, j])
        for i in range(len(PANEL_ROWS)):
            v = vals[i, j]
            if np.isnan(v):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=PANEL, edgecolor="none"))
                ax.text(j, i, "—", ha="center", va="center", fontsize=9, color=SOFT)
                continue
            if i == 0:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#EDE9FE", edgecolor="none"))
                ax.text(j, i, "referência", ha="center", va="center", fontsize=8.5, color="#5B21B6")
                continue
            is_best = np.isclose(v, best)
            ax.text(
                j,
                i,
                f"{br(v, 1)}%",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if v >= 150 or v < 3 else INK,
                fontweight="bold" if is_best else "normal",
            )
            if is_best:
                ax.add_patch(
                    Rectangle((j - 0.46, i - 0.42), 0.92, 0.84, fill=False, edgecolor=INK, linewidth=1.6)
                )
    _campaign_heatmap_axes(fig, ax, cols, [r[0] for r in PANEL_ROWS], 1.05)
    for t, (name, _) in zip(ax.get_yticklabels(), PANEL_ROWS, strict=True):
        if name in ("CARA-T", "CARA-CT", "CARA-P", "UPF"):
            t.set_fontweight("bold")
    for y in (0.5, 4.5, 6.5):
        ax.axhline(y, color="white", linewidth=5)
    for y, name in (
        (2.5, "Sensíveis\na custo"),
        (5.5, "Referências\nsimples"),
        (11.0, "Detectores\nde drift"),
    ):
        ax.text(len(cols) - 0.35, y, name, ha="left", va="center", fontsize=8.5, color=MUTED, linespacing=1.1)
    cax = fig.add_axes([0.925, 0.2, 0.012, 0.55])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.set_ticks([1, 3, 10, 30, 100, 300])
    cb.set_ticklabels(["≤1%", "3%", "10%", "30%", "100%", "≥300%"])
    cb.set_label("Excesso de custo sobre o Oracle", fontsize=9)
    frame(
        fig,
        "Painel geral · excesso de custo sobre o Oracle em cada campanha",
        "Média na grade de preços (99 κ no CARA, 10 α no UPF); contorno = menor valor da coluna; "
        "— = política não avaliada.",
    )
    save(fig, "00-visao-geral/painel-excesso-de-custo.svg")


def mean_norm_ranks() -> dict[str, dict[str, tuple[float, int]]]:
    """Posição média normalizada (0 = melhor, 1 = pior) por política e dimensão nas campanhas."""
    dims = ["custo", "acuracia", "frequencia", "estabilidade"]
    acc = defaultdict(lambda: defaultdict(list))
    for proto in ("cara", "upf"):
        for ds in DATASETS:
            u = unified(proto, cdir(proto, ds))
            pols = NO_ORACLE[proto]
            o_rate = u[ORACLE[proto]]["rate"]
            scores = {
                "custo": {p: u[p]["exc"] for p in pols},
                "acuracia": {p: -u[p]["acc"] for p in pols},
                "frequencia": {p: abs(np.log((u[p]["rate"] + 0.01) / (o_rate + 0.01))) for p in pols},
                "estabilidade": {p: u[p]["exc_sd"] for p in pols},
            }
            for dim in dims:
                order = sorted(pols, key=lambda p, d=dim: scores[d][p])
                for r, p in enumerate(order):
                    name = next(n for n, k in PANEL_ROWS if k.get(proto) == p)
                    acc[name][dim].append(r / (len(pols) - 1))
    return {n: {d: (float(np.mean(v)), len(v)) for d, v in dd.items()} for n, dd in acc.items()}


def fig_dimension_profile() -> None:
    ranks = mean_norm_ranks()
    names = [n for n, _ in PANEL_ROWS if n in ranks]
    dims = [
        ("custo", "Custo total\n(excesso sobre Oracle)"),
        ("acuracia", "Acurácia\nmédia"),
        ("frequencia", "Frequência de retreino\npróxima do Oracle"),
        ("estabilidade", "Estabilidade do custo\nentre seeds"),
    ]
    vals = np.array([[ranks[n][d][0] for d, _ in dims] for n in names])
    fig, ax = plt.subplots(figsize=(10.0, 7.8))
    adjust(fig, header=1.9, footer=0.85, left=0.2, right=0.84)
    cmap = LinearSegmentedColormap.from_list("rank", ["#0F766E", "#99F6E4", "#F8FAFC", "#FDBA74", "#C2410C"])
    im = ax.imshow(vals, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, n in enumerate(names):
        for j in range(len(dims)):
            v = vals[i, j]
            ax.text(
                j,
                i,
                br(v, 2),
                ha="center",
                va="center",
                fontsize=9.5,
                color="white" if v < 0.15 or v > 0.85 else INK,
            )
        ax.text(
            len(dims) - 0.4,
            i,
            f"{ranks[n]['custo'][1]} campanhas",
            ha="left",
            va="center",
            fontsize=8,
            color=MUTED,
        )
    ax.set_xticks(range(len(dims)))
    ax.set_xticklabels([d[1] for d in dims], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xticks(np.arange(-0.5, len(dims)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cax = fig.add_axes([0.94, 0.2, 0.014, 0.55])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(["melhor", "meio", "pior"])
    frame(
        fig,
        "Perfil das políticas · posição média em cada dimensão",
        "0 = sempre a melhor, 1 = sempre a pior entre as políticas "
        "implantáveis de cada campanha (Oracle excluído).",
    )
    save(fig, "00-visao-geral/perfil-das-politicas.svg")


# ---------------------------------------------------------------------------
# 1. Custo total
# ---------------------------------------------------------------------------
def fig_excess_by_flow() -> None:
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 8.6))
    adjust(fig, header=1.15, footer=0.85, left=0.1, right=0.955, hspace=0.38, wspace=0.85)
    for r_i, proto in enumerate(("cara", "upf")):
        for c_i, ds in enumerate(DATASETS):
            ax = axes[r_i, c_i]
            u = unified(proto, cdir(proto, ds))
            rows = sorted(((p, u[p]["exc"], u[p]["exc_sd"]) for p in NO_ORACLE[proto]), key=lambda r: r[1])
            y = np.arange(len(rows))[::-1]
            style_axis(ax, grid="x")
            for yi, (p, m, s) in zip(y, rows, strict=True):
                ax.hlines(yi, 0.5, m, color=GRID, linewidth=2.0, zorder=1)
                err = [[min(s, m - 0.51)], [s]] if s > 0 else None
                ax.errorbar(
                    m,
                    yi,
                    xerr=err,
                    fmt=mrk(p),
                    color=col(p),
                    markersize=7,
                    elinewidth=1.0,
                    capsize=2,
                    zorder=3,
                    markeredgecolor="white",
                    markeredgewidth=0.7,
                )
                ax.text(
                    1.02,
                    yi,
                    pct_fmt(m) if m >= 10 else f"{br(m, 1)}%",
                    transform=ax.get_yaxis_transform(),
                    ha="left",
                    va="center",
                    fontsize=8.2,
                    color=MUTED if p == "frozen" else col(p),
                    fontweight="bold" if yi == y[0] else "normal",
                )
            log_pct_axis(ax, "x", 0.5, 1000, sparse=True)
            ax.set_yticks(y)
            ax.set_yticklabels([lbl(r[0]) for r in rows], fontsize=8.5)
            ax.spines["left"].set_visible(False)
            ax.set_title(ds[1], fontsize=10.5)
            if r_i == 1:
                ax.set_xlabel("Excesso sobre o Oracle (log)")
        proto_row_label(fig, axes[r_i, 0], proto)
    frame(
        fig,
        "Custo total · excesso sobre o Oracle por fluxo e protocolo",
        "Média na grade de preços; barras = DP amostral entre seeds; da mais barata (topo) para a mais cara.",
    )
    save(fig, "01-custo/excesso-de-custo-por-fluxo.svg")


def fig_shared_policies() -> None:
    """CARA-T, CARA-CT e CARA-P nos dois protocolos: custo, acurácia e frequência relativos ao Oracle."""
    pols = ["cara", "cara_cumulative", "cara_periodic"]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 5.2))
    adjust(fig, header=1.5, footer=0.85, left=0.06, right=0.98, wspace=0.28)
    metrics = [
        ("exc", "Excesso de custo sobre o Oracle", lambda u, p, o: max(u[p]["exc"], 0.5)),
        ("acc", "Acurácia − acurácia do Oracle (p.p.)", lambda u, p, o: (u[p]["acc"] - u[o]["acc"]) * 100),
        (
            "ret",
            "Retreinos ÷ retreinos do Oracle",
            lambda u, p, o: (u[p]["ret"] + 1e-9) / (u[o]["ret"] + 1e-9),
        ),
    ]
    x = np.arange(len(DATASETS))
    w = 0.13
    for ax, (key, title, fn) in zip(axes, metrics, strict=True):
        style_axis(ax)
        k = 0
        for proto in ("cara", "upf"):
            for p in pols:
                vals = [fn(unified(proto, cdir(proto, ds)), p, ORACLE[proto]) for ds in DATASETS]
                ax.bar(
                    x + (k - 2.5) * w,
                    vals,
                    width=w * 0.92,
                    color=col(p) if proto == "cara" else "white",
                    edgecolor=col(p),
                    linewidth=1.2,
                    hatch=None if proto == "cara" else "////",
                )
                k += 1
        if key == "exc":
            log_pct_axis(ax, "y", 0.5, 200)
        elif key == "ret":
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4, 8]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{br(v, 2 if v < 1 else 0)}×"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.axhline(1, color=col("oracle"), linewidth=1.2, linestyle=(0, (3, 2)))
        else:
            ax.axhline(0, color=SOFT, linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([d[1].replace(" ", "\n") for d in DATASETS], fontsize=8.8)
        ax.set_title(title, fontsize=10.5)
    legend_row(
        fig,
        pols,
        0.82,
        kind="patch",
        extra=[
            Patch(facecolor="#CBD5E1", edgecolor=SOFT, label="barra cheia = protocolo CARA"),
            Patch(facecolor="white", edgecolor=SOFT, hatch="////", label="barra hachurada = protocolo UPF"),
        ],
    )
    frame(
        fig,
        "Políticas CARA nos dois protocolos · o mesmo algoritmo em cenários diferentes",
        "Métricas relativas ao Oracle de cada campanha, médias na grade "
        "de preços; Electricity no UPF: CARA-T = CARA-CT.",
    )
    save(fig, "01-custo/politicas-cara-nos-dois-protocolos.svg")


def fig_upf_auc() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    adjust(fig, header=1.15, footer=0.85, left=0.12, right=0.9, hspace=0.42, wspace=0.75)
    for ax, ds in zip(axes.flat, DATASETS, strict=True):
        sm = summary(ds[3])
        rows = sorted(
            ((p, *sm[(p, "price_grid", "combined_cost_auc")]) for p in UPF_POLICIES), key=lambda r: r[1]
        )
        oracle = sm[("oracle", "price_grid", "combined_cost_auc")][0]
        y = np.arange(len(rows))[::-1]
        style_axis(ax, grid="x")
        lo = min(r[1] - r[2] for r in rows) * 0.97
        for yi, (p, m, s) in zip(y, rows, strict=True):
            ax.hlines(yi, lo, m, color=GRID, linewidth=2.2, zorder=1)
            ax.errorbar(
                m,
                yi,
                xerr=s if s > 0 else None,
                fmt=mrk(p),
                color=col(p),
                markersize=8,
                elinewidth=1.2,
                capsize=3,
                zorder=3,
                markeredgecolor="white",
                markeredgewidth=0.8,
            )
            gap = (m / oracle - 1) * 100
            ax.text(
                1.02,
                yi,
                f"{br(m, 3)}" + ("" if p == "oracle" else f"  (+{br(gap, 0)}%)"),
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=8.5,
                color=col(p) if p != "fhddm_50" else "#A16207",
            )
        ax.axvline(oracle, color=col("oracle"), linewidth=1, linestyle=(0, (3, 2)), alpha=0.6)
        ax.set_xlim(lo, max(r[1] + r[2] for r in rows) * 1.02)
        ax.set_yticks(y)
        ax.set_yticklabels([lbl(r[0]) for r in rows], fontsize=8.8)
        ax.spines["left"].set_visible(False)
        ax.set_title(ds[1])
        ax.set_xlabel("AUC do custo combinado (menor é melhor)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: br(v, 2)))
    frame(
        fig,
        "Protocolo UPF · AUC do custo combinado (métrica oficial do artigo UPF)",
        "Integral trapezoidal do custo sobre 10 valores de α; entre parênteses, excesso relativo ao Oracle.",
    )
    save(fig, "01-custo/upf-auc-do-custo.svg")


def fig_wins() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), sharey=True)
    adjust(fig, header=1.8, footer=0.85, left=0.11, right=0.98, wspace=0.08)
    for ax, proto in zip(axes, ("cara", "upf"), strict=True):
        y = np.arange(len(DATASETS))[::-1]
        for yi, ds in zip(y, DATASETS, strict=True):
            wins = grid_wins(proto, cdir(proto, ds))
            left = 0.0
            for p in NO_ORACLE[proto]:
                w = wins[p] * 100
                if w <= 0:
                    continue
                ax.barh(yi, w, left=left, color=col(p), height=0.62, edgecolor="white", linewidth=1.2)
                if w >= 9:
                    ax.text(
                        left + w / 2,
                        yi,
                        f"{br(w, 0)}%",
                        ha="center",
                        va="center",
                        fontsize=8.2,
                        color=INK if p in ("frozen", "fhddm_50", "adwin_50", "kswin_50") else "white",
                        fontweight="bold",
                    )
                left += w
            ax.text(left + 2, yi, f"Σ {br(left, 0)}%", ha="left", va="center", fontsize=8, color=MUTED)
        ax.set_yticks(y)
        ax.set_yticklabels([d[1] for d in DATASETS], fontsize=10)
        ax.set_xlim(0, 260)
        ax.set_xticks([0, 50, 100, 150, 200])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}%"))
        style_axis(ax, grid="x")
        ax.spines["left"].set_visible(False)
        ax.set_title(
            f"{PROTO_LABEL[proto]} · {'99 valores de κ' if proto == 'cara' else '10 valores de α'}",
            color=PROTO_COLORS[proto],
        )
        ax.set_xlabel("Fração da grade em que a política tem o menor custo")
    legend_row(
        fig,
        ["cara", "cara_cumulative", "cara_periodic", "upf", "markov", "frozen", "adwin", "ddm"],
        0.82,
        kind="patch",
    )
    legend_row(fig, DETECTORS["upf"], 1.1, kind="patch")
    frame(
        fig,
        "Custo total · quem vence em cada ponto da grade de preços",
        "Oracle excluído; empates exatos contam para cada política "
        "empatada, por isso as somas passam de 100%.",
    )
    save(fig, "01-custo/vitorias-na-grade-de-precos.svg")


# ---------------------------------------------------------------------------
# 2. Qualidade preditiva
# ---------------------------------------------------------------------------
def fig_accuracy_by_flow() -> None:
    fig, axes = plt.subplots(2, 1, figsize=(13.0, 9.6))
    adjust(fig, header=1.55, footer=0.85, left=0.07, right=0.98, hspace=0.55)
    for ax, proto in zip(axes, ("cara", "upf"), strict=True):
        pols = POLICIES[proto]
        n = len(pols)
        w = 0.84 / n
        x = np.arange(len(DATASETS))
        style_axis(ax)
        for i, p in enumerate(pols):
            us = [unified(proto, cdir(proto, ds))[p] for ds in DATASETS]
            means = [u["acc"] for u in us]
            xi = x - 0.42 + w * (i + 0.5)
            ax.bar(
                xi,
                means,
                width=w * 0.9,
                color=col(p),
                yerr=[u["acc_sd"] for u in us],
                label=lbl(p),
                error_kw={"elinewidth": 0.7, "ecolor": INK, "capsize": 1.2},
            )
            for xx, m in zip(xi, means, strict=True):
                ax.text(xx, m + 0.012, br(m * 100, 0), ha="center", va="bottom", fontsize=6.6, color=TEXT)
        ax.set_xticks(x)
        ax.set_xticklabels([d[1] for d in DATASETS], fontsize=10)
        ax.set_ylim(0, 0.95)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{br(v * 100, 0)}%"))
        ax.set_ylabel("Acurácia média na grade")
        ax.set_title(PROTO_LABEL[proto], color=PROTO_COLORS[proto], pad=28)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1.0),
            ncol=n,
            fontsize=8.3,
            handlelength=1.2,
            columnspacing=0.9,
            frameon=False,
        )
    frame(
        fig,
        "Qualidade preditiva · acurácia média por política, fluxo e protocolo",
        "Rótulos em pontos percentuais; barras de erro = DP amostral entre seeds; média na grade de preços.",
    )
    save(fig, "02-qualidade/acuracia-por-fluxo.svg")


def _frontier(xkey: str, xlabel: str, title: str, subtitle: str, rel: str, logx: bool) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 8.4))
    adjust(fig, header=1.15, footer=0.85, left=0.07, right=0.985, hspace=0.42, wspace=0.28)
    for r_i, proto in enumerate(("cara", "upf")):
        for c_i, ds in enumerate(DATASETS):
            ax = axes[r_i, c_i]
            u = unified(proto, cdir(proto, ds))
            style_axis(ax, grid="both")
            for p in POLICIES[proto]:
                xv = max(u[p][xkey], 0.5) if logx else u[p][xkey]
                big = p in COST_AWARE[proto] or p == ORACLE[proto]
                ax.scatter(
                    xv,
                    u[p]["acc"],
                    s=95 if big else 55,
                    color=col(p),
                    marker=mrk(p),
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=3,
                )
                ax.annotate(
                    lbl(p).replace(" δ=", " ").replace(" α=", " "),
                    (xv, u[p]["acc"]),
                    xytext=(5, 3),
                    textcoords="offset points",
                    fontsize=7,
                    color=TEXT,
                )
            if logx:
                log_pct_axis(ax, "x", 0.4, 1500, sparse=True)
            else:
                ax.set_xlim(-0.03, 0.65)
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{br(v * 100, 0)}%"))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_formatter(
                FuncFormatter(lambda v, _: f"{br(v * 100, 0 if v * 100 % 1 < 1e-6 else 1)}%")
            )
            ax.margins(y=0.12)
            ax.set_title(ds[1], fontsize=10.5)
            if r_i == 1:
                ax.set_xlabel(xlabel)
            if c_i == 0:
                ax.set_ylabel("Acurácia média")
        proto_row_label(fig, axes[r_i, 0], proto)
    frame(fig, title, subtitle)
    save(fig, rel)


def fig_cost_accuracy_frontier() -> None:
    _frontier(
        "exc",
        "Excesso de custo sobre o Oracle (log)",
        "Qualidade × custo · acurácia média contra excesso de custo",
        "Canto superior esquerdo = barato e preciso. Oracle exibido em 0,5% para caber na escala log.",
        "02-qualidade/fronteira-custo-acuracia.svg",
        True,
    )


def fig_accuracy_gap_heat() -> None:
    cols = [(proto, ds) for proto in ("cara", "upf") for ds in DATASETS]
    rows = PANEL_ROWS[1:]
    vals = np.full((len(rows), len(cols)), np.nan)
    for j, (proto, ds) in enumerate(cols):
        u = unified(proto, cdir(proto, ds))
        o = u[ORACLE[proto]]["acc"]
        for i, (_, keys) in enumerate(rows):
            if proto in keys:
                vals[i, j] = (u[keys[proto]]["acc"] - o) * 100
    fig, ax = plt.subplots(figsize=(12.0, 7.9))
    adjust(fig, header=1.9, footer=0.85, left=0.13, right=0.88)
    cmap = LinearSegmentedColormap.from_list("gap", [NEG, "#FED7AA", "#F8FAFC", "#99F6E4", POS])
    norm = TwoSlopeNorm(vmin=-50, vcenter=0, vmax=12)
    im = ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, norm=norm, aspect="auto")
    for j in range(len(cols)):
        for i in range(len(rows)):
            v = vals[i, j]
            if np.isnan(v):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=PANEL, edgecolor="none"))
                ax.text(j, i, "—", ha="center", va="center", fontsize=9, color=SOFT)
                continue
            ax.text(
                j,
                i,
                f"{v:+.1f}".replace(".", ","),
                ha="center",
                va="center",
                fontsize=9,
                color="white" if v < -25 or v > 9 else INK,
            )
    _campaign_heatmap_axes(fig, ax, cols, [r[0] for r in rows], 1.05)
    cax = fig.add_axes([0.93, 0.2, 0.012, 0.55])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.set_label("Acurácia − acurácia do Oracle (p.p.)", fontsize=9)
    frame(
        fig,
        "Qualidade preditiva · diferença de acurácia para o Oracle",
        "Positivo = mais preciso que o Oracle, que minimiza custo e não erro; média na grade de preços.",
    )
    save(fig, "02-qualidade/diferenca-de-acuracia-para-o-oracle.svg")


# ---------------------------------------------------------------------------
# 3. Retreinos e esforço
# ---------------------------------------------------------------------------
def fig_retrain_rate() -> None:
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 8.4), sharex=True)
    adjust(fig, header=1.5, footer=0.85, left=0.1, right=0.985, hspace=0.38, wspace=0.62)
    for r_i, proto in enumerate(("cara", "upf")):
        for c_i, ds in enumerate(DATASETS):
            ax = axes[r_i, c_i]
            u = unified(proto, cdir(proto, ds))
            o = u[ORACLE[proto]]["rate"]
            pols = sorted(NO_ORACLE[proto], key=lambda p: u[p]["rate"])
            y = np.arange(len(pols))
            style_axis(ax, grid="x")
            ax.axvline(o, color=col("oracle"), linewidth=1.6, linestyle=(0, (3, 2)), zorder=1)
            for yi, p in zip(y, pols, strict=True):
                v = u[p]["rate"]
                ax.plot([o, v], [yi, yi], color=NEG if v > o else POS, alpha=0.35, linewidth=3, zorder=1)
                ax.scatter(
                    v, yi, color=col(p), marker=mrk(p), s=55, edgecolor="white", linewidth=0.7, zorder=3
                )
            ax.set_yticks(y)
            ax.set_yticklabels([lbl(p) for p in pols], fontsize=8.5)
            ax.spines["left"].set_visible(False)
            ax.set_xlim(-0.02, 0.6)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{br(v * 100, 0)}%"))
            ax.set_title(f"{ds[1]} · Oracle {br(o * 100, 0)}%", fontsize=10)
            if r_i == 1:
                ax.set_xlabel("Lotes online com retreino")
        proto_row_label(fig, axes[r_i, 0], proto)
    legend_row(
        fig,
        [],
        0.82,
        extra=[
            Line2D([], [], color=col("oracle"), linestyle=(0, (3, 2)), linewidth=1.6, label="Taxa do Oracle"),
            Line2D([], [], color=NEG, alpha=0.5, linewidth=3, label="retreina mais que o Oracle"),
            Line2D([], [], color=POS, alpha=0.5, linewidth=3, label="retreina menos que o Oracle"),
        ],
    )
    frame(
        fig,
        "Retreinamentos · frequência de retreino comparada à do Oracle",
        "Fração dos lotes online com retreino (75 no CARA, 8 no UPF), média na grade de preços.",
    )
    save(fig, "03-retreinos-e-esforco/taxa-de-retreino.svg")


def fig_retrain_vs_price() -> None:
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 8.4), sharex=True, sharey=True)
    adjust(fig, header=1.75, footer=0.85, left=0.08, right=0.985, hspace=0.32, wspace=0.12)
    show = {
        "cara": ["oracle_staleness", "cara", "cara_cumulative", "cara_periodic", "markov", "adwin", "ddm"],
        "upf": ["oracle", "upf", "cara", "cara_cumulative", "adwin_5", "fhddm_5", "kswin_5"],
    }
    for r_i, proto in enumerate(("cara", "upf")):
        for c_i, ds in enumerate(DATASETS):
            ax = axes[r_i, c_i]
            xs, _, _, rate = grid_excess_curve(proto, cdir(proto, ds))
            style_axis(ax)
            for p in show[proto]:
                ax.plot(
                    xs,
                    rate[p],
                    color=col(p),
                    linestyle=lsty(p),
                    linewidth=2.3 if p in (ORACLE[proto], "cara", "upf") else 1.4,
                    marker=mrk(p) if proto == "upf" else None,
                    markersize=3.5,
                )
            ax.set_yscale("symlog", linthresh=0.05)
            ax.set_ylim(-0.002, 1.05)
            ax.yaxis.set_major_locator(FixedLocator([0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{br(v * 100, 0)}%"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_title(ds[1], fontsize=10.5)
            if r_i == 1:
                ax.set_xlabel("Posição na grade (preço ÷ preço máximo)")
            if c_i == 0:
                ax.set_ylabel("Lotes online com retreino")
        proto_row_label(fig, axes[r_i, 0], proto)
    legend_row(fig, ["oracle", "cara", "cara_cumulative", "cara_periodic", "upf", "markov"], 0.82)
    legend_row(fig, ["adwin", "ddm", "adwin_5", "fhddm_5", "kswin_5"], 1.08)
    frame(
        fig,
        "Retreinamentos · frequência de retreino ao longo da grade de preços",
        "Políticas sensíveis a custo reduzem a frequência quando o preço sobe; detectores ficam constantes.",
    )
    save(fig, "03-retreinos-e-esforco/retreino-vs-preco.svg")


def fig_accuracy_retrain_frontier() -> None:
    _frontier(
        "rate",
        "Lotes online com retreino (média na grade)",
        "Qualidade × frequência · acurácia média contra taxa de retreino",
        "Mais retreinos tendem a dar mais acurácia, mas não necessariamente menor custo.",
        "03-retreinos-e-esforco/fronteira-acuracia-retreino.svg",
        False,
    )


def fig_effort() -> None:
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 8.4))
    adjust(fig, header=1.15, footer=0.85, left=0.1, right=0.985, hspace=0.45, wspace=0.8)
    for r_i, proto in enumerate(("cara", "upf")):
        for c_i, ds in enumerate(DATASETS):
            ax = axes[r_i, c_i]
            eff = training_effort(proto, cdir(proto, ds))
            pols = sorted([p for p in POLICIES[proto] if p != "frozen"], key=lambda p: eff[p][0])
            y = np.arange(len(pols))
            vals = [eff[p][0] for p in pols]
            mx = max(vals) or 1
            ax.barh(y, vals, color=[col(p) for p in pols], height=0.62)
            for yi, p in zip(y, pols, strict=True):
                ax.text(
                    eff[p][0] + mx * 0.03,
                    yi,
                    f"{br(eff[p][0], 1)} s ({br(eff[p][1], 1)})",
                    va="center",
                    fontsize=7.6,
                    color=TEXT,
                )
            ax.set_yticks(y)
            ax.set_yticklabels([lbl(p) for p in pols], fontsize=8.3)
            ax.set_xlim(0, mx * 1.65)
            style_axis(ax, grid="x")
            ax.spines["left"].set_visible(False)
            samples = next((e[2] for e in eff.values() if e[2] > 0), 0)
            ax.set_title(f"{ds[1]}\n{br(samples, 0)} amostras por treino", fontsize=9.6)
            if r_i == 1:
                ax.set_xlabel("Tempo de treino por execução (s)")
        proto_row_label(fig, axes[r_i, 0], proto)
    frame(
        fig,
        "Esforço computacional · tempo de treino acumulado por execução",
        "CARA: Random Forest no κ mediano · UPF: XGBoost no regime "
        "barato · entre parênteses, retreinos por execução.",
    )
    save(fig, "03-retreinos-e-esforco/esforco-de-treino.svg")


# ---------------------------------------------------------------------------
# 4. Detecção de drift
# ---------------------------------------------------------------------------
FAM_MARKER = {"adwin": "^", "ddm": "v", "fhddm": "D", "kswin": "s"}


def fig_detector_landscape() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.0))
    adjust(fig, header=1.8, footer=0.85, left=0.07, right=0.98, wspace=0.25)
    ax = axes[0]
    style_axis(ax, grid="both")
    for proto in ("cara", "upf"):
        for k, ds in enumerate(DATASETS):
            u = unified(proto, cdir(proto, ds))
            for p in DETECTORS[proto]:
                ax.scatter(
                    u[p]["rate"],
                    u[p]["exc"],
                    s=70,
                    marker=FAM_MARKER[p.split("_")[0]],
                    facecolor=DS_COLORS[k] if proto == "cara" else "white",
                    edgecolor=DS_COLORS[k],
                    linewidth=1.6,
                    zorder=3,
                )
            ref = "cara" if proto == "cara" else "upf"
            ax.scatter(
                u[ref]["rate"],
                max(u[ref]["exc"], 0.5),
                s=46,
                marker="o",
                facecolor=SOFT,
                edgecolor="white",
                zorder=2,
            )
    log_pct_axis(ax, "y", 0.5, 1000)
    ax.set_xlim(-0.02, 0.6)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{br(v * 100, 0)}%"))
    ax.set_xlabel("Lotes online com retreino (alarmes)")
    ax.set_ylabel("Excesso de custo sobre o Oracle (log)")
    ax.set_title("Mais alarmes, mais custo")
    ax = axes[1]
    style_axis(ax, grid="both")
    for proto in ("cara", "upf"):
        for k, ds in enumerate(DATASETS):
            u = unified(proto, cdir(proto, ds))
            ref = min(COST_AWARE[proto], key=lambda p: u[p]["exc"])
            for p in DETECTORS[proto]:
                ratio = (1 + u[p]["exc"] / 100) / (1 + u[ref]["exc"] / 100)
                ax.scatter(
                    (u[p]["acc"] - u[ref]["acc"]) * 100,
                    ratio,
                    s=70,
                    marker=FAM_MARKER[p.split("_")[0]],
                    facecolor=DS_COLORS[k] if proto == "cara" else "white",
                    edgecolor=DS_COLORS[k],
                    linewidth=1.6,
                    zorder=3,
                )
    ax.axvline(0, color=SOFT, linewidth=1)
    ax.axhline(1, color=SOFT, linewidth=1)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([0.8, 1, 1.5, 2, 3, 5]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{br(v, 1)}×"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Acurácia do detector − acurácia da melhor política sensível a custo (p.p.)")
    ax.set_ylabel("Custo do detector ÷ custo da melhor política sensível a custo")
    ax.set_title("O que o detector ganha em acurácia e quanto paga")
    ax.text(
        0.98,
        0.97,
        "nenhum detector fica abaixo de 1×:\nsempre mais caro que a melhor política sensível a custo",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color=MUTED,
    )
    extra = [
        Line2D([], [], color=c, marker="o", linestyle="", markersize=7, label=d[1])
        for c, d in zip(DS_COLORS, DATASETS, strict=True)
    ]
    extra2 = [
        Line2D([], [], color=SOFT, marker=m, linestyle="", markersize=7, label=n)
        for n, m in (("ADWIN", "^"), ("DDM", "v"), ("FHDDM", "D"), ("KSWIN", "s"))
    ]
    extra2 += [
        Line2D(
            [],
            [],
            color=INK,
            marker="o",
            markerfacecolor=INK,
            linestyle="",
            markersize=6,
            label="cheio = CARA",
        ),
        Line2D(
            [],
            [],
            color=INK,
            marker="o",
            markerfacecolor="white",
            linestyle="",
            markersize=6,
            label="vazado = UPF",
        ),
        Line2D(
            [],
            [],
            color=SOFT,
            marker="o",
            linestyle="",
            markersize=7,
            label="cinza = CARA-T (CARA) / UPF (UPF)",
        ),
    ]
    legend_row(fig, [], 0.82, extra=extra)
    legend_row(fig, [], 1.08, extra=extra2)
    frame(
        fig,
        "Detecção de drift · as oito configurações de detector nas oito campanhas",
        "Métricas médias na grade de preços; a melhor política "
        "sensível a custo é escolhida em cada campanha.",
    )
    save(fig, "04-drift/panorama-dos-detectores.svg")


def fig_drift_overprice() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0))
    adjust(fig, header=1.5, footer=0.85, left=0.08, right=0.98, wspace=0.22)
    ax = axes[0]
    style_axis(ax)
    for k, ds in enumerate(DATASETS):
        ks, cur = grid_curve(ds[2], "kappa", "strategy_cost")
        best_ca = np.min(np.vstack([cur[p] for p in COST_AWARE["cara"]]), axis=0)
        ax.plot(ks / ks.max(), cur["adwin"] / best_ca, color=DS_COLORS[k], linewidth=2.0)
        ax.plot(ks / ks.max(), cur["ddm"] / best_ca, color=DS_COLORS[k], linewidth=1.4, linestyle=(0, (3, 2)))
    ax.axhline(1, color=SOFT, linewidth=1)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([0.8, 1, 2, 5, 10, 20, 40]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{br(v, 1)}×" if v < 10 else f"{br(v, 0)}×"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title("CARA · ADWIN (—) e DDM (- -) vs. melhor variante CARA", fontsize=10.5)
    ax.set_xlabel("Posição na grade (κ ÷ κ máximo)")
    ax.set_ylabel("Razão de custo (log)")
    ax = axes[1]
    style_axis(ax)
    for k, ds in enumerate(DATASETS):
        al, cur = grid_curve(ds[3], "alpha", "cost")
        best_ca = np.min(np.vstack([cur[p] for p in COST_AWARE["upf"]]), axis=0)
        det = np.min(np.vstack([cur[p] for p in DETECTORS["upf"]]), axis=0)
        ax.plot(al / al.max(), det / best_ca, color=DS_COLORS[k], linewidth=2.0, marker="o", markersize=3.5)
    ax.axhline(1, color=SOFT, linewidth=1)
    ax.set_title("UPF · melhor detector vs. melhor política sensível a custo", fontsize=10.5)
    ax.set_xlabel("Posição na grade (α ÷ α máximo)")
    ax.set_ylabel("Razão de custo")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{br(v, 2)}×"))
    legend_row(
        fig,
        [],
        0.82,
        extra=[
            Line2D([], [], color=c, linewidth=2.2, label=d[1])
            for c, d in zip(DS_COLORS, DATASETS, strict=True)
        ],
    )
    frame(
        fig,
        "Detecção de drift · custo relativo à medida que o retreino encarece",
        "Razão < 1: o detector é mais barato que a melhor política sensível a custo naquele preço.",
    )
    save(fig, "04-drift/razao-de-custo-vs-preco.svg")


def fig_drift_timeline() -> None:
    fig, axes = plt.subplots(4, 1, figsize=(11.0, 10.5), sharex=True)
    adjust(fig, header=1.5, footer=0.85, left=0.08, right=0.98, hspace=0.4)
    for ax, ds in zip(axes, DATASETS, strict=True):
        ser = batch_series(ds[2])
        style_axis(ax)
        b, a, _ = ser["frozen"]
        ax.plot(b, _smooth(a), color=col("frozen"), linestyle=lsty("frozen"), linewidth=1.4)
        for p, yoff in (("adwin", 1.0), ("ddm", 0.0)):
            b, a, r = ser[p]
            ax.plot(b, _smooth(a), color=col(p), linewidth=1.8)
            m = r >= 0.5
            ax.scatter(
                b[m],
                np.full(m.sum(), 0.02 + 0.045 * yoff),
                transform=ax.get_xaxis_transform(),
                marker="|",
                s=90,
                color=col(p),
                linewidth=2,
            )
        b, a, r = ser["cara"]
        m = r >= 0.5
        ax.scatter(
            b[m],
            np.full(m.sum(), 0.115),
            transform=ax.get_xaxis_transform(),
            marker="|",
            s=90,
            color=col("cara"),
            linewidth=2,
        )
        ax.set_title(ds[1])
        ax.set_ylabel("Acurácia")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: br(v, 2)))
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - (hi - lo) * 0.25, hi)
    axes[-1].set_xlabel("Lote do fluxo")
    legend_row(
        fig,
        ["frozen", "adwin", "ddm"],
        0.82,
        extra=[
            Line2D(
                [],
                [],
                marker="|",
                color=col("adwin"),
                linestyle="",
                markersize=10,
                markeredgewidth=2,
                label="Alarme/retreino ADWIN",
            ),
            Line2D(
                [],
                [],
                marker="|",
                color=col("ddm"),
                linestyle="",
                markersize=10,
                markeredgewidth=2,
                label="Alarme/retreino DDM",
            ),
            Line2D(
                [],
                [],
                marker="|",
                color=col("cara"),
                linestyle="",
                markersize=10,
                markeredgewidth=2,
                label="Retreino CARA-T",
            ),
        ],
    )
    frame(
        fig,
        "Detecção de drift · alarmes de ADWIN e DDM ao longo do fluxo (protocolo CARA)",
        "Traços na base: lotes com retreino em ≥ 2 de 3 seeds; curvas suavizadas (5 lotes), κ mediano.",
    )
    save(fig, "04-drift/alarmes-ao-longo-do-fluxo-cara.svg")


def _raster(ax, ser, pols, xlim, note_x) -> None:
    style_axis(ax, grid="x")
    for i, p in enumerate(pols[::-1]):
        b, _, r = ser[p]
        ax.axhline(i, color=GRID, linewidth=0.8, zorder=0)
        m = r > 0
        if not m.any():
            ax.text(note_x, i, "sem retreinos", ha="center", va="center", fontsize=7.8, color=SOFT)
            continue
        ax.scatter(
            b[m],
            np.full(m.sum(), i),
            s=18 + 70 * r[m],
            color=col(p),
            alpha=0.35 + 0.65 * r[m],
            marker="o",
            linewidth=0,
            zorder=2,
        )
    ax.set_yticks(range(len(pols)))
    ax.set_yticklabels([lbl(p) for p in pols[::-1]], fontsize=8.5)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(*xlim)


def fig_upf_decision_map() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.4))
    adjust(fig, header=1.5, footer=0.85, left=0.12, right=0.98, hspace=0.42, wspace=0.3)
    for ax, ds in zip(axes.flat, DATASETS, strict=True):
        _raster(ax, batch_series(ds[3], regime="low"), UPF_POLICIES, (6.5, 14.5), 10.5)
        ax.set_xticks(range(7, 15))
        ax.set_title(ds[1])
        ax.set_xlabel("Lote online")
    legend_row(
        fig,
        [],
        0.82,
        extra=[
            Line2D(
                [],
                [],
                marker="o",
                color=SOFT,
                linestyle="",
                markersize=4,
                alpha=0.5,
                label="Retreino em 1 de 3 seeds",
            ),
            Line2D(
                [], [], marker="o", color=SOFT, linestyle="", markersize=9, label="Retreino em 3 de 3 seeds"
            ),
        ],
    )
    frame(
        fig,
        "Detecção de drift · decisões de retreino por lote (protocolo UPF, regime barato)",
        "Tamanho e opacidade = fração das seeds que retreinaram no "
        "lote; cada seed observa uma janela diferente.",
    )
    save(fig, "04-drift/decisoes-por-lote-upf.svg")


def fig_detector_variants() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 4.9))
    adjust(fig, header=1.5, footer=0.85, left=0.07, right=0.98, wspace=0.32)
    fams = [("adwin", "ADWIN"), ("fhddm", "FHDDM"), ("kswin", "KSWIN")]
    metrics = [
        ("ret", "Retreinos (média na grade α)"),
        ("acc", "Acurácia média"),
        ("exc", "Excesso de custo"),
    ]
    for ax, (metric, title) in zip(axes, metrics, strict=True):
        style_axis(ax)
        x = np.arange(len(fams))
        for k, ds in enumerate(DATASETS):
            u = unified("upf", ds[3])
            v5 = [u[f"{f}_5"][metric] for f, _ in fams]
            v50 = [u[f"{f}_50"][metric] for f, _ in fams]
            xo = x + (k - 1.5) * 0.17
            for xi, a, b in zip(xo, v5, v50, strict=True):
                ax.annotate(
                    "",
                    xy=(xi, b),
                    xytext=(xi, a),
                    arrowprops={"arrowstyle": "-|>", "color": DS_COLORS[k], "lw": 1.6, "mutation_scale": 9},
                )
            ax.scatter(xo, v5, s=26, color="white", edgecolor=DS_COLORS[k], linewidth=1.5, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([n for _, n in fams])
        ax.set_title(title, fontsize=10.5)
        ax.margins(y=0.15)
        if metric == "acc":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{br(v * 100, 0)}%"))
        elif metric == "exc":
            ax.yaxis.set_major_formatter(FuncFormatter(pct_fmt))
        else:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: br(v, 1)))
    legend_row(
        fig,
        [],
        0.82,
        extra=[
            Line2D([], [], color=c, linewidth=2, label=d[1]) for c, d in zip(DS_COLORS, DATASETS, strict=True)
        ]
        + [
            Line2D(
                [],
                [],
                marker="o",
                markerfacecolor="white",
                markeredgecolor=SOFT,
                linestyle="",
                label="Círculo = sensibilidade 0,05 · ponta da seta = 0,50",
            )
        ],
    )
    frame(
        fig,
        "Detecção de drift · efeito de aumentar a sensibilidade (protocolo UPF)",
        "Seta: mudança de δ/α = 0,05 para 0,50; mais alarmes elevam a acurácia e o custo.",
    )
    save(fig, "04-drift/sensibilidade-dos-detectores.svg")


# ---------------------------------------------------------------------------
# 5. Preço e regimes
# ---------------------------------------------------------------------------
def fig_excess_vs_price() -> None:
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 8.4), sharex=True)
    adjust(fig, header=1.75, footer=0.85, left=0.08, right=0.985, hspace=0.32, wspace=0.2)
    show = {
        "cara": NO_ORACLE["cara"],
        "upf": ["upf", "cara", "cara_cumulative", "cara_periodic", "adwin_5", "fhddm_5", "kswin_5"],
    }
    for r_i, proto in enumerate(("cara", "upf")):
        for c_i, ds in enumerate(DATASETS):
            ax = axes[r_i, c_i]
            xs, _, exc, _ = grid_excess_curve(proto, cdir(proto, ds))
            style_axis(ax)
            for p in show[proto]:
                key = p in ("cara", "upf")
                ax.plot(
                    xs,
                    np.maximum(exc[p], 0.1),
                    color=col(p),
                    linestyle=lsty(p),
                    linewidth=2.4 if key else 1.4,
                    zorder=3 if key else 2,
                    marker=mrk(p) if proto == "upf" else None,
                    markersize=3.5,
                )
            log_pct_axis(ax, "y", 0.1, 5000 if proto == "cara" else 300)
            ax.set_title(ds[1], fontsize=10.5)
            if r_i == 1:
                ax.set_xlabel("Posição na grade (preço ÷ preço máximo)")
            if c_i == 0:
                ax.set_ylabel("Excesso sobre o Oracle (log)")
        proto_row_label(fig, axes[r_i, 0], proto)
    legend_row(fig, ["cara", "cara_cumulative", "cara_periodic", "upf", "markov", "frozen"], 0.82)
    legend_row(fig, ["adwin", "ddm", "adwin_5", "fhddm_5", "kswin_5"], 1.08)
    frame(
        fig,
        "Preço do retreino · excesso de custo ao longo da grade",
        "Valores nulos exibidos em 0,1%; no UPF, só os detectores com sensibilidade 0,05, para legibilidade.",
    )
    save(fig, "05-precos-e-regimes/excesso-vs-preco.svg")


def fig_regimes(metric: str, rel: str, title: str, subtitle: str, xlabel: str) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 8.6))
    adjust(fig, header=1.5, footer=0.85, left=0.1, right=0.985, hspace=0.42, wspace=0.62)
    for r_i, proto in enumerate(("cara", "upf")):
        for c_i, ds in enumerate(DATASETS):
            ax = axes[r_i, c_i]
            d = cdir(proto, ds)
            lo = regime_point(proto, d, "low")
            hi = regime_point(proto, d, "high")
            pols = NO_ORACLE[proto] if metric == "exc" else POLICIES[proto]
            pols = sorted(pols, key=lambda p: lo[p][metric])
            y = np.arange(len(pols))[::-1]
            style_axis(ax, grid="x")
            for yi, p in zip(y, pols, strict=True):
                a, b = lo[p][metric], hi[p][metric]
                if metric == "exc":
                    a, b = max(a, 0.5), max(b, 0.5)
                ax.plot([a, b], [yi, yi], color=GRID, linewidth=3, zorder=1)
                ax.scatter(a, yi, s=40, color=POS, zorder=3, edgecolor="white", linewidth=0.7)
                ax.scatter(b, yi, s=40, color=NEG, zorder=3, edgecolor="white", linewidth=0.7)
            ax.set_yticks(y)
            ax.set_yticklabels([lbl(p) for p in pols], fontsize=8.3)
            for t, p in zip(ax.get_yticklabels(), pols, strict=True):
                if p in COST_AWARE[proto] or p == ORACLE[proto]:
                    t.set_color(col(p))
                    t.set_fontweight("bold")
            ax.spines["left"].set_visible(False)
            if metric == "exc":
                log_pct_axis(ax, "x", 0.5, 3000, sparse=True)
            else:
                ax.set_xlim(-0.03, 1.05)
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{br(v * 100, 0)}%"))
            ax.set_title(ds[1], fontsize=10.5)
            if r_i == 1:
                ax.set_xlabel(xlabel)
        proto_row_label(fig, axes[r_i, 0], proto)
    legend_row(
        fig,
        [],
        0.82,
        extra=[
            Line2D(
                [],
                [],
                marker="o",
                color=POS,
                linestyle="",
                markersize=7,
                label="Regime barato (10% do preço máximo)",
            ),
            Line2D(
                [],
                [],
                marker="o",
                color=NEG,
                linestyle="",
                markersize=7,
                label="Regime caro (90% do preço máximo)",
            ),
        ],
    )
    frame(fig, title, subtitle)
    save(fig, rel)


def fig_upf_cost_vs_alpha() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.8))
    adjust(fig, header=1.8, footer=0.85, left=0.08, right=0.98, hspace=0.42, wspace=0.2)
    for ax, ds in zip(axes.flat, DATASETS, strict=True):
        al, cur = grid_curve(ds[3], "alpha", "cost")
        style_axis(ax)
        for p in UPF_POLICIES:
            ax.plot(
                al,
                cur[p],
                color=col(p),
                linestyle=lsty(p),
                marker=mrk(p),
                markersize=4,
                linewidth=2.4 if p in ("upf", "oracle") else 1.3,
                zorder=4 if p in ("upf", "oracle") else 2,
            )
        ax.set_title(ds[1])
        ax.set_xlabel("Preço de retreinamento α")
        ax.set_ylabel("Custo combinado")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: br(v, 2)))
    legend_row(fig, UPF_POLICIES[:6], 0.82, ncol=6)
    legend_row(fig, UPF_POLICIES[6:], 1.1, ncol=5)
    frame(
        fig,
        "Protocolo UPF · custo combinado em função de α (valores absolutos)",
        "Custo = erro acumulado nos 8 lotes online + α × retreinos; a "
        "inclinação de cada reta é o nº de retreinos.",
    )
    save(fig, "05-precos-e-regimes/upf-custo-vs-alpha.svg")


# ---------------------------------------------------------------------------
# 6. Evolução temporal e obsolescência
# ---------------------------------------------------------------------------
def fig_trajectories_cara() -> None:
    fig, axes = plt.subplots(4, 1, figsize=(11.0, 11.5), sharex=True)
    adjust(fig, header=1.5, footer=0.85, left=0.08, right=0.98, hspace=0.38)
    pols = ["frozen", "markov", "adwin", "ddm", "cara", "oracle_staleness"]
    for ax, ds in zip(axes, DATASETS, strict=True):
        ser = batch_series(ds[2])
        style_axis(ax)
        for p in pols:
            b, a, _ = ser[p]
            ax.plot(
                b,
                _smooth(a),
                color=col(p),
                linestyle=lsty(p),
                linewidth=2.4 if p == "cara" else 1.5,
                zorder=3 if p == "cara" else 2,
            )
        b, a, r = ser["cara"]
        hits = r >= 0.5
        ax.scatter(
            b[hits],
            _smooth(a)[hits],
            s=46,
            marker="D",
            facecolor="white",
            edgecolor=col("cara"),
            linewidth=1.6,
            zorder=4,
        )
        ax.set_title(ds[1])
        ax.set_ylabel("Acurácia por lote")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: br(v, 2)))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    axes[-1].set_xlabel("Lote do fluxo (25 a 99 = fase online)")
    legend_row(
        fig,
        pols,
        0.82,
        extra=[
            Line2D(
                [],
                [],
                marker="D",
                markerfacecolor="white",
                markeredgecolor=col("cara"),
                linestyle="",
                markersize=7,
                label="Retreino CARA-T (≥ 2 de 3 seeds)",
            ),
        ],
    )
    frame(
        fig,
        "Evolução temporal · acurácia ao longo do fluxo (protocolo CARA, κ mediano)",
        "Média das 3 seeds, suavizada por média móvel de 5 lotes; "
        "trajetórias registradas no 50º valor da grade κ.",
    )
    save(fig, "06-evolucao/trajetorias-cara.svg")


def fig_trajectories_upf() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6))
    adjust(fig, header=1.8, footer=0.85, left=0.08, right=0.98, hspace=0.42, wspace=0.2)
    pols = ["oracle", "upf", "cara", "cara_periodic", "adwin_5", "fhddm_5", "kswin_5"]
    for ax, ds in zip(axes.flat, DATASETS, strict=True):
        ser = batch_series(ds[3], regime="low")
        style_axis(ax)
        for p in pols:
            b, a, _ = ser[p]
            ax.plot(
                b,
                a,
                color=col(p),
                linestyle=lsty(p),
                linewidth=2.3 if p in ("upf", "oracle") else 1.4,
                marker=mrk(p),
                markersize=4.5,
                zorder=3 if p in ("upf", "oracle") else 2,
            )
        ax.set_title(ds[1])
        ax.set_xlabel("Lote online (7 a 14)")
        ax.set_ylabel("Acurácia no lote")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: br(v, 2)))
    legend_row(fig, pols[:4], 0.82, ncol=4)
    legend_row(fig, pols[4:], 1.1, ncol=3)
    frame(
        fig,
        "Evolução temporal · acurácia por lote (protocolo UPF, regime barato)",
        "Média das 3 seeds; cada seed observa uma janela contígua diferente do fluxo (15 lotes).",
    )
    save(fig, "06-evolucao/trajetorias-upf.svg")


def fig_gain_vs_frozen() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6))
    adjust(fig, header=1.5, footer=0.85, left=0.08, right=0.98, hspace=0.42, wspace=0.2)
    pols = ["markov", "adwin", "ddm", "cara", "oracle_staleness"]
    for ax, ds in zip(axes.flat, DATASETS, strict=True):
        ser = batch_series(ds[2])
        _, af, _ = ser["frozen"]
        style_axis(ax)
        ax.axhline(0, color=SOFT, linewidth=1.0)
        for p in pols:
            b, a, _ = ser[p]
            ax.plot(
                b,
                _smooth((a - af) * 100),
                color=col(p),
                linestyle=lsty(p),
                linewidth=2.3 if p == "cara" else 1.5,
            )
        b, a, _ = ser["cara"]
        g = _smooth((a - af) * 100)
        ax.fill_between(b, 0, g, where=g >= 0, color=POS, alpha=0.10, linewidth=0)
        ax.fill_between(b, 0, g, where=g < 0, color=NEG, alpha=0.12, linewidth=0)
        ax.set_title(ds[1])
        ax.set_xlabel("Lote do fluxo")
        ax.set_ylabel("Δ acurácia vs. Congelado (p.p.)")
    legend_row(
        fig,
        pols,
        0.82,
        extra=[
            Patch(facecolor=POS, alpha=0.25, label="CARA-T acima do Congelado"),
            Patch(facecolor=NEG, alpha=0.25, label="CARA-T abaixo"),
        ],
    )
    frame(
        fig,
        "Evolução temporal · ganho de acurácia sobre o modelo congelado (protocolo CARA)",
        "Diferença lote a lote (média das seeds, média móvel de 5 lotes) no κ mediano.",
    )
    save(fig, "06-evolucao/ganho-sobre-congelado-cara.svg")


def segment_matrix(directory: str, pols: list[str], n_seg: int = 5):
    ser = batch_series(directory)
    b = ser["frozen"][0]
    chunks = np.array_split(np.arange(len(b)), n_seg)
    fro = np.array([ser["frozen"][1][c].mean() * 100 for c in chunks])
    mat = np.array([[ser[p][1][c].mean() * 100 - fro[j] for j, c in enumerate(chunks)] for p in pols])
    bounds = [(int(b[c[0]]), int(b[c[-1]])) for c in chunks]
    return mat, fro, bounds


SEG_POLICIES = ["oracle_staleness", "cara", "cara_cumulative", "cara_periodic", "markov", "adwin", "ddm"]


def fig_segments() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.8))
    adjust(fig, header=1.15, footer=0.85, left=0.11, right=0.9, hspace=0.45, wspace=0.42)
    cmap = LinearSegmentedColormap.from_list("div", [NEG, "#FFF7ED", "#F8FAFC", "#ECFEFF", POS])
    norm = TwoSlopeNorm(vmin=-40, vcenter=0, vmax=60)
    im = None
    for ax, ds in zip(axes.flat, DATASETS, strict=True):
        mat, fro, bounds = segment_matrix(ds[2], SEG_POLICIES)
        im = ax.imshow(np.vstack([np.zeros(len(fro)), mat]), cmap=cmap, norm=norm, aspect="auto")
        for j, f in enumerate(fro):
            ax.text(
                j, 0, f"{br(f, 1)}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color=INK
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
                    fontsize=8.3,
                    color="white" if abs(v) > 30 else INK,
                )
        ax.set_yticks(range(len(SEG_POLICIES) + 1))
        ax.set_yticklabels(["Congelado (abs.)"] + [lbl(p) for p in SEG_POLICIES], fontsize=8.8)
        ax.set_xticks(range(len(bounds)))
        ax.set_xticklabels([f"{a}–{b}" for a, b in bounds], fontsize=8.5)
        ax.set_xticks(np.arange(-0.5, len(bounds)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(SEG_POLICIES) + 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(ds[1])
        ax.set_xlabel("Segmento do fluxo (lotes)")
    cax = fig.add_axes([0.925, 0.2, 0.014, 0.6])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.set_label("Δ acurácia vs. Congelado (p.p.)", fontsize=9)
    frame(
        fig,
        "Evolução temporal · ganho por segmento do fluxo (protocolo CARA)",
        "Primeira linha: acurácia absoluta do Congelado; demais: "
        "diferença em p.p. (κ mediano, média das seeds).",
    )
    save(fig, "06-evolucao/ganho-por-segmento-cara.svg")


def fig_retrain_raster_cara() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.4))
    adjust(fig, header=1.5, footer=0.85, left=0.1, right=0.98, hspace=0.42, wspace=0.18)
    for ax, ds in zip(axes.flat, DATASETS, strict=True):
        _raster(ax, batch_series(ds[2]), SEG_POLICIES, (24, 100), 62)
        ax.set_title(ds[1])
        ax.set_xlabel("Lote do fluxo")
    legend_row(
        fig,
        [],
        0.82,
        extra=[
            Line2D(
                [],
                [],
                marker="o",
                color=SOFT,
                linestyle="",
                markersize=4,
                alpha=0.5,
                label="Retreino em 1 de 3 seeds",
            ),
            Line2D(
                [], [], marker="o", color=SOFT, linestyle="", markersize=9, label="Retreino em 3 de 3 seeds"
            ),
        ],
    )
    frame(
        fig,
        "Evolução temporal · quando cada política retreina (protocolo CARA, κ mediano)",
        "Tamanho e opacidade = fração das seeds que retreinaram naquele lote.",
    )
    save(fig, "06-evolucao/mapa-de-retreinos-cara.svg")


def fig_staleness_error() -> None:
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 8.4))
    adjust(fig, header=1.5, footer=0.85, left=0.07, right=0.985, hspace=0.42, wspace=0.25)
    show = {"cara": ["frozen", "markov", "cara", "adwin"], "upf": ["upf", "cara", "adwin_5", "kswin_5"]}
    for r_i, proto in enumerate(("cara", "upf")):
        for c_i, ds in enumerate(DATASETS):
            ax = axes[r_i, c_i]
            d = cdir(proto, ds)
            style_axis(ax, grid="both")
            for p in show[proto]:
                s, e = [], []
                for r in batch_rows(d):
                    if r["policy"] == p and int(r["model_age"]) > 0:
                        s.append(float(r["staleness"]))
                        e.append(float(r["error"]))
                ax.scatter(
                    s,
                    e,
                    s=10 if proto == "cara" else 24,
                    color=col(p),
                    alpha=0.35 if proto == "cara" else 0.65,
                    linewidth=0,
                    marker=mrk(p),
                )
            rho, _, n = staleness_stats(d)
            ax.text(
                0.97,
                0.05,
                f"ρ = {br(rho, 2)}\nn = {br(n, 0)}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.3,
                color=INK,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": PANEL, "edgecolor": GRID},
            )
            ax.set_title(ds[1], fontsize=10.5)
            if r_i == 1:
                ax.set_xlabel("Obsolescência estimada")
            if c_i == 0:
                ax.set_ylabel("Erro no lote")
        proto_row_label(fig, axes[r_i, 0], proto)
    legend_row(fig, ["frozen", "markov", "cara", "adwin", "upf", "adwin_5", "kswin_5"], 0.82, kind="marker")
    frame(
        fig,
        "Evolução temporal · obsolescência estimada × erro observado",
        "Lotes com modelo de idade > 0 (ρ sobre todas as políticas); CARA: escala relativa, κ mediano · "
        "UPF: escala absoluta, regime barato.",
    )
    save(fig, "06-evolucao/obsolescencia-vs-erro.svg")


# ---------------------------------------------------------------------------
# 7. Comparação com os artigos de referência
# ---------------------------------------------------------------------------
def paper_table() -> list[dict]:
    rows = []
    for proto, dname, dlabel in [
        ("CARA (2024)", "cara-electricity", "Electricity"),
        ("CARA (2024)", "cara-airlines", "Airlines"),
        ("UPF (2025)", "upf-electricity", "Electricity"),
        ("UPF (2025)", "upf-airlines", "Airlines"),
    ]:
        for r in paper_rows(dname):
            pub = float(r["published_value"])
            obs = float(r["observed_mean"])
            rows.append(
                {
                    "paper": proto,
                    "dataset": dlabel,
                    "policy": r["policy"],
                    "metric": r["metric"],
                    "regime": r["regime"],
                    "published": pub,
                    "observed": obs,
                    "observed_std": float(r["observed_std"] or 0.0),
                    "rel_diff": (obs - pub) / pub * 100 if pub != 0 else None,
                }
            )
    return rows


def paper_concordance() -> list[tuple]:
    rows = paper_table()
    out = []
    for paper, metric in [
        ("CARA (2024)", "strategy_scpe"),
        ("CARA (2024)", "average_accuracy"),
        ("CARA (2024)", "retrains"),
        ("UPF (2025)", "combined_cost_auc"),
    ]:
        for dlabel in ("Electricity", "Airlines"):
            sel = [
                x
                for x in rows
                if x["paper"] == paper
                and x["metric"] == metric
                and x["regime"] == "price_grid"
                and x["dataset"] == dlabel
            ]
            if len(sel) < 3:
                continue
            rho, _ = spearmanr([x["published"] for x in sel], [x["observed"] for x in sel])
            mape = np.mean([abs(x["rel_diff"]) for x in sel if x["rel_diff"] is not None])
            out.append((paper, dlabel, metric, len(sel), float(rho), float(mape)))
    return out


def fig_paper_dumbbells() -> None:
    rows = paper_table()
    specs = [
        ("CARA (2024)", "strategy_scpe", "SCPE (%)", True),
        ("CARA (2024)", "average_accuracy", "Acurácia média", False),
        ("CARA (2024)", "retrains", "Retreinamentos", False),
        ("UPF (2025)", "combined_cost_auc", "AUC do custo combinado", False),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(13.0, 8.2))
    adjust(fig, header=1.5, footer=0.85, left=0.09, right=0.985, hspace=0.38, wspace=0.55)
    for c, (paper, metric, xlabel, logx) in enumerate(specs):
        for r_i, dlabel in enumerate(["Electricity", "Airlines"]):
            ax = axes[r_i, c]
            sel = sorted(
                [
                    x
                    for x in rows
                    if x["paper"] == paper
                    and x["metric"] == metric
                    and x["regime"] == "price_grid"
                    and x["dataset"] == dlabel
                ],
                key=lambda x: x["published"],
            )
            y = np.arange(len(sel))
            style_axis(ax, grid="x")
            for yi, x in zip(y, sel, strict=True):
                ax.plot([x["published"], x["observed"]], [yi, yi], color=GRID, linewidth=3, zorder=1)
                ax.scatter(
                    x["published"], yi, s=46, facecolor="white", edgecolor=INK, linewidth=1.4, zorder=3
                )
                ax.scatter(
                    x["observed"],
                    yi,
                    s=46,
                    color=col(x["policy"]),
                    edgecolor="white",
                    linewidth=0.7,
                    zorder=4,
                )
            ax.set_yticks(y)
            ax.set_yticklabels([lbl(x["policy"]) for x in sel], fontsize=8.5)
            ax.spines["left"].set_visible(False)
            if logx:
                ax.set_xscale("log")
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: br(v, 0)))
                ax.xaxis.set_minor_formatter(NullFormatter())
            else:
                ax.xaxis.set_major_locator(MaxNLocator(4))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: br(v, 2) if v < 5 else br(v, 0)))
            ax.set_title(f"{paper} · {dlabel}", fontsize=10)
            ax.set_xlabel(xlabel, fontsize=9)
    legend_row(
        fig,
        [],
        0.82,
        extra=[
            Line2D(
                [],
                [],
                marker="o",
                markerfacecolor="white",
                markeredgecolor=INK,
                linestyle="",
                markersize=7,
                label="Valor publicado no artigo",
            ),
            Line2D(
                [],
                [],
                marker="o",
                color=ACCENT,
                linestyle="",
                markersize=7,
                label="Valor observado nesta execução (cor da política)",
            ),
        ],
    )
    frame(
        fig,
        "Artigos de referência · valores publicados × observados",
        "Electricity e Airlines, grade completa de preços; média de 3 seeds para os valores observados.",
    )
    save(fig, "07-artigos/publicado-vs-observado.svg")


def fig_paper_scatter() -> None:
    rows = paper_table()
    conc = {(p, d, m): (rho, mape) for p, d, m, _, rho, mape in paper_concordance()}
    specs = [
        ("CARA (2024)", "strategy_scpe", "SCPE (%) · log", True),
        ("CARA (2024)", "average_accuracy", "Acurácia média", False),
        ("CARA (2024)", "retrains", "Retreinamentos · log", True),
        ("UPF (2025)", "combined_cost_auc", "AUC do custo combinado", False),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 4.8))
    adjust(fig, header=1.5, footer=0.85, left=0.05, right=0.99, wspace=0.32)
    for ax, (paper, metric, title, logx) in zip(axes, specs, strict=True):
        style_axis(ax, grid="both")
        allv = []
        for dlabel, mk in (("Electricity", "o"), ("Airlines", "s")):
            sel = [
                x
                for x in rows
                if x["paper"] == paper
                and x["metric"] == metric
                and x["regime"] == "price_grid"
                and x["dataset"] == dlabel
                and (not logx or (x["published"] > 0 and x["observed"] > 0))
            ]
            for x in sel:
                ax.scatter(
                    x["published"],
                    x["observed"],
                    s=46,
                    marker=mk,
                    color=col(x["policy"]),
                    edgecolor="white",
                    linewidth=0.7,
                    zorder=3,
                )
                allv += [x["published"], x["observed"]]
        lo, hi = min(allv), max(allv)
        pad = (hi / lo) ** 0.08 if logx else (hi - lo) * 0.08
        lims = (lo / pad, hi * pad) if logx else (lo - pad, hi + pad)
        ax.plot(lims, lims, color=SOFT, linewidth=1, linestyle=(0, (3, 2)), zorder=1)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        if logx:
            ax.set_xscale("log")
            ax.set_yscale("log")
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_formatter(FuncFormatter(lambda v, _: br(v, 0)))
                axis.set_minor_formatter(NullFormatter())
        txt = "\n".join(
            f"{d}: ρ = {br(conc[(paper, d, metric)][0], 2)} · |Δ| = {br(conc[(paper, d, metric)][1], 1)}%"
            for d in ("Electricity", "Airlines")
            if (paper, d, metric) in conc
        )
        ax.text(
            0.03,
            0.97,
            txt,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.6,
            color=INK,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": PANEL, "edgecolor": GRID},
        )
        ax.set_title(f"{paper} · {title}", fontsize=9.8)
        ax.set_xlabel("Publicado", fontsize=9)
        ax.set_ylabel("Observado", fontsize=9)
    legend_row(
        fig,
        [],
        0.82,
        extra=[
            Line2D([], [], marker="o", color=SOFT, linestyle="", markersize=7, label="Electricity"),
            Line2D([], [], marker="s", color=SOFT, linestyle="", markersize=7, label="Airlines"),
            Line2D([], [], color=SOFT, linestyle=(0, (3, 2)), label="Concordância perfeita (y = x)"),
        ],
    )
    frame(
        fig,
        "Artigos de referência · concordância entre valores publicados e observados",
        "ρ = correlação de Spearman entre políticas; |Δ| = diferença relativa absoluta média.",
    )
    save(fig, "07-artigos/concordancia.svg")


def fig_paper_upf_regimes() -> None:
    rows = [x for x in paper_table() if x["paper"] == "UPF (2025)" and x["regime"] in ("low", "high")]
    if not rows:
        return
    pols = ["oracle", "upf", "cara", "cara_cumulative", "cara_periodic", "adwin_5", "adwin_50"]
    metrics = [
        ("cost", "Custo combinado"),
        ("average_accuracy", "Acurácia média"),
        ("retrains", "Retreinamentos"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.4), sharey=True)
    adjust(fig, header=1.5, footer=0.85, left=0.1, right=0.98, hspace=0.42, wspace=0.12)
    for r_i, regime in enumerate(["low", "high"]):
        for c_i, (metric, title) in enumerate(metrics):
            ax = axes[r_i, c_i]
            style_axis(ax, grid="x")
            y = np.arange(len(pols))[::-1]
            for yi, p in zip(y, pols, strict=True):
                x = next(
                    (v for v in rows if v["policy"] == p and v["metric"] == metric and v["regime"] == regime),
                    None,
                )
                if not x:
                    continue
                ax.plot([x["published"], x["observed"]], [yi, yi], color=GRID, linewidth=3, zorder=1)
                ax.scatter(
                    x["published"], yi, s=46, facecolor="white", edgecolor=INK, linewidth=1.4, zorder=3
                )
                ax.errorbar(
                    x["observed"],
                    yi,
                    xerr=x["observed_std"] or None,
                    fmt="o",
                    color=col(p),
                    markersize=7,
                    elinewidth=1,
                    capsize=2,
                    zorder=4,
                )
            ax.set_yticks(y)
            ax.set_yticklabels([lbl(p) for p in pols], fontsize=8.8)
            ax.spines["left"].set_visible(False)
            ax.set_title(f"{'Regime barato' if regime == 'low' else 'Regime caro'} · {title}", fontsize=10)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: br(v, 2)))
    legend_row(
        fig,
        [],
        0.82,
        extra=[
            Line2D(
                [],
                [],
                marker="o",
                markerfacecolor="white",
                markeredgecolor=INK,
                linestyle="",
                markersize=7,
                label="Publicado (UPF 2025)",
            ),
            Line2D([], [], marker="o", color=ACCENT, linestyle="", markersize=7, label="Observado ± DP"),
        ],
    )
    frame(
        fig,
        "UPF (2025) · Electricity nos regimes barato e caro",
        "Valores publicados para α = 0,1 e α = 0,9 comparados à média de 3 seeds desta execução.",
    )
    save(fig, "07-artigos/upf-electricity-regimes.svg")


# ---------------------------------------------------------------------------
# Tabelas consolidadas
# ---------------------------------------------------------------------------
def write_tables() -> None:
    short = {"cara": "CARA", "upf": "UPF"}
    rows = []
    for proto in ("cara", "upf"):
        for ds in DATASETS:
            u = unified(proto, cdir(proto, ds))
            for p in POLICIES[proto]:
                v = u[p]
                rows.append(
                    [
                        short[proto],
                        ds[1],
                        lbl(p),
                        p,
                        f"{v['exc']:.4f}",
                        f"{v['exc_sd']:.4f}",
                        f"{v['acc']:.6f}",
                        f"{v['acc_sd']:.6f}",
                        f"{v['ret']:.4f}",
                        f"{v['rate']:.6f}",
                    ]
                )
    write_table(
        "metricas-normalizadas.csv",
        [
            "protocolo",
            "fluxo",
            "politica",
            "chave",
            "excesso_custo_pct",
            "excesso_custo_dp",
            "acuracia_media",
            "acuracia_dp",
            "retreinos_medios",
            "taxa_retreino",
        ],
        rows,
    )

    rows = []
    for proto in ("cara", "upf"):
        for ds in DATASETS:
            d = cdir(proto, ds)
            for which in ("low", "high"):
                pt = regime_point(proto, d, which)
                for p in POLICIES[proto]:
                    v = pt[p]
                    rows.append(
                        [
                            short[proto],
                            ds[1],
                            "barato" if which == "low" else "caro",
                            f"{v['price']:.6f}",
                            lbl(p),
                            f"{v['cost']:.4f}",
                            f"{v['exc']:.4f}",
                            f"{v['acc']:.6f}",
                            f"{v['ret']:.4f}",
                            f"{v['rate']:.6f}",
                        ]
                    )
    write_table(
        "regimes-barato-caro.csv",
        [
            "protocolo",
            "fluxo",
            "regime",
            "preco",
            "politica",
            "custo",
            "excesso_custo_pct",
            "acuracia",
            "retreinos",
            "taxa_retreino",
        ],
        rows,
    )

    rows = []
    for ds in DATASETS:
        sm = summary(ds[2])
        for p in CARA_POLICIES:
            rows.append(
                [ds[1], lbl(p)]
                + [
                    f"{v:.6f}"
                    for m in ("strategy_scpe", "strategy_cost", "average_accuracy", "retrains")
                    for v in sm[(p, "price_grid", m)]
                ]
            )
    write_table(
        "cara-resumo.csv",
        [
            "fluxo",
            "politica",
            "scpe_media",
            "scpe_dp",
            "custo_media",
            "custo_dp",
            "acuracia_media",
            "acuracia_dp",
            "retreinos_media",
            "retreinos_dp",
        ],
        rows,
    )
    rows = []
    for ds in DATASETS:
        sm = summary(ds[3])
        for p in UPF_POLICIES:
            vals = []
            for reg, m in [
                ("price_grid", "combined_cost_auc"),
                ("low", "cost"),
                ("low", "average_accuracy"),
                ("low", "retrains"),
                ("high", "cost"),
                ("high", "average_accuracy"),
                ("high", "retrains"),
            ]:
                vals += [f"{v:.6f}" for v in sm[(p, reg, m)]]
            rows.append([ds[1], lbl(p)] + vals)
    write_table(
        "upf-resumo.csv",
        [
            "fluxo",
            "politica",
            "auc_media",
            "auc_dp",
            "custo_barato_media",
            "custo_barato_dp",
            "acuracia_barato_media",
            "acuracia_barato_dp",
            "retreinos_barato_media",
            "retreinos_barato_dp",
            "custo_caro_media",
            "custo_caro_dp",
            "acuracia_caro_media",
            "acuracia_caro_dp",
            "retreinos_caro_media",
            "retreinos_caro_dp",
        ],
        rows,
    )

    rows = [
        [short[proto], ds[1], lbl(p), f"{w:.4f}"]
        for proto in ("cara", "upf")
        for ds in DATASETS
        for p, w in grid_wins(proto, cdir(proto, ds)).items()
    ]
    write_table("vitorias-na-grade.csv", ["protocolo", "fluxo", "politica", "fracao_da_grade"], rows)

    rows = []
    for proto in ("cara", "upf"):
        for ds in DATASETS:
            rho, pv, n = staleness_stats(cdir(proto, ds))
            rows.append([short[proto], ds[1], f"{rho:.4f}", f"{pv:.3e}", n])
    write_table(
        "obsolescencia-vs-erro.csv", ["protocolo", "fluxo", "spearman_rho", "p_valor", "n_lotes"], rows
    )

    ranks = mean_norm_ranks()
    write_table(
        "perfil-das-politicas.csv",
        ["politica", "custo", "acuracia", "frequencia", "estabilidade", "n_campanhas"],
        [
            [n]
            + [f"{ranks[n][d][0]:.3f}" for d in ("custo", "acuracia", "frequencia", "estabilidade")]
            + [ranks[n]["custo"][1]]
            for n, _ in PANEL_ROWS
            if n in ranks
        ],
    )

    rows = []
    for proto in ("cara", "upf"):
        for ds in DATASETS:
            for p, (sec, n, samples) in training_effort(proto, cdir(proto, ds)).items():
                rows.append([short[proto], ds[1], lbl(p), f"{sec:.3f}", f"{n:.2f}", f"{samples:.0f}"])
    write_table(
        "esforco-de-treino.csv",
        [
            "protocolo",
            "fluxo",
            "politica",
            "segundos_por_execucao",
            "retreinos_por_execucao",
            "amostras_por_treino",
        ],
        rows,
    )

    pt = paper_table()
    write_table(
        "artigos-comparacao.csv",
        [
            "artigo",
            "fluxo",
            "politica",
            "metrica",
            "regime",
            "publicado",
            "observado",
            "observado_dp",
            "diferenca_relativa_pct",
        ],
        [
            [
                x["paper"],
                x["dataset"],
                lbl(x["policy"]),
                x["metric"],
                x["regime"],
                x["published"],
                f"{x['observed']:.6f}",
                f"{x['observed_std']:.6f}",
                "" if x["rel_diff"] is None else f"{x['rel_diff']:.2f}",
            ]
            for x in pt
        ],
    )
    write_table(
        "artigos-concordancia.csv",
        ["artigo", "fluxo", "metrica", "n_politicas", "spearman_rho", "dif_rel_abs_media_pct"],
        [[a, b, c, n, f"{r:.4f}", f"{m:.2f}"] for a, b, c, n, r, m in paper_concordance()],
    )

    rows = []
    for ds in DATASETS:
        mat, fro, _ = segment_matrix(ds[2], SEG_POLICIES)
        for i, p in enumerate(SEG_POLICIES):
            rows.append([ds[1], lbl(p)] + [f"{v:.2f}" for v in mat[i]])
        rows.append([ds[1], "Congelado (abs.)"] + [f"{v:.2f}" for v in fro])
    write_table(
        "cara-ganho-por-segmento.csv", ["fluxo", "politica", "seg1", "seg2", "seg3", "seg4", "seg5"], rows
    )


def main() -> None:
    apply_style()
    # Remove só as pastas de figuras geradas por este script (as demais, como 08-insects-piloto, são de
    # scripts/generate_insects_pilot_plots.py). As tabelas são sobrescritas.
    for sub in OWN_FIGURE_DIRS:
        if (OUT / sub).exists():
            shutil.rmtree(OUT / sub)
    print("Figuras:")
    fig_scorecard()
    fig_dimension_profile()
    fig_excess_by_flow()
    fig_shared_policies()
    fig_upf_auc()
    fig_wins()
    fig_accuracy_by_flow()
    fig_cost_accuracy_frontier()
    fig_accuracy_gap_heat()
    fig_retrain_rate()
    fig_retrain_vs_price()
    fig_accuracy_retrain_frontier()
    fig_effort()
    fig_detector_landscape()
    fig_drift_overprice()
    fig_drift_timeline()
    fig_upf_decision_map()
    fig_detector_variants()
    fig_excess_vs_price()
    fig_regimes(
        "exc",
        "05-precos-e-regimes/excesso-nos-regimes.svg",
        "Preço do retreino · excesso de custo nos regimes barato e caro",
        "CARA: κ no 10º e no 89º valor da grade · UPF: α = 10% e 90% de α_max; Oracle exibido em 0,5%.",
        "Excesso sobre o Oracle (log)",
    )
    fig_regimes(
        "rate",
        "05-precos-e-regimes/retreino-nos-regimes.svg",
        "Preço do retreino · frequência de retreino nos regimes barato e caro",
        "Políticas sensíveis a custo se deslocam entre os regimes; detectores ficam no mesmo lugar.",
        "Lotes online com retreino",
    )
    fig_upf_cost_vs_alpha()
    fig_trajectories_cara()
    fig_trajectories_upf()
    fig_gain_vs_frozen()
    fig_segments()
    fig_retrain_raster_cara()
    fig_staleness_error()
    fig_paper_dumbbells()
    fig_paper_scatter()
    fig_paper_upf_regimes()
    print("Tabelas:")
    write_tables()


if __name__ == "__main__":
    main()
