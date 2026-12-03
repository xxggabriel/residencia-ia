"""Ferramentas compartilhadas pelos notebooks de Data Drift e Concept Drift.

Contém:
  * carregadores de Airlines, Electricity e INSECTS (sem downloads implícitos);
  * métricas de data drift univariado (PSI, KS, JS, Wasserstein) e multivariado
    (MMD, domain classifier) com *piso de ruído* estimado na janela de referência;
  * drift de rótulo e de conceito (matriz de transferência entre janelas,
    decomposição covariate-vs-concept por importance weighting);
  * detectores online escritos em numpy (DDM, Page-Hinkley, ADWIN) e o laço
    fechado detectar-e-adaptar;
  * detecção offline de change points (binary segmentation) e avaliação contra
    pontos de mudança anotados;
  * tema visual e helpers de plot.

Dependências: numpy, pandas, scipy, scikit-learn, matplotlib, seaborn.
Os dados são procurados em (nessa ordem): $DRIFT_DATA_DIR, <repo>/state/datasets,
~/.cache/continual-bench/datasets e ~/Downloads.
"""

from __future__ import annotations

import json
import os
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import seaborn as sns
from benchmark_plot_style import BLUE, GRID, INK, MUTED, ORANGE, PALETTE, TEAL
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import jensenshannon, squareform
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances, rbf_kernel
from sklearn.model_selection import StratifiedKFold, cross_val_predict

REPO = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------- #
# Tema                                                                        #
# --------------------------------------------------------------------------- #

C = {
    "ink": INK,
    "muted": MUTED,
    "grid": GRID,
    "bg": "#FFFFFF",
    "blue": BLUE,
    "orange": ORANGE,
    "green": TEAL,
    "pink": "#A55A83",
    "violet": "#8369A4",
    "yellow": "#C39327",
    "cyan": "#3D85A7",
    "red": "#A8403D",
}
CYCLE = [BLUE, ORANGE, TEAL, PALETTE[3], PALETTE[5], PALETTE[6], PALETTE[7], PALETTE[0], PALETTE[8]]
SEQ = LinearSegmentedColormap.from_list("drift_azul", ["#F1F7FA", "#A9CCD9", BLUE, INK])
SEQ_COOL = LinearSegmentedColormap.from_list("drift_petroleo", ["#EEF7F6", "#8DC7C0", TEAL, "#154945"])
DIV = LinearSegmentedColormap.from_list("drift_diferenca", [ORANGE, "#FAFBFC", TEAL])


def apply_theme(dpi: int = 110) -> None:
    """Tema moderno e limpo: fundo branco, grade suave, sem molduras desnecessárias."""
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "figure.dpi": dpi,
            "savefig.dpi": dpi,
            "figure.facecolor": C["bg"],
            "axes.facecolor": C["bg"],
            "axes.edgecolor": C["grid"],
            "axes.labelcolor": C["muted"],
            "axes.titlecolor": C["ink"],
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": C["grid"],
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "xtick.color": C["muted"],
            "ytick.color": C["muted"],
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "text.color": C["ink"],
            "font.family": ["Arial", "DejaVu Sans"],
            "font.size": 11,
            "legend.frameon": False,
            "legend.fontsize": 10,
            "legend.handlelength": 2.0,
            "legend.handletextpad": 0.55,
            "lines.linewidth": 1.8,
            "axes.prop_cycle": mpl.cycler(color=CYCLE),
            "figure.constrained_layout.use": True,
        }
    )
    sns.set_palette(CYCLE)


def add_caption(fig, text: str | None) -> None:
    """Legenda "Como ler" no rodapé da figura (ajusta a área útil dos eixos)."""
    if not text:
        return
    w, h = fig.get_size_inches()
    lines = textwrap.wrap("Como ler · " + text, width=int(w * 12))
    bottom = 0.28 + 0.20 * len(lines)
    engine = fig.get_layout_engine()
    top = getattr(fig, "_hl_top", 0.5)
    if engine is not None and hasattr(engine, "set"):
        engine.set(rect=(0, bottom / h, 1, 1 - (top + bottom) / h))
    fig.text(
        0.022,
        0.14 / h,
        "\n".join(lines),
        ha="left",
        va="bottom",
        fontsize=10.5,
        color=C["muted"],
        transform=fig.transFigure,
        linespacing=1.35,
    )


def headline(fig, title: str, subtitle: str | None = None, caption: str | None = None) -> None:
    """Título, contexto e leitura da figura em faixas fora dos eixos."""
    w, h = fig.get_size_inches()
    title_lines = textwrap.wrap(title, width=int(w * 8.8))
    subtitle_lines = textwrap.wrap(subtitle or "", width=int(w * 12))
    subtitle_y = 0.22 + 0.24 * len(title_lines)
    top = subtitle_y + 0.19 * len(subtitle_lines) + 0.12
    fig._hl_top = top
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, "set"):
        engine.set(rect=(0, 0, 1, 1 - top / h))
    fig.text(
        0.022,
        1 - 0.14 / h,
        "\n".join(title_lines),
        ha="left",
        va="top",
        fontsize=14,
        fontweight="bold",
        color=C["ink"],
        transform=fig.transFigure,
    )
    if subtitle_lines:
        fig.text(
            0.022,
            1 - subtitle_y / h,
            "\n".join(subtitle_lines),
            ha="left",
            va="top",
            fontsize=11,
            color=C["muted"],
            transform=fig.transFigure,
        )
    add_caption(fig, caption)


def annotate_extremes(
    ax, x, y, *, k: int = 1, fmt: str = "{:.2f}", mode: str = "max", color=None, dy: float = 10
):
    """Rotula no próprio gráfico os k maiores (ou menores) pontos — o leitor vê o achado sem procurar."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(y)
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(y[idx])[::-1]] if mode == "max" else idx[np.argsort(y[idx])]
    for i in order[:k]:
        ax.annotate(
            fmt.format(y[i]),
            (x[i], y[i]),
            textcoords="offset points",
            xytext=(0, dy if mode == "max" else -dy - 6),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=color or C["ink"],
            arrowprops={"arrowstyle": "-", "color": color or C["muted"], "lw": 0.8},
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": color or C["grid"], "lw": 0.8},
        )


def mark_changepoints(ax, cps, *, label="mudança anotada", color=None, alpha=0.7, lw=1.2):
    """Linhas verticais tracejadas nos pontos de mudança de referência."""
    for i, cp in enumerate(cps or []):
        ax.axvline(
            cp, color=color or C["ink"], ls=(0, (4, 3)), lw=lw, alpha=alpha, label=label if i == 0 else None
        )


def smooth(x, k: int):
    x = np.asarray(x, dtype=float)
    if k <= 1:
        return x
    pad = np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


# --------------------------------------------------------------------------- #
# Dados                                                                       #
# --------------------------------------------------------------------------- #


@dataclass
class StreamData:
    name: str
    X: pd.DataFrame  # variáveis brutas (tipadas) usadas nos testes de drift
    y: np.ndarray  # rótulo binário 0/1
    cat_cols: list[str]
    Z: np.ndarray  # matriz de design numérica (float32) para modelos
    z_names: list[str]
    changepoints: list[int] | None = None
    context: pd.DataFrame | None = None  # colunas auxiliares (não entram nos modelos)
    y_multi: np.ndarray | None = None  # rótulo multiclasse original (INSECTS)
    notes: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.y)


def _find(names: list[str], hint: str) -> Path:
    roots = [
        os.environ.get("DRIFT_DATA_DIR"),
        REPO / "state" / "datasets",
        Path.home() / ".cache" / "continual-bench" / "datasets",
        Path.home() / "Downloads",
    ]
    for root in roots:
        if not root:
            continue
        for name in names:
            p = Path(root) / name
            if p.is_file():
                return p
    raise FileNotFoundError(f"{names} não encontrado. {hint} Defina DRIFT_DATA_DIR com a pasta do arquivo.")


def _read_arff_data(path: Path, names: list[str]) -> pd.DataFrame:
    with path.open(encoding="utf-8") as fh:
        skip = 0
        for line in fh:
            skip += 1
            if line.strip().lower().startswith("@data"):
                break
    return pd.read_csv(path, skiprows=skip, header=None, names=names, skipinitialspace=True)


def _standardize_by_ref(Z: np.ndarray, ref_n: int) -> np.ndarray:
    """Padroniza usando apenas a janela inicial (sem olhar o futuro)."""
    mu = Z[:ref_n].mean(0)
    sd = Z[:ref_n].std(0)
    sd[sd < 1e-8] = 1.0
    return np.clip((Z - mu) / sd, -6, 6).astype(np.float32)


def load_electricity() -> StreamData:
    """NSW Electricity (Harries). 45 312 linhas, ordem cronológica, rótulo UP=1."""
    path = _find(
        ["electricity.arff", "electricity-normalized.arff"],
        "Fonte: https://openml.org/data/v1/download/2419/electricity.arff.",
    )
    cols = ["date", "day", "period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer", "class"]
    df = _read_arff_data(path, cols)
    y = (df["class"].str.strip().str.upper() == "UP").astype(np.int8).to_numpy()
    feats = ["period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
    X = df[feats].astype(float).reset_index(drop=True)
    Z = _standardize_by_ref(X.to_numpy(np.float32), max(500, len(X) // 20))
    return StreamData(
        "Electricity",
        X,
        y,
        [],
        Z,
        feats,
        context=df[["date", "day"]].reset_index(drop=True),
        notes={"path": str(path), "order": "cronológica (30 min, 1996-1998)"},
    )


def load_airlines(top_airports: int = 25) -> StreamData:
    """Airlines (OpenML 1169). 539 383 voos, rótulo Delay (1 = atrasado)."""
    path = _find(["airlines.arff"], "Fonte: https://openml.org/data/v1/download/66526/airlines.arff.")
    cols = ["Airline", "Flight", "AirportFrom", "AirportTo", "DayOfWeek", "Time", "Length", "Delay"]
    df = _read_arff_data(path, cols)
    y = df["Delay"].astype(np.int8).to_numpy()
    X = df[cols[:-1]].copy()
    X["DayOfWeek"] = X["DayOfWeek"].astype(int)
    cat_cols = ["Airline", "AirportFrom", "AirportTo", "DayOfWeek"]
    parts, names = [], []
    for c in ["Flight", "Time", "Length"]:
        parts.append(X[[c]].to_numpy(np.float32))
        names.append(c)
    for c, top in [
        ("Airline", None),
        ("DayOfWeek", None),
        ("AirportFrom", top_airports),
        ("AirportTo", top_airports),
    ]:
        vc = X[c].value_counts()
        keep = list(vc.index[: top or len(vc)])
        for k in keep:
            parts.append((X[c] == k).to_numpy(np.float32)[:, None])
            names.append(f"{c}={k}")
    Z = _standardize_by_ref(np.hstack(parts), max(2000, len(X) // 20))
    return StreamData(
        "Airlines",
        X.reset_index(drop=True),
        y,
        cat_cols,
        Z,
        names,
        notes={"path": str(path), "order": "ordem do arquivo (sem timestamp explícito)"},
    )


INSECTS_FILES = {
    "abrupt_imbalanced": "abrupt_imbalanced.csv",
    "incremental_abrupt_imbalanced": "incremental_abrupt_imbalanced.csv",
}
INSECTS_CPS_FALLBACK = {
    "abrupt_imbalanced": [83859, 128651, 182320, 242883, 268380],
    "incremental_abrupt_imbalanced": [150683, 301365],
}


def load_insects(variant: str, positive_label: int = 2) -> StreamData:
    """INSECTS (USP-DS): 33 atributos de sensor óptico; positivo = espécie `positive_label`.

    Os changepoints anotados vêm dos recibos de admissão do repositório.
    """
    path = _find([INSECTS_FILES[variant]], "Fonte: https://sites.google.com/view/uspdsrepository.")
    df = pd.read_csv(path, header=None, dtype=np.float32)
    feats = [f"f{i:02d}" for i in range(df.shape[1] - 1)]
    X = pd.DataFrame(df.iloc[:, :-1].to_numpy(np.float32), columns=feats)
    lab = df.iloc[:, -1].astype(int).to_numpy()
    cps = INSECTS_CPS_FALLBACK[variant]
    for adm in (
        path.parent / f"insects_{variant}.admission.json",
        REPO / "state" / "datasets" / f"insects_{variant}.admission.json",
    ):
        if adm.is_file():
            cps = json.loads(adm.read_text())["changepoints"]
            break
    else:  # a variante incremental/reocorrente tem outro nome no recibo
        alt = REPO / "state" / "datasets" / "insects_incremental_abrupt_reoccurring_imbalanced.admission.json"
        if variant.startswith("incremental") and alt.is_file():
            cps = json.loads(alt.read_text())["changepoints"]
    Z = _standardize_by_ref(X.to_numpy(np.float32), max(2000, len(X) // 20))
    return StreamData(
        f"INSECTS · {variant}",
        X,
        (lab == positive_label).astype(np.int8),
        [],
        Z,
        feats,
        changepoints=list(map(int, cps)),
        y_multi=lab,
        notes={"path": str(path), "positive_label": positive_label},
    )


# --------------------------------------------------------------------------- #
# Janelas e data drift univariado                                             #
# --------------------------------------------------------------------------- #


def make_edges(n: int, k: int) -> np.ndarray:
    return np.linspace(0, n, k + 1).astype(int)


def window_labels(edges: np.ndarray, unit: float = 1.0, fmt: str = "{:.0f}") -> list[str]:
    return [fmt.format(((a + b) / 2) / unit) for a, b in zip(edges[:-1], edges[1:])]


def psi(ref, cur, bins: int = 10) -> float:
    """Population Stability Index com bins por quantis da referência."""
    ref = np.asarray(ref, float)
    cur = np.asarray(cur, float)
    inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    e = np.concatenate([[-np.inf], inner, [np.inf]])
    r = np.histogram(ref, e)[0] / len(ref)
    c = np.histogram(cur, e)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def _cat_dists(ref: pd.Series, cur: pd.Series) -> tuple[float, float, float]:
    cats = pd.Index(ref.unique()).union(pd.Index(cur.unique()))
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    tv = 0.5 * np.abs(r - c).sum()
    js = float(jensenshannon(r, c, base=2)) if r.sum() and c.sum() else 0.0
    rr, cc = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return tv, js, float(np.sum((cc - rr) * np.log(cc / rr)))


def _num_dists(ref: np.ndarray, cur: np.ndarray, cap: int, rng) -> tuple[float, float, float, float]:
    a = ref if len(ref) <= cap else rng.choice(ref, cap, replace=False)
    b = cur if len(cur) <= cap else rng.choice(cur, cap, replace=False)
    ks = float(stats.ks_2samp(a, b).statistic)
    sd = float(np.std(ref)) or 1.0
    wd = float(stats.wasserstein_distance(a, b)) / sd
    inner = np.unique(np.quantile(ref, np.linspace(0, 1, 11)[1:-1]))
    e = np.concatenate([[-np.inf], inner, [np.inf]])
    r = np.clip(np.histogram(ref, e)[0] / len(ref), 1e-4, None)
    c = np.clip(np.histogram(cur, e)[0] / len(cur), 1e-4, None)
    js = float(jensenshannon(r, c, base=2))
    return ks, js, psi(ref, cur), wd


def feature_drift_pair(
    ref_df: pd.DataFrame, cur_df: pd.DataFrame, cat_cols=(), cap=20000, seed=0
) -> pd.DataFrame:
    """Uma linha por variável: effect (KS ou TV), js, psi, wd."""
    rng = np.random.default_rng(seed)
    rows = []
    for col in ref_df.columns:
        if col in cat_cols:
            tv, js, p = _cat_dists(ref_df[col], cur_df[col])
            rows.append((col, tv, js, p, np.nan))
        else:
            ks, js, p, wd = _num_dists(ref_df[col].to_numpy(float), cur_df[col].to_numpy(float), cap, rng)
            rows.append((col, ks, js, p, wd))
    return pd.DataFrame(rows, columns=["feature", "effect", "js", "psi", "wd"]).set_index("feature")


def univariate_drift(
    X: pd.DataFrame, edges, ref_windows: int = 2, cat_cols=(), mode: str = "reference"
) -> pd.DataFrame:
    """Tabela longa (window × feature) comparando cada janela à referência (ou à anterior)."""
    ref_df = X.iloc[edges[0] : edges[ref_windows]]
    out = []
    for j in range(len(edges) - 1):
        cur = X.iloc[edges[j] : edges[j + 1]]
        base = ref_df if mode == "reference" else X.iloc[edges[max(j - 1, 0)] : edges[max(j, 1)]]
        t = feature_drift_pair(base, cur, cat_cols, seed=j).reset_index()
        t.insert(0, "window", j)
        out.append(t)
    return pd.concat(out, ignore_index=True)


def noise_floor(
    X: pd.DataFrame, edges, ref_windows: int = 2, cat_cols=(), n_rep: int = 20, q: float = 0.95
) -> pd.DataFrame:
    """Piso de ruído por variável: distribuição de métricas entre duas metades *aleatórias* da referência.

    Valores abaixo disso são indistinguíveis de flutuação amostral sob estacionariedade.
    """
    ref = X.iloc[edges[0] : edges[ref_windows]].reset_index(drop=True)
    w = int(np.median(np.diff(edges)))
    rng = np.random.default_rng(0)
    acc = []
    for r in range(n_rep):
        idx = rng.permutation(len(ref))
        a, b = ref.iloc[idx[:w]], ref.iloc[idx[w : 2 * w]] if len(ref) >= 2 * w else ref.iloc[idx[w:]]
        acc.append(feature_drift_pair(a, b, cat_cols, seed=r))
    cat = pd.concat(acc)
    return cat.groupby(level=0).quantile(q).loc[X.columns]


def pivot_metric(tbl: pd.DataFrame, metric: str, order=None) -> pd.DataFrame:
    p = tbl.pivot(index="feature", columns="window", values=metric)
    return p.loc[order] if order is not None else p


# --------------------------------------------------------------------------- #
# Data drift multivariado                                                     #
# --------------------------------------------------------------------------- #


def _sub(a: np.ndarray, m: int, rng) -> np.ndarray:
    return a if len(a) <= m else a[rng.choice(len(a), m, replace=False)]


def mmd2(A: np.ndarray, B: np.ndarray, gamma: float) -> float:
    """MMD² não viesado com kernel RBF."""
    Kaa = rbf_kernel(A, A, gamma=gamma)
    Kbb = rbf_kernel(B, B, gamma=gamma)
    Kab = rbf_kernel(A, B, gamma=gamma)
    n, m = len(A), len(B)
    return float(
        (Kaa.sum() - np.trace(Kaa)) / (n * (n - 1))
        + (Kbb.sum() - np.trace(Kbb)) / (m * (m - 1))
        - 2 * Kab.mean()
    )


def median_gamma(A: np.ndarray, rng, m: int = 1000) -> float:
    s = _sub(A, m, rng)
    d = euclidean_distances(s, s)
    med = np.median(d[np.triu_indices_from(d, 1)])
    return 1.0 / (2 * max(med, 1e-6) ** 2)


def mmd_vs_reference(Z, edges, ref_windows: int = 2, m: int = 1000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ref = Z[edges[0] : edges[ref_windows]]
    g = median_gamma(ref, rng)
    R = _sub(ref, m, rng)
    return np.array([mmd2(R, _sub(Z[edges[j] : edges[j + 1]], m, rng), g) for j in range(len(edges) - 1)])


def mmd_noise(Z, edges, ref_windows: int = 2, m: int = 1000, n_rep: int = 15, q: float = 0.95) -> float:
    rng = np.random.default_rng(1)
    ref = Z[edges[0] : edges[ref_windows]]
    g = median_gamma(ref, rng)
    vals = []
    for _ in range(n_rep):
        idx = rng.permutation(len(ref))
        h = len(ref) // 2
        vals.append(mmd2(_sub(ref[idx[:h]], m, rng), _sub(ref[idx[h:]], m, rng), g))
    return float(np.quantile(vals, q))


def mmd_matrix(Z, edges, m: int = 500, seed: int = 0) -> np.ndarray:
    """Matriz de MMD² entre todos os pares de janelas (para recorrência de regimes)."""
    rng = np.random.default_rng(seed)
    k = len(edges) - 1
    S = [_sub(Z[edges[j] : edges[j + 1]], m, rng) for j in range(k)]
    g = median_gamma(np.vstack(S), rng, 1500)
    M = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            M[i, j] = M[j, i] = max(mmd2(S[i], S[j], g), 0.0)
    return M


def _hgb(**kw):
    return HistGradientBoostingClassifier(
        max_iter=kw.pop("max_iter", 60),
        max_depth=kw.pop("max_depth", 4),
        learning_rate=0.1,
        random_state=0,
        **kw,
    )


def domain_auc(A: np.ndarray, B: np.ndarray, n: int = 3000, seed: int = 0) -> float:
    """AUC (validação cruzada) de um classificador que separa A de B — 0.5 = sem drift."""
    rng = np.random.default_rng(seed)
    A, B = _sub(A, n, rng), _sub(B, n, rng)
    X = np.vstack([A, B])
    d = np.r_[np.zeros(len(A)), np.ones(len(B))]
    p = cross_val_predict(
        _hgb(), X, d, cv=StratifiedKFold(3, shuffle=True, random_state=seed), method="predict_proba"
    )[:, 1]
    return float(roc_auc_score(d, p))


def domain_auc_series(Z, edges, ref_windows: int = 2, n: int = 3000) -> np.ndarray:
    ref = Z[edges[0] : edges[ref_windows]]
    return np.array([domain_auc(ref, Z[edges[j] : edges[j + 1]], n, seed=j) for j in range(len(edges) - 1)])


def domain_auc_noise(Z, edges, ref_windows: int = 2, n: int = 3000, n_rep: int = 8, q: float = 0.95) -> float:
    rng = np.random.default_rng(2)
    ref = Z[edges[0] : edges[ref_windows]]
    vals = []
    for r in range(n_rep):
        idx = rng.permutation(len(ref))
        h = len(ref) // 2
        vals.append(domain_auc(ref[idx[:h]], ref[idx[h:]], n, seed=r))
    return float(np.quantile(vals, q))


def domain_importance(A: np.ndarray, B: np.ndarray, names, n: int = 4000, seed: int = 0) -> pd.Series:
    """Quais variáveis denunciam o drift? Importância por permutação do domain classifier."""
    rng = np.random.default_rng(seed)
    A, B = _sub(A, n, rng), _sub(B, n, rng)
    X = np.vstack([A, B])
    d = np.r_[np.zeros(len(A)), np.ones(len(B))]
    idx = rng.permutation(len(d))
    cut = int(0.7 * len(d))
    tr, te = idx[:cut], idx[cut:]
    m = _hgb().fit(X[tr], d[tr])
    imp = permutation_importance(m, X[te], d[te], scoring="roc_auc", n_repeats=4, random_state=seed)
    return pd.Series(imp.importances_mean, index=names).sort_values(ascending=False)


# --------------------------------------------------------------------------- #
# Drift de rótulo                                                             #
# --------------------------------------------------------------------------- #


def wilson(p: np.ndarray, n: np.ndarray, z: float = 1.96):
    den = 1 + z**2 / n
    ctr = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return ctr - half, ctr + half


def label_rate(y, edges) -> pd.DataFrame:
    rows = []
    for j in range(len(edges) - 1):
        seg = y[edges[j] : edges[j + 1]]
        rows.append((j, (edges[j] + edges[j + 1]) / 2, seg.mean(), len(seg)))
    df = pd.DataFrame(rows, columns=["window", "center", "rate", "n"])
    df["lo"], df["hi"] = wilson(df["rate"].to_numpy(), df["n"].to_numpy())
    return df


def label_chi2(y, edges, ref_windows: int = 2) -> pd.DataFrame:
    ref = y[edges[0] : edges[ref_windows]]
    out = []
    for j in range(len(edges) - 1):
        seg = y[edges[j] : edges[j + 1]]
        tbl = np.array([[ref.sum(), len(ref) - ref.sum()], [seg.sum(), len(seg) - seg.sum()]])
        chi2, p, *_ = stats.chi2_contingency(tbl)
        phi = np.sqrt(chi2 / tbl.sum())
        out.append((j, chi2, p, phi))
    return pd.DataFrame(out, columns=["window", "chi2", "p", "phi"])


# --------------------------------------------------------------------------- #
# Drift de conceito: desempenho entre janelas                                 #
# --------------------------------------------------------------------------- #


def _fit_window(Z, y, lo, hi, n_train: int, rng, weights=None):
    idx = np.arange(lo, hi)
    take = rng.choice(idx, min(n_train, len(idx)), replace=False)
    m = _hgb()
    m.fit(Z[take], y[take], sample_weight=None if weights is None else weights[take - lo])
    return m


def _safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan


def transfer_matrix(Z, y, edges, n_train: int = 4000, n_test: int = 4000, seed: int = 0) -> np.ndarray:
    """M[i, j] = AUC de um modelo treinado na janela i e avaliado na janela j.

    A diagonal usa metade das linhas para treino e a outra metade para teste.
    Linhas muito dominadas por 'blocos' sugerem drift de conceito entre períodos.
    """
    rng = np.random.default_rng(seed)
    k = len(edges) - 1
    M = np.full((k, k), np.nan)
    tests = []
    for j in range(k):
        idx = np.arange(edges[j], edges[j + 1])
        tests.append(rng.choice(idx, min(n_test, len(idx)), replace=False))
    for i in range(k):
        lo, hi = edges[i], edges[i + 1]
        idx = rng.permutation(np.arange(lo, hi))
        h = len(idx) // 2
        tr, te_self = idx[:h], idx[h:]
        m = _hgb().fit(Z[tr[:n_train]], y[tr[:n_train]])
        for j in range(k):
            te = te_self[:n_test] if i == j else tests[j]
            M[i, j] = _safe_auc(y[te], m.predict_proba(Z[te])[:, 1])
    return M


def drift_decomposition(
    Z, y, edges, ref_windows: int = 2, n_train: int = 4000, n_test: int = 4000, windows=None, seed: int = 0
) -> pd.DataFrame:
    """Separa a queda de desempenho em parcela explicada por *covariate shift* e resíduo (*concept drift*).

    Para cada janela alvo j:
      * frozen     — modelo treinado na referência;
      * reweighted — modelo da referência com pesos w(x)=p_j(x)/p_ref(x)
        (razão de densidade estimada por um domain classifier);
      * local      — modelo treinado/validado dentro da janela j (teto de desempenho).
    gap_total = local − frozen;  covariate = reweighted − frozen;  concept = local − reweighted.
    """
    rng = np.random.default_rng(seed)
    ref_lo, ref_hi = edges[0], edges[ref_windows]
    ref_idx = np.arange(ref_lo, ref_hi)
    take_ref = rng.choice(ref_idx, min(n_train, len(ref_idx)), replace=False)
    frozen = _hgb().fit(Z[take_ref], y[take_ref])
    rows = []
    wins = range(len(edges) - 1) if windows is None else windows
    for j in wins:
        lo, hi = edges[j], edges[j + 1]
        idx = rng.permutation(np.arange(lo, hi))
        h = len(idx) // 2
        te = idx[h:][:n_test]
        tr = idx[:h][:n_train]
        auc_f = _safe_auc(y[te], frozen.predict_proba(Z[te])[:, 1])
        local = _hgb().fit(Z[tr], y[tr])
        auc_l = _safe_auc(y[te], local.predict_proba(Z[te])[:, 1])
        # razão de densidade: classificador referência (0) vs janela j (1)
        a, b = Z[take_ref], Z[tr]
        X = np.vstack([a, b])
        d = np.r_[np.zeros(len(a)), np.ones(len(b))]
        dc = LogisticRegression(max_iter=300, C=0.5).fit(X, d)
        pr = np.clip(dc.predict_proba(a)[:, 1], 0.02, 0.98)
        w = np.clip((pr / (1 - pr)) * (len(a) / len(b)), 0.05, 20.0)
        rw = _hgb().fit(a, y[take_ref], sample_weight=w)
        auc_r = _safe_auc(y[te], rw.predict_proba(Z[te])[:, 1])
        rows.append((j, auc_f, auc_r, auc_l))
    df = pd.DataFrame(rows, columns=["window", "frozen", "reweighted", "local"])
    df["gap_total"] = df["local"] - df["frozen"]
    df["covariate"] = (
        (df["reweighted"] - df["frozen"]).clip(lower=0).clip(upper=df["gap_total"].clip(lower=0))
    )
    df["concept"] = (df["gap_total"] - df["covariate"]).clip(lower=0)
    return df


def window_coefficients(Z, y, edges, C_: float = 0.1) -> np.ndarray:
    """Coeficientes de uma regressão logística ajustada em cada janela (concept drift linear)."""
    coefs = []
    for j in range(len(edges) - 1):
        m = LogisticRegression(max_iter=400, C=C_).fit(
            Z[edges[j] : edges[j + 1]][:20000], y[edges[j] : edges[j + 1]][:20000]
        )
        coefs.append(m.coef_[0])
    return np.array(coefs)


def cosine_to_first(M: np.ndarray) -> np.ndarray:
    a = M[0]
    return np.array([float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)) for b in M])


def importance_by_window(
    Z, y, edges, names, ref_windows: int = 2, n_train: int = 4000, n_test: int = 3000, seed: int = 0
) -> pd.DataFrame:
    """Importância por permutação (queda de AUC) do modelo *congelado* em cada janela."""
    rng = np.random.default_rng(seed)
    take = rng.choice(np.arange(edges[0], edges[ref_windows]), n_train, replace=False)
    m = _hgb().fit(Z[take], y[take])
    cols = []
    for j in range(len(edges) - 1):
        idx = rng.choice(
            np.arange(edges[j], edges[j + 1]), min(n_test, edges[j + 1] - edges[j]), replace=False
        )
        if len(np.unique(y[idx])) < 2:
            cols.append(np.full(Z.shape[1], np.nan))
            continue
        imp = permutation_importance(m, Z[idx], y[idx], scoring="roc_auc", n_repeats=2, random_state=seed)
        cols.append(imp.importances_mean)
    return pd.DataFrame(np.array(cols).T, index=names, columns=range(len(edges) - 1))


# --------------------------------------------------------------------------- #
# Detectores online (numpy)                                                   #
# --------------------------------------------------------------------------- #


class DDM:
    """Drift Detection Method (Gama et al., 2004) sobre o fluxo de erros 0/1."""

    name = "DDM"

    def __init__(self, min_n: int = 30, warn: float = 2.0, out: float = 3.0):
        self.min_n, self.warn, self.out = min_n, warn, out
        self.reset()

    def reset(self):
        self.n, self.p = 1, 1.0
        self.s = 0.0
        self.p_min = self.s_min = np.inf
        self.ps_min = np.inf

    def update(self, err: float) -> bool:
        self.p += (err - self.p) / self.n
        self.n += 1
        self.s = np.sqrt(self.p * (1 - self.p) / self.n)
        if self.n < self.min_n:
            return False
        if self.p + self.s <= self.ps_min:
            self.p_min, self.s_min, self.ps_min = self.p, self.s, self.p + self.s
        if self.p + self.s > self.p_min + self.out * self.s_min:
            self.reset()
            return True
        return False


class PageHinkley:
    """Teste de Page-Hinkley (aumento da média do erro)."""

    name = "Page-Hinkley"

    def __init__(self, delta: float = 0.005, lam: float = 50.0, alpha: float = 0.9999, min_n: int = 30):
        self.delta, self.lam, self.alpha, self.min_n = delta, lam, alpha, min_n
        self.reset()

    def reset(self):
        self.n, self.mean, self.sum, self.min = 0, 0.0, 0.0, 0.0

    def update(self, err: float) -> bool:
        self.n += 1
        self.mean += (err - self.mean) / self.n
        self.sum = self.alpha * self.sum + (err - self.mean - self.delta)
        self.min = min(self.min, self.sum)
        if self.n >= self.min_n and self.sum - self.min > self.lam:
            self.reset()
            return True
        return False


class ADWIN:
    """ADWIN (Bifet & Gavaldà, 2007) simplificado: histograma exponencial de buckets + teste de corte.

    `update_block(soma, n)` insere n observações de uma vez (média = soma/n).
    """

    name = "ADWIN"

    def __init__(self, delta: float = 0.002, max_per_level: int = 5, max_window: int = 20000):
        self.delta, self.M, self.max_window = delta, max_per_level, max_window
        self.reset()

    def reset(self):
        self.buckets: list[list[float]] = []  # [n, soma], do mais antigo ao mais novo
        self.total_n = 0.0
        self.total_s = 0.0

    def _compress(self):
        changed = True
        while changed:
            changed = False
            counts: dict[int, list[int]] = {}
            for i, (n, _) in enumerate(self.buckets):
                counts.setdefault(int(np.log2(max(n, 1))), []).append(i)
            for lvl in sorted(counts):
                idx = counts[lvl]
                if len(idx) > self.M + 1:
                    i, j = idx[0], idx[1]
                    if j == i + 1:
                        a, b = self.buckets[i], self.buckets[j]
                        self.buckets[i] = [a[0] + b[0], a[1] + b[1]]
                        del self.buckets[j]
                        changed = True
                        break

    def update_block(self, s: float, n: int) -> bool:
        self.buckets.append([float(n), float(s)])
        self.total_n += n
        self.total_s += s
        self._compress()
        while self.total_n > self.max_window and len(self.buckets) > 1:
            n0, s0 = self.buckets.pop(0)
            self.total_n -= n0
            self.total_s -= s0
        if len(self.buckets) < 3:
            return False
        drift = False
        while True:
            n_tot, s_tot = self.total_n, self.total_s
            mean = s_tot / n_tot
            var = max(mean * (1 - mean), 1e-12)
            cut_at = None
            n0 = s0 = 0.0
            for i in range(len(self.buckets) - 1):
                n0 += self.buckets[i][0]
                s0 += self.buckets[i][1]
                n1, s1 = n_tot - n0, s_tot - s0
                if n0 < 10 or n1 < 10:
                    continue
                m = 1.0 / (1.0 / n0 + 1.0 / n1)
                dd = np.log(2.0 * np.log(max(n_tot, 2.0)) / self.delta)
                eps = np.sqrt(2.0 / m * var * dd) + 2.0 / (3.0 * m) * dd
                if abs(s0 / n0 - s1 / n1) > eps:
                    cut_at = i
                    break
            if cut_at is None:
                break
            for _ in range(cut_at + 1):
                n0_, s0_ = self.buckets.pop(0)
                self.total_n -= n0_
                self.total_s -= s0_
            drift = True
            if len(self.buckets) < 3:
                break
        return drift


class OnlineLogReg:
    """Regressão logística online (mini-batch RMSprop) — o *base learner* dos experimentos."""

    def __init__(self, d: int, lr: float = 0.01, l2: float = 1e-4):
        self.w = np.zeros(d + 1, np.float32)
        self.g2 = np.zeros_like(self.w)
        self.lr, self.l2 = lr, l2

    def proba(self, Z):
        return 1.0 / (1.0 + np.exp(-np.clip(Z @ self.w[:-1] + self.w[-1], -30, 30)))

    def partial_fit(self, Z, y):
        p = self.proba(Z)
        r = p - y
        g = np.append(Z.T @ r / len(y), r.mean()).astype(np.float32) + self.l2 * self.w
        self.g2 = 0.99 * self.g2 + 0.01 * g * g
        self.w -= self.lr * g / (np.sqrt(self.g2) + 1e-6)

    def refit(self, Z, y, C_: float = 1.0):
        if len(np.unique(y)) < 2:
            return
        m = LogisticRegression(max_iter=200, C=C_).fit(Z, y)
        self.w = np.append(m.coef_[0], m.intercept_[0]).astype(np.float32)
        self.g2 = np.zeros_like(self.w)


def run_stream(
    Z,
    y,
    detector=None,
    *,
    strategy: str = "adaptive",
    block: int = 100,
    warm: int = 2000,
    buffer: int = 1500,
    oracle_cps=None,
    lr: float = 0.01,
) -> dict:
    """Avaliação prequential (test-then-train) com laço fechado detector-refit.

    strategy:
      'frozen'  — modelo inicial nunca atualizado;
      'online'  — atualização contínua, sem detector;
      'adaptive'— online + detector; em alarme, refit na janela recente (`buffer`);
      'oracle'  — refit exatamente nos changepoints anotados (limite superior).
    Retorna erros por amostra a partir de `warm`, alarmes (posições absolutas) e probabilidades.
    """
    n, d = Z.shape
    model = OnlineLogReg(d, lr=lr)
    model.refit(Z[:warm], y[:warm])
    errs = np.zeros(n - warm, np.int8)
    probs = np.zeros(n - warm, np.float32)
    alarms: list[int] = []
    pending_oracle = sorted(oracle_cps or [])
    lag_alarm = None
    for lo in range(warm, n, block):
        hi = min(lo + block, n)
        zb, yb = Z[lo:hi], y[lo:hi]
        p = model.proba(zb)
        e = ((p > 0.5).astype(np.int8) != yb).astype(np.int8)
        errs[lo - warm : hi - warm] = e
        probs[lo - warm : hi - warm] = p
        if strategy != "frozen":
            model.partial_fit(zb, yb)
        if strategy == "adaptive" and detector is not None:
            fired = False
            if isinstance(detector, ADWIN):
                fired = detector.update_block(float(e.sum()), len(e))
            else:
                for v in e:
                    if detector.update(float(v)):
                        fired = True
            if fired:
                alarms.append(hi)
                a = max(0, hi - buffer)
                model.refit(Z[a:hi], y[a:hi])
                detector.reset()
        elif strategy == "oracle":
            while pending_oracle and pending_oracle[0] < hi:
                cp = pending_oracle.pop(0)
                if cp >= lo:
                    # o oráculo sabe o ponto exato, mas só tem rótulos *depois* dele: espera `buffer`
                    lag_alarm = cp
            if lag_alarm is not None and hi - lag_alarm >= min(buffer, 600):
                a = max(lag_alarm, hi - buffer)
                model.refit(Z[a:hi], y[a:hi])
                alarms.append(lag_alarm)
                lag_alarm = None
    return {"err": errs, "proba": probs, "alarms": alarms, "warm": warm}


def block_series(err: np.ndarray, size: int) -> np.ndarray:
    m = len(err) // size * size
    return err[:m].reshape(-1, size).mean(1)


def evaluate_alarms(alarms, cps, n: int, tol: int) -> dict:
    """Casa alarmes com mudanças anotadas: um alarme em [cp, cp+tol] é acerto (atraso = alarm−cp)."""
    alarms = sorted(alarms)
    used = set()
    delays, hits = [], 0
    for cp in cps:
        cand = [a for a in alarms if cp <= a <= cp + tol and a not in used]
        if cand:
            used.add(cand[0])
            delays.append(cand[0] - cp)
            hits += 1
    fp = len([a for a in alarms if a not in used])
    return {
        "n_alarms": len(alarms),
        "hits": hits,
        "recall": hits / max(len(cps), 1),
        "precision": hits / max(len(alarms), 1) if alarms else np.nan,
        "false_alarms": fp,
        "mean_delay": float(np.mean(delays)) if delays else np.nan,
        "delays": delays,
    }


# --------------------------------------------------------------------------- #
# Change points offline                                                       #
# --------------------------------------------------------------------------- #


def block_means(Z: np.ndarray, size: int) -> np.ndarray:
    m = len(Z) // size * size
    B = Z[:m].reshape(-1, size, Z.shape[1]).mean(1)
    sd = B.std(0)
    sd[sd < 1e-8] = 1
    return (B - B.mean(0)) / sd


def binseg(X: np.ndarray, max_bkps: int = 10, min_size: int = 5):
    """Binary segmentation (custo L2 de mudança de média).

    Retorna (breakpoints, ganhos) na ordem de seleção.
    """
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    c1 = np.vstack([np.zeros(X.shape[1]), np.cumsum(X, 0)])
    c2 = np.concatenate([[0], np.cumsum((X**2).sum(1))])

    def cost(a, b):
        n = b - a
        s = c1[b] - c1[a]
        return (c2[b] - c2[a]) - (s @ s) / n

    def best_split(a, b):
        best, bt = 0.0, None
        base = cost(a, b)
        for t in range(a + min_size, b - min_size + 1):
            gain = base - cost(a, t) - cost(t, b)
            if gain > best:
                best, bt = gain, t
        return best, bt

    segs = [(0, len(X))]
    cand = {segs[0]: best_split(0, len(X))}
    bkps, gains = [], []
    for _ in range(max_bkps):
        seg = max(cand, key=lambda s: cand[s][0])
        g, t = cand.pop(seg)
        if t is None or g <= 0:
            break
        bkps.append(t)
        gains.append(g)
        for s in [(seg[0], t), (t, seg[1])]:
            cand[s] = best_split(*s) if s[1] - s[0] >= 2 * min_size else (0.0, None)
    return bkps, gains


def match_changepoints(found, truth, tol: int):
    """Erro de localização médio (em amostras) e cobertura entre change points achados e verdadeiros."""
    found = sorted(found)
    errs = []
    for t in truth:
        if found:
            d = min(abs(f - t) for f in found)
            errs.append(d if d <= tol else np.nan)
    errs = np.array(errs, float)
    return {
        "covered": int(np.sum(~np.isnan(errs))),
        "of": len(truth),
        "mean_abs_error": float(np.nanmean(errs)) if np.any(~np.isnan(errs)) else np.nan,
    }


# --------------------------------------------------------------------------- #
# Recorrência de regimes                                                      #
# --------------------------------------------------------------------------- #


def cluster_windows(M: np.ndarray, k: int):
    """Agrupamento hierárquico das janelas pela matriz de distâncias (MMD)."""
    D = np.sqrt(np.clip(M, 0, None))
    np.fill_diagonal(D, 0)
    Lk = linkage(squareform(D, checks=False), "average")
    return fcluster(Lk, k, criterion="maxclust"), leaves_list(Lk), Lk


# --------------------------------------------------------------------------- #
# Helpers de plot                                                             #
# --------------------------------------------------------------------------- #


def heat(
    ax,
    data: pd.DataFrame | np.ndarray,
    *,
    cmap=None,
    center=None,
    vmin=None,
    vmax=None,
    cbar_label=None,
    xticklabels=None,
    yticklabels=None,
    annot=False,
    fmt=".2f",
    cbar=True,
):
    kw = {}
    if center is not None:
        kw["center"] = center
    h = sns.heatmap(
        data,
        ax=ax,
        cmap=cmap or SEQ,
        vmin=vmin,
        vmax=vmax,
        annot=annot,
        fmt=fmt,
        xticklabels=xticklabels if xticklabels is not None else "auto",
        yticklabels=yticklabels if yticklabels is not None else "auto",
        cbar=cbar,
        cbar_kws={"label": cbar_label, "shrink": 0.8} if cbar else None,
        linewidths=0,
        **kw,
    )
    ax.grid(False)
    ax.tick_params(length=0)
    ax.tick_params(axis="y", labelrotation=0)
    return h


def ridgeline(
    ax,
    series_by_window: list[np.ndarray],
    labels: list[str],
    *,
    bins: int = 200,
    overlap: float = 1.8,
    cmap=None,
):
    """Ridgeline (joyplot) de densidades por janela usando KDE gaussiana."""
    cmap = cmap or SEQ_COOL
    allv = np.concatenate(series_by_window)
    lo, hi = np.quantile(allv, [0.005, 0.995])
    xs = np.linspace(lo, hi, bins)
    dens = []
    for s in series_by_window:
        s = s[(s >= lo) & (s <= hi)]
        s = s if len(s) <= 6000 else np.random.default_rng(0).choice(s, 6000, replace=False)
        dens.append(stats.gaussian_kde(s)(xs) if len(np.unique(s)) > 3 else np.zeros_like(xs))
    peak = max(d.max() for d in dens) or 1
    k = len(dens)
    for i, d in enumerate(dens):
        y0 = (k - i) * 1.0
        col = cmap(0.33 + 0.56 * i / max(k - 1, 1))
        ax.fill_between(xs, y0, y0 + overlap * d / peak, color=col, alpha=0.85, lw=0, zorder=i + 2)
        ax.plot(xs, y0 + overlap * d / peak, color="white", lw=0.8, zorder=i + 3)
    ax.set_yticks([(k - i) for i in range(k)])
    ax.set_yticklabels(labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(lo, hi)


def style_axes_clean(ax):
    ax.grid(axis="x", visible=False)


def legend_out(ax, **kw):
    return ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), **kw)


# --------------------------------------------------------------------------- #
# Extras: velocidade do drift, estrutura de correlação, PCA, janelas por bloco #
# --------------------------------------------------------------------------- #


def domain_auc_prev_series(Z, edges, n: int = 3000) -> np.ndarray:
    """AUC do domain classifier entre janelas *consecutivas* (velocidade da mudança)."""
    out = [np.nan]
    for j in range(1, len(edges) - 1):
        out.append(domain_auc(Z[edges[j - 1] : edges[j]], Z[edges[j] : edges[j + 1]], n, seed=j))
    return np.array(out)


def corr_drift(X: pd.DataFrame, edges, ref_windows: int = 2):
    """Distância de Frobenius normalizada entre a matriz de correlação de cada janela e a da referência."""
    ref = X.iloc[edges[0] : edges[ref_windows]].corr().fillna(0).to_numpy()
    vals, mats = [], []
    for j in range(len(edges) - 1):
        c = X.iloc[edges[j] : edges[j + 1]].corr().fillna(0).to_numpy()
        mats.append(c)
        vals.append(np.linalg.norm(c - ref) / X.shape[1])
    return np.array(vals), ref, mats


def pca_scores(Z: np.ndarray, ref_n: int, k: int = 2):
    """PCA ajustado só na referência e aplicado ao fluxo inteiro."""
    from sklearn.decomposition import PCA

    p = PCA(k, random_state=0).fit(Z[:ref_n])
    return p.transform(Z), p


def edges_from_changepoints(n: int, cps) -> np.ndarray:
    return np.array([0, *cps, n], dtype=int)


def centers(edges) -> np.ndarray:
    return (edges[:-1] + edges[1:]) / 2


def thousands(ax, axis: str = "x"):
    f = mpl.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if abs(v) >= 1000 else f"{v:.0f}")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(f)


def kswin_alarms(
    S: np.ndarray,
    ref_len: int = 1500,
    win: int = 500,
    step: int = 250,
    alpha: float = 1e-8,
    cooldown: int = 1500,
) -> list[int]:
    """Detector **não supervisionado** (sem rótulos): KS entre janela recente e referência deslizante.

    `S` são scores de baixa dimensão (ex.: 3 primeiras componentes principais).
    Aplica Bonferroni sobre as colunas;
    após um alarme a referência é reiniciada na janela recente.
    """
    n, k = S.shape
    alarms: list[int] = []
    t, last, ref_start = ref_len + win, -cooldown, 0
    while t <= n:
        recent = S[t - win : t]
        ref = S[max(ref_start, t - win - ref_len) : t - win]
        if len(ref) >= ref_len // 2:
            p = k * min(stats.ks_2samp(ref[:, j], recent[:, j]).pvalue for j in range(k))
            if p < alpha and t - last >= cooldown:
                alarms.append(t)
                last, ref_start = t, t - win
        t += step
    return alarms
