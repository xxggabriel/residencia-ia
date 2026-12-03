"""Construtores de figuras (alto nível) usados pelos notebooks de drift."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from benchmark_plot_style import POLICY_COLORS as BENCHMARK_COLORS
from drift_toolkit import (
    CYCLE,
    DIV,
    SEQ,
    SEQ_COOL,
    C,
    add_caption,
    annotate_extremes,
    headline,
    heat,
    mark_changepoints,
    smooth,
    thousands,
)
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D

STRAT_COLORS = {
    "Congelado": BENCHMARK_COLORS["frozen"],
    "Online (sem detector)": BENCHMARK_COLORS["online"],
    "DDM": BENCHMARK_COLORS["ddm"],
    "Page-Hinkley": C["orange"],
    "ADWIN": BENCHMARK_COLORS["adwin"],
    "Oráculo (CP anotados)": BENCHMARK_COLORS["oracle"],
}


def _cp_windows(edges, cps):
    """Posição (fracionária) de cada changepoint no eixo de colunas de um heatmap de janelas."""
    out = []
    for c in cps or []:
        w = int(np.searchsorted(edges, c, side="right") - 1)
        w = min(max(w, 0), len(edges) - 2)
        out.append(w + (c - edges[w]) / (edges[w + 1] - edges[w]))
    return out


def _xticks(ax, labels, every=None):
    k = len(labels)
    every = every or max(1, k // 12)
    ax.set_xticks(np.arange(k)[::every] + 0.5)
    ax.set_xticklabels([labels[i] for i in range(0, k, every)], rotation=0)


def _xticks_line(ax, labels, every=None):
    k = len(labels)
    every = every or max(1, k // 12)
    ax.set_xticks(np.arange(k)[::every] + 0.5)
    ax.set_xticklabels([labels[i] for i in range(0, k, every)])


def plot_univariate(
    tbl,
    floor,
    xlabels,
    *,
    edges=None,
    cps=None,
    max_feats=22,
    effect_name="KS (numérica) / TV (categórica)",
    title=None,
    subtitle=None,
):
    eff = tbl.pivot(index="feature", columns="window", values="effect")
    ps = tbl.pivot(index="feature", columns="window", values="psi")
    order = eff.max(axis=1).sort_values(ascending=False).index[:max_feats]
    eff, ps = eff.loc[order], ps.loc[order]
    fl = floor["effect"].reindex(order)
    above = eff.sub(fl, axis=0) > 0
    h = 0.30 * len(order) + 3.2
    fig = plt.figure(figsize=(16, h), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.35, 0.8])
    ax1, ax2, ax3 = (fig.add_subplot(g) for g in gs)

    sns.heatmap(eff, ax=ax1, cmap=SEQ, vmin=0, cbar_kws={"label": effect_name, "shrink": 0.7}, linewidths=0)
    sns.heatmap(eff, ax=ax1, mask=above, cmap=ListedColormap(["#EEF0F6"]), cbar=False, linewidths=0)
    ax1.set_title("Efeito por janela vs. referência")
    ax1.set_xlabel("janela")
    ax1.set_ylabel("")
    ax1.tick_params(axis="y", labelrotation=0)
    _xticks(ax1, xlabels)
    ax1.grid(False)
    ax1.tick_params(length=0)

    bounds = [0, 0.1, 0.25, 0.5, 1.0, max(float(np.nanmax(ps.to_numpy())), 1.01) + 1e-9]
    cmap = ListedColormap(SEQ(np.linspace(0.08, 0.9, 5)))
    sns.heatmap(
        ps,
        ax=ax2,
        cmap=cmap,
        norm=BoundaryNorm(bounds, cmap.N),
        cbar_kws={"shrink": 0.7, "label": "PSI", "ticks": bounds[:-1]},
        linewidths=0,
        yticklabels=False,
    )
    ax2.set_title("PSI (0,1 moderado · 0,25 forte)")
    ax2.set_xlabel("janela")
    ax2.set_ylabel("")
    _xticks(ax2, xlabels)
    ax2.grid(False)
    ax2.tick_params(length=0)

    if cps is not None and edges is not None:
        for x in _cp_windows(edges, cps):
            for a_ in (ax1, ax2):
                a_.axvline(x, color=C["cyan"], lw=1.6, ls=(0, (3, 2)))
    y = np.arange(len(order))[::-1] + 0.5
    ax3.barh(y, eff.max(axis=1).values, color=C["blue"], height=0.6, label="pico de efeito")
    ax3.scatter(fl.values, y, color=C["orange"], zorder=3, s=26, label="piso de ruído (p95)")
    ax3.set_yticks(y)
    ax3.set_yticklabels([])
    ax3.set_ylim(0, len(order))
    ax3.set_title("Pico vs. ruído")
    ax3.set_xlabel(effect_name.split(" ")[0])
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)
    ax3.grid(axis="y", visible=False)
    headline(
        fig,
        title or "Data drift univariado",
        subtitle
        or "Células cinza = dentro do piso de ruído da referência (flutuação amostral sob estacionariedade). Variáveis ordenadas pelo pico de efeito.",  # noqa: E501
    )
    return fig


def plot_multivariate(
    xs,
    mmd,
    mmd_floor,
    auc,
    auc_floor,
    auc_prev,
    *,
    cps=None,
    xlabel="amostras",
    unit=None,
    prev_title="Velocidade: janela vs. anterior",
    prev_ylabel="AUC entre janelas consecutivas",
    title="Data drift multivariado",
    subtitle="Detecta mudanças na distribuição conjunta — inclusive as que nenhuma variável isolada revela.",
):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), constrained_layout=True)
    for ax in axes:
        mark_changepoints(ax, cps)
    ax = axes[0]
    ax.fill_between(xs, 0, mmd_floor, color=C["grid"])
    ax.plot(xs, mmd, "-o", color=C["blue"], ms=4)
    annotate_extremes(ax, xs, mmd, fmt="{:.3f}", color=C["blue"])
    ax.set_title("MMD² vs. referência")
    ax.set_ylabel("MMD² (kernel RBF)")
    ax = axes[1]
    ax.axhspan(0.5, auc_floor, color=C["grid"])
    ax.plot(xs, auc, "-o", color=C["orange"], ms=4)
    annotate_extremes(ax, xs, auc, fmt="AUC {:.2f}", color=C["orange"], dy=8)
    ax.set_ylim(0.45, 1.06)
    ax.set_title("Domain classifier vs. referência")
    ax.set_ylabel("AUC (0,5 = indistinguível)")
    ax = axes[2]
    ax.axhspan(0.5, auc_floor, color=C["grid"])
    ax.plot(xs, auc_prev, "-o", color=C["green"], ms=4)
    annotate_extremes(ax, xs, auc_prev, fmt="AUC {:.2f}", color=C["green"], dy=8)
    ax.set_ylim(0.45, 1.06)
    ax.set_title(prev_title)
    ax.set_ylabel(prev_ylabel)
    for ax in axes:
        ax.set_xlabel(xlabel)
        if unit is None:
            thousands(ax)
    headline(fig, title, subtitle)
    return fig


def plot_pca(
    Z2,
    y,
    edges,
    evr,
    *,
    cps=None,
    ref_windows=2,
    max_pts=4000,
    seed=0,
    xlabel_prefix="PC",
    title=None,
    subtitle=None,
):
    """Densidade 2D da referência vs. último período + trajetória dos centroides por janela."""
    rng = np.random.default_rng(seed)
    k = len(edges) - 1
    groups = [
        ("referência", slice(edges[0], edges[ref_windows]), C["blue"]),
        ("meio do fluxo", slice(edges[k // 2 - 1], edges[k // 2 + 1]), C["green"]),
        ("fim do fluxo", slice(edges[k - ref_windows], edges[k]), C["orange"]),
    ]
    fig, axes = plt.subplots(
        1, 2, figsize=(14, 5.4), constrained_layout=True, gridspec_kw={"width_ratios": [1.1, 1]}
    )
    ax = axes[0]
    lo, hi = np.percentile(Z2[:, :2], [1, 99], axis=0)
    for name, sl, col in groups:
        pts = Z2[sl, :2]
        pts = pts[rng.choice(len(pts), min(max_pts, len(pts)), replace=False)]
        sns.kdeplot(
            x=pts[:, 0],
            y=pts[:, 1],
            ax=ax,
            levels=[0.15, 0.4, 0.7],
            color=col,
            linewidths=1.8,
            fill=False,
            warn_singular=False,
        )
        sns.kdeplot(
            x=pts[:, 0],
            y=pts[:, 1],
            ax=ax,
            levels=[0.4, 1.0],
            color=col,
            fill=True,
            alpha=0.12,
            warn_singular=False,
        )
        ax.plot([], [], color=col, lw=3, label=name)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel(f"{xlabel_prefix}1 ({evr[0]:.0%} da variância)")
    ax.set_ylabel(f"{xlabel_prefix}2 ({evr[1]:.0%})")
    ax.set_title("Onde está a massa de dados em cada período")
    ax.legend(loc="upper right")
    ax = axes[1]
    cx = np.array([Z2[edges[j] : edges[j + 1], 0].mean() for j in range(k)])
    cy = np.array([Z2[edges[j] : edges[j + 1], 1].mean() for j in range(k)])
    ax.quiver(
        cx[:-1],
        cy[:-1],
        np.diff(cx),
        np.diff(cy),
        angles="xy",
        scale_units="xy",
        scale=1,
        color=C["muted"],
        width=0.0035,
        alpha=0.55,
        zorder=1,
    )
    ax.scatter(cx, cy, color=C["blue"], s=210, edgecolor="white", linewidth=1.5, zorder=3)
    for j in range(k):
        ax.annotate(
            str(j + 1),
            (cx[j], cy[j]),
            ha="center",
            va="center",
            fontsize=7.5,
            color="white",
            fontweight="bold",
            zorder=4,
        )
    ax.set_xlabel(f"{xlabel_prefix}1")
    ax.set_ylabel(f"{xlabel_prefix}2")
    ax.set_title("Trajetória do centro de cada janela (números = janela)")
    headline(
        fig,
        title or "Geometria do drift",
        subtitle
        or (
            "PCA ajustado só na referência: o fluxo se afasta, volta ou apenas gira em torno da região "
            "inicial?"
        ),
    )
    return fig


def plot_similarity(
    M,
    labels,
    clusters,
    leaves,
    *,
    cps_win=None,
    k=None,
    title="Recorrência de regimes",
    subtitle="Blocos quadrados = regimes estáveis; faixas fora da diagonal com cor clara = conceito que retorna.",  # noqa: E501
):
    k = k or len(set(clusters))
    fig = plt.figure(figsize=(15, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 0.07])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    sns.heatmap(
        M,
        ax=ax1,
        cmap=SEQ,
        xticklabels=False,
        yticklabels=False,
        cbar_kws={"label": "MMD² entre janelas", "shrink": 0.75},
        linewidths=0,
    )
    ax1.set_title("Similaridade temporal entre janelas")
    ax1.grid(False)
    for c in cps_win or []:
        ax1.axvline(c, color="white", lw=1, ls=(0, (3, 3)))
        ax1.axhline(c, color="white", lw=1, ls=(0, (3, 3)))
    Mo = M[np.ix_(leaves, leaves)]
    sns.heatmap(
        Mo,
        ax=ax2,
        cmap=SEQ,
        xticklabels=[labels[i] for i in leaves],
        yticklabels=[labels[i] for i in leaves],
        cbar=False,
        linewidths=0,
    )
    ax2.set_title("Reordenada por agrupamento hierárquico")
    ax2.grid(False)
    ax2.tick_params(length=0, labelsize=7)
    pal = sns.color_palette(CYCLE, k)
    ax3.imshow(np.array([[pal[c - 1] for c in clusters]]), aspect="auto")
    ax3.set_yticks([])
    ax3.set_xticks(np.arange(len(labels))[:: max(1, len(labels) // 12)])
    ax3.set_xticklabels([labels[i] for i in range(0, len(labels), max(1, len(labels) // 12))])
    ax3.set_title(f"Regime (k={k}) ao longo do tempo — cores repetidas = recorrência", fontsize=10)
    ax3.grid(False)
    headline(fig, title, subtitle)
    return fig


def plot_label(rate, chi, *, cps=None, unit_x=True, title=None, subtitle=None):
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(
        1, 2, figsize=(15, 4.2), constrained_layout=True, gridspec_kw={"width_ratios": [1.6, 1]}
    )
    ax = axes[0]
    mark_changepoints(ax, cps)
    ax.fill_between(rate["center"], rate["lo"], rate["hi"], color=C["blue"], alpha=0.2, lw=0)
    ax.plot(rate["center"], rate["rate"], "-o", color=C["blue"], ms=4)
    ax.axhline(rate["rate"].iloc[0], color=C["muted"], lw=1, ls=":")
    annotate_extremes(ax, rate["center"], rate["rate"], fmt="{:.1%}", color=C["blue"])
    annotate_extremes(ax, rate["center"], rate["rate"], fmt="{:.1%}", mode="min", color=C["blue"])
    ax.set_ylabel("P(y = 1)")
    ax.set_xlabel("amostras")
    thousands(ax)
    ax.set_title("Prior da classe positiva por janela (IC 95% de Wilson)")
    ax = axes[1]
    ax.bar(
        chi["window"] + 1,
        chi["phi"],
        color=[C["orange"] if p < 1e-3 else C["grid"] for p in chi["p"]],
        width=0.7,
    )
    ax.set_title("Tamanho de efeito (φ) vs. referência")
    ax.set_xlabel("janela")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("φ  (laranja: p<0,001)")
    headline(
        fig,
        title or "Label drift  P(y)",
        subtitle
        or "Mudança na frequência da classe-alvo; com n grande todo p-valor é minúsculo — leia o tamanho do efeito.",  # noqa: E501
    )
    return fig


def plot_transfer(M, labels, *, title=None, subtitle=None):
    k = len(M)
    diag = np.diag(M)
    rel = M - diag[None, :]  # desempenho relativo ao 'teto' local da coluna
    fig, axes = plt.subplots(
        1, 3, figsize=(17, 5.2), constrained_layout=True, gridspec_kw={"width_ratios": [1.1, 1.1, 0.9]}
    )
    heat(
        axes[0],
        M,
        cmap=SEQ,
        cbar_label="AUC",
        xticklabels=labels if k <= 24 else False,
        yticklabels=labels if k <= 24 else False,
    )
    axes[0].set_title("AUC: treino (linha) x teste (coluna)")
    axes[0].set_xlabel("janela de teste")
    axes[0].set_ylabel("janela de treino")
    lim = float(np.nanpercentile(np.abs(rel), 98))
    heat(
        axes[1],
        rel,
        cmap=DIV,
        center=0,
        vmin=-lim,
        vmax=lim,
        cbar_label="ΔAUC vs. modelo local",
        xticklabels=labels if k <= 24 else False,
        yticklabels=False,
    )
    axes[1].set_title("Perda de transferência (vs. teto local)")
    axes[1].set_xlabel("janela de teste")
    lags = np.arange(0, k)
    mean_by_lag = [np.nanmean(np.diag(rel, off)) for off in lags]
    mean_by_lag_neg = [np.nanmean(np.diag(rel, -off)) for off in lags]
    ax = axes[2]
    ax.plot(lags, mean_by_lag, "-o", color=C["orange"], ms=3, label="treino no passado, teste no futuro")
    ax.plot(lags, mean_by_lag_neg, "-o", color=C["blue"], ms=3, label="treino no futuro, teste no passado")
    ax.axhline(0, color=C["muted"], lw=1)
    ax.set_xlabel("distância entre janelas (lag)")
    ax.set_ylabel("ΔAUC médio")
    ax.set_title("Decaimento por lag")
    ax.legend()
    headline(
        fig,
        title or "Concept drift: matriz de transferência",
        subtitle
        or "Se o modelo perde AUC quanto mais longe a janela de teste, a relação P(y|x) está mudando — não só P(x).",  # noqa: E501
    )
    return fig


def plot_decomposition(df, xlabels, *, cps_win=None, title=None, subtitle=None):
    fig, axes = plt.subplots(
        1, 2, figsize=(15, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.2]}
    )
    ax = axes[0]
    x = df["window"].to_numpy()
    ax.plot(x, df["local"], "-o", ms=4, color=C["green"], label="local (teto)")
    ax.plot(x, df["reweighted"], "-o", ms=4, color=C["violet"], label="congelado + reponderado")
    ax.plot(x, df["frozen"], "-o", ms=4, color=C["muted"], label="congelado")
    ax.set_ylabel("AUC")
    ax.set_xlabel("janela")
    ax.set_title("Desempenho por modelo")
    ax.legend(loc="lower left")
    ax = axes[1]
    ax.bar(x, df["covariate"], color=C["blue"], label="explicado por covariate shift", width=0.75)
    ax.bar(
        x,
        df["concept"],
        bottom=df["covariate"],
        color=C["orange"],
        label="resíduo = concept drift",
        width=0.75,
    )
    ax.set_ylabel("ganho de AUC possível")
    ax.set_xlabel("janela")
    ax.set_title("Decomposição da perda")
    ax.legend(loc="upper left")
    for a in axes:
        step = max(1, len(xlabels) // 12)
        a.set_xticks(x[::step])
        a.set_xticklabels([xlabels[int(i)] for i in x[::step]])
    headline(
        fig,
        title or "Covariate shift vs. concept drift",
        subtitle
        or "Reponderando a referência por p_j(x)/p_ref(x), o que sobra de diferença para o modelo local é mudança em P(y|x).",  # noqa: E501
    )
    return fig


def plot_coefficients(coefs, names, cos, xlabels, *, top=16, title=None, subtitle=None):
    var = coefs.std(0)
    sel = np.argsort(var)[::-1][:top]
    sub = pd.DataFrame(coefs[:, sel].T, index=[names[i] for i in sel], columns=range(len(coefs)))
    fig, axes = plt.subplots(
        1, 2, figsize=(16, 0.3 * top + 3.4), constrained_layout=True, gridspec_kw={"width_ratios": [1.6, 1]}
    )
    lim = float(np.percentile(np.abs(sub.to_numpy()), 98))
    sns.heatmap(
        sub,
        ax=axes[0],
        cmap=DIV,
        center=0,
        vmin=-lim,
        vmax=lim,
        cbar_kws={"label": "coeficiente (padronizado)", "shrink": 0.8},
        linewidths=0,
    )
    axes[0].set_title(f"Coeficientes por janela — {top} variáveis que mais mudam")
    axes[0].set_xlabel("janela")
    axes[0].grid(False)
    axes[0].tick_params(length=0)
    axes[0].tick_params(axis="y", labelrotation=0)
    _xticks(axes[0], xlabels)
    axes[1].plot(np.arange(len(cos)) + 0.5, cos, "-o", color=C["violet"], ms=4)
    _xticks_line(axes[1], xlabels)
    axes[1].axhline(1, color=C["muted"], lw=1, ls=":")
    axes[1].set_ylim(min(0, np.nanmin(cos) - 0.05), 1.05)
    axes[1].set_xlabel("janela")
    axes[1].set_ylabel("cosseno(coef_j, coef_0)")
    axes[1].set_title("Rotação do vetor de coeficientes")
    headline(
        fig,
        title or "Concept drift no nível do modelo",
        subtitle
        or "Coeficientes de uma regressão logística ajustada em cada janela: sinais que invertem = fronteira de decisão mudou.",  # noqa: E501
    )
    return fig


def plot_importance(imp, xlabels, *, top=14, title=None, subtitle=None):
    order = imp.abs().max(axis=1).sort_values(ascending=False).index[:top]
    sub = imp.loc[order]
    fig, ax = plt.subplots(figsize=(11, 0.3 * top + 2.8), constrained_layout=True)
    sns.heatmap(
        sub,
        ax=ax,
        cmap=SEQ_COOL,
        vmin=0,
        cbar_kws={"label": "queda de AUC ao permutar", "shrink": 0.8},
        linewidths=0,
    )
    ax.set_xlabel("janela")
    ax.set_title("Importância por permutação do modelo congelado, por janela")
    ax.grid(False)
    ax.tick_params(length=0)
    ax.tick_params(axis="y", labelrotation=0)
    _xticks(ax, xlabels)
    headline(
        fig,
        title or "Quem sustenta a previsão em cada período?",
        subtitle
        or "Variáveis cuja importância desaparece (ou surge) indicam que a regra aprendida na referência deixou de valer.",  # noqa: E501
    )
    return fig


def plot_detectors(
    results,
    y,
    edges_n,
    *,
    cps=None,
    roll=3000,
    warm=2000,
    title="Detectores de concept drift em laço fechado",
):
    """`results`: dict nome → saída de run_stream. Painel superior: acurácia móvel; inferior: alarmes."""
    fig = plt.figure(figsize=(16, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1])
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax)
    for name, r in results.items():
        acc = 1 - smooth(r["err"].astype(float), roll)
        xs = np.arange(len(acc)) + r["warm"]
        ax.plot(
            xs[::50],
            acc[::50],
            color=STRAT_COLORS.get(name, C["ink"]),
            lw=1.8 if name != "Congelado" else 1.4,
            label=f"{name} ({(1 - r['err'].mean()):.3f})",
            alpha=0.95,
        )
    mark_changepoints(ax, cps)
    ax.set_ylabel(f"acurácia (média móvel {roll:,})".replace(",", "."))
    ax.legend(ncol=3, loc="lower left", fontsize=8.5)
    ax.set_title("Prequential: test-then-train")
    rows = [(k, r) for k, r in results.items() if k in ("DDM", "Page-Hinkley", "ADWIN")]
    for i, (name, r) in enumerate(rows):
        ax2.vlines(r["alarms"], i - 0.35, i + 0.35, color=STRAT_COLORS[name], lw=1.6)
    mark_changepoints(ax2, cps, label=None)
    ax2.set_yticks(range(len(rows)))
    ax2.set_yticklabels([k for k, _ in rows])
    ax2.set_ylim(-0.7, len(rows) - 0.3)
    ax2.set_xlabel("amostras")
    ax2.set_title("Alarmes de drift (cada traço = refit do modelo)")
    ax2.grid(axis="y", visible=False)
    thousands(ax2)
    headline(
        fig,
        title,
        "O modelo é refeito na janela recente a cada alarme; linhas tracejadas = mudanças anotadas (quando existem).",  # noqa: E501
    )
    return fig


def plot_changepoints(
    xs_block,
    series,
    bkps,
    gains,
    *,
    cps=None,
    size=1000,
    ylabel="PC1 das médias por bloco",
    err_series=None,
    err_label="erro do modelo congelado",
    title="Change points offline",
    panel_title="Segmentação offline (média multivariada por bloco)",
    subtitle="Binary segmentation sobre as médias padronizadas de todas as variáveis — não usa rótulos nem modelo.",  # noqa: E501
):
    fig = plt.figure(figsize=(16, 6.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[0.8, 2.2])
    axg = fig.add_subplot(gs[:, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 1], sharex=ax1)
    axg.bar(range(1, len(gains) + 1), np.array(gains) / max(gains), color=C["blue"], width=0.7)
    axg.set_xlabel("k-ésimo changepoint")
    axg.set_ylabel("ganho relativo")
    axg.set_title("Ganho (cotovelo)")
    axg.grid(axis="x", visible=False)
    ax1.plot(xs_block, series, color=C["ink"], lw=1.3)
    ax2.plot(xs_block, err_series, color=C["orange"], lw=1.3) if err_series is not None else None
    for a in (ax1, ax2):
        mark_changepoints(a, cps, label="anotado" if a is ax1 else None)
        for i, b in enumerate(bkps):
            a.axvline(
                b * size,
                color=C["green"],
                lw=2,
                alpha=0.9,
                label="detectado (binseg)" if (i == 0 and a is ax1) else None,
            )
    ax1.set_ylabel(ylabel)
    ax1.legend(loc="upper right")
    ax2.set_ylabel(err_label)
    ax2.set_xlabel("amostras")
    thousands(ax2)
    ax1.set_title(panel_title)
    headline(fig, title, subtitle)
    return fig


def plot_dashboard(signals: dict, xlabels, *, title="Painel de drift ao longo do tempo", subtitle=None):
    """Cada linha é um sinal normalizado em [0,1] (mín→máx da própria linha)."""
    df = pd.DataFrame(signals).T
    norm = df.sub(df.min(axis=1), axis=0).div((df.max(axis=1) - df.min(axis=1)).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(15, 0.55 * len(df) + 2.4), constrained_layout=True)
    sns.heatmap(
        norm,
        ax=ax,
        cmap=SEQ,
        cbar_kws={"label": "intensidade relativa (0 = mín da linha, 1 = máx)", "shrink": 0.8},
        linewidths=1.5,
        linecolor="white",
        vmin=0,
        vmax=1,
    )
    ax.set_xlabel("janela")
    ax.grid(False)
    ax.tick_params(length=0)
    _xticks(ax, xlabels)
    headline(
        fig,
        title,
        subtitle
        or "Linhas que acendem juntas apontam o mesmo evento por ângulos diferentes (distribuição, rótulo, desempenho).",  # noqa: E501
    )
    return fig


# --------------------------------------------------------------------------- #
# Legendas padrão "Como ler" (podem ser trocadas com caption=...)             #
# --------------------------------------------------------------------------- #

CAPTIONS = {
    "plot_univariate": (
        "cada linha é uma variável e cada coluna uma janela comparada à referência (as primeiras janelas). A "
        "cor mede o tamanho do efeito (KS para numéricas, TV para categóricas); cinza = indistinguível do "
        "ruído de amostragem. À direita, o pico de cada variável (barra) contra o nível de ruído (ponto "
        "laranja): barra muito acima do ponto = drift real."
    ),
    "plot_multivariate": (
        "os dois primeiros painéis medem quanto cada janela se distingue da referência. A faixa cinza "
        "mostra o nível esperado sem drift. O título do painel direito indica os períodos comparados. "
        "Picos sinalizam maior diferença entre eles. As etiquetas mostram os máximos de cada curva."
    ),
    "plot_pca": (
        "as curvas de nível mostram onde fica a massa de dados em três momentos. Se as curvas coincidem, o "
        "fluxo ocupa a mesma região; se se afastam, há deslocamento das entradas. À direita, cada bolinha é "
        "o centro de uma janela e as setas mostram o caminho percorrido."
    ),
    "plot_similarity": (
        "cada célula compara duas janelas pela MMD² (claro = parecidas). Blocos claros na diagonal são "
        "períodos estáveis; manchas claras longe da diagonal mostram o mesmo regime voltando. A faixa "
        "inferior pinta cada janela com o seu grupo (cores repetidas = recorrência)."
    ),
    "plot_label": (
        "à esquerda, a frequência da classe positiva por janela com intervalo de 95% (linha pontilhada = "
        "nível da primeira janela). À direita, o tamanho do efeito (φ) frente à referência: laranja = "
        "diferença significativa (p<0,001), mas o que importa é a altura da barra."
    ),
    "plot_transfer": (
        "esquerda: AUC de um modelo treinado na janela da linha e avaliado na da coluna (a diagonal é o "
        "teto: treino e teste na mesma janela). Meio: quanto cada célula perde frente a esse teto. Direita: "
        "perda média conforme a distância no tempo entre treino e teste."
    ),
    "plot_decomposition": (
        "esquerda: AUC do modelo congelado, do congelado reponderado pela mudança das entradas e do modelo "
        "local (teto). Direita: do ganho possível do modelo local, o azul é explicado só pela mudança nas "
        "entradas (covariate shift) e o laranja é o que sobra, isto é, mudança na regra P(y|x)."
    ),
    "plot_coefficients": (
        "cada linha é uma variável e cada coluna uma regressão logística ajustada naquela janela. "
        "Verde-petróleo indica associação positiva com a classe-alvo, e laranja, associação negativa. "
        "À direita, o cosseno compara a direção dos coeficientes com a da primeira janela "
        "(1 = mesma direção)."
    ),
    "plot_importance": (
        "queda de AUC quando cada variável é embaralhada, para o modelo treinado apenas na referência. "
        "Células mais claras = o modelo antigo depende menos da variável naquele período."
    ),
    "plot_detectors": (
        "em cima, a acurácia (média móvel) de cada estratégia, com a acurácia total na legenda; embaixo, "
        "quando cada detector disparou (cada traço é um refit do modelo). Linhas tracejadas = mudanças de "
        "referência."
    ),
    "plot_changepoints": (
        "esquerda: ganho de cada corte sucessivo (o cotovelo indica quantas mudanças são relevantes). "
        "Direita: a série segmentada, com o corte detectado em verde e a referência tracejada."
    ),
    "plot_dashboard": (
        "cada linha é um sinal de drift normalizado de 0 a 1 em relação ao seu próprio mínimo e máximo. "
        "Colunas escuras em várias linhas = o mesmo evento visto por distribuição, rótulo e desempenho."
    ),
}


def _with_caption(name):
    import functools

    fn = globals()[name]

    @functools.wraps(fn)
    def wrapper(*args, caption=None, **kwargs):
        fig = fn(*args, **kwargs)
        add_caption(fig, caption if caption is not None else CAPTIONS.get(name))
        return fig

    return wrapper


def _install_captions():
    for name in CAPTIONS:
        globals()[name] = _with_caption(name)


# --------------------------------------------------------------------------- #
# Políticas de retreinamento (UPF, CARA e variantes) e hiperparâmetros         #
# --------------------------------------------------------------------------- #

FAMILY_COLORS = {
    "referência": BENCHMARK_COLORS["frozen"],
    "periódica": BENCHMARK_COLORS["periodic"],
    "detector": BENCHMARK_COLORS["adwin"],
    "UPF": BENCHMARK_COLORS["upf"],
    "CARA": BENCHMARK_COLORS["cara"],
}
POLICY_COLORS = {
    **BENCHMARK_COLORS,
    "cara_cumulative": "#324D67",
    "cara_periodic": C["cyan"],
    "periodic_refit_recent": BENCHMARK_COLORS["periodic"],
    "adwin_refit": BENCHMARK_COLORS["adwin"],
    "ddm_refit": BENCHMARK_COLORS["ddm"],
}
POLICY_MARKS = {
    "frozen": (":", "o"),
    "upf": ("-", "o"),
    "cara": ("-", "s"),
    "cara_cumulative": ("--", "^"),
    "cara_periodic": ("-.", "v"),
    "oracle": ("--", "D"),
}


def plot_error_matrix(err, offline, paths, labels, *, events=None, title=None, subtitle=None, caption=None):
    """Matriz de erro (modelo treinado no lote i servindo o lote j) com o caminho de cada política."""
    err = np.asarray(err, float)
    n = len(err)
    fig, ax = plt.subplots(figsize=(10.5, 6.6), constrained_layout=True)
    sns.heatmap(
        err,
        ax=ax,
        cmap=SEQ,
        mask=np.isnan(err),
        cbar_kws={"label": "erro (taxa de erro do modelo i no lote j)", "shrink": 0.8},
        linewidths=0.4,
        linecolor="white",
        square=True,
    )
    ax.axvline(offline, color="white", lw=3)
    ax.axhline(offline, color="white", lw=3)
    for k_, pos in enumerate(events or []):
        ax.axvline(pos, color=C["cyan"], lw=1.8, ls=(0, (3, 2)), label="mudança anotada" if k_ == 0 else None)
    ax.text(offline / 2, -0.35, "fase offline", ha="center", fontsize=9, color=C["muted"])
    ax.text(
        (offline + n) / 2, -0.35, "fase online", ha="center", fontsize=9, color=C["ink"], fontweight="bold"
    )
    for k, (name, deployed) in enumerate(paths.items()):
        linestyle, marker = POLICY_MARKS.get(name, ("-", "o"))
        xs = np.arange(offline, n) + 0.5
        ys = np.asarray(deployed, float) + 0.5 + (k - len(paths) / 2) * 0.09
        ax.step(
            xs,
            ys,
            where="mid",
            lw=2.4,
            color=POLICY_COLORS.get(name, CYCLE[k % 8]),
            linestyle=linestyle,
            marker=marker,
            markersize=4.8,
            markeredgecolor="white",
            markeredgewidth=0.65,
            label=labels.get(name, name),
            solid_capstyle="round",
        )
    ax.set_xlabel("lote servido (j)")
    ax.set_ylabel("modelo (treinado no lote i)")
    batches = np.arange(1, n + 1) if n <= 20 else np.r_[1, np.arange(5, n + 1, 5)]
    ax.set_xticks(batches - 0.5)
    ax.set_xticklabels(batches, rotation=0, fontsize=8)
    ax.set_yticks(batches - 0.5)
    ax.set_yticklabels(batches, rotation=0, fontsize=8)
    ax.grid(False)
    ax.tick_params(length=0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.18, 1.0), title="modelo em produção")
    headline(
        fig,
        title or "Matriz de erro dos candidatos",
        subtitle or "Quanto cada modelo erra em cada lote — e qual modelo cada política mantém em produção.",
        caption
        or (
            "cada célula é o erro de um modelo (linha, treinado naquele lote) servindo um lote futuro "
            "(coluna). Células escuras indicam erro maior. As linhas coloridas mostram qual modelo cada "
            "política usa a cada lote online; cada degrau indica troca de modelo."
        ),
    )
    return fig


def plot_policy_costs(df, alpha, *, title=None, subtitle=None, caption=None):
    d = df.sort_values("total").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(13, 0.5 * len(d) + 2.2), constrained_layout=True)
    y = np.arange(len(d))[::-1]
    cols = [FAMILY_COLORS.get(f, C["blue"]) for f in d["family"]]
    ax.barh(y, d["err_cost"], color=cols, height=0.62, alpha=0.95, label="erro acumulado")
    ax.barh(
        y,
        d["rt_cost"],
        left=d["err_cost"],
        color=cols,
        height=0.62,
        alpha=0.40,
        hatch="////",
        edgecolor="white",
        label="preço dos retreinos (α·R)",
    )
    if "sd" in d:
        ax.errorbar(d["total"], y, xerr=d["sd"], fmt="none", ecolor=C["ink"], elinewidth=1.1, capsize=3)
    for yi, (_, r) in zip(y, d.iterrows()):
        ax.text(
            r["total"] + (r["sd"] if "sd" in d else 0) + 0.04,
            yi,
            f"{r['promotions']:.1f} promoções · custo {r['total']:.2f}",
            va="center",
            fontsize=8.6,
            color=C["ink"],
        )
    refs = {}
    for name, txt, col, ls in (
        ("oracle", "Oracle", POLICY_COLORS["oracle"], (0, (4, 3))),
        ("frozen", "Frozen", POLICY_COLORS["frozen"], ":"),
    ):
        if name in set(d["policy"]):
            refs[name] = (float(d.loc[d["policy"] == name, "total"].iloc[0]), txt, col, ls)
    if len(refs) == 2 and abs(refs["oracle"][0] - refs["frozen"][0]) < 1e-9:
        refs = {"oracle": (refs["oracle"][0], "Oracle = Frozen", POLICY_COLORS["oracle"], (0, (4, 3)))}
    reference_lines = [
        ax.axvline(val, color=col, ls=ls, lw=1.4, zorder=0, label=label)
        for val, label, col, ls in refs.values()
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(d["label"])
    ax.set_xlabel(f"custo total C_α  (α = {alpha:g}; menor é melhor)")
    ax.grid(axis="y", visible=False)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c, label=f)
        for f, c in FAMILY_COLORS.items()
        if f in set(d["family"])
    ]
    ax.legend(handles=handles + reference_lines, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_xlim(0, d["total"].max() * 1.30)
    ax.set_ylim(-1.2, len(d) - 0.4)
    headline(
        fig,
        title or "Custo de cada política de retreinamento",
        subtitle
        or (
            "Custo = soma dos erros por lote + α × retreinos completos; barra tracejada = parcela paga pelos "
            "retreinos."
        ),
        caption
        or (
            "cada barra soma o erro acumulado nos lotes online (parte sólida) e o preço dos retreinos (parte "
            "hachurada), na média das janelas e seeds avaliadas; os traços finos são o desvio-padrão. A "
            "linha roxa tracejada é o Oracle (limite retrospectivo que considera refits completos); a "
            "pontilhada, o modelo congelado. Fine-tunes entram com peso reduzido, então podem custar menos "
            "que o Oracle."
        ),
    )
    return fig


def plot_policy_timeline(
    results,
    offline,
    n_batches,
    *,
    events=None,
    highlight=("frozen", "upf", "cara", "cara_cumulative", "cara_periodic", "oracle"),
    labels=None,
    title=None,
    subtitle=None,
    caption=None,
):
    """Erro por lote de algumas políticas + raster com o instante de cada promoção de todas as políticas."""
    labels = labels or {}
    names = list(results)
    fig = plt.figure(figsize=(14, 0.36 * len(names) + 5.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.3, max(1.0, 0.18 * len(names))])
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax)
    xs = np.arange(offline, n_batches) + 1
    for name in highlight:
        if name in results:
            linestyle, marker = POLICY_MARKS.get(name, ("-", "o"))
            ax.plot(
                xs,
                results[name].errors,
                linestyle=linestyle,
                marker=marker,
                ms=4.5,
                lw=1.6,
                color=POLICY_COLORS.get(name, C["blue"]),
                label=labels.get(name, name),
            )
    ax.set_ylabel("erro no lote")
    ax.set_title("Erro de cada lote online", pad=28)
    for k, name in enumerate(names):
        r = results[name]
        eff = np.asarray(r.retrains) + 2  # promoção após o lote j vale a partir do lote j+1 (1-based: j+2)
        ax2.scatter(
            eff,
            np.full(len(eff), k),
            marker="D",
            s=70,
            color=FAMILY_COLORS.get(_family(name), C["blue"]),
            edgecolor="white",
            linewidth=0.9,
            zorder=3,
        )
    ax2.set_yticks(range(len(names)))
    ax2.set_yticklabels([labels.get(n, n) for n in names])
    ax2.invert_yaxis()
    ax2.set_ylim(len(names) - 0.4, -0.6)
    ax2.set_xlabel("lote online (numeração a partir de 1)")
    ax2.grid(axis="y", visible=False)
    ax2.set_xlim(offline + 0.4, n_batches + 0.6)
    ax2.set_xticks(xs)
    for a in (ax, ax2):
        for j, (lab, pts) in enumerate((events or {}).items()):
            for i, pt in enumerate(pts):
                a.axvline(
                    pt,
                    color=C["red"],
                    ls=(0, (4, 3)),
                    lw=1.1,
                    alpha=0.7,
                    label=lab if (i == 0 and a is ax) else None,
                )
    ax.legend(
        ncol=len(highlight) + len(events or {}), loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=8.5
    )
    headline(
        fig,
        title or "Quando cada política retreina",
        subtitle or "Erro por lote (cima) e instante das promoções de cada política (baixo).",
        caption
        or (
            "em cima, o erro de algumas políticas em cada lote online; embaixo, uma linha por política com "
            "um losango no primeiro lote servido pelo modelo novo. A linha vermelha marca uma mudança "
            "anotada quando há referência. O Oracle conhece os lotes futuros."
        ),
    )
    return fig


def _family(policy):
    from drift_policies import FAMILY

    return FAMILY.get(policy, "referência")


def plot_alpha_curves(frame, *, labels=None, highlight=None, title=None, subtitle=None, caption=None):
    """Custo e regret em função do preço α do retreino (curva clássica dos artigos UPF/CARA)."""
    labels = labels or {}
    highlight = highlight or [
        "frozen",
        "periodic_refit_recent",
        "adwin_refit",
        "upf",
        "cara",
        "cara_cumulative",
        "cara_periodic",
        "oracle",
    ]
    fig, axes = plt.subplots(
        1, 2, figsize=(16, 5.4), constrained_layout=True, gridspec_kw={"width_ratios": [1.1, 1.2]}
    )
    ax = axes[0]
    for name in highlight:
        g = frame[frame.policy == name].sort_values("alpha")
        if g.empty:
            continue
        linestyle, marker = POLICY_MARKS.get(name, ("-", "o"))
        ax.plot(
            g["alpha"],
            g["cost"],
            marker=marker,
            ms=3.5,
            lw=2.8 if name == "oracle" else 1.8,
            color=POLICY_COLORS.get(name, C["blue"]),
            label=labels.get(name, name),
            ls=linestyle,
        )
        if "sd" in g:
            ax.fill_between(
                g["alpha"],
                g["cost"] - g["sd"],
                g["cost"] + g["sd"],
                color=POLICY_COLORS.get(name, C["blue"]),
                alpha=0.10,
                lw=0,
            )
    ax.set_xlabel("α · custo de um retreino completo")
    ax.set_ylabel("custo total")
    ax.set_title("Custo total por preço do retreino")
    ax.legend(fontsize=9, loc="upper left", ncol=2)
    ax = axes[1]
    pol = [p for p in frame.policy.unique() if p != "oracle"]
    pv = frame.pivot_table(index="policy", columns="alpha", values="regret").loc[pol]
    pv = pv.loc[pv.mean(axis=1).sort_values().index]
    sns.heatmap(
        pv,
        ax=ax,
        cmap=SEQ,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.5},
        cbar_kws={"label": "regret vs. Oracle (menor = melhor)", "shrink": 0.8},
        linewidths=0.6,
        linecolor="white",
    )
    best = pv.idxmin(axis=0)
    for j, a in enumerate(pv.columns):
        i = list(pv.index).index(best[a])
        ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, ec=C["orange"], lw=2.2))
    ax.set_yticklabels([labels.get(p, p) for p in pv.index], rotation=0)
    ax.set_xticklabels([f"{a:g}" for a in pv.columns], rotation=0)
    ax.set_xlabel("α")
    ax.set_ylabel("")
    ax.set_title("Diferença de custo frente ao Oracle")
    ax.grid(False)
    headline(
        fig,
        title or "Como o preço do retreino muda a melhor política",
        subtitle
        or (
            "Quanto menor o custo, melhor. O menor custo pode mudar de política conforme o preço do retreino."
        ),
        caption
        or (
            "esquerda: custo médio de cada política conforme o preço α do retreino (faixa = desvio-padrão "
            "entre janelas/seeds). Direita: regret é o custo menos o do Oracle. Em cada coluna, o contorno "
            "laranja marca uma política de menor custo entre as opções implantáveis."
        ),
    )
    return fig


def plot_hparam_panels(sweeps, *, ncols=3, title=None, subtitle=None, caption=None):
    n = len(sweeps)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.4 * ncols, 3.6 * nrows + 0.4), constrained_layout=True, squeeze=False
    )
    for ax, sw in zip(axes.ravel(), sweeps):
        x = np.arange(len(sw["values"]))
        col = sw.get("color", C["blue"])
        ax.fill_between(x, sw["lo"], sw["hi"], color=col, alpha=0.18, lw=0)
        ax.plot(x, sw["mean"], "-o", color=col, lw=2, ms=5)
        if sw.get("default") is not None:
            d = sw["default"]
            ax.scatter(
                [d],
                [sw["mean"][d]],
                s=170,
                facecolor="none",
                edgecolor=C["ink"],
                linewidth=1.8,
                zorder=5,
                label="valor atual",
            )
        b = int(np.argmin(sw["mean"]))
        ax.scatter(
            [b],
            [sw["mean"][b]],
            s=190,
            marker="*",
            color=C["orange"],
            edgecolor="white",
            zorder=6,
            label="melhor",
        )
        ax.set_xticks(x)
        none_label = "Todos" if sw.get("xlabel") == "upf_forecast" else "Calib."
        ax.set_xticklabels([str(v) if v is not None else none_label for v in sw["values"]], fontsize=9)
        ax.set_title(sw["title"], fontsize=11)
        ax.set_ylabel("regret vs. Oracle")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    handles = [
        Line2D([], [], marker="o", markerfacecolor="none", color=C["ink"], ls="", label="Valor atual"),
        Line2D([], [], marker="*", color=C["orange"], ls="", label="Menor regret observado"),
    ]
    axes.ravel()[0].legend(handles=handles, loc="best", fontsize=9)
    headline(
        fig,
        title or "Varredura de hiperparâmetros",
        subtitle
        or "Regret médio (± IC 95%) nas janelas de ajuste, disjuntas da janela de avaliação da campanha.",
        caption
        or (
            "cada painel varia um hiperparâmetro mantendo os demais nos valores atuais da campanha. A linha "
            "é o regret médio frente ao Oracle (menor = melhor), a faixa é o intervalo de 95% entre janelas "
            "e seeds. O círculo vazio marca o valor atual. A estrela laranja marca o menor regret observado. "
            "«Calib.» indica calibração offline. «Todos» usa os lotes restantes."
        ),
    )
    return fig


def plot_tuning_summary(df, *, title=None, subtitle=None, caption=None):
    """Haltere configuração atual → ajustada por política (regret médio e IC) nas janelas de validação."""
    d = df.sort_values("tuned").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(12, 0.55 * len(d) + 2.2), constrained_layout=True)
    y = np.arange(len(d))[::-1]
    for yi, (_, r) in zip(y, d.iterrows()):
        better = r["tuned"] <= r["default"]
        ax.annotate(
            "",
            xy=(r["tuned"], yi),
            xytext=(r["default"], yi),
            arrowprops={"arrowstyle": "-|>", "color": C["green"] if better else C["red"], "lw": 2.2},
        )
        delta = r["tuned"] - r["default"]
        change = "0%" if np.isclose(delta, 0) else f"Δ {delta:+.3f}"
        if not np.isclose(r["default"], 0) and not np.isclose(delta, 0):
            change = f"{-delta / abs(r['default']):+.0%}"
        ax.annotate(
            change,
            xy=(max(r["default"], r["tuned"]), yi),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=C["muted"] if np.isclose(delta, 0) else (C["green"] if better else C["red"]),
        )
    ax.scatter(d["default"], y, s=90, color=C["muted"], zorder=3, label="configuração atual")
    ax.scatter(d["tuned"], y, s=110, color=C["blue"], zorder=4, label="configuração ajustada")
    ax.set_yticks(y)
    ax.set_yticklabels(d["label"])
    ax.set_xlabel("regret vs. Oracle nas janelas de validação (menor é melhor)")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.10)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    headline(
        fig,
        title or "Ganho do ajuste de hiperparâmetros",
        subtitle
        or (
            "Regret médio com os valores atuais da campanha e com os valores recomendados, em janelas não "
            "usadas no ajuste."
        ),
        caption
        or (
            "cada seta liga o regret com a configuração atual da campanha (cinza) ao regret com os "
            "hiperparâmetros recomendados (azul), medido na janela da campanha após o filtro do segundo "
            "estágio. Seta verde = melhora. O percentual é a redução relativa; Δ indica a variação absoluta "
            "quando o regret inicial é zero."
        ),
    )
    return fig


_install_captions()
