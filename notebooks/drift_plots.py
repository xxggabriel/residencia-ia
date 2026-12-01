"""Construtores de figuras (alto nível) usados pelos notebooks de drift."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from drift_toolkit import CYCLE, DIV, SEQ, C, headline, heat, mark_changepoints, smooth, thousands
from matplotlib.colors import BoundaryNorm, ListedColormap

STRAT_COLORS = {
    "Congelado": "#9CA3AF",
    "Online (sem detector)": C["blue"],
    "DDM": C["orange"],
    "Page-Hinkley": C["green"],
    "ADWIN": C["pink"],
    "Oráculo (CP anotados)": C["violet"],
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
    _xticks(ax1, xlabels)
    ax1.grid(False)
    ax1.tick_params(length=0)

    bounds = [0, 0.1, 0.25, 0.5, 1.0, max(float(np.nanmax(ps.to_numpy())), 1.01) + 1e-9]
    cmap = ListedColormap(sns.color_palette("rocket_r", 5))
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
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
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
    ax.fill_between(xs, 0, mmd_floor, color=C["grid"], label="piso de ruído")
    ax.plot(xs, mmd, "-o", color=C["blue"], ms=4, label="MMD²")
    ax.set_title("MMD² vs. referência")
    ax.set_ylabel("MMD² (kernel RBF)")
    ax = axes[1]
    ax.axhspan(0.5, auc_floor, color=C["grid"], label="piso de ruído")
    ax.plot(xs, auc, "-o", color=C["orange"], ms=4)
    ax.set_ylim(0.45, 1.02)
    ax.set_title("Domain classifier vs. referência")
    ax.set_ylabel("AUC (0,5 = indistinguível)")
    ax = axes[2]
    ax.axhspan(0.5, auc_floor, color=C["grid"])
    ax.plot(xs, auc_prev, "-o", color=C["green"], ms=4)
    ax.set_ylim(0.45, 1.02)
    ax.set_title(prev_title)
    ax.set_ylabel(prev_ylabel)
    for ax in axes:
        ax.set_xlabel(xlabel)
        if unit is None:
            thousands(ax)
    axes[0].legend(loc="upper right")
    headline(fig, title, subtitle)
    return fig


def plot_pca(Z2, y, edges, evr, *, cps=None, max_pts=25000, seed=0, xlabel_prefix="PC"):
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(Z2), min(max_pts, len(Z2)), replace=False))
    t = idx / len(Z2)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), constrained_layout=True)
    ax = axes[0]
    lo, hi = np.percentile(Z2[:, :2], [0.5, 99.5], axis=0)
    sc = ax.scatter(Z2[idx, 0], Z2[idx, 1], c=t, s=3, cmap="viridis", alpha=0.5, rasterized=True)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    cb = fig.colorbar(sc, ax=ax, shrink=0.8)
    cb.set_label("posição no fluxo (0 a 1)")
    ax.set_xlabel(f"{xlabel_prefix}1 ({evr[0]:.0%})")
    ax.set_ylabel(f"{xlabel_prefix}2 ({evr[1]:.0%})")
    ax.set_title("Espaço de atributos colorido pelo tempo")
    ax = axes[1]
    cx = np.array([Z2[edges[j] : edges[j + 1], 0].mean() for j in range(len(edges) - 1)])
    cy = np.array([Z2[edges[j] : edges[j + 1], 1].mean() for j in range(len(edges) - 1)])
    ax.plot(cx, cy, color=C["grid"], lw=2, zorder=1)
    ax.quiver(
        cx[:-1],
        cy[:-1],
        np.diff(cx),
        np.diff(cy),
        angles="xy",
        scale_units="xy",
        scale=1,
        color=C["muted"],
        width=0.003,
        alpha=0.7,
        zorder=2,
    )
    ax.scatter(cx, cy, c=np.arange(len(cx)), cmap="viridis", s=90, edgecolor="white", zorder=3)
    for j in (0, len(cx) - 1):
        ax.annotate(
            "início" if j == 0 else "fim",
            (cx[j], cy[j]),
            textcoords="offset points",
            xytext=(8, 8),
            fontsize=9,
            color=C["ink"],
        )
    ax.set_xlabel(f"{xlabel_prefix}1")
    ax.set_ylabel(f"{xlabel_prefix}2")
    ax.set_title("Trajetória dos centroides das janelas")
    headline(
        fig,
        "Geometria do drift",
        "PCA ajustado só na referência: o quanto o fluxo se afasta (ou retorna) à região inicial.",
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
        cmap=sns.color_palette("mako", as_cmap=True),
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
        cmap=SEQ_C(),
        vmin=0,
        cbar_kws={"label": "queda de AUC ao permutar", "shrink": 0.8},
        linewidths=0,
    )
    ax.set_xlabel("janela")
    ax.set_title("Importância por permutação do modelo congelado, por janela")
    ax.grid(False)
    ax.tick_params(length=0)
    _xticks(ax, xlabels)
    headline(
        fig,
        title or "Quem sustenta a previsão em cada período?",
        subtitle
        or "Variáveis cuja importância desaparece (ou surge) indicam que a regra aprendida na referência deixou de valer.",  # noqa: E501
    )
    return fig


def SEQ_C():
    return sns.color_palette("crest", as_cmap=True)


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
