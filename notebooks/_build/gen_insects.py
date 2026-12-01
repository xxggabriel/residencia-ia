import sys
from pathlib import Path

from common import SETUP, build
from policy_cells import insects_policy_section, insects_tuning_section

cells = []


def md(t):
    cells.append(("md", t))


def code(t):
    cells.append(("code", t))


md("""
# 🪰 INSECTS — Data Drift e Concept Drift com mudanças anotadas

**Dataset:** INSECTS (USP Data Stream Repository, Souza et al., 2020) · 33 atributos de um sensor óptico que classifica mosquitos pelo batimento de asas ·
6 classes de espécie e sexo. A análise exploratória usa também o alvo binário (*classe 2 = 1, demais = 0*).
As políticas de retreinamento são simuladas com as seis classes originais.
Variantes analisadas (as duas disponíveis localmente):

| Variante | Linhas | Mudanças anotadas | Natureza |
|---|---|---|---|
| `abrupt_imbalanced` | 355 275 | **5** (6 regimes) | mudanças abruptas de condição (temperatura) |
| `incremental_abrupt_imbalanced` | 452 044 | **2** (3 regimes) | transições incrementais seguidas de saltos |

**Por que este benchmark é diferente?** As mudanças de regime são *conhecidas* — o que permite **medir** detectores (recall, atraso, falsos alarmes) em vez de apenas observá-los.

| Tipo | O que muda | Como é medido aqui |
|---|---|---|
| **Data drift** | $P(X)$ | KS/PSI por variável (janelas e regimes) · MMD · *domain classifier* · correlações dos 33 sensores |
| **Label drift** | $P(y)$ | prior binário e composição das 6 espécies · φ |
| **Concept drift** | $P(y\\mid X)$ | matriz de transferência · decomposição covariate × concept · coeficientes · importâncias |
| **Detecção** | quando muda | DDM · Page-Hinkley · ADWIN (supervisionados) · KS sobre PCA (não supervisionado) · binary segmentation · oráculo |

**Roteiro:** 1 Setup → 2 Verdade de campo → 3 Data drift univariado → 4 Estrutura multivariada → 5 Label drift → 6 Concept drift → 7 Detectores vs. verdade → 8 Change points offline e comparação → 9 Políticas UPF/CARA → 10 Hiperparâmetros → 11 Painel e síntese
""")

md("## 1 · Setup e carregamento")
code(SETUP)
code("""
VARIANTS = ["abrupt_imbalanced", "incremental_abrupt_imbalanced"]
LABEL = {"abrupt_imbalanced": "Abrupt", "incremental_abrupt_imbalanced": "Incremental-abrupt"}
D = {v: dt.load_insects(v) for v in VARIANTS}
K, REF_W = 20, 2
summary = pd.DataFrame({
    LABEL[v]: {"linhas": d.n, "atributos": d.X.shape[1], "P(y=1)": d.y.mean(), "mudanças anotadas": len(d.changepoints),
               "posições": ", ".join(f"{c:,}" for c in d.changepoints), "classes (original)": ", ".join(f"{int(k)}" for k in np.unique(d.y_multi))}
    for v, d in D.items()}).T
display(summary)
display(D[VARIANTS[0]].X.iloc[:, :8].head(4))
""")

md("""
## 2 · Verdade de campo: regimes e composição das espécies

Cada mudança anotada delimita um **regime**. Na prática, o mesmo sensor observa as mesmas espécies — mas sob outra condição ambiental, o que desloca a distribuição dos atributos.
Abaixo, a composição de espécies e o prior da classe positiva ao longo do fluxo.
""")
code("""
def regime_edges(d):
    return dt.edges_from_changepoints(d.n, d.changepoints)

def regime_table(d):
    e, rows = regime_edges(d), []
    for r, (a, b) in enumerate(zip(e[:-1], e[1:]), 1):
        row = {"regime": r, "início": a, "fim": b, "linhas": b - a, "P(y=1)": d.y[a:b].mean()}
        for c in sorted(np.unique(d.y_multi)):
            row[f"espécie {int(c)}"] = (d.y_multi[a:b] == c).mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("regime")

for v, d in D.items():
    md(f"**{LABEL[v]}** — {len(d.changepoints)} mudanças, {len(d.changepoints) + 1} regimes")
    display(regime_table(d).style.format({"início": "{:,}", "fim": "{:,}", "linhas": "{:,}", **{c: "{:.1%}" for c in regime_table(d).columns if c.startswith("espécie") or c == "P(y=1)"}}).background_gradient(subset=["P(y=1)"], cmap="rocket_r"))
""")
code("""
spc = sns.color_palette("Set2", 6)
fig, axes = plt.subplots(2, 2, figsize=(17, 7), constrained_layout=True, sharex="col", gridspec_kw={"height_ratios": [1.5, 1]})
BS = 2000
for col, (v, d) in enumerate(D.items()):
    nb = d.n // BS
    comp = pd.crosstab(np.arange(nb * BS) // BS, d.y_multi[: nb * BS], normalize="index")
    xsb = (np.arange(nb) + 0.5) * BS
    ax = axes[0, col]
    ax.stackplot(xsb, comp.T.values, labels=[f"espécie {int(c)}" for c in comp.columns], colors=spc, alpha=0.92, lw=0)
    dt.mark_changepoints(ax, d.changepoints, color="white", alpha=1, lw=1.6)
    ax.set_ylim(0, 1); ax.set_xlim(0, d.n); ax.set_title(f"{LABEL[v]} — composição das espécies"); ax.set_ylabel("fração")
    if col == 0: ax.legend(ncol=3, fontsize=8, loc="lower left")
    ax = axes[1, col]
    ax.plot(xsb, d.y[: nb * BS].reshape(nb, BS).mean(1), color=dt.C["ink"], lw=1.4)
    dt.mark_changepoints(ax, d.changepoints)
    ax.set_title("P(y = 1) — espécie 2 vs. resto"); ax.set_xlabel("amostras"); dt.thousands(ax)
dt.headline(fig, "Verdade de campo", "Linhas brancas/tracejadas: mudanças anotadas. A composição de espécies é reorganizada a cada regime.")
plt.show()
""")
md("""
### Uma descoberta: as 3 "regimes" da variante incremental-abrupt são **réplicas**

Na variante incremental-abrupt só há 2 mudanças anotadas, mas o prior de espécies oscila muito *dentro* de cada regime — e o padrão parece se repetir.
Testamos: se os três regimes forem réplicas de uma mesma sequência de condições, (i) o prior P(y) de cada regime deve acompanhar o dos outros ponto a ponto e
(ii) a distribuição de cada sensor deve ser a mesma nos três (KS ≈ 0, como visto na seção 3).
""")
code("""
vi = "incremental_abrupt_imbalanced"; di = D[vi]; er = regime_edges(di)
BSR = 1000
m = int(min(np.diff(er)) // BSR)
yb = np.array([di.y[a:a + m * BSR].reshape(m, BSR).mean(1) for a in er[:-1]])
Zr = [di.Z[a:a + m * BSR].reshape(m, BSR, -1).mean(1) for a in er[:-1]]
corr_y = np.corrcoef(yb)
corr_x = np.array([[np.mean([np.corrcoef(Zr[i][:, j], Zr[k][:, j])[0, 1] for j in range(di.Z.shape[1])]) for k in range(3)] for i in range(3)])
fig, axes = plt.subplots(1, 3, figsize=(17, 4.3), constrained_layout=True, gridspec_kw={"width_ratios": [2.2, 1, 1]})
xs_r = (np.arange(m) + 0.5) * BSR
for r, c in enumerate([dt.C["blue"], dt.C["orange"], dt.C["green"]]):
    axes[0].plot(xs_r, yb[r], color=c, lw=2.2 if r == 0 else 1.3, alpha=0.9, label=f"regime {r + 1}")
axes[0].set_xlabel("posição dentro do regime (amostras)"); axes[0].set_ylabel("P(y = 1)"); axes[0].legend(ncol=3); axes[0].set_title("P(y) dos 3 regimes sobrepostos"); dt.thousands(axes[0])
for ax, M_, ttl in [(axes[1], corr_y, "Correlação do P(y)"), (axes[2], corr_x, "Correlação média dos 33 sensores")]:
    sns.heatmap(M_, ax=ax, annot=True, fmt=".3f", cmap=dt.SEQ_COOL, vmin=0.5, vmax=1, cbar=False, square=True, xticklabels=["R1", "R2", "R3"], yticklabels=["R1", "R2", "R3"], annot_kws={"size": 11})
    ax.set_title(ttl); ax.grid(False)
dt.headline(fig, "Incremental-abrupt: os 3 regimes são réplicas de uma mesma sequência", "As curvas de P(y) coincidem ponto a ponto; os sensores também. Os pontos anotados marcam o reinício da sequência.")
plt.show()
""")
code("""
# Mudanças internas (derivadas): binary segmentation na composição de espécies da 1ª réplica, confirmada nas outras
labs = np.unique(di.y_multi)
def comp_blocks(a):
    lab = di.y_multi[a:a + m * BSR]
    c = np.stack([(lab.reshape(m, BSR) == k).mean(1) for k in labs], 1)
    return (c - c.mean(0)) / (c.std(0) + 1e-9)
def inner_cps(a):
    bk_, gn_ = dt.binseg(comp_blocks(a), max_bkps=20, min_size=4)
    return sorted(b * BSR for b, g in zip(bk_, gn_) if g >= 0.04 * gn_[0])
reps = [inner_cps(er[r]) for r in range(3)]
inner = reps[0]
same = all(len(r_) == len(inner) for r_ in reps)
maxdiff = max(abs(a - b) for r_ in reps[1:] for a, b in zip(inner, r_)) if same else None
inner_all = sorted({int(er[r] + c) for r in range(3) for c in inner} | set(di.changepoints))
TRUTH = {"abrupt_imbalanced": D["abrupt_imbalanced"].changepoints, vi: inner_all}
TOLV = {"abrupt_imbalanced": 10_000, vi: 3_000}
BSZV = {"abrupt_imbalanced": 1000, vi: 500}
md(f"**Resultado:** correlação do P(y) entre regimes = **{corr_y[np.triu_indices(3, 1)].min():.3f}–{corr_y[np.triu_indices(3, 1)].max():.3f}**; correlação média dos sensores = **{corr_x[np.triu_indices(3, 1)].min():.2f}–{corr_x[np.triu_indices(3, 1)].max():.2f}**. "
   f"Cada réplica tem as **mesmas {len(inner)} mudanças internas** nas mesmas posições relativas" + (f" (diferença máxima entre réplicas: {maxdiff:,} amostras)" if same else "") + f": {', '.join(f'{c:,}' for c in inner)}.")
md(f"**Gabarito de referência para comparar detectores:** *Abrupt* → as {len(TRUTH['abrupt_imbalanced'])} mudanças anotadas (tolerância 10 000 amostras); "
   f"*Incremental-abrupt* → {len(inner)} internas × 3 réplicas + 2 fronteiras anotadas = **{len(inner_all)} mudanças** (tolerância 3 000). "
   f"As mudanças internas são **derivadas** da composição de espécies (rótulos), não anotadas pelos autores — mas a replicação exata nas três réplicas indica que são estruturais.")
""")

md("""
## 3 · Data drift univariado

Duas leituras complementares dos 33 sensores:

1. **Por janela** (20 janelas uniformes vs. as 2 primeiras): quando e quão rápido as variáveis se deslocam — linhas ciano tracejadas = mudanças anotadas;
2. **Por regime** (cada regime vs. o regime 1): o quanto cada sensor muda *de verdade* entre condições — sem diluir pela fronteira das janelas.
""")
code("""
W = {}
for v, d in D.items():
    e = dt.make_edges(d.n, K)
    W[v] = dict(edges=e, tbl=dt.univariate_drift(d.X, e, REF_W), floor=dt.noise_floor(d.X, e, REF_W))
    fig = dp.plot_univariate(W[v]["tbl"], W[v]["floor"], [str(i + 1) for i in range(K)], edges=e, cps=d.changepoints, max_feats=20, effect_name="KS",
                             title=f"Data drift univariado — {LABEL[v]}", subtitle="Linhas ciano = mudanças anotadas. Células cinza = dentro do piso de ruído da referência.")
    plt.show()
""")
md("""
**O que vemos.** No *Abrupt* o deslocamento por sensor é **moderado e distribuído**: nenhum sensor passa de KS ≈ 0,34 e o PSI só chega a "moderado/forte" em três faixas (janelas 6–7, 11–12 e 15, logo após as mudanças anotadas) — o drift está espalhado pelos 33 sensores, não concentrado em um. Antes disso, as janelas 1–2 (referência) são cinza por construção e a janela 3 já sai do piso, depois do salto de prior em ~37 mil (que **não** está anotado).
No *Incremental-abrupt* o KS oscila entre 0 e 0,25 em ondas que se repetem (janelas 4, 11, 18…), em vez de crescer: é o comportamento de uma sequência que **recorre**, como veremos a seguir.
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(17, 6.6), constrained_layout=True)
REG = {}
for ax, (v, d) in zip(axes, D.items()):
    er = regime_edges(d)
    t = dt.univariate_drift(d.X, er, ref_windows=1)
    piv = t.pivot(index="feature", columns="window", values="effect")
    piv.columns = [f"R{c + 1}" for c in piv.columns]
    order = piv.drop(columns="R1").max(axis=1).sort_values(ascending=False).index
    REG[v] = (t, piv.loc[order])
    sns.heatmap(piv.loc[order].drop(columns="R1"), ax=ax, cmap=dt.SEQ, vmin=0, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7}, cbar_kws={"label": "KS vs. regime 1", "shrink": 0.7}, linewidths=0.5, linecolor="white")
    ax.set_title(LABEL[v]); ax.grid(False); ax.tick_params(length=0, labelsize=8)
dt.headline(fig, "Deslocamento de cada sensor por regime (KS vs. regime 1)", "Sensores ordenados pelo maior deslocamento; valores > 0,5 = mais da metade da distribuição mudou de lugar.")
plt.show()
for v in VARIANTS:
    piv = REG[v][1].drop(columns="R1")
    md(f"**{LABEL[v]}:** {int((piv.max(axis=1) > 0.3).sum())} de {len(piv)} sensores têm KS > 0,3 em algum regime · deslocamento máximo = {piv.max().max():.2f} (`{piv.max(axis=1).idxmax()}`).")
""")
md("""
**O que vemos.** *Abrupt:* os regimes 2 e 5 são os mais distantes do regime 1 (KS até 0,30 e 0,34; três sensores acima de 0,3). *Incremental-abrupt:* **KS = 0,01 em todos os 33 sensores e nos dois regimes** — as marginais dos três regimes são idênticas, exatamente porque são réplicas da mesma sequência (seção 2). Uma análise "por regime anotado" concluiria, erradamente, que não há drift de dados nessa variante; o drift está **dentro** de cada regime.
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), constrained_layout=True)
v = VARIANTS[0]; d = D[v]; er = regime_edges(d)
top3 = list(REG[v][1].index[:3])
for ax, col in zip(axes, top3):
    dt.ridgeline(ax, [d.X[col].to_numpy()[er[j]:er[j + 1]] for j in range(len(er) - 1)], [f"regime {j + 1}" for j in range(len(er) - 1)], overlap=1.6)
    ax.set_title(col)
dt.headline(fig, "Distribuições por regime — os 3 sensores mais deslocados (Abrupt)", "Cada regime tem seu 'dialeto' de sensor; picos que mudam de lugar entre regimes são o data drift em si.")
plt.show()
""")

md("""
## 4 · Estrutura multivariada

* **MMD²** e **domain classifier** contra a referência, com piso de ruído — as linhas tracejadas pretas marcam as mudanças anotadas;
* **AUC entre janelas consecutivas** funciona como um "velocímetro" de drift: picos nas fronteiras;
* **PCA** (ajustado só na referência), **matriz de similaridade** entre janelas e **agrupamento** para investigar *recorrência*;
* **Estrutura de correlação** dos 33 sensores entre regimes.
""")
code("""
MV = {}
for v, d in D.items():
    e = W[v]["edges"]; xs = dt.centers(e)
    MV[v] = dict(
        mmd=dt.mmd_vs_reference(d.Z, e, REF_W), mmd_fl=dt.mmd_noise(d.Z, e, REF_W),
        auc=dt.domain_auc_series(d.Z, e, REF_W), auc_fl=dt.domain_auc_noise(d.Z, e, REF_W),
        prev=dt.domain_auc_prev_series(d.Z, e))
    r = MV[v]
    fig = dp.plot_multivariate(xs, r["mmd"], r["mmd_fl"], r["auc"], r["auc_fl"], r["prev"], cps=d.changepoints,
                               title=f"Data drift multivariado — {LABEL[v]}", subtitle="Linhas tracejadas = mudanças anotadas. À direita, AUC entre janelas consecutivas: picos nas fronteiras de regime.")
    plt.show()
""")
md("""
**O que vemos.** *Abrupt:* o domain classifier sai de 0,48 (referência) para ~0,68 já na janela 3 (efeito do salto de prior em ~37 mil) e atinge o **máximo de 0,86 logo depois da primeira mudança anotada** (83,9 mil); o MMD² tem seu pico (0,045) na janela 15, imediatamente antes da mudança de 268 mil. No painel da direita, o AUC entre janelas consecutivas **sobe nas fronteiras anotadas** (≈ 0,82 em torno de 100 mil e 130 mil) e cai a ≈ 0,5 nos trechos estáveis (310–330 mil) — funciona como um bom "velocímetro" de drift.
*Incremental-abrupt:* AUC até 0,79, com picos que se repetem a cada ~150 mil (o período das réplicas).
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), constrained_layout=True)
SEP = {}
for ax, (v, d) in zip(axes, D.items()):
    er = regime_edges(d); k = len(er) - 1
    M = np.full((k, k), np.nan)
    for a in range(k):
        for b in range(a + 1, k):
            M[a, b] = M[b, a] = dt.domain_auc(d.Z[er[a]:er[a + 1]], d.Z[er[b]:er[b + 1]], 3000, seed=a * 10 + b)
    ref = d.Z[er[0]:er[1]]; h = len(ref) // 2
    floor_ = dt.domain_auc(ref[:h], ref[h:], 3000, seed=1)
    np.fill_diagonal(M, floor_)
    SEP[v] = M
    labs = [f"R{i + 1}" for i in range(k)]
    sns.heatmap(M, ax=ax, cmap=dt.SEQ, vmin=0.5, vmax=1, annot=True, fmt=".2f", xticklabels=labs, yticklabels=labs, square=True, linewidths=1, linecolor="white", cbar_kws={"label": "AUC do domain classifier", "shrink": 0.8})
    ax.set_title(f"{LABEL[v]} — quão separáveis são os regimes?"); ax.grid(False)
dt.headline(fig, "Separabilidade entre regimes", "AUC de um classificador que tenta distinguir dois regimes (diagonal = AUC entre duas metades do mesmo regime, o piso de ruído).",
            caption="cada célula mostra o AUC com que um classificador separa os dados de dois regimes (0,5 = indistinguíveis; 1 = totalmente separáveis). Na variante Abrupt, regimes diferentes são claramente distinguíveis; na Incremental-abrupt, os três regimes são réplicas e ficam no nível do ruído, apesar do drift forte dentro de cada um.")
plt.show()
""")
md("""
**O que vemos.** *Abrupt:* o regime 1 é o mais distinto dos demais e as maiores separações envolvem os regimes 2 e 5 (as mesmas que o KS por sensor apontou); regimes adjacentes costumam ser mais parecidos que os distantes. *Incremental-abrupt:* AUC ≈ piso em todos os pares — os 3 regimes anotados são réplicas, e o drift acontece **dentro** deles.
""")
code("""
for v, d in D.items():
    e = W[v]["edges"]
    M = dt.mmd_matrix(d.Z, e)
    nreg = len(d.changepoints) + 1
    clusters, leaves, _ = dt.cluster_windows(M, nreg)
    cps_w = dp._cp_windows(e, d.changepoints)
    fig = dp.plot_similarity(M, [str(i + 1) for i in range(K)], clusters, leaves, cps_win=cps_w, k=nreg,
                             title=f"Recorrência de regimes — {LABEL[v]}", subtitle="Linhas brancas = mudanças anotadas. Cores repetidas na faixa inferior = regime que retorna.")
    plt.show()
    from sklearn.metrics import adjusted_rand_score
    truth = np.searchsorted(d.changepoints, dt.centers(e), side="right")
    md(f"**{LABEL[v]}:** Rand ajustado entre os {nreg} clusters não supervisionados e os regimes anotados = **{adjusted_rand_score(truth, clusters):.2f}**.")
""")
md("""
**O que vemos.** *Abrupt:* o agrupamento não supervisionado recupera os regimes anotados só parcialmente (Rand ajustado ≈ 0,44) — os sensores mudam também fora das fronteiras anotadas. *Incremental-abrupt:* Rand ≈ −0,08 em relação aos regimes anotados, mas a faixa inferior mostra uma sequência de cores que **se repete** — os clusters encontram as *condições* recorrentes (que existem nas três réplicas), não os regimes anotados.
""")
code("""
fig, axes = plt.subplots(2, 3, figsize=(17, 9.6), constrained_layout=True, gridspec_kw={"width_ratios": [1.2, 1, 1]})
for row, (v, d) in enumerate(D.items()):
    e = W[v]["edges"]
    cd, ref_corr, mats = dt.corr_drift(d.X, e, REF_W)
    ax = axes[row, 0]
    ax.plot(np.arange(1, K + 1), cd, "-o", ms=4, color=dt.C["violet"]); ax.set_xlabel("janela"); ax.set_ylabel("distância de Frobenius (norm.)")
    for x in dp._cp_windows(e, d.changepoints): ax.axvline(x + 0.5, color=dt.C["ink"], ls=(0, (4, 3)), lw=1)
    ax.set_title(f"{LABEL[v]} — distância à correlação de referência")
    er = regime_edges(d)
    c_first = d.X.iloc[er[0]:er[1]].corr().to_numpy(); c_last = d.X.iloc[er[-2]:er[-1]].corr().to_numpy()
    for a, c, ttl in [(axes[row, 1], c_first, "regime 1"), (axes[row, 2], c_last - c_first, f"Δ regime {len(er) - 1} − regime 1")]:
        sns.heatmap(c, ax=a, cmap=dt.DIV, center=0, vmin=-1 if a is axes[row, 1] else -0.6, vmax=1 if a is axes[row, 1] else 0.6, square=True, xticklabels=False, yticklabels=False, cbar_kws={"shrink": 0.7})
        a.set_title(f"Correlação — {ttl}"); a.grid(False)
dt.headline(fig, "Estrutura de correlação dos 33 sensores", "Os sensores são fortemente correlacionados entre si; o que muda entre regimes é a *relação* entre eles.")
plt.show()
""")

md("""
## 5 · Label drift — $P(y)$

Como as espécies mudam de proporção a cada regime, o prior da classe positiva é um sinal forte — e *só* aparece em $P(y)$, sem passar por $X$.
""")
code("""
for v, d in D.items():
    e = W[v]["edges"]
    rate = dt.label_rate(d.y, e); chi = dt.label_chi2(d.y, e, REF_W)
    fig = dp.plot_label(rate, chi, cps=d.changepoints, title=f"Label drift — {LABEL[v]}", subtitle="Prior da espécie 2 por janela e tamanho de efeito (φ) vs. referência.")
    plt.show()
""")

md("""
## 6 · Concept drift — $P(y\\mid X)$

Para cada variante: **matriz de transferência**, **decomposição covariate × concept**, **coeficientes** da regressão logística por janela e **importância** por permutação do modelo congelado.
Em INSECTS esperamos que **boa parte da perda seja covariate shift** (o sensor muda de condição, mas a espécie ainda é identificável) — a decomposição confirma ou refuta isso.
""")
code("""
CD = {}
for v, d in D.items():
    e = W[v]["edges"]
    T = dt.transfer_matrix(d.Z, d.y, e)
    CD[v] = dict(T=T)
    fig = dp.plot_transfer(T, [str(i + 1) for i in range(K)], title=f"Matriz de transferência — {LABEL[v]}", subtitle="Blocos escuros fora da diagonal = modelo treinado num regime falha em outro.")
    plt.show()
""")
md("""
**O que vemos.** *Abrupt:* as janelas 6–7 (regime 2, onde P(y) cai a ~7%) são o ponto fora da curva: o modelo treinado nelas falha nas outras e vice-versa, com AUC **abaixo de 0,5** (~0,3–0,4) — a relação entre atributos e rótulo ficou *invertida*, algo que covariate shift não produz. A recuperação é rápida a partir da janela 8.
*Incremental-abrupt:* as linhas/colunas problemáticas (janelas 1, 8, 14–15) reaparecem periodicamente, e o decaimento por lag **não é monotônico** — volta perto de zero em lag ≈ 7 e 14 (o período das réplicas) antes de despencar nos lags mais extremos (treino na janela 1 vs. teste na 20).
""")
code("""
for v, d in D.items():
    e = W[v]["edges"]
    dec = dt.drift_decomposition(d.Z, d.y, e, REF_W)
    CD[v]["dec"] = dec
    fig = dp.plot_decomposition(dec, [str(i + 1) for i in range(K)], title=f"Covariate shift vs. concept drift — {LABEL[v]}", subtitle="Reponderando a referência por p_j(x)/p_ref(x), o resíduo que sobra para o modelo local é mudança em P(y|x).")
    plt.show()
    post = dec[dec.window >= REF_W]; tot = max(post.covariate.sum() + post.concept.sum(), 1e-9)
    md(f"**{LABEL[v]}:** perda média do congelado vs. local = **{post.gap_total.mean():.3f} AUC** · **{post.covariate.sum() / tot:.0%}** explicada por covariate shift · **{post.concept.sum() / tot:.0%}** resíduo (concept drift).")
""")
code("""
for v, d in D.items():
    e = W[v]["edges"]
    coefs = dt.window_coefficients(d.Z, d.y, e)
    cos = dt.cosine_to_first(coefs)
    CD[v]["cos"] = cos
    fig = dp.plot_coefficients(coefs, d.z_names, cos, [str(i + 1) for i in range(K)], top=14, title=f"Coeficientes por janela — {LABEL[v]}", subtitle="Regressão logística ajustada em cada janela; sinais que invertem = a fronteira de decisão foi reaprendida.")
    plt.show()
""")
code("""
for v, d in D.items():
    e = W[v]["edges"]
    imp = dt.importance_by_window(d.Z, d.y, e, d.z_names, REF_W)
    fig = dp.plot_importance(imp, [str(i + 1) for i in range(K)], top=14, title=f"Importância por permutação — {LABEL[v]}", subtitle="Modelo congelado na referência: quais sensores ainda sustentam a previsão em cada janela.")
    plt.show()
""")

md("""
## 7 · Detectores vs. verdade de campo

Agora *medimos* os detectores. Laço fechado: classificador logístico online (blocos de 100; em alarme o modelo é refeito nos últimos 1 500 exemplos). Referências:

* **Congelado** e **online sem detector**;
* **Oráculo** — refaz o modelo nas mudanças de referência (limite superior de uma estratégia reativa).

Métricas de detecção — **recall** (mudanças de referência pegas dentro da tolerância), **precisão**, **atraso** médio e **falsos alarmes** — usam o gabarito definido na seção 2
(5 mudanças no *Abrupt*; 44 no *Incremental-abrupt*). Incluímos também um **detector não supervisionado** (KS sobre as 3 primeiras PCs, sem rótulos) — útil quando rótulos chegam tarde.
""")
code("""
R = {}
for v, d in D.items():
    cps = TRUTH[v]
    Z3, _ = dt.pca_scores(d.Z, int(d.n * 0.05), 3)
    runs = {
        "Congelado": dt.run_stream(d.Z, d.y, strategy="frozen"),
        "Online (sem detector)": dt.run_stream(d.Z, d.y, strategy="online"),
        "DDM": dt.run_stream(d.Z, d.y, dt.DDM(), strategy="adaptive"),
        "Page-Hinkley": dt.run_stream(d.Z, d.y, dt.PageHinkley(), strategy="adaptive"),
        "ADWIN": dt.run_stream(d.Z, d.y, dt.ADWIN(), strategy="adaptive"),
        "Oráculo (CP anotados)": dt.run_stream(d.Z, d.y, strategy="oracle", oracle_cps=cps),
    }
    R[v] = dict(runs=runs, ks=dt.kswin_alarms(Z3), Z3=Z3)
    fig = dp.plot_detectors(runs, d.y, d.n, cps=cps, roll=3000, title=f"Detectores em laço fechado — {LABEL[v]}")
    plt.show()
""")
md("""
**O que vemos.** *Abrupt:* o congelado perde 5 pontos de acurácia no total e **colapsa para 0,52–0,63 nos regimes 2 e 3**, enquanto o online sem detector, os três detectores e o oráculo ficam todos em ≈ 0,870 — no INSECTS, o aprendiz online sozinho captura praticamente todo o ganho, e detectores+refit não acrescentam acurácia. *Incremental-abrupt:* o congelado degrada em degraus que se repetem a cada réplica (0,66 no total) e o online mantém 0,86 (+19 pontos).
""")
code("""
rows = []
for v, d in D.items():
    runs, ks_al = R[v]["runs"], R[v]["ks"]
    cps, tol = TRUTH[v], TOLV[v]
    for name, al in [("DDM", runs["DDM"]["alarms"]), ("Page-Hinkley", runs["Page-Hinkley"]["alarms"]), ("ADWIN", runs["ADWIN"]["alarms"]), ("KS-PCA (não superv.)", ks_al)]:
        ev = dt.evaluate_alarms(al, cps, d.n, tol)
        ev_a = dt.evaluate_alarms(al, d.changepoints, d.n, 10_000)
        acc = 1 - runs[name]["err"].mean() if name in runs else np.nan
        rows.append((LABEL[v], name, acc, ev["n_alarms"], ev["hits"], len(cps), ev["recall"], ev["precision"], ev["false_alarms"], ev["mean_delay"], ev_a["recall"]))
    for name in ["Congelado", "Online (sem detector)", "Oráculo (CP anotados)"]:
        rows.append((LABEL[v], name, 1 - runs[name]["err"].mean(), np.nan, np.nan, len(cps), np.nan, np.nan, np.nan, np.nan, np.nan))
det = pd.DataFrame(rows, columns=["variante", "estratégia", "acurácia", "alarmes", "acertos", "mudanças", "recall", "precisão", "falsos alarmes", "atraso médio (amostras)", "recall nas anotadas"])
display(det.style.format({"acurácia": "{:.4f}", "recall": "{:.0%}", "precisão": "{:.0%}", "recall nas anotadas": "{:.0%}", "atraso médio (amostras)": "{:,.0f}", "alarmes": "{:.0f}", "acertos": "{:.0f}", "falsos alarmes": "{:.0f}"}, na_rep="—")
        .background_gradient(subset=["acurácia"], cmap="Greens").background_gradient(subset=["recall"], cmap="Blues"))
""")
md("""
**O que vemos.** *Abrupt (5 mudanças):* o **DDM não dispara nenhuma vez** (hipótese: o aprendiz online reabsorve o erro rápido demais para o teste de 3σ chegar a disparar); **ADWIN e KS-PCA pegam 4 de 5** (80%), mas o KS-PCA — que não usa rótulos — tem a melhor precisão (44% contra 25%) e menos falsos alarmes (5 vs. 12); o Page-Hinkley pega 3 de 5 com o menor atraso (270 amostras).
*Incremental-abrupt (44 mudanças):* o **ADWIN lidera em recall (66%, 74% de precisão)**; o KS-PCA tem a melhor precisão (82%) com 41% de recall; DDM e Page-Hinkley pegam só 20–30%. Os 2 pontos *anotados* são encontrados por **todos** (100%) — por isso avaliá-los contra a anotação original esconderia as diferenças entre detectores.
""")
code("""
# Fronteira de compromisso: variamos o hiperparâmetro principal de cada detector
grid = []
for v, d in D.items():
    Z3, cps, tol = R[v]["Z3"], TRUTH[v], TOLV[v]
    cfgs = ([("Page-Hinkley", f"λ={l}", lambda l=l: dt.PageHinkley(lam=l)) for l in [10, 25, 50, 100, 200]] +
            [("ADWIN", f"δ={dl}", lambda dl=dl: dt.ADWIN(delta=dl)) for dl in [0.2, 0.05, 0.01, 0.002, 0.0005]] +
            [("DDM", f"out={o}", lambda o=o: dt.DDM(out=o)) for o in [2.0, 3.0, 4.0, 5.0]])
    for name, cfg, make in cfgs:
        r = dt.run_stream(d.Z, d.y, make(), strategy="adaptive")
        ev = dt.evaluate_alarms(r["alarms"], cps, d.n, tol)
        grid.append((LABEL[v], name, cfg, ev["recall"], ev["false_alarms"], ev["mean_delay"], 1 - r["err"].mean(), ev["n_alarms"]))
    for a in [1e-4, 1e-8, 1e-16, 1e-30]:
        al = dt.kswin_alarms(Z3, alpha=a)
        ev = dt.evaluate_alarms(al, cps, d.n, tol)
        grid.append((LABEL[v], "KS-PCA (não superv.)", f"α={a:g}", ev["recall"], ev["false_alarms"], ev["mean_delay"], np.nan, ev["n_alarms"]))
G = pd.DataFrame(grid, columns=["variante", "detector", "config", "recall", "falsos", "atraso", "acurácia", "alarmes"])
colors = {**dp.STRAT_COLORS, "KS-PCA (não superv.)": dt.C["cyan"]}
rng = np.random.default_rng(0)
fig, axes = plt.subplots(2, 2, figsize=(16, 9), constrained_layout=True)
for col, v in enumerate(VARIANTS):
    g = G[G.variante == LABEL[v]]
    ax = axes[0, col]
    for det_name, gg in g.groupby("detector"):
        ax.scatter(gg.falsos + 0.3 * (gg.falsos > 0) * rng.uniform(-0.1, 0.1, len(gg)), gg.recall + rng.uniform(-0.012, 0.012, len(gg)), s=70, color=colors[det_name], label=det_name, edgecolor="white", alpha=0.9)
    ax.set_xscale("symlog", linthresh=1); ax.set_xlabel("falsos alarmes (escala symlog)"); ax.set_ylabel("recall"); ax.set_ylim(-0.05, 1.08)
    ax.set_title(f"{LABEL[v]} — recall vs. falsos alarmes (canto superior esquerdo é melhor)")
    if col == 0: ax.legend(fontsize=8, loc="lower right")
    ax = axes[1, col]
    for det_name, gg in g.dropna(subset=["atraso"]).groupby("detector"):
        ax.scatter(gg.falsos, gg.atraso, s=70, color=colors[det_name], edgecolor="white", alpha=0.9)
    ax.set_xscale("symlog", linthresh=1); ax.set_xlabel("falsos alarmes (escala symlog)"); ax.set_ylabel("atraso médio (amostras)"); ax.set_title("Atraso vs. falsos alarmes (apenas configs com acertos)")
dt.headline(fig, "Fronteira de compromisso dos detectores", "Cada ponto é uma configuração; varre-se λ (Page-Hinkley), δ (ADWIN), limiar de σ (DDM) e α (KS-PCA).")
plt.show()
display(G.sort_values(["variante", "recall", "falsos"], ascending=[True, False, True]).groupby("variante").head(6).style.format({"recall": "{:.0%}", "atraso": "{:,.0f}", "acurácia": "{:.4f}", "falsos": "{:.0f}", "alarmes": "{:.0f}"}, na_rep="—"))
""")
md("""
**O que vemos.** *Abrupt:* a melhor relação custo-benefício é o **KS-PCA com α = 1e-4 (recall 100%, 10 falsos alarmes, atraso ≈ 380)**; o Page-Hinkley com λ = 25 também alcança 100%, mas com 39 falsos alarmes, e com λ = 10 chega a 232. *Incremental-abrupt:* nenhuma configuração passa de ~75% de recall; KS-PCA (α = 1e-4, 8 falsos) e ADWIN (δ = 0,01, 9 falsos) dominam o Page-Hinkley λ = 10, que obtém 73% ao custo de **308 falsos alarmes**. As acurácias prequential quase não variam entre configurações (0,858–0,861): o custo de um detector ruim é o número de refits, não a acurácia.
""")

md("""
## 8 · Change points offline e comparação final

*Binary segmentation* sobre as médias padronizadas dos 33 sensores em blocos (1 000 amostras no *Abrupt*; 500 no *Incremental-abrupt*, onde as mudanças estão a 4 000 amostras umas das outras) — sem rótulos, sem modelo.
Em seguida, uma linha do tempo única com a verdade e **todos** os métodos, e o erro de localização de cada um.
""")
code("""
from sklearn.decomposition import PCA
OFF = {}
for v, d in D.items():
    BSZ = BSZV[v]
    B = dt.block_means(d.Z, BSZ)
    k_true = len(TRUTH[v])
    bk, gains = dt.binseg(B, max_bkps=k_true, min_size=4)
    pc1 = PCA(1, random_state=0).fit_transform(B)[:, 0]
    err_full = np.r_[np.full(R[v]["runs"]["Congelado"]["warm"], np.nan), R[v]["runs"]["Congelado"]["err"].astype(float)]
    nb = len(B)
    err_blk = pd.Series(err_full[: nb * BSZ]).groupby(np.arange(nb * BSZ) // BSZ).mean().values
    OFF[v] = dict(bk=[b * BSZ for b in bk], gains=gains)
    fig = dp.plot_changepoints((np.arange(nb) + 0.5) * BSZ, pc1, bk, gains, cps=TRUTH[v], size=BSZ, err_series=err_blk,
                               title=f"Change points offline — {LABEL[v]}", subtitle=f"Binary segmentation com k = {k_true} (número de mudanças de referência). Verde = detectado, tracejado = referência.")
    plt.show()
""")
md("""
**O que vemos.** *Abrupt:* o binary segmentation, sem rótulos e sem modelo, posiciona 4 dos 5 cortes **quase exatamente** sobre as mudanças anotadas (erro médio de localização ≈ 300 amostras) — a quinta mudança (268 mil) é substituída por um corte em ~279 mil. *Incremental-abrupt:* com k = 44 forçado, os cortes ficam mais dispersos (a estrutura tem blocos de 4–20 mil amostras e o ganho de cada corte é pequeno).
""")
code("""
fig, axes = plt.subplots(2, 1, figsize=(16, 7.6), constrained_layout=True)
methods = ["Referência", "Binary segmentation", "KS-PCA (não superv.)", "DDM", "Page-Hinkley", "ADWIN"]
loc_rows = []
for ax, (v, d) in zip(axes, D.items()):
    marks = {"Referência": TRUTH[v], "Binary segmentation": OFF[v]["bk"], "KS-PCA (não superv.)": R[v]["ks"],
             "DDM": R[v]["runs"]["DDM"]["alarms"], "Page-Hinkley": R[v]["runs"]["Page-Hinkley"]["alarms"], "ADWIN": R[v]["runs"]["ADWIN"]["alarms"]}
    pal = {"Referência": dt.C["ink"], "Binary segmentation": dt.C["green"], "KS-PCA (não superv.)": dt.C["cyan"], "DDM": dp.STRAT_COLORS["DDM"], "Page-Hinkley": dp.STRAT_COLORS["Page-Hinkley"], "ADWIN": dp.STRAT_COLORS["ADWIN"]}
    for i, mth in enumerate(methods):
        pts = np.array(marks[mth])
        ax.vlines(pts, i - 0.38, i + 0.38, color=pal[mth], lw=2.2 if mth == "Referência" else 1.4)
    for c in d.changepoints: ax.axvline(c, color=dt.C["ink"], ls=(0, (4, 3)), lw=0.8, alpha=0.4, zorder=0)
    ax.set_yticks(range(len(methods))); ax.set_yticklabels(methods); ax.set_ylim(-0.7, len(methods) - 0.3); ax.invert_yaxis()
    ax.set_xlim(0, d.n); ax.set_title(f"{LABEL[v]} ({len(TRUTH[v])} mudanças de referência)"); ax.grid(axis="y", visible=False); dt.thousands(ax)
    for mth in methods[1:]:
        ev = dt.evaluate_alarms(marks[mth], TRUTH[v], d.n, TOLV[v])
        m_loc = dt.match_changepoints(marks[mth], TRUTH[v], TOLV[v])
        loc_rows.append((LABEL[v], mth, len(marks[mth]), ev["recall"], m_loc["covered"] / m_loc["of"], ev["precision"], ev["false_alarms"], ev["mean_delay"], m_loc["mean_abs_error"]))
axes[1].set_xlabel("amostras")
dt.headline(fig, "Linha do tempo: referência x todos os métodos", "Cada traço é um alarme/quebra. Linhas tracejadas finas = mudanças anotadas. Binseg e KS-PCA não usam rótulos.")
plt.show()
cmp_ = pd.DataFrame(loc_rows, columns=["variante", "método", "alarmes", "recall (só após a mudança)", "cobertura simétrica", "precisão", "falsos alarmes", "atraso médio", "erro absoluto de localização"])
display(cmp_.style.format({"recall (só após a mudança)": "{:.0%}", "cobertura simétrica": "{:.0%}", "precisão": "{:.0%}", "atraso médio": "{:,.0f}", "erro absoluto de localização": "{:,.0f}", "alarmes": "{:.0f}", "falsos alarmes": "{:.0f}"}, na_rep="—").background_gradient(subset=["cobertura simétrica"], cmap="Blues"))
""")
md("""
**O que vemos.** No *Abrupt*, os métodos concordam: **binary segmentation, KS-PCA e ADWIN alinham-se com as mudanças anotadas**; o Page-Hinkley dispara também em pontos não anotados (por exemplo ~30–60 mil e ~160 mil) e o DDM não aparece. Na tabela, o recall "só após a mudança" **subestima** o binary segmentation (40%) porque um corte poucas amostras *antes* da mudança conta como erro; a cobertura simétrica mostra o quanto ele realmente localiza. No *Incremental-abrupt*, ADWIN e KS-PCA repetem alarmes nas mesmas posições relativas dentro das três réplicas — o que é a assinatura da estrutura recorrente.
""")

cells.extend(insects_policy_section(9))
md("""
**Leitura das políticas.** A cobertura usa as mudanças publicadas que caem na janela online.
Na Incremental-abrupt, ela mede a resposta às fronteiras entre réplicas. As mudanças internas
inferidas pelo perfil dos rótulos dão contexto aos retreinos fora dessas janelas. Uma promoção
próxima de uma mudança indica coincidência temporal. O regret mede o saldo de erro e custo.
""")
cells.extend(insects_tuning_section(10))
md("""
**Leitura do ajuste.** A tabela de concordância mostra quais candidatos se repetiram nas duas
direções. A decisão final depende do regret na variante de destino. O painel final quantifica
o resultado das alterações em conjunto comparado com os limiares fixos da campanha.
""")
md("## 11 · Painel e síntese")
code("""
for v, d in D.items():
    e = W[v]["edges"]
    tbl = W[v]["tbl"]
    rate = dt.label_rate(d.y, e)
    cd, _, _ = dt.corr_drift(d.X, e, REF_W)
    signals = {
        "KS máximo por sensor": tbl.pivot(index="feature", columns="window", values="effect").max(axis=0).values,
        "PSI médio": tbl.pivot(index="feature", columns="window", values="psi").mean(axis=0).values,
        "Correlação (Frobenius)": cd,
        "MMD² vs. referência": MV[v]["mmd"],
        "Domain AUC vs. referência": MV[v]["auc"],
        "Domain AUC consecutivo (velocidade)": np.nan_to_num(MV[v]["prev"], nan=np.nanmin(MV[v]["prev"])),
        "Prior P(y)": rate.rate.values,
        "Perda do congelado (AUC)": CD[v]["dec"].gap_total.values,
        "Resíduo de concept drift": CD[v]["dec"].concept.values,
        "Rotação dos coeficientes (1−cos)": 1 - CD[v]["cos"],
    }
    fig = dp.plot_dashboard(signals, [str(i + 1) for i in range(K)], title=f"Painel de drift — {LABEL[v]}")
    for x in dp._cp_windows(e, d.changepoints): fig.axes[0].axvline(x, color=dt.C["cyan"], lw=2, ls=(0, (3, 2)))
    plt.show()
""")
code("""
lines = []
for v, d in D.items():
    runs = R[v]["runs"]
    dec = CD[v]["dec"]; post = dec[dec.window >= REF_W]; tot = max(post.covariate.sum() + post.concept.sum(), 1e-9)
    t = det[(det.variante == LABEL[v])].set_index("estratégia")
    best = t.loc[["DDM", "Page-Hinkley", "ADWIN", "KS-PCA (não superv.)"]].sort_values(["recall", "falsos alarmes"], ascending=[False, True]).iloc[0]
    rt = dt.label_rate(d.y, W[v]["edges"]).rate
    lines += [f"**{LABEL[v]}** ({len(TRUTH[v])} mudanças de referência)",
        f"- *Data drift:* AUC do domain classifier chega a {np.nanmax(MV[v]['auc']):.2f} (piso ≈ {MV[v]['auc_fl']:.2f}).",
        f"- *Label drift:* P(y=1) = {d.y.mean():.1%} no total; entre janelas varia de {rt.min():.1%} a {rt.max():.1%}.",
        f"- *Concept drift:* congelado perde {post.gap_total.mean():.3f} AUC vs. local; {post.covariate.sum() / tot:.0%} é covariate shift, {post.concept.sum() / tot:.0%} é resíduo.",
        f"- *Acurácia:* congelado {1 - runs['Congelado']['err'].mean():.3f} · online {1 - runs['Online (sem detector)']['err'].mean():.3f} · DDM {1 - runs['DDM']['err'].mean():.3f} · PH {1 - runs['Page-Hinkley']['err'].mean():.3f} · ADWIN {1 - runs['ADWIN']['err'].mean():.3f} · oráculo {1 - runs['Oráculo (CP anotados)']['err'].mean():.3f}.",
        f"- *Detecção (config. padrão):* melhor = **{best.name}** — recall {best['recall']:.0%}, {best['falsos alarmes']:.0f} falsos alarmes, atraso médio {best['atraso médio (amostras)']:,.0f} amostras."]
    lines.extend(policy_summary(SUMM[v], BE[v], HPS[v], FINAL[v]))
    track = REACT[REACT["variante"] == LABEL[v]].set_index("política")
    reactions = []
    for policy in ("upf", "cara", "cara_cumulative", "cara_periodic", "oracle"):
        row = track.loc[pol.LABELS[policy]]
        reactions.append(
            f"{row.name} {row['mudanças respondidas']} ({row['promoções fora de mudanças']} fora)"
        )
    lines.append(f"- **Reação em até {REACT_TOL} lotes (seed 42):** " + ", ".join(reactions) + ".")
md("### Resumo quantitativo\\n" + "\\n".join(lines))
""")

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "drift_insects.ipynb"
    build(cells, out, timeout=3600)
    print("built", out)
