import sys
from pathlib import Path

from common import SETUP, build
from policy_cells import policy_section, tuning_section

cells = []


def md(t):
    cells.append(("md", t))


def code(t):
    cells.append(("code", t))


md("""
# ⚡ Electricity — Detecção de Data Drift e Concept Drift

**Dataset:** NSW Electricity (Harries, 1999 · OpenML 151) · 45 312 observações a cada 30 min (maio/1996 → dezembro/1998) · alvo `class` = **UP** (preço sobe) / **DOWN**
em relação à média móvel das últimas 24 h · mercado de Nova Gales do Sul (NSW) acoplado ao de Victoria (VIC).

Este é *o* benchmark clássico de concept drift real em fluxos de dados. Aqui vamos além do "tem drift / não tem": **onde**, **de que tipo** e **com que velocidade**.

| Tipo | O que muda | Como é medido aqui |
|---|---|---|
| **Data drift** | $P(X)$ | KS, PSI, JS, Wasserstein por variável · estrutura de correlação · MMD · *domain classifier* |
| **Label drift** | $P(y)$ | prior por janela (IC de Wilson) · χ² e φ · prior por hora do dia |
| **Concept drift** | $P(y\\mid X)$ | matriz de transferência · decomposição covariate × concept · coeficientes · importâncias · DDM / Page-Hinkley / ADWIN · change points offline |

> Todo teste contra a referência vem com **piso de ruído** (mesma métrica entre duas metades aleatórias da referência). Com milhares de linhas por janela, o que importa é o tamanho do efeito frente ao ruído, não o p-valor.

**Roteiro:** 1 Setup → 2 Estrutura do fluxo → 3 Data drift univariado → 4 Distribuições, perfil diário e correlações → 5 Multivariado → 6 Label drift → 7 Concept drift → 8 Detectores online → 9 Change points → 10 Políticas UPF/CARA → 11 Hiperparâmetros → 12 Painel e síntese
""")

md("## 1 · Setup e carregamento")
code(SETUP)
code("""
data = dt.load_electricity()
X, y, ctx = data.X, data.y, data.context
print(f"{data.n:,} observações · {X.shape[1]} atributos · {y.mean():.1%} UP\\nfonte: {data.notes['path']}")
display(pd.concat([ctx, X, pd.Series(np.where(y == 1, "UP", "DOWN"), name="class")], axis=1).head(6))
display(X.describe().T)
""")

md("""
## 2 · Estrutura do fluxo

Antes de qualquer teste, duas inspeções de sanidade que mudam toda a interpretação:

1. **As variáveis de Victoria (`vicprice`, `vicdemand`, `transfer`) são constantes no início do arquivo?**
2. **A coluna `date` (tempo normalizado em [0, 1]) tem lacunas?**

Usaremos **20 janelas de ~2 265 observações (≈ 47 dias)** e os **2 primeiros blocos como referência**.
""")
code("""
K, REF_W = 20, 2
edges = dt.make_edges(data.n, K)
xl = [str(i + 1) for i in range(K)]
xs = dt.centers(edges)
win = np.repeat(np.arange(K), np.diff(edges))

first_vary = {c: int(np.argmax(X[c].to_numpy() != X[c].iloc[0])) for c in ["vicprice", "vicdemand", "transfer"]}
NSW = ["period", "nswprice", "nswdemand"]
nsw_idx = [data.z_names.index(c) for c in NSW]
Znsw = data.Z[:, nsw_idx]
FIRST_VIC = max(first_vary.values())
md(f"**Variáveis de Victoria deixam de ser constantes** (`vicprice` na linha {first_vary['vicprice']:,}, `vicdemand` na {first_vary['vicdemand']:,}, `transfer` na {first_vary['transfer']:,}) — "
   f"ou seja, **{FIRST_VIC / data.n:.0%} do fluxo (~{FIRST_VIC // (data.n // K)} janelas) tem essas três variáveis imputadas com um único valor**. "
   f"Qualquer teste contra uma referência no início vai acusar um \\"drift\\" máximo assim que elas passam a variar: é um **artefato de dados faltantes**, não necessariamente mudança de mercado.")
d = ctx["date"].to_numpy()
gaps = np.diff(d)
big = np.flatnonzero(gaps > 0.05)          # saltos de ~1/20 do período total ou mais
md(f"A coluna `date` tem **{len(big)} salto(s) grande(s)**: " + ", ".join(f"linha {i:,} (Δdate = {gaps[i]:.3f})" for i in big) +
   f". O fluxo é, portanto, a concatenação de {len(big) + 1} trechos contíguos; janelas que cruzam um salto misturam períodos não adjacentes no calendário.")
""")
code("""
fig, axes = plt.subplots(3, 1, figsize=(16, 8.5), constrained_layout=True, sharex=True)
roll = 336  # 1 semana (48 x 7)
ax = axes[0]
for c, col in [("nswprice", dt.C["blue"]), ("vicprice", dt.C["orange"])]:
    ax.plot(pd.Series(X[c]).rolling(roll).mean().values, color=col, label=c)
ax.set_title("Preço (média móvel de 1 semana, escala normalizada)"); ax.legend(loc="upper right")
ax = axes[1]
for c, col in [("nswdemand", dt.C["blue"]), ("vicdemand", dt.C["orange"]), ("transfer", dt.C["green"])]:
    ax.plot(pd.Series(X[c]).rolling(roll).mean().values, color=col, label=c)
ax.set_title("Demanda e transferência entre mercados (média móvel de 1 semana)"); ax.legend(loc="upper right", ncol=3)
ax = axes[2]
ax.plot(pd.Series(y).rolling(roll).mean().values, color=dt.C["pink"], label="P(UP)")
ax.axhline(y.mean(), color=dt.C["muted"], ls=":", lw=1)
ax.set_title("Proporção de UP (média móvel de 1 semana)"); ax.set_xlabel("observação")
dt.thousands(ax)
for a in axes:
    a.axvspan(0, FIRST_VIC, color=dt.C["yellow"], alpha=0.10)
    for e in edges[1:-1]: a.axvline(e, color=dt.C["grid"], lw=0.6, zorder=0)
axes[0].text(FIRST_VIC / 2, axes[0].get_ylim()[1] * 0.92, "variáveis de Victoria constantes", ha="center", fontsize=9, color=dt.C["muted"])
dt.headline(fig, "Visão geral do fluxo", "Faixa amarela: Victoria imputada com valor único. Linhas finas: fronteiras das 20 janelas.")
plt.show()
""")
md("""
**O que vemos.** Até a observação ~17 400 (faixa amarela) as três variáveis de Victoria são **retas** — o dataset original preencheu o que faltava com um valor único. Depois, `vicprice` passa a seguir `nswprice` de perto, `vicdemand` acompanha `nswdemand` e `transfer` oscila amplamente: os dois mercados "se acoplam".
O nível de `nswprice` cai de ~0,07 para ~0,04 e volta a ~0,07 no fim; a proporção de UP varia de forma contínua e sem tendência única — o conceito aqui é uma **dinâmica**, não um degrau.
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(16, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": [1.3, 1]})
uniq = pd.DataFrame({c: [X[c].iloc[a:b].nunique() / (b - a) for a, b in zip(edges[:-1], edges[1:])] for c in X.columns}, index=range(1, K + 1)).T
sns.heatmap(uniq, ax=axes[0], cmap=dt.SEQ_COOL, vmin=0, vmax=1, annot=True, fmt=".1f", annot_kws={"size": 7}, cbar_kws={"label": "valores distintos ÷ linhas da janela", "shrink": 0.8}, linewidths=0.5, linecolor="white")
axes[0].set_title("Diversidade de valores por variável e janela"); axes[0].set_xlabel("janela"); axes[0].grid(False)
axes[1].plot(ctx["date"].values, color=dt.C["violet"], lw=1.6)
for gi in big:
    axes[1].axvline(gi, color=dt.C["red"], ls=(0, (3, 3)), lw=1.2)
    axes[1].annotate(f"salto de {gaps[gi]:.2f}", (gi, ctx["date"].values[gi]), textcoords="offset points", xytext=(6, -14), fontsize=8.5, color=dt.C["red"])
axes[1].set_title("`date` (tempo normalizado) por linha"); axes[1].set_xlabel("linha"); axes[1].set_ylabel("date"); dt.thousands(axes[1])
dt.headline(fig, "Sanidade dos dados", "Onde as variáveis de Victoria são constantes e onde o calendário dá saltos.",
            caption="à esquerda, a fração de valores distintos de cada variável em cada janela (0 = constante, 1 = todos diferentes): Victoria é constante nas ~7 primeiras janelas. À direita, o tempo normalizado `date`: degraus verticais (linhas vermelhas) são lacunas de calendário entre trechos contíguos.")
plt.show()
""")

md("""
## 3 · Data drift univariado

Cada janela é comparada à referência (2 primeiras janelas): **KS** (efeito), **PSI** (< 0,1 estável · 0,1–0,25 moderado · > 0,25 forte), **JS** e **Wasserstein** (em desvios-padrão da referência).
Esperamos ver as três variáveis de Victoria "acenderem" assim que deixam de ser constantes — o gráfico mostra quanto *mais* além desse artefato há drift real em NSW.
""")
code("""
tbl = dt.univariate_drift(X, edges, REF_W)
floor = dt.noise_floor(X, edges, REF_W)
fig = dp.plot_univariate(tbl, floor, xl, effect_name="KS")
plt.show()
""")
md("""
**O que vemos.** (i) `vicprice`, `vicdemand` e `transfer` ficam cinza até a janela 7 e "acendem" na 8 — o artefato de imputação, com KS ≈ 0,9–1,0 e PSI > 1;
(ii) **mesmo antes disso**, `nswprice` e `nswdemand` já saem do piso de ruído nas janelas 4–7 (KS ≈ 0,2–0,4): há drift real em NSW sem qualquer influência de Victoria; (iii) `period` (hora do dia) é estável por construção — serve de controle negativo.
""")
code("""
post = tbl[tbl.window >= REF_W]
summ = (post.groupby("feature")
        .agg(ks_medio=("effect", "mean"), ks_max=("effect", "max"), psi_medio=("psi", "mean"), psi_max=("psi", "max"), js_medio=("js", "mean"), wasserstein_medio=("wd", "mean"))
        .join(floor["effect"].rename("piso_ks"))
        .assign(razao_vs_ruido=lambda d: d.ks_medio / d.piso_ks.replace(0, np.nan))
        .sort_values("ks_medio", ascending=False))
display(summ.style.format("{:.3f}").background_gradient(subset=["ks_medio", "psi_max"], cmap="rocket_r"))
""")

md("""
## 4 · Distribuições, perfil diário e estrutura de correlação

* **Ridgelines**: como a forma da distribuição migra de janela para janela;
* **Perfil diário**: `period` é o *slot* de 30 min do dia (0 → 1 = 00:00 → 24:00); o formato da demanda ao longo do dia é um padrão forte e pode mudar de nível sem mudar de forma;
* **Correlações**: o que muda é frequentemente a *relação* entre variáveis (preço × demanda, NSW × VIC) mais do que cada uma isoladamente.
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)
for ax, col in zip(axes, ["nswprice", "nswdemand", "transfer"]):
    dt.ridgeline(ax, [X[col].to_numpy()[edges[j]:edges[j+1]] for j in range(K)], xl)
    ax.set_title(col); ax.set_ylabel("janela")
    ax.set_yticks([K - i for i in range(0, K, 3)]); ax.set_yticklabels([xl[i] for i in range(0, K, 3)])
dt.headline(fig, "Ridgelines por janela (20 períodos de ~47 dias)", "Cada fatia é a densidade de uma janela; picos que migram para a direita/esquerda são deslocamentos de nível.")
plt.show()
""")
code("""
slot = (X.period.to_numpy() * 47).round().astype(int)   # period = k/47, k = 0..47 (slots de 30 min)
def profile(col):
    return pd.crosstab(slot, win, values=X[col].to_numpy(), aggfunc="mean")
fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
for ax, col, cmap in zip(axes, ["nswdemand", "nswprice", "nswprice"], [dt.SEQ, dt.SEQ, dt.DIV]):
    P = profile(col)
    if ax is axes[2]:
        P = P.sub(P.iloc[:, :REF_W].mean(axis=1), axis=0)
        sns.heatmap(P, ax=ax, cmap=dt.DIV, center=0, cbar_kws={"label": "Δ vs. perfil da referência", "shrink": 0.8}, linewidths=0)
        ax.set_title("nswprice — desvio do perfil de referência")
    else:
        sns.heatmap(P, ax=ax, cmap=cmap, cbar_kws={"label": col, "shrink": 0.8}, linewidths=0)
        ax.set_title(f"{col} — perfil diário por janela")
    ax.set_xlabel("janela"); ax.set_ylabel("slot de 30 min (0 = 00:00)"); ax.grid(False)
    ax.set_xticks(np.arange(K)[::3] + 0.5); ax.set_xticklabels(np.arange(1, K + 1)[::3], rotation=0)
    ax.set_yticks([0, 12, 24, 36, 47]); ax.set_yticklabels(["00h", "06h", "12h", "18h", "23h"], rotation=0)
dt.headline(fig, "Perfil diário de demanda e preço", "Linhas = hora do dia; colunas = janelas. Faixas horizontais que mudam de cor ao longo do tempo = o formato do dia mudou.")
plt.show()
""")
md("""
**O que vemos.** A demanda tem o formato típico de dois picos (manhã e fim de tarde), com a intensidade variando em ciclos de ~8 janelas (colunas 1–3, 9–11 e 17–19 mais escuras): **sazonalidade anual recorrente**. O preço muda de patamar entre as janelas 9 e 16 (painel direito, tons azuis: ~0,04–0,06 abaixo do perfil da referência) em *todas* as horas do dia — um deslocamento de nível, não de formato.
""")
code("""
cd, ref_corr, mats = dt.corr_drift(X, edges, REF_W)
labs = list(X.columns)
fig = plt.figure(figsize=(17, 4.8), constrained_layout=True)
gs = fig.add_gridspec(1, 4, width_ratios=[1.3, 1, 1, 1])
ax = fig.add_subplot(gs[0]); ax.plot(np.arange(1, K + 1), cd, "-o", ms=4, color=dt.C["violet"]); ax.axvspan(0.5, REF_W + 0.5, color=dt.C["yellow"], alpha=0.12)
ax.set_title("Distância da matriz de correlação"); ax.set_xlabel("janela"); ax.set_ylabel("distância de Frobenius (normalizada)"); ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
for i, (j, ttl) in enumerate([(REF_W - 1, "referência"), (K // 2, f"janela {K // 2 + 1}"), (K - 1, f"janela {K}")]):
    a = fig.add_subplot(gs[i + 1])
    sns.heatmap(mats[j], ax=a, cmap=dt.DIV, center=0, vmin=-1, vmax=1, square=True, cbar=i == 2, xticklabels=labs, yticklabels=labs if i == 0 else False, annot=True, fmt=".1f", annot_kws={"size": 7}, linewidths=0.5, linecolor="white")
    a.set_title(f"Correlação — {ttl}"); a.grid(False); a.tick_params(labelsize=7, length=0)
dt.headline(fig, "Estrutura de correlação", "Correlações com Victoria na referência são 0 (constantes); depois aparecem — preço e demanda dos dois mercados se acoplam.")
plt.show()
""")
md("""
**O que vemos.** A distância da matriz de correlação dá um **degrau** na janela 8: na referência as variáveis de Victoria têm correlação 0 por serem constantes; depois `vicprice` ≈ `nswprice` (ρ ≈ 1,0), `vicdemand` ≈ `nswdemand` (ρ ≈ 0,8) e `transfer` fica negativamente correlacionado com tudo (ρ ≈ −0,5 a −0,8). Mudança de **estrutura**, invisível nas marginais.
""")

md("""
## 5 · Data drift multivariado

Usamos dois recortes de atributos para separar **artefato** de **mudança real**:

* **Todas as variáveis (6)** — inclui o aparecimento de Victoria;
* **Só NSW (`period`, `nswprice`, `nswdemand`)** — não depende do artefato de imputação.
""")
code("""
res = {}
for name, Z_ in [("Todas as variáveis", data.Z), ("Só NSW", Znsw)]:
    res[name] = dict(
        mmd=dt.mmd_vs_reference(Z_, edges, REF_W), mmd_fl=dt.mmd_noise(Z_, edges, REF_W),
        auc=dt.domain_auc_series(Z_, edges, REF_W), auc_fl=dt.domain_auc_noise(Z_, edges, REF_W),
        prev=dt.domain_auc_prev_series(Z_, edges))
for name, r in res.items():
    fig = dp.plot_multivariate(xs, r["mmd"], r["mmd_fl"], r["auc"], r["auc_fl"], r["prev"], title=f"Data drift multivariado — {name}",
                               subtitle="MMD² e domain classifier contra a referência; à direita, o salto entre janelas consecutivas.")
    plt.show()
""")
md("""
**O que vemos.** Com todas as variáveis o domain classifier satura em AUC ≈ 1,0 assim que Victoria varia. Restrito a NSW ele ainda sobe de ~0,66 (janelas 1–2) para 0,9–0,99 entre as janelas 4 e 15 e fica em ~0,88–0,91 no final. O MMD² sobe em degraus (≈ 0,07 nas janelas 4–6, ≈ 0,04 em 7–9, máximo ≈ 0,11 em 13–15) e recua a ~0,02–0,04 nas últimas janelas.
No painel da direita, o AUC entre janelas *consecutivas* é alto (~0,85–0,95) quase sempre — o regime muda continuamente — e cai a ~0,72 em torno da janela 15–16, onde janelas vizinhas são mais parecidas.
""")
code("""
fig, ax = plt.subplots(figsize=(14, 4.2), constrained_layout=True)
kk = np.arange(1, K + 1)
ax.axhspan(0.5, max(res["Só NSW"]["auc_fl"], res["Todas as variáveis"]["auc_fl"]), color=dt.C["grid"], label="piso de ruído")
ax.plot(kk, res["Todas as variáveis"]["auc"], "-o", ms=4, color=dt.C["orange"], label="todas as variáveis")
ax.plot(kk, res["Só NSW"]["auc"], "-o", ms=4, color=dt.C["blue"], label="só NSW")
ax.axvspan(0.5, FIRST_VIC / (data.n // K) + 0.5, color=dt.C["yellow"], alpha=0.12, label="Victoria constante")
ax.set_ylim(0.45, 1.02); ax.set_xlabel("janela"); ax.set_ylabel("AUC do domain classifier"); ax.legend(loc="center right"); ax.set_title("Artefato vs. drift real")
dt.headline(fig, "Quanto do drift é só 'Victoria aparecendo'?", "A curva laranja satura em 1,0 assim que Victoria varia; a azul mostra o drift que sobra em NSW.")
plt.show()
""")
md("""
**Resultado-chave.** O drift multivariado é real **mesmo sem Victoria**: restrito a `period`, `nswprice` e `nswdemand` o domain classifier separa janelas tardias da referência com AUC 0,9–0,99 (piso ≈ 0,52). A curva laranja só confirma que o artefato de imputação soma-se a isso.
""")
code("""
jlast = K - 1
imp_all = dt.domain_importance(data.Z[:edges[REF_W]], data.Z[edges[jlast]:], data.z_names)
imp_nsw = dt.domain_importance(Znsw[:edges[REF_W]], Znsw[edges[jlast]:], NSW)
fig, axes = plt.subplots(1, 2, figsize=(14, 4), constrained_layout=True)
for ax, imp, ttl, col in [(axes[0], imp_all, "Todas as variáveis", dt.C["orange"]), (axes[1], imp_nsw, "Só NSW", dt.C["blue"])]:
    s = imp[::-1]; ax.barh(s.index, s.values, color=col); ax.set_title(ttl); ax.set_xlabel("queda de AUC ao permutar")
dt.headline(fig, "Atribuição: quem denuncia o drift? (referência vs. última janela)", "Importância por permutação do domain classifier.")
plt.show()
""")
code("""
Z2, pca = dt.pca_scores(data.Z, edges[REF_W], 2)
fig = dp.plot_pca(Z2, y, edges, pca.explained_variance_ratio_)
plt.show()
""")
code("""
M = dt.mmd_matrix(Znsw, edges)
clusters, leaves, _ = dt.cluster_windows(M, 4)
fig = dp.plot_similarity(M, xl, clusters, leaves, k=4, title="Recorrência de regimes (só NSW)",
                         subtitle="Blocos quadrados = períodos parecidos entre si; blocos fora da diagonal = períodos distantes no tempo mas semelhantes.")
plt.show()
""")
md("""
**O que vemos.** Há quatro regimes (só NSW): janelas 1–2 (referência), 3–8, 11–16 e um grupo com 9–10/17–18 — as janelas 17–20 **se parecem com 1–8** (cores repetidas na faixa inferior): o mercado **retorna** a um estado anterior. Isso é concept drift *recorrente*, não monotônico: estratégias que descartam o passado desperdiçam conhecimento útil.
""")

md("""
## 6 · Label drift — $P(y)$

A fração de UP muda ao longo do tempo? E, como o rótulo é definido contra a média das últimas 24 h, o prior depende fortemente da **hora do dia**: olhamos também o prior por slot × janela.
""")
code("""
rate = dt.label_rate(y, edges)
chi = dt.label_chi2(y, edges, REF_W)
fig = dp.plot_label(rate, chi)
plt.show()
""")
md("""
**O que vemos.** P(UP) fica em ~0,40 nas 3 primeiras janelas, salta a ~0,5 nas janelas 8–10, volta a ~0,35–0,45 e dispara a 0,53 na janela 18. O efeito φ passa de 0,1 apenas em dois momentos (janelas 4 e 18): o prior **oscila**, mas o drift de P(y) é moderado se comparado ao de P(y|X).
""")
code("""
P = pd.crosstab(slot, win, values=y, aggfunc="mean")
fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), constrained_layout=True)
sns.heatmap(P, ax=axes[0], cmap=dt.DIV, center=y.mean(), cbar_kws={"label": "P(UP)", "shrink": 0.8}, linewidths=0)
axes[0].set_title("P(UP) por hora do dia × janela"); axes[0].grid(False); axes[0].set_xlabel("janela"); axes[0].set_ylabel("slot")
axes[0].set_xticks(np.arange(K)[::3] + 0.5); axes[0].set_xticklabels(np.arange(1, K + 1)[::3], rotation=0)
axes[0].set_yticks([0, 12, 24, 36, 47]); axes[0].set_yticklabels(["00h", "06h", "12h", "18h", "23h"], rotation=0)
for j in [0, K // 3, 2 * K // 3, K - 1]:
    axes[1].plot(np.arange(48) / 2, P[j], lw=1.6, label=f"janela {j + 1}")
axes[1].axhline(y.mean(), color=dt.C["muted"], ls=":"); axes[1].set_xlabel("hora do dia"); axes[1].set_ylabel("P(UP)"); axes[1].legend(ncol=2)
axes[1].set_title("Perfil horário em 4 períodos")
dt.headline(fig, "Prior condicional à hora do dia", "O ciclo diário domina o prior; mudanças de fase ou amplitude entre janelas indicam drift estrutural no mercado.")
plt.show()
""")
md("""
**O que vemos.** O prior condicional à hora é muito mais informativo que o global: P(UP) ≈ 0 de madrugada (preços caem depois do pico noturno) e 0,6–0,85 entre 7h e 12h. A **fase e a amplitude** mudam entre períodos (por exemplo, a janela 20 é muito mais agressiva às 23h que a janela 1; a janela 14 inverte o padrão no meio da manhã) — mudança no mecanismo, não só no nível.
""")

md("""
## 7 · Concept drift — $P(y\\mid X)$

1. **Matriz de transferência** (todas as variáveis): treino na janela *i*, teste na *j*. Modelos treinados antes de Victoria varrer não conseguem usar essas variáveis depois — a assimetria é informativa;
2. **Decomposição covariate × concept** (só NSW, para não contaminar com o artefato);
3. **Coeficientes por janela** e **importâncias por permutação**.
""")
code("""
T = dt.transfer_matrix(data.Z, y, edges)
fig = dp.plot_transfer(T, xl)
plt.show()
md(f"AUC local médio (diagonal): **{np.nanmean(np.diag(T)):.3f}** · fora da diagonal: **{np.nanmean(T[~np.eye(K, dtype=bool)]):.3f}** · "
   f"treino no passado → teste no futuro: **{np.nanmean(T[np.triu_indices(K, 1)]):.3f}** · treino no futuro → teste no passado: **{np.nanmean(T[np.tril_indices(K, -1)]):.3f}**.")
""")
md("""
**O que vemos.** Dois fenômenos distintos: (i) o AUC local (diagonal) é alto (~0,92), mas **cai 0,10–0,18 nas demais janelas** e o decaimento é gradual até lag ~6: a regra aprendida numa janela envelhece com o tempo; (ii) as linhas 13–15 (treinar nas janelas 13, 14, 15) transferem muito mal para todas as outras — a janela 13 atravessa um dos saltos de `date` (≈ linha 29 000) e mistura dois períodos distintos.
O ganho de lag ≥ 15 indica **recorrência**: janelas muito distantes voltam a se parecer.
""")
code("""
dec = dt.drift_decomposition(Znsw, y, edges, REF_W)
fig = dp.plot_decomposition(dec, xl)
plt.show()
post = dec[dec.window >= REF_W]
tot = max(post.covariate.sum() + post.concept.sum(), 1e-9)
md(f"Só NSW, fora da referência: o modelo congelado perde em média **{post.gap_total.mean():.3f} AUC** para o modelo local; "
   f"**{post.covariate.sum() / tot:.0%}** da perda é explicada por covariate shift e **{post.concept.sum() / tot:.0%}** é resíduo (concept drift).")
""")
md("""
**O que vemos.** Com apenas variáveis NSW, reponderar a referência quase não ajuda (linha roxa ≈ cinza): a perda **não** vem de P(X) — é resíduo de **concept drift**, crescente a partir da janela 3 e com picos nas janelas 11, 14 e 16 (o congelado cai a ~0,62 de AUC contra 0,82–0,83 do modelo local).
""")
code("""
coefs = dt.window_coefficients(data.Z, y, edges)
cos = dt.cosine_to_first(coefs)
fig = dp.plot_coefficients(coefs, data.z_names, cos, xl, top=6)
plt.show()
""")
md("""
**O que vemos.** O coeficiente de `nswprice` é sempre positivo e dominante (o preço atual vs. média móvel); o de `transfer` muda de sinal (azul na janela 14, forte positivo na 20) e o cosseno com a janela 1 cai a ~0,7 na janela 16 — coincide com os picos de resíduo da decomposição. `vicprice` tem coeficiente ≈ 0: com ρ ≈ 1 com `nswprice`, a regularização o deixa de fora (colinearidade).
""")
code("""
imp = dt.importance_by_window(data.Z, y, edges, data.z_names, REF_W)
fig = dp.plot_importance(imp, xl, top=6)
plt.show()
""")
md("""
**Leitura.** `nswprice` carrega praticamente toda a importância preditiva; `transfer` e `nswdemand` ganham peso nas janelas tardias, quando passam a conter informação — o modelo congelado, treinado sem essas variáveis, não sabe usá-las.
""")

md("""
## 8 · Detectores online em laço fechado

Classificador logístico online (*test-then-train*, blocos de 100 observações) alimenta **DDM**, **Page-Hinkley** e **ADWIN**; em cada alarme o modelo é refeito nas últimas 1 500 observações.
Comparação com o modelo **congelado** e com o **online sem detector**. Como não há pontos de mudança anotados, avaliamos por ganho de acurácia e pelo padrão dos alarmes.
""")
code("""
runs = {
    "Congelado": dt.run_stream(data.Z, y, strategy="frozen"),
    "Online (sem detector)": dt.run_stream(data.Z, y, strategy="online"),
    "DDM": dt.run_stream(data.Z, y, dt.DDM(), strategy="adaptive", buffer=1000),
    "Page-Hinkley": dt.run_stream(data.Z, y, dt.PageHinkley(), strategy="adaptive", buffer=1000),
    "ADWIN": dt.run_stream(data.Z, y, dt.ADWIN(), strategy="adaptive", buffer=1000),
}
fig = dp.plot_detectors(runs, y, data.n, roll=2000, warm=2000)
for ax in fig.axes: ax.axvspan(0, FIRST_VIC, color=dt.C["yellow"], alpha=0.07, zorder=0)
plt.show()
tab = pd.DataFrame({k: {"acurácia": 1 - r["err"].mean(), "alarmes": len(r["alarms"]), "acurácia 2ª metade": 1 - r["err"][len(r["err"]) // 2:].mean()} for k, r in runs.items()}).T
display(tab.style.format({"acurácia": "{:.4f}", "alarmes": "{:.0f}", "acurácia 2ª metade": "{:.4f}"}).background_gradient(subset=["acurácia"], cmap="Greens"))
""")
md("""
**O que vemos.** O modelo **congelado** cai a ~0,53 de acurácia no pior ponto (janela ~11); o online sem detector mantém ~0,76 e **todos os detectores o superam** (0,77–0,78). O DDM é o mais ativo (156 alarmes, quase todos depois do início de Victoria — quando a estrutura muda); PH e ADWIN disparam 22–40 vezes e já nas janelas iniciais. Todos refletem a queda de acurácia comum entre ~20 k e ~34 k observações, que é onde a decomposição apontou o concept drift mais forte.
""")
code("""
# Sensibilidade dos hiperparâmetros: quantos alarmes e qual acurácia para cada configuração
rows = []
for lam in [10, 25, 50, 100, 200]:
    r = dt.run_stream(data.Z, y, dt.PageHinkley(lam=lam), strategy="adaptive", buffer=1000)
    rows.append(("Page-Hinkley", f"λ={lam}", len(r["alarms"]), 1 - r["err"].mean()))
for dlt in [0.2, 0.05, 0.01, 0.002, 0.0005]:
    r = dt.run_stream(data.Z, y, dt.ADWIN(delta=dlt), strategy="adaptive", buffer=1000)
    rows.append(("ADWIN", f"δ={dlt}", len(r["alarms"]), 1 - r["err"].mean()))
for ms in [30, 100, 300]:
    r = dt.run_stream(data.Z, y, dt.DDM(min_n=ms), strategy="adaptive", buffer=1000)
    rows.append(("DDM", f"min_n={ms}", len(r["alarms"]), 1 - r["err"].mean()))
sens = pd.DataFrame(rows, columns=["detector", "config", "alarmes", "acurácia"])
fig, axes = plt.subplots(1, 2, figsize=(15, 4), constrained_layout=True)
for ax, col, ttl in [(axes[0], "alarmes", "Número de alarmes"), (axes[1], "acurácia", "Acurácia prequential")]:
    for i, (det, g) in enumerate(sens.groupby("detector", sort=False)):
        ax.plot(range(len(g)), g[col].values, "-o", color=dp.STRAT_COLORS[det], label=det)
        for k, (cfg, v) in enumerate(zip(g.config, g[col])): ax.annotate(cfg, (k, v), textcoords="offset points", xytext=(0, 7), fontsize=7, ha="center", color=dt.C["muted"])
    ax.set_title(ttl); ax.set_xlabel("configuração (do mais sensível ao menos sensível)")
axes[1].axhline(1 - runs["Online (sem detector)"]["err"].mean(), color=dp.STRAT_COLORS["Online (sem detector)"], ls="--", lw=1, label="online sem detector"); axes[1].legend()
dt.headline(fig, "Sensibilidade dos detectores", "Compromisso clássico: mais alarmes = reação rápida, porém mais falsos positivos e refits caros.")
plt.show()
""")
md("""
**Leitura.** A relação entre número de alarmes e acurácia **não é monotônica**: os melhores resultados ficam num meio-termo (DDM `min_n=300` com 45 alarmes ≈ 0,783; ADWIN δ=0,01 com 53 alarmes ≈ 0,780), enquanto as configurações mais sensíveis (Page-Hinkley λ=10 com ~170 alarmes ≈ 0,776; DDM `min_n=30` com ~156 ≈ 0,772) refazem o modelo muito mais vezes sem ganho extra. **Todas** ficam acima do online sem detector (linha tracejada, ≈ 0,762).
""")

md("""
## 9 · Change points offline

*Binary segmentation* (custo L2) sobre as médias padronizadas das 6 variáveis em blocos de 200 observações (~4 dias). Não usa rótulos nem modelo.
O gráfico de ganhos indica quantas quebras são realmente "grandes".
""")
code("""
BS = 200
B = dt.block_means(data.Z, BS)
bk, gains = dt.binseg(B, max_bkps=10, min_size=5)
sel = [b for b, g in zip(bk, gains) if g >= 0.15 * gains[0]]
from sklearn.decomposition import PCA
pc1 = PCA(1, random_state=0).fit_transform(B)[:, 0]
err_full = np.r_[np.full(runs["Congelado"]["warm"], np.nan), runs["Congelado"]["err"].astype(float)]
nb = len(B)
err_blk = pd.Series(err_full[: nb * BS]).groupby(np.arange(nb * BS) // BS).mean().values
xs_b = (np.arange(nb) + 0.5) * BS
fig = dp.plot_changepoints(xs_b, pc1, sel, gains, size=BS, err_series=err_blk, err_label="erro do modelo congelado")
for ax in fig.axes[1:3]: ax.axvspan(0, FIRST_VIC, color=dt.C["yellow"], alpha=0.10, zorder=0)
plt.show()
md("Quebras selecionadas (linha da observação): " + ", ".join(f"`{b * BS:,}` (janela {int(np.searchsorted(edges[1:], b * BS, side='right')) + 1})" for b in sorted(sel)) + ". Faixa amarela = Victoria constante.")
""")
md("""
**O que vemos.** Os cortes caem em lugares que as análises anteriores já tinham apontado: **~5 800** (início do drift em `nswprice`/`nswdemand`, janela 4), **~18 000** (Victoria passa a variar), **26 800–27 800** (pico de preço ao redor de 27 500, visto na visão geral) e **34 600–40 600** (fim do regime de `transfer` alta). Atenção: o corte em 40 600 coincide com um salto de `date` (linha 40 607) e o de 36 800 fica perto de outro (35 903) — parte dessas quebras pode ser **descontinuidade de calendário**, não mudança de mercado. O primeiro corte concentra o maior ganho; a partir do quinto os ganhos são pequenos — o cotovelo sugere ~4 mudanças de regime relevantes.
""")

_POL = policy_section(
    "electricity",
    10,
    "A janela avaliada cobre as linhas 0–30 000 (66% do fluxo) e inclui o trecho em que as variáveis de Victoria são constantes; o ajuste usa o trecho posterior (30 000–45 312), que é a única parte do fluxo fora da campanha — por isso o Electricity tem menos janelas de ajuste que o Airlines.",
)
_TUN = tuning_section(
    "electricity",
    11,
    "**Janelas de ajuste (Electricity):** três janelas na cauda do fluxo (linhas 30 000–45 000) — uma com lotes de 1 000 linhas e duas com lotes de 500, preservando a geometria de 15 lotes (7 offline + 8 online).",
)
cells.extend(_POL)
md(
    "**Leitura das políticas.** Uma política pode reduzir o erro e ainda sair mais cara. Compare a parcela hachurada dos detectores com a do Oracle e confira no motor quantas atualizações foram contabilizadas. O α de equilíbrio indica por que a ordem das políticas pode mudar perto do preço operacional."
)
cells.extend(_TUN)
md(
    "**Leitura do ajuste.** O ajuste observa a cauda em duas escalas, com períodos que cobrem parte das mesmas linhas. A tabela de decisões mostra se as mudanças de UPF, CARA e das políticas periódicas se sustentaram também na janela da campanha, que atravessa a transição das variáveis de Victoria."
)
md("## 12 · Painel e síntese")
code("""
eff_max = tbl.pivot(index="feature", columns="window", values="effect").max(axis=0).values
psi_mean = tbl.pivot(index="feature", columns="window", values="psi").mean(axis=0).values
signals = {
    "KS máximo por variável": eff_max,
    "PSI médio": psi_mean,
    "Correlação (Frobenius)": cd,
    "MMD² (todas)": res["Todas as variáveis"]["mmd"],
    "Domain AUC (todas)": res["Todas as variáveis"]["auc"],
    "Domain AUC (só NSW)": res["Só NSW"]["auc"],
    "Prior P(UP)": rate.rate.values,
    "Perda do congelado (NSW)": dec.gap_total.values,
    "Resíduo concept drift (NSW)": dec.concept.values,
    "Rotação dos coeficientes (1−cos)": 1 - cos,
}
fig = dp.plot_dashboard(signals, xl, title="Painel de drift — Electricity")
plt.show()
""")
code("""
post = dec[dec.window >= REF_W]
tot = max(post.covariate.sum() + post.concept.sum(), 1e-9)
r = res
nsw_top = summ.loc[NSW, "ks_medio"].idxmax()
lines = [
    f"- **Artefato:** {FIRST_VIC / data.n:.0%} do fluxo tem `vicprice`/`vicdemand`/`transfer` constantes; com todas as variáveis o domain classifier satura (AUC médio {np.nanmean(r['Todas as variáveis']['auc'][REF_W:]):.2f}), só com NSW fica em {np.nanmean(r['Só NSW']['auc'][REF_W:]):.2f} (piso ≈ {r['Só NSW']['auc_fl']:.2f}).",
    f"- **Data drift:** entre as variáveis de NSW, a de maior deslocamento médio é `{nsw_top}` (KS médio {summ.loc[nsw_top, 'ks_medio']:.2f}); `vicprice`/`vicdemand`/`transfer` mostram KS médio ≥ {summ.loc[['vicprice','vicdemand','transfer']].ks_medio.min():.2f} (artefato de imputação + acoplamento dos mercados).",
    f"- **Label drift:** P(UP) varia entre {rate.rate.min():.1%} e {rate.rate.max():.1%} ao longo das janelas (referência {rate.rate.iloc[:REF_W].mean():.1%}).",
    f"- **Concept drift:** modelo congelado perde {post.gap_total.mean():.3f} AUC vs. local; {post.covariate.sum() / tot:.0%} explicado por covariate shift, {post.concept.sum() / tot:.0%} resíduo.",
    f"- **Detectores:** acurácia — congelado {1-runs['Congelado']['err'].mean():.3f}, online {1-runs['Online (sem detector)']['err'].mean():.3f}, "
    f"DDM {1-runs['DDM']['err'].mean():.3f} ({len(runs['DDM']['alarms'])} alarmes), PH {1-runs['Page-Hinkley']['err'].mean():.3f} ({len(runs['Page-Hinkley']['alarms'])}), ADWIN {1-runs['ADWIN']['err'].mean():.3f} ({len(runs['ADWIN']['alarms'])}).",
]
lines.extend(policy_summary(psumm, BE, HP, FINAL))
md("### Resumo quantitativo\\n" + "\\n".join(lines))
""")

if __name__ == "__main__":
    out = (
        sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "drift_electricity.ipynb"
    )
    build(cells, out)
    print("built", out)
