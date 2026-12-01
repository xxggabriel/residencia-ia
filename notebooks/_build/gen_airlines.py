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
# ✈️ Airlines — Detecção de Data Drift e Concept Drift

**Dataset:** Airlines (OpenML 1169) · 539 383 voos · alvo binário `Delay` (1 = voo atrasado) · 7 atributos
(`Airline`, `Flight`, `AirportFrom`, `AirportTo`, `DayOfWeek`, `Time`, `Length`).

**Pergunta central:** o que muda ao longo do fluxo — *as entradas* (data drift, $P(X)$), *o alvo* (label drift, $P(y)$)
ou *a relação entre os dois* (concept drift, $P(y\\mid X)$)? E quão rápido um detector online percebe?

| Tipo | O que muda | Como é medido aqui |
|---|---|---|
| **Data drift** | $P(X)$ | KS / TV, PSI, JS, Wasserstein por variável · MMD · *domain classifier* · correlação |
| **Label drift** | $P(y)$ | prior por janela com IC de Wilson · χ² e tamanho de efeito φ |
| **Concept drift** | $P(y\\mid X)$ | matriz de transferência entre janelas · decomposição covariate × concept · coeficientes · importâncias · DDM / Page-Hinkley / ADWIN · change points offline |

> **Como ler os gráficos.** Todo teste de drift contra uma janela de referência vem acompanhado de um **piso de ruído**:
> a mesma métrica calculada entre duas metades *aleatórias* da própria referência (onde, por construção, não há drift).
> Com centenas de milhares de linhas qualquer diferença tem p-valor ínfimo — o que importa é o **tamanho do efeito** frente ao ruído.

**Roteiro:** 1 Setup e dados → 2 Estrutura do fluxo → 3 Data drift univariado → 4 Composição e distribuições →
5 Data drift multivariado e sazonalidade → 6 Label drift → 7 Concept drift → 8 Detectores online → 9 Change points offline → 10 Políticas UPF/CARA → 11 Hiperparâmetros → 12 Painel e síntese
""")

md("## 1 · Setup e carregamento")
code(SETUP)
code("""
data = dt.load_airlines()
X, y = data.X, data.y
print(f"{data.n:,} voos · {X.shape[1]} atributos · {y.mean():.1%} atrasados\\nfonte: {data.notes['path']}")
display(X.head(8))
display(X.describe(include="all").T)
""")

md("""
## 2 · Estrutura do fluxo — o arquivo são **31 dias consecutivos**

O dataset não traz timestamp, mas a coluna `DayOfWeek` faz 31 "corridas" consecutivas (3,4,5,6,7,1,2,3,…) e dentro de cada uma `Time`
(minuto do dia) é crescente. Ou seja: o fluxo é **cronológico, dia a dia, ordenado por horário de partida**.

Isso muda o desenho da análise:

* a **janela natural é o dia** (janelas arbitrárias cortariam o dia no meio e criariam um drift artificial em `Time`);
* há **sazonalidade semanal forte** — comparar uma segunda com um sábado não é drift, é calendário;
* usaremos as **7 primeiras janelas (uma semana completa)** como referência, para que todos os dias da semana estejam representados.
""")
code("""
dow = X.DayOfWeek.to_numpy()
edges = np.r_[0, np.flatnonzero(np.diff(dow) != 0) + 1, data.n]       # uma janela por dia
K, REF_W = len(edges) - 1, 7
day_id = np.repeat(np.arange(K), np.diff(edges))
xl = [str(i + 1) for i in range(K)]
xs = dt.centers(edges)
WD = {1: "Seg", 2: "Ter", 3: "Qua", 4: "Qui", 5: "Sex", 6: "Sáb", 7: "Dom"}

daily = pd.DataFrame({
    "dia": np.arange(1, K + 1),
    "dow": [int(dow[a]) for a in edges[:-1]],
    "voos": np.diff(edges),
    "atraso": [y[a:b].mean() for a, b in zip(edges[:-1], edges[1:])],
})
daily["weekday"] = daily["dow"].map(WD)
lowest = daily.groupby("dow").voos.mean().idxmin()
md(f"* **{K} dias** · {daily.voos.min():,}–{daily.voos.max():,} voos/dia · o dia da semana com menor volume é `DayOfWeek={lowest}` "
   f"(⇒ `1 = segunda`, `6 = sábado`, `7 = domingo`: convenção adotada nos rótulos).")
display(daily.set_index("dia").T)
""")
code("""
pal = sns.color_palette("Set2", 7)
fig, axes = plt.subplots(1, 3, figsize=(17, 4.4), constrained_layout=True, gridspec_kw={"width_ratios": [1.1, 1.1, 1.3]})
ax = axes[0]
ax.bar(daily.dia, daily.voos / 1000, color=[pal[d - 1] for d in daily.dow], width=0.8)
ax.set_title("Voos por dia"); ax.set_xlabel("dia do fluxo"); ax.set_ylabel("milhares de voos")
ax = axes[1]
ax.plot(daily.dia, daily.atraso, color=dt.C["muted"], lw=1, zorder=1)
ax.scatter(daily.dia, daily.atraso, c=[pal[d - 1] for d in daily.dow], s=55, edgecolor="white", zorder=2)
ax.set_title("Taxa de atraso por dia"); ax.set_xlabel("dia do fluxo"); ax.set_ylabel("P(Delay=1)")
handles = [plt.Line2D([], [], marker="o", ls="", color=pal[d - 1], label=WD[d]) for d in range(1, 8)]
ax.legend(handles=handles, ncol=4, loc="upper left", fontsize=8)
hour = (X.Time.to_numpy() // 60).clip(0, 23).astype(int)
hm = pd.crosstab(hour, day_id, values=y, aggfunc="mean")
sns.heatmap(hm, ax=axes[2], cmap=dt.SEQ, cbar_kws={"label": "P(Delay=1)", "shrink": 0.8}, linewidths=0)
axes[2].set_title("Atraso por hora de partida × dia"); axes[2].set_xlabel("dia do fluxo"); axes[2].set_ylabel("hora do dia"); axes[2].grid(False)
axes[2].set_xticks(np.arange(K)[::5] + 0.5); axes[2].set_xticklabels(np.arange(1, K + 1)[::5], rotation=0)
dt.headline(fig, "Visão geral do fluxo", "Volume e atraso seguem o calendário semanal; a hora de partida é o principal eixo de variação intradia.")
plt.show()
""")
code("""
fig, axes = plt.subplots(1, 4, figsize=(17, 3.9), constrained_layout=True)
vc = X.Airline.value_counts()
axes[0].barh(vc.index[::-1], vc.values[::-1] / 1000, color=dt.C["blue"]); axes[0].set_title("Companhias"); axes[0].set_xlabel("milhares de voos")
vcf = X.AirportFrom.value_counts().head(12)
axes[1].barh(vcf.index[::-1], vcf.values[::-1] / 1000, color=dt.C["green"]); axes[1].set_title("Top-12 aeroportos de origem"); axes[1].set_xlabel("milhares")
axes[2].hist(X.Length, bins=60, color=dt.C["orange"], alpha=0.9); axes[2].set_title("Duração do voo (min)"); axes[2].set_xlabel("Length")
axes[3].hist(X.Time, bins=48, color=dt.C["violet"], alpha=0.9); axes[3].set_title("Horário de partida (min do dia)"); axes[3].set_xlabel("Time")
dt.headline(fig, "Distribuições marginais (fluxo inteiro)")
plt.show()
md(f"Cardinalidades: **{X.Airline.nunique()}** companhias · **{X.AirportFrom.nunique()}** aeroportos de origem · **{X.AirportTo.nunique()}** de destino · "
   f"`Flight` tem {X.Flight.nunique():,} valores distintos (identificador numérico, não ordinal).")
""")

md("""
## 3 · Data drift univariado

Cada janela (dia) é comparada à referência (primeira semana). Métricas:

* **KS** (variáveis numéricas) ou **TV — distância de variação total** (categóricas): ambas em [0, 1] e interpretáveis como *máxima diferença entre CDFs* / *fração de massa que mudou de lugar*;
* **PSI** — padrão de mercado de risco de crédito: < 0,1 estável · 0,1–0,25 moderado · > 0,25 forte;
* **JS** e **Wasserstein** (em unidades de desvio-padrão da referência) para completar a leitura.
""")
code("""
tbl = dt.univariate_drift(X, edges, REF_W, data.cat_cols)
floor = dt.noise_floor(X, edges, REF_W, data.cat_cols)
fig = dp.plot_univariate(tbl, floor, xl, effect_name="KS / TV")
plt.show()
display(floor.rename(columns={"effect": "piso KS/TV", "js": "piso JS", "psi": "piso PSI", "wd": "piso Wasserstein"}).round(4))
""")
md("""
**O que vemos.** Só `DayOfWeek` está muito acima do piso de ruído (KS≈0,9, PSI > 1): é o calendário — cada janela contém **um único** dia da semana, a referência contém os sete.
`Time`, `Length`, `Flight` e `Airline` oscilam pouco acima do piso, sobretudo nas últimas semanas; os aeroportos ficam dentro do ruído.
**Conclusão parcial:** não há deriva marginal relevante; o que parece "drift" é sazonalidade semanal.
""")
code("""
post = tbl[tbl.window >= REF_W]      # janelas fora da referência
summ = (post.groupby("feature")
        .agg(efeito_medio=("effect", "mean"), efeito_max=("effect", "max"), psi_medio=("psi", "mean"), psi_max=("psi", "max"), js_medio=("js", "mean"), wd_medio=("wd", "mean"))
        .join(floor["effect"].rename("piso"))
        .assign(razao_vs_ruido=lambda d: d.efeito_medio / d.piso,
                janelas_acima_piso=lambda d: [(post[post.feature == f].effect > d.loc[f, "piso"]).mean() for f in d.index])
        .sort_values("razao_vs_ruido", ascending=False))
display(summ.style.format("{:.3f}").background_gradient(subset=["razao_vs_ruido", "psi_max"], cmap="rocket_r"))
top = summ.index[0]
md(f"**Leitura:** `{top}` é a variável com maior efeito médio frente ao ruído ({summ.loc[top, 'razao_vs_ruido']:.1f}× o piso). "
   f"{(summ.razao_vs_ruido < 1.5).sum()} de {len(summ)} variáveis ficam praticamente dentro do ruído amostral.")
""")

md("""
## 4 · Composição e distribuições ao longo do tempo

Para variáveis categóricas, o drift se enxerga melhor na **composição** (quem ocupa que fatia do fluxo). Para as numéricas usamos *ridgelines* por semana
e **cartas de controle** (Shewhart): média diária com banda de ±3 erros-padrão da referência.
""")
code("""
top_air = X.Airline.value_counts().index[:8]
grp = X.Airline.where(X.Airline.isin(top_air), "outras")
share = pd.crosstab(day_id, grp, normalize="index")[list(top_air) + ["outras"]]
topf = X.AirportFrom.value_counts().index[:12]
sh2 = pd.crosstab(X.AirportFrom.where(X.AirportFrom.isin(topf), "outros"), day_id, normalize="columns").loc[list(topf)]
fig, axes = plt.subplots(1, 2, figsize=(16, 4.8), constrained_layout=True, gridspec_kw={"width_ratios": [1.1, 1]})
axes[0].stackplot(np.arange(1, K + 1), share.T.values, labels=share.columns, colors=sns.color_palette("tab10", 9), alpha=0.92, lw=0)
axes[0].set_xlim(1, K); axes[0].set_ylim(0, 1); axes[0].set_title("Participação das companhias por dia"); axes[0].set_xlabel("dia"); axes[0].legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14))
sns.heatmap(sh2 / sh2.iloc[:, :REF_W].mean(axis=1).values[:, None], ax=axes[1], cmap=dt.DIV, center=1, vmin=0.6, vmax=1.4, cbar_kws={"label": "participação ÷ média da 1ª semana", "shrink": 0.8}, linewidths=0)
axes[1].set_title("Aeroportos de origem: variação relativa"); axes[1].set_xlabel("dia"); axes[1].grid(False)
axes[1].set_xticks(np.arange(K)[::5] + 0.5); axes[1].set_xticklabels(np.arange(1, K + 1)[::5], rotation=0)
dt.headline(fig, "Composição do fluxo", "Ondulação semanal = sazonalidade de calendário; desvios persistentes = mudança estrutural.")
plt.show()
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), constrained_layout=True)
weeks = np.minimum(day_id // 7, 4)
wl = [f"semana {i+1}" for i in range(5)]
for ax, col in zip(axes, ["Length", "Time", "Flight"]):
    series = [X[col].to_numpy()[weeks == w] for w in range(5)]
    dt.ridgeline(ax, series, wl)
    ax.set_title(col)
dt.headline(fig, "Ridgelines por semana", "Densidades sobrepostas = sem deslocamento marginal; picos que migram = data drift.")
plt.show()
""")
code("""
fig, axes = plt.subplots(2, 2, figsize=(16, 7), constrained_layout=True, sharex=True)
ref = X.iloc[: edges[REF_W]]
for ax, col in zip(axes.ravel(), ["Length", "Time", "Flight"]):
    m = np.array([X[col].iloc[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])
    se = np.array([ref[col].std() / np.sqrt(b - a) for a, b in zip(edges[:-1], edges[1:])])
    mu = ref[col].mean()
    ax.fill_between(np.arange(1, K + 1), mu - 3 * se, mu + 3 * se, color=dt.C["grid"], label="±3 EP (referência)")
    ax.plot(np.arange(1, K + 1), m, "-o", ms=4, color=dt.C["blue"])
    out = (m < mu - 3 * se) | (m > mu + 3 * se)
    ax.scatter(np.arange(1, K + 1)[out], m[out], color=dt.C["red"], zorder=3, s=40, label="fora do controle")
    ax.axvspan(0.5, REF_W + 0.5, color=dt.C["yellow"], alpha=0.12)
    ax.set_title(f"Média diária de {col}")
axes[0, 0].legend(loc="best")
ax = axes[1, 1]
r = dt.label_rate(y, edges)
p0 = y[: edges[REF_W]].mean()
se = np.sqrt(p0 * (1 - p0) / r.n)
ax.fill_between(np.arange(1, K + 1), p0 - 3 * se, p0 + 3 * se, color=dt.C["grid"])
ax.plot(np.arange(1, K + 1), r.rate, "-o", ms=4, color=dt.C["orange"]); ax.set_title("Taxa diária de atraso")
ax.axvspan(0.5, REF_W + 0.5, color=dt.C["yellow"], alpha=0.12)
for a in axes[1]: a.set_xlabel("dia")
dt.headline(fig, "Cartas de controle diárias", "Faixa amarela = referência. Pontos vermelhos violam ±3σ — sinal de média fora do padrão da primeira semana.")
plt.show()
""")
md("""
**O que vemos.** As médias de `Time`, `Length` e `Flight` saem das bandas de controle em vários dias — mas com ~17 mil voos por dia a banda de ±3 EP é estreitíssima, então
violações pequenas são estatisticamente significativas e praticamente irrelevantes. A taxa de atraso, ao contrário, **sai da banda de forma ampla e sustentada** na segunda metade do mês.
""")

md("""
## 5 · Data drift multivariado e sazonalidade

Variáveis que parecem estáveis individualmente podem mudar *em conjunto* (por exemplo, a combinação companhia × rota × horário).
Dois detectores multivariados complementares:

* **MMD²** com kernel RBF (largura pela heurística da mediana) — teste de duas amostras sem treino;
* **Domain classifier** — um classificador tenta separar "referência" de "janela j"; **AUC = 0,5** significa indistinguível, **1,0** significa totalmente separável. Fornece também **atribuição**: quais variáveis denunciam o drift.

Como o fluxo tem calendário semanal, adicionamos a comparação **mesmo dia da semana** (dia *j* vs. dia *j − 7*), que remove a sazonalidade.
""")
code("""
dow_cols = [i for i, n in enumerate(data.z_names) if n.startswith("DayOfWeek=")]
Zn = np.delete(data.Z, dow_cols, axis=1)                       # mesma matriz, sem o calendário
mmd = dt.mmd_vs_reference(data.Z, edges, REF_W)
mmd_fl = dt.mmd_noise(data.Z, edges, REF_W)
auc = dt.domain_auc_series(data.Z, edges, REF_W)
auc_fl = dt.domain_auc_noise(data.Z, edges, REF_W)
auc_nd = dt.domain_auc_series(Zn, edges, REF_W)                 # sem DayOfWeek
auc_nd_fl = dt.domain_auc_noise(Zn, edges, REF_W)
auc7 = np.full(K, np.nan)                                       # mesmo dia da semana (j vs. j-7)
for j in range(7, K):
    auc7[j] = dt.domain_auc(data.Z[edges[j-7]:edges[j-6]], data.Z[edges[j]:edges[j+1]], 3000, seed=j)
fig = dp.plot_multivariate(xs, mmd, mmd_fl, auc, auc_fl, auc7, prev_title="Mesmo dia da semana (dia j vs. j-7)", prev_ylabel="AUC do domain classifier")
plt.show()
""")
md("""
**O que vemos.** MMD² e domain classifier acusam drift *constante* — porque o dia da semana é uma variável perfeitamente discriminante. O painel da direita remove o calendário (dia *j* vs. *j−7*):
o AUC cai para o piso de ruído (~0,5). Próximo passo: confirmar quantificando o efeito do `DayOfWeek`.
""")
code("""
fig, ax = plt.subplots(figsize=(14, 4.4), constrained_layout=True)
dayk = np.arange(1, K + 1)
ax.axhspan(0.5, max(auc_fl, auc_nd_fl), color=dt.C["grid"], label="piso de ruído")
ax.plot(dayk, auc, "-o", ms=4, color=dt.C["orange"], label="vs. 1ª semana (com DayOfWeek)")
ax.plot(dayk, auc_nd, "-o", ms=4, color=dt.C["blue"], label="vs. 1ª semana (sem DayOfWeek)")
ax.plot(dayk, auc7, "-o", ms=5, color=dt.C["green"], label="vs. mesmo dia da semana anterior (lag 7)")
ax.axvspan(0.5, REF_W + 0.5, color=dt.C["yellow"], alpha=0.10)
ax.set_ylim(0.45, 1.02); ax.set_xlabel("dia"); ax.set_ylabel("AUC do domain classifier"); ax.legend(loc="center right")
ax.set_title("Quanto do 'drift' é só calendário?")
dt.headline(fig, "Sazonalidade vs. drift real", "Laranja mistura calendário com mudança; azul remove o dia da semana das entradas; verde compara dias equivalentes.")
plt.show()
md(f"AUC médio contra a referência (dias fora dela): **{np.nanmean(auc[REF_W:]):.3f}** com `DayOfWeek` · **{np.nanmean(auc_nd[REF_W:]):.3f}** sem `DayOfWeek` · "
   f"**{np.nanmean(auc7[7:]):.3f}** controlando o dia da semana (piso de ruído ≈ {max(auc_fl, auc_nd_fl):.3f}).")
""")
md("""
**Resultado-chave.** Sem `DayOfWeek` (ou comparando dias equivalentes) as entradas são **indistinguíveis** da referência: o AUC fica no piso de ruído.
**Não há data drift real em P(X) neste fluxo** — todo o deslocamento aparente vem da sazonalidade semanal. Há um pico isolado no lag-7 perto do dia 25, que coincide com a ruptura de conceito discutida adiante.
""")
code("""
jmax = REF_W + int(np.nanargmax(auc7[REF_W:]))
imp_cal = dt.domain_importance(data.Z[:edges[REF_W]], data.Z[edges[K-1]:edges[K]], data.z_names)
imp_lag = dt.domain_importance(data.Z[edges[jmax-7]:edges[jmax-6]], data.Z[edges[jmax]:edges[jmax+1]], data.z_names)
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), constrained_layout=True)
for ax, imp, ttl, col in [(axes[0], imp_cal, "1ª semana vs. último dia", dt.C["orange"]), (axes[1], imp_lag, f"dia {jmax-6} vs. dia {jmax+1} (mesmo dia da semana)", dt.C["green"])]:
    s = imp.head(12)[::-1]
    ax.barh(s.index, s.values, color=col); ax.set_title(ttl); ax.set_xlabel("queda de AUC ao permutar a variável")
dt.headline(fig, "Atribuição: quem denuncia o drift?", "Importância por permutação do domain classifier. Variáveis no topo explicam por que as janelas são distinguíveis.")
plt.show()
""")
code("""
M = dt.mmd_matrix(data.Z, edges)
clusters, leaves, _ = dt.cluster_windows(M, 7)
fig = dp.plot_similarity(M, [str(i + 1) for i in range(K)], clusters, leaves, k=7)
plt.show()
from sklearn.metrics import adjusted_rand_score
ari = adjusted_rand_score(daily.dow.to_numpy(), clusters)
md(f"**Índice de Rand ajustado entre os 7 clusters de dias e o dia da semana: {ari:.2f}** (1 = os clusters *são* os dias da semana). "
   "Quanto maior, mais a estrutura temporal do fluxo é **recorrência sazonal** e menos é deriva monotônica.")
""")
md("""
**O que vemos.** A matriz de similaridade é periódica: dias com o mesmo dia da semana são quase idênticos (blocos claros) e o agrupamento hierárquico recupera **exatamente** os sete dias da semana.
Isso é **recorrência pura** — o regime "segunda-feira" volta a cada 7 dias. Para qualquer política de adaptação, a referência deveria ser sazonal (mesmo dia da semana), não "os últimos N dias".
""")

md("""
## 6 · Label drift — $P(y)$

A frequência de atrasos muda ao longo dos 31 dias? Como o prior varia muito com o dia da semana, olhamos também a taxa por **semana × dia da semana**,
que separa tendência de calendário.
""")
code("""
rate = dt.label_rate(y, edges)
chi = dt.label_chi2(y, edges, REF_W)
fig = dp.plot_label(rate, chi)
plt.show()
""")
md("""
**O que vemos.** Ao contrário de P(X), **P(y) deriva**: a taxa de atraso oscila com o calendário, mas a tendência sobe do primeiro para o último terço do mês — o efeito (φ) cresce nas janelas finais.
""")
code("""
daily["semana"] = (daily.dia - 1) // 7 + 1
piv = daily.pivot_table(index="semana", columns="dow", values="atraso").rename(columns=WD)
cnt = daily.pivot_table(index="semana", columns="dow", values="voos")
fig, axes = plt.subplots(1, 2, figsize=(15, 3.9), constrained_layout=True)
sns.heatmap(piv, ax=axes[0], cmap=dt.SEQ, annot=True, fmt=".2f", cbar_kws={"label": "P(Delay=1)", "shrink": 0.8}, linewidths=1.5, linecolor="white")
axes[0].set_title("Taxa de atraso: semana × dia da semana"); axes[0].grid(False)
for w in piv.index:
    axes[1].plot(piv.columns, piv.loc[w], "-o", ms=5, label=f"semana {w}")
axes[1].set_title("Perfil semanal por semana"); axes[1].legend(ncol=2, fontsize=8)
dt.headline(fig, "Tendência vs. calendário", "Se as linhas sobem de semana para semana, há label drift além do efeito do dia da semana.")
plt.show()
first, last = piv.iloc[0].mean(), piv.iloc[-2].mean()
md(f"Taxa média de atraso: semana 1 = **{first:.1%}** → semana 4 = **{last:.1%}** (variação de {last-first:+.1%} pontos).")
""")
md("""
**Leitura.** Cada linha do perfil semanal é uma semana: as semanas posteriores ficam **acima** das anteriores em quase todos os dias da semana, ou seja, a alta de atrasos **não é efeito de calendário**.
É label drift real, e é a primeira evidência de que a relação entre atributos e atraso mudou (próxima seção).
""")

md("""
## 7 · Concept drift — $P(y\\mid X)$

Mudança de prior e de entradas não implica mudança de regra. Para isolar o **concept drift** usamos quatro lentes:

1. **Matriz de transferência** — treinar na janela *i* e testar na *j*;
2. **Decomposição covariate × concept** — reponderação por razão de densidades (domain classifier) separa a perda explicada por $P(X)$ do resíduo em $P(y\\mid X)$;
3. **Coeficientes por janela** — rotação do vetor de regressão logística;
4. **Importância por permutação** do modelo congelado.
""")
code("""
T = dt.transfer_matrix(data.Z, y, edges)
fig = dp.plot_transfer(T, xl)
plt.show()
md(f"AUC local médio (diagonal): **{np.nanmean(np.diag(T)):.3f}** · AUC fora da diagonal: **{np.nanmean(T[~np.eye(K, dtype=bool)]):.3f}**.")
""")
md("""
**O que vemos.** A perda cai **de imediato** do lag 0 para o lag 1 (~0,05 AUC) e depois entra em platô, em vez de crescer com a distância. Isso indica que boa parte da queda vem de **idiossincrasias diárias**
(clima, cascatas de atrasos — dentro do mesmo dia o modelo vê exemplos "vizinhos"), e não apenas de deriva gradual. As faixas escuras recorrentes são os dias de menor volume (sábados), mais difíceis de prever.
""")
code("""
dec = dt.drift_decomposition(data.Z, y, edges, REF_W)
fig = dp.plot_decomposition(dec, xl)
plt.show()
post = dec[dec.window >= REF_W]
md(f"Fora da referência, o modelo congelado perde em média **{post.gap_total.mean():.3f} AUC** para o modelo local; "
   f"**{post.covariate.sum() / max(post.covariate.sum() + post.concept.sum(), 1e-9):.0%}** dessa perda é explicada por covariate shift e "
   f"**{post.concept.sum() / max(post.covariate.sum() + post.concept.sum(), 1e-9):.0%}** é resíduo (concept drift).")
""")
md("""
**O que vemos.** A reponderação por razão de densidades **não melhora** o modelo congelado (linha roxa abaixo da cinza) — coerente com a ausência de covariate shift real (seção 5): os pesos só
tentam compensar o dia da semana. Todo o ganho potencial do modelo local é, portanto, **resíduo = concept drift**, concentrado nos dias 25–27 (maior pico: 0,13 AUC). *Limitação:* a reponderação reduz o tamanho efetivo da amostra, então o "resíduo" também absorve ruído de estimação.
""")
code("""
coefs = dt.window_coefficients(data.Z, y, edges)
cos = dt.cosine_to_first(coefs)
fig = dp.plot_coefficients(coefs, data.z_names, cos, xl, top=18)
plt.show()
""")
md("""
**O que vemos.** `Airline=WN` (Southwest) e `Time` têm coeficientes sempre positivos e estáveis — a regra básica "mais tarde no dia ⇒ mais atraso" persiste. No **dia 27** os coeficientes dos aeroportos de Nova York
(`EWR`, `LGA`, `JFK`, origem e destino) **invertem de sinal** e o cosseno com a janela inicial desaba para ~0,2: uma ruptura local de conceito (compatível com um evento operacional/meteorológico regional; o dataset não traz a causa).
""")
code("""
imp = dt.importance_by_window(data.Z, y, edges, data.z_names, REF_W)
fig = dp.plot_importance(imp, xl, top=14)
plt.show()
""")
md("""
**Leitura.** A importância se concentra em `Time`, `Flight` e poucas companhias/aeroportos; mudanças pontuais de importância coincidem com os dias de ruptura vistos acima.
""")
code("""
# Concept drift por segmento: P(Delay | companhia) por semana
wk = np.minimum(day_id // 7, 4)
topA = X.Airline.value_counts().index[:12]
seg = pd.crosstab(X.Airline[X.Airline.isin(topA)], wk[X.Airline.isin(topA)], values=y[X.Airline.isin(topA)], aggfunc="mean")
seg.columns = [f"sem {c+1}" for c in seg.columns]
fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1]})
sns.heatmap(seg.loc[seg.mean(axis=1).sort_values().index], ax=axes[0], cmap=dt.SEQ, annot=True, fmt=".2f", cbar_kws={"label": "P(Delay=1)", "shrink": 0.8}, linewidths=1, linecolor="white")
axes[0].set_title("P(atraso | companhia) por semana"); axes[0].grid(False)
d = seg.sub(seg.iloc[:, 0], axis=0)
sns.heatmap(d.loc[seg.mean(axis=1).sort_values().index], ax=axes[1], cmap=dt.DIV, center=0, annot=True, fmt="+.2f", cbar_kws={"label": "Δ vs. semana 1", "shrink": 0.8}, linewidths=1, linecolor="white")
axes[1].set_title("Variação em relação à semana 1"); axes[1].grid(False)
dt.headline(fig, "Concept drift por segmento", "Companhias que se afastam do padrão global indicam mudança local na relação entre atributos e atraso.")
plt.show()
""")
md("""
**Leitura.** Todas as companhias pioram da semana 1 para a 4, mas em intensidades muito diferentes: segmentos com Δ muito acima da média global são candidatos a **modelos locais** ou a monitoramento dedicado.
""")

md("""
## 8 · Detectores online em laço fechado

Simulamos o uso real: um classificador logístico online (*test-then-train*, blocos de 100 voos) alimenta detectores de concept drift com seu fluxo de erros;
**quando há alarme o modelo é refeito na janela recente**.

* **DDM** — monitora taxa de erro e desvio-padrão; alarma quando $p+s$ excede o mínimo histórico em 3σ;
* **Page-Hinkley** — soma acumulada dos desvios do erro em relação à média;
* **ADWIN** — janela adaptativa que corta quando duas sub-janelas têm médias estatisticamente diferentes.

Comparamos com **congelado** (nunca atualiza) e **online sem detector**. Esse dataset não tem pontos de mudança anotados: avaliamos pelo ganho de acurácia e pelo comportamento dos alarmes.
""")
code("""
runs = {
    "Congelado": dt.run_stream(data.Z, y, strategy="frozen"),
    "Online (sem detector)": dt.run_stream(data.Z, y, strategy="online"),
    "DDM": dt.run_stream(data.Z, y, dt.DDM(), strategy="adaptive"),
    "Page-Hinkley": dt.run_stream(data.Z, y, dt.PageHinkley(), strategy="adaptive"),
    "ADWIN": dt.run_stream(data.Z, y, dt.ADWIN(), strategy="adaptive"),
}
fig = dp.plot_detectors(runs, y, data.n, roll=5000)
plt.show()
res = pd.DataFrame({k: {"acurácia": 1 - r["err"].mean(), "alarmes": len(r["alarms"]),
                       "acurácia 2ª metade": 1 - r["err"][len(r["err"])//2:].mean()} for k, r in runs.items()}).T
display(res.style.format({"acurácia": "{:.4f}", "alarmes": "{:.0f}", "acurácia 2ª metade": "{:.4f}"}).background_gradient(subset=["acurácia"], cmap="Greens"))
""")
md("""
**O que vemos.** (i) O modelo **congelado** perde ~12 pontos de acurácia frente aos demais; (ii) o ciclo "dente de serra" é o **relógio intradia** (`Time` crescente dentro do dia): início do dia é fácil, fim da noite é difícil;
(iii) **DDM** dispara poucas vezes e **Page-Hinkley/ADWIN** disparam ~uma vez a cada 10 mil voos — acompanhando o ciclo diário em vez de mudanças de regime;
(iv) nenhum detector supera o aprendiz online puro, e refits em janelas curtas (1 500 voos) às vezes **pioram** o modelo (quedas verdes perto de 370 mil e 520 mil, quando o buffer só contém voos noturnos).
**Lição prática:** em fluxo sazonal, o detector precisa ser *sazonal* (comparar com o mesmo horário/dia) ou o buffer de refit deve cobrir um ciclo completo.
""")

md("""
## 9 · Change points offline

Sem olhar rótulos nem modelo, procuramos **quebras de regime** nas médias padronizadas de todas as variáveis por bloco de 2 000 voos
(*binary segmentation* com custo L2). O gráfico de ganhos serve para escolher o número de quebras (cotovelo).
""")
code("""
# O fluxo tem um ciclo intradia forte; para que o change point não "descubra" o relógio,
# removemos o perfil sazonal (dia da semana x hora) do atraso e segmentamos o RESÍDUO.
BS = 2000
hour = (X.Time.to_numpy() // 60).clip(0, 23).astype(int)
seas = pd.Series(y).groupby([dow, hour]).transform("mean").to_numpy()
resid = y - seas
nb = data.n // BS
r_blk = resid[: nb * BS].reshape(nb, BS).mean(1)
raw_blk = y[: nb * BS].reshape(nb, BS).mean(1)
bk, gains = dt.binseg(r_blk, max_bkps=8, min_size=5)
sel = [b for b, g in zip(bk, gains) if g >= 0.25 * gains[0]]
xs_b = (np.arange(nb) + 0.5) * BS
fig = dp.plot_changepoints(xs_b, r_blk, sel, gains, size=BS, ylabel="atraso − perfil (dia x hora)", err_series=raw_blk,
                          err_label="taxa de atraso bruta", panel_title="Resíduo do atraso após remover sazonalidade (média por bloco de 2 000 voos)",
                          subtitle="Binary segmentation sobre o resíduo do atraso: um level shift aqui não é calendário nem relógio intradia.")
plt.show()
day_of = lambda s: int(np.searchsorted(edges[1:], s * BS, side="right") + 1)
md("Quebras no nível de atraso *após remover a sazonalidade* (bloco -> dia do fluxo): " + (", ".join(f"`{b}` -> dia {day_of(b)}" for b in sorted(sel)) or "nenhuma acima do limiar") + ".")
""")

md("""
**O que vemos.** Removida a sazonalidade, o resíduo de atraso fica **abaixo** do perfil esperado até ~metade do mês e passa a ficar **acima** dele depois — um único *level shift* claro por volta do **dia 12**
(o ganho do primeiro corte é ~10× o dos demais). É a mesma tendência de label drift da seção 6, agora separada do calendário: a partir do dia 12 os voos atrasam mais do que o perfil dia×hora prevê.
""")

_POL = policy_section(
    "airlines",
    10,
    "O Airlines é avaliado nos **primeiros 45 000 voos** (≈ 2,6 dos 31 dias do arquivo, 8,3% do fluxo): a janela cobre só três dias da semana e começa antes da alta de atrasos. Por isso o ajuste usa janelas de outras partes do mês e a validação final volta a essa janela.",
)
_TUN = tuning_section(
    "airlines",
    11,
    "**Janelas de ajuste (Airlines):** quatro trechos de 45 000 voos espalhados pelo mês, depois da linha 45 000 — cobrem outros dias da semana e a fase de atrasos mais altos.",
)
cells.extend(_POL)
md(
    "**Leitura das políticas.** A matriz e a linha do tempo mostram se UPF e as variantes CARA mantêm o mesmo modelo do Frozen. A janela cobre o início do mês. O α de equilíbrio mede quanto o ganho possível nesse trecho paga por um refit, enquanto a comparação com o motor mostra quanto a simplificação altera as promoções."
)
cells.extend(_TUN)
md(
    "**Leitura do ajuste.** As quatro janelas de ajuste cobrem outros trechos do mês. A tabela de decisões mostra quais ganhos também apareceram nos primeiros 45 mil voos. O painel final mede o efeito conjunto das mudanças aprovadas, inclusive sobre políticas que usam o mesmo XGBoost."
)
md("## 12 · Painel e síntese")
code("""
corr_v, _, _ = dt.corr_drift(X[["Flight", "Time", "Length"]], edges, REF_W)
eff_max = tbl.pivot(index="feature", columns="window", values="effect").max(axis=0).values
psi_mean = tbl.pivot(index="feature", columns="window", values="psi").mean(axis=0).values
signals = {
    "Efeito máximo por variável (KS/TV)": eff_max,
    "PSI médio": psi_mean,
    "MMD² vs. referência": mmd,
    "Domain AUC vs. referência": auc,
    "Domain AUC lag-7 (sem calendário)": np.nan_to_num(auc7, nan=np.nanmin(auc7)),
    "Prior P(y)": rate.rate.values,
    "Perda do modelo congelado (AUC)": dec.gap_total.values,
    "Resíduo de concept drift": dec.concept.values,
    "Rotação dos coeficientes (1−cos)": 1 - cos,
}
fig = dp.plot_dashboard(signals, xl, title="Painel de drift — Airlines")
plt.show()
""")
code("""
post = dec[dec.window >= REF_W]
share_cov = post.covariate.sum() / max(post.covariate.sum() + post.concept.sum(), 1e-9)
lines = [
    f"- **Estrutura:** fluxo de {K} dias consecutivos; sazonalidade semanal domina a comparação com a referência (índice de Rand dias×dia-da-semana = {ari:.2f}).",
    f"- **Data drift:** variável mais deslocada = `{top}`; AUC do domain classifier {np.nanmean(auc[REF_W:]):.2f} contra a referência (com `DayOfWeek`), {np.nanmean(auc_nd[REF_W:]):.2f} sem ele e {np.nanmean(auc7[7:]):.2f} ao comparar o mesmo dia da semana (ruído ≈ {auc_fl:.2f}).",
    f"- **Label drift:** P(atraso) vai de {first:.1%} (semana 1) a {last:.1%} (semana 4).",
    f"- **Concept drift:** o modelo congelado perde {post.gap_total.mean():.3f} AUC vs. o modelo local; {share_cov:.0%} da perda é explicada por mudança de P(X) e {1-share_cov:.0%} é resíduo em P(y|X).",
    f"- **Detectores:** acurácia final — congelado {1-runs['Congelado']['err'].mean():.3f}, online {1-runs['Online (sem detector)']['err'].mean():.3f}, "
    f"DDM {1-runs['DDM']['err'].mean():.3f} ({len(runs['DDM']['alarms'])} alarmes), PH {1-runs['Page-Hinkley']['err'].mean():.3f} ({len(runs['Page-Hinkley']['alarms'])}), ADWIN {1-runs['ADWIN']['err'].mean():.3f} ({len(runs['ADWIN']['alarms'])}).",
]
lines.extend(policy_summary(psumm, BE, HP, FINAL))
md("### Resumo quantitativo\\n" + "\\n".join(lines))
""")

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "drift_airlines.ipynb"
    build(cells, out)
    print("built", out)
