"""Células compartilhadas: políticas de retreinamento (UPF/CARA) e ajuste de hiperparâmetros das campanhas."""

POLICY_TABLE = r"""
| Família | Política (`policies` no YAML) | Gatilho | Ação |
|---|---|---|---|
| **UPF** | `upf` | Previsão probabilística do erro futuro (quantil δ de Monte Carlo): retreina se o quantil do custo "retreinar" for menor que o de "manter" | refit no lote |
| **CARA** | `cara` (CARA-T) | *staleness* do modelo ≥ τ | refit no lote |
| | `cara_cumulative` (CARA-CT) | *staleness* acumulada ≥ τ_cum | refit no lote |
| | `cara_periodic` (CARA-P) | período fixo (calibrado offline ou configurado) | refit no lote |
| **Detector** | `adwin_refit`, `ddm_refit` | alarme do detector | refit com histórico |
| | `adwin_finetune`, `ddm_finetune` | alarme do detector | fine-tune com a janela recente |
| **Periódica** | `periodic_refit_recent` / `_history` | a cada `period` lotes | refit na janela recente / no histórico |
| | `periodic_finetune_recent` / `_history` | a cada `period` lotes | fine-tune na janela recente / no histórico |
| **Referência** | `frozen` | nunca | — (modelo inicial) |
| | `oracle` | agenda ótima retrospectiva (conhece o futuro) | limite inferior — não implantável |
| — | `online` | cada rótulo liberado | só modelos River; **não se aplica ao XGBoost** |
"""

HP_TABLE_CODE = r"""
rows = [
    ("preço operacional α", "cost.operational_alpha", HP["alpha"]),
    ("período das políticas periódicas", "policy_settings.period", HP["period"]),
    ("janela recente (lotes)", "policy_settings.window_batches", HP["window_batches"]),
    ("histórico máximo (lotes)", "references.history_batches", HP["history_batches"]),
    ("ADWIN δ", "detectors.adwin.delta", HP["adwin_delta"]),
    ("DDM limiar de drift (σ)", "detectors.ddm.drift_threshold", HP["ddm_drift"]),
    ("DDM aquecimento (eventos)", "detectors.ddm.warm_start", HP["ddm_min_n"]),
    ("UPF δ (quantil)", "references.upf.delta", HP["upf_delta"]),
    ("UPF amostras Monte Carlo", "references.upf.samples", HP["upf_samples"]),
    ("UPF horizonte (lotes)", "references.upf.forecast_batches", HP["upf_forecast"]),
    ("CARA-T τ", "references.cara.tau", HP["cara_tau"]),
    ("CARA-CT τ_cum", "references.cara_cumulative.tau_cum", HP["cara_tau_cum"]),
    ("CARA-P período", "references.cara_periodic.period", HP["cara_period"]),
    ("XGBoost eta", "models[xgboost].params.eta", HP["eta"]),
    ("XGBoost max_depth", "models[xgboost].params.max_depth", HP["max_depth"]),
    ("XGBoost rodadas (fit)", "models[xgboost].fit_rounds", HP["fit_rounds"]),
    ("XGBoost rodadas (fine-tune)", "models[xgboost].continuation_rounds", HP["continuation_rounds"]),
]
display(pd.DataFrame(rows, columns=["hiperparâmetro", "chave no YAML", "valor atual"]).assign(**{"valor atual": lambda d: d["valor atual"].map(lambda v: "calibrado offline" if v is None else v)}).set_index("hiperparâmetro"))
"""


SUMMARY_CODE = r"""
GROUPS = {
    "periódicas (período, janela)": (
        ["period", "window_batches"],
        ["periodic_refit_recent", "periodic_refit_history",
         "periodic_finetune_recent", "periodic_finetune_history"],
    ),
    "fine-tune (rodadas)": (
        ["continuation_rounds"],
        ["periodic_finetune_recent", "periodic_finetune_history", "adwin_finetune", "ddm_finetune"],
    ),
    "ADWIN": (["adwin_delta"], ["adwin_refit", "adwin_finetune"]),
    "DDM": (["ddm_drift"], ["ddm_refit", "ddm_finetune"]),
    "UPF": (["upf_delta", "upf_samples", "upf_forecast"], ["upf"]),
    "CARA-T": (["cara_tau"], ["cara"]),
    "CARA-CT": (["cara_tau_cum"], ["cara_cumulative"]),
    "CARA-P": (["cara_period"], ["cara_periodic"]),
}
GATE_POLICIES = list(dict.fromkeys(policy for _, arms in GROUPS.values() for policy in arms))

def group_regrets(studies, hp):
    grid = pol.policy_grid(studies, hp["alpha"], hp, GATE_POLICIES)
    means = grid.groupby("policy").regret.mean()
    return pd.Series({g: means.loc[arms].mean() for g, (_, arms) in GROUPS.items()})

def group_regressions(current, candidate):
    changes = []
    for group, old in current.items():
        new = candidate[group]
        if new <= old + 1e-9:
            continue
        pct = f" ({(new - old) / abs(old):+.0%})" if old else ""
        changes.append(f"{group} {old:.3f} → {new:.3f}{pct}")
    return ", ".join(changes)

def gate_policy_groups(studies, current, tuned):
    baseline = group_regrets(studies, current)
    final = dict(current)
    rows = []
    for group, (keys, _) in GROUPS.items():
        change = {k: tuned[k] for k in keys if tuned[k] != current[k]}
        if not change:
            rows.append({"grupo": group, "mudança candidata": "—", "regret atual": np.nan,
                         "regret candidato": np.nan, "decisão": "sem mudança", "bloqueio": ""})
            continue
        proposed = {**final, **change}
        candidate = group_regrets(studies, proposed)
        blocks = group_regressions(baseline, candidate)
        if not blocks:
            final = proposed
        rows.append({"grupo": group, "mudança candidata": ", ".join(
                         f"{k}: {show_v(k, current[k])} → {show_v(k, v)}" for k, v in change.items()),
                     "regret atual": baseline[group], "regret candidato": candidate[group],
                     "decisão": "manter atual" if blocks else "adotar", "bloqueio": blocks})
    return final, baseline, rows

def policy_summary(summary, break_even, current, final):
    deployable = summary[summary["policy"] != "oracle"]
    winners = deployable.loc[np.isclose(deployable.total, deployable.total.min())]
    names = ", ".join(winners.label)
    regret = winners.regret.iloc[0]
    changes = [
        f"`{key}`={show_v(key, value)}"
        for key, value in final.items() if value != current[key]
    ]
    return [
        f"- **Políticas atuais (α={current['alpha']:g}):** menor custo de {winners.total.iloc[0]:.3f} "
        f"com {names} (regret {regret:+.3f}); α de equilíbrio do Oracle na grade: {np.mean(break_even):.2f}.",
        "- **Configuração que passou pelo segundo estágio:** "
        + (", ".join(changes) if changes else "todos os valores atuais") + ".",
    ]

def gate_summary(results):
    lines = []
    for group, row in results.iterrows():
        if row["decisão"] == "sem mudança":
            continue
        current, candidate = row["regret atual"], row["regret candidato"]
        change = (candidate - current) / abs(current) if current else np.nan
        pct = f" ({change:+.0%})" if np.isfinite(change) else ""
        metric = "erro" if group.startswith("XGBoost") else "regret"
        lines.append(
            f"- **{group} · {row['decisão']}:** {row['mudança candidata']}. "
            f"{metric.capitalize()} de {current:.3f} para {candidate:.3f}{pct} na campanha."
            + (f" Bloqueio da combinação: {row['bloqueio']}." if row["bloqueio"] else "")
        )
    return lines or ["- O primeiro estágio manteve os valores atuais dos grupos avaliados."]
"""


def policy_section(key: str, num: int, arrays_note: str, events_code: str = "None"):
    """Seção de políticas para Airlines/Electricity. `num` é o número da seção no notebook."""
    cells = []
    md = lambda t: cells.append(("md", t))  # noqa: E731
    code = lambda t: cells.append(("code", t))  # noqa: E731
    md(f"""
## {num} · Políticas de retreinamento: UPF, CARA e variantes

Até aqui medimos **o que** muda no fluxo. Esta seção responde **o que fazer a respeito**, com as políticas das campanhas de benchmark
(`configs/campaigns/prequential/`) — reutilizando as regras do projeto (`continual_bench.retraining.rules`) para UPF, CARA-T/CT/P e Oracle.
{POLICY_TABLE}
**Custo.** `C_α = α·R + Σ erro_t`: soma do erro por lote online mais α por retreino completo (R). O parâmetro α é o preço de um retreino medido em
"lotes 100% errados". Promoções por fine-tune têm contabilidade própria no motor; aqui as mostramos com peso `continuation_rounds / fit_rounds`
(`total`) para compará-las com os refits. **Regret** = custo da política − custo do Oracle (0 = ótimo).

**Simplificações** frente ao motor `continual-bench prequential run` (validado à parte no fim da seção): o modelo inicial é o treinado no último lote offline; a promoção decidida após o lote *j* vale a partir do lote *j+1*; o motor também conta promoções que não chegam a servir nenhum lote.
{arrays_note}
""")
    code(f"""
import os
import drift_policies as pol

KEY = "{key}"
FAST = bool(os.environ.get("DRIFT_FAST"))                 # DRIFT_FAST=1: 1 seed e grades menores (depuração)
CFG = pol.load_campaign(KEY)
HP = pol.default_hparams(CFG)
X_c, y_c, N_CLASS = pol.campaign_arrays(KEY, data)
SPEC = pol.evaluation_specs(KEY, CFG)[0]
end_row = SPEC["start"] + SPEC["count"] * SPEC["size"]
geo = pd.Series({{
    "campanha": CFG["name"],
    "linhas do fluxo": f"{{len(y_c):,}}",
    "tamanho do lote": SPEC["size"],
    "lotes (offline + online)": f"{{SPEC['count']}} ({{SPEC['offline']}} + {{SPEC['count'] - SPEC['offline']}})",
    "janela avaliada (linhas)": f"{{SPEC['start']:,}}–{{end_row:,}}",
    "fração do fluxo coberta": f"{{end_row / len(y_c):.1%}}",
    "preço operacional α": HP["alpha"],
    "seeds da campanha": CFG["seeds"],
    "políticas na campanha": len(CFG["policies"]),
}}, name="valor").to_frame()
display(geo)
{HP_TABLE_CODE}
""")
    code("""
SEEDS = [42] if FAST else CFG["seeds"]
EV = pol.build_studies(X_c, y_c, N_CLASS, [SPEC], SEEDS, HP)           # janela da campanha, uma matriz por seed
RES0 = pol.run_all(EV[0], HP["alpha"], HP)                              # 14 políticas na seed 42
paths = {p: RES0[p].deployed for p in ["upf", "cara", "cara_cumulative", "cara_periodic", "oracle"]}
fig = dp.plot_error_matrix(EV[0].matrix.err, EV[0].offline, paths, pol.LABELS,
                           title="Matriz de erro dos candidatos e o caminho de cada política (seed 42)")
plt.show()
""")
    code("""
grid = pol.policy_grid(EV, HP["alpha"], HP)
psumm = pol.summarize_grid(grid)
fig = dp.plot_policy_costs(psumm, HP["alpha"], title=f"Custo das 14 políticas — {CFG['name']} (α = {HP['alpha']:g})")
plt.show()
show = psumm.set_index("label")[["family", "promotions", "refits", "err_cost", "rt_cost", "total", "regret"]]
display(show.sort_values("total").style.format({"promotions": "{:.1f}", "refits": "{:.1f}", "err_cost": "{:.3f}", "rt_cost": "{:.3f}", "total": "{:.3f}", "regret": "{:+.3f}"}).background_gradient(subset=["regret"], cmap="rocket_r"))
refits = show.loc[["UPF", "CARA-T", "CARA-CT", "CARA-P", "Oracle (retrospectivo)"], "refits"]
md("Na janela da campanha, a média de refits por seed foi "
   + ", ".join(f"**{name} {quantity:.1f}**" for name, quantity in refits.items()) + ".")
""")
    code(f"""
fig = dp.plot_policy_timeline(RES0, EV[0].offline, EV[0].n_batches, events={events_code}, labels=pol.LABELS,
                              title="Quando cada política retreina (seed 42)")
plt.show()
""")
    code("""
ALPHAS = [0.1, 0.3, 0.7] if FAST else [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
curves = pol.alpha_curves(EV, HP, ALPHAS)
fig = dp.plot_alpha_curves(curves, labels=pol.LABELS, title=f"Custo e regret × preço do retreino — {CFG['name']}")
plt.show()
BE = [pol.break_even_alpha(st) for st in EV]
oracle_refits = grid.loc[grid.policy == "oracle", "refits"]
md(f"**α de equilíbrio do Oracle** (primeiro preço da grade sem refit): {np.mean(BE):.2f} "
   f"(por seed: {', '.join(f'{b:.2f}' for b in BE)}). A α={HP['alpha']:g}, "
   f"o Oracle faz {oracle_refits.mean():.1f} refits por seed, em média. O fine-tune usa outro peso de custo.")
""")
    code("""
# Comparação com a configuração atual no motor real (3 seeds)
eng = pd.read_csv(pathlib.Path(pol.REPO) / "notebooks" / "engine_validation.csv")
eng = eng[eng.dataset == KEY]
if len(eng):
    e = eng.groupby("policy").agg(acuracia_motor=("accuracy", "mean"), refits_motor=("full_fits", "mean"), finetunes_motor=("fine_tunes", "mean"))
    s = psumm.set_index("policy")
    s["acuracia_sim"] = 1 - grid.assign(a=grid["err_cost"] / (SPEC["count"] - SPEC["offline"])).groupby("policy")["a"].mean()
    cmp_ = e.join(s[["refits", "acuracia_sim"]].rename(columns={"refits": "refits_sim"}), how="inner")
    cmp_["promocoes_motor"] = cmp_.refits_motor + cmp_.finetunes_motor
    cmp_ = cmp_.assign(promocoes_sim=s.loc[cmp_.index, "promotions"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.45 * len(cmp_) + 2.6), constrained_layout=True)
    yy = np.arange(len(cmp_))[::-1]
    names = [pol.LABELS[i] for i in cmp_.index]
    axes[0].barh(yy + 0.19, cmp_.acuracia_motor, height=0.36, color=dt.C["blue"], label="motor real")
    axes[0].barh(yy - 0.19, cmp_.acuracia_sim, height=0.36, color=dt.C["orange"], label="simulação")
    axes[0].set_xlim(max(0.5, min(cmp_.acuracia_motor.min(), cmp_.acuracia_sim.min()) - 0.05), None)
    axes[0].set_yticks(yy); axes[0].set_yticklabels(names); axes[0].set_xlabel("acurácia"); axes[0].legend(loc="lower right"); axes[0].set_title("Acurácia na janela da campanha")
    axes[1].barh(yy + 0.19, cmp_.promocoes_motor, height=0.36, color=dt.C["blue"])
    axes[1].barh(yy - 0.19, cmp_.promocoes_sim, height=0.36, color=dt.C["orange"])
    axes[1].set_yticks(yy); axes[1].set_yticklabels([]); axes[1].set_xlabel("promoções (refits + fine-tunes)"); axes[1].set_title("Quantas vezes cada política atualiza o modelo")
    dt.headline(fig, "Motor real × simulação dos notebooks", "Mesma janela, mesmas políticas: a simulação reproduz a contagem de promoções e a ordem das políticas?",
                caption="azul = resultado do motor `continual-bench prequential run` (3 seeds); laranja = simulação deste notebook. Diferenças de nível vêm das simplificações (modelo inicial, relógio next-batch, métricas no sufixo de teste); compare quais políticas atualizam, quantas vezes e em que ordem ficam por acurácia.")
    plt.show()
    from scipy.stats import spearmanr
    rho = spearmanr(cmp_.acuracia_motor, cmp_.acuracia_sim).statistic
    md(f"Correlação de postos (Spearman) entre a acurácia do motor e da simulação nas {len(cmp_)} políticas comparáveis: **{rho:.2f}**.")
""")
    return cells


def tuning_section(key: str, num: int, grids_note: str = ""):
    cells = []
    md = lambda t: cells.append(("md", t))  # noqa: E731
    code = lambda t: cells.append(("code", t))  # noqa: E731
    md(f"""
## {num} · Hiperparâmetros das campanhas

Objetivo: escolher valores **mais adequados** que os hoje configurados em `{key}`-campanha, sem enviesar a avaliação.

**Protocolo.**
1. **Janelas de ajuste disjuntas** da janela avaliada pela campanha — nenhum hiperparâmetro é escolhido olhando os lotes que serão reportados;
2. **Métrica = regret** frente ao Oracle (custo − custo do Oracle), médio entre janelas e seeds; mesmos lotes para todos os valores (comparação pareada);
3. **Regra de 1 erro-padrão**: entre os valores até 1 EP do melhor, fica o mais próximo do atual — evita trocar um valor por diferenças dentro do ruído;
4. Um hiperparâmetro varia por vez, com os demais nos valores atuais; depois os grupos são incorporados em sequência na janela da campanha enquanto o regret dos grupos avaliados não piora.
{grids_note}
""")
    code("""
def show_v(k, v):
    if v is None:
        return "todos os lotes restantes" if k == "upf_forecast" else "calibrado offline"
    return v
TSPECS = pol.tuning_specs(KEY, CFG, len(y_c))
TSEEDS = [42] if FAST else [42, 43]
TU = pol.build_studies(X_c, y_c, N_CLASS, TSPECS, TSEEDS, HP)
tw = pd.DataFrame([{"janela": s["name"], "início": f"{s['start']:,}", "lote": s["size"], "lotes": s["count"], "offline": s["offline"]} for s in TSPECS])
display(tw.set_index("janela"))
md(f"**{len(TU)} matrizes de desempenho** ({len(TSPECS)} janelas × {len(TSEEDS)} seeds), todas **fora** de {SPEC['start']:,}–{end_row:,} (janela da campanha).")
""")
    code("""
# 1) Hiperparâmetros do modelo (XGBoost): erro do próximo lote ao retreinar a cada lote, nas janelas de ajuste
GRID_M = [dict(eta=e, max_depth=d, rounds=r) for e in ([0.3] if FAST else [0.1, 0.3]) for d in ([6] if FAST else [3, 6, 9]) for r in ([100] if FAST else [50, 100, 200])]
frames = []
for sp in TSPECS:
    batches = pol.make_batches(X_c, y_c, sp["size"], sp["count"], sp["start"], 42)
    frames.append(pol.model_sweep(batches, sp["offline"], GRID_M, N_CLASS).assign(janela=sp["name"]))
MS = pd.concat(frames)
msg = MS.groupby(["eta", "max_depth", "rounds"]).error.agg(["mean", "std", "count"]).reset_index()
msg["se"] = msg["std"].fillna(0) / np.sqrt(msg["count"])
cur = msg[(msg.eta == HP["eta"]) & (msg.max_depth == HP["max_depth"]) & (msg.rounds == HP["fit_rounds"])]
best_m = msg.loc[msg["mean"].idxmin()]
elig = msg[msg["mean"] <= best_m["mean"] + best_m["se"]]
cost_proxy = elig.assign(c=elig.max_depth * elig.rounds)  # prefere o modelo mais simples dentro do ruído
TUNED_M = cost_proxy.sort_values("c").iloc[0] if len(elig) > 1 else best_m
fig, ax = plt.subplots(figsize=(12, 4.6), constrained_layout=True)
piv = msg.assign(cfg=lambda d: "eta " + d.eta.astype(str) + " · prof. " + d.max_depth.astype(str)).pivot(index="cfg", columns="rounds", values="mean")
sns.heatmap(piv, ax=ax, cmap=dt.SEQ, annot=True, fmt=".3f", cbar_kws={"label": "erro médio no lote seguinte", "shrink": 0.8}, linewidths=1, linecolor="white")
ax.set_xlabel("rodadas de boosting"); ax.set_ylabel(""); ax.grid(False); ax.set_title("Erro por configuração do XGBoost (menor = melhor)")
dt.headline(fig, "Hiperparâmetros do modelo base (XGBoost)", "Retreino a cada lote; erro no lote seguinte, médio nas janelas de ajuste.",
            caption="cada célula é uma combinação de taxa de aprendizado (eta), profundidade e número de rodadas. Cores mais claras = menor erro. A escolha usa a regra de 1 erro-padrão e, dentro do ruído, prefere o modelo mais simples (menos profundidade × rodadas).")
plt.show()
md(f"Atual (eta {HP['eta']}, prof. {HP['max_depth']}, {HP['fit_rounds']} rodadas): erro **{float(cur['mean'].iloc[0]):.4f}** · melhor: eta {best_m.eta}, prof. {int(best_m.max_depth)}, {int(best_m.rounds)} rodadas ({best_m['mean']:.4f}) · "
   f"**candidato (1 EP, mais simples): eta {TUNED_M.eta}, prof. {int(TUNED_M.max_depth)}, {int(TUNED_M.rounds)} rodadas** ({TUNED_M['mean']:.4f}).")
""")
    code("""
# 2) Hiperparâmetros das políticas (a janela de ajuste usa o modelo base atual; o modelo é validado depois)
fa = (lambda v: v[::2]) if FAST else (lambda v: v)
GRIDS = {
    "period": ("periodic_refit_recent", fa([1, 2, 3, 4, 6]), "período (lotes) · periódica refit recente"),
    "window_batches": ("periodic_refit_recent", fa([1, 2, 3]), "janela recente (lotes)"),
    "continuation_rounds": ("periodic_finetune_recent", fa([5, 10, 20, 40]), "rodadas de fine-tune"),
    "adwin_delta": ("adwin_refit", fa([0.2, 0.05, 0.01, 0.002, 0.0005]), "ADWIN δ (maior = mais sensível)"),
    "ddm_drift": ("ddm_refit", fa([2.0, 3.0, 4.0, 5.0, 6.0]), "DDM limiar de drift (σ)"),
    "upf_delta": ("upf", fa([0.5, 0.7, 0.8, 0.9, 0.95, 0.99]), "UPF δ (quantil)"),
    "upf_samples": ("upf", fa([20, 50, 100, 200]), "UPF amostras Monte Carlo"),
    "upf_forecast": ("upf", fa([1, 2, 4, 8, None]), "UPF horizonte (lotes; None = todos)"),
    "cara_tau": ("cara", fa([None, 0.01, 0.02, 0.05, 0.1, 0.2]), "CARA-T τ (None = calibrado offline)"),
    "cara_tau_cum": ("cara_cumulative", fa([None, 0.03, 0.1, 0.2, 0.4, 0.8]), "CARA-CT τ_cum (None = calibrado)"),
    "cara_period": ("cara_periodic", fa([None, 1, 2, 3, 4, 6]), "CARA-P período (None = calibrado)"),
}
SW = {}
for hp_key, (policy, values, ttl) in GRIDS.items():
    values = list(dict.fromkeys([*values, HP[hp_key]]))
    SW[hp_key] = pol.sweep(TU, policy, hp_key, values, HP, HP["alpha"])
    SW[hp_key].update(title=ttl, xlabel=hp_key)
panels = []
for hp_key, sw in SW.items():
    cur_v = HP[hp_key]
    sw["default"] = sw["values"].index(cur_v) if cur_v in sw["values"] else None
    sw["color"] = dp.POLICY_COLORS.get(sw["policy"], dt.C["blue"])
    panels.append(sw)
fig = dp.plot_hparam_panels(panels, ncols=3, title=f"Varredura de hiperparâmetros — {CFG['name']}")
plt.show()
""")
    code("""
# 3) Candidatos de cada hiperparâmetro (regra de 1 erro-padrão) — ainda NÃO são a recomendação final
TUNED = dict(HP)
rows = []
for hp_key, sw in SW.items():
    di = sw["default"]
    bi = pol.pick_one_se(sw, di)
    TUNED[hp_key] = sw["values"][bi]
    rows.append({"hiperparâmetro": hp_key, "política": pol.LABELS[sw["policy"]], "atual": show_v(hp_key, HP[hp_key]),
                 "candidato": show_v(hp_key, sw["values"][bi]),
                 "regret atual": sw["mean"][di] if di is not None else np.nan, "regret candidato": sw["mean"][bi],
                 "melhor valor testado": show_v(hp_key, sw["values"][int(np.argmin(sw["mean"]))])})
TUNED.update(eta=float(TUNED_M.eta), max_depth=int(TUNED_M.max_depth), fit_rounds=int(TUNED_M.rounds))
cand = pd.DataFrame(rows).set_index("hiperparâmetro")
cand["muda?"] = np.where(cand["atual"].astype(str) != cand["candidato"].astype(str), "sim", "—")
display(cand.style.format({"regret atual": "{:.3f}", "regret candidato": "{:.3f}"}, na_rep="—").background_gradient(subset=["regret candidato"], cmap="Greens_r"))
""")
    code(
        SUMMARY_CODE
        + """
# 4) Segundo estágio: valida grupos acumulados contra a configuração atual na janela da campanha.
FINAL, baseline_groups, rows = gate_policy_groups(EV, HP, TUNED)
model_keys = ("eta", "max_depth", "fit_rounds")
model_changed = any(TUNED[key] != HP[key] for key in model_keys)
EV_F = EV
if model_changed:
    # A proxy mede o modelo isolado. O teste conjunto confirma o regret das políticas.
    mb = pol.make_batches(X_c, y_c, SPEC["size"], SPEC["count"], SPEC["start"], 42)
    model_grid = [dict(eta=h["eta"], max_depth=h["max_depth"], rounds=h["fit_rounds"]) for h in (HP, TUNED)]
    proxy = pol.model_sweep(mb, SPEC["offline"], model_grid, N_CLASS)
    current_error, candidate_error = proxy["error"].tolist()
    if candidate_error > current_error + 1e-9:
        blocks = "o erro no lote seguinte aumentou"
    else:
        proposed = {**FINAL, **{key: TUNED[key] for key in model_keys}}
        proposed_studies = pol.build_studies(X_c, y_c, N_CLASS, [SPEC], SEEDS, proposed)
        blocks = group_regressions(baseline_groups, group_regrets(proposed_studies, proposed))
        if not blocks:
            FINAL, EV_F = proposed, proposed_studies
    rows.append({"grupo": "XGBoost (eta, profundidade, rodadas)",
                 "mudança candidata": ", ".join(f"{k}: {HP[k]} → {TUNED[k]}" for k in model_keys),
                 "regret atual": current_error, "regret candidato": candidate_error,
                 "decisão": "manter atual" if blocks else "adotar", "bloqueio": blocks})
gate = pd.DataFrame(rows).set_index("grupo")
display(gate.style.format({"regret atual": "{:.3f}", "regret candidato": "{:.3f}"}, na_rep="—").map(lambda v: "background-color:#d3f9d8" if v == "adotar" else ("background-color:#ffe3e3" if v == "manter atual" else ""), subset=["decisão"]))
md("### Decisões na janela da campanha\\n" + "\\n".join(gate_summary(gate)))
md("*(Na linha do XGBoost, as colunas de 'regret' mostram o erro médio no lote seguinte, porque o modelo muda a própria matriz de desempenho.)*")
"""
    )
    code("""
# 5) Configuração final (apenas grupos aprovados) × configuração atual, na janela da campanha
POLS = ["periodic_refit_recent", "periodic_finetune_recent", "adwin_refit", "ddm_refit", "upf", "cara", "cara_cumulative", "cara_periodic"]
base = pol.compare_configs(EV, HP["alpha"], HP, HP, POLS).set_index("policy")["default"]
fin = pol.compare_configs(EV_F, HP["alpha"], FINAL, FINAL, POLS).set_index("policy")["default"]
val = pd.DataFrame({"label": [pol.LABELS[p] for p in POLS], "default": base.loc[POLS].values, "tuned": fin.loc[POLS].values})
fig = dp.plot_tuning_summary(val, title=f"Configuração final × atual na janela da campanha — {CFG['name']}",
                             subtitle="Só entram na configuração final os grupos que passaram pela validação do passo anterior.")
plt.show()
chk = []
for a in [0.1, 0.3, 0.7]:
    b = pol.compare_configs(EV, a, HP, HP, POLS)["default"].mean()
    t = pol.compare_configs(EV_F, a, FINAL, FINAL, POLS)["default"].mean()
    chk.append({"α": a, "regret médio atual": b, "regret médio final": t, "variação": (t - b) / abs(b) if b else np.nan})
display(pd.DataFrame(chk).set_index("α").style.format({"regret médio atual": "{:.3f}", "regret médio final": "{:.3f}", "variação": "{:+.0%}"}))
""")
    code("""
# 6) Trecho pronto para o YAML da campanha (não altera arquivos; o SHA da configuração é verificado nas releases)
import yaml
def nz(v):
    return None if v is None else (int(v) if isinstance(v, (int, np.integer)) else float(v))
rec = {
    "policy_settings": {"period": nz(FINAL["period"]), "window_batches": nz(FINAL["window_batches"])},
    "detectors": {"adwin": {"delta": nz(FINAL["adwin_delta"])}, "ddm": {"drift_threshold": nz(FINAL["ddm_drift"])}},
    "references": {"upf": {"delta": nz(FINAL["upf_delta"]), "samples": nz(FINAL["upf_samples"]), "forecast_batches": nz(FINAL["upf_forecast"])},
                   "cara": {"tau": nz(FINAL["cara_tau"])}, "cara_cumulative": {"tau_cum": nz(FINAL["cara_tau_cum"])}, "cara_periodic": {"period": nz(FINAL["cara_period"])}},
    "models": [{"name": "xgboost", "params": {"eta": nz(FINAL["eta"]), "max_depth": nz(FINAL["max_depth"])}, "fit_rounds": nz(FINAL["fit_rounds"]), "continuation_rounds": nz(FINAL["continuation_rounds"])}],
}
rec["references"] = {k: {kk: vv for kk, vv in v.items() if vv is not None} for k, v in rec["references"].items()}
rec["references"] = {k: v for k, v in rec["references"].items() if v}
print(f"# configuração final para {CFG['name']}  (chaves ausentes: UPF sem 'forecast_batches' = todos os lotes restantes; CARA sem valor = calibração offline)")
print(yaml.safe_dump(rec, sort_keys=False, allow_unicode=True))
""")
    return cells


def insects_policy_section(num: int):
    cells = []
    md = lambda t: cells.append(("md", t))  # noqa: E731
    code = lambda t: cells.append(("code", t))  # noqa: E731
    md(f"""
## {num} · Políticas de retreinamento: UPF, CARA e variantes (INSECTS)

Aqui as mudanças de regime são **conhecidas**, então além de custo e regret podemos medir **quão rápido cada política reage** a cada mudança.
As campanhas `insects-abrupt-retraining` e `insects-reoccurring-retraining` usam as mesmas 14 políticas do restante do projeto:
{POLICY_TABLE}
**Custo.** `C_α = α·R + Σ erro_t` (erro por lote de 10 000 eventos; refits custam α cada; fine-tunes entram com peso `continuation_rounds/fit_rounds`). **Regret** = custo − custo do Oracle.

**Simplificações:** 6 classes (XGBoost `multi:softprob`), 2 lotes offline (`calibration_batches + 1`), rótulos sem atraso (a campanha simula 3 eventos de atraso, desprezível frente ao lote), e retreinos com histórico limitados a 30 000 linhas (a campanha usa até 16 lotes) para manter o notebook executável.
Atenção: as campanhas INSECTS fixam `cara.tau = 0.01`, `cara_cumulative.tau_cum = 0.03` e `cara_periodic.period = 2` — valores que **não** vêm de calibração offline e que a seção seguinte testa.
""")
    code("""
import os
import drift_policies as pol

FAST = bool(os.environ.get("DRIFT_FAST"))
ROW_CAP = 30_000
KEYS = {"abrupt_imbalanced": "insects_abrupt", "incremental_abrupt_imbalanced": "insects_reoccurring"}
CFGS = {v: pol.load_campaign(k) for v, k in KEYS.items()}
HPS = {v: dict(pol.default_hparams(c), row_cap=ROW_CAP) for v, c in CFGS.items()}
ARR = {v: pol.campaign_arrays(KEYS[v], D[v]) for v in VARIANTS}
SPECS = {v: pol.evaluation_specs(KEYS[v], CFGS[v])[0] for v in VARIANTS}
geo = pd.DataFrame({
    LABEL[v]: {"campanha": CFGS[v]["name"], "linhas": f"{len(ARR[v][1]):,}", "lote": SPECS[v]["size"],
               "lotes (offline + online)": f"{SPECS[v]['count']} ({SPECS[v]['offline']} + {SPECS[v]['count'] - SPECS[v]['offline']})",
               "α operacional": HPS[v]["alpha"], "CARA-T τ": HPS[v]["cara_tau"], "CARA-CT τ_cum": HPS[v]["cara_tau_cum"], "CARA-P período": HPS[v]["cara_period"],
               "UPF δ / amostras / horizonte": f"{HPS[v]['upf_delta']} / {HPS[v]['upf_samples']} / {HPS[v]['upf_forecast']}",
               "período periódicas": HPS[v]["period"], "ADWIN δ": HPS[v]["adwin_delta"], "DDM limiar": HPS[v]["ddm_drift"]}
    for v in VARIANTS}).astype(str)
display(geo)
""")
    code("""
SEEDS = [42] if FAST else [42, 43]
STUD = {v: pol.build_studies(*ARR[v], [SPECS[v]], SEEDS, HPS[v]) for v in VARIANTS}
RES0 = {v: pol.run_all(STUD[v][0], HPS[v]["alpha"], HPS[v]) for v in VARIANTS}
for v in VARIANTS:
    size = SPECS[v]["size"]
    ev = [c / size for c in D[v].changepoints]
    paths = {p: RES0[v][p].deployed for p in ["upf", "cara", "cara_cumulative", "cara_periodic", "oracle"]}
    fig = dp.plot_error_matrix(STUD[v][0].matrix.err, STUD[v][0].offline, paths, pol.LABELS, events=ev,
                               title=f"Matriz de erro dos candidatos e caminho de cada política — {LABEL[v]}")
    plt.show()
""")
    code("""
GRID = {v: pol.policy_grid(STUD[v], HPS[v]["alpha"], HPS[v]) for v in VARIANTS}
SUMM = {v: pol.summarize_grid(GRID[v]) for v in VARIANTS}
for v in VARIANTS:
    fig = dp.plot_policy_costs(SUMM[v], HPS[v]["alpha"], title=f"Custo das 14 políticas — {LABEL[v]} (α = {HPS[v]['alpha']:g})")
    plt.show()
tab = pd.concat({LABEL[v]: SUMM[v].set_index("label")[["promotions", "total", "regret"]] for v in VARIANTS}, axis=1)
display(tab.style.format("{:.2f}").background_gradient(cmap="rocket_r"))
""")
    code("""
REACT_TOL = 3   # lotes até o primeiro lote servido após a mudança
rows = []
for v in VARIANTS:
    size, off = SPECS[v]["size"], SPECS[v]["offline"]
    cps = [c for c in D[v].changepoints if off <= c // size < SPECS[v]["count"]]
    for name, r in RES0[v].items():
        eff = np.asarray(r.retrains) + 1                         # primeiro lote servido pelo modelo novo (0-based)
        hits, delays = 0, []
        for c in cps:
            b = c // size
            after = eff[eff >= b + 1]
            if len(after) and after[0] - b <= REACT_TOL:
                hits += 1
                delays.append(int(after[0] - b))
        near = sum(any(1 <= e - (c // size) <= REACT_TOL for c in cps) for e in eff)
        rows.append({"variante": LABEL[v], "política": pol.LABELS[name], "promoções": len(eff), "mudanças respondidas": f"{hits}/{len(cps)}",
                     "cobertura": hits / max(len(cps), 1), "atraso médio (lotes)": float(np.mean(delays)) if delays else np.nan,
                     "promoções fora de mudanças": len(eff) - near})
REACT = pd.DataFrame(rows)
fig, axes = plt.subplots(1, 2, figsize=(16, 0.45 * 14 + 2.4), constrained_layout=True, sharey=True)
for ax, v in zip(axes, VARIANTS):
    r = REACT[REACT["variante"] == LABEL[v]].set_index("política").loc[[pol.LABELS[p] for p in pol.POLICY_ORDER]]
    y = np.arange(len(r))[::-1]
    ax.barh(y, r["cobertura"], color=[dp.FAMILY_COLORS[pol.FAMILY[p]] for p in pol.POLICY_ORDER], height=0.62)
    for yi, (_, row) in zip(y, r.iterrows()):
        ax.text(row["cobertura"] + 0.02, yi, f"{row['mudanças respondidas']} · {row['promoções fora de mudanças']} fora" + (f" · atraso {row['atraso médio (lotes)']:.1f}" if not np.isnan(row['atraso médio (lotes)']) else ""), va="center", fontsize=8.3)
    ax.set_yticks(y); ax.set_yticklabels(r.index); ax.set_xlim(0, 1.75); ax.set_xlabel(f"fração das mudanças respondidas em até {REACT_TOL} lotes"); ax.set_title(LABEL[v]); ax.grid(axis="y", visible=False)
dt.headline(fig, "Quão rápido cada política reage às mudanças de regime", "Cobertura = mudanças seguidas por uma promoção em até 3 lotes; 'fora' = promoções fora das janelas pós-mudança anotadas.",
            caption="cada barra é a fração das mudanças anotadas que a política respondeu com uma promoção em até três lotes. O texto resume quantas mudanças foram respondidas, quantas promoções ficaram fora dessas janelas e o atraso médio em lotes. Oracle conhece o futuro; frozen nunca responde.")
plt.show()
display(REACT.set_index(["variante", "política"]).style.format({"cobertura": "{:.0%}", "atraso médio (lotes)": "{:.1f}"}, na_rep="—"))
""")
    code("""
for v in VARIANTS:
    size = SPECS[v]["size"]
    ev = {"mudança anotada": [c / size + 0.5 for c in D[v].changepoints]}
    fig = dp.plot_policy_timeline(RES0[v], STUD[v][0].offline, STUD[v][0].n_batches, events=ev, labels=pol.LABELS,
                                  title=f"Quando cada política retreina — {LABEL[v]} (seed 42)")
    plt.show()
""")
    code("""
ALPHAS = [0.1, 0.3, 0.7] if FAST else [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
BE = {}
for v in VARIANTS:
    curves = pol.alpha_curves(STUD[v], HPS[v], ALPHAS)
    fig = dp.plot_alpha_curves(curves, labels=pol.LABELS, title=f"Custo e regret × preço do retreino — {LABEL[v]}")
    plt.show()
    be = BE[v] = [pol.break_even_alpha(st, hi=st.n_batches, steps=20 * st.n_batches + 1) for st in STUD[v]]
    oracle_refits = GRID[v].loc[GRID[v].policy == "oracle", "refits"]
    md(f"**{LABEL[v]} — α de equilíbrio do Oracle:** {np.mean(be):.2f} (por seed: {', '.join(f'{b:.2f}' for b in be)}). "
       f"A α={HPS[v]['alpha']:g}, o Oracle faz {oracle_refits.mean():.1f} refits por seed, em média.")
""")
    return cells


def insects_tuning_section(num: int):
    cells = []
    md = lambda t: cells.append(("md", t))  # noqa: E731
    code = lambda t: cells.append(("code", t))  # noqa: E731
    md(f"""
## {num} · Hiperparâmetros das campanhas INSECTS

As campanhas INSECTS usam quase todo o fluxo até `evaluation_end`, seguido pelas sondas de retenção. Para manter o ajuste independente da avaliação usamos **validação cruzada entre variantes**:
os hiperparâmetros da *Abrupt* são escolhidos nos lotes da *Incremental-abrupt* e vice-versa, e cada recomendação é validada na variante que **não** participou da escolha.

Métrica, regra de 1 erro-padrão e comparação pareada são as mesmas das outras campanhas. Como INSECTS tem 6 classes e lotes de 10 000 eventos, as grades são menores (custo de treino).

> **Sobre as campanhas `*-streaming`** (`insects-abrupt-streaming`, `insects-reoccurring-streaming`): usam modelos River (Hoeffding, ARF, Leveraging Bagging, Naive Bayes) com os hiperparâmetros padrão do MOA do artigo de Souza et al. (2020). Esses valores **não são ajustados de propósito**: a campanha reproduz um protocolo publicado e ajustar mudaria a comparabilidade com a literatura. Os hiperparâmetros ajustáveis aqui são os das campanhas de **retreinamento**.
""")
    code("""
OTHER = {VARIANTS[0]: VARIANTS[1], VARIANTS[1]: VARIANTS[0]}
def show_v(k, v):
    if v is None:
        return "todos os lotes restantes" if k == "upf_forecast" else "calibrado offline"
    return v
GRIDS = {
    "period": ("periodic_refit_recent", [1, 2, 4, 8], "período (lotes) · periódica refit recente"),
    "window_batches": ("periodic_refit_recent", [1, 2, 4], "janela recente (lotes)"),
    "continuation_rounds": ("periodic_finetune_recent", [10, 40], "rodadas de fine-tune"),
    "adwin_delta": ("adwin_refit", [0.2, 0.01, 0.0005], "ADWIN δ (maior = mais sensível)"),
    "ddm_drift": ("ddm_refit", [2.0, 3.0, 5.0], "DDM limiar de drift (σ)"),
    "upf_delta": ("upf", [0.5, 0.8, 0.95, 0.99], "UPF δ (quantil)"),
    "upf_samples": ("upf", [50, 100, 200], "UPF amostras Monte Carlo"),
    "upf_forecast": ("upf", [2, 4, 8, None], "UPF horizonte (lotes; None = todos)"),
    "cara_tau": ("cara", [None, 0.01, 0.05, 0.2], "CARA-T τ (None = calibrado offline)"),
    "cara_tau_cum": ("cara_cumulative", [None, 0.03, 0.2, 0.8], "CARA-CT τ_cum (None = calibrado)"),
    "cara_period": ("cara_periodic", [None, 1, 2, 4, 8], "CARA-P período (None = calibrado)"),
}
if FAST:
    GRIDS = {k: (p, v[::2], t) for k, (p, v, t) in GRIDS.items() if k in ("period", "upf_delta", "cara_tau", "cara_tau_cum", "cara_period")}
SW = {}
for v in VARIANTS:                      # ajuste de v nos lotes da outra variante
    tu = STUD[OTHER[v]]
    SW[v] = {}
    for hp_key, (policy, values, ttl) in GRIDS.items():
        cur = HPS[v][hp_key]
        values = list(dict.fromkeys([*values, cur]))
        sw = pol.sweep(tu, policy, hp_key, values, HPS[OTHER[v]], HPS[OTHER[v]]["alpha"])
        sw.update(title=ttl, xlabel=hp_key, color=dp.POLICY_COLORS.get(policy, dt.C["blue"]))
        sw["default"] = values.index(cur) if cur in values else None
        SW[v][hp_key] = sw
    fig = dp.plot_hparam_panels(list(SW[v].values()), ncols=3, title=f"Varredura para {LABEL[v]} (ajuste nos lotes da {LABEL[OTHER[v]]})")
    plt.show()
""")
    code("""
TUNED, rows = {}, []
for v in VARIANTS:
    TUNED[v] = dict(HPS[v])
    for hp_key, sw in SW[v].items():
        di = sw["default"]
        bi = pol.pick_one_se(sw, di)
        TUNED[v][hp_key] = sw["values"][bi]
        rows.append({"variante": LABEL[v], "hiperparâmetro": hp_key, "política": pol.LABELS[sw["policy"]],
                     "atual": show_v(hp_key, HPS[v][hp_key]),
                     "candidato": show_v(hp_key, sw["values"][bi]),
                     "regret atual": sw["mean"][di] if di is not None else np.nan, "regret candidato": sw["mean"][bi]})
DEC = pd.DataFrame(rows)
DEC["muda?"] = np.where(DEC["atual"].astype(str) != DEC["candidato"].astype(str), "sim", "—")
agree = DEC.pivot(index="hiperparâmetro", columns="variante", values="candidato").astype(str)
agree["consistente nas 2 variantes?"] = np.where(agree.iloc[:, 0] == agree.iloc[:, 1], "sim", "não")
display(DEC.set_index(["variante", "hiperparâmetro"]).style.format({"regret atual": "{:.3f}", "regret candidato": "{:.3f}"}, na_rep="—").background_gradient(subset=["regret candidato"], cmap="Greens_r"))
display(agree)
""")
    code(
        SUMMARY_CODE
        + """
# Segundo estágio: valida os grupos acumulados na variante que ficou fora do ajuste.
FINAL, GATE = {}, {}
for v in VARIANTS:
    FINAL[v], _, rows = gate_policy_groups(STUD[v], HPS[v], TUNED[v])
    GATE[v] = pd.DataFrame(rows).set_index("grupo")
    md(f"**{LABEL[v]}** — validação das mudanças candidatas (ajustadas na {LABEL[OTHER[v]]})")
    display(GATE[v].style.format({"regret atual": "{:.3f}", "regret candidato": "{:.3f}"}, na_rep="—").map(lambda x: "background-color:#d3f9d8" if x == "adotar" else ("background-color:#ffe3e3" if x == "manter atual" else ""), subset=["decisão"]))
    md("\\n".join(gate_summary(GATE[v])))
"""
    )
    code("""
POLS = ["periodic_refit_recent", "periodic_finetune_recent", "adwin_refit", "ddm_refit", "upf", "cara", "cara_cumulative", "cara_periodic"]
VAL = {}
for v in VARIANTS:
    base = pol.compare_configs(STUD[v], HPS[v]["alpha"], HPS[v], HPS[v], POLS).set_index("policy")["default"]
    fin = pol.compare_configs(STUD[v], HPS[v]["alpha"], FINAL[v], FINAL[v], POLS).set_index("policy")["default"]
    VAL[v] = pd.DataFrame({"label": [pol.LABELS[p] for p in POLS], "default": base.loc[POLS].values, "tuned": fin.loc[POLS].values})
    fig = dp.plot_tuning_summary(VAL[v], title=f"Configuração final × atual — {LABEL[v]}",
                                 subtitle=f"Escolhida nos lotes da {LABEL[OTHER[v]]} e filtrada pela validação em {LABEL[v]}.")
    plt.show()
""")
    code("""
import yaml
def nz(v):
    return None if v is None else (int(v) if isinstance(v, (int, np.integer)) else float(v))
for v in VARIANTS:
    T = FINAL[v]
    rec = {"policy_settings": {"period": nz(T["period"]), "window_batches": nz(T["window_batches"])},
           "detectors": {"adwin": {"delta": nz(T["adwin_delta"])}, "ddm": {"drift_threshold": nz(T["ddm_drift"])}},
           "references": {"upf": {"delta": nz(T["upf_delta"]), "samples": nz(T["upf_samples"]), "forecast_batches": nz(T["upf_forecast"])},
                          "cara": {"tau": nz(T["cara_tau"])}, "cara_cumulative": {"tau_cum": nz(T["cara_tau_cum"])}, "cara_periodic": {"period": nz(T["cara_period"])}},
           "models": [{"name": "xgboost", "continuation_rounds": nz(T["continuation_rounds"])}]}
    rec["references"] = {k: {kk: vv for kk, vv in d.items() if vv is not None} for k, d in rec["references"].items()}
    rec["references"] = {k: d for k, d in rec["references"].items() if d}
    print(f"# configuração final para {CFGS[v]['name']}  (chaves ausentes: UPF sem 'forecast_batches' = todos os lotes restantes; CARA sem valor = calibração offline)")
    print(yaml.safe_dump(rec, sort_keys=False, allow_unicode=True))
""")
    return cells
