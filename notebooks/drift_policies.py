"""Simulação das políticas de retreinamento das campanhas prequential (UPF, CARA e variantes).

O módulo reaproveita as regras do projeto (`continual_bench.retraining.rules`) sobre uma matriz de
desempenho construída com a geometria de cada campanha (`configs/campaigns/prequential/*.yaml`):

* **UPF**, **CARA-T** (`cara`), **CARA-CT** (`cara_cumulative`), **CARA-P** (`cara_periodic`), **Oracle** e
  **Oracle-staleness** decidem sobre a matriz `err[i, j]` (modelo treinado no lote *i* servindo o lote *j*);
* as políticas **periódicas** e **por detector** (ADWIN/DDM) são simuladas em trajetória, com as quatro
  ações do motor: refit ou fine-tune, sobre a janela recente ou sobre o histórico;
* o custo segue a referência do motor: ``C_alpha = alpha * R + soma(erro_t)``. R conta promoções por refit.

Simplificações em relação ao motor `continual-bench prequential run` (validado à parte, ver docs_v2):
o modelo inicial é treinado só no último lote offline; `online` (River) não se aplica ao XGBoost; o custo de
fine-tuning é reportado em separado (`cost_ft`).
"""

from __future__ import annotations

import glob
import os
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
_T0 = time.perf_counter()


def log(msg: str) -> None:
    """Progresso opcional: se DRIFT_LOG apontar para um arquivo, registra o tempo decorrido."""
    path = os.environ.get("DRIFT_LOG")
    if path:
        with open(path, "a") as fh:
            fh.write(f"[{time.perf_counter() - _T0:7.0f}s] {msg}\n")


CAMPAIGNS = REPO / "configs" / "campaigns" / "prequential"

for _p in (REPO / "src", *map(Path, glob.glob(str(REPO / ".venv" / "lib" / "python3.*" / "site-packages")))):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.append(str(_p))

import xgboost  # noqa: E402
import yaml  # noqa: E402
from drift_toolkit import ADWIN, DDM  # noqa: E402

from continual_bench.retraining.matrix import build_paper_matrix  # noqa: E402
from continual_bench.retraining.rules import (  # noqa: E402
    UPF,
    CaraCT,
    CaraP,
    CaraT,
    Frozen,
    Oracle,
    StalenessOracle,
)
from continual_bench.retraining.simulate import simulate  # noqa: E402

# --------------------------------------------------------------------------- #
# Campanhas                                                                   #
# --------------------------------------------------------------------------- #

CAMPAIGN_FILES = {
    "airlines": "airlines-upf.yaml",
    "electricity": "electricity-upf.yaml",
    "insects_abrupt": "insects-abrupt-retraining.yaml",
    "insects_reoccurring": "insects-reoccurring-retraining.yaml",
}

POLICY_ORDER = [
    "frozen",
    "periodic_refit_recent",
    "periodic_refit_history",
    "periodic_finetune_recent",
    "periodic_finetune_history",
    "adwin_refit",
    "adwin_finetune",
    "ddm_refit",
    "ddm_finetune",
    "upf",
    "cara",
    "cara_cumulative",
    "cara_periodic",
    "oracle",
]
FAMILY = {
    "frozen": "referência",
    "oracle": "referência",
    "periodic_refit_recent": "periódica",
    "periodic_refit_history": "periódica",
    "periodic_finetune_recent": "periódica",
    "periodic_finetune_history": "periódica",
    "adwin_refit": "detector",
    "adwin_finetune": "detector",
    "ddm_refit": "detector",
    "ddm_finetune": "detector",
    "upf": "UPF",
    "cara": "CARA",
    "cara_cumulative": "CARA",
    "cara_periodic": "CARA",
}
LABELS = {
    "frozen": "Frozen",
    "periodic_refit_recent": "Periódica · refit recente",
    "periodic_refit_history": "Periódica · refit histórico",
    "periodic_finetune_recent": "Periódica · fine-tune recente",
    "periodic_finetune_history": "Periódica · fine-tune histórico",
    "adwin_refit": "ADWIN · refit",
    "adwin_finetune": "ADWIN · fine-tune",
    "ddm_refit": "DDM · refit",
    "ddm_finetune": "DDM · fine-tune",
    "upf": "UPF",
    "cara": "CARA-T",
    "cara_cumulative": "CARA-CT",
    "cara_periodic": "CARA-P",
    "oracle": "Oracle (retrospectivo)",
}


def load_campaign(key: str) -> dict:
    return yaml.safe_load((CAMPAIGNS / CAMPAIGN_FILES[key]).read_text())


def default_hparams(cfg: dict) -> dict:
    """Hiperparâmetros hoje configurados na campanha (a linha de base que vamos comparar)."""
    refs, det, cost = cfg.get("references", {}), cfg.get("detectors", {}), cfg.get("cost", {})
    upf = refs.get("upf", {})
    xgb = next(m for m in cfg["models"] if m["name"] == "xgboost")
    return {
        "alpha": cost.get("operational_alpha", 0.3),
        "period": cfg["policy_settings"]["period"],
        "window_batches": cfg["policy_settings"]["window_batches"],
        "history_batches": refs.get("history_batches", 16),
        "adwin_delta": det["adwin"]["delta"],
        "ddm_warn": det["ddm"]["warning_threshold"],
        "ddm_drift": det["ddm"]["drift_threshold"],
        "ddm_min_n": det["ddm"]["warm_start"],
        "upf_delta": upf.get("delta", 0.95),
        "upf_samples": upf.get("samples", 100),
        "upf_forecast": upf.get("forecast_batches"),
        "cara_tau": refs.get("cara", {}).get("tau"),  # None = calibrado offline
        "cara_tau_cum": refs.get("cara_cumulative", {}).get("tau_cum"),
        "cara_period": refs.get("cara_periodic", {}).get("period"),
        "eta": xgb["params"]["eta"],
        "max_depth": xgb["params"]["max_depth"],
        "fit_rounds": xgb["fit_rounds"],
        "continuation_rounds": xgb["continuation_rounds"],
    }


# --------------------------------------------------------------------------- #
# Modelo e lotes                                                              #
# --------------------------------------------------------------------------- #


class XGBLearner:
    """XGBoost (binário ou multiclasse) com perda 0-1 por linha; compatível com `build_paper_matrix`."""

    def __init__(
        self,
        seed: int,
        n_class: int = 2,
        eta: float = 0.3,
        max_depth: int = 6,
        rounds: int = 100,
        nthread: int = 4,
    ):
        self.n_class, self.rounds = n_class, rounds
        self.params = {
            "eta": eta,
            "max_depth": max_depth,
            "min_child_weight": 1,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "seed": seed,
            "nthread": nthread,
            "verbosity": 0,
            **(
                {"objective": "binary:logistic"}
                if n_class == 2
                else {"objective": "multi:softprob", "num_class": n_class}
            ),
        }

    def fit(self, index, x, y, *, base=None, rounds=None):
        return xgboost.train(
            self.params,
            xgboost.DMatrix(x, label=y, nthread=self.params["nthread"]),
            num_boost_round=rounds or self.rounds,
            xgb_model=base,
        )

    def predict(self, state, x):
        p = state.predict(xgboost.DMatrix(x, nthread=self.params["nthread"]))
        return (p >= 0.5).astype(np.int64) if self.n_class == 2 else p.argmax(1)

    def losses(self, state, x, y):
        return (self.predict(state, x) != y).astype(np.float64)


def make_batches(x, y, size: int, count: int, start: int = 0, seed: int = 0, train_fraction: float = 0.8):
    """`count` lotes cronológicos consecutivos; cada lote vira (x_treino, y_treino, x_teste, y_teste).

    Como no motor, o treino é o **prefixo** de 80% do lote e o teste o **sufixo** de 20% (sem embaralhar).
    """
    out = []
    for k in range(count):
        a = start + k * size
        xb, yb = x[a : a + size], y[a : a + size]
        cut = int(len(yb) * train_fraction)
        out.append((xb[:cut], yb[:cut], xb[cut:], yb[cut:]))
    return out


@dataclass
class Study:
    """Janela de lotes com matriz de desempenho pronta para simular políticas."""

    batches: list
    offline: int
    learner: XGBLearner
    matrix: object
    states: list
    seed: int
    label: str = ""
    hp: dict = field(default_factory=dict)
    trajectories: dict = field(default_factory=dict, init=False, repr=False)
    oracle_costs: dict[float, float] = field(default_factory=dict, init=False, repr=False)
    refit_models: OrderedDict = field(default_factory=OrderedDict, init=False, repr=False)

    @property
    def n_batches(self) -> int:
        return len(self.batches)


def build_study(
    batches, offline: int, *, seed: int, n_class: int = 2, hp: dict | None = None, label: str = ""
) -> Study:
    hp = hp or {}
    learner = XGBLearner(seed, n_class, hp.get("eta", 0.3), hp.get("max_depth", 6), hp.get("fit_rounds", 100))
    matrix, states = build_paper_matrix(batches, learner, offline, seed=seed, separate_query_split=True)
    errors = matrix.err.copy()
    np.fill_diagonal(errors, np.nan)  # relógio next-batch: promoção decidida após o lote j vale para j+1
    matrix = replace(matrix, err=errors, paper_timing=False)
    return Study(batches, offline, learner, matrix, states, seed, label, hp)


# --------------------------------------------------------------------------- #
# Políticas                                                                   #
# --------------------------------------------------------------------------- #


@dataclass
class PolicyResult:
    policy: str
    retrains: list[int]  # lote após o qual houve promoção (vale a partir do seguinte)
    errors: list[float]  # erro por lote online (sufixo de teste)
    deployed: list[int]  # rótulo do modelo que serviu cada lote online
    alpha: float
    n_refit: int
    n_finetune: int = 0
    fine_tune_weight: float = 0.1
    seconds: float = 0.0

    @property
    def cost(self) -> float:
        return self.alpha * self.n_refit + float(np.sum(self.errors))

    @property
    def cost_ft(self) -> float:
        return self.alpha * (self.n_refit + self.fine_tune_weight * self.n_finetune) + float(
            np.sum(self.errors)
        )

    @property
    def mean_error(self) -> float:
        return float(np.mean(self.errors))

    @property
    def n_promotions(self) -> int:
        return len(self.retrains)


def _make_rule(policy: str, hp: dict, seed: int):
    if policy == "upf":
        return UPF(
            delta=hp["upf_delta"],
            samples=int(hp["upf_samples"]),
            seed=seed,
            forecast_batches=hp["upf_forecast"],
        )
    if policy == "cara":
        return CaraT(hp.get("cara_tau"))
    if policy == "cara_cumulative":
        return CaraCT(hp.get("cara_tau_cum"))
    if policy == "cara_periodic":
        return CaraP(hp.get("cara_period"))
    if policy == "oracle":
        return Oracle()
    if policy == "oracle_staleness":
        return StalenessOracle()
    if policy == "frozen":
        return Frozen()
    raise ValueError(policy)


def run_reference_policy(study: Study, policy: str, alpha: float, hp: dict) -> PolicyResult:
    """UPF, CARA-T/CT/P, Oracle e Frozen sobre a matriz (candidato = modelo treinado no lote j)."""
    began = time.perf_counter()
    sim = simulate(_make_rule(policy, hp, study.seed), study.matrix, alpha)
    return PolicyResult(
        policy,
        list(sim.retrains),
        list(sim.errors),
        list(sim.deployed),
        alpha,
        len(sim.retrains),
        0,
        seconds=time.perf_counter() - began,
    )


def _train_set(study: Study, j: int, lookback: int, cap: int | None):
    batches = study.batches
    lo, k = max(0, j + 1 - lookback), j + 1
    x, y = (
        np.concatenate([batches[i][0] for i in range(lo, k)]),
        np.concatenate([batches[i][1] for i in range(lo, k)]),
    )
    if cap and len(y) > cap:
        keep = np.random.default_rng(study.seed + j).choice(len(y), cap, replace=False)
        return x[keep], y[keep]
    return x, y


def _refit(study: Study, j: int, lookback: int, cap: int | None):
    if lookback == 1 and (not cap or len(study.batches[j][1]) <= cap):
        # A matriz já contém o candidato treinado sobre esse lote.
        return study.states[j]

    # O mesmo refit pode servir a trajetórias distintas. Limita a memória ao reter
    # até uma trajetória de modelos adicionais por estudo, com os mais recentes no fim.
    key = (j, min(lookback, j + 1), cap)
    models = study.refit_models
    if key not in models:
        x, y = _train_set(study, j, lookback, cap)
        models[key] = study.learner.fit(j, x, y)
        if len(models) > study.n_batches:
            models.popitem(last=False)
    models.move_to_end(key)
    return models[key]


def _detector(trigger: str, hp: dict):
    if trigger == "adwin":
        return ADWIN(delta=hp["adwin_delta"])
    return DDM(min_n=int(hp["ddm_min_n"]), warn=hp["ddm_warn"], out=hp["ddm_drift"])


def run_trajectory(study: Study, trigger: str, action: str, alpha: float, hp: dict) -> PolicyResult:
    """Simula o gatilho periódico ou por detector e a ação correspondente."""
    began = time.perf_counter()
    L, B, off = study.learner, study.batches, study.offline
    state = study.states[study.matrix.initial]
    cont = int(hp["continuation_rounds"])
    det = None if trigger in ("periodic", "frozen") else _detector(trigger, hp)
    retrains, errors, deployed = [], [], []
    label = study.matrix.initial
    n_refit = n_ft = 0
    period = int(hp["period"])
    lookback = int(hp["window_batches"] if action.endswith("recent") else hp["history_batches"])
    cap = hp.get("row_cap")
    for j in range(off, len(B)):
        xte, yte = B[j][2], B[j][3]
        n_tr = len(B[j][1])
        full = L.losses(
            state, np.concatenate([B[j][0], xte]), np.concatenate([B[j][1], yte])
        )  # todos os eventos do lote
        loss = full[n_tr:]  # o custo reporta o sufixo de teste
        errors.append(float(loss.mean()))
        deployed.append(label)
        fire = False
        if trigger == "periodic":
            fire = (j - off + 1) % period == 0
        elif det is not None:
            if isinstance(det, ADWIN):
                for a in range(0, len(full), 32):
                    c = full[a : a + 32]
                    fire |= det.update_block(float(c.sum()), len(c))
            else:
                for v in full:
                    fire |= det.update(float(v))
        if fire and j <= len(B) - 2:
            if action.startswith("refit"):
                state = _refit(study, j, lookback, cap)
                n_refit += 1
            else:
                x, y = _train_set(study, j, lookback, cap)
                state = L.fit(j, x, y, base=state, rounds=cont)
                n_ft += 1
            label, retrains = j, retrains + [j]
            if det is not None:
                det.reset()
    return PolicyResult(
        f"{trigger}_{action}",
        retrains,
        errors,
        deployed,
        alpha,
        n_refit,
        n_ft,
        hp["continuation_rounds"] / hp["fit_rounds"],
        time.perf_counter() - began,
    )


_TRIGGER_KEYS = {
    "frozen": (),
    "periodic": ("period",),
    "adwin": ("adwin_delta",),
    "ddm": ("ddm_warn", "ddm_drift", "ddm_min_n"),
}


def _trajectory_cached(study: Study, trigger: str, action: str, alpha: float, hp: dict) -> PolicyResult:
    """Reaplica o preço α à trajetória já simulada para o estudo e a política."""
    keys = _TRIGGER_KEYS[trigger]
    if trigger != "frozen":
        window_key = "window_batches" if action.endswith("recent") else "history_batches"
        keys += (window_key, "row_cap")
        if action.startswith("finetune"):
            keys += ("continuation_rounds", "fit_rounds")
    key = (trigger, action, tuple(hp.get(k) for k in keys))
    if key not in study.trajectories:
        study.trajectories[key] = run_trajectory(study, trigger, action, 0.0, hp)
    return replace(study.trajectories[key], alpha=alpha)


def run_policy(study: Study, policy: str, alpha: float, hp: dict) -> PolicyResult:
    if policy == "frozen":
        res = _trajectory_cached(study, "frozen", "refit_recent", alpha, hp)
        res.policy = policy
        return res
    if policy.startswith(("periodic_", "adwin_", "ddm_")):
        trigger, action = policy.split("_", 1)
        res = _trajectory_cached(study, trigger, action, alpha, hp)
        res.policy = policy
        return res
    res = run_reference_policy(study, policy, alpha, hp)
    res.policy = policy
    return res


def run_all(study: Study, alpha: float, hp: dict, policies=None) -> dict[str, PolicyResult]:
    return {p: run_policy(study, p, alpha, hp) for p in (policies or POLICY_ORDER)}


def results_frame(results: dict[str, PolicyResult], **extra) -> pd.DataFrame:
    oracle = results.get("oracle")
    rows = []
    for name, r in results.items():
        rows.append(
            {
                "policy": name,
                "family": FAMILY.get(name, "outra"),
                "promotions": r.n_promotions,
                "refits": r.n_refit,
                "finetunes": r.n_finetune,
                "mean_error": r.mean_error,
                "cost": r.cost,
                "cost_ft": r.cost_ft,
                "regret": r.cost - oracle.cost if oracle else np.nan,
                "seconds": r.seconds,
                **extra,
            }
        )
    return pd.DataFrame(rows)


def break_even_alpha(study: Study, lo: float = 0.0, hi: float = 2.0, steps: int = 41) -> float:
    """Menor α da grade em que o Oracle não promove retreino."""
    for a in np.linspace(lo, hi, steps):
        sim = simulate(Oracle(), study.matrix, float(a))
        if len(sim.retrains) == 0:
            return float(a)
    return float(hi)


# --------------------------------------------------------------------------- #
# Janelas de avaliação e de ajuste                                            #
# --------------------------------------------------------------------------- #


def airlines_numeric(X: pd.DataFrame) -> np.ndarray:
    """Reproduz os códigos do CSV Scikit-Multiflow a partir do ARFF do OpenML."""
    cols = []
    for c in ["Airline", "Flight", "AirportFrom", "AirportTo", "DayOfWeek", "Time", "Length"]:
        cols.append(
            pd.factorize(X[c], sort=True)[0]
            if c in ("Airline", "AirportFrom", "AirportTo")
            else X[c].to_numpy()
        )
    return np.column_stack(cols).astype(np.float32)


def campaign_arrays(key: str, data) -> tuple[np.ndarray, np.ndarray, int]:
    """(x, y, n_class) com os atributos exatos da campanha."""
    if key == "airlines":
        return airlines_numeric(data.X), data.y.astype(np.int64), 2
    if key == "electricity":
        return data.X.to_numpy(np.float32), data.y.astype(np.int64), 2
    classes = np.unique(data.y_multi)
    y = np.searchsorted(classes, data.y_multi)
    return data.X.to_numpy(np.float32), y.astype(np.int64), len(classes)


def evaluation_specs(key: str, cfg: dict) -> list[dict]:
    """Janela exata da campanha (lotes consecutivos a partir da linha 0)."""
    p = cfg["protocol"]
    size = p["batch_size"]
    count = p["evaluation_end"] // size
    offline = max(2, p["initial_size"] // size)
    if key.startswith("insects"):
        offline = max(2, cfg["references"]["calibration_batches"] + 1)
    return [{"name": "campanha", "start": 0, "size": size, "count": count, "offline": offline}]


def tuning_specs(key: str, cfg: dict, n_rows: int, other_rows: int | None = None) -> list[dict]:
    """Janelas de ajuste fora da campanha, ou na outra variante do INSECTS."""
    p = cfg["protocol"]
    size = p["batch_size"]
    end = p["evaluation_end"]
    if key == "airlines":
        return [
            {"name": f"airlines@{s // 1000}k", "start": int(s), "size": size, "count": 15, "offline": 7}
            for s in np.linspace(end, n_rows - 15 * size, 4, dtype=int)
        ]
    if key == "electricity":
        return [
            {"name": "cauda b1000", "start": 30000, "size": 1000, "count": 15, "offline": 7},
            {"name": "cauda b500 #1", "start": 30000, "size": 500, "count": 15, "offline": 7},
            {"name": "cauda b500 #2", "start": 37500, "size": 500, "count": 15, "offline": 7},
        ]
    n = (other_rows or n_rows) // size
    return [{"name": "outra variante", "start": 0, "size": size, "count": n, "offline": 2}]


def build_studies(x, y, n_class, specs, seeds, hp) -> list[Study]:
    studies = []
    for sp in specs:
        for seed in seeds:
            label = f"{sp['name']}·s{seed}"
            log(f"construindo estudo: {label}")
            batches = make_batches(x, y, sp["size"], sp["count"], sp["start"], seed)
            st = build_study(batches, sp["offline"], seed=seed, n_class=n_class, hp=hp, label=label)
            studies.append(st)
            log(f"estudo construído: {st.label}")
    return studies


# --------------------------------------------------------------------------- #
# Avaliação agregada, varreduras e recomendação                               #
# --------------------------------------------------------------------------- #


def _ci(values) -> tuple[float, float, float]:
    v = np.asarray(values, float)
    m = float(v.mean())
    se = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
    return m, se, 1.96 * se


def oracle_cost(study: Study, alpha: float) -> float:
    if alpha not in study.oracle_costs:
        study.oracle_costs[alpha] = run_reference_policy(study, "oracle", alpha, {}).cost
    return study.oracle_costs[alpha]


def policy_grid(studies, alpha, hp, policies=None) -> pd.DataFrame:
    """Uma linha por (estudo × política) com custo, regret vs. Oracle e contagem de promoções."""
    rows = []
    for st in studies:
        res = run_all(st, alpha, hp, policies)
        orc = oracle_cost(st, alpha)
        for name, r in res.items():
            rows.append(
                {
                    "study": st.label,
                    "policy": name,
                    "family": FAMILY[name],
                    "promotions": r.n_promotions,
                    "refits": r.n_refit,
                    "finetunes": r.n_finetune,
                    "err_cost": float(np.sum(r.errors)),
                    "rt_cost": alpha * (r.n_refit + r.fine_tune_weight * r.n_finetune),
                    "total": r.cost_ft,
                    "regret": r.cost_ft - orc,
                }
            )
    return pd.DataFrame(rows)


def summarize_grid(grid: pd.DataFrame) -> pd.DataFrame:
    g = grid.groupby("policy", sort=False)
    out = g.agg(
        family=("family", "first"),
        promotions=("promotions", "mean"),
        refits=("refits", "mean"),
        err_cost=("err_cost", "mean"),
        rt_cost=("rt_cost", "mean"),
        total=("total", "mean"),
        sd=("total", "std"),
        regret=("regret", "mean"),
    ).reset_index()
    out["label"] = out["policy"].map(LABELS)
    return out.fillna({"sd": 0.0})


def alpha_curves(studies, hp, alphas, policies=None) -> pd.DataFrame:
    """Calcula o custo por α, reutilizando trajetórias periódicas e por detector."""
    policies = policies or POLICY_ORDER
    rows = []
    for a in alphas:
        for st in studies:
            orc = oracle_cost(st, a)
            for p in policies:
                r = run_policy(st, p, a, hp)
                rows.append(
                    {"study": st.label, "alpha": a, "policy": p, "cost": r.cost_ft, "regret": r.cost_ft - orc}
                )
    df = pd.DataFrame(rows)
    agg = (
        df.groupby(["policy", "alpha"])
        .agg(cost=("cost", "mean"), sd=("cost", "std"), regret=("regret", "mean"))
        .reset_index()
    )
    return agg.fillna({"sd": 0.0})


def sweep(studies, policy: str, key: str, values, base_hp: dict, alpha: float) -> dict:
    """Regret médio e IC em estudos pareados ao variar um hiperparâmetro."""
    log(f"varrendo {key} para {policy}: {len(values)} valores em {len(studies)} estudos")
    means, los, his, ses, proms = [], [], [], [], []
    for v in values:
        hp = {**base_hp, key: v}
        regrets, promos = [], []
        for st in studies:
            r = run_policy(st, policy, alpha, hp)
            regrets.append(r.cost_ft - oracle_cost(st, alpha))
            promos.append(r.n_promotions)
        m, se, h = _ci(regrets)
        (
            means.append(m),
            ses.append(se),
            los.append(m - h),
            his.append(m + h),
            proms.append(float(np.mean(promos))),
        )
    return {
        "policy": policy,
        "key": key,
        "values": list(values),
        "mean": means,
        "se": ses,
        "lo": los,
        "hi": his,
        "promotions": proms,
    }


def pick_one_se(sw: dict, default_index: int | None) -> int:
    """Regra de 1 erro-padrão: entre os valores até 1 EP do melhor, fica com o mais próximo do valor atual."""
    mean, se = np.asarray(sw["mean"]), np.asarray(sw["se"])
    best = int(np.argmin(mean))
    eligible = np.flatnonzero(mean <= mean[best] + se[best])
    if default_index is None or default_index in eligible:
        return int(default_index) if default_index in eligible else best
    return int(eligible[np.argmin(np.abs(eligible - default_index))])


def compare_configs(studies, alpha, hp_default, hp_tuned, policies) -> pd.DataFrame:
    rows = []
    for p in policies:
        d, t = [], []
        for st in studies:
            orc = oracle_cost(st, alpha)
            d.append(run_policy(st, p, alpha, hp_default).cost_ft - orc)
            t.append(run_policy(st, p, alpha, hp_tuned).cost_ft - orc)
        rows.append(
            {
                "policy": p,
                "label": LABELS[p],
                "default": float(np.mean(d)),
                "tuned": float(np.mean(t)),
                "n": len(d),
            }
        )
    return pd.DataFrame(rows)


def model_sweep(batches, offline, grid: list[dict], n_class: int = 2, seed: int = 42) -> pd.DataFrame:
    """Mede o erro no próximo lote ao retreinar o XGBoost a cada lote."""
    log(f"varrendo XGBoost: {len(grid)} configurações em {len(batches) - offline} lotes online")
    rows = []
    for g in grid:
        L = XGBLearner(seed, n_class, g["eta"], g["max_depth"], g["rounds"])
        errs = []
        for j in range(offline - 1, len(batches) - 1):
            state = L.fit(j, batches[j][0], batches[j][1])
            errs.append(L.losses(state, batches[j + 1][2], batches[j + 1][3]).mean())
        rows.append({**g, "error": float(np.mean(errs))})
    return pd.DataFrame(rows)
