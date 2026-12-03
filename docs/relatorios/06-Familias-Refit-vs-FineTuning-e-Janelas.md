# 06. Famílias de Políticas: Refit Completo vs. Fine-Tuning e Janelas de Dados
**Atualização de Modelos de Aprendizado de Máquina sob Deriva de Conceito — Avaliação de Políticas quanto à Qualidade e ao Custo**

[← Capítulo 05: Dataset INSECTS Recorrente](05-Dataset-INSECTS-Recorrente.md) · [Índice (README)](README.md) · [Próximo: 07. Políticas de Custo e Pareto →](07-Politicas-de-Custo-UPF-CARA-e-Pareto.md)

---

## 1. Comparação Pareada: *Refit* Completo vs. *Fine-Tuning* (16 Pares)

Para isolar o efeito do mecanismo de atualização (`full_fit` do zero com 100 rodadas vs. `fine_tune` incremental `+10` rodadas sobre o *booster* ativo via `xgb_model`), comparamos exatamente os **16 pares equivalentes** (mesmo dataset e mesmo gatilho ou periodicidade) em `xgboost` no ponto operacional $\alpha = 0{,}30$ (`primary`):

| Dataset | Par | F1 Refit | F1 FT | $\Delta\text{F1}$ (FT−Refit) | $\Delta\text{Acc}$ (FT−Refit) | Log Loss Refit | Log Loss FT | $\Delta\text{Log Loss}$ | $C_{0{,}30}$ Refit | $C_{0{,}30}$ FT | $\Delta C_{0{,}30}$ | Redução Tempo (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `electricity` | ADWIN | 0,6751 | 0,6692 | -0,0059 | -0,0133 | 0,8596 | 2,3829 | +1,5233 | 4,3665 | 2,3725 | **-1,9940** | **+31,6%** |
| `electricity` | DDM | 0,6751 | 0,5984 | -0,0767 | -0,1156 | 0,8596 | 9,7036 | +8,8440 | 4,3665 | 3,1910 | **-1,1755** | **+50,5%** |
| `electricity` | Periód. (Hist.) | 0,6607 | 0,6657 | **+0,0050** | -0,0030 | 0,7921 | 1,5206 | +0,7285 | 3,5505 | 2,3745 | **-1,1760** | -28,3% |
| `electricity` | Periód. (Rec.) | 0,6604 | 0,6697 | **+0,0093** | **+0,0086** | 1,0002 | 1,7264 | +0,7263 | 3,6315 | 2,3630 | **-1,2685** | +1,6% |
| `airlines` | ADWIN | 0,6233 | 0,6132 | -0,0101 | -0,0077 | 0,6257 | 0,6518 | +0,0260 | 3,1820 | 2,6437 | **-0,5383** | **+21,9%** |
| `airlines` | DDM | 0,6194 | 0,6119 | -0,0075 | -0,0142 | 0,6042 | 0,6361 | +0,0319 | 2,7907 | 2,6047 | **-0,1860** | **+28,6%** |
| `airlines` | Periód. (Hist.) | 0,6179 | 0,6194 | **+0,0015** | **+0,0040** | 0,5926 | 0,6021 | +0,0095 | 3,6270 | 2,3947 | **-1,2323** | **+18,1%** |
| `airlines` | Periód. (Rec.) | 0,5608 | 0,6074 | **+0,0466** | **+0,0290** | 0,7539 | 0,6332 | **-0,1207** | 3,9627 | 2,5303 | **-1,4323** | +0,5% |
| `insects_abrupt` | ADWIN | 0,5543 | 0,5258 | -0,0285 | -0,0773 | 0,8346 | 2,1012 | +1,2666 | 13,4235 | 12,4949 | **-0,9286** | **+63,7%** |
| `insects_abrupt` | DDM | 0,5492 | 0,4558 | -0,0934 | -0,1549 | 0,8656 | 3,4109 | +2,5452 | 12,8156 | 15,5389 | +2,7233 | **+58,2%** |
| `insects_abrupt` | Periód. (Hist.) | 0,5630 | 0,5489 | -0,0141 | -0,0411 | 0,8200 | 1,1190 | +0,2990 | 14,5912 | 10,9243 | **-3,6669** | **+46,4%** |
| `insects_abrupt` | Periód. (Rec.) | 0,5535 | 0,5334 | -0,0201 | -0,0379 | 1,3270 | 2,4507 | +1,1237 | 15,7370 | 11,9616 | **-3,7754** | -3,4% |
| `insects_reocc.` | ADWIN | 0,5423 | 0,5072 | -0,0351 | -0,0821 | 0,8039 | 3,0593 | +2,2554 | 23,5572 | 16,7977 | **-6,7595** | **+75,2%** |
| `insects_reocc.` | DDM | 0,5395 | 0,4798 | -0,0597 | -0,1272 | 0,8186 | 3,5873 | +2,7688 | 18,9425 | 19,1610 | +0,2185 | **+66,2%** |
| `insects_reocc.` | Periód. (Hist.) | 0,5406 | 0,5337 | -0,0069 | -0,0385 | 0,8169 | 0,9665 | +0,1496 | 19,7734 | 14,9322 | **-4,8412** | **+15,7%** |
| `insects_reocc.` | Periód. (Rec.) | 0,5449 | 0,5093 | -0,0356 | -0,0584 | 1,2650 | 2,6369 | +1,3719 | 20,9684 | 17,0290 | **-3,9393** | **+31,6%** |

### Síntese Causal dos 16 Pares
1. **Redução expressiva de $C_{0{,}30}$ e tempo de execução:** em **14 dos 16 pares**, o *fine-tuning* reduz o custo combinado $C_{0{,}30}$ (chegando a **`-6,76`** em `INSECTS Recorrente · ADWIN`) e reduz o tempo *wall-clock* em até **`75,2%`** (`ADWIN` no Recorrente: `1.322,5 s` → `328,6 s`), pois evita a penalidade $\alpha \cdot R$ e não reconstrói 100 árvores do zero.
2. **Preço em calibração probabilística (`Log Loss`):** em **15 dos 16 pares**, o *fine-tuning* eleva o `Log Loss` (exceção apenas em `Airlines · Periód. Rec.`, onde o refit recente colapsa). Isso ocorre porque anexar `+10` árvores sobre um *booster* já ajustado a distribuições anteriores acumula margens excessivamente confiantes em erros residuais. Quando se utiliza histórico no *fine-tuning* (`periodic_finetune_history`), esse efeito é muito mais moderado (`+0,15` a `+0,73` de `Log Loss`) do que na janela recente (`+1,12` a `+1,37`) ou em `ddm_finetune` (`+2,55` a `+8,84`).
3. **Patologia do `ddm_finetune`:** o par `DDM` com *fine-tuning* é o único em que $C_{0{,}30}$ chega a **aumentar** no INSECTS (`+2,72` no Abrupto; `+0,22` no Recorrente), sofrendo quedas severas em F1 Macro (`-0,0767` em `Electricity`; `-0,0934` no `INSECTS Abrupto`; `-0,0597` no `Recorrente`). A explicação causal (detalhada no [Capítulo 09](09-Alarmes-Latencia-e-Deteccao.md)) é que o DDM demora a disparar após rupturas abruptas, fazendo com que as árvores incrementais sejam ajustadas sobre janelas heterogêneas e defasadas.

![Comparativo Refit vs Fine-Tuning](plot/comparativo-refit-vs-finetune.png)

---

## 2. Janela Recente vs. Histórico Acumulado

A comparação direta entre políticas periódicas que descartam o passado (`window_batches = 1`, `*_recent`) e as que acumulam todo o histórico elegível (`*_history`) expõe um *trade-off* dependente do regime de deriva:

| Dataset | Modo | F1 (Hist. → Rec.) | $\Delta\text{F1}$ | Acc (Hist. → Rec.) | Log Loss (Hist. → Rec.) | $\Delta\text{Log Loss}$ | Wall (Hist. → Rec.) | Economia Tempo (%) |
| --- | --- | :---: | ---: | :---: | :---: | ---: | :---: | ---: |
| `electricity` | Refit | `0,6607 → 0,6604` | -0,0003 | `0,7062 → 0,6961` | `0,7921 → 1,0002` | +0,2081 | `1,83s → 1,66s` | **+9,3%** |
| `electricity` | FT | `0,6657 → 0,6697` | **+0,0040** | `0,7032 → 0,7046` | `1,5206 → 1,7264` | +0,2058 | `2,35s → 1,63s` | **+30,4%** |
| `airlines` | Refit | `0,6179 → 0,5608` | **-0,0571** | `0,6966 → 0,6547` | `0,5926 → 0,7539` | +0,1613 | `3,26s → 2,25s` | **+31,0%** |
| `airlines` | FT | `0,6194 → 0,6074` | -0,0120 | `0,7007 → 0,6837` | `0,6021 → 0,6332` | +0,0311 | `2,67s → 2,24s` | **+16,1%** |
| `insects_abrupt` | Refit | `0,5630 → 0,5535` | -0,0095 | `0,7287 → 0,6950` | `0,8200 → 1,3270` | +0,5070 | `500,14s → 200,94s` | **+59,8%** |
| `insects_abrupt` | FT | `0,5489 → 0,5334` | -0,0154 | `0,6876 → 0,6572` | `1,1190 → 2,4507` | +1,3317 | `268,28s → 207,74s` | **+22,6%** |
| `insects_reocc.` | Refit | `0,5406 → 0,5449` | **+0,0043** | `0,7042 → 0,6772` | `0,8169 → 1,2650` | +0,4481 | `659,71s → 306,36s` | **+53,6%** |
| `insects_reocc.` | FT | `0,5337 → 0,5093` | -0,0244 | `0,6657 → 0,6188` | `0,9665 → 2,6369` | +1,6704 | `555,98s → 209,51s` | **+62,3%** |

**Interpretação:**
- **Regimes sazonais (`Airlines`):** usar janela recente no refit (`-0,0571` F1) destrói informação de calendário/rotas recorrentes.
- **Deriva severa longa (`INSECTS Recorrente`):** no refit completo, descartar o histórico (`periodic_refit_recent`) **eleva o F1 Macro factual (`0,5449` vs. `0,5406`) cortando o tempo em `53,6%`** (`306,4 s` vs. `659,7 s`), porque remove amostras de regimes obsoletos do ajuste de árvore; entretanto, como mostra o [Capítulo 10](10-Esquecimento-Retencao-e-Replay.md), isso provoca faixas de esquecimento quando conceitos antigos reaparecem.
- **Calibração (`Log Loss`):** em **8 de 8 comparações**, a janela recente piora o `Log Loss` (`+0,03` a `+1,67`), pois reduz o tamanho amostral de suporte das folhas e probabilidades.

![Comparativo Janelas Recente vs Histórico](plot/comparativo-janelas-recente-vs-historico.png)

---

## 3. Visão Consolidada por Família de Políticas

Agrupando as políticas em suas três grandes famílias — **Refit Completo**, **Fine-Tuning** e **Baseadas em Custo (`CARA`/`UPF`)** — observa-se que:
- O **Fine-Tuning** domina o custo-benefício em fluxos curtos/graduais (`Electricity`, `Airlines`) e em orçamento restrito (`INSECTS Recorrente`).
- O **Refit Completo** estabelece o teto de calibração e retenção futura (`Log Loss` e *replay*), porém escala superlinearmente em tempo quando acumula histórico (`13,2×` o tempo base em `INSECTS Recorrente` para `ADWIN Refit` = `28,3×`).
- As **políticas baseadas em custo (`CARA` / `CARA-CT`)** entregam o maior F1 Macro no `INSECTS` (`+0,030` no Abrupto e `+0,340` no Recorrente), embora permaneçam inativas a $\alpha = 0{,}30$ em `Electricity` e `Airlines`.

![Famílias de Políticas](plot/familias-refit-vs-finetune.png)
