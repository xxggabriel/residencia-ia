# 07. Políticas Baseadas em Custo (`UPF`, `CARA`, `Oracle`) e Fronteiras de Pareto
**Atualização de Modelos de Aprendizado de Máquina sob Deriva de Conceito — Avaliação de Políticas quanto à Qualidade e ao Custo**

[← Capítulo 06: Refit vs. Fine-Tuning e Janelas](06-Familias-Refit-vs-FineTuning-e-Janelas.md) · [Índice (README)](README.md) · [Próximo: 08. Custos de Infraestrutura AWS →](08-Custos-Infraestrutura-AWS.md)

---

## 1. Decomposição de $C_\alpha$ no Ponto Operacional ($\alpha = 0{,}30$)

A função de custo $C_\alpha = \alpha \cdot R + \sum_{t=0}^{B-1} \frac{\text{errors}_t}{\text{support}_t}$ explicita o equilíbrio entre o erro preditivo acumulado e a penalidade $\alpha \cdot R$ por retreinamentos completos (`full_retrains`).

- **Domínio do *fine-tuning* em $C_{0{,}30}$:** como atualizações incrementais não pagam a penalidade $\alpha \cdot R$ no cenário `primary`, **`periodic_finetune_recent`** em `Electricity` (`2,3630`) e **`periodic_finetune_history`** em `Airlines` (`2,3947`) e `INSECTS Recorrente` (`14,9322`) obtêm os **menores custos operacionais combinados**.
- **Cenário `event_weighted` vs. `primary`:** em `Electricity` e `Airlines`, os valores são idênticos (`0,0000` de diferença) porque todos os 8 lotes possuem suporte exatamente igual (`2.000` e `3.000` eventos). No `INSECTS Abrupto` (`10,0632` vs. `10,0752` em `frozen`) e `INSECTS Recorrente` (`33,2574` vs. `33,2426`), as diferenças são inferiores a `0,5%`, mantendo exatamente a mesma ordenação entre políticas.
- **Penalidade por excesso de refits:** no `INSECTS Abrupto`, `cara` e `cara_cumulative` executam `34` refits (`0,30 × 34 = 10,20` só de penalidade), elevando $C_{0{,}30}$ para `19,9492` — quase o dobro de `frozen` (`10,0632`).

![Decomposição C_alpha Operacional](plot/custo-combinado-operacional.png)

---

## 2. Comportamento de `UPF`, `CARA` e `Oracle` na Grade $\alpha$ e *Regret*

A varredura em 10 pontos lineares de $[0, \alpha_{\max}]$ (mais os cenários `sensitivity` $\alpha \in \{0{,}1;\ 0{,}9\}$ em `Electricity`) revela três regimes bem definidos:

### 2.1 `Electricity` ($\alpha_{\max} = 0{,}3320$ e Sensibilidade $\alpha \in \{0{,}1;\ 0{,}3;\ 0{,}9\}$)

| Política | $\alpha = 0{,}10$ (`sensitivity`) | $\alpha = 0{,}30$ (`operational`) | $\alpha = 0{,}90$ (`sensitivity`) | `cost_auc_raw` (`primary`) | Comportamento |
| --- | ---: | ---: | ---: | ---: | --- |
| `oracle` *(ref.)* | **2,2480** ($R=1$) | *2,4431 em 0,295* ($R=1$) | 2,4800 ($R=0$) | **0,764** | 3 refits até $\alpha=0{,}037$; 1 refit até $\alpha=0{,}295$; 0 em $\ge 0{,}332$ |
| `cara_periodic` | **2,3615** ($R=2$) | 2,4800 ($R=0$) | 2,4800 ($R=0$) | 0,802 | Menor *regret* inicial (`0,087` em $\alpha=0{,}074$) |
| `upf` | 2,4662 ($R=0{,}67$) | 2,4800 ($R=0$) | 2,4800 ($R=0$) | 0,822 | Conservadorismo moderado; converte para `0` refits em $\alpha \ge 0{,}295$ |
| `cara` | 2,4793 ($R=0{,}33$) | 2,4800 ($R=0$) | 2,4800 ($R=0$) | 0,826 | *Regret* entre `0,07` e `0,38` antes de zerar em $\alpha=0{,}295$ |
| `cara_cumulative` | 2,6045 ($R=1$) | 2,4800 ($R=0$) | 2,4800 ($R=0$) | 0,848 | Maior *regret* (`0,356–0,407`) antes do corte em $\alpha=0{,}221$ |
| `frozen` | 2,4800 ($R=0$) | 2,4800 ($R=0$) | 2,4800 ($R=0$) | 0,823 | Linha base constante (`4.960` erros) |

### 2.2 `Airlines` ($\alpha_{\max} = 0{,}1790$) e `INSECTS` ($\alpha_{\max} = 0{,}3270$ e $18{,}2866$)
- **`Airlines`:** como $\alpha_{\max} = 0{,}1790$, no ponto operacional $\alpha = 0{,}30$ o `oracle` e todas as políticas de custo convergem para `0` refits (`C = 2,7657`).
- **`INSECTS Abrupto`:** `oracle` oscila de $R=16$ em $\alpha=0$ (`C=9,1798`) até $R=1$ em $\alpha=0{,}2906$ (`C=10,0268`) e $R=0$ em $\alpha_{\max}=0{,}3270$ (`C=10,0632`).
- **`INSECTS Recorrente`:** como `frozen` colapsa para `326.549` erros (`C=33,2574`), o ponto de indiferença do `oracle` salta para $\alpha_{\max} = 18{,}2866$. Nessa grade ampla:
  - `cara` e `cara_cumulative` mantêm **$R=44$ refits em toda a faixa**, fazendo $C_\alpha$ escalar linearmente de `13,28` ($\alpha=0$) até **`817,90`** ($\alpha=18{,}29$), resultando na maior integral de custo (`7.599,7`).
  - `upf` **adapta-se ativamente ao preço $\alpha$**: reduz de `28` refits ($\alpha=0$) para `5,33` ($\alpha=0{,}30$), `1,33` ($\alpha=2{,}03$), `1,0` ($\alpha=4{,}06$) e **`0` refits para $\alpha \ge 6{,}10$**, limitando $C_\alpha$ em `33,26` (`cost_auc_raw = 537,9` — **14× menor** que `cara`!).

### 2.3 Integral de Custo na Grade $\alpha$ (`cost_auc_raw`, cenário `primary`)

| Política | Electricity | Airlines | INSECTS Abrupto | INSECTS Recorrente |
| --- | ---: | ---: | ---: | ---: |
| `oracle` *(ref. não causal)* | **0,764** | 0,478 | **3,211** | 444,179 |
| `periodic_finetune_history` | 0,788 | **0,429** | 3,572 | **273,060** |
| `adwin_finetune` | 0,788 | 0,473 | 4,085 | 307,173 |
| `periodic_finetune_recent` | **0,785** | 0,453 | 3,911 | 311,403 |
| `ddm_finetune` | 1,059 | 0,466 | 5,081 | 350,390 |
| `upf` | 0,822 | 0,497 | 4,385 | 537,865 |
| `frozen` | 0,823 | 0,495 | **3,290** | 608,166 |
| `ddm_refit` | 1,138 | 0,462 | 3,789 | 3.418,965 |
| `cara_periodic` | 0,802 | 0,496 | 4,328 | 3.779,545 |
| `periodic_refit_history` | 1,001 | 0,499 | 4,012 | 3.919,302 |
| `periodic_refit_recent` | 1,028 | 0,559 | 4,387 | 3.941,153 |
| `adwin_refit` | 1,138 | 0,494 | 3,853 | 6.090,779 |
| `cara` | 0,826 | 0,496 | 5,005 | 7.599,731 |
| `cara_cumulative` | 0,848 | 0,496 | 5,005 | 7.599,731 |

| ![Comparativo CARA Variantes e UPF](plot/comparativo-cara-variantes-upf.png) | ![AUC de Custo Comparativo](plot/auc-custo-comparativo.png) |
| :---: | :---: |

---

## 3. Fronteiras de Pareto Multicritério (13 Políticas Causais, $\alpha = 0{,}30$)

Avaliando exclusivamente as **13 políticas causais implantáveis** no espaço bidimensional (minimizando custo/tempo e maximizando `F1 Macro`), identificam-se as políticas **Pareto-ótimas** em cada fluxo:

| Dataset | Fronteira Pareto: F1 Macro × Tempo Wall-Clock (s) | Fronteira Pareto: F1 Macro × Custo $C_{0{,}30}$ | Políticas Dominadas Notáveis |
| --- | --- | --- | --- |
| **Electricity** | `frozen` (1,07s; 0,599) → `periodic_finetune_recent` (1,63s; 0,670) → `adwin_refit` (2,88s; 0,675) | `periodic_finetune_recent` (2,36; 0,670) → `adwin_refit` / `ddm_refit` (4,37; 0,675) | `upf`, `cara*` (pagam 2,2–3,6s para F1 de `frozen`); `ddm_finetune` |
| **Airlines** | `frozen` (1,18s; 0,616) → `ddm_refit` (2,33s; 0,619) → `adwin_refit` (2,68s; 0,623) | `periodic_finetune_history` (2,39; 0,619) → `ddm_refit` (2,79; 0,619) → `adwin_refit` (3,18; 0,623) | `periodic_refit_recent`, `upf`, `cara*` |
| **INSECTS Abrupto** | `frozen` (43,6s; 0,554) → `cara_cumulative` (274,1s; 0,584) | `frozen` (10,06; 0,554) → `adwin_refit` (13,42; 0,554) → `periodic_refit_history` (14,59; 0,563) → `cara` / `cara_cumulative` (19,95; 0,584) | `cara` (mesmo F1 que `cara_cumulative`, 31,5s mais lenta), `upf`, `ddm_finetune` |
| **INSECTS Recorrente** | `frozen` (46,7s; 0,227) → `periodic_finetune_recent` (209,5s; 0,509) → `periodic_refit_recent` (306,4s; 0,545) → `cara_cumulative` (379,6s; 0,567) | `periodic_finetune_history` (14,93; 0,534) → `ddm_refit` (18,94; 0,539) → `periodic_refit_history` (19,77; 0,541) → `periodic_refit_recent` (20,97; 0,545) → `cara` / `cara_cumulative` (26,48; 0,567) | `adwin_refit` (1.322,5s para F1 0,542), `upf` (776,5s para F1 0,491) |

| ![Pareto Electricity](plot/pareto-multicriterio-electricity.png) | ![Pareto Airlines](plot/pareto-multicriterio-airlines.png) |
| :---: | :---: |
| ![Pareto INSECTS Abrupto](plot/pareto-multicriterio-insects_abrupt_imbalanced.png) | ![Pareto INSECTS Recorrente](plot/pareto-multicriterio-insects_incremental_abrupt_reoccurring_imbalanced.png) |
