# 00. Análise Exploratória de Deriva, Simuladores e Ajuste em Duas Etapas nos Notebooks
**Atualização de Modelos de Aprendizado de Máquina sob Deriva de Conceito — Avaliação de Políticas quanto à Qualidade e ao Custo**

[← Voltar ao Índice (README)](README.md) · [Próximo: 01. Metodologia, Protocolo e Cobertura →](01-Metodologia-Protocolo-e-Cobertura.md)


## 1. Síntese Comparativa Transversal dos Três Notebooks

Os notebooks executam um roteiro de diagnóstico completo antes da campanha distribuída na AWS:
1. **Auditoria estrutural do fluxo** (artefatos de coleta, saltos temporais, periodicidade e repetição de regimes).
2. **Decomposição estatística da deriva** em $P(X)$ (univariada via KS/TV/PSI e multivariada via classificador de domínio e *clustering*), $P(y)$ (*label drift* e *binary segmentation* offline) e $P(y \mid X)$ (matriz de transferência temporal e decomposição entre *covariate shift* e deriva de conceito residual).
3. **Avaliação em malha fechada** de detectores *online* (`ADWIN`, `DDM`, `Page-Hinkley`, além de `KS-PCA` não supervisionado no `INSECTS`) frente a *baselines* (`Frozen` e `Online`).
4. **Simulação rápida de políticas e análise de *regret*** para `UPF`, `CARA-T/CT/P` e `Oracle`, seguida de **ajuste de hiperparâmetros em duas etapas** sobre janelas disjuntas ou variantes cruzadas para evitar *overfitting* ao trecho inicial do *stream*.

| Dimensão Diagnóstica | Airlines (`OpenML 1169`) | Electricity (`OpenML 151`) | INSECTS Abrupto | INSECTS Incremental-Abrupto |
| --- | --- | --- | --- | --- |
| **Tamanho e atributos** | `539.383` voos · `7` atributos | `45.312` obs (`30 min`) · `6` atributos | `355.275` obs · `33` sensores | `452.044` obs · `33` sensores |
| **Alvo exploratório** | `Delay=1` (`44,5%`) | `UP` (`42,5%`) | Binário c2 vs. resto (`P(y=1)=0,2850`) / 6 classes na simulação | Binário c2 vs. resto (`P(y=1)=0,2773`) / 6 classes na simulação |
| **Estrutura / artefato crítico** | `31` dias consecutivos (`14.279–18.585` voos/dia); `ARI = 1,00` com dia da semana | `vic*` constantes até linha `17.424` (`38%`); `4` saltos em `date` (`5` segmentos) | `5` mudanças anotadas (`6` regimes) | `2` mudanças anotadas, mas **`3` réplicas** com `14` mudanças internas cada (**`44` mudanças estruturais**) |
| **Deriva $P(X)$ dominante** | `DayOfWeek` (`63,29×` piso); AUC `0,514` sem `DayOfWeek` e `0,488` mesmo dia | `nswprice` (`10,67×` piso), `nswdemand` (`6,01×`); AUC `0,94` só NSW | Moderada distribuída (`3/33` com `KS > 0,3`, máx. `0,34`); AUC `0,86` | `0/33` com `KS > 0,3` entre réplicas (`ARI = -0,08`); AUC até `0,79` intra-réplica |
| **Deriva $P(y)$** | `34,5%` (sem. 1) → `47,9%` (sem. 4); degrau no dia `12` (bloco `98`) | `34,8%` a `53,0%` (`39,5%` na ref.) | `8,4%` a `48,5%` (`11,7%` reg. 5 vs. `39,7%` reg. 1) | `12,4%` a `44,3%`; corr. entre réplicas `0,988–0,992` |
| **Decomposição $P(y \mid X)$** | Perda `0,053` AUC: **`0%` covariável / `100%` conceito** | Perda `0,095` AUC (só NSW): **`2%` covariável / `98%` conceito** | Perda `0,082` AUC: **`15%` covariável / `85%` conceito** | Perda `0,157` AUC: **`12%` covariável / `88%` conceito** |
| **Correlação simulação vs. motor real** | Spearman `0,45` (`0–45k`, `8,3%`) | Spearman `0,43` (`0–30k`, `66,2%`) | — (simulação completa 6 classes) | — (simulação completa 6 classes) |
| **Redução de *regret* no tuning ($\alpha=0{,}3$)** | `0,196 → 0,079` (`-60%`) | `0,682 → 0,316` (`-54%`) | `UPF` `7,819 → 0,040` (via Incr.-Abrupto) | `UPF` `5,906 → 3,938` (`-33%`, via Abrupto) |

### Quatro Achados Estruturais dos Notebooks que Explicam a Campanha AWS
1. **A maior parte da perda preditiva é deriva de conceito pura ($P(y \mid X)$), não *covariate shift*:** entre `85%` (`INSECTS Abrupto`) e `100%` (`Airlines`) da perda de AUC do modelo congelado decorre da mudança na fronteira condicional, com inversões explícitas de sinal em atributos (`EWR`/`LGA`/`JFK` no dia 27 de `Airlines`; `transfer` entre janelas 14 e 20 de `Electricity`; regimes 2 e 5 em `INSECTS Abrupto`).
2. **Artefatos de construção dos *benchmarks* explicam comportamentos aparentemente anômalos:** no `Electricity`, `38%` do fluxo (`0–17.424`) tem as três variáveis de Victoria constantes e `date` possui `4` saltos descontínuos; no `INSECTS Incremental-Abrupto`, as `3` fases anotadas são réplicas quase idênticas (`r = 0,95` nos sensores), contendo `14` transições internas repetidas por réplica (`44` mudanças reais contra `2` anotadas).
3. **O simulador *offline* acerta extremos, mas subestima o ganho do *fine-tuning*:** nas correlações de Spearman (`0,45` em `Airlines` e `0,43` em `Electricity`), o motor real favorece mais o *fine-tuning* contínuo e penaliza menos políticas que atualizam com frequência do que a aproximação simplificada dos notebooks.
4. **A redução de capacidade do XGBoost (`eta: 0,3→0,1`, `max_depth: 6→3`, `fit_rounds: 100→50`) foi rejeitada nos dois datasets tabulares:** embora reduza erro bruto em `Airlines` (`0,337 → 0,300`), degradou fortemente o *regret* de `ADWIN` (`+109%`), `CARA-T` (`0,000 → 0,400`) e `CARA-CT` (`0,000 → 0,096`) em `Airlines`, além de `UPF` (`+527%`) e `CARA-CT` (`+4457%`) em `Electricity`.

---

## 2. Análise Detalhada — `notebooks/drift_airlines.ipynb`

Fonte: [notebooks/drift_airlines.ipynb](../../notebooks/drift_airlines.ipynb). Relacionamento na campanha AWS: [Capítulo 03 — Dataset Airlines](03-Dataset-Airlines.md).

### 2.1 Estrutura Temporal, Sazonalidade e Deriva de Atributos ($P(X)$)
- **Composição do fluxo:** `539.383` voos, `7` atributos (`Airline` com `18` categorias, `Flight` com `6.585`, `AirportFrom` com `293`, `AirportTo` com `293`, `DayOfWeek` `1–7`, `Time`, `Length`), ordenados por `DayOfWeek` + `Time`, totalizando `31` dias consecutivos (`14.279` a `18.585` voos/dia). A janela de referência compreende os `7` primeiros dias (uma semana completa).
- **Deriva univariada ($P(X)$):** apenas `DayOfWeek` supera expressivamente o piso de ruído dentro da referência (`KS/TV média = 0,856`, `máx = 0,881`, `PSI médio = 7,883`, razão **`63,29×`** sobre o piso `0,014`). Todos os demais atributos permanecem próximos ou abaixo do ruído: `Time` (`2,102×`), `Length` (`1,552×`), `Flight` (`1,362×`), `Airline` (`1,031×`), `AirportTo` (`0,446×`) e `AirportFrom` (`0,426×`).
- **Deriva multivariada e controle semanal:** um classificador de domínio contra a semana de referência obtém `AUC = 0,928` com `DayOfWeek`, cai para **`0,514` sem `DayOfWeek`** e para **`0,488` ao comparar o mesmo dia da semana (`j` vs. `j-7`)** (piso de ruído `≈ 0,512`). O agrupamento não supervisionado dos `31` dias em `7` *clusters* reproduz o dia da semana com **Adjusted Rand Index (`ARI`) = `1,00`**, confirmando ausência de deriva real em $P(X)$ além do ciclo semanal.

### 2.2 Deriva de Rótulos ($P(y)$) e Conceito ($P(y \mid X)$)
- **Deriva de rótulos:** a taxa global de atrasos é `44,5%`, mas cresce monotônica e acentuadamente de **`34,5%` na semana 1 para `47,9%` na semana 4** (`+13,4` p.p.). A segmentação binária *offline* após remoção da sazonalidade semanal identifica uma única quebra de nível clara no bloco `98`, correspondente ao **dia `12`**.
- **Matriz de transferência e decomposição:** na matriz entre dias, a AUC média local (diagonal) é **`0,723`** contra **`0,658`** fora da diagonal. O modelo congelado perde em média **`0,053` de AUC** frente ao modelo local; a decomposição por reponderação atribui **`0%` a *covariate shift*** e **`100%` à deriva residual ($P(y \mid X)$)**. O descolamento atinge pico nos **dias `25–27`** (perda até `0,13` AUC), quando aeroportos de Nova York (`EWR`, `LGA`, `JFK`) invertem o sinal de seus coeficientes na regressão logística e a similaridade cosseno dos pesos cai para `~0,2`.

### 2.3 Detectores Online em Malha Fechada (Regressão Logística, blocos de 100)
Retreinamento sobre as últimas `1.500` observações quando disparado:

| Política / Detector | AUC Global | AUC 2ª Metade | Alarmes | Diagnóstico |
| --- | ---: | ---: | ---: | --- |
| `Frozen` | `0,5617` | `0,5021` | `0` | Colapsa para aleatório na segunda metade |
| `Online` (contínuo) | `0,6889` | `0,6787` | `0` | Referência de adaptação contínua |
| `DDM` | `0,6889` | `0,6790` | `10` | Iguala o `Online` com apenas `10` alarmes |
| `Page-Hinkley` | `0,6819` | `0,6678` | `53` | Disparo excessivo com leve perda de AUC |
| `ADWIN` | `0,6856` | `0,6756` | `57` | Alta sensibilidade; `57` alarmes para `1` degrau principal |

### 2.4 Simulação `airlines-upf` e Ajuste de Hiperparâmetros em 2 Etapas
- **Simulação inicial (`linhas 0–45.000` = `8,3%` do fluxo, `15` *batches* = `7` *offline* + `8` *online*, $\alpha = 0{,}30$, *seeds* `42, 43, 44`):**
  - Menor custo simulado: `Periódica · fine-tune histórico` (`total = 2,700`, `regret = -0,058`, `3` promoções).
  - Empate em custo zero-refit (`total = 2,758`, `regret = +0,000`, `0,0` refits): `Frozen`, `DDM · refit`, `DDM · fine-tune`, `UPF`, `CARA-T`, `CARA-CT`, `CARA-P` e `Oracle`.
  - $\alpha$ de *break-even* do `Oracle`: **`0,25`** nas `3` *seeds*.
  - Correlação de Spearman entre o ranqueamento da simulação e a acurácia no motor real (`13` políticas): **`0,45`**.
- **Ajuste em 2 etapas (`4` janelas disjuntas de `45k` linhas em `@45k`, `@194k`, `@344k`, `@494k` × `2` *seeds* = `8` matrizes):**
  - **Adotados na 2ª etapa:** `period: 2 → 6` e `window_batches: 1 → 2` (reduzindo o *regret* de `0,403 → 0,100`, `-75%`), e `ddm_drift: 3,0 → 6,0` (mantendo *regret* `0,000 → 0,000`).
  - **Rejeitados (`manter atual`):** `continuation_rounds: 10 → 5` (barrado por `ADWIN` `0,225 → 0,226`) e XGBoost reduzido (`eta: 0,3 → 0,1`, `max_depth: 6 → 3`, `fit_rounds: 100 → 50`: erro caiu de `0,337 → 0,300`, mas elevou o *regret* de *fine-tuning* em `+28%`, `ADWIN` em `+109%`, `CARA-T` de `0,000 → 0,400` e `CARA-CT` de `0,000 → 0,096`).
  - **Ganho médio de *regret* nas janelas de validação:** $\alpha = 0{,}1$: `0,192 → 0,130` (`-32%`); $\alpha = 0{,}3$: `0,196 → 0,079` (`-60%`); $\alpha = 0{,}7$: `0,461 → 0,234` (`-49%`).

---

## 3. Análise Detalhada — `notebooks/drift_electricity.ipynb`

Fonte: [notebooks/drift_electricity.ipynb](../../notebooks/drift_electricity.ipynb). Relacionamento na campanha AWS: [Capítulo 02 — Dataset Electricity](02-Dataset-Electricity.md).

### 3.1 Artefato de Victoria, Descontinuidades em `date` e Deriva em $P(X)$
- **Fluxo e particionamento:** `45.312` registros em intervalos de `30 min` (`42,5%` classe `UP`), analisados em `20` janelas de `~2.265` observações (referência = `2` primeiras janelas).
- **Artefato crítico de qualidade:** as três variáveis de Victoria (`vicprice`, `vicdemand`, `transfer`) são **constantes até a linha `17.424`** (`38%` do fluxo, cerca de `7` janelas imputadas por um único valor). Além disso, a coluna `date` apresenta **4 grandes saltos** nas linhas `11.471` ($\Delta = 0{,}392$), `29.039` ($\Delta = 0{,}392$), `35.903` ($\Delta = 0{,}083$) e `40.607` ($\Delta = 0{,}096$), revelando **5 segmentos contíguos concatenados**.
- **Deriva univariada ($P(X)$):** mesmo excluindo Victoria, `nswprice` (`KS médio = 0,476`, `máx = 0,903`, `PSI médio = 1,935`, **`10,67×`** o piso `0,045`) e `nswdemand` (`KS médio = 0,244`, `máx = 0,400`, **`6,01×`** o piso `0,041`) exibem deriva real já nas janelas `4–7`; `period` (`KS médio = 0,004`, `0,14×`) atua como controle negativo estável.
- **Deriva multivariada:** o classificador de domínio atinge `AUC = 0,98` com as `6` variáveis (saturando após a linha `17.424`) e **`AUC = 0,94` usando apenas as variáveis de NSW** (`period`, `nswprice`, `nswdemand`; piso `~0,52`), com picos de `0,90–0,99` nas janelas `4–15`. As janelas finais (`17–20`) voltam a se assemelhar às janelas `1–8` (retorno sazonal/de regime de mercado).

### 3.2 Deriva de $P(y)$, $P(y \mid X)$ e Pontos de Mudança
- **Deriva de rótulos:** `P(UP)` oscila entre **`34,8%` e `53,0%`** ao longo das `20` janelas (`39,5%` na referência).
- **Decomposição de conceito:** na matriz de transferência, a AUC média local é **`0,917`** contra **`0,787`** fora da diagonal (`passado→futuro = 0,772`, `futuro→passado = 0,803`). Usando apenas variáveis de NSW fora da referência, o modelo congelado perde **`0,095` de AUC** para o modelo local, sendo **`2%` *covariate shift* e `98%` deriva residual ($P(y \mid X)$)** — com `transfer` invertendo sinal entre a janela `14` (negativo) e a janela `20` (positivo).
- **Segmentação binária *offline* (blocos de `200`):** identifica `8` quebras principais em **`5.800`** (janela 3), **`18.000`** (janela 8, início da variação em Victoria), **`23.400`**, **`26.800`**, **`27.800`**, **`34.600`**, **`36.800`** e **`40.600`** (com `36.8k` e `40.6k` alinhados aos saltos de `date`).

### 3.3 Detectores Online em Malha Fechada e Varredura de Sensibilidade
- **Desempenho global (blocos de 100):** `Frozen` obtém `0,6593` (`0,6371` na 2ª metade, `0` alarmes); `Online` `0,7621` (`0,7383`, `0`); `DDM` **`0,7722`** (`0,7491`, `156` alarmes); `Page-Hinkley` `0,7683` (`0,7306`, `22` alarmes); `ADWIN` **`0,7723`** (`0,7400`, `40` alarmes).
- **Não monotonicidade na sensibilidade:** na varredura paramétrica, configurações menos ruidosas superam as hiper-sensíveis — `DDM` com `min_n=300` (`45` alarmes, `AUC ≈ 0,783`) e `ADWIN` com `δ=0,01` (`53` alarmes, `AUC ≈ 0,780`) atingem o melhor equilíbrio.

### 3.4 Simulação `electricity-upf` e Ajuste de Hiperparâmetros em 2 Etapas
- **Simulação inicial (`linhas 0–30.000` = `66,2%` do fluxo, `15` *batches* = `7` *offline* + `8` *online*, $\alpha = 0{,}30$):**
  - Menor custo simulado: **`DDM · fine-tune`** (`2,635`, *regret* `-0,032`, `7` promoções) e **`ADWIN · fine-tune`** (`2,640`, *regret* `-0,027`, `6` promoções), ambos superando `Oracle` (`2,667`, `1` *refit*).
  - Políticas de custo: `CARA-CT` (`2,685`, *regret* `+0,018`, `1` *refit*), `Frozen` e `UPF` (`2,695`, *regret* `+0,028`, `0` *refits*), `CARA-T` (`2,779`, `0,3` *refits*), `CARA-P` (`3,025`, `2` *refits*), enquanto `ADWIN/DDM refit` chegam a `4,450` (`7` *refits*).
  - $\alpha$ de *break-even* do `Oracle`: **`0,35`** nas `3` *seeds*. Correlação de Spearman com o motor real: **`0,43`**.
- **Ajuste em 2 etapas (`3` janelas da cauda `30.000–45.000`: `b1000`, `b500 #1`, `b500 #2` × `2` *seeds* = `6` matrizes):**
  - **Adotados:** `period: 2 → 4` (*regret* `0,498 → -0,025`), `adwin_delta: 0,002 → 0,0005` (`0,878 → 0,878`), `ddm_drift: 3,0 → 6,0` (`0,875 → 0,006`), `upf_delta: 0,95 → 0,8`, `upf_samples: 100 → 200`, `upf_forecast: 8 → all remaining` e `cara_period: offline → 4` (`0,358 → 0,343`).
  - **Rejeitados:** `cara_tau_cum: offline → 0,8` (elevou *regret* de `0,018 → 0,210`, **`+1100%`**) e XGBoost `eta 0,1 / depth 3 / 50 rounds` (bloqueado por degradação em `ADWIN +18%`, `DDM +22%`, `UPF +527%`, `CARA-T +276%`, `CARA-CT +4457%`).
  - **Ganho médio de *regret* nas janelas de validação:** $\alpha = 0{,}1$: `0,406 → 0,240` (`-41%`); $\alpha = 0{,}3$: `0,682 → 0,316` (`-54%`); $\alpha = 0{,}7$: `1,496 → 0,912` (`-39%`).

---

## 4. Análise Detalhada — `notebooks/drift_insects.ipynb`

Fonte: [notebooks/drift_insects.ipynb](../../notebooks/drift_insects.ipynb). Relacionamento na campanha AWS: [Capítulo 04 — INSECTS Abrupto](04-Dataset-INSECTS-Abrupto.md) e [Capítulo 05 — INSECTS Recorrente](05-Dataset-INSECTS-Recorrente.md).

### 4.1 Descoberta Estrutural: As 3 Réplicas do `INSECTS Incremental-Abrupto`
Ambas as variantes compartilham `33` atributos ópticos de sensores e `6` classes de espécies/sexo (`[2, 3, 4, 5, 11, 12]`; na análise exploratória de deriva usou-se o alvo binário classe `2` vs. demais):
- **`abrupt_imbalanced`:** `355.275` linhas, `P(y=1) = 0,2850`, **`5` mudanças anotadas** (`83.859`, `128.651`, `182.320`, `242.883`, `268.380`; `6` regimes distintos).
- **`incremental_abrupt_imbalanced`:** `452.044` linhas, `P(y=1) = 0,2773`, **`2` mudanças anotadas** (`150.683`, `301.365`; `3` regimes anotados).
- **Achado central:** os `3` regimes anotados do `incremental_abrupt_imbalanced` são **réplicas quase idênticas da mesma sequência ambiental** — a correlação de `P(y)` entre réplicas é **`0,988–0,992`** e a correlação média dos sensores é **`0,95`**. Dentro de cada réplica ocorrem **14 trocas internas de composição de espécies** nas mesmas posições relativas (`4k, 8k, 18k, 22k, 33k, 40k, 54k, 65k, 80k, 99k, 118k, 127k, 137k, 144k`), totalizando **`14 × 3 + 2 = 44` mudanças estruturais reais** no fluxo.

### 4.2 Decomposição Estatística ($P(X)$, $P(y)$, $P(y \mid X)$) e Detectores vs. Verdade Terrestre
- **Deriva univariada e multivariada:**
  - *Abrupto:* deriva moderada distribuída nos `33` sensores (`3/33` com `KS > 0,3`, máximo `KS = 0,34` em `f09`), classificador de domínio até `AUC = 0,86` (piso `~0,51`) e `ARI = 0,44` frente aos `6` regimes anotados.
  - *Incremental-Abrupto:* `0/33` sensores superam `KS > 0,3` entre regimes anotados (`máx KS = 0,01` em `f04`, `ARI = -0,08`) porque as `3` réplicas têm distribuição global idêntica; a deriva ocorre **dentro de cada réplica** (classificador de domínio até `AUC = 0,79` repetindo-se a cada `~150k` amostras).
- **Deriva de rótulos e conceito:**
  - *Abrupto:* `P(y=1)` oscila entre `8,4%` e `48,5%` (`11,7%` no regime 5 vs. `39,7%` no regime 1); o modelo congelado perde **`0,082` de AUC** (**`15%` *covariate shift*, `85%` conceito**), com inversão da relação nas janelas `6–7` do regime 2 (`AUC ~0,3–0,4`).
  - *Incremental-Abrupto:* `P(y=1)` varia entre `12,4%` e `44,3%`; o modelo congelado perde **`0,157` de AUC** (**`12%` *covariate shift*, `88%` conceito**), e o decaimento por defasagem (*lag*) é não monotônico, retornando próximo de zero nos *lags* `7` e `14` devido à periodicidade das réplicas.

| Detector (blocos de `100`, *refit* `1.500`) | Abrupto (`5` mudanças) — AUC / *Recall* / *Prec.* / Alarmes / Atraso | Incr.-Abrupto (`44` estruturais) — AUC / *Recall* / *Prec.* / Alarmes / Atraso |
| --- | --- | --- |
| `Frozen` | `0,8158` / — / — / `0` / — | `0,6645` / — / — / `0` / — |
| `Online` | `0,8698` / — / — / `0` / — | `0,8587` / — / — / `0` / — |
| `DDM` | `0,8698` / `0%` / — / `0` / — | `0,8593` / `20%` / `69%` / `13` / — |
| `Page-Hinkley` | `0,8708` / `60%` / `18%` / `17` / `270` | `0,8598` / `30%` / `52%` / `25` / — |
| `ADWIN` | `0,8706` / `80%` / `25%` / `16` / `532` | **`0,8606`** / **`66%`** / `74%` / `39` / `752` |
| `KS-PCA` (não supervisionado) | — / `80%` (`100%` com $\alpha=10^{-4}$) / `44%` / `9` (`5` FP) / `390` (`381`) | — / `41%` / **`82%`** / `22` / `484` |

*(No `Incremental-Abrupto`, todos os detectores capturam `100%` das `2` fronteiras anotadas entre réplicas; a diferença está na captura das `42` transições internas.)*

### 4.3 Simulação Multiclasse (6 Classes) e Ajuste Cruzado entre Variantes
- **Simulação (`batch = 10.000`, `35` *batches* no Abrupto e `44` no Incremental-Abrupto, $\alpha = 0{,}30$):**
  - *Abrupto:* `Oracle` `9,89` (`1` *refit*, *break-even* $\alpha = 0{,}35$), `Frozen` `9,93` (*regret* `+0,04`), `Periódica FT hist.` `11,50` (`+1,61`), `ADWIN FT` `11,75` (`+1,86`), `DDM FT` `12,05` (`+2,17`), `UPF` `17,70` (`+7,82`, `1/5` mudanças), `CARA-T/CT` `19,83` (`+9,94`, `5/5` + `18` alarmes fora).
  - *Incremental-Abrupto:* `Oracle` `12,85` (`3` *refits*, *break-even* $\alpha = 13{,}00$), `Periódica FT hist.` `14,61` (`+1,76`), `DDM FT` `14,97` (`+2,12`), `ADWIN FT` `15,02` (`+2,17`), `UPF` `18,75` (`+5,91`, `1/2` + `9` fora), `CARA-T/CT` `24,72` (`+11,87`, `2/2` + `35` fora), `Frozen` `26,20` (`+13,35`).
- **Ajuste cruzado em 2 etapas (`Abrupto ↔ Incremental-Abrupto`):**
  - **Para `Abrupto` (calibrado em `Incremental-Abrupto`):** adotados `adwin_delta: 0,002 → 0,0005`, `ddm_drift: 3,0 → 5,0`, `upf_delta: 0,95 → 0,8`, **`upf_forecast: 8 → 2`** (reduzindo o *regret* de `UPF` de **`7,819 → 0,040`**), `cara_tau: 0,01 → 0,2`, `cara_tau_cum: 0,03 → 0,8` e `cara_period: 2 → 4`. Bloqueado `period: 2 → 4` por aumentar o *regret* de *fine-tuning* em `+13%`.
  - **Para `Incremental-Abrupto` (calibrado em `Abrupto`):** adotado **apenas `upf_forecast: 8 → 2`** (*regret* **`5,906 → 3,938`**, `-33%`). A transferência dos parâmetros de `CARA` do fluxo abrupto degradou o *regret* (`11,875 → 13,348`, `+12%` a `+90%`) e foi rejeitada.
  - **Preservação dos perfis `*-streaming`:** mantiveram os *defaults* originais da literatura (MOA/River; Souza et al., 2020) sem *tuning* específico para preservar comparabilidade direta com o estado da arte.

---

[← Voltar ao Índice (README)](README.md) · [Próximo: 01. Metodologia, Protocolo e Cobertura →](01-Metodologia-Protocolo-e-Cobertura.md)
