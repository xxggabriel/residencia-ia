# 08. Modelagem Financeira e Custos de Infraestrutura na AWS (`us-east-1`)
**Atualização de Modelos de Aprendizado de Máquina sob Deriva de Conceito — Avaliação de Políticas quanto à Qualidade e ao Custo**

[← Capítulo 07: Políticas de Custo e Pareto](07-Politicas-de-Custo-UPF-CARA-e-Pareto.md) · [Índice (README)](README.md) · [Próximo: 09. Alarmes, Latência e Detecção →](09-Alarmes-Latencia-e-Deteccao.md)

---

## 1. Arquitetura Provisionada e Premissas de Precificação (`us-east-1`)

A infraestrutura de execução na AWS é definida nos templates CloudFormation em [infra/cloudformation/root.yaml](../../infra/cloudformation/root.yaml) e módulos auxiliares ([infra/cloudformation/modules/network.yaml](../../infra/cloudformation/modules/network.yaml), [infra/cloudformation/modules/interface-endpoints.yaml](../../infra/cloudformation/modules/interface-endpoints.yaml) e [infra/cloudformation/modules/execution.yaml](../../infra/cloudformation/modules/execution.yaml)). Cada trajetória é executada como uma tarefa isolada no AWS Batch sobre **AWS Fargate (`Linux/x86_64`)** com a definição `continual-bench-benchmark:56/:57` (**1 vCPU**, **2 GiB RAM**, **50 GiB** de armazenamento efêmero, `AssignPublicIp: DISABLED`, *retry* até 5 tentativas com *checkpoint* a cada `30 s`).

### 1.1 Camadas de Custo na Região `us-east-1`

1. **Computação Fargate (`1 vCPU`, `2 GiB RAM`, `50 GiB` efêmero):**
   - **On-Demand (`FARGATE`):**
     - `vCPU`: `1 × \$0,04048/h` = `\$0,040480/h` (`76,8%` da taxa horária)
     - `Memória (2 GiB)`: `2 × \$0,004445/h` = `\$0,008890/h` (`16,9%`)
     - `Armazenamento efêmero (> 20 GiB gratuitos)`: `(50 − 20) × \$0,000111/h` = `\$0,003330/h` (`6,3%`)
     - **Taxa horária total On-Demand:** **`\$0,052700/h`** (`\$0,00001464/s`).
   - **Fargate Spot (`FARGATE_SPOT`, padrão de produção em `root.yaml`):** desconto aproximado de `70%` sobre vCPU e memória (`0,30 × (\$0,04048 + \$0,00889) + \$0,00333`), resultando em **`\$0,018141/h`** (`\$0,00000504/s` — redução de **`65,6%`** na taxa horária de computação).
   - **Piso mínimo de faturamento de 60 segundos:** a AWS cobra no mínimo `1` minuto por tarefa Fargate (`\$0,878` por `1.000` tarefas On-Demand; `\$0,302` por `1.000` tarefas Spot). Todas as execuções de `Electricity`, `Airlines` e `frozen` no INSECTS (`1,07–48,01 s`) atingem esse piso quando rodam isoladas por contêiner.
2. **VPC Privada e Interface Endpoints PrivateLink (`network.yaml` + `interface-endpoints.yaml`):**
   - **NAT Gateway:** **`\$0,00`** (VPC 100% privada, sem Internet Gateway ou NAT).
   - **S3 Gateway Endpoint:** **`\$0,00/h` e `\$0,00/GB`** (roteia tráfego S3 e camadas da imagem ECR via bucket regional `starport-layer-bucket` sem custo).
   - **Interface VPC Endpoints (PrivateLink):** `3` *endpoints* base (`ecr.api`, `ecr.dkr`, `logs`) em `1 AZ` (`\$0,01/h × 3 = \$0,03/h`, amortizados sobre o teto `MaxVcpus = 64` tarefas paralelas → `\$0,000469/h` por tarefa) **+** processamento de dados do *pull* do manifesto/metadados da imagem ECR (`319.004.773 bytes = 0,2971 GB` a `\$0,01/GB` = **`\$2,971` / 1.000 execuções**). *(Nota: se `EnableModelRegistry=true` e `EnableMlflowTracking=true` estiverem ativos em `root.yaml`, somam-se `2` endpoints SageMaker adicionais durante a janela da campanha).*
3. **Armazenamento e Requisições S3 / ECR:**
   - **S3 Standard (`\$0,023/GB-mês`):** retenção por 1 mês dos artefatos reais gerados (`s3_output_bytes` de `origem.ndjson`: `~72–83 KB` em `Electricity`/`Airlines`; `~487 KB–1,69 MB` no INSECTS) **+** `9–10` requisições `PUT` (`\$0,005/1k`) e `3` `GET` (`\$0,0004/1k`) = **`\$0,048` a `\$0,110` / 1.000 execuções**.
   - **Repositório ECR (custo fixo mensal):** `0,2971 GB × \$0,10/GB-mês = \$0,030/mês`.
4. **Observabilidade e Orquestração:**
   - **CloudWatch Logs (`14` dias de retenção):** `~50 KB/run` (`\$0,50/GB` ingestão + `\$0,03/GB-mês` armazenamento = `\$0,025` / 1.000 execuções).
   - **AWS Step Functions Standard:** `~10` transições de estado por execução a `\$0,025/1k` = `\$0,250` / 1.000 execuções. Total combinado CW + Orquestração = **`\$0,275` / 1.000 execuções**.

---

## 2. Custos Fargate Proporcionais vs. Faturados (Piso 60 s) para XGBoost

A tabela abaixo contrasta o **tempo *wall-clock***, o **custo Fargate On-Demand proporcional puro** (`wall_seconds × \$0,0527/3600 × 1.000`) e o **custo Fargate com piso de 60 s** por `1.000` execuções em todos os datasets:

| Política | Electricity (`s` / Prop. / Min60) | Airlines (`s` / Prop. / Min60) | INSECTS Abrupto (`s` / Prop. / Min60) | INSECTS Recorrente (`s` / Prop. / Min60) |
| --- | :---: | :---: | :---: | :---: |
| `frozen` | 1,07s / \$0,016 / **\$0,88** | 1,18s / \$0,017 / **\$0,88** | 43,57s / \$0,64 / **\$0,88** | 46,74s / \$0,68 / **\$0,88** |
| `periodic_finetune_recent` | 1,63s / \$0,024 / \$0,88 | 2,24s / \$0,033 / \$0,88 | 207,74s / \$3,04 / \$3,04 | 209,51s / \$3,07 / **\$3,07** |
| `ddm_finetune` | 1,60s / \$0,023 / \$0,88 | 1,66s / \$0,024 / \$0,88 | 115,48s / \$1,69 / **\$1,69** | 253,17s / \$3,71 / \$3,71 |
| `periodic_refit_recent` | 1,66s / \$0,024 / \$0,88 | 2,25s / \$0,033 / \$0,88 | 200,94s / \$2,94 / \$2,94 | 306,36s / \$4,48 / **\$4,48** |
| `adwin_finetune` | 1,97s / \$0,029 / \$0,88 | 2,10s / \$0,031 / \$0,88 | 124,65s / \$1,82 / **\$1,82** | 328,57s / \$4,81 / \$4,81 |
| `cara_cumulative` | 2,38s / \$0,035 / \$0,88 | 4,42s / \$0,065 / \$0,88 | 274,11s / \$4,01 / **\$4,01** | 379,61s / \$5,56 / **\$5,56** |
| `cara` | 2,31s / \$0,034 / \$0,88 | 3,93s / \$0,058 / \$0,88 | 305,61s / \$4,47 / \$4,47 | 535,08s / \$7,83 / \$7,83 |
| `cara_periodic` | 2,19s / \$0,032 / \$0,88 | 4,31s / \$0,063 / \$0,88 | 314,81s / \$4,61 / \$4,61 | 543,16s / \$7,95 / \$7,95 |
| `periodic_finetune_history` | 2,35s / \$0,034 / \$0,88 | 2,67s / \$0,039 / \$0,88 | 268,28s / \$3,93 / \$3,93 | 555,98s / \$8,14 / \$8,14 |
| `periodic_refit_history` | 1,83s / \$0,027 / \$0,88 | 3,26s / \$0,048 / \$0,88 | 500,14s / \$7,32 / \$7,32 | 659,71s / \$9,66 / \$9,66 |
| `ddm_refit` | 3,24s / \$0,047 / \$0,88 | 2,33s / \$0,034 / \$0,88 | 276,24s / \$4,04 / \$4,04 | 748,07s / \$10,95 / \$10,95 |
| `upf` | 3,60s / \$0,053 / \$0,88 | 5,38s / \$0,079 / \$0,88 | 284,37s / \$4,16 / \$4,16 | 776,52s / \$11,37 / \$11,37 |
| `adwin_refit` | 2,88s / \$0,042 / \$0,88 | 2,68s / \$0,039 / \$0,88 | 343,41s / \$5,03 / \$5,03 | 1.322,46s / \$19,36 / **\$19,36** |

![Estimativa de Custo AWS Fargate On-Demand](plot/custo-aws-fargate-ondemand.png)

---

## 3. Decomposição Completa da Infraestrutura (Todos os Modelos, On-Demand vs. Spot)

A tabela abaixo consolida **todas as quatro camadas de custo** (Fargate com piso de 60 s, VPC PrivateLink, S3 1 mês + requisições e CloudWatch + Step Functions) em **USD por 1.000 execuções**:

| Dataset · Modelo · Política | Fargate On-Demand | VPC PrivateLink | S3 (1 mês + Reqs) | CW + Orquestr. | **Total On-Demand** | **Total Spot** | Economia Spot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Electricity` · `xgboost` · Todas (13 pol.) | \$0,88 | \$2,98 | \$0,05 | \$0,28 | **\$4,18** | **\$3,60** | -13,8% |
| `Airlines` · `xgboost` · Todas (13 pol.) | \$0,88 | \$2,98 | \$0,05 | \$0,28 | **\$4,18** | **\$3,60** | -13,8% |
| `INSECTS Abrupto` · `xgboost` · `frozen` | \$0,88 | \$2,98 | \$0,05 | \$0,28 | **\$4,18** | **\$3,61** | -13,8% |
| `INSECTS Abrupto` · `xgboost` · `ddm_finetune` | \$1,69 | \$2,99 | \$0,06 | \$0,28 | **\$5,01** | **\$3,90** | -22,2% |
| `INSECTS Abrupto` · `xgboost` · `adwin_finetune` | \$1,82 | \$2,99 | \$0,06 | \$0,28 | **\$5,14** | **\$3,95** | -23,3% |
| `INSECTS Abrupto` · `xgboost` · `periodic_refit_recent` | \$2,94 | \$3,00 | \$0,06 | \$0,28 | **\$6,27** | **\$4,34** | -30,8% |
| `INSECTS Abrupto` · `xgboost` · `cara_cumulative` | \$4,01 | \$3,01 | \$0,06 | \$0,28 | **\$7,36** | **\$4,72** | -35,8% |
| `INSECTS Abrupto` · `xgboost` · `adwin_refit` | \$5,03 | \$3,02 | \$0,06 | \$0,28 | **\$8,37** | **\$5,08** | -39,4% |
| `INSECTS Abrupto` · `xgboost` · `periodic_refit_history` | \$7,32 | \$3,04 | \$0,06 | \$0,28 | **\$10,69** | **\$5,89** | -44,9% |
| `INSECTS Abrupto` · `rf` · `cara` / `ddm_refit` | \$5,64 / \$10,19 | \$3,02 / \$3,06 | \$0,06 / \$0,05 | \$0,28 | **\$9,00 / \$13,58** | **\$5,30 / \$6,90** | -41% / -49% |
| `INSECTS Abrupto` · `hoeffding` · `online` | \$32,86 | \$3,26 | \$0,09 | \$0,28 | **\$36,50** | **\$14,94** | -59,1% |
| `INSECTS Abrupto` · `naive_bayes` · `online` | \$70,01 | \$3,59 | \$0,09 | \$0,28 | **\$73,97** | **\$28,06** | -62,1% |
| `INSECTS Abrupto` · `leveraging_bagging` · `online` | \$173,71 | \$4,52 | \$0,09 | \$0,28 | **\$178,60** | **\$64,68** | -63,8% |
| `INSECTS Recorrente` · `xgboost` · `frozen` | \$0,88 | \$2,98 | \$0,05 | \$0,28 | **\$4,19** | **\$3,61** | -13,8% |
| `INSECTS Recorrente` · `xgboost` · `periodic_finetune_recent` | \$3,07 | \$3,00 | \$0,06 | \$0,28 | **\$6,40** | **\$4,39** | -31,4% |
| `INSECTS Recorrente` · `xgboost` · `periodic_refit_recent` | \$4,48 | \$3,01 | \$0,06 | \$0,28 | **\$7,83** | **\$4,89** | -37,6% |
| `INSECTS Recorrente` · `xgboost` · `cara_cumulative` | \$5,56 | \$3,02 | \$0,07 | \$0,28 | **\$8,92** | **\$5,28** | **-40,9%** |
| `INSECTS Recorrente` · `xgboost` · `ddm_refit` | \$10,95 | \$3,07 | \$0,06 | \$0,28 | **\$14,35** | **\$7,17** | -50,0% |
| `INSECTS Recorrente` · `xgboost` · `adwin_refit` | \$19,36 | \$3,14 | \$0,06 | \$0,28 | **\$22,84** | **\$10,15** | -55,6% |
| `INSECTS Recorrente` · `rf` · `cara` / `upf` | \$7,44 / \$8,35 | \$3,04 / \$3,05 | \$0,07 | \$0,28 | **\$10,81 / \$11,74** | **\$5,94 / \$6,26** | -45% / -47% |
| `INSECTS Recorrente` · `hoeffding` · `online` | \$62,31 | \$3,53 | \$0,11 | \$0,28 | **\$66,22** | **\$25,36** | -61,7% |
| `INSECTS Recorrente` · `naive_bayes` · `online` | \$78,19 | \$3,67 | \$0,11 | \$0,28 | **\$82,24** | **\$30,97** | **-62,3%** |

### Principais Implicações de Arquitetura e FinOps
1. **Dominância do *cold start* PrivateLink em tarefas curtas (`Electricity`, `Airlines`):** quando a tarefa dura menos de `60 s`, o processamento de dados do *pull* ECR via PrivateLink (`\$2,97/1k`) e o piso mínimo de 1 minuto (`\$0,88/1k`) respondem por **`92%` do custo total (`\$4,18/1k` On-Demand; `\$3,60/1k` Spot)**, equalizando financeiramente todas as políticas. Nessa faixa, agrupar múltiplas execuções por contêiner ou manter *workers* quentes reduz em até **95%** o custo por trajetória.
2. **Vantagem financeira de `cara_cumulative` em fluxos longos:** no `INSECTS Recorrente`, **`xgboost · cara_cumulative`** entrega o maior F1 Macro (`0,5666`) custando **`\$8,92/1k` On-Demand (`\$5,28/1k` Spot)** — **`2,56×` mais barato** que `xgboost · adwin_refit` (`\$22,84/1k`) e **`7,4–9,2×` mais barato** que modelos *streaming* por evento (`hoeffding` `\$66,22/1k`; `naive_bayes` `\$82,24/1k`).
3. **Alavancagem do `FARGATE_SPOT`:** a adoção da capacidade Spot configurada em `root.yaml` (com *checkpoint* de 30 s) reduz a fatura total de infraestrutura em **41% a 64%** nas execuções pesadas.

![Custo Completo de Infraestrutura AWS](plot/custo-infra-completa-aws.png)
