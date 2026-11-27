# Relatório Consolidado — CARA / airlines

| Política | Regime | Métrica | Observado (Média ± DP) | Seeds | Paper | Abs Diff | Rel Diff (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `adwin` | `price_grid` | `average_accuracy` | 0.6211 ± 0.0013 | 3 | 0.62 | 0.001076 | 0.1736% |
| `cara` | `price_grid` | `average_accuracy` | 0.6073 ± 0.0017 | 3 | 0.6 | 0.007279 | 1.2132% |
| `cara_cumulative` | `price_grid` | `average_accuracy` | 0.6105 ± 0.0008 | 3 | 0.6 | 0.010491 | 1.7486% |
| `cara_periodic` | `price_grid` | `average_accuracy` | 0.6072 ± 0.0011 | 3 | 0.6 | 0.007165 | 1.1941% |
| `ddm` | `price_grid` | `average_accuracy` | 0.6085 ± 0.0027 | 3 | 0.6 | 0.008526 | 1.421% |
| `frozen` | `price_grid` | `average_accuracy` | 0.5362 ± 0.0011 | 3 | 0.54 | -0.003814 | -0.7062% |
| `markov` | `price_grid` | `average_accuracy` | 0.5902 ± 0.0011 | 3 | 0.58 | 0.010183 | 1.7557% |
| `oracle_staleness` | `price_grid` | `average_accuracy` | 0.6290 ± 0.0017 | 3 | 0.62 | 0.008964 | 1.4458% |
| `adwin` | `price_grid` | `retrains` | 22.3333 ± 0.5774 | 3 | 24.0 | -1.666667 | -6.9444% |
| `cara` | `price_grid` | `retrains` | 30.5320 ± 0.2832 | 3 | 27.69 | 2.841987 | 10.2636% |
| `cara_cumulative` | `price_grid` | `retrains` | 29.0135 ± 0.4909 | 3 | 25.29 | 3.723468 | 14.7231% |
| `cara_periodic` | `price_grid` | `retrains` | 27.3670 ± 0.4608 | 3 | 24.43 | 2.937003 | 12.0221% |
| `ddm` | `price_grid` | `retrains` | 5.3333 ± 4.1633 | 3 | 10.6 | -5.266667 | -49.6855% |
| `frozen` | `price_grid` | `retrains` | 0.0000 ± 0.0000 | 3 | 0.0 | 0.0 | — |
| `markov` | `price_grid` | `retrains` | 26.8451 ± 0.1271 | 3 | 23.12 | 3.725118 | 16.1121% |
| `oracle_staleness` | `price_grid` | `retrains` | 29.2896 ± 0.0408 | 3 | 25.23 | 4.059562 | 16.0902% |
| `adwin` | `price_grid` | `strategy_cost` | 16967.3239 ± 93.4865 | 3 | — | — | — |
| `cara` | `price_grid` | `strategy_cost` | 13734.7004 ± 56.4698 | 3 | — | — | — |
| `cara_cumulative` | `price_grid` | `strategy_cost` | 13643.2271 ± 24.6529 | 3 | — | — | — |
| `cara_periodic` | `price_grid` | `strategy_cost` | 13700.3136 ± 42.9739 | 3 | — | — | — |
| `ddm` | `price_grid` | `strategy_cost` | 16267.8469 ± 167.2528 | 3 | — | — | — |
| `frozen` | `price_grid` | `strategy_cost` | 18921.2902 ± 73.4583 | 3 | — | — | — |
| `markov` | `price_grid` | `strategy_cost` | 14192.2688 ± 38.2607 | 3 | — | — | — |
| `oracle_staleness` | `price_grid` | `strategy_cost` | 12892.9295 ± 14.7089 | 3 | — | — | — |
| `adwin` | `price_grid` | `strategy_scpe` | 96.7737 ± 2.2152 | 3 | 86.41 | 10.363657 | 11.9936% |
| `cara` | `price_grid` | `strategy_scpe` | 5.1985 ± 0.4315 | 3 | 6.11 | -0.911452 | -14.9174% |
| `cara_cumulative` | `price_grid` | `strategy_scpe` | 4.7034 ± 0.2228 | 3 | 5.48 | -0.77656 | -14.1708% |
| `cara_periodic` | `price_grid` | `strategy_scpe` | 5.1093 ± 0.3646 | 3 | 5.45 | -0.340724 | -6.2518% |
| `ddm` | `price_grid` | `strategy_scpe` | 119.8880 ± 6.4907 | 3 | 99.95 | 19.937957 | 19.9479% |
| `frozen` | `price_grid` | `strategy_scpe` | 168.1466 ± 1.1205 | 3 | 141.13 | 27.016642 | 19.1431% |
| `markov` | `price_grid` | `strategy_scpe` | 8.0438 ± 0.3214 | 3 | 8.99 | -0.946177 | -10.5248% |
| `oracle_staleness` | `price_grid` | `strategy_scpe` | 0.0000 ± 0.0000 | 3 | — | — | — |
