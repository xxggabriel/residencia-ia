# Paper Comparison (cara_2024 / airlines)

| Policy | Metric | Regime | Observed (Mean +/- Std) | Published | Abs Diff | Rel Diff (%) |
| --- | --- | --- | --- | --- | --- | --- |
| cara | strategy_scpe | price_grid | 5.198548 +/- 0.431475 | 6.11 | -0.911452 | -14.9174% |
| cara | average_accuracy | price_grid | 0.607279 +/- 0.00169 | 0.6 | 0.007279 | 1.2132% |
| cara | retrains | price_grid | 30.531987 +/- 0.283249 | 27.69 | 2.841987 | 10.2636% |
| cara_cumulative | strategy_scpe | price_grid | 4.70344 +/- 0.222819 | 5.48 | -0.77656 | -14.1708% |
| cara_cumulative | average_accuracy | price_grid | 0.610491 +/- 0.000759 | 0.6 | 0.010491 | 1.7486% |
| cara_cumulative | retrains | price_grid | 29.013468 +/- 0.490948 | 25.29 | 3.723468 | 14.7231% |
| cara_periodic | strategy_scpe | price_grid | 5.109276 +/- 0.364634 | 5.45 | -0.340724 | -6.2518% |
| cara_periodic | average_accuracy | price_grid | 0.607165 +/- 0.001114 | 0.6 | 0.007165 | 1.1941% |
| cara_periodic | retrains | price_grid | 27.367003 +/- 0.460825 | 24.43 | 2.937003 | 12.0221% |
| oracle_staleness | average_accuracy | price_grid | 0.628964 +/- 0.00167 | 0.62 | 0.008964 | 1.4458% |
| oracle_staleness | retrains | price_grid | 29.289562 +/- 0.040823 | 25.23 | 4.059562 | 16.0902% |
| frozen | strategy_scpe | price_grid | 168.146642 +/- 1.120479 | 141.13 | 27.016642 | 19.1431% |
| frozen | average_accuracy | price_grid | 0.536186 +/- 0.001149 | 0.54 | -0.003814 | -0.7062% |
| frozen | retrains | price_grid | 0.0 +/- 0.0 | 0.0 | 0.0 | N/A |
| markov | strategy_scpe | price_grid | 8.043823 +/- 0.321355 | 8.99 | -0.946177 | -10.5248% |
| markov | average_accuracy | price_grid | 0.590183 +/- 0.001138 | 0.58 | 0.010183 | 1.7557% |
| markov | retrains | price_grid | 26.845118 +/- 0.127102 | 23.12 | 3.725118 | 16.1121% |
| adwin | strategy_scpe | price_grid | 96.773657 +/- 2.215187 | 86.41 | 10.363657 | 11.9936% |
| adwin | average_accuracy | price_grid | 0.621076 +/- 0.001296 | 0.62 | 0.001076 | 0.1736% |
| adwin | retrains | price_grid | 22.333333 +/- 0.57735 | 24.0 | -1.666667 | -6.9444% |
| ddm | strategy_scpe | price_grid | 119.887957 +/- 6.490691 | 99.95 | 19.937957 | 19.9479% |
| ddm | average_accuracy | price_grid | 0.608526 +/- 0.002671 | 0.6 | 0.008526 | 1.421% |
| ddm | retrains | price_grid | 5.333333 +/- 4.163332 | 10.6 | -5.266667 | -49.6855% |
