# Benchmark Summary (cara / insects_incremental_abrupt_reoccurring_imbalanced)

- Grid bounds: `[45.0303, 4458]`

## Regime: `price_grid`

### Metric: `average_accuracy`

| Policy | Mean | Std | Seeds |
| --- | --- | --- | --- |
| adwin | 0.725447 | 0.002758 | 3 |
| cara | 0.592608 | 0.00238 | 3 |
| cara_cumulative | 0.64195 | 0.001013 | 3 |
| cara_periodic | 0.658371 | 0.000298 | 3 |
| ddm | 0.706283 | 0.003142 | 3 |
| frozen | 0.677375 | 0.000737 | 3 |
| markov | 0.674396 | 0.000815 | 3 |
| oracle_staleness | 0.682268 | 0.000525 | 3 |

### Metric: `retrains`

| Policy | Mean | Std | Seeds |
| --- | --- | --- | --- |
| adwin | 35.666667 | 4.163332 | 3 |
| cara | 7.087542 | 0.207583 | 3 |
| cara_cumulative | 7.090909 | 0.078891 | 3 |
| cara_periodic | 7.969697 | 0.017495 | 3 |
| ddm | 17.0 | 1.732051 | 3 |
| frozen | 0.0 | 0.0 | 3 |
| markov | 1.747475 | 0.017495 | 3 |
| oracle_staleness | 2.030303 | 0.017495 | 3 |

### Metric: `strategy_cost`

| Policy | Mean | Std | Seeds |
| --- | --- | --- | --- |
| adwin | 87008.831784 | 9000.625531 | 3 |
| cara | 25272.720302 | 362.984382 | 3 |
| cara_cumulative | 22907.172193 | 163.219917 | 3 |
| cara_periodic | 23398.10498 | 15.888679 | 3 |
| ddm | 46568.248375 | 2390.749104 | 3 |
| frozen | 13015.825484 | 19.165917 | 3 |
| markov | 13028.84678 | 20.322554 | 3 |
| oracle_staleness | 12816.443224 | 16.250403 | 3 |

### Metric: `strategy_scpe`

| Policy | Mean | Std | Seeds |
| --- | --- | --- | --- |
| adwin | 541.317638 | 65.301506 | 3 |
| cara | 91.71647 | 2.490294 | 3 |
| cara_cumulative | 75.079241 | 1.128899 | 3 |
| cara_periodic | 79.809259 | 0.316534 | 3 |
| ddm | 246.699437 | 17.720637 | 3 |
| frozen | 3.801466 | 0.035929 | 3 |
| markov | 2.052486 | 0.040964 | 3 |
| oracle_staleness | 0.0 | 0.0 | 3 |
