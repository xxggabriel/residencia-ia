# Benchmark Summary (cara / insects_abrupt_imbalanced)

- Grid bounds: `[4.0202, 398]`

## Regime: `price_grid`

### Metric: `average_accuracy`

| Policy | Mean | Std | Seeds |
| --- | --- | --- | --- |
| adwin | 0.779017 | 0.003485 | 3 |
| cara | 0.722296 | 0.009002 | 3 |
| cara_cumulative | 0.726783 | 0.002129 | 3 |
| cara_periodic | 0.681656 | 0.000178 | 3 |
| ddm | 0.722329 | 0.011059 | 3 |
| frozen | 0.288601 | 0.004156 | 3 |
| markov | 0.600304 | 0.000348 | 3 |
| oracle_staleness | 0.771652 | 0.000813 | 3 |

### Metric: `retrains`

| Policy | Mean | Std | Seeds |
| --- | --- | --- | --- |
| adwin | 25.0 | 1.0 | 3 |
| cara | 19.313131 | 0.804094 | 3 |
| cara_cumulative | 19.090909 | 0.072839 | 3 |
| cara_periodic | 18.373737 | 0.017495 | 3 |
| ddm | 9.333333 | 0.57735 | 3 |
| frozen | 0.0 | 0.0 | 3 |
| markov | 14.40404 | 0.040404 | 3 |
| oracle_staleness | 17.979798 | 0.030303 | 3 |

### Metric: `strategy_cost`

| Policy | Mean | Std | Seeds |
| --- | --- | --- | --- |
| adwin | 8433.149014 | 185.426868 | 3 |
| cara | 7261.503789 | 116.413713 | 3 |
| cara_cumulative | 7239.50827 | 55.518538 | 3 |
| cara_periodic | 8181.027648 | 14.279048 | 3 |
| ddm | 7816.597099 | 225.332866 | 3 |
| frozen | 18810.570817 | 108.333171 | 3 |
| markov | 9982.843676 | 15.114148 | 3 |
| oracle_staleness | 5904.95807 | 5.42109 | 3 |

### Metric: `strategy_scpe`

| Policy | Mean | Std | Seeds |
| --- | --- | --- | --- |
| adwin | 58.49794 | 3.040952 | 3 |
| cara | 19.833402 | 1.493821 | 3 |
| cara_cumulative | 20.259003 | 0.948801 | 3 |
| cara_periodic | 34.828019 | 0.319968 | 3 |
| ddm | 72.002373 | 6.613132 | 3 |
| frozen | 357.42444 | 2.903723 | 3 |
| markov | 57.173671 | 0.344702 | 3 |
| oracle_staleness | 0.0 | 0.0 | 3 |
