# Benchmark Summary (cara / airlines)

- Grid bounds: `[5.47475, 542]`

## Regime: `price_grid`

### Metric: `average_accuracy`

| Policy | Mean | Std | Seeds |
| --- | --- | --- | --- |
| adwin | 0.621076 | 0.001296 | 3 |
| cara | 0.607279 | 0.00169 | 3 |
| cara_cumulative | 0.610491 | 0.000759 | 3 |
| cara_periodic | 0.607165 | 0.001114 | 3 |
| ddm | 0.608526 | 0.002671 | 3 |
| frozen | 0.536186 | 0.001149 | 3 |
| markov | 0.590183 | 0.001138 | 3 |
| oracle_staleness | 0.628964 | 0.00167 | 3 |

### Metric: `retrains`

| Policy | Mean | Std | Seeds |
| --- | --- | --- | --- |
| adwin | 22.333333 | 0.57735 | 3 |
| cara | 30.531987 | 0.283249 | 3 |
| cara_cumulative | 29.013468 | 0.490948 | 3 |
| cara_periodic | 27.367003 | 0.460825 | 3 |
| ddm | 5.333333 | 4.163332 | 3 |
| frozen | 0.0 | 0.0 | 3 |
| markov | 26.845118 | 0.127102 | 3 |
| oracle_staleness | 29.289562 | 0.040823 | 3 |

### Metric: `strategy_cost`

| Policy | Mean | Std | Seeds |
| --- | --- | --- | --- |
| adwin | 16967.323947 | 93.486541 | 3 |
| cara | 13734.700422 | 56.469839 | 3 |
| cara_cumulative | 13643.227111 | 24.652931 | 3 |
| cara_periodic | 13700.313633 | 42.973925 | 3 |
| ddm | 16267.846874 | 167.252845 | 3 |
| frozen | 18921.290199 | 73.458319 | 3 |
| markov | 14192.268814 | 38.260748 | 3 |
| oracle_staleness | 12892.929521 | 14.708924 | 3 |

### Metric: `strategy_scpe`

| Policy | Mean | Std | Seeds |
| --- | --- | --- | --- |
| adwin | 96.773657 | 2.215187 | 3 |
| cara | 5.198548 | 0.431475 | 3 |
| cara_cumulative | 4.70344 | 0.222819 | 3 |
| cara_periodic | 5.109276 | 0.364634 | 3 |
| ddm | 119.887957 | 6.490691 | 3 |
| frozen | 168.146642 | 1.120479 | 3 |
| markov | 8.043823 | 0.321355 | 3 |
| oracle_staleness | 0.0 | 0.0 | 3 |
