# Benchmark Summary (cara / electricity)

- Grid bounds: `[0.747475, 74]`

## Regime: `price_grid`

### Metric: `average_accuracy`

| Policy | Mean | Std | Seeds |
| --- | --- | --- | --- |
| adwin | 0.733827 | 0.007614 | 3 |
| cara | 0.695886 | 0.02509 | 3 |
| cara_cumulative | 0.67594 | 0.004044 | 3 |
| cara_periodic | 0.696598 | 0.000647 | 3 |
| ddm | 0.723654 | 0.026263 | 3 |
| frozen | 0.619951 | 0.012 | 3 |
| markov | 0.627978 | 0.011325 | 3 |
| oracle_staleness | 0.732955 | 0.008252 | 3 |

### Metric: `retrains`

| Policy | Mean | Std | Seeds |
| --- | --- | --- | --- |
| adwin | 17.666667 | 2.309401 | 3 |
| cara | 2.343434 | 0.389773 | 3 |
| cara_cumulative | 5.23569 | 0.67619 | 3 |
| cara_periodic | 7.585859 | 0.105458 | 3 |
| ddm | 9.0 | 1.732051 | 3 |
| frozen | 0.0 | 0.0 | 3 |
| markov | 1.393939 | 0.010101 | 3 |
| oracle_staleness | 2.316498 | 0.082268 | 3 |

### Metric: `strategy_cost`

| Policy | Mean | Std | Seeds |
| --- | --- | --- | --- |
| adwin | 795.729487 | 81.772218 | 3 |
| cara | 218.408907 | 3.065158 | 3 |
| cara_cumulative | 304.382628 | 31.708445 | 3 |
| cara_periodic | 338.331304 | 2.758293 | 3 |
| ddm | 481.286944 | 46.960165 | 3 |
| frozen | 239.095855 | 5.774213 | 3 |
| markov | 233.354729 | 5.494386 | 3 |
| oracle_staleness | 204.394659 | 0.713946 | 3 |

### Metric: `strategy_scpe`

| Policy | Mean | Std | Seeds |
| --- | --- | --- | --- |
| adwin | 262.271529 | 35.051708 | 3 |
| cara | 7.825702 | 1.411868 | 3 |
| cara_cumulative | 48.543795 | 14.268504 | 3 |
| cara_periodic | 63.270465 | 1.66322 | 3 |
| ddm | 123.044375 | 19.352758 | 3 |
| frozen | 22.728464 | 2.961068 | 3 |
| markov | 16.299256 | 2.609954 | 3 |
| oracle_staleness | 0.0 | 0.0 | 3 |
