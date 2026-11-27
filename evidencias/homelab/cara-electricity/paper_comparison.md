# Paper Comparison (cara_2024 / electricity)

| Policy | Metric | Regime | Observed (Mean +/- Std) | Published | Abs Diff | Rel Diff (%) |
| --- | --- | --- | --- | --- | --- | --- |
| cara | strategy_scpe | price_grid | 7.825702 +/- 1.411868 | 8.32 | -0.494298 | -5.9411% |
| cara | average_accuracy | price_grid | 0.695886 +/- 0.02509 | 0.68 | 0.015886 | 2.3362% |
| cara | retrains | price_grid | 2.343434 +/- 0.389773 | 2.39 | -0.046566 | -1.9484% |
| cara_cumulative | strategy_scpe | price_grid | 48.543795 +/- 14.268504 | 40.32 | 8.223795 | 20.3963% |
| cara_cumulative | average_accuracy | price_grid | 0.67594 +/- 0.004044 | 0.69 | -0.01406 | -2.0377% |
| cara_cumulative | retrains | price_grid | 5.23569 +/- 0.67619 | 5.08 | 0.15569 | 3.0648% |
| cara_periodic | strategy_scpe | price_grid | 63.270465 +/- 1.66322 | 64.07 | -0.799535 | -1.2479% |
| cara_periodic | average_accuracy | price_grid | 0.696598 +/- 0.000647 | 0.7 | -0.003402 | -0.4861% |
| cara_periodic | retrains | price_grid | 7.585859 +/- 0.105458 | 7.83 | -0.244141 | -3.118% |
| oracle_staleness | average_accuracy | price_grid | 0.732955 +/- 0.008252 | 0.71 | 0.022955 | 3.2331% |
| oracle_staleness | retrains | price_grid | 2.316498 +/- 0.082268 | 2.36 | -0.043502 | -1.8433% |
| frozen | strategy_scpe | price_grid | 22.728464 +/- 2.961068 | 17.08 | 5.648464 | 33.0706% |
| frozen | average_accuracy | price_grid | 0.619951 +/- 0.012 | 0.64 | -0.020049 | -3.1327% |
| frozen | retrains | price_grid | 0.0 +/- 0.0 | 0.0 | 0.0 | N/A |
| markov | strategy_scpe | price_grid | 16.299256 +/- 2.609954 | 11.01 | 5.289256 | 48.0405% |
| markov | average_accuracy | price_grid | 0.627978 +/- 0.011325 | 0.64 | -0.012022 | -1.8785% |
| markov | retrains | price_grid | 1.393939 +/- 0.010101 | 1.53 | -0.136061 | -8.8929% |
| adwin | strategy_scpe | price_grid | 262.271529 +/- 35.051708 | 285.78 | -23.508471 | -8.2261% |
| adwin | average_accuracy | price_grid | 0.733827 +/- 0.007614 | 0.72 | 0.013827 | 1.9204% |
| adwin | retrains | price_grid | 17.666667 +/- 2.309401 | 20.0 | -2.333333 | -11.6667% |
| ddm | strategy_scpe | price_grid | 123.044375 +/- 19.352758 | 156.55 | -33.505625 | -21.4025% |
| ddm | average_accuracy | price_grid | 0.723654 +/- 0.026263 | 0.73 | -0.006346 | -0.8693% |
| ddm | retrains | price_grid | 9.0 +/- 1.732051 | 11.6 | -2.6 | -22.4138% |
