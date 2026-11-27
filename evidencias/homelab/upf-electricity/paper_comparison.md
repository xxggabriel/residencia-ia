# Paper Comparison (upf_2025 / electricity)

| Policy | Metric | Regime | Observed (Mean +/- Std) | Published | Abs Diff | Rel Diff (%) |
| --- | --- | --- | --- | --- | --- | --- |
| upf | combined_cost_auc | price_grid | 2.866471 +/- 0.106345 | 2.5782 | 0.288271 | 11.1811% |
| cara | combined_cost_auc | price_grid | 2.900463 +/- 0.111471 | 2.7198 | 0.180663 | 6.6425% |
| cara_cumulative | combined_cost_auc | price_grid | 2.900463 +/- 0.111471 | 2.7147 | 0.185763 | 6.8429% |
| cara_periodic | combined_cost_auc | price_grid | 3.210972 +/- 0.157682 | 2.8986 | 0.312372 | 10.7767% |
| oracle | combined_cost_auc | price_grid | 2.675622 +/- 0.025205 | 2.4217 | 0.253922 | 10.4853% |
| adwin_5 | combined_cost_auc | price_grid | 3.126667 +/- 0.279892 | 2.8099 | 0.316767 | 11.2732% |
| adwin_50 | combined_cost_auc | price_grid | 3.634167 +/- 0.439391 | 2.8131 | 0.821067 | 29.1873% |
| fhddm_5 | combined_cost_auc | price_grid | 3.244167 +/- 0.150714 | 3.1525 | 0.091667 | 2.9077% |
| fhddm_50 | combined_cost_auc | price_grid | 3.608333 +/- 0.137029 | 3.4037 | 0.204633 | 6.0121% |
| kswin_5 | combined_cost_auc | price_grid | 3.338333 +/- 0.156531 | 3.8979 | -0.559567 | -14.3556% |
| kswin_50 | combined_cost_auc | price_grid | 3.724167 +/- 0.069836 | 4.0521 | -0.327933 | -8.0929% |
| upf | cost | low | 2.656667 +/- 0.122381 | 2.24 +/- 0.17 | 0.416667 | 18.6012% |
| upf | retrains | low | 1.666667 +/- 0.57735 | 2.5 +/- 0.67 | -0.833333 | -33.3333% |
| upf | average_accuracy | low | 0.68875 +/- 0.022148 | 0.75 +/- 0.03 | -0.06125 | -8.1667% |
| cara | cost | low | 2.9975 +/- 0.12204 | 2.73 +/- 0.25 | 0.2675 | 9.7985% |
| cara | retrains | low | 0.0 +/- 0.0 | 0.33 +/- 0.75 | -0.33 | -100.0% |
| cara | average_accuracy | low | 0.625313 +/- 0.015255 | 0.66 +/- 0.04 | -0.034687 | -5.2557% |
| cara_cumulative | cost | low | 2.858333 +/- 0.173787 | 2.68 +/- 0.18 | 0.178333 | 6.6542% |
| cara_cumulative | retrains | low | 0.666667 +/- 1.154701 | 0.33 +/- 0.48 | 0.336667 | 102.0202% |
| cara_cumulative | average_accuracy | low | 0.651042 +/- 0.035067 | 0.67 +/- 0.02 | -0.018958 | -2.8296% |
| cara_periodic | cost | low | 2.893333 +/- 0.167898 | 2.54 +/- 0.14 | 0.353333 | 13.9108% |
| cara_periodic | retrains | low | 1.0 +/- 0.0 | 1.0 +/- 0.0 | 0.0 | 0.0% |
| cara_periodic | average_accuracy | low | 0.650833 +/- 0.020987 | 0.69 +/- 0.02 | -0.039167 | -5.6763% |
| oracle | cost | low | 1.908333 +/- 0.10054 | 1.93 +/- 0.06 | -0.021667 | -1.1226% |
| oracle | retrains | low | 7.333333 +/- 1.154701 | 5.6 +/- 1.44 | 1.733333 | 30.9524% |
| oracle | average_accuracy | low | 0.853125 +/- 0.010289 | 0.83 +/- 0.02 | 0.023125 | 2.7861% |
| adwin_5 | cost | low | 2.726667 +/- 0.123853 | 2.47 +/- 0.25 | 0.256667 | 10.3914% |
| adwin_5 | retrains | low | 1.0 +/- 1.0 | 1.0 +/- 0.58 | 0.0 | 0.0% |
| adwin_5 | average_accuracy | low | 0.671667 +/- 0.027836 | 0.7 +/- 0.04 | -0.028333 | -4.0476% |
| adwin_50 | cost | low | 2.300833 +/- 0.176251 | 2.39 +/- 0.26 | -0.089167 | -3.7308% |
| adwin_50 | retrains | low | 3.333333 +/- 1.527525 | 1.17 +/- 0.38 | 2.163333 | 184.9003% |
| adwin_50 | average_accuracy | low | 0.754062 +/- 0.040933 | 0.72 +/- 0.03 | 0.034062 | 4.7309% |
| upf | cost | high | 2.9975 +/- 0.12204 | 2.69 +/- 0.26 | 0.3075 | 11.4312% |
| upf | retrains | high | 0.0 +/- 0.0 | 0.1 +/- 0.3 | -0.1 | -100.0% |
| upf | average_accuracy | high | 0.625313 +/- 0.015255 | 0.68 +/- 0.04 | -0.054688 | -8.0423% |
| cara | cost | high | 2.9975 +/- 0.12204 | 2.78 +/- 0.19 | 0.2175 | 7.8237% |
| cara | retrains | high | 0.0 +/- 0.0 | 0.0 +/- 0.0 | 0.0 | N/A |
| cara | average_accuracy | high | 0.625313 +/- 0.015255 | 0.65 +/- 0.02 | -0.024687 | -3.7981% |
| cara_cumulative | cost | high | 2.9975 +/- 0.12204 | 2.78 +/- 0.19 | 0.2175 | 7.8237% |
| cara_cumulative | retrains | high | 0.0 +/- 0.0 | 0.0 +/- 0.0 | 0.0 | N/A |
| cara_cumulative | average_accuracy | high | 0.625313 +/- 0.015255 | 0.65 +/- 0.02 | -0.024687 | -3.7981% |
| cara_periodic | cost | high | 3.693333 +/- 0.167898 | 3.34 +/- 0.14 | 0.353333 | 10.5788% |
| cara_periodic | retrains | high | 1.0 +/- 0.0 | 1.0 +/- 0.0 | 0.0 | 0.0% |
| cara_periodic | average_accuracy | high | 0.650833 +/- 0.020987 | 0.69 +/- 0.02 | -0.039167 | -5.6763% |
| oracle | cost | high | 2.9975 +/- 0.12204 | 2.68 +/- 0.26 | 0.3175 | 11.847% |
| oracle | retrains | high | 0.0 +/- 0.0 | 0.0 +/- 0.0 | 0.0 | N/A |
| oracle | average_accuracy | high | 0.625313 +/- 0.015255 | 0.66 +/- 0.03 | -0.034687 | -5.2557% |
| adwin_5 | cost | high | 3.526667 +/- 0.67922 | 3.27 +/- 0.4 | 0.256667 | 7.8491% |
| adwin_5 | retrains | high | 1.0 +/- 1.0 | 1.0 +/- 0.58 | 0.0 | 0.0% |
| adwin_5 | average_accuracy | high | 0.671667 +/- 0.027836 | 0.7 +/- 0.04 | -0.028333 | -4.0476% |
| adwin_50 | cost | high | 4.9675 +/- 1.049634 | 3.32 +/- 0.32 | 1.6475 | 49.6235% |
| adwin_50 | retrains | high | 3.333333 +/- 1.527525 | 1.17 +/- 0.38 | 2.163333 | 184.9003% |
| adwin_50 | average_accuracy | high | 0.754062 +/- 0.040933 | 0.72 +/- 0.03 | 0.034062 | 4.7309% |
