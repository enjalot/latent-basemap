# Exact distance to training support

Updated 2026-10-29T13:03:21.479171+00:00. [Campaign](README.md) · [Cohort diagnosis](cohort-report.md) · [Register](register.md)

This diagnostic follows the exposed MONET observation that far-centroid queries recovered more detail than near-centroid queries. It measures exact nearest-source distance to frozen A1M/A4M training supports in both existing spaces. Source-centroid distance and nearest-support distance are different measurements. No new fit, confirmation, replication or sampling intervention is included.

All 1,024 calibration and 4,096 development queries retain their roles. Exhaustive FP64 source scans use qualified canonical FP32 vectors and independent full-support witnesses. Quartile thresholds use calibration only. Primary A1M-distance groups retain the same queries under all four full-horizon maps; A4M-distance groups are a separate secondary readout. Intervals are conditional within-stratum family bootstraps, not simultaneous or fit/draw uncertainty.

| Space | Timing pilot | Full exact scan | Quality associations |
|---|---|---|---|
| openalex | admitted | complete | complete |
| monet | admitted | complete | complete |

## Monet

![Exact support distance and quality](figures/exact-support-distance-monet.svg)

| A1M distance quartile / queries | Model | B15 % [95% CI] | B250 % [95% CI] | B2000 % [95% CI] |
|---|---|---|---|---|
| 1 / 1086 | 1M / 1024 | 15.789 [14.868, 16.697] | 83.831 [82.529, 85.095] | 98.435 [97.944, 98.901] |
| 1 / 1086 | 1M / 2048 | 17.084 [16.145, 18.011] | 85.175 [83.910, 86.434] | 98.496 [97.993, 98.975] |
| 1 / 1086 | 4M / 1024 | 15.678 [14.788, 16.538] | 82.597 [81.221, 83.990] | 98.692 [98.244, 99.098] |
| 1 / 1086 | 4M / 2048 | 17.753 [16.753, 18.723] | 83.953 [82.591, 85.224] | 98.607 [98.146, 99.042] |
| 2 / 993 | 1M / 1024 | 10.292 [9.567, 11.024] | 68.580 [66.788, 70.313] | 93.199 [92.199, 94.206] |
| 2 / 993 | 1M / 2048 | 12.118 [11.353, 12.951] | 70.681 [69.003, 72.535] | 93.159 [92.064, 94.213] |
| 2 / 993 | 4M / 1024 | 9.930 [9.231, 10.655] | 68.453 [66.700, 70.212] | 94.367 [93.501, 95.220] |
| 2 / 993 | 4M / 2048 | 11.635 [10.802, 12.481] | 71.353 [69.654, 73.145] | 94.159 [93.206, 95.059] |
| 3 / 984 | 1M / 1024 | 6.023 [5.521, 6.552] | 51.084 [49.085, 53.279] | 81.924 [80.189, 83.625] |
| 3 / 984 | 1M / 2048 | 7.229 [6.572, 7.893] | 54.614 [52.459, 56.667] | 82.331 [80.589, 84.011] |
| 3 / 984 | 4M / 1024 | 6.206 [5.630, 6.768] | 51.369 [49.377, 53.429] | 83.726 [82.087, 85.217] |
| 3 / 984 | 4M / 2048 | 7.934 [7.270, 8.618] | 55.508 [53.611, 57.440] | 85.264 [83.855, 86.728] |
| 4 / 1033 | 1M / 1024 | 2.491 [2.201, 2.814] | 25.854 [24.092, 27.603] | 55.108 [52.829, 57.354] |
| 4 / 1033 | 1M / 2048 | 2.820 [2.459, 3.195] | 28.338 [26.557, 30.210] | 54.560 [52.365, 56.735] |
| 4 / 1033 | 4M / 1024 | 3.020 [2.678, 3.408] | 31.210 [29.467, 32.946] | 62.356 [60.439, 64.401] |
| 4 / 1033 | 4M / 2048 | 3.853 [3.446, 4.279] | 34.856 [33.011, 36.670] | 63.582 [61.742, 65.479] |

The next table holds each A1M-distance group fixed and reports the paired4M-minus1M support change. It separates within-group changes from the overall mean; intervals are conditional and are not simultaneous.

| A1M distance quartile | Width | B15 change (pp) [95% CI] | B250 change (pp) [95% CI] | B2000 change (pp) [95% CI] |
|---|---:|---:|---:|---:|
| 1 | 1024 | -0.110 [-1.007, 0.749] | -1.234 [-2.247, -0.295] | 0.258 [-0.111, 0.645] |
| 1 | 2048 | 0.669 [-0.191, 1.547] | -1.222 [-1.995, -0.473] | 0.110 [-0.313, 0.528] |
| 2 | 1024 | -0.363 [-1.188, 0.457] | -0.128 [-1.410, 1.169] | 1.168 [0.396, 1.967] |
| 2 | 2048 | -0.483 [-1.235, 0.289] | 0.671 [-0.698, 1.900] | 1.000 [0.134, 1.820] |
| 3 | 1024 | 0.183 [-0.488, 0.773] | 0.285 [-1.206, 1.782] | 1.802 [0.413, 3.117] |
| 3 | 2048 | 0.705 [-0.034, 1.423] | 0.894 [-0.650, 2.385] | 2.934 [1.626, 4.268] |
| 4 | 1024 | 0.529 [0.123, 0.942] | 5.357 [3.769, 6.983] | 7.247 [5.466, 9.029] |
| 4 | 2048 | 1.033 [0.574, 1.497] | 6.518 [4.872, 8.190] | 9.022 [7.222, 10.791] |

Moving from A1M to A4M strictly reduces exact nearest distance for 75.98% of development queries; mean cosine-distance change -0.025128. Nested distances never increase. This geometric change alone is not evidence of a causal map-quality effect.

| Support used for distance | Spearman with centroid distance | Model | Spearman with B15 |
|---|---:|---|---:|
| 1000000 | 0.1519 | n1000000-w1024 | -0.4797 |
| 1000000 | 0.1519 | n1000000-w2048 | -0.4841 |
| 1000000 | 0.1519 | n4000000-w1024 | -0.4506 |
| 1000000 | 0.1519 | n4000000-w2048 | -0.4338 |
| 4000000 | 0.1284 | n1000000-w1024 | -0.4624 |
| 4000000 | 0.1284 | n1000000-w2048 | -0.4719 |
| 4000000 | 0.1284 | n4000000-w1024 | -0.4422 |
| 4000000 | 0.1284 | n4000000-w2048 | -0.4253 |

Correlation coefficients are descriptive point estimates without significance claims. Exact quartile cuts, secondary A4M strata, paired support/width contrasts, all budgets, tails, zero fractions, coverage, source-distance severity and inverse candidate requirements remain in the immutable result.

Full scan: 4,000,000 support rows × 5,120 queries, 408.6 elapsed seconds. Pilot and evaluation costs are separately charged. [Exact results](/data2/latent-basemap-research/universality-capacity-20261028/reports/support-distance-profiles-monet-v1.json) · [Scan and witnesses](/data2/latent-basemap-research/universality-capacity-20261028/reports/support-distance-monet-v1.json) (gsv).

## Openalex

![Exact support distance and quality](figures/exact-support-distance-openalex.svg)

| A1M distance quartile / queries | Model | B15 % [95% CI] | B250 % [95% CI] | B2000 % [95% CI] |
|---|---|---|---|---|
| 1 / 940 | 1M / 1024 | 4.440 [3.993, 4.929] | 40.376 [38.461, 42.369] | 74.837 [73.035, 76.667] |
| 1 / 940 | 1M / 2048 | 5.567 [5.028, 6.135] | 43.801 [41.929, 45.702] | 75.801 [73.957, 77.440] |
| 1 / 940 | 4M / 1024 | 4.872 [4.383, 5.376] | 41.794 [39.972, 43.646] | 77.645 [76.014, 79.305] |
| 1 / 940 | 4M / 2048 | 6.163 [5.596, 6.816] | 46.277 [44.312, 48.149] | 78.426 [76.794, 79.958] |
| 2 / 1049 | 1M / 1024 | 2.345 [2.065, 2.606] | 27.302 [25.834, 28.751] | 62.707 [60.832, 64.538] |
| 2 / 1049 | 1M / 2048 | 3.203 [2.854, 3.540] | 29.971 [28.440, 31.434] | 63.445 [61.595, 65.250] |
| 2 / 1049 | 4M / 1024 | 2.796 [2.498, 3.120] | 29.921 [28.427, 31.357] | 66.107 [64.366, 67.754] |
| 2 / 1049 | 4M / 2048 | 3.622 [3.260, 3.991] | 34.909 [33.340, 36.492] | 67.957 [66.266, 69.584] |
| 3 / 1116 | 1M / 1024 | 1.589 [1.380, 1.816] | 20.137 [18.984, 21.362] | 53.973 [52.186, 55.759] |
| 3 / 1116 | 1M / 2048 | 1.792 [1.565, 2.025] | 21.356 [20.095, 22.652] | 53.453 [51.535, 55.299] |
| 3 / 1116 | 4M / 1024 | 1.989 [1.756, 2.240] | 22.264 [21.099, 23.572] | 57.258 [55.609, 59.056] |
| 3 / 1116 | 4M / 2048 | 2.724 [2.443, 3.053] | 25.830 [24.498, 27.294] | 58.716 [57.006, 60.460] |
| 4 / 991 | 1M / 1024 | 0.841 [0.679, 1.009] | 11.853 [10.858, 12.903] | 39.395 [37.551, 41.198] |
| 4 / 991 | 1M / 2048 | 0.935 [0.774, 1.110] | 12.217 [11.154, 13.314] | 38.157 [36.320, 40.047] |
| 4 / 991 | 4M / 1024 | 1.265 [1.056, 1.467] | 14.860 [13.696, 16.011] | 43.047 [41.298, 44.824] |
| 4 / 991 | 4M / 2048 | 1.441 [1.232, 1.662] | 17.180 [15.947, 18.427] | 45.711 [43.935, 47.588] |

The next table holds each A1M-distance group fixed and reports the paired4M-minus1M support change. It separates within-group changes from the overall mean; intervals are conditional and are not simultaneous.

| A1M distance quartile | Width | B15 change (pp) [95% CI] | B250 change (pp) [95% CI] | B2000 change (pp) [95% CI] |
|---|---:|---:|---:|---:|
| 1 | 1024 | 0.433 [-0.064, 0.908] | 1.418 [0.170, 2.646] | 2.809 [1.567, 3.929] |
| 1 | 2048 | 0.596 [0.028, 1.184] | 2.475 [1.212, 3.731] | 2.624 [1.532, 3.716] |
| 2 | 1024 | 0.451 [0.095, 0.807] | 2.618 [1.430, 3.826] | 3.400 [2.160, 4.652] |
| 2 | 2048 | 0.419 [-0.007, 0.858] | 4.938 [3.686, 6.222] | 4.512 [3.324, 5.656] |
| 3 | 1024 | 0.400 [0.090, 0.687] | 2.127 [1.147, 3.160] | 3.286 [2.025, 4.499] |
| 3 | 2048 | 0.932 [0.603, 1.273] | 4.474 [3.369, 5.550] | 5.263 [4.014, 6.482] |
| 4 | 1024 | 0.424 [0.188, 0.659] | 3.007 [2.072, 3.942] | 3.653 [2.368, 4.904] |
| 4 | 2048 | 0.506 [0.264, 0.762] | 4.963 [4.017, 5.923] | 7.555 [6.316, 8.840] |

Moving from A1M to A4M strictly reduces exact nearest distance for 74.71% of development queries; mean cosine-distance change -0.040678. Nested distances never increase. This geometric change alone is not evidence of a causal map-quality effect.

| Support used for distance | Spearman with centroid distance | Model | Spearman with B15 |
|---|---:|---|---:|
| 1000000 | 0.5626 | n1000000-w1024 | -0.2557 |
| 1000000 | 0.5626 | n1000000-w2048 | -0.2942 |
| 1000000 | 0.5626 | n4000000-w1024 | -0.2433 |
| 1000000 | 0.5626 | n4000000-w2048 | -0.2566 |
| 4000000 | 0.5273 | n1000000-w1024 | -0.2455 |
| 4000000 | 0.5273 | n1000000-w2048 | -0.2711 |
| 4000000 | 0.5273 | n4000000-w1024 | -0.2392 |
| 4000000 | 0.5273 | n4000000-w2048 | -0.2483 |

Correlation coefficients are descriptive point estimates without significance claims. Exact quartile cuts, secondary A4M strata, paired support/width contrasts, all budgets, tails, zero fractions, coverage, source-distance severity and inverse candidate requirements remain in the immutable result.

Full scan: 4,000,000 support rows × 5,120 queries, 290.5 elapsed seconds. Pilot and evaluation costs are separately charged. [Exact results](/data2/latent-basemap-research/universality-capacity-20261028/reports/support-distance-profiles-openalex-v1.json) · [Scan and witnesses](/data2/latent-basemap-research/universality-capacity-20261028/reports/support-distance-openalex-v1.json) (gsv).

These associations cannot establish that balancing training, adding support or withholding a group causes improvement. Exact support distance is also not a local intrinsic-dimension measurement. The registered conditional profiles guide subsequent interventions; no new promotion gate is introduced.
