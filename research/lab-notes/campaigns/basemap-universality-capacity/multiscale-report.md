# Which neighborhood scales does the map preserve?

Updated 2026-10-29T13:03:21.512506+00:00. [Campaign](README.md) · [Capacity findings](findings.md) · [Register](register.md)

**14/14 endpoint diagnostics and 12/12 paired contrasts complete.** These are CPU evaluations of retained coordinates, not additional fits. The eight initial full2D models, both small4M native16D controls and both1M large Wshort probes are included; the two medium1M Wshort comparators make the short-horizon contrast explicit.

The reference panel contains16,384 previously frozen alignment-check records. The first1,024 queries use all16,383 other records as eligible references, excluding their own IDs. Whole-family separation from training/calibration is retained. The same queries and references are used across models. These development observations are exploratory; confirmation is still sealed.

QNX measures overlap between K source neighbors and K map neighbors. RNX subtracts the overlap expected from random neighborhoods and rescales the remainder. Trustworthiness penalizes map neighbors with poor source ranks; continuity penalizes source neighbors with poor map ranks. Neither a high trustworthiness score nor this small-panel RNX is source-top15 recovery within K candidates from a million-record catalog.

Exact distance ties receive their expected memberships and rank penalties under independent uniform ordering within each tie. This prevents a completely collapsed map from obtaining RNX through stable-ID tie ordering. Identical representations with ties need not score1. A separate all-reference rank correlation uses midranks and reports its defined-query coverage.

| Space | Numerical controls | Timing pilot |
|---|---|---|
| monet | qualified | qualified |
| openalex | qualified | qualified |

![Multiscale neighborhood preservation: monet](figures/multiscale-panel-monet.svg)

![Multiscale neighborhood preservation: openalex](figures/multiscale-panel-openalex.svg)

## Endpoint profiles

Values below are percentages, with conditional95% query-family intervals. All five K values and all four metrics remain in each result; the compact table selects the same three scales for every model.

| Space / support / width / dimension / updates | K | QNX % [CI] | RNX % [CI] | Trustworthiness % [CI] | Continuity % [CI] |
|---|---:|---|---|---|---|
| monet / 1M / 1024 / 2D / 650874 | 15 | 43.542 [42.109, 45.000] | 43.490 [42.056, 44.950] | 95.561 [94.938, 96.150] | 93.675 [93.019, 94.352] |
| monet / 1M / 1024 / 2D / 650874 | 256 | 35.892 [34.673, 37.146] | 34.874 [33.636, 36.149] | 81.369 [80.583, 82.175] | 82.228 [81.390, 83.047] |
| monet / 1M / 1024 / 2D / 650874 | 4096 | 34.992 [34.555, 35.430] | 13.321 [12.738, 13.905] | 60.933 [60.588, 61.267] | 61.777 [61.410, 62.138] |
| monet / 1M / 2048 / 2D / 323102 | 15 | 42.318 [40.918, 43.815] | 42.265 [40.864, 43.764] | 93.807 [93.127, 94.490] | 93.932 [93.347, 94.539] |
| monet / 1M / 2048 / 2D / 323102 | 256 | 34.529 [33.327, 35.752] | 33.489 [32.269, 34.733] | 78.491 [77.686, 79.305] | 81.991 [81.221, 82.784] |
| monet / 1M / 2048 / 2D / 323102 | 4096 | 34.128 [33.735, 34.517] | 12.169 [11.645, 12.687] | 60.426 [60.111, 60.727] | 62.526 [62.196, 62.867] |
| monet / 1M / 2048 / 2D / 650874 | 15 | 43.887 [42.487, 45.358] | 43.835 [42.434, 45.308] | 95.435 [94.819, 96.024] | 94.570 [94.027, 95.122] |
| monet / 1M / 2048 / 2D / 650874 | 256 | 36.157 [34.958, 37.436] | 35.144 [33.925, 36.443] | 81.665 [80.917, 82.477] | 83.363 [82.629, 84.104] |
| monet / 1M / 2048 / 2D / 650874 | 4096 | 35.493 [35.069, 35.913] | 13.989 [13.424, 14.549] | 61.099 [60.780, 61.418] | 62.538 [62.192, 62.859] |
| monet / 1M / 4096 / 2D / 323102 | 15 | 42.220 [40.762, 43.717] | 42.167 [40.707, 43.666] | 93.545 [92.800, 94.336] | 93.640 [93.008, 94.280] |
| monet / 1M / 4096 / 2D / 323102 | 256 | 33.086 [31.921, 34.359] | 32.024 [30.840, 33.318] | 77.560 [76.741, 78.408] | 82.337 [81.549, 83.153] |
| monet / 1M / 4096 / 2D / 323102 | 4096 | 35.018 [34.547, 35.468] | 13.356 [12.727, 13.955] | 60.891 [60.536, 61.248] | 62.523 [62.122, 62.901] |
| monet / 4M / 1024 / 16D / 650874 | 15 | 46.361 [45.000, 47.826] | 46.312 [44.949, 47.778] | 97.926 [97.572, 98.247] | 95.928 [95.477, 96.374] |
| monet / 4M / 1024 / 16D / 650874 | 256 | 37.782 [36.613, 38.977] | 36.794 [35.606, 38.008] | 83.659 [82.954, 84.405] | 86.591 [85.934, 87.254] |
| monet / 4M / 1024 / 16D / 650874 | 4096 | 38.269 [37.789, 38.720] | 17.690 [17.051, 18.291] | 63.231 [62.849, 63.598] | 64.285 [63.888, 64.664] |
| monet / 4M / 1024 / 2D / 650874 | 15 | 43.483 [42.083, 45.039] | 43.431 [42.030, 44.989] | 97.226 [96.843, 97.607] | 93.862 [93.183, 94.545] |
| monet / 4M / 1024 / 2D / 650874 | 256 | 36.450 [35.252, 37.737] | 35.441 [34.225, 36.748] | 82.339 [81.592, 83.091] | 82.442 [81.608, 83.267] |
| monet / 4M / 1024 / 2D / 650874 | 4096 | 35.744 [35.241, 36.245] | 14.324 [13.653, 14.991] | 61.424 [61.044, 61.783] | 62.627 [62.213, 63.045] |
| monet / 4M / 2048 / 2D / 650874 | 15 | 44.023 [42.604, 45.528] | 43.972 [42.551, 45.478] | 96.953 [96.487, 97.401] | 94.184 [93.576, 94.794] |
| monet / 4M / 2048 / 2D / 650874 | 256 | 36.368 [35.161, 37.584] | 35.358 [34.132, 36.593] | 82.182 [81.386, 82.933] | 83.161 [82.331, 83.955] |
| monet / 4M / 2048 / 2D / 650874 | 4096 | 36.507 [36.015, 36.998] | 15.341 [14.685, 15.996] | 62.039 [61.639, 62.427] | 62.928 [62.512, 63.343] |
| openalex / 1M / 1024 / 2D / 650874 | 15 | 19.479 [18.529, 20.462] | 19.405 [18.454, 20.389] | 94.449 [93.956, 94.889] | 91.416 [90.860, 91.953] |
| openalex / 1M / 1024 / 2D / 650874 | 256 | 26.839 [26.076, 27.568] | 25.678 [24.902, 26.418] | 87.537 [87.092, 87.981] | 84.156 [83.585, 84.705] |
| openalex / 1M / 1024 / 2D / 650874 | 4096 | 46.050 [45.514, 46.561] | 28.065 [27.351, 28.747] | 73.600 [73.139, 74.035] | 71.714 [71.231, 72.158] |
| openalex / 1M / 2048 / 2D / 323102 | 15 | 19.167 [18.229, 20.150] | 19.093 [18.154, 20.077] | 93.972 [93.510, 94.422] | 91.129 [90.511, 91.720] |
| openalex / 1M / 2048 / 2D / 323102 | 256 | 26.114 [25.390, 26.816] | 24.941 [24.205, 25.655] | 86.417 [85.936, 86.875] | 84.132 [83.600, 84.685] |
| openalex / 1M / 2048 / 2D / 323102 | 4096 | 45.127 [44.634, 45.604] | 26.834 [26.177, 27.470] | 72.592 [72.152, 73.032] | 71.797 [71.338, 72.212] |
| openalex / 1M / 2048 / 2D / 650874 | 15 | 19.440 [18.489, 20.430] | 19.366 [18.415, 20.357] | 93.888 [93.362, 94.403] | 91.632 [91.014, 92.216] |
| openalex / 1M / 2048 / 2D / 650874 | 256 | 26.526 [25.762, 27.259] | 25.360 [24.584, 26.104] | 87.110 [86.613, 87.588] | 84.668 [84.072, 85.214] |
| openalex / 1M / 2048 / 2D / 650874 | 4096 | 46.267 [45.758, 46.748] | 28.354 [27.675, 28.996] | 73.737 [73.304, 74.150] | 72.189 [71.717, 72.597] |
| openalex / 1M / 4096 / 2D / 323102 | 15 | 18.014 [17.051, 19.043] | 17.939 [16.975, 18.969] | 90.707 [90.018, 91.365] | 90.637 [89.987, 91.239] |
| openalex / 1M / 4096 / 2D / 323102 | 256 | 23.756 [23.066, 24.414] | 22.545 [21.845, 23.214] | 81.830 [81.201, 82.426] | 82.931 [82.326, 83.550] |
| openalex / 1M / 4096 / 2D / 323102 | 4096 | 43.558 [43.085, 44.040] | 24.743 [24.112, 25.385] | 70.841 [70.422, 71.255] | 70.098 [69.679, 70.515] |
| openalex / 4M / 1024 / 16D / 650874 | 15 | 22.793 [21.777, 23.809] | 22.722 [21.705, 23.739] | 96.839 [96.550, 97.098] | 94.089 [93.652, 94.495] |
| openalex / 4M / 1024 / 16D / 650874 | 256 | 27.894 [27.188, 28.585] | 26.750 [26.033, 27.451] | 88.366 [87.970, 88.753] | 87.649 [87.180, 88.091] |
| openalex / 4M / 1024 / 16D / 650874 | 4096 | 48.585 [48.095, 49.035] | 31.445 [30.792, 32.045] | 75.646 [75.239, 76.022] | 74.128 [73.729, 74.496] |
| openalex / 4M / 1024 / 2D / 650874 | 15 | 19.746 [18.750, 20.723] | 19.673 [18.675, 20.650] | 95.683 [95.317, 96.006] | 91.383 [90.794, 91.948] |
| openalex / 4M / 1024 / 2D / 650874 | 256 | 26.709 [25.990, 27.375] | 25.545 [24.815, 26.222] | 87.820 [87.399, 88.228] | 84.132 [83.497, 84.710] |
| openalex / 4M / 1024 / 2D / 650874 | 4096 | 46.025 [45.509, 46.482] | 28.032 [27.343, 28.642] | 73.510 [73.079, 73.890] | 72.105 [71.678, 72.488] |
| openalex / 4M / 2048 / 2D / 650874 | 15 | 20.793 [19.823, 21.817] | 20.720 [19.749, 21.745] | 95.564 [95.209, 95.916] | 91.425 [90.794, 92.014] |
| openalex / 4M / 2048 / 2D / 650874 | 256 | 27.002 [26.260, 27.694] | 25.843 [25.089, 26.547] | 87.897 [87.465, 88.334] | 84.409 [83.813, 85.004] |
| openalex / 4M / 2048 / 2D / 650874 | 4096 | 45.865 [45.346, 46.343] | 27.819 [27.126, 28.456] | 73.251 [72.796, 73.656] | 71.689 [71.199, 72.102] |

## Matched changes

Every contrast is after-minus-before on identical queries and references. Values are percentage-point changes; intervals are paired conditional family bootstraps, not simultaneous or fit/draw uncertainty. No new acceptance margin is introduced.

| Space / contrast | K | RNX change (pp) [CI] | Trustworthiness change (pp) [CI] | Continuity change (pp) [CI] |
|---|---:|---|---|---|
| monet / large-medium-Wshort1M | 15 | -0.098 [-0.971, 0.821] | -0.262 [-1.005, 0.531] | -0.292 [-0.760, 0.166] |
| monet / large-medium-Wshort1M | 256 | -1.466 [-2.025, -0.917] | -0.930 [-1.547, -0.270] | 0.346 [-0.194, 0.880] |
| monet / large-medium-Wshort1M | 4096 | 1.187 [0.695, 1.660] | 0.465 [0.094, 0.819] | -0.003 [-0.351, 0.323] |
| monet / native16D-small4M | 15 | 2.880 [2.072, 3.617] | 0.700 [0.336, 1.061] | 2.066 [1.586, 2.599] |
| monet / native16D-small4M | 256 | 1.352 [0.854, 1.863] | 1.319 [0.871, 1.777] | 4.150 [3.618, 4.672] |
| monet / native16D-small4M | 4096 | 3.366 [2.948, 3.797] | 1.806 [1.507, 2.125] | 1.657 [1.382, 1.944] |
| monet / support-width1024 | 15 | -0.059 [-0.984, 0.880] | 1.665 [1.143, 2.282] | 0.187 [-0.402, 0.755] |
| monet / support-width1024 | 256 | 0.567 [-0.005, 1.106] | 0.970 [0.452, 1.488] | 0.214 [-0.422, 0.872] |
| monet / support-width1024 | 4096 | 1.003 [0.497, 1.475] | 0.491 [0.159, 0.797] | 0.851 [0.440, 1.231] |
| monet / support-width2048 | 15 | 0.137 [-0.671, 1.036] | 1.518 [0.989, 2.031] | -0.386 [-0.818, 0.044] |
| monet / support-width2048 | 256 | 0.214 [-0.245, 0.638] | 0.517 [0.044, 0.965] | -0.202 [-0.749, 0.319] |
| monet / support-width2048 | 4096 | 1.352 [0.883, 1.811] | 0.940 [0.629, 1.249] | 0.390 [0.070, 0.709] |
| monet / width-support1000000 | 15 | 0.345 [-0.469, 1.167] | -0.126 [-0.712, 0.497] | 0.895 [0.454, 1.365] |
| monet / width-support1000000 | 256 | 0.269 [-0.174, 0.730] | 0.296 [-0.182, 0.799] | 1.135 [0.636, 1.602] |
| monet / width-support1000000 | 4096 | 0.668 [0.258, 1.047] | 0.166 [-0.109, 0.435] | 0.761 [0.518, 1.005] |
| monet / width-support4000000 | 15 | 0.541 [-0.228, 1.316] | -0.272 [-0.688, 0.144] | 0.322 [-0.229, 0.893] |
| monet / width-support4000000 | 256 | -0.084 [-0.570, 0.402] | -0.157 [-0.602, 0.299] | 0.719 [0.132, 1.290] |
| monet / width-support4000000 | 4096 | 1.017 [0.579, 1.421] | 0.614 [0.316, 0.893] | 0.301 [-0.029, 0.608] |
| openalex / large-medium-Wshort1M | 15 | -1.153 [-1.857, -0.476] | -3.266 [-3.977, -2.568] | -0.493 [-1.010, 0.004] |
| openalex / large-medium-Wshort1M | 256 | -2.395 [-2.885, -1.915] | -4.587 [-5.215, -3.974] | -1.201 [-1.686, -0.743] |
| openalex / large-medium-Wshort1M | 4096 | -2.091 [-2.726, -1.462] | -1.751 [-2.246, -1.262] | -1.700 [-2.058, -1.350] |
| openalex / native16D-small4M | 15 | 3.050 [2.392, 3.701] | 1.157 [0.849, 1.479] | 2.705 [2.329, 3.125] |
| openalex / native16D-small4M | 256 | 1.204 [0.827, 1.601] | 0.545 [0.253, 0.830] | 3.517 [3.139, 3.940] |
| openalex / native16D-small4M | 4096 | 3.413 [3.055, 3.785] | 2.136 [1.884, 2.387] | 2.023 [1.780, 2.259] |
| openalex / support-width1024 | 15 | 0.267 [-0.352, 0.925] | 1.234 [0.813, 1.653] | -0.032 [-0.537, 0.450] |
| openalex / support-width1024 | 256 | -0.133 [-0.549, 0.246] | 0.283 [-0.059, 0.619] | -0.024 [-0.536, 0.438] |
| openalex / support-width1024 | 4096 | -0.033 [-0.468, 0.402] | -0.090 [-0.403, 0.223] | 0.391 [0.070, 0.708] |
| openalex / support-width2048 | 15 | 1.354 [0.794, 1.920] | 1.676 [1.225, 2.145] | -0.206 [-0.586, 0.169] |
| openalex / support-width2048 | 256 | 0.483 [0.152, 0.822] | 0.787 [0.450, 1.128] | -0.259 [-0.568, 0.042] |
| openalex / support-width2048 | 4096 | -0.535 [-0.825, -0.264] | -0.486 [-0.689, -0.298] | -0.500 [-0.654, -0.359] |
| openalex / width-support1000000 | 15 | -0.039 [-0.652, 0.567] | -0.561 [-1.044, -0.041] | 0.216 [-0.263, 0.699] |
| openalex / width-support1000000 | 256 | -0.318 [-0.701, 0.040] | -0.427 [-0.816, -0.048] | 0.512 [0.032, 0.961] |
| openalex / width-support1000000 | 4096 | 0.289 [-0.130, 0.719] | 0.137 [-0.145, 0.427] | 0.475 [0.169, 0.790] |
| openalex / width-support4000000 | 15 | 1.048 [0.461, 1.667] | -0.118 [-0.474, 0.255] | 0.042 [-0.375, 0.449] |
| openalex / width-support4000000 | 256 | 0.298 [-0.057, 0.652] | 0.077 [-0.196, 0.369] | 0.277 [-0.120, 0.692] |
| openalex / width-support4000000 | 4096 | -0.213 [-0.603, 0.168] | -0.259 [-0.524, 0.007] | -0.416 [-0.653, -0.186] |

## Distance-rank agreement and tie scope

| Space / support / width / dimension / updates | Mean per-query Spearman [95% CI] | Defined query coverage | Source / map boundary-tied fraction at K15 |
|---|---|---|---|
| monet / 1M / 1024 / 2D / 650874 | 0.1004 [0.0946, 0.1059] | 100.00% | 0.000% / 0.000% |
| monet / 1M / 2048 / 2D / 323102 | 0.1086 [0.1033, 0.1139] | 100.00% | 0.000% / 0.000% |
| monet / 1M / 2048 / 2D / 650874 | 0.1085 [0.1031, 0.1137] | 100.00% | 0.000% / 0.000% |
| monet / 1M / 4096 / 2D / 323102 | 0.1025 [0.0963, 0.1085] | 100.00% | 0.000% / 0.000% |
| monet / 4M / 1024 / 16D / 650874 | 0.1362 [0.1297, 0.1423] | 100.00% | 0.000% / 0.000% |
| monet / 4M / 1024 / 2D / 650874 | 0.1148 [0.1084, 0.1213] | 100.00% | 0.000% / 0.000% |
| monet / 4M / 2048 / 2D / 650874 | 0.1139 [0.1074, 0.1203] | 100.00% | 0.000% / 0.000% |
| openalex / 1M / 1024 / 2D / 650874 | 0.3166 [0.3082, 0.3242] | 100.00% | 0.000% / 0.000% |
| openalex / 1M / 2048 / 2D / 323102 | 0.3083 [0.3002, 0.3157] | 100.00% | 0.000% / 0.000% |
| openalex / 1M / 2048 / 2D / 650874 | 0.3206 [0.3127, 0.3276] | 100.00% | 0.000% / 0.000% |
| openalex / 1M / 4096 / 2D / 323102 | 0.2699 [0.2626, 0.2773] | 100.00% | 0.000% / 0.000% |
| openalex / 4M / 1024 / 16D / 650874 | 0.3542 [0.3470, 0.3608] | 100.00% | 0.000% / 0.000% |
| openalex / 4M / 1024 / 2D / 650874 | 0.3142 [0.3069, 0.3205] | 100.00% | 0.000% / 0.000% |
| openalex / 4M / 2048 / 2D / 650874 | 0.3097 [0.3016, 0.3167] | 100.00% | 0.000% / 0.098% |

The rank correlation compares each query's source and native map distance order over its entire eligible panel. It does not measure calibrated metric-distance preservation. Bootstrap intervals condition on the fixed reference panel and query selection; reference variation, fit variation and new populations remain unmeasured. Numerical validity, mechanism and utility are kept distinct; promotion is not assessed.

These jobs reuse qualified source packs and GPU projections. Their additional CPU work is charged in [resource accounting](resource-accounting.md); small-panel costs do not estimate a full-catalog rank service.

## Immutable evidence

- [monet-n1000000-w1024-d2-u650874](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-panel-monet-n1000000-w1024-d2-u650874-v1.json) (gsv)
- [monet-n1000000-w2048-d2-u323102](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-panel-monet-n1000000-w2048-d2-u323102-v1.json) (gsv)
- [monet-n1000000-w2048-d2-u650874](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-panel-monet-n1000000-w2048-d2-u650874-v1.json) (gsv)
- [monet-n1000000-w4096-d2-u323102](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-panel-monet-n1000000-w4096-d2-u323102-v1.json) (gsv)
- [monet-n4000000-w1024-d16-u650874](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-panel-monet-n4000000-w1024-d16-u650874-v1.json) (gsv)
- [monet-n4000000-w1024-d2-u650874](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-panel-monet-n4000000-w1024-d2-u650874-v1.json) (gsv)
- [monet-n4000000-w2048-d2-u650874](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-panel-monet-n4000000-w2048-d2-u650874-v1.json) (gsv)
- [openalex-n1000000-w1024-d2-u650874](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-panel-openalex-n1000000-w1024-d2-u650874-v1.json) (gsv)
- [openalex-n1000000-w2048-d2-u323102](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-panel-openalex-n1000000-w2048-d2-u323102-v1.json) (gsv)
- [openalex-n1000000-w2048-d2-u650874](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-panel-openalex-n1000000-w2048-d2-u650874-v1.json) (gsv)
- [openalex-n1000000-w4096-d2-u323102](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-panel-openalex-n1000000-w4096-d2-u323102-v1.json) (gsv)
- [openalex-n4000000-w1024-d16-u650874](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-panel-openalex-n4000000-w1024-d16-u650874-v1.json) (gsv)
- [openalex-n4000000-w1024-d2-u650874](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-panel-openalex-n4000000-w1024-d2-u650874-v1.json) (gsv)
- [openalex-n4000000-w2048-d2-u650874](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-panel-openalex-n4000000-w2048-d2-u650874-v1.json) (gsv)
- [monet / large-medium-Wshort1M](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-contrast-monet-large-medium-Wshort1M-v1.json) (gsv)
- [monet / native16D-small4M](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-contrast-monet-native16D-small4M-v1.json) (gsv)
- [monet / support-width1024](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-contrast-monet-support-width1024-v1.json) (gsv)
- [monet / support-width2048](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-contrast-monet-support-width2048-v1.json) (gsv)
- [monet / width-support1000000](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-contrast-monet-width-support1000000-v1.json) (gsv)
- [monet / width-support4000000](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-contrast-monet-width-support4000000-v1.json) (gsv)
- [openalex / large-medium-Wshort1M](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-contrast-openalex-large-medium-Wshort1M-v1.json) (gsv)
- [openalex / native16D-small4M](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-contrast-openalex-native16D-small4M-v1.json) (gsv)
- [openalex / support-width1024](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-contrast-openalex-support-width1024-v1.json) (gsv)
- [openalex / support-width2048](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-contrast-openalex-support-width2048-v1.json) (gsv)
- [openalex / width-support1000000](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-contrast-openalex-width-support1000000-v1.json) (gsv)
- [openalex / width-support4000000](/data2/latent-basemap-research/universality-capacity-20261028/reports/multiscale-contrast-openalex-width-support4000000-v1.json) (gsv)
