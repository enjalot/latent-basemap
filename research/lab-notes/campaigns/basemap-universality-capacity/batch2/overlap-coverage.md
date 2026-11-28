# Can adjacent windows recover excluded neighbors?

[Scientific plan](overlap-coverage-plan.md) · [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-overlap-coverage-v1.json) · [Actual chart quality](overview-charts.md) · [Seams](frame-translations.md) · [Resources](resource-accounting.md)

![Window coverage ceilings and candidate payload](figures/overlap-coverage-ceilings.svg)

Bars show conditional95% intervals for mean coverage and payload, not joint confidence regions. Oracle points require known source targets. Candidate rows do not measure latency.

This study changes candidate-window membership on the existing16-window overview atlas. It computes source-neighbor coverage ceilings and candidate-row payload. All coordinates, fits and source targets are inherited. It does not compute achieved ranking, multi-chart placement, seam continuity or complete serving latency.

The nearest-adjacent rule uses only the fixed overview. The two ideal extra-window rules use known source neighbors and are unavailable at serving; their gaps bound selection and nonadjacency limitations. Even two choices with the same number of windows can load different numbers of candidate rows. Nested coverage improvements are guaranteed by inclusion, so a positive sign is not a utility pass.

New full-stage bounds:1.094 CPU-core hours,0 GPU-stage hours and0.02GiB. Complete enrolled forecast at admission:228.820/232 CPU-core hours before closeout reserve and16.608/24 GPU-stage hours. Post-capacity storage:5.699/6GiB. Existing36-hour cutoff and physical floors remain.

Numerical qualification: **passed**. [Independent grid, fractional mass, exhaustive choices and persistence checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/hierarchy-overlap-coverage-qualification-v1.json).

The available source relationships are often in adjacent overview windows. At262,144 references, adding the nearest adjacent window raises mean coverage from 61.55% to78.62% inOpenAlex and 73.89% to84.80% inMONET. Candidate payload roughly doubles. This is evidence for an overlap investigation, not achieved neighbor recovery.

At a two-window cardinality, the ideal choice among adjacent windows exceeds the geometric nearest-adjacent rule by 6.15pp / 4.88pp (OpenAlex/MONET). Allowing that ideal extra window to be anywhere adds only 1.12pp / 1.20pp. Thus choosing which adjacent window to include is the larger gap for this two-window comparison. Both ideal choices use unavailable source truth and can have different candidate-row counts.

Including every adjacent window reaches 93.60% / 94.43% coverage while loading 38.04% / 36.22% of all references on average. Two hops approaches99% coverage but loads about three quarters of the population. These payload tradeoffs limit the value of simply opening more windows. The next population study tests actual ranking as a fixed atlas receives more points; it does not deploy these oracle selectors.

## OpenAlex

### 65536 references / targets

| Rule | Source coverage, % [95% CI] | Zero coverage, % | Half-source unreachable, % | 90% unreachable, % | Mean candidate rows (% of population) | Mean windows |
|---|---|---|---|---|---|---|
| Owner | 57.599 [56.707, 58.490] | 2.515 | 40.283 | 82.349 | 4,514.6 (6.89%) | 1.00 |
| Nearest adjacent | 74.945 [74.194, 75.703] | 0.415 | 17.041 | 63.892 | 8,890.6 (13.57%) | 2.00 |
| All adjacent | 91.493 [91.064, 91.904] | 0.000 | 2.344 | 28.564 | 24,938.1 (38.05%) | 5.54 |
| Two hops | 98.423 [98.252, 98.581] | 0.000 | 0.146 | 5.322 | 49,772.4 (75.95%) | 11.52 |
| All windows | 100.000 [100.000, 100.000] | 0.000 | 0.000 | 0.000 | 65,536.0 (100.00%) | 16.00 |
| Ideal adjacent (oracle) | 81.160 [80.560, 81.734] | 0.000 | 8.228 | 57.324 | 9,116.3 (13.91%) | 2.00 |
| Ideal anywhere (oracle) | 82.419 [81.875, 82.966] | 0.000 | 6.226 | 56.250 | 8,974.1 (13.69%) | 2.00 |

| Paired change | Coverage change, pp [95% CI] | Half-source unreachable change, pp | Candidate-row change [95% CI] |
|---|---|---|---|
| Nearest adjacent minus Owner | 17.345 [16.808, 17.881] | -23.242 [-24.536, -22.021] | 4375.976 [4333.657, 4419.495] |
| All adjacent minus Owner | 33.893 [33.164, 34.676] | -37.939 [-39.502, -36.499] | 20423.490 [20203.165, 20655.628] |
| Two hops minus All adjacent | 6.930 [6.567, 7.313] | -2.197 [-2.661, -1.733] | 24834.310 [24731.629, 24939.684] |
| Ideal adjacent (oracle) minus Nearest adjacent | 6.216 [5.858, 6.594] | -8.813 [-9.668, -7.958] | 225.720 [179.298, 268.084] |
| Ideal anywhere (oracle) minus Ideal adjacent (oracle) | 1.258 [1.089, 1.419] | -2.002 [-2.441, -1.587] | -142.182 [-169.608, -117.034] |
| All windows minus Two hops | 1.577 [1.419, 1.748] | -0.146 [-0.269, -0.049] | 15763.575 [15434.742, 16067.101] |

[Full quantiles, boundary/interior/window cohorts, source mass by hop and per-query selections](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-coverage-v1/65536.json). Identity checks reproduce H5 owner coverage with maximum absolute arithmetic difference0, and exact candidate counts. Conditional family intervals cover the fixed4,096 exposed queries; quantiles are descriptive.

### 262144 references / targets

| Rule | Source coverage, % [95% CI] | Zero coverage, % | Half-source unreachable, % | 90% unreachable, % | Mean candidate rows (% of population) | Mean windows |
|---|---|---|---|---|---|---|
| Owner | 61.551 [60.643, 62.473] | 2.344 | 35.376 | 76.904 | 18,082.3 (6.90%) | 1.00 |
| Nearest adjacent | 78.618 [77.868, 79.356] | 0.488 | 14.600 | 55.103 | 35,572.0 (13.57%) | 2.00 |
| All adjacent | 93.600 [93.226, 93.960] | 0.000 | 1.904 | 21.484 | 99,726.1 (38.04%) | 5.54 |
| Two hops | 99.054 [98.929, 99.170] | 0.000 | 0.049 | 3.052 | 199,036.2 (75.93%) | 11.52 |
| All windows | 100.000 [100.000, 100.000] | 0.000 | 0.000 | 0.000 | 262,144.0 (100.00%) | 16.00 |
| Ideal adjacent (oracle) | 84.767 [84.212, 85.316] | 0.000 | 6.079 | 47.534 | 36,400.5 (13.89%) | 2.00 |
| Ideal anywhere (oracle) | 85.887 [85.396, 86.392] | 0.000 | 4.395 | 46.680 | 35,791.9 (13.65%) | 2.00 |

| Paired change | Coverage change, pp [95% CI] | Half-source unreachable change, pp | Candidate-row change [95% CI] |
|---|---|---|---|
| Nearest adjacent minus Owner | 17.067 [16.492, 17.655] | -20.776 [-22.046, -19.579] | 17489.676 [17317.778, 17667.388] |
| All adjacent minus Owner | 32.049 [31.258, 32.845] | -33.472 [-34.888, -32.056] | 81643.779 [80759.410, 82573.658] |
| Two hops minus All adjacent | 5.454 [5.130, 5.801] | -1.855 [-2.295, -1.465] | 99310.132 [98893.433, 99734.782] |
| Ideal adjacent (oracle) minus Nearest adjacent | 6.149 [5.763, 6.553] | -8.521 [-9.399, -7.666] | 828.542 [642.803, 1013.473] |
| Ideal anywhere (oracle) minus Ideal adjacent (oracle) | 1.120 [0.959, 1.287] | -1.685 [-2.075, -1.294] | -608.567 [-712.033, -506.471] |
| All windows minus Two hops | 0.946 [0.830, 1.071] | -0.049 [-0.122, 0.000] | 63107.801 [61795.486, 64313.566] |

[Full quantiles, boundary/interior/window cohorts, source mass by hop and per-query selections](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-coverage-v1/262144.json). Identity checks reproduce H5 owner coverage with maximum absolute arithmetic difference0, and exact candidate counts. Conditional family intervals cover the fixed4,096 exposed queries; quantiles are descriptive.

### 262144-fixed65536 references / targets

| Rule | Source coverage, % [95% CI] | Zero coverage, % | Half-source unreachable, % | 90% unreachable, % | Mean candidate rows (% of population) | Mean windows |
|---|---|---|---|---|---|---|
| Owner | 57.599 [56.707, 58.490] | 2.515 | 40.283 | 82.349 | 18,082.3 (6.90%) | 1.00 |
| Nearest adjacent | 74.945 [74.194, 75.703] | 0.415 | 17.041 | 63.892 | 35,572.0 (13.57%) | 2.00 |
| All adjacent | 91.493 [91.064, 91.904] | 0.000 | 2.344 | 28.564 | 99,726.1 (38.04%) | 5.54 |
| Two hops | 98.423 [98.252, 98.581] | 0.000 | 0.146 | 5.322 | 199,036.2 (75.93%) | 11.52 |
| All windows | 100.000 [100.000, 100.000] | 0.000 | 0.000 | 0.000 | 262,144.0 (100.00%) | 16.00 |
| Ideal adjacent (oracle) | 81.160 [80.560, 81.734] | 0.000 | 8.228 | 57.324 | 36,495.5 (13.92%) | 2.00 |
| Ideal anywhere (oracle) | 82.419 [81.875, 82.966] | 0.000 | 6.226 | 56.250 | 35,933.7 (13.71%) | 2.00 |

| Paired change | Coverage change, pp [95% CI] | Half-source unreachable change, pp | Candidate-row change [95% CI] |
|---|---|---|---|
| Nearest adjacent minus Owner | 17.345 [16.808, 17.881] | -23.242 [-24.536, -22.021] | 17489.676 [17317.778, 17667.388] |
| All adjacent minus Owner | 33.893 [33.164, 34.676] | -37.939 [-39.502, -36.499] | 81643.779 [80759.410, 82573.658] |
| Two hops minus All adjacent | 6.930 [6.567, 7.313] | -2.197 [-2.661, -1.733] | 99310.132 [98893.433, 99734.782] |
| Ideal adjacent (oracle) minus Nearest adjacent | 6.216 [5.858, 6.594] | -8.813 [-9.668, -7.958] | 923.496 [738.035, 1094.097] |
| Ideal anywhere (oracle) minus Ideal adjacent (oracle) | 1.258 [1.089, 1.419] | -2.002 [-2.441, -1.587] | -561.762 [-671.090, -460.875] |
| All windows minus Two hops | 1.577 [1.419, 1.748] | -0.146 [-0.269, -0.049] | 63107.801 [61795.486, 64313.566] |

[Full quantiles, boundary/interior/window cohorts, source mass by hop and per-query selections](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-coverage-v1/262144-fixed65536.json). Identity checks reproduce H5 owner coverage with maximum absolute arithmetic difference0, and exact candidate counts. Conditional family intervals cover the fixed4,096 exposed queries; quantiles are descriptive.

[Density comparison](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-coverage-v1/density.json) verifies that fixed65K source targets preserve every selection and coverage while candidate payload grows to262K. Changing current source targets is a separate paired contrast. Candidate crowding can still worsen achieved ranking at unchanged coverage; no ranking is measured here.

## MONET

### 65536 references / targets

| Rule | Source coverage, % [95% CI] | Zero coverage, % | Half-source unreachable, % | 90% unreachable, % | Mean candidate rows (% of population) | Mean windows |
|---|---|---|---|---|---|---|
| Owner | 68.950 [67.952, 69.972] | 4.077 | 28.931 | 57.471 | 4,292.5 (6.55%) | 1.00 |
| Nearest adjacent | 80.111 [79.310, 80.926] | 1.221 | 15.552 | 45.044 | 8,566.7 (13.07%) | 2.00 |
| All adjacent | 91.296 [90.850, 91.751] | 0.024 | 3.760 | 26.245 | 23,740.5 (36.23%) | 5.42 |
| Two hops | 97.897 [97.687, 98.104] | 0.000 | 0.391 | 7.300 | 48,584.4 (74.13%) | 11.39 |
| All windows | 100.000 [100.000, 100.000] | 0.000 | 0.000 | 0.000 | 65,536.0 (100.00%) | 16.00 |
| Ideal adjacent (oracle) | 85.448 [84.849, 86.063] | 0.024 | 8.740 | 39.551 | 8,753.0 (13.36%) | 2.00 |
| Ideal anywhere (oracle) | 87.396 [86.851, 87.938] | 0.000 | 6.030 | 37.256 | 8,298.6 (12.66%) | 2.00 |

| Paired change | Coverage change, pp [95% CI] | Half-source unreachable change, pp | Candidate-row change [95% CI] |
|---|---|---|---|
| Nearest adjacent minus Owner | 11.160 [10.630, 11.729] | -13.379 [-14.429, -12.353] | 4274.167 [4247.257, 4302.318] |
| All adjacent minus Owner | 22.345 [21.548, 23.135] | -25.171 [-26.489, -23.853] | 19447.984 [19234.382, 19663.779] |
| Two hops minus All adjacent | 6.602 [6.203, 6.987] | -3.369 [-3.906, -2.881] | 24843.972 [24709.996, 24975.248] |
| Ideal adjacent (oracle) minus Nearest adjacent | 5.337 [4.956, 5.726] | -6.812 [-7.642, -6.030] | 186.304 [153.762, 218.852] |
| Ideal anywhere (oracle) minus Ideal adjacent (oracle) | 1.948 [1.750, 2.160] | -2.710 [-3.198, -2.245] | -454.376 [-482.754, -423.916] |
| All windows minus Two hops | 2.103 [1.896, 2.313] | -0.391 [-0.586, -0.220] | 16951.551 [16637.127, 17267.131] |

[Full quantiles, boundary/interior/window cohorts, source mass by hop and per-query selections](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-coverage-v1/65536.json). Identity checks reproduce H5 owner coverage with maximum absolute arithmetic difference0, and exact candidate counts. Conditional family intervals cover the fixed4,096 exposed queries; quantiles are descriptive.

### 262144 references / targets

| Rule | Source coverage, % [95% CI] | Zero coverage, % | Half-source unreachable, % | 90% unreachable, % | Mean candidate rows (% of population) | Mean windows |
|---|---|---|---|---|---|---|
| Owner | 73.885 [72.938, 74.857] | 2.905 | 24.292 | 48.633 | 17,173.9 (6.55%) | 1.00 |
| Nearest adjacent | 84.798 [84.049, 85.531] | 0.879 | 11.743 | 34.424 | 34,266.9 (13.07%) | 2.00 |
| All adjacent | 94.430 [94.056, 94.805] | 0.024 | 2.051 | 17.358 | 94,960.4 (36.22%) | 5.42 |
| Two hops | 98.924 [98.768, 99.069] | 0.000 | 0.171 | 3.247 | 194,284.6 (74.11%) | 11.39 |
| All windows | 100.000 [100.000, 100.000] | 0.000 | 0.000 | 0.000 | 262,144.0 (100.00%) | 16.00 |
| Ideal adjacent (oracle) | 89.674 [89.152, 90.231] | 0.024 | 5.420 | 29.224 | 35,059.6 (13.37%) | 2.00 |
| Ideal anywhere (oracle) | 90.872 [90.407, 91.362] | 0.000 | 3.687 | 27.954 | 33,035.3 (12.60%) | 2.00 |

| Paired change | Coverage change, pp [95% CI] | Half-source unreachable change, pp | Candidate-row change [95% CI] |
|---|---|---|---|
| Nearest adjacent minus Owner | 10.913 [10.342, 11.512] | -12.549 [-13.574, -11.548] | 17092.986 [16986.117, 17206.050] |
| All adjacent minus Owner | 20.545 [19.722, 21.341] | -22.241 [-23.438, -20.972] | 77786.462 [76933.769, 78646.999] |
| Two hops minus All adjacent | 4.494 [4.167, 4.821] | -1.880 [-2.319, -1.489] | 99324.195 [98787.526, 99848.704] |
| Ideal adjacent (oracle) minus Nearest adjacent | 4.876 [4.482, 5.252] | -6.323 [-7.080, -5.591] | 792.672 [655.755, 920.754] |
| Ideal anywhere (oracle) minus Ideal adjacent (oracle) | 1.198 [1.025, 1.375] | -1.733 [-2.148, -1.343] | -2024.296 [-2134.793, -1910.444] |
| All windows minus Two hops | 1.076 [0.931, 1.232] | -0.171 [-0.317, -0.049] | 67859.396 [66606.389, 69115.447] |

[Full quantiles, boundary/interior/window cohorts, source mass by hop and per-query selections](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-coverage-v1/262144.json). Identity checks reproduce H5 owner coverage with maximum absolute arithmetic difference0, and exact candidate counts. Conditional family intervals cover the fixed4,096 exposed queries; quantiles are descriptive.

### 262144-fixed65536 references / targets

| Rule | Source coverage, % [95% CI] | Zero coverage, % | Half-source unreachable, % | 90% unreachable, % | Mean candidate rows (% of population) | Mean windows |
|---|---|---|---|---|---|---|
| Owner | 68.950 [67.952, 69.972] | 4.077 | 28.931 | 57.471 | 17,173.9 (6.55%) | 1.00 |
| Nearest adjacent | 80.111 [79.310, 80.926] | 1.221 | 15.552 | 45.044 | 34,266.9 (13.07%) | 2.00 |
| All adjacent | 91.296 [90.850, 91.751] | 0.024 | 3.760 | 26.245 | 94,960.4 (36.22%) | 5.42 |
| Two hops | 97.897 [97.687, 98.104] | 0.000 | 0.391 | 7.300 | 194,284.6 (74.11%) | 11.39 |
| All windows | 100.000 [100.000, 100.000] | 0.000 | 0.000 | 0.000 | 262,144.0 (100.00%) | 16.00 |
| Ideal adjacent (oracle) | 85.448 [84.849, 86.063] | 0.024 | 8.740 | 39.551 | 35,031.2 (13.36%) | 2.00 |
| Ideal anywhere (oracle) | 87.396 [86.851, 87.938] | 0.000 | 6.030 | 37.256 | 33,336.5 (12.72%) | 2.00 |

| Paired change | Coverage change, pp [95% CI] | Half-source unreachable change, pp | Candidate-row change [95% CI] |
|---|---|---|---|
| Nearest adjacent minus Owner | 11.160 [10.630, 11.729] | -13.379 [-14.429, -12.353] | 17092.986 [16986.117, 17206.050] |
| All adjacent minus Owner | 22.345 [21.548, 23.135] | -25.171 [-26.489, -23.853] | 77786.462 [76933.769, 78646.999] |
| Two hops minus All adjacent | 6.602 [6.203, 6.987] | -3.369 [-3.906, -2.881] | 99324.195 [98787.526, 99848.704] |
| Ideal adjacent (oracle) minus Nearest adjacent | 5.337 [4.956, 5.726] | -6.812 [-7.642, -6.030] | 764.237 [632.364, 894.222] |
| Ideal anywhere (oracle) minus Ideal adjacent (oracle) | 1.948 [1.750, 2.160] | -2.710 [-3.198, -2.245] | -1694.631 [-1806.448, -1576.862] |
| All windows minus Two hops | 2.103 [1.896, 2.313] | -0.391 [-0.586, -0.220] | 67859.396 [66606.389, 69115.447] |

[Full quantiles, boundary/interior/window cohorts, source mass by hop and per-query selections](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-coverage-v1/262144-fixed65536.json). Identity checks reproduce H5 owner coverage with maximum absolute arithmetic difference0, and exact candidate counts. Conditional family intervals cover the fixed4,096 exposed queries; quantiles are descriptive.

[Density comparison](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-coverage-v1/density.json) verifies that fixed65K source targets preserve every selection and coverage while candidate payload grows to262K. Changing current source targets is a separate paired contrast. Candidate crowding can still worsen achieved ranking at unchanged coverage; no ranking is measured here.

Validity, mechanism, utility and promotion remain separate. Original B15/harm gates apply to actual ranking studies and are unchanged. Coverage cannot substitute for recovery. Missing, invalid or cost-limited cells remain unresolved; no new layout or learned selector is automatically admitted.
