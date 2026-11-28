# What changes between fitted and unseen queries?

Updated 2026-10-29T13:03:21.562405+00:00. [Campaign](README.md) · [Register](register.md) · [Paired model comparisons](comparison-report.md)

**8/8 analysis blocks complete.** All comparisons use the same clean 1M reference identities. Stream-A heads trained on the 512 A query records; the 512 B, 512 C and 4,096 development queries were excluded from their training supports. Whole-family closure is inherited from the frozen role construction.

**These are observed query-population gaps.** A, B, C and development contain different queries. Only A heads were trained, so the plan’s comparison of the same queries under A/B/C heads remains unrun. A larger gap can reflect query composition as well as training membership. This analysis was registered after the core role means were inspected and remains exploratory.

The primary gap is mean(A) minus the equally weighted B/C means. A-minus-development is retained as a secondary readout. Changes of either gap across models use the same queries within each group. The bootstrap resamples families separately within A/B/C/development and jointly across all models in a block. It estimates conditional query uncertainty, without neural-fit or training-draw variation.


![monet observed fitted/unseen gaps](figures/fitted-unseen-monet.svg)

![openalex observed fitted/unseen gaps](figures/fitted-unseen-openalex.svg)

## Monet / core

Observed gaps below are percentage points with conditional 95% intervals. A positive recovery gap favors fitted A queries; a positive zero-recovery gap means more A queries fail. A zero-crossing interval is not equivalence.

| Model / support / work | A−mean(B,C): B15 [CI] | B250 [CI] | B2000 [CI] | Zero B15 [CI] | A−dev: B15 [CI] |
|---|---|---|---|---|---|
| 1M / w1024 / 2D / u323102 | +0.827 [-0.254, +1.947] | +3.411 [-0.144, +7.207] | +2.839 [+0.123, +5.378] | -5.469 [-10.547, -0.388] | +0.721 [-0.217, +1.667] |
| 1M / w2048 / 2D / u323102 | +0.964 [-0.254, +2.285] | +2.650 [-0.931, +6.081] | +2.337 [-0.300, +4.850] | -6.152 [-11.328, -0.781] | +1.134 [+0.060, +2.271] |
| 4M / w1024 / 2D / u323102 | +0.983 [-0.078, +2.116] | +1.484 [-2.142, +5.281] | +0.547 [-2.253, +3.282] | -4.492 [-9.570, +0.977] | +0.947 [+0.031, +1.971] |
| 4M / w2048 / 2D / u323102 | +0.428 [-0.692, +1.594] | +1.232 [-2.445, +4.920] | +1.621 [-1.048, +4.304] | +1.074 [-4.202, +6.445] | +0.131 [-0.853, +1.219] |
| 1M / w1024 / 2D / u650874 | +2.311 [+0.983, +3.620] | +5.996 [+2.440, +9.565] | +4.043 [+1.471, +6.511] | -11.133 [-16.409, -5.957] | +2.246 [+1.076, +3.420] |
| 1M / w2048 / 2D / u650874 | +2.168 [+0.736, +3.666] | +4.681 [+1.067, +8.158] | +2.910 [+0.228, +5.391] | -9.570 [-14.648, -4.392] | +2.103 [+0.815, +3.442] |
| 4M / w1024 / 2D / u650874 | +0.534 [-0.677, +1.849] | +2.116 [-1.537, +5.886] | +2.246 [-0.202, +4.616] | -1.758 [-6.934, +3.711] | +0.402 [-0.666, +1.522] |
| 4M / w2048 / 2D / u650874 | +1.641 [+0.247, +3.106] | +3.262 [-0.150, +6.882] | +2.220 [-0.189, +4.701] | -3.125 [-8.108, +1.953] | +0.832 [-0.420, +2.106] |

The next table reports the change in the A−mean(B,C) gap under each intervention. A negative recovery entry means that the fitted advantage became smaller; it does not say whether both groups improved or worsened. The separate group means below and full endpoint profiles supply that information.

| Intervention | Change of B15 gap [CI] | Change of B250 gap [CI] | Change of B2000 gap [CI] |
|---|---|---|---|
| long_minus_short_n1000000_w1024 | +1.484 [+0.351, +2.591] | +2.585 [+0.742, +4.349] | +1.204 [-0.039, +2.546] |
| long_minus_short_n1000000_w2048 | +1.204 [+0.019, +2.376] | +2.031 [+0.286, +3.770] | +0.573 [-0.554, +1.771] |
| long_minus_short_n4000000_w1024 | -0.449 [-1.491, +0.625] | +0.632 [-1.406, +2.586] | +1.699 [+0.306, +3.132] |
| long_minus_short_n4000000_w2048 | +1.212 [+0.029, +2.335] | +2.029 [+0.128, +3.872] | +0.599 [-0.716, +1.921] |
| support_at_1024_u323102 | +0.156 [-0.931, +1.289] | -1.927 [-4.362, +0.755] | -2.292 [-4.121, -0.260] |
| support_at_1024_u650874 | -1.777 [-2.962, -0.586] | -3.880 [-5.951, -1.504] | -1.797 [-3.354, -0.234] |
| support_at_2048_u323102 | -0.535 [-1.758, +0.697] | -1.417 [-3.783, +0.995] | -0.716 [-2.325, +1.023] |
| support_at_2048_u650874 | -0.527 [-1.836, +0.827] | -1.419 [-3.574, +0.684] | -0.690 [-2.253, +1.016] |
| width_at_1m_u323102 | +0.137 [-1.003, +1.348] | -0.762 [-3.001, +1.445] | -0.501 [-2.175, +1.139] |
| width_at_1m_u650874 | -0.143 [-1.413, +1.113] | -1.315 [-3.197, +0.482] | -1.133 [-2.592, +0.313] |
| width_at_4m_u323102 | -0.555 [-1.747, +0.616] | -0.252 [-2.643, +2.139] | +1.074 [-0.899, +3.034] |
| width_at_4m_u650874 | +1.107 [-0.202, +2.370] | +1.146 [-0.775, +3.118] | -0.026 [-1.394, +1.387] |
| width_support_interaction_u323102 | -0.692 [-2.399, +0.915] | +0.510 [-2.774, +3.770] | +1.576 [-0.885, +3.978] |
| width_support_interaction_u650874 | +1.250 [-0.443, +2.949] | +2.461 [-0.267, +5.111] | +1.107 [-0.951, +3.249] |

| Model / support / work | A: B15 / B250 (%) | B: B15 / B250 (%) | C: B15 / B250 (%) | Dev: B15 / B250 (%) |
|---|---|---|---|---|
| 1M / w1024 / 2D / u323102 | 7.956 / 57.695 | 7.487 / 55.846 | 6.771 / 52.721 | 7.235 / 53.592 |
| 1M / w2048 / 2D / u323102 | 9.544 / 61.042 | 9.206 / 59.766 | 7.956 / 57.018 | 8.410 / 56.354 |
| 4M / w1024 / 2D / u323102 | 7.708 / 54.010 | 7.148 / 53.880 | 6.302 / 51.172 | 6.761 / 52.482 |
| 4M / w2048 / 2D / u323102 | 7.813 / 56.667 | 7.409 / 56.419 | 7.360 / 54.449 | 7.682 / 54.995 |
| 1M / w1024 / 2D / u650874 | 11.003 / 63.906 | 9.336 / 59.336 | 8.047 / 56.484 | 8.757 / 57.645 |
| 1M / w2048 / 2D / u650874 | 12.018 / 66.029 | 10.208 / 63.698 | 9.492 / 58.997 | 9.915 / 59.985 |
| 4M / w1024 / 2D / u650874 | 9.219 / 60.964 | 9.583 / 60.521 | 7.786 / 57.174 | 8.817 / 58.706 |
| 4M / w2048 / 2D / u650874 | 11.237 / 64.909 | 10.885 / 63.099 | 8.307 / 60.195 | 10.405 / 61.683 |

[All six budgets, zero fractions, mean inverse requirements, severity gaps, secondary contrasts, coefficients and endpoint profile links](/data2/latent-basemap-research/universality-capacity-20261028/reports/fitted-unseen-monet-core-v1.json) (gsv). Every endpoint retains its full tail/coverage/density/cost profile.

## Monet / dimension

Observed gaps below are percentage points with conditional 95% intervals. A positive recovery gap favors fitted A queries; a positive zero-recovery gap means more A queries fail. A zero-crossing interval is not equivalence.

| Model / support / work | A−mean(B,C): B15 [CI] | B250 [CI] | B2000 [CI] | Zero B15 [CI] | A−dev: B15 [CI] |
|---|---|---|---|---|---|
| 4M / w1024 / 2D / u323102 | +0.983 [-0.078, +2.116] | +1.484 [-2.142, +5.281] | +0.547 [-2.253, +3.282] | -4.492 [-9.570, +0.977] | +0.947 [+0.031, +1.971] |
| 4M / w1024 / 16D / u323102 | +1.589 [+0.124, +3.067] | +1.543 [-1.875, +4.917] | +0.599 [-1.915, +2.989] | -4.590 [-9.375, +0.488] | +1.248 [+0.031, +2.637] |
| 4M / w1024 / 2D / u650874 | +0.534 [-0.677, +1.849] | +2.116 [-1.537, +5.886] | +2.246 [-0.202, +4.616] | -1.758 [-6.934, +3.711] | +0.402 [-0.666, +1.522] |
| 4M / w1024 / 16D / u650874 | +1.940 [+0.404, +3.620] | +1.745 [-1.517, +5.033] | +1.302 [-1.055, +3.587] | -3.809 [-8.496, +0.977] | +1.527 [+0.190, +3.049] |

The next table reports the change in the A−mean(B,C) gap under each intervention. A negative recovery entry means that the fitted advantage became smaller; it does not say whether both groups improved or worsened. The separate group means below and full endpoint profiles supply that information.

| Intervention | Change of B15 gap [CI] | Change of B250 gap [CI] | Change of B2000 gap [CI] |
|---|---|---|---|
| d16_minus_d2_u323102 | +0.605 [-0.762, +1.895] | +0.059 [-2.344, +2.442] | +0.052 [-1.810, +1.803] |
| d16_minus_d2_u650874 | +1.406 [+0.059, +2.741] | -0.371 [-2.487, +1.816] | -0.944 [-2.311, +0.424] |

| Model / support / work | A: B15 / B250 (%) | B: B15 / B250 (%) | C: B15 / B250 (%) | Dev: B15 / B250 (%) |
|---|---|---|---|---|
| 4M / w1024 / 2D / u323102 | 7.708 / 54.010 | 7.148 / 53.880 | 6.302 / 51.172 | 6.761 / 52.482 |
| 4M / w1024 / 16D / u323102 | 13.359 / 63.190 | 12.135 / 62.552 | 11.406 / 60.742 | 12.111 / 61.257 |
| 4M / w1024 / 2D / u650874 | 9.219 / 60.964 | 9.583 / 60.521 | 7.786 / 57.174 | 8.817 / 58.706 |
| 4M / w1024 / 16D / u650874 | 15.065 / 67.487 | 13.698 / 66.771 | 12.552 / 64.714 | 13.538 / 64.714 |

[All six budgets, zero fractions, mean inverse requirements, severity gaps, secondary contrasts, coefficients and endpoint profile links](/data2/latent-basemap-research/universality-capacity-20261028/reports/fitted-unseen-monet-dimension-v1.json) (gsv). Every endpoint retains its full tail/coverage/density/cost profile.

## Monet / large

Observed gaps below are percentage points with conditional 95% intervals. A positive recovery gap favors fitted A queries; a positive zero-recovery gap means more A queries fail. A zero-crossing interval is not equivalence.

| Model / support / work | A−mean(B,C): B15 [CI] | B250 [CI] | B2000 [CI] | Zero B15 [CI] | A−dev: B15 [CI] |
|---|---|---|---|---|---|
| 1M / w2048 / 2D / u323102 | +0.964 [-0.254, +2.285] | +2.650 [-0.931, +6.081] | +2.337 [-0.300, +4.850] | -6.152 [-11.328, -0.781] | +1.134 [+0.060, +2.271] |
| 1M / w4096 / 2D / u323102 | +2.370 [+1.088, +3.744] | +4.355 [+0.931, +7.929] | +2.188 [-0.475, +4.682] | -9.473 [-14.551, -4.395] | +1.777 [+0.626, +3.007] |

The next table reports the change in the A−mean(B,C) gap under each intervention. A negative recovery entry means that the fitted advantage became smaller; it does not say whether both groups improved or worsened. The separate group means below and full endpoint profiles supply that information.

| Intervention | Change of B15 gap [CI] | Change of B250 gap [CI] | Change of B2000 gap [CI] |
|---|---|---|---|
| large_minus_medium_Wshort | +1.407 [+0.248, +2.651] | +1.705 [-0.379, +3.861] | -0.150 [-1.764, +1.530] |

| Model / support / work | A: B15 / B250 (%) | B: B15 / B250 (%) | C: B15 / B250 (%) | Dev: B15 / B250 (%) |
|---|---|---|---|---|
| 1M / w2048 / 2D / u323102 | 9.544 / 61.042 | 9.206 / 59.766 | 7.956 / 57.018 | 8.410 / 56.354 |
| 1M / w4096 / 2D / u323102 | 10.997 / 63.346 | 8.971 / 60.872 | 8.281 / 57.109 | 9.220 / 57.913 |

[All six budgets, zero fractions, mean inverse requirements, severity gaps, secondary contrasts, coefficients and endpoint profile links](/data2/latent-basemap-research/universality-capacity-20261028/reports/fitted-unseen-monet-large-v1.json) (gsv). Every endpoint retains its full tail/coverage/density/cost profile.

## Monet / native

Observed gaps below are percentage points with conditional 95% intervals. A positive recovery gap favors fitted A queries; a positive zero-recovery gap means more A queries fail. A zero-crossing interval is not equivalence.

| Model / support / work | A−mean(B,C): B15 [CI] | B250 [CI] | B2000 [CI] | Zero B15 [CI] | A−dev: B15 [CI] |
|---|---|---|---|---|---|
| native UMAP / 1M / 200 epochs | -2.064 [-3.288, -0.807] | -6.439 [-10.183, -2.611] | -3.385 [-6.719, +0.156] | +12.988 [+8.008, +18.066] | -2.279 [-3.354, -1.216] |
| 1M / w1024 / 2D / u650874 | +2.311 [+0.983, +3.620] | +5.996 [+2.440, +9.565] | +4.043 [+1.471, +6.511] | -11.133 [-16.409, -5.957] | +2.246 [+1.076, +3.420] |
| 1M / w2048 / 2D / u650874 | +2.168 [+0.736, +3.666] | +4.681 [+1.067, +8.158] | +2.910 [+0.228, +5.391] | -9.570 [-14.648, -4.392] | +2.103 [+0.815, +3.442] |

The next table reports the change in the A−mean(B,C) gap under each intervention. A negative recovery entry means that the fitted advantage became smaller; it does not say whether both groups improved or worsened. The separate group means below and full endpoint profiles supply that information.

| Intervention | Change of B15 gap [CI] | Change of B250 gap [CI] | Change of B2000 gap [CI] |
|---|---|---|---|
| neural_medium_minus_native_recipe | +4.232 [+2.767, +5.632] | +11.120 [+7.936, +14.049] | +6.296 [+3.574, +8.874] |
| neural_small_minus_native_recipe | +4.375 [+2.923, +5.703] | +12.435 [+9.420, +15.176] | +7.428 [+4.824, +9.961] |

| Model / support / work | A: B15 / B250 (%) | B: B15 / B250 (%) | C: B15 / B250 (%) | Dev: B15 / B250 (%) |
|---|---|---|---|---|
| native UMAP / 1M / 200 epochs | 5.208 / 39.674 | 8.073 / 48.320 | 6.471 / 43.906 | 7.487 / 46.149 |
| 1M / w1024 / 2D / u650874 | 11.003 / 63.906 | 9.336 / 59.336 | 8.047 / 56.484 | 8.757 / 57.645 |
| 1M / w2048 / 2D / u650874 | 12.018 / 66.029 | 10.208 / 63.698 | 9.492 / 58.997 | 9.915 / 59.985 |

[All six budgets, zero fractions, mean inverse requirements, severity gaps, secondary contrasts, coefficients and endpoint profile links](/data2/latent-basemap-research/universality-capacity-20261028/reports/fitted-unseen-monet-native-v1.json) (gsv). Every endpoint retains its full tail/coverage/density/cost profile.

## Openalex / core

Observed gaps below are percentage points with conditional 95% intervals. A positive recovery gap favors fitted A queries; a positive zero-recovery gap means more A queries fail. A zero-crossing interval is not equivalence.

| Model / support / work | A−mean(B,C): B15 [CI] | B250 [CI] | B2000 [CI] | Zero B15 [CI] | A−dev: B15 [CI] |
|---|---|---|---|---|---|
| 1M / w1024 / 2D / u323102 | +0.371 [-0.098, +0.879] | +2.005 [-0.443, +4.487] | +5.313 [+2.200, +8.601] | -4.395 [-8.792, +0.293] | +0.339 [-0.075, +0.793] |
| 1M / w2048 / 2D / u323102 | +1.250 [+0.618, +1.888] | +3.743 [+1.146, +6.543] | +5.234 [+2.233, +8.490] | -9.863 [-14.453, -4.980] | +1.061 [+0.488, +1.654] |
| 4M / w1024 / 2D / u323102 | +0.072 [-0.475, +0.651] | +1.159 [-1.087, +3.529] | +3.548 [+0.273, +6.667] | +0.098 [-4.102, +4.199] | +0.008 [-0.444, +0.516] |
| 4M / w2048 / 2D / u323102 | +0.117 [-0.527, +0.840] | +0.553 [-1.875, +3.210] | +2.617 [-0.502, +5.807] | -0.195 [-4.980, +4.202] | +0.330 [-0.227, +0.994] |
| 1M / w1024 / 2D / u650874 | +0.957 [+0.313, +1.634] | +5.508 [+2.845, +8.165] | +6.081 [+3.163, +9.147] | -10.352 [-15.139, -5.664] | +1.077 [+0.505, +1.698] |
| 1M / w2048 / 2D / u650874 | +1.471 [+0.787, +2.201] | +5.957 [+3.060, +8.854] | +5.703 [+2.695, +9.024] | -12.109 [-16.992, -7.129] | +1.055 [+0.412, +1.756] |
| 4M / w1024 / 2D / u650874 | +0.339 [-0.319, +1.042] | +1.348 [-1.296, +4.004] | +4.590 [+1.575, +7.819] | -1.758 [-6.543, +3.320] | +0.326 [-0.247, +0.969] |
| 4M / w2048 / 2D / u650874 | +0.690 [-0.033, +1.498] | +2.695 [-0.026, +5.482] | +3.691 [+0.957, +6.738] | -8.984 [-13.967, -3.906] | +0.499 [-0.129, +1.234] |

The next table reports the change in the A−mean(B,C) gap under each intervention. A negative recovery entry means that the fitted advantage became smaller; it does not say whether both groups improved or worsened. The separate group means below and full endpoint profiles supply that information.

| Intervention | Change of B15 gap [CI] | Change of B250 gap [CI] | Change of B2000 gap [CI] |
|---|---|---|---|
| long_minus_short_n1000000_w1024 | +0.586 [-0.026, +1.230] | +3.503 [+1.882, +5.111] | +0.768 [-0.677, +2.234] |
| long_minus_short_n1000000_w2048 | +0.221 [-0.437, +0.885] | +2.214 [+0.644, +3.750] | +0.469 [-0.951, +1.927] |
| long_minus_short_n4000000_w1024 | +0.267 [-0.319, +0.840] | +0.189 [-1.393, +1.803] | +1.042 [-0.528, +2.643] |
| long_minus_short_n4000000_w2048 | +0.573 [-0.169, +1.276] | +2.142 [+0.410, +3.985] | +1.074 [-0.482, +2.578] |
| support_at_1024_u323102 | -0.299 [-0.937, +0.319] | -0.846 [-2.813, +1.036] | -1.764 [-4.089, +0.482] |
| support_at_1024_u650874 | -0.618 [-1.361, +0.065] | -4.160 [-6.022, -2.194] | -1.491 [-3.432, +0.378] |
| support_at_2048_u323102 | -1.133 [-1.764, -0.443] | -3.190 [-5.183, -1.093] | -2.617 [-4.772, -0.332] |
| support_at_2048_u650874 | -0.781 [-1.523, -0.059] | -3.262 [-5.273, -1.328] | -2.012 [-3.861, -0.163] |
| width_at_1m_u323102 | +0.879 [+0.221, +1.549] | +1.738 [-0.163, +3.744] | -0.078 [-1.940, +1.842] |
| width_at_1m_u650874 | +0.514 [-0.163, +1.172] | +0.449 [-1.289, +2.142] | -0.378 [-1.999, +1.289] |
| width_at_4m_u323102 | +0.046 [-0.599, +0.749] | -0.605 [-2.527, +1.387] | -0.931 [-3.099, +1.302] |
| width_at_4m_u650874 | +0.352 [-0.339, +1.042] | +1.348 [-0.372, +3.132] | -0.898 [-2.598, +0.847] |
| width_support_interaction_u323102 | -0.833 [-1.725, +0.072] | -2.344 [-4.942, +0.417] | -0.853 [-3.744, +2.142] |
| width_support_interaction_u650874 | -0.163 [-1.087, +0.781] | +0.898 [-1.563, +3.418] | -0.521 [-2.747, +1.739] |

| Model / support / work | A: B15 / B250 (%) | B: B15 / B250 (%) | C: B15 / B250 (%) | Dev: B15 / B250 (%) |
|---|---|---|---|---|
| 1M / w1024 / 2D / u323102 | 2.148 / 23.034 | 1.758 / 21.029 | 1.797 / 21.029 | 1.810 / 20.705 |
| 1M / w2048 / 2D / u323102 | 3.398 / 28.138 | 2.279 / 25.065 | 2.018 / 23.724 | 2.337 / 24.473 |
| 4M / w1024 / 2D / u323102 | 1.940 / 22.292 | 1.628 / 21.406 | 2.109 / 20.859 | 1.932 / 21.782 |
| 4M / w2048 / 2D / u323102 | 2.760 / 25.286 | 2.526 / 24.844 | 2.760 / 24.622 | 2.430 / 25.767 |
| 1M / w1024 / 2D / u650874 | 3.333 / 30.599 | 2.383 / 25.000 | 2.370 / 25.182 | 2.256 / 24.613 |
| 1M / w2048 / 2D / u650874 | 3.867 / 32.253 | 2.201 / 26.602 | 2.591 / 25.990 | 2.813 / 26.502 |
| 4M / w1024 / 2D / u650874 | 3.008 / 27.865 | 2.500 / 26.628 | 2.839 / 26.406 | 2.682 / 26.916 |
| 4M / w2048 / 2D / u650874 | 3.932 / 32.552 | 3.516 / 30.104 | 2.969 / 29.609 | 3.433 / 30.755 |

[All six budgets, zero fractions, mean inverse requirements, severity gaps, secondary contrasts, coefficients and endpoint profile links](/data2/latent-basemap-research/universality-capacity-20261028/reports/fitted-unseen-openalex-core-v1.json) (gsv). Every endpoint retains its full tail/coverage/density/cost profile.

## Openalex / dimension

Observed gaps below are percentage points with conditional 95% intervals. A positive recovery gap favors fitted A queries; a positive zero-recovery gap means more A queries fail. A zero-crossing interval is not equivalence.

| Model / support / work | A−mean(B,C): B15 [CI] | B250 [CI] | B2000 [CI] | Zero B15 [CI] | A−dev: B15 [CI] |
|---|---|---|---|---|---|
| 4M / w1024 / 2D / u323102 | +0.072 [-0.475, +0.651] | +1.159 [-1.087, +3.529] | +3.548 [+0.273, +6.667] | +0.098 [-4.102, +4.199] | +0.008 [-0.444, +0.516] |
| 4M / w1024 / 16D / u323102 | +0.723 [-0.313, +1.804] | +1.536 [-1.133, +4.154] | +2.129 [-0.593, +4.923] | -5.176 [-10.547, +0.002] | +0.563 [-0.340, +1.485] |
| 4M / w1024 / 2D / u650874 | +0.339 [-0.319, +1.042] | +1.348 [-1.296, +4.004] | +4.590 [+1.575, +7.819] | -1.758 [-6.543, +3.320] | +0.326 [-0.247, +0.969] |
| 4M / w1024 / 16D / u650874 | +0.866 [-0.221, +2.018] | +3.600 [+0.989, +6.348] | +3.177 [+0.469, +5.924] | -5.957 [-11.230, -0.586] | +0.659 [-0.316, +1.637] |

The next table reports the change in the A−mean(B,C) gap under each intervention. A negative recovery entry means that the fitted advantage became smaller; it does not say whether both groups improved or worsened. The separate group means below and full endpoint profiles supply that information.

| Intervention | Change of B15 gap [CI] | Change of B250 gap [CI] | Change of B2000 gap [CI] |
|---|---|---|---|
| d16_minus_d2_u323102 | +0.651 [-0.280, +1.628] | +0.378 [-1.660, +2.487] | -1.419 [-3.477, +0.808] |
| d16_minus_d2_u650874 | +0.527 [-0.371, +1.465] | +2.253 [+0.325, +4.232] | -1.413 [-3.203, +0.333] |

| Model / support / work | A: B15 / B250 (%) | B: B15 / B250 (%) | C: B15 / B250 (%) | Dev: B15 / B250 (%) |
|---|---|---|---|---|
| 4M / w1024 / 2D / u323102 | 1.940 / 22.292 | 1.628 / 21.406 | 2.109 / 20.859 | 1.932 / 21.782 |
| 4M / w1024 / 16D / u323102 | 7.292 / 37.969 | 6.393 / 35.625 | 6.745 / 37.240 | 6.729 / 36.763 |
| 4M / w1024 / 2D / u650874 | 3.008 / 27.865 | 2.500 / 26.628 | 2.839 / 26.406 | 2.682 / 26.916 |
| 4M / w1024 / 16D / u650874 | 7.565 / 39.961 | 6.185 / 36.068 | 7.214 / 36.654 | 6.906 / 37.441 |

[All six budgets, zero fractions, mean inverse requirements, severity gaps, secondary contrasts, coefficients and endpoint profile links](/data2/latent-basemap-research/universality-capacity-20261028/reports/fitted-unseen-openalex-dimension-v1.json) (gsv). Every endpoint retains its full tail/coverage/density/cost profile.

## Openalex / large

Observed gaps below are percentage points with conditional 95% intervals. A positive recovery gap favors fitted A queries; a positive zero-recovery gap means more A queries fail. A zero-crossing interval is not equivalence.

| Model / support / work | A−mean(B,C): B15 [CI] | B250 [CI] | B2000 [CI] | Zero B15 [CI] | A−dev: B15 [CI] |
|---|---|---|---|---|---|
| 1M / w2048 / 2D / u323102 | +1.250 [+0.618, +1.888] | +3.743 [+1.146, +6.543] | +5.234 [+2.233, +8.490] | -9.863 [-14.453, -4.980] | +1.061 [+0.488, +1.654] |
| 1M / w4096 / 2D / u323102 | +1.165 [+0.488, +1.869] | +5.072 [+2.408, +7.650] | +5.286 [+2.089, +8.503] | -8.105 [-12.988, -3.418] | +1.112 [+0.509, +1.768] |

The next table reports the change in the A−mean(B,C) gap under each intervention. A negative recovery entry means that the fitted advantage became smaller; it does not say whether both groups improved or worsened. The separate group means below and full endpoint profiles supply that information.

| Intervention | Change of B15 gap [CI] | Change of B250 gap [CI] | Change of B2000 gap [CI] |
|---|---|---|---|
| large_minus_medium_Wshort | -0.085 [-0.768, +0.625] | +1.328 [-0.677, +3.359] | +0.052 [-1.791, +1.882] |

| Model / support / work | A: B15 / B250 (%) | B: B15 / B250 (%) | C: B15 / B250 (%) | Dev: B15 / B250 (%) |
|---|---|---|---|---|
| 1M / w2048 / 2D / u323102 | 3.398 / 28.138 | 2.279 / 25.065 | 2.018 / 23.724 | 2.337 / 24.473 |
| 1M / w4096 / 2D / u323102 | 3.529 / 29.128 | 2.096 / 24.036 | 2.630 / 24.076 | 2.417 / 24.518 |

[All six budgets, zero fractions, mean inverse requirements, severity gaps, secondary contrasts, coefficients and endpoint profile links](/data2/latent-basemap-research/universality-capacity-20261028/reports/fitted-unseen-openalex-large-v1.json) (gsv). Every endpoint retains its full tail/coverage/density/cost profile.

## Openalex / native

Observed gaps below are percentage points with conditional 95% intervals. A positive recovery gap favors fitted A queries; a positive zero-recovery gap means more A queries fail. A zero-crossing interval is not equivalence.

| Model / support / work | A−mean(B,C): B15 [CI] | B250 [CI] | B2000 [CI] | Zero B15 [CI] | A−dev: B15 [CI] |
|---|---|---|---|---|---|
| native UMAP / 1M / 200 epochs | -0.482 [-1.153, +0.254] | -1.068 [-3.340, +1.257] | -0.020 [-3.314, +3.387] | +3.516 [-0.002, +7.227] | -0.679 [-1.240, -0.023] |
| 1M / w1024 / 2D / u650874 | +0.957 [+0.313, +1.634] | +5.508 [+2.845, +8.165] | +6.081 [+3.163, +9.147] | -10.352 [-15.139, -5.664] | +1.077 [+0.505, +1.698] |
| 1M / w2048 / 2D / u650874 | +1.471 [+0.787, +2.201] | +5.957 [+3.060, +8.854] | +5.703 [+2.695, +9.024] | -12.109 [-16.992, -7.129] | +1.055 [+0.412, +1.756] |

The next table reports the change in the A−mean(B,C) gap under each intervention. A negative recovery entry means that the fitted advantage became smaller; it does not say whether both groups improved or worsened. The separate group means below and full endpoint profiles supply that information.

| Intervention | Change of B15 gap [CI] | Change of B250 gap [CI] | Change of B2000 gap [CI] |
|---|---|---|---|
| neural_medium_minus_native_recipe | +1.953 [+1.159, +2.793] | +7.025 [+4.517, +9.466] | +5.723 [+2.962, +8.471] |
| neural_small_minus_native_recipe | +1.439 [+0.716, +2.227] | +6.576 [+4.212, +8.926] | +6.100 [+3.385, +8.770] |

| Model / support / work | A: B15 / B250 (%) | B: B15 / B250 (%) | C: B15 / B250 (%) | Dev: B15 / B250 (%) |
|---|---|---|---|---|
| native UMAP / 1M / 200 epochs | 1.458 / 14.974 | 1.875 / 16.133 | 2.005 / 15.951 | 2.137 / 16.717 |
| 1M / w1024 / 2D / u650874 | 3.333 / 30.599 | 2.383 / 25.000 | 2.370 / 25.182 | 2.256 / 24.613 |
| 1M / w2048 / 2D / u650874 | 3.867 / 32.253 | 2.201 / 26.602 | 2.591 / 25.990 | 2.813 / 26.502 |

[All six budgets, zero fractions, mean inverse requirements, severity gaps, secondary contrasts, coefficients and endpoint profile links](/data2/latent-basemap-research/universality-capacity-20261028/reports/fitted-unseen-openalex-native-v1.json) (gsv). Every endpoint retains its full tail/coverage/density/cost profile.

## Interpretation and remaining control

More support changes positive neighborhoods, negative-window range and per-record exposure under a fixed update budget. A smaller fitted advantage therefore cannot identify less memorization by itself. More width and more work are separate interventions. Native dimension changes the output head as well as geometry.

For the native UMAP baseline, A queries keep their fitted coordinates; unseen queries and clean references use the declared insertion recipe. Its 200 epochs and 100,000-record negative range differ from the neural 650,874 updates and 250,000 range at A1M. Their contrast compares complete reusable recipes, without isolating architecture or matching optimizer work.

The decisive missing membership control is the same query under independently trained A/B/C heads. That requires additional fits and remains deferred under the current exploratory preference. No outcome here replaces the original optimization gates, establishes universality or assesses promotion.
