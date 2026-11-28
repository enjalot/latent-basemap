# probes — coarse students

Common baseline: UC_W2048_D3. Global-visibility recall and tail metrics recover mass-15 source truth and are percentages, with pointwise 95% paired-family intervals on the 4096 development families. Intervals are not adjusted for exposed target/recipe selection. Package sizes are bytes and request times are milliseconds. No protected panel was used.

| Dataset / model / routing / references | R0.1% | R1% | Tail10% | Package bytes | Warm singleton ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| openalex/S8_MSE_PB__none/2000000 | 24.686 [23.979, 25.412] | 69.661 [68.745, 70.599] | 6.242 [5.827, 6.642] | 8,580,181 | 4.694 |
| openalex/S8_MSE_PB__none/4000000 | 26.533 [25.796, 27.279] | 71.829 [70.931, 72.731] | 5.597 [5.200, 5.978] | 8,580,181 | 4.694 |
| monet/S8_MSE_PB__none/2000000 | 41.890 [40.854, 42.925] | 83.379 [82.510, 84.256] | 3.221 [2.853, 3.597] | 8,580,181 | 5.579 |
| monet/S8_MSE_PB__none/4000000 | 43.674 [42.633, 44.715] | 84.093 [83.236, 84.937] | 3.088 [2.725, 3.460] | 8,580,181 | 5.579 |
| openalex/S8_RANK_PB__none/2000000 | 20.505 [19.865, 21.143] | 66.624 [65.713, 67.565] | 5.760 [5.365, 6.152] | 8,580,181 | 4.821 |
| openalex/S8_RANK_PB__none/4000000 | 22.103 [21.436, 22.764] | 68.773 [67.865, 69.681] | 5.086 [4.714, 5.462] | 8,580,181 | 4.821 |
| monet/S8_RANK_PB__none/2000000 | 42.065 [41.022, 43.101] | 83.291 [82.415, 84.149] | 3.011 [2.671, 3.366] | 8,580,181 | 5.139 |
| monet/S8_RANK_PB__none/4000000 | 43.989 [42.935, 45.024] | 84.147 [83.293, 84.998] | 2.944 [2.598, 3.298] | 8,580,181 | 5.139 |
| openalex/S34_MSE_PB__none/2000000 | 23.866 [23.167, 24.552] | 69.471 [68.576, 70.407] | 6.602 [6.177, 7.026] | 34,132,693 | 4.889 |
| openalex/S34_MSE_PB__none/4000000 | 25.638 [24.930, 26.370] | 71.458 [70.558, 72.376] | 5.876 [5.464, 6.281] | 34,132,693 | 4.889 |
| monet/S34_MSE_PB__none/2000000 | 40.750 [39.743, 41.768] | 82.951 [82.059, 83.831] | 3.311 [2.952, 3.700] | 34,132,693 | 4.899 |
| monet/S34_MSE_PB__none/4000000 | 42.347 [41.330, 43.390] | 83.538 [82.651, 84.411] | 3.158 [2.796, 3.540] | 34,132,693 | 4.899 |
| openalex/S34_RANK_PB__none/2000000 | 19.256 [18.647, 19.873] | 65.352 [64.443, 66.263] | 6.169 [5.750, 6.580] | 34,132,693 | 4.866 |
| openalex/S34_RANK_PB__none/4000000 | 20.532 [19.897, 21.169] | 67.318 [66.405, 68.250] | 5.594 [5.186, 6.006] | 34,132,693 | 4.866 |
| monet/S34_RANK_PB__none/2000000 | 38.032 [37.033, 39.059] | 80.760 [79.811, 81.685] | 3.193 [2.842, 3.568] | 34,132,693 | 5.128 |
| monet/S34_RANK_PB__none/4000000 | 39.661 [38.659, 40.682] | 81.589 [80.669, 82.498] | 3.044 [2.695, 3.405] | 34,132,693 | 5.128 |

Paired differences from the selected existing map, in percentage points:

| Profile | R0.1% | R1% | Tail10% |
| --- | ---: | ---: | ---: |
| openalex/S8_MSE_PB__none/2000000 | -34.922 [-35.749, -34.077] | -7.625 [-8.250, -7.010] | -2.228 [-2.544, -1.908] |
| openalex/S8_MSE_PB__none/4000000 | -35.835 [-36.683, -34.984] | -7.220 [-7.856, -6.592] | -2.225 [-2.559, -1.895] |
| monet/S8_MSE_PB__none/2000000 | -42.028 [-42.979, -41.095] | -7.275 [-7.946, -6.611] | -0.573 [-0.868, -0.275] |
| monet/S8_MSE_PB__none/4000000 | -41.038 [-41.984, -40.096] | -6.816 [-7.469, -6.154] | -0.643 [-0.941, -0.340] |
| openalex/S8_RANK_PB__none/2000000 | -39.103 [-39.980, -38.236] | -10.662 [-11.362, -9.989] | -2.710 [-3.058, -2.365] |
| openalex/S8_RANK_PB__none/4000000 | -40.265 [-41.147, -39.368] | -10.277 [-10.990, -9.577] | -2.736 [-3.099, -2.370] |
| monet/S8_RANK_PB__none/2000000 | -41.852 [-42.809, -40.921] | -7.363 [-8.050, -6.683] | -0.783 [-1.074, -0.485] |
| monet/S8_RANK_PB__none/4000000 | -40.723 [-41.704, -39.808] | -6.763 [-7.425, -6.099] | -0.786 [-1.086, -0.472] |
| openalex/S34_MSE_PB__none/2000000 | -35.742 [-36.569, -34.915] | -7.816 [-8.421, -7.204] | -1.868 [-2.205, -1.532] |
| openalex/S34_MSE_PB__none/4000000 | -36.730 [-37.557, -35.881] | -7.591 [-8.223, -6.965] | -1.947 [-2.295, -1.608] |
| monet/S34_MSE_PB__none/2000000 | -43.167 [-44.100, -42.205] | -7.703 [-8.372, -7.057] | -0.483 [-0.783, -0.173] |
| monet/S34_MSE_PB__none/4000000 | -42.365 [-43.289, -41.416] | -7.371 [-8.024, -6.720] | -0.573 [-0.872, -0.265] |
| openalex/S34_RANK_PB__none/2000000 | -40.352 [-41.232, -39.499] | -11.935 [-12.616, -11.265] | -2.301 [-2.666, -1.951] |
| openalex/S34_RANK_PB__none/4000000 | -41.836 [-42.712, -40.941] | -11.732 [-12.424, -11.043] | -2.228 [-2.593, -1.867] |
| monet/S34_RANK_PB__none/2000000 | -45.885 [-46.807, -44.941] | -9.894 [-10.614, -9.193] | -0.601 [-0.913, -0.288] |
| monet/S34_RANK_PB__none/4000000 | -45.050 [-46.007, -44.098] | -9.321 [-10.023, -8.604] | -0.687 [-0.994, -0.376] |

[All six budgets, tail metrics and registered paired contrasts](probes-all-metrics.csv). Complete fit traces, gradient calibration, request timings, package bindings and bootstrap draws are retained under `gsv:/data2/latent-basemap-research/coarse-20261109/reports/probes`. Package bytes exclude the upstream encoder/PCA and shared runtime; placement consumes only canonical vectors and packaged weights.

This generated evidence page precedes root interpretation and independent scalar claims review. A high selection utility alone does not establish a strict coarse win.
