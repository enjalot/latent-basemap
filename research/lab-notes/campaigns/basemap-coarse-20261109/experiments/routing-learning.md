# routing — coarse students

Common baseline: UC_W2048_D3. Global-visibility recall and tail metrics recover mass-15 source truth and are percentages, with pointwise 95% paired-family intervals on the 4096 development families. Intervals are not adjusted for exposed target/recipe selection. Package sizes are bytes and request times are milliseconds. No protected panel was used.

| Dataset / model / routing / references | R0.1% | R1% | Tail10% | Package bytes | Warm singleton ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| openalex/ROUTED_S8_MSE_PB__hard/2000000 | 24.818 [24.092, 25.565] | 68.760 [67.843, 69.694] | 6.787 [6.348, 7.223] | 8,574,143 | 5.417 |
| openalex/ROUTED_S8_MSE_PB__hard/4000000 | 26.652 [25.877, 27.435] | 70.791 [69.878, 71.724] | 6.055 [5.636, 6.481] | 8,574,143 | 5.417 |
| openalex/ROUTED_S8_MSE_PB__blend/2000000 | 25.374 [24.644, 26.123] | 69.442 [68.532, 70.374] | 6.533 [6.105, 6.958] | 8,574,143 | 5.949 |
| openalex/ROUTED_S8_MSE_PB__blend/4000000 | 27.192 [26.426, 27.974] | 71.595 [70.697, 72.511] | 5.812 [5.402, 6.230] | 8,574,143 | 5.949 |
| openalex/S8_MSE_PB__none/2000000 | 24.686 [23.979, 25.412] | 69.661 [68.745, 70.599] | 6.242 [5.827, 6.642] | 8,580,181 | 4.694 |
| openalex/S8_MSE_PB__none/4000000 | 26.533 [25.796, 27.279] | 71.829 [70.931, 72.731] | 5.597 [5.200, 5.978] | 8,580,181 | 4.694 |
| monet/ROUTED_S8_MSE_PB__hard/2000000 | 40.065 [39.010, 41.090] | 81.475 [80.573, 82.391] | 3.662 [3.268, 4.071] | 8,574,143 | 6.071 |
| monet/ROUTED_S8_MSE_PB__hard/4000000 | 41.776 [40.724, 42.822] | 82.008 [81.110, 82.918] | 3.499 [3.120, 3.892] | 8,574,143 | 6.071 |
| monet/ROUTED_S8_MSE_PB__blend/2000000 | 40.612 [39.564, 41.636] | 82.036 [81.143, 82.941] | 3.464 [3.089, 3.853] | 8,574,143 | 6.421 |
| monet/ROUTED_S8_MSE_PB__blend/4000000 | 42.358 [41.300, 43.410] | 82.624 [81.742, 83.516] | 3.332 [2.969, 3.708] | 8,574,143 | 6.421 |
| monet/S8_MSE_PB__none/2000000 | 41.890 [40.854, 42.925] | 83.379 [82.510, 84.256] | 3.221 [2.853, 3.597] | 8,580,181 | 5.579 |
| monet/S8_MSE_PB__none/4000000 | 43.674 [42.633, 44.715] | 84.093 [83.236, 84.937] | 3.088 [2.725, 3.460] | 8,580,181 | 5.579 |

Paired differences from the selected existing map, in percentage points:

| Profile | R0.1% | R1% | Tail10% |
| --- | ---: | ---: | ---: |
| openalex/ROUTED_S8_MSE_PB__hard/2000000 | -34.790 [-35.630, -33.966] | -8.527 [-9.168, -7.902] | -1.683 [-2.035, -1.330] |
| openalex/ROUTED_S8_MSE_PB__hard/4000000 | -35.716 [-36.589, -34.858] | -8.258 [-8.911, -7.593] | -1.768 [-2.129, -1.405] |
| openalex/ROUTED_S8_MSE_PB__blend/2000000 | -34.233 [-35.067, -33.398] | -7.845 [-8.481, -7.235] | -1.937 [-2.269, -1.593] |
| openalex/ROUTED_S8_MSE_PB__blend/4000000 | -35.176 [-36.035, -34.323] | -7.454 [-8.105, -6.816] | -2.010 [-2.360, -1.655] |
| openalex/S8_MSE_PB__none/2000000 | -34.922 [-35.749, -34.077] | -7.625 [-8.250, -7.010] | -2.228 [-2.544, -1.908] |
| openalex/S8_MSE_PB__none/4000000 | -35.835 [-36.683, -34.984] | -7.220 [-7.856, -6.592] | -2.225 [-2.559, -1.895] |
| monet/ROUTED_S8_MSE_PB__hard/2000000 | -43.853 [-44.798, -42.926] | -9.180 [-9.862, -8.516] | -0.132 [-0.451, 0.195] |
| monet/ROUTED_S8_MSE_PB__hard/4000000 | -42.936 [-43.880, -42.005] | -8.901 [-9.583, -8.237] | -0.231 [-0.542, 0.085] |
| monet/ROUTED_S8_MSE_PB__blend/2000000 | -43.306 [-44.245, -42.375] | -8.618 [-9.285, -7.961] | -0.330 [-0.645, -0.008] |
| monet/ROUTED_S8_MSE_PB__blend/4000000 | -42.354 [-43.286, -41.432] | -8.286 [-8.950, -7.627] | -0.399 [-0.713, -0.081] |
| monet/S8_MSE_PB__none/2000000 | -42.028 [-42.979, -41.095] | -7.275 [-7.946, -6.611] | -0.573 [-0.868, -0.275] |
| monet/S8_MSE_PB__none/4000000 | -41.038 [-41.984, -40.096] | -6.816 [-7.469, -6.154] | -0.643 [-0.941, -0.340] |

[All six budgets, tail metrics and registered paired contrasts](routing-all-metrics.csv). Complete fit traces, gradient calibration, request timings, package bindings and bootstrap draws are retained under `gsv:/data2/latent-basemap-research/coarse-20261109/reports/routing`. Package bytes exclude the upstream encoder/PCA and shared runtime; placement consumes only canonical vectors and packaged weights.

This generated evidence page precedes root interpretation and independent scalar claims review. A high selection utility alone does not establish a strict coarse win.
