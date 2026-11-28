# architecture-probes — coarse students

Common baseline: UC_W2048_D3. Global-visibility recall and tail metrics recover mass-15 source truth and are percentages, with pointwise 95% paired-family intervals on the 4096 development families. Intervals are not adjusted for exposed target/recipe selection. Package sizes are bytes and request times are milliseconds. No protected panel was used.

| Dataset / model / routing / references | R0.1% | R1% | Tail10% | Package bytes | Warm singleton ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| openalex/RES8_MSE_PB__none/2000000 | 45.067 [44.103, 46.042] | 74.582 [73.721, 75.465] | 8.883 [8.385, 9.380] | 8,578,943 | 8.635 |
| openalex/S8_MSE_PB__none/2000000 | 24.686 [23.979, 25.412] | 69.661 [68.745, 70.599] | 6.242 [5.827, 6.642] | 8,580,181 | 4.694 |
| openalex/RES8_MSE_PB__none/4000000 | 47.371 [46.374, 48.382] | 76.156 [75.273, 77.048] | 8.232 [7.738, 8.730] | 8,578,943 | 8.635 |
| openalex/S8_MSE_PB__none/4000000 | 26.533 [25.796, 27.279] | 71.829 [70.931, 72.731] | 5.597 [5.200, 5.978] | 8,580,181 | 4.694 |
| monet/RES8_MSE_PB__none/2000000 | 74.821 [73.786, 75.837] | 88.838 [88.104, 89.546] | 4.051 [3.641, 4.469] | 8,578,943 | 5.793 |
| monet/S8_MSE_PB__none/2000000 | 41.890 [40.854, 42.925] | 83.379 [82.510, 84.256] | 3.221 [2.853, 3.597] | 8,580,181 | 5.579 |
| monet/RES8_MSE_PB__none/4000000 | 75.732 [74.712, 76.753] | 89.279 [88.564, 89.977] | 3.908 [3.501, 4.321] | 8,578,943 | 5.793 |
| monet/S8_MSE_PB__none/4000000 | 43.674 [42.633, 44.715] | 84.093 [83.236, 84.937] | 3.088 [2.725, 3.460] | 8,580,181 | 5.579 |
| openalex/RES34_MSE_PB__none/2000000 | 52.811 [51.841, 53.800] | 75.734 [74.915, 76.585] | 8.848 [8.333, 9.349] | 34,085,759 | 4.924 |
| openalex/S34_MSE_PB__none/2000000 | 23.866 [23.167, 24.552] | 69.471 [68.576, 70.407] | 6.602 [6.177, 7.026] | 34,132,693 | 4.889 |
| openalex/RES34_MSE_PB__none/4000000 | 55.256 [54.268, 56.265] | 77.466 [76.642, 78.298] | 8.201 [7.686, 8.700] | 34,085,759 | 4.924 |
| openalex/S34_MSE_PB__none/4000000 | 25.638 [24.930, 26.370] | 71.458 [70.558, 72.376] | 5.876 [5.464, 6.281] | 34,132,693 | 4.889 |
| monet/RES34_MSE_PB__none/2000000 | 79.276 [78.298, 80.231] | 89.655 [88.957, 90.324] | 3.944 [3.551, 4.354] | 34,085,759 | 5.382 |
| monet/S34_MSE_PB__none/2000000 | 40.750 [39.743, 41.768] | 82.951 [82.059, 83.831] | 3.311 [2.952, 3.700] | 34,132,693 | 4.899 |
| monet/RES34_MSE_PB__none/4000000 | 80.158 [79.196, 81.112] | 89.899 [89.207, 90.571] | 3.836 [3.451, 4.245] | 34,085,759 | 5.382 |
| monet/S34_MSE_PB__none/4000000 | 42.347 [41.330, 43.390] | 83.538 [82.651, 84.411] | 3.158 [2.796, 3.540] | 34,132,693 | 4.899 |

Paired differences from the selected existing map, in percentage points:

| Profile | R0.1% | R1% | Tail10% |
| --- | ---: | ---: | ---: |
| openalex/RES8_MSE_PB__none/2000000 | -14.541 [-15.205, -13.890] | -2.705 [-3.188, -2.228] | 0.413 [0.096, 0.742] |
| openalex/S8_MSE_PB__none/2000000 | -34.922 [-35.749, -34.077] | -7.625 [-8.250, -7.010] | -2.228 [-2.544, -1.908] |
| openalex/RES8_MSE_PB__none/4000000 | -14.997 [-15.690, -14.312] | -2.894 [-3.423, -2.373] | 0.410 [0.076, 0.757] |
| openalex/S8_MSE_PB__none/4000000 | -35.835 [-36.683, -34.984] | -7.220 [-7.856, -6.592] | -2.225 [-2.559, -1.895] |
| monet/RES8_MSE_PB__none/2000000 | -9.097 [-9.728, -8.486] | -1.816 [-2.227, -1.413] | 0.257 [-0.007, 0.524] |
| monet/S8_MSE_PB__none/2000000 | -42.028 [-42.979, -41.095] | -7.275 [-7.946, -6.611] | -0.573 [-0.868, -0.275] |
| monet/RES8_MSE_PB__none/4000000 | -8.979 [-9.601, -8.369] | -1.631 [-2.043, -1.235] | 0.177 [-0.081, 0.436] |
| monet/S8_MSE_PB__none/4000000 | -41.038 [-41.984, -40.096] | -6.816 [-7.469, -6.154] | -0.643 [-0.941, -0.340] |
| openalex/RES34_MSE_PB__none/2000000 | -6.797 [-7.363, -6.247] | -1.553 [-1.992, -1.130] | 0.378 [0.085, 0.674] |
| openalex/S34_MSE_PB__none/2000000 | -35.742 [-36.569, -34.915] | -7.816 [-8.421, -7.204] | -1.868 [-2.205, -1.532] |
| openalex/RES34_MSE_PB__none/4000000 | -7.113 [-7.699, -6.520] | -1.584 [-2.041, -1.134] | 0.379 [0.068, 0.698] |
| openalex/S34_MSE_PB__none/4000000 | -36.730 [-37.557, -35.881] | -7.591 [-8.223, -6.965] | -1.947 [-2.295, -1.608] |
| monet/RES34_MSE_PB__none/2000000 | -4.642 [-5.156, -4.136] | -0.999 [-1.370, -0.638] | 0.150 [-0.076, 0.384] |
| monet/S34_MSE_PB__none/2000000 | -43.167 [-44.100, -42.205] | -7.703 [-8.372, -7.057] | -0.483 [-0.783, -0.173] |
| monet/RES34_MSE_PB__none/4000000 | -4.554 [-5.072, -4.033] | -1.011 [-1.375, -0.653] | 0.106 [-0.120, 0.342] |
| monet/S34_MSE_PB__none/4000000 | -42.365 [-43.289, -41.416] | -7.371 [-8.024, -6.720] | -0.573 [-0.872, -0.265] |

[All six budgets, tail metrics and registered paired contrasts](architecture-probes-all-metrics.csv). Complete fit traces, gradient calibration, request timings, package bindings and bootstrap draws are retained under `gsv:/data2/latent-basemap-research/coarse-20261109/reports/architecture-probes`. Package bytes exclude the upstream encoder/PCA and shared runtime; placement consumes only canonical vectors and packaged weights.

This generated evidence page precedes root interpretation and independent scalar claims review. A high selection utility alone does not establish a strict coarse win.
