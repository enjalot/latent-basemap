# warm-probes — coarse students

Common baseline: UC_W2048_D3. Global-visibility recall and tail metrics recover mass-15 source truth and are percentages, with pointwise 95% paired-family intervals on the 4096 development families. Intervals are not adjusted for exposed target/recipe selection. Package sizes are bytes and request times are milliseconds. No protected panel was used.

| Dataset / model / routing / references | R0.1% | R1% | Tail10% | Package bytes | Warm singleton ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| openalex/W14_MSE_PB__none/2000000 | 53.319 [52.363, 54.315] | 76.733 [75.928, 77.547] | 8.617 [8.112, 9.103] | 14,189,695 | 4.954 |
| openalex/W14_MSE_PB__none/4000000 | 56.146 [55.164, 57.168] | 78.416 [77.612, 79.230] | 7.935 [7.441, 8.431] | 14,189,695 | 4.954 |
| monet/W14_MSE_PB__none/2000000 | 76.720 [75.713, 77.699] | 90.234 [89.587, 90.868] | 3.560 [3.210, 3.919] | 14,189,695 | 4.996 |
| monet/W14_MSE_PB__none/4000000 | 77.791 [76.800, 78.755] | 90.537 [89.893, 91.170] | 3.470 [3.122, 3.830] | 14,189,695 | 4.996 |
| openalex/W14_RANK1_PB__none/2000000 | 53.503 [52.567, 54.466] | 77.645 [76.857, 78.436] | 7.661 [7.192, 8.120] | 14,189,695 | 4.793 |
| openalex/W14_RANK1_PB__none/4000000 | 56.362 [55.384, 57.362] | 79.297 [78.521, 80.094] | 7.013 [6.556, 7.480] | 14,189,695 | 4.793 |
| monet/W14_RANK1_PB__none/2000000 | 77.493 [76.532, 78.454] | 90.615 [89.984, 91.242] | 3.249 [2.917, 3.595] | 14,189,695 | 5.140 |
| monet/W14_RANK1_PB__none/4000000 | 78.442 [77.492, 79.396] | 90.885 [90.260, 91.506] | 3.234 [2.894, 3.584] | 14,189,695 | 5.140 |
| openalex/W14_RANK01_PB__none/2000000 | 53.595 [52.648, 54.583] | 76.909 [76.108, 77.718] | 8.525 [8.024, 9.009] | 14,189,695 | 4.882 |
| openalex/W14_RANK01_PB__none/4000000 | 56.398 [55.417, 57.417] | 78.529 [77.731, 79.342] | 7.852 [7.360, 8.341] | 14,189,695 | 4.882 |
| monet/W14_RANK01_PB__none/2000000 | 77.015 [76.021, 77.993] | 90.326 [89.676, 90.959] | 3.571 [3.218, 3.934] | 14,189,695 | 5.026 |
| monet/W14_RANK01_PB__none/4000000 | 78.029 [77.046, 78.993] | 90.640 [90.002, 91.270] | 3.481 [3.127, 3.848] | 14,189,695 | 5.026 |
| openalex/EXISTING_W1024_D3__none/2000000 | 57.837 [56.865, 58.805] | 76.829 [76.038, 77.635] | 8.896 [8.395, 9.399] | 14,189,695 | 5.597 |
| openalex/EXISTING_W1024_D3__none/4000000 | 60.487 [59.474, 61.465] | 78.600 [77.809, 79.403] | 8.200 [7.702, 8.703] | 14,189,695 | 5.597 |
| monet/EXISTING_W1024_D3__none/2000000 | 83.193 [82.354, 84.033] | 90.399 [89.761, 91.012] | 4.071 [3.688, 4.478] | 14,189,695 | 5.746 |
| monet/EXISTING_W1024_D3__none/4000000 | 83.934 [83.091, 84.759] | 90.757 [90.132, 91.367] | 3.931 [3.556, 4.323] | 14,189,695 | 5.746 |

Paired differences from the selected existing map, in percentage points:

| Profile | R0.1% | R1% | Tail10% |
| --- | ---: | ---: | ---: |
| openalex/W14_MSE_PB__none/2000000 | -6.289 [-6.834, -5.749] | -0.553 [-0.957, -0.151] | 0.146 [-0.116, 0.417] |
| openalex/W14_MSE_PB__none/4000000 | -6.222 [-6.800, -5.653] | -0.633 [-1.063, -0.213] | 0.112 [-0.173, 0.412] |
| monet/W14_MSE_PB__none/2000000 | -7.197 [-7.762, -6.632] | -0.420 [-0.742, -0.094] | -0.234 [-0.459, -0.018] |
| monet/W14_MSE_PB__none/4000000 | -6.921 [-7.459, -6.366] | -0.373 [-0.705, -0.028] | -0.260 [-0.482, -0.039] |
| openalex/W14_RANK1_PB__none/2000000 | -6.105 [-6.676, -5.558] | 0.358 [-0.050, 0.757] | -0.809 [-1.079, -0.532] |
| openalex/W14_RANK1_PB__none/4000000 | -6.006 [-6.595, -5.422] | 0.247 [-0.173, 0.664] | -0.809 [-1.105, -0.505] |
| monet/W14_RANK1_PB__none/2000000 | -6.424 [-6.981, -5.885] | -0.039 [-0.365, 0.291] | -0.545 [-0.775, -0.321] |
| monet/W14_RANK1_PB__none/4000000 | -6.270 [-6.808, -5.734] | -0.024 [-0.361, 0.319] | -0.496 [-0.721, -0.270] |
| openalex/W14_RANK01_PB__none/2000000 | -6.012 [-6.554, -5.477] | -0.378 [-0.781, 0.021] | 0.055 [-0.210, 0.324] |
| openalex/W14_RANK01_PB__none/4000000 | -5.970 [-6.541, -5.392] | -0.521 [-0.947, -0.099] | 0.029 [-0.254, 0.327] |
| monet/W14_RANK01_PB__none/2000000 | -6.903 [-7.461, -6.340] | -0.329 [-0.648, -0.005] | -0.223 [-0.451, -0.005] |
| monet/W14_RANK01_PB__none/4000000 | -6.683 [-7.230, -6.133] | -0.270 [-0.597, 0.067] | -0.249 [-0.472, -0.026] |
| openalex/EXISTING_W1024_D3__none/2000000 | -1.771 [-2.321, -1.247] | -0.457 [-0.933, 0.020] | 0.426 [0.041, 0.814] |
| openalex/EXISTING_W1024_D3__none/4000000 | -1.882 [-2.458, -1.325] | -0.449 [-0.947, 0.050] | 0.378 [-0.020, 0.780] |
| monet/EXISTING_W1024_D3__none/2000000 | -0.724 [-1.195, -0.254] | -0.256 [-0.656, 0.151] | 0.277 [-0.036, 0.594] |
| monet/EXISTING_W1024_D3__none/4000000 | -0.778 [-1.248, -0.304] | -0.153 [-0.555, 0.262] | 0.200 [-0.109, 0.518] |

[All six budgets, tail metrics and registered paired contrasts](warm-probes-all-metrics.csv). Complete fit traces, gradient calibration, request timings, package bindings and bootstrap draws are retained under `gsv:/data2/latent-basemap-research/coarse-20261109/reports/warm-probes`. Package bytes exclude the upstream encoder/PCA and shared runtime; placement consumes only canonical vectors and packaged weights.

This generated evidence page precedes root interpretation and independent scalar claims review. A high selection utility alone does not establish a strict coarse win.
