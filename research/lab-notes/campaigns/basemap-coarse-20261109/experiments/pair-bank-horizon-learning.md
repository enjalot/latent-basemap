# pair-bank-horizon — coarse students

Common baseline: UC_W2048_D3. Global-visibility recall and tail metrics recover mass-15 source truth and are percentages, with pointwise 95% paired-family intervals on the 4096 development families. Intervals are not adjusted for exposed target/recipe selection. Package sizes are bytes and request times are milliseconds. No protected panel was used.

| Dataset / model / routing / references | R0.1% | R1% | Tail10% | Package bytes | Warm singleton ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| openalex/RES34_RANK_FULL_U131__none/2000000 | 45.033 [44.098, 45.957] | 77.380 [76.598, 78.177] | 6.191 [5.796, 6.597] | 34,085,759 | 5.000 |
| openalex/RES34_RANK_FULL_U131__none/4000000 | 47.453 [46.504, 48.398] | 79.100 [78.307, 79.891] | 5.614 [5.216, 6.007] | 34,085,759 | 5.000 |
| monet/RES34_RANK_FULL_U131__none/2000000 | 72.826 [71.795, 73.840] | 90.454 [89.797, 91.074] | 2.944 [2.616, 3.298] | 34,085,759 | 5.090 |
| monet/RES34_RANK_FULL_U131__none/4000000 | 73.931 [72.922, 74.937] | 90.853 [90.207, 91.465] | 2.887 [2.555, 3.242] | 34,085,759 | 5.090 |
| openalex/RES34_RANK_FULL_PB__none/2000000 | 48.491 [47.554, 49.461] | 77.660 [76.870, 78.449] | 6.872 [6.431, 7.301] | 34,085,759 | 5.116 |
| openalex/RES34_MSE_U131__none/2000000 | 54.380 [53.377, 55.371] | 75.903 [75.081, 76.720] | 8.896 [8.395, 9.406] | 34,085,759 | 5.105 |
| openalex/EXISTING_W1024_D3__none/2000000 | 57.837 [56.865, 58.805] | 76.829 [76.038, 77.635] | 8.896 [8.395, 9.399] | 14,189,695 | 5.597 |
| openalex/RES34_RANK_FULL_PB__none/4000000 | 51.401 [50.444, 52.393] | 79.287 [78.501, 80.070] | 6.204 [5.773, 6.629] | 34,085,759 | 5.116 |
| openalex/RES34_MSE_U131__none/4000000 | 56.750 [55.719, 57.786] | 77.655 [76.838, 78.462] | 8.257 [7.749, 8.771] | 34,085,759 | 5.105 |
| openalex/EXISTING_W1024_D3__none/4000000 | 60.487 [59.474, 61.465] | 78.600 [77.809, 79.403] | 8.200 [7.702, 8.703] | 14,189,695 | 5.597 |
| monet/RES34_RANK_FULL_PB__none/2000000 | 75.485 [74.460, 76.483] | 90.645 [89.987, 91.278] | 2.974 [2.645, 3.328] | 34,085,759 | 5.144 |
| monet/RES34_MSE_U131__none/2000000 | 81.222 [80.306, 82.111] | 89.806 [89.118, 90.470] | 4.108 [3.709, 4.520] | 34,085,759 | 5.085 |
| monet/EXISTING_W1024_D3__none/2000000 | 83.193 [82.354, 84.033] | 90.399 [89.761, 91.012] | 4.071 [3.688, 4.478] | 14,189,695 | 5.746 |
| monet/RES34_RANK_FULL_PB__none/4000000 | 76.768 [75.767, 77.751] | 90.996 [90.339, 91.623] | 2.884 [2.559, 3.231] | 34,085,759 | 5.144 |
| monet/RES34_MSE_U131__none/4000000 | 81.991 [81.092, 82.878] | 90.094 [89.409, 90.752] | 4.025 [3.631, 4.438] | 34,085,759 | 5.085 |
| monet/EXISTING_W1024_D3__none/4000000 | 83.934 [83.091, 84.759] | 90.757 [90.132, 91.367] | 3.931 [3.556, 4.323] | 14,189,695 | 5.746 |

Paired differences from the selected existing map, in percentage points:

| Profile | R0.1% | R1% | Tail10% |
| --- | ---: | ---: | ---: |
| openalex/RES34_RANK_FULL_U131__none/2000000 | -14.575 [-15.241, -13.927] | 0.093 [-0.376, 0.550] | -2.279 [-2.581, -1.976] |
| openalex/RES34_RANK_FULL_U131__none/4000000 | -14.915 [-15.604, -14.225] | 0.050 [-0.430, 0.526] | -2.209 [-2.521, -1.898] |
| monet/RES34_RANK_FULL_U131__none/2000000 | -11.092 [-11.776, -10.415] | -0.200 [-0.584, 0.181] | -0.850 [-1.108, -0.584] |
| monet/RES34_RANK_FULL_U131__none/4000000 | -10.781 [-11.449, -10.117] | -0.057 [-0.441, 0.330] | -0.843 [-1.104, -0.581] |
| openalex/RES34_RANK_FULL_PB__none/2000000 | -11.117 [-11.738, -10.506] | 0.373 [-0.068, 0.802] | -1.598 [-1.883, -1.317] |
| openalex/RES34_MSE_U131__none/2000000 | -5.228 [-5.770, -4.696] | -1.383 [-1.803, -0.975] | 0.426 [0.155, 0.708] |
| openalex/EXISTING_W1024_D3__none/2000000 | -1.771 [-2.321, -1.247] | -0.457 [-0.933, 0.020] | 0.426 [0.041, 0.814] |
| openalex/RES34_RANK_FULL_PB__none/4000000 | -10.967 [-11.616, -10.322] | 0.238 [-0.231, 0.688] | -1.618 [-1.916, -1.331] |
| openalex/RES34_MSE_U131__none/4000000 | -5.618 [-6.193, -5.049] | -1.395 [-1.829, -0.959] | 0.435 [0.150, 0.734] |
| openalex/EXISTING_W1024_D3__none/4000000 | -1.882 [-2.458, -1.325] | -0.449 [-0.947, 0.050] | 0.378 [-0.020, 0.780] |
| monet/RES34_RANK_FULL_PB__none/2000000 | -8.433 [-9.046, -7.839] | -0.010 [-0.399, 0.373] | -0.820 [-1.064, -0.576] |
| monet/RES34_MSE_U131__none/2000000 | -2.695 [-3.118, -2.282] | -0.848 [-1.191, -0.511] | 0.314 [0.078, 0.563] |
| monet/EXISTING_W1024_D3__none/2000000 | -0.724 [-1.195, -0.254] | -0.256 [-0.656, 0.151] | 0.277 [-0.036, 0.594] |
| monet/RES34_RANK_FULL_PB__none/4000000 | -7.944 [-8.548, -7.355] | 0.086 [-0.301, 0.472] | -0.846 [-1.087, -0.602] |
| monet/RES34_MSE_U131__none/4000000 | -2.721 [-3.156, -2.297] | -0.815 [-1.159, -0.482] | 0.295 [0.055, 0.539] |
| monet/EXISTING_W1024_D3__none/4000000 | -0.778 [-1.248, -0.304] | -0.153 [-0.555, 0.262] | 0.200 [-0.109, 0.518] |

[All six budgets, tail metrics and registered paired contrasts](pair-bank-horizon-all-metrics.csv). Complete fit traces, gradient calibration, request timings, package bindings and bootstrap draws are retained under `gsv:/data2/latent-basemap-research/coarse-20261109/reports/pair-bank-horizon`. Package bytes exclude the upstream encoder/PCA and shared runtime; placement consumes only canonical vectors and packaged weights.

This generated evidence page precedes root interpretation and independent scalar claims review. A high selection utility alone does not establish a strict coarse win.
