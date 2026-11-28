# residual-followup — coarse students

Common baseline: UC_W2048_D3. Global-visibility recall and tail metrics recover mass-15 source truth and are percentages, with pointwise 95% paired-family intervals on the 4096 development families. Intervals are not adjusted for exposed target/recipe selection. Package sizes are bytes and request times are milliseconds. No protected panel was used.

| Dataset / model / routing / references | R0.1% | R1% | Tail10% | Package bytes | Warm singleton ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| openalex/RES34_MSE_U131__none/2000000 | 54.380 [53.377, 55.371] | 75.903 [75.081, 76.720] | 8.896 [8.395, 9.406] | 34,085,759 | 5.105 |
| openalex/RES34_MSE_U131__none/4000000 | 56.750 [55.719, 57.786] | 77.655 [76.838, 78.462] | 8.257 [7.749, 8.771] | 34,085,759 | 5.105 |
| monet/RES34_MSE_U131__none/2000000 | 81.222 [80.306, 82.111] | 89.806 [89.118, 90.470] | 4.108 [3.709, 4.520] | 34,085,759 | 5.085 |
| monet/RES34_MSE_U131__none/4000000 | 81.991 [81.092, 82.878] | 90.094 [89.409, 90.752] | 4.025 [3.631, 4.438] | 34,085,759 | 5.085 |
| openalex/RES34_RANK_PB__none/2000000 | 29.417 [28.674, 30.160] | 72.783 [71.922, 73.641] | 8.257 [7.783, 8.722] | 34,085,759 | 4.943 |
| openalex/RES34_RANK_PB__none/4000000 | 30.729 [29.951, 31.496] | 74.476 [73.610, 75.345] | 7.484 [7.021, 7.943] | 34,085,759 | 4.943 |
| monet/RES34_RANK_PB__none/2000000 | 52.765 [51.639, 53.854] | 86.976 [86.193, 87.725] | 3.757 [3.385, 4.146] | 34,085,759 | 5.056 |
| monet/RES34_RANK_PB__none/4000000 | 53.615 [52.502, 54.699] | 87.284 [86.504, 88.040] | 3.734 [3.354, 4.131] | 34,085,759 | 5.056 |
| openalex/RES34_MSE_PB__none/2000000 | 52.811 [51.841, 53.800] | 75.734 [74.915, 76.585] | 8.848 [8.333, 9.349] | 34,085,759 | 4.924 |
| openalex/EXISTING_W1024_D3__none/2000000 | 57.837 [56.865, 58.805] | 76.829 [76.038, 77.635] | 8.896 [8.395, 9.399] | 14,189,695 | 5.597 |
| openalex/RES34_MSE_PB__none/4000000 | 55.256 [54.268, 56.265] | 77.466 [76.642, 78.298] | 8.201 [7.686, 8.700] | 34,085,759 | 4.924 |
| openalex/EXISTING_W1024_D3__none/4000000 | 60.487 [59.474, 61.465] | 78.600 [77.809, 79.403] | 8.200 [7.702, 8.703] | 14,189,695 | 5.597 |
| monet/RES34_MSE_PB__none/2000000 | 79.276 [78.298, 80.231] | 89.655 [88.957, 90.324] | 3.944 [3.551, 4.354] | 34,085,759 | 5.382 |
| monet/EXISTING_W1024_D3__none/2000000 | 83.193 [82.354, 84.033] | 90.399 [89.761, 91.012] | 4.071 [3.688, 4.478] | 14,189,695 | 5.746 |
| monet/RES34_MSE_PB__none/4000000 | 80.158 [79.196, 81.112] | 89.899 [89.207, 90.571] | 3.836 [3.451, 4.245] | 34,085,759 | 5.382 |
| monet/EXISTING_W1024_D3__none/4000000 | 83.934 [83.091, 84.759] | 90.757 [90.132, 91.367] | 3.931 [3.556, 4.323] | 14,189,695 | 5.746 |

Paired differences from the selected existing map, in percentage points:

| Profile | R0.1% | R1% | Tail10% |
| --- | ---: | ---: | ---: |
| openalex/RES34_MSE_U131__none/2000000 | -5.228 [-5.770, -4.696] | -1.383 [-1.803, -0.975] | 0.426 [0.155, 0.708] |
| openalex/RES34_MSE_U131__none/4000000 | -5.618 [-6.193, -5.049] | -1.395 [-1.829, -0.959] | 0.435 [0.150, 0.734] |
| monet/RES34_MSE_U131__none/2000000 | -2.695 [-3.118, -2.282] | -0.848 [-1.191, -0.511] | 0.314 [0.078, 0.563] |
| monet/RES34_MSE_U131__none/4000000 | -2.721 [-3.156, -2.297] | -0.815 [-1.159, -0.482] | 0.295 [0.055, 0.539] |
| openalex/RES34_RANK_PB__none/2000000 | -30.190 [-30.968, -29.404] | -4.504 [-5.016, -4.004] | -0.213 [-0.506, 0.093] |
| openalex/RES34_RANK_PB__none/4000000 | -31.639 [-32.445, -30.832] | -4.574 [-5.103, -4.048] | -0.339 [-0.643, -0.028] |
| monet/RES34_RANK_PB__none/2000000 | -31.152 [-32.044, -30.252] | -3.678 [-4.165, -3.216] | -0.037 [-0.316, 0.247] |
| monet/RES34_RANK_PB__none/4000000 | -31.097 [-31.992, -30.208] | -3.626 [-4.108, -3.164] | 0.003 [-0.269, 0.283] |
| openalex/RES34_MSE_PB__none/2000000 | -6.797 [-7.363, -6.247] | -1.553 [-1.992, -1.130] | 0.378 [0.085, 0.674] |
| openalex/EXISTING_W1024_D3__none/2000000 | -1.771 [-2.321, -1.247] | -0.457 [-0.933, 0.020] | 0.426 [0.041, 0.814] |
| openalex/RES34_MSE_PB__none/4000000 | -7.113 [-7.699, -6.520] | -1.584 [-2.041, -1.134] | 0.379 [0.068, 0.698] |
| openalex/EXISTING_W1024_D3__none/4000000 | -1.882 [-2.458, -1.325] | -0.449 [-0.947, 0.050] | 0.378 [-0.020, 0.780] |
| monet/RES34_MSE_PB__none/2000000 | -4.642 [-5.156, -4.136] | -0.999 [-1.370, -0.638] | 0.150 [-0.076, 0.384] |
| monet/EXISTING_W1024_D3__none/2000000 | -0.724 [-1.195, -0.254] | -0.256 [-0.656, 0.151] | 0.277 [-0.036, 0.594] |
| monet/RES34_MSE_PB__none/4000000 | -4.554 [-5.072, -4.033] | -1.011 [-1.375, -0.653] | 0.106 [-0.120, 0.342] |
| monet/EXISTING_W1024_D3__none/4000000 | -0.778 [-1.248, -0.304] | -0.153 [-0.555, 0.262] | 0.200 [-0.109, 0.518] |

[All six budgets, tail metrics and registered paired contrasts](residual-followup-all-metrics.csv). Complete fit traces, gradient calibration, request timings, package bindings and bootstrap draws are retained under `gsv:/data2/latent-basemap-research/coarse-20261109/reports/residual-followup`. Package bytes exclude the upstream encoder/PCA and shared runtime; placement consumes only canonical vectors and packaged weights.

This generated evidence page precedes root interpretation and independent scalar claims review. A high selection utility alone does not establish a strict coarse win.
