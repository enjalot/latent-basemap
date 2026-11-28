# pair-scale — coarse students

Common baseline: UC_W2048_D3. Global-visibility recall and tail metrics recover mass-15 source truth and are percentages, with pointwise 95% paired-family intervals on the 4096 development families. Intervals are not adjusted for exposed target/recipe selection. Package sizes are bytes and request times are milliseconds. No protected panel was used.

| Dataset / model / routing / references | R0.1% | R1% | Tail10% | Package bytes | Warm singleton ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| openalex/W14_SELF_RANK100250_U458752__none/2000000 | 54.123 [53.175, 55.075] | 77.482 [76.704, 78.275] | 7.992 [7.523, 8.462] | 14,189,695 | 4.914 |
| openalex/W14_SELF_RANK100250_U458752__none/4000000 | 56.825 [55.845, 57.808] | 79.027 [78.236, 79.814] | 7.441 [6.966, 7.920] | 14,189,695 | 4.914 |
| monet/W14_SELF_RANK100250_U458752__none/2000000 | 79.526 [78.613, 80.422] | 90.604 [89.971, 91.209] | 3.716 [3.346, 4.105] | 14,189,695 | 5.119 |
| monet/W14_SELF_RANK100250_U458752__none/4000000 | 80.412 [79.518, 81.300] | 90.955 [90.340, 91.551] | 3.577 [3.219, 3.950] | 14,189,695 | 5.119 |
| openalex/W14_SELF_ANCHOR_U458752__none/2000000 | 54.538 [53.612, 55.485] | 77.677 [76.903, 78.468] | 7.922 [7.454, 8.394] | 14,189,695 | 4.818 |
| openalex/EXISTING_W1024_D3__none/2000000 | 57.837 [56.865, 58.805] | 76.829 [76.038, 77.635] | 8.896 [8.395, 9.399] | 14,189,695 | 5.597 |
| openalex/W14_SELF_ANCHOR_U458752__none/4000000 | 57.352 [56.379, 58.311] | 79.307 [78.521, 80.099] | 7.349 [6.880, 7.835] | 14,189,695 | 4.818 |
| openalex/EXISTING_W1024_D3__none/4000000 | 60.487 [59.474, 61.465] | 78.600 [77.809, 79.403] | 8.200 [7.702, 8.703] | 14,189,695 | 5.597 |
| monet/W14_SELF_ANCHOR_U458752__none/2000000 | 79.940 [79.015, 80.820] | 90.571 [89.927, 91.190] | 3.587 [3.232, 3.962] | 14,189,695 | 5.050 |
| monet/EXISTING_W1024_D3__none/2000000 | 83.193 [82.354, 84.033] | 90.399 [89.761, 91.012] | 4.071 [3.688, 4.478] | 14,189,695 | 5.746 |
| monet/W14_SELF_ANCHOR_U458752__none/4000000 | 80.762 [79.858, 81.649] | 90.851 [90.215, 91.462] | 3.481 [3.125, 3.853] | 14,189,695 | 5.050 |
| monet/EXISTING_W1024_D3__none/4000000 | 83.934 [83.091, 84.759] | 90.757 [90.132, 91.367] | 3.931 [3.556, 4.323] | 14,189,695 | 5.746 |

Paired differences from the selected existing map, in percentage points:

| Profile | R0.1% | R1% | Tail10% |
| --- | ---: | ---: | ---: |
| openalex/W14_SELF_RANK100250_U458752__none/2000000 | -5.485 [-6.056, -4.901] | 0.195 [-0.295, 0.674] | -0.479 [-0.856, -0.098] |
| openalex/W14_SELF_RANK100250_U458752__none/4000000 | -5.544 [-6.157, -4.914] | -0.023 [-0.529, 0.470] | -0.381 [-0.771, 0.007] |
| monet/W14_SELF_RANK100250_U458752__none/2000000 | -4.391 [-4.914, -3.877] | -0.050 [-0.449, 0.345] | -0.078 [-0.386, 0.225] |
| monet/W14_SELF_RANK100250_U458752__none/4000000 | -4.300 [-4.821, -3.791] | 0.046 [-0.353, 0.454] | -0.153 [-0.462, 0.150] |
| openalex/W14_SELF_ANCHOR_U458752__none/2000000 | -5.070 [-5.651, -4.492] | 0.391 [-0.085, 0.872] | -0.549 [-0.933, -0.168] |
| openalex/EXISTING_W1024_D3__none/2000000 | -1.771 [-2.321, -1.247] | -0.457 [-0.933, 0.020] | 0.426 [0.041, 0.814] |
| openalex/W14_SELF_ANCHOR_U458752__none/4000000 | -5.016 [-5.628, -4.396] | 0.257 [-0.244, 0.757] | -0.474 [-0.877, -0.085] |
| openalex/EXISTING_W1024_D3__none/4000000 | -1.882 [-2.458, -1.325] | -0.449 [-0.947, 0.050] | 0.378 [-0.020, 0.780] |
| monet/W14_SELF_ANCHOR_U458752__none/2000000 | -3.978 [-4.497, -3.446] | -0.083 [-0.488, 0.330] | -0.207 [-0.505, 0.101] |
| monet/EXISTING_W1024_D3__none/2000000 | -0.724 [-1.195, -0.254] | -0.256 [-0.656, 0.151] | 0.277 [-0.036, 0.594] |
| monet/W14_SELF_ANCHOR_U458752__none/4000000 | -3.950 [-4.481, -3.416] | -0.059 [-0.470, 0.361] | -0.249 [-0.553, 0.049] |
| monet/EXISTING_W1024_D3__none/4000000 | -0.778 [-1.248, -0.304] | -0.153 [-0.555, 0.262] | 0.200 [-0.109, 0.518] |

[All six budgets, tail metrics and registered paired contrasts](pair-scale-all-metrics.csv). Complete fit traces, gradient calibration, request timings, package bindings and bootstrap draws are retained under `gsv:/data2/latent-basemap-research/coarse-20261109/reports/pair-scale`. Package bytes exclude the upstream encoder/PCA and shared runtime; placement consumes only canonical vectors and packaged weights.

This generated evidence page precedes root interpretation and independent scalar claims review. A high selection utility alone does not establish a strict coarse win.
