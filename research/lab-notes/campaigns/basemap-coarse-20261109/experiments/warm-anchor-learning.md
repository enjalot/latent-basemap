# warm-anchor — coarse students

Common baseline: UC_W2048_D3. Global-visibility recall and tail metrics recover mass-15 source truth and are percentages, with pointwise 95% paired-family intervals on the 4096 development families. Intervals are not adjusted for exposed target/recipe selection. Package sizes are bytes and request times are milliseconds. No protected panel was used.

| Dataset / model / routing / references | R0.1% | R1% | Tail10% | Package bytes | Warm singleton ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| openalex/W14_M1_ANCHOR_U458752__none/2000000 | 52.671 [51.720, 53.638] | 77.098 [76.300, 77.910] | 7.796 [7.319, 8.257] | 14,189,695 | 4.926 |
| openalex/W14_M1_ANCHOR_U458752__none/4000000 | 55.293 [54.320, 56.292] | 78.752 [77.948, 79.565] | 7.256 [6.776, 7.731] | 14,189,695 | 4.926 |
| monet/W14_M1_ANCHOR_U458752__none/2000000 | 78.521 [77.541, 79.476] | 90.435 [89.784, 91.060] | 3.407 [3.058, 3.768] | 14,189,695 | 5.194 |
| monet/W14_M1_ANCHOR_U458752__none/4000000 | 79.349 [78.387, 80.285] | 90.765 [90.117, 91.385] | 3.387 [3.039, 3.750] | 14,189,695 | 5.194 |
| openalex/W14_SELF_ANCHOR_U458752__none/2000000 | 54.538 [53.612, 55.485] | 77.677 [76.903, 78.468] | 7.922 [7.454, 8.394] | 14,189,695 | 4.818 |
| openalex/W14_SELF_ANCHOR_U458752__none/4000000 | 57.352 [56.379, 58.311] | 79.307 [78.521, 80.099] | 7.349 [6.880, 7.835] | 14,189,695 | 4.818 |
| monet/W14_SELF_ANCHOR_U458752__none/2000000 | 79.940 [79.015, 80.820] | 90.571 [89.927, 91.190] | 3.587 [3.232, 3.962] | 14,189,695 | 5.050 |
| monet/W14_SELF_ANCHOR_U458752__none/4000000 | 80.762 [79.858, 81.649] | 90.851 [90.215, 91.462] | 3.481 [3.125, 3.853] | 14,189,695 | 5.050 |
| openalex/EXISTING_W1024_D3__none/2000000 | 57.837 [56.865, 58.805] | 76.829 [76.038, 77.635] | 8.896 [8.395, 9.399] | 14,189,695 | 5.597 |
| openalex/W14_RANK1_PB__none/2000000 | 53.503 [52.567, 54.466] | 77.645 [76.857, 78.436] | 7.661 [7.192, 8.120] | 14,189,695 | 4.793 |
| openalex/EXISTING_W1024_D3__none/4000000 | 60.487 [59.474, 61.465] | 78.600 [77.809, 79.403] | 8.200 [7.702, 8.703] | 14,189,695 | 5.597 |
| openalex/W14_RANK1_PB__none/4000000 | 56.362 [55.384, 57.362] | 79.297 [78.521, 80.094] | 7.013 [6.556, 7.480] | 14,189,695 | 4.793 |
| monet/EXISTING_W1024_D3__none/2000000 | 83.193 [82.354, 84.033] | 90.399 [89.761, 91.012] | 4.071 [3.688, 4.478] | 14,189,695 | 5.746 |
| monet/W14_RANK1_PB__none/2000000 | 77.493 [76.532, 78.454] | 90.615 [89.984, 91.242] | 3.249 [2.917, 3.595] | 14,189,695 | 5.140 |
| monet/EXISTING_W1024_D3__none/4000000 | 83.934 [83.091, 84.759] | 90.757 [90.132, 91.367] | 3.931 [3.556, 4.323] | 14,189,695 | 5.746 |
| monet/W14_RANK1_PB__none/4000000 | 78.442 [77.492, 79.396] | 90.885 [90.260, 91.506] | 3.234 [2.894, 3.584] | 14,189,695 | 5.140 |

Paired differences from the selected existing map, in percentage points:

| Profile | R0.1% | R1% | Tail10% |
| --- | ---: | ---: | ---: |
| openalex/W14_M1_ANCHOR_U458752__none/2000000 | -6.937 [-7.498, -6.393] | -0.189 [-0.592, 0.199] | -0.674 [-0.934, -0.409] |
| openalex/W14_M1_ANCHOR_U458752__none/4000000 | -7.075 [-7.666, -6.491] | -0.298 [-0.711, 0.114] | -0.566 [-0.854, -0.277] |
| monet/W14_M1_ANCHOR_U458752__none/2000000 | -5.397 [-5.926, -4.886] | -0.220 [-0.558, 0.127] | -0.387 [-0.601, -0.181] |
| monet/W14_M1_ANCHOR_U458752__none/4000000 | -5.363 [-5.898, -4.842] | -0.145 [-0.493, 0.218] | -0.343 [-0.563, -0.129] |
| openalex/W14_SELF_ANCHOR_U458752__none/2000000 | -5.070 [-5.651, -4.492] | 0.391 [-0.085, 0.872] | -0.549 [-0.933, -0.168] |
| openalex/W14_SELF_ANCHOR_U458752__none/4000000 | -5.016 [-5.628, -4.396] | 0.257 [-0.244, 0.757] | -0.474 [-0.877, -0.085] |
| monet/W14_SELF_ANCHOR_U458752__none/2000000 | -3.978 [-4.497, -3.446] | -0.083 [-0.488, 0.330] | -0.207 [-0.505, 0.101] |
| monet/W14_SELF_ANCHOR_U458752__none/4000000 | -3.950 [-4.481, -3.416] | -0.059 [-0.470, 0.361] | -0.249 [-0.553, 0.049] |
| openalex/EXISTING_W1024_D3__none/2000000 | -1.771 [-2.321, -1.247] | -0.457 [-0.933, 0.020] | 0.426 [0.041, 0.814] |
| openalex/W14_RANK1_PB__none/2000000 | -6.105 [-6.676, -5.558] | 0.358 [-0.050, 0.757] | -0.809 [-1.079, -0.532] |
| openalex/EXISTING_W1024_D3__none/4000000 | -1.882 [-2.458, -1.325] | -0.449 [-0.947, 0.050] | 0.378 [-0.020, 0.780] |
| openalex/W14_RANK1_PB__none/4000000 | -6.006 [-6.595, -5.422] | 0.247 [-0.173, 0.664] | -0.809 [-1.105, -0.505] |
| monet/EXISTING_W1024_D3__none/2000000 | -0.724 [-1.195, -0.254] | -0.256 [-0.656, 0.151] | 0.277 [-0.036, 0.594] |
| monet/W14_RANK1_PB__none/2000000 | -6.424 [-6.981, -5.885] | -0.039 [-0.365, 0.291] | -0.545 [-0.775, -0.321] |
| monet/EXISTING_W1024_D3__none/4000000 | -0.778 [-1.248, -0.304] | -0.153 [-0.555, 0.262] | 0.200 [-0.109, 0.518] |
| monet/W14_RANK1_PB__none/4000000 | -6.270 [-6.808, -5.734] | -0.024 [-0.361, 0.319] | -0.496 [-0.721, -0.270] |

[All six budgets, tail metrics and registered paired contrasts](warm-anchor-all-metrics.csv). Complete fit traces, gradient calibration, request timings, package bindings and bootstrap draws are retained under `gsv:/data2/latent-basemap-research/coarse-20261109/reports/warm-anchor`. Package bytes exclude the upstream encoder/PCA and shared runtime; placement consumes only canonical vectors and packaged weights.

This generated evidence page precedes root interpretation and independent scalar claims review. A high selection utility alone does not establish a strict coarse win.
