# C1 — Does local-density weighting preserve teacher detail?

The registered joint-gain condition fails in all four fine/global cells. True B15 and teacher retention have negative point differences everywhere; only OpenAlex/2M true B15 and both OpenAlex retention changes have intervals wholly below zero. All B2000 and 1% changes are negative with intervals below zero. Median relative error/radius at 4M worsens from 48.84 to 60.58 on OpenAlex and 93.44 to 117.09 on MONET (descriptive). This density-weighted coordinate objective does not preserve useful local detail.

Headline quality comparisons and recovery/retention tables below use **fine level 64, global visibility, and the development panel**, crossing OpenAlex/MONET with 2M/4M references. Route-agreement panels and request timing samples are identified separately.

All intervals are pointwise 95% whole-family bootstrap intervals over the original 4,096 exposed development families (8,192 draws), conditional on these fitted instances. Other fitted/calibration panels and original-A/added-A/outside-A strata remain in per-profile summary.json. They do not measure seed uncertainty, simultaneous confirmation, upstream encoder exposure or navigation success. Recovery and teacher-retention percentages use the full target mass 15. Zero-B15 incidence and route agreement are percentages of queries. Differences are percentage points.


The fixed-budget comparison changes only fine-level coordinate weighting. MSE and SCALE both finish 32,768 updates on 2M A rows with the same head architecture and initialization, training events, normalization and routing. The trained head weights differ between arms. SCALE is density-weighted coordinate error with a 10% ordinary coordinate term; it is not a pair-ranking loss.

| Dataset / refs | Arm | B15 | B250 | B2000 | 0.01% | 0.1% | 1% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| openalex / 2M | MSE | 0.358 [0.299, 0.420] | 4.349 [4.064, 4.642] | 19.282 [18.568, 19.995] | 3.594 [3.343, 3.851] | 19.282 [18.568, 19.995] | 43.953 [43.014, 44.902] |
| openalex / 2M | SCALE | 0.282 [0.228, 0.337] | 3.446 [3.174, 3.726] | 15.555 [14.920, 16.196] | 2.882 [2.637, 3.136] | 15.555 [14.920, 16.196] | 42.321 [41.395, 43.283] |
| openalex / 4M | MSE | 0.225 [0.181, 0.272] | 2.780 [2.565, 2.995] | 13.550 [12.970, 14.149] | 4.115 [3.838, 4.396] | 20.705 [19.977, 21.452] | 45.820 [44.863, 46.776] |
| openalex / 4M | SCALE | 0.184 [0.146, 0.225] | 2.201 [1.992, 2.414] | 10.692 [10.166, 11.222] | 3.223 [2.959, 3.496] | 16.790 [16.139, 17.453] | 44.256 [43.322, 45.213] |
| monet / 2M | MSE | 0.715 [0.636, 0.796] | 9.790 [9.285, 10.312] | 35.506 [34.440, 36.590] | 8.218 [7.772, 8.683] | 35.506 [34.440, 36.590] | 63.164 [62.018, 64.290] |
| monet / 2M | SCALE | 0.667 [0.589, 0.750] | 7.720 [7.266, 8.192] | 30.059 [29.072, 31.040] | 6.403 [5.999, 6.821] | 30.059 [29.072, 31.040] | 61.755 [60.605, 62.882] |
| monet / 4M | MSE | 0.407 [0.352, 0.465] | 6.287 [5.913, 6.668] | 26.737 [25.801, 27.697] | 9.136 [8.662, 9.622] | 37.196 [36.120, 38.288] | 64.377 [63.242, 65.492] |
| monet / 4M | SCALE | 0.373 [0.314, 0.435] | 4.919 [4.582, 5.272] | 21.973 [21.113, 22.814] | 7.093 [6.668, 7.542] | 31.924 [30.921, 32.926] | 63.141 [61.995, 64.276] |

## Teacher-neighbor retention at all six budgets

| Dataset / refs | Arm | B15 | B250 | B2000 | 0.01% | 0.1% | 1% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| openalex / 2M | MSE | 0.479 [0.413, 0.550] | 6.012 [5.679, 6.356] | 29.925 [29.110, 30.729] | 4.902 [4.614, 5.203] | 29.925 [29.110, 30.729] | 84.463 [83.774, 85.135] |
| openalex / 2M | SCALE | 0.382 [0.321, 0.448] | 4.530 [4.229, 4.847] | 22.287 [21.558, 23.011] | 3.761 [3.493, 4.045] | 22.287 [21.558, 23.011] | 77.502 [76.699, 78.293] |
| openalex / 4M | MSE | 0.249 [0.205, 0.296] | 3.299 [3.078, 3.529] | 18.571 [17.918, 19.238] | 5.026 [4.727, 5.335] | 30.033 [29.211, 30.869] | 84.696 [84.002, 85.366] |
| openalex / 4M | SCALE | 0.171 [0.137, 0.208] | 2.573 [2.358, 2.799] | 13.551 [12.983, 14.131] | 3.861 [3.581, 4.154] | 22.500 [21.756, 23.257] | 77.788 [76.981, 78.597] |
| monet / 2M | MSE | 0.605 [0.535, 0.679] | 8.363 [7.936, 8.797] | 36.514 [35.553, 37.476] | 6.997 [6.619, 7.383] | 36.514 [35.553, 37.476] | 85.785 [85.085, 86.491] |
| monet / 2M | SCALE | 0.527 [0.457, 0.602] | 6.647 [6.255, 7.061] | 29.375 [28.517, 30.265] | 5.527 [5.174, 5.894] | 29.375 [28.517, 30.265] | 80.124 [79.352, 80.907] |
| monet / 4M | MSE | 0.327 [0.277, 0.379] | 4.775 [4.482, 5.073] | 24.486 [23.688, 25.290] | 7.209 [6.825, 7.601] | 37.399 [36.444, 38.368] | 86.286 [85.586, 86.981] |
| monet / 4M | SCALE | 0.282 [0.234, 0.332] | 3.950 [3.670, 4.256] | 19.653 [18.927, 20.404] | 5.884 [5.527, 6.263] | 30.171 [29.299, 31.063] | 80.838 [80.065, 81.611] |

## Direct SCALE minus MSE contrasts

| Dataset / refs | True B15 change | Teacher B15 retention change | True B2000 change | True1% change |
| --- | ---: | ---: | ---: | ---: |
| openalex / 2M | -0.076 [-0.145, -0.007] | -0.096 [-0.177, -0.016] | -3.727 [-4.212, -3.247] | -1.632 [-1.961, -1.296] |
| openalex / 4M | -0.041 [-0.094, 0.013] | -0.078 [-0.133, -0.023] | -2.858 [-3.294, -2.422] | -1.564 [-1.888, -1.232] |
| monet / 2M | -0.047 [-0.142, 0.052] | -0.078 [-0.169, 0.018] | -5.448 [-6.144, -4.725] | -1.410 [-1.807, -1.011] |
| monet / 4M | -0.034 [-0.112, 0.042] | -0.046 [-0.112, 0.023] | -4.764 [-5.409, -4.079] | -1.235 [-1.621, -0.858] |

Joint point/interval success per cell is recorded in claims.json. Failure of this fixed recipe leaves other neighborhood objectives, capacity and optimization unresolved. It cannot shift blame to the teacher unless teacher neighborhoods are copied faithfully. Full coarse/fine, owned/global profile and direct contrasts are in the CSV. Error/radius distributions including zero/undefined cases are in diagnostics/{dataset}/summary.json; full arrays in ratios.npz.

Generated November 06, 2026, 10:22 PM EST. No protected confirmation or reserve access.
