# C2 — Replace root lookup with a learned router

The request dependency is now a compact function, and broad true-neighbor recovery improves. All four B15 contrasts remain unresolved; all four teacher-retention contrasts are negative with intervals below zero. This establishes lookup-free placement and a broad-budget gain under this recipe, not faithful teacher compression or reliable tight detail.

Headline quality comparisons and recovery/retention tables below use **fine level 64, global visibility, and the development panel**, crossing OpenAlex/MONET with 2M/4M references. Route-agreement panels and request timing samples are identified separately.

All intervals are pointwise 95% whole-family bootstrap intervals over the original 4,096 exposed development families (8,192 draws), conditional on these fitted instances. Other fitted/calibration panels and original-A/added-A/outside-A strata remain in per-profile summary.json. They do not measure seed uncertainty, simultaneous confirmation, upstream encoder exposure or navigation success. Recovery and teacher-retention percentages use the full target mass 15. Zero-B15 incidence and route agreement are percentages of queries. Differences are percentage points.


The target and C1 MSE heads are frozen prospectively. Only the router changes: a 768→256→256→64 classifier trained on 2M A rows for 16,384 updates. Parent=floor(child/4). Learned routing is a deterministic vector function with no source lookup, with discrete routing boundaries.

| Dataset / refs | Arm | B15 | B250 | B2000 | 0.01% | 0.1% | 1% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| openalex / 2M | MSE | 0.358 [0.299, 0.420] | 4.349 [4.064, 4.642] | 19.282 [18.568, 19.995] | 3.594 [3.343, 3.851] | 19.282 [18.568, 19.995] | 43.953 [43.014, 44.902] |
| openalex / 2M | LEARNED | 0.350 [0.298, 0.409] | 4.543 [4.255, 4.834] | 20.975 [20.249, 21.694] | 3.752 [3.501, 3.999] | 20.975 [20.249, 21.694] | 49.321 [48.382, 50.272] |
| openalex / 4M | MSE | 0.225 [0.181, 0.272] | 2.780 [2.565, 2.995] | 13.550 [12.970, 14.149] | 4.115 [3.838, 4.396] | 20.705 [19.977, 21.452] | 45.820 [44.863, 46.776] |
| openalex / 4M | LEARNED | 0.246 [0.202, 0.293] | 2.887 [2.669, 3.105] | 14.762 [14.157, 15.358] | 4.240 [3.958, 4.521] | 22.697 [21.943, 23.451] | 51.629 [50.692, 52.585] |
| monet / 2M | MSE | 0.715 [0.636, 0.796] | 9.790 [9.285, 10.312] | 35.506 [34.440, 36.590] | 8.218 [7.772, 8.683] | 35.506 [34.440, 36.590] | 63.164 [62.018, 64.290] |
| monet / 2M | LEARNED | 0.757 [0.677, 0.840] | 10.037 [9.531, 10.565] | 36.642 [35.568, 37.708] | 8.433 [7.979, 8.908] | 36.642 [35.568, 37.708] | 66.320 [65.186, 67.427] |
| monet / 4M | MSE | 0.407 [0.352, 0.465] | 6.287 [5.913, 6.668] | 26.737 [25.801, 27.697] | 9.136 [8.662, 9.622] | 37.196 [36.120, 38.288] | 64.377 [63.242, 65.492] |
| monet / 4M | LEARNED | 0.415 [0.356, 0.475] | 6.385 [5.999, 6.781] | 27.388 [26.449, 28.338] | 9.299 [8.810, 9.797] | 38.356 [37.266, 39.445] | 67.493 [66.377, 68.600] |

## Paired quality change

| Dataset / refs | True B15 | True B2000 | True1% | Teacher B15 retention |
| --- | ---: | ---: | ---: | ---: |
| openalex / 2M | -0.008 [-0.057, 0.037] | 1.693 [1.260, 2.131] | 5.368 [4.676, 6.081] | -0.264 [-0.326, -0.208] |
| openalex / 4M | 0.021 [-0.016, 0.057] | 1.213 [0.864, 1.572] | 5.809 [5.078, 6.536] | -0.116 [-0.155, -0.080] |
| monet / 2M | 0.042 [-0.003, 0.088] | 1.136 [0.724, 1.546] | 3.156 [2.484, 3.826] | -0.125 [-0.166, -0.086] |
| monet / 4M | 0.008 [-0.021, 0.039] | 0.651 [0.293, 0.993] | 3.117 [2.451, 3.789] | -0.050 [-0.078, -0.024] |

## Actual request dependencies and paired warm timings

| Dataset | Learned bytes | Fixed constructor bytes | Root live bytes | Fine fixed / learned singleton ms | Fine fixed / learned batch64 ms per point | Cold learned load seconds |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| openalex | 8,565,168 | 6,233,306,432 | 202,113,024 | 13.089 / 6.439 | 0.212 / 0.100 | 0.114 |
| monet | 8,565,168 | 6,233,172,947 | 202,113,024 | 13.410 / 6.353 | 0.214 / 0.104 | 0.113 |

The fixed constructor loads inherited containers beyond the necessary root state: its approximately 6.2 GB file union is not a minimum deployable fixed-router package. Root live payload is separately stated. The learned package opens only package.pt from data storage in an isolated process; no source embeddings, native layout or root index are opened. Runtime/libraries, canonical input vectors and encoder/PCA preprocessing remain additional dependencies. Package load and memory are research-process observations, not browser or mobile benchmarks. All singleton/bulk/reverse/duplicate checks and five paired timing passes are saved.

| Dataset | Panel | Fine route agreement | Parent route agreement |
| --- | --- | ---: | ---: |
| openalex | dev | 60.47% | 76.49% |
| openalex | fitted_A | 62.89% | 79.88% |
| openalex | fitted_B | 59.57% | 75.98% |
| openalex | fitted_C | 59.38% | 78.52% |
| openalex | calibration | 60.45% | 76.86% |
| monet | dev | 71.44% | 81.30% |
| monet | fitted_A | 75.39% | 85.94% |
| monet | fitted_B | 72.07% | 83.20% |
| monet | fitted_C | 71.68% | 83.79% |
| monet | calibration | 70.70% | 82.13% |

Owned evaluation uses each router's actual eligibility; the teacher retention target set and denominator remain fixed to original ownership. Category attribution always uses original fine ownership. Correct/wrong-route conditional summaries are descriptive and do not identify a causal routing error effect. Reduced dependency and broad recall can coexist with worse teacher fidelity and still-inadequate B15. No reliable-navigation or promotion claim follows.

Generated November 06, 2026, 10:22 PM EST.
