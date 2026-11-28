# Can local ordering recover detail inside fixed windows?

Updated November 05, 2026, 04:24 AM EST.

This is exploratory evidence on previously exposed development queries. It is not confirmation or a promotion decision.

E1 completed all eight full fits at 16,384 successful updates per window, with matched events, fixed membership and passing saved-model witnesses. The primary 2D benefit was not established: fuzzy L1 was near L0 and ranking L2 reduced B15 on both sources. Secondary L1/3D improved 2M B15 by 1.864 pp [1.668, 2.064] on OpenAlex and 5.195 pp [4.834, 5.565] on MONET, meeting the registered two-source benefit screen and broader utility guards. Ranking trades tight-budget performance for broader recovery: L2/3D exceeds L1/3D at the 1% budget by 4.110 and 2.428 pp. Large alternate-chart disagreements remain in the seam band; exact-boundary continuity was not measured, and gauge drift and off-window extrapolation remain unresolved. These conditional, pointwise results neither establish a universal 2D limit nor promotion readiness.

[Question-level learning record](../experiments/E1-learning.md) · [Independent scientific review](../reviews/E1-scientific-claims-review-v1.md).

L0 is the restricted retained overview. L1 and L2 use the same independent residual MLP per fixed window; L1 uses fuzzy-neighbor attraction/repulsion and L2 uses true-source-ordered softplus ranking. Each learned head receives 1,024 frozen trunk features plus 768 source features rounded through FP16; any gain need not be recoverable from the overview coordinates alone. Support, membership, accepted event law and per-window work are matched across retained arms. 2D is primary and 3D secondary. These are persistent local maps with a retained overview; no reference search enters placement.

A benefit relative to L0 locates recoverable ordering inside this fixed membership and representation. L2−L1, when available, tests the complete objective change. L2−L0 alone cannot separate ranking from adding a head. A null leaves objective, optimization and capacity explanations open.

## What ran

Cost-selected roster: **L1, L2**, both sources and both dimensions, **16,384 successful updates per window**. Deferred arms: none. Forecast: 1.639 GPU-stage hours, including qualification.

- monet-L1-d2-fit: complete; successful updates 16,384 per window × 16 windows; [saved result](/data2/latent-basemap-research/next-20261105/e1/monet-L1-d2-fit/result.json).
- monet-L1-d3-fit: complete; successful updates 16,384 per window × 16 windows; [saved result](/data2/latent-basemap-research/next-20261105/e1/monet-L1-d3-fit/result.json).
- monet-L2-d2-fit: complete; successful updates 16,384 per window × 16 windows; [saved result](/data2/latent-basemap-research/next-20261105/e1/monet-L2-d2-fit/result.json).
- monet-L2-d3-fit: complete; successful updates 16,384 per window × 16 windows; [saved result](/data2/latent-basemap-research/next-20261105/e1/monet-L2-d3-fit/result.json).
- openalex-L1-d2-fit: complete; successful updates 16,384 per window × 16 windows; [saved result](/data2/latent-basemap-research/next-20261105/e1/openalex-L1-d2-fit/result.json).
- openalex-L1-d3-fit: complete; successful updates 16,384 per window × 16 windows; [saved result](/data2/latent-basemap-research/next-20261105/e1/openalex-L1-d3-fit/result.json).
- openalex-L2-d2-fit: complete; successful updates 16,384 per window × 16 windows; [saved result](/data2/latent-basemap-research/next-20261105/e1/openalex-L2-d2-fit/result.json).
- openalex-L2-d3-fit: complete; successful updates 16,384 per window × 16 windows; [saved result](/data2/latent-basemap-research/next-20261105/e1/openalex-L2-d3-fit/result.json).

| Full-fit stage | GPU-stage h | CPU-core h | Peak allocated VRAM GiB | Retained GiB |
| --- | --- | --- | --- | --- |
| monet-L1-d2-fit | 0.121 | 0.120 | 20.23 | 0.096 |
| monet-L1-d3-fit | 0.105 | 0.104 | 20.23 | 0.104 |
| monet-L2-d2-fit | 0.115 | 0.114 | 20.23 | 0.097 |
| monet-L2-d3-fit | 0.116 | 0.116 | 20.23 | 0.104 |
| openalex-L1-d2-fit | 0.152 | 0.151 | 20.11 | 0.096 |
| openalex-L1-d3-fit | 0.105 | 0.104 | 20.11 | 0.104 |
| openalex-L2-d2-fit | 0.116 | 0.115 | 20.11 | 0.096 |
| openalex-L2-d3-fit | 0.117 | 0.116 | 20.11 | 0.104 |

These are full-fit stages after the separately charged 2,000-update E2 or 32-update-per-window E1 probes. Study accounting also includes probes, target construction, exports, evaluation and preparation. Peak allocated memory excludes driver/reserved memory.

## Primary contrasts

| Source | Contrast | Output role | 2M B15 (pp; 95% CI) | 4M B15 (pp; 95% CI) | Per-source 2M B15 screen |
| --- | --- | --- | --- | --- | --- |
| openalex | L1-L0-d2 | 2D primary | -0.133 [-0.272, 0.005] | 0.013 [-0.099, 0.124] | benefit margin not met in this comparison |
| openalex | L1-L0-d3 | 3D secondary | 1.864 [1.668, 2.064] | 1.414 [1.255, 1.577] | benefit margin met |
| openalex | L2-L0-d2 | 2D primary | -0.882 [-1.016, -0.750] | -0.547 [-0.648, -0.448] | benefit margin not met in this comparison |
| openalex | L2-L0-d3 | 3D secondary | 0.257 [0.103, 0.413] | 0.272 [0.148, 0.397] | benefit margin not met in this comparison |
| openalex | L2-L1-d2 | 2D primary | -0.749 [-0.876, -0.625] | -0.560 [-0.656, -0.467] | benefit margin not met in this comparison |
| openalex | L2-L1-d3 | 3D secondary | -1.606 [-1.810, -1.406] | -1.143 [-1.305, -0.985] | benefit margin not met in this comparison |
| monet | L1-L0-d2 | 2D primary | 0.103 [-0.184, 0.392] | 0.208 [-0.016, 0.436] | benefit margin not met in this comparison |
| monet | L1-L0-d3 | 3D secondary | 5.195 [4.834, 5.565] | 4.080 [3.783, 4.380] | benefit margin met |
| monet | L2-L0-d2 | 2D primary | -2.549 [-2.834, -2.267] | -1.546 [-1.755, -1.341] | benefit margin not met in this comparison |
| monet | L2-L0-d3 | 3D secondary | 1.465 [1.136, 1.792] | 1.392 [1.130, 1.654] | benefit margin met |
| monet | L2-L1-d2 | 2D primary | -2.651 [-2.923, -2.380] | -1.755 [-1.965, -1.548] | benefit margin not met in this comparison |
| monet | L2-L1-d3 | 3D secondary | -3.730 [-4.090, -3.377] | -2.689 [-2.993, -2.384] | benefit margin not met in this comparison |

## Full quality and density profile

All differences below are percentage points with pointwise 95% intervals. The bootstrap resamples 4,096 distinct development query families 65,536 times, paired across arms and densities. It is conditional on these fitted models and supports; it does not measure seed or support variation and is not a simultaneous familywise claim. At 2M references, B2000 and 0.1% coincide. Benefit decisions use unrounded values.

The 4M−2M contrast combines denser competition with changes in the exact source-neighbor target set; proportional budgets also grow. It is a population-specific operating-range observation, not an isolated causal effect of crowding.

| Source | Contrast | B15 | B250 | B2000 | 0.01% | 0.1% | 1% | Per-source 2M B15 screen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| openalex | L1-L0-d2-2000000 | -0.133 [-0.272, 0.005] | -0.452 [-0.933, 0.024] | 0.937 [0.529, 1.348] | -0.342 [-0.794, 0.111] | 0.937 [0.529, 1.348] | 1.217 [1.004, 1.437] | benefit margin not met in this comparison |
| openalex | L1-L0-d2-4000000 | 0.013 [-0.099, 0.124] | 0.026 [-0.396, 0.449] | 0.283 [-0.233, 0.801] | -0.133 [-0.622, 0.352] | 1.099 [0.675, 1.523] | 1.291 [1.076, 1.514] | secondary descriptive contrast |
| openalex | L1-L0-d3-2000000 | 1.864 [1.668, 2.064] | 10.090 [9.552, 10.633] | 7.616 [7.196, 8.042] | 9.458 [8.944, 9.984] | 7.616 [7.196, 8.042] | 1.865 [1.637, 2.103] | benefit margin met |
| openalex | L1-L0-d3-4000000 | 1.414 [1.255, 1.577] | 9.443 [8.921, 9.976] | 10.726 [10.200, 11.255] | 11.047 [10.487, 11.616] | 7.884 [7.453, 8.325] | 1.960 [1.724, 2.205] | secondary descriptive contrast |
| openalex | L2-L0-d2-2000000 | -0.882 [-1.016, -0.750] | -9.744 [-10.330, -9.165] | -15.649 [-16.410, -14.897] | -8.434 [-8.965, -7.907] | -15.649 [-16.410, -14.897] | 2.474 [2.074, 2.878] | benefit margin not met in this comparison |
| openalex | L2-L0-d2-4000000 | -0.547 [-0.648, -0.448] | -6.328 [-6.789, -5.874] | -16.755 [-17.549, -15.960] | -8.885 [-9.455, -8.317] | -15.640 [-16.418, -14.863] | 2.837 [2.437, 3.244] | secondary descriptive contrast |
| openalex | L2-L0-d3-2000000 | 0.257 [0.103, 0.413] | -0.736 [-1.317, -0.164] | -0.586 [-1.266, 0.091] | -0.482 [-1.021, 0.054] | -0.586 [-1.266, 0.091] | 5.975 [5.573, 6.383] | benefit margin not met in this comparison |
| openalex | L2-L0-d3-4000000 | 0.272 [0.148, 0.397] | 0.467 [-0.020, 0.947] | -0.566 [-1.297, 0.166] | 0.018 [-0.562, 0.592] | 0.376 [-0.312, 1.068] | 6.035 [5.625, 6.453] | secondary descriptive contrast |
| openalex | L2-L1-d2-2000000 | -0.749 [-0.876, -0.625] | -9.292 [-9.860, -8.732] | -16.587 [-17.313, -15.859] | -8.092 [-8.617, -7.576] | -16.587 [-17.313, -15.859] | 1.257 [0.895, 1.623] | benefit margin not met in this comparison |
| openalex | L2-L1-d2-4000000 | -0.560 [-0.656, -0.467] | -6.354 [-6.815, -5.903] | -17.038 [-17.804, -16.273] | -8.752 [-9.307, -8.206] | -16.738 [-17.493, -15.990] | 1.546 [1.187, 1.909] | secondary descriptive contrast |
| openalex | L2-L1-d3-2000000 | -1.606 [-1.810, -1.406] | -10.825 [-11.450, -10.203] | -8.201 [-8.822, -7.586] | -9.940 [-10.537, -9.347] | -8.201 [-8.822, -7.586] | 4.110 [3.768, 4.460] | benefit margin not met in this comparison |
| openalex | L2-L1-d3-4000000 | -1.143 [-1.305, -0.985] | -8.976 [-9.544, -8.420] | -11.292 [-11.973, -10.610] | -11.029 [-11.665, -10.402] | -7.508 [-8.135, -6.883] | 4.076 [3.730, 4.432] | secondary descriptive contrast |
| openalex | density-L0-d2 | -0.638 [-0.744, -0.537] | -6.395 [-6.743, -6.048] | -9.097 [-9.541, -8.656] | 1.463 [1.196, 1.732] | 2.708 [2.380, 3.037] | 1.613 [1.328, 1.898] | secondary descriptive contrast |
| openalex | density-L0-d3 | -0.638 [-0.744, -0.537] | -6.395 [-6.743, -6.048] | -9.097 [-9.541, -8.656] | 1.463 [1.196, 1.732] | 2.708 [2.380, 3.037] | 1.613 [1.328, 1.898] | secondary descriptive contrast |
| openalex | density-L1-d2 | -0.492 [-0.584, -0.400] | -5.916 [-6.247, -5.592] | -9.751 [-10.208, -9.297] | 1.672 [1.413, 1.930] | 2.869 [2.539, 3.201] | 1.686 [1.401, 1.973] | secondary descriptive contrast |
| openalex | density-L1-d3 | -1.087 [-1.234, -0.942] | -7.041 [-7.428, -6.652] | -5.986 [-6.406, -5.570] | 3.052 [2.729, 3.376] | 2.977 [2.651, 3.304] | 1.707 [1.423, 1.989] | secondary descriptive contrast |
| openalex | density-L2-d2 | -0.303 [-0.371, -0.238] | -2.979 [-3.219, -2.741] | -10.202 [-10.623, -9.780] | 1.012 [0.819, 1.206] | 2.718 [2.384, 3.053] | 1.976 [1.689, 2.264] | secondary descriptive contrast |
| openalex | density-L2-d3 | -0.623 [-0.726, -0.522] | -5.192 [-5.506, -4.878] | -9.077 [-9.495, -8.657] | 1.963 [1.704, 2.225] | 3.670 [3.327, 4.019] | 1.673 [1.405, 1.943] | secondary descriptive contrast |
| openalex | dimension-L0-2000000 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | secondary descriptive contrast |
| openalex | dimension-L0-4000000 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | secondary descriptive contrast |
| openalex | dimension-L1-2000000 | 1.997 [1.813, 2.188] | 10.542 [10.021, 11.064] | 6.678 [6.294, 7.070] | 9.800 [9.297, 10.306] | 6.678 [6.294, 7.070] | 0.648 [0.493, 0.806] | secondary descriptive contrast |
| openalex | dimension-L1-4000000 | 1.401 [1.250, 1.558] | 9.417 [8.918, 9.920] | 10.443 [9.946, 10.938] | 11.180 [10.640, 11.725] | 6.785 [6.390, 7.187] | 0.669 [0.519, 0.822] | secondary descriptive contrast |
| openalex | dimension-L2-2000000 | 1.139 [1.004, 1.278] | 9.009 [8.560, 9.463] | 15.063 [14.520, 15.610] | 7.952 [7.531, 8.377] | 15.063 [14.520, 15.610] | 3.501 [3.255, 3.752] | secondary descriptive contrast |
| openalex | dimension-L2-4000000 | 0.819 [0.718, 0.923] | 6.795 [6.408, 7.192] | 16.188 [15.601, 16.777] | 8.903 [8.451, 9.367] | 16.016 [15.443, 16.592] | 3.198 [2.964, 3.439] | secondary descriptive contrast |
| monet | L1-L0-d2-2000000 | 0.103 [-0.184, 0.392] | -0.937 [-1.587, -0.280] | 0.464 [0.151, 0.775] | -0.866 [-1.520, -0.207] | 0.464 [0.151, 0.775] | 0.461 [0.309, 0.618] | benefit margin not met in this comparison |
| monet | L1-L0-d2-4000000 | 0.208 [-0.016, 0.436] | 0.081 [-0.594, 0.754] | 0.116 [-0.319, 0.547] | -0.187 [-0.861, 0.495] | 0.695 [0.386, 1.004] | 0.483 [0.340, 0.636] | secondary descriptive contrast |
| monet | L1-L0-d3-2000000 | 5.195 [4.834, 5.565] | 12.560 [11.919, 13.198] | 3.481 [3.167, 3.800] | 13.075 [12.417, 13.734] | 3.481 [3.167, 3.800] | 0.568 [0.410, 0.736] | benefit margin met |
| monet | L1-L0-d3-4000000 | 4.080 [3.783, 4.380] | 14.788 [14.093, 15.480] | 5.934 [5.513, 6.359] | 14.004 [13.341, 14.668] | 3.446 [3.138, 3.760] | 0.583 [0.435, 0.742] | secondary descriptive contrast |
| monet | L2-L0-d2-2000000 | -2.549 [-2.834, -2.267] | -19.416 [-20.329, -18.494] | -14.468 [-15.238, -13.704] | -17.860 [-18.750, -16.968] | -14.468 [-15.238, -13.704] | 1.556 [1.232, 1.886] | benefit margin not met in this comparison |
| monet | L2-L0-d2-4000000 | -1.546 [-1.755, -1.341] | -14.655 [-15.488, -13.820] | -18.737 [-19.595, -17.876] | -17.930 [-18.836, -17.018] | -13.107 [-13.851, -12.365] | 1.815 [1.494, 2.144] | secondary descriptive contrast |
| monet | L2-L0-d3-2000000 | 1.465 [1.136, 1.792] | -1.447 [-2.285, -0.610] | -1.105 [-1.699, -0.513] | -0.814 [-1.636, 0.003] | -1.105 [-1.699, -0.513] | 2.996 [2.668, 3.335] | benefit margin met |
| monet | L2-L0-d3-4000000 | 1.392 [1.130, 1.654] | 1.901 [1.108, 2.707] | -1.660 [-2.352, -0.972] | 0.475 [-0.356, 1.302] | 0.086 [-0.482, 0.658] | 3.088 [2.760, 3.426] | secondary descriptive contrast |
| monet | L2-L1-d2-2000000 | -2.651 [-2.923, -2.380] | -18.478 [-19.281, -17.661] | -14.932 [-15.685, -14.188] | -16.994 [-17.769, -16.208] | -14.932 [-15.685, -14.188] | 1.095 [0.801, 1.395] | benefit margin not met in this comparison |
| monet | L2-L1-d2-4000000 | -1.755 [-1.965, -1.548] | -14.736 [-15.469, -13.993] | -18.853 [-19.668, -18.039] | -17.743 [-18.535, -16.938] | -13.802 [-14.536, -13.076] | 1.331 [1.042, 1.628] | secondary descriptive contrast |
| monet | L2-L1-d3-2000000 | -3.730 [-4.090, -3.377] | -14.007 [-14.749, -13.260] | -4.587 [-5.142, -4.036] | -13.888 [-14.637, -13.145] | -4.587 [-5.142, -4.036] | 2.428 [2.126, 2.738] | benefit margin not met in this comparison |
| monet | L2-L1-d3-4000000 | -2.689 [-2.993, -2.384] | -12.887 [-13.615, -12.168] | -7.594 [-8.229, -6.968] | -13.529 [-14.266, -12.791] | -3.359 [-3.885, -2.839] | 2.505 [2.210, 2.811] | secondary descriptive contrast |
| monet | density-L0-d2 | -2.144 [-2.331, -1.958] | -12.586 [-13.055, -12.118] | -6.229 [-6.629, -5.838] | 2.412 [2.093, 2.734] | 0.801 [0.571, 1.029] | 0.199 [0.018, 0.379] | secondary descriptive contrast |
| monet | density-L0-d3 | -2.144 [-2.331, -1.958] | -12.586 [-13.055, -12.118] | -6.229 [-6.629, -5.838] | 2.412 [2.093, 2.734] | 0.801 [0.571, 1.029] | 0.199 [0.018, 0.379] | secondary descriptive contrast |
| monet | density-L1-d2 | -2.038 [-2.228, -1.849] | -11.567 [-12.013, -11.123] | -6.577 [-6.976, -6.182] | 3.091 [2.782, 3.402] | 1.032 [0.798, 1.270] | 0.221 [0.041, 0.402] | secondary descriptive contrast |
| monet | density-L1-d3 | -3.258 [-3.507, -3.011] | -10.358 [-10.789, -9.924] | -3.776 [-4.108, -3.449] | 3.341 [3.021, 3.662] | 0.765 [0.550, 0.981] | 0.213 [0.034, 0.392] | secondary descriptive contrast |
| monet | density-L2-d2 | -1.141 [-1.276, -1.007] | -7.826 [-8.215, -7.443] | -10.498 [-10.939, -10.062] | 2.342 [2.061, 2.620] | 2.161 [1.880, 2.443] | 0.457 [0.286, 0.630] | secondary descriptive contrast |
| monet | density-L2-d3 | -2.217 [-2.425, -2.010] | -9.238 [-9.653, -8.822] | -6.784 [-7.157, -6.414] | 3.701 [3.389, 4.014] | 1.992 [1.740, 2.249] | 0.290 [0.133, 0.449] | secondary descriptive contrast |
| monet | dimension-L0-2000000 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | secondary descriptive contrast |
| monet | dimension-L0-4000000 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | secondary descriptive contrast |
| monet | dimension-L1-2000000 | 5.093 [4.761, 5.428] | 13.498 [12.887, 14.106] | 3.018 [2.733, 3.312] | 13.940 [13.325, 14.557] | 3.018 [2.733, 3.312] | 0.107 [0.020, 0.200] | secondary descriptive contrast |
| monet | dimension-L1-4000000 | 3.872 [3.590, 4.152] | 14.707 [14.061, 15.356] | 5.819 [5.418, 6.227] | 14.191 [13.564, 14.818] | 2.751 [2.474, 3.035] | 0.099 [0.007, 0.195] | secondary descriptive contrast |
| monet | dimension-L2-2000000 | 4.014 [3.735, 4.292] | 17.969 [17.285, 18.656] | 13.363 [12.751, 13.979] | 17.046 [16.372, 17.716] | 13.363 [12.751, 13.979] | 1.440 [1.229, 1.663] | secondary descriptive contrast |
| monet | dimension-L2-4000000 | 2.938 [2.716, 3.164] | 16.556 [15.900, 17.215] | 17.077 [16.396, 17.749] | 18.405 [17.718, 19.095] | 13.193 [12.596, 13.796] | 1.273 [1.074, 1.481] | secondary descriptive contrast |

![E1 primary-contrasts](/data2/latent-basemap-research/next-20261105/reports/E1-figures/retained/primary-contrasts.svg)

![E1 quality-density](/data2/latent-basemap-research/next-20261105/reports/E1-figures/retained/quality-density.svg)

![E1 training-loss](/data2/latent-basemap-research/next-20261105/reports/E1-figures/retained/training-loss.svg)

![E1 training-order](/data2/latent-basemap-research/next-20261105/reports/E1-figures/retained/training-order.svg)

**openalex saved-map projection batch:** query: 6,656 rows in 0.187 s, reference: 4,000,000 rows in 17.424 s. The batch shares one trunk evaluation across all retained heads, includes coordinate writes and (for E1 queries) the second-window seam projections; final file hashing is outside this batch timing. This is not an isolated per-head latency benchmark.

### openalex

- L0-d2, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/openalex-L0-d2-2000000-score/result.json).
- L0-d2, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/openalex-L0-d2-4000000-score/result.json).
- L0-d3, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/openalex-L0-d3-2000000-score/result.json).
- L0-d3, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/openalex-L0-d3-4000000-score/result.json).
- L1-d2, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/openalex-L1-d2-2000000-score/result.json).
- L1-d2, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/openalex-L1-d2-4000000-score/result.json).
- L1-d3, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/openalex-L1-d3-2000000-score/result.json).
- L1-d3, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/openalex-L1-d3-4000000-score/result.json).
- L2-d2, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/openalex-L2-d2-2000000-score/result.json).
- L2-d2, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/openalex-L2-d2-4000000-score/result.json).
- L2-d3, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/openalex-L2-d3-2000000-score/result.json).
- L2-d3, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/openalex-L2-d3-4000000-score/result.json).

| Map | References | B15 % | B250 % | B2000 % | Coverage % | Zero B15 % |
| --- | --- | --- | --- | --- | --- | --- |
| L0-d2 | 2,000,000 | 1.548 | 18.057 | 52.059 | 82.764 | 82.446 |
| L0-d2 | 4,000,000 | 0.910 | 11.662 | 42.962 | 83.862 | 89.185 |
| L0-d3 | 2,000,000 | 1.548 | 18.057 | 52.059 | 82.764 | 82.446 |
| L0-d3 | 4,000,000 | 0.910 | 11.662 | 42.962 | 83.862 | 89.185 |
| L1-d2 | 2,000,000 | 1.414 | 17.604 | 52.996 | 82.764 | 83.960 |
| L1-d2 | 4,000,000 | 0.923 | 11.688 | 43.245 | 83.862 | 89.062 |
| L1-d3 | 2,000,000 | 3.411 | 28.146 | 59.674 | 82.764 | 68.970 |
| L1-d3 | 4,000,000 | 2.324 | 21.105 | 53.688 | 83.862 | 76.929 |
| L2-d2 | 2,000,000 | 0.666 | 8.312 | 36.410 | 82.764 | 92.114 |
| L2-d2 | 4,000,000 | 0.363 | 5.334 | 26.208 | 83.862 | 95.264 |
| L2-d3 | 2,000,000 | 1.805 | 17.321 | 51.473 | 82.764 | 81.177 |
| L2-d3 | 4,000,000 | 1.182 | 12.129 | 42.396 | 83.862 | 86.035 |

[Seams, unseen arrivals, source-edge crossings and fixed two-window union coverage potential](/data2/latent-basemap-research/next-20261105/e1/openalex-seams/result.json). Union coverage is diagnostic opportunity, not a trained overlapping-layout result.

**monet saved-map projection batch:** query: 6,656 rows in 0.186 s, reference: 4,000,000 rows in 17.458 s. The batch shares one trunk evaluation across all retained heads, includes coordinate writes and (for E1 queries) the second-window seam projections; final file hashing is outside this batch timing. This is not an isolated per-head latency benchmark.

### monet

- L0-d2, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/monet-L0-d2-2000000-score/result.json).
- L0-d2, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/monet-L0-d2-4000000-score/result.json).
- L0-d3, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/monet-L0-d3-2000000-score/result.json).
- L0-d3, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/monet-L0-d3-4000000-score/result.json).
- L1-d2, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/monet-L1-d2-2000000-score/result.json).
- L1-d2, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/monet-L1-d2-4000000-score/result.json).
- L1-d3, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/monet-L1-d3-2000000-score/result.json).
- L1-d3, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/monet-L1-d3-4000000-score/result.json).
- L2-d2, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/monet-L2-d2-2000000-score/result.json).
- L2-d2, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/monet-L2-d2-4000000-score/result.json).
- L2-d3, 2,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/monet-L2-d3-2000000-score/result.json).
- L2-d3, 4,000,000 references: [all query panels, recall/tails, zero recovery, coverage, conditional recall, inverse budgets and source excess](/data2/latent-basemap-research/next-20261105/e1/monet-L2-d3-4000000-score/result.json).

| Map | References | B15 % | B250 % | B2000 % | Coverage % | Zero B15 % |
| --- | --- | --- | --- | --- | --- | --- |
| L0-d2 | 2,000,000 | 5.335 | 46.156 | 80.112 | 93.766 | 58.081 |
| L0-d2 | 4,000,000 | 3.192 | 33.569 | 73.883 | 93.879 | 69.702 |
| L0-d3 | 2,000,000 | 5.335 | 46.156 | 80.112 | 93.766 | 58.081 |
| L0-d3 | 4,000,000 | 3.192 | 33.569 | 73.883 | 93.879 | 69.702 |
| L1-d2 | 2,000,000 | 5.438 | 45.218 | 80.576 | 93.766 | 59.058 |
| L1-d2 | 4,000,000 | 3.400 | 33.651 | 73.999 | 93.879 | 69.727 |
| L1-d3 | 2,000,000 | 10.531 | 58.716 | 83.594 | 93.766 | 40.576 |
| L1-d3 | 4,000,000 | 7.272 | 48.358 | 79.818 | 93.879 | 50.464 |
| L2-d2 | 2,000,000 | 2.786 | 26.740 | 65.645 | 93.766 | 76.514 |
| L2-d2 | 4,000,000 | 1.646 | 18.914 | 55.146 | 93.879 | 83.667 |
| L2-d3 | 2,000,000 | 6.800 | 44.709 | 79.007 | 93.766 | 55.005 |
| L2-d3 | 4,000,000 | 4.583 | 35.470 | 72.223 | 93.879 | 63.794 |

[Seams, unseen arrivals, source-edge crossings and fixed two-window union coverage potential](/data2/latent-basemap-research/next-20261105/e1/monet-seams/result.json). Union coverage is diagnostic opportunity, not a trained overlapping-layout result.

## Validity, utility and readiness

Completion record: **complete**. Implementation witnesses: **witnesses_pass**. Scientific claim review: **passed_scientific_claims_review**. [Audit artifacts](/data2/latent-basemap-research/next-20261105/reports/E1-completion-audit).


B15 benefit, broad-budget noninferiority, zero-recovery changes, seam costs and serving costs are separate decisions. The original utility guard asks whether B250/B2000 lower intervals exceed −1 pp and whether the zero-B15 upper interval is below +1 pp. Passing B15 alone is not application utility. Promotion is unassessed. Incomplete or budget-limited comparisons remain unresolved; they do not reject a technique family.

| Source | Contrast | B250 lower bound (pp) | B2000 lower bound (pp) | Zero-B15 upper bound (pp) | Broader utility screen |
| --- | --- | --- | --- | --- | --- |
| openalex | L1-L0-d2-2000000 | -0.933 | 0.529 | 2.954 | one or more margins not met |
| openalex | L1-L0-d2-4000000 | -0.396 | -0.233 | 1.099 | one or more margins not met |
| openalex | L1-L0-d3-2000000 | 9.552 | 7.196 | -11.841 | all three margins met |
| openalex | L1-L0-d3-4000000 | 8.921 | 10.200 | -10.791 | all three margins met |
| openalex | L2-L0-d2-2000000 | -10.330 | -16.410 | 11.011 | one or more margins not met |
| openalex | L2-L0-d2-4000000 | -6.789 | -17.549 | 7.178 | one or more margins not met |
| openalex | L2-L0-d3-2000000 | -1.317 | -1.266 | 0.244 | one or more margins not met |
| openalex | L2-L0-d3-4000000 | -0.020 | -1.297 | -1.831 | one or more margins not met |
| openalex | L2-L1-d2-2000000 | -9.860 | -17.313 | 9.473 | one or more margins not met |
| openalex | L2-L1-d2-4000000 | -6.815 | -17.804 | 7.275 | one or more margins not met |
| openalex | L2-L1-d3-2000000 | -11.450 | -8.822 | 13.867 | one or more margins not met |
| openalex | L2-L1-d3-4000000 | -9.544 | -11.973 | 10.620 | one or more margins not met |
| monet | L1-L0-d2-2000000 | -1.587 | 0.151 | 2.759 | one or more margins not met |
| monet | L1-L0-d2-4000000 | -0.594 | -0.319 | 1.733 | one or more margins not met |
| monet | L1-L0-d3-2000000 | 11.919 | 3.167 | -15.771 | all three margins met |
| monet | L1-L0-d3-4000000 | 14.093 | 5.513 | -17.505 | all three margins met |
| monet | L2-L0-d2-2000000 | -20.329 | -15.238 | 20.215 | one or more margins not met |
| monet | L2-L0-d2-4000000 | -15.488 | -19.595 | 15.601 | one or more margins not met |
| monet | L2-L0-d3-2000000 | -2.285 | -1.699 | -1.270 | one or more margins not met |
| monet | L2-L0-d3-4000000 | 1.108 | -2.352 | -4.175 | one or more margins not met |
| monet | L2-L1-d2-2000000 | -19.281 | -15.685 | 19.165 | one or more margins not met |
| monet | L2-L1-d2-4000000 | -15.469 | -19.668 | 15.552 | one or more margins not met |
| monet | L2-L1-d3-2000000 | -14.749 | -5.142 | 16.138 | one or more margins not met |
| monet | L2-L1-d3-4000000 | -13.615 | -8.229 | 15.063 | one or more margins not met |

Source-distance excess is a secondary map-top15 cosine diagnostic, using FP32 CPU cosine against CUDA FP32 source-truth cutoffs. Unreachable inverse budgets stay infinite. Zero-coverage conditional recall stays undefined; no affected queries are dropped. The five query panels are development (4,096), fitted A/B/C (512 each), and calibration (1,024). Development and fitted B/C points were unseen by the A2M trunk and head.

[Registration](../registrations/E1-v1.json), [resource accounting](/data2/latent-basemap-research/next-20261105/reports/resource-accounting.json), [learning journal](../journal.md).
