# More support behind the same fixed windows

[Design](local-support-proposal.md) · [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-local-support-v1.json) · [Paired support figure](figures/local-support-four-million.svg) · [Window synthesis](window-synthesis.md) · [Resource accounting](resource-accounting.md)

H20 keeps the native 2D overview and its 16 windows fixed while expanding the reserved training support from 65,536 to 262,144. Original training-root coordinates remain exact; added training points are placed independently through the frozen old overview. Reference/query overview positions, routing, source targets and candidate coverage stay fixed.

In each dimension the sequence is old geometry with old anchors; new geometry with the same old anchors; then the same new geometry with all 262,144 anchors. Every cell uses the fixed 32-step attraction insertion rule. This separates sequential geometry and anchor-density effects, but is not a complete fit/index factorial, equal-compute comparison or learned sharing across scales.

Full new bounds: 66.156 CPU-core hours, 5.778 GPU-stage hours and 0.628 GiB. Full campaign forecast at admission: 143.036 CPU-core and 21.300 GPU-stage hours; all storage reservations plus closeout 5.938/6 GiB.

Exactly 1,024 exposed density families, 1M/4M current source targets and fixed-old-1M targets at 4M. Conditional intervals concern these fixed maps and families; they do not include fit/draw variability or confirmation.

## OpenAlex

The 16 new training pools contain 11,590–25,185 points. Old support/root identities, reference/query owners and family exclusions passed. [Preparation](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/prepare.json).

### 1,000,000 current references

| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [2D / old geometry + old anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-four-million-reference-cache-v2/1000000-local_attraction.json) | 2.812 | 22.773 | 45.137 | 74.121 | 65.866 |
| [2D / new geometry + old anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d2_fixed.json) | 3.086 | 24.115 | 45.521 | 72.754 | 65.866 |
| [2D / new geometry + dense anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d2_dense.json) | 4.551 | 29.004 | 49.310 | 66.113 | 65.866 |
| [3D / old geometry + old anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-four-million-reference-cache-v2/1000000-d3_attraction.json) | 4.212 | 26.569 | 47.611 | 66.309 | 65.866 |
| [3D / new geometry + old anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_fixed.json) | 4.772 | 28.223 | 48.464 | 63.184 | 65.866 |
| [3D / new geometry + dense anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_dense.json) | 7.025 | 32.402 | 51.641 | 52.930 | 65.866 |

Linked profiles retain absolute uncertainty, six budgets, tails, source-excess, inverse budgets, collision density, candidate counts and boundary cohorts. Coverage and candidate counts must exactly match the inherited 16-window baseline.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Registered margins |
|---|---|---|---|---|
| d2_fitted_support_at_fixed_anchors | +0.273 [-0.085, +0.632] | +1.341 [+0.469, +2.194] | +0.384 [-0.450, +1.328] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| d2_anchor_density_in_new_geometry | +1.465 [+1.003, +1.921] | +4.889 [+4.030, +5.840] | +3.789 [+3.001, +4.577] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| d2_combined_support_system | +1.738 [+1.256, +2.201] | +6.230 [+5.208, +7.246] | +4.173 [+3.125, +5.280] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| d3_fitted_support_at_fixed_anchors | +0.560 [+0.156, +0.977] | +1.654 [+0.898, +2.383] | +0.853 [+0.137, +1.608] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: passed |
| d3_anchor_density_in_new_geometry | +2.253 [+1.725, +2.773] | +4.180 [+3.268, +5.117] | +3.177 [+2.428, +3.932] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| d3_combined_support_system | +2.812 [+2.259, +3.353] | +5.833 [+4.844, +6.836] | +4.030 [+3.086, +4.968] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_old | +1.400 [+1.042, +1.745] | +3.796 [+3.105, +4.486] | +2.474 [+1.758, +3.210] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_fixed | +1.686 [+1.289, +2.090] | +4.108 [+3.346, +4.876] | +2.943 [+2.096, +3.776] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_dense | +2.474 [+2.025, +2.923] | +3.398 [+2.617, +4.160] | +2.331 [+1.615, +3.015] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_interaction_fixed | +0.286 [-0.208, +0.788] | +0.312 [-0.638, +1.296] | +0.469 [-0.599, +1.511] | Descriptive interaction |
| dimension_interaction_dense | +1.074 [+0.553, +1.615] | -0.397 [-1.406, +0.592] | -0.143 [-1.185, +0.873] | Descriptive interaction |

[All paired cohorts and unavailable cells](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-contrasts.json); scientific status: complete. Failed utility margins apply only to the named contrast.

### 4,000,000 current references

| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [2D / old geometry + old anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-four-million-reference-cache-v2/4000000-local_attraction.json) | 1.048 | 11.517 | 34.746 | 88.867 | 68.685 |
| [2D / new geometry + old anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/4000000-d2_fixed.json) | 1.211 | 12.786 | 36.328 | 85.449 | 68.685 |
| [2D / new geometry + dense anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/4000000-d2_dense.json) | 1.953 | 18.236 | 41.784 | 80.566 | 68.685 |
| [3D / old geometry + old anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-four-million-reference-cache-v2/4000000-d3_attraction.json) | 2.012 | 15.020 | 39.284 | 80.176 | 68.685 |
| [3D / new geometry + old anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/4000000-d3_fixed.json) | 2.181 | 16.979 | 40.820 | 76.953 | 68.685 |
| [3D / new geometry + dense anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/4000000-d3_dense.json) | 3.574 | 22.988 | 45.312 | 67.285 | 68.685 |

Linked profiles retain absolute uncertainty, six budgets, tails, source-excess, inverse budgets, collision density, candidate counts and boundary cohorts. Coverage and candidate counts must exactly match the inherited 16-window baseline.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Registered margins |
|---|---|---|---|---|
| d2_fitted_support_at_fixed_anchors | +0.163 [-0.072, +0.404] | +1.270 [+0.540, +2.064] | +1.582 [+0.547, +2.617] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: passed |
| d2_anchor_density_in_new_geometry | +0.742 [+0.456, +1.016] | +5.449 [+4.460, +6.400] | +5.456 [+4.492, +6.472] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: passed |
| d2_combined_support_system | +0.905 [+0.605, +1.224] | +6.719 [+5.664, +7.728] | +7.038 [+5.827, +8.314] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| d3_fitted_support_at_fixed_anchors | +0.169 [-0.137, +0.488] | +1.960 [+1.257, +2.650] | +1.536 [+0.742, +2.357] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: passed |
| d3_anchor_density_in_new_geometry | +1.393 [+0.996, +1.784] | +6.009 [+5.026, +6.966] | +4.492 [+3.548, +5.443] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| d3_combined_support_system | +1.562 [+1.133, +1.992] | +7.969 [+6.966, +8.997] | +6.029 [+4.908, +7.136] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_old | +0.964 [+0.683, +1.244] | +3.503 [+2.852, +4.141] | +4.538 [+3.724, +5.378] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_fixed | +0.970 [+0.690, +1.243] | +4.193 [+3.424, +4.889] | +4.492 [+3.646, +5.352] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_dense | +1.621 [+1.276, +1.986] | +4.753 [+3.939, +5.554] | +3.529 [+2.702, +4.323] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_interaction_fixed | +0.007 [-0.391, +0.391] | +0.690 [-0.267, +1.589] | -0.046 [-1.172, +1.068] | Descriptive interaction |
| dimension_interaction_dense | +0.658 [+0.215, +1.107] | +1.250 [+0.280, +2.214] | -1.009 [-2.174, +0.130] | Descriptive interaction |

[All paired cohorts and unavailable cells](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/4000000-contrasts.json); scientific status: complete. Failed utility margins apply only to the named contrast.

### Crowding versus changing source targets

| Map / effect | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| d2_fixed / fixed1m_target_competition | -2.116 [-2.415, -1.823] | -13.796 [-14.733, -12.871] | -13.359 [-14.264, -12.441] |
| d2_fixed / changed_source_targets | +0.241 [+0.052, +0.430] | +2.467 [+1.895, +3.047] | +4.167 [+3.405, +4.883] |
| d2_fixed / total_population_change | -1.875 [-2.233, -1.536] | -11.328 [-12.292, -10.417] | -9.193 [-10.326, -8.086] |
| d2_dense / fixed1m_target_competition | -3.236 [-3.633, -2.845] | -14.714 [-15.684, -13.802] | -12.819 [-13.718, -11.895] |
| d2_dense / changed_source_targets | +0.638 [+0.378, +0.898] | +3.945 [+3.288, +4.583] | +5.293 [+4.440, +6.126] |
| d2_dense / total_population_change | -2.598 [-3.034, -2.174] | -10.768 [-11.797, -9.811] | -7.526 [-8.626, -6.484] |
| d3_fixed / fixed1m_target_competition | -3.366 [-3.750, -2.995] | -14.915 [-15.872, -13.958] | -12.656 [-13.522, -11.784] |
| d3_fixed / changed_source_targets | +0.775 [+0.521, +1.022] | +3.672 [+3.060, +4.310] | +5.013 [+4.232, +5.775] |
| d3_fixed / total_population_change | -2.591 [-3.014, -2.161] | -11.243 [-12.240, -10.319] | -7.643 [-8.685, -6.562] |
| d3_dense / fixed1m_target_competition | -4.642 [-5.104, -4.186] | -14.525 [-15.475, -13.659] | -11.738 [-12.604, -10.853] |
| d3_dense / changed_source_targets | +1.191 [+0.853, +1.536] | +5.111 [+4.414, +5.833] | +5.410 [+4.538, +6.270] |
| d3_dense / total_population_change | -3.451 [-3.984, -2.956] | -9.414 [-10.423, -8.444] | -6.328 [-7.376, -5.273] |

[Full density decomposition](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/density-contrasts.json). Fixed-budget monotonicity is checked; fractional budgets grow with population.

### 2D movement and sibling disagreement

| Quantity / overview RMS | Mean [95% CI] |
|---|---|
| fixed_root_child | 0.2442 [0.2337, 0.2544] |
| fixed_sibling_disagreement | 0.5569 [0.5491, 0.5648] |
| fixed_version_movement | 0.1017 [0.0966, 0.1070] |
| dense_root_child | 0.2479 [0.2375, 0.2578] |
| dense_sibling_disagreement | 0.5610 [0.5524, 0.5700] |
| dense_version_movement | 0.1089 [0.1036, 0.1145] |
| anchor_density_movement | 0.0213 [0.0188, 0.0241] |

[Per-query movement and tails](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/movement-d2.json). All chart alignment gauges use the same original training support. Version movement is not arrival drift; sampled disagreement is not a continuous seam guarantee.

### 3D movement and sibling disagreement

| Quantity / overview RMS | Mean [95% CI] |
|---|---|
| fixed_root_child | 0.2364 [0.2270, 0.2459] |
| fixed_sibling_disagreement | 0.5573 [0.5494, 0.5652] |
| fixed_version_movement | 0.1077 [0.1021, 0.1135] |
| dense_root_child | 0.2411 [0.2317, 0.2509] |
| dense_sibling_disagreement | 0.5549 [0.5469, 0.5624] |
| dense_version_movement | 0.1181 [0.1126, 0.1238] |
| anchor_density_movement | 0.0244 [0.0215, 0.0276] |

[Per-query movement and tails](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/movement-d3.json). All chart alignment gauges use the same original training support. Version movement is not arrival drift; sampled disagreement is not a continuous seam guarantee.

### Complete new-point insertion

Fresh-worker first d3_dense point: 4.670s.

| Map | Arrivals | Warm median, ms |
|---|---|---|
| d2_fixed | 1 | 58.033 |
| d2_fixed | 1024 | 126.216 |
| d2_dense | 1 | 68.154 |
| d2_dense | 1024 | 354.461 |
| d3_fixed | 1 | 57.984 |
| d3_fixed | 1024 | 127.087 |
| d3_dense | 1 | 68.302 |
| d3_dense | 1024 | 354.991 |

[All timings and minimal/resident bundle bytes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/performance.json). Source/PCA, overview lookup, routing and local placement count. Ordered shared-host measurements do not establish latency tails or causal speedups. Encoder, static-coordinate neighbor lookup, rendering and network are excluded.

## MONET

The 16 new training pools contain 13,384–21,197 points. Old support/root identities, reference/query owners and family exclusions passed. [Preparation](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/prepare.json).

### 1,000,000 current references

| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [2D / old geometry + old anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-four-million-reference-cache-v2/1000000-local_attraction.json) | 9.082 | 49.245 | 67.578 | 44.043 | 75.124 |
| [2D / new geometry + old anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d2_fixed.json) | 9.102 | 48.672 | 66.165 | 44.922 | 75.124 |
| [2D / new geometry + dense anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d2_dense.json) | 12.865 | 55.286 | 69.219 | 33.691 | 75.124 |
| [3D / old geometry + old anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-four-million-reference-cache-v2/1000000-d3_attraction.json) | 10.814 | 51.465 | 69.512 | 38.867 | 75.124 |
| [3D / new geometry + old anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_fixed.json) | 10.781 | 51.842 | 68.314 | 39.453 | 75.124 |
| [3D / new geometry + dense anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_dense.json) | 14.766 | 57.435 | 71.315 | 27.051 | 75.124 |

Linked profiles retain absolute uncertainty, six budgets, tails, source-excess, inverse budgets, collision density, candidate counts and boundary cohorts. Coverage and candidate counts must exactly match the inherited 16-window baseline.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Registered margins |
|---|---|---|---|---|
| d2_fitted_support_at_fixed_anchors | +0.020 [-0.605, +0.645] | -0.573 [-1.745, +0.625] | -1.413 [-2.396, -0.436] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| d2_anchor_density_in_new_geometry | +3.763 [+2.949, +4.583] | +6.615 [+5.514, +7.767] | +3.053 [+2.155, +3.952] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| d2_combined_support_system | +3.783 [+2.943, +4.642] | +6.042 [+4.811, +7.331] | +1.641 [+0.657, +2.709] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| d3_fitted_support_at_fixed_anchors | -0.033 [-0.566, +0.521] | +0.378 [-0.501, +1.296] | -1.198 [-1.921, -0.566] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| d3_anchor_density_in_new_geometry | +3.984 [+3.158, +4.818] | +5.592 [+4.616, +6.615] | +3.001 [+2.298, +3.776] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| d3_combined_support_system | +3.952 [+3.138, +4.779] | +5.970 [+4.928, +7.097] | +1.803 [+1.061, +2.539] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_old | +1.732 [+1.165, +2.279] | +2.220 [+1.380, +3.060] | +1.934 [+1.237, +2.689] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_fixed | +1.680 [+1.094, +2.279] | +3.171 [+2.096, +4.329] | +2.148 [+1.191, +3.132] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_dense | +1.901 [+1.263, +2.546] | +2.148 [+1.367, +2.858] | +2.096 [+1.374, +2.878] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_interaction_fixed | -0.052 [-0.827, +0.749] | +0.951 [-0.560, +2.416] | +0.215 [-1.016, +1.406] | Descriptive interaction |
| dimension_interaction_dense | +0.169 [-0.671, +1.016] | -0.072 [-1.224, +1.087] | +0.163 [-0.905, +1.204] | Descriptive interaction |

[All paired cohorts and unavailable cells](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-contrasts.json); scientific status: complete. Failed utility margins apply only to the named contrast.

### 4,000,000 current references

| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [2D / old geometry + old anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-four-million-reference-cache-v2/4000000-local_attraction.json) | 4.388 | 30.820 | 61.139 | 64.648 | 77.461 |
| [2D / new geometry + old anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/4000000-d2_fixed.json) | 4.329 | 31.230 | 60.378 | 62.891 | 77.461 |
| [2D / new geometry + dense anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/4000000-d2_dense.json) | 6.250 | 39.805 | 65.710 | 54.492 | 77.461 |
| [3D / old geometry + old anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-four-million-reference-cache-v2/4000000-d3_attraction.json) | 5.658 | 34.844 | 63.730 | 57.227 | 77.461 |
| [3D / new geometry + old anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/4000000-d3_fixed.json) | 5.521 | 35.156 | 63.639 | 57.227 | 77.461 |
| [3D / new geometry + dense anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/4000000-d3_dense.json) | 8.014 | 43.145 | 67.988 | 45.996 | 77.461 |

Linked profiles retain absolute uncertainty, six budgets, tails, source-excess, inverse budgets, collision density, candidate counts and boundary cohorts. Coverage and candidate counts must exactly match the inherited 16-window baseline.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Registered margins |
|---|---|---|---|---|
| d2_fitted_support_at_fixed_anchors | -0.059 [-0.521, +0.384] | +0.410 [-0.788, +1.615] | -0.762 [-1.927, +0.384] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| d2_anchor_density_in_new_geometry | +1.921 [+1.374, +2.494] | +8.574 [+7.246, +10.013] | +5.332 [+4.323, +6.413] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| d2_combined_support_system | +1.862 [+1.276, +2.474] | +8.984 [+7.507, +10.462] | +4.570 [+3.366, +5.938] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| d3_fitted_support_at_fixed_anchors | -0.137 [-0.599, +0.332] | +0.312 [-0.677, +1.361] | -0.091 [-0.918, +0.762] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| d3_anchor_density_in_new_geometry | +2.493 [+1.888, +3.118] | +7.988 [+6.693, +9.284] | +4.349 [+3.392, +5.332] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| d3_combined_support_system | +2.357 [+1.712, +3.001] | +8.301 [+6.927, +9.655] | +4.258 [+3.242, +5.267] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_old | +1.270 [+0.840, +1.693] | +4.023 [+3.060, +5.000] | +2.591 [+1.816, +3.444] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_fixed | +1.191 [+0.762, +1.641] | +3.926 [+2.865, +5.033] | +3.262 [+2.187, +4.291] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_dense | +1.764 [+1.243, +2.285] | +3.340 [+2.376, +4.251] | +2.279 [+1.426, +3.112] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| dimension_interaction_fixed | -0.078 [-0.671, +0.521] | -0.098 [-1.569, +1.380] | +0.671 [-0.742, +1.986] | Descriptive interaction |
| dimension_interaction_dense | +0.495 [-0.169, +1.152] | -0.684 [-1.986, +0.606] | -0.313 [-1.517, +0.859] | Descriptive interaction |

[All paired cohorts and unavailable cells](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/4000000-contrasts.json); scientific status: complete. Failed utility margins apply only to the named contrast.

### Crowding versus changing source targets

| Map / effect | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| d2_fixed / fixed1m_target_competition | -6.439 [-6.979, -5.872] | -22.591 [-23.939, -21.308] | -9.447 [-10.410, -8.541] |
| d2_fixed / changed_source_targets | +1.667 [+1.328, +2.057] | +5.150 [+4.375, +5.951] | +3.659 [+2.943, +4.434] |
| d2_fixed / total_population_change | -4.772 [-5.345, -4.186] | -17.441 [-18.770, -16.211] | -5.788 [-6.777, -4.792] |
| d2_dense / fixed1m_target_competition | -8.743 [-9.447, -8.053] | -21.673 [-22.930, -20.443] | -6.973 [-7.826, -6.159] |
| d2_dense / changed_source_targets | +2.129 [+1.699, +2.578] | +6.191 [+5.332, +7.077] | +3.464 [+2.760, +4.206] |
| d2_dense / total_population_change | -6.615 [-7.266, -5.918] | -15.482 [-16.771, -14.193] | -3.509 [-4.492, -2.519] |
| d3_fixed / fixed1m_target_competition | -7.227 [-7.799, -6.634] | -23.014 [-24.264, -21.842] | -8.333 [-9.232, -7.533] |
| d3_fixed / changed_source_targets | +1.966 [+1.517, +2.389] | +6.328 [+5.501, +7.168] | +3.659 [+2.930, +4.356] |
| d3_fixed / total_population_change | -5.260 [-5.905, -4.609] | -16.686 [-17.962, -15.430] | -4.674 [-5.593, -3.730] |
| d3_dense / fixed1m_target_competition | -9.928 [-10.605, -9.206] | -21.309 [-22.480, -20.143] | -6.823 [-7.657, -6.022] |
| d3_dense / changed_source_targets | +3.177 [+2.656, +3.698] | +7.018 [+6.061, +7.917] | +3.496 [+2.747, +4.251] |
| d3_dense / total_population_change | -6.751 [-7.474, -6.068] | -14.290 [-15.547, -13.047] | -3.327 [-4.297, -2.344] |

[Full density decomposition](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/density-contrasts.json). Fixed-budget monotonicity is checked; fractional budgets grow with population.

### 2D movement and sibling disagreement

| Quantity / overview RMS | Mean [95% CI] |
|---|---|
| fixed_root_child | 0.2951 [0.2844, 0.3064] |
| fixed_sibling_disagreement | 0.6552 [0.6517, 0.6590] |
| fixed_version_movement | 0.0718 [0.0687, 0.0748] |
| dense_root_child | 0.2968 [0.2860, 0.3080] |
| dense_sibling_disagreement | 0.6504 [0.6464, 0.6545] |
| dense_version_movement | 0.0753 [0.0721, 0.0783] |
| anchor_density_movement | 0.0116 [0.0101, 0.0134] |

[Per-query movement and tails](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/movement-d2.json). All chart alignment gauges use the same original training support. Version movement is not arrival drift; sampled disagreement is not a continuous seam guarantee.

### 3D movement and sibling disagreement

| Quantity / overview RMS | Mean [95% CI] |
|---|---|
| fixed_root_child | 0.2918 [0.2812, 0.3030] |
| fixed_sibling_disagreement | 0.6575 [0.6529, 0.6622] |
| fixed_version_movement | 0.0877 [0.0844, 0.0911] |
| dense_root_child | 0.2931 [0.2827, 0.3042] |
| dense_sibling_disagreement | 0.6636 [0.6584, 0.6687] |
| dense_version_movement | 0.0920 [0.0889, 0.0955] |
| anchor_density_movement | 0.0154 [0.0132, 0.0178] |

[Per-query movement and tails](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/movement-d3.json). All chart alignment gauges use the same original training support. Version movement is not arrival drift; sampled disagreement is not a continuous seam guarantee.

### Complete new-point insertion

Fresh-worker first d3_dense point: 73.443s.

| Map | Arrivals | Warm median, ms |
|---|---|---|
| d2_fixed | 1 | 151.468 |
| d2_fixed | 1024 | 239.956 |
| d2_dense | 1 | 178.228 |
| d2_dense | 1024 | 468.601 |
| d3_fixed | 1 | 155.391 |
| d3_fixed | 1024 | 237.902 |
| d3_dense | 1 | 167.908 |
| d3_dense | 1024 | 470.940 |

[All timings and minimal/resident bundle bytes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/performance.json). Source/PCA, overview lookup, routing and local placement count. Ordered shared-host measurements do not establish latency tails or causal speedups. Encoder, static-coordinate neighbor lookup, rendering and network are excluded.

Validity, mechanism, utility and promotion remain separate. No confirmation or promotion is assessed. Broader fitted support can alter graph/negative pools, geometry scale and optimization work; a scoped loss is not a rejection of larger support generally.

**Artifact availability:** After H22/H23 consumers closed, the four full 4M projection payloads were retired. Exact 1M reference prefixes and every query/alignment member, fitted charts, graphs and scientific profiles remain. The original full payloads are unavailable. [Verified retention ledger](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/retentions/closed-support-charts-v1/complete.json) · [Availability and replay limits](closed-chart-retirement.md).
