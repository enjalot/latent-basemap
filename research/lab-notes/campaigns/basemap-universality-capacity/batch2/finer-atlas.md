# Do smaller fixed regions recover useful detail?

[Paired figure](figures/finer-atlas-four-million.svg) · [Prospective plan](finer-atlas-proposal.md) · [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-finer-atlas-v1.json) · [Four-million baseline](window-four-million.md) · [Matched overlap tradeoff](overlap-geometry-arrival.md) · [Resource accounting](resource-accounting.md)

A single nested change from16 to64 owners keeps the native2D overview and65,536 unique training points fixed. Both local2D and3D maps use the same declared native fitting recipe, with barycentric and attraction insertion. Root filtering and root-through-local-anchor controls remain independent of learned-chart failures.

Finer regions must lose or retain source coverage at fixed targets. The question is whether improved local resolution compensates for those exclusions. Partition changes also change graph/negative pools, anchor selection, coordinate scale and work; equal support is not equal compute. Independent native charts are not learned sharing across scales.

Full new bounds: 75.406 CPU-core hours, 5.278 GPU-stage hours and 0.801 GiB. Storage including all reservations and closeout at admission: 5.654/6 GiB.

Exactly1,024 exposed density-development families, the same1M/4M source targets and fixed-old-target controls. Original16-owner and boundary cohorts stay fixed for paired inference;64-leaf means are descriptive. Conditional intervals do not include fit/draw variability or confirmation.

## OpenAlex

64 training regions contain 1,022–1,026 points. Exact old tree prefix, parent owners and inherited root coordinates passed. Calibration leaves without a witness: []. [Preparation](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/prepare.json).

### 1,000,000 current references

| Map | 16-owner B15 / B250 / B2000, % | 64-owner B15 / B250 / B2000, % | Fine zero B15, % | Fine coverage, % |
|---|---|---|---|---|
| [Overview in window](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/1000000-overview_window.json) | 0.879 / 7.650 / 22.038 | 0.879 / 7.552 / 21.204 | 91.211 | 44.434 |
| [Overview via local anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/1000000-local_anchor_overview.json) | 1.374 / 12.799 / 35.137 | 1.452 / 12.409 / 30.319 | 86.523 | 44.434 |
| [Local2D barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/1000000-local_bary.json) | 1.712 / 14.408 / 37.728 | 1.992 / 15.482 / 33.451 | 82.324 | 44.434 |
| [Local2D attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/1000000-local_attraction.json) | 2.812 / 22.773 / 45.137 | 3.164 / 20.820 / 34.518 | 72.461 | 44.434 |
| [Local3D barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/1000000-d3_barycenter.json) | 2.904 / 20.729 / 45.332 | 3.184 / 20.039 / 36.654 | 72.559 | 44.434 |
| [Local3D attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/1000000-d3_attraction.json) | 4.212 / 26.569 / 47.611 | 4.388 / 23.027 / 36.068 | 64.746 | 44.434 |

Full profiles retain absolute uncertainty, all six budgets, tails, full source denominators, unreachable inverse budgets, source excess, collision density and candidate payload.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original margins |
|---|---|---|---|---|
| partition_overview_window | +0.000 [-0.033, +0.026] | -0.098 [-0.228, +0.020] | -0.833 [-1.328, -0.365] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| partition_local_anchor_overview | +0.078 [-0.202, +0.345] | -0.391 [-1.140, +0.371] | -4.818 [-6.003, -3.652] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_local_bary | +0.280 [-0.026, +0.592] | +1.074 [+0.013, +2.149] | -4.277 [-5.755, -2.754] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_local_attraction | +0.352 [-0.026, +0.729] | -1.953 [-3.079, -0.775] | -10.618 [-12.070, -9.173] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_d3_barycenter | +0.280 [-0.156, +0.716] | -0.690 [-1.758, +0.417] | -8.678 [-10.085, -7.337] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| partition_d3_attraction | +0.176 [-0.293, +0.638] | -3.542 [-4.655, -2.363] | -11.543 [-13.008, -10.150] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| restricted_anchor | +0.573 [+0.299, +0.840] | +4.857 [+4.167, +5.606] | +9.115 [+8.197, +10.137] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| local_geometry | +0.540 [+0.228, +0.840] | +3.073 [+2.181, +3.952] | +3.132 [+2.292, +4.010] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| arrival_2d | +1.172 [+0.820, +1.530] | +5.339 [+4.577, +6.159] | +1.068 [+0.521, +1.628] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| arrival_3d | +1.204 [+0.840, +1.582] | +2.988 [+2.337, +3.659] | -0.586 [-1.055, -0.124] | B2000_guard: not passed, useful_B15: pass, zero_B15_guard: pass |
| dimension_barycenter | +1.191 [+0.879, +1.511] | +4.557 [+3.854, +5.274] | +3.203 [+2.617, +3.796] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_attraction | +1.224 [+0.885, +1.576] | +2.207 [+1.628, +2.761] | +1.549 [+0.977, +2.168] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| local_system_2d | +2.285 [+1.888, +2.682] | +13.268 [+12.096, +14.479] | +13.314 [+12.168, +14.492] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| partition_interaction_restricted_anchor | +0.078 [-0.208, +0.345] | -0.293 [-1.055, +0.449] | -3.984 [-5.130, -2.917] | Explanatory interaction |
| partition_interaction_local_geometry | +0.202 [-0.156, +0.573] | +1.465 [+0.482, +2.442] | +0.540 [-0.651, +1.725] | Explanatory interaction |
| partition_interaction_arrival_2d | +0.072 [-0.365, +0.508] | -3.027 [-4.160, -1.920] | -6.341 [-7.350, -5.332] | Explanatory interaction |
| partition_interaction_arrival_3d | -0.104 [-0.592, +0.371] | -2.852 [-3.841, -1.810] | -2.865 [-3.613, -2.096] | Explanatory interaction |
| partition_interaction_dimension_barycenter | +0.000 [-0.430, +0.417] | -1.764 [-2.760, -0.840] | -4.401 [-5.463, -3.339] | Explanatory interaction |
| partition_interaction_dimension_attraction | -0.176 [-0.658, +0.326] | -1.589 [-2.441, -0.729] | -0.924 [-1.901, +0.085] | Explanatory interaction |

[All paired cohorts and unavailable contrasts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/1000000-contrasts.json); scientific status: complete. A failed margin limits the named contrast, not a whole map family.

### 4,000,000 current references

| Map | 16-owner B15 / B250 / B2000, % | 64-owner B15 / B250 / B2000, % | Fine zero B15, % | Fine coverage, % |
|---|---|---|---|---|
| [Overview in window](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/4000000-overview_window.json) | 0.339 / 3.516 / 12.799 | 0.339 / 3.444 / 12.520 | 96.289 | 47.936 |
| [Overview via local anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/4000000-local_anchor_overview.json) | 0.586 / 6.068 / 21.803 | 0.553 / 6.094 / 20.534 | 93.652 | 47.936 |
| [Local2D barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/4000000-local_bary.json) | 0.651 / 7.096 / 23.958 | 0.723 / 8.197 / 24.909 | 91.992 | 47.936 |
| [Local2D attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/4000000-local_attraction.json) | 1.048 / 11.517 / 34.746 | 1.289 / 12.695 / 29.557 | 85.254 | 47.936 |
| [Local3D barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/4000000-d3_barycenter.json) | 1.458 / 10.859 / 32.845 | 1.660 / 12.064 / 30.273 | 82.910 | 47.936 |
| [Local3D attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/4000000-d3_attraction.json) | 2.012 / 15.020 / 39.284 | 2.266 / 15.169 / 31.784 | 77.539 | 47.936 |

Full profiles retain absolute uncertainty, all six budgets, tails, full source denominators, unreachable inverse budgets, source excess, collision density and candidate payload.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original margins |
|---|---|---|---|---|
| partition_overview_window | +0.000 [+0.000, +0.000] | -0.072 [-0.143, -0.007] | -0.280 [-0.541, -0.033] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| partition_local_anchor_overview | -0.033 [-0.182, +0.117] | +0.026 [-0.625, +0.677] | -1.270 [-2.305, -0.208] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_local_bary | +0.072 [-0.117, +0.267] | +1.100 [+0.319, +1.843] | +0.951 [-0.352, +2.285] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: not passed |
| partition_local_attraction | +0.241 [-0.020, +0.514] | +1.178 [+0.267, +2.142] | -5.189 [-6.582, -3.756] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| partition_d3_barycenter | +0.202 [-0.104, +0.508] | +1.204 [+0.293, +2.109] | -2.572 [-3.880, -1.237] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| partition_d3_attraction | +0.254 [-0.085, +0.579] | +0.150 [-0.820, +1.198] | -7.500 [-8.874, -6.068] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| restricted_anchor | +0.215 [+0.046, +0.391] | +2.650 [+2.077, +3.307] | +8.014 [+7.077, +9.004] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| local_geometry | +0.169 [-0.033, +0.378] | +2.103 [+1.380, +2.786] | +4.375 [+3.385, +5.391] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| arrival_2d | +0.566 [+0.358, +0.762] | +4.499 [+3.737, +5.313] | +4.648 [+3.763, +5.560] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| arrival_3d | +0.605 [+0.332, +0.879] | +3.105 [+2.428, +3.815] | +1.510 [+0.814, +2.187] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| dimension_barycenter | +0.937 [+0.684, +1.198] | +3.867 [+3.262, +4.499] | +5.365 [+4.583, +6.237] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_attraction | +0.977 [+0.716, +1.257] | +2.474 [+1.849, +3.093] | +2.227 [+1.549, +2.936] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| local_system_2d | +0.951 [+0.723, +1.172] | +9.251 [+8.275, +10.228] | +17.038 [+15.664, +18.366] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| partition_interaction_restricted_anchor | -0.033 [-0.182, +0.117] | +0.098 [-0.573, +0.742] | -0.990 [-1.986, -0.026] | Explanatory interaction |
| partition_interaction_local_geometry | +0.104 [-0.111, +0.339] | +1.074 [+0.299, +1.895] | +2.220 [+0.885, +3.424] | Explanatory interaction |
| partition_interaction_arrival_2d | +0.169 [-0.117, +0.456] | +0.078 [-0.859, +1.035] | -6.139 [-7.389, -4.850] | Explanatory interaction |
| partition_interaction_arrival_3d | +0.052 [-0.293, +0.384] | -1.055 [-1.992, -0.032] | -4.928 [-6.029, -3.795] | Explanatory interaction |
| partition_interaction_dimension_barycenter | +0.130 [-0.195, +0.436] | +0.104 [-0.749, +0.990] | -3.522 [-4.681, -2.337] | Explanatory interaction |
| partition_interaction_dimension_attraction | +0.013 [-0.345, +0.365] | -1.029 [-1.862, -0.143] | -2.311 [-3.366, -1.237] | Explanatory interaction |

[All paired cohorts and unavailable contrasts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/4000000-contrasts.json); scientific status: complete. A failed margin limits the named contrast, not a whole map family.

### Additional competition versus new source targets

| Map / effect | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| overview_window / fixed1m_target_competition | -0.638 [-0.801, -0.488] | -4.701 [-5.319, -4.082] | -10.221 [-11.087, -9.382] |
| overview_window / changed_source_targets | +0.098 [-0.007, +0.215] | +0.592 [+0.273, +0.924] | +1.536 [+1.028, +2.018] |
| overview_window / total_population_change | -0.540 [-0.710, -0.378] | -4.108 [-4.720, -3.457] | -8.685 [-9.577, -7.793] |
| local_anchor_overview / fixed1m_target_competition | -0.970 [-1.172, -0.775] | -7.676 [-8.444, -6.901] | -12.669 [-13.568, -11.836] |
| local_anchor_overview / changed_source_targets | +0.072 [-0.085, +0.228] | +1.361 [+0.957, +1.797] | +2.884 [+2.240, +3.535] |
| local_anchor_overview / total_population_change | -0.898 [-1.172, -0.651] | -6.315 [-7.142, -5.540] | -9.785 [-10.781, -8.841] |
| local_bary / fixed1m_target_competition | -1.348 [-1.589, -1.107] | -8.880 [-9.642, -8.086] | -12.285 [-13.177, -11.432] |
| local_bary / changed_source_targets | +0.078 [-0.072, +0.241] | +1.595 [+1.100, +2.057] | +3.743 [+3.092, +4.375] |
| local_bary / total_population_change | -1.270 [-1.549, -0.996] | -7.285 [-8.145, -6.478] | -8.542 [-9.499, -7.572] |
| local_attraction / fixed1m_target_competition | -2.292 [-2.604, -1.979] | -10.833 [-11.719, -10.013] | -8.535 [-9.297, -7.793] |
| local_attraction / changed_source_targets | +0.417 [+0.215, +0.612] | +2.708 [+2.135, +3.294] | +3.574 [+2.858, +4.310] |
| local_attraction / total_population_change | -1.875 [-2.227, -1.523] | -8.125 [-9.024, -7.259] | -4.961 [-5.911, -3.997] |
| d3_barycenter / fixed1m_target_competition | -2.116 [-2.435, -1.803] | -10.723 [-11.589, -9.883] | -10.260 [-11.081, -9.466] |
| d3_barycenter / changed_source_targets | +0.592 [+0.351, +0.833] | +2.747 [+2.200, +3.269] | +3.880 [+3.145, +4.577] |
| d3_barycenter / total_population_change | -1.523 [-1.895, -1.172] | -7.975 [-8.913, -7.129] | -6.380 [-7.403, -5.410] |
| d3_attraction / fixed1m_target_competition | -2.956 [-3.327, -2.611] | -10.938 [-11.823, -10.117] | -8.092 [-8.828, -7.402] |
| d3_attraction / changed_source_targets | +0.833 [+0.566, +1.094] | +3.079 [+2.467, +3.678] | +3.809 [+3.053, +4.564] |
| d3_attraction / total_population_change | -2.122 [-2.520, -1.732] | -7.858 [-8.724, -6.979] | -4.284 [-5.248, -3.294] |

[Density decomposition and missing comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/density-contrasts.json). Fractional budgets grow; monotonicity checks apply only to the three fixed budgets.

### 2D movement and chart disagreement

| Quantity / overview RMS | Mean [95% CI] |
|---|---|
| bary_root_child | 0.1155 [0.1104, 0.1211] |
| bary_sibling_disagreement | 0.2927 [0.2820, 0.3034] |
| bary_version_movement | 0.2159 [0.2073, 0.2248] |
| attraction_root_child | 0.1173 [0.1120, 0.1228] |
| attraction_sibling_disagreement | 0.2934 [0.2826, 0.3043] |
| attraction_version_movement | 0.2179 [0.2091, 0.2273] |

[Training-only transforms and full tails](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/movement-d2.json). Fine siblings represent smaller region pairs than the old16-owner study. Version movement differs from arrival drift; this is not a continuous or semantic seam guarantee.

### 3D movement and chart disagreement

| Quantity / overview RMS | Mean [95% CI] |
|---|---|
| bary_root_child | 0.1114 [0.1066, 0.1166] |
| bary_sibling_disagreement | 0.2958 [0.2844, 0.3073] |
| bary_version_movement | 0.2135 [0.2055, 0.2221] |
| attraction_root_child | 0.1137 [0.1086, 0.1190] |
| attraction_sibling_disagreement | 0.2969 [0.2852, 0.3084] |
| attraction_version_movement | 0.2170 [0.2085, 0.2258] |

[Training-only transforms and full tails](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/movement-d3.json). Fine siblings represent smaller region pairs than the old16-owner study. Version movement differs from arrival drift; this is not a continuous or semantic seam guarantee.

### Complete new-point insertion

First d3_attraction point in a fresh worker: 3.130s.

| Map | Arrivals | Warm median, ms |
|---|---|---|
| overview_window | 1 | 518.748 |
| overview_window | 1024 | 88.093 |
| local_anchor_overview | 1 | 70.158 |
| local_anchor_overview | 1024 | 157.315 |
| local_bary | 1 | 69.688 |
| local_bary | 1024 | 152.518 |
| local_attraction | 1 | 70.998 |
| local_attraction | 1024 | 163.998 |
| d3_barycenter | 1 | 70.883 |
| d3_barycenter | 1024 | 148.084 |
| d3_attraction | 1 | 72.807 |
| d3_attraction | 1024 | 160.823 |

[All observations, resident state and scope](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/performance.json). Source/PCA, overview lookup, routing and local insertion count. Encoder, static-coordinate lookup, rendering and network are excluded. Ordered shared-host observations are not causal speedups or latency-tail guarantees.

Failed or interrupted attempts remain charged: [49-finer-05-attempt-openalex-1000000-overview_window](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/jobs/49-finer-05-attempt-openalex-1000000-overview_window/receipt.json), [49-finer-05-attempt-openalex-4000000-fixed1000000-overview_window](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/jobs/49-finer-05-attempt-openalex-4000000-fixed1000000-overview_window/receipt.json), [49-finer-05-attempt-openalex-4000000-overview_window](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/jobs/49-finer-05-attempt-openalex-4000000-overview_window/receipt.json). Missing scientific comparisons remain unresolved.

## MONET

64 training regions contain 1,023–1,026 points. Exact old tree prefix, parent owners and inherited root coordinates passed. Calibration leaves without a witness: []. [Preparation](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/prepare.json).

### 1,000,000 current references

| Map | 16-owner B15 / B250 / B2000, % | 64-owner B15 / B250 / B2000, % | Fine zero B15, % | Fine coverage, % |
|---|---|---|---|---|
| [Overview in window](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/1000000-overview_window.json) | 6.335 / 32.624 / 52.194 | 6.328 / 32.559 / 51.068 | 60.645 | 64.382 |
| [Overview via local anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/1000000-local_anchor_overview.json) | 8.092 / 43.242 / 66.400 | 7.370 / 39.844 / 60.085 | 55.371 | 64.382 |
| [Local2D barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/1000000-local_bary.json) | 8.145 / 43.529 / 65.566 | 7.181 / 40.781 / 59.505 | 54.590 | 64.382 |
| [Local2D attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/1000000-local_attraction.json) | 9.082 / 49.245 / 67.578 | 8.353 / 44.577 / 59.030 | 48.926 | 64.382 |
| [Local3D barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/1000000-d3_barycenter.json) | 10.150 / 48.932 / 69.655 | 9.258 / 45.807 / 61.712 | 45.312 | 64.382 |
| [Local3D attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/1000000-d3_attraction.json) | 10.814 / 51.465 / 69.512 | 10.169 / 46.868 / 60.625 | 40.625 | 64.382 |

Full profiles retain absolute uncertainty, all six budgets, tails, full source denominators, unreachable inverse budgets, source excess, collision density and candidate payload.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original margins |
|---|---|---|---|---|
| partition_overview_window | -0.007 [-0.020, +0.000] | -0.065 [-0.202, +0.059] | -1.126 [-1.667, -0.664] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| partition_local_anchor_overview | -0.723 [-1.166, -0.299] | -3.398 [-4.512, -2.344] | -6.315 [-7.494, -5.104] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_local_bary | -0.964 [-1.543, -0.364] | -2.747 [-4.174, -1.347] | -6.061 [-7.376, -4.701] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_local_attraction | -0.729 [-1.380, -0.059] | -4.668 [-6.178, -3.086] | -8.548 [-9.909, -7.161] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_d3_barycenter | -0.892 [-1.497, -0.260] | -3.125 [-4.486, -1.758] | -7.943 [-9.173, -6.693] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_d3_attraction | -0.645 [-1.348, +0.052] | -4.596 [-6.061, -3.170] | -8.887 [-10.176, -7.617] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| restricted_anchor | +1.042 [+0.514, +1.556] | +7.285 [+6.028, +8.490] | +9.017 [+7.865, +10.111] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| local_geometry | -0.189 [-0.684, +0.352] | +0.938 [-0.137, +2.044] | -0.579 [-1.250, +0.085] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| arrival_2d | +1.172 [+0.755, +1.615] | +3.796 [+2.930, +4.707] | -0.475 [-0.905, -0.033] | B2000_guard: not passed, useful_B15: pass, zero_B15_guard: pass |
| arrival_3d | +0.911 [+0.488, +1.341] | +1.061 [+0.260, +1.843] | -1.087 [-1.458, -0.716] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| dimension_barycenter | +2.077 [+1.608, +2.533] | +5.026 [+4.108, +5.990] | +2.207 [+1.627, +2.799] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_attraction | +1.816 [+1.296, +2.318] | +2.292 [+1.536, +3.066] | +1.595 [+0.970, +2.207] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| local_system_2d | +2.025 [+1.374, +2.650] | +12.018 [+10.521, +13.542] | +7.962 [+6.790, +9.160] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| partition_interaction_restricted_anchor | -0.716 [-1.159, -0.293] | -3.333 [-4.434, -2.292] | -5.189 [-6.315, -4.023] | Explanatory interaction |
| partition_interaction_local_geometry | -0.241 [-0.827, +0.345] | +0.651 [-0.586, +1.934] | +0.254 [-0.775, +1.309] | Explanatory interaction |
| partition_interaction_arrival_2d | +0.234 [-0.352, +0.853] | -1.921 [-3.158, -0.677] | -2.487 [-3.275, -1.706] | Explanatory interaction |
| partition_interaction_arrival_3d | +0.247 [-0.287, +0.807] | -1.471 [-2.552, -0.456] | -0.944 [-1.536, -0.378] | Explanatory interaction |
| partition_interaction_dimension_barycenter | +0.072 [-0.586, +0.768] | -0.378 [-1.725, +0.990] | -1.882 [-3.054, -0.775] | Explanatory interaction |
| partition_interaction_dimension_attraction | +0.085 [-0.618, +0.807] | +0.072 [-1.068, +1.178] | -0.339 [-1.393, +0.573] | Explanatory interaction |

[All paired cohorts and unavailable contrasts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/1000000-contrasts.json); scientific status: complete. A failed margin limits the named contrast, not a whole map family.

### 4,000,000 current references

| Map | 16-owner B15 / B250 / B2000, % | 64-owner B15 / B250 / B2000, % | Fine zero B15, % | Fine coverage, % |
|---|---|---|---|---|
| [Overview in window](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/4000000-overview_window.json) | 3.132 / 20.768 / 42.604 | 3.132 / 20.749 / 42.161 | 74.609 | 66.973 |
| [Overview via local anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/4000000-local_anchor_overview.json) | 4.134 / 27.513 / 56.634 | 3.587 / 25.085 / 51.973 | 71.777 | 66.973 |
| [Local2D barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/4000000-local_bary.json) | 4.030 / 26.452 / 56.387 | 3.529 / 25.547 / 52.370 | 71.777 | 66.973 |
| [Local2D attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/4000000-local_attraction.json) | 4.388 / 30.820 / 61.139 | 4.277 / 29.499 / 54.264 | 65.430 | 66.973 |
| [Local3D barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/4000000-d3_barycenter.json) | 5.469 / 32.832 / 62.389 | 4.941 / 30.625 / 57.357 | 61.035 | 66.973 |
| [Local3D attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/4000000-d3_attraction.json) | 5.658 / 34.844 / 63.730 | 5.221 / 32.051 / 56.654 | 59.180 | 66.973 |

Full profiles retain absolute uncertainty, all six budgets, tails, full source denominators, unreachable inverse budgets, source excess, collision density and candidate payload.

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original margins |
|---|---|---|---|---|
| partition_overview_window | +0.000 [+0.000, +0.000] | -0.020 [-0.091, +0.052] | -0.443 [-0.677, -0.234] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| partition_local_anchor_overview | -0.547 [-0.905, -0.189] | -2.428 [-3.477, -1.425] | -4.661 [-5.911, -3.366] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_local_bary | -0.501 [-0.970, -0.039] | -0.905 [-2.168, +0.404] | -4.017 [-5.521, -2.448] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_local_attraction | -0.111 [-0.612, +0.404] | -1.322 [-2.656, +0.078] | -6.875 [-8.347, -5.358] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_d3_barycenter | -0.527 [-1.022, -0.007] | -2.207 [-3.458, -0.905] | -5.033 [-6.348, -3.613] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_d3_attraction | -0.436 [-0.938, +0.098] | -2.793 [-4.180, -1.374] | -7.077 [-8.568, -5.612] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| restricted_anchor | +0.456 [+0.111, +0.820] | +4.336 [+3.210, +5.410] | +9.811 [+8.424, +11.133] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| local_geometry | -0.059 [-0.456, +0.352] | +0.462 [-0.612, +1.511] | +0.397 [-0.658, +1.445] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| arrival_2d | +0.749 [+0.397, +1.113] | +3.952 [+3.118, +4.837] | +1.895 [+1.139, +2.663] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| arrival_3d | +0.280 [-0.065, +0.612] | +1.426 [+0.658, +2.220] | -0.703 [-1.413, +0.026] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: pass |
| dimension_barycenter | +1.413 [+1.042, +1.784] | +5.078 [+4.245, +5.951] | +4.987 [+4.088, +5.905] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| dimension_attraction | +0.944 [+0.566, +1.315] | +2.552 [+1.667, +3.424] | +2.389 [+1.699, +3.093] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| local_system_2d | +1.146 [+0.690, +1.628] | +8.750 [+7.363, +10.176] | +12.103 [+10.547, +13.659] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| partition_interaction_restricted_anchor | -0.547 [-0.905, -0.189] | -2.409 [-3.444, -1.432] | -4.219 [-5.424, -2.943] | Explanatory interaction |
| partition_interaction_local_geometry | +0.046 [-0.384, +0.495] | +1.523 [+0.279, +2.741] | +0.645 [-0.651, +2.025] | Explanatory interaction |
| partition_interaction_arrival_2d | +0.391 [-0.072, +0.879] | -0.417 [-1.511, +0.710] | -2.858 [-3.985, -1.725] | Explanatory interaction |
| partition_interaction_arrival_3d | +0.091 [-0.319, +0.501] | -0.586 [-1.576, +0.417] | -2.044 [-3.001, -1.172] | Explanatory interaction |
| partition_interaction_dimension_barycenter | -0.026 [-0.560, +0.527] | -1.302 [-2.598, -0.046] | -1.016 [-2.363, +0.273] | Explanatory interaction |
| partition_interaction_dimension_attraction | -0.326 [-0.899, +0.215] | -1.471 [-2.689, -0.234] | -0.202 [-1.289, +0.814] | Explanatory interaction |

[All paired cohorts and unavailable contrasts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/4000000-contrasts.json); scientific status: complete. A failed margin limits the named contrast, not a whole map family.

### Additional competition versus new source targets

| Map / effect | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| overview_window / fixed1m_target_competition | -4.368 [-4.863, -3.874] | -15.371 [-16.556, -14.186] | -11.367 [-12.383, -10.351] |
| overview_window / changed_source_targets | +1.172 [+0.853, +1.504] | +3.561 [+2.930, +4.277] | +2.461 [+1.816, +3.118] |
| overview_window / total_population_change | -3.197 [-3.724, -2.689] | -11.810 [-12.936, -10.664] | -8.906 [-10.007, -7.826] |
| local_anchor_overview / fixed1m_target_competition | -5.117 [-5.632, -4.609] | -18.971 [-20.156, -17.728] | -11.816 [-12.917, -10.801] |
| local_anchor_overview / changed_source_targets | +1.335 [+0.977, +1.693] | +4.212 [+3.476, +4.955] | +3.704 [+2.995, +4.466] |
| local_anchor_overview / total_population_change | -3.783 [-4.323, -3.255] | -14.759 [-16.003, -13.483] | -8.112 [-9.199, -6.992] |
| local_bary / fixed1m_target_competition | -5.052 [-5.521, -4.570] | -19.603 [-20.859, -18.353] | -10.801 [-11.784, -9.792] |
| local_bary / changed_source_targets | +1.400 [+1.055, +1.738] | +4.368 [+3.620, +5.156] | +3.665 [+2.936, +4.401] |
| local_bary / total_population_change | -3.652 [-4.128, -3.132] | -15.234 [-16.426, -13.991] | -7.135 [-8.164, -6.106] |
| local_attraction / fixed1m_target_competition | -5.879 [-6.439, -5.338] | -20.508 [-21.778, -19.284] | -7.904 [-8.770, -7.064] |
| local_attraction / changed_source_targets | +1.803 [+1.445, +2.181] | +5.430 [+4.655, +6.270] | +3.138 [+2.435, +3.880] |
| local_attraction / total_population_change | -4.076 [-4.610, -3.516] | -15.078 [-16.276, -13.828] | -4.766 [-5.736, -3.789] |
| d3_barycenter / fixed1m_target_competition | -6.243 [-6.790, -5.697] | -20.788 [-22.057, -19.557] | -8.040 [-8.822, -7.246] |
| d3_barycenter / changed_source_targets | +1.927 [+1.510, +2.376] | +5.605 [+4.805, +6.426] | +3.685 [+2.949, +4.421] |
| d3_barycenter / total_population_change | -4.316 [-4.889, -3.691] | -15.182 [-16.491, -13.867] | -4.355 [-5.247, -3.431] |
| d3_attraction / fixed1m_target_competition | -7.064 [-7.624, -6.504] | -20.410 [-21.628, -19.128] | -7.344 [-8.145, -6.556] |
| d3_attraction / changed_source_targets | +2.116 [+1.712, +2.539] | +5.592 [+4.844, +6.426] | +3.372 [+2.682, +4.115] |
| d3_attraction / total_population_change | -4.948 [-5.541, -4.349] | -14.818 [-15.996, -13.574] | -3.971 [-4.961, -2.995] |

[Density decomposition and missing comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/density-contrasts.json). Fractional budgets grow; monotonicity checks apply only to the three fixed budgets.

### 2D movement and chart disagreement

| Quantity / overview RMS | Mean [95% CI] |
|---|---|
| bary_root_child | 0.1379 [0.1327, 0.1432] |
| bary_sibling_disagreement | 0.3256 [0.3158, 0.3351] |
| bary_version_movement | 0.2622 [0.2539, 0.2708] |
| attraction_root_child | 0.1382 [0.1331, 0.1436] |
| attraction_sibling_disagreement | 0.3266 [0.3166, 0.3361] |
| attraction_version_movement | 0.2639 [0.2554, 0.2724] |

[Training-only transforms and full tails](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/movement-d2.json). Fine siblings represent smaller region pairs than the old16-owner study. Version movement differs from arrival drift; this is not a continuous or semantic seam guarantee.

### 3D movement and chart disagreement

| Quantity / overview RMS | Mean [95% CI] |
|---|---|
| bary_root_child | 0.1358 [0.1305, 0.1411] |
| bary_sibling_disagreement | 0.3235 [0.3137, 0.3331] |
| bary_version_movement | 0.2633 [0.2548, 0.2719] |
| attraction_root_child | 0.1366 [0.1314, 0.1419] |
| attraction_sibling_disagreement | 0.3250 [0.3151, 0.3348] |
| attraction_version_movement | 0.2650 [0.2565, 0.2738] |

[Training-only transforms and full tails](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/movement-d3.json). Fine siblings represent smaller region pairs than the old16-owner study. Version movement differs from arrival drift; this is not a continuous or semantic seam guarantee.

### Complete new-point insertion

First d3_attraction point in a fresh worker: 20.793s.

| Map | Arrivals | Warm median, ms |
|---|---|---|
| overview_window | 1 | 156.922 |
| overview_window | 1024 | 416.821 |
| local_anchor_overview | 1 | 144.780 |
| local_anchor_overview | 1024 | 229.566 |
| local_bary | 1 | 134.386 |
| local_bary | 1024 | 217.144 |
| local_attraction | 1 | 134.808 |
| local_attraction | 1024 | 227.985 |
| d3_barycenter | 1 | 134.593 |
| d3_barycenter | 1024 | 217.465 |
| d3_attraction | 1 | 134.313 |
| d3_attraction | 1024 | 227.227 |

[All observations, resident state and scope](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/performance.json). Source/PCA, overview lookup, routing and local insertion count. Encoder, static-coordinate lookup, rendering and network are excluded. Ordered shared-host observations are not causal speedups or latency-tail guarantees.

Failed or interrupted attempts remain charged: [49-finer-05-attempt-monet-4000000-overview_window](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/jobs/49-finer-05-attempt-monet-4000000-overview_window/receipt.json), [49-finer-05-attempt-monet-4000000-fixed1000000-overview_window](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/jobs/49-finer-05-attempt-monet-4000000-fixed1000000-overview_window/receipt.json), [49-finer-05-attempt-monet-1000000-overview_window](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/jobs/49-finer-05-attempt-monet-1000000-overview_window/receipt.json). Missing scientific comparisons remain unresolved.

Validity, mechanism, utility and promotion remain separate. No confirmation or promotion is assessed. The64-window coordinate-index cost has not been measured;16-window lookup timings cannot be transferred to it.

Artifact availability: The completed H18 2D/3D full four-million coordinate payloads were retired after all consumers completed. Exact one-million reference prefixes, all query/alignment members, fitted charts and scientific profiles remain. [Retention ledger and replay requirements](closed-chart-retirement.md). This is not a lossless full-cache archive.
