# Does a finer atlas need more support?

[Design](finer-support-proposal.md) · [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-finer-support-v1.json) · [Original finer windows](finer-atlas.md) · [Support in 16 windows](local-support.md) · [Window synthesis](window-synthesis.md)

H24 adds native 3D charts at 262,144 support points behind the existing 64-window partition, in both datasets. The original 65,536-support 2D overview and all window boundaries remain fixed. The completed 16/64-window ×65k/262k-support endpoints form a specific two-by-two comparison. Two atlas versions are newly fitted; the other three cells per dataset are reused exactly.

Within the new geometry, old 65k versus dense 262k insertion anchors distinguish fitting changes from anchor density. Support and partition also change source graphs, local negative populations, scale and optimizer work; this is not equal compute or a pure parameter-capacity intervention. Native3D is fixed prospectively. No learned sharing across scales, chart-count sweep or draw/seed replication is tested.

Full new bounds: 33.811 CPU-core hours, 2.756 GPU-stage hours and 0.398 GiB. Preparation, failed attempts and dependent work count. [Actual accounting](resource-accounting.md).

The same 1,024 exposed families and clean 1M/4M references are used. Full-source truth remains the denominator; cross-window targets are not discarded from quality. Fixed-old1M targets at4M separate competition from changed source neighborhoods. All intervals condition on fixed fits and roles.

**Artifact availability:** after all H27 full-population and H28 indexing consumers closed, the two full4M projection payloads were retired. Exact first1M reference arrays and every query/alignment member remain under their own identities. Fits, graphs, profiles, costs and per-query evidence remain. This is not a lossless full-cache archive. [Retention ledger](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/retentions/closed-finer-support-v1/complete.json) · [Availability details](closed-chart-retirement.md).

![Support and partition endpoints at four million references](figures/finer-support-four-million.svg)

Lines connect measured endpoints. Absolute intervals do not replace the paired support/partition comparisons below.

[Follow-up diagnostic: retained-target changes versus new boundary exclusions](finer-exclusion.md).

## OpenAlex

### One million

| Atlas / anchors | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [small16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-four-million-reference-cache-v2/1000000-d3_attraction.json) | 4.212 | 26.569 | 47.611 | 66.309 | 65.866 |
| [small64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/1000000-d3_attraction.json) | 4.388 | 23.027 | 36.068 | 64.746 | 44.434 |
| [large16_fixed](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_fixed.json) | 4.772 | 28.223 | 48.464 | 63.184 | 65.866 |
| [large16_dense](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_dense.json) | 7.025 | 32.402 | 51.641 | 52.930 | 65.866 |
| [large64_fixed](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-support-v1/1000000-fixed.json) | 4.518 | 23.730 | 37.148 | 63.379 | 44.434 |
| [large64_dense](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-support-v1/1000000-dense.json) | 7.129 | 28.001 | 39.473 | 50.195 | 44.434 |

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Registered guards |
|---|---|---|---|---|
| support_in_16 | +2.812 [+2.259, +3.353] | +5.833 [+4.844, +6.836] | +4.030 [+3.086, +4.968] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| support_in_64 | +2.741 [+2.220, +3.288] | +4.974 [+4.128, +5.807] | +3.405 [+2.741, +4.056] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| partition_at_65k | +0.176 [-0.293, +0.638] | -3.542 [-4.655, -2.363] | -11.543 [-13.008, -10.150] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_at_262k | +0.104 [-0.430, +0.651] | -4.401 [-5.501, -3.229] | -12.168 [-13.470, -10.801] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: passed |
| support_partition_interaction | -0.072 [-0.723, +0.586] | -0.859 [-1.914, +0.195] | -0.625 [-1.654, +0.404] | Descriptive interaction |
| fine_geometry_at_old_anchors | +0.130 [-0.241, +0.508] | +0.703 [+0.124, +1.296] | +1.081 [+0.560, +1.608] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| fine_anchor_density | +2.611 [+2.129, +3.099] | +4.271 [+3.561, +5.033] | +2.324 [+1.816, +2.832] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| partition_new_geometry_old_anchors | -0.254 [-0.710, +0.189] | -4.492 [-5.664, -3.301] | -11.315 [-12.618, -10.032] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| anchor_density_partition_interaction | +0.358 [-0.228, +0.970] | +0.091 [-0.925, +1.081] | -0.853 [-1.628, -0.006] | Descriptive interaction |

[Full cohorts and unavailable comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-support-v1/1000000-contrasts.json); status **complete**. A failed guard applies to this tested recipe and population, not the entire technique family.

### Four million

| Atlas / anchors | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [small16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-four-million-reference-cache-v2/4000000-d3_attraction.json) | 2.012 | 15.020 | 39.284 | 80.176 | 68.685 |
| [small64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/4000000-d3_attraction.json) | 2.266 | 15.169 | 31.784 | 77.539 | 47.936 |
| [large16_fixed](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/4000000-d3_fixed.json) | 2.181 | 16.979 | 40.820 | 76.953 | 68.685 |
| [large16_dense](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/4000000-d3_dense.json) | 3.574 | 22.988 | 45.312 | 67.285 | 68.685 |
| [large64_fixed](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-support-v1/4000000-fixed.json) | 2.292 | 15.840 | 33.027 | 77.246 | 47.936 |
| [large64_dense](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-support-v1/4000000-dense.json) | 3.652 | 21.803 | 37.604 | 66.016 | 47.936 |

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Registered guards |
|---|---|---|---|---|
| support_in_16 | +1.562 [+1.133, +1.992] | +7.969 [+6.966, +8.997] | +6.029 [+4.908, +7.136] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| support_in_64 | +1.387 [+0.990, +1.803] | +6.634 [+5.632, +7.656] | +5.820 [+4.909, +6.725] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| partition_at_65k | +0.254 [-0.085, +0.579] | +0.150 [-0.820, +1.198] | -7.500 [-8.874, -6.068] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: passed |
| partition_at_262k | +0.078 [-0.339, +0.482] | -1.185 [-2.233, -0.052] | -7.708 [-9.036, -6.361] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| support_partition_interaction | -0.176 [-0.690, +0.358] | -1.335 [-2.552, -0.117] | -0.208 [-1.393, +1.022] | Descriptive interaction |
| fine_geometry_at_old_anchors | +0.026 [-0.254, +0.313] | +0.671 [+0.033, +1.361] | +1.243 [+0.605, +1.901] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| fine_anchor_density | +1.361 [+0.976, +1.764] | +5.964 [+5.084, +6.842] | +4.577 [+3.854, +5.332] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| partition_new_geometry_old_anchors | +0.111 [-0.247, +0.430] | -1.139 [-2.083, -0.085] | -7.793 [-9.102, -6.458] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| anchor_density_partition_interaction | -0.033 [-0.534, +0.469] | -0.046 [-1.133, +1.029] | +0.085 [-0.964, +1.185] | Descriptive interaction |

[Full cohorts and unavailable comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-support-v1/4000000-contrasts.json); status **complete**. A failed guard applies to this tested recipe and population, not the entire technique family.

### Four million, fixed-old1M targets

| Atlas / anchors | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [small16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-four-million-reference-cache-v2/4000000-fixed1000000-d3_attraction.json) | 1.328 | 12.096 | 34.681 | 84.375 | 65.866 |
| [small64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-atlas-v1/4000000-fixed1000000-d3_attraction.json) | 1.432 | 12.090 | 27.975 | 83.789 | 44.434 |
| [large16_fixed](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/4000000-fixed1000000-d3_fixed.json) | 1.406 | 13.307 | 35.807 | 83.398 | 65.866 |
| [large16_dense](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/4000000-fixed1000000-d3_dense.json) | 2.383 | 17.878 | 39.902 | 75.000 | 65.866 |
| [large64_fixed](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-support-v1/4000000-fixed1000000-fixed.json) | 1.471 | 12.279 | 28.796 | 83.105 | 44.434 |
| [large64_dense](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-support-v1/4000000-fixed1000000-dense.json) | 2.337 | 17.031 | 33.060 | 75.879 | 44.434 |

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Registered guards |
|---|---|---|---|---|
| support_in_16 | +1.055 [+0.755, +1.361] | +5.781 [+4.857, +6.712] | +5.221 [+4.232, +6.191] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| support_in_64 | +0.905 [+0.599, +1.217] | +4.941 [+4.089, +5.827] | +5.085 [+4.258, +5.886] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| partition_at_65k | +0.104 [-0.156, +0.371] | -0.007 [-0.853, +0.885] | -6.706 [-7.943, -5.475] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_at_262k | -0.046 [-0.365, +0.280] | -0.846 [-1.784, +0.143] | -6.842 [-8.080, -5.573] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| support_partition_interaction | -0.150 [-0.540, +0.254] | -0.840 [-1.947, +0.260] | -0.137 [-1.185, +0.931] | Descriptive interaction |
| fine_geometry_at_old_anchors | +0.039 [-0.202, +0.280] | +0.189 [-0.365, +0.781] | +0.820 [+0.202, +1.400] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| fine_anchor_density | +0.866 [+0.566, +1.178] | +4.753 [+4.049, +5.541] | +4.264 [+3.607, +4.922] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| partition_new_geometry_old_anchors | +0.065 [-0.176, +0.293] | -1.029 [-1.868, -0.176] | -7.012 [-8.268, -5.736] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| anchor_density_partition_interaction | -0.111 [-0.488, +0.280] | +0.182 [-0.684, +1.100] | +0.169 [-0.775, +1.126] | Descriptive interaction |

[Full cohorts and unavailable comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-support-v1/4000000-fixed1000000-contrasts.json); status **complete**. A failed guard applies to this tested recipe and population, not the entire technique family.

Linked profiles retain absolute uncertainty, all six budgets, query tails, coverage, inverse budgets, source excess, per-window density/collisions and fixed boundary cohorts. Fine64-owner means are descriptive because subgroup counts are small.

### Population competition

| Insertion / change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| fixed / fixed1m_target_competition | -3.047 [-3.399, -2.708] | -11.452 [-12.331, -10.618] | -8.353 [-9.076, -7.650] |
| fixed / changed_source_targets | +0.820 [+0.566, +1.094] | +3.561 [+2.930, +4.180] | +4.232 [+3.503, +4.955] |
| fixed / total_population_change | -2.227 [-2.624, -1.842] | -7.891 [-8.789, -7.025] | -4.121 [-5.098, -3.190] |
| dense / fixed1m_target_competition | -4.792 [-5.247, -4.362] | -10.970 [-11.725, -10.215] | -6.413 [-7.070, -5.781] |
| dense / changed_source_targets | +1.315 [+0.990, +1.647] | +4.772 [+4.017, +5.521] | +4.544 [+3.743, +5.365] |
| dense / total_population_change | -3.477 [-3.971, -2.995] | -6.198 [-7.129, -5.273] | -1.868 [-2.767, -0.905] |

[Fixed-target monotonicity and complete density contrasts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-support-v1/density-contrasts.json).

### Seams and version movement

| Quantity | Mean overview RMS [95% CI] |
|---|---|
| fixed_root_child | 0.11676 [0.11128, 0.12279] |
| fixed_sibling_disagreement | 0.28950 [0.27866, 0.30040] |
| fixed_version_movement | 0.05049 [0.04663, 0.05447] |
| fixed_root_child_change | 0.00310 [0.00032, 0.00609] |
| fixed_sibling_disagreement_change | -0.00741 [-0.01153, -0.00313] |
| dense_root_child | 0.11891 [0.11350, 0.12495] |
| dense_sibling_disagreement | 0.28959 [0.27900, 0.30020] |
| dense_version_movement | 0.05859 [0.05441, 0.06273] |
| dense_root_child_change | 0.00525 [0.00206, 0.00873] |
| dense_sibling_disagreement_change | -0.00732 [-0.01241, -0.00228] |
| anchor_density_movement | 0.01954 [0.01719, 0.02217] |

[Movement tails and exact retained old64 snapshot](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-support-v1/movement.json). Old/new alignments use the common original65k training rows. These are the same64-chart sibling pairs;16-window sibling pairs differ. Sampled displacement does not prove continuous seams, and version movement differs from unchanged coordinates during arrival.

### Complete new-point cost

Fresh-worker first dense point: 46.444s.

| Map | Arrivals | Whole request median, ms | Local search/routing median, ms |
|---|---|---|---|
| small64 | 1 | 56.554 | 2.622 |
| large64_fixed | 1 | 58.576 | 2.838 |
| large64_dense | 1 | 60.108 | 6.207 |
| small64 | 1024 | 142.846 | 61.847 |
| large64_fixed | 1024 | 142.100 | 61.741 |
| large64_dense | 1024 | 302.788 | 222.272 |

[All ordered timings, stage components and state sizes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-support-v1/performance.json). Whole requests include source/PCA, overview lookup, routing and local insertion. Three alternating observations are not latency-tail or causal guarantees. Encoder, static coordinate index, rendering and network are excluded.

## MONET

### One million

| Atlas / anchors | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [small16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-four-million-reference-cache-v2/1000000-d3_attraction.json) | 10.814 | 51.465 | 69.512 | 38.867 | 75.124 |
| [small64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/1000000-d3_attraction.json) | 10.169 | 46.868 | 60.625 | 40.625 | 64.382 |
| [large16_fixed](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_fixed.json) | 10.781 | 51.842 | 68.314 | 39.453 | 75.124 |
| [large16_dense](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_dense.json) | 14.766 | 57.435 | 71.315 | 27.051 | 75.124 |
| [large64_fixed](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-support-v1/1000000-fixed.json) | 10.651 | 47.507 | 60.892 | 40.332 | 64.382 |
| [large64_dense](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-support-v1/1000000-dense.json) | 14.668 | 52.689 | 62.585 | 27.637 | 64.382 |

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Registered guards |
|---|---|---|---|---|
| support_in_16 | +3.952 [+3.138, +4.779] | +5.970 [+4.928, +7.097] | +1.803 [+1.061, +2.539] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| support_in_64 | +4.499 [+3.646, +5.352] | +5.820 [+4.830, +6.862] | +1.960 [+1.413, +2.546] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| partition_at_65k | -0.645 [-1.348, +0.052] | -4.596 [-6.061, -3.170] | -8.887 [-10.176, -7.617] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_at_262k | -0.098 [-0.788, +0.625] | -4.746 [-5.879, -3.633] | -8.730 [-9.922, -7.539] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| support_partition_interaction | +0.547 [-0.404, +1.452] | -0.150 [-1.472, +1.068] | +0.156 [-0.710, +1.016] | Descriptive interaction |
| fine_geometry_at_old_anchors | +0.482 [-0.059, +1.009] | +0.638 [-0.098, +1.309] | +0.267 [-0.228, +0.801] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| fine_anchor_density | +4.017 [+3.216, +4.863] | +5.182 [+4.238, +6.074] | +1.693 [+1.263, +2.148] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| partition_new_geometry_old_anchors | -0.130 [-0.827, +0.534] | -4.336 [-5.749, -2.949] | -7.422 [-8.757, -6.094] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| anchor_density_partition_interaction | +0.033 [-0.840, +0.866] | -0.410 [-1.589, +0.749] | -1.309 [-2.097, -0.566] | Descriptive interaction |

[Full cohorts and unavailable comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-support-v1/1000000-contrasts.json); status **complete**. A failed guard applies to this tested recipe and population, not the entire technique family.

### Four million

| Atlas / anchors | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [small16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-four-million-reference-cache-v2/4000000-d3_attraction.json) | 5.658 | 34.844 | 63.730 | 57.227 | 77.461 |
| [small64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/4000000-d3_attraction.json) | 5.221 | 32.051 | 56.654 | 59.180 | 66.973 |
| [large16_fixed](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/4000000-d3_fixed.json) | 5.521 | 35.156 | 63.639 | 57.227 | 77.461 |
| [large16_dense](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/4000000-d3_dense.json) | 8.014 | 43.145 | 67.988 | 45.996 | 77.461 |
| [large64_fixed](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-support-v1/4000000-fixed.json) | 5.306 | 32.917 | 57.109 | 59.961 | 66.973 |
| [large64_dense](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-support-v1/4000000-dense.json) | 7.949 | 41.549 | 60.833 | 43.945 | 66.973 |

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Registered guards |
|---|---|---|---|---|
| support_in_16 | +2.357 [+1.712, +3.001] | +8.301 [+6.927, +9.655] | +4.258 [+3.242, +5.267] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| support_in_64 | +2.728 [+2.103, +3.353] | +9.499 [+8.184, +10.820] | +4.180 [+3.294, +5.091] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| partition_at_65k | -0.436 [-0.938, +0.098] | -2.793 [-4.180, -1.374] | -7.077 [-8.568, -5.612] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_at_262k | -0.065 [-0.664, +0.528] | -1.595 [-2.767, -0.410] | -7.155 [-8.379, -5.937] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| support_partition_interaction | +0.371 [-0.384, +1.120] | +1.198 [-0.247, +2.611] | -0.078 [-1.270, +1.048] | Descriptive interaction |
| fine_geometry_at_old_anchors | +0.085 [-0.326, +0.462] | +0.866 [+0.026, +1.719] | +0.456 [-0.228, +1.126] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| fine_anchor_density | +2.643 [+2.018, +3.275] | +8.633 [+7.441, +9.831] | +3.724 [+2.943, +4.531] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| partition_new_geometry_old_anchors | -0.215 [-0.690, +0.267] | -2.240 [-3.535, -0.970] | -6.530 [-7.910, -5.117] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| anchor_density_partition_interaction | +0.150 [-0.605, +0.885] | +0.645 [-0.645, +1.901] | -0.625 [-1.686, +0.397] | Descriptive interaction |

[Full cohorts and unavailable comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-support-v1/4000000-contrasts.json); status **complete**. A failed guard applies to this tested recipe and population, not the entire technique family.

### Four million, fixed-old1M targets

| Atlas / anchors | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [small16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-four-million-reference-cache-v2/4000000-fixed1000000-d3_attraction.json) | 3.568 | 28.405 | 60.176 | 65.430 | 75.124 |
| [small64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-atlas-v1/4000000-fixed1000000-d3_attraction.json) | 3.105 | 26.458 | 53.281 | 67.871 | 64.382 |
| [large16_fixed](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/4000000-fixed1000000-d3_fixed.json) | 3.555 | 28.828 | 59.980 | 64.160 | 75.124 |
| [large16_dense](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/4000000-fixed1000000-d3_dense.json) | 4.837 | 36.126 | 64.492 | 55.371 | 75.124 |
| [large64_fixed](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-support-v1/4000000-fixed1000000-fixed.json) | 3.164 | 27.480 | 53.809 | 68.359 | 64.382 |
| [large64_dense](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-support-v1/4000000-fixed1000000-dense.json) | 4.694 | 35.007 | 57.682 | 56.445 | 64.382 |

| Controlled change | B15, pp [95% CI] | B250 | B2000 | Registered guards |
|---|---|---|---|---|
| support_in_16 | +1.270 [+0.801, +1.732] | +7.721 [+6.530, +8.991] | +4.316 [+3.346, +5.313] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| support_in_64 | +1.589 [+1.159, +2.044] | +8.548 [+7.324, +9.799] | +4.401 [+3.581, +5.254] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| partition_at_65k | -0.462 [-0.853, -0.065] | -1.947 [-3.184, -0.683] | -6.895 [-8.288, -5.475] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| partition_at_262k | -0.143 [-0.573, +0.280] | -1.120 [-2.162, -0.072] | -6.810 [-7.988, -5.599] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| support_partition_interaction | +0.319 [-0.254, +0.911] | +0.827 [-0.495, +2.174] | +0.085 [-1.094, +1.231] | Descriptive interaction |
| fine_geometry_at_old_anchors | +0.059 [-0.228, +0.371] | +1.022 [+0.273, +1.778] | +0.527 [-0.085, +1.133] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| fine_anchor_density | +1.530 [+1.113, +1.979] | +7.526 [+6.426, +8.620] | +3.874 [+3.151, +4.629] | B2000_guard: passed, useful_B15: passed, zero_B15_guard: passed |
| partition_new_geometry_old_anchors | -0.391 [-0.742, -0.039] | -1.348 [-2.467, -0.234] | -6.172 [-7.533, -4.752] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| anchor_density_partition_interaction | +0.247 [-0.286, +0.801] | +0.228 [-0.990, +1.393] | -0.638 [-1.699, +0.423] | Descriptive interaction |

[Full cohorts and unavailable comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-support-v1/4000000-fixed1000000-contrasts.json); status **complete**. A failed guard applies to this tested recipe and population, not the entire technique family.

Linked profiles retain absolute uncertainty, all six budgets, query tails, coverage, inverse budgets, source excess, per-window density/collisions and fixed boundary cohorts. Fine64-owner means are descriptive because subgroup counts are small.

### Population competition

| Insertion / change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| fixed / fixed1m_target_competition | -7.487 [-8.066, -6.901] | -20.026 [-21.211, -18.737] | -7.083 [-7.871, -6.361] |
| fixed / changed_source_targets | +2.142 [+1.719, +2.572] | +5.436 [+4.616, +6.309] | +3.301 [+2.598, +4.056] |
| fixed / total_population_change | -5.345 [-5.957, -4.740] | -14.590 [-15.781, -13.307] | -3.783 [-4.681, -2.851] |
| dense / fixed1m_target_competition | -9.974 [-10.671, -9.258] | -17.682 [-18.835, -16.543] | -4.902 [-5.573, -4.264] |
| dense / changed_source_targets | +3.255 [+2.721, +3.789] | +6.543 [+5.709, +7.435] | +3.151 [+2.461, +3.880] |
| dense / total_population_change | -6.719 [-7.487, -5.976] | -11.139 [-12.376, -9.915] | -1.751 [-2.669, -0.833] |

[Fixed-target monotonicity and complete density contrasts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-support-v1/density-contrasts.json).

### Seams and version movement

| Quantity | Mean overview RMS [95% CI] |
|---|---|
| fixed_root_child | 0.13582 [0.13045, 0.14137] |
| fixed_sibling_disagreement | 0.32569 [0.31592, 0.33538] |
| fixed_version_movement | 0.05625 [0.05380, 0.05865] |
| fixed_root_child_change | -0.00080 [-0.00324, 0.00146] |
| fixed_sibling_disagreement_change | 0.00072 [-0.00232, 0.00360] |
| dense_root_child | 0.13785 [0.13244, 0.14334] |
| dense_sibling_disagreement | 0.32802 [0.31781, 0.33777] |
| dense_version_movement | 0.06246 [0.05987, 0.06507] |
| dense_root_child_change | 0.00123 [-0.00134, 0.00360] |
| dense_sibling_disagreement_change | 0.00305 [-0.00019, 0.00651] |
| anchor_density_movement | 0.01536 [0.01352, 0.01732] |

[Movement tails and exact retained old64 snapshot](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-support-v1/movement.json). Old/new alignments use the common original65k training rows. These are the same64-chart sibling pairs;16-window sibling pairs differ. Sampled displacement does not prove continuous seams, and version movement differs from unchanged coordinates during arrival.

### Complete new-point cost

Fresh-worker first dense point: 73.606s.

| Map | Arrivals | Whole request median, ms | Local search/routing median, ms |
|---|---|---|---|
| small64 | 1 | 148.908 | 2.741 |
| large64_fixed | 1 | 149.030 | 2.746 |
| large64_dense | 1 | 153.659 | 6.619 |
| small64 | 1024 | 297.568 | 64.352 |
| large64_fixed | 1024 | 250.544 | 64.279 |
| large64_dense | 1024 | 402.937 | 220.265 |

[All ordered timings, stage components and state sizes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-support-v1/performance.json). Whole requests include source/PCA, overview lookup, routing and local insertion. Three alternating observations are not latency-tail or causal guarantees. Encoder, static coordinate index, rendering and network are excluded.

Validity, mechanism, utility and promotion remain separate. No confirmation or promotion is assessed; missing or cost-limited comparisons remain unresolved.
