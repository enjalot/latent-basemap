# Fixed finer charts at the full unseen populations

[Design](finer-full-population-plan.md) · [Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-finer-full-population-v1.json) · [Window synthesis](window-synthesis.md) · [Accounting](resource-accounting.md)

H27 freezes the dense H24 native 3D maps in 64 windows and compares them with completed H22 maps in 16 windows. It extends the same clean unseen populations to 6,275,644 OpenAlex and 69,722,800 MONET points. Every overlapping four-million reference coordinate, overview coordinate and owner must remain exactly unchanged. No map is refitted when points arrive.

Both new four-million profiles and full-population profiles use the inherited CPU-float64 source targets. The earlier GPU-float32 target comparison is an explicitly separate arithmetic bridge. Fixed-old-four-million targets at full competition isolate crowding from replacement of the source-neighbor set. Exactly the same 1,024 exposed density families are used.

Full new bounds: 45.944 CPU-core hours, 4.733 GPU-stage hours and 0.057 GiB. Full coordinates remain in ordinary bounded worker RAM. The entire integrated projection/evaluation GPU lease is charged, including dependent CPU scoring; occupancy is not GPU utilization. Completed profiles persist; an interrupted RAM projection has no automatic replay.

![Finer-window contrasts at four million and full populations retain fixed and proportional budgets](figures/finer-full-population.svg)

## OpenAlex

Full-projection cost gate: **admitted**, 1929.4s forecast against 2349.9s remaining. [Timing-only forecast](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-full-population-v1/projection-cost.json).

Full-population scientific status: **complete**. [Attempt and component outcomes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-full-population-v1/full-attempt.json).

All 6,275,644 reference coordinates passed finite/source/family checks; all four million overlapping root/local coordinates and owners match exactly. Source loading 65.4s; root/routing/native3D kernel 195.9s. [Hashes and invariance evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-full-population-v1/projection.json). Coordinates were held in RAM, not retained as a full export.

| References / targets | Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|---|
| [4M / current](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-population-v1/4000000-d3-current.json) | 3D / 16 windows | 3.574 | 22.988 | 45.312 | 67.285 | 68.685 |
| [4M / current](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-full-population-v1/4000000-d3-current.json) | 3D / 64 windows | 3.652 | 21.803 | 37.604 | 66.016 | 47.936 |
| [Full / current](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-population-v1/6275644-d3-current.json) | 3D / 16 windows | 2.878 | 19.538 | 42.083 | 73.047 | 68.906 |
| [Full / current](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-full-population-v1/6275644-d3-current.json) | 3D / 64 windows | 3.014 | 18.932 | 35.690 | 71.387 | 48.392 |
| [Full / fixed 4M](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-population-v1/6275644-d3-fixed4000000.json) | 3D / 16 windows | 2.409 | 18.385 | 40.651 | 74.805 | 68.685 |
| [Full / fixed 4M](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-full-population-v1/6275644-d3-fixed4000000.json) | 3D / 64 windows | 2.585 | 18.001 | 34.727 | 72.949 | 47.936 |

Full linked profiles include absolute intervals, six budgets, tails, inverse budgets, source excess, candidate counts, per-window density/collisions and original boundary cohorts. Fixed-target results are competition diagnostics, not current full-population nearest-neighbor recovery.

| Controlled change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| fine_fixed4m_target_competition | -1.068 [-1.257, -0.885] | -3.802 [-4.180, -3.424] | -2.878 [-3.242, -2.539] |
| fine_changed_source_targets | +0.430 [+0.221, +0.651] | +0.931 [+0.514, +1.361] | +0.964 [+0.449, +1.504] |
| fine_total_population_change | -0.638 [-0.892, -0.397] | -2.871 [-3.418, -2.331] | -1.914 [-2.461, -1.308] |
| coarse_fixed4m_target_competition | -1.165 [-1.361, -0.970] | -4.603 [-5.013, -4.193] | -4.661 [-5.085, -4.225] |
| coarse_changed_source_targets | +0.469 [+0.267, +0.677] | +1.152 [+0.723, +1.621] | +1.432 [+0.879, +2.005] |
| coarse_total_population_change | -0.697 [-0.957, -0.436] | -3.451 [-4.004, -2.871] | -3.229 [-3.861, -2.539] |
| source_arithmetic_bridge | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| partition_small | +0.078 [-0.339, +0.482] | -1.185 [-2.233, -0.052] | -7.708 [-9.036, -6.361] |
| partition_current | +0.137 [-0.235, +0.501] | -0.605 [-1.641, +0.469] | -6.393 [-7.676, -5.124] |
| partition_fixed | +0.176 [-0.143, +0.521] | -0.384 [-1.361, +0.638] | -5.924 [-7.142, -4.674] |
| partition_density_interaction | +0.059 [-0.280, +0.391] | +0.579 [-0.046, +1.230] | +1.315 [+0.618, +1.979] |

The same full-population partition contrast at proportional budgets and coverage:

| Measure | 64 minus16 windows, pp [95% CI] |
|---|---|
| Budget0.01% of full population | -2.728 [-3.880, -1.504] |
| Budget0.1% | -10.990 [-12.428, -9.628] |
| Budget1% | -16.491 [-17.865, -15.156] |
| Source-neighbor coverage | -20.514 [-21.927, -19.147] |
| Zero B15 | -1.660 [-4.688, +1.370] |
| Unreachable50% recovery | +27.441 [+24.805, +30.273] |
| Unreachable90% recovery | +20.996 [+18.457, +23.438] |

A smaller penalty at a fixed2,000-neighbor budget does not establish equivalent broad coverage. Proportional budgets, unreachable targets and query tails remain separate parts of the result.


[All conditional cohorts, partition guards and unavailable comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-full-population-v1/contrasts.json); scientific status **complete**. Partition utility guards remain the inherited ones; density and arithmetic sensitivity are descriptive.

## MONET

Full-projection cost gate: **admitted**, 10813.0s forecast against 14324.6s remaining. [Timing-only forecast](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-full-population-v1/projection-cost.json).

Full-population scientific status: **complete**. [Attempt and component outcomes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-full-population-v1/full-attempt.json).

All 69,722,800 reference coordinates passed finite/source/family checks; all four million overlapping root/local coordinates and owners match exactly. Source loading 1162.1s; root/routing/native3D kernel 2094.4s. [Hashes and invariance evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-full-population-v1/projection.json). Coordinates were held in RAM, not retained as a full export.

| References / targets | Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|---|
| [4M / current](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-population-v1/4000000-d3-current.json) | 3D / 16 windows | 8.014 | 43.145 | 67.988 | 45.996 | 77.461 |
| [4M / current](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-full-population-v1/4000000-d3-current.json) | 3D / 64 windows | 7.949 | 41.549 | 60.833 | 43.945 | 66.973 |
| [Full / current](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-population-v1/69722800-d3-current.json) | 3D / 16 windows | 2.240 | 13.965 | 39.922 | 78.027 | 80.469 |
| [Full / current](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-full-population-v1/69722800-d3-current.json) | 3D / 64 windows | 2.161 | 13.548 | 39.193 | 76.855 | 70.026 |
| [Full / fixed 4M](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-population-v1/69722800-d3-fixed4000000.json) | 3D / 16 windows | 0.742 | 7.780 | 29.980 | 89.941 | 77.461 |
| [Full / fixed 4M](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-full-population-v1/69722800-d3-fixed4000000.json) | 3D / 64 windows | 0.768 | 7.630 | 29.590 | 89.355 | 66.973 |

Full linked profiles include absolute intervals, six budgets, tails, inverse budgets, source excess, candidate counts, per-window density/collisions and original boundary cohorts. Fixed-target results are competition diagnostics, not current full-population nearest-neighbor recovery.

| Controlled change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| fine_fixed4m_target_competition | -7.181 [-7.748, -6.582] | -33.919 [-35.521, -32.252] | -31.243 [-32.865, -29.505] |
| fine_changed_source_targets | +1.393 [+1.139, +1.667] | +5.918 [+5.156, +6.680] | +9.603 [+8.555, +10.658] |
| fine_total_population_change | -5.788 [-6.361, -5.202] | -28.001 [-29.544, -26.374] | -21.641 [-23.418, -19.948] |
| coarse_fixed4m_target_competition | -7.272 [-7.910, -6.647] | -35.365 [-36.895, -33.750] | -38.008 [-39.675, -36.315] |
| coarse_changed_source_targets | +1.497 [+1.185, +1.803] | +6.185 [+5.365, +6.979] | +9.941 [+8.887, +11.022] |
| coarse_total_population_change | -5.775 [-6.400, -5.169] | -29.180 [-30.742, -27.676] | -28.066 [-29.909, -26.178] |
| source_arithmetic_bridge | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| partition_small | -0.065 [-0.664, +0.528] | -1.595 [-2.767, -0.410] | -7.155 [-8.379, -5.937] |
| partition_current | -0.078 [-0.384, +0.228] | -0.417 [-1.270, +0.423] | -0.729 [-1.986, +0.508] |
| partition_fixed | +0.026 [-0.156, +0.208] | -0.150 [-0.775, +0.456] | -0.391 [-1.472, +0.677] |
| partition_density_interaction | -0.013 [-0.645, +0.638] | +1.178 [-0.013, +2.383] | +6.426 [+5.149, +7.793] |

The same full-population partition contrast at proportional budgets and coverage:

| Measure | 64 minus16 windows, pp [95% CI] |
|---|---|
| Budget0.01% of full population | -2.988 [-4.251, -1.725] |
| Budget0.1% | -7.747 [-8.919, -6.484] |
| Budget1% | -8.887 [-9.987, -7.799] |
| Source-neighbor coverage | -10.443 [-11.595, -9.368] |
| Zero B15 | -1.172 [-4.102, +1.855] |
| Unreachable50% recovery | +12.695 [+10.742, +14.844] |
| Unreachable90% recovery | +12.695 [+10.742, +14.844] |

A smaller penalty at a fixed2,000-neighbor budget does not establish equivalent broad coverage. Proportional budgets, unreachable targets and query tails remain separate parts of the result.


[All conditional cohorts, partition guards and unavailable comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-full-population-v1/contrasts.json); scientific status **complete**. Partition utility guards remain the inherited ones; density and arithmetic sensitivity are descriptive.

Validity, mechanism, utility and promotion remain distinct. These results concern fixed local charts with full-denominator coverage. Partition effects combine exclusions, anchor restriction and fitted geometry. Full-coordinate export, static-index performance and production serving are separate questions.
