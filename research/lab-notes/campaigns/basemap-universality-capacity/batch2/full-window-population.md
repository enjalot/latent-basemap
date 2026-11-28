# Fixed charts at the full unseen populations

[Design](full-window-population-proposal.md) · [Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-full-window-population-v1.json) · [Window synthesis](window-synthesis.md) · [Accounting](resource-accounting.md)

H22 freezes the dense H20 2D/3D maps and original 16-window overview. It extends the same clean unseen populations to 6,275,644 OpenAlex and 69,722,800 MONET points. Every overlapping four-million reference coordinate, overview coordinate and owner must remain exactly unchanged. No map is refitted when points arrive.

Both new four-million profiles and full-population profiles use the inherited CPU-float64 source targets. The earlier GPU-float32 target comparison is an explicitly separate arithmetic bridge. Fixed-old-four-million targets at full competition isolate crowding from replacement of the source-neighbor set. Exactly the same 1,024 exposed density families are used.

Full new bounds: 66.978 CPU-core hours, 6.733 GPU-stage hours and 0.065 GiB. Full coordinates remain in ordinary bounded worker RAM. The entire integrated projection/evaluation GPU lease is charged, including dependent CPU scoring; occupancy is not GPU utilization. Completed profiles persist; an interrupted RAM projection has no automatic replay.

![Frozen charts at four million and the full clean populations](figures/full-window-population.svg)

Filled points use current source neighbors; hollow points retain the old four-million targets. Each dataset has its own population span. Lines connect measured endpoints and do not estimate an intervening scaling law.

## OpenAlex

Full-projection cost gate: **admitted**, 2150.5s forecast against 2348.2s remaining. [Timing-only forecast](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-population-v1/projection-cost.json).

Full-population scientific status: **complete**. [Attempt and component outcomes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-population-v1/full-attempt.json).

All 6,275,644 reference coordinates passed finite/source/family checks; all four million overlapping root/local coordinates and owners match exactly. Source loading 64.2s; root/routing/two-dimension kernel 286.7s. [Hashes and invariance evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-population-v1/projection.json). Coordinates were held in RAM, not retained as a full export.

| References / targets | Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|---|
| [4M / current](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-population-v1/4000000-d2-current.json) | 2D | 1.953 | 18.236 | 41.784 | 80.566 | 68.685 |
| [4M / current](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-population-v1/4000000-d3-current.json) | 3D | 3.574 | 22.988 | 45.312 | 67.285 | 68.685 |
| [Full / current](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-population-v1/6275644-d2-current.json) | 2D | 1.484 | 14.746 | 37.962 | 84.180 | 68.906 |
| [Full / current](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-population-v1/6275644-d3-current.json) | 3D | 2.878 | 19.538 | 42.083 | 73.047 | 68.906 |
| [Full / fixed 4M](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-population-v1/6275644-d2-fixed4000000.json) | 2D | 1.257 | 13.646 | 36.693 | 85.840 | 68.685 |
| [Full / fixed 4M](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-population-v1/6275644-d3-fixed4000000.json) | 3D | 2.409 | 18.385 | 40.651 | 74.805 | 68.685 |

Full linked profiles include absolute intervals, six budgets, tails, inverse budgets, source excess, candidate counts, per-window density/collisions and original boundary cohorts. Fixed-target results are competition diagnostics, not current full-population nearest-neighbor recovery.

| Controlled change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| d2_source_arithmetic_bridge | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| d2_fixed4m_target_competition | -0.697 [-0.866, -0.534] | -4.590 [-5.013, -4.186] | -5.091 [-5.547, -4.603] |
| d2_changed_source_targets | +0.228 [+0.078, +0.391] | +1.100 [+0.696, +1.484] | +1.270 [+0.736, +1.823] |
| d2_total_population_change | -0.469 [-0.677, -0.267] | -3.490 [-4.024, -2.943] | -3.822 [-4.505, -3.099] |
| d3_source_arithmetic_bridge | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| d3_fixed4m_target_competition | -1.165 [-1.361, -0.970] | -4.603 [-5.013, -4.193] | -4.661 [-5.085, -4.225] |
| d3_changed_source_targets | +0.469 [+0.267, +0.677] | +1.152 [+0.723, +1.621] | +1.432 [+0.879, +2.005] |
| d3_total_population_change | -0.697 [-0.957, -0.436] | -3.451 [-4.004, -2.871] | -3.229 [-3.861, -2.539] |
| dimension_small | +1.621 [+1.276, +1.986] | +4.753 [+3.939, +5.554] | +3.529 [+2.702, +4.323] |
| dimension_current | +1.393 [+1.087, +1.712] | +4.792 [+4.049, +5.579] | +4.121 [+3.236, +4.941] |
| dimension_fixed | +1.152 [+0.859, +1.426] | +4.740 [+4.004, +5.450] | +3.958 [+3.099, +4.779] |
| dimension_density_interaction | -0.228 [-0.527, +0.059] | +0.039 [-0.528, +0.625] | +0.592 [-0.020, +1.172] |

[All conditional cohorts, dimension guards and unavailable comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-population-v1/contrasts.json); scientific status **complete**. Dimension utility guards remain the inherited ones; density and arithmetic sensitivity are descriptive.

## MONET

Full-projection cost gate: **admitted**, 15488.8s forecast against 21560.4s remaining. [Timing-only forecast](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-population-v1/projection-cost.json).

Full-population scientific status: **complete**. [Attempt and component outcomes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-population-v1/full-attempt.json).

All 69,722,800 reference coordinates passed finite/source/family checks; all four million overlapping root/local coordinates and owners match exactly. Source loading 1130.6s; root/routing/two-dimension kernel 3036.6s. [Hashes and invariance evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-population-v1/projection.json). Coordinates were held in RAM, not retained as a full export.

| References / targets | Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|---|
| [4M / current](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-population-v1/4000000-d2-current.json) | 2D | 6.250 | 39.805 | 65.710 | 54.492 | 77.461 |
| [4M / current](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-population-v1/4000000-d3-current.json) | 3D | 8.014 | 43.145 | 67.988 | 45.996 | 77.461 |
| [Full / current](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-population-v1/69722800-d2-current.json) | 2D | 1.211 | 10.599 | 36.673 | 87.695 | 80.469 |
| [Full / current](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-population-v1/69722800-d3-current.json) | 3D | 2.240 | 13.965 | 39.922 | 78.027 | 80.469 |
| [Full / fixed 4M](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-population-v1/69722800-d2-fixed4000000.json) | 2D | 0.495 | 5.859 | 27.142 | 92.969 | 77.461 |
| [Full / fixed 4M](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-population-v1/69722800-d3-fixed4000000.json) | 3D | 0.742 | 7.780 | 29.980 | 89.941 | 77.461 |

Full linked profiles include absolute intervals, six budgets, tails, inverse budgets, source excess, candidate counts, per-window density/collisions and original boundary cohorts. Fixed-target results are competition diagnostics, not current full-population nearest-neighbor recovery.

| Controlled change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| d2_source_arithmetic_bridge | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| d2_fixed4m_target_competition | -5.755 [-6.315, -5.247] | -33.945 [-35.599, -32.272] | -38.568 [-40.332, -36.810] |
| d2_changed_source_targets | +0.716 [+0.482, +0.964] | +4.740 [+4.043, +5.436] | +9.531 [+8.509, +10.599] |
| d2_total_population_change | -5.039 [-5.553, -4.525] | -29.206 [-30.840, -27.663] | -29.036 [-30.886, -27.167] |
| d3_source_arithmetic_bridge | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| d3_fixed4m_target_competition | -7.272 [-7.910, -6.647] | -35.365 [-36.895, -33.750] | -38.008 [-39.675, -36.315] |
| d3_changed_source_targets | +1.497 [+1.185, +1.803] | +6.185 [+5.365, +6.979] | +9.941 [+8.887, +11.022] |
| d3_total_population_change | -5.775 [-6.400, -5.169] | -29.180 [-30.742, -27.676] | -28.066 [-29.909, -26.178] |
| dimension_small | +1.764 [+1.243, +2.285] | +3.340 [+2.376, +4.251] | +2.279 [+1.426, +3.112] |
| dimension_current | +1.029 [+0.729, +1.309] | +3.366 [+2.597, +4.121] | +3.249 [+2.207, +4.349] |
| dimension_fixed | +0.247 [+0.098, +0.404] | +1.921 [+1.380, +2.454] | +2.839 [+1.979, +3.691] |
| dimension_density_interaction | -0.736 [-1.296, -0.182] | +0.026 [-0.983, +1.075] | +0.970 [-0.195, +2.175] |

[All conditional cohorts, dimension guards and unavailable comparisons](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-population-v1/contrasts.json); scientific status **complete**. Dimension utility guards remain the inherited ones; density and arithmetic sensitivity are descriptive.

Validity, mechanism, utility and promotion remain distinct. These results concern fixed local charts with full-denominator coverage; they are not a single global metric, query-specific layout, static-index benchmark or production promotion.
