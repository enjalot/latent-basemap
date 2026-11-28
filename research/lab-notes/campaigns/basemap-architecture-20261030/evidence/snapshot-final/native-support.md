# Does more support extend a persistent native map?

[Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/native-support-scale-v1.json) · [3D detail evidence](native3d-detail.md) · [Insertion performance](insertion-performance.md) · [Resources](resource-accounting.md)

This study separates fitted geometry from insertion-anchor density. It compares 65,536 and 262,144 training points in both OpenAlex and MONET, in 2D and 3D. Every fitted map stays frozen as unseen points arrive. Placement uses only the fixed training support; it never refits a neighborhood around a query or uses other evaluation arrivals as anchors.

| Variant | Fitted geometry | Insertion anchors |
|---|---|---|
| small | Existing 65,536-point native layout | Original 65,536 |
| large_fixed_anchors | New 262,144-point layout | Original 65,536 only |
| large_all_anchors | Same new 262,144-point layout | All 262,144 |

The first contrast changes fitted support while holding the insertion index fixed. The second changes the index while holding geometry fixed. Output dimension is paired within each variant. The native 200-epoch recipe remains the same; support size changes graph targets, negative populations and total work. Equal epochs are not equal FLOPs, and this is not a pure parameter-capacity experiment.

Development queries and clean reference prefixes were frozen before execution. Current targets at one million and four million references remain separate from the original one-million targets under four-million competition. The common fitted-support panel uses 512 training queries against the original 65,536 training references; it is not an unseen-generalization estimate. Confirmation and sealed reserves remain closed.

Admitted larger-follow-up bounds: 52.078 CPU-core hours, 3.689 GPU-stage hours and 0.75 GiB retained storage. The complete enrolled campaign forecast at admission was 149.648/232 CPU-core hours after closeout reserve and 13.659/24 GPU-stage hours. These are ceilings. Calibration cost gates can leave a comparison unresolved.

At one million clean unseen references, both datasets distinguish a denser insertion index from a larger fitted layout. Keeping the original65,536 anchors while fitting262,144 points reduces broad-budget recovery; using all262,144 anchors in that same new layout improves recovery. This is evidence for an anchor-density benefit, not a general benefit from larger fitted geometry.

The common fitted-point control also loses broad-budget recovery when support grows. Thus an insertion-only explanation is insufficient. Changing neighborhood targets, the native objective and optimization work remain plausible causes. A matched locality-target or optimization-dose intervention would distinguish them; the present experiment changes support with a fixed200-epoch recipe. These findings are conditional on the two fixed fits and exposed development roles.

## openalex

| Artifact | State | Evidence |
|---|---|---|
| prepare | complete | [Artifact](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/prepare.json) |
| graphs | complete | [Artifact](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/graphs.json) |
| fit-d2 | complete | [Artifact](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/fit-d2.json) |
| fit-d3 | complete | [Artifact](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/fit-d3.json) |
| projection | complete | [Artifact](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/projection.json) |
| movement | complete | [Artifact](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/movement.json) |
| density-contrasts | complete | [Artifact](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/density-partial-contrasts.json) |
| Unresolved density models | d2_large_all_anchors | Resource-limited; no repeated escalation |

| Population / variant | B15 recovery | B250 | B2000 | Zero at B15 | Evidence |
|---|---|---|---|---|---|
| 1000000 / d2_small | 0.732% | 6.868% | 22.158% | 92.310% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/1000000-d2_small.json) |
| 1000000 / d2_large_fixed_anchors | 0.671% | 5.604% | 17.533% | 93.262% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/1000000-d2_large_fixed_anchors.json) |
| 1000000 / d2_large_all_anchors | 1.494% | 9.507% | 23.833% | 88.452% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/1000000-d2_large_all_anchors.json) |
| 1000000 / d3_small | 1.857% | 14.465% | 38.994% | 81.982% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/1000000-d3_small.json) |
| 1000000 / d3_large_fixed_anchors | 1.766% | 12.354% | 35.343% | 83.325% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/1000000-d3_large_fixed_anchors.json) |
| 1000000 / d3_large_all_anchors | 3.058% | 17.633% | 41.610% | 75.757% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/1000000-d3_large_all_anchors.json) |
| 4000000 / d2_small | 0.257% | 3.242% | 12.174% | 97.046% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-d2_small.json) |
| 4000000 / d2_large_fixed_anchors | 0.257% | 2.622% | 9.473% | 96.997% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-d2_large_fixed_anchors.json) |
| 4000000 / d2_large_all_anchors | 0.656% | 5.436% | 15.376% | 94.434% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-d2_large_all_anchors.json) |
| 4000000 / d3_small | 0.868% | 7.648% | 24.718% | 90.137% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-d3_small.json) |
| 4000000 / d3_large_fixed_anchors | 0.921% | 6.522% | 21.626% | 89.966% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-d3_large_fixed_anchors.json) |
| 4000000 / d3_large_all_anchors | 1.576% | 10.778% | 28.501% | 85.205% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-d3_large_all_anchors.json) |
| 4000000-fixed1000000 / d2_small | 0.203% | 2.565% | 10.552% | 97.363% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-fixed1000000-d2_small.json) |
| 4000000-fixed1000000 / d2_large_fixed_anchors | 0.202% | 2.189% | 8.382% | 97.485% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-fixed1000000-d2_large_fixed_anchors.json) |
| 4000000-fixed1000000 / d3_small | 0.588% | 5.843% | 21.081% | 92.798% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-fixed1000000-d3_small.json) |
| 4000000-fixed1000000 / d3_large_fixed_anchors | 0.568% | 5.036% | 18.075% | 93.164% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-fixed1000000-d3_large_fixed_anchors.json) |
| 4000000-fixed1000000 / d3_large_all_anchors | 0.967% | 8.291% | 24.359% | 89.258% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-fixed1000000-d3_large_all_anchors.json) |
| fitted_common65536 / d2_small | 8.841% | 45.156% | 74.232% | 46.289% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/fitted_common65536-d2_small.json) |
| fitted_common65536 / d2_large_all_anchors | 9.375% | 42.812% | 67.617% | 39.062% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/fitted_common65536-d2_large_all_anchors.json) |
| fitted_common65536 / d3_small | 14.857% | 53.646% | 79.492% | 24.609% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/fitted_common65536-d3_small.json) |
| fitted_common65536 / d3_large_all_anchors | 13.945% | 49.974% | 74.844% | 25.195% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/fitted_common65536-d3_large_all_anchors.json) |

| Population / contrast | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |
|---|---|---|---|---|---|
| 1000000 / dimension_small | +1.125 [+0.993, +1.253] | +7.596 [+7.142, +8.009] | +16.836 [+16.170, +17.477] | -10.327 [-11.475, -9.155] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/1000000-contrasts.json) |
| 1000000 / dimension_large_fixed_anchors | +1.095 [+0.952, +1.242] | +6.750 [+6.286, +7.225] | +17.811 [+17.072, +18.548] | -9.937 [-11.133, -8.789] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/1000000-contrasts.json) |
| 1000000 / dimension_large_all_anchors | +1.564 [+1.387, +1.750] | +8.127 [+7.575, +8.643] | +17.777 [+16.984, +18.547] | -12.695 [-13.965, -11.450] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/1000000-contrasts.json) |
| 1000000 / fitted_support_fixed_index_2d | -0.062 [-0.163, +0.041] | -1.265 [-1.618, -0.882] | -4.626 [-5.290, -3.963] | +0.952 [+0.073, +1.880] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/1000000-contrasts.json) |
| 1000000 / anchor_density_fixed_geometry_2d | +0.824 [+0.659, +0.986] | +3.903 [+3.454, +4.326] | +6.300 [+5.760, +6.860] | -4.810 [-5.811, -3.711] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/1000000-contrasts.json) |
| 1000000 / fitted_support_fixed_index_3d | -0.091 [-0.244, +0.059] | -2.111 [-2.536, -1.681] | -3.651 [-4.310, -3.034] | +1.343 [+0.024, +2.686] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/1000000-contrasts.json) |
| 1000000 / anchor_density_fixed_geometry_3d | +1.292 [+1.099, +1.494] | +5.280 [+4.762, +5.801] | +6.266 [+5.690, +6.851] | -7.568 [-8.912, -6.225] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/1000000-contrasts.json) |
| 4000000 / dimension_small | +0.610 [+0.526, +0.693] | +4.406 [+4.111, +4.701] | +12.544 [+11.989, +13.112] | -6.909 [-7.812, -6.006] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-contrasts.json) |
| 4000000 / dimension_large_fixed_anchors | +0.664 [+0.571, +0.759] | +3.900 [+3.586, +4.225] | +12.153 [+11.496, +12.785] | -7.031 [-7.983, -6.127] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-contrasts.json) |
| 4000000 / dimension_large_all_anchors | +0.920 [+0.789, +1.055] | +5.342 [+4.932, +5.770] | +13.125 [+12.433, +13.820] | -9.229 [-10.303, -8.154] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-contrasts.json) |
| 4000000 / fitted_support_fixed_index_2d | -0.000 [-0.059, +0.057] | -0.620 [-0.855, -0.386] | -2.702 [-3.203, -2.217] | -0.049 [-0.708, +0.610] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-contrasts.json) |
| 4000000 / anchor_density_fixed_geometry_2d | +0.399 [+0.298, +0.506] | +2.814 [+2.463, +3.164] | +5.903 [+5.371, +6.432] | -2.563 [-3.320, -1.831] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-contrasts.json) |
| 4000000 / fitted_support_fixed_index_3d | +0.054 [-0.042, +0.150] | -1.126 [-1.437, -0.812] | -3.092 [-3.635, -2.510] | -0.171 [-1.196, +0.879] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-contrasts.json) |
| 4000000 / anchor_density_fixed_geometry_3d | +0.654 [+0.516, +0.798] | +4.256 [+3.812, +4.688] | +6.875 [+6.261, +7.485] | -4.761 [-5.908, -3.589] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-contrasts.json) |
| 4000000-fixed1000000 / dimension_large_all_anchors | Unresolved: resource-limited input | — | — | — | [Missing profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-fixed1000000-partial-contrasts.json) |
| 4000000-fixed1000000 / anchor_density_fixed_geometry_2d | Unresolved: resource-limited input | — | — | — | [Missing profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-fixed1000000-partial-contrasts.json) |
| 4000000-fixed1000000 / dimension_small | +0.384 [+0.319, +0.452] | +3.278 [+3.008, +3.532] | +10.529 [+10.005, +11.025] | -4.565 [-5.371, -3.735] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-fixed1000000-partial-contrasts.json) |
| 4000000-fixed1000000 / dimension_large_fixed_anchors | +0.366 [+0.295, +0.438] | +2.847 [+2.562, +3.122] | +9.692 [+9.123, +10.251] | -4.321 [-5.128, -3.491] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-fixed1000000-partial-contrasts.json) |
| 4000000-fixed1000000 / fitted_support_fixed_index_2d | -0.002 [-0.055, +0.052] | -0.376 [-0.583, -0.166] | -2.170 [-2.619, -1.715] | +0.122 [-0.488, +0.757] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-fixed1000000-partial-contrasts.json) |
| 4000000-fixed1000000 / fitted_support_fixed_index_3d | -0.020 [-0.101, +0.055] | -0.807 [-1.077, -0.540] | -3.006 [-3.516, -2.531] | +0.366 [-0.537, +1.318] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-fixed1000000-partial-contrasts.json) |
| 4000000-fixed1000000 / anchor_density_fixed_geometry_3d | +0.399 [+0.295, +0.500] | +3.255 [+2.891, +3.648] | +6.284 [+5.734, +6.852] | -3.906 [-4.932, -2.856] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/4000000-fixed1000000-partial-contrasts.json) |
| fitted_common65536 / dimension_small | +6.016 [+5.091, +6.901] | +8.490 [+7.083, +9.870] | +5.260 [+3.854, +6.680] | -21.680 [-26.562, -16.797] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/fitted_common65536-contrasts.json) |
| fitted_common65536 / dimension_large | +4.570 [+3.606, +5.469] | +7.161 [+5.677, +8.698] | +7.227 [+5.482, +8.972] | -13.867 [-18.164, -9.180] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/fitted_common65536-contrasts.json) |
| fitted_common65536 / fitted_support_2d | +0.534 [-0.391, +1.485] | -2.344 [-4.036, -0.612] | -6.615 [-8.490, -4.804] | -7.227 [-12.305, -2.148] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/fitted_common65536-contrasts.json) |
| fitted_common65536 / fitted_support_3d | -0.911 [-1.875, +0.026] | -3.672 [-5.118, -2.291] | -4.648 [-6.081, -3.320] | +0.586 [-3.711, +5.078] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/fitted_common65536-contrasts.json) |

| Dimension | Median geometry change / old RMS | Geometry and index change / old RMS | Index-only change / new RMS |
|---|---|---|---|
| 2D | 0.5995 | 0.6044 | 0.0942 |
| 3D | 0.5992 | 0.6021 | 0.0714 |

[Displacement tails, training alignment and query-family intervals](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/support-scale-v1/movement.json). A new training-support version may move existing points. Independent arrivals into one frozen version must not move them. These are distinct properties.

## monet

| Artifact | State | Evidence |
|---|---|---|
| prepare | complete | [Artifact](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/prepare.json) |
| graphs | complete | [Artifact](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/graphs.json) |
| fit-d2 | complete | [Artifact](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/fit-d2.json) |
| fit-d3 | complete | [Artifact](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/fit-d3.json) |
| projection | complete | [Artifact](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/projection.json) |
| movement | complete | [Artifact](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/movement.json) |
| density-contrasts | complete | [Artifact](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/density-contrasts.json) |

| Population / variant | B15 recovery | B250 | B2000 | Zero at B15 | Evidence |
|---|---|---|---|---|---|
| 1000000 / d2_small | 6.310% | 32.956% | 52.669% | 61.841% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/1000000-d2_small.json) |
| 1000000 / d2_large_fixed_anchors | 5.059% | 26.968% | 46.820% | 67.334% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/1000000-d2_large_fixed_anchors.json) |
| 1000000 / d2_large_all_anchors | 8.291% | 36.870% | 54.818% | 58.667% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/1000000-d2_large_all_anchors.json) |
| 1000000 / d3_small | 9.246% | 42.909% | 66.802% | 47.485% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/1000000-d3_small.json) |
| 1000000 / d3_large_fixed_anchors | 8.660% | 40.485% | 64.507% | 48.608% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/1000000-d3_large_fixed_anchors.json) |
| 1000000 / d3_large_all_anchors | 11.851% | 48.120% | 69.229% | 42.847% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/1000000-d3_large_all_anchors.json) |
| 4000000 / d2_small | 3.193% | 20.620% | 42.728% | 74.414% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-d2_small.json) |
| 4000000 / d2_large_fixed_anchors | 2.461% | 16.794% | 36.289% | 79.858% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-d2_large_fixed_anchors.json) |
| 4000000 / d2_large_all_anchors | 4.064% | 25.601% | 45.573% | 71.021% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-d2_large_all_anchors.json) |
| 4000000 / d3_small | 5.239% | 28.382% | 55.649% | 61.133% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-d3_small.json) |
| 4000000 / d3_large_fixed_anchors | 4.823% | 26.159% | 53.258% | 62.988% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-d3_large_fixed_anchors.json) |
| 4000000 / d3_large_all_anchors | 6.680% | 34.082% | 59.406% | 55.542% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-d3_large_all_anchors.json) |
| 4000000-fixed1000000 / d2_small | 2.058% | 17.036% | 40.345% | 79.663% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-fixed1000000-d2_small.json) |
| 4000000-fixed1000000 / d2_large_fixed_anchors | 1.558% | 13.550% | 33.729% | 83.618% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-fixed1000000-d2_large_fixed_anchors.json) |
| 4000000-fixed1000000 / d2_large_all_anchors | 2.484% | 21.712% | 43.288% | 77.100% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-fixed1000000-d2_large_all_anchors.json) |
| 4000000-fixed1000000 / d3_small | 3.192% | 23.283% | 52.220% | 69.507% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-fixed1000000-d3_small.json) |
| 4000000-fixed1000000 / d3_large_fixed_anchors | 2.962% | 21.458% | 49.292% | 71.045% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-fixed1000000-d3_large_fixed_anchors.json) |
| 4000000-fixed1000000 / d3_large_all_anchors | 3.919% | 28.975% | 56.318% | 64.355% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-fixed1000000-d3_large_all_anchors.json) |
| fitted_common65536 / d2_small | 29.570% | 79.219% | 85.521% | 11.523% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/fitted_common65536-d2_small.json) |
| fitted_common65536 / d2_large_all_anchors | 30.026% | 70.417% | 79.219% | 14.258% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/fitted_common65536-d2_large_all_anchors.json) |
| fitted_common65536 / d3_small | 38.398% | 82.422% | 87.852% | 5.469% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/fitted_common65536-d3_small.json) |
| fitted_common65536 / d3_large_all_anchors | 35.911% | 75.924% | 82.956% | 6.445% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/fitted_common65536-d3_large_all_anchors.json) |

| Population / contrast | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |
|---|---|---|---|---|---|
| 1000000 / dimension_small | +2.936 [+2.624, +3.216] | +9.953 [+9.233, +10.671] | +14.132 [+13.260, +15.003] | -14.355 [-15.771, -12.939] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/1000000-contrasts.json) |
| 1000000 / dimension_large_fixed_anchors | +3.602 [+3.301, +3.892] | +13.517 [+12.710, +14.352] | +17.687 [+16.795, +18.565] | -18.726 [-20.239, -17.065] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/1000000-contrasts.json) |
| 1000000 / dimension_large_all_anchors | +3.560 [+3.210, +3.888] | +11.250 [+10.443, +12.038] | +14.411 [+13.527, +15.270] | -15.820 [-17.335, -14.307] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/1000000-contrasts.json) |
| 1000000 / fitted_support_fixed_index_2d | -1.252 [-1.548, -0.959] | -5.988 [-6.813, -5.186] | -5.850 [-6.797, -4.884] | +5.493 [+3.979, +6.983] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/1000000-contrasts.json) |
| 1000000 / anchor_density_fixed_geometry_2d | +3.232 [+2.860, +3.630] | +9.902 [+9.049, +10.739] | +7.998 [+7.171, +8.792] | -8.667 [-10.132, -7.129] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/1000000-contrasts.json) |
| 1000000 / fitted_support_fixed_index_3d | -0.586 [-0.887, -0.283] | -2.424 [-3.145, -1.711] | -2.295 [-3.022, -1.541] | +1.123 [-0.391, +2.612] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/1000000-contrasts.json) |
| 1000000 / anchor_density_fixed_geometry_3d | +3.190 [+2.786, +3.633] | +7.635 [+6.837, +8.407] | +4.722 [+4.049, +5.355] | -5.762 [-7.349, -4.077] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/1000000-contrasts.json) |
| 4000000 / dimension_small | +2.046 [+1.826, +2.277] | +7.762 [+7.181, +8.351] | +12.922 [+12.109, +13.739] | -13.281 [-14.722, -11.865] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-contrasts.json) |
| 4000000 / dimension_large_fixed_anchors | +2.362 [+2.139, +2.572] | +9.365 [+8.737, +9.987] | +16.969 [+16.130, +17.827] | -16.870 [-18.311, -15.356] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-contrasts.json) |
| 4000000 / dimension_large_all_anchors | +2.616 [+2.370, +2.866] | +8.481 [+7.837, +9.159] | +13.833 [+12.964, +14.684] | -15.479 [-16.968, -13.989] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-contrasts.json) |
| 4000000 / fitted_support_fixed_index_2d | -0.732 [-0.939, -0.534] | -3.826 [-4.435, -3.184] | -6.439 [-7.334, -5.539] | +5.444 [+4.101, +6.885] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-contrasts.json) |
| 4000000 / anchor_density_fixed_geometry_2d | +1.603 [+1.366, +1.862] | +8.807 [+8.040, +9.583] | +9.284 [+8.421, +10.134] | -8.838 [-10.254, -7.372] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-contrasts.json) |
| 4000000 / fitted_support_fixed_index_3d | -0.417 [-0.641, -0.198] | -2.223 [-2.847, -1.605] | -2.391 [-3.109, -1.637] | +1.855 [+0.439, +3.419] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-contrasts.json) |
| 4000000 / anchor_density_fixed_geometry_3d | +1.857 [+1.566, +2.175] | +7.923 [+7.170, +8.701] | +6.147 [+5.382, +6.878] | -7.446 [-9.180, -5.883] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-contrasts.json) |
| 4000000-fixed1000000 / dimension_small | +1.134 [+0.974, +1.300] | +6.247 [+5.705, +6.776] | +11.875 [+11.097, +12.643] | -10.156 [-11.573, -8.740] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-fixed1000000-contrasts.json) |
| 4000000-fixed1000000 / dimension_large_fixed_anchors | +1.405 [+1.250, +1.554] | +7.909 [+7.370, +8.470] | +15.563 [+14.704, +16.452] | -12.573 [-14.038, -11.206] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-fixed1000000-contrasts.json) |
| 4000000-fixed1000000 / dimension_large_all_anchors | +1.436 [+1.257, +1.610] | +7.262 [+6.644, +7.879] | +13.031 [+12.176, +13.879] | -12.744 [-14.233, -11.279] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-fixed1000000-contrasts.json) |
| 4000000-fixed1000000 / fitted_support_fixed_index_2d | -0.500 [-0.644, -0.353] | -3.486 [-4.038, -2.952] | -6.616 [-7.508, -5.710] | +3.955 [+2.637, +5.201] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-fixed1000000-contrasts.json) |
| 4000000-fixed1000000 / anchor_density_fixed_geometry_2d | +0.926 [+0.750, +1.095] | +8.162 [+7.433, +8.893] | +9.559 [+8.667, +10.360] | -6.519 [-7.910, -5.004] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-fixed1000000-contrasts.json) |
| 4000000-fixed1000000 / fitted_support_fixed_index_3d | -0.229 [-0.391, -0.073] | -1.825 [-2.384, -1.297] | -2.928 [-3.671, -2.148] | +1.538 [+0.097, +3.028] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-fixed1000000-contrasts.json) |
| 4000000-fixed1000000 / anchor_density_fixed_geometry_3d | +0.957 [+0.750, +1.177] | +7.516 [+6.777, +8.234] | +7.026 [+6.266, +7.806] | -6.689 [-8.374, -4.980] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/4000000-fixed1000000-contrasts.json) |
| fitted_common65536 / dimension_small | +8.828 [+7.448, +10.248] | +3.203 [+1.810, +4.688] | +2.331 [+0.807, +3.789] | -6.055 [-9.180, -2.930] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/fitted_common65536-contrasts.json) |
| fitted_common65536 / dimension_large | +5.885 [+4.505, +7.279] | +5.508 [+3.840, +7.188] | +3.737 [+1.966, +5.495] | -7.812 [-10.742, -5.078] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/fitted_common65536-contrasts.json) |
| fitted_common65536 / fitted_support_2d | +0.456 [-1.159, +1.992] | -8.802 [-10.743, -6.992] | -6.302 [-8.177, -4.505] | +2.734 [-0.786, +6.445] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/fitted_common65536-contrasts.json) |
| fitted_common65536 / fitted_support_3d | -2.487 [-3.881, -1.106] | -6.497 [-8.281, -4.753] | -4.896 [-6.680, -3.138] | +0.977 [-1.172, +3.320] | [Paired profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/fitted_common65536-contrasts.json) |

| Dimension | Median geometry change / old RMS | Geometry and index change / old RMS | Index-only change / new RMS |
|---|---|---|---|
| 2D | 0.6290 | 0.6324 | 0.0593 |
| 3D | 0.6973 | 0.7019 | 0.0494 |

[Displacement tails, training alignment and query-family intervals](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/support-scale-v1/movement.json). A new training-support version may move existing points. Independent arrivals into one frozen version must not move them. These are distinct properties.


![Support, index and dimension across population](figures/native-support-density.svg)

## Interpretation limits

Validity checks bind artifacts, roles and exact source/map ranks; old-map parity and independent-arrival checks precede scoring. Mechanism is limited to the named factors. Utility retains six budgets, zeros, inverse-budget tails, source excess, source-region cohorts, density, movement and measured costs. The figures show means; paired uncertainty and full population scope are in the tables and linked artifacts. Broad global topology is not measured in this study. Promotion is not assessed.

Exact source-anchor lookup is part of this serving contract and its memory and runtime count. It is distinct from feed-forward neural inference. No seed or draw replication is scheduled. A cost-gate failure or inconclusive contrast remains unresolved; no technique family is rejected.
