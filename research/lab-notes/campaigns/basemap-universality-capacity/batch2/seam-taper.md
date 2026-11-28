# Can fixed local charts agree at their seams?

[Frozen experiment](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-seam-taper-v1.json) · [Overview-window controls](overview-charts.md) · [Earlier seam evidence](seam-report.md) · [Resources](resource-accounting.md)

We keep the overview, 16 windows, training support, local layouts and training-only similarity alignments fixed. A single registered taper pulls an aligned local coordinate toward the overview near a window boundary. Its weight is the smallest ancestor split distance, measured in training standard deviations, divided by 0.1 and clipped to [0, 1]. The width was fixed before outcomes. There is no parameter sweep.

Each new point receives its own coordinate from the frozen map. Other arrivals cannot move it. Adopting the taper is a new map version and can move points relative to the previous version. We evaluate both all-reference ranking in the explicit shared frame and ranking restricted to the point’s original overview window. Full source-neighbor mass remains in the denominator.

The geometric mechanism has a cost: suppressing a local displacement can reduce a boundary jump, but also erase useful detail or create crowding. Same-point agreement with the overview improves algebraically; that fact alone is not evidence of utility. We therefore measure heldout ranking and sampled source paths separately.

Initial larger-follow-up bounds: 28.906 CPU-core hours, 0.511 GPU-stage hours and 0.20 GiB. Failed attempts and evaluation count. [Job costs](resource-accounting.md).

## openalex

| Population / coordinate rule | B15 recovery | B250 | B2000 | Zero at B15 | Evidence |
|---|---|---|---|---|---|
| 65536 / aligned_all | 7.279% | 34.124% | 53.302% | 56.079% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/65536-aligned_all.json) |
| 65536 / tapered_all | 6.118% | 29.049% | 50.643% | 62.476% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/65536-tapered_all.json) |
| 65536 / aligned_window | 7.287% | 34.142% | 53.270% | 56.055% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/65536-aligned_window.json) |
| 65536 / tapered_window | 6.131% | 28.875% | 49.134% | 62.402% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/65536-tapered_window.json) |
| 262144 / aligned_all | 3.670% | 24.180% | 46.911% | 71.265% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-aligned_all.json) |
| 262144 / tapered_all | 3.097% | 20.355% | 41.022% | 75.977% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-tapered_all.json) |
| 262144 / aligned_window | 3.678% | 24.207% | 46.917% | 71.216% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-aligned_window.json) |
| 262144 / tapered_window | 3.102% | 20.340% | 40.547% | 75.903% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-tapered_window.json) |
| 262144-fixed65536 / aligned_all | 2.214% | 18.963% | 41.393% | 78.516% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-fixed65536-aligned_all.json) |
| 262144-fixed65536 / tapered_all | 1.851% | 15.916% | 36.077% | 81.860% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-fixed65536-tapered_all.json) |
| 262144-fixed65536 / aligned_window | 2.214% | 18.979% | 41.401% | 78.516% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-fixed65536-aligned_window.json) |
| 262144-fixed65536 / tapered_window | 1.859% | 15.895% | 35.716% | 81.738% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-fixed65536-tapered_window.json) |

| Population / contrast | B15 change, pp [95% CI] | B250 | B2000 | Evidence |
|---|---|---|---|---|
| 65536 / taper_global | -1.160 [-1.343, -0.973] | -5.075 [-5.482, -4.674] | -2.660 [-3.068, -2.269] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/65536-contrasts.json) |
| 65536 / taper_window | -1.156 [-1.338, -0.968] | -5.267 [-5.669, -4.875] | -4.136 [-4.445, -3.818] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/65536-contrasts.json) |
| 65536 / aligned_vs_overview | +3.530 [+3.234, +3.822] | +12.069 [+11.418, +12.697] | -0.890 [-1.502, -0.255] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/65536-contrasts.json) |
| 65536 / tapered_vs_overview | +2.370 [+2.103, +2.645] | +6.994 [+6.395, +7.609] | -3.550 [-4.136, -2.961] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/65536-contrasts.json) |
| 65536 / frame_arithmetic_control | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/65536-contrasts.json) |
| 65536 / candidate_filter_aligned | +0.008 [+0.002, +0.018] | +0.018 [+0.007, +0.031] | -0.033 [-0.067, -0.003] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/65536-contrasts.json) |
| 65536 / candidate_filter_tapered | +0.013 [-0.010, +0.036] | -0.174 [-0.265, -0.085] | -1.509 [-1.764, -1.278] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/65536-contrasts.json) |
| 262144 / taper_global | -0.573 [-0.698, -0.443] | -3.825 [-4.204, -3.446] | -5.889 [-6.359, -5.430] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-contrasts.json) |
| 262144 / taper_window | -0.576 [-0.703, -0.446] | -3.867 [-4.251, -3.486] | -6.370 [-6.821, -5.936] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-contrasts.json) |
| 262144 / aligned_vs_overview | +1.857 [+1.649, +2.069] | +11.310 [+10.684, +11.932] | +10.796 [+10.111, +11.488] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-contrasts.json) |
| 262144 / tapered_vs_overview | +1.284 [+1.092, +1.470] | +7.485 [+6.922, +8.044] | +4.907 [+4.217, +5.625] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-contrasts.json) |
| 262144 / frame_arithmetic_control | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-contrasts.json) |
| 262144 / candidate_filter_aligned | +0.008 [+0.002, +0.016] | +0.028 [+0.010, +0.050] | +0.007 [-0.003, +0.020] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-contrasts.json) |
| 262144 / candidate_filter_tapered | +0.005 [+0.000, +0.011] | -0.015 [-0.067, +0.034] | -0.475 [-0.623, -0.337] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-contrasts.json) |
| 262144-fixed65536 / taper_global | -0.363 [-0.452, -0.272] | -3.047 [-3.379, -2.721] | -5.316 [-5.742, -4.932] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / taper_window | -0.355 [-0.443, -0.264] | -3.084 [-3.413, -2.755] | -5.685 [-6.105, -5.308] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / aligned_vs_overview | +1.087 [+0.939, +1.239] | +8.999 [+8.452, +9.539] | +10.415 [+9.757, +11.071] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / tapered_vs_overview | +0.724 [+0.594, +0.868] | +5.952 [+5.454, +6.450] | +5.099 [+4.481, +5.744] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / frame_arithmetic_control | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / candidate_filter_aligned | +0.000 [+0.000, +0.000] | +0.016 [+0.007, +0.028] | +0.008 [-0.000, +0.018] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / candidate_filter_tapered | +0.008 [+0.002, +0.016] | -0.021 [-0.063, +0.020] | -0.361 [-0.488, -0.246] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/262144-fixed65536-contrasts.json) |

The fixed training-endpoint roster contains 64 paths with 65 normalized source-interpolation samples each. 48 paths cross at least one window; all 64 remain in the primary comparison.

| Coordinates | Mean maximum sampled step / overview RMS [95% CI] | Median maximum sampled step |
|---|---|---|
| root | +0.077 [+0.065, +0.089] | 0.0711 |
| aligned_owned | +0.413 [+0.343, +0.487] | 0.4363 |
| tapered_owned | +0.233 [+0.192, +0.277] | 0.1956 |

Taper minus aligned-local maximum sampled jump: **-0.179 [-0.234, -0.128] overview RMS**. [Path identities, crossings, within-window steps and tails](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/trajectory.json). The overview’s own anchor interpolation can jump. These synthetic paths do not establish perceptual tolerance, continuous-path bounds or behavior on all natural trajectories.

[Map-version displacement and boundary cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/movement.json).

[Fixed-target crowding versus target change](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/seam-taper-v1/density-contrasts.json).

## monet

| Population / coordinate rule | B15 recovery | B250 | B2000 | Zero at B15 | Evidence |
|---|---|---|---|---|---|
| 65536 / aligned_all | 26.110% | 60.439% | 67.705% | 27.539% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/65536-aligned_all.json) |
| 65536 / tapered_all | 22.860% | 53.719% | 64.572% | 35.400% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/65536-tapered_all.json) |
| 65536 / aligned_window | 26.110% | 60.439% | 67.705% | 27.539% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/65536-aligned_window.json) |
| 65536 / tapered_window | 22.821% | 53.376% | 63.480% | 35.547% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/65536-tapered_window.json) |
| 262144 / aligned_all | 15.167% | 56.147% | 69.333% | 37.231% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-aligned_all.json) |
| 262144 / tapered_all | 13.254% | 48.993% | 62.550% | 44.189% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-tapered_all.json) |
| 262144 / aligned_window | 15.167% | 56.147% | 69.333% | 37.231% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-aligned_window.json) |
| 262144 / tapered_window | 13.226% | 48.833% | 61.896% | 44.263% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-tapered_window.json) |
| 262144-fixed65536 / aligned_all | 8.252% | 48.957% | 63.701% | 44.727% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-fixed65536-aligned_all.json) |
| 262144-fixed65536 / tapered_all | 7.383% | 42.552% | 57.375% | 50.977% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-fixed65536-tapered_all.json) |
| 262144-fixed65536 / aligned_window | 8.252% | 48.957% | 63.701% | 44.727% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-fixed65536-aligned_window.json) |
| 262144-fixed65536 / tapered_window | 7.369% | 42.410% | 56.812% | 51.074% | [Full profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-fixed65536-tapered_window.json) |

| Population / contrast | B15 change, pp [95% CI] | B250 | B2000 | Evidence |
|---|---|---|---|---|
| 65536 / taper_global | -3.250 [-3.639, -2.863] | -6.720 [-7.314, -6.147] | -3.133 [-3.582, -2.684] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/65536-contrasts.json) |
| 65536 / taper_window | -3.289 [-3.670, -2.907] | -7.064 [-7.637, -6.512] | -4.225 [-4.565, -3.890] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/65536-contrasts.json) |
| 65536 / aligned_vs_overview | +6.566 [+5.923, +7.223] | +9.810 [+9.010, +10.593] | -0.983 [-1.574, -0.363] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/65536-contrasts.json) |
| 65536 / tapered_vs_overview | +3.315 [+2.770, +3.911] | +3.089 [+2.357, +3.820] | -4.116 [-4.753, -3.496] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/65536-contrasts.json) |
| 65536 / frame_arithmetic_control | -0.002 [-0.008, +0.003] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/65536-contrasts.json) |
| 65536 / candidate_filter_aligned | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/65536-contrasts.json) |
| 65536 / candidate_filter_tapered | -0.039 [-0.083, +0.003] | -0.343 [-0.490, -0.205] | -1.092 [-1.354, -0.828] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/65536-contrasts.json) |
| 262144 / taper_global | -1.913 [-2.226, -1.632] | -7.155 [-7.773, -6.574] | -6.782 [-7.328, -6.217] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-contrasts.json) |
| 262144 / taper_window | -1.941 [-2.245, -1.658] | -7.314 [-7.917, -6.732] | -7.437 [-7.966, -6.891] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-contrasts.json) |
| 262144 / aligned_vs_overview | +3.380 [+2.893, +3.896] | +12.998 [+12.099, +13.851] | +7.202 [+6.445, +7.946] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-contrasts.json) |
| 262144 / tapered_vs_overview | +1.467 [+1.034, +1.920] | +5.843 [+5.073, +6.603] | +0.420 [-0.322, +1.131] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-contrasts.json) |
| 262144 / frame_arithmetic_control | -0.000 [-0.011, +0.010] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-contrasts.json) |
| 262144 / candidate_filter_aligned | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-contrasts.json) |
| 262144 / candidate_filter_tapered | -0.028 [-0.049, -0.010] | -0.160 [-0.244, -0.073] | -0.654 [-0.833, -0.482] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-contrasts.json) |
| 262144-fixed65536 / taper_global | -0.868 [-1.042, -0.693] | -6.405 [-6.961, -5.866] | -6.326 [-6.883, -5.791] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / taper_window | -0.883 [-1.051, -0.712] | -6.546 [-7.113, -6.007] | -6.890 [-7.406, -6.379] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / aligned_vs_overview | +2.145 [+1.853, +2.437] | +11.572 [+10.760, +12.401] | +6.829 [+6.092, +7.552] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / tapered_vs_overview | +1.277 [+1.026, +1.547] | +5.168 [+4.435, +5.894] | +0.503 [-0.204, +1.211] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / frame_arithmetic_control | +0.003 [-0.010, +0.016] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / candidate_filter_aligned | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-fixed65536-contrasts.json) |
| 262144-fixed65536 / candidate_filter_tapered | -0.015 [-0.029, -0.002] | -0.142 [-0.231, -0.060] | -0.563 [-0.742, -0.386] | [Paired evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/262144-fixed65536-contrasts.json) |

The fixed training-endpoint roster contains 64 paths with 65 normalized source-interpolation samples each. 31 paths cross at least one window; all 64 remain in the primary comparison.

| Coordinates | Mean maximum sampled step / overview RMS [95% CI] | Median maximum sampled step |
|---|---|---|
| root | +0.044 [+0.033, +0.054] | 0.0402 |
| aligned_owned | +0.305 [+0.228, +0.381] | 0.0256 |
| tapered_owned | +0.162 [+0.122, +0.201] | 0.0920 |

Taper minus aligned-local maximum sampled jump: **-0.143 [-0.207, -0.077] overview RMS**. [Path identities, crossings, within-window steps and tails](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/trajectory.json). The overview’s own anchor interpolation can jump. These synthetic paths do not establish perceptual tolerance, continuous-path bounds or behavior on all natural trajectories.

[Map-version displacement and boundary cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/movement.json).

[Fixed-target crowding versus target change](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/seam-taper-v1/density-contrasts.json).

![Distribution of maximum sampled path jumps](figures/seam-taper-paths.svg)

## Interpretation

**Validity:** Frozen roles and geometry, qualified rowwise taper, exact rank/tie handling, full source-mass accounting, and tested order/reload independence. Source interpolation is a synthetic diagnostic using existing training endpoints.

**Mechanism:** The taper suppresses boundary residuals. Sampled transitions test an observable consequence; coordinate shrinkage alone follows from the definition. The aligned-frame arithmetic control and candidate-filter contrasts separate rounding and exclusion from taper effects.

**Utility:** Both datasets show smaller mean maximum sampled jumps and worse heldout ranking under the tested taper. This is a demonstrated seam/detail tradeoff, not a successful seam solution. The whole distribution matters: in MONET the median maximum sampled jump rises from 0.0256 to 0.0920 overview RMS even as the mean falls; fewer than half its paths cross a window. Tapering adds within-window motion on some previously quieter paths. Keep boundary/interior cohorts, zeros, tails, source excess, density and version drift visible through the linked profiles. Post-placement arithmetic costs and source-path lookup costs are scoped measurements, not full serving latency.

**Promotion:** Not assessed. There is no registered perceptual acceptance threshold. The result does not reject local layouts, shared frames or other seam constraints. Shared-overlap fitting and training-time seam constraints remain distinct untested mechanisms.
