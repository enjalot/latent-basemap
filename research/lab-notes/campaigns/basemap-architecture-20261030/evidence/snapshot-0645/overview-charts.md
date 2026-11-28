# Can overview windows convert coverage into useful detail?

[Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-overview-charts-v1.json) · [Original atlas](hierarchy-atlas-report.md) · [Coverage evidence](seam-report.md) · [Independent dimension study](native3d-detail.md)

This experiment keeps the native 2D overview and training support fixed. It uses the previously frozen overview partition to rebuild local source graphs and local 2D charts. Every arriving point first receives its unchanged overview coordinate, then enters one fixed window and receives a local coordinate from training anchors.

The original source partition is the control. Within each partition, unchanged root coordinates with window filtering isolate exclusion; root coordinates with restricted anchors measure the insertion change; local coordinates with those same anchors measure local geometry. An overall partition change also changes local graphs and negative populations, so it is not a pure capacity comparison.

Both spaces use the same existing exposed development roles. Fitted support queries are descriptive and distinct from unseen queries. Fixed-target scoring keeps the original 65,536-source neighbors while increasing candidate competition to 262,144.

## openalex

| Population / view | B15 change, pp [95% CI] | B250 | B2000 | Coverage change | Payload change, points | Evidence |
|---|---|---|---|---|---|---|
| fitted / root_window | -0.977 [-1.706, -0.299] | +9.089 [+6.979, +11.237] | +16.862 [+14.284, +19.532] | +13.854 [+11.029, +16.888] | -0 [-0, +0] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/fitted-partition-contrasts.json) |
| fitted / local_window | +3.737 [+2.435, +5.065] | +13.398 [+11.119, +15.769] | +15.013 [+12.330, +17.852] | +13.854 [+11.029, +16.888] | -0 [-0, +0] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/fitted-partition-contrasts.json) |
[Within-partition filter, insertion and geometry controls for fitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/fitted-within-partition-contrasts.json).

| 65536 / root_window | -0.907 [-1.097, -0.724] | -1.989 [-2.546, -1.419] | +1.717 [+0.736, +2.736] | +4.637 [+3.581, +5.700] | +418 [+377, +463] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/65536-partition-contrasts.json) |
| 65536 / root_local_anchors | +1.364 [+1.082, +1.634] | +7.583 [+6.841, +8.285] | +5.685 [+4.708, +6.657] | +4.637 [+3.581, +5.700] | +418 [+377, +463] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/65536-partition-contrasts.json) |
| 65536 / local_window | +1.805 [+1.476, +2.147] | +5.859 [+5.005, +6.722] | +4.092 [+3.084, +5.125] | +4.637 [+3.581, +5.700] | +418 [+377, +463] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/65536-partition-contrasts.json) |
[Within-partition filter, insertion and geometry controls for 65536](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/65536-within-partition-contrasts.json).

| 262144 / root_window | -0.544 [-0.661, -0.413] | -2.388 [-2.816, -1.974] | -1.540 [-2.319, -0.744] | +5.693 [+4.531, +6.883] | +1,702 [+1,530, +1,881] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/262144-partition-contrasts.json) |
| 262144 / root_local_anchors | +0.636 [+0.433, +0.845] | +5.726 [+5.107, +6.357] | +9.194 [+8.297, +10.082] | +5.693 [+4.531, +6.883] | +1,702 [+1,530, +1,881] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/262144-partition-contrasts.json) |
| 262144 / local_window | +1.003 [+0.771, +1.258] | +5.355 [+4.611, +6.115] | +6.076 [+5.058, +7.145] | +5.693 [+4.531, +6.883] | +1,702 [+1,530, +1,881] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/262144-partition-contrasts.json) |
[Within-partition filter, insertion and geometry controls for 262144](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/262144-within-partition-contrasts.json).

| 262144-fixed65536 / root_window | -0.417 [-0.509, -0.321] | -1.895 [-2.238, -1.548] | -1.398 [-2.095, -0.680] | +4.637 [+3.581, +5.700] | +1,702 [+1,530, +1,881] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/262144-fixed65536-partition-contrasts.json) |
| 262144-fixed65536 / root_local_anchors | +0.374 [+0.236, +0.514] | +3.953 [+3.424, +4.476] | +8.356 [+7.559, +9.147] | +4.637 [+3.581, +5.700] | +1,702 [+1,530, +1,881] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/262144-fixed65536-partition-contrasts.json) |
| 262144-fixed65536 / local_window | +0.506 [+0.342, +0.674] | +4.243 [+3.592, +4.865] | +5.653 [+4.692, +6.590] | +4.637 [+3.581, +5.700] | +1,702 [+1,530, +1,881] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/262144-fixed65536-partition-contrasts.json) |
[Within-partition filter, insertion and geometry controls for 262144-fixed65536](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/262144-fixed65536-within-partition-contrasts.json).

### What causes the larger-population change?

| Control at 262,144 references | B15 change, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| window_filter | +0.002 [-0.010, +0.013] | -0.135 [-0.226, -0.059] | -1.260 [-1.530, -0.983] |
| local_system | +1.864 [+1.654, +2.075] | +11.473 [+10.856, +12.079] | +12.062 [+11.450, +12.689] |
| insertion_rule | +1.079 [+0.910, +1.247] | +8.122 [+7.619, +8.639] | +11.112 [+10.573, +11.680] |
| local_geometry | +0.785 [+0.599, +0.980] | +3.351 [+2.873, +3.853] | +0.951 [+0.490, +1.403] |

Local geometry has an identified additional tight-neighborhood effect in this fixed-fit comparison. The insertion control changes only which training anchors place points in the unchanged root geometry. Its gain must not be attributed to newly fitted local charts.

[Fixed-target competition, changed targets and monotonicity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/262144-fixed65536-contrasts.json).

Root-to-child median displacement is 0.2018 root RMS; sibling-view disagreement is 0.5290. [Full tails and boundary cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/movement.json).

Original source-boundary cohorts and new overview-boundary cohorts are reported separately. These are same-point transitions after training-only alignment, without a perceptual tolerance or continuous-pan claim.

[Frozen-coordinate checks, source lookups, interpolation and artifact identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overview-charts-v1/projection.json). Complete serving must also pay for inherited root placement; these stage timings do not replace the full insertion benchmark.

## monet

| Population / view | B15 change, pp [95% CI] | B250 | B2000 | Coverage change | Payload change, points | Evidence |
|---|---|---|---|---|---|---|
| fitted / root_window | +8.411 [+6.575, +10.248] | +34.206 [+31.328, +37.188] | +33.203 [+30.013, +36.471] | +30.690 [+27.291, +34.193] | -0 [-0, +0] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/fitted-partition-contrasts.json) |
| fitted / local_window | +12.734 [+10.859, +14.701] | +31.367 [+28.307, +34.440] | +31.484 [+28.202, +34.727] | +30.690 [+27.291, +34.193] | -0 [-0, +0] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/fitted-partition-contrasts.json) |
[Within-partition filter, insertion and geometry controls for fitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/fitted-within-partition-contrasts.json).

| 65536 / root_window | +4.173 [+3.630, +4.723] | +13.047 [+12.036, +14.087] | +17.196 [+15.985, +18.438] | +18.986 [+17.757, +20.282] | +197 [+168, +224] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/65536-partition-contrasts.json) |
| 65536 / root_local_anchors | +12.043 [+11.307, +12.801] | +24.979 [+23.895, +26.016] | +20.500 [+19.316, +21.721] | +18.986 [+17.757, +20.282] | +197 [+168, +224] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/65536-partition-contrasts.json) |
| 65536 / local_window | +10.601 [+9.818, +11.369] | +21.450 [+20.332, +22.632] | +19.440 [+18.218, +20.723] | +18.986 [+17.757, +20.282] | +197 [+168, +224] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/65536-partition-contrasts.json) |
[Within-partition filter, insertion and geometry controls for 65536](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/65536-within-partition-contrasts.json).

| 262144 / root_window | +1.045 [+0.674, +1.423] | +9.382 [+8.419, +10.339] | +14.147 [+13.047, +15.396] | +19.564 [+18.257, +20.892] | +785 [+673, +896] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/262144-partition-contrasts.json) |
| 262144 / root_local_anchors | +6.540 [+5.972, +7.095] | +24.121 [+23.006, +25.236] | +23.734 [+22.576, +24.946] | +19.564 [+18.257, +20.892] | +785 [+673, +896] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/262144-partition-contrasts.json) |
| 262144 / local_window | +5.749 [+5.179, +6.327] | +21.021 [+19.870, +22.188] | +20.949 [+19.743, +22.217] | +19.564 [+18.257, +20.892] | +785 [+673, +896] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/262144-partition-contrasts.json) |
[Within-partition filter, insertion and geometry controls for 262144](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/262144-within-partition-contrasts.json).

| 262144-fixed65536 / root_window | -0.046 [-0.264, +0.174] | +9.764 [+8.880, +10.672] | +14.606 [+13.532, +15.685] | +18.986 [+17.757, +20.282] | +785 [+673, +896] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/262144-fixed65536-partition-contrasts.json) |
| 262144-fixed65536 / root_local_anchors | +3.223 [+2.925, +3.529] | +22.430 [+21.393, +23.465] | +24.054 [+22.988, +25.186] | +18.986 [+17.757, +20.282] | +785 [+673, +896] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/262144-fixed65536-partition-contrasts.json) |
| 262144-fixed65536 / local_window | +2.744 [+2.406, +3.075] | +19.635 [+18.608, +20.744] | +20.811 [+19.626, +22.005] | +18.986 [+17.757, +20.282] | +785 [+673, +896] | [Full paired profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/262144-fixed65536-partition-contrasts.json) |
[Within-partition filter, insertion and geometry controls for 262144-fixed65536](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/262144-fixed65536-within-partition-contrasts.json).

### What causes the larger-population change?

| Control at 262,144 references | B15 change, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| window_filter | -0.050 [-0.086, -0.016] | -0.236 [-0.374, -0.102] | -1.655 [-1.995, -1.343] |
| local_system | +3.431 [+2.948, +3.940] | +13.234 [+12.350, +14.077] | +8.857 [+8.242, +9.484] |
| insertion_rule | +3.304 [+2.922, +3.711] | +13.669 [+12.891, +14.411] | +9.715 [+9.100, +10.283] |
| local_geometry | +0.127 [-0.257, +0.518] | -0.435 [-0.968, +0.090] | -0.858 [-1.195, -0.526] |

The additional tight-neighborhood effect of refitting local geometry is unresolved. The local-geometry B2000 contrast is negative even after the better window/anchor rule. The insertion control changes only which training anchors place points in the unchanged root geometry. Its gain must not be attributed to newly fitted local charts.

[Fixed-target competition, changed targets and monotonicity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/262144-fixed65536-contrasts.json).

Root-to-child median displacement is 0.2526 root RMS; sibling-view disagreement is 0.6526. [Full tails and boundary cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/movement.json).

Original source-boundary cohorts and new overview-boundary cohorts are reported separately. These are same-point transitions after training-only alignment, without a perceptual tolerance or continuous-pan claim.

[Frozen-coordinate checks, source lookups, interpolation and artifact identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overview-charts-v1/projection.json). Complete serving must also pay for inherited root placement; these stage timings do not replace the full insertion benchmark.

![Local chart quality under population growth](figures/overview-chart-density.svg)

Intervals condition on fixed fits and query families. The paired tables are the primary comparisons; overlapping marginal intervals are not a paired-effect test.

## Decision scope

Validity checks precede dependent comparisons. Mechanism follows the named controls. Utility preserves coverage, density, tails, movement and cost instead of selecting a single winning average. Promotion is not assessed. An incomplete or cost-limited profile stays unresolved.
