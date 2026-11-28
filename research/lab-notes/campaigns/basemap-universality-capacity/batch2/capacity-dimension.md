# Does width change the useful native3D operating range?

[Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/capacity-dimension-v1.json) · [Scientific rationale](capacity-dimension-plan.md) · [Resources](resource-accounting.md)

Two new width2048/native3D/four-million-support fits complete a width1024/2048 by dimension2/3 comparison in OpenAlex and MONET. Retained2D and smaller3D controls supply the other cells. The maps remain frozen as unseen points arrive. This is independent of the hierarchy/window experiments.

Support, source graph, seed, sampling recipe, successful-update clock and650,874-update schedule are fixed within each space. Both323,102 and650,874 checkpoints are evaluated. Width changes parameters and compute; dimension changes the output head. Equal updates are not equal FLOPs or elapsed time. All inference uses the original canonical arithmetic and arrival invariance checks.

The1M primary profile uses the exposed development role. The separate density comparison uses1024 fixed density-dev queries, CPU-FP32 coordinates, CPU-FP64 source truth, and clean1M/4M reference prefixes. Current and original1M targets remain separate. Neither population establishes full-corpus capacity. Confirmation and sealed reserves stay closed.

New-stage bounds: 7.911 GPU-stage hours and 76.203 CPU-core hours. Complete enrolled forecast at admission: 16.288/24 GPU-stage hours and 123.473/232 CPU-core hours before the closeout reserve. Storage release and its availability tradeoffs are bound in the registration.

## openalex

Fit complete at 650,874 successful updates; 12,597,763 parameters. [Exposure, learning curves, gradient diagnostics and model identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/artifacts/fits/openalex-A4000000-w2048-d3-s42/fit.json).

| Updates / paired contrast | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |
|---|---|---|---|---|---|
| 323,102 / width_2d | +0.498 [+0.320, +0.668] | +3.984 [+3.431, +4.534] | +2.965 [+2.401, +3.538] | -4.028 [-5.640, -2.319] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-openalex-u323102.json) |
| 323,102 / width_3d | +0.713 [+0.462, +0.973] | +3.060 [+2.524, +3.584] | +1.444 [+0.908, +1.942] | -2.588 [-4.395, -0.757] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-openalex-u323102.json) |
| 323,102 / dimension_small | +2.380 [+2.160, +2.593] | +9.627 [+9.038, +10.221] | +4.652 [+4.089, +5.221] | -16.968 [-18.677, -15.283] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-openalex-u323102.json) |
| 323,102 / dimension_medium | +2.594 [+2.351, +2.843] | +8.703 [+8.122, +9.278] | +3.130 [+2.575, +3.685] | -15.527 [-17.358, -13.793] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-openalex-u323102.json) |
| 323,102 / width_dimension_interaction | +0.215 [-0.087, +0.527] | -0.924 [-1.667, -0.133] | -1.522 [-2.303, -0.763] | +1.440 [-1.025, +3.809] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-openalex-u323102.json) |
| 650,874 / width_2d | +0.751 [+0.540, +0.964] | +3.839 [+3.293, +4.339] | +1.694 [+1.126, +2.214] | -4.199 [-5.859, -2.393] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-openalex-u650874.json) |
| 650,874 / width_3d | +1.377 [+1.107, +1.650] | +3.866 [+3.343, +4.386] | +0.757 [+0.234, +1.265] | -5.298 [-7.056, -3.613] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-openalex-u650874.json) |
| 650,874 / dimension_small | +2.075 [+1.851, +2.318] | +6.727 [+6.149, +7.285] | +1.659 [+1.094, +2.210] | -12.598 [-14.355, -10.840] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-openalex-u650874.json) |
| 650,874 / dimension_medium | +2.701 [+2.442, +2.975] | +6.753 [+6.209, +7.315] | +0.721 [+0.181, +1.274] | -13.696 [-15.527, -11.987] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-openalex-u650874.json) |
| 650,874 / width_dimension_interaction | +0.626 [+0.309, +0.955] | +0.026 [-0.678, +0.812] | -0.938 [-1.642, -0.184] | -1.099 [-3.589, +1.367] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-openalex-u650874.json) |

| Clean references / target / contrast | B15 change, pp [95% CI] | B250 | B2000 | Evidence |
|---|---|---|---|---|
| 1,000,000 / current / width_2d | +0.750 [+0.331, +1.152] | +3.638 [+2.592, +4.671] | +1.660 [+0.632, +2.670] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r1000000.json) |
| 1,000,000 / current / width_3d | +1.406 [+0.846, +1.992] | +4.128 [+3.118, +5.208] | +0.059 [-0.905, +1.022] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r1000000.json) |
| 1,000,000 / current / dimension_small | +1.927 [+1.452, +2.402] | +5.983 [+4.863, +7.123] | +2.051 [+0.898, +3.190] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r1000000.json) |
| 1,000,000 / current / dimension_medium | +2.583 [+2.042, +3.130] | +6.473 [+5.370, +7.663] | +0.449 [-0.612, +1.556] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r1000000.json) |
| 1,000,000 / current / width_dimension_interaction | +0.656 [-0.013, +1.340] | +0.490 [-0.910, +1.979] | -1.602 [-3.073, -0.116] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r1000000.json) |
| 1,000,000 / fixed_1m_targets / width_2d | +0.750 [+0.331, +1.152] | +3.638 [+2.592, +4.671] | +1.660 [+0.632, +2.670] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r1000000.json) |
| 1,000,000 / fixed_1m_targets / width_3d | +1.406 [+0.846, +1.992] | +4.128 [+3.118, +5.208] | +0.059 [-0.905, +1.022] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r1000000.json) |
| 1,000,000 / fixed_1m_targets / dimension_small | +1.927 [+1.452, +2.402] | +5.983 [+4.863, +7.123] | +2.051 [+0.898, +3.190] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r1000000.json) |
| 1,000,000 / fixed_1m_targets / dimension_medium | +2.583 [+2.042, +3.130] | +6.473 [+5.370, +7.663] | +0.449 [-0.612, +1.556] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r1000000.json) |
| 1,000,000 / fixed_1m_targets / width_dimension_interaction | +0.656 [-0.013, +1.340] | +0.490 [-0.910, +1.979] | -1.602 [-3.073, -0.116] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r1000000.json) |
| 4,000,000 / current / width_2d | +0.417 [+0.163, +0.690] | +3.568 [+2.632, +4.519] | +3.232 [+1.881, +4.446] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r4000000.json) |
| 4,000,000 / current / width_3d | +0.521 [+0.163, +0.892] | +4.154 [+3.053, +5.299] | +2.682 [+1.529, +3.874] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r4000000.json) |
| 4,000,000 / current / dimension_small | +1.172 [+0.892, +1.452] | +6.615 [+5.612, +7.617] | +5.384 [+4.043, +6.680] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r4000000.json) |
| 4,000,000 / current / dimension_medium | +1.276 [+0.950, +1.608] | +7.200 [+6.042, +8.384] | +4.834 [+3.568, +6.172] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r4000000.json) |
| 4,000,000 / current / width_dimension_interaction | +0.104 [-0.320, +0.521] | +0.585 [-0.809, +2.037] | -0.550 [-2.155, +1.133] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r4000000.json) |
| 4,000,000 / fixed_1m_targets / width_2d | +0.137 [-0.078, +0.339] | +1.921 [+1.124, +2.676] | +2.913 [+1.842, +3.981] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r4000000.json) |
| 4,000,000 / fixed_1m_targets / width_3d | +0.339 [+0.052, +0.632] | +3.268 [+2.337, +4.180] | +2.500 [+1.458, +3.490] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r4000000.json) |
| 4,000,000 / fixed_1m_targets / dimension_small | +0.697 [+0.443, +0.951] | +4.570 [+3.685, +5.482] | +5.046 [+3.887, +6.243] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r4000000.json) |
| 4,000,000 / fixed_1m_targets / dimension_medium | +0.898 [+0.638, +1.152] | +5.917 [+5.044, +6.789] | +4.632 [+3.545, +5.762] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r4000000.json) |
| 4,000,000 / fixed_1m_targets / width_dimension_interaction | +0.202 [-0.177, +0.566] | +1.347 [+0.207, +2.539] | -0.413 [-1.872, +1.087] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-openalex-r4000000.json) |

[Broad geometry, five neighborhood scales, paired interactions and same-dimensional frame movement](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-geometry-openalex.json). Existing control measurements are reused with exact ID/value checks; only the new map is measured.


Individual endpoint profiles retain absolute recovery and uncertainty, six budgets, zero fractions, inverse-budget reachability/tails, source excess, source-region cohorts and collisions:

- [openalex, 323,102 updates](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/scores/openalex-A4000000-w2048-d3-s42-u323102.json)
- [openalex, 650,874 updates](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/scores/openalex-A4000000-w2048-d3-s42-u650874.json)
## monet

Fit complete at 650,874 successful updates; 12,597,763 parameters. [Exposure, learning curves, gradient diagnostics and model identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/artifacts/fits/monet-A4000000-w2048-d3-s42/fit.json).

| Updates / paired contrast | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |
|---|---|---|---|---|---|
| 323,102 / width_2d | +0.921 [+0.615, +1.244] | +2.513 [+1.812, +3.199] | +0.109 [-0.440, +0.699] | -3.467 [-5.322, -1.758] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-monet-u323102.json) |
| 323,102 / width_3d | +1.610 [+1.243, +1.974] | +4.059 [+3.449, +4.686] | +0.633 [+0.125, +1.128] | -4.858 [-6.470, -3.149] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-monet-u323102.json) |
| 323,102 / dimension_small | +3.574 [+3.237, +3.927] | +6.556 [+5.879, +7.235] | +1.379 [+0.837, +1.948] | -13.159 [-14.991, -11.353] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-monet-u323102.json) |
| 323,102 / dimension_medium | +4.263 [+3.891, +4.635] | +8.102 [+7.440, +8.762] | +1.903 [+1.343, +2.422] | -14.551 [-16.138, -12.744] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-monet-u323102.json) |
| 323,102 / width_dimension_interaction | +0.689 [+0.191, +1.155] | +1.546 [+0.624, +2.415] | +0.524 [-0.257, +1.245] | -1.392 [-3.712, +1.074] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-monet-u323102.json) |
| 650,874 / width_2d | +1.589 [+1.222, +1.934] | +2.977 [+2.383, +3.576] | +0.605 [+0.137, +1.097] | -4.272 [-5.957, -2.636] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-monet-u650874.json) |
| 650,874 / width_3d | +1.852 [+1.499, +2.214] | +3.050 [+2.539, +3.563] | +0.407 [-0.020, +0.854] | -3.687 [-5.176, -2.173] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-monet-u650874.json) |
| 650,874 / dimension_small | +3.237 [+2.871, +3.615] | +4.888 [+4.266, +5.496] | +0.973 [+0.482, +1.437] | -10.840 [-12.451, -9.204] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-monet-u650874.json) |
| 650,874 / dimension_medium | +3.501 [+3.131, +3.890] | +4.961 [+4.375, +5.549] | +0.775 [+0.329, +1.250] | -10.254 [-11.915, -8.545] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-monet-u650874.json) |
| 650,874 / width_dimension_interaction | +0.264 [-0.228, +0.786] | +0.073 [-0.723, +0.886] | -0.199 [-0.835, +0.462] | +0.586 [-1.685, +2.906] | [All features and source regions](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-factorial-monet-u650874.json) |

| Clean references / target / contrast | B15 change, pp [95% CI] | B250 | B2000 | Evidence |
|---|---|---|---|---|
| 1,000,000 / current / width_2d | +1.367 [+0.651, +2.123] | +3.757 [+2.695, +4.883] | +0.677 [-0.150, +1.550] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r1000000.json) |
| 1,000,000 / current / width_3d | +2.116 [+1.309, +2.878] | +3.307 [+2.259, +4.434] | +0.573 [-0.313, +1.439] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r1000000.json) |
| 1,000,000 / current / dimension_small | +3.092 [+2.344, +3.854] | +4.245 [+3.073, +5.404] | +0.391 [-0.560, +1.374] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r1000000.json) |
| 1,000,000 / current / dimension_medium | +3.841 [+3.014, +4.590] | +3.796 [+2.578, +5.013] | +0.286 [-0.612, +1.146] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r1000000.json) |
| 1,000,000 / current / width_dimension_interaction | +0.749 [-0.358, +1.764] | -0.449 [-1.869, +0.983] | -0.104 [-1.341, +1.081] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r1000000.json) |
| 1,000,000 / fixed_1m_targets / width_2d | +1.367 [+0.651, +2.123] | +3.757 [+2.695, +4.883] | +0.677 [-0.150, +1.550] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r1000000.json) |
| 1,000,000 / fixed_1m_targets / width_3d | +2.116 [+1.309, +2.878] | +3.307 [+2.259, +4.434] | +0.573 [-0.313, +1.439] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r1000000.json) |
| 1,000,000 / fixed_1m_targets / dimension_small | +3.092 [+2.344, +3.854] | +4.245 [+3.073, +5.404] | +0.391 [-0.560, +1.374] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r1000000.json) |
| 1,000,000 / fixed_1m_targets / dimension_medium | +3.841 [+3.014, +4.590] | +3.796 [+2.578, +5.013] | +0.286 [-0.612, +1.146] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r1000000.json) |
| 1,000,000 / fixed_1m_targets / width_dimension_interaction | +0.749 [-0.358, +1.764] | -0.449 [-1.869, +0.983] | -0.104 [-1.341, +1.081] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r1000000.json) |
| 4,000,000 / current / width_2d | +0.443 [-0.007, +0.879] | +3.906 [+2.611, +5.326] | +2.181 [+1.217, +3.210] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r4000000.json) |
| 4,000,000 / current / width_3d | +0.736 [+0.169, +1.270] | +4.961 [+3.828, +6.198] | +1.901 [+0.944, +2.904] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r4000000.json) |
| 4,000,000 / current / dimension_small | +2.168 [+1.634, +2.702] | +5.625 [+4.421, +6.882] | +2.930 [+1.816, +4.010] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r4000000.json) |
| 4,000,000 / current / dimension_medium | +2.461 [+1.927, +2.995] | +6.680 [+5.377, +7.917] | +2.650 [+1.595, +3.691] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r4000000.json) |
| 4,000,000 / current / width_dimension_interaction | +0.293 [-0.456, +0.996] | +1.055 [-0.716, +2.787] | -0.280 [-1.641, +1.055] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r4000000.json) |
| 4,000,000 / fixed_1m_targets / width_2d | +0.430 [+0.085, +0.807] | +2.721 [+1.530, +3.881] | +2.402 [+1.465, +3.431] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r4000000.json) |
| 4,000,000 / fixed_1m_targets / width_3d | +0.345 [-0.085, +0.749] | +4.277 [+3.203, +5.410] | +2.298 [+1.347, +3.301] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r4000000.json) |
| 4,000,000 / fixed_1m_targets / dimension_small | +1.250 [+0.820, +1.667] | +5.169 [+4.010, +6.263] | +2.995 [+1.914, +4.095] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r4000000.json) |
| 4,000,000 / fixed_1m_targets / dimension_medium | +1.165 [+0.775, +1.550] | +6.725 [+5.547, +7.819] | +2.891 [+1.784, +3.959] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r4000000.json) |
| 4,000,000 / fixed_1m_targets / width_dimension_interaction | -0.085 [-0.671, +0.475] | +1.556 [-0.013, +3.080] | -0.104 [-1.400, +1.191] | [Full density factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-density-factorial-monet-r4000000.json) |

[Broad geometry, five neighborhood scales, paired interactions and same-dimensional frame movement](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/capacity-geometry-monet.json). Existing control measurements are reused with exact ID/value checks; only the new map is measured.


Individual endpoint profiles retain absolute recovery and uncertainty, six budgets, zero fractions, inverse-budget reachability/tails, source excess, source-region cohorts and collisions:

- [monet, 323,102 updates](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/scores/monet-A4000000-w2048-d3-s42-u323102.json)
- [monet, 650,874 updates](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/scores/monet-A4000000-w2048-d3-s42-u650874.json)

## OpenAlex interpretation

At650,874 common-schedule updates, widening the3D network improves clean1M B15 by1.377pp [1.107,1.650], B250 by3.866pp [3.343,4.386], and B2000 by0.757pp [0.234,1.265]. B15 rises from4.757% to6.134%; broad gains do not imply that fine detail is solved. The width/dimension interaction is positive at B15 (+0.626pp [0.309,0.955]), unresolved at B250, and negative at B2000. This is a scale-dependent interaction, not an unrestricted amplification of3D by width.

At4M clean references on the separate1,024-query density role, the3D width gain remains positive: B15+0.521pp [0.163,0.892], B250+4.154pp [3.053,5.299], B2000+2.682pp [1.529,3.874]. It also helps the original1M targets under the larger competition. Absolute B15 is nevertheless2.669%, and72.656% of queries recover no source15 neighbor among their first15 map neighbors. This extends the measured operating profile; it does not establish reliable fine recovery at the full corpus.

The separate16,384-point geometry panel shows a broader tradeoff. The3D width change has unresolved RNX effects at all five measured scales; at4,096 neighbors, continuity falls0.489pp [0.258,0.721]. The similarity-aligned width-version displacement is0.467map RMS on the held-out alignment role. These are changes between fitted map versions, not drift caused by later arrivals. More recovered nearest neighbors does not establish improved geometry at every scale.

The wider model has12,597,763 parameters versus3,546,371. Its recorded fit took10,348s versus4,050s for the smaller3D model, about2.56 times as long on this shared workstation; these are observed costs, not isolated hardware benchmarks. Broad geometry and movement remain linked above. This paragraph concerns OpenAlex; the separate MONET comparison is required for a cross-space interpretation.


## MONET interpretation

At 650,874 updates, widening the 3D network improves primary one-million-reference B15 by 1.852pp [1.499,2.214] and B250 by 3.050pp [2.539,3.563]. B2000 changes +0.407pp [−0.020,0.854], unresolved. The width/dimension interaction is unresolved at all three budgets at this final horizon, despite positive B15/B250 interaction at the earlier checkpoint. That limits a claim that width generally amplifies the benefit of 3D.

At four million clean references on the separate density role, width within 3D improves current-target B15 by 0.736pp [0.169,1.270], B250 by 4.961pp [3.828,6.198] and B2000 by 1.901pp [0.944,2.904]. The original one-million-target B15 effect remains unresolved (+0.345pp [−0.085,0.749]); its B250 and B2000 effects are positive. Absolute wide3D recovery is 6.309% / 45.059% / 80.033% at B15/B250/B2000, with 52.148% of queries recovering no source15 neighbor at B15. Relative gains still leave substantial fine-detail failure.

The broad panel exposes a cost in geometry: at 4,096 neighbors, widening 3D lowers RNX by 1.001pp [0.641,1.363], trustworthiness by 0.758pp [0.498,1.018] and continuity by 0.359pp [0.139,0.575]. Continuity also falls at 1,024 neighbors. Similarity-aligned displacement between the two width versions is 0.783 map RMS. These version changes are separate from arrival invariance. The wider fit took 10,352s versus 4,073s for the smaller 3D model, about 2.54 times as long.

Across both datasets, wider 3D improves tight and intermediate recovery at the measured populations while increasing fit cost and exposing broader structural losses. This supports a measured capacity/detail tradeoff, not uniform improvement of the map. Hierarchy, local geometry and arrival-rule studies remain independent ways to investigate the remaining limits. Full-population width claims require the separately linked completed profiles; a cost-limited full projection remains unresolved.


Validity, mechanism, utility and promotion remain separate. The original useful-effect and harm margins are unchanged. A failed cost gate, unfinished fit or inconclusive interval remains unresolved. Promotion is not assessed; neither a negative interaction nor a failed usefulness margin rejects an entire technique family.
