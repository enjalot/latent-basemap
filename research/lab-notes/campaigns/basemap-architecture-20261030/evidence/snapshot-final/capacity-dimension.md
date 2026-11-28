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

Fit pending or running; no scientific outcome yet.

| Updates / paired contrast | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |
|---|---|---|---|---|---|

| Clean references / target / contrast | B15 change, pp [95% CI] | B250 | B2000 | Evidence |
|---|---|---|---|---|

Individual endpoint profiles retain absolute recovery and uncertainty, six budgets, zero fractions, inverse-budget reachability/tails, source excess, source-region cohorts and collisions:


Validity, mechanism, utility and promotion remain separate. The original useful-effect and harm margins are unchanged. A failed cost gate, unfinished fit or inconclusive interval remains unresolved. Promotion is not assessed; neither a negative interaction nor a failed usefulness margin rejects an entire technique family.
