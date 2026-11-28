# Does wider3D help at the largest unseen populations?

[Scientific plan](capacity-full-corpus-plan.md) · [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/capacity-full-corpus-v1.json) · [Width/dimension at1M/4M](capacity-dimension.md) · [Resources](resource-accounting.md)

The four fitted models stay unchanged. Two existing2D profiles and the existing smaller3D profile supply each full-population control. Only the width2048/native3D coordinates and scores are new. The clean population excludes the frozen union of proposed training and query families; the serving population may include fitted records. These populations answer different questions and are never pooled.

Both use the same1,024 exposed density-development query families, canonical CPU-FP32 coordinates and inherited CPU-FP64 source truth. Current nearest neighbors and original1M targets remain separate. Conditional family intervals describe these fixed models and queries, with no fit/draw replication, fresh confirmation or simultaneous inference.

New-stage bounds:104.211 CPU-core hours,0 GPU-stage hours and1.39GiB. Complete enrolled CPU forecast at admission:227.666/232 hours before the8-hour closeout reserve. Post-capacity storage forecast:5.679/6GiB. Both wide-fit archives must finish first. Projection and individual score gates use timing only; a resource-limited cell remains unresolved.

## MONET

The original sparse-prefix forecast remains cost-limited and its seven unstarted stages remain retired. A separately registered early/middle/late stream diagnostic predicts14814.0s,within the unchanged21,600s bound. A new execution now uses the same scientific models/roles/scoring with complete reservations. [Cost hypothesis and retained original history](full-monet-cost-diagnostic.md) · [Timing evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-timing-v1.json). The tables below show the successor’s gates and eventual outcomes.

Full eligible clean population:69,722,800; full eligible serving population:92,722,800. These are the actual frozen eligible counts, not the raw corpus size.

| Cost decision | Forecast, seconds | Stage bound, seconds | State |
|---|---|---|---|
| projection | 14814.0 | 21,600 | [admitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/projection-cost.json) |
| clean | 8919.4 | 11,000 | [admitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/clean-cost.json) |
| serving | 9643.8 | 11,000 | [admitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/serving-cost.json) |

[Full source-stream identity, all-query/all4M overlap parity and finite-coordinate validation](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/verified.json) passed. The old smaller3D coordinate cache remains retired; its retained manifest and scores supply the needed evidence.

| Population / model | B15 recovery, % | B250, % | B2000, % | Zero-B15, % | Evidence |
|---|---|---|---|---|---|
| clean / wide3D | 1.380 | 11.432 | 39.661 | 84.473 | [Absolute intervals, six budgets, tails, coverage, density and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/density-scores/monet-A4000000-w2048-d3-s42-clean-r69722800.json) |
| serving / wide3D | 1.276 | 9.915 | 35.378 | 85.938 | [Absolute intervals, six budgets, tails, coverage, density and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/density-scores/monet-A4000000-w2048-d3-s42-serving-r92722800.json) |

| Population / target / contrast | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |
|---|---|---|---|---|---|
| clean / current / width_2d | +0.013 [-0.143, +0.163] | +0.892 [+0.221, +1.589] | +2.962 [+1.686, +4.330] | -0.293 [-2.246, +1.562] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/clean-factorial.json) |
| clean / current / width_3d | +0.273 [+0.026, +0.521] | +1.751 [+0.970, +2.520] | +4.479 [+3.209, +5.801] | -2.246 [-4.883, +0.488] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/clean-factorial.json) |
| clean / current / dimension_small | +0.677 [+0.475, +0.905] | +3.848 [+3.060, +4.629] | +6.960 [+5.703, +8.346] | -7.617 [-10.059, -5.371] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/clean-factorial.json) |
| clean / current / dimension_medium | +0.937 [+0.729, +1.165] | +4.707 [+3.932, +5.488] | +8.477 [+7.012, +9.792] | -9.570 [-11.914, -7.129] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/clean-factorial.json) |
| clean / current / width_dimension_interaction | +0.260 [-0.033, +0.547] | +0.859 [-0.208, +1.862] | +1.517 [-0.280, +3.282] | -1.953 [-5.273, +1.272] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/clean-factorial.json) |
| clean / fixed_1m_targets / width_2d | +0.085 [+0.013, +0.156] | +0.339 [-0.020, +0.710] | +1.849 [+0.898, +2.806] | -1.074 [-2.051, -0.098] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/clean-factorial.json) |
| clean / fixed_1m_targets / width_3d | -0.000 [-0.098, +0.098] | +0.469 [+0.046, +0.866] | +3.242 [+2.233, +4.251] | +0.000 [-1.465, +1.465] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/clean-factorial.json) |
| clean / fixed_1m_targets / dimension_small | +0.117 [+0.046, +0.195] | +1.146 [+0.736, +1.549] | +4.577 [+3.646, +5.534] | -1.758 [-2.930, -0.684] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/clean-factorial.json) |
| clean / fixed_1m_targets / dimension_medium | +0.033 [-0.052, +0.124] | +1.276 [+0.898, +1.667] | +5.970 [+4.941, +6.979] | -0.684 [-2.051, +0.586] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/clean-factorial.json) |
| clean / fixed_1m_targets / width_dimension_interaction | -0.085 [-0.202, +0.033] | +0.130 [-0.417, +0.690] | +1.393 [-0.052, +2.715] | +1.074 [-0.684, +2.734] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/clean-factorial.json) |
| serving / current / width_2d | +0.065 [-0.078, +0.208] | +0.742 [+0.124, +1.354] | +2.923 [+1.686, +4.186] | -0.391 [-1.953, +1.270] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/serving-factorial.json) |
| serving / current / width_3d | +0.260 [+0.013, +0.508] | +1.465 [+0.657, +2.207] | +4.277 [+2.956, +5.645] | -1.855 [-4.492, +0.781] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/serving-factorial.json) |
| serving / current / dimension_small | +0.710 [+0.521, +0.899] | +3.568 [+2.793, +4.303] | +7.253 [+5.989, +8.594] | -8.008 [-10.156, -5.859] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/serving-factorial.json) |
| serving / current / dimension_medium | +0.905 [+0.690, +1.139] | +4.290 [+3.574, +5.059] | +8.607 [+7.233, +9.883] | -9.473 [-11.719, -7.224] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/serving-factorial.json) |
| serving / current / width_dimension_interaction | +0.195 [-0.078, +0.449] | +0.723 [-0.280, +1.686] | +1.354 [-0.462, +3.106] | -1.465 [-4.395, +1.562] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/serving-factorial.json) |
| serving / fixed_1m_targets / width_2d | -0.039 [-0.130, +0.052] | +0.169 [-0.130, +0.475] | +2.487 [+1.634, +3.301] | +0.488 [-0.684, +1.758] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/serving-factorial.json) |
| serving / fixed_1m_targets / width_3d | +0.111 [+0.020, +0.208] | +0.286 [-0.085, +0.664] | +2.344 [+1.465, +3.184] | -1.758 [-3.127, -0.488] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/serving-factorial.json) |
| serving / fixed_1m_targets / dimension_small | -0.033 [-0.117, +0.052] | +0.879 [+0.553, +1.211] | +3.737 [+2.910, +4.518] | +0.391 [-0.781, +1.562] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/serving-factorial.json) |
| serving / fixed_1m_targets / dimension_medium | +0.117 [+0.026, +0.215] | +0.996 [+0.645, +1.367] | +3.594 [+2.728, +4.486] | -1.855 [-3.320, -0.586] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/serving-factorial.json) |
| serving / fixed_1m_targets / width_dimension_interaction | +0.150 [+0.026, +0.280] | +0.117 [-0.371, +0.592] | -0.143 [-1.361, +1.035] | -2.246 [-4.102, -0.486] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/serving-factorial.json) |


| Clean density change / wide3D target | B15 change, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| 1,000,000→69,722,800 / current | -12.799 [-13.711, -11.875] | -55.182 [-56.966, -53.509] | -46.159 [-48.021, -44.453] |
| 4,000,000→69,722,800 / current | -4.928 [-5.443, -4.427] | -33.626 [-35.130, -32.044] | -40.371 [-42.187, -38.854] |
| 1,000,000→69,722,800 / fixed_1m_targets | -13.997 [-14.902, -13.060] | -62.884 [-64.655, -61.139] | -62.507 [-64.141, -61.016] |
| 4,000,000→69,722,800 / fixed_1m_targets | -3.691 [-4.076, -3.314] | -34.388 [-35.899, -32.793] | -53.587 [-55.130, -52.083] |

[All four model trajectories and fixed-target monotonicity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/monet/stream-execution-v2/clean-density-response.json). Original targets can only lose recovery at fixed candidate budgets as competitors are added; current targets and corpus-fraction budgets change their estimand.

## OpenAlex

Full eligible clean population:6,275,644; full eligible serving population:18,275,644. These are the actual frozen eligible counts, not the raw corpus size.

| Cost decision | Forecast, seconds | Stage bound, seconds | State |
|---|---|---|---|
| projection | 2663.9 | 3,000 | [admitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/projection-cost.json) |
| clean | 1426.1 | 2,400 | [admitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/clean-cost.json) |
| serving | 3961.9 | 5,000 | [admitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/serving-cost.json) |

[Full source-stream identity, all-query/all4M overlap parity and finite-coordinate validation](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/verified.json) passed. The old smaller3D coordinate cache remains retired; its retained manifest and scores supply the needed evidence.

| Population / model | B15 recovery, % | B250, % | B2000, % | Zero-B15, % | Evidence |
|---|---|---|---|---|---|
| clean / wide3D | 2.057 | 19.043 | 49.824 | 77.637 | [Absolute intervals, six budgets, tails, coverage, density and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/density-scores/openalex-A4000000-w2048-d3-s42-clean-r6275644.json) |
| serving / wide3D | 1.035 | 10.768 | 37.357 | 88.184 | [Absolute intervals, six budgets, tails, coverage, density and source cohorts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/density-scores/openalex-A4000000-w2048-d3-s42-serving-r18275644.json) |

| Population / target / contrast | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |
|---|---|---|---|---|---|
| clean / current / width_2d | +0.423 [+0.209, +0.638] | +3.181 [+2.296, +4.096] | +4.196 [+2.810, +5.498] | -4.395 [-6.738, -1.953] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/clean-factorial.json) |
| clean / current / width_3d | +0.443 [+0.143, +0.768] | +3.529 [+2.552, +4.505] | +3.385 [+2.188, +4.623] | -3.809 [-6.738, -0.781] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/clean-factorial.json) |
| clean / current / dimension_small | +1.003 [+0.755, +1.244] | +6.504 [+5.553, +7.441] | +7.773 [+6.393, +9.121] | -10.645 [-13.379, -8.005] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/clean-factorial.json) |
| clean / current / dimension_medium | +1.022 [+0.729, +1.321] | +6.851 [+5.787, +7.932] | +6.962 [+5.582, +8.402] | -10.059 [-12.988, -7.227] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/clean-factorial.json) |
| clean / current / width_dimension_interaction | +0.019 [-0.339, +0.397] | +0.347 [-0.924, +1.620] | -0.811 [-2.563, +0.963] | +0.586 [-3.125, +4.297] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/clean-factorial.json) |
| clean / fixed_1m_targets / width_2d | +0.111 [-0.065, +0.287] | +1.534 [+0.876, +2.172] | +3.497 [+2.449, +4.577] | -1.465 [-3.711, +0.686] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/clean-factorial.json) |
| clean / fixed_1m_targets / width_3d | +0.371 [+0.124, +0.612] | +2.786 [+1.973, +3.561] | +3.451 [+2.441, +4.492] | -4.004 [-6.934, -1.074] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/clean-factorial.json) |
| clean / fixed_1m_targets / dimension_small | +0.365 [+0.163, +0.553] | +3.822 [+3.079, +4.596] | +5.964 [+4.837, +7.129] | -4.883 [-7.229, -2.344] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/clean-factorial.json) |
| clean / fixed_1m_targets / dimension_medium | +0.625 [+0.410, +0.859] | +5.074 [+4.284, +5.875] | +5.917 [+4.809, +7.114] | -7.422 [-10.254, -4.688] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/clean-factorial.json) |
| clean / fixed_1m_targets / width_dimension_interaction | +0.260 [-0.046, +0.579] | +1.253 [+0.328, +2.216] | -0.047 [-1.461, +1.465] | -2.539 [-6.250, +1.172] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/clean-factorial.json) |
| serving / current / width_2d | +0.098 [-0.039, +0.228] | +1.473 [+0.868, +2.085] | +4.920 [+3.651, +6.166] | -1.172 [-3.027, +0.684] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/serving-factorial.json) |
| serving / current / width_3d | +0.065 [-0.137, +0.286] | +1.764 [+0.918, +2.598] | +4.935 [+3.659, +6.257] | +0.488 [-2.051, +3.027] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/serving-factorial.json) |
| serving / current / dimension_small | +0.645 [+0.462, +0.833] | +4.564 [+3.828, +5.313] | +9.258 [+8.034, +10.514] | -7.812 [-10.156, -5.564] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/serving-factorial.json) |
| serving / current / dimension_medium | +0.612 [+0.417, +0.814] | +4.855 [+4.040, +5.701] | +9.273 [+7.850, +10.674] | -6.152 [-8.398, -3.906] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/serving-factorial.json) |
| serving / current / width_dimension_interaction | -0.033 [-0.280, +0.221] | +0.292 [-0.706, +1.298] | +0.015 [-1.700, +1.737] | +1.660 [-1.367, +4.785] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/serving-factorial.json) |
| serving / fixed_1m_targets / width_2d | -0.013 [-0.111, +0.091] | +0.164 [-0.226, +0.536] | +3.070 [+2.115, +4.082] | +0.098 [-1.270, +1.367] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/serving-factorial.json) |
| serving / fixed_1m_targets / width_3d | +0.065 [-0.059, +0.189] | +1.133 [+0.625, +1.621] | +4.251 [+3.333, +5.247] | -1.172 [-2.930, +0.586] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/serving-factorial.json) |
| serving / fixed_1m_targets / dimension_small | +0.143 [+0.032, +0.254] | +1.829 [+1.380, +2.292] | +5.573 [+4.570, +6.563] | -2.051 [-3.516, -0.488] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/serving-factorial.json) |
| serving / fixed_1m_targets / dimension_medium | +0.221 [+0.104, +0.338] | +2.799 [+2.291, +3.281] | +6.755 [+5.732, +7.786] | -3.320 [-4.983, -1.660] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/serving-factorial.json) |
| serving / fixed_1m_targets / width_dimension_interaction | +0.078 [-0.078, +0.241] | +0.969 [+0.370, +1.537] | +1.182 [-0.081, +2.458] | -1.270 [-3.418, +0.977] | [Paired factorial](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/serving-factorial.json) |


| Clean density change / wide3D target | B15 change, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| 1,000,000→6,275,644 / current | -4.023 [-4.570, -3.483] | -18.509 [-19.759, -17.213] | -13.411 [-14.772, -12.031] |
| 4,000,000→6,275,644 / current | -0.612 [-0.846, -0.378] | -4.382 [-4.974, -3.834] | -4.440 [-5.137, -3.763] |
| 1,000,000→6,275,644 / fixed_1m_targets | -4.831 [-5.352, -4.310] | -24.232 [-25.456, -22.988] | -22.201 [-23.346, -20.996] |
| 4,000,000→6,275,644 / fixed_1m_targets | -0.495 [-0.618, -0.371] | -4.596 [-4.987, -4.180] | -6.432 [-6.895, -5.977] |

[All four model trajectories and fixed-target monotonicity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/capacity-full-corpus/openalex/clean-density-response.json). Original targets can only lose recovery at fixed candidate budgets as competitors are added; current targets and corpus-fraction budgets change their estimand.

Validity, mechanism, utility and promotion remain separate. Full eligible density is measured only when its projection, identity checks and score complete. Timing gates and all original scientific margins stay fixed. An unfinished or cost-limited comparison is unresolved, and budget exhaustion does not reject model width or native3D.
