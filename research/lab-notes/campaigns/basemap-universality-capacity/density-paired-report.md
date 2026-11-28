# Does the capacity or support benefit persist under density?

Updated 2026-10-29T13:03:21.536557+00:00. [Campaign](README.md) · [Density endpoint profiles](density-report.md) · [Register](register.md)

**4/4 complete space/policy ladders.** These paired analyses reuse all four full-horizon2D maps, every frozen reference tier and the same1,024 development-density queries. They add no fits, projection or source search. Partial density outcomes had already been exposed when this interpretation was registered, so the results remain exploratory.

Current-neighbor recovery uses the source15 targets recomputed at each reference density. Fixed-target recovery instead follows the original1M source neighbors among increasingly many competitors. These answer different questions. The clean ladder excludes the entire reserved training-family union; the serving ladder permits training members. The two populations remain separate.

All comparisons use the same qualified CPU projection/source-truth arithmetic. Each ladder verifies query pairing and exact within-tier targets. Fixed-target B15/250/2000 must not improve as nested competitors are added; inverse candidate requirements must not decrease. Fractional candidate budgets grow with population and are not subject to that monotonic rule.

## Monet / clean

![Paired density effects](figures/density-paired-monet-clean.svg)

All entries below are paired changes at the largest eligible tier, with95% query-family intervals. Recovery and zero fractions use percentage points; mean inverse90% requirement uses candidate counts. These are mean changes, not paired changes in tail quantiles.

| Target readout / contrast | B15 change [CI] | B250 change [CI] | B2000 change [CI] | Zero at B250 change [CI] | Mean inverse90% change [CI] |
|---|---|---|---|---|---|
| current / width_at_1m | +0.111 [-0.039, +0.260] | +1.237 [+0.638, +1.829] | +2.891 [+1.595, +4.245] | -2.734 [-6.348, +0.977] | -337480.958 [-786982.526, +112388.637] |
| current / width_at_4m | +0.013 [-0.143, +0.163] | +0.892 [+0.221, +1.589] | +2.962 [+1.686, +4.330] | -2.930 [-6.348, +0.391] | -122371.054 [-480305.383, +279756.563] |
| current / support_at_1024 | +0.046 [-0.111, +0.195] | +0.703 [+0.084, +1.361] | +1.549 [+0.189, +2.910] | -1.660 [-5.078, +1.855] | -479697.566 [-988276.082, -18947.066] |
| current / support_at_2048 | -0.052 [-0.215, +0.098] | +0.358 [-0.352, +1.075] | +1.621 [+0.299, +2.975] | -1.855 [-5.371, +1.758] | -264587.662 [-682841.405, +152353.521] |
| current / width_support_interaction | -0.098 [-0.319, +0.117] | -0.345 [-1.276, +0.573] | +0.072 [-1.784, +1.901] | -0.195 [-5.081, +4.785] | +215109.904 [-322237.115, +790728.148] |
| fixed_1m_targets / width_at_1m | +0.085 [-0.000, +0.176] | +0.260 [-0.091, +0.619] | +2.129 [+1.159, +3.105] | +0.098 [-3.027, +3.320] | -357519.614 [-835165.723, +128259.004] |
| fixed_1m_targets / width_at_4m | +0.085 [+0.013, +0.156] | +0.339 [-0.020, +0.710] | +1.849 [+0.898, +2.806] | -1.855 [-5.273, +1.565] | -297125.465 [-742872.369, +170378.572] |
| fixed_1m_targets / support_at_1024 | -0.046 [-0.111, +0.020] | -0.182 [-0.521, +0.176] | -0.371 [-1.335, +0.619] | +1.172 [-2.344, +4.395] | -333761.076 [-910942.881, +174817.836] |
| fixed_1m_targets / support_at_2048 | -0.046 [-0.143, +0.052] | -0.104 [-0.469, +0.260] | -0.651 [-1.615, +0.352] | -0.781 [-3.909, +2.441] | -273366.927 [-742763.188, +200612.344] |
| fixed_1m_targets / width_support_interaction | +0.000 [-0.124, +0.124] | +0.078 [-0.404, +0.580] | -0.280 [-1.634, +1.107] | -1.953 [-6.448, +2.930] | +60394.149 [-551519.321, +722921.492] |

The next table asks how the same benefit changed from1M competitors to the largest tier. A negative entry means that this specific mean benefit is smaller at greater density; it does not imply that the larger model or support policy is worse in absolute terms.

| Target readout / change of contrast | B15 change of effect (pp) [CI] | B250 change of effect (pp) [CI] | B2000 change of effect (pp) [CI] |
|---|---|---|---|
| current / width_at_1m | -0.736 [-1.458, +0.000] | -0.833 [-2.148, +0.462] | +2.832 [+1.159, +4.408] |
| current / width_at_4m | -1.354 [-2.097, -0.605] | -2.865 [-4.134, -1.615] | +2.285 [+0.755, +3.854] |
| current / support_at_1024 | +0.462 [-0.286, +1.166] | +0.098 [-1.296, +1.484] | -1.126 [-2.761, +0.554] |
| current / support_at_2048 | -0.156 [-0.905, +0.547] | -1.934 [-3.412, -0.475] | -1.673 [-3.282, +0.020] |
| fixed_1m_targets / width_at_1m | -0.762 [-1.491, -0.039] | -1.810 [-3.054, -0.534] | +2.070 [+0.586, +3.458] |
| fixed_1m_targets / width_at_4m | -1.283 [-2.038, -0.560] | -3.418 [-4.583, -2.343] | +1.172 [-0.091, +2.324] |
| fixed_1m_targets / support_at_1024 | +0.371 [-0.358, +1.074] | -0.788 [-2.136, +0.488] | -3.047 [-4.557, -1.595] |
| fixed_1m_targets / support_at_2048 | -0.150 [-0.885, +0.534] | -2.396 [-3.822, -1.094] | -3.945 [-5.261, -2.506] |

Eligible tiers: 1,000,000, 4,000,000, 16,000,000, 69,722,800. All per-model density changes, all six budgets, zero rates, mean inverse targets and source-distance severity changes remain in [the immutable result](/data2/latent-basemap-research/universality-capacity-20261028/reports/density-paired-monet-clean-v1.json) (gsv). Endpoint tails, coverage, collisions, inverse quantiles and actual costs remain in the linked source profiles.

## Monet / serving

![Paired density effects](figures/density-paired-monet-serving.svg)

All entries below are paired changes at the largest eligible tier, with95% query-family intervals. Recovery and zero fractions use percentage points; mean inverse90% requirement uses candidate counts. These are mean changes, not paired changes in tail quantiles.

| Target readout / contrast | B15 change [CI] | B250 change [CI] | B2000 change [CI] | Zero at B250 change [CI] | Mean inverse90% change [CI] |
|---|---|---|---|---|---|
| current / width_at_1m | +0.169 [+0.046, +0.293] | +1.120 [+0.547, +1.693] | +2.637 [+1.380, +3.880] | -6.934 [-10.647, -3.320] | -385156.556 [-948956.294, +184116.884] |
| current / width_at_4m | +0.065 [-0.078, +0.208] | +0.742 [+0.124, +1.354] | +2.923 [+1.686, +4.186] | -3.711 [-7.227, -0.098] | +52757.239 [-518483.161, +662703.196] |
| current / support_at_1024 | +0.052 [-0.065, +0.169] | +0.749 [+0.150, +1.374] | +1.328 [+0.013, +2.630] | -2.441 [-6.152, +1.172] | -736814.079 [-1471410.124, -114369.994] |
| current / support_at_2048 | -0.052 [-0.195, +0.091] | +0.371 [-0.221, +1.022] | +1.615 [+0.312, +2.943] | +0.781 [-2.734, +4.395] | -298900.284 [-888436.398, +265404.635] |
| current / width_support_interaction | -0.104 [-0.293, +0.078] | -0.378 [-1.270, +0.475] | +0.286 [-1.459, +2.012] | +3.223 [-1.663, +8.594] | +437913.795 [-333197.965, +1257622.975] |
| fixed_1m_targets / width_at_1m | +0.039 [-0.033, +0.111] | +0.345 [+0.039, +0.658] | +1.712 [+0.879, +2.520] | -2.539 [-5.471, +0.391] | -482159.666 [-1111787.373, +162387.024] |
| fixed_1m_targets / width_at_4m | -0.039 [-0.130, +0.052] | +0.169 [-0.130, +0.475] | +2.487 [+1.634, +3.301] | -0.684 [-3.713, +2.441] | +24317.564 [-570190.417, +621700.713] |
| fixed_1m_targets / support_at_1024 | +0.065 [-0.013, +0.150] | +0.065 [-0.234, +0.365] | -0.632 [-1.458, +0.286] | +0.098 [-3.125, +3.223] | -682530.793 [-1390973.486, -10590.898] |
| fixed_1m_targets / support_at_2048 | -0.013 [-0.091, +0.072] | -0.111 [-0.430, +0.182] | +0.143 [-0.723, +0.996] | +1.953 [-0.879, +5.273] | -176053.562 [-836424.479, +498146.900] |
| fixed_1m_targets / width_support_interaction | -0.078 [-0.189, +0.039] | -0.176 [-0.593, +0.241] | +0.775 [-0.391, +1.966] | +1.855 [-2.346, +6.155] | +506477.230 [-326124.022, +1334023.039] |

The next table asks how the same benefit changed from1M competitors to the largest tier. A negative entry means that this specific mean benefit is smaller at greater density; it does not imply that the larger model or support policy is worse in absolute terms.

| Target readout / change of contrast | B15 change of effect (pp) [CI] | B250 change of effect (pp) [CI] | B2000 change of effect (pp) [CI] |
|---|---|---|---|
| current / width_at_1m | -1.413 [-2.090, -0.762] | -0.339 [-1.608, +0.964] | +2.422 [+0.820, +3.958] |
| current / width_at_4m | -1.888 [-2.565, -1.224] | -2.715 [-3.906, -1.458] | +2.279 [+0.827, +3.815] |
| current / support_at_1024 | +0.436 [-0.274, +1.094] | +0.488 [-0.860, +1.875] | -1.745 [-3.379, -0.156] |
| current / support_at_2048 | -0.039 [-0.755, +0.677] | -1.888 [-3.269, -0.481] | -1.888 [-3.477, -0.260] |
| fixed_1m_targets / width_at_1m | -1.543 [-2.220, -0.892] | -1.113 [-2.383, +0.150] | +1.497 [+0.163, +2.786] |
| fixed_1m_targets / width_at_4m | -1.992 [-2.643, -1.308] | -3.288 [-4.440, -2.135] | +1.842 [+0.709, +2.969] |
| fixed_1m_targets / support_at_1024 | +0.449 [-0.261, +1.120] | -0.195 [-1.524, +1.074] | -3.704 [-5.000, -2.396] |
| fixed_1m_targets / support_at_2048 | +0.000 [-0.697, +0.710] | -2.370 [-3.783, -1.061] | -3.359 [-4.622, -2.076] |

Eligible tiers: 1,000,000, 4,000,000, 16,000,000, 92,722,800. All per-model density changes, all six budgets, zero rates, mean inverse targets and source-distance severity changes remain in [the immutable result](/data2/latent-basemap-research/universality-capacity-20261028/reports/density-paired-monet-serving-v1.json) (gsv). Endpoint tails, coverage, collisions, inverse quantiles and actual costs remain in the linked source profiles.

## Openalex / clean

![Paired density effects](figures/density-paired-openalex-clean.svg)

All entries below are paired changes at the largest eligible tier, with95% query-family intervals. Recovery and zero fractions use percentage points; mean inverse90% requirement uses candidate counts. These are mean changes, not paired changes in tail quantiles.

| Target readout / contrast | B15 change [CI] | B250 change [CI] | B2000 change [CI] | Zero at B250 change [CI] | Mean inverse90% change [CI] |
|---|---|---|---|---|---|
| current / width_at_1m | +0.156 [-0.026, +0.345] | +0.736 [-0.046, +1.530] | +2.331 [+1.068, +3.646] | -1.953 [-5.469, +1.758] | -60860.462 [-116303.872, -7835.340] |
| current / width_at_4m | +0.423 [+0.209, +0.638] | +3.181 [+2.296, +4.096] | +4.196 [+2.810, +5.498] | -4.980 [-8.398, -1.562] | -15880.501 [-68905.966, +39671.460] |
| current / support_at_1024 | +0.072 [-0.091, +0.241] | +0.840 [+0.104, +1.582] | +4.811 [+3.574, +6.133] | -6.250 [-9.766, -2.830] | -15669.836 [-77190.352, +46353.143] |
| current / support_at_2048 | +0.339 [+0.111, +0.573] | +3.285 [+2.448, +4.207] | +6.677 [+5.267, +8.063] | -9.277 [-12.598, -5.957] | +29310.125 [-8239.263, +68791.123] |
| current / width_support_interaction | +0.267 [-0.006, +0.534] | +2.446 [+1.320, +3.634] | +1.866 [+0.023, +3.585] | -3.027 [-7.812, +1.760] | +44979.961 [-26364.596, +114657.422] |
| fixed_1m_targets / width_at_1m | +0.130 [-0.007, +0.267] | +1.081 [+0.469, +1.693] | +2.090 [+0.976, +3.197] | -4.785 [-8.105, -1.270] | -76485.393 [-134937.826, -19706.278] |
| fixed_1m_targets / width_at_4m | +0.111 [-0.065, +0.287] | +1.534 [+0.876, +2.172] | +3.497 [+2.449, +4.577] | -3.320 [-6.836, +0.293] | -33322.217 [-91222.851, +24151.945] |
| fixed_1m_targets / support_at_1024 | +0.202 [+0.065, +0.345] | +1.003 [+0.417, +1.582] | +3.672 [+2.533, +4.850] | -8.594 [-11.917, -5.078] | +9661.187 [-52788.380, +73390.158] |
| fixed_1m_targets / support_at_2048 | +0.182 [+0.014, +0.345] | +1.456 [+0.785, +2.139] | +5.079 [+3.923, +6.181] | -7.129 [-10.647, -3.711] | +52824.362 [+9009.491, +101764.698] |
| fixed_1m_targets / width_support_interaction | -0.019 [-0.241, +0.190] | +0.453 [-0.403, +1.296] | +1.407 [-0.109, +2.873] | +1.465 [-3.323, +6.250] | +43163.176 [-29117.153, +116614.218] |

The next table asks how the same benefit changed from1M competitors to the largest tier. A negative entry means that this specific mean benefit is smaller at greater density; it does not imply that the larger model or support policy is worse in absolute terms.

| Target readout / change of contrast | B15 change of effect (pp) [CI] | B250 change of effect (pp) [CI] | B2000 change of effect (pp) [CI] |
|---|---|---|---|
| current / width_at_1m | -0.358 [-0.716, +0.007] | -1.660 [-2.695, -0.670] | +2.663 [+1.334, +3.946] |
| current / width_at_4m | -0.327 [-0.742, +0.098] | -0.457 [-1.503, +0.633] | +2.536 [+1.149, +3.796] |
| current / support_at_1024 | -0.436 [-0.775, -0.097] | -2.513 [-3.581, -1.491] | +1.302 [-0.000, +2.624] |
| current / support_at_2048 | -0.405 [-0.827, +0.033] | -1.309 [-2.312, -0.238] | +1.176 [-0.309, +2.644] |
| fixed_1m_targets / width_at_1m | -0.384 [-0.716, -0.039] | -1.315 [-2.324, -0.391] | +2.422 [+1.269, +3.574] |
| fixed_1m_targets / width_at_4m | -0.639 [-0.993, -0.273] | -2.104 [-3.046, -1.154] | +1.837 [+0.731, +2.936] |
| fixed_1m_targets / support_at_1024 | -0.306 [-0.625, +0.013] | -2.350 [-3.340, -1.374] | +0.163 [-1.029, +1.381] |
| fixed_1m_targets / support_at_2048 | -0.561 [-0.945, -0.177] | -3.139 [-4.080, -2.173] | -0.422 [-1.654, +0.736] |

Eligible tiers: 1,000,000, 4,000,000, 6,275,644. All per-model density changes, all six budgets, zero rates, mean inverse targets and source-distance severity changes remain in [the immutable result](/data2/latent-basemap-research/universality-capacity-20261028/reports/density-paired-openalex-clean-v1.json) (gsv). Endpoint tails, coverage, collisions, inverse quantiles and actual costs remain in the linked source profiles.

## Openalex / serving

![Paired density effects](figures/density-paired-openalex-serving.svg)

All entries below are paired changes at the largest eligible tier, with95% query-family intervals. Recovery and zero fractions use percentage points; mean inverse90% requirement uses candidate counts. These are mean changes, not paired changes in tail quantiles.

| Target readout / contrast | B15 change [CI] | B250 change [CI] | B2000 change [CI] | Zero at B250 change [CI] | Mean inverse90% change [CI] |
|---|---|---|---|---|---|
| current / width_at_1m | +0.059 [-0.052, +0.169] | +0.703 [+0.241, +1.185] | +1.973 [+0.749, +3.177] | -5.371 [-8.887, -1.855] | -175140.534 [-343459.665, -19279.447] |
| current / width_at_4m | +0.098 [-0.039, +0.228] | +1.473 [+0.868, +2.085] | +4.920 [+3.651, +6.166] | -5.176 [-8.594, -1.855] | +40732.083 [-122039.811, +208346.874] |
| current / support_at_1024 | +0.091 [-0.026, +0.208] | +0.996 [+0.521, +1.491] | +3.340 [+2.077, +4.623] | -7.812 [-11.230, -4.392] | -139908.823 [-319694.058, +26646.257] |
| current / support_at_2048 | +0.130 [-0.006, +0.261] | +1.766 [+1.185, +2.409] | +6.287 [+5.033, +7.572] | -7.617 [-10.938, -4.294] | +75963.794 [-51263.405, +198084.024] |
| current / width_support_interaction | +0.039 [-0.136, +0.208] | +0.770 [+0.034, +1.557] | +2.947 [+1.303, +4.590] | +0.195 [-4.395, +4.980] | +215872.617 [+10465.230, +420554.988] |
| fixed_1m_targets / width_at_1m | +0.013 [-0.065, +0.091] | +0.729 [+0.384, +1.087] | +2.227 [+1.282, +3.203] | -3.906 [-7.227, -0.776] | -267356.683 [-446571.944, -101619.424] |
| fixed_1m_targets / width_at_4m | -0.013 [-0.111, +0.091] | +0.164 [-0.226, +0.536] | +3.070 [+2.115, +4.082] | -2.832 [-5.957, +0.391] | -138384.035 [-311480.260, +25373.827] |
| fixed_1m_targets / support_at_1024 | +0.046 [-0.046, +0.143] | +0.677 [+0.326, +1.061] | +1.973 [+1.126, +2.852] | -3.711 [-7.031, -0.586] | +5378.617 [-179540.037, +191281.928] |
| fixed_1m_targets / support_at_2048 | +0.020 [-0.072, +0.111] | +0.112 [-0.306, +0.514] | +2.816 [+1.934, +3.776] | -2.637 [-5.762, +0.586] | +134351.265 [+10667.001, +265309.284] |
| fixed_1m_targets / width_support_interaction | -0.026 [-0.150, +0.104] | -0.566 [-1.086, -0.057] | +0.843 [-0.430, +2.093] | +1.074 [-3.225, +5.667] | +128972.647 [-78768.611, +334045.664] |

The next table asks how the same benefit changed from1M competitors to the largest tier. A negative entry means that this specific mean benefit is smaller at greater density; it does not imply that the larger model or support policy is worse in absolute terms.

| Target readout / change of contrast | B15 change of effect (pp) [CI] | B250 change of effect (pp) [CI] | B2000 change of effect (pp) [CI] |
|---|---|---|---|
| current / width_at_1m | -0.664 [-1.042, -0.299] | -1.693 [-2.722, -0.592] | +2.181 [+0.748, +3.574] |
| current / width_at_4m | -0.229 [-0.632, +0.194] | -2.178 [-3.277, -1.059] | +3.292 [+1.853, +4.653] |
| current / support_at_1024 | -0.638 [-1.022, -0.280] | -2.240 [-3.340, -1.146] | -0.156 [-1.576, +1.361] |
| current / support_at_2048 | -0.203 [-0.594, +0.227] | -2.725 [-3.837, -1.622] | +0.955 [-0.435, +2.387] |
| fixed_1m_targets / width_at_1m | -0.710 [-1.068, -0.378] | -1.667 [-2.728, -0.553] | +2.435 [+1.211, +3.646] |
| fixed_1m_targets / width_at_4m | -0.339 [-0.729, +0.065] | -3.487 [-4.533, -2.437] | +1.442 [+0.250, +2.640] |
| fixed_1m_targets / support_at_1024 | -0.684 [-1.074, -0.345] | -2.559 [-3.639, -1.478] | -1.523 [-2.748, -0.241] |
| fixed_1m_targets / support_at_2048 | -0.313 [-0.690, +0.098] | -4.379 [-5.410, -3.311] | -2.516 [-3.669, -1.338] |

Eligible tiers: 1,000,000, 4,000,000, 16,000,000, 18,275,644. All per-model density changes, all six budgets, zero rates, mean inverse targets and source-distance severity changes remain in [the immutable result](/data2/latent-basemap-research/universality-capacity-20261028/reports/density-paired-openalex-serving-v1.json) (gsv). Endpoint tails, coverage, collisions, inverse quantiles and actual costs remain in the linked source profiles.


Intervals resample query families jointly across paired models/tiers. They condition on fixed fitted models, the frozen query role and finite reference populations; they do not estimate fit/draw variation, reference uncertainty or simultaneous coverage. Source-distance excess uses each readout's declared target cutoff. No new acceptance threshold, model selection or promotion claim is introduced.

The independent native16D comparison now has a [cost-gated RAM evaluation](dimension-density-report.md), with explicit admitted and unexecuted tiers. Wider-map density remains unrun. A benefit on1M references does not establish that it survives the largest eligible population. [Costs and remaining plan](plan-coverage.md).
