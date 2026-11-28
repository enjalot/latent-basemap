# Do fixed overlapping training regions recover useful neighbors?

[Scientific plan](overlap-geometry-proposal.md) · [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-overlap-context-v1.json) · [Why visibility alone failed](overlap-gain-loss.md) · [Resource accounting](resource-accounting.md)

Each fixed chart now contains its owner region and all one-hop adjacent regions. The 2D overview, 16 owners and 65,536 unique training points stay fixed; the training points have about 336,000 context memberships in each dataset. Each point receives persistent coordinates in every declared context containing its owner. This is a reusable multi-chart map; raw distances are never compared across different charts.

The four controls use identical visible candidates and full source targets: unchanged overview coordinates; overview geometry inserted through expanded-context anchors; jointly fitted 2D context geometry with barycentric placement; and the same geometry with fixed attraction placement. The old shared-frame union is a system comparison, since geometry, anchors and the chart contract change together.

Full new bounds: 20.167 CPU-core hours, 2.267 GPU-stage hours and 0.370 GiB. Admission storage plus all reservations and closeout: 5.011/6 GiB.

Both datasets use 262,144 clean references, the existing 4,096 exposed development families and 1,024 calibration queries. All source preprocessing and exclusions are inherited. Conditional family intervals do not describe fit/draw variability or independent confirmation. More memberships mean more graph, fit and serving work; this is not an equal-compute comparison or evidence of learned scale sharing.

![Four matched overlap controls](figures/overlap-context.svg)

## OpenAlex

65,536 unique support points; 335,865 training memberships; 1,447,027 reference coordinate memberships. [Exact context roster](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-context-v1/prepare.json).

| Fixed map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Overview / one-hop union](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-context-v1/root.json) | 1.813 | 12.869 | 36.117 | 85.327 | 93.600 |
| [Overview / context anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-context-v1/root_anchor.json) | 2.142 | 17.515 | 46.105 | 81.714 | 93.600 |
| [Fitted context / barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-context-v1/bary.json) | 2.487 | 17.749 | 46.362 | 79.419 | 93.600 |
| [Fitted context / attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-context-v1/attraction.json) | 4.484 | 30.527 | 58.838 | 66.064 | 93.600 |

Each linked profile retains six budgets, absolute uncertainty, tails, excluded mass, inverse-budget unreachable fractions, source excess, chart density and boundary/window cohorts.

| Change | B15, pp [95% CI] | B250 | B2000 | Original margins |
|---|---|---|---|---|
| expanded_anchors | +0.329 [+0.213, +0.446] | +4.645 [+4.180, +5.106] | +9.989 [+9.383, +10.620] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| local_geometry | +0.345 [+0.192, +0.511] | +0.234 [-0.239, +0.733] | +0.257 [-0.417, +0.959] | B2000_guard: pass, useful_B15: not passed, zero_B15_guard: pass |
| arrival_objective | +1.997 [+1.795, +2.217] | +12.778 [+12.160, +13.368] | +12.476 [+11.927, +13.066] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| combined_context_system | +2.671 [+2.423, +2.926] | +17.658 [+16.911, +18.358] | +22.721 [+21.901, +23.548] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| system_vs_old_shared_union | +0.814 [+0.578, +1.077] | +6.348 [+5.659, +7.015] | +11.927 [+11.111, +12.739] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |

[Paired cohorts and exact identity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-context-v1/contrasts.json). A failed margin limits the named contrast, not overlapping maps as a family.

### Chart disagreement and version movement

| Root-RMS-normalized quantity | Mean [95% CI] |
|---|---|
| bary_root_child | 0.2860 [0.2790, 0.2931] |
| bary_mean_other_context | 0.4562 [0.4526, 0.4598] |
| bary_max_other_context | 0.6621 [0.6560, 0.6683] |
| bary_version_from_old_aligned_owner | 0.2505 [0.2445, 0.2565] |
| attraction_root_child | 0.2939 [0.2868, 0.3011] |
| attraction_mean_other_context | 0.4643 [0.4605, 0.4683] |
| attraction_max_other_context | 0.6818 [0.6753, 0.6886] |
| attraction_version_from_old_aligned_owner | 0.2591 [0.2530, 0.2653] |

[Full movement tails and training-only alignments](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-context-v1/movement.json). These are same-point chart disagreements, not a continuous-navigation or semantic seam guarantee. Movement between map versions is distinct from unchanged old coordinates when new points arrive.

### Complete insertion into every required chart

Cold worker to first point: 3.547s. Complete payload includes all required contexts, rather than only the owner chart.

| Map | Rows | Warm median, ms | Emitted memberships | Coordinate bytes |
|---|---|---|---|---|
| root | 1 | 58.097 | 4 | 8 |
| root | 1024 | 75.911 | 5,586 | 8,192 |
| root_anchor | 1 | 158.763 | 4 | 40 |
| root_anchor | 1024 | 538.637 | 5,586 | 52,880 |
| bary | 1 | 160.028 | 4 | 40 |
| bary | 1024 | 498.718 | 5,586 | 52,880 |
| attraction | 1 | 164.564 | 4 | 40 |
| attraction | 1024 | 579.237 | 5,586 | 52,880 |

[Every timing observation, source/lookup breakdown, payload and memory scope](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/overlap-context-v1/performance.json). Three ordered warm observations on a shared host are not latency-tail intervals or causal speedups. Source/PCA, overview, routing and every required context are included; source encoder, map-neighbor indexing, rendering and network are excluded.

## MONET

65,536 unique support points; 335,861 training memberships; 1,419,746 reference coordinate memberships. [Exact context roster](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-context-v1/prepare.json).

| Fixed map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Overview / one-hop union](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-context-v1/root.json) | 11.787 | 43.149 | 62.129 | 51.709 | 94.430 |
| [Overview / context anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-context-v1/root_anchor.json) | 14.261 | 54.521 | 74.020 | 41.211 | 94.430 |
| [Fitted context / barycenter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-context-v1/bary.json) | 13.608 | 52.944 | 72.310 | 42.139 | 94.430 |
| [Fitted context / attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-context-v1/attraction.json) | 17.747 | 67.240 | 80.451 | 27.759 | 94.430 |

Each linked profile retains six budgets, absolute uncertainty, tails, excluded mass, inverse-budget unreachable fractions, source excess, chart density and boundary/window cohorts.

| Change | B15, pp [95% CI] | B250 | B2000 | Original margins |
|---|---|---|---|---|
| expanded_anchors | +2.474 [+2.134, +2.832] | +11.372 [+10.614, +12.168] | +11.891 [+11.139, +12.603] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| local_geometry | -0.653 [-1.016, -0.251] | -1.577 [-2.272, -0.807] | -1.711 [-2.367, -1.019] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| arrival_objective | +4.139 [+3.739, +4.523] | +14.295 [+13.542, +15.039] | +8.141 [+7.591, +8.672] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| combined_context_system | +5.960 [+5.428, +6.546] | +24.090 [+23.068, +25.176] | +18.322 [+17.386, +19.237] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |
| system_vs_old_shared_union | +2.580 [+2.085, +3.083] | +11.092 [+10.197, +11.952] | +11.118 [+10.260, +11.945] | B2000_guard: pass, useful_B15: pass, zero_B15_guard: pass |

[Paired cohorts and exact identity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-context-v1/contrasts.json). A failed margin limits the named contrast, not overlapping maps as a family.

### Chart disagreement and version movement

| Root-RMS-normalized quantity | Mean [95% CI] |
|---|---|
| bary_root_child | 0.3506 [0.3431, 0.3589] |
| bary_mean_other_context | 0.4444 [0.4421, 0.4466] |
| bary_max_other_context | 0.6120 [0.6073, 0.6164] |
| bary_version_from_old_aligned_owner | 0.2682 [0.2644, 0.2722] |
| attraction_root_child | 0.3514 [0.3438, 0.3596] |
| attraction_mean_other_context | 0.4448 [0.4425, 0.4471] |
| attraction_max_other_context | 0.6137 [0.6089, 0.6181] |
| attraction_version_from_old_aligned_owner | 0.2691 [0.2653, 0.2731] |

[Full movement tails and training-only alignments](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-context-v1/movement.json). These are same-point chart disagreements, not a continuous-navigation or semantic seam guarantee. Movement between map versions is distinct from unchanged old coordinates when new points arrive.

### Complete insertion into every required chart

Cold worker to first point: 4.206s. Complete payload includes all required contexts, rather than only the owner chart.

| Map | Rows | Warm median, ms | Emitted memberships | Coordinate bytes |
|---|---|---|---|---|
| root | 1 | 134.527 | 6 | 8 |
| root | 1024 | 156.386 | 5,535 | 8,192 |
| root_anchor | 1 | 344.281 | 6 | 56 |
| root_anchor | 1024 | 558.690 | 5,535 | 52,472 |
| bary | 1 | 314.802 | 6 | 56 |
| bary | 1024 | 593.957 | 5,535 | 52,472 |
| attraction | 1 | 317.883 | 6 | 56 |
| attraction | 1024 | 618.164 | 5,535 | 52,472 |

[Every timing observation, source/lookup breakdown, payload and memory scope](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/overlap-context-v1/performance.json). Three ordered warm observations on a shared host are not latency-tail intervals or causal speedups. Source/PCA, overview, routing and every required context are included; source encoder, map-neighbor indexing, rendering and network are excluded.

The completed [arrival-matched follow-up](overlap-geometry-arrival.md) supplies both missing controls. Overlap improves broad recovery, while OpenAlex loses fine detail and MONET has an unresolved fine-detail change. Native geometry after attraction helps OpenAlex at all three named budgets; MONET retains a fine-versus-broad tradeoff. Use those matched conclusions when interpreting this initial system comparison.

Validity, mechanism, utility and promotion remain separate. No promotion or confirmation is assessed.
