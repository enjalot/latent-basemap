# Can insertion reconstruct fitted chart geometry?

[Design](fitted-roundtrip-plan.md) · [Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-fitted-roundtrip-v1.json) · [Unseen insertion comparison](local-affine.md) · [Synthesis](window-synthesis.md)

H32 compares direct native fitted query coordinates with self-excluded barycentric, attraction and affine reinsertion. Every condition uses the same 262,144 fitted reference coordinates and 16 window owners. Both datasets and native 2D/3D were registered together. No new fit or graph is introduced.

**Scope:** the 512 training probes influenced their native fits. Each query excludes its own stable ID, but other members of its family may remain among references. This is an equal-window insertion/geometry compatibility diagnostic, not heldout generalization or a causal fitted advantage. The roster has 32 distinct-family probes per window, plus two separate cost-only probes per window.

Complete source15 targets use all fitted support, retain every exact cutoff tie and keep out-of-window target mass in the denominator. Linked profiles preserve all six budgets, conditional family intervals, tails, zero recovery, coverage, inverse reachability, source excess and fitted-reference density. No training-point promotion gate is applied.

**Scoring repair:** the original CPU adapters compared unsigned role-ID hashes with the target builder’s signed 64-bit ID hashes and stopped before any quality profile. The separately registered [v2 adapter](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-fitted-roundtrip-evaluation-v2.json) verifies exact integer values/order, converts IDs losslessly to the canonical type, and reuses the unchanged targets, roster and placements. Numerical formulas, gates and original score bounds are unchanged; failed attempts remain charged. [Source-difference review](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/audits/fitted-roundtrip-evaluation-prospective-review-v2.json).

![Unseen insertion quality and separate fitted-point compatibility](figures/local-insertion-compatibility.svg)

## OpenAlex

### Native 2D

| Query placement | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---:|---:|---:|---:|---:|
| [fitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/fitted-roundtrip-evaluation-v2/d2_fitted.json) | 12.630 | 44.870 | 56.289 | 26.367 | 63.750 |
| [bary](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/fitted-roundtrip-evaluation-v2/d2_bary.json) | 6.224 | 35.677 | 54.753 | 63.281 | 63.750 |
| [attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/fitted-roundtrip-evaluation-v2/d2_attraction.json) | 11.771 | 44.714 | 56.159 | 32.617 | 63.750 |
| [affine](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/fitted-roundtrip-evaluation-v2/d2_affine.json) | 5.247 | 31.380 | 53.320 | 68.945 | 63.750 |

### Native 3D

| Query placement | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---:|---:|---:|---:|---:|
| [fitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/fitted-roundtrip-evaluation-v2/d3_fitted.json) | 16.328 | 47.487 | 58.242 | 16.406 | 63.750 |
| [bary](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/fitted-roundtrip-evaluation-v2/d3_bary.json) | 9.427 | 43.411 | 58.203 | 46.289 | 63.750 |
| [attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/fitted-roundtrip-evaluation-v2/d3_attraction.json) | 15.729 | 47.565 | 58.177 | 18.750 | 63.750 |
| [affine](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/fitted-roundtrip-evaluation-v2/d3_affine.json) | 8.086 | 39.505 | 57.500 | 53.906 | 63.750 |

| Matched training-query change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| d2_bary_minus_fitted | -6.406 [-7.370, -5.417] | -9.193 [-10.690, -7.812] | -1.536 [-2.344, -0.794] |
| d2_attraction_minus_fitted | -0.859 [-1.510, -0.221] | -0.156 [-0.820, +0.521] | -0.130 [-0.586, +0.286] |
| d2_affine_minus_fitted | -7.383 [-8.321, -6.367] | -13.490 [-15.274, -11.771] | -2.969 [-3.971, -2.018] |
| d2_affine_minus_bary | -0.977 [-1.484, -0.469] | -4.297 [-5.534, -3.177] | -1.432 [-2.227, -0.677] |
| d2_attraction_minus_bary | +5.547 [+4.714, +6.432] | +9.036 [+7.721, +10.417] | +1.406 [+0.768, +2.122] |
| d3_bary_minus_fitted | -6.901 [-7.878, -5.911] | -4.076 [-5.000, -3.177] | -0.039 [-0.599, +0.495] |
| d3_attraction_minus_fitted | -0.599 [-1.276, +0.078] | +0.078 [-0.378, +0.534] | -0.065 [-0.313, +0.143] |
| d3_affine_minus_fitted | -8.242 [-9.284, -7.174] | -7.982 [-9.349, -6.706] | -0.742 [-1.368, -0.182] |
| d3_affine_minus_bary | -1.341 [-1.901, -0.781] | -3.906 [-4.935, -2.942] | -0.703 [-1.133, -0.299] |
| d3_attraction_minus_bary | +6.302 [+5.468, +7.096] | +4.154 [+3.320, +5.039] | -0.026 [-0.508, +0.482] |
| dimension_fitted | +3.698 [+2.865, +4.492] | +2.617 [+1.875, +3.359] | +1.953 [+1.211, +2.682] |
| dimension_bary | +3.203 [+2.382, +4.062] | +7.734 [+6.250, +9.337] | +3.451 [+2.382, +4.583] |
| dimension_attraction | +3.958 [+3.125, +4.792] | +2.852 [+2.044, +3.698] | +2.018 [+1.198, +2.839] |
| dimension_affine | +2.839 [+2.044, +3.672] | +8.125 [+6.549, +9.818] | +4.180 [+2.891, +5.430] |

[All paired and per-window intervals](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/fitted-roundtrip-evaluation-v2/contrasts.json). Status: **complete**. Unavailable comparisons remain unresolved. These intervals are conditional on the fixed equal-window probe set and fixed fits.

| Dimension / insertion | Mean displacement / window RMS | Fitted-map top15 overlap, % | Median displacement / fitted15 radius |
|---|---:|---:|---:|
| 2D / bary | 0.14895 | 17.201 | 3.341 |
| 2D / attraction | 0.06117 | 43.880 | 0.891 |
| 2D / affine | 0.18528 | 14.805 | 4.452 |
| 3D / bary | 0.11147 | 26.510 | 1.578 |
| 3D / attraction | 0.03795 | 55.833 | 0.654 |
| 3D / affine | 0.14354 | 21.628 | 2.052 |

[Displacement intervals/tails, zero-radius scope, per-window summaries and affine reconstruction statistics](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/fitted-roundtrip-evaluation-v2/mechanics.json). Neighbor overlap uses the same stable-ID choice at coordinate ties. It is a fitted-map fidelity diagnostic, separate from source-neighbor recovery.

## MONET

### Native 2D

| Query placement | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---:|---:|---:|---:|---:|
| [fitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/fitted-roundtrip-evaluation-v2/d2_fitted.json) | 23.125 | 67.708 | 72.005 | 13.867 | 76.042 |
| [bary](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/fitted-roundtrip-evaluation-v2/d2_bary.json) | 17.643 | 61.289 | 70.260 | 34.570 | 76.042 |
| [attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/fitted-roundtrip-evaluation-v2/d2_attraction.json) | 24.349 | 66.589 | 71.432 | 14.453 | 76.042 |
| [affine](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/fitted-roundtrip-evaluation-v2/d2_affine.json) | 17.122 | 59.102 | 69.805 | 37.695 | 76.042 |

### Native 3D

| Query placement | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---:|---:|---:|---:|---:|
| [fitted](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/fitted-roundtrip-evaluation-v2/d3_fitted.json) | 25.703 | 69.870 | 73.932 | 9.375 | 76.042 |
| [bary](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/fitted-roundtrip-evaluation-v2/d3_bary.json) | 23.190 | 68.320 | 74.049 | 21.484 | 76.042 |
| [attraction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/fitted-roundtrip-evaluation-v2/d3_attraction.json) | 27.604 | 69.661 | 74.154 | 9.180 | 76.042 |
| [affine](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/fitted-roundtrip-evaluation-v2/d3_affine.json) | 22.552 | 66.198 | 74.089 | 23.828 | 76.042 |

| Matched training-query change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| d2_bary_minus_fitted | -5.482 [-7.070, -4.101] | -6.419 [-7.826, -5.026] | -1.745 [-2.618, -0.938] |
| d2_attraction_minus_fitted | +1.224 [+0.260, +2.162] | -1.120 [-1.797, -0.417] | -0.573 [-1.133, -0.078] |
| d2_affine_minus_fitted | -6.003 [-7.526, -4.596] | -8.607 [-10.417, -6.875] | -2.201 [-3.281, -1.224] |
| d2_affine_minus_bary | -0.521 [-1.458, +0.339] | -2.188 [-3.581, -0.833] | -0.456 [-1.289, +0.261] |
| d2_attraction_minus_bary | +6.706 [+5.560, +7.982] | +5.299 [+3.984, +6.693] | +1.172 [+0.482, +1.914] |
| d3_bary_minus_fitted | -2.513 [-3.815, -1.302] | -1.549 [-2.305, -0.833] | +0.117 [-0.469, +0.664] |
| d3_attraction_minus_fitted | +1.901 [+1.016, +2.735] | -0.208 [-0.638, +0.195] | +0.221 [-0.104, +0.586] |
| d3_affine_minus_fitted | -3.151 [-4.388, -1.914] | -3.672 [-4.883, -2.539] | +0.156 [-0.391, +0.729] |
| d3_affine_minus_bary | -0.638 [-1.497, +0.273] | -2.122 [-3.021, -1.328] | +0.039 [-0.430, +0.482] |
| d3_attraction_minus_bary | +4.414 [+3.464, +5.482] | +1.341 [+0.703, +2.058] | +0.104 [-0.313, +0.573] |
| dimension_fitted | +2.578 [+1.536, +3.685] | +2.161 [+1.237, +3.073] | +1.927 [+0.964, +2.904] |
| dimension_bary | +5.547 [+4.179, +6.979] | +7.031 [+5.026, +9.206] | +3.789 [+2.265, +5.312] |
| dimension_attraction | +3.255 [+2.200, +4.362] | +3.073 [+1.771, +4.375] | +2.721 [+1.679, +3.893] |
| dimension_affine | +5.430 [+4.088, +6.940] | +7.096 [+4.831, +9.427] | +4.284 [+2.734, +5.925] |

[All paired and per-window intervals](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/fitted-roundtrip-evaluation-v2/contrasts.json). Status: **complete**. Unavailable comparisons remain unresolved. These intervals are conditional on the fixed equal-window probe set and fixed fits.

| Dimension / insertion | Mean displacement / window RMS | Fitted-map top15 overlap, % | Median displacement / fitted15 radius |
|---|---:|---:|---:|
| 2D / bary | 0.10667 | 35.052 | 1.221 |
| 2D / attraction | 0.05821 | 53.216 | 0.765 |
| 2D / affine | 0.11514 | 34.323 | 1.391 |
| 3D / bary | 0.06739 | 44.427 | 0.951 |
| 3D / attraction | 0.03510 | 57.070 | 0.699 |
| 3D / affine | 0.08133 | 43.906 | 1.016 |

[Displacement intervals/tails, zero-radius scope, per-window summaries and affine reconstruction statistics](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/fitted-roundtrip-evaluation-v2/mechanics.json). Neighbor overlap uses the same stable-ID choice at coordinate ties. It is a fitted-map fidelity diagnostic, separate from source-neighbor recovery.

Validity, mechanism, utility and promotion remain separate. Scientific seed/draw replication and confirmation are not part of this diagnostic.
