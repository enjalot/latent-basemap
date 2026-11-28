# What happens when a new point crosses an internal chart boundary?

[Prospective design](chart-boundary-paths-plan.md) · [Internal function locality](chart-piecewise.md) · [Movement synthesis](window-synthesis.md)

H44 follows finite source-vector paths through the actual frozen router. It compares the native teacher, H25 baseline, deeper H37 and internally piecewise H39 maps. All remain inside the same visible parent chart, with the same native coordinate frame. No model is fitted.

For each of32 sibling-leaf pairs, the closest pair in source distance is selected from the existing1,024 exposed development queries. A33-node grid identifies a crossing, followed by at most24 bisections. Empty groups, detours and finite-precision stops are retained. The original endpoints exactly reproduce all four existing maps before any synthetic path outcome is interpreted.

[Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-chart-boundary-paths-v1.json). Full bounds: 0.3444 GPU-stage hours, 2.2056 CPU-core hours and 0.025 GiB. [Charges](resource-accounting.md).

## OpenAlex

**30/32 selected paths** reached the registered bisection bound or float32 resolution. There are32 possible sibling pairs. [Endpoint selection](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-boundary-paths-v1/prepare.json) records empty groups; [all traces](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-boundary-paths-v1/analysis.json) retain detours and unsuccessful paths.

The median final input gap is **1.13e-08**, or **3.28e-07** times the initial grid-bracket gap. These are descriptive medians across selected paths.

| Frozen function | Final parent-normalized RMS gap, median [10th,90th percentile] |
|---|---:|
| teacher | 0 [0, 0] |
| baseline | 8.46463e-08 [2.32373e-08, 1.7673e-07] |
| depth | 9.79823e-08 [3.33972e-08, 1.75056e-07] |
| piecewise | 0.155364 [0.0651349, 0.385907] |

Forcing both piecewise heads on the **identical midpoint** gives a median normalized disagreement of **0.155364** [0.0651349,0.385907 at the10th/90th percentiles]. This removes input movement from that comparison. Root-neighbor membership is unchanged across 7/30 final brackets; local teacher-neighbor membership is unchanged across 30/30. Neighbor order, coordinates and each path remain in the trace.

[Source vectors, grids, bracket coordinates and neighbors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-boundary-paths-v1/paths.json).

## MONET

**31/32 selected paths** reached the registered bisection bound or float32 resolution. There are32 possible sibling pairs. [Endpoint selection](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-boundary-paths-v1/prepare.json) records empty groups; [all traces](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-boundary-paths-v1/analysis.json) retain detours and unsuccessful paths.

The median final input gap is **1.16e-08**, or **3.38e-07** times the initial grid-bracket gap. These are descriptive medians across selected paths.

| Frozen function | Final parent-normalized RMS gap, median [10th,90th percentile] |
|---|---:|
| teacher | 0 [0, 1.36577e-08] |
| baseline | 8.46534e-08 [4.00029e-08, 1.81771e-07] |
| depth | 9.1816e-08 [3.25383e-08, 1.89546e-07] |
| piecewise | 0.281958 [0.0598126, 0.862814] |

Forcing both piecewise heads on the **identical midpoint** gives a median normalized disagreement of **0.281958** [0.0598127,0.862814 at the10th/90th percentiles]. This removes input movement from that comparison. Root-neighbor membership is unchanged across 10/31 final brackets; local teacher-neighbor membership is unchanged across 31/31. Neighbor order, coordinates and each path remain in the trace.

[Source vectors, grids, bracket coordinates and neighbors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-boundary-paths-v1/paths.json).

The overview can also jump when its selected anchor set changes. This is separate from the identical-input learned-head mismatch. [Precision and cutoff diagnostic](root-cutoff-diagnostic-plan.md) tests that mechanism under a new identity.

![Finite path output gaps](figures/chart-boundary-paths-v1.svg)

**Validity:** exact original coordinates and bounded routing checks. **Mechanism:** finite seam behavior, with same-input head comparisons and native anchor identities. **Utility:** diagnostic only; existing source-quality, coverage, density, movement and cost profiles remain authoritative. **Promotion:** not assessed.

These interpolated vectors can leave the data manifold. Paths may share endpoints or families, and selection favors available crossings. Quantile bands are not confidence intervals or population estimates. Finite float32 probes neither prove mathematical discontinuity nor establish continuity.
