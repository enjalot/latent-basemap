# Next mechanism question: learn overlapping windows

Status: H16 is registered and all 26 stages have completed in both datasets. The frozen registration SHA256 is `836b8a1bcebd7eefaf06897d8adfcca0fc222d4d41db41c94b43b962d87fae32`; 62 source bindings and all stage/dependency specifications passed review. Full new bounds were 20.1667 CPU-core hours, 2.2667 GPU-stage hours and 0.37 GiB. Storage plus all reservations and closeout at admission was 5.0114/6 GiB. [Living outcomes, costs and limits](overlap-context.md). Earlier planning estimates below remain historical.

H15 and its registered gain/loss diagnostic show why visibility alone failed in the tested shared frames. More than 99.9% of newly visible source-neighbor mass remains beyond B2000, with median ranks around 24–26K for nearest-adjacent unions and 43–49K for one-hop unions. New-target gains are essentially absent at B15/B250; extra competition produces only small losses. The next uncertainty concerns geometry and the chart contract, rather than whether missing neighbors exist nearby in the overview partition.

Test fixed overlapping **training regions**, with a retained immutable 2D overview and the same 16 owner windows. For each owner, the context contains that owner and all its one-hop adjacent regions, determined entirely by the existing overview rectangles. Reuse the same 65,536 unique training points and existing embeddings. A point may belong to multiple fixed contexts; each context has one frozen coordinate function. Report total point-context memberships, graph edges, optimization work, duplicate storage and serving cost, alongside the unchanged count of unique training points.

The point's location is keyed by its fixed chart identifier, and the frozen overview supplies a common reference. This is a persistent multi-chart map contract and must be reported separately from the single-coordinate global maps. All memberships and coordinate functions are fixed before arrivals. New arrivals cannot change older locations within a chart. No query-specific layout fitting, source-target selector or high-dimensional reranking is introduced.

Begin with **2D charts in both datasets** at the existing 262,144-reference population and all 4,096 H15 development queries. Preserve the existing 1,024 calibration queries. This tests the failed 2D shared-frame mechanism directly while H14 independently examines 2D/3D density at four million. Do not automatically expand H16 to 3D, larger populations or a parameter sweep.

The controls should all expose the same one-hop candidate union and preserve the full source-target denominator:

1. Existing overview coordinates, with the expanded candidate union.
2. The same overview geometry inserted through the expanded context's source anchors.
3. A native local chart fitted to that expanded context, using barycentric arrival placement.
4. The same new chart with the existing fixed attraction-only arrival rule.

The existing H15 shared-frame union is a useful retained system comparison. It changes several factors relative to a newly trained overlap context, so it cannot by itself isolate the cause. The four new controls separate visibility, anchor insertion, learned local geometry and arrival optimization within the declared context. Keep native fitting epochs/kernel and the arrival recipe fixed; disclose that more context memberships imply more work and different graph sizes. These are independently fitted contexts, not evidence of sharing learned scales or a new consistency loss.

Use only the established source metric/preprocessing and exact source-neighbor targets from existing embeddings. Reuse source graph information where applicable; charge any exact target construction and qualification. No GraphMAE, learned new relationships, new datasets or new embeddings. Freeze the complete context roster and training graph recipe before fitting. A failure in local fitting must not block independently valid overview/expanded-anchor controls.

Before quality evaluation, qualify membership and ID arithmetic, graph/anchor selection, source-vector identity, exact old overview coordinates, and singleton/reordered/mixed/duplicate/reloaded arrivals in every stored chart. Each reference point needs a stable coordinate in every declared context that contains it; ranking must use the query's named chart for both query and references. Never compare raw coordinates belonging to different chart frames.

Evaluate all six original budgets, paired family intervals, source coverage/excluded mass, tails and zeros, unreachable inverse budgets, source-distance excess, collisions/density and boundary/window cohorts. Preserve the original exploratory effect/non-harm margins. A failed gate limits this context/fit/insertion recipe. Measure training-only alignment to the overview, same-point disagreement across adjacent contexts, and the movement associated with the new chart version. Alignment and small disagreement do not establish continuous navigation or semantic seam quality.

Benchmark the full independent arrival path, including overview placement, routing, every required context lookup/placement and the complete emitted coordinate payload. Report cold and warm costs separately. Producing only the owner coordinate must not masquerade as the cost of inserting a point into all required overlapping contexts. Keep encoder, network and rendering exclusions explicit; reuse qualified source/PCA arithmetic and record ordered shared-host timing limitations.

A preliminary complete allocation is roughly **15–25 CPU-core hours, 1.5–2 GPU-stage hours and 0.2–0.35 GiB**. Candidate full bounds are 1,200 seconds per dataset for graph construction, 900 seconds for local fitting, 1,200 seconds for projection, 600 seconds for complete serving benchmarks and 600–900 seconds per quality profile, plus qualification, preparation, seams and paired summaries. These are planning values, not admitted bounds. Final admission must count every unfinished job and physical byte, preserve the closeout reserve, and fit both the training cutoff and the unchanged October 31, 5:13 a.m. Eastern campaign deadline.

This study may be feasible while the independent full-MONET CPU scores retain their large coordinate cache, because its new artifacts are small. Verify that concretely; do not assume reclaimed storage or let it silently consume H14's required bounds. H14 has since been admitted after its completed-cache prerequisites closed. If H16 cannot fit, retain this costed proposal for the next batch.

A positive result would move previously distant source targets into useful inspection budgets without unacceptable losses in local detail, tails, movement or cost. A negative result would help distinguish insufficient shared-frame alignment from the resolution cost of fitting larger local contexts. A further geometry, dimensionality or consistency objective would then need a new hypothesis and identity.

[Coverage-to-ranking mechanism](overlap-gain-loss.md) · [Achieved overlap ranking](overlap-ranking.md) · [3D detail findings](overview-detail-dimension.md) · [Four-million plan](window-four-million-proposal.md)
