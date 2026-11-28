# M2: point-selected windows and overview rectangles

**2026-11-01 16:11 EST. Exploratory saved-artifact navigation audit; independently reviewed.**

We measured training-defined overview boxes, their development membership, and root-to-detail movement in the common native 2D frame. The point-selection hierarchy is deterministic, but a box surrounding a prefix's training members need not isolate that prefix in the overview.

At RQ level 2, 4,072 of 4,075 active-prefix development members lie inside their own prefix's box: only three spill out. However, the full set of boxes contains **487,888 query–box incidences**, of which **483,816 (99.1654%) belong to unrelated prefixes**. This is an incidence-weighted measure, not a unique-query misrouting rate; one query may lie inside many boxes. Twenty-one queries have no active prefix at this depth and are excluded from this own-prefix denominator. The analogous URT level-2 false-inclusion fraction is 99.3045%.

For C's final head, median / p95 displacement normalized by the parent reference-view RMS radius is **0.00447 / 0.01487** from root to level 1, **0.04216 / 0.16396** from level 1 to 2, and **0.07231 / 0.32866** from level 2 to 3. The query-weighted mean child reference count falls from about 77,689 to 9,575 to 3,198 across those levels. These are stored-population visibility counts before per-query family/self retrieval exclusions.

**What changed:** 36 movement panels now cover all six quarter/final heads, three transitions, development queries and the clean million-reference population. Training-defined RQ/URT footprints retain occupancy, spill and unrelated inclusion. The numerical task used 8.182366 CPU seconds and no GPU; independent review used 0.082054283 CPU seconds.

**What we learned:** these point-selected partitions are poorly isolated by simple overview rectangles. That matters for entering a local view through a visible region. Small same-frame movement does not establish good seams, retained neighborhood quality or camera behavior. It does not reject the learned prefix hierarchy.

**Certainty and scope:** measurements describe these fixed saved maps and exposed populations. No sibling overlap was registered, so sibling seam/cycle statistics are inapplicable. No interpolation or continuous zoom result is claimed. The footprint rule and training population were prospective, but the footprint files were materialized after development outcomes; the original artifact's wording about freezing before outcomes is corrected by the linked erratum. No numerical values or rules changed.

**Next discriminating observation:** compare a prospectively specified region-entry representation with point selection at matched visible payload. If boxes remain ambiguous while a different training-only footprint resolves entry, the problem is the overview representation rather than the partition itself. User-facing navigation utility remains open until that entry rule and its misses are measured.

[Result](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m2/navigation-footprints-v1/result.json) · [Scientific review](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/m2-navigation-scientific-review-v1.md) · [Timing erratum](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/m2-navigation-materialization-erratum-v1.json). All numerical artifacts are on `gsv:`.
