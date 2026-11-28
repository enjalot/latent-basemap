# A conditional reason overlap can matter

**Coordinator derivation, October 30, 2026.** Independent [review](reviews/atlas-overlap-review.md) and [closure](reviews/atlas-overlap-closure.md) verify the scoped result. This extends the same-population geometric argument in [geometry-ceilings.md](geometry-ceilings.md). It is an existence/counting result, not a measured explanation of the basemap plateau. It does **not** apply directly to the primary heldout-query/reference benchmark.

## Assumptions

Let V be a finite set used as both queries and references. Its source graph has exactly k distinct outgoing edges per vertex. Self is the only per-query exclusion. A frozen atlas has views j with subsets V_j of V, each in its own Euclidean dimension d_j. Within each view, coordinates have no collisions or distance ties. Each query chooses one of its registered views; candidates are all other records in that same V_j, ranked only by that view's displayed distance. At most B_j candidates are returned. No source-distance reranking or per-query reference mask is added.

The view's directed nearest-neighbor graph has indegree at most `kappa_strict(d_j) * min(B_j, |V_j|−1)`, and trivially at most `|V_j|−1`. Here kappa_strict(2)=5 and kappa_strict(3)=12, under the conditions explained in the [source scope note](geometry-ceilings.md). Define

```text
capacity(v) = sum over views j containing v of
              min(|V_j|−1, kappa_strict(d_j) * min(B_j, |V_j|−1)).
```

If a_v is the source indegree of v, then

```text
mean recovered source-edge fraction
    <= sum_v min(a_v, capacity(v)) / (k * |V|).
```

Proof: in any one view, recovered incoming source edges are a subset of its displayed nearest-neighbor edges. Restricting which queries select that view cannot increase the incoming count. Summing over all views that contain v bounds all recovered incoming edges at v; their count also cannot exceed a_v. Sum over v and divide by the total number of source edges. If a serving contract takes the deduplicated union of the individual per-view top-B_j lists, the same sum remains an upper bound after deduplication, but its B_j and full union cost must be declared; it is then a different contract.

## What this does and does not imply

For a common dimension d and candidate budget B, write m_v for the number of memberships of v. The simpler bound `capacity(v) <= m_v*kappa_strict(d)*B` gives the necessary condition

`m_v >= ceil(a_v / (kappa_strict(d)*B))`

for perfect recovery of every incoming source edge. Every served record also needs at least one membership. These are necessary conditions, not sufficient conditions or a recipe for a learned router.

A disjoint partition gives m_v=1 even when there are thousands of charts. It does not remove this particular indegree obstruction. Such a partition can still improve many other aspects of placement and loading. Overlap adds a different capability: a record can occupy several local geometric contexts. Its benefit must be assessed together with duplicated state, payload and view selection.

For example, a finite high-dimensional source configuration can have six leaves whose unique nearest neighbor is one center. A strict 2D nearest-neighbor graph on that entire set cannot retain all six incoming edges at the center. Two local 2D views can: put three leaves and the center in each, with leaves at approximately 120-degree angles and slightly different radii around the center. Choose radii close enough that each leaf is nearer the center than another leaf. Give the center a default view containing its own source-nearest leaf. The center has two memberships; each leaf has one. All source nearest-neighbor edges can then be retained by the selected views. This is a finite atlas construction with declared reference filtering in which every original source-neighbor edge remains eligible, not an unseen neural insertion result.

In the actual heldout Q/R benchmark, many query records can choose one reference without competing against one another. The indegree argument then fails, exactly as the counterexample in geometry-ceilings.md shows. Family-specific masks, collisions, ties and query-dependent candidate sets also require separate analysis. Do not use this note to estimate a corpus ceiling, require overlap in every candidate, or reject a non-overlapping architecture.

The experimentally useful question is narrower: does overlapping membership recover source relationships excluded by a partition, and can an actual selected view exploit that coverage at acceptable total payload? The answer requires the separate C, R, one-view and union measurements already specified in the common contracts.
