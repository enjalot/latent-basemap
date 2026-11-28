# Card095 native3D baseline measurement contract

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card095-instrument/`. This is a tracked copy of the prospective root protocol; runtime receipts remain canonical.

Frozen before upstream fit/transform outcomes. Development comparison, no scalar promotion gate and no ceiling or optimality claim. Camera/view projections are excluded.

## Separate populations

1. **Fitted rows:** Same ordered Card018 DINO1536 2M support for upstream and neural maps. Seed95095 selects360 training rows independently without replacement in each of the five source groups, in sorted source-name order; these form the1800-row rank panel. The first180 selected rows/source form900 full-reference queries. Exclude all900 query IDs from the full2M reference for every map, giving1,999,100 rows. Recompute encoder truth for that exact reference; do not reuse the graph's neighbor list. Native upstream training coordinates and neural coordinates are compared on identical IDs. This measures training-support geometry, not generalization.
2. **Held-out rows:** Existing10660 validation queries,250K reference and1800 panel in their recorded order. Verify both query and reference exclusions against actual training IDs. Upstream transforms the full nonmember reference in one call followed by the full validation set in one call under the selected transform contract; neural predictions use the same underlying rows. Existing common instrument is retained with its recorded truth-precision limits. Report all nine sources, including sources absent from fitting. No claim that these repeatedly exposed development queries are fresh confirmation.

## Maps and metrics

Prospectively compare upstream native3D with fixed ordinary2M Card018, half-scale2M Card023, and its Card075 uniform-negative continuation. These are distinct recipes; do not average them or select one after seeing upstream results. Exact model, projection, input and coordinate hashes must be bound before scoring. Existing full-corpus coordinate reuse requires proven row mapping, model identity, normalization and precision; otherwise separately reviewed projection.

Both populations: inverse-K-weighted R_NX AUC, Q_NX15, trustworthiness15, continuity15; exact tie-aware15-neighbor recovery at candidate budgets15/50/100/250/500/1000/2000; source-balanced and each-source summaries; natural population weighting labeled separately; encoder-radius deciles with sparse deciles8–10 explicit; native map-neighborhood and mapped encoder-neighborhood radius correlations; global scale-fitted stress and Shepard rank correlation; local encoder-neighbor covariance eigenvalues/participation ratio with zero-trace cases separate; exact coordinate duplicate counts. Distance excess/regret and encoder-assisted reranking are descriptive and explicitly require encoder access, with zero-distance cases reported. Any omitted metric must be listed with its reason, never silently called covered. Neural final-activation counts are mechanism-specific and not an upstream quality score.

Fitted encoder truth: cosine distances from the stored FP16 rows converted and normalized in FP64, direct independent CPU calculations for retained candidates, with separately admitted exhaustive search and documented numerical screening bounds. Include all encoder boundary ties with fractional membership; map boundary ties receive expected/min/max recovery. Do not equate exact GPU output with universal mathematical exactness. Audit includes independent exhaustive CPU queries and precision/tie/self-exclusion faults.

Held-out truth remains the frozen common instrument for comparability; report its precision contract independently from the new fitted truth. Each population's full-reference density and panel size remain visible beside every summary. Small-panel scores do not stand in for full-reference recall.

## Uncertainty and claims

Use2000 paired source-stratified query bootstraps seed95096 and preserve per-query arrays. Report upstream minus each of the three fixed neural controls, with95% intervals and raw effects for all registered metrics. These are descriptive multiple comparisons, conditional on one upstream seed and fixed neural fits. No multiple-screen success claim, seed-population claim, equivalence claim, or changed historical gate follows. Fitted and held-out comparisons answer different questions and must remain separate tables. Architecture, graph, optimization, dimensionality and transform differences cannot be attributed to one component from this end-to-end comparison.

Resource release remains separate: this contract authorizes no GPU job or full upstream fit. Root CPU scorer/audit reserve1800s is planning, not measured admission. Preserve previous instruments and outcomes.
