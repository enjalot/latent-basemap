# Cluster-reliability instrument check while Card084 trains

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/snc-saved-panel/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/snc-measurement-controls/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card084-query-count-addendum.json`.

The metric proposed in the research article is now exercised on controls and four saved heads. The [paper](https://arxiv.org/abs/2107.07859) motivates separate group-level merge/split measurements. This is a CPU development diagnostic, not a new promotion rule, semantic labeling study, or full-corpus evaluation. No GPU work or training-environment changes were needed; optional dependencies live in an isolated target directory.

The standalone authors' implementation (`snc`, commit835c4b1) raises ZeroDivisionError for both metrics on240 identical input/output points. Preserve that failed control. The newer [ZADU implementation](https://github.com/hj-n/zadu/blob/abba75fc8f20d74bb18ea0193e040bd0e739c319/src/zadu/measures/utils/snc_cpu.py), commitabba75f, returns1 for zero sampled distortion weight. It also zeros the weighted-SNN diagonal before normalization, unlike the standalone package, so this is a versioned implementation choice rather than numerical equivalence between packages. Defaults used here are150 iterations, walk ratio.3, alpha.1 and k=floor(sqrt(N)); older literature-note experiment settings are not software defaults.

Synthetic identity and rigid-transform controls score1 in both directions. Forced merging reduces Steadiness to roughly.17–.18, while forced splitting reduces Cohesiveness to.12–.13. Row-permuted data score poorly in both. A constant output scores Cohesiveness1 and Steadiness about.335: absence of splitting cannot certify useful clusters. The zero-weight convention is reported for every metric run; it did not occur in the real saved-map runs.

The fixed real panel has1800 previously exposed, source-balanced query IDs. It is the identical Card058/Card081 panel, using normalized DINO vectors and saved3D coordinates. Each head receives three metric seeds85001–85003,150 extractions per direction and k42. No parameter tuning or snapshot selection followed the ordering. Results (mean; observed Monte Carlo range):

| Head | Steadiness | Cohesiveness |
| --- | --- | --- |
|2M ordinary400K|.60570; .60106–.60985|.71168; .69818–.72144|
|2M half400K|.62874; .61587–.63519|.72581; .72271–.72879|
|4M half800K|.64389; .62974–.65375|.73170; .72538–.74100|
|2M uniform60K finish|.65144; .64312–.65594|.72785; .72339–.73562|

These ranges describe random extraction, not query-bootstrap or training-seed confidence. Different histories prevent causal attribution from this table. The4M sparse-retention failure and all earlier gates remain unchanged. Nothing here identifies a specific100M band or establishes its human meaning. Per-iteration totals, input hashes and source versions are persisted. Runtime checks verify self exclusion, exact neighbor distances and a separately formed dense weighted-SNN matrix;91 independent persisted-input/aggregate/tie checks pass. The complete HDBSCAN extraction algorithm was not independently reimplemented. There are no exact distance ties in the real panels. The service was bounded at8GiB/two CPUs/1200seconds; actual runtime is recorded in the result.

## Validation-count correction

The actual common instrument has250000 references,10660 validation rows and an1800-point panel. Eight source cohorts have1200 rows; diffusion-aesthetic has1060. Earlier084 prose said10800. The original IDs/arrays and all scorer calculations already used10660, so this is a prose addendum, not an exclusion or changed gate. Separate Card077 fresh confirmation really has10800 queries. Frozen084 runtime/protocol files remain immutable; the addendum is external.

## Next GPU question prepared in parallel

The runner's archival review found no matched fresh DINO2M3D ranked/uniform comparison in the inspected records. Historical text2D comparisons favored ranked sampling, so continuation gains should not be generalized to fresh training. Root issued conditional CPU preparation for Card085: a full400K fresh legacy-uniform head plus an explicit optimizer-reset60K uniform finish, compared with historical023 and075 only if runtime/provenance compatibility is demonstrated. Proposed3h total cap includes preparation/controller; no085GPU release yet. If historical matching fails, readiness stops for root revision rather than silently adding a control or claiming matching.
