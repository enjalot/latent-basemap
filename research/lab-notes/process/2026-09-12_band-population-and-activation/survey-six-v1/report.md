# Six-head survey: measure shape, coverage, and encoder mixing separately

The fixed **200,000 uniformly sampled corpus rows** support a broad same-row comparison of local shape across all six heads. They do **not** yet support a broad encoder-quality or semantic-mixing comparison: saved high-dimensional neighbors exist for only **522 previously map-selected center/endpoint rows**. We computed what those artifacts support, with the two populations reported separately.

## Population shape is not band-defect prevalence

Each query's map neighbors exclude its own row identity. Covariance uses the nearest 32 or 96 remaining reference rows, centered on their own mean, in each head's actual 2D or 3D coordinates. We report `lambda_max / trace`; larger values indicate concentration along a line. This is neither a quality gate nor proof of a connector between clusters. An elongated arrangement can preserve meaningful data structure.

| Head | Median ratio, k32 | 95th percentile, k32 | 99th percentile, k32 | Median ratio, k96 |
|---|---:|---:|---:|---:|
|2M full 2D|.6632|.8869|.9574|.6941|
|6M full 2D|.6638|.8946|.9611|.6951|
|6M PCA 2D|.6713|.9164|.9719|.7018|
|12M PCA 2D|.6696|.9097|.9730|.6920|
|6M PCA 3D|.6167|.8815|.9592|.6659|
|12M PCA 3D|.6163|.8908|.9667|.6597|

For PCA 2D, the 12M head is less concentrated than the 6M head at the median and 95th percentile, but slightly more concentrated at the 99th percentile. There is no uniform shift across the tail. The mean same-row difference in dimension-adjusted k32 concentration is **−.00522**; among the **176,841 rows outside the entire 12M training draw**, it is **−.00495**. These are operational associations, not a controlled estimate of training-size effects.

![Local-shape distributions](shape-distributions.png)

The figure uses `(d × ratio − 1)/(d − 1)` so the isotropic reference value is zero in either dimension. A raw lower ratio in 3D does not automatically mean less line structure: its isotropic baseline is 1/3, versus 1/2 in 2D. The adjusted distributions are more concentrated in the 3D heads. This adjustment still does not equate their neighborhood populations, finite-sample geometry, or training recipes, and neither ordering is inherently preferable.

Exact degeneracies remain separate. The 12M PCA 2D head has **88 rows with zero k32 radius** and **90 rows with zero k32 covariance trace**; its k96 covariances are all nonzero. Other heads have no such cases in this survey. The differing counts are possible because all 32 neighbors can coincide even when the query itself is elsewhere. No `0/0` case is converted into a line score. Validity counts accompany every distribution and paired contrast.

Training-membership and source-provenance strata are saved in `result.json`. Membership uses the existing verified full-corpus-position joins; the nominal 2M draw is actually 2,008,321 rows. The same PCA/full and 2D/3D draw memberships are used where applicable. Source labels describe provenance, not semantic classes.

## Sampled probe support measures coverage

At the unchanged geometric reach `±4r32` and tolerance `0.5r32`, the fraction of valid survey rows whose two disks contain reference points is .3607 / .3493 / .3466 / .3405 for the four 2D heads, and .0595 / .0515 for the two 3D heads. These are **sample-occupancy fractions**, not full-corpus occupancy, band prevalence, or defect rates. Extending into an extra dimension changes sampling geometry substantially.

Unlike the historical detector's stored support arrays, this diagnostic evaluates every valid row. The old arrays left rows outside their preliminary thinness/balance filter at a default `false`. We checked agreement only on the old actually evaluated subset: all four 2D heads agree exactly. An initial metadata comparison against unevaluated default values is preserved in `result-v1-unqualified-legacy-check.json`; the metrics themselves did not change. The original detector gates remain unchanged.

The separate [gym probe audit](../probe-path-v1/report.md) shows why this distinction matters: 48 apparent failures came from overlapping disks containing 248 unique corpus rows and zero reference rows. That is a coverage example, not a 48-fold replication of a topological break.

## Encoder evidence available now is selected

Using the same stored self-excluded encoder-k15 truth for all 522 historical queries, B250 is:

| Head | B250 on selected 522 |
|---|---:|
|2M full 2D|.8230|
|6M full 2D|.8082|
|6M PCA 2D|.8201|
|12M PCA 2D|.8276|
|6M PCA 3D|.8377|
|12M PCA 3D|.8438|

These queries were chosen around the original map candidates and their endpoint groups. They are not a uniform validation sample or independent of the maps under comparison. The same-row gains of .75 percentage points for 12M versus 6M PCA 2D, and 1.76/1.62 points for the 3D twins, describe this selected panel only. B15, B63, mapped encoder-neighbor expansion, and per-query shape are retained alongside B250. None identifies intrinsic semantic ambiguity, and map-defined endpoint groups must not become the ground-truth encoder classes.

## A preregisterable next measurement

Use three separate outputs, all on a common frozen query panel:

1. **Elongation and retrieval.** Uniformly draw 2,048 query IDs from the existing 200K survey using a new published seed, before inspecting their shapes or quality. Preserve natural source weights and corresponding training membership. Compute exact encoder-k128 neighbors against the fixed 200K normalized DINO reference, excluding identity self. Score B15/B63/B250, covariance concentration, and mapped encoder-neighbor expansion on all six heads. Report continuous distributions and paired same-row differences; do not turn thinness into a defect label. This supplies a population-sampled quality panel that the selected 522 cannot provide.
2. **Reference coverage reliability.** Freeze each panel row's existing head-specific axes, radii, and probe locations. Generate five independently seeded uniform 200K corpus reference draws and measure hits at these *unchanged* disks. Do not recompute the locations from each draw when measuring coverage reliability. Report hit frequency and pairwise overlap, with queries treated as spatially dependent. Keep a separate sensitivity measurement if recomputing local geometry is later desired. Full-corpus occupancy verification can then be targeted to a bounded, geometrically selected set of shared low-coverage regions; a new all-corpus scan cost must be admitted before launch.
3. **Encoder-neighborhood structure.** On the same query panel, build an encoder-only mutual-kNN graph within each saved 128-neighbor set, with fixed k=10 and a declared k=5/15 sensitivity. Retain pairwise cosine distances, component sizes, and candidate-cut conductance; compare continuous cut scores rather than forcing every neighborhood into two semantic groups. Any proposed split must be checked for stability under a frozen neighbor subsample and against a degree-preserving graph null. Low conductance alone does not prove semantic indecision: neighborhood truncation, duplicates, and graph construction can create it. Only after this encoder-only analysis should map elongation or displacement be related to its results. Fixed contact sheets can help interpret a small, mechanically selected panel separately.

The resulting joint table distinguishes **elongated with good retrieval**, **elongated with poor retrieval**, **unreliable sampled coverage**, and **encoder-only neighborhood separation**. It should initially report row-weighted frequencies and metric relationships, not a single “band defect” count. A connected-band/object prevalence estimate would additionally require a separately validated component extraction rule, because many rows can belong to one structure.

Estimated CPU cost, not a launched job: cached-input exact search for 2,048 queries should fit roughly **2–5 minutes**, based on the earlier 192-query exact-search/scoring run and conservative allowance for selection/sorting and I/O. Five independent coverage references across six heads should fit **1–3 minutes** for coordinate reads, trees, and queries. Local encoder graph/null calculations are the uncertain part: benchmark the first 32 frozen queries and admit only if the projected total stays below **15 minutes**, otherwise report their cost and stop before expanding. Process graph/feature blocks so the 1.2 GiB reference cache plus working buffers remain below 4 GiB. No GPU or new embeddings are needed. These timings are estimates; the graph stability/null step has not yet been benchmarked.

## Audit and resources

`audit.json` passes **282 checks**, including 30 exhaustive full-reference query audits, independent covariance calculations, exact nearest-probe checks, self exclusion for all 200K×6 k32 neighbor lists, membership counts, distribution summaries, and independent recall arithmetic. Two-dimensional concentration agrees with the old nondegenerate geometry to floating-point precision. All data and script hashes are bound in the completion receipt.

The full six-head computation took **43 seconds**, peaking at **1.48 GiB RSS**, with two CPU threads. No GPU, new training, downloads, or shared site/runtime edits were used.
