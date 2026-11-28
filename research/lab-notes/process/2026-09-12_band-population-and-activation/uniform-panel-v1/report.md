# Uniform panel: retrieval, reference coverage, and encoder graph structure

**The uniform panel shows almost no B250 difference between the 6M and 12M PCA 2D heads, while both 3D twins improve retrieval.** Reference-support failures are often unstable across independent samples. The first encoder-only graph diagnostic does not yet identify reliable semantic ambiguity: many apparent cuts separate isolated points or tiny components.

We froze seed **2026091201** and all **2,048 query IDs** before scoring. They are a uniform subset of the existing uniform 200K survey, retaining natural source proportions. Exact encoder-k128 neighbors use normalized full-1536D DINO inputs against that same 200K reference, with identity self exclusion and deterministic tie handling. Every head uses the same queries and truth. Full method, hashes, reference draws, neighbor arrays, graph outputs, and incremental stage receipts are retained.

![Panel summary](panel-summary.png)

## Retrieval and shape

B15/B63/B250 measure recovery of the closest 15 encoder neighbors within the corresponding map inspection budget. All distances use actual 2D or 3D coordinates.

| Head | B15 | B63 | B250 |
|---|---:|---:|---:|
|2M full 2D|.2419|.5649|.7744|
|6M full 2D|.2517|.5678|.7727|
|6M PCA 2D|.2483|.5672|.7783|
|12M PCA 2D|.2464|.5712|.7789|
|6M PCA 3D|.2857|.6071|.7920|
|12M PCA 3D|.2942|.6128|.7947|

The same-row 12M-minus-6M PCA 2D differences are **−0.20 / +0.40 / +0.065 percentage points** at B15/B63/B250. This is much smaller than the +0.75-point B250 difference on the earlier map-selected 522-row panel. Neither panel establishes a universal training-size effect.

Relative to their PCA 2D counterparts, the 6M and 12M 3D twins improve B15 by **3.74 / 4.79 points**, B63 by **4.00 / 4.16 points**, and B250 by **1.37 / 1.57 points**. These are descriptive operational comparisons, without uncertainty intervals or matched training-recipe controls. They are more informative about practical inspection than treating reduced visual thinness as a quality gain.

Corresponding training-member counts are **46 / 134 / 265** for the nominal 2M, 6M, and 12M draws; 1,783 queries lie outside all 12M training. In that common outside-training set, PCA 6M/12M 2D B250 is .7790/.7787 and the 3D values are .7936/.7960. Membership joins use verified full-corpus positions, not unrelated numeric IDs.

The audited k32/k96 shape measures and mapped encoder-neighbor expansion are saved for every query. Across heads, k32 line concentration has a modest **positive** relationship with B250 on this panel (Spearman rho .14–.24). Elongation is therefore not a reliable defect label here. These associations are descriptive, with overlapping neighborhoods and no causal interpretation.

One panel row has invalid zero-covariance/radius geometry in the 12M PCA 2D head and is excluded from shape/coverage summaries. Its B250 is 1 in both 6M and 12M PCA 2D, so excluding it leaves their recall contrast effectively unchanged. No undefined shape ratio is converted into a line score.

## Fixed probes across five new reference draws

We generated five independent uniform 200K corpus draws, seeds **2026091202–2026091206**. The original query axes, radii, and `±4r32` probe locations remain fixed. The original tolerance stays `0.5r32`; any sampled query row is excluded from its own search. The draws can overlap, as independent draws naturally do. This measures reference coverage reliability, without conflating it with changes to local geometry.

| Head | Both probes covered in original reference | In at least one of five new draws | In all five new draws |
|---|---:|---:|---:|
|2M full 2D|34.81%|57.08%|16.55%|
|6M full 2D|34.86%|56.54%|16.46%|
|6M PCA 2D|34.86%|54.83%|17.63%|
|12M PCA 2D|32.54%|53.20%|17.44%|
|6M PCA 3D|6.05%|12.26%|2.05%|
|12M PCA 3D|4.98%|10.55%|1.42%|

Among originally unsupported 2D query pairs, **33–38%** acquire support in at least one new draw. Among originally supported pairs, **50–57%** fail in at least one new draw. The draw-level mean support rate is fairly similar to the original rate, while individual decisions vary substantially. This is direct evidence that the support label is sensitive to reference coverage.

These remain sample-hit statistics. A disk that misses all five draws may still contain corpus points, and adjacent queries often probe overlapping regions. The much lower 3D hit rate also reflects dimensional sampling geometry; it is not a measured increase in band defects. We did not change the historical detector, classify full-corpus emptiness from these samples, or count the five draws as independent spatial examples.

## The encoder-only graph pilot needs a stronger validity check

For each query, we built mutual-kNN graphs using only its 128 encoder neighbors, with k=5/10/15. The query itself is excluded. At k10, a Fiedler sweep supplies a candidate cut with at least 16 nodes per side; disconnected admissible cuts have conductance zero. This is a graph diagnostic, not a division into semantic classes.

The full benchmark fitted the cap: 32 queries took **0.98 seconds**, predicting about 63 seconds for the complete recipe. We therefore ran all 2,048 queries, including five degree-preserving null graphs per query and three fixed 80% node-subsample stability trials. All **10,240 nulls** met the declared successful-swap dose and preserved degrees; the finite swap recipe is a descriptive comparator, not a calibrated significance test.

The graph construction itself is influential. Median largest-component fractions are **.375 / .836 / .938** at k5/10/15. At k10 the median graph contains **15 components and 12 isolated nodes**. Of 1,237 zero-conductance cuts, **1,140** have fewer than 16 nonisolated nodes on the smaller side; the median such side contains only **two nonisolated nodes**. Isolated nodes can satisfy the original cut's minimum side size while contributing no connected support. This prevents interpreting the raw cut count as widespread semantic ambiguity.

Observed conductance is below all five null values in 1,112 queries, but destroying geometric locality also makes cuts harder in the null. This comparison does not rescue the semantic interpretation. Likewise, raw orientation agreement across subsamples has median .735, while the chance-adjusted Rand index has median only **.140**. The adjusted statistic was added in a labeled interpretation audit after recognizing the effects of partition imbalance; the original raw stability metric remains unchanged.

Zero-conductance queries actually have higher B250 than the others across all six heads. For example, PCA 12M 2D averages .847 versus .675. The measured association can reflect neighborhood density, duplicates, truncation, or graph construction; it is not evidence that ambiguous points are easier to map. No map-defined class was used as encoder truth, and we do not report a single band-defect frequency.

## Exact-coordinate piles

The 90 zero-k32-covariance rows from the broader 200K survey occupy **three query-coordinate groups: 88, 1, and 1 rows**. The 88-row group shares exactly the same stored output near `(6.623e−7, 7.605e−8)`, and each query's 32 map neighbors coincide with it. The two singleton queries, full-corpus IDs **45921489** and **57495634**, have distinct query coordinates but 32 coincident neighbor coordinates. Arrays retain all IDs and coordinate groups.

This establishes output coincidence only. We have not determined whether source inputs are duplicated, embeddings are unusual, preprocessing caused the behavior, or numerical precision/training dynamics are involved. A later input/precision audit is needed before assigning a cause.

## Next useful work

The retrieval and coverage measurements are usable now as separate diagnostics. The graph pilot is useful mainly for revealing what to fix: before relating graph cuts to bands, require connected support on both sides, examine cuts within substantial components separately from disconnected fragments, and report chance-adjusted stability. A revised graph recipe should be frozen and compared with this preserved baseline; it should not replace the result after seeing it. Testing that CPU refinement is inexpensive, but it is not launched here.

For the output pile, the next bounded check is to recover the 88 exact source embeddings and compare input identity, norms, and CPU fp32 outputs of the corresponding model. Keep that causal audit separate from the present descriptive coordinate result.

## Audit and resources

Independent audit passed **4,439 checks**, including panel and reference-draw regeneration, exact query self exclusion, full-sort encoder checks, complete map searches, 240 exhaustive probe-distance checks, all recall arithmetic, graph edge/cut arithmetic, and all 6,144 subsample trials. Four independently accumulated fp64 searches retain the exact same top128 sets. A first audit's arbitrary `5e−7` cross-BLAS score tolerance failed at `5.36e−7`; same-batch scores reproduce bit-for-bit, and the neighbor sets did not change. The initial audit script is preserved and this numerical distinction is recorded rather than altering the truth or any research gate.

Main computation took **72.4 seconds**, the final audit/interpretation pass **11.0 seconds**, plus a short initial audit and figure generation. Peak RSS was **2.51 GiB**, with two CPU threads and a 4 GiB cap, well inside the 15-minute CPU wall allowance. No GPU, training, new embeddings, downloads, or shared site/runtime edits were used. `completion.json` binds the final artifacts; `method.json` remains immutable.
