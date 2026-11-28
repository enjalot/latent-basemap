# Investigating bands in large-corpus projections

**Machine:** GSV  
**Date:** September 11, 2026  
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/band-investigation-20260911/`; scripts `gsv:/home/enjalot/code/latent-basemap/experiments/sandbox/band_{scan,forensics,gallery,projection_canary,snapshot_paths,fullcorpus_crops,audit}.py`.  
**Review gallery:** [12 cases and 273 original images](http://gsv.local:5194/band-review.html).

## What we can say now

There are several phenomena hiding under “bands.” The first audit found coherent thematic corridors, mixed regions with poor encoder-neighbor preservation, and individual inputs whose mapped positions are sensitive to small feature changes. Actual saved fine-tuning checkpoints also show substantial, non-monotonic movement for one of the selected images. We have **not** established a single cause, or that the 12M head consistently removes bands.

The useful target is **unsupported connections and unstable placement**, not making every thin structure disappear. Erasing a real transition could make a prettier but less faithful map. The three newly approved training pilots keep their original definitions and gates; these observations do not alter them after approval.

## Data and detector

Sampled the same 200,000 image positions uniformly without replacement from all **103,816,750** rows, seed 9111705. Full-corpus ordering is 19,344,847 original-pool rows followed by 84,471,903 complement rows. “Full ID” in these receipts means a position in that ordering, not the separate MONET identity column. Membership joins use the saved nested training-position arrays.

Compared saved DINO 2M full-dimensional, 6M full-dimensional, 6M PCA768 and 12M PCA768 2D projections. The last two share a PCA basis. Saved 6M/12M PCA 3D twins supply additional matched-point comparisons. I did not find a DINO 4M rung in these assets; a CLIP 4M comparison would change encoder as well as head size and must be labeled separately.

A custom geometric screen looks for elongated local neighborhoods at k=32 and k=96, points on both sides of their principal axis, and denser endpoint probes four local radii away. Thresholds were recorded before the survey. This is a **candidate finder**, not an established band-quality metric. Twelve high-contrast, spatially separated examples were selected for exploratory inspection, three per head; every selected case is retained in the gallery.

| 2D head | k32 linearity ≥.9 | Strict candidate points / 200K |
|---|---:|---:|
| 2M full | 3.35% | 92 |
| 6M full | 3.91% | 65 |
| 6M PCA768 | 5.67% | 58 |
| 12M PCA768 | 5.10% | 124 |

The 12M PCA head has slightly fewer locally elongated neighborhoods than 6M PCA, but **more** strict candidate flags. Neither count measures the number or visual prominence of connected bands. Sampling, local density and detector geometry matter. These mixed results cannot confirm the owner’s visual impression as a global scaling law. Coverage, training dose and other recipe differences also prevent a causal attribution to head size.

## Three contrasting examples

For each case, take 16 center images and 16 images at each geometric endpoint. Compute exact full-dimensional, normalized DINO neighbors against the fixed 200K reference. B250 recall is the fraction of each center image’s encoder k15 found within its closest 250 map points; self is excluded. This reference-specific diagnostic is separate from the canonical 250K-reference instrument. Its 200K sampling can miss rare or very narrow structures in the complete corpus.

| Case | What the images show | 6M PCA B250 | 12M PCA B250 | 12M PCA 3D B250 |
|---|---|---:|---:|---:|
| [3: gym equipment](http://gsv.local:5194/band-review.html#case-3), row 86936104 | Exercise machines in the center; cardio equipment at one end and weightlifting at the other | 1.000 | 1.000 | 1.000 |
| [4: printed landscape/interior](http://gsv.local:5194/band-review.html#case-4), row 51226518 | A mixed center; landscape artwork at one probe and floor plans at the other. The query’s encoder neighbors include printed curtains/textiles | .579 | .613 | .621 |
| [10: clothing](http://gsv.local:5194/band-review.html#case-10), row 43433949 | General clothing between shirt and other garment groups; the query’s encoder neighbors are predominantly dresses | .454 | .388 | .633 |

These descriptions are visual observations, not independently validated semantic cluster labels. In case 3, “gym-related” is a plausible broad theme, but perfect B250 is not perfect fine ordering: 12M B15 is only .467 and B50 .888. The compact region keeps the relevant neighbors nearby while rearranging their nearest ranks.

Case 4 motivates distinguishing a multi-content image from accidental placement in a mixed neighborhood. Case 10 shows that additional training coverage does not improve every region, and an extra dimension can help a region that remains poor in 2D. The 3D head is another learned model, not ground truth or an isolated proof of a dimensional limit; existing twin comparisons also carry recipe differences.

A subsequent bounded CPU pass streamed **all 103.8M saved coordinates** into the frozen windows for cases 3, 4 and 10. The gym corridor persists at full density in every head; the windows contain 164,945–171,734 images. This rules out the 200K subsample inventing that particular visible structure. Some other matched endpoint sets spread across a large portion of another head, so their comparison window spans much of that map. Full-corpus raster panels use separate log-count scales and are not a density-rate comparison. See the gallery’s complete-corpus section and `fullcorpus-crops.json` in the archived receipts.

The stored prototype-affinity entropy uses an arbitrary temperature .05. It is a descriptive affinity statistic, **not a calibrated probability of semantic indecision**. Endpoint groups were chosen in map space, so their apparent separation cannot serve as independent evidence that they are true clusters.

## Projection and sensitivity checks

Reprojected the case queries and endpoint controls on CPU using frozen pre-pilot code and each checkpoint’s original preprocessing. Full heads consume stored FP16 values cast to FP32; PCA heads apply the saved PCA to those raw values, then normalize. Checked batch size 1 against 36. Recomputed coordinates closely match saved projections: maximum coordinate errors range from 5.7e-6 to 1.06e-4; all are below .001 of the corresponding local k32 map radius. The 6M PCA error narrowly **fails the initial absolute 1e-4 diagnostic tolerance**; this was retained in the receipt rather than relabeled a pass. These observed differences are too small to explain the inspected structures. This sample check does not exclude voxel-rendering effects elsewhere.

Applied ±5% of the distance to a real encoder-reference neighbor, both along that neighbor direction and along a matched-length random direction. A few inputs move many local map radii, while most probes move much less. The center-panel median shift/local-radius is .197 for 6M PCA versus .045 for 12M PCA, but the selected panel is small, heads have different local radii, and 12M still has large individual sensitivities. This is evidence that sensitive regions exist, **not** a population estimate or a proven explanation of every band. Perturbed feature vectors need not represent real images.

A continuous ReLU projector can interpolate through a narrow transition between regions. The important empirical question is whether actual corpus points occupy that transition and whether their encoder neighborhoods justify it. An interpolated feature path alone cannot establish either fact.

## Actual fine-tuning snapshots

Projected the same case queries and endpoint controls through the original DINO arrival T0 and card006 IN/OUT replay checkpoints at 35K, 70K and 140K successful updates. This is a different model family from the ladder, explicitly labeled in the receipt. Movement is in the native frame divided by the fixed original T0 radius 33.6717. No alignment was fitted on the selected images and no training-membership claim was inferred.

For case 4’s query, IN replay displacement from T0 is **.0718 → .0088 → .2230** at those checkpoints. OUT replay gives **.0482 → .1485 → .0058**. This is real, non-monotonic saved-model movement, not a viewer-generated morph. It does not yet establish which semantic cluster was entered, or the path between checkpoints. Most endpoint controls move much less. See `gsv:/data/latent-basemap/sandbox/overseer-codex/band-investigation-20260911/snapshot-paths.json` and `gsv:/data/latent-basemap/sandbox/overseer-codex/band-investigation-20260911/snapshot-movement.png` under the asset directory above. This selected panel does not replace the full confirmation results: card006’s original coverage and deployment failures stand.

## What the literature covers

- **Map-continuity reliability** studies competing placements and misleading separation using a leave-one-out embedding map. It motivates pointwise sensitivity diagnostics. Its argmin map can be discontinuous; our neural network is continuous, so the theorem cannot be transferred literally. Updated the existing draft citation to the 2025 publication and corrected that applicability claim. [Liu, Ma and Zhong](https://arxiv.org/html/2410.16608v2).
- **Steadiness/Cohesiveness** assess false grouping and fragmentation between representation and projection. These address inter-cluster reliability beyond ordinary neighbor recall. [Jeon et al.](https://arxiv.org/abs/2107.07859).
- **MING** overlays input and map neighbor graphs to locate false and missing relationships. Added a reference note; the gallery currently presents matched neighborhoods rather than a complete MING implementation. [Colange et al.](https://arxiv.org/abs/1909.12902).
- **3D synthetic probes** reveal topology, placement and density artifacts with known original geometry. Our learned 3D twin is useful for comparison but lacks that ground-truth status. [Chen et al.](https://journals.sagepub.com/doi/10.1177/14738716261434908).
- **Compressibility barriers** establish limits for neighborhood-preserving visualization in general graph settings. They do not prove that a particular MONET band is necessary, or give this corpus a measured 2D ceiling. [Snoeck et al.](https://proceedings.mlr.press/v313/snoeck26a.html).
- **Nonparametric out-of-sample repulsion** is relevant background but not a direct explanation here: our inference applies no test-time negative-sampling forces. Added that correction to the existing note. [Islam and Fleischer](https://arxiv.org/html/2606.04451v1).

## Next discriminating measurements

1. **Extend the completed three-region full-corpus raster check to extracted image cohorts.** Retain actual IDs and use source/membership-matched ordinary regions as controls. Test detector stability over reference sizes and spatial scales before reporting a prevalence or head-size trend.
2. **Measure representation support independently of the map.** Establish endpoint groups from encoder neighborhoods, inspect their images, then measure cross-group encoder edges, shared-neighbor support and how affinity changes along real band points. High mixed support suggests a real transition; unsupported map edges indicate false connections. Report a profile of support, distortion, density and sensitivity rather than one opaque “ambiguity score.”
3. **Track more real training checkpoints for the unstable examples.** Measure movement relative to their own encoder neighbors and fixed endpoint groups, alongside representation-preserving image perturbations. Distinguish coordinated movement of a real group from an isolated point leaving its neighbors. Evaluate native movement separately from rigid frame changes.
4. **Compare an actual local nonparametric map and a clean 2D/3D pair on the same neighborhood.** A locally recoverable structure suggests a global-layout/projector problem; repeated dimensional improvement supports a capacity constraint. Neither alone proves a universal topological necessity. Any additional GPU training needs its own allocation.

The approved collision, replay-refresh and local-scale pilots test complementary interventions, but they are not yet experiments proving the origin of these bands. Their existing quality guards are important: sharper separation must not destroy genuine connections.

## Audit and reproducibility

CPU-only jobs used 2–3 threads and 4–8GiB memory limits. No band-related GPU training or full-corpus re-embedding was launched. Original projection manifests, checkpoint hashes, selected full IDs, source provenance, per-query neighbors, all case comparisons, thumbnail byte hashes and source-code hashes are retained. An independent brute-force check of selected encoder/map neighbors, coordinate row identity and detector flags passed (`audit.json`). The first reporting version is preserved as `forensics-result-v1.json`; the current version adds B15/B50/B2000 and explicitly caps 3D self-excluded sets at B250. The gallery and all referenced images returned HTTP200 on GSV.

## Follow-up completed: real corridor cohorts and matched controls

The [second CPU analysis](2026-09-11_band-support.md) extracts actual full-corpus IDs in three fixed thin corridors and samples 48 new rows per case, with matched ordinary controls. Gym B250 remains nearly complete; the mixed and clothing corridors have almost no encoder-neighbor support from the selected endpoint groups. This favors investigating their own local groups rather than labeling them semantically indecisive between those endpoints. Clothing B250 improves from .8792 in the12M PCA2D head to .9181 in its3D twin, but model differences prevent a causal dimensionality claim. Fine ordering and directed edge thresholds remain reference-sensitive. The [gallery follow-up](http://gsv.local:5194/band-review.html#support-v2) includes plots and24 new original image thumbnails. Exact-neighbor/aggregate and browser audits passed; no GPU training was used.
