# Experimental plan for hierarchical basemap clusters

**September 18 owner-directed continuation:** the current product objective is
stable, versioned cluster assignments for British Library CLIP images (owner confirmed), Jina text, and MONET DINO/CLIP maps, progressing from
approximately 1M assignments to 30M text and 103.8M image assignments. Read the
[current delivery plan](plan-stable-cluster-assignments.md) and
[visualization handoff contract](cluster-assignment-pack-contract.md) first.
Clustering is based on frozen source representations or a separate frozen
analysis transform, never on the display UMAP being fine-tuned. Unassigned and
parent-only assignments are valid outputs. Previous results and costs remain
preserved; the old autonomous program and its watchers stay stopped. This new
request authorizes useful clustering continuation, not a silent reset of old
budgets or an unreviewed full-corpus fit.

**September 16 execution update:** the owner now authorizes clustering alongside
basemap CPU evaluation, superseding the earlier scheduling restrictions below.
Bounded E0 preparation and a reviewed CPU/GPU transition are recorded at
`gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/`.
The first matched 100K centroid/PCA/UMAP-density screen has now executed during
CPU scoring; see the [execution log](../logs/process/2026-09-16_clustering-first-screen.md).
Complete EVOC E0 and the full screening budgets remain unadmitted. Use receipts and the
[standing scheduling policy](../coordination/README.md#keep-gpu-execution-independent-of-cpu-scoring).

**Original plan: September 14, 2026. Execution status is updated above; proposed later stages are not allocations.**

Develop a useful semantic hierarchy for the 103,816,750-image MONET corpus and a selected 30M-text corpus, with assignments that can be overlaid on matched 2D and 3D maps. The [literature review](../research/reviews/2026-09-14-hierarchical-clustering.md) gives the evidence and alternatives; the [source audit](../research/reviews/2026-09-14-clustering-source-audit.json) records implementation findings.

The present work is documentation and source inspection only. All sampling, fitting, inference, evaluation scans, geometry builds, and browser benchmarks below belong to a later execution window. Do not enqueue these jobs into the current training window.

## Working hypotheses

| ID | Hypothesis | Comparison that could reject it |
| --- | --- | --- |
| H1 | EVOC discovers more useful variable-size groups than a centroid tree | Matched-granularity human review and neighborhood retrieval at matched assignment coverage |
| H2 | A compact assigner preserves most of that value outside the discovery set | Exemplars versus linear/MLP assignment, plus a larger transductive reference fit |
| H3 | Stratified and residual discovery recover valuable groups missed by uniform sampling | Same discovery budget, independent population test and dedicated rare-group test |
| H4 | A full-data graph or density fit adds enough value to justify its cost | Incremental benefit over the best sample-and-assign result, including rare-group recovery |
| H5 | Faithful support regions help navigation despite map distortion | Point highlighting versus contours versus 3D shells on the same hierarchy and tasks |

Do not optimize hierarchy quality by making its display prettier. Measure group quality in the source embedding space and through representative content. Measure map fidelity separately.

## Input and identity contract

Start with one MONET representation and one text representation. Use CLIP-512 if the immediate target is the public MONET map. For DINO research maps, bind the actual input representation: the September 16 current research substrate is DINO-1536, while the archived PCA-768 transform is a separate representation fitted on a 6M draw. Treat the second image representation as a transfer/semantic comparison after initial screening. Select the text encoder from the actual 30M manifest; use MiniLM-384 only when that is the selected corpus's representation.

Freeze corpus version, row order, source item/document IDs, encoder/checkpoint, prompt/adapter, normalization, PCA transform, and 2D/3D map IDs. Keep near-duplicate image groups and document families together in development and confirmation splits. Report both original population counts and duplicate-adjusted quality.

Use separate data pools:

| Pool | Proposed size | Purpose |
| --- | ---: | --- |
| Discovery ladder | Nested 100K, 250K, 1M, optionally 2M–4M | Fit candidate hierarchies; larger rungs only after memory/time measurement |
| Development queries | 10K per representation | Choose assignment calibration and algorithm settings |
| Locked confirmation queries | 20K per representation | One final comparison, with corpus/document families excluded from development |
| Rare/novelty challenge | Up to 10K additional queries | Sparse groups, rare languages/sources, unusual images, unassigned residuals |
| Neighbor reference | Fixed 250K initially | Shared neighborhood-quality instrument; later a larger reference-density sensitivity check |

The exact numbers are planning defaults, to be frozen before execution. Reuse existing small read-only artifacts when identities and exclusion rules match, but do not call previously exposed projection panels fresh confirmation.

Maintain two sampling arms at equal discovery size: uniform population sampling and stratified discovery sampling. Stratify text by source, language and document family; images by documented source/dedup arms and available diversity metadata. A stratified sample intentionally changes density. Estimate corpus prevalence on an independent population sample or through full assignment counts, rather than interpreting discovery frequencies as population mass. Weighting summaries after a fit does not undo the effect of sampling on a density hierarchy.

## Resource envelope for later execution

The first pilot should run after the current training window or on a separately provisioned worker. It needs no changes to the current training environment. Pin dependencies in an isolated environment and explicitly set thread counts before importing numerical libraries.

Proposed initial limits are **64 GiB host RAM, at most 8 CPU workers, and 16 aggregate CPU-hours** for the screening round. Count CPU-hours as consumed CPU time, not elapsed wall time. Stop a 100K screening fit after 15 minutes wall time; promote larger fits only from measured stage costs. GPU comparisons and assignment-model training have a separate proposed cap of **4 GPU-hours total**, including failed attempts and preparation, on an otherwise available device. These are experimental ceilings, not runtime forecasts or allocations already made.

Before every larger rung, record projected peak host memory, peak device memory, temporary storage, bytes read/written, and wall time from the preceding rung. Require projected peak memory below 70% of the dedicated worker's available budget. Do not use swap as the scaling strategy. Release full-size graph/intermediate buffers before starting unrelated stages.

Choose the eventual 30M/100M worker and budget from measured costs. A full-corpus embedding pass can read hundreds of GB. A GPU-free job can still compete with training through CPU, page cache, RAM, storage bandwidth, or thermal limits, so background CPU execution is not an exemption from the current constraint.

## E0 — implementation correctness and stage instrumentation

This comes before a real scale test. Preserve upstream behavior at a small size and add timers/memory observations for normalization, ANN construction, graph conversion, node embedding, MST, layer extraction, and export.

The EVOC audit found float32 endpoints in both NN-descent updates and MST records, and uint32 CSR offsets. Before any direct fit beyond the exact-ID range, separate integer endpoints from floating distances throughout producers, consumers, Numba signatures, and serialization. Merely widening the final MST array is insufficient.

Use tiny crafted high-ID records to test round trips around 2²⁴, 2³¹ and 2³² without allocating a graph with that many vertices. Test union/find and export through a compact mapping of those IDs. Add offset-overflow guards and account for internal hierarchy IDs up to about 2N. Small synthetic controls should cover duplicates, tied distances, disconnected graphs, all-noise data, one cluster, and a child that is noise at one displayed layer but assigned at another.

Confirm that an external-ANN adapter uses the same self-neighbor convention, score transformation, sorting, and normalization as EVOC. Do not substitute an arbitrary Euclidean graph for its cosine-oriented interface. Keep approx_n_clusters unset for hierarchy experiments: it selects a single layer in the inspected implementation. Use base_n_clusters only for the optional finest-layer count target.

Export layers and strengths from the fitted object instead of returning only labels_. Check the nesting of actual point sets, including residual/noise points, rather than trusting the convenience tree dictionary. Preserve a source-cluster-to-canonical-node mapping.

**Exit:** small-case equivalence where intended; exact endpoint preservation; no silent integer narrowing; correct parent/membership accounting; stage cost measurements. E0 is future work, not a completed test result.

## E1 — discovery quality on matched samples

Run all candidates on the same 100K discovery IDs. Promote only two or three contenders to 250K and then 1M.

| Arm | Initial configuration | Question |
| --- | --- | --- |
| EVOC | k=15, min_samples=5, base_min_cluster_size=25, noise_level=0.5, 50 epochs, fixed seed, automatic 4d layout; retain up to six layers | Does the default-like recipe yield useful scale levels? |
| EVOC context | Change only k to 30 and fix layout dimension to 4 | Is more neighbor support useful independently of layout dimension? |
| EVOC dimension | k=30, layout dimension 8 | Does greater analysis dimension preserve useful distinctions? |
| PCA + HDBSCAN | PCA-32 and PCA-64 fitted on discovery only; min_samples=5, min_cluster_size=25; evaluate EOM and leaves | Can simpler geometry match EVOC? |
| UMAP + HDBSCAN | Cosine UMAP to 10d, k=15, min_dist=0; same density settings | Is the EVOC advantage beyond conventional graph layout? |
| Recursive spherical k-means | Normalize input and every centroid; branching 8, maximum depth 4; stop below 100 members or an unsupported split | What can a compact predictable tree achieve? |
| Graph alternative | Leiden on the same weighted kNN graph; recursive within-parent refinement | Does graph clustering preserve groups lost by node embedding? |

This is a staged screen, not a full Cartesian sweep. Use seed 41 for screening and 41/42/43 only for the finalists. For the stronger EVOC arm, vary base_min_cluster_size over 10/25/100 and noise_level over 0.25/0.5/0.75 one factor at a time on development data if its failure mode warrants it. Fix layout dimension when testing k to avoid a confounded comparison.

Sample-size changes alter density counts. Compare a fixed minimum size with a prevalence-scaled size on the promoted arm; neither rule is automatically correct for rare groups. Match methods at comparable observed cluster counts and at several coverage values instead of requiring the same numerical parameter.

For graph input, compare symmetric support with softly downweighted one-way edges only if graph diagnostics suggest a benefit. Do not begin with strict mutual-edge deletion: the existing project [connectivity diagnostic](../research/markdowns/0270-mutual-neighbor-connectivity.md) found substantial isolation.

**Exit:** choose a discovery method from the joint quality/coverage/cost frontier. A method that wins only by leaving most hard observations unassigned has not automatically won.

## E2 — assignment and the parametric pattern

Freeze the selected hierarchy and its canonical IDs. Fit assignment models on the same high-confidence discovery memberships, while retaining ambiguous examples for abstention calibration.

1. **Multi-exemplar baseline:** retain up to 16 diverse exemplars per leaf initially, with an overall cap of 1M exemplars. Retrieve nearby exemplars in the original normalized embedding space; use distance-weighted votes and per-node distance/margin rejection. A single centroid per EVOC cluster is a separate cheap control, since irregular groups may need multiple representatives.
2. **Linear baseline:** predict the canonical children of a node from the frozen input embedding; calibrate margins on development queries.
3. **Small MLP:** shared d→256→128 feature trunk, with child classifiers on active tree nodes. Compare its speed and fidelity with the exemplar baseline before expanding capacity.

Use parent-conditional routing with an “unresolved within this parent” option. If a point is ambiguous near the root, leave it globally unassigned. Test greedy routing against a small beam of width two to quantify early-routing errors. Train on teacher labels without claiming that teacher strengths are calibrated targets; soft targets need an explicit construction and calibration study.

Evaluate two different questions:

- **Imitation:** hide labels for a subset of points in a fitted teacher hierarchy and ask the assigner to reproduce them. The teacher saw those points during discovery, so label this a transductive teacher-fidelity test.
- **Inductive adequacy:** fit the teacher on discovery only, assign held-out points, then compare against a separately fitted larger reference hierarchy containing those points. Align nodes using discovery-anchor overlap only. Report splits, merges, newly discovered groups, and the fraction with no unambiguous alignment. Do not score only the easily aligned subset without reporting its size.

The larger reference is a comparator, not semantic ground truth. Human content review and neighborhood diagnostics remain independent evidence. If a classifier reproduces the teacher well but both miss a valuable group, revise discovery.

**Proposed exit thresholds:** at least 95% coarse and 90% fine teacher agreement on assigned, aligned confirmation points; show per-cluster macro agreement and coverage, including sparse cohorts. Permit internal-node assignment. A neural assigner must reduce measured end-to-end cost or improve quality enough to justify its added training and calibration. These thresholds are proposed operational targets, not literature-established guarantees.

## E3 — scale assignment and recover missing groups

Stream assignments first over 1M, then 5M, then the selected 30M text corpus and full MONET only when projections fit the resource envelope. Make each output shard independently resumable with its row range, input identity and completion record. Store enough candidate information to recalibrate thresholds without repeating the expensive vector pass where feasible.

Measure rejected fraction, node population drift, source/language composition, exemplar distance distributions, and the largest changes from discovery counts. Sample the rejected population and high-entropy branches for a second discovery pass. Also hold out an entire known group during training to test whether the assigner rejects unseen structure rather than confidently mapping it to a neighbor.

Compare uniform enlargement of the discovery sample with a residual/novelty enrichment of equal size. Use a separate challenge set to assess recovery; do not evaluate a rare group only on examples used to discover it. Add recovered nodes to a new hierarchy version and align old nodes by member overlap and semantic review. Preserve split/merge lineage.

**Exit:** full assignment throughput and storage are measured; macro and rare-group quality survive scale; populations and row joins reconcile exactly. A successful 100M assignment pass is not evidence of a 100M EVOC fit.

## E4 — conditional alternatives if sample-and-assign is insufficient

The [GPU implementation feasibility addendum](#gpu-implementation-feasibility-addendum)
also proposes an early, bounded external-ANN comparison. It can run alongside
E1 in the later execution window; it need not wait for sample-and-assign to fail.

| Trigger | Experiment | Required control |
| --- | --- | --- |
| Rare groups remain missing | Larger EVOC discovery or overlapping regional discovery | Equal-budget uniform expansion; evaluate seam groups and new modes |
| EVOC RAM remains the limiter | Float32 versus int8 discovery; external ANN; staged intermediate release | Neighbor recall, duplicate behavior, rare groups, hierarchy stability; quantization is not just a storage change |
| Density boundaries matter beyond sample fidelity | cuML HDBSCAN with approximate neighbors and overlapping host-data partitions | Same analysis vectors on a smaller CPU HDBSCAN reference; partition/overlap sensitivity |
| A full corpus graph is already useful elsewhere | ParHAC or a constrained Leiden hierarchy | Graph-quality probes, weight/normalization sensitivity and a fixed-leaf nested reference |
| Full graph construction is too costly | FINCH or weighted microcluster hierarchy | Matched centroid-tree baseline; retain mass, radii and minority exemplars |

For cuML, begin on the same 1M inputs used by the finalists. Test documented partition counts 4 then 8 with valid overlap settings, and measure the quality/memory tradeoff before larger rungs. Inspect actual installed-version semantics; current-source observations are not release compatibility tests.

For a microcluster experiment, compare 10K and 100K summaries only after bounding their construction and assignment cost. Weight summaries by member mass, and retain multiple exemplars. Unweighted clustering of means is a distinct baseline, not a validated weighted density approximation.

A direct EVOC-derived 30M/100M fit requires E0's endpoint and offset fixes plus evidence that it improves the outcome. No full-scale rebuild is the default next step.

## Evaluation and decisions

Use a small scorecard rather than one combined score:

| Axis | Measurement | Failure it catches |
| --- | --- | --- |
| Semantic coherence | Blinded typical/diverse/boundary examples; human same-theme judgments | Plausible names on mixed groups |
| Sibling distinctness | Blinded pairs across siblings and between a child and its parent | Arbitrary or redundant splits |
| Coverage | Assigned-leaf, assigned-internal, ambiguous and unassigned rates separately | Quality obtained by silently discarding hard points |
| Rare-group recovery | Precision/recall of curated groups, macro-averaged by group | Dominant clusters hiding minority loss |
| Stability | Node overlap/Jaccard after alignment, VI/ARI at matched cuts, three seeds and nested samples | Fragile partitions; report noise transitions separately |
| Assignment | Micro/macro teacher agreement; rejection of omitted groups; risk versus coverage | Fast confident misclassification |
| Graph evidence | Recall@k on independently checked queries, intra-group neighbor retention, boundary conductance | ANN artifacts mistaken for semantic structure |
| Map support | Held-out contour precision/recall, spatial fragmentation, components per semantic group | Attractive outlines enclosing unrelated points |
| Cost | Stage wall/CPU/GPU time, peak RSS/VRAM, bytes read/written, output size | A cheap final stage masking an expensive pipeline |

Budget the first human review for 30 sibling pairs per representation, balanced across coarse and fine levels and cluster sizes. Show typical, diverse, and boundary members with method names hidden. Record each judgment and uncertainty; use a second reviewer on at least one-third and on disagreements. If reviewer availability is limited, treat automated scores as screening and keep the semantic winner provisional.

Select the final recipe on development evidence, then make one locked confirmation comparison against the strongest baseline. Bootstrap by document/duplicate family and cluster where appropriate, rather than assuming every row is independent. Report macro as well as population-weighted statistics. A source category, an SAE feature or an LLM title is a useful probe, not a ground-truth partition.

Suggested release targets are zero identity or parent-containment violations, no material rare-cohort regression against the strongest baseline, and useful coverage at the chosen browsing depth. Predeclare what “material” means for the application before confirmation. The numeric teacher-agreement targets in E2 do not replace semantic review.

## Export contract

Keep clustering artifacts independent of map geometry:

| Artifact | Minimum fields |
| --- | --- |
| Hierarchy manifest | Corpus/embedding identities, source/code version, sampling recipe, assignment model and calibration version |
| Node table | Stable node_id, parent_id, source layer/cluster, depth, direct and descendant counts, exemplars, label provenance |
| Assignment shards | Stable row_id or bound contiguous row range, assigned node_id, membership status, score and score meaning |
| Optional candidates | Sparse top candidates or routing path; never a dense N×K probability matrix |
| Overlay manifest | Cluster release ID, map ID, coordinate transform, dimension, field definition, bandwidth, thresholds and tile/brick scheme |
| Geometry/index shards | Spatial component ID linked to semantic node ID, bounds, field/mesh LOD, postings references and population mass |

Assignments can stop at internal nodes. Enforce parent_count = direct_parent_count + sum(child_counts). For soft mass, define and test the analogous conservation rule. Global unassigned points remain outside the semantic tree or in a clearly designated unresolved root bucket.

Store uint32 IDs where their ranges are proven sufficient, but use uint64 offsets for large postings and sparse structures. Avoid float IDs in records or rendering attributes that need exact point identity. One uint32 assignment is 400 MB at 100M before optional scores; load it by chunk, not as a browser-wide table.

## E5 — visualization experiments after clustering evidence

Build the first overlay from a small frozen set of real clusters: a compact cluster, a fragmented one, two overlapping siblings, a rare group, and a large parent with unresolved members. Keep their exact member IDs and maps fixed while comparing visual treatments.

**2D sequence:** point highlighting and exemplars → weighted support contours → component-aware contours → adaptive hierarchy frontier. Compare raw-density levels, 50/80/95% within-cluster mass regions, and local composition with a density floor. Use held-out members to evaluate boundaries. Compute global counts from assignments, not from thumbnail representatives.

**3D sequence:** selected-cluster highlighting → slice views → one clipped isosurface → a few sibling volumes with parent context. Test camera-inside behavior, front-surface occlusion, transparency, touch selection, and visibility of rare small groups. Do not infer membership from shell enclosure.

Use sparse bricks or selected-cluster fields with halos. Derive parent fields additively when common kernels are used; retain residual parent mass. Keep field bandwidth separate from hierarchy depth. A contour merge caused by smoothing must not silently merge semantic node IDs.

Initial performance targets, to validate on named desktop and mobile devices, are less than 250 ms p95 for cached cluster selection, less than 1 s for a cold selected overlay, at least 30 FPS during navigation, and a bounded additional mobile overlay budget such as 32 MiB. These are design goals, not achieved measurements. Follow the existing app's chunk residency budgets and measure total memory as well as the overlay increment.

Evaluate tasks rather than visual preference alone: find another item like an exemplar; explain the difference between two siblings; locate all spatial components of a group; identify an outlier; move between the same cluster in 2D and 3D; retrieve exact members. Record completion, wrong selections, missed components and time.

**Exit:** retain the simplest treatment that improves these tasks without implying unsupported contiguity or certainty. The first useful release may be a tree, highlighted members and selected contours; the experiments decide whether metaballs or volumetric regions add value.

## Deliverable order

1. Small-scale discovery comparison and an auditable hierarchy export.
2. Assignment comparison, calibrated abstention and a measured scale forecast.
3. Full-corpus assignments plus rare/residual discovery findings.
4. Selected-cluster 2D and 3D overlays on stable IDs.
5. A decision on whether full-graph/full-density engineering is worth pursuing.

This sequence can stop at a useful coarse taxonomy while preserving a path to finer groups. No experiment should be called successful solely because it finishes at 100M or produces smooth boundaries.

## GPU implementation feasibility addendum

**September 14, 2026; static feasibility assessment, no implementation or experiments run.**

A cuML-style EVOC implementation is technically plausible. The practical first
step is a modular CPU/GPU hybrid, followed by selective GPU ports. EVOC already
uses approximate neighbors; the opportunity is to replace its CPU NN-descent
with a bounded-memory GPU builder and reuse clustering primitives while retaining
the parts of EVOC responsible for its behavior.

### Replaceable stages

| Stage | Proposed implementation | Work and fidelity concern |
| --- | --- | --- |
| Original-embedding neighbors | cuVS all-neighbors, or a qualified existing basemap builder | Relatively small adapter; preserve neighbor IDs, self convention and EVOC distance transformation |
| Graph weights and symmetrization | Retain EVOC initially; later GPU row kernels and sparse operations | Moderate port; avoid creating several full graph copies |
| Label-propagation initialization | Retain CPU initially; later custom GPU aggregation/coarsening | Recursive initialization and update order require validation |
| EVOC node layout | Port EVOC's force/update kernels to CUDA or a suitable GPU-kernel framework | Substantial work: objective, negative sampling, races, scheduling, reproducibility and edge residency |
| Density MST and linkage | Evaluate cuML HDBSCAN/cuVS single-linkage building blocks | Adapter plus semantic tests; an MST of the original high-D graph is not a substitute |
| Multiscale selection | Refactor EVOC to accept a linkage tree; retain CPU selection initially | Preserve minimum-size persistence and multiple layers rather than accepting a flat HDBSCAN result |
| Export | Chunked assignments, canonical nodes and optional strengths | Avoid an N-by-number-of-clusters matrix and unnecessary N-by-number-of-layers copies |

The [cuVS all-neighbors API](https://docs.nvidia.com/cuvs/api-reference/python-api-neighbors-all-neighbors)
supports overlapping partitions and multiple local neighbor algorithms. Its
documented Python output is device-resident int64 IDs with optional float32
distances. At 100M and k=15, those two arrays alone require **18 GB decimal**;
k=30 requires 36 GB. Input batching therefore does not imply bounded final
graph memory. A custom builder writing compact host shards has a different
memory contract and must be evaluated separately.

The project's [MiniLM scale-plan amendments](plan-minilm-100m-v2.md) already
record bounded-memory sharded-IVF and cluster-spill prototypes, and distinguish
their capacity qualification from neighbor-quality evidence. They also record
that plain NN-descent exceeded the card's projected device budget. Reuse these
lessons and builders where appropriate; do not assume their 2M recall transfers
to 100M or their text metrics transfer to image vectors. The newer library API
also differs from the older installed cuVS version described in those notes.

### An adapter must preserve scores, not only neighbor ranks

For normalized floating-point input, the inspected EVOC implementation uses
negative positive-clipped cosine similarity internally and returns a transformed
distance approximately:

    stored = -cosine_similarity if cosine_similarity > 0 else -float32_tiny
    d_evoc = max(-log2(-stored), 0)

The September 16 pinned-source check preserves positive subnormal similarities;
only nonpositive similarities take the tiny fallback. Floating-point behavior
must follow the actual implementation.
If the backend returns cosine distance, convert it back to similarity first;
if it returns squared Euclidean distances between unit vectors, similarity is
1 minus half that distance, subject to numerical clipping. Retain accurate
scores or rerank candidate neighbors using the original representation.
Equivalent rankings alone do not guarantee equivalent graph weights.
[EVOC distance kernel](https://github.com/TutteInstitute/evoc/blob/main/evoc/float_nndescent.py),
[returned-distance transformation](https://github.com/TutteInstitute/evoc/blob/main/evoc/knn_graph.py).

An existing ANN search index is also not automatically the required kNN graph.
For example, an index's navigation edges may be selected for search performance.
Use its search results for each point, excluding self as appropriate and
restoring the expected convention, then validate graph quality.

### Preserve EVOC's distinctive operations

The inspected [EVOC layout](https://github.com/TutteInstitute/evoc/blob/main/evoc/node_embedding.py)
has explicit noise-dependent attraction, its own repulsion, and separate fast
and reproducible update paths. Ordinary cuML UMAP parameters do not establish
equivalence to this objective. A cuML-UMAP-to-linkage-to-EVOC-selection pipeline
is a valuable experimental algorithm, but should be named and compared as a
replacement layout.

Likewise, [cuML HDBSCAN](https://docs.nvidia.com/cuml/26.08/api/generated/cuml.cluster.hdbscan.HDBSCAN/)
and [cuSLINK](https://arxiv.org/abs/2306.16354) provide relevant accelerated
hierarchy primitives, not a ready-made EVOC selection engine. Start with an
adapter around the full linkage tree, then run EVOC's selection. Validate
min_samples conventions, distance units, tied-edge behavior, and preservation
of the information needed at the finest supported scale. Private library
helpers should not become an unversioned production dependency.

There are two distinct neighborhood problems: the original embedding graph
used for layout, and the density/MST structure computed in the resulting compact
layout. Reusing the first as the second changes the algorithm.

### Proposed sequence and effort

These are engineering judgments for someone familiar with this code, not measured
delivery promises:

1. **External-graph interface and GPU-ANN hybrid: days to roughly two weeks.**
   Split graph construction from layout/selection, add a score adapter and
   phase timers, and compare CPU versus GPU-produced graphs on the same
   100K–1M inputs. Correct the ID paths still in use. Run within E1's existing
   future pilot budget.
2. **GPU density/linkage plus retained CPU multiscale selection: roughly one
   to three additional weeks.** First feed identical saved EVOC layouts to
   both density engines. This isolates backend effects from changed layout.
   Expose selection from linkage instead of recomputing the tree.
3. **Faithful GPU layout prototype: several further weeks.** Begin with a
   direct, well-instrumented implementation before optimizing memory. Compare
   update equations and small fixtures, then distributions of cluster results
   across seeds; parallel execution need not be bitwise identical.
4. **Reliable 30M–100M execution: a multi-month engineering possibility.**
   The uncertain work is memory scheduling, large sparse-index correctness,
   checkpoint/resume, graph traffic, and quality qualification. A 1M prototype
   does not establish this estimate or outcome.

The most promising memory design keeps the compact layout resident, streams
edge batches, and avoids retaining every graph representation and per-edge
schedule simultaneously. At 100M, four float32 coordinates occupy only 1.6 GB,
but graph traffic and density/hierarchy state remain large. On-demand schedules
or stochastic edge sampling could save memory, but any changed sampling law is
an algorithmic experiment, not a behavior-preserving optimization.

Measure the share of wall time spent in each stage before deciding where to
port next. If ANN takes 80% of runtime and becomes 10 times faster, total
speedup is only about 3.6 times; if it takes 95%, the same improvement yields
about 6.9 times. These are Amdahl-law examples, not EVOC measurements.

The [MLSys 2026 out-of-core UMAP paper](https://proceedings.mlsys.org/paper_files/paper/2026/hash/0badcb4e95306df76a719409155e46e8-Abstract-Conference.html)
supports the partition-and-overlap engineering approach. It does not establish
that EVOC has the same bottleneck shares or clustering quality. The early
external-ANN experiment is worthwhile even if the eventual production design
remains sample discovery plus full-corpus assignment.
