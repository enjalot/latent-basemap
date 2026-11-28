# Hierarchical clustering for hundred-million-point basemaps

## Recommendation

Build a versioned semantic hierarchy from embedding vectors, attach a fast assignment function to it, and derive separate spatial overlays for each 2D and 3D map. The most promising first experiment is **EVOC on representative discovery samples, followed by exemplar-based and learned assignment**, compared with a recursive spherical k-means baseline. Keep full-data density clustering and graph hierarchy construction as conditional alternatives.

EVOC is particularly relevant because it combines embedding-oriented neighborhood construction with multiscale density clustering. However, **the inspected implementation is unsuitable for an unmodified 30M or 100M fit**: both neighbor-update buffers and minimum-spanning-tree edges encode vertex IDs in float32. Integers cease to be uniformly exact above 2²⁴ = 16,777,216. Additional uint32 graph-offset casts constrain denser graphs. These are source-level correctness findings, independent of whether enough RAM is available; no large-data failure was reproduced here. [EVOC neighbor updates](https://github.com/TutteInstitute/evoc/blob/main/evoc/float_nndescent.py), [MST implementation](https://github.com/TutteInstitute/evoc/blob/main/evoc/boruvka.py), [embedding offsets](https://github.com/TutteInstitute/evoc/blob/main/evoc/node_embedding.py).

There is a practical analogue of parametric UMAP: discover groups on a subset, then learn an inductive assignment function. HAL-X provides an especially relevant precedent. Neural deep-clustering methods also exist, but learning an entirely new representation is a larger undertaking than adding an assignment model to the existing frozen embeddings. The central unresolved question is whether a sample-derived hierarchy preserves rare and ambiguous groups when extended to the corpus.

The [experimental plan](../../guides/plan-hierarchical-basemap-clustering.md) specifies the comparisons, resource limits, evaluation, and promotion decisions. The [source audit](2026-09-14-clustering-source-audit.json) records 19 inspected implementation files with Git blob hashes and relevant excerpts. Software observations refer to those bytes, accessed September 14, 2026; they do not assert the behavior of every release.

## Existing assets and integration gaps

The MONET corpus already has 103,816,750 images in a defined projection row order. The current documented profiles include CLIP ViT-B/32 at 512 dimensions and DINOv2 ViT-g/14 reduced through a saved, centered PCA-768 transform and L2 normalization. Each profile has separately trained 2D and 3D heads. That distinction matters: the same clustering can follow both heads when its source representation is identical, while CLIP and DINO define different notions of similarity. [Local full-corpus specification](../../../latent-craft/docs/full-corpus-monet.md).

For text, use the actual selected corpus manifest and encoder identity rather than treating “30M text” as one universal embedding space. Existing MiniLM planning uses 384-dimensional vectors; Jina work includes 768-dimensional representations. Prompt, adapter, normalization, language mix, and document/chunk identity are part of the clustering input. A taxonomy trained on MiniLM cannot simply classify Jina vectors. [MiniLM plan](../../guides/plan-minilm-100m-v2.md), [embedding log](../../logs/topics/embeddings.md).

The local latent-scope implementation already defaults EVOC to the original embeddings. Its wrapper returns only the selected flat label vector, losing the other layers and their strengths. It also deliberately suppresses EVOC convex hulls, because embedding-derived groups can occupy distant map regions. This is an existing integration limitation, not a hypothetical visualization concern. Its dependency range allows EVOC 0.3 and later below 1.0, while the lockfile records 0.3.1; the upstream files reviewed here are a separate source snapshot. [Clustering wrapper](../../../latent-scope/latentscope/scripts/cluster.py), [dependency lock](../../../latent-scope/uv.lock).

latent-craft already provides occupied voxel chunks, row-to-voxel lookup, and per-map manifests. These are suitable attachment points for cluster sidecars and aggregated fields. Projection row order must remain distinct from source-shard order and voxel order. A cluster release should retain stable row identities, with a separate overlay release for each map geometry. [Manifest writer](../../../latent-craft/pipeline/src/lsvoxel/chunkpack/manifest.py).

The existing literature file named [0014-evoc.md](../markdowns/0014-evoc.md) describes ClusterLLM, not EVOC. Its historical name should remain stable, with an explicit pointer to the new EVOC note. Prior notes on HDBSCAN, Leiden, BIRCH, stability, and projection quality remain useful background, but the present recommendation rests on primary sources and inspected implementations.

## Literature and implementation comparison

### Density hierarchies: HDBSCAN, PLSCAN, and EVOC

HDBSCAN constructs a hierarchy using mutual-reachability distances, condenses it, and extracts clusters with noise. Its approximate prediction facility assigns new observations relative to an existing fitted clustering; it does not discover the hierarchy that a combined refit would produce. This is useful for deployment but cannot recover a missing rare group. The Python implementation keeps prediction data and performs neighbor queries before determining the assigned cluster and strength. [Prediction documentation](https://hdbscan.readthedocs.io/en/latest/prediction_tutorial.html), [prediction implementation](https://github.com/scikit-learn-contrib/hdbscan/blob/master/hdbscan/prediction.py). [^1]

PLSCAN changes the selection axis: it identifies persistent leaf clusters across minimum-cluster-size thresholds, rather than requiring one fixed threshold. Its paper reports favorable low-dimensional timings through 1.28M points and explicitly notes worsening space-tree performance at higher dimensions. This is relevant evidence for multiscale discovery, not evidence of a 100M high-dimensional implementation. EVOC references this work for its selection approach. [PLSCAN paper, especially §§5–6](https://arxiv.org/pdf/2512.16558). [^2]

EVOC first builds an approximate nearest-neighbor graph for embedding vectors, obtains a compact node embedding, then builds density-clustering layers. The graph-layout stage is transductive: it optimizes coordinates for the supplied vertices. It is not a neural encoder with a new-point transform. At the default 15 neighbors, the automatic layout dimension is four, not the displayed basemap's two or three. [Core implementation](https://github.com/TutteInstitute/evoc/blob/main/evoc/clustering.py). [^3]

The official EVOC benchmark provides useful evidence of quality and speed on labeled datasets, but its evaluation gives EVOC the best layer according to target-label ARI. It also reports ARI/AMI on the assigned subset, excluding noise. A fair local comparison must select parameters on development data, freeze them before confirmation, and report coverage alongside quality. The benchmark cannot justify extrapolating its runtime advantage to 100M. [Benchmark code and discussion](https://evoc.readthedocs.io/en/latest/benchmarks.html). [^4]

**Practical judgment:** use EVOC as the leading discovery candidate. Use HDBSCAN with PCA and with a modest-dimensional UMAP as controls, so the comparison separates density selection from the effect of learned geometry. A 2D-only baseline is insufficient.

### Parametric and inductive clustering

“Parametric clustering” can mean a statistical model such as a mixture distribution, a learned classifier that reproduces a clustering, or a neural model that jointly learns representations and assignments. For basemaps, the second meaning is the closest operational match to parametric UMAP.

HAL-X discovers initial groups on a downsample, uses classifier separability in the original feature space to construct a hierarchy, and predicts labels for additional points. Its real application includes 25.9M cells measured with 34 markers. The paper's design target of up to 100M is distinct from that real-data benchmark. This is strong architectural precedent, with a substantial domain and dimensionality gap to MONET and text. [HAL-X paper](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010349). [^5]

DEC learns representations and cluster centers through a clustering objective. DeepCluster alternates clustering and representation learning; its authors' repository describes a related scaled setup using 96M images. SwAV learns through prediction of assignments across augmented views. These establish that neural assignment learning is practical, but neither their representation-quality results nor their prototype counts establish a clean browsable hierarchy. Their objectives may favor partitions useful for feature learning over groups useful to a person. [DEC](https://arxiv.org/abs/1511.06335), [DeepCluster implementation](https://github.com/facebookresearch/deepcluster), [SwAV](https://arxiv.org/abs/2006.09882). [^6][^7][^8]

SCAN separates representation learning from clustering and uses neighbor consistency; TreeVAE explicitly learns a hierarchical latent model. Both are useful later references if a fixed teacher and classifier fail. Neither inspected paper supplies a directly transferable 30M–100M frozen-embedding hierarchy recipe. [SCAN](https://arxiv.org/abs/2005.12320), [TreeVAE](https://arxiv.org/abs/2306.08984). [^9][^10]

**Recommended experiment:** compare a multi-exemplar nearest-neighbor assigner, a linear head, and a small hierarchical MLP on the same frozen embeddings and teacher hierarchy. The baseline assigner is inductive but not a neural parametric model. It establishes whether neural inference adds value. Teacher membership strengths are useful ranking signals, not calibrated probabilities.

A hierarchical router can assign a point to an internal node when its parent is clear but its children are ambiguous. This is preferable to forcing every point into a leaf. A frozen router will still need periodic discovery on rejected points and new corpus slices; confidence alone does not prove that an unseen group has been detected.

### Centroid trees and compression

Recursive spherical k-means supplies a compact, predictable hierarchy and fast batch assignment. On normalized embeddings, dot-product routing is natural. FAISS provides spherical centroid normalization and efficient assignment primitives, but the recursive taxonomy, stopping criteria, open-set rejection, and parent relationships are application code. Its clustering implementation subsamples above the configured points-per-centroid limit, so a call presented with 100M rows must not be described as having optimized on every row without checking the actual sample. [FAISS clustering code](https://github.com/facebookresearch/faiss/blob/main/faiss/Clustering.cpp), [parameters](https://github.com/facebookresearch/faiss/blob/main/faiss/Clustering.h). [^11]

Scikit-learn's BisectingKMeans is a convenient CPU reference for a splitting tree, while BIRCH supports incremental clustering-feature summaries. Neither should be assumed to be an optimal semantic hierarchy for normalized high-dimensional embeddings. In particular, a compression tree reflects its construction rules, and centroid compression can remove small density modes. [BisectingKMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.BisectingKMeans.html), [BIRCH](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.Birch.html). [^12]

**Practical judgment:** recursive spherical k-means is the necessary engineering baseline and possible first production result. A microcluster route is a secondary experiment: retain weights, radii, and multiple exemplars, then build a hierarchy over those summaries. Running unweighted EVOC on centroids gives every centroid equal mass and changes the density problem. It is not a full-data approximation merely because every point contributed to a centroid.

### Sparse graph hierarchies

Leiden provides well-connected communities under its algorithmic guarantees and is a strong graph-clustering comparator. However, independently optimized resolutions need not form nested partitions. A resolution sweep must not be relabeled as a tree. Recursive within-parent Leiden or agglomeration of fixed leaves can enforce a hierarchy, at the cost of changing the optimization problem. Connectivity in an embedding graph also does not imply contiguity in either displayed map. [Leiden paper](https://www.nature.com/articles/s41598-019-41695-z), [resolution-profile implementation](https://github.com/vtraag/leidenalg/blob/main/src/leidenalg/Optimiser.py). [^13]

FINCH creates hierarchies from first-neighbor relations and reports datasets through 8.1M observations. The inspected Python implementation supports an ANN path, an optional FAISS path, and connected-component construction. It still converts the input to contiguous float32, and contains a conditional dense adjacency conversion in its similarity-pruning path. Cheap sparse relations do not eliminate vector residency or every dense operation. [FINCH paper](https://arxiv.org/abs/1902.11266), [implementation](https://github.com/ssarfraz/FINCH-Clustering/blob/master/finch/finch.py). [^14]

SCC reports a 30-billion-query application, and TeraHAC evaluates graphs with up to eight trillion edges. These demonstrate that hierarchical clustering at this scale is algorithmically possible. Their distributed settings and graph objectives are distinct from running a Python density clusterer over 100M vectors. Graph construction costs and missing similarity edges remain part of the end-to-end problem. [SCC](https://arxiv.org/abs/2010.11821), [TeraHAC](https://arxiv.org/abs/2308.03578). [^15][^16]

Google's public graph-mining library contains shared-memory implementations, including ParHAC. The inspected ParHAC entry points use configurable approximation/weight thresholds and produce a dendrogram. This is a concrete codebase to investigate if a reusable corpus graph is affordable. It should not be equated with the distributed TeraHAC benchmark system. [Library scope](https://github.com/google/graph-mining), [ParHAC code](https://github.com/google/graph-mining/blob/main/in_memory/clustering/hac/parhac.cc). [^17]

**Practical judgment:** prioritize a graph method if representative-sample discovery misses valuable rare structure, or if an existing full-corpus graph is reusable with correct identities and metrics. First compare graphs with independent neighbor-quality probes. In particular, existing local work found severe fragmentation under strict mutual-neighbor deletion; mutual edges are an experimental choice, not a safe universal default. [Local connectivity findings](../markdowns/0270-mutual-neighbor-connectivity.md).

### GPU density clustering

Current cuML documentation supports approximate neighbor construction and host-resident inputs partitioned into overlapping batches. The inspected implementation chooses host memory when knn_n_clusters exceeds one. This is a materially more promising large-data density candidate than assuming all input vectors must fit on one GPU. It still allocates per-point clustering state and must be tested for host RAM, transfer cost, neighbor quality, and hierarchy fidelity. [Documented batching](https://docs.rapids.ai/api/cuml/legacy/api/generated/cuml.cluster.hdbscan.hdbscan/), [implementation](https://github.com/NVIDIA/cuml/blob/main/python/cuml/cuml/cluster/hdbscan/hdbscan.pyx). [^18]

This path deserves a later matched-sample comparison and scale pilot. It is neither an EVOC GPU implementation nor proof that the complete job fits the current machine. Keep any future installation isolated from the training environment.

## EVOC engineering audit

| Finding | Evidence in inspected code | Consequence |
| --- | --- | --- |
| No fitted new-point assignment API | EVoC exposes fit, fit_predict, layers and a tree; no predict, transform or partial_fit implementation | Sample-and-assign requires an additional model or exemplar index |
| Whole-input normalization | knn_graph scans norms and creates float32 contiguous data when needed | A float16 or non-normalized input can trigger a large copy |
| Substantial neighbor workspace | Neighbor heap has int32 IDs, float32 distances and uint8 flags; old/new candidate IDs and priorities are separate arrays | The final kNN graph is only a fraction of peak RAM |
| Float32 vertex IDs | NN-descent update triples and Borůvka MST triples mix endpoints and distances in float32 | Correctness barrier above the exact-integer range; fix both paths |
| Narrow edge offsets | Node embedding casts CSR indptr to uint32 | Graphs above 2³²−1 entries cannot use that representation |
| Layout copies and schedules | COO conversion, endpoint arrays, four float32 per-edge timing arrays, update coordinates | Reducing vector dimension does not remove graph-memory costs |
| Density stage makes another tree | build_cluster_layers builds a KD-tree and performs Borůvka in the node embedding | Replacing high-dimensional kNN alone does not solve the whole pipeline |
| Dense per-point output layers | Each selected layer retains labels and strengths | Store a compact canonical hierarchy and bounded per-point assignment state |
| Optional tree reconstruction is costly | cluster_tree_ lazily reconstructs relationships by sorting labels across layer pairs | Export canonical relationships directly where possible |
| Duplicate detection is automatic in estimator | fit_predict requests a set of duplicate pairs | Highly duplicated corpora can incur additional set storage and scan cost |
| Target cluster count can disable hierarchy | approx_n_clusters takes a single-layer branch | Use base_n_clusters for a finest-layer target, or leave counts unconstrained |

The supporting functions and exact blob identities are recorded in the [source audit](2026-09-14-clustering-source-audit.json). These observations suggest four separable extensions: an external-graph input, integer-safe internal records, export of persistent tree state, and an inductive assignment component. They should be developed and measured separately.

There is also an integration trap in the inspected Toponymy EVoCClusterer: it forwards min_clusters as approx_n_clusters. Against the inspected EVOC semantics, that selects a single layer. Several accepted wrapper settings are not forwarded in that constructor. Use Toponymy's labeling ideas, but verify the adapter before relying on it to preserve the hierarchy. [Toponymy adapter](https://github.com/TutteInstitute/toponymy/blob/main/toponymy/clustering.py). [^19]

### What “scaling EVOC” could mean

**Extend assignments from a sample.** This has the lowest likely engineering cost and fits the existing pretrained-map workflow. It approximates a sample-defined taxonomy, not a full-data EVOC fit. Missing modes and incorrect confidence are the main scientific risks.

**Process overlapping partitions.** This bounds working sets, but independently clustering shards and merging centroids does not preserve global density connectivity. Overlap, cross-partition candidate edges, boundary queries, and a global merge criterion all need validation. Assigning shard numbers as hierarchy parents would create storage structure masquerading as semantic structure.

**Build a full EVOC-derived implementation.** Repair ID/offset handling; expose external ANN inputs with exact distance semantics; release intermediate graphs; stage layout and MST construction; compact outputs; measure the candidate buffers and graph copies. This is a serious engineering branch, justified only if full fitting gives useful gains over inductive assignment.

Float EVOC neighbors are based on cosine-oriented calculations, with transformed distance values consumed by graph construction. A replacement ANN backend must reproduce that interface; handing it raw Euclidean distances or arbitrary FAISS scores is not sufficient. Likewise, uint8 selects a binary/Jaccard path, not generic 8-bit quantized cosine. [Neighbor implementation](https://github.com/TutteInstitute/evoc/blob/main/evoc/knn_graph.py), [membership construction](https://github.com/TutteInstitute/evoc/blob/main/evoc/graph_construction.py).

## Capacity arithmetic

The following are **raw decimal GB estimates**, not measured peaks or available-memory claims. For N points, d dimensions, k neighbors and L layers: vectors require Nds bytes; one int32-ID/float32-distance kNN result requires 8Nk; a label plus float32 strength requires 8N per layer if labels are compacted to int32.

| Payload | 30M points | 100M points |
| --- | ---: | ---: |
| 384d float32 vectors | 46.08 GB | 153.60 GB |
| 512d float32 vectors | 61.44 GB | 204.80 GB |
| 768d float32 vectors | 92.16 GB | 307.20 GB |
| 768d float16 vectors | 46.08 GB | 153.60 GB |
| 768d int8 vectors | 23.04 GB | 76.80 GB |
| 64d float32 analysis vectors | 7.68 GB | 25.60 GB |
| k=15 directed neighbor result | 3.60 GB | 12.00 GB |
| k=30 directed neighbor result | 7.20 GB | 24.00 GB |
| 4d float32 node embedding | 0.48 GB | 1.60 GB |
| One int32 label + float32 strength | 0.24 GB | 0.80 GB |
| Ten such output layers | 2.40 GB | 8.00 GB |
| uint32 leaf IDs alone | 0.12 GB | 0.40 GB |

For the actual MONET N, multiply the 100M column by 1.0381675. A 768d float32 corpus is approximately 318.9 GB; a compact 2D+3D float32 coordinate pair is approximately 2.08 GB. These quantities describe different stages and should not be confused with browser transfers.

EVOC's default k=15 gives max_candidates=22. Its four candidate arrays alone require 16 × N × 22 bytes: **35.2 GB at 100M**, before the 13.5 GB neighbor heap, normalized vectors, random-projection leaves, update buffers, or allocator overhead. Candidate phases and layout phases do not necessarily peak simultaneously; only stage instrumentation can establish the actual maximum.

After symmetrization, a k=15 graph can approach 3B entries at 100M. Four float32 scheduling arrays would then be 48 GB; COO and endpoint copies add more. k=30 can approach 6B entries, exceeding uint32 offsets. Signed-int32 sparse offsets can become a problem even earlier, so widening only the explicit uint32 cast is insufficient.

A full float32 100M-by-100M distance matrix would require 40 PB. A proposed algorithm or optional library path that forms it is disqualified. Dense per-point soft membership is also unattractive: 100M by 10,000 float32 cluster scores is 4 TB. Stream sparse top candidates or hierarchical paths instead.

Do not predict wall time from the literature's small benchmarks. Measure points/s, effective bytes/s, temporary bytes, and each stage independently. Even the lower bound of reading 318.9 GB takes about 5.3 minutes at a sustained 1 GB/s, before assignment or writes; repeated random access can cost much more. This is illustrative arithmetic, not a throughput forecast.

## A hierarchy that remains useful on the map

“Clean” should mean coherent examples, distinguishable siblings, recoverable small groups, stable identities, and honest uncertainty. It cannot always mean one compact polygon per cluster. The same image can belong to visual-style and subject-matter groupings; the same document can concern several topics. Begin with a primary navigation tree and optional secondary facets rather than forcing every valid relationship into one taxonomy.

Preserve three layers of meaning:

1. **Semantic membership:** a versioned hierarchy in the chosen embedding representation.
2. **Spatial support:** where those members appear in a particular map, possibly in several disconnected regions.
3. **Visible detail:** the selected tree frontier and geometry resolution appropriate to the current view.

The frontier should contain no ancestor together with its descendant as competing peers. Some branches can be expanded farther than others. Provide an explicit hierarchy control so camera zoom is not the sole determinant of semantic granularity.

Use one hierarchy for matched 2D/3D representations, with separate spatial components and field pyramids. Distortion diagnostics should measure both false visual merging and fragmentation. The local Steadiness/Cohesiveness work already demonstrates why a favorable aggregate metric cannot certify useful semantic groups. [Local metric controls](../../logs/process/2026-09-13_cluster-reliability-instrument-check.md).

### Level sets, metaballs, and contours

These ideas are closely related. A metaball construction defines a scalar influence field from kernels; a level set selects a threshold of that field; contours and isosurfaces display it in 2D and 3D. A density field can be written as:

    F_c(y) = Σ_i a_ic w_i K_h(y − y_i)

Here a_ic is an assignment mass or binary membership, w_i is a population/sampling weight, and K_h is the chosen kernel. If a_ic is only a heuristic strength, call the result a weighted support field, not a calibrated posterior density.

Different fields answer different questions:

| Field or region | Meaning | Main limitation |
| --- | --- | --- |
| Raw member-density contour | Where many members occur | Large clusters dominate the same threshold |
| Within-cluster mass contour | Where a chosen fraction of the cluster lies | Equal mass fractions do not guarantee nested parent/child outlines |
| Local composition F_c / Σ_j F_j | Which group dominates a populated region | High ratios in almost-empty space require a density floor |
| Exemplar metaballs | Where representative samples suggest support | Arbitrary exemplar selection and bandwidth can create invented bridges |
| Spatial connected components | Separate places occupied by one semantic group | Must retain one shared semantic ID across components |

D3 supplies weighted density estimation and contour generation, useful for a small 2D prototype. For full maps, aggregate bounded grids or tiles first; do not send all member points to a contour generator in the browser. Bubble Sets specifically addresses set membership on a fixed layout, while GMap develops the geographic-map metaphor. They are design references rather than scale evidence for 100M. [D3 density API](https://d3js.org/d3-contour/density), [Bubble Sets](https://vialab.science.uoit.ca/wp-content/publication_media/pdf/col2009c.pdf), [GMap](https://yifanhu.net/PUB/pacvis2010.pdf). [^20][^21][^22]

For mathematically additive hierarchy fields, use common kernels and bandwidths and define a parent's mass as the sum of child masses plus directly assigned residual mass. Independently normalized child/parent contours, especially with different bandwidths, lose that relationship. Preserve the real membership tree regardless of how a cosmetic outline looks.

In 2D, begin with selected-cluster support contours, disconnected components, representative thumbnails/text, and parent/sibling navigation. Avoid filling the entire map with mutually exclusive “countries” until experiments show that territorial interpretation is justified. Density bandwidth and the tree cut should be separate controls.

In 3D, initially show one selected cluster, a few siblings, and a coarse parent context. Test clipped isosurfaces, slices, and point highlighting before displaying many translucent volumes. Occlusion, camera-inside-volume behavior, transparent-surface sorting, selection through front surfaces, and labels hidden behind geometry are distinct usability problems. Exact member retrieval should use IDs, not “all points inside the visible shell.”

A dense 256³ float32 field is 67.1 MB per cluster; 512³ is 536.9 MB. Sparse occupied bricks with halo cells, cached selected-cluster fields, and mesh level-of-detail are more plausible than one full volume for every cluster. Use consistent field sampling across brick boundaries to prevent cracks. Browser budgets must be enforced independently of server-side feasibility.

Toponymy and DataMapPlot offer relevant hierarchical naming and label-display patterns. Generate names from representative members and contrasts with siblings, with image contact sheets for MONET and representative passages/terms for text. A plausible LLM-generated title is not evidence of coherence. [Toponymy](https://github.com/TutteInstitute/toponymy), [DataMapPlot hierarchical examples](https://datamapplot.readthedocs.io/en/latest/interactive_sizing_options.html). [^19][^23]

## Decisions the experiments must resolve

The first decision is whether EVOC produces more useful groups than a centroid tree at matched coverage and browsing granularity. The next is how much of that advantage survives assignment to held-out points. Only then is it useful to compare the added cost of a larger discovery sample, residual discovery, or full-corpus graph construction.

Sampling has a quantifiable limit. A group with prevalence p contributes an expected mp observations to a uniform sample of size m. A 100-point group in 100M has p=10⁻⁶: a 1M sample has an expected one member and approximately 37% probability of seeing none. Observing one member also does not establish a density mode. Stratified and novelty-oriented discovery are therefore necessary experiments, but their altered sampling densities must be distinguished from population prevalence.

A good assignment score against an EVOC teacher does not prove good clustering: it proves faithful imitation. Human sibling comparisons, rare-group retrieval, independent encoder-neighborhood checks, duplicate controls, and map contamination/fragmentation diagnostics must accompany it. Corpus-source labels are useful strata, not automatic semantic ground truth.

The likely first deliverable is a compact, useful coarse hierarchy with confident finer branches, an explicit unresolved population, and faithful selected-cluster overlays. A more detailed universal hierarchy should be earned by evidence rather than inferred from attractive contours.

## Sources

[^1]: McInnes and contributors. HDBSCAN documentation and prediction implementation. [New-point prediction](https://hdbscan.readthedocs.io/en/latest/prediction_tutorial.html).
[^2]: Böt, McInnes, and Aerts. Persistent Multiscale Density-based Clustering. 2025, arXiv:2512.16558. [Paper](https://arxiv.org/abs/2512.16558).
[^3]: Tutte Institute. EVOC software and API. [Repository](https://github.com/TutteInstitute/evoc), [API](https://evoc.readthedocs.io/en/latest/api/index.html).
[^4]: Tutte Institute. EVOC performance benchmarks. [Benchmark notebook](https://evoc.readthedocs.io/en/latest/benchmarks.html).
[^5]: Anibal et al. HAL-X: Scalable hierarchical clustering for rapid and tunable single-cell analysis. PLOS Computational Biology, 2022. [Paper](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010349).
[^6]: Xie, Girshick, and Farhadi. Unsupervised Deep Embedding for Clustering Analysis. ICML 2016. [Paper](https://arxiv.org/abs/1511.06335).
[^7]: Caron et al. Deep Clustering for Unsupervised Learning of Visual Features. ECCV 2018; authors' implementation and scaling notes. [Repository](https://github.com/facebookresearch/deepcluster).
[^8]: Caron et al. Unsupervised Learning of Visual Features by Contrasting Cluster Assignments. NeurIPS 2020. [Paper](https://arxiv.org/abs/2006.09882).
[^9]: Van Gansbeke et al. SCAN: Learning to Classify Images without Labels. ECCV 2020. [Paper](https://arxiv.org/abs/2005.12320).
[^10]: Manduchi et al. Tree Variational Autoencoders. NeurIPS 2023. [Paper](https://arxiv.org/abs/2306.08984).
[^11]: FAISS authors. Clustering implementation and parameters. [Implementation](https://github.com/facebookresearch/faiss/blob/main/faiss/Clustering.cpp), [header](https://github.com/facebookresearch/faiss/blob/main/faiss/Clustering.h).
[^12]: Scikit-learn developers. [BisectingKMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.BisectingKMeans.html), [BIRCH](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.Birch.html).
[^13]: Traag, Waltman, and van Eck. From Louvain to Leiden: guaranteeing well-connected communities. Scientific Reports, 2019. [Paper](https://www.nature.com/articles/s41598-019-41695-z).
[^14]: Sarfraz, Sharma, and Stiefelhagen. Efficient Parameter-free Clustering Using First Neighbor Relations. CVPR 2019. [Paper](https://arxiv.org/abs/1902.11266).
[^15]: Monath et al. Scalable Hierarchical Agglomerative Clustering. KDD 2021; preprint 2020. [Paper](https://arxiv.org/abs/2010.11821).
[^16]: Dhulipala et al. TeraHAC: Hierarchical Agglomerative Clustering of Trillion-Edge Graphs. SIGMOD 2024; preprint 2023. [Paper](https://arxiv.org/abs/2308.03578).
[^17]: Google Graph Mining team. [Public graph-mining library](https://github.com/google/graph-mining), [ParHAC implementation](https://github.com/google/graph-mining/blob/main/in_memory/clustering/hac/parhac.cc).
[^18]: NVIDIA/RAPIDS. cuML HDBSCAN documentation, labeled 26.06, and separately inspected current source. [Documentation](https://docs.rapids.ai/api/cuml/legacy/api/generated/cuml.cluster.hdbscan.hdbscan/), [source](https://github.com/NVIDIA/cuml/blob/main/python/cuml/cuml/cluster/hdbscan/hdbscan.pyx).
[^19]: Tutte Institute. Toponymy and clustering adapters. [Repository](https://github.com/TutteInstitute/toponymy), [adapter source](https://github.com/TutteInstitute/toponymy/blob/main/toponymy/clustering.py).
[^20]: Observable/D3 contributors. [Density contour API](https://d3js.org/d3-contour/density).
[^21]: Collins, Penn, and Carpendale. Bubble Sets: Revealing Set Relations with Isocontours over Existing Visualizations. IEEE TVCG, 2009. [Authors' paper](https://vialab.science.uoit.ca/wp-content/publication_media/pdf/col2009c.pdf).
[^22]: Gansner, Hu, and Kobourov. GMap: Visualizing Graphs and Clusters as Maps. PacificVis, 2010. [Authors' paper](https://yifanhu.net/PUB/pacvis2010.pdf).
[^23]: DataMapPlot contributors. [Interactive hierarchical-label examples](https://datamapplot.readthedocs.io/en/latest/interactive_sizing_options.html).

Local code references: latent-scope HEAD a45e37d297f9c69b46f9b588e61b7362c7793497; latent-craft HEAD 3b99046ea080e94a358b7df291bb03284bcd72aa. Local documentation is contextual evidence and may change with continuing research. No new clustering, training, projection, or corpus-scan result is claimed.
