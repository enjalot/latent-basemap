# M2 round-two primary-source reading record

Read October 30, 2026. This bibliography is materially different from the first-round transport/flow bibliography. Sources motivate mechanisms and delimit claims; none is evidence of performance on the campaign's basemap task. Paper equations and official implementation paths were read through web/GitHub tools. No external repository was cloned and no model, corpus or accelerator was loaded.

## Source-to-claim ledger

### 1. Equitz and Cover, “Successive Refinement of Information” (1991)

[Author-hosted paper](https://isl.stanford.edu/~cover/papers/paper94.pdf). Read §II definitions, §III Theorem2 and equations11–15, §IV counterexample, and §V-A Gaussian example/equations43–45. The characterization requires compatible rate-distortion-optimal reconstructions with the fine-to-coarse Markov property. The paper supplies positive source/distortion examples and a nonrefinable example. Our use is the distinction between an ordered address and a truly successively refinable code. No such optimum, Markov test channel or asymptotic coding guarantee is established for learned basemap features or source-neighbor coverage.

### 2. Martinez, Hoos and Little, “Stacked Quantizers for Compositional Vector Compression” (2014)

[Primary preprint](https://arxiv.org/html/1411.2173v1). Read §2 equations1–9 and §3 encoding, initialization and refinement. Additive codebooks avoid product subspace restrictions, but optimal joint encoding is difficult; greedy stacks are a deliberate tractable approximation. Their discussion of joint refinement and re-encoding matters because preserving prefix semantics is not automatic after changing all books. Our baseline freezes earlier stages and serves greedy assignments. It does not claim the best additive reconstruction or inherit a jointly refined code's first tokens as an independently optimal coarse address.

### 3. Ge, He, Ke and Sun, “Optimized Product Quantization” (CVPR 2013)

[CVF paper](https://www.cv-foundation.org/openaccess/content_cvpr_2013/papers/Ge_Optimized_Product_Quantization_2013_CVPR_paper.pdf). Read §2 product-code structure, §3 objective/equation4, §3.1 alternating subquantizer and orthogonal-Procrustes updates/equations5–7, and §3.2 distribution assumptions. Its rotation improves a product-constrained quantizer; it is not evidence that a full-space residual quantizer needs a rotation. Approximate-search results concern compressed distance quality, not deterministic2D chart geometry. Our full-space rotation-invariance observation is elementary and derived in round2-math.md.

### 4. van den Oord, Vinyals and Kavukcuoglu, “Neural Discrete Representation Learning” (2017)

[Primary preprint](https://arxiv.org/html/1711.00937v2). Read §3.1 nearest-code equations1–2 and §3.2 loss/equation3, including stop-gradient and commitment terms, and §3.3 prior discussion. Straight-through training supplies a surrogate gradient across a discrete assignment; it is not the true assignment derivative. A uniform prior term does not force uniform empirical occupancy. Our minimal encoder is frozen and codebooks use offline Lloyd fitting, so no straight-through optimization claim or VAE likelihood is imported.

### 5. Lee et al., “Autoregressive Image Generation using Residual Quantization” (CVPR 2022)

[Primary preprint](https://arxiv.org/html/2203.01941v2). Read §3.1.2 residual-code equations3–4, §3.1.3 loss/equations5–7, and AppendixC.1 coarse-to-fine observations. The construction motivates repeated quantization and prefix supervision. Image quality and large representational cardinality do not imply independently learned charts or neighbor-preserving prefixes. Monotone residual error in our proposal follows from an explicitly reserved zero entry; it is not assumed for arbitrary learned books.

[Official quantizer implementation](https://github.com/kakaobrain/rq-vae-transformer/blob/main/rqvae/models/rqvae/quantizations.py). Read VQEmbedding nearest-code search and EMA/update/restart logic, RQBottleneck quantize, forward, compute_commitment_loss, embed_partial_code and get_soft_codes. It supports shared/separate codebooks and optional stochastic soft codes. Our serving path is deterministic greedy; there is no serving-time EMA, unused-code restart, soft sampling or population update. This reading supports a mechanism comparison, not a dependency on an unpinned main branch.

### 6. Zeghidour et al., “SoundStream: An End-to-End Neural Audio Codec” (2021)

[Primary preprint](https://arxiv.org/html/2107.03312v1). Read §III-C, Algorithm1, bitrate relation and quantizer-dropout training. Residual stages and training different prefix lengths offer a concrete precedent for one shared decoder operating at several rates. Our deterministic three-level event cycle is a proposed analogue; source-pair chart losses are not audio reconstruction losses, and audio codec quality says nothing directly about source15 coverage. The paper's adaptation/restart machinery is not part of frozen insertion.

### 7. Rajput et al., “Recommender Systems with Generative Retrieval” (TIGER, 2023)

[Primary preprint](https://arxiv.org/html/2305.05065v2). Read §3.1 residual-quantized semantic IDs, collisions and the appended item-specific code, and §3.2 use in generative recommendation. This is a direct precedent for learned compositional identifiers. Our codes name eligible sets; collisions are intentional and are resolved geometrically only by retained continuous features. Appending a unique record token would increase lookup/state and would not provide unseen geometry. No autoregressive candidate generator, history-conditioned retrieval or semantic-ID retrieval union is smuggled into the proposed basemap API.

### 8. Łańcucki et al., “Robust Training of Vector Quantized Bottleneck Models” (2020)

[Primary preprint](https://arxiv.org/html/2005.08520v1). Read §III-A scale, §III-B nonstationarity and re-estimation/Algorithm1, and §III-C EMA interpretation. Sparse code updates, feature-scale changes and poor initialization explain practical underuse; EMA alone is not a universal cure. Frozen standardized features and batch Lloyd fitting remove one source of nonstationarity here, while empty books, concentration, rare prefixes and inadequate endpoint exposure remain measured risks. We do not copy periodic reseeding into serving, where it would move old addresses.

### 9. Mentzer, Minnen, Agustsson and Tschannen, “Finite Scalar Quantization: VQ-VAE Made Simple” (2023/ICLR 2024)

[Primary preprint](https://arxiv.org/html/2309.15505v2). Read §3.1 bounded scalar rounding/product levels, straight-through training and §3.3 comparisons. Its fixed scalar grids show that learned codebooks are not universally necessary for useful discrete latents. Reported code utilization and image results are empirical, not guarantees of balanced future basemap windows. The mandatory simpler router control here is an unshared residual tree because it retains the same full-dimensional distance/greedy computation and directly tests book sharing. FSQ is a credible unfunded alternative, not a hidden additional fit.

### 10. Faiss official residual-quantizer implementation

[ResidualQuantizer.h](https://github.com/facebookresearch/faiss/blob/main/faiss/impl/ResidualQuantizer.h), [ResidualQuantizer.cpp](https://github.com/facebookresearch/faiss/blob/main/faiss/impl/ResidualQuantizer.cpp). Read training options, max_beam_size default, beam refinement, optional least-squares book refinement and code computation. A library class called “residual quantizer” does not by itself specify the intended prefix code. This proposal requires beam1 greedy assignment, immutable earlier books and no global least-squares refinement. Any future implementation must record a pinned commit and exact options or use a small audited implementation; an inspected main branch is not a frozen dependency.

## Access and evidence limits

The original product-quantization postprint at HAL was blocked by its access challenge, and the older author-hosted copy did not return successfully. A Babenko additive-quantization CVF download was also blocked. Those documents are not represented as read; OPQ and Stacked Quantizers provide the primary equations actually used. The RQ-VAE CVF PDF was inaccessible, but its complete primary arXiv HTML and official quantizer source were read. Newer search hits were not added merely for recency.

Counterexamples, margins, occupancy formulas, parameter arithmetic and the full-space rotation observation in round2-math.md are our derivations. None should be attributed as a theorem of these papers. The zero-code constraint and the chart support thresholds are prospective design choices.

## Campaign and local implementation evidence

The following are existing published campaign text or source code, not newly evaluated data:

- [Round-two brief](../../round2-brief.md), [navigation contract](../../navigation-contract.md), [comparison contract](../../comparison-contract.md), [04:06 context update](../../evidence/context-update-0406.md), and [03:36 correction](../../evidence/context-update-0336.md) define this investigation and the admissible estimands.
- [H0 neural hierarchy report](../../../basemap-universality-capacity/batch2/hierarchy-window-report.md) binds the neural overview window baseline and its alignment-fit exposure. [Native3D detail report](../../../basemap-universality-capacity/batch2/native3d-detail.md) and [batch2 report](../../../basemap-universality-capacity/batch2/report.md) motivate matched3D and density accounting without supplying a neural-atlas result.
- Read-only experiment code under /home/enjalot/code/latent-basemap/experiments/universality_capacity_20261028/: main_fits.py, dimension_fits.py, graphs.py, graphs_v3.py and common.py; and the batch2 experiment files hierarchy_windows_v2.py, common.py, evaluate.py plus native_storage_forecast/archive_order bindings. These identify the retained A4M d2/d3/d16 receipts, A1M graph variants, role paths and H0 tree artifacts.
- /home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/core.py, especially _low_dim_qs, supplies the actual UMAP kernel branch and fractional-power zero guard. The new sampler is explicitly not the inherited adaptive rank-window sampler.
- [Closed round-one revision](round1-revised.md) contains the full previous asset/role audit and collision derivative qualification; [round-one clarification](round1-clarification.md) binds fractional map-tie scoring without budget inflation. These are provenance, not prerequisites for understanding the round-two recipe.

No numeric receipt arrays, projection caches, checkpoints, source graphs or protected reserve were opened during this second-round research. Future asset hashes and implementation commits must be resolved and recorded under a separate admitted execution lease.
