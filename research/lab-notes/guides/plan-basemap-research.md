# Plan: Basemap research follow-ups (from 2026-07 literature sweep)

**Status:** planned 2026-07-02 · owner: enjalot · applies to latent-basemap
(global parametric UMAP) and its latent-scope integration (#81).
Derived from the July 2026 literature sweep; new source notes are
`research/markdowns/0172,0173,0179` plus leads cited inline. This is a
suggestions backlog for the research-orchestration conversations, ordered by
expected value / cost, not a commitment.

> **September 12, 2026 status and theory correction:** This is a July backlog, not the current execution plan. NUMAP has since been tested and encountered deployment-validation failures; see [note 0172](../research/markdowns/0172-generalizable-spectral-umap.md) and the September 11 sharpening review. The dimensionality theorem cited below does not establish a universal or monotone fidelity limit for our DINO/Jina corpora or inspection-budget recall. [Corrected note 0179](../research/markdowns/0179-compressibility-barriers-visualization.md) states its scope. Current authority, experiments and audited outcomes are in the [September 12 topic log](../logs/topics/basemap.md#2026-09-12--1220-utc-fresh-3d-confirmation-passes-4m-follow-up-queued). Historical proposals below retain their original wording.

## Why

The basemap bet is: one reusable neural map per embedding model, onto which any
new data projects consistently. The sweep surfaced (a) a direct methodological
baseline we have never compared against (generalizable spectral UMAP / NUMAP,
note 172), (b) a hard theoretical ceiling on what a single 2D map can preserve
(compressibility barriers, note 179), and (c) a caution that the cross-model
"universal map" framing only holds for *local* structure (Aristotelian view,
note 173). Each turns into concrete work below. Guiding principle inherited from
the SAE program: every basemap ships with held-out fidelity numbers, a stated
preserve-vs-lose scope, and a baseline comparison.

## P0 — cheap, high-leverage, do first

1. **Baseline against NUMAP / aUMAP (note 172).** We have never benchmarked our
   parametric UMAP against the closest published methods for *reusable,
   out-of-sample* projection: NUMAP / Sep-SpectralNet (generalizable spectral
   embedding, note 172) and aUMAP (kNN-regressor OOS projection, arXiv
   2404.04001). Run all three on the same held-out FineWeb-edu slice; report
   trustworthiness, KNN preservation, distance correlation, AND a global-
   structure metric (NUMAP's Grassmann-style score or CADI, arXiv 2605.00637).
   Deliverable: a table that says whether the MLP parametric net is the right
   architecture or whether a spectral/kNN hybrid beats it at projection
   fidelity and inference cost. This is the single most defensible thing to
   produce before scaling.

2. **Honest fidelity reporting (note 179).** Compressibility barriers prove
   neighborhood preservation needs ~Θ(log n) dimensions, so a global 2D map is
   provably lossy at n → 250M+. Adopt a standing reporting rule: every basemap
   run reports distortion (not just a pretty scatter), plus an explicit
   statement of what it preserves (coarse topology / cluster adjacency) vs
   loses (fine local neighborhoods). Add the caveat to the latent-scope UI copy
   so users don't over-read distances (see `2506.08725` "stop misusing
   t-SNE/UMAP" and `2510.07746` "t-SNE exaggerates clusters, provably").

## P1 — architecture & fidelity improvements

3. **Local re-projection to beat the 2D ceiling (note 179).** Complement the
   frozen global map with on-demand *local* UMAP for a user's selection —
   global map for "where am I in the world," local re-fit for honest local
   neighborhoods. Directly mitigates the compressibility ceiling and dovetails
   with latent-scope #27 (compare two UMAPs) and #81 (global UMAP). Design
   question: reuse the parametric encoder's intermediate representation as the
   input to the local fit.

4. **Stable / interpretable axes (Rashomon, arXiv 2604.00485).** Embeddings are
   non-unique; a canonical basemap only earns trust if its coordinates are
   reproducible across retrains and ideally semantically meaningful. Port the
   Rashomon PCA-/concept-alignment regularizers so basemap axes are stable
   under reseeding — the basemap analog of our SAE seed-stability work
   (`logs/process/2026-06-14_seed-stability-and-umap-control.md`). Add a
   basemap seed-stability metric (Procrustes / KNN-overlap across seeds) to the
   run report.

5. **Global-structure training objective (CADI / spectral, arXiv 2605.00637,
   2604.02535).** Test a differentiable cluster-arrangement loss (CADI) or a
   spectral global term as an auxiliary objective; measure whether it improves
   global layout without degrading local KNN. Pairs with the quality-metric
   question in research-guide.md §2.1 ("which metrics matter most").

## P2 — scale, cross-model, and borrowed designs

6. **Cross-model basemap, scoped to local structure (note 173).** The
   Aristotelian result says global cross-model isomorphism is largely a
   scale-confounded artifact while *local* k-NN structure genuinely converges —
   which is exactly what UMAP preserves. Test whether a basemap trained on
   model A can host model B's data via local-structure alignment (vec2vec-style
   linear map, arXiv 2510.02348), with permutation/null calibration. Claim only
   local-structure transfer; do not market a globally universal map.

7. **Borrow single-cell reference-atlas mapping designs.** Query→reference
   projection onto a frozen low-dim reference is a solved pattern in genomics:
   scArches (transfer-learning query→reference), Symphony (efficient atlas
   mapping), ProjectSVR, PRIME. Mine these for robustness to domain/batch shift
   when a user's corpus differs from FineWeb-edu — the biggest risk to "your
   data lands where it should."

8. **Scale-out to production (250M+).** Use cuML GPU UMAP (RAPIDS, out-of-core,
   ~300× speedups) to generate training targets at scale, then verify the
   parametric net holds fidelity at the 100BT milestone (research-guide.md
   §2.2). Apple's Embedding Atlas (arXiv 2505.06386) is a reference for serving/
   exploring the resulting map. Re-check the P0 baseline table at scale — method
   rankings can invert between 1M and 250M.

## Sequencing

P0.1 (baseline) and P0.2 (reporting) gate everything — do them before more
scaling compute. P1.3 (local re-projection) is the highest-value product
change and can proceed in parallel once the baseline picks an encoder. P2.6
(cross-model) should wait until single-model fidelity + stability (P1.4) are
solid, since it inherits both.

## Standing rule (basemap)

Every basemap ships with (a) out-of-sample fidelity metrics on a held-out
slice, (b) an explicit preserve-vs-lose statement, (c) a baseline comparison
(NUMAP and/or aUMAP), (d) a cross-seed stability number. Mirror of the SAE
"baseline + CI + seed count" rule.
