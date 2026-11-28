# Positive-graph weighting audit: literature caution before allocating GPU

Root follow-up,2026-09-13. CPU research only; no experiment admitted. Card085 remains the active released GPU job.

The original parametric UMAP work separates graph construction from learning its neural embedding. That motivates checking both stages in our practical pipeline, without assuming the original recipe must win. [Sainburg et al.](https://arxiv.org/abs/2009.12981)

Damrich and Hamprecht derive different effective objectives for nonparametric and parametric UMAP. Their analysis says negative sampling largely favors a binarized shared-neighbor graph; it is evidence against assuming detailed fuzzy weights automatically improve layouts. Their parametric theorem uses within-batch negative sampling, with degree-product dependence. Our uniform-global nonself noise differs, so that equation cannot simply be relabeled as our objective. [NeurIPS paper,sections5–7](https://proceedings.neurips.cc/paper/2021/file/2de5d16682c3c35007e4e92982f1a2ba-Paper.pdf)

The currently viewed upstream parametric implementation expands graph edges using their sample counts before shuffling. Weighting positive exposure is therefore distinct from putting fractional targets into BCE. A future implementation decision must pin a source revision; this moving branch is a reading reference, not execution provenance. [Upstream source](https://github.com/lmcinnes/umap/blob/master/umap/parametric_umap.py)

Our decision, pending runner's archival evidence: first determine whether a matched modern-DINO test already exists and whether weights reached the actual sampler/loss. Keep direction/symmetrization, membership weighting, target semantics and positive/noise exposure separate in any proposed comparison. Do not combine all of them and call it a pure weighting result. No change to085, no automatic weighted-graph pilot, and no assumption that binary targets mean weights were ignored.
