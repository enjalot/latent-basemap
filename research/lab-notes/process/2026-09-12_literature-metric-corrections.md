# Corrections to inherited projection-quality literature notes

**Machine:** GSV. **Assets:** `gsv:/home/enjalot/code/latent-labs/research/markdowns/0004-dr-survey.md`, `gsv:/home/enjalot/code/latent-labs/research/markdowns/0075-projection-distortion.md`; reviewed author PDF `gsv:/data/latent-basemap/sandbox/overseer-codex/literature-20260912/espadoto.pdf`.

The inherited notes contained factual errors rather than merely optimistic wording. Corrected 0075: rank-weighted trustworthiness/continuity differ from overlap; neighborhood hit is class-label agreement; t-SNE does not guarantee perfect local preservation. The unverified Venna–Kaski 2008 citation is withdrawn, replaced by the directly reviewed Lee–Verleysen 2008 primary paper. Corrected 0004: PaCMAP/TriMap/GPU rankings and cosine-NLP conclusions were not supported by the reviewed Espadoto author postprint. Both notes retain dated correction notices and their history remains in Git.

These documentation corrections do not modify a scorer, result or prospective experiment gate. They sharpen the motivation for measuring retrieval against progressively larger reference sets: current 250K-reference quality is not evidence of identical inspection-budget performance among 103.8M points. A concrete, resource-bounded reference-size experiment is being designed separately.

## 18:51 UTC — additional metric and benchmark corrections

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-labs/research/markdowns/0223-out-of-core-oos-dr.md`; `gsv:/home/enjalot/code/latent-labs/research/markdowns/0028-trimap.md`.

Primary-source review corrected the OOS case-study method and timing interpretation, removed an unmatched speed/fidelity comparison, and replaced TriMap's mislabeled clustering metric with its reconstruction definition. The evidence supports testing quality against cost on our own corpus, not importing benchmark ratios. No GPU recipe or existing gate changed.
