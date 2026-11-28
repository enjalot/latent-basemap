# F4C complete scientific claims review

Passed for the two-source calibration-only global-frame diagnostic. The [reviewed page](/home/enjalot/code/latent-labs/research/campaigns/basemap-seams-20261105/experiments/F4C-learning.md) now binds SHA256 d21f3ae79e57a62efbcd921f9c0aec3943a3ffa4bfb86f8c163cc762f94ecc17. Two opening refinements are resolved: global scale is a mismatch relative to the overview, not an invariance of the fuzzy training objective; added depth is only potentially useful. No outcome or gate changed.

All **16 quantitative table rows** match saved JSON. The eight maps per source have all four registered frames, with transforms fitted on 1,024 calibration rows and all 6,656 query roles/band subsets retained. The same 65,536 development pairs are used throughout each source. All fitted scales are positive. Reflection-allowed determinants are positive in this realization, and their residuals agree with proper similarities to numerical precision. The largest saved scale-free invariance discrepancy is **2.6645e-15**.

The wide shared 3D map's development median overview displacement falls from **4.1402 to 0.4405** root RMS on OpenAlex and **10.7411 to 0.4346** on MONET. Rigid alignment alone changes much less. This supports revising the raw-displacement interpretation. It does not erase remaining scale-free geometry differences or establish whether those differences help an overview task. The rank-two 3D target gives no semantic meaning to normal handedness; a positive determinant is not evidence that the normal direction is substantively identified.

The scale-free statistic is the absolute difference of separately radius-normalized pair distances. It is neither percentage error nor retrieval quality. A calibration least-squares optimum is not a population optimum, and development residuals do not prove that no other frame could work.

Exact-real rank invariance applies only when the same positive similarity transforms both queries and references with eligibility fixed. F4C transformed saved query coordinates in FP64; it did **not** replay reference placement, native serving or ranks. The existing F4 retrieval tradeoff stands. Per-owner transforms, which can change foreign-owner competition, are a different intervention.

The three task receipts sum to **6.098300 CPU seconds, zero GPU**, with authentic result/spec/source joins. Inherited production is reused. No arrays or numerical transformations were rerun during this review. Semantic navigation utility, seed robustness, confirmation, deployment and learned multiscale sharing remain unassessed; promotion is unassessed.

The proposed relationship-supervision contrast addresses a limitation that global framing cannot repair. Selecting a UI map also needs a defined overview/navigation task; low neighbor recovery alone does not reject visualization usefulness.

Exact bindings, resolved objections and limits are in the adjacent JSON and mirrored in R/reviews. The once-only measured review cost is in [R/accounting/F4C-complete-claims-review-v1.json](/data2/latent-basemap-research/seams-20261105/accounting/F4C-complete-claims-review-v1.json). Earlier reviews are excluded; model/tool overhead and the final accounting write after its terminal sample are unmetered.
