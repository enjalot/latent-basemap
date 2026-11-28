# Measurement review, versioned rescoring, and research exploration articles

**Machine:** GSV. **Assets:** [archived receipts, code, and article sources](2026-09-13_metrics-and-explorations/); live [research series](http://gsv.local:5194/explorations); working files `gsv:/data/latent-basemap/sandbox/overseer-codex/`.

## Owner scope and continuous research

The owner requested proper Moonshine exploration articles after standalone links routed to the homepage, a literature/measurement review with worthwhile rescoring, and another24hours of autonomous GPU research. The extension was recorded at2026-09-12T23:50:55Z and ends2026-09-13T23:50:55Z. The original deadline and occupancy charges are preserved. The cumulative elapsed-window cap is165491seconds, not a reset ledger or two overlapping86400second grants.

Card052 PCA-reference continuations are active. Queued053 sparse-scale continuations and054 landmark-correlation continuations now use the extended deadline and cumulative cap. Their doses, scientific gates, per-card/arm caps and inputs are unchanged. Their pre-launch controllers/preflights were re-frozen as commits a488dcf and6f40bbf, pushed to latent-basemap. Original runtimes/releases are archived. GPU correctness and measured-cost admission remain required. Root owns scoring and the next allocations; runner credit limits are not bypassed.

## Literature and measurement decisions

Reviewed existing notes0205–0208,0216–0218,0254,0259,0261–0262 alongside primary rank-quality, information-retrieval, stress, projection-limitations and label-quality papers. Added0263–0266. New [measurement policy](2026-09-13_metrics-and-explorations/METRICS-POLICY-V2.md) applies to new protocols; historical preregistrations remain intact.

- B250/B2000 remain useful task-related retrieval measures: recover15 original encoder neighbors within a declared map candidate count. They are not human relevance labels, all-candidate precision, or global topology scores. FFR remains project shorthand; the literature check did not establish it as standard terminology. Fixed-fraction and fixed-count evaluations must specify their different candidate costs.
- Add complementary false-neighbor severity and neighborhood-scale curves. Trustworthiness and Continuity weight rank errors in opposite directions; they are not percentages of semantically correct points. Q_NX/R_NX use equal-size K-neighbor sets, unlike15-to-B retrieval.
- Numerical margins such as0.005 recall or0.05 original-radius movement are operational choices. Separate targeted benefit, margin screening, fresh confirmation and deployment readiness. Point estimates inside margins do not by themselves establish confidence-supported non-inferiority. Preserve useful positive signals in failed screens without relabeling them passes.
- Exact ties require explicit treatment. Card058 uses expected uniform compatible rankings, with independent HD/LD tie resolutions. This is a declared extension, not attributed to a reference library. Historical stable-sort panels are retained. All13 trained heads have no exact distance ties on this small panel, but that does not exclude corpus-scale piles.
- Do not use source/language purity as semantic ground truth. Use strata to expose lost coverage. Coordinate stability and neighborhood quality remain separate, including native/aligned frames and anchor-heldout versus wholly unseen populations.
- Repeatedly used development queries and one training seed limit inference. Query bootstraps condition on the reference and trained head; pairwise distances are not independent query replicates. A newly favorable metric cannot retrospectively certify a fresh deployment candidate.

Two concrete corrections to prior notes:0206scDEED had incorrectly described HD-distance versus LD-distance correlation; the primary method uses two LD-distance vectors indexed by different neighborhood orderings. Its feature-permutation null is also distinct from training-seed uncertainty.0218ZADU's suggested100K-anchor scale was not resource-admitted: one dense float64 matrix there costs80GB. Start at1,800–5,000 and measure cost.

## Card058: completed diagnostic rescore

Frozen exposed1,800-point source-balanced panel,13 existing 2M/4M3D heads,3 controls,1799 eligible references/query, exact FP64 pair distances. Inputs and prior coordinate provenance came from audited048. Added full R_NX curves, inverse-K AUC over1..1798, paired T/C/Q_NX at5/15/50/150/250/500, scale-fitted stress, and Shepard Spearman. No new model training, no promotion gate, no historical gate changes.

CPU36-control canary passes identity, random/constant, similarity invariance, exhaustive tied examples, row-order invariance, and independent unique-rank T/C. Scoring35.94seconds,424.23MiB peak RSS; independent1092-check audit32.18seconds reproduces all16maps' per-query metrics, curves, strata, tails, descriptive paired intervals and stress. Two math threads and CUDA hidden;8GiB process limit.

| Matched comparison | Inverse-K R_NX AUC change | Descriptive query-paired95% interval |
| --- | ---: | --- |
| 2M half−ordinary,400K updates | +0.0040566 | [0.0002764,0.0080677] |
| 4M half−ordinary,800K updates | +0.0054266 | [0.0015981,0.0093863] |

These small development improvements do not erase037's fresh sparse-region failure. The4M endpoint's K500Continuity decreases0.0016876, with interval[−0.0033609,−0.0000441]; the effect is scale-dependent. These are exploratory, conditional intervals, not new independently confirmed successes.

The random control is decisive for measurement selection: its R_NX AUC is−0.000475 and Shepard Spearman−0.00636, yet root scale-fitted stress0.38972 beats every trained head in this rescore. Trained heads range approximately0.399–0.457. Therefore scale correction solves a nuisance but does not make stress a standalone useful-map criterion. PCA3 is a same-panel descriptive control, not a held-out learned model. None of these scores is a percentage of information retained.

## Article routes and presentation

The cause of the broken links was the article router treating unregistered paths as the homepage, compounded by .htm/.html aliases. There is now a separate seven-chapter Still series: overview, measurement, local scale, neighborhood shape, collapsed points, map growth, and input formatting. Native React figures show fixed-identity clouds, reference-size curves, the new metric curves and collapse samples. The existing independently audited motion renderer is retained as a figure within article prose.

Legacy band-review, band-clouds, quality-review, neighbor-motion and text-format-review .htm/.html addresses redirect to the corresponding articles. Unknown routes show an explicit missing-article page instead of silently showing the homepage. Static redirect stubs also work in a production build, preserving query/hash. Primary reader entry is the series, not a raw HTML document.

Browser verification:59 navigation/figure checks,18 metric-control/layout checks and11 production alias/index checks pass. Direct loads, internal clicks, reloads and320/400/1100pixel layouts were checked. The full existing publication claim/audit/content checks and production build pass. Large pre-existing JS bundle warning remains; it does not block the build.

## Other completed closeouts

055 quarter-strength CLIP transfer remainsFAIL after842independent checks. Radius-correlation gain+0.0136247 is below0.03; Continuity versus ordinary and source B2000 versus shuffled also fail. Ordinary/quarter/shuffled rho are0.42290/0.43652/0.40926. This follows049's half-strength density gain with source-retention failure; weakening did not produce a clean transfer.

The full inactive-output census passes104independent checks: ordinary2M44,416collapsed rows, half2M145, ordinary4M4, half4M22,477. Training memberships are967/5/0/1028 respectively. All but one half4M duplicate are distinct raw encoder vectors. Previously fixed64/64/4/64 forward-audit samples were rendered as196local thumbnails. Ordinary2M samples often show dome/lattice structures; half4M samples often show lettering/signs. These selected samples are not semantic-prevalence estimates.

Broad six-3D-head tangent diagnostics v3 pass2902checks after preserving earlier numerical failures. Mean relative linearization error increases from about0.075–0.093 at1% of the actual input-neighbor displacement to1.13–1.27 at the full displacement. An infinitesimal derivative is therefore not a reliable complete description of actual neighbor movement. This uses15query-to-neighbor directions, not the16-point centered cloud statistic; do not mix their concentration values. The2D variants remain excluded by the unchanged coordinate-fidelity admission test. No band-prevalence or universal causal claim follows.

## Next allocations

Finish052/053/054 and score their original gates; append new diagnostics where panel identity matches. Prepare a confined collapsed-output repair with matched perturbation controls, plus sampled cluster reliability/null calibration. Prioritize concrete failure mechanisms and fresh confirmation of useful candidates over maximizing any newly discovered scalar. Keep one heavy GPU job, both leases, measured caps and CPU scoring in parallel. The extended window is active, not complete.
