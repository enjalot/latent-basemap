# Card093: the baseline ranking depends on the measurement

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card093-baselines/`; [small receipts](2026-09-14_card093-upstream-baseline/closeout.json).

The archived upstream0.6dev MiniLM2M/native2D map wins full-reference tight-budget neighbor recall, while the neural map wins closed-panel multiscale neighborhood preservation. This is a tradeoff, not evidence that either recipe is optimal. Independent audit7662 checks PASS; truth includes all retained candidates plus3 exhaustive CPU queries. No promotion gate or historical gate change.

| Metric | Upstream UMAP | Neural map | Scope |
|---|---:|---:|---|
| Inverse-K R_NX AUC | .19737 | .21579 |1800-row source-balanced panel|
| Q_NX@15 | .24019 | .28256 |same panel|
| Trustworthiness@15 | .87073 | .90757 |same panel|
| Continuity@15 | .87211 | .86543 |same panel|
| Encoder15 recall within15 map candidates | .03474 | .01510 |1,999,100 references|
| Encoder15 recall within250 map candidates | .24230 | .16059 |same full reference|
| Encoder15 recall within2000 map candidates | .53022 | .49778 |same full reference|
| Native15-radius Spearman | .10413 | .30690 |900 queries, full reference|
| Mapped encoder15-radius Spearman | .56748 | .52868 |same queries, different radius definition|

Upstream−neural panel AUC=−.018417, paired95% interval[−.022022,−.014909]. Full-reference B250=+.081704,[+.068741,+.095333]; B2000=+.032444,[+.018148,+.046893]. These are source-stratified query-bootstrap intervals conditional on one historical fit each and the selected panels, not seed-population confidence. They are descriptive and unadjusted for multiple comparisons.

The1800-panel asks about neighborhood structure among a sparse sample; the full-reference search asks whether map proximity finds the encoder's actual nearest neighbors among roughly2M competing points. Their different reference populations and budgets matter. UMAP's advantage at full-reference recall does not imply a Pareto win: panel continuity modestly favors UMAP, panel trustworthiness strongly favors the neural map, and local radius metrics depend on whether neighbors are selected in map or encoder space.

Both maps contain these fitted rows. They share recorded R0216 row/substrate lineage, and current substrate/provenance match the original full hashes; current maps are hashed,2M×2FP32,finite. This is archival transductive quality, not unseen-query transform quality or a same-support DINO3D test. Source execution version/dirty state for historical fits was not fully pinned. Approximate upstream fuzzy graph and neural graph/objectives differ. Historical“0.4798 ceiling”and percentage-achievable interpretation are invalid: old quickFFR had truth/self-budget issues, and a single upstream setting is not an upper bound.

Truth now uses stored FP32 embeddings with direct FP64 Euclidean distances; norms range.999999912–1.000000128. GPU FP64 two-pass tolerance2e-12 captures full boundaries; final CPU fractional exact ties and three exhaustive independent checks PASS. All900 queries are excluded from the1,999,100 references. Closed panel excludes self and uses uniform exact-tie expectation. Native2D throughout; no2D projection of3D.

Metric coverage includes source/encoder-radius deciles, full recall and boundary-tie counts, multiscale ranks, trustworthiness/continuity, both radius definitions, stress/Shepard and random/PCA/constant controls, plus direct and encoder-assisted distance regret. Primary rank metrics and all900full recalls were independently recomputed; distance-regret values and radius query arrays currently have summary-level audit only, stated in audit scope. Encoder-assisted reranking is a separate embedding-access policy and includes every map boundary tie; not equal fixed-cost retrieval if ties expand the candidate count. No semantic relevance truth was collected.

Current receipts/code:card093-baselines/{protocol,inputs,gpu-release,gpu-result,panel-result,full-result,truth-audit,audit,closeout}.json/md and card093-code. GPU occupancy9.301228s; CPU preparation/scoring/audit separately recorded. No new model training or default replacement.

Next: exact same-support DINO2M/native3D upstream fit and held-out transform baseline, then matched graph/initialization attribution where useful. Card094 tests a negative-policy×positive-support interaction with all four cells and their benefit/retention vectors.

Native cloud/duplicate supplement: current upstream coordinates are all2M unique; neural coordinates have1,996,700 unique locations,4,107rows in duplicated buckets and largest bucket1,377. Both have0zero-trace encoder-neighbor clouds in the900-query sample. Median local minor-variance fractions are.09846/.08912 for upstream/neural; descriptive weighted cloud spectra, not a calibrated thinning gate. All900two-dimensional covariance spectra per map independently checked by analytic2×2 formula. See shape-result.json for tie-weight/encoder-dimension scope; no architecture/semantic cause inferred from saved-coordinate duplicates.
