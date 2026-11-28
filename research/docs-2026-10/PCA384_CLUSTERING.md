# PCA384 clustering: agreement gains and separate tradeoffs

A separate fresh-query confirmation resolves higher source-neighbor agreement for PCA384 over PCA192. Coverage falls slightly on that fresh panel, and resample stability is mixed. The development and confirmation panels below remain separate.

## Exposed development panel

On the existing eight-source development panel, **PCA384 improves chance-adjusted source-neighbor agreement over PCA192**. The primary difference is **+0.012920 [0.008080, 0.017714]**. Leaf coverage is higher, but raw-leaf stability is lower in each of the three fixed discovery resamples. This supports a quality/stability tradeoff on this panel, rather than an unconditional recommendation to double the dimension.

The 2,304 queries (288 per source) had already been exposed. This is a development comparison, not fresh confirmation. The endpoints use the same 50K-fit covariance: PCA384 preserves the old mean and first 192 basis columns exactly and appends the next 192. Each width receives its own final unit normalization. Slicing an already normalized 384D coordinate would not reproduce the 192D control.

## Development comparison

Both representations use 10,000 discovery rows, 5,000 calibration rows and three fixed 80% discovery resamples. The new 384D endpoint gets four partitions under the existing graph/Leiden/Ward recipe; the four accepted 192D partitions are reused without refitting. Each fresh worker exactly reproduces all 17,304 old coordinate rows, thresholds, assignments and source-neighbor contributions before using the new results. A second worker also exactly reproduces the new saved coordinates.

The primary score is **C = (A − E) / (1 − E)**. A measures agreement between each query's predicted raw leaf label and its 30 nearest source-space discovery neighbors, including complete boundary-tie mass. E is that predicted label's frequency among discovery rows. A and E are averaged equally over the eight query sources before C is computed. All queries remain in the primary, including rejected assignments.

| Representation | C | Leaf coverage | Raw-leaf ARI, resamples 1 / 2 / 3 |
| --- | ---: | ---: | --- |
| PCA192 | 0.628565 | 78.472% | 0.70590 / 0.71340 / 0.73120 |
| PCA384 | 0.641485 | 80.425% | 0.68129 / 0.70913 / 0.64339 |

The one prespecified contrast uses 10,000 paired within-source bootstrap draws, seed 202610076384, and 0.025/0.975 linear quantiles. The nonlinear statistic is recomputed within every draw; none were invalid. Its interval conditions on the fixed models, support and fitted partitions. Coverage, sourcewise summaries and all three resample comparisons are descriptive. These geometric labels have no measured semantic or human-navigation benefit.

## Development costs and audit

FP32 coordinates cost **768 bytes per row at 192D and 1,536 bytes at 384D**, excluding labels, IDs and indexing. Logical mean-plus-basis parameters occupy 1,185,792 and 2,365,440 bytes. Both private 384D and qualified public 192D paths use the declared CPU padded-256 context; this experiment does not qualify a new public 384D API or GPU coordinate equivalence.

The producer clock elapsed 107.145 seconds, and the independent audit clock 54.587 seconds, including their dispatch and closure overhead. These are experiment durations, not request latency. The two fresh producer workers passed the original conservative cost gates. All five observed processes exited; 29,143,390 bytes across 24 files are retained.

The independent audit rescanned the original 10K source support for every query, including all source-neighbor boundary ties. It reproduced old controls before new assignments, calibration, coverage, stability, sourcewise summaries and every bootstrap draw. Model projection and graph/Leiden/Ward discovery remain producer-certified; the audit replays saved coordinates and partitions rather than refitting them.

A separate [coefficient-only audit](evidence/pca384-clustering/coefficient-acceptance.json) accepted the retained PCA384 basis against the original covariance under unchanged geometry tolerances. The [PCA384 retrieval attempt](PCA384_RETRIEVAL.md) remains incomplete after its evaluator cache failure. Neither geometry qualification nor this clustering result supplies a 384D retrieval score.

The existing [composite lens](COMPOSITE_LENS.md) continues to expose its qualified 2D/3D display, learned96 grouping and PCA192 retrieval. This result adds evidence without replacing the grouping partition or a default. The separate confirmation below tests fresh-query transfer of these fixed partitions.

## Development evidence

[Prospective protocol](evidence/pca384-clustering/protocol.json), [complete results](evidence/pca384-clustering/result.json), [independent numerical audit](evidence/pca384-clustering/audit.json), [root acceptance](evidence/pca384-clustering/root-acceptance.json), [independent closure review](evidence/pca384-clustering/independent-review.json), and [resource closure](evidence/pca384-clustering/resource-closure.json). The separate [geometry protocol](evidence/pca384-clustering/coefficient-protocol.json) and [geometry acceptance review](evidence/pca384-clustering/coefficient-independent-review.json) preserve the scope of the retained coefficient check.


## Fresh confirmation: 512 queries, fixed partitions

On **512 new queries, 64 from each of the same eight sources**, PCA384 increases C by **+0.012360 [0.002290, 0.022264]** over PCA192. Selection excluded all registered fitting and query IDs and their global SSCD duplicate families. These are fresh query roles within the measured corpus and source populations, not a test of unseen sources.

The study reused all eight accepted partitions, the 10K discovery and 5K calibration roles, models and thresholds. Nothing was refitted or retuned. Before selecting new queries, two fresh workers replayed the exposed controls, preserving the original 2,304-row CPU256 projection context before the fixed 512-row join. The sole primary retains every query, including rejected assignments, and uses complete source-top30 boundary credit against all 10K discovery rows.

| Representation | Fresh C | Fresh leaf coverage | Fresh raw-leaf ARI, resamples 1 / 2 / 3 |
| --- | ---: | ---: | --- |
| PCA192 | 0.626567 | 80.078% | 0.71123 / 0.70342 / 0.71867 |
| PCA384 | 0.638927 | 79.688% | 0.67167 / 0.72808 / 0.70151 |

The paired within-source bootstrap recomputes nonlinear C for all 10,000 draws, seed **202610076385**, with one contrast and 0.025/0.975 linear quantiles. There were 80 negative draws and no invalid draws. The interval conditions on these fixed models, supports, partitions and eight source populations. Coverage is slightly lower at 384D; raw-leaf stability is lower in two resamples and higher in one. Seven sourcewise differences are positive and one negative, descriptively. These fresh patterns must not be replaced by the development panel's higher coverage and three lower stability values.

The independent audit reconstructed the selected normalized source rows, verified the complete registered ID/family exclusion union, and replayed calibration, assignments, full source30 boundaries and every bootstrap draw. Fresh 384D/192D coordinate production remains producer-certified. This supports one geometric grouping gain; it does not qualify a public PCA384 API, GPU equivalence, semantic labels, human navigation, retrieval quality or a default change.

**The original one-hour study allocation was missed.** A qualification worker-exit check failed before selection; the first saved audit then rejected an existing historical role symlink. Both failures remain retained. A root-approved, audit-only extension preserved the original clock and allowed completion by original start plus 5,400 seconds, within the unchanged 48-hour campaign. No queries were redrawn and no producer fitting or scoring was repeated for the audit repair. Acceptance occurred **67.37 minutes** after the original start, including failures, repairs and waits. The successful audit took 107.299 seconds; cumulative actual audit time was 114.372 seconds. These are research execution costs, not serving latency. All 13 observed processes had exited.

Fresh evidence: [protocol](evidence/pca384-fresh-clustering/protocol.json), [results](evidence/pca384-fresh-clustering/result.json), [independent numerical audit](evidence/pca384-fresh-clustering/audit.json), [root acceptance](evidence/pca384-fresh-clustering/root-acceptance.json), [independent acceptance review](evidence/pca384-fresh-clustering/independent-review.json), [resource closure](evidence/pca384-fresh-clustering/resource-closure.json), [selection seal](evidence/pca384-fresh-clustering/selection-seal.json), and [registered-role closure](evidence/pca384-fresh-clustering/role-closure.json). The [qualification failure](evidence/pca384-fresh-clustering/qualification-failure.json), [engineering amendment](evidence/pca384-fresh-clustering/engineering-amendment.json), [audit failure](evidence/pca384-fresh-clustering/audit-failure.json), [historical-role adapter amendment](evidence/pca384-fresh-clustering/audit-role-amendment.json), and [explicit audit-time extension](evidence/pca384-fresh-clustering/audit-time-extension.json) preserve the full execution history.
