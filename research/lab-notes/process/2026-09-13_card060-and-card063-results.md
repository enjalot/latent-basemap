# Stronger global loss fails; normalized collapse repair confirms

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card060-scoring/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card063-scoring/`; [archived protocols, receipts and audits](2026-09-13_card060-and-card063-results/).

## Card060 closes the landmark-strength sweep

Both new 30K continuations completed and passed 2,432 independent scoring checks, but neither meets its prospective quality criteria. Disjoint-pair distance Spearman was .1540 for the original parent, .1198 for ordinary continuation, .1415 for weight .02, .1249 for weight .1 and .0556 for weight .5. The stronger settings do not rescue global distance ordering. Weight .5 is below the parent with paired 98.75% CI [−.1921, −.0034] for the difference.

Local costs also grow: B250 versus ordinary drops .00612 at weight .1 and .05416 at weight .5; continuity drops .01507 and .05449. Those guards fail. This is evidence against these stronger settings in the tested adaptation, not against every possible global objective. Close this strength sweep rather than adding intermediate coefficients after outcomes. GPU occupancy was 1,287.01 seconds under 2,400; CPU scoring/audit separate.

## Cards061/062 establish a faster implementation

The first sparse inactive-row implementation preserved the candidate mathematics but missed its 10% mixed-inference overhead limit: ratios 1.10870 and 1.10636. Card061 remains an engineering FAIL. Its fresh panel was prepared but no fresh candidate outputs were opened by this test.

Card062 made a specific implementation change. The teacher coordinates already copied to CPU can rule out collapse for a minibatch with no output equal to the last-layer bias. A bias match is only a conservative prefilter: active hidden units can cancel to the bias, so flagged batches still inspect the actual activation mask. CPU controls explicitly test that case. This avoids GPU activity-mask synchronization for most batches while preserving the exact operator. Correctness passed, and 20 alternating mixed-inference pairs gave ratios 1.03933 and 1.04166, both within the unchanged limit. Dense collapsed-only timing is reported separately; the mixed benchmark is not a universal production throughput guarantee.

## Card063 confirms quality on new repair queries

Each head received 1,024 additional unique-encoder-hash nontraining collapsed queries. A new general guard contains 900 complement-only queries, 100 per source. IDs and raw hashes are disjoint across the new panels and prior repair queries; enumerated training/evaluation supports and earlier cloud/census samples are excluded. Selection uses the known teacher defect, so this is fresh to repair outcomes, not whole-program unseen or representative full-corpus sampling. The 250K reference remains exposed. The panel audit passed 78 checks and exact encoder truth passed nine independent full-reference probes.

| Head | Teacher B15 | Earlier variable-norm repair | New normalized-direction repair | Primary isotropic control |
|---|---:|---:|---:|---:|
| Ordinary 2M | .10692 | .23991 | **.34089** | .10951 |
| Half-strength 4M | .15760 | .26270 | **.35664** | .15352 |

Both candidates pass every gate. Gains over the earlier repair are .10098 [paired 99.1667% CI .08615, .11580] and .09395 [.08062, .10749], exceeding the .03 practical margin. Gains over the teacher and the primary isotropic control also exceed .03 with positive intervals. The six intervals account for two heads by three comparisons. Two additional fixed isotropic draws remain near the teacher, rather than reproducing the gain; they are sensitivity controls, not alternative selection targets.

B250/B2000 are unchanged on both targeted and general panels. General source/sparse and K15 trustworthiness/continuity screens pass. Active FP32 coordinates remain bit-identical. Maximum displacement is about .000271 of reference RMS for ordinary 2M and .00000447 for half4M. The independent audit passed 377 checks, reconstructing correction/control formulas, full general T/C, direct retrieval probes, primary intervals and every gate. Retention uses point-estimate screens; intervals condition on the fixed heads/reference and control realization. No training-seed replication is claimed.

An initial Card063 canary incorrectly used 32 rows against a 256-batch comparison and stopped before any fresh output. That attempt and its charge are preserved. The fixed 256-row canary passed, then new queries were projected. Candidate and quality criteria were unchanged. Controller-accounted GPU occupancy: Card061 6.02s, Card062 4.68s, Card063 7.44s including its failed attempt. Exact truth preparation took 199.85 CPU seconds with about 5.02GiB peak RSS. GPU preparation pauses are logged separately.

The result validates a confined repair on these new queries. It does not certify the base head, eliminate all visual bands, establish whole-corpus semantic quality, or replace a public map. A next practical step can patch only the already-enumerated collapsed rows into a copied full-corpus map, preserve all other stored coordinates exactly, and audit the patch before presenting it as a preview. No full-corpus patch was performed by these cards.
