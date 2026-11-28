# Card089: soft reciprocal-pair weighting

Root implementation protocol, 2026-09-13. CPU data are prepared; this document is not a GPU release. Quality decisions are specified separately in card089-quality-prereg.md. Existing086/088 runtimes remain untouched.

## Question and evidence

Does reciprocal membership provide useful positive-pair weighting beyond preferring equally many nearer-ranked neighbors, while retaining all original edges? The independent full30M-edge diagnostic confirms that strict mutual-edge deletion isolates357,979 of2M training rows and reduces the largest weak component from99.99245% to73.86505%. Do not train that deletion rule in this experiment. Reciprocal membership is not a semantic correctness label; density gradients can produce legitimate one-way edges.

This is a soft-weighting adaptation, not a reproduction of connected-mutual-graph/path-neighbor UMAP. Prior fuzzy-positive and query-neighborhood fragmentation negatives remain counterevidence. The training draw contains five collection strata; explicitly generated-source evaluation cohorts are separate. Collection labels do not establish content purity.

## Fixed matched intervention

Reuse the original2M×15 ordered directed graph and original023 trained half-scale3D endpoint. Two new60,000 successful positive-LR updates at constant1e-4, fresh AdamW, same input precision, half-scale radii, binary positive targets, weighted-CDF replacement sampler and uniform nonself negative recipe as086. No new encoder features, graph neighbors, loss term or label change.

For each row, let m be the count of reciprocal original15 edges. `reciprocal` assigns raw4 to reciprocal edges and1 otherwise. `rank_count_control` assigns raw4 to its first m original ranked edges and1 otherwise. Preserve the inherited ordering of tied distances. Normalize each row in FP64 to sum15, then storeFP32. Every edge remains positive; rows with m=0 or15 are all ones. Keep identical ordered endpoints and identical per-row stored weight multisets in both treatments.

Audited prepared values have equal FP64 sums of storedFP32 weights in each row, with maximum deviation7.152557373046875e-7 from15. The two total masses are30,000,000.259933144. FP32 reduction order differs in383,896 rows, so do not claim bit-identical arbitrary-precision row reductions. Expected favored exposure is.4924112723327932 in both arms; expected reciprocal exposure is.4924112723327932 versus.36574338691618685. These refer to the actual full2M stored tables, not the separate512-node device fixture.

## Conditional baseline reuse

The matched baseline is086 `all_one`60K only if that experiment completes validly. It is presently unavailable following the086 membership-preflight stop. No baseline substitution or extra baseline allocation is implied. Root release must bind the eventual canonical validation, admission, model and retained replay checkpoint identities. Re-run canonical deep baseline validation before reuse; a stored PASS boolean alone is insufficient.

Actual-device compatibility must compare separate original/proposed import processes on the full2M graph for fresh8 and retained-epoch+8 steps, including model, optimizer, scheduler/scaler and sampling/RNG state. The only permissible fresh comparison omission is explicitly named new089 exposure metadata. Historical epoch replay need not invent missing089 telemetry; separately prove instrumented089 mid-epoch and epoch resume on its own states. Any mismatch stops admission for root review.

## Required device and exposure evidence

Keep the production1536D/512-node full-state canary, wrong identity rejection and122,880-draw matched-negative parity/positive-exposure controls. This is not a full2M training-resume proof. On full2M preflight, use real500/3500 successful-step windows with checkpointing and actual weighted sampler telemetry. Persist finite CDF endpoint, minimum interval, any decreasing interval count, and zero-width positive mass before any rejection, so086's unresolved combined assertion does not conceal the defect class. No inherited tolerance is loosened without a separate reviewed numerical justification.

The root CDF lost-positive-probability ceiling remains1e-10. Record actual attempted and successful reciprocal/nonreciprocal and favored/unfavored slots, including skipped updates and short tails. Keep independent expected fractions from the prepared full table and sampled fractions distinct. Validate row/index-to-endpoint membership on actual consumption, not only aggregate partition arithmetic. New telemetry must preserve off-path numerical state and sampling RNG.

## Resource and provenance constraints

Planning ceiling3600 GPU-occupancy seconds including all compatibility, preparation, canaries, preflights, retries, controller overhead and both new full60K arms;1600 cumulative per arm. No graph search is needed. Admission must use measured complete-arm costs and stop rather than truncate doses if the shared envelope cannot fit. Memory is32GiB for the GPU process tree plus16GiB root CPU, no swap, globalVRAM below30GiB, both actual external GPU leases and owner deadline2026-09-13T23:50:55Z. CPU-only preparation stays within8GiB and two threads.

Freeze final protocol, quality helper/instrument, data and runtime hashes before release. Preserve prior attempts and CPU readiness revisions. Root owns release and scoring; runner owns assigned preparation/execution. No promotion or public replacement follows from readiness or training completion.
