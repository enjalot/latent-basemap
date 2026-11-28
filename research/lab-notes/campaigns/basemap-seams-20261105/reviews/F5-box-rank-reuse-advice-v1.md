# F5 exact CPU box-rank reuse advice

Reuse the inherited outward-rounded box counter for the current F5 global and chart-restricted ranks. Source inspection found no numerical or eligibility mismatch in the repaired candidate. This is bounded implementation advice, not a result, new scientific gate, or production admission.

The inherited qualification includes 160 exhaustive cases, 1,920 interval-enclosure checks, twelve selected saved-GPU comparisons, and an exact full 4,096-query × 12M-reference comparison of rank counts, ties, stable-ID top15, FP64 distances and all six budgets. The latter took 31.11 seconds for ranking using two threads. That is useful provenance, **not an F5 timing bound**. The separate FP64 qualification changes only input dtype admission; actual F5 saved maps are FP32 3D, so no downcast or arithmetic change is needed.

## What the minimal adapter preserves

- Validate full source truth and map its IDs once. Build each chart tree over its actual eligible reference subset; send only eligible truth targets to the unchanged counter, then scatter into the original full truth arrays. Other targets remain rank −1/ties 0.
- Preserve sequential FP64 distances, conservative bounds, exact ties and self exclusion. Map local top15 positions back to the full reference order before source-excess/profile computation.
- Compute top15 even when a query has no eligible truth targets; support empty/short chart populations with the original −1/+inf padding.
- Preserve full-population identities and full-N budgets. Native16 and native64 owned views remain different even when a static product has identical coordinates.
- Set Numba to one thread explicitly. The old public wrapper would reset it to two.
- Keep the current clean-reference scope. This adapter does not implement arbitrary whole-family exclusions.

The proposed 12 small adapter cases per source and fixed 16-query actual teacher witnesses per level/view address the changed semantics. Repeating the old broad counter battery would add little. No such numerical work was run by this reviewer.

## Checkpoint finding and correction

The initial candidate overwrote one array before publishing its new manifest. A process interruption between these writes could invalidate the previous checkpoint. Candidate **cbf0516…** instead writes/fsyncs a new array generation, atomically publishes its manifest, then retires the previous referenced generation. This resolves the identified process-interruption issue; machine-crash durability was not tested.

Both actual probe snapshots independently hash to **321b0e…**, already using the adapter_sha256 field. The earlier inspected **acfef0a…** source was not launched. Restrict compatibility to that exact executing predecessor and keep every coordinate, truth, ID/order, chart and counter identity unchanged. No legacy-schema migration is necessary. The initial message naming acfef0a as an executing source was corrected.

## Cost and remaining evidence

The counter avoids scanning all points inside large target-distance balls, which is the relevant improvement over the current implementation. Dense ties can still require large top15 candidate sets and sorting; tree counting also remains geometry dependent. If that case appears, existing qualified partial stable-ID selection is a narrow optimization.

Use actual complete F5 measurements before revising the remaining forecast. Teacher geometry does not bound every student geometry. Count tree/JIT/cache setup, validation/hashing, checkpoint writes, the downstream profile/source-excess consumers and all earlier failed/resumed receipts. The adapter's execution timers cover only its current invocation. Reuse retained ranks without treating a partial panel as a complete profile, and preserve every original arm, level, checkpoint, source, density and view.

**No unresolved material numerical-contract objection was found in this source scope.** Candidate output parity and actual cost remain the manager's bounded measurements. Fits and other independent work need not wait on this advice.

Exact source/report bindings and the historical-versus-running source correction are in the adjacent JSON. Actual incremental review CPU, including one output-parsing failure and compact reread, is recorded once in [the accounting receipt](/data2/latent-basemap-research/seams-20261105/accounting/F5-box-rank-reuse-advice-v1.json). Model/tool/shell overhead, one pre-execution tool-string syntax failure and the final accounting-write tail are unmetered; there was no array/model load, rank recomputation, GPU work, or queue mutation.
