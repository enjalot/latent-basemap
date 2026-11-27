# Full-corpus ANN comparison: incomplete

The fixed comparison of source1536, PCA192 and residual192 did **not produce an accepted full ANN quality or request-latency result**. Two source-index builds completed, but the attempts failed before the required native-process closure, fresh restore and request-timing stages were all verified. A final recovery missed its admission cutoff and stopped before starting a GPU phase. The study is closed; no model or index is promoted from these attempts.

This leaves a practical gap: the accepted exhaustive retrieval gains do not yet establish a full-corpus serving advantage. Earlier historical ANN measurements and the accepted [retrieval/clustering comparison](RETRIEVAL_CLUSTERING.md) retain their separate evidence and populations.

## Fixed comparison

The study specified 2,304 already-exposed queries, 288 from each of eight sources, against 103,814,446 references. It compared source1536 with PCA192 and the fixed residual192 model, using cuVS IVF-PQ with 1,024 lists, 96 eight-bit subquantizers and the same 100K fitting IDs. Each representation used query batches of 64 and either 8 or 128 probed lists, making six representation/search-budget combinations. Each requested 250 neighbors.

The protocol required full membership verification, a fresh-process index restore, source-space fractional boundary credit and two rounds of request timing. Request timing included stored-row fetch, normalization, projection where applicable, IPC, index lookup and result materialization; it excluded the original embedding encoder. Small engineering canaries passed for all three representations. Those passes do not substitute for a completed full endpoint.

## Observed failures and costs

| Attempt | Complete attempt wall time | Recorded source-index build time | Stopping condition |
| --- | ---: | ---: | --- |
| Initial source endpoint | 817.656 s | 815.553 s | The native membership worker rejected a lifecycle deadline exceeding its 90-minute limit. |
| Deadline recovery | 943.028 s | 933.201 s | A process-file-descriptor permission error prevented the controller from verifying native exit. |
| Completion recovery | No GPU phase started | No build started | Admission occurred after the original remaining-time cutoff. |

The second attempt retained a native membership PASS log covering all references, but did not retain an observed native zero exit. The exact transient process state at the permission error is unknown. That log is therefore evidence of completed membership work, not successful endpoint completion. The last controller's exact PID and admission timestamp were not retained; its command was observed to exit with code 1, and its output directory was empty.

The two executed failures consumed 1,760.683 seconds of attempt wall time. This includes supervision and failure handling, not just index building. All 42 retained files, totaling 495,404 bytes, were preserved. The 22 previously recorded process IDs were absent at closure, lane locks were available and no GPU process remained. The original clocks were not renewed, and no further ANN recovery is authorized under this closed study.

## Evidence and practical implication

The [final closure](evidence/same-panel-ann/final-closure.json) accepts the failure accounting, **not an ANN result**. The fixed [protocol](evidence/same-panel-ann/protocol.json), [initial failure closure](evidence/same-panel-ann/initial-failure-closure.json), [deadline recovery closure](evidence/same-panel-ann/deadline-recovery-closure.json), [final admission closure](evidence/same-panel-ann/final-admission-closure.json) and [independent final review](evidence/same-panel-ann/independent-final-review.json) retain the exact scope and observations.

The qualified [PCA reference codec](REFERENCE_CODEC.md), [residual projector](RESIDUAL_PROJECTOR.md) and [affine projector](AFFINE_PROJECTOR.md) remain optional coordinate tools. Choosing an operational index still requires a completed comparison of quality, total index storage, build/restore cost and request latency on the intended workload.
