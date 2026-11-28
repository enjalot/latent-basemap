# Do retrieval corrections also improve clustering?

The fixed affine192 and MLP192 corrections improve retrieval in their respective evaluated panels, but neither prespecified clustering contrast resolved a gain in this development follow-up. The intervals include zero; they do not establish equivalence. A retrieval improvement is therefore insufficient evidence for changing the grouping representation.

This study compares the qualified CPU FP32 outputs of [affine192](AFFINE_PROJECTOR.md), [MLP192](RESIDUAL_PROJECTOR.md) and their **same 50K-fit PCA192** control. It uses the existing 10,000 discovery rows, 5,000 calibration rows, three fixed 80% discovery resamples and **2,304 already-exposed queries, 288 from each of eight sources**. It is not a fresh confirmation. The earlier fresh clustering study used a different, 10K-fit PCA192 basis; its results remain a separate comparison.

Each representation receives four new partitions under the same fixed graph/Leiden/Ward recipe: one complete discovery fit and three resamples. Incoming queries use five-neighbor voting and the fixed calibration policy. The study uses the actual padded-256 CPU projectors without an additional output normalization or FP16 cast.

## Agreement, coverage and stability

The primary score is source-macro chance-adjusted agreement, **C = (A − E) / (1 − E)**. For each query, A measures how much of its 30-neighbor source-space mass has the query's predicted raw leaf label, with complete boundary-tie credit. E is the frequency of that predicted label among all discovery rows. A and E are averaged equally across query sources before computing C. Rejected queries remain in this score; coverage does not filter the primary population.

| Representation | C | Leaf coverage | Raw-leaf ARI against three discovery resamples |
| --- | ---: | ---: | --- |
| PCA192 | 0.628565 | 78.472% | 0.70590 / 0.71340 / 0.73120 |
| Affine192 | 0.627439 | 78.342% | 0.71175 / 0.71767 / 0.71735 |
| MLP192 | 0.627914 | 78.906% | 0.70188 / 0.70761 / 0.71881 |

| Prespecified difference in C | Estimate | Family-adjusted interval |
| --- | ---: | --- |
| Affine − PCA | −0.001127 | [−0.005494, 0.003195] |
| MLP − affine | 0.000476 | [−0.003574, 0.004427] |

The two contrasts share 10,000 paired within-source bootstrap draws, seed 2026102662, with tails 0.0125/0.9875. The nonlinear C statistic is recomputed inside each draw. There were no invalid draws. These intervals describe query uncertainty conditional on the fixed models, supports and twelve partitions; they do not estimate training-seed or corpus-wide uncertainty. Coverage and resample ARI are descriptive, separate criteria. The labels are geometric partitions, without measured semantic usefulness or human-navigation benefit.

## Audit and integration

The independent audit recomputed every query's source-space distances and complete top-30 boundary from the original fixed stored rows. It also replayed calibration and assignments from saved coordinates, coverage, stability and all 10,000 paired draws. Model projection and graph/Leiden/Ward discovery remain producer-certified; the auditor did not refit the partitions.

The CPU-only producer took 98.840 seconds and the independent audit 34.317 seconds, with observed peak process-tree memory of 1.336 GB and 0.389 GB. The closed study retains 43,457,812 bytes across 28 files. These are experiment costs, not request latency.

The existing [CompositeLens](COMPOSITE_LENS.md) continues to use its qualified learned96 grouping partition. This result adds documentation and evidence; it supplies no new clustering API or default promotion. A reusable lens should evaluate neighborhood recovery, grouping agreement, stability and coverage separately before choosing a representation for each task.

Exact evidence: [fixed protocol](evidence/retrieval-clustering/protocol.json), [results](evidence/retrieval-clustering/result.json), [independent saved audit](evidence/retrieval-clustering/audit.json) and [root acceptance](evidence/retrieval-clustering/root-acceptance.json).

A subsequent [384D-versus-192D PCA comparison](PCA384_CLUSTERING.md) improves C on this same exposed panel, while lowering raw-leaf stability in all three fixed resamples. That dimension comparison has its own one-contrast protocol and remains separate from the correction study above.
