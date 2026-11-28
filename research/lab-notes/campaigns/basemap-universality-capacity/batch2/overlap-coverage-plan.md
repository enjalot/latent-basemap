# Can adjacent windows recover excluded neighbors?

Prospective identity: **UC-B2-H11-overlap-coverage-v1**. This is a small coverage diagnostic on the existing reusable overview atlas. The [living report](overlap-coverage.md) will link every outcome and qualification receipt.

Better point placement cannot recover a neighbor excluded by candidate membership. H9's source windows contain55.858%/54.321% of source15 mass on average in OpenAlex/MONET. H5's overview windows raise that to61.551%/73.885%, leaving a substantial exclusion. This study asks whether the missing neighbors lie across nearby window boundaries, and how much candidate payload would be needed to include them. The earlier H0 halo screen used a different neural overview and tree; it does not answer this question for H5's16 reusable native-chart windows.

## Fixed design and roles

Reuse both datasets' H5 overview coordinates,16-leaf tree, query/reference owners, source-neighbor truth and full original query identities. Use the existing4,096 exposed development query families against65,536 and262,144 clean references, plus the original65,536 targets under262,144 competition. The overview and boundary definition were fitted on reserved training inputs. All confirmation and predecessor reserves remain closed.

No layout, new-point projection, source graph, embedding or neighbor-rank search is computed. The source15 targets retain their original boundary ties and fractional mass. Only hypothetical candidate-window membership changes; existing coordinates stay fixed.

| Rule | Candidate windows | Information used |
|---|---|---|
| Owner | Current leaf | Frozen overview |
| Nearest adjacent | Owner plus the leaf across the closest shared boundary segment | Frozen overview; inherited deterministic edge ties |
| Adjacent union | Owner plus all leaves sharing a positive-length boundary | Frozen overview tree; corner-only contact excluded |
| Two-hop union | All leaves within two adjacency edges | Frozen overview tree |
| All windows | All16 leaves | Full-coverage identity control |
| Ideal adjacent extra window | Owner plus the adjacent leaf with the most known source15 mass | Unavailable truth-based oracle; diagnostic only |
| Ideal extra window anywhere | Owner plus the best other leaf | Unavailable truth-based oracle; diagnostic only |

Both ideal choices resolve equal source mass by the lowest chart ID. They are not deployable selectors, and no model is fitted to these development-derived choices. Matching two-window cardinality does not match candidate-row count; retain the actual payload of every choice.

## Questions and controls

1. Does the nearest adjacent window contain much excluded source mass for its added payload?
2. How much more could the best adjacent window contain at the same two-window cardinality? This bounds the gap attributable to the geometric selection rule.
3. How much better is the best extra window anywhere than the best adjacent one? This distinguishes nearby-boundary exclusions from nonadjacency in this particular overview.
4. How do one- and two-hop unions trade coverage against candidate rows, including boundary/interior and individual-window cohorts?
5. How does the source-mass distribution over graph hops change when source targets are recomputed at the larger reference population?

Nested unions cannot reduce coverage by construction. A positive gain is therefore not a success gate; its magnitude, remaining exclusion, candidate payload and cohort variation are the useful findings. Coverage is an upper bound on possible recovery. It provides no achieved ranking, seam continuity, multi-chart placement or serving-latency evidence.

## Measurements, validity and uncertainty

Retain per-query source mass by window and hop distance, every selected window, candidate-row count/fraction, zero coverage, unreachable10/25/50/75/90% targets, and full descriptive quantiles. Compute paired2,000-family intervals overall, on the unchanged overview-boundary/interior cohorts, and in each window with at least30 queries. These condition on the fixed maps and exposed queries; no fit/draw or simultaneous uncertainty is claimed.

Qualification independently checks a4×4 grid's adjacency and hop distances, exhaustive ideal choices, point-level fractional source mass and candidate membership, nested sets, deterministic ties, row order, singleton/mixed/duplicate requests and reload. Production checks verify original query/reference/source-truth hashes, all target IDs, total source mass, agreement with H5 owner coverage to1e−12, and exact owner candidate counts. Fixed65K targets must preserve every selection and its coverage as references grow to262K, while candidate counts cannot fall. Input-only geometric selections must also stay fixed when current source targets change.

Original B15 and harm margins remain unchanged for actual ranking studies. This diagnostic cannot pass those gates by substituting coverage for recovery. Missing or invalid cells remain unresolved.

## Resource admission and stopping

Nine CPU stages, **1.094 CPU-core hours maximum**, **zero GPU-stage hours**, **0.02GiB** retained storage. Qualification is bounded to90 seconds, each of six population profiles to120 seconds, and each of two density comparisons to180 seconds. Bounds include process overhead. Closed-form aggregation reuses existing truth and projections; it does not perform expensive pairwise distances.

Both wider3D archives gate qualification, preserving the earlier fit-storage peak. The post-capacity peak including the full-corpus comparison is approximately5.699GiB; the earlier5.989GiB peak remains unchanged. The full enrolled CPU forecast must remain below232 hours before the8-hour closeout reserve. All36-hour limits, physical floors and independent CPU/GPU admission checks remain in force.

One fixed roster, no automatic retry, parameter search, additional layouts or ranking experiment. Any later implementation must receive its own hypothesis, roles and cost forecast. The current diagnostic does not authorize training on its development-derived oracle choices.
