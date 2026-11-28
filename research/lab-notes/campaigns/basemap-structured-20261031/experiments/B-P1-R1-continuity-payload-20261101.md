# Root-to-detail neighbor continuity and complete payload cost

**2026-11-01 18:31 EST.** The original P1 R1 scientific comparison is unchanged. These saved-artifact consumers fill two original application-reporting obligations: neighbor turnover when entering a detail view, and actual serialization of overview/detail/chart addresses.

We compared the same query's stable-ID top15 in the full root with its top15 in each of the20 original map/filter states, on all three original panels. For the2,048 exposed development queries against1M clean references:

| Destination | Mean old neighbors retained out of15 | Fraction retained |
| --- | ---: | ---: |
| root-R0 | 14.96973 | 99.7982% |
| root-R3-u81920 | 10.32910 | 68.8607% |
| H3-u81920 | 0.06250 | 0.4167% |
| H4-R3-u81920 | 0.06152 | 0.4102% |

The root-aligned R0 filter preserves almost all visible nearest neighbors. Filtering unchanged root coordinates by learned R3 changes about31% of that neighborhood; entering either learned H3 or H4 detail replaces almost all root neighbors. Similar turnover appears on the512 fitted-query and512 unseen-query-to-training panels. All60 per-query outputs retain the frozen source-radius, source-boundary and inherited-root-region summaries.

This measures an abrupt change in neighborhood identity. It is not evidence that those replacement neighbors are scientifically wrong, nor a geometric seam measurement: source-neighbor recovery is evaluated separately in the existing quality profiles. Independent chart frames make cross-frame displacement N/A, and deterministic stable-ID top15 selection is not invariant to arbitrary choices at a tied map boundary. These are finite-panel descriptive distributions without a new confidence interval or gate. The next useful discriminator is whether continuity-preserving hierarchy supervision can retain source quality without forcing an already distorted root neighborhood onto detail.

The serialization consumer repeated the original40 map×reference cases and all307,200 query-budget responses. Each response contains a bound release/map/reference-panel header and packed little-endian rows with stableID(8bytes), root2D(8), detail2D(8) and chart address(2):26bytes per returned record, plus header. Every response roundtrips its exact IDs, root/detail FP32 coordinates and chart; retained samples and stream hashes make the byte counts reviewable. This concrete format is an observed operating point, not a minimum or compression lower bound.

For H3 on the clean panel, mean serialized sizes are 932 bytes atB15, 7044 atB250 and 260548 atB10000. Median encode times are 0.0151, 0.0236 and 0.4213ms respectively. Encoding includes root-coordinate gather, header and owned output bytes; index/search, decode/audit, source placement, network and browser boundaries remain separate. Original top15, eligible payload and actual-budget counts match in every case.

Turnover cost1.281854CPU seconds; full index/search/serialization observation cost239.124383CPU seconds, both0GPU. No fit or coordinate export was repeated. P1's final inclusive cold-launch measurement is queued on the same saved20products; whole initial completion remains pending that observation and independent closure.

Artifacts: [turnover](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p1/r1/root-chart-turnover-v1/result.json), [serialized payload](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p1/r1/serialized-payload-v1/result.json), [original completion audit](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/p1-initial-r1-completion-scientific-review-v1.json), [quality and limits](B-P1-R1-findings-20261101.md), [deployment accounting](B-P1-R1-application-costs-20261101.md).


Independent [scoped review](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/p1-continuity-payload-scientific-review-v1.json) passes both additive items. Decoder roundtrip checks ran and are charged in whole-task CPU; **standalone decoder latency was not measured**. Cold launch and whole-card completion remain separate.
