# M4: bounded window entry trades payload size for geometric coverage

**2026-11-01 17:20 EST. Independently reviewed descriptive navigation results.**

The four-window entry cap keeps payloads bounded, but it omits part of many large viewports. This is a concrete operating limit of the registered entry policy. It does not change M4's source-neighbor quality results or establish a retrieval benefit.

## What did we test?

We evaluated the original frozen overview partition and per-owner default view on 256 rectangles: an 8×8 grid of centers across the training overview's first-to-99th-percentile bounds, at four widths. Both independent (I) and diversified (D) banks used the same 65,536 and 262,144 reference tiers. The registry returns at most four owners ranked by positive intersection area, with owner ID breaking ties. Rectangle entry uses each owner's fixed default; it does not infer a point selector for empty space.

We also tested discrete switches among the three saved views for every one of the 4,096 original queries, retaining the overview. Top15 set turnover was measured for all named-view pairs and fixed-to-linear/MLP policies across the original three source-truth panels, with owner and frozen-boundary summaries. These are saved-coordinate interface tests; the separate nine-product serving check covers actual neural placement.

## What changed, and what did we learn?

The policy truncates 72 of 256 rectangles: none at the two smallest widths, 9 of 64 at one-quarter width, and 63 of 64 at full width. Mean omitted geometric area is 7.14%, median zero, p95 45.01%, and maximum 61.56%. Those percentages describe this fixed rectangle roster. They are neither source-neighbor mass nor a user-navigation probability.

| Reference population | Median full-owner payload | Maximum full-owner payload | Maximum visible rows omitted |
|---|---:|---:|---:|
| 65,536 | 8,138 | 16,772 | 45,232 |
| 262,144 | 32,620 | 66,548 | 180,115 |

Full-owner payload includes records outside the viewport. Visible omitted rows count a different quantity. I and D have identical area and payload figures because they share the owner partition. ID plus 3D coordinates use 20 bytes per returned record before index, container and transport costs.

D's named views change more neighbors: mean top15 set turnover is 68.72–71.53%, compared with 22.55–22.89% for I at 262,144 references. The MLP changes the default view much less: mean turnover is 3.93% for D and 0.571% for I. Diversity alone does not demonstrate source-neighbor recovery. The identical map-turnover results under current and fixed-original truth are the same reference competition, not independent replications.

## How certain are we?

Every bank passed 12,288 exact saved-detail destination checks, 4,096 other-owner refusals and 4,096 overview destinations. The finite input tests cover version precedence and the declared point, line and invalid-area cases. The original reference prefix was repaired after a length mismatch between a reusable 1M cache and the 262,144-record owner role. That bug changed no fit, partition, selector or outcome definition. Both attempts cost 4.350338 CPU seconds in total and zero GPU time; this is task cost, not interaction latency.

The independent review checked source, immutable bindings and saved summaries. It did not rerun all binary-array computations. The rectangle roster was materialized after the head outcomes from fixed training coordinates, as disclosed in its execution record. No new gate or confidence claim was attached to it. All existing point-query quality and uncertainty remain separate: for example, D's fixed/MLP B15 at 262,144 references is 1.47298%/1.47135%, with 23.208% of source-neighbor mass outside the selected owner. This is point-entry quality, not rectangle retrieval quality.

## What remains unanswered?

The saved views support discrete same-owner switching and persistent coordinates for new inputs. They do not demonstrate smooth transport between unrelated frames, a shared displacement scale for 2D overview and 3D detail, browser behavior, or useful retrieval from arbitrary rectangles. Complete index/search and deployment accounting is running on CPU while P3 trains.

A prospective comparison of window-entry policies at the same payload would distinguish geometric truncation from poor within-window ranking. It should evaluate visible-row coverage and source-neighbor utility separately. A separate overlap/transport experiment is needed for seams; the present nonoverlapping owner partition cannot answer it. These are next investments, not retroactive changes to the initial card.

Implementation validity, mechanism evidence, application utility and promotion remain separate. The interface checks pass on their finite roster; the payload/coverage tradeoff is measured; useful rectangle retrieval and promotion remain unestablished. The original M4 primary-gate outcome is unchanged, and the architecture family remains open.

## Evidence

- [Independent navigation review](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/m4-navigation-scientific-review-v1.md)
- [Navigation result and all rectangle/turnover artifacts](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m4/navigation-v2/result.json)
- [Original quality findings](B-M4-findings-20261101.md) · [Selector-regret explanation](B-M4-selector-regret-20261101.md)
- [Nine actual serving paths](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m4/serving-v1/result.json)
- [Index-cost execution registration](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/m4-final-index-cost-execution-v1.json)

All absolute artifact paths are on `gsv:`. This addendum does not close the whole card or campaign.
