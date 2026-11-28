---
title: "What the research established"
description: "Confirmed improvements, full-corpus limits, and what changed after auditing the measurements."
series: "Research explorations"
order: 7
tags: [research, explorations, summary]
---

The strongest result is a limit on what we should claim: **better scores on a small reference set do not establish reliable neighborhood browsing across 103.8 million points**. We found useful improvements, confirmed some on fresh queries, and then measured where those improvements stopped helping.

The extended research window ended September 13 at 23:50:55 UTC. All admitted experiments and their required scores and audits are complete. The deadline check confirmed that no GPU job or held lease remained and that the reconciled accounting was unchanged. No public map default has been replaced.

## Improvements that survived a fresh-query test

| Intervention | What held up | Where the evidence stops |
| --- | --- | --- |
| Half-strength local-scale correction in a 2M-trained 3D head | Fresh complementary queries improved radius correlation by 0.08192 and B250 recall by 0.00570 against the ordinary head. | The reference had 250K points. The 4M version failed fresh sparse-region guards. |
| Uniform-negative continuation from a fixed trained head | Fresh queries improved multiscale neighborhood overlap by 0.01348, with the required guards passing. | Two added continuation seeds both improved the small-panel score, but one missed the required 0.01 gain. Full-density tight-budget improvement was not established. |
| Source-aware bounded coordinate updates | Fresh image arrivals improved B250 by 0.00935 while old-point movement and retention guards passed. | The displacement limit is an explicit output rule, and source metadata proxies arrival status. The analogous language test failed. |

Fresh queries, additional continuation seeds, larger training support and larger reference populations test different kinds of generalization. Passing one does not replace the others. See [the scale experiments](/explorations-local-scale) and [stable updates](/explorations-growing-maps).

## Full density changes the conclusion

The final four-head study used the same 900 exposed queries and excluded all of them from every reference tier. At 250K references, all four heads recovered about 76% of the true 15 encoder neighbors within 250 inspected map points. At 103.8M references, that fell to about 8%.

| Continuation seed | Ranked B250 | Uniform B250 | Uniform minus ranked, percentage points |
| --- | ---: | ---: | --- |
| 43 | 8.29% | 7.84% | −0.45; paired 95% interval [−1.06, +0.15] |
| 44 | 8.31% | 7.96% | −0.35; paired 95% interval [−0.95, +0.27] |

Both intervals cross zero. Neither a uniform advantage nor equivalence is established. Inspecting 103,816 candidates raises recovery to about 85%, but asks the reader to do much more work. Encoder truth was recomputed for each reference tier, so the curve includes changes in both competition and the target neighbors.

A separate distance check also argues against dismissing poor exact-neighbor recall as harmless near ties. At full density, the earlier uniform head's direct map neighbors had a pooled encoder-distance ratio of 1.623 relative to true neighbors. Reranking the nearest 250 map candidates using encoder distances reduced it to 1.237. Only 18% of the reranked neighbors lay within a chosen 5% allowance beyond the true 15th-neighbor distance. That tolerance is not a human semantic-equivalence threshold. [Measurement details](/explorations-measuring-quality).

## A band is not one diagnosis

We found several distinct phenomena: coherent thin connections with encoder-neighbor support, exact output collapse, flattened local clouds, and competition from dense surrounding points. Selected examples are not a prevalence estimate. Existing training-size comparisons also change recipes and histories, so they do not establish why the 12M map appeared to have fewer bands.

The final camera diagnostic adds a measurable projection effect. For five fixed 3D heads, all twelve prescribed orthographic views lowered encoder-neighborhood overlap, multiscale overlap, trustworthiness and continuity on the exposed 1,800-point panel. For one uniform head, 15-neighbor overlap fell from 36.54% in 3D to a median 32.08% across views. This is not a comparison against a separately trained 2D head or a simulation of perspective, occlusion and picking in the actual viewer. [Explore the same points through the fixed cameras](/explorations-neighborhood-shape).

## What the metric review changed

We now distinguish fixed inspection budgets, corpus-fraction budgets, multiscale overlap, false-neighbor and missing-neighbor severity, local scale, coordinate movement and distance quality. Source and sparse-region guards expose losses hidden by an average. A random control scored better than trained heads on fitted stress while preserving almost no neighborhoods, which rules out using stress alone as the quality decision.

The literature pass and rescores added evidence; they did not relax earlier thresholds. Query bootstrap intervals remain conditional on the tested heads and panel. Two continuation seeds do not establish a training-population confidence interval, and adaptive development results require separately selected fresh confirmation.

Many tested changes failed the required balance: covariance floors, stronger scale correction, compact heads, several global losses, broader attractive support, and directed or reciprocal edge weighting. These negatives concern the tested recipes, not every possible version of those methods.

A separate text diagnostic motivated a utility that preserves original characters within selected chunk spans. Its retrieval benefit remains untested: the round-trip experiment used stored text of unverified raw provenance. A matched original-document re-embedding and retrieval test is still needed. [Text preservation](/explorations-input-format).

## Accounting and the next questions

As of 23:17:40 UTC, the reconciled ledger contains **38.14 hours of settled charged GPU-stage occupancy**, with no open reservations. The overlapping authority windows span 45 hours, 58 minutes and 11 seconds. Charges include setup, copying, I/O, validation, failures and controller time; they are not GPU compute utilization. CPU scoring, audits and publication are tracked separately. Failed attempts and their corrections remain in the record.

The next useful work is task-specific evaluation at full density, matched training-size comparisons for the band question, and tests of actual viewer interaction. Small-panel optimization alone will not answer those questions. These are proposed research priorities, not new GPU allocations.
