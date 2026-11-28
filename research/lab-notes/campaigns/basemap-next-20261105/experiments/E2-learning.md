# E2: what the frozen-trunk comparison establishes

All six heads completed the registered 59,626 successful updates on 2M training support. The strongest result is a MONET benefit for the complete O6 head allocation over M256. It is not a uniform benefit across sources or controls, and it does not isolate the mixer from the decoder allocation.

The frozen registration, exact result bindings, all-budget estimates, cost records and review limits are in [the independent review](../reviews/E2-scientific-claims-review-v1.json). This note uses the completed immutable results rather than the rolling execution report. It makes no claim about E1 or overnight campaign completion.

## Fixed inputs and the primary comparison

Each source uses its own frozen 2M, width-1024 control checkpoint at 650,874 updates, with the same canonical 768D input bypass available to every head. O6, A2 and M256 each reached 59,626 accepted and attempted updates, with no skips. Their 2,000-update cost probes became the prefixes of the full fits; the remaining 57,626 updates were not a second independent fit. Final exports, the 50,000-update checkpoint and the registered rank-refresh boundaries are retained.

All twelve arm/reference cases cover both original sources, the nested clean 2M/4M references, all six budget definitions and all five original query panels. Primary inference uses the same 4,096 development families. The intervals below use 65,536 shared whole-family resamples within each source. They are pointwise 95% intervals, conditional on this fitted seed and support.

| Primary 2M comparison | B15 difference, percentage points | 95% interval | Registered 0.5 pp point margin with positive interval |
|---|---:|---:|---|
| OpenAlex O6 − M256 | +0.368 | [0.220, 0.518] | Not met |
| OpenAlex O6 − A2 | −0.090 | [−0.249, 0.070] | Not met |
| MONET O6 − M256 | +0.994 | [0.762, 1.227] | Met |
| MONET O6 − A2 | +0.291 | [0.054, 0.531] | Not met |

A positive interval alone does not satisfy the unchanged point margin. In particular, MONET O6−A2 has a positive interval but remains below that margin; OpenAlex O6−M256 does too. The secondary 4M comparison retains the O6−M256 margin on MONET (+0.757 pp [0.560, 0.955]) but not on OpenAlex (+0.225 pp [0.101, 0.352]).

## Broad retrieval, zero recovery and tails

O6−M256 also improves mean recovery at B250 and B2000 on both sources. At 2M, the differences are +2.311 and +1.825 pp on OpenAlex, and +2.476 and +0.461 pp on MONET; all four intervals are positive. All eight arm contrasts across both reference sizes pass the registered broad-budget noninferiority guards.

Zero-B15 recovery remains common. The 2M O6 zero-recovery fractions are 75.22% on OpenAlex and 49.76% on MONET, compared with 77.88% and 53.69% for M256. The O6−M256 zero-recovery differences are −2.661 pp [−4.077, −1.245] and −3.931 pp [−5.347, −2.515], respectively.

O6−A2 is less favorable. On OpenAlex at 2M its zero-recovery difference is +0.879 pp [−0.586, +2.344]. The upper endpoint exceeds the +1 pp guard, so that guard is unproven; this interval does not demonstrate harm. The O6−A2 zero-recovery guard is also unproven at 4M on both sources.

All recorded global coverage fractions are one. These are ordering/retrieval limits rather than loss of eligible reference coverage. The B15 fifth percentile is zero for every arm; the B15 median is zero except for MONET O6 at 2M, where it is one recovered neighbor out of fifteen. O6 does not dominate every marginal tail: at 2M its inverse-90 p95 is 959,055 candidates on OpenAlex and 723,721 on MONET, versus 898,753 and 663,344 for M256. Those are descriptive marginal summaries, not paired tail-effect intervals. No recorded profile has unreachable or undefined inverse values.

## Reference density changes the operating point

The nested 4M comparison changes source truth sets, competitors and proportional candidate counts together. It does not isolate a causal crowding effect.

| O6 development recovery | 2M reference | 4M reference | Paired difference |
|---|---:|---:|---:|
| OpenAlex, fixed B2000 | 53.584% | 45.382% | −8.201 pp [−8.638, −7.767] |
| OpenAlex, 0.1% budget | 53.584% | 56.335% | +2.751 pp [2.422, 3.081] |
| MONET, fixed B2000 | 80.355% | 74.536% | −5.819 pp [−6.211, −5.436] |
| MONET, 0.1% budget | 80.355% | 81.198% | +0.843 pp [0.614, 1.074] |

The 0.1% budget increases from 2,000 to 4,000 candidates. Gains at that budget are not free improvements in fixed-cost retrieval. B15 and B250 also decline at fixed counts for O6 on both sources; the fixed-versus-proportional tradeoff appears across all three arms. Retrieval/search latency for these budgets was not measured here.

Source-excess summaries use the registered cosine units and a stable-ID map-top15 diagnostic with clipped FP32 excess. They are separate from recall's fractional ties and are not severity measurements for every budget.

## What the comparison identifies

The parameter totals match within 0.1%, but their allocation differs substantially. O6's decoder width is 765, A2's is 754 and M256's is 128. Their decoder parameter counts are 468,183, 461,451 and 78,339. A2 retains 32 explicitly null key-bias parameters; its functionally nonnull total is 1,076,315. This is evidence about complete head designs on fixed inputs, not about the mixer alone or matched computation.

Historical joint M3 used 1M fitting support, 1M primary references, a different parameter allocation and ordered FP64 L2 truth. E2 uses the selected frozen 2M control and registered FP32 cosine truth. A similar MONET gap does not prove the same cause, and disappearance of the old gap would not prove that joint training caused it. No causal or formal cross-study difference test was performed.

Development and the descriptive calibration/A/B/C panels were previously exposed. They are not confirmation populations. Known fitting information is 2M source rows on OpenAlex and the MONET 2M support plus the separately fitted, disjoint 6M PCA support; upstream encoder exposure remains unknown. Protected legacy, confirmation and sealed roles stayed closed. No pooled-source, repeated-seed, support-robustness or promotion claim follows.

## Measured cost and the serving boundary

Recorded O6 update time is about 0.0386 seconds on OpenAlex and 0.0414 on MONET, versus about 0.0185 and 0.0184 for M256: roughly 2.09× and 2.25×. A2 is about 0.0432 seconds on both. Matching parameter totals therefore did not match operating cost.

The 32 distinct completed E2 receipts total 12,576.751554 GPU-stage seconds and 18,708.730291 CPU seconds. The separately listed union of shared preparation, features, truth and the small CPU cost fixture adds 118.057161 GPU-stage seconds and 512.750599 CPU seconds. Their combined union is 12,694.808715 GPU-stage seconds and 19,221.480890 CPU seconds; shared costs are not charged again. Inherited control/PCA/encoder production, general orchestration and review overhead are outside those subtotals, not zero.

Torch allocator peaks are recorded, but they are not complete device/process peaks. The fit receipts also do not establish complete historical host-memory peaks. Retained per-task evidence is below the 2 GiB limit; model/head hard-link aliases are not independent storage copies. Shared caches remain owned for named consumers.

The final audit reconstructs the six final heads and trunks in one fresh CPU process and checks 32 fixed exposed positions per product against saved outputs at rtol=atol=2e−4. All pass, with maximum absolute difference 1.2397766e−5. This does not establish bitwise CPU/GPU or top15-rank parity. The saved projection timers measure bulk canonical-input production, not per-product cold startup, latency tails, original-source-to-search latency or a complete deployment/index/payload path.

## Next discriminating comparisons

These are proposals, not newly admitted experiments.

1. Cross mixer choice with common decoder widths on the same frozen 2M inputs, support, truth, seeds and schedule on both sources. Within-width contrasts separate mixer choice from tonight's redistribution of decoder capacity. Report active parameters, FLOPs and measured costs; do not describe such a design as parameter matched unless it is.
2. Compare frozen and jointly trained versions starting from the same 2M trunk, with the same head allocation, populations, truth and horizon. This addresses representation learning directly instead of relying on historical differences.
3. Once that contrast is fixed, test equal-resource operating points and independent seeds/supports. If deployment is intended, qualify actual serving and search separately. The present mean gains do not establish a superior cost/latency frontier.

The completed registered study is valid within the stated numerical and serving witnesses. It supports the guarded MONET O6-over-M256 finding, leaves the other mechanism margins or guards unmet/unproven, and does not assess promotion.
