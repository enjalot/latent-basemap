# M2 overlap: additional coverage can increase competition at small budgets

2026-11-01, 18:45 EST. Original D3 OpenAlex development population: 4,096 one-query source families and the full clean 1M reference population. Five mandatory root-only profiles are complete; the three learned heads are still unfit. These are exploratory results conditional on the exposed R2 support, parents and books.

**What did we test?** We held all root coordinates fixed and varied candidate membership: core-only B, geometric-neighbor overlap T, orthogonal-residual overlap O, nearest-residual overlap N, and the unrestricted root. T/O/N each add at most one eligible alternative view to activated references. Queries use their one default core, or full root for inactive cores. The same full fractional source/map ties and all six original budgets are retained.

**What changed?** T versus core-only B raises source-target coverage by **3.9665 percentage points**, paired95% CI **[3.7028, 4.2399]**. Mean selected payload rises **13.21%** [11.42, 15.43]; p95 payload rises **29.14%** [26.47, 29.14]. Percentile ratios are recomputed inside each shared family resample, not estimated from a ratio of means.

| T minus B, fixed root coordinates | Change in recall, percentage points | Paired marginal95% CI |
|---|---:|---:|
| B15 | -0.0765 | [-0.1318, -0.0195] |
| B250 | +0.0830 | [-0.0846, +0.2474] |
| B2000 | +1.8392 | [+1.5951, +2.0850] |
| B100 | -0.1009 | [-0.2165, +0.0228] |
| B1000 | +0.9831 | [+0.7487, +1.2142] |
| B10000 | +3.4261 | [+3.1510, +3.7044] |

The fraction with zero B15 recovery rises **0.6836 pp**, CI [0.1709, 1.1963]. All 4,096 families remain in each analysis. The 21 root-fallback queries retain their full1M candidate payload.

**What did we learn?** Expanded membership reduces missing source neighbors, but the added candidates also compete for a fixed retrieval budget in unchanged coordinates. Here that tradeoff produces a small B15 loss and clear broader-budget gains. Coverage alone therefore does not establish improved displayed ranking. The fixed-coordinate comparison isolates the effect of membership for this source and these windows; it does not establish that overlap or learned local geometry is generally harmful.

T versus O improves coverage by **0.3906 pp**, CI [0.2555, 0.5339]. Its relative excluded-mass reduction is only **1.3816%**, CI [0.9095, 1.8836], below the unchanged10% routing point requirement. The other registered routing point criteria pass. T−O B15 recall is −0.0065pp, CI [−0.0326, +0.0228]. The original routing gate is unmet; this is not a veto on any learned head.

**How certain are we?** The intervals use the exact original5,000 paired PCG64(seed43) source-family draws, checked against the saved stream digest. They condition on the selected single support/fit/books and do not measure fit-seed or dataset variation. All required aggregate replicates are valid. These are marginal descriptive intervals, not a joint family claim. Full per-query quality, coverage, tail, inverse-budget and source-excess artifacts are retained; fixed source/membership/duplicate cohorts are a separate saved-artifact consumer.

**Validity and failure record.** The first scorer timed out at300wall seconds after saving the complete root profile; it charged299.800769CPU seconds. A new implementation validates the full population once, retains all eligible references and all full source targets in each view, and was checked against an independent complete fractional scorer plus a physical-frame stable-ID top15 oracle. A fixture-variable NameError in the first repair was preserved and corrected under a new version. The completed five-profile consumer charged18.765294CPU seconds, and uncertainty charged1.526404CPU seconds; neither used GPU time. These implementation repairs changed no memberships, targets, gates or scientific scope.

**What remains unanswered?** Whether the three separately trained B/T/O heads can turn the newly available source targets into top-budget recovery, and at what movement, seam, payload and serving cost. All three heads retain their identical initialization and registered optimizer/event law. The common horizon will be selected only by measured complete cost before any head-quality results:65,536 updates if feasible, otherwise the predeclared common16,384 prefix.

**Next discriminating observation.** Compare T/O/B learned coordinates against their identical-membership restricted roots, with the separate original seven-endpoint retention families and full source/boundary/load cohorts. That separates the benefit of added membership from the value and cost of learning the local coordinates. Application utility and promotion remain unresolved.

[Five profiles](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m2/r3/restricted-root-profiles-v3/result.json) · [Paired uncertainty](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m2/r3/root-uncertainty-v1/result.json) · [Frozen cohorts and tails](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m2/r3/frozen-cohorts-tails-v1/result.json) · [Earlier reviewed routing preparation](B-M2-R3-overlap-preparation-20261101.md). Independent [scientific review](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/m2-r3-root-membership-tradeoff-scientific-review-v1.json) passes these aggregate claims and the cohort/tail denominator scope, with no material objections. Conditional cohort intervals are retained separately in [v2](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m2/r3/root-uncertainty-v2/result.json) and were outside that aggregate-claim audit.
