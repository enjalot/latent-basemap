# M4: why does the selector miss the available view?

**2026-11-01 16:11 EST. Exploratory, saved-artifact diagnostic; independently reviewed.**

We decomposed oracle-minus-served recovery into predicted-view ranking regret, the effect of the frozen 0.01 switching margin, and the effect of the no-owner-fits fallback. All three terms sum to the observed gap; the latter two are signed. This introduces no new fit, threshold, selection rule or promotion gate.

For the D MLP selector on the primary 4,096 development families at the 262,144 tier, total regret is **1.9051 percentage points**. Ranking regret accounts for **1.8449 pp** (95% paired family interval 1.7611–1.9323 pp), the margin contributes **+0.0602 pp** (−0.0133–0.1356 pp), and fallback contributes zero because every tested query has a fitting owner. The ranking gap also exists in the fit and calibration populations; this alone does not establish its cause.

The margin's small net contribution hides cancellation: it adds +0.4619 pp on rows whose predicted best view is truly optimal and subtracts 0.4017 pp on rows whose prediction is suboptimal. Thus aggregate cancellation does not mean the margin has no effect on individual queries. Only 268 of 4,096 primary queries actually switch; 1,757 non-default argmax predictions abstain at the margin. Nineteen queries have zero source-neighbor coverage and remain explicit.

**What changed:** the original oracle gap now has an exact numerical decomposition over 20 logical cells and 24 paired D-minus-I component intervals. An independent audit checked 114,688 saved rows, exact role joins and the decomposition residual (maximum 1.39e−17). The diagnostic cost 0.739150 measured CPU seconds and no GPU time; review cost 1.617780802 CPU seconds. Registration and metadata charges are separate in accounting.

**What we learned:** under the existing selector and populations, view ranking is the main aggregate limitation. Simply removing the margin is not the most promising next investment. This does not rule out every threshold change or explain whether the underlying cause is missing selector information, capacity, optimization or the objective.

**Certainty and scope:** the exact decomposition is implementation evidence; family intervals are conditional on these fits, populations and reused exploratory outcomes. No independent confirmation or promotion follows. Opposing margin effects, empty strata, zero coverage and unreachable cases remain in the full artifact; overlapping cohorts cannot be summed as if disjoint.

**Next discriminating observation:** hold view functions, query populations and margin fixed, and compare an explicitly registered richer selector-information control with a capacity/optimization control. A change in ranking regret would distinguish some competing explanations. A threshold sweep on these outcomes would not answer that question cleanly.

[Results](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m4/selector-regret-v1/result.json) · [Scientific review](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/m4-selector-regret-scientific-review-v1.md) · [Prospective diagnostic registration](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/m4-selector-regret-diagnostic-proposal-v2.json). Source artifacts use the local `gsv:` workstation paths in these records.
