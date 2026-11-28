# Overnight learning journal

## November 4, 11:40 pm EST — costs, fixed windows and inherited findings

**What did we test?** E2 completed2,000-update cost probes for O6/A2/M256 on
both2M populations. E1 built16 fixed windows from each inherited2M overview,
without fitting local heads or opening quality outcomes.

**What changed?** The six-head full-horizon forecast is4.78GPU-stage hours,
including1.25 variable headroom and dependency allowances. All59,626updates
remain registered. E1's independent review closed three definition questions:
exact matched event sampling, FP32/local-frame arithmetic, and degenerate-window
handling. Synthetic loss-sign, initialization,3D-gradient and coverage checks pass.

**What did we learn?** No E1 window is degenerate. OpenAlex windows contain
8,906–215,586 training rows; MONET windows contain20,670–309,307. Source-graph
edges crossing fixed membership are15.27% and5.09%, respectively. These are
training-population geometry diagnostics, not evidence that either objective
improves retrieval. The M4 ranking/margin decomposition proposed as filler
already exists; the [reconciled note](experiments/M4-inherited-decomposition.md)
attributes it to its original smaller, OpenAlex-only scope.

**How certain are we?** Costs are measured probes plus stated forecasts.
Window counts describe complete2M training populations. No quality claim yet.

**What remains unanswered?** Whether useful local ordering can improve under
fixed coverage, how that changes at4M reference density, and whether the frozen
M3 head differences survive the0.5-point benefit margin. Complete matched fits,
saved-map scoring and paired family intervals will distinguish these outcomes.

## November 4, 11:05 pm EST — preparation

The predecessor is closed. The GPU is free, with approximately328GiB free on
`/data` and582GiB on`/data2`. The current overnight budget is separate from all
predecessor spending. No candidate outcomes have been obtained.

Both preferred2M/width1024/seed42 controls reached650,874updates. Their
1024-dimensional penultimate features are architecture-compatible with M3.
Their trunks and2D overview outputs will be frozen and attributed to their
actual2M training selectors. MONET's inherited6M PCA remains separately
attributed; its representation-information union is not called2M.

The original M3 heads have unequal trainable counts after freezing the trunk.
E2 will retain the O6/A2/M256 mixers and prospectively adjust decoder widths
to match active trainable head counts within0.1%. This identifies differences
between matched head designs on shared frozen features, not the operator in
isolation. A vanished historical gap cannot establish that joint training
caused the earlier gain.

## November 4, 11:50 pm EST — qualify the next GPU path early

The eight registered E1 cost probes move to the handoff after the first full E2 fit and exact2M truth. Remaining E2 fits still precede full E1 fits. This exposes local fit/export/resume bugs while there is time to repair them; no scientific roster, objective, budget or quality gate changes. E1 keeps its separate5GPU-hour cap, including the0.3-hour probe allowance.

## November 05, 2026, 12:11 AM EST — E1 measured roster

What did we test? All eight local-head cost probes, both sources and dimensions. What changed? The registered cost-only rule selects L1, L2, 16,384 updates per window; forecast 1.639 GPU-stage hours. This is computational evidence; quality remains unanswered until the saved maps are scored. No objective or dataset was removed in response to quality.

## November 5, 2026, 12:52 am EST — Training diagnostics before local outcomes

The full E1 fits will retain a loss trace for every 32-update window block, with sampled source-order accuracy and tie counts for L2. The counters already exist in the registered computation; retaining their increments changes no objective, sampling, horizon or gate. This distinguishes a task that continues to improve during fitting from one that is already easy before interpreting any B15 result. The trace describes training events, not held-out ranking. The independent review will also distinguish raw seam discontinuity from unconstrained translation/rotation of the separate charts.

## November 5, 2026, 1:32 am EST — OpenAlex frozen-head comparison

What did we test? O6, A2 and M256, each after 59,626 successful updates on the
same frozen 2M-support trunk, against the matched 2M and 4M clean references.
All three fits completed without skipped updates. All six saved-map scoring
tasks and 65,536 paired-family resamples completed. The final cross-source
serving/completion audit and independent claim review are still pending.

What changed? At the primary 2M reference tier, O6−M256 is **+0.368 B15 pp**
(95% interval **0.220–0.518**), below the registered 0.5-pp point margin even
though the interval is positive. At B250 it is **+2.311 pp [1.981, 2.640]**;
at B2000, **+1.825 pp [1.563, 2.087]**. The fraction of queries with no B15
recovery decreases by **2.661 pp [1.245, 4.077]**. O6−A2 is
**−0.090 B15 pp [−0.249, 0.070]**;
that comparison does not establish an operator advantage.

What did we learn? Under this fixed representation and matched head allocation,
O6 offers a broader-budget improvement over the MLP on this source, without
meeting the B15 benefit margin. The point margin is unchanged. This is not a
rejection of the operator family and not an application-promotion decision.

Density exposes a useful budget tradeoff. O6's B2000 recall is **53.584%** at
2M references and **45.382%** at 4M. Keeping a 0.1% candidate fraction instead
gives **56.335%** at 4M (B4000), a paired **+2.751 pp [2.422, 3.081]** over
the 2M fraction. These are current-truth population contrasts: the target set
changes along with competition and proportional budget. They do not isolate
crowding. Coverage is 1 throughout.

How certain are we? These are pointwise 95% intervals over 4,096 exposed
development families, conditional on the fitted models and support. They do
not measure seed, support or new-domain variation. What remains unanswered?
The MONET effect, final saved-model serving witnesses, and whether a historical
joint-training gain is attributable to the representation or the head design.
The pending matched MONET result distinguishes source generality; separating
joint from frozen learning would require a new matched factorial.

Evidence: [immutable OpenAlex interval record](/data2/latent-basemap-research/next-20261105/e2/openalex-uncertainty/result.json).

## November 05, 2026, 02:56 AM EST — Fixed-window coverage on both sources

What did we test? The frozen L0 restricted overview on both 2M-support sources,
with 2M clean references and the same 4,096 exposed development families.
What changed? Both baseline profiles are now complete. OpenAlex B15 recall is
1.5479% and mean source-neighbor coverage is 82.7637%; MONET B15 is 5.3353%
and coverage is 93.7663%. Zero-B15 fractions are 82.4463% and 58.0811%.

What did we learn? The two fixed partitions impose different coverage ceilings
before any local objective is compared. Better within-window ordering can only
recover the neighbor mass that membership makes available. These descriptive
means characterize the fixed exposed panel; they are not a causal comparison
of dataset difficulty or proof that window boundaries explain every miss.

What remains unanswered? Learned L1/L2 changes, paired uncertainty and overlap
coverage potential. The pending learned-map scores, byte-identical coverage
witness and two-window union diagnostic distinguish ordering improvements
from membership limits. The accepted registrations and gates remain unchanged.

Operationally, all six E2 fits have completed 59,626 updates with zero skips.
MONET E2 scoring runs on seven CPU lanes while the first E1 GPU fit advances.
The final scientific reviews remain pending the complete cross-source records.

Evidence: [OpenAlex L0](/data2/latent-basemap-research/next-20261105/e1/openalex-L0-d2-2000000-score/result.json),
[MONET L0](/data2/latent-basemap-research/next-20261105/e1/monet-L0-d2-2000000-score/result.json).

## November 05, 2026, 03:00 AM EST — E2 paired results available

What did we test? The registered matched maps on both 2M-support sources, against 2M/4M clean references. What changed? Complete saved-map estimates and paired family intervals are now available.

| Source | Contrast | 2M B15 (pp; 95% CI) | 4M B15 (pp; 95% CI) | Per-source 2M B15 screen |
| --- | --- | --- | --- | --- |
| openalex | O6-A2 | -0.090 [-0.249, 0.070] | -0.033 [-0.166, 0.101] | benefit margin not met in this comparison |
| openalex | O6-M256 | 0.368 [0.220, 0.518] | 0.225 [0.101, 0.352] | benefit margin not met in this comparison |
| monet | O6-A2 | 0.291 [0.054, 0.531] | 0.090 [-0.114, 0.295] | benefit margin not met in this comparison |
| monet | O6-M256 | 0.994 [0.762, 1.227] | 0.757 [0.560, 0.955] | benefit margin met |

How certain are we? Pointwise95% intervals across the exposed4,096 development families, conditional on these fitted maps; no seed or support uncertainty. What remains unanswered? Promotion, robust population transfer and any unresolved validity objections. Complete quality, seams and cost profiles plus the independent claim review distinguish utility from a narrow B15 effect.

## November 05, 2026, 03:29 AM EST — E2 independent interpretation

All six frozen-trunk fits completed 59,626 updates on 2M support. MONET O6−M256 gains 0.994 pp B15 (95% [0.762, 1.227]) and passes the broad-budget and zero-recovery guards; OpenAlex gains 0.368 pp [0.220, 0.518], below the unchanged 0.5 pp point margin. O6 does not meet that margin against A2 on either source. Broad-budget gains coexist with substantial zero recovery, and 4M fixed-budget losses reverse at proportional budgets. This supports the complete O6 head allocation on fixed inputs, not an isolated operator effect or a causal explanation of historical joint training. The next discriminators are mixer-by-decoder allocation and matched frozen/joint contrasts at the same 2M support, with measured cost: O6 updates cost roughly 2.1–2.25× M256. Promotion and deployment performance remain unassessed.

[Question-level learning record](experiments/E2-learning.md) · [Independent scientific review](reviews/E2-scientific-claims-review-v1.md).

The linked learning record preserves the test, outcome, uncertainty, unresolved mechanisms and the next discriminating observation.

## November 05, 2026, 03:32 AM EST — OpenAlex local ordering: dimension and objective separate

What did we test? All four full OpenAlex local-head fits, with 16,384 accepted
updates in every window, against the unchanged L0 membership at 2M/4M references.
What changed? The source's full paired intervals and seam diagnostics are ready;
MONET is still fitting, so this is not the final cross-source conclusion.

At the primary 2M tier, 2D L1−L0 is −0.1335 B15 pp [−0.2718, +0.0049];
2D L2−L0 is −0.8822 [−1.0156, −0.7503]. Neither meets the registered benefit
margin. Secondary 3D L1−L0 is +1.8636 [1.6683, 2.0638], with gains of
10.0895 pp at B250 and 7.6156 pp at B2000. The 3D ranking head gains only
0.2572 B15 pp [0.1025, 0.4134] over L0 and loses 1.6064 pp
[−1.8099, −1.4063] against 3D L1. Coverage is identical across all arms.

What did we learn? Fuzzy local ordering has a substantial 3D lead on this
source; the primary 2D question remains unsupported by these tested heads.
The ranking objective with uniform within-window negatives is worse than
fuzzy supervision here. This does not reject ranking objectives, nor show
that 2D information is absent. Learned heads consume frozen trunk and source
features, so this is not recovery from the 2D overview coordinates alone.

The 3D L1 raw seam jump across 514 exposed development boundary queries has
mean 50.839, median 42.996 and p95 113.591 in the declared overview frame.
These jumps include unconstrained chart-frame drift and alternate-chart
extrapolation. They show substantial chart disagreement near boundaries,
not irreducibly incompatible geometry or a measured boundary-crossing trajectory.
Own-window coverage is 82.7637%;
allowing the nearest two windows would expose 88.9242% of true-neighbor mass.
That union is opportunity only, not an evaluated overlapping-map method.

How certain are we? Retrieval intervals are pointwise 95% paired-family
intervals on 4,096 exposed families, conditional on these fits. Seam and union
figures describe the stated finite panel. Final cross-source validity and
scientific review are pending. What remains unanswered? MONET transfer, why
this sampled ranking objective loses fine ordering, and how much seam error
is removable without changing within-chart ranks. A new difficult-negative
objective or calibration-only alignment diagnostic could distinguish these
explanations; neither is added to tonight's roster.

Evidence: [OpenAlex E1 intervals](/data2/latent-basemap-research/next-20261105/e1/openalex-uncertainty/result.json),
[seams and union coverage](/data2/latent-basemap-research/next-20261105/e1/openalex-seams/result.json).

## November 05, 2026, 04:00 AM EST — E1 paired results available

What did we test? The registered matched maps on both 2M-support sources, against 2M/4M clean references. What changed? Complete saved-map estimates and paired family intervals are now available.

| Source | Contrast | Output role | 2M B15 (pp; 95% CI) | 4M B15 (pp; 95% CI) | Per-source 2M B15 screen |
| --- | --- | --- | --- | --- | --- |
| openalex | L1-L0-d2 | 2D primary | -0.133 [-0.272, 0.005] | 0.013 [-0.099, 0.124] | benefit margin not met in this comparison |
| openalex | L1-L0-d3 | 3D secondary | 1.864 [1.668, 2.064] | 1.414 [1.255, 1.577] | benefit margin met |
| openalex | L2-L0-d2 | 2D primary | -0.882 [-1.016, -0.750] | -0.547 [-0.648, -0.448] | benefit margin not met in this comparison |
| openalex | L2-L0-d3 | 3D secondary | 0.257 [0.103, 0.413] | 0.272 [0.148, 0.397] | benefit margin not met in this comparison |
| openalex | L2-L1-d2 | 2D primary | -0.749 [-0.876, -0.625] | -0.560 [-0.656, -0.467] | benefit margin not met in this comparison |
| openalex | L2-L1-d3 | 3D secondary | -1.606 [-1.810, -1.406] | -1.143 [-1.305, -0.985] | benefit margin not met in this comparison |
| monet | L1-L0-d2 | 2D primary | 0.103 [-0.184, 0.392] | 0.208 [-0.016, 0.436] | benefit margin not met in this comparison |
| monet | L1-L0-d3 | 3D secondary | 5.195 [4.834, 5.565] | 4.080 [3.783, 4.380] | benefit margin met |
| monet | L2-L0-d2 | 2D primary | -2.549 [-2.834, -2.267] | -1.546 [-1.755, -1.341] | benefit margin not met in this comparison |
| monet | L2-L0-d3 | 3D secondary | 1.465 [1.136, 1.792] | 1.392 [1.130, 1.654] | benefit margin met |
| monet | L2-L1-d2 | 2D primary | -2.651 [-2.923, -2.380] | -1.755 [-1.965, -1.548] | benefit margin not met in this comparison |
| monet | L2-L1-d3 | 3D secondary | -3.730 [-4.090, -3.377] | -2.689 [-2.993, -2.384] | benefit margin not met in this comparison |

How certain are we? Pointwise95% intervals across the exposed4,096 development families, conditional on these fitted maps; no seed or support uncertainty. What remains unanswered? Promotion, robust population transfer and any unresolved validity objections. Complete quality, seams and cost profiles plus the independent claim review distinguish utility from a narrow B15 effect.

## November 05, 2026, 04:24 AM EST — E1 independent interpretation

E1 completed all eight full fits at 16,384 successful updates per window, with matched events, fixed membership and passing saved-model witnesses. The primary 2D benefit was not established: fuzzy L1 was near L0 and ranking L2 reduced B15 on both sources. Secondary L1/3D improved 2M B15 by 1.864 pp [1.668, 2.064] on OpenAlex and 5.195 pp [4.834, 5.565] on MONET, meeting the registered two-source benefit screen and broader utility guards. Ranking trades tight-budget performance for broader recovery: L2/3D exceeds L1/3D at the 1% budget by 4.110 and 2.428 pp. Large alternate-chart disagreements remain in the seam band; exact-boundary continuity was not measured, and gauge drift and off-window extrapolation remain unresolved. These conditional, pointwise results neither establish a universal 2D limit nor promotion readiness.

[Question-level learning record](experiments/E1-learning.md) · [Independent scientific review](reviews/E1-scientific-claims-review-v1.md).

The linked learning record preserves the test, outcome, uncertainty, unresolved mechanisms and the next discriminating observation.

## November 05, 2026, 04:24 AM EST — Overnight work closed

All 95 queued stages and 14 full fits completed, with both scoped scientific reviews and saved-artifact audits passing. No arm or horizon was shortened. Final settled spending is 4.534 GPU-stage hours and 7.459 CPU-core hours; inherited costs remain distinct. The GPU was released at 3:49 am EST, and owned controller/monitor services and timers are stopped.

The strongest new lead is secondary 3D fuzzy local ordering, with seams unresolved. The 2D benefit remains unestablished; ranking has a broad-versus-tight budget tradeoff. E2 supports a guarded MONET complete-head gain without isolating mixer or historical joint-training effects. The [next-investment proposals](next-investments.md) name the remaining discriminating observations. No new batch, promotion, confirmation access or commit is admitted. [Closure inventory](/data2/latent-basemap-research/next-20261105/reports/closure.json).
