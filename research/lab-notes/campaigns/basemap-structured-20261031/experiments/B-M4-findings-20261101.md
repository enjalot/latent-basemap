# Do complementary persistent views help a pointwise selector?

Updated November 1, 2026, 12:15 EST. Exploratory OpenAlex evidence, one seed,
fixed exposed development roles. All registered fits and the three full profile
panels completed. [Independent scientific review](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/m4-complete-scientific-review-v1.md)
and [diagnostic addendum](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/m4-complete-scientific-review-addendum-v1.md).

## What did we test?

M4 keeps a 2D overview and assigns each point to one of 16 fixed overview
regions. Within each region it learns three persistent 3D views. The independent
bank I and diversified bank D fork from the same trained common bank; W and W+
are wide single-view controls. Fixed, linear and MLP policies choose one whole
view from the point's features. Every reference in a query's selected view uses
that same view. This is not per-query layout fitting or neighbor-assisted
coordinate placement.

The encoder completed 32,768 updates; W completed 32,768; the common bank
completed 8,192, followed by 24,576 updates for each I/D continuation; W+
completed its additional 4,096. All four learned selectors completed 4,096
updates. The evaluation contains 4,096 development families against nested
clean 65,536 and 262,144 references, including a fixed-original-target panel.
There are 57 saved profiles. No confirmation or protected reserve was opened.

## What changed and what did we learn?

Diversification produced complementary source-neighbor rankings. At 262,144
references, the best single-view oracle has utility 0.183345, compared with
0.164294 for D-MLP: an oracle gap of 0.019051. I's gap is 0.006074. Saved
recovery intersections also differ. The oracle reads true utility and cannot be
served. Its advantage shows unused options, not that input features can predict
which option will work.

The actual learned policy does not meet the registered application gates:

| Primary comparison at 262,144 references | Difference | Simultaneous lower bound | Required lower bound |
|---|---:|---:|---:|
| D-MLP utility minus D-fixed | +0.000243 | −0.000102 | > +0.005 |
| D-MLP utility minus I-MLP | +0.000509 | −0.000527 | > +0.005 |
| D-MLP utility minus released W | −0.004048 | −0.005558 | > +0.005 |
| D-MLP B15 recall minus released W | −0.000342 | −0.001523 | ≥ −0.005 |
| Negative difference in zero-B15 rate | +0.001221 | −0.012140 | ≥ −0.010 |

Only the B15 noninferiority coordinate passes. The zero-recovery guard fails
because its interval is too wide to exclude the allowed harm, not because
harm was demonstrated. The smaller reference panel has the same pass/fail
pattern. It does not replace the registered primary density.

The inherited root, filtered to exactly the same region payload, beats D-MLP
at all six budgets on the larger reference set. At 65,536 references, D-MLP
has a B2000 advantage over the filtered root, but not at B15 or B250. Thus
the measured tradeoff is a limited broad-budget benefit at the smaller
density alongside worse tight-budget ordering; it is not a general local-view
advantage.

## How certain are we?

Implementation validity, mechanism evidence, utility and promotion remain
separate. Nine fresh-process serving paths match saved overview, view,
membership and detail coordinates; no reference lookup enters placement.
All 27 complete persistent-view population checks found unique exact FP32
coordinates. These checks establish the tested finite behavior, not global
injectivity or absence of near-collisions. Reference indexing, scene loading,
navigation and full application costs remain to be completed.

Primary uncertainty uses the frozen 2,000 paired family resamples and
five-coordinate simultaneous statistic. Other intervals are descriptive.
This is one trained realization on previously exposed development data.
No promotion is supported, and neither the multiple-view family nor
universal 2D/3D research is rejected.

All local policies share the same payload: mean 16,388.8 and maximum 16,823
records at the larger tier. Current-target coverage is 0.767920; for the
381-query boundary cohort it is 0.609624. D-MLP B15 recall is 0.014714, with
82.59% zero recovery. Complete source-neighbor recovery is unreachable for
72.22% of queries because of region membership. The all-query median inverse
budget is therefore infinite; the finite-only median of 3,504 must not stand
in for it. Source truth uses the prospectively registered ordered FP64
squared-L2 arithmetic on canonical FP32 inputs, not predecessor cosine truth.

## What remains unanswered?

D-MLP changes the owner-default view for only 268 of 4,096 queries (6.54%).
The oracle gap already exists on held-out selector calibration at the smaller
training reference tier: 0.018962, while D-MLP minus fixed is −0.000049.
Lower selector MSE does not show better view decisions. This makes an account
based solely on increased reference density insufficient.

The next useful observation is a saved-state regret decomposition: how much
oracle gain is lost to the fixed 0.01 switching margin, incorrect predicted
view ordering, and zero-coverage cases, by owner region. Keep the threshold
and fitted models fixed. This can distinguish policy abstention from poor
prediction without another fit or tuning on development outcomes. Navigation
and complete state/index costs are separate unfinished consumers.

## Evidence and failures

- [Frozen scientific registration](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/openalex-m4-scientific-v2.json)
- [Current 262,144 profiles](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m4/profiles-current262144-v1/result.json)
- [Current 65,536 profiles](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m4/profiles-current65536-v1/result.json)
- [Original-target competition profiles](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m4/profiles-original65536-at262144-v1/result.json)
- [Uncertainty](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m4/uncertainty-v1/result.json)
- [Serving](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m4/serving-v1/result.json)
- [Registered quantiles, calibration and collisions](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m4/diagnostics-v2/result.json)
- [Measured task receipts](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/jobs)

The first diagnostic wrapper failed because it expected a query-ID field
that was not duplicated in the saved profiles. Its repair used the existing
coverage-array length; both attempts are charged. The earlier source-excess
quantile summaries were repaired to the registered convention on saved
arrays. Neither repair changed a primary endpoint, fit or conclusion. External
GPU occupancy delayed an earlier geometry launch; it is not an architecture
failure. Remaining questions stay open within the original card clocks.
