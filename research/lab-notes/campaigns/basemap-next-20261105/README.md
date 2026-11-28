# Overnight basemap research — November 4–5, 2026

All **14 full fits and 95 numerical stages are complete**, including both
sources, both reference sizes, full quality profiles and saved-artifact audits.
No arm or training horizon was shortened. The [morning summary](morning-summary.md)
contains the independent interpretations, all registered contrasts and the
final resource disposition. The program closed **November 5 at 4:24 am EST**,
ahead of the **11 am EST** deadline. Both independent claim reviews passed
within their stated scopes, and all owned services and timers are stopped.

The primary 2D local-head comparison does not establish a benefit. The secondary
3D fuzzy heads improve B15 by **1.864 points [1.668, 2.064]** on OpenAlex and
**5.195 [4.834, 5.565]** on MONET, with coverage unchanged. Large near-boundary
chart disagreement remains unresolved. Ranking loses at tight budgets while
improving recovery at the 1% budget.

On shared frozen inputs, E2's O6−M256 difference is **0.994 points
[0.762, 1.227]** on MONET and **0.368 [0.220, 0.518]** on OpenAlex. Only MONET
meets the unchanged 0.5-point margin. This identifies a complete head-design
tradeoff; decoder allocation and historical joint-training effects remain open.

- [Owner plan](overnight-plan.md)
- [E2 registration](registrations/E2-v1.json)
- [E1 registration](registrations/E1-v1.json)
- [E1 precise sampling and arithmetic](registrations/E1-clarifications-v1.json)
- [E2 registration review](reviews/E2-scientific-registration-review-v1.md)
- [E1 registration review](reviews/E1-scientific-registration-review-v2.md)
- [E2 results](experiments/E2-frozen-trunk.md)
- [E2 learning record](experiments/E2-learning.md) and [scientific review](reviews/E2-scientific-claims-review-v1.md)
- [E1 results](experiments/E1-local-ordering.md)
- [E1 learning record](experiments/E1-learning.md) and [scientific review](reviews/E1-scientific-claims-review-v1.md)
- [E1 figures and source tables](/data2/latent-basemap-research/next-20261105/reports/E1-figures/retained/)
- [E2 figures and source tables](/data2/latent-basemap-research/next-20261105/reports/E2-figures/retained/)
- [Inherited M4 decomposition](experiments/M4-inherited-decomposition.md)
- [Learning journal](journal.md)
- [Questions and follow-ups](register.md)
- [Recommended next investigations](next-investments.md)
- [Interpretation notes prepared before outcomes](interpretation-notes.md)
- [Morning summary](morning-summary.md)
- [Durable state and accounting](/data2/latent-basemap-research/next-20261105/)
- [Measured resource accounting](/data2/latent-basemap-research/next-20261105/reports/resource-accounting.json)
- [Closure and complete task inventory](/data2/latent-basemap-research/next-20261105/reports/closure.json)

All results are exploratory. Only authenticated inherited training and exposed
evaluation roles are allowed; confirmation and sealed reserves remain closed.
The legacy OpenAlex sealed interval is `[255000,260000)` in its original pool.
The authorized 2M training roles belong to the larger candidate store and
exclude the entire legacy evaluation pool and protected family closure.
See the independent registration review for the namespace evidence.

Limits: 11 GPU-stage hours, 60 CPU-core hours, at most 8 simultaneous CPU cores,
one heavy GPU task, 2 GiB retained evidence per task, 20 GiB scratch per task and
60 GiB free on both storage volumes. Long tasks use user systemd services.
Records and source edits stay uncommitted.

Measured numerical spending is **4.534 GPU-stage hours** and approximately
**7.46 CPU-core hours**, including shared preparation and evaluation; final
supervisor/review accounting is linked above. E2 completed all six 59,626-update
fits. E1 completed all eight L1/L2 source/dimension configurations at 16,384
updates per window. Forecasts were 4.78 and 1.64 GPU-stage hours respectively;
cost selection preceded local quality outcomes. GPU stages occupied 99.3% of
the interval from November 4, 11:15 pm to November 5, 3:49 am EST, while CPU
analysis ran independently. Stage occupancy includes loading and export and
is not a measure of hardware compute utilization.
