# M4: the requested decomposition already exists

Reconciled November 4, 2026, 11:40 pm EST. This is inherited OpenAlex evidence,
not a new overnight comparison. Its 65,536/262,144 reference tiers and original
support do not meet tonight's matched, two-dataset 2M minimum. No new selector
was fitted and no new small-population result was substituted for E1 or E2.

The saved [selector-regret task](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m4/selector-regret-v1/result.json)
already separates predicted-view ordering, the fixed switching margin and
fallback. The overnight plan's roughly 1.84-point number is **ranking regret**;
total regret is 1.905 utility points on the larger current-target tier.
These are points of M4's registered multi-budget utility, not B15 points.

| Inherited D-MLP population | Ranking regret | Margin effect | Fallback | Total regret |
| --- | ---: | ---: | ---: | ---: |
| Held-out selector calibration, 4,096 queries | 1.9072 | −0.0111 | 0 | 1.8962 |
| Current 65,536 references, 4,096 development queries | 1.8267 | 0.0526 | 0 | 1.8792 |
| Current 262,144 references, same queries | 1.8449 | 0.0602 | 0 | 1.9051 |
| Original targets competing at 262,144 references | 1.6271 | 0.0418 | 0 | 1.6689 |

On the 262,144 current-target tier, the inherited descriptive 95% intervals
are 1.7611–1.9323 points for ranking regret, −0.0133–0.1356 for the margin
effect, and 1.8179–1.9967 for total regret. Those intervals use the predecessor's
2,000 paired draws, not tonight's E1/E2 procedure. Calibration values above
are descriptive means; no calibration interval is invented.

The main lost opportunity is incorrect predicted view ordering. Removing the
fixed0.01 switching margin has only a small observed net effect; cancellation
means this does not bound what another threshold could do. The margin can
help or hurt individual queries. The calibration panel was held out from
selector fitting but was previously exposed and used in W release selection;
it is not fresh validation. Regret already exists at the original65,536-label
tier, so the larger reference tier cannot explain all of it. Changes between
current and fixed-original target panels show density/target competition,
but are not an additive causal allocation of the total regret.

A useful next experiment would hold the maps and membership fixed and compare
the utility-regression selector with a pairwise view-preference objective,
on matched 2M support in both datasets. Freeze its cost and calibration roles
before outcomes. The current evidence does not establish that the available
input features can predict the oracle's choice.

Sources: [held-out calibration](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m4/selector-regret-v1/retained/S-D_mlp/summary.json),
[65,536 tier](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m4/selector-regret-v1/retained/profiles-current65536-v1-D_mlp/summary.json),
[262,144 tier](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m4/selector-regret-v1/retained/profiles-current262144-v1-D_mlp/summary.json),
[fixed-original targets](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m4/selector-regret-v1/retained/profiles-original65536-at262144-v1-D_mlp/summary.json).
