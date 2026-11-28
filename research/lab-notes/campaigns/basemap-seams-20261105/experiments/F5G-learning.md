# Is student coordinate error small at neighborhood scale?

**All registered saved-array consumers and independent outcome review are complete; manager interpretation adopted.** Student error is large relative to local map spacing, even when pooled coordinate loss has improved. This is a more useful precision scale for dense maps than one global coordinate normalization.

F5G uses the complete frozen F5R roster: two sources, five student arms, two checkpoints, two levels, two reference sizes and both visibility rules. No new fit, nearest-neighbor search or rank evaluation was needed. Each query's error is compared with the teacher's fifteenth-neighbor radius. Reference endpoint errors and relative pair-vector errors are included, so a common translation is not mistaken for relative distortion. All five query roles, fixed membership groups and zero/undefined-radius cases remain visible.

For the final shared student under global visibility:

| Source | Level | Reference size | Median query error / radius | Median relative pair error / radius |
|---|---:|---:|---:|---:|
| OpenAlex | 16 | 2M | 8.04 | 11.34 |
| OpenAlex | 64 | 2M | 17.14 | 19.04 |
| MONET | 16 | 2M | 32.79 | 50.37 |
| MONET | 64 | 2M | 55.20 | 61.05 |
| OpenAlex | 16 | 4M | 10.13 | 14.36 |
| OpenAlex | 64 | 4M | 21.73 | 24.13 |
| MONET | 16 | 4M | 43.35 | 66.34 |
| MONET | 64 | 4M | 73.62 | 80.55 |

These are descriptive medians on all 4,096 development families, not median confidence intervals. Absolute query errors are unchanged by reference growth; the local radii shrink and neighbor sets change. One MONET fine 4M development query has zero teacher radius with positive error, so its ratio is infinite. It remains in the complete-population result and bootstrap rather than being dropped. Heavy tails make mean ratios much larger than medians.

At 2M, global teacher-neighbor retention for the final shared student averages only 1.174%/0.658% on OpenAlex and 2.546%/1.895% on MONET at coarse/fine levels. Full paired architecture, checkpoint and density intervals and fixed ratio-bin associations are saved. Error/radius above one is not a failure gate or a sufficient rank-stability criterion: competitor errors and rank margins were not measured. Relative vector error can also reflect a common rigid rotation, which preserves ranks. The separately saved pair-distance distortion remains large (final fine/global 4M medians 23.35 OpenAlex and 80.00 MONET, in local-radius units). Competitor margins and causal attribution remain unmeasured. Association is not causation.

Together with [F5P](F5P-learning.md), this separates two limitations: finite native-boundary disagreement and errors much larger than local spacing, including at the coarse level. A child token could address the first without resolving the second. The useful next test must measure actual source detail and teacher-neighbor retention after an intervention, not merely lower pooled loss. The ratios are not demonstrated monotone surrogates: final shared/global finite-pair correlations with retention are positive in every source/level/tier cell. At the fine level with 2M references, half-to-full fitting increases the mean relative-error/radius ratio on both sources while retention changes remain unresolved. MONET also retains 78 of 576 paired metric intervals as undefined under extended-real arithmetic; no finite-only replacement is substituted.

Validity: all thirteen CPU jobs completed using authenticated saved arrays and original paired draws. Mechanism: relative precision is inadequate on much of this operating range; the fraction of retrieval loss attributable to it is unresolved. Utility: no improved map was trained here. Promotion: unassessed. Producer cost is **19.578 CPU seconds, zero GPU**, plus separately recorded metadata/reviews.

[Registration](../registrations/F5G-v1.json) · [combined source review](../reviews/F5G-combined-source-review-v1.json) · [complete artifacts](/data2/latent-basemap-research/seams-20261105/neighborhood-error/complete-summary/result.json)

[Independent outcome review](../reviews/F5G-scientific-claims-review-v1.json) · [manager adoption](../reviews/F5G-manager-scientific-adoption-v1.json).
