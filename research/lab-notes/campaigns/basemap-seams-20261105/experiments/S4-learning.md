# S4: do geometric overlaps expose the missing relationships?

Seam agreement is directly supervised on the relationships and shared points exposed to it. Two charts can overlap geometrically while failing to share important source neighbors. This adaptive diagnostic measures that possible bottleneck before the learned seam outcomes are interpreted.

On each source, it counts original training edge records and fuzzy mass retained by the expanded memberships, separately from duplicated per-chart records. For development queries, it partitions truth mass into same-owner, cross-owner with shared expanded membership, and cross-owner without that opportunity. It then reports how those categories relate to zero tight-budget recovery and the large candidate budgets needed for 90% recovery.

Shared membership is an opportunity for within-head positive exposure, not proof that an edge was sampled or that a same-point agreement loss couples those endpoints. Global serving still admits every reference point. Tail associations therefore cannot establish a causal limit on quality.

Independent registration review passed. Both sources, dimensions and reference tiers, and all fixed raw/aligned and C/O/OC/OCA hard/blend maps remain in the roster. The CPU-only diagnostic is capped at 0.5 core hours. Both-source coupling summaries, tail associations and S2 quality profiles are now complete. No promotion or technique-family rejection gate is attached.

[Registration](../registrations/S4-v1.json) · [Review](../reviews/S4-registration-review-v1.md).

## First coupling result (2026-11-05 22:42 UTC)

| Source | Reference tier | Same-owner mass | Extra cross-owner mass with shared membership | Cross-owner mass without shared membership |
| --- | --- | --- | --- | --- |
| OpenAlex | 2M | 82.764% | 3.359% [3.044, 3.683] | 13.877% [13.254, 14.507] |
| OpenAlex | 4M | 83.862% | 3.154% [2.843, 3.473] | 12.983% [12.339, 13.631] |
| MONET | 2M | 93.766% | 1.032% [0.845, 1.230] | 5.202% [4.759, 5.653] |
| MONET | 4M | 93.879% | 0.996% [0.819, 1.185] | 5.125% [4.681, 5.576] |

Brackets are registered pointwise 95% paired-family intervals, conditional on the fixed memberships and exposed development queries. The three mass categories sum to 100%; dimensions and map arms are not independent repeats of this membership observation.

At the training level, expanded memberships retain 20.021% of cross-owner fuzzy edge mass for OpenAlex and 13.266% for MONET. Retained unique original edge records are 42,819,000/48,822,994 and 48,768,344/51,018,434, respectively. These differ from the larger duplicated per-chart counts. Zero training seam membership remains in OpenAlex chart3 and MONET chart5.

The interpretation is twofold. The current overlap construction exposes a limited part of the cross-owner relationships; increasing same-point agreement does not automatically address the rest. But most neighbor mass is already owned, particularly on MONET. This does not amount to a direct eligibility exclusion of most targets. Within-owner ordering and cross-chart competition remain distinct questions; missing cross-chart supervision could affect either indirectly. High owned mass plus low global B15 alone does not distinguish them. This is a decomposition of opportunity, not a causal attribution or a mathematical upper bound on global retrieval.

Within the seam-band subset, expanded coupling adds 18.418pp of mass on OpenAlex and 6.198pp on MONET at2M. The local concentration is much stronger than the full-population mean. Registered tail/cohort associations and the S2 learning outcomes are the next observations needed to assess practical value.

Artifacts: [OpenAlex diagnosis](/data2/latent-basemap-research/seams-20261105/opportunity/openalex-diagnosis/result.json) · [MONET diagnosis](/data2/latent-basemap-research/seams-20261105/opportunity/monet-diagnosis/result.json).

## Reviewer correction and the independent ordering evidence

The interim reviewer objected that high owned mass plus low global recovery does not by itself prove poor within-chart ordering. Foreign-chart competitors could depress that score, and missing cross-chart supervision could indirectly improve even owned geometry. The interpretation above now makes those alternatives explicit.

Separate inherited owner-restricted measurements do provide direct evidence of weak local ordering at the tested budget: 3D L1 B15 recovery is3.411% on OpenAlex and10.531% on MONET at2M, despite eligible truth mass of82.764% and93.766%. At4M it is2.324% and7.272%, with83.862% and93.879% eligible. These native-local profiles exclude foreign-chart competitors. They support keeping objective, optimization and capacity questions active; they do not identify which cause dominates or bound the eventual value of cross-chart supervision. S1B will additionally isolate global competitor effects in exactly identical common coordinates.

[OpenAlex inherited owner-restricted3D/2M profile](/data2/latent-basemap-research/next-20261105/e1/openalex-L1-d3-2000000-score/result.json) · [MONET inherited owner-restricted3D/2M profile](/data2/latent-basemap-research/next-20261105/e1/monet-L1-d3-2000000-score/result.json).

The local limitation is budget-specific: these same2M owner-restricted3D profiles recover59.674%/83.594% atB2000 and75.612%/90.174% at1%N (OpenAlex/MONET). They do not show failure at every retrieval budget. The large budget needed for useful mass, and its change with density, are part of the application tradeoff.

![Overlap opportunity by source, density and seam subset](../figures/s4-overlap-opportunity.png)

## MONET tail associations: two different reliability problems

The complete MONET tail profiles retain all40 registered maps, both dimensions and reference sizes, fixed owner/seam/source-radius strata and the predeclared potential-membership cohorts. These cohort comparisons are descriptive associations, not causal adjustments or independent population samples.

For the3D hard agreement map at2M, 552 development queries have less than90% of their target mass in shared expanded membership. Their median budget to recover90% of target mass is779,105, and99.82% require more than the1% population budget of20,000. For the3,544 queries with at least90% potential shared-membership coverage, the median is453 and10.30% exceed20,000. At4M, the corresponding cohort counts are532/3,564, medians1,580,622/781 and exceedance rates100%/10.02% at the40,000 budget. Global search still admits every target; the membership cohort is not a candidate-eligibility ceiling.

Better potential coverage does not solve tight detail. Zero-B15 remains33.35% in that better-covered2M cohort and43.35% at4M. The full-population inverse90 median/p95 for this map is642/979,341 at2M and1,071/1,955,710 at4M. Those long tails coexist with the approximately90% mean recovery at the expanding1% budget.

**Changed conclusion:** the observations separate poor tight global recovery in the high potential-coverage cohort from extreme broad-search tails associated with missing shared relationships. High potential coverage does not mean wholly same-owner membership, and global zero-B15 cannot isolate local ordering from foreign competition. Earlier owner-restricted controls independently preserve local ordering as a research question; this new cohort split alone does not identify it. Neither result supplies a complete causal diagnosis. A uniform seam-band average or global recovery mean hides these populations. The all-arm, source-radius and owner profiles remain available; OpenAlex associations are pending.

[MONET full tail/cohort profiles](/data2/latent-basemap-research/seams-20261105/opportunity/monet-tails/result.json) · [Recovered-category decomposition](S4B-learning.md).


## OpenAlex complete: both tail problems remain

The 3D hard agreement map has the same qualitative association between potential shared membership and broad-search reliability, with weaker absolute recovery than MONET. These fixed-membership cohorts are descriptive; all reference targets remain eligible in global serving.

| References | Cohort | Queries | Median inverse90 budget | p95 inverse90 budget | Above 1% budget | Zero B15 |
| --- | --- | --- | --- | --- | --- | --- |
| 2M | All development | 4096 | 38,672 | 1,137,499 | 55.66% | 66.72% |
| 2M | At least 90% potential shared mass | 2577 | 4,338 | 167,985 | 29.80% | 58.56% |
| 2M | Below 90% potential shared mass | 1519 | 451,227 | 1,627,380 | 99.54% | 80.58% |
| 4M | All development | 4096 | 46,966 | 2,160,730 | 51.17% | 74.46% |
| 4M | At least 90% potential shared mass | 2706 | 6,068 | 294,903 | 26.16% | 68.81% |
| 4M | Below 90% potential shared mass | 1390 | 908,284 | 3,240,779 | 99.86% | 85.47% |

The population budget is 20,000 candidates at 2M and 40,000 at 4M. Nearly every query in the lower-potential cohort exceeds it. But even among queries with at least 90% potential shared mass, 58.56% recover no neighbor at B15 at 2M, rising to 68.81% at 4M. Thus missing shared relationships are associated with the most extreme broad tails; high potential coverage still does not establish reliable tight detail.

This observation does not decide whether local order, foreign competition, geometric overlap or indirect effects of omitted source relationships dominate. The exact owner-restricted controls independently establish a local-ordering question, and S1B separately isolates competition in fixed coordinates. All 40 maps per source and the original owner/seam/source-radius strata remain linked in the artifacts; this table illustrates a prespecified map and cohort contrast, not a new selection gate.

Certainty: observed finite-population cohort summaries, conditional on fixed memberships and fits, without adjusted causal inference. Validity: full registered maps and cohorts retained. Mechanism: association between missing coupling opportunity and tails. Utility: severe broad-search tails coexist with poor tight recovery even in the higher-potential cohort. Promotion: unassessed.

The next discriminating investment should preserve local-ordering and cross-window questions separately. A shared global decoder trained on the same events can test whether routing earns its complexity. Matched-work explicit cross-owner supervision would test an additional hypothesis; it is not automatically admitted from this association.

[OpenAlex full tail/cohort profiles](/data2/latent-basemap-research/seams-20261105/opportunity/openalex-tails/result.json) · [Both-source recovered-category results](S4B-learning.md).

[Independent complete-result review](../reviews/S4-S4B-complete-claims-review-v1.md).
