# R2: neighborhood scale in ranking

## Initial diagnostic, before L3: frozen calibration pairs complicate the easy-negative explanation

What did we test? One fixed pair roster per source, shared by all arms/dimensions: pairs within true owned source-neighbor targets, source targets versus uniform owned candidates, and source targets versus the closest of32sampled owned candidates.1024 exposed calibration queries; missing/tied cases retain explicit denominators.

| Source | Map | Near-pair accuracy | Uniform-pair accuracy | Sampled-hard32 accuracy |
| --- | --- | --- | --- | --- |
| openalex | L0-d2 | 54.71% | 94.20% | 81.56% |
| openalex | L0-d3 | 54.71% | 94.20% | 81.56% |
| openalex | L1-d2 | 54.12% | 94.89% | 82.33% |
| openalex | L1-d3 | 55.58% | 96.07% | 84.51% |
| openalex | L2-d2 | 54.22% | 95.76% | 82.31% |
| openalex | L2-d3 | 55.52% | 97.54% | 85.16% |
| monet | L0-d2 | 54.10% | 97.22% | 88.21% |
| monet | L0-d3 | 54.10% | 97.22% | 88.21% |
| monet | L1-d2 | 55.39% | 97.56% | 89.46% |
| monet | L1-d3 | 55.59% | 97.89% | 91.11% |
| monet | L2-d2 | 56.64% | 98.09% | 89.00% |
| monet | L2-d3 | 57.94% | 99.11% | 91.56% |

What changed? No model changed for this diagnostic. The pair difficulty was separated before observing model order outcomes. Strict source ties are excluded from accuracy and counted separately; map ties count as incorrect.

What did we learn? Uniform discrimination is near saturation while source-neighbor ordering remains around54–58%. However, MONET L2-3D orders the true-neighbor pairs better than L1-3D despite its poorer B15 retrieval in the predecessor. The naive explanation that L2 simply failed to learn any fine ordering is insufficient. Ordering true targets relative to each other and excluding competing non-target points from a tiny map budget are different tasks.

How certain are we? These are descriptive pooled strict-pair accuracies on the registered calibration roster. Paired family intervals will accompany L3; current point differences are not significance claims. Source-neighbor membership uses inherited exactCUDA truth; diagnostic signs use disclosedCPUFP32 rowwise cosine.

What remains unanswered? Whether adding same-anchor graph-neighbor comparisons improves useful exclusion/selectivity at tight budgets; whether it sacrifices the broad-budget advantage; and how much loss geometry or optimization limits remain after sampling changes.

What observation distinguishes explanations? L3 requests50% near-neighbor replacement with measured realized exposure, retrains the identical heads to the same16384updates/window on bothsources/dimensions, and evaluates fullretrieval plus the same fixed pair roster. Improved pair accuracy without improvedB15 is evidence against treating pair accuracy as sufficient for tight-budget retrieval.

Validity: scientific registration reviewed; immutable pair roster and denominator rules retained. Mechanism: easy-pair saturation observed, causal explanation still open. Application utility: inherited L2tight/broad tradeoff; L3pending. Promotion: unassessed.

[Registration](../registrations/R2-v1.json) · [Review](../reviews/R2-registration-review-v1.md) · [openalex diagnostic](/data2/latent-basemap-research/seams-20261105/ranking/openalex-inherited-order/result.json), [monet diagnostic](/data2/latent-basemap-research/seams-20261105/ranking/monet-inherited-order/result.json).


## Complete result, November 6 at 01:04 UTC

**The registered near-neighbor replacement did not rescue this ranking recipe.** All four fits completed all 16,384 successful updates in each of sixteen windows, followed by matched 2M/4M profiles and paired uncertainty. This is a result from the completed comparison, not a conclusion from a checkpoint or code check.

What changed? L3 replaces half of L2's uniform candidate slots with another existing graph neighbor of the same anchor. Realized replacements were 49.9978% of all sampled pair terms on OpenAlex and 49.9995% on MONET; there were 7,533 and 1,637 fallbacks respectively per fit. All 2M training rows were touched. Each fit consumed 469,762,048 packed seven-slot input-row occurrences. The legacy field named `endpoint_occurrences` records those input slots, not pair-endpoint incidences. Eligibility, heads, source support and registered update horizons match the comparison.

### Retrieval: more exposure did not improve tight or broad budgets

The table gives L3 minus L2 in percentage points with paired pointwise 95% family intervals. B15, B250 and B2000 are fixed candidate budgets; 1% is 20,000 or 40,000 candidates. A positive zero-B15 difference is worse.

| Source | Dimension | References | B15 | B250 | B2000 | 1% budget | Zero B15 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| openalex | 2D | 2M | -0.119 [-0.212, -0.024] | -2.059 [-2.397, -1.729] | -5.412 [-5.975, -4.849] | -1.170 [-1.431, -0.911] | +1.123 [+0.073, +2.173] |
| openalex | 2D | 4M | -0.062 [-0.132, +0.008] | -1.457 [-1.730, -1.185] | -4.896 [-5.451, -4.341] | -1.274 [-1.532, -1.021] | +1.196 [+0.391, +2.002] |
| openalex | 3D | 2M | -0.544 [-0.693, -0.396] | -4.277 [-4.746, -3.807] | -6.712 [-7.297, -6.128] | -0.871 [-1.076, -0.669] | +5.566 [+4.150, +6.958] |
| openalex | 3D | 4M | -0.312 [-0.431, -0.194] | -3.053 [-3.459, -2.646] | -7.720 [-8.345, -7.100] | -0.892 [-1.092, -0.695] | +4.175 [+2.930, +5.420] |
| monet | 2D | 2M | -0.876 [-1.077, -0.674] | -7.433 [-8.070, -6.800] | -11.753 [-12.477, -11.035] | -2.813 [-3.179, -2.456] | +6.689 [+5.225, +8.154] |
| monet | 2D | 4M | -0.550 [-0.701, -0.400] | -5.641 [-6.208, -5.080] | -11.546 [-12.275, -10.827] | -2.323 [-2.651, -2.004] | +5.615 [+4.321, +6.909] |
| monet | 3D | 2M | -1.956 [-2.249, -1.660] | -10.672 [-11.393, -9.951] | -10.096 [-10.778, -9.416] | -1.501 [-1.759, -1.252] | +12.061 [+10.425, +13.696] |
| monet | 3D | 4M | -1.279 [-1.530, -1.029] | -9.100 [-9.785, -8.413] | -11.354 [-12.088, -10.627] | -1.147 [-1.367, -0.936] | +10.547 [+8.960, +12.158] |

All four registered 2M benefit components fail: the point estimates are negative and below the required +0.5 pp, with intervals below zero. Broad-budget retrieval also declines versus L2. Zero-B15 rates increase in all eight source/dimension/density cells with intervals above zero. The OpenAlex 2D 4M B15 interval alone overlaps zero; this does not establish equivalence. The pre-outcome registration review explicitly inherits lower95 > −1 pp for B250/B2000 and upper95 < +1 pp for zero B15. All four 2M L3−L2 cells fail each of these three preservation conditions separately. Failure to establish a margin is distinct from demonstrated harm exceeding it: OpenAlex 2D zero-B15 increases by 1.123 pp with interval [0.073, 2.173], so the increase is resolved but exceeding 1 pp is not. No composite success rule was introduced.

Absolute performance matters more than the sign of a contrast. These are owner-restricted searches: unrelated windows cannot consume the candidate budget.

| Source | Dimension | References | L1 B15 | L2 B15 | L3 B15 | L3 B2000 | L3 1% budget | L3 zero B15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| openalex | 2D | 2M | 1.414% | 0.666% | 0.547% | 30.998% | 75.050% | 93.237% |
| openalex | 2D | 4M | 0.923% | 0.363% | 0.301% | 21.312% | 76.922% | 96.460% |
| openalex | 3D | 2M | 3.411% | 1.805% | 1.261% | 44.761% | 78.851% | 86.743% |
| openalex | 3D | 4M | 2.324% | 1.182% | 0.869% | 34.676% | 80.503% | 90.210% |
| monet | 2D | 2M | 5.438% | 2.786% | 1.911% | 53.892% | 88.350% | 83.203% |
| monet | 2D | 4M | 3.400% | 1.646% | 1.095% | 43.600% | 89.297% | 89.282% |
| monet | 3D | 2M | 10.531% | 6.800% | 4.844% | 68.911% | 91.102% | 67.065% |
| monet | 3D | 4M | 7.272% | 4.583% | 3.304% | 60.869% | 91.745% | 74.341% |

L3 retains a broad-budget advantage over L1 in 3D, despite its substantial fixed-budget losses. At 1% of the population, L3 minus L1 is +3.239 pp on OpenAlex and +0.928 pp on MONET at 2M, with intervals above zero. This is a useful tradeoff, not an argument that the narrow ranking recipe works at tight budgets. Growing the reference population worsens fixed-budget recovery; proportional budgets can conceal that cost. These tiers use current-reference truth, so source targets change as well as competitors, and proportional budgets double. This contrast does not isolate competitor pressure.

### Mechanism: the intended near-neighbor exposure occurred

The separate frozen calibration test compares source-neighbor pairs, source targets against uniform candidates, and source targets against the closest of 32 sampled candidates. Its signs use disclosed CPU FP32 cosine; source-target membership uses inherited CUDA FP32 truth. L3 minus L2 strict source-order accuracy, in percentage points:

| Source | Dimension | Near-neighbor pairs | Uniform pairs | Sampled hard32 pairs |
| --- | --- | --- | --- | --- |
| openalex | 2D | +0.652 [-0.947, +2.283] | -1.081 [-1.670, -0.490] | -2.771 [-3.887, -1.651] |
| openalex | 3D | -0.355 [-2.075, +1.302] | -1.120 [-1.626, -0.628] | -1.847 [-2.935, -0.726] |
| monet | 2D | -1.128 [-2.874, +0.614] | -0.650 [-1.122, -0.196] | -4.001 [-5.121, -2.863] |
| monet | 3D | -1.286 [-2.993, +0.356] | -0.709 [-1.098, -0.335] | -1.596 [-2.530, -0.651] |

No cell shows a resolved near-pair improvement. Uniform and sampled-hard ordering decline in all four cells. This replacement produced no resolved near-pair gain and worsened retrieval at the registered horizon and optimizer. The near-pair intervals still include positive effects; absence of a resolved gain is not proof of no ordering benefit. It does not rule out other ranking objectives, optimized losses, larger shared capacity or different geometry. The inherited L2-versus-L1 MONET 3D near-pair improvement remains resolved (+2.354 pp [0.492, 4.267]) despite poorer B15 retrieval: ordering true targets among themselves is insufficient for excluding non-target competitors.

All 1,024 calibration families remain in the paired bootstrap. OpenAlex has 1,013 eligible near-pair queries / 5,065 strict pairs, 1,018 uniform queries / 5,090 strict pairs, and 1,018 hard32 queries / 5,088 strict pairs plus two source ties. MONET has 1,011 / 5,055 near, 1,015 / 5,075 uniform and 1,015 / 5,074 hard32 plus one source tie. L3 has no map ties in these retained comparisons. There are no undefined bootstrap resamples. The 8,192 paired calibration resamples and the 65,536 paired development resamples address different populations; neither addresses fit-seed uncertainty.

### Horizon, tails and uncertainty

Completed horizons are not a convergence certificate. All L3 mean training losses continue downward between the third and fourth 4,096-step quarters, by 0.64–0.86%. L1 and L2 also continue downward, by roughly 1.3–2.9%. Loss levels are not comparable across these different sampled tasks. The retained traces contain 511 blocks, with the first 32 prefix updates explicitly missing from the trace; those updates are present in the native fit state and exposure accounting.

The complete profiles retain six-budget recall and zeros, coverage, conditional recovery, missed mass, inverse-mass tails, source-distance excess, density and separate fitted/arrival panels. In owner-restricted search, some target mass is structurally outside the candidate population: inverse budgets retain infinity instead of dropping these queries.

| Source | References | L3 3D median budget for 90% mass | Unreachable 90% mass |
| --- | --- | --- | --- |
| openalex | 2M | 22,056 | 43.579% |
| openalex | 4M | 29,470 | 39.844% |
| monet | 2M | 2,168 | 15.479% |
| monet | 4M | 3,724 | 14.893% |

How certain are we? The negative retrieval differences are resolved for the stated exposed development families, fixed fits and exact candidate populations. Intervals are pointwise, conditional on these fits, and do not certify new datasets, new training seeds or protected confirmation. MONET also inherits a separately fitted 6M PCA with an 8M known PCA/trunk-support union; “2M support” describes the new head/trunk training role rather than all upstream information.

What remains unanswered? Continued loss decline leaves convergence unestablished; pair sampling, representation, dimensional geometry and head capacity remain intertwined. The source-neighbor diagnostic does not directly measure exclusion of all near non-target competitors. An unchanged longer run would answer a horizon question but would not isolate those mechanisms.

What observation distinguishes the next explanations? A shared global decoder trained on the same fuzzy events, compared at one-head and resident-bank parameter budgets, would test whether routed local capacity earns its seam and serving complexity. Compare the identical owned candidate population first, then unrestricted retrieval and the owned/cross-owner decomposition. This is the proposed F4 comparison; it requires native cost measurements and full-path admission before fitting. It remains a recipe comparison because shared optimization couples the sixteen streams.

Validity: complete registered horizons, unchanged candidate coverage and retained exact-rank profiles. Mechanism: the exposure intervention happened, but no intended ordering improvement was resolved. Application utility: L3 worsens tight and intermediate recovery versus L2 while retaining a 3D broad-budget advantage over L1. Promotion: unassessed. No entire technique family is rejected.

Sources: [OpenAlex full paired profiles](/data2/latent-basemap-research/seams-20261105/ranking/openalex-uncertainty/result.json), [MONET full paired profiles](/data2/latent-basemap-research/seams-20261105/ranking/monet-uncertainty/result.json), [training trajectories](/data2/latent-basemap-research/seams-20261105/ranking/training-trajectories/result.json), [OpenAlex pair contrasts](/data2/latent-basemap-research/seams-20261105/ranking/openalex-order-uncertainty/result.json), [MONET pair contrasts](/data2/latent-basemap-research/seams-20261105/ranking/monet-order-uncertainty/result.json). Each source record links its fit, projection and per-query artifacts.


### Original seam and arrival panels, now summarized

The saved common-frame query coordinates also complete the registered alternate-head seam diagnostic. This is the discrepancy between the two nearest heads on the frozen seam band, not an exact routing crossing. It uses raw inherited common frames without fitting new gauges. Mean / median / p95 discrepancy in overview-RMS units:

| Source | Dimension | L1 | L2 | L3 |
| --- | --- | --- | --- | --- |
| openalex | 2D | 4.393 / 3.861 / 9.919 | 1.037 / 0.883 / 2.311 | 0.674 / 0.629 / 1.349 |
| openalex | 3D | 3.981 / 3.367 / 8.894 | 1.103 / 1.076 / 1.881 | 0.766 / 0.717 / 1.449 |
| monet | 2D | 8.232 / 7.798 / 21.584 | 2.016 / 1.606 / 4.575 | 1.372 / 1.049 / 3.757 |
| monet | 3D | 8.574 / 7.607 / 17.691 | 1.726 / 1.525 / 3.339 | 1.292 / 1.071 / 3.313 |

There are 514 OpenAlex and 441 MONET development seam-band queries, unchanged across arms. L3 reduces typical raw alternate-head discrepancy relative to L2 while worsening retrieval. This is another reason not to treat seam magnitude as a sufficient utility objective. Scale and off-window extrapolation remain mixed in this diagnostic; these are not isolated compatibility mechanisms or new S3 actual-path observations.

Separate arrival panels remain small descriptive populations. The table shows 3D B15 recovery at 2M, without pooling the fitted and unseen roles:

| Source | Panel | Queries | L1 | L2 | L3 |
| --- | --- | --- | --- | --- | --- |
| openalex | dev | 4096 | 3.411% | 1.805% | 1.261% |
| openalex | fitted_A | 512 | 4.219% | 1.953% | 1.081% |
| openalex | fitted_B | 512 | 2.930% | 2.005% | 0.990% |
| openalex | fitted_C | 512 | 3.268% | 1.562% | 1.224% |
| openalex | calibration | 1024 | 3.431% | 1.712% | 1.289% |
| monet | dev | 4096 | 10.531% | 6.800% | 4.844% |
| monet | fitted_A | 512 | 11.224% | 7.409% | 5.208% |
| monet | fitted_B | 512 | 10.182% | 6.966% | 4.622% |
| monet | fitted_C | 512 | 9.167% | 5.690% | 4.531% |
| monet | calibration | 1024 | 10.195% | 6.882% | 4.837% |

Fitted A is training-derived; development and fitted B/C were unseen by the A2M trunk/head; calibration is exposed. These samples are not confirmation or independent estimates of arbitrary future arrivals. All 2D/3D and 2M/4M profiles and their full tails are retained in the [seam/arrival summary](/data2/latent-basemap-research/seams-20261105/ranking/seam-arrival-summary/result.json). Training edge-crossing and union-membership opportunity reuse the unchanged S4 binding, rather than recounting the same graph as new evidence.

Numeric guard provenance: [R2 pre-outcome review](../reviews/R2-registration-review-v1.json), `gates.original_numeric_utility_margins`, inheriting [E2 registration](../../basemap-next-20261105/registrations/E2-v1.json).

[Independent complete-result review](../reviews/R2-complete-claims-review-v1.md).

![Complete local-retrieval budget profiles](../figures/r2-ranking-budget-profile.png)

The figure separates output dimensions and source populations; bands are pointwise conditional95% intervals. Proportional budgets are placed at their actual candidate counts. Full profiles and inverse tails are linked above.

## Source-order target clarification, November 6

The nearby candidates are not automatically labeled as farther away. L3 computes each comparison sign from canonical FP32 source cosine, just as L2 does. About 25.234% of OpenAlex and 25.088% of MONET training terms reverse the nominal positive/candidate ordering; the loss follows that reversed source order. Each fit contains 335,544,320 comparison terms, with only 119 exact source ties on OpenAlex and 647 on MONET. These are recorded full-horizon counts, identical across 2D/3D within each source.

The observed failure therefore cannot be explained simply as treating every nearby graph neighbor as a repulsive negative. Changed difficulty, sampled ordering constraints, geometry, capacity and optimization remain plausible. The cumulative training-order accuracies range from78.09% to84.06%, but mix every evolving training state and are not a final-model or held-out accuracy. [Count and source record](/data2/latent-basemap-research/seams-20261105/reports/R2-source-order-sign-summary-v1.json).
